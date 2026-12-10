use std::{
    fmt,
    ops::{Add, Mul, Sub},
    sync::Arc,
};

use crate::rng::Rng;

pub mod ops;

pub const MAX_DIMS: usize = 8;

#[derive(Clone)]
pub struct Tensor {
    data: Arc<Vec<f32>>,
    offset: usize,
    ndim: usize,
    numel: usize,
    contiguous: bool,
    shape: [usize; MAX_DIMS],
    strides: [usize; MAX_DIMS],
}

fn row_major_strides(shape: &[usize; MAX_DIMS], ndim: usize) -> [usize; MAX_DIMS] {
    let mut strides = [0usize; MAX_DIMS];
    let mut stride = 1;
    for d in (0..ndim).rev() {
        strides[d] = stride;
        stride *= shape[d];
    }
    strides
}

fn is_row_major(shape: &[usize; MAX_DIMS], strides: &[usize; MAX_DIMS], ndim: usize) -> bool {
    let mut expected = 1;
    for d in (0..ndim).rev() {
        if shape[d] != 1 && strides[d] != expected {
            return false;
        }
        expected *= shape[d];
    }
    true
}

impl Tensor {
    pub fn new(shape: &[usize]) -> Self {
        let numel: usize = shape.iter().product();
        Self::from_vec(vec![0.0; numel], shape)
    }

    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Self {
        assert!(!shape.is_empty() && shape.len() <= MAX_DIMS);
        let ndim = shape.len();
        let mut sh = [0usize; MAX_DIMS];
        sh[..ndim].copy_from_slice(shape);
        let numel: usize = shape.iter().product();
        assert_eq!(data.len(), numel);
        let strides = row_major_strides(&sh, ndim);
        Self::from_parts(Arc::new(data), sh, strides, ndim, 0)
    }

    pub fn zero(&mut self) {
        *self = Self::new(self.shape());
    }

    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() && self.offset == 0 && self.numel == self.data.len() {
            return self.clone();
        }
        let data: Vec<f32> = (0..self.numel)
            .map(|n| self.data[self.address_of(n)])
            .collect();
        Self::from_vec(data, self.shape())
    }

    pub fn randomize(&mut self, rng: &mut Rng) {
        assert!(self.ndim >= 2);
        let fan_in: usize = self.shape[..self.ndim - 1].iter().product();
        let std = (2.0 / fan_in as f32).sqrt();
        let data = (0..self.numel).map(|_| rng.normal(std)).collect();
        *self = Self::from_vec(data, self.shape());
    }

    pub fn transpose(&self) -> Self {
        assert!(self.ndim >= 2);
        let mut shape = self.shape;
        let mut strides = self.strides;
        shape.swap(self.ndim - 2, self.ndim - 1);
        strides.swap(self.ndim - 2, self.ndim - 1);
        Self::from_parts(self.data.clone(), shape, strides, self.ndim, self.offset)
    }

    pub fn slice(&self, dim: usize, index: usize) -> Self {
        assert!(self.ndim >= 2);
        assert!(dim < self.ndim);
        assert!(index < self.shape[dim]);
        let mut shape = [0usize; MAX_DIMS];
        let mut strides = [0usize; MAX_DIMS];
        let mut j = 0;
        for d in 0..self.ndim {
            if d == dim {
                continue;
            }
            shape[j] = self.shape[d];
            strides[j] = self.strides[d];
            j += 1;
        }
        let offset = self.offset + index * self.strides[dim];
        Self::from_parts(self.data.clone(), shape, strides, self.ndim - 1, offset)
    }

    pub fn at(&self, idx: &[usize]) -> f32 {
        self.data[self.index_of(idx)]
    }

    pub fn set_at(&mut self, idx: &[usize], v: f32) {
        let i = self.index_of(idx);
        Arc::make_mut(&mut self.data)[i] = v;
    }

    pub fn numel(&self) -> usize {
        self.numel
    }

    pub fn ndim(&self) -> usize {
        self.ndim
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn is_contiguous(&self) -> bool {
        self.contiguous
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape[..self.ndim]
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides[..self.ndim]
    }

    fn from_parts(
        data: Arc<Vec<f32>>,
        shape: [usize; MAX_DIMS],
        strides: [usize; MAX_DIMS],
        ndim: usize,
        offset: usize,
    ) -> Self {
        let numel = shape[..ndim].iter().product();
        let contiguous = is_row_major(&shape, &strides, ndim);
        Self {
            data,
            offset,
            ndim,
            numel,
            contiguous,
            shape,
            strides,
        }
    }

    fn address_of(&self, n: usize) -> usize {
        if self.contiguous {
            return self.offset + n;
        }
        let mut rem = n;
        let mut i = self.offset;
        for d in (0..self.ndim).rev() {
            i += self.strides[d] * (rem % self.shape[d]);
            rem /= self.shape[d];
        }
        i
    }

    #[allow(clippy::needless_range_loop)]
    fn index_of(&self, idx: &[usize]) -> usize {
        assert_eq!(idx.len(), self.ndim);
        let mut i = self.offset;
        for d in 0..self.ndim {
            assert!(idx[d] < self.shape[d]);
            i += self.strides[d] * idx[d];
        }
        i
    }

    fn zip_with(&self, other: &Tensor, f: impl Fn(f32, f32) -> f32) -> Tensor {
        assert_eq!(self.shape(), other.shape());
        let data = (0..self.numel)
            .map(|n| {
                f(
                    self.data[self.address_of(n)],
                    other.data[other.address_of(n)],
                )
            })
            .collect();
        Tensor::from_vec(data, self.shape())
    }

    fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        let data = (0..self.numel)
            .map(|n| f(self.data[self.address_of(n)]))
            .collect();
        Tensor::from_vec(data, self.shape())
    }
}

impl Add<&Tensor> for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: &Tensor) -> Tensor {
        self.zip_with(rhs, |a, b| a + b)
    }
}

impl Sub<&Tensor> for &Tensor {
    type Output = Tensor;
    fn sub(self, rhs: &Tensor) -> Tensor {
        self.zip_with(rhs, |a, b| a - b)
    }
}

impl Mul<&Tensor> for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        self.zip_with(rhs, |a, b| a * b)
    }
}

impl Mul<f32> for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: f32) -> Tensor {
        self.map(|a| a * rhs)
    }
}

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for n in 0..self.numel {
            if n > 0 {
                let mut rem = n;
                let mut rolled = false;
                for d in (0..self.ndim).rev() {
                    if rem % self.shape[d] != 0 {
                        break;
                    }
                    rem /= self.shape[d];
                    writeln!(f)?;
                    rolled = true;
                }
                if !rolled {
                    write!(f, " ")?;
                }
            }
            write!(f, "{}", self.data[self.address_of(n)])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
