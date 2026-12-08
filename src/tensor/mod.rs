use std::sync::Arc;

use crate::rng::Rng;

pub const MAX_DIMS: usize = 8;

#[cfg(test)]
mod testing;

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

    fn index_of(&self, idx: &[usize]) -> usize {
        assert_eq!(idx.len(), self.ndim);
        let mut i = self.offset;
        for d in 0..self.ndim {
            assert!(idx[d] < self.shape[d]);
            i += self.strides[d] * idx[d];
        }
        i
    }
}

#[cfg(test)]
mod tests {
    use super::testing::arange;
    use super::*;

    #[test]
    fn new_is_row_major() {
        let t = Tensor::new(&[2, 3, 4]);
        assert_eq!(t.shape(), &[2, 3, 4]);
        assert_eq!(t.strides(), &[12, 4, 1]);
        assert_eq!(t.numel(), 24);
        assert!(t.is_contiguous());
    }

    #[test]
    fn new_is_all_zeros() {
        let t = Tensor::new(&[2, 2]);
        for n in 0..t.numel() {
            assert_eq!(t.data[t.address_of(n)], 0.0);
        }
    }

    #[test]
    fn from_vec_keeps_row_major_order() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.strides(), &[3, 1]);
        assert!(t.is_contiguous());
        assert_eq!(t.at(&[0, 0]), 1.0);
        assert_eq!(t.at(&[0, 2]), 3.0);
        assert_eq!(t.at(&[1, 0]), 4.0);
        assert_eq!(t.at(&[1, 2]), 6.0);
    }

    #[test]
    #[should_panic]
    fn from_vec_wrong_length_panics() {
        Tensor::from_vec(vec![0.0; 5], &[2, 3]);
    }

    #[test]
    #[should_panic]
    fn empty_shape_panics() {
        Tensor::new(&[]);
    }

    #[test]
    #[should_panic]
    fn too_many_dims_panics() {
        Tensor::new(&[1; MAX_DIMS + 1]);
    }

    #[test]
    fn set_at_equals_at() {
        let mut t = Tensor::new(&[4, 4]);
        t.set_at(&[1, 2], 5.0);
        assert_eq!(t.at(&[1, 2]), 5.0);
    }

    #[test]
    #[should_panic]
    fn out_of_range_panics() {
        let t = Tensor::new(&[2, 3]);
        t.at(&[2, 0]);
    }

    #[test]
    fn copy_on_write() {
        let mut a = Tensor::new(&[4, 4]);
        a.set_at(&[1, 2], 5.0);
        let mut b = a.clone();
        b.set_at(&[1, 2], 1.0);
        assert_eq!(a.at(&[1, 2]), 5.0);
        assert_eq!(b.at(&[1, 2]), 1.0);
    }

    #[test]
    fn transpose_transposes() {
        let a = arange(&[2, 4]);
        let b = a.transpose();
        assert_eq!(a.shape(), &[2, 4]);
        assert_eq!(b.shape(), &[4, 2]);
        assert_eq!(b.strides(), &[1, 4]);
        assert!(!b.is_contiguous());
        for i in 0..2 {
            for j in 0..4 {
                assert_eq!(b.at(&[j, i]), a.at(&[i, j]));
            }
        }
    }

    #[test]
    fn slice_row() {
        let a = arange(&[2, 3]);
        let b = a.slice(0, 1);
        assert_eq!(b.shape(), &[3]);
        assert_eq!(b.offset(), 3);
        assert!(b.is_contiguous());
        for j in 0..3 {
            assert_eq!(b.at(&[j]), a.at(&[1, j]));
        }
    }

    #[test]
    fn slice_col() {
        let a = arange(&[2, 3]);
        let b = a.slice(1, 2);
        assert_eq!(b.shape(), &[2]);
        assert_eq!(b.strides(), &[3]);
        assert!(!b.is_contiguous());
        for i in 0..2 {
            assert_eq!(b.at(&[i]), a.at(&[i, 2]));
        }
    }

    #[test]
    fn contiguous_packs_a_transpose() {
        let t = arange(&[2, 3]).transpose();
        let c = t.contiguous();
        assert_eq!(c.shape(), &[3, 2]);
        assert_eq!(c.strides(), &[2, 1]);
        assert_eq!(c.offset(), 0);
        assert!(c.is_contiguous());
        for i in 0..3 {
            for j in 0..2 {
                assert_eq!(c.at(&[i, j]), t.at(&[i, j]));
            }
        }
    }

    #[test]
    fn contiguous_packs_an_offset_slice() {
        let s = arange(&[2, 3]).slice(0, 1);
        let c = s.contiguous();
        assert_eq!(c.offset(), 0);
        assert_eq!(c.data.len(), 3);
        for j in 0..3 {
            assert_eq!(c.at(&[j]), s.at(&[j]));
        }
    }

    #[test]
    fn contiguous_shares_when_already_packed() {
        let t = arange(&[2, 3]);
        let c = t.contiguous();
        assert!(Arc::ptr_eq(&t.data, &c.data));
    }
}
