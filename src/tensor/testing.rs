use super::Tensor;

/// A contiguous tensor whose element `n` holds `n`, so every position is distinct.
pub fn arange(shape: &[usize]) -> Tensor {
    let numel: usize = shape.iter().product();
    Tensor::from_vec((0..numel).map(|n| n as f32).collect(), shape)
}
