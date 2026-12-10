use crate::tensor::{Tensor, row_major_strides};

pub fn relu(t: &Tensor) -> Tensor {
    t.map(|x| x.max(0.0))
}

pub fn relu_prime(t: &Tensor) -> Tensor {
    t.map(|x| if x > 0.0 { 1.0 } else { 0.0 })
}

pub fn softmax(t: &Tensor, dim: usize) -> Tensor {
    assert!(t.numel > 0);
    assert!(dim < t.ndim);

    let mut data = vec![0.0; t.numel];
    let out_strides = row_major_strides(&t.shape, t.ndim);

    let len = t.shape[dim];
    let lanes = t.numel / len;

    for l in 0..lanes {
        let mut rem = l;
        let mut t_off = t.offset;
        let mut o_off = 0;

        for d in (0..t.ndim).rev() {
            if d == dim {
                continue;
            }
            let i = rem % t.shape[d];
            rem /= t.shape[d];
            t_off += i * t.strides[d];
            o_off += i * out_strides[d];
        }

        let mut max: f32 = t.data[t_off];
        for k in 1..len {
            max = max.max(t.data[t_off + k * t.strides[dim]]);
        }

        let mut sum: f32 = 0.0;
        for k in 0..len {
            let e = (t.data[t_off + k * t.strides[dim]] - max).exp();
            data[o_off + k * out_strides[dim]] = e;
            sum += e;
        }

        for k in 0..len {
            data[o_off + k * out_strides[dim]] /= sum;
        }
    }
    Tensor::from_vec(data, t.shape())
}

pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    let (m, k) = (a.shape[a.ndim - 2], a.shape[a.ndim - 1]);
    let n = b.shape[b.ndim - 1];
    assert_eq!(b.shape[b.ndim - 2], k);

    let b = if b.strides[b.ndim - 1] == 1 {
        b.clone()
    } else {
        b.contiguous()
    };

    let mut data = vec![0.0; m * n];
    let (as0, as1) = (a.strides[a.ndim - 2], a.strides[a.ndim - 1]);
    let bs0 = b.strides[b.ndim - 2];

    for i in 0..m {
        let o_start = i * n;
        for p in 0..k {
            let aik = a.data[a.offset + i * as0 + p * as1];
            let b_start = b.offset + p * bs0;
            let o_row = &mut data[o_start..o_start + n];
            let b_row = &b.data[b_start..b_start + n];
            for (o, &bv) in o_row.iter_mut().zip(b_row) {
                *o += aik * bv;
            }
        }
    }

    Tensor::from_vec(data, &[m, n])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn relu_clamps_negatives() {
        let r = relu(&Tensor::from_vec(vec![-2.0, 0.0, 0.5, 3.0], &[4]));
        assert_eq!(r.to_string(), "0 0 0.5 3");
    }

    #[test]
    fn relu_prime_is_a_step() {
        let r = relu_prime(&Tensor::from_vec(vec![-2.0, 0.0, 0.5, 3.0], &[4]));
        assert_eq!(r.to_string(), "0 0 1 1");
    }

    #[test]
    fn softmax_matches_hand_values() {
        let s = softmax(&Tensor::from_vec(vec![0.0, 3f32.ln()], &[1, 2]), 1);
        assert!(close(s.at(&[0, 0]), 0.25));
        assert!(close(s.at(&[0, 1]), 0.75));
    }

    #[test]
    fn softmax_normalizes_along_dim() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, -1.0, 0.0, 4.0], &[2, 3]);
        let rows = softmax(&t, 1);
        for i in 0..2 {
            assert!(close((0..3).map(|j| rows.at(&[i, j])).sum(), 1.0));
        }
        let cols = softmax(&t, 0);
        for j in 0..3 {
            assert!(close((0..2).map(|i| cols.at(&[i, j])).sum(), 1.0));
        }
    }

    #[test]
    fn softmax_walks_strides() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, -1.0, 0.0, 4.0], &[2, 3]);
        let rows = softmax(&t, 1);
        let cols_of_t = softmax(&t.transpose(), 0);
        for i in 0..2 {
            for j in 0..3 {
                assert!(close(cols_of_t.at(&[j, i]), rows.at(&[i, j])));
            }
        }
    }

    // [[1,2,3],[4,5,6]] · [[7,8],[9,10],[11,12]] = [[58,64],[139,154]]
    const PRODUCT: &str = "58 64\n139 154";

    #[test]
    fn matmul_2d() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2]);
        assert_eq!(matmul(&a, &b).to_string(), PRODUCT);
    }

    #[test]
    fn matmul_transposed_b() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let b = Tensor::from_vec(vec![7.0, 9.0, 11.0, 8.0, 10.0, 12.0], &[2, 3]).transpose();
        assert_eq!(matmul(&a, &b).to_string(), PRODUCT);
    }

    #[test]
    fn matmul_transposed_a() {
        let a = Tensor::from_vec(vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], &[3, 2]).transpose();
        let b = Tensor::from_vec(vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2]);
        assert_eq!(matmul(&a, &b).to_string(), PRODUCT);
    }

    // a0 = [[1,2,3],[4,5,6]]   a1 = [[1,0,0],[0,1,0]]
    // b0 = [[7,8],[9,10],[11,12]]   b1 = [[1,2],[3,4],[5,6]]
    const A0: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    const A1: [f32; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    const B0: [f32; 6] = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    const B1: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

    fn stack(x: [f32; 6], y: [f32; 6], shape: &[usize]) -> Tensor {
        Tensor::from_vec([x, y].concat(), shape)
    }

    #[test]
    fn matmul_batched() {
        let a = stack(A0, A1, &[2, 2, 3]);
        let b = stack(B0, B1, &[2, 3, 2]);
        // a0·b0, a1·b1
        assert_eq!(matmul(&a, &b).to_string(), "58 64\n139 154\n\n1 2\n3 4");
    }

    #[test]
    fn matmul_broadcasts_missing_batch_dim() {
        let a = stack(A0, A1, &[2, 2, 3]);
        let b = Tensor::from_vec(B0.to_vec(), &[3, 2]);
        // a0·b0, a1·b0
        assert_eq!(matmul(&a, &b).to_string(), "58 64\n139 154\n\n7 8\n9 10");
    }

    #[test]
    fn matmul_broadcasts_size_one_batch_dim() {
        let a = Tensor::from_vec(A0.to_vec(), &[1, 2, 3]);
        let b = stack(B0, B1, &[2, 3, 2]);
        // a0·b0, a0·b1
        let c = matmul(&a, &b);
        assert_eq!(c.shape(), &[2, 2, 2]);
        assert_eq!(c.to_string(), "58 64\n139 154\n\n22 28\n49 64");
    }

    #[test]
    #[should_panic]
    fn matmul_incompatible_batch_panics() {
        matmul(&Tensor::new(&[2, 2, 3]), &Tensor::new(&[3, 3, 2]));
    }

    #[test]
    #[should_panic]
    fn matmul_inner_dim_mismatch_panics() {
        matmul(&Tensor::new(&[2, 3]), &Tensor::new(&[2, 3]));
    }

    #[test]
    fn softmax_survives_large_inputs() {
        let s = softmax(&Tensor::from_vec(vec![1000.0, 1000.0], &[2]), 0);
        assert!(close(s.at(&[0]), 0.5));
        assert!(close(s.at(&[1]), 0.5));
    }
}
