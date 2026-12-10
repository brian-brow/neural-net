use super::*;

/// A contiguous tensor whose element `n` holds `n`, so every position is distinct.
fn arange(shape: &[usize]) -> Tensor {
    let numel: usize = shape.iter().product();
    Tensor::from_vec((0..numel).map(|n| n as f32).collect(), shape)
}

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

#[test]
fn ops_are_elementwise() {
    let a = arange(&[2, 3]);
    let b = Tensor::from_vec(vec![2.0; 6], &[2, 3]);
    let (sum, diff, prod, scaled) = (&a + &b, &a - &b, &a * &b, &a * 3.0);
    for i in 0..2 {
        for j in 0..3 {
            let x = a.at(&[i, j]);
            assert_eq!(sum.at(&[i, j]), x + 2.0);
            assert_eq!(diff.at(&[i, j]), x - 2.0);
            assert_eq!(prod.at(&[i, j]), x * 2.0);
            assert_eq!(scaled.at(&[i, j]), x * 3.0);
        }
    }
}

#[test]
fn ops_line_up_mixed_strides() {
    let a = arange(&[2, 3]).transpose();
    let b = arange(&[3, 2]);
    let c = &a + &b;
    assert_eq!(c.shape(), &[3, 2]);
    assert!(c.is_contiguous());
    for i in 0..3 {
        for j in 0..2 {
            assert_eq!(c.at(&[i, j]), a.at(&[i, j]) + b.at(&[i, j]));
        }
    }
}

#[test]
fn ops_respect_offset() {
    let s = arange(&[2, 3]).slice(0, 1);
    let c = &s * 2.0;
    for j in 0..3 {
        assert_eq!(c.at(&[j]), s.at(&[j]) * 2.0);
    }
}

#[test]
#[should_panic]
fn ops_shape_mismatch_panics() {
    let _ = &Tensor::new(&[2, 3]) + &Tensor::new(&[3, 2]);
}

#[test]
fn display_breaks_rows_and_matrices() {
    assert_eq!(
        arange(&[2, 2, 3]).to_string(),
        "0 1 2\n3 4 5\n\n6 7 8\n9 10 11"
    );
    assert_eq!(arange(&[2, 3]).transpose().to_string(), "0 3\n1 4\n2 5");
    assert_eq!(arange(&[3]).to_string(), "0 1 2");
}
