# tensor/ TODO

## mod.rs — storage
- [x] `row_major_strides(shape, ndim)` — free fn; loop with `(0..ndim).rev()`
- [x] `is_row_major(shape, strides, ndim)` — free fn; keep the `shape[d] != 1` guard
- [x] `from_parts(data, shape, strides, ndim, offset)` — computes numel + contiguous, ends in `Self { .. }`
- [x] `new(shape)`
  - [x] assert 1..=MAX_DIMS dims
  - [x] copy slice into fixed array
  - [x] strides = `row_major_strides`
  - [x] numel = product of used dims
  - [x] `Arc::new(vec![0.0; numel])`
  - [x] return `Self::from_parts(.., 0)`
- [x] accessors: `shape()`, `strides()` (return slices), `ndim()`, `numel()`, `offset()`, `is_contiguous()`
- [x] `address_of(n)` — private, contiguous fast path is `offset + n`
- [x] `at(&[usize])` — assert idx len == ndim and each idx < shape
- [x] `set_at(&[usize], v)` — same asserts; write via `Arc::make_mut`

## mod.rs — tests
- [x] strides + numel for a 3D shape
- [x] new tensor is all zeros
- [x] `set_at` then `at` round trip
- [x] out-of-range index panics (`#[should_panic]`)
- [x] copy-on-write: clone, `set_at` on clone, original unchanged

## Next
- [x] views: `slice`, `transpose` via `from_parts`
