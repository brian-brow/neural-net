# Decisions

## Tensor copies are copy-on-write; views are read-only

**Status:** Accepted

`Tensor` derives `Clone`, which shares the `Arc` buffer. `set_at` goes through
`Arc::make_mut`, so writing to a tensor whose buffer is shared copies the whole
buffer first. A clone keeps the strides and offset it was cloned with.

Why:

- Copies cost nothing until written, and most are never written.
- Writing to a view never reaches the parent. This enforces "ops never mutate
  their inputs", which the autograd tape depends on.
- Aliased writes would need interior mutability (`RefCell` or raw cells) on the
  buffer, which works against the borrow checker for a pattern nothing on the
  roadmap needs.

This is a change from the C++ version. There, copies were deep and packed, and
views aliased their parent for writes.

Consequences:

- `contiguous()` is the C++ copy: packed, row-major, offset 0.
- A clone of a small view keeps the whole parent buffer alive. A write to it
  copies the whole parent buffer, not just the view's elements.
- Partial writes into a tensor (stacking rows, scatter-into-zeros for `slice`
  backward) build a fresh `Vec` or index into the owner. They cannot write
  through `slice(...)`.
