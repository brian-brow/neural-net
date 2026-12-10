# neural-net

An educational, from-scratch PyTorch-style tensor and ML library in Rust, built up to training CNNs and a GPT. `cpp/` is the previous C++ version, kept as reference; it has its own AGENTS.md.

## Commands

- Test: `cargo test`
- One test: `cargo test <name>` (substring match, e.g. `cargo test matmul`)
- Lint: `cargo clippy --all-targets`
- Format check: `cargo fmt --check`

Before calling work done, all three pass and the build is warning-clean.

## Conventions

- Only `src/tensor/` touches `Tensor`'s raw `data`, `strides`, `offset`.
- Ops take `&Tensor` and return a new `Tensor`; they never mutate their inputs.
- No dependencies beyond std for core features.

## Testing

- Any op that walks elements gets a test with a non-contiguous input (a transpose or offset slice). Contiguous-only tests miss stride bugs.
- Performance is only measured in `--release`. `cargo test` is unoptimized.

## Gotchas

- `clone()` shares the buffer (copy-on-write). Writing to a view never reaches its parent; `contiguous()` is the packed copy. See `docs/decisions.md`.
- `t.shape` is the raw 8-slot array; `t.shape()` is the real dims. Same for `strides`. Passing the field where a slice is expected compiles.
- `*` on two tensors is elementwise. Matrix multiply is `ops::matmul`.
- Shape math is `usize`: `ndim - 2` on a 1D panics in debug and wraps in release. Check before subtracting.
