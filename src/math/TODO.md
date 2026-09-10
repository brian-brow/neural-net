# Tensor TODO

Roadmap lives in `AGENTS.md`. Step 1 (batch-leading layout) is done — activations
are `(N, features)`, weights `(in, out)`, and N is currently pinned at 1.
**Step 2 is the `Batching` section below.**

## State
- [x] `offset` member, applied in `at` / `setAt`
- [x] `contiguous` flag

## Views
- [x] `transpose()` — last two dims
- [ ] `permute(const std::vector<int>&)`
- [ ] `reshape(const std::vector<int>&)` — becomes load-bearing at CNN (conv output
      feeding a linear layer); needs a copy fallback when non-contiguous
- [x] `slice(int dim, int index)`
- [ ] `narrow(int dim, int start, int len)` — range, keeps rank

## Non-contiguous correctness
- [x] `print` walks logically via `offset` + `strides`
- [x] `zero`, `randomize`, `operator+`, `operator-`, `operator*` go through `addressOf`
- [x] contiguous fast path, strided walk otherwise (both inside `addressOf`)

## Batching — roadmap step 2

Broadcasting and reduce-sum are one feature: the backward of a broadcast is a sum
over the dims that were broadcast. Do not land one without the other.

### Broadcasting
- [x] shape compatibility: align right, each dim must match or be 1 — batch dims in `matmul` only
- [ ] extract that rule out of `matmul` so the elementwise ops can share it
- [ ] `+`, `-`, `*` walk the *output's* numel and map back per operand — currently
      each walks its own `addressOf(n)`, which only works at identical shapes
- [ ] replace `assert(shapes == other.shapes)` in `+`, `-`, `*`

### Reduction
- [ ] `TensorOps::sum(t, dim, keepdim)` — same lane walk as `softmax`
- [ ] it is also the backward of broadcast, so autograd will want it anyway

### Building a batch
- [ ] `MnistSet` holds separate `(1, 784)` tensors with no way to stack them.
      Either `TensorOps::stack(const std::vector<Tensor>&, int dim)` or pre-batch
      the whole split at load time

### Layer — exactly two lines change
- [ ] `+ b`: `(N,out) + (1,out)` needs the broadcast
- [ ] `db`: `errOutput` is `(N,out)` but `db` is `(1,out)` — needs sum over dim 0

`dW = matmul(ak.transpose(), errOutput)` already contracts the batch: `(in,N)` ×
`(N,out)` → `(in,out)`. Same total as accumulating N outer products, so
`applyGradients`' divide-by-count still balances. `softmax(z, ndim-1)` is already
per-row. Nothing else in `Layer` moves.

### Losses and metrics
- [ ] the four `NetworkOps` functions assert `d[0] == 1`; they need to reduce over
      the batch (mean) instead
- [ ] `crossEntropyPrime` stays `a - y` elementwise — check whether it should
      scale by `1/N` or leave that to `applyGradients`
- [ ] `Metrics::evaluate` / `argmax` — per-sample over a batched output

### Train loop
- [ ] one forward/backward per batch instead of per sample; `net.zero()` timing
      moves with it

## TensorOps
- [x] `matmul` — last two dims are the matrix, everything left is batch
- [x] mismatched batch rank, right-aligned, broadcast dims get stride 0
- [x] 1D operands — promote to `(1,K)` / `(K,1)` then squeeze
- [x] `ikj` loop order — 10x at 1024, but assumes `bs1 == 1`
- [ ] transposed right operand defeats `ikj` — pick order from `bs1`, or pack `B`

## Access for TensorOps
- [x] `getNumel()`
- [x] `getStrides()`
- [x] `getOffset()`
- [x] raw buffer access or `friend` — `friend struct TensorOps`

## Types
- [x] `numel` to `int64_t`
- [x] `offset` to `int64_t`
- [x] `at` / `setAt` accumulate into `int64_t`, not `int`

## Copy semantics
- [x] copy ctor / copy assign deep, land contiguous at offset 0
- [x] move ctor / move assign defaulted — a user copy ctor suppresses them
- [x] `clone()` — not needed, the copy constructor is it

## Validation
- [ ] assert `address.size() == ndim`
- [ ] assert `address[j] < shapes[j]`
