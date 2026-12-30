# Derivation log

## 2026-12-30 · dense, SM 8.9

This covers the ten specializations of `kernels/dense.cu` for widths
64, 80, 96, 128 and 160 with binary16 and bfloat16 storage. The sources
for the algorithm and device instructions are

* Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135),
  sections 2–3, for on-chip tiling and normalizing a softmax in pieces.
* Dao, [FlashAttention-2](https://arxiv.org/abs/2307.08691),
  section 3, for delaying division and assigning different query rows to warps.
* NVIDIA [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/),
  the matrix fragment maps for `mma.m16n8k16`, `mma.sync` and the
  transposed `ldmatrix` instruction.
* NVIDIA [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/),
  thread blocks, shared memory, warp shuffles, barriers, execution streams
  and capture.

### Derivation

For one row let s be the scaled inner products. After any nonempty prefix
of keys, choose m as the largest score in the prefix. Let l be the sum of
exp(s − m), and let u be the sum of those weights times the matching
value vectors. Changing the origin to a larger M multiplies both sums by
exp(m − M). For each new tile choose M as the greater of m and the new
tile maximum, rescale both sums, then add the new terms evaluated at M.
Initialize both sums to zero and m to negative infinity. Divide u by l
once after processing the last tile. This identity holds in real
arithmetic. The implementation uses FP32 accumulation and rounding.

Four warps own 64 rows. A four-lane subgroup owns two rows eight positions
apart and a pair of columns per eight-column fragment. We chose 32 keys
per iteration so that two 16-key products suffice for each value fragment
before accounting for precision. A 128-bit copy transfers eight elements.
We added eight elements of padding to each shared row. All supported
widths divide into 16-feature products exactly. Entirely absent tiles
are skipped by the loop bound. For partial tiles substitute zeros on
invalid loads and negative infinity for invalid key logits. Unused query
rows participate in every barrier and never store.

Compute probabilities in FP32. For the value product decompose each weight
into its nearest input-format value and the rounded residual after that
subtraction. Apply two matrix products to the FP32 numerator. The denominator
uses the original FP32 weight. This costs a second product and does not
give exact FP32 multiplication. Finite, representable inputs and intermediate
ranges are assumed. No fast-math switch or clipping is used.

### Original validation

The generator uses independent rounded random tensors and synthetic stress
patterns. A separate unfused matrix product, softmax and value product
provide a query-sliced reference. The negative tests construct malformed
descriptors and check unchanged output sentinels. An early one-key identity
probe revealed that an inline assembly load could move ahead of the shared
stores. The transposed load now uses volatile assembly and a memory clobber.
Recheck tails, capture and disassembly when changing shared-memory access.

All code, test cases, build rules and layout choices were authored for this
project. No external attention implementation, template, test suite, tuning
table or build recipe was consulted or ported. Stock SDPA is invoked through
its public API for controls and fallback only. Future changes should record
their sources, numerical assumptions, fixture design and review status here.
Independent review remains pending.
