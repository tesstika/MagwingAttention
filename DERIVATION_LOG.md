# Derivation log

## 2026-12-30 · v0.1 · dense, SM 8.9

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

## 2026-12-30 · v0.1.1 · SM 8.9, both dtypes and all five widths

Algorithm inputs remain the two papers above. Instruction semantics follow
NVIDIA [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/),
the sections on asynchronous copies, commit and wait groups, matrix loads,
m16n8k16 fragments and ex2, and the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
on block synchronization and shared-memory banks. The adapter uses the
installed stable Torch headers and Python limited API. No other attention
implementation, tuning table or build recipe was used.

### Arithmetic and partition

For a score x, exp(x) equals 2 raised to x log2(e). Multiply the scale once
by log2(e) and keep the running maximum in those units. Apply ex2.approx
to nonpositive differences for both the prior-state correction and the
new weights. This changes rounding and representable range. The finite
intermediate assumption includes the converted scale. The denominator
accumulates the FP32 weights. Only the value product rounds them once to
the input format, removing the second product for the residual. The output
accumulator and rescaling stay FP32.

Each lane keeps D/4 packed query words and D/2 FP32 numerator elements.
Each four-lane subgroup owns two rows. A 16×16 untransposed matrix load
delivers two K operands by pairing registers (0,2) and (1,3). Transposed
loads from V yield pairs (0,1) and (2,3). Their output columns line up
with the same accumulator ownership. The 16-feature granularity exactly
covers every supported width.

### Overlap and bank addressing

Preload the first tile. Before computing a tile, commit the next tile into
the other buffer. Wait for all but the newest group, then join the CTA so
all warps can consume the current buffer. An empty commit at the end drains
the last real copy. The second barrier protects prior readers before buffer
reuse. A zero source size zero-fills an invalid 16-byte segment and its
logit is independently masked. No fully absent tile is read.

Index each row in aligned 16-byte segments. Let w = D/8 segments and let
p be the largest power of two dividing w, capped at eight. XOR the segment
index with floor(row / (8/p)) modulo p. This stays in bounds because w
is a multiple of p. For rows 0 through 7, row times w traverses the 8/p
possible higher bank groups, and the XOR selects a different low group on
each wrap. Thus any fixed segment in eight consecutive matrix rows maps
to eight distinct groups of four banks. Both physical tensor layouts are
converted by the same strided copies. This is a mapping argument, not a
measurement of hardware replay counters.

### Tuning and validation

Compared 64 and 128 query rows and 16, 32 and 64 key rows in small local
probes with generated tensors. Kept four warps, 64 query rows, 32 keys
except 64 keys for width 80. For D=128 the narrower key variant limits
copy-loop unrolling to reduce live address temporaries, using four blocks
as the launch bound. It reached 128 registers without spills on the tested
compiler. The 32-key default had better elapsed times with three blocks.
No global fast-math flag is used. Retain the same fixture seeds and error
limits as v0.1. Check assembly for async copies, waits, matrix loads,
base-two exponential and FP32-accumulating half and bfloat tensor products.
The extension is tested with fake tensors, changing-shape compilation,
nondefault streams and alternating graph inputs. Independent review remains
pending.


## 2026-12-30 · v0.2 · E4M3 Q/K experiment

The tiling and online recurrence follow the earlier entries. We used the
key-smoothing observation in [SageAttention](https://arxiv.org/abs/2410.02367),
and NVIDIA's [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
sections on cvt, m16n8k32 fragment distribution, mma.sync and cp.async.
Synchronization and stream ordering follow the
[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/).
No external attention code, tuning data, build or test templates were used.

For each head, subtract the mean of the valid keys in each channel. For a
fixed query the score shift is the same dot product with the mean in
every column. A common shift cancels between numerator and denominator
before rounding. No analogous query subtraction is made. Quantization
breaks this exact invariance, particularly around competing maxima.

Split the per-channel sum into 32 disjoint row progressions and reduce
in FP32. A block then holds one complete query or key tile across a
maximum reduction. Its dequantization scale is the absolute maximum
divided by 448, or one for a zero block. Keep a positive subnormal floor
when division underflows. Use finite-saturating nearest E4M3 conversion.
Rows beyond the tile contribute zero and internal D=80 padding contributes
16 zero bytes per row. Padding never enters the mean. Retain one scale per
64 query rows and one per key tile. Separate workspace regions start on
256-byte boundaries, with no external sequence padding requirement.

Four adjacent bytes fit one lane word. Each quadruple of lanes covers
16 features, so the existing 16-bit matrix load geometry can address
packed keys at half the padded width. A 32-feature reduction gives two
16-feature halves in the same row ownership as before. FP16 partial
sums are unsafe because even 448 squared is 200704. The m16n8k32 score
product accumulates to FP32 and applies both scales and the base-two
attention factor before normalization. V, probability conversion and
FP32 output accumulation retain the dense scheme.

Validation compares packed bytes, block scales, zero padding and key means
against independent tensor calculations. The grid also compares the final
answer to unfused FP32 attention on original inputs. Large changes of
winner for peaked logits, among other failures, disqualified automatic
use. Do not infer model quality from a fast synthetic cell.
