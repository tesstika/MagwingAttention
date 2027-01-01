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

## 2026-12-30 · v0.2.1 and v0.3

The implementation baseline is this project's v0.2. The preceding
online recurrence, key translation identity, CUDA Programming Guide and
PTX ISA references still apply. No external attention implementation,
test, template or tuning table was consulted.

### Finer scaling

For each query i, a warp computes s_i = max_c |q_ic| / 448. For each
group of up to 16 valid centered keys, combine the 16 warp maxima to
obtain t_j in the same units. Keep the prior zero and subnormal rules.
The m16n8k32 fragment assigns two query rows eight rows apart to each
lane. Two adjacent eight-column results share a K scale. Apply
s_i t_j scale log2(e) to each FP32 score before selecting the maximum.
The dense path has no scale arrays. The additional resolution does not
remove mantissa rounding or winner changes at high logit scales.

### Persistent storage

For input [B,L,H,D] map (b,l,h,c) to ((b H + h) L + l) D + c, copying
16-byte segments. This is the identity for physical [B,H,L,D]. Dense
staging performs the XOR permutation on entry to shared memory as usual.
For approximate scores, the key mean and packed keys depend only on K
and the representation. Partition aligned storage into means, key bytes,
key scales and canonical V. Only packed queries and their scales remain
in per-run scratch. Moving the producer to a preceding stream operation
requires the caller to enforce a happens-before edge and retain storage.

### Normalization and rotations

The pinned RMS formula and two-dimensional rotation in the API are the
starting identities. Pair enumeration covers the prefix exactly once
and adjacent pairs cover the even remainder. Sum both squares per lane,
reduce across the warp, normalize the full row, multiply gamma and then
apply the supplied 2 by 2 rotation to prefix pairs. Dense Q uses shared
space before the pipeline starts. Dense K transforms loaded rows in place,
so each query block repeats that work. Both operands round once to the
input type before dense MMA. The E4M3 path recomputes the transformed
key both during the mean pass and while subtracting that mean in packing.
Neither path writes an intermediate normalized or rotated Q/K tensor to
global memory. This trades compute for memory traffic and requires timing.

### Targets

Only SM 8.9 was physically tested. Compile the E4M3 conversion and score
instruction only from SM 8.9 upward. Validate the runtime device and
compiled image before returning a plan. The SM 12.0 compile reported
eight spill bytes per direction for D=128 dense with a three-block
minimum. A two-block minimum removes these spills. SM 8.0, 8.6 and 12.0
remain compile-only.

## 2026-12-31 · v0.4 · signed dot products and packed values

The starting point is the v0.3 code in this repository. The mathematical
inputs are the online softmax recurrence above, translation invariance,
and the row sum of a normalized softmax. Instruction and register layout
references are NVIDIA's [PTX ISA, matrix fragments for m16n8k32](https://docs.nvidia.com/cuda/parallel-thread-execution/#matrix-fragments-for-mma-m16n8k32),
[mma](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma),
[cvt](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt)
and [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/).
No third-party attention source, binary, template or tuning data was used.

For each Q row and each independently centered K row take the maximum
absolute channel magnitude M. Use M/127 for positive M, with a smallest
positive float floor, and one for zero. Divide, round to nearest even and
clip to the signed symmetric range. Pad the head width to a multiple of
32 with zeros. Each four-byte register now carries four signed channels.
The signed m16n8k32 operation sums products in int32. Even the D=160
worst case is 160 × 127² = 2,580,640, so conversion to FP32 is exact.
Multiply each score by its row and column scales and the base-two attention
factor. Both query rows in each lane have independent scales, as do
adjacent score columns. Algorithm 3 keeps the previous value product.

For algorithm 4, let vbar be the valid-row mean of each value channel.
The maximum centered magnitude is the larger distance of either endpoint
from vbar. Reduce sum, minimum and maximum together. Store centered V
using that magnitude divided by 448, again with a zero-channel unity
scale. Store 32 adjacent keys per channel, padding the last tile with
zero bytes. Four lanes read the two 16-byte halves directly into the
column operand registers. The first implementation staged these bytes
through shared memory and failed repeatability checks on long sequences.
The direct loads passed the same repeated-call probe.

In the online recurrence the weights exp2(score − running maximum) lie
in [0,1]. Convert them after multiplication by 448. A lane has two
adjacent probabilities from each eight-key fragment. Two four-lane
shuffles select the two pairs needed to assemble one consecutive four-key
register. Accumulate the resulting E4M3 matrix product in FP32, applying
the online peak correction to the running numerator. The channel scale
and 1/448 are constant over the entire reduction, so their multiplication
can follow the last tile. Divide by the unrounded FP32 mass and restore
vbar once. The identity before rounding follows from the normalized
weights summing to one. Quantizing the probabilities changes their sum,
so the approximation still needs a separate quality test.

## 2026-12-31 · v0.5 · bounded inner sums and two shared stages

The design uses our v0.4 recurrence, the NVIDIA [PTX matrix operand
layouts](https://docs.nvidia.com/cuda/parallel-thread-execution/#matrix-fragments-for-mma-m16n8k32),
[matrix multiply and accumulate](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma),
[asynchronous copies](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async),
[CTA barriers](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar)
and [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/).
Kernel design and tuning used only first-party code and measurements.

A 32-term dot product with nonnegative weights bounded by p and centered
values bounded by 448 has absolute sum at most 32 × p × 448. Choose
p = 448 / 128 = 3.5. Both endpoints are exactly representable in E4M3.
The maximum tile weight of one maps to 3.5 and rounding a smaller weight
cannot cross that endpoint. The absolute bound 50,176 is below 65,504,
even allowing 32 half-precision rounding errors of 32 units each (51,200).
A factor of 224 would already overflow a single product. Every k32
instruction starts at zero, including both halves of a 64-key tile.
Promote its two packed half pairs to four floats before adding to the
rescaled FP32 numerator. The denominator uses unrounded weights.
Apply the per-channel V scale divided by 3.5 after normalization and add
the channel mean. For V=0 the scale is one, the mean and all products are
zero, and valid rows have positive mass. Small E4M3 probabilities can
underflow. Extreme BF16 values must still obey the FP32 range contract.

Lane t within a four-lane group has key pairs at 2t and 8+2t in each
16-key run. Concatenate those pairs directly as a packed word. Arrange
V's reduction axis in the same order during preparation. This is a common
permutation of both dot-product inputs. A padded shared transpose permits
16-byte stores. Q and K are quantized by independent 8- or 16-lane groups
for D=64 or 128 with 128-bit input loads. Sixteen adjacent channels share
a statistics block. K means and V statistics use separate blocks of one
grid in algorithm 4. All four lanes see the same correction factor, so
their mass sums can be combined once after the last tile. Per-key scales
are loaded in pairs for complete tiles. A ragged tail uses the masked path.

For each signed stage, K occupies the first N × padded D bytes. V follows
in 16-bit rows or in disjoint 32-key stripes of D × 32 bytes. Within a
packed stripe each channel has two 16-byte segments. XOR the segment
index by bit 2 of the channel. The channel number modulo four selects
one of four segment pairs. The XOR distinguishes channels four apart,
so a group of eight rows covers all 32 banks for each matrix load.
This is a property of the map. No hardware counters were collected.

Prime one group. Before reading a stage, submit the next group into the
other stage, commit even on the last iteration, wait for at most one
outstanding group and synchronize the CTA. A second CTA barrier after
the last read must precede reuse. In development the packed path showed
one barrier in Ada machine code and repeated calls disagreed despite
identical scratch. Putting an explicit counted barrier inside that branch
produced both barriers. All 128 threads participate. The resource test
checks for this instruction and the repeat test checks bitwise outputs.
The four-warp tile was retained after probing an eight-warp layout and
a tighter D=128 register budget that spilled.

## 0.5.1 · Preparing signed scores

The starting point was the preceding implementation and a per-launch
profile of its preparation kernels. The arithmetic order of a channel
sum is observable after rounding to INT8. For each channel, keep 32
independent sums over rows r, r+32, … for r in [0,32). Assign adjacent
eight-channel vectors of two or four rows to a warp. A second kernel
combines these sums by the same descending powers of two as before.
This keeps every addition in its original order, including for V.
Combine minima and maxima alongside the V sum. Subtract the final mean
from the two extrema to find the largest absolute centered value.
The maximum temporary footprint is 4 × 32 × D floats per head, or
512 × D bytes. Once the second kernel finishes, stream order permits
the K packer to overwrite these bytes. We select this path for complete
32-row groups at lengths of at least 1024 and widths 64 and 128.

Each V input vector holds eight adjacent elements. A 32-row shared
tile stores the converted bytes four per word with one extra word of
pitch. A pair of threads gathers each channel's two 16-byte segments
in the existing MMA order. Adjacent K lanes exchange eight-byte results
so the even lane can store one aligned 16-byte vector. All lanes in a
pair belong to the same row and are valid together.

For signed 64-key tiles, four lanes cover a query row, each holding
four elements of every 16-channel group. Reduce the absolute maximum
across the four lanes, then round and saturate directly into the IMMA
fragment. The 32-key D=128 algorithm 3 variant retains separate Q
packing because inline conversion slowed the complete operation.

For full algorithm 4 tiles the iteration order differs from 0.5.
Prime stage zero. Load the current K scales, wait for the committed
copies and rendezvous all 128 threads. Only then issue the next copies
into the opposite stage and commit them before processing the current
tile. The next rendezvous orders every read before any subsequent
overwrite of its stage. The initial wait covers the prime and the final
iteration issues no data copies. Tail handling retains the two-barrier
schedule. The resource test distinguishes both schedules in machine code.
The relevant NVIDIA PTX ISA sections are
[asynchronous copies](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async),
[CTA barriers](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar)
and [warp shuffles](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-shfl-sync).
# v0.6 clean-room sparse and deferred reference extension

For scores x in base-two units, keep R=sum(exp2(x-m_ref)*V) and
Z=sum(exp2(x-m_ref)). A threshold-delayed update leaves m_ref fixed while
the tile maximum is at most m_ref+tau. If a commit is necessary, multiply
both R and Z by exp2(m_ref-m_new) before changing m_ref. The ratio R/Z is
unchanged. Output is R/Z and natural-log LSE is m_ref*ln(2)+ln(Z).
The largest score seen need not be stored separately: while deferred, the
old maximum is already within the threshold; a new tile can only trigger
a crossing if its own maximum crosses it. Initial negative-infinite reference
always commits on the first finite tile. Finite logits are the input contract.

Logical sparse blocks are 64x64. An immutable CSR list selects two physical
32-key tiles for each selected block, without changing query-row ownership,
warp reductions or per-tile MMA arithmetic. Unselected blocks are never read.
An empty CSR row executes no staging or score loop, and zero-initialized R,Z
produce exact zero output with explicitly negative-infinite LSE. A partial
final physical tile zero-fills staged input and masks invalid scores before
the exponentiation. CPU validation accepts unique monotone columns only.
The cost schedule is an immutable permutation of complete CTAs, sorted by
selected logical block count, with deterministic flattened-index tie breaking.
It uses no mutable counter and cannot carry state between graph replays.

# v0.7 wide heads and paired rotation

Each of 128 threads owns 64 × 256 / 128 = 128 FP32 output elements.
Two buffers of uncompressed K and V at N=16 need 32 KiB. At N=32,
byte K plus 16-bit V needs 48 KiB, and byte K plus byte V needs
32 KiB. Use zero-initialized FP32 accumulators for 32-key E4M3
MMA partials and a separate FP32 addition to the running numerator.
Feeding the running sum back through MMA left nonzero residuals for
exactly opposing, equal-weight value tiles. The CTA waits for the current
stage and joins all readers before refilling the alternate stage.
For nonempty partial tiles, a masked INT8 lane may read the last
valid key scale. The invalid score is replaced with negative infinity
before exponentiation. The transposed V pack writes zero on padded rows.

The independent experiment is motivated by the rotation idea in
[TurboQuant, arXiv 2504.19874](https://arxiv.org/abs/2504.19874).
For a power-of-two width d, form the Sylvester matrix H by starting
with [1] and recursively stacking [H,H] over [H,-H]. The orthogonal
matrix R = diag(s) H / sqrt(d) uses independent seeded signs s.
The prequantization score is (Q R)(K R)^T = Q K^T. Centering keys
commutes with R, and the centering term is constant across keys in
each query row. Apply both transforms after positional encoding
because the model's positional operators need not commute with R.
The finite-precision rotation and quantizer each introduce errors,
which are measured separately. No third-party implementation is used.

# v0.7.1 fused score conditioning

For width D, let B be the largest power of two dividing D. Apply the
same block diagonal signed Sylvester transform to both post-position
inputs. The mask is the first D signs of the independent seed-704
experiment. Each lane transforms its four or eight adjacent channels,
then XOR exchanges complete the B-point butterflies. Extra lanes and
padded score channels are zero and occupy complete independent groups.
The signed inputs and butterfly sums stay in FP32. Transforming centered
keys is equivalent in real arithmetic to centering transformed keys.

Let x denote one unnormalized transformed row and s=max(abs(x))/127.
The integer vector z=round(x/s) does not depend on the omitted factor
1/sqrt(B). Fold that factor into the stored dequantization scale for
each operand, so the pair contributes the correct factor 1/B. Use a
unit scale and zero codes for a zero row. With fixed codes the positive
scalar minimizing squared reconstruction error is dot(x,z)/dot(z,z).
Compute the ratio from bounded x/s and z, then multiply by s and apply
normalization. A smaller row residual need not reduce logit error or
preserve an image. The unrotated fit and the rotation without fitting
are separate controls. No transform is applied to V or to padding in
the original attention sequence. The new packers reuse the existing
ordinary signed ABI, INT32 score kernel and 16-bit V path.

## 0.8 · SM89 ordinary forward

A projection may occupy only H times D channels of a larger row S.
An aligned view spans (B times L minus one) times S plus H times D
elements. The offset check must cover the holes, while the persistent KV
format always contains compact rows. Width 40 uses three 16-channel MMA
steps. Zero-fill the last eight channels during asynchronous staging,
load no padded query elements, and suppress the last output pair group.

For dense v2, four lanes can accumulate their own softmax denominators
until normalization because their row maximum and rescaling factor agree.
For wide tiles skip numerator rescaling when the whole warp has unit gain.
At width 128 in unequal-length FP16 attention, let p0 be the rounded
probability and p1 the rounded difference p minus p0. The sum of the
two products p0 V and p1 V retains more probability precision. Both
accumulate directly in FP32. An FP16 local sum failed the error test.

For fused RHT choose key rows floor((2i+1)L/32) for i in [0,16).
Their average c is shared mathematically across all tiles, including
short sequences where rows repeat. Each CTA recomputes c from these
samples, trading extra cache reads for eliminating global statistics
and synchronization. Subtracting c shifts each unrounded logit in row
q by the same scalar q dot c times the attention scale. Softmax removes
that translation. Quantization still depends on c, so the approximation
must be evaluated after rounding. Apply the same signed Sylvester transform
and peak rule as algorithm 5. Reuse shared storage for query codes until
each warp owns its register fragments. Two block barriers isolate this
transfer from the first asynchronous K/V copy. The only global temporary
is packed K plus one FP32 scale per key, with independent 256-byte alignment.
