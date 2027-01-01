# MagwingAttention 0.8.1

MagwingAttention is an experimental, source-only library for non-causal
attention during inference on Windows x64 and NVIDIA GPUs. Build the
[CUDA core](#build) on its own or add the [PyTorch bridge](#optional-pytorch-bridge).
The core accepts FP16 or BF16 tensors and has no Python or Torch dependency.
Only SM 8.9 has been tested on hardware.

The project aims to make attention experiments easy to compare. The C API
exposes plan creation, scratch space and stream ownership. The Torch adapter
reports which implementation it selected. The caller decides which results
are acceptable for each workload. No speedup or model-quality guarantee is implied.

## Choosing an attention path

Start with the model's usual implementation. Keep the same inputs, scale,
mask and precision when comparing a candidate. For ordinary dense attention,
**exact** means every query attends to every key without extra Q/K or V
quantization. Floating-point rounding and reduction order can still change
the result, even between two exact implementations.

| Goal | Start with | What to check |
|---|---|---|
| Preserve the existing model behavior | Stock PyTorch scaled dot product attention (SDPA) or the model's own backend | Keep the original masking, causal, dropout and grouped-query semantics. |
| Evaluate exact dense attention | `MW_DENSE` (1), the native default | Compare with stock SDPA and a small high-precision reference. |
| Compare another exact reduction order | `MW_DENSE_V2` (8) | Use ordinary forward calls. Both dense plans require zero scratch. |
| Study quantization | E4M3 (2), INT8 variants (3–7) or fused RHT (9) | Opt in per experiment. The original 2–4 paths failed their unquantized numerical gates. Evaluate each newer variant separately. |
| Apply a real block mask | [Block-sparse prototype](#additive-block-sparse-prototype) | Supply the model's actual mask. Dropping additional blocks changes the computation. |

For example, after setting up the bridge, compare a supported unmasked
inference call with dense v2. Use the same device, dtype and layout for
`q`, `k` and `v`. The route tells you whether a native plan ran.

```python
import torch
import magwing_attn as mw

with torch.inference_mode():
    q, k, v = torch.randn(3, 1, 8, 77, 64, device="cuda", dtype=torch.float16)
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    candidate, route = mw.sdpa(q, k, v, algorithm=8)
    print(route, (candidate.float() - reference.float()).abs().max().item())
torch.cuda.synchronize()
mw.close()
```

A route beginning with `stock/` means the adapter fell back before launching
the native kernel. Exclude such calls from native timing results. Never retry
a failed launch in place. Follow the [bridge lifetime rules](#optional-pytorch-bridge)
when closing the library. Check more than one shape, including unequal lengths
and partial tiles. Measure end-to-end latency and compare downstream outputs
before changing a model's default. A single tensor error cannot establish
that a generated image will be unchanged.

## Experimental version history

| Source tag | What changed |
|---|---|
| v0.7.0 | Added [256-wide heads](#wide-heads) for algorithms 1–4 and a separate signed Hadamard rotation experiment. |
| v0.7.1 | Added [signed Q/K packing](#experimental-signed-qk-packing) with matched rotations, fitted row scales or both. The CPU study tests the math independently of CUDA. |
| v0.8.0 | Added dense v2, width 40 for plans 1 and 8, padded BLHD views and a two-launch fused randomized Hadamard transform (RHT) path. |
| v0.8.1 | Added MSVC path remapping, a portable build helper and [release checks](#release-checks). |

The [derivation log](DERIVATION_LOG.md) explains the arithmetic and its
assumptions. All four tags are experimental source snapshots.

## New ordinary forward plans

| ID | Name | Width | Workspace |
|---|---|---|---|
| 8 | MW_DENSE_V2 | 40, 64, 80, 96, 128, 160, 256 | Zero |
| 9 | MW_FUSED_RHT | 64, 128, 256 | Packed K and one FP32 scale per key row |

Algorithm 8 uses FP16 or BF16 operands with FP32 accumulation for QK
and PV and FP32 online softmax statistics. For FP16 cross attention with unequal
lengths at width 128, it adds a second PV product with the residual
after rounding the probabilities. Algorithm 1 also accepts width 40.
Existing width selections for algorithms 1–7 retain their earlier math.

Algorithm 9 fuses the signed transform and INT8 packing of Q into the
score kernel. The other launch centers and transforms K and packs its
codes and scales. Every key tile uses the same 16 sampled rows as a
common center. This differs from the full mean in algorithm 5. V stays
in input precision. Use the same finite intermediate constraints as
algorithm 5. This path requires SM 8.9 or newer among the compiled targets.
Both new plans are ordinary forward only. Probe the plan on older ABI
v1 libraries and fall back before enqueue. Never retry a failed launch.

Run `python -B tests/phase08.py` with the adapter environment below.
In a fresh process, set `MW_DLL` to a v0.7.1 core and pass
`--old-core` to check fallback.

## Experimental signed Q/K packing

The ordinary forward API also accepts three experimental algorithm IDs.
None changes the original algorithms or selects its own model policy.

| ID | Name | Q/K preconditioning | Row scale |
|---|---|---|---|
| 5 | MW_INT8_RHT | Matched signed Sylvester blocks | Peak / 127 |
| 6 | MW_INT8_FIT | None | Least squares with fixed codes |
| 7 | MW_INT8_RHT_FIT | Matched signed Sylvester blocks | Least squares with fixed codes |

All three keep V in the input precision. Pass finite FP16 or BF16 tensors
after positional encoding. Use the existing dense width, stride and
alignment constraints. K is centered before transforming. Use inputs
whose FP32 channel sums, butterflies, logits and intermediate products
remain finite. Scale fitting is per row. Widths 80, 96 and 160 use
independent blocks of 16, 32 and 32 channels respectively. All other
supported widths use a single block. Neither prepacked KV nor the
fused rotary entry point supports these algorithms. Masks, GQA,
dropout and causal attention require the stock path. Older DLLs can
reject these IDs during plan creation. Probe before launch.

Run `python -B tests/precision071.py` for the CPU study. Compile
`tests/hadamard_host.cpp` as standalone C++17 for a basis-vector check.
The CUDA packing, recurrence and stream tests are in `quantize.py`,
`int8_math.py` and `adapter.py` under tests. Run `python -B tests/phase071.py`
for FP64 and Flash comparisons across all supported widths, both dtypes,
tails and layouts. To test compatibility, leave the 0.7.1 bridge on
`PYTHONPATH`, point `MW_DLL` at a 0.7.0 core in a separate process and run
the same test with `--old-core`. Unsupported plans must route to stock SDPA.

## Wide heads

D=256 supports algorithms 1–9 with FP16 or BF16 input and output on
SM 8.9. The original C ABI and Torch schemas remain compatible.
Algorithm 1 uses 16 keys per tile. The quantized paths use 32. Algorithm
4 uses an FP32 partial for every 32 E4M3 products and adds each
partial to a separate FP32 running sum at this width. D=256 supports neither fused rotary nor block-sparse
attention. Apply model-specific normalization and positional encoding
before calling the dense operator. The caller must route masking, causal
attention, dropout and unsupported shapes to a compatible backend.

With the Torch build and environment below, run the focused checks
and alternating CUDA event benchmark using these commands.

```powershell
python -B tests/phase07.py
python -B tests/phase07.py 18,2384,256 18,4176,256 24,4608,128
```

The first command compares FP64 attention, forced Flash and both output
layouts. Its relative error bounds are regression tripwires for seeded
Gaussian inputs. They do not establish image fidelity. To study a matched
signed rotation, supply trusted local files containing three post-position
tensors, each of shape [1,1,L,D], to `python -B tests/hadamard07.py`.
This experiment uses a seeded, normalized Sylvester matrix for both Q and
K. It leaves V unchanged and makes no change to dispatch or the ABI.

## Additive block-sparse prototype

Include [magwing_sparse.h](include/magwing_sparse.h). The original 240-byte
descriptor, version and eight export ordinals remain unchanged. The separate
320-byte sparse descriptor accepts host int32 CSR metadata. Logical blocks
are 64 query rows by 64 KV rows, executed as two 64-by-32 physical tiles.
Flatten CSR rows in B,H,query-block order, or set broadcast=1 to share one
query-block CSR across all batches and heads. Each row must contain strictly
ascending or strictly descending unique KV block indices. Partial boundary
blocks are masked. Supported widths are 64,80,128,160 with FP16 or BF16.

Create plans outside capture. Creation validates and copies CSR to owned device
storage; schedule=1 additionally copies a deterministic worklist ordered by
descending row block count. schedule=0 uses the static flattened grid. The
forward call performs no allocation, host synchronization or counter update,
and writes contiguous FP32 LSE in B,H,Lq order. Empty rows write exact zero O
and **negative infinity** LSE. Retain all tensors through stream completion
and plans through graph destruction; destroy on the original device after
joining consumers. No CSR or schedule memory can change during plan lifetime.

The stable Torch operator returns `(output, lse)`:

```python
output, lse = mw.block_sparse_forward(q, k, v, row_ptr, col_idx,
                                     q.size(-1)**-0.5, True, False)
```

CSR tensors must be contiguous **CPU int32** vectors. The bridge caches plans
by descriptor and CSR contents; prewarm the exact operator before capture.
Cache lookup and result allocation are host costs outside native kernel timing.
CUDA Graph replay uses the mask captured by that plan. Changing CPU CSR values
requires resolving a new plan and recapturing the graph.
Call `mw.close()` after graph destruction and stream completion to release plans.
This is explicit masked attention: applying it to a model requires that model's
actual mask. Arbitrarily dropping blocks changes model semantics.

## Lazy-rescaling experiment

`-DMW_LAZY_TAU=-1` is the default and preserves standard online rescaling.
Separate research builds accept thresholds 0,2,4,8 in base-two logit units.
`-DMW_LAZY_WARP=ON` uses a full-warp vote for each MMA row-state slice
(eight row groups, two slices per warp); OFF uses four-lane row groups.
These are build-time research controls, not new meanings for frozen v1 flags.
Reference peak remains unchanged until a threshold crossing, while numerator
and denominator retain the same exponent. First tiles always establish a finite
reference. Positive thresholds change probability rounding and must pass their
own quality gate; mathematical equivalence does not imply bitwise equivalence.
M4 uses probability scale `3.5 / 2**tau`, compensated in the FP32 epilogue,
so 32-product FP16 partials retain the original absolute bound of 50,176.
Lazy rescaling is not enabled in the release build by default.

`tests/phase06.py` contains masked FP32 reference checks, graph tests, torture
patterns and interleaved timing. It accepts a mode and `--output` JSONL path.
The optional `tests/build06.ps1` helper resolves Ninja and Python from PATH.
Use the CMake commands below to build each configuration in a separate directory.

## Build

In an x64 MSVC environment with MSVC 14.53+, CUDA Toolkit 13.5+, CMake 3.28+
and Ninja on PATH, run the following PowerShell commands.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -v
ctest --test-dir build --output-on-failure
.\build\occupancy.exe
.\tests\pe.ps1 -Dll build\magwing_attn.dll
cuobjdump -res-usage build\magwing_attn.dll
cuobjdump -sass build\magwing_attn.dll
python -B tests\resources.py build\magwing_attn.dll
```

Set `-DBUILD_TESTING=OFF` for the core alone. The target uses a static MSVC
CRT, the CUDA shared runtime link library and native SM 8.9 code by default.
For the compile-only matrix use a separate build directory.

```powershell
cmake -S . -B build-multi -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF '-DMW_CUDA_ARCHS=80;86;89;120'
cmake --build build-multi -v
```

The runtime requires a matching native target. SM 8.0, 8.6 and 12.0
are compile-only and unverified on hardware. Plans on Ampere reject
algorithms 2, 4 and 9 with MW_UNSUPPORTED before any kernel launch.
The tested CUDA 13.5.79 link produced only KERNEL32.dll direct imports.
CUDA still requires a compatible runtime and driver on the host. Inspect
each new build and its loaded modules before distribution. No toolkit,
driver, Torch or other binaries are shipped here.

## Native contract

Use [the C header](include/magwing_attn.h) and link the import library.
The four original undecorated cdecl exports use ABI 1.0, encoded as 0x00010000.
Zero-initialize the 240-byte descriptor, set size_bytes, abi_major=1, the
current device ordinal, dtype, algorithm=MW_DENSE, dimensions, all four
strides and a finite scale (normally 1/sqrt(D)). The size can exceed 240
for the same understood prefix. Flags, minor version and reserved fields
must be zero.

All strides are in elements. Q and O have logical shape [B,H,Lq,D], K and
V have [B,H,Lkv,D]. B,H,Lq,Lkv are positive. D is 64, 80, 96, 128, 160 or 256, plus 40 for algorithms 1 and 8.
For each tensor independently use strides (HLD,LD,D,1) for BHLD or
(LS,D,S,1) for transposed BLHD. S is at least HD and divisible by 8.
A sequence stride must be at most floor(INT32_MAX/64). The checked span
includes internal holes through the final element. Static KV storage
is compact regardless of input padding. B and H each fit 65535. The query grid
and signed byte spans must fit their respective limits. Use 16-byte aligned
CUDA addresses with valid storage for the entire tensor. Output must
be disjoint from all inputs. Callers guarantee storage, dtype, current
device and context, stream validity and lifetime. The library checks
metadata on creation and pointer alignment and overlap on run.

Create plans before capture. Algorithms 1 and 8 have zero scratch and require NULL
and 0 for workspace and bytes. Algorithms 2–7 and 9 require caller-owned scratch
as described below. Use one immutable plan from multiple streams
with distinct outputs. The run call enqueues work on the borrowed
stream. It never waits for completion. Check asynchronous errors at your
own fence. Keep all tensors alive through completion, keep plan and code
loaded through graph destruction, then destroy on the originating device.
Do not retry an errored launch in place. See [the C test](tests/native.c).

| Status | Meaning |
|---|---|
| 0 | success, or enqueued for run |
| 1 | descriptor ABI mismatch |
| 2 | invalid argument |
| 3 | unsupported capability |
| 4 | workspace contract violation |
| 5 | initialization failed |
| 6 | launch failed |

Four warps update 64 query rows. Each block stages 16, 32 or 64 keys at a time
in two alternating shared buffers. It never writes a score
matrix to global memory. The base-two online recurrence uses one rounded
probability fragment per value instruction and an FP32 running numerator.
See [derivation and assumptions](DERIVATION_LOG.md). For D=128,
`-DMW_SMALL_D128=ON` selects a 16-key variant with a smaller register
budget. The default 32-key variant was faster in local tuning probes.
Use finite inputs in a range where dot products, scaled logits and
accumulators remain finite. No training, dropout, bias, causal mask, GQA,
packed ragged input or FP8 output is implemented in the DLL.

## Experimental INT8 scores

**Research only. Both signed paths failed the unquantized numerical
gate.** They are explicit opt-ins for ordinary, non-causal inference
through `mw_run_v1` or `mw.op`. Include [magwing_ops.h](include/magwing_ops.h)
for the constants. The original C descriptor and export ordinals are
unchanged. Static K/V and rotary extensions support algorithms 1 and 2
only.

| Algorithm | Scores | Value product | Native targets |
|---|---|---|---|
| 3, MW_INT8 | signed INT8, int32 accumulator | FP16/BF16, FP32 accumulator | 80, 86, 89, 120 |
| 4, MW_INT8_FP8 | signed INT8, int32 accumulator | E4M3, FP32 at D=256, otherwise FP16 partials and FP32 running sum | 89, 120 |

Both quantize Q and centered K with one FP32 scale per row. Algorithm 4
also stores a mean and scale per V channel and packed V in groups of 32
keys. For key lengths divisible by 64 and within the signed 32-bit range,
D=64 uses 64-key tiles on both paths, as does D=128 on algorithm 4.
These variants quantize Q directly in registers and omit its scratch
buffers. At D=64 and 128, key lengths divisible by 32 and at least 1024
use a split reduction in the packed K buffer before writing K.
Other signed paths use 32-key tiles. D=80 pads to 96 for scores only.
At D=256 the split reduction covers all lengths of at least 1024,
including tails. Algorithm 4 at D=256 omits query scratch for key lengths
divisible by 32 within the signed 32-bit range. At smaller widths
algorithm 4 resets the FP16 accumulator after each 32-key partial. Its
packed value layout and probability scale have changed since 0.4. Use finite inputs
with representable FP32 intermediate values. Prewarm the plan and use
the exact byte count from plan creation with a 256-byte-aligned CUDA
allocation per concurrent invocation. The Torch bridge obtains this
scratch from the current stream's allocator. The core only enqueues work.

```powershell
python -B tests\quantize.py
python -B tests\int8_math.py
python -B tests\staging.py
python -B benchmarks\stages.py
python -B tests\grid.py int8.jsonl --int8
python -B tests\grid.py mixed.jsonl --int8-fp8
python -B benchmarks\int8.py > pairs-int8.jsonl
```

The staged math check isolates the specified rounding operations on
binary fractions. The full grid independently evaluates original FP32
attention using the same thresholds as algorithm 2. A nonzero exit
after the summary indicates failed fixtures. Timings use forced Flash,
two identical input sets across paths, and ten alternating 20-call bursts
per arm per slot. Each record includes raw samples and exclusion reasons.
Algorithm 0 labels the Flash control only in the accuracy records.

## Experimental E4M3 scores

**Research only. The E4M3 grid failed its numerical limits.** Keep stock
dispatch for unqualified shapes. Algorithm 1 remains the default. Include
[the extension constants](include/magwing_e4m3.h) and explicitly request
MW_E4M3 (2) to study approximate Q/K multiplication. The original C header
and ABI are unchanged. Its zero-scratch comment applies to MW_DENSE.

For algorithm 2 provide at least the reported number of bytes of CUDA
scratch aligned to 256 bytes. Do not overlap any tensor or another active
call. Missing, undersized, misaligned or overlapping storage returns
MW_WORKSPACE (4) before enqueue. The extension names this status
MW_STATUS_INSUFFICIENT_WORKSPACE. The workspace holds per-channel means,
packed queries, centered keys and FP32 scales per query row and per 16 keys. The current call
overwrites these values on the supplied stream. The ordinary run path repacks
both inputs on each invocation. D=80 uses 96 packed columns. Use
finite inputs with representable centered values, scales, logits and
accumulators. Extreme BF16 inputs can exceed the FP32 intermediate range.

The compiled bridge accepts `mw.select(q,k,v,algorithm=2)` for explicit
experiments. It allocates disjoint, stream-local scratch from the Torch
allocator for each functional invocation, including capture. Prewarm the
same algorithm and shape. A successful launch does not imply a quality
pass. The offline table has no authority to alter application dispatch.

## Optional PyTorch bridge

The C++20 extension uses the CPython 3.10 limited API and the stable
Torch C interface targeted at 2.16. It registers a boxed CUDA operator,
loads the core from a trusted absolute path using restricted DLL search,
and caches plans by the full descriptor including device, scale and strides.
The kernel call runs in C++ on the active Torch stream. Python handles
initialization, capability selection and fake tracing. ctypes remains
available for direct C tests and preallocated benchmarks.

For eager inference followed by a linear projection, the additive
`torch.ops.magwing_attn.sdpa_blhd(q, k, v, scale, algorithm)` operator
accepts the same logical BHLD inputs as `sdpa`, including BLHD storage
views and unequal query and key lengths. It writes contiguous
`[B, Lq, H, D]` output directly. Use `out.flatten(2)` for the projection.
Initialize the bridge first and check supported inputs before calling
this low-level operator. The original `sdpa` output layout, ABI v1
descriptor, core exports and kernel arithmetic are unchanged.

Build with the intended Python interpreter and installed Torch headers.
The bridge links python3.dll, torch_cpu.dll and system/CRT dependencies.
This is a local extension build, with no packaged wheel. Only GIL CPython
3.15.3 and PyTorch 2.16.0+cu135 have been exercised. Point MW_DLL at a
trusted, verified absolute file. Use a single CUDA primary context per device.

```powershell
$python = (Get-Command python).Source
cmake -S . -B build -DMW_TORCH=ON "-DPython3_EXECUTABLE=$python"
cmake --build build -v
.\tests\pe.ps1 -Dll build\magwing_attn.dll -Adapter build\_magwing_attn_torch.pyd
$env:MW_DLL = (Resolve-Path build\magwing_attn.dll).Path
$env:PYTHONPATH = (Resolve-Path adapters\torch).Path + ";" + (Resolve-Path build).Path
python -B tests\adapter.py
python -B tests\compile.py
python -B tests\grid.py grid.jsonl
python -B tests\grid.py dense-v2.jsonl --dense-v2
python -B tests\summary.py grid.jsonl
```

```python
import torch
import magwing_attn as mw

with torch.inference_mode():
    q, k, v = torch.randn(3, 1, 8, 77, 64, device="cuda", dtype=torch.float16)
    y, route = mw.sdpa(q, k, v)
    print(route, y.shape)
torch.cuda.synchronize()
mw.close()
```

For compiled calls select once outside tracing using
`fn, route = mw.select(q,k,v)` and pass `fn` to `torch.compile`. Reselect when the
policy, device, width, scale, layout or optional arguments change.
Unsupported front-end requests forward the original arguments to stock
SDPA with a reason label. The low-level registered operator
`magwing_attn::sdpa(Tensor q, Tensor k, Tensor v, float scale, int algorithm) -> Tensor`
is inference-only and returns fresh contiguous BHLD. Prewarm the same
descriptor on a side stream before graph capture. Join producers explicitly
and retain input/output storage. The registry holds prepared plans until
`mw.close()`. Call this only after all graphs and concurrent callers finish.
The process retains the core module until exit. Start a fresh process to
switch DLLs. A cold plan lookup during capture fails before enqueue.

## Reproduction

For an additional debug build use `-DMW_DIAGNOSTICS=ON` to trap
nonfinite scores, running normalization or numerator components. Run
this build in a disposable process with MW_DLL pointing to the instrumented
DLL and `python -B tests/grid.py diagnostic.jsonl --diagnostics`. This repeat
checks traps and replay equality separately from the numerical reference.

The adapter check includes 1,000 alternating CUDA Graph replays for each
width and dtype. The grid runs three seeds, full width, dtype, layout, length and stress
coverage at one batch and one head, then batched and multihead samples.
It also requires exact agreement of the C++ operator with the guarded C
output, including BLHD input and contiguous BHLD functional output.
Its JSONL head, row and flash arrays contain max absolute error, relative
L2, minimum cosine and the three corresponding flattened indices. Matching
zero vectors use a sentinel cosine of one. Per-head limits are
(0.005, 0.002, 0.99999) for FP16 and (0.04, 0.01, 0.9999) for BF16.

On a dedicated Windows host with one NVIDIA GPU, a quiet desktop and
pynvml available, run the profiler separately from timed work.

```powershell
python -B benchmarks\trace.py > trace.jsonl
python -B benchmarks\paired.py > pairs.jsonl
python -B benchmarks\summarize.py pairs.jsonl
.\build\enqueue.exe
```

Use PowerShell 7 or UTF-8 redirection. The paired harness uses forced Flash
and the preselected functional op. It rotates two buffers, warms both paths
300 times, primes 10 calls and measures 200 per arm in 16 balanced pairs.
After a thermal cooldown, both arms rewarm together for at least 2.75 s
by default. Set `MW_REWARM_SECONDS` to reproduce a different recorded
interval. Set `MW_ATTEMPTS=1` to defer retries to a later sweep (default
8 attempts per slot). Clock, resident memory and throttle checks can reject
attempts. Check accepted counts before interpreting results. To collect missing pairs,
set `MW_RESUME` to a semicolon-separated list of prior complete JSONL
files for the same configuration. Write the new output to a different
file and pass all files to the summarizer in chronological order.
Automatic dispatch and the preallocated ctypes call are single-block diagnostics. The native executable
reports host enqueue time on zero-filled inputs. Keep telemetry and machine
metadata private. These synthetic tests do not establish end-to-end speed.

For algorithm 2, run the packing check and grid separately. A failed
numerical grid returns a nonzero exit after writing all fixtures. The
E4M3 head limits are 0.15 maximum absolute error, 0.05 relative L2 and
0.9985 minimum cosine. The timing runs below are diagnostic even when
the grid fails. Keep each comparison's resume files separate.

```powershell
python -B tests\quantize.py
python -B tests\grid.py fp8.jsonl --fp8
$env:MW_COMPARE = "flash-e4m3"
python -B benchmarks\trace.py > trace2.jsonl
python -B benchmarks\paired.py > flash2.jsonl
python -B benchmarks\gates.py fp8.jsonl build\magwing_attn.dll build\_magwing_attn_torch.pyd flash2.jsonl
$env:MW_COMPARE = "dense-e4m3"
python -B benchmarks\paired.py > dense2.jsonl
python -B benchmarks\summarize.py dense2.jsonl
```

The timing gate requires eight accepted pairs in each order, at least
13 candidate wins, 10% lower median latency, a positive paired savings
interval and a gain above the noise rule. Missing cells and lengths below
1024 stay on stock. Passing microbenchmarks alone cannot qualify a model.

## Additive operations

Include [magwing_ops.h](include/magwing_ops.h). The same descriptor,
device, stream and ownership rules apply. Algorithms 1 and 2 support static
K/V. Query `mw_kv_sizes_v1` for storage and **run** scratch separately.
Use independent 256-byte aligned device allocations. Dense run scratch
is null and zero. `mw_prepare_kv_v1` snapshots K and V into opaque
storage with separate, aligned, head-major sections. Dense K and V are
ready for the shared memory swizzle. Algorithm 2 retains centered packed
keys, their channel means, scales and full precision input V. After this,
`mw_run_prepacked_v1` needs only Q, storage, output and run scratch.
It skips all key preparation. The ordinary and prepacked workspaces
have different layouts. Query sizes for every plan.

Keep storage immutable and alive through all readers and graph replays.
Record a CUDA event after prepare. Each consumer stream must wait on
that event before first use. Protect allocator lifetime across streams
and give concurrent calls separate scratch. Rebuild on changes to prompt,
weights, adapters, K/V content, device, dtype, B, H, Lkv, D, algorithm
or library build. Lq, Q layout and attention scale may vary. Raw C and
Torch operators trust the caller to match opaque bytes to their metadata.
Byte count alone cannot identify the format. Never deserialize untrusted
storage. The Torch helper keeps the configuration with its byte tensor.

```python
cache = mw.StaticKV(k, v, algorithm=1)
out = cache(q)
# Equivalent low-level calls
data = mw.prepare_kv(k, v, 1)
out = mw.sdpa_prepacked(q, data, k.size(2), q.size(-1)**-0.5, 1)
```

`mw_run_rotary_v1` accepts D=64 or 128 with the ordinary plan workspace.
For each Q and K row, compute x times rsqrt(mean(x²) + eps) times gamma
in FP32. Epsilon must be positive finite. Null gamma means ones. Non-null
vectors have D contiguous elements, shared over heads, both with the
declared FP16, BF16 or FP32 type. Pair the first even R channels (2 ≤ R ≤ D)
as either (2i,2i+1) or (i,i+R/2). Rotate to (a cos − b sin, b cos + a sin).
Other channels retain their normalized values. Supply contiguous FP32
cosine and sine tables per sequence, each [L,R/2], on the same device.
No position indexing, phase generation or table normalization is implicit.
Pass an empty tensor for omitted Torch gamma. Pairing is 0 for interleaved
and 1 for split-half.

```python
out = mw.rotary(q, k, v, cos_q, sin_q, cos_k, sin_k, gamma_q, gamma_k,
                1e-6, 0, q.size(-1)**-0.5, 1)
```

These low-level inference operations fail explicitly on invalid plans.
Warm each configuration before capture. The rotary and static paths are
separate. Run additional tests and synthetic timings as follows.

```powershell
python -B tests\ops.py rotary.jsonl
python -B tests\ops.py --contracts
python -B benchmarks\extensions.py > extensions.jsonl
python -B benchmarks\extensions.py --reuse24 > reuse24.jsonl
python -B benchmarks\interleaved.py > interleaved.jsonl
```

The extension harness pairs forced Flash with prepared reuse or an
interleaved RMSNorm and rotary pipeline. It records preparation and
ordinary non-reuse calls separately. With `--reuse24`, time eight groups of
24 calls per arm, charging one preparation per candidate group. Report
per-call latency including preparation. The supplementary interleaved
protocol uses ten 20-call bursts per arm in each slot to examine
sensitivity to sustained power differences. Keep these records separate
from uninterrupted pairs. Inspect rejection
reasons, retained order counts and paired intervals before using results.

## Release checks

Build the optional Torch adapter with MSVC path remapping enabled. Check both the core
and adapter before staging. The scanner reports file names, digests and offsets for
drive-qualified directory paths and common home directories in ASCII and UTF-16LE.
Review additional platform-specific prefixes for other build environments.

    python tests/paths.py --tracked build/magwing_attn.dll build/_magwing_attn_torch.pyd
    python tests/grid.py dense-guards.jsonl --guards --dense-v2
    python tests/grid.py rht-guards.jsonl --guards --fused-rht

The short guard suites check input immutability, output and workspace boundaries,
repeatability and numerical limits on short and uneven shapes. They cannot detect
every invalid read or race.

## License

Licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE).
