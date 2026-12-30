# MagwingAttention 0.2.0

An experimental dense attention DLL for Windows x64 and NVIDIA SM 8.9.
It computes non-causal forward inference with FP16 or BF16 input and output,
FP32 softmax statistics and FP32 accumulators. The core has no Torch or Python
dependency. Use stock attention as the baseline. This release makes no speed
or model-quality claim.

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
CRT, the CUDA shared runtime link library and native SM 8.9 code only.
The tested CUDA 13.5.79 link produced only KERNEL32.dll direct imports.
CUDA still requires a compatible runtime and driver on the host. Inspect
each new build and its loaded modules before distribution. No toolkit,
driver, Torch or other binaries are shipped here.

## Native contract

Use [the C header](include/magwing_attn.h) and link the import library.
The four undecorated cdecl exports use ABI 1.0, encoded as 0x00010000.
Zero-initialize the 240-byte descriptor, set size_bytes, abi_major=1, the
current device ordinal, dtype, algorithm=MW_DENSE, dimensions, all four
strides and a finite scale (normally 1/sqrt(D)). The size can exceed 240
for the same understood prefix. Flags, minor version and reserved fields
must be zero.

All strides are in elements. Q and O have logical shape [B,H,Lq,D], K and
V have [B,H,Lkv,D]. B,H,Lq,Lkv are positive. D is 64, 80, 96, 128 or 160.
For each tensor independently use strides (HLD,LD,D,1) for BHLD or
(HLD,D,HD,1) for transposed BLHD. B and H each fit 65535. The query grid
and signed byte spans must fit their respective limits. Use 16-byte aligned
CUDA addresses with valid storage for the entire tensor. Output must
be disjoint from all inputs. Callers guarantee storage, dtype, current
device and context, stream validity and lifetime. The library checks
metadata on creation and pointer alignment and overlap on run.

Create plans before capture. Algorithm 1 has zero scratch and requires NULL
and 0 for workspace and bytes. Algorithm 2 requires caller-owned scratch
as described below. Use one immutable plan from multiple streams
with distinct outputs. The run call enqueues one kernel on the borrowed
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

Four warps update 64 query rows. The block stages 32 keys at a time
(64 for D=80) in two alternating shared buffers. It never writes a score
matrix to global memory. The base-two online recurrence uses one rounded
probability fragment for the value product, with FP32 accumulation.
See [derivation and assumptions](DERIVATION_LOG.md). For D=128,
`-DMW_SMALL_D128=ON` selects a 16-key variant with a smaller register
budget. The default 32-key variant was faster in local tuning probes.
Use finite inputs in a range where dot products, scaled logits and
accumulators remain finite. No training, dropout, bias, causal mask, GQA,
packed ragged input or FP8 output is implemented in the DLL.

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
packed queries, centered keys and two sets of scales. The current call
overwrites these values on the supplied stream. There is no reuse of
quantized inputs across invocations. D=80 uses 96 packed columns. Use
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

Licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE).
