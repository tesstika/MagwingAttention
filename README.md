# MagwingAttention 0.1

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

Create plans before capture. Scratch size is always zero. Pass NULL and 0
for workspace and bytes. Use one immutable plan from multiple streams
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

The kernel uses 64 queries by 32 keys per block. It never writes a score
matrix to global memory. Weights for the value product use two rounded
fragments per probability. See [derivation and assumptions](DERIVATION_LOG.md).
Use finite inputs in a range where dot products, scaled logits and
accumulators remain finite. No training, dropout, bias, causal mask, GQA,
packed ragged input or FP8 is implemented in the DLL.

## Optional PyTorch bridge

The Python module uses ctypes with the public C ABI. There is no wheel,
CPython extension or binary dependency on LibTorch. Tested on GIL CPython
3.15.3 and PyTorch 2.16.0+cu135 only. Point MW_DLL at a trusted, verified
absolute file. Use a single CUDA primary context per device.

```powershell
$env:MW_DLL = (Resolve-Path build\magwing_attn.dll).Path
$env:PYTHONPATH = (Resolve-Path adapters\torch).Path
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

For compiled calls select once outside tracing using `fn, route =
mw.select(q,k,v)` and pass fn to `torch.compile`. Reselect when the
policy, device, width, scale, layout or optional arguments change.
Unsupported front-end requests forward the original arguments to stock
SDPA with a reason label. The low-level registered operator
`magwing_attn::sdpa(Tensor q, Tensor k, Tensor v, float scale, int algorithm) -> Tensor`
is inference-only and returns fresh contiguous BHLD. Prewarm the same
descriptor on a side stream before graph capture. Join producers explicitly
and retain input/output storage. The registry holds prepared plans until
`mw.close()`. Call this only after all graphs and concurrent callers finish.

## Reproduction

For an additional debug build use `-DMW_DIAGNOSTICS=ON` to trap
nonfinite scores, running normalization or numerator components. Run
this build in a disposable process with MW_DLL pointing to the instrumented
DLL and `python -B tests/grid.py diagnostic.jsonl --diagnostics`. This repeat
checks traps and replay equality separately from the numerical reference.

The grid runs three seeds, full width, dtype, layout, length and stress
coverage at one batch and one head, then batched and multihead samples.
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
Clock, resident memory and throttle checks can reject attempts. Check
accepted counts before interpreting results. To collect missing pairs,
set `MW_RESUME` to a semicolon-separated list of prior complete JSONL
files for the same configuration. Write the new output to a different
file and pass all files to the summarizer in chronological order. Automatic dispatch and the
preallocated ctypes call are single-block diagnostics. The native executable
reports host enqueue time on zero-filled inputs. Keep telemetry and machine
metadata private. These synthetic tests do not establish end-to-end speed.

Licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE).
