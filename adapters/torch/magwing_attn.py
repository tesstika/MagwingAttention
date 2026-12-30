"""Optional ctypes bridge. Set MW_DLL to a trusted absolute DLL path."""
import ctypes as C
import math
import os
import threading
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention as stock

P = C.c_void_p
U = C.c_uint64
I = C.c_int64
widths = (64, 80, 96, 128, 160)
types = (torch.float16, torch.bfloat16)


class Descriptor(C.Structure):
    _fields_ = ([(x, C.c_uint32) for x in "size_bytes abi_major abi_minor flags".split()]
                + [(x, C.c_int32) for x in "device dtype algorithm reserved0".split()]
                + [(x, I) for x in "b h lq lkv d".split()]
                + [("stride", I*4*4), ("scale", C.c_float), ("reserved1", C.c_uint32),
                   ("reserved", U*4)])


assert C.sizeof(Descriptor) == 240 and C.alignment(Descriptor) == 8
assert [getattr(Descriptor, n).offset for n, _ in Descriptor._fields_] == [
    0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 200, 204, 208]
path = Path(os.environ["MW_DLL"])
if not path.is_absolute():
    raise ValueError("MW_DLL must be absolute")
dll = C.CDLL(str(path.resolve(strict=True)))
dll.mw_abi_version.argtypes = []
dll.mw_abi_version.restype = C.c_uint32
if dll.mw_abi_version() != 65536:
    raise RuntimeError("unsupported MagwingAttention ABI")
dll.mw_create_plan_v1.argtypes = [C.POINTER(Descriptor), C.POINTER(P), C.POINTER(U)]
dll.mw_run_v1.argtypes = [P, P, P, P, P, P, U, P]
dll.mw_destroy_plan_v1.argtypes = [P]
_cache = {}
_lock = threading.Lock()


def descriptor(q, k, v, scale, out=None):
    x = Descriptor(240, 1, 0, 0, q.device.index, types.index(q.dtype)+1, 1)
    x.b, x.h, x.lq, x.d = q.shape
    x.lkv, x.scale = k.size(2), scale
    for i, t in enumerate((q, k, v)):
        x.stride[i][:] = t.stride()
    x.stride[3][:] = out.stride() if out is not None else (
        x.h*x.lq*x.d, x.lq*x.d, x.d, 1)
    return x


def prepare(q, k, v, scale):
    x = descriptor(q, k, v, scale)
    key = bytes(x)
    if key in _cache:
        return _cache[key]
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prewarm this shape before capture")
        with _lock:
            if key not in _cache:
                plan, scratch = P(), U()
                rc = dll.mw_create_plan_v1(C.byref(x), C.byref(plan), C.byref(scratch))
                if rc == 3:
                    return None
                if rc or scratch.value:
                    raise RuntimeError(f"plan status {rc}, scratch {scratch.value}")
                _cache[key] = (plan, x.device)
    return _cache[key]


def close():
    """Only call after destroying graphs and joining all users."""
    with _lock:
        for plan, device in _cache.values():
            with torch.cuda.device(device):
                if dll.mw_destroy_plan_v1(plan):
                    raise RuntimeError("destroy failed")
        _cache.clear()


def metadata(q, k, v, scale, algorithm):
    if algorithm != 1:
        return "algorithm"
    if not math.isfinite(scale) or abs(scale) > 3.40282346e38:
        return "scale"
    if any(t.ndim != 4 or t.layout != torch.strided or t.is_nested for t in (q, k, v)):
        return "layout"
    if q.dtype not in types or k.dtype != q.dtype or v.dtype != q.dtype:
        return "dtype"
    if not q.is_cuda or q.device != k.device or q.device != v.device:
        return "device"
    if q.size(3) not in widths:
        return "width"
    if q.shape[:2] != k.shape[:2] or q.size(3) != k.size(3) or k.shape != v.shape:
        return "shape"
    for t in (q, k, v):
        b, h, n, d = t.shape
        if min(b, h, n) < 1 or max(b, h) > 65535:
            return "extent"
        if t.stride() not in ((h*n*d, n*d, d, 1), (h*n*d, d, h*d, 1)):
            return "stride"
    return None


def storage(q, k, v):
    for t in (q, k, v):
        if t.is_neg() or t.is_conj():
            return "view"
        if (t.storage_offset()+t.numel())*t.element_size() > t.untyped_storage().nbytes():
            raise ValueError("short storage")
        if t.data_ptr() % 16:
            return "alignment"


lib = torch.library.Library("magwing_attn", "DEF")
lib.define("sdpa(Tensor q, Tensor k, Tensor v, float scale, int algorithm) -> Tensor")


@torch.library.register_fake("magwing_attn::sdpa")
def fake(q, k, v, scale, algorithm):
    reason = metadata(q, k, v, scale, algorithm)
    if reason:
        raise ValueError(reason)
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


@torch.library.impl(lib, "sdpa", "CUDA")
def launch(q, k, v, scale, algorithm):
    reason = metadata(q, k, v, scale, algorithm) or storage(q, k, v)
    if reason:
        raise ValueError(reason)
    with torch.cuda.device(q.device):
        prepared = prepare(q, k, v, scale)
        if prepared is None:
            raise RuntimeError("unsupported plan")
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        stream = torch.cuda.current_stream(q.device)
        rc = dll.mw_run_v1(prepared[0], q.data_ptr(), k.data_ptr(), v.data_ptr(),
                           out.data_ptr(), None, 0, stream.cuda_stream)
        if rc:
            raise RuntimeError(f"launch status {rc}")
        return out


op = torch.ops.magwing_attn.sdpa.default


def select(q, k, v, attn_mask=None, dropout_p=0., is_causal=False, *,
           scale=None, enable_gqa=False, algorithm=1):
    """Call outside tracing. Returns a callable for this bucket and a routing label."""
    factor = q.size(-1)**-0.5 if scale is None and q.ndim and q.size(-1) else scale
    reason = ("mask" if attn_mask is not None else "dropout" if dropout_p else
              "causal" if is_causal else "gqa" if enable_gqa else
              "grad" if torch.is_grad_enabled() else
              "deterministic" if torch.are_deterministic_algorithms_enabled() else
              "autocast" if torch.is_autocast_enabled("cuda") else
              "extent" if factor is None else metadata(q, k, v, factor, algorithm)
              or storage(q, k, v))
    if not reason and prepare(q, k, v, factor) is None:
        reason = "plan"
    if reason:
        def fallback(a, b, c):
            return stock(a, b, c, attn_mask, dropout_p, is_causal,
                         scale=scale, enable_gqa=enable_gqa)
        return fallback, "stock/" + reason
    return (lambda a, b, c: op(a, b, c, factor, algorithm)), f"sm89/dense64x32/{q.dtype}/d{q.size(3)}"


def sdpa(q, k, v, *args, **kwargs):
    fn, label = select(q, k, v, *args, **kwargs)
    return fn(q, k, v), label
