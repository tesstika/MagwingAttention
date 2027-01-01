# SPDX-License-Identifier: Apache-2.0
"""Stable native operator and diagnostic C bindings. Set MW_DLL to a trusted absolute DLL path."""
import ctypes as C
import math
import os
import threading
from pathlib import Path

import torch
import _magwing_attn_torch as bridge
from torch.nn.functional import scaled_dot_product_attention as stock

P = C.c_void_p
U = C.c_uint64
I = C.c_int64
widths = (64, 80, 96, 128, 160, 256)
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
path = path.resolve(strict=True)
bridge.bind(str(path))
# Direct access for reference tests and preallocated benchmarks only.
dll = C.CDLL(str(path))
dll.mw_abi_version.argtypes = []
dll.mw_abi_version.restype = C.c_uint32
if dll.mw_abi_version() != 65536:
    raise RuntimeError("unsupported MagwingAttention ABI")
dll.mw_create_plan_v1.argtypes = [C.POINTER(Descriptor), C.POINTER(P), C.POINTER(U)]
dll.mw_run_v1.argtypes = [P, P, P, P, P, P, U, P]
dll.mw_destroy_plan_v1.argtypes = [P]
_cache = {}
_lock = threading.Lock()


def descriptor(q, k, v, scale, out=None, algorithm=1):
    x = Descriptor(240, 1, 0, 0, q.device.index, types.index(q.dtype)+1, algorithm)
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
    bridge.close()
    with _lock:
        for plan, device in _cache.values():
            with torch.cuda.device(device):
                if dll.mw_destroy_plan_v1(plan):
                    raise RuntimeError("destroy failed")
        _cache.clear()


def metadata(q, k, v, scale, algorithm):
    if algorithm not in (1,2,3,4,5,6,7,8,9):
        return "algorithm"
    if not math.isfinite(scale) or abs(scale) > 3.40282346e38:
        return "scale"
    if any(t.ndim != 4 or t.layout != torch.strided or t.is_nested for t in (q, k, v)):
        return "layout"
    if q.dtype not in types or k.dtype != q.dtype or v.dtype != q.dtype:
        return "dtype"
    if not q.is_cuda or q.device != k.device or q.device != v.device:
        return "device"
    if q.size(3) not in widths and not (algorithm in (1,8) and q.size(3)==40):
        return "width"
    if algorithm == 9 and q.size(3) not in (64,128,256):
        return "width"
    if q.shape[:2] != k.shape[:2] or q.size(3) != k.size(3) or k.shape != v.shape:
        return "shape"
    for t in (q, k, v):
        b, h, n, d = t.shape
        if min(b, h, n) < 1 or max(b, h) > 65535:
            return "extent"
        batch,head,row,channel = t.stride()
        if row>2147483647//64 or t.stride() != (h*n*d,n*d,d,1) and not (
                head==d and row>=h*d and row%8==0 and batch==n*row and channel==1):
            return "stride"
    return None


def storage(q, k, v):
    for t in (q, k, v):
        if t.is_neg() or t.is_conj():
            return "view"
        span = 1+sum((n-1)*s for n,s in zip(t.shape,t.stride()))
        if (t.storage_offset()+span)*t.element_size() > t.untyped_storage().nbytes():
            raise ValueError("short storage")
        if t.data_ptr() % 16:
            return "alignment"


@torch.library.register_fake("magwing_attn::sdpa")
def fake(q, k, v, scale, algorithm):
    reason = metadata(q, k, v, scale, algorithm)
    if reason:
        raise ValueError(reason)
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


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
    if not reason and not bridge.prepare(bytes(descriptor(q, k, v, factor, algorithm=algorithm))):
        reason = "plan"
    if reason:
        def fallback(a, b, c):
            return stock(a, b, c, attn_mask, dropout_p, is_causal,
                         scale=scale, enable_gqa=enable_gqa)
        return fallback, "stock/" + reason
    kind = {1:"dense",2:"e4m3",3:"int8",4:"int8_fp8",
            5:"int8_rht",6:"int8_fit",7:"int8_rht_fit",8:"dense_v2",9:"fused_rht"}[algorithm]
    sm = "".join(map(str, torch.cuda.get_device_capability(q.device)))
    label = f"sm{sm}/{kind}/{q.dtype}/d{q.size(3)}"
    return (lambda a, b, c: op(a, b, c, factor, algorithm)), label


def sdpa(q, k, v, *args, **kwargs):
    fn, label = select(q, k, v, *args, **kwargs)
    return fn(q, k, v), label



@torch.library.register_fake("magwing_attn::prepare_kv")
def fake_pack(k, v, algorithm):
    b, h, m, d = k.shape
    def aligned(n):
        return (n+255)//256*256
    size = aligned(b*h*m*d*2)
    if algorithm == 1:
        size *= 2
    else:
        size += (aligned(b*h*d*4) + aligned(b*h*m*((d+31)//32*32))
                 + aligned(b*h*((m+15)//16)*4))
    return k.new_empty((size,), dtype=torch.uint8)


@torch.library.register_fake("magwing_attn::sdpa_prepacked")
def fake_packed(q, data, length, scale, algorithm):
    return q.new_empty(q.shape)


@torch.library.register_fake("magwing_attn::rotary")
def fake_rotary(q, k, v, cos_q, sin_q, cos_k, sin_k, gamma_q, gamma_k,
                eps, pairing, scale, algorithm):
    return q.new_empty(q.shape)


prepare_kv = torch.ops.magwing_attn.prepare_kv.default
sdpa_prepacked = torch.ops.magwing_attn.sdpa_prepacked.default
rotary = torch.ops.magwing_attn.rotary.default


@torch.library.register_fake("magwing_attn::block_sparse_forward")
def fake_sparse(q, k, v, row_ptr, col_idx, scale, broadcast, scheduled):
    return q.new_empty(q.shape), q.new_empty(q.shape[:3], dtype=torch.float32)


block_sparse_forward = torch.ops.magwing_attn.block_sparse_forward.default


class StaticKV:
    """Hold the format with its bytes. Order producer/consumer streams externally."""

    def __init__(self, k, v, algorithm=1):
        self.data = prepare_kv(k, v, algorithm)
        self.shape, self.dtype, self.algorithm = k.shape, k.dtype, algorithm

    def __call__(self, q, scale=None):
        b, h, m, d = self.shape
        if q.dtype != self.dtype or q.shape[:2] != (b, h) or q.size(-1) != d:
            raise ValueError("incompatible query")
        return sdpa_prepacked(q, self.data, m, d**-0.5 if scale is None else scale, self.algorithm)
