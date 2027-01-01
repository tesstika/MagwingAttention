# SPDX-License-Identifier: Apache-2.0
"""Run with MW_DLL and PYTHONPATH as in README. JSON lines go to stdout."""
import json
import statistics
import sys
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import magwing_attn as mw
from rotation07 import rotation

flash = torch.nn.functional.scaled_dot_product_attention


def error(x, ref):
    diff = x.double()-ref.double()
    return dict(max=diff.abs().max().item(), rms=diff.square().mean().sqrt().item(),
                relative=(diff.norm()/ref.double().norm().clamp_min(1e-20)).item())


def validate():
    torch.manual_seed(407)
    for d in (256, 128):
        r = rotation(d, 'cuda', torch.float64)
        assert torch.equal(r, rotation(d, 'cuda', torch.float64))
        assert not torch.equal(r, rotation(d, 'cuda', torch.float64, 705))
        for dtype in mw.types:
            for n,m in [(1,1),(17,31),(65,32),(77,63),(64,64),(129,97),(111,1024),(63,1056),(129,1071)]:
                def make(l, transpose):
                    x = torch.randn(2,l,2,d,device='cuda',dtype=dtype).transpose(1,2)
                    return x if transpose else x.contiguous()
                q,k,v = make(n,n%2), make(m,m%2), make(m,not m%2)
                scale = d**-.5
                qd,kd = q.double(),k.double()
                logits = qd @ kd.mT
                torch.testing.assert_close((qd@r)@(kd@r).mT, logits, rtol=0, atol=1e-10)
                ref = (logits*scale).softmax(-1)@v.double()
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    base = flash(q,k,v)
                for alg in (1,2,3,4):
                    x = mw.op(q,k,v,scale,alg)
                    blhd = torch.ops.magwing_attn.sdpa_blhd(q,k,v,scale,alg)
                    assert blhd.is_contiguous() and torch.equal(x,blhd.transpose(1,2))
                    assert torch.equal(x,mw.op(q,k,v,scale,alg))
                    e = error(x,ref)
                    print(json.dumps(dict(d=d,n=n,m=m,dtype=str(dtype),alg=alg,ref=e,
                                          flash=error(x,base),flash_ref=error(base,ref))),flush=True)
                    assert e['relative'] < {1:.012,2:.12,3:.035,4:.11}[alg],e
    for d in (48,192,224,264):
        x = torch.randn(1,2,64,d,device='cuda',dtype=torch.float16)
        assert mw.select(x,x,x)[1]=='stock/width'
    for kw in [dict(attn_mask=torch.ones(64,64,device='cuda',dtype=torch.bool)),
               dict(is_causal=True),dict(dropout_p=.1),dict(enable_gqa=True)]:
        x = torch.randn(1,2,64,256,device='cuda',dtype=torch.float16)
        assert mw.select(x,x,x,**kw)[1].startswith('stock/')


def timing(h,n,d):
    torch.manual_seed(42)
    q,k,v = [torch.randn(1,n,h,d,device='cuda',dtype=torch.bfloat16).transpose(1,2) for _ in range(3)]
    def native(alg):
        return torch.ops.magwing_attn.sdpa_blhd(q,k,v,d**-.5,alg)
    calls = {'flash':lambda:flash(q,k,v), **{str(i):lambda i=i:native(i) for i in range(1,5)}}
    times = {k:[] for k in calls}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for f in calls.values():
            for _ in range(5): f()
        torch.cuda.synchronize()
        for i in range(12):
            for name in (list(calls) if i%2==0 else reversed(calls)):
                start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                for _ in range(6): calls[name]()
                end.record()
                end.synchronize()
                times[name].append(start.elapsed_time(end)/6)
    print(json.dumps(dict(shape=[h,n,d],ms=times,median={k:statistics.median(v) for k,v in times.items()})),flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        if len(sys.argv)==1: validate()
        for case in sys.argv[1:]:
            timing(*map(int,case.split(',')))
        torch.cuda.synchronize()
        mw.close()
