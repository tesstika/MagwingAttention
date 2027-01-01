"""Audit one-head post-position Q,K,V triples from the local trace harness."""
import json
import statistics
import sys
from pathlib import Path
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import magwing_attn as mw
from phase07 import error
from rotation07 import rotation


def profile(x):
    rms = x.float().square().mean(-1).sqrt()
    peak = x.float().abs().amax(-1)
    ratio = (peak/rms.clamp_min(1e-20)).flatten()
    scale = peak[...,None].clamp_min(1e-20)/127
    return dict(p50=ratio.median().item(), p99=ratio.quantile(.99).item(), worst=ratio.max().item(),
                relative_q8=error((x.float()/scale).round().clamp(-127,127)*scale,x)['relative'])


@torch.inference_mode()
def audit(path):
    if isinstance(path,int):
        # Synthetic channel outliers at different Q and K coordinates keep
        # typical logits in range while challenging per-row quantization.
        torch.manual_seed(807)
        q,k,v = [torch.randn(1,1,1024,path,device='cuda',dtype=torch.bfloat16)
                 for _ in range(3)]
        q[...,0] *= 12
        k[...,5] *= 12
        label = f'outlier-{path}'
    else:
        q,k,v = [x.cuda() for x in torch.load(path, weights_only=True)]
        label = Path(path).name
    b,h,n,d = q.shape
    scale = d**-.5
    def canonical(x):
        return x.reshape(n,d).contiguous().view(1,1,n,d)
    q,k,v = map(canonical,(q,k,v))
    rot = rotation(d,q.device,q.dtype)
    qr,kr = q@rot,k@rot
    assert torch.equal(qr,q@rotation(d,q.device,q.dtype))
    # Sample queries uniformly and keep all keys and values.
    ids = torch.linspace(0,n-1,128,device='cuda').long()
    sub = q.index_select(2,ids)
    logits = sub.double() @ k.double().mT
    ref = (logits*scale).softmax(-1) @ v.double()
    report = dict(file=label, seed=704, shape=list(q.shape),
                  rotation_logit_error=error(qr.index_select(2,ids).double() @ kr.double().mT,logits))
    def call(i,r):
        return mw.op(q@rot if r else q,k@rot if r else k,v,scale,i)
    calls = {'rotation_only':lambda:(q@rot,k@rot)}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        flash = mw.stock(q,k,v)
    report['flash'] = error(flash.index_select(2,ids),ref)
    for r in (False,True):
        a,b = (qr,kr) if r else (q,k)
        report[str(r)] = dict(query=profile(a),centered_key=profile(b.float()-b.float().mean(2,True)))
        for i in (3,4):
            y = call(i,r)
            assert torch.equal(y,call(i,r))
            report[str(r)][str(i)] = dict(ref=error(y.index_select(2,ids),ref),flash=error(y,flash))
            calls[f'M{i}-rot{int(r)}'] = lambda i=i,r=r:call(i,r)
    times = {key:[] for key in calls}
    for fn in calls.values():
        for _ in range(10):fn()
    torch.cuda.synchronize()
    for i in range(12):
        for key in (list(calls) if i%2==0 else reversed(calls)):
            start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(25):calls[key]()
            end.record()
            end.synchronize()
            times[key].append(start.elapsed_time(end)/25)
    report.update(ms=times,median_ms={key:statistics.median(v) for key,v in times.items()})
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    for path in (128,256,*sys.argv[1:]):
        audit(path)
    torch.cuda.synchronize()
    mw.close()
