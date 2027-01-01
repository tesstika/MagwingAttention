"""Independent CPU score-error study and packing oracle. Run with Python -B."""
import json
import math
import torch

WIDTHS = (64, 80, 96, 128, 160, 256)


def signs(d, device):
    if d not in WIDTHS:
        raise ValueError("unsupported head width")
    gen = torch.Generator(device="cpu").manual_seed(704)
    return (torch.randint(0, 2, (d,), generator=gen)*2-1).to(device)


def butterfly(x):
    """Unnormalized. Apply the row normalization once to the stored scale."""
    d = x.size(-1)
    y = x*signs(d, x.device)
    step = 1
    while step < (d & -d):
        a,b = y.reshape(*x.shape[:-1],-1,2,step).unbind(-2)
        y = torch.stack((a+b,a-b),-2).reshape_as(x)
        step *= 2
    return y


def pack(x, alg):
    if alg not in (3,5,6,7) or x.size(-1) not in WIDTHS:
        raise ValueError("unknown packing mode or width")
    d = x.size(-1)
    r = alg in (5,7)
    src = butterfly(x.float()) if r else x.float()
    peak = src.abs().amax(-1, keepdim=True)
    scale = torch.where(peak==0,1.,(peak.double()/127).float().clamp_min(2**-149))
    codes = (src/scale).round().clamp(-127,127).to(torch.int8)
    if alg in (6,7):
        # FP64 independent reference for the CUDA FP32 least-squares reduction.
        a = codes.double()
        scale = torch.where(peak==0,1.,((src.double()*a).sum(-1,keepdim=True) /
                                        a.square().sum(-1,keepdim=True).clamp_min(1)).float())
    if r:
        scale = torch.where(peak==0,1.,scale/math.sqrt(d & -d))
    return codes, scale


def relative(y, x):
    return float((y-x).norm()/x.norm().clamp_min(1e-30))


def study(d, n, m, seed, kind, dtype):
    gen = torch.Generator().manual_seed(seed)
    q,k,v = [torch.randn(rows,d,generator=gen) for rows in (n,m,m)]
    if kind=='outlier':
        q[:,0] *= 12
        k[:,5] *= 12
    elif kind=='bias':
        k += 10*torch.randn(d,generator=gen)
    elif kind=='tie':
        q[::3].zero_()
        k[::2] = k[0].clone()
        v[1::2] = -v[::2][:m//2]
    q,k,v = [x.to(dtype).double() for x in (q,k,v)]
    kc = k-k.mean(0)
    logits = q@kc.T/math.sqrt(d)
    y = (q@k.T/math.sqrt(d)).softmax(-1)@v
    torch.testing.assert_close(logits.softmax(-1)@v,y,atol=2e-12,rtol=0)
    rotated_logits = (butterfly(q)@butterfly(kc).T)/(d & -d)/math.sqrt(d)
    torch.testing.assert_close(rotated_logits,logits,atol=2e-12,rtol=0)
    report = dict(width=d,n=n,m=m,dtype=str(dtype),seed=seed,kind=kind)
    for alg in (3,5,6,7):
        q8,sq = pack(q,alg)
        k8,sk = pack(kc,alg)
        pred = (q8.double()@k8.double().T)*(sq.double()*sk.double().T)/math.sqrt(d)
        approx = pred.softmax(-1)@v
        report[str(alg)] = dict(logit_relative=relative(pred,logits),
                                output_relative=relative(approx,y),output_max=float((approx-y).abs().max()))
        assert torch.isfinite(approx).all()
        for src,codes,scale in ((q,q8,sq),(kc,k8,sk)):
            assert (scale>0).all()
            if alg in (6,7):
                old,s = pack(src,3 if alg==6 else 5)
                assert torch.equal(old,codes)
                target = butterfly(src.float()).double()/math.sqrt(d & -d) if alg==7 else src.float().double()
                assert ((codes.double()*scale-target).norm() <=
                        (codes.double()*s-target).norm()+1e-9)
    print(json.dumps(report,allow_nan=False),flush=True)


def checks():
    for d in WIDTHS:
        eye = torch.eye(d,dtype=torch.float64)
        r = butterfly(eye)/math.sqrt(d & -d)
        torch.testing.assert_close(r.T@r,eye,atol=2e-14,rtol=0)
        assert torch.equal(butterfly(eye),butterfly(eye))
        if d in (128,256):
            from rotation07 import rotation
            assert torch.equal(r,rotation(d,'cpu',torch.float64))
        for mode in (3,5,6,7):
            x = torch.zeros(3,d)
            a,b = pack(x,mode)
            assert not a.any() and (b==1).all()
    for d in (0,40,48,192,224,264):
        try:
            butterfly(torch.zeros(2,d))
        except ValueError:
            continue
        raise AssertionError(d)
    for dt in (torch.float16,torch.bfloat16):
        for d in WIDTHS:
            for n,m,seed in ((17,31,42),(65,77,317),(33,257,709)):
                for kind in ('normal','bias','outlier','tie'):
                    study(d,n,m,seed,kind,dt)


if __name__=='__main__':
    torch.set_num_threads(1)
    with torch.inference_mode():
        checks()
    assert not torch.cuda.is_initialized()
