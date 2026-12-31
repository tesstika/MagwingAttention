"""Check the quantized recurrence independently of the unquantized quality gate."""
import torch as t
import magwing_attn as mw


def integers(x):
    peak=x.abs().amax(-1,True)
    scale=t.where(peak==0,1.,(peak.double()/127).float())
    return (x/scale).round().clamp(-127,127),scale


def e4(x):
    return x.clamp(-448,448).to(t.float8_e4m3fn).float()


def reference(q,k,v,alg):
    dt=q.dtype
    k,v=k.float(),v.float()
    a,qa=integers(q.float())
    b,kb=integers(k-k.mean(-2,True))
    score=(a @ b.transpose(-2,-1)) * ((qa*(q.shape[-1]**-.5)*1.4426950408889634)*kb.transpose(-2,-1))
    mean=v.mean(-2,True)
    if alg==4:
        centered=v-mean
        top=centered.abs().amax(-2,True)
        scale=t.where(top==0,1.,(top.double()/448).float())
        v=e4(centered/scale)
    peak=t.full_like(qa,-t.inf)
    mass=t.zeros_like(qa)
    num=t.zeros_like(a)
    for x,y in zip(score.split(32,-1),v.split(32,-2)):
        new=t.maximum(peak,x.amax(-1,True))
        gain=t.exp2(peak-new)
        peak=new
        weight=t.exp2(x-peak)
        mass=mass*gain+weight.sum(-1,True)
        rounded=e4(weight*448) if alg==4 else weight.to(dt).float()
        num=num*gain+rounded @ y
    z=num/mass
    return (z*(scale/448)+mean if alg==4 else z).to(dt)


@t.inference_mode()
def main():
    t.backends.cuda.matmul.allow_tf32=False
    t.manual_seed(2026)
    for d in mw.widths:
        for dt in mw.types:
            # Use exactly representable offsets and paired residuals for both dtypes.
            q,k,v=[t.randint(-16,17,(1,2,n,d),device="cuda").to(dt)/16 for n in (65,37,37)]
            k=t.cat([k,-k,k[:,:,:1]*0],2)+4
            assert (k.float().mean(2)==4).all()
            v=t.cat([v,-v,v[:,:,:1]*0],2)+1
            q[:,:,:1]=0
            v[...,0]=1
            for alg in (3,4):
                z=mw.op(q,k,v,d**-.5,alg)
                target=reference(q,k,v,alg)
                err=(target.float()-z.float()).abs()
                print(d,dt,alg,err.max().item(),err.mean().item(),flush=True)
                assert t.isfinite(z).all() and (z[...,0]==1).all()
                assert err.mean()<2e-5 and err.max()<=2*t.finfo(dt).eps


if __name__=="__main__":
    main()
