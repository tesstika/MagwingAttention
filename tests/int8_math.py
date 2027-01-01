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
    if alg in (5,6,7):
        from precision071 import pack
        a,qa=pack(q,alg)
        b,kb=pack(k-k.mean(-2,True),alg)
        a,b=a.float(),b.float()
    else:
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
    tile=64 if ((q.size(-1)==64 and alg in (3,4)) or (q.size(-1)==128 and alg==4)) and k.size(2)%64==0 else 32
    for x,y in zip(score.split(tile,-1),v.split(tile,-2)):
        new=t.maximum(peak,x.amax(-1,True))
        gain=t.exp2(peak-new)
        peak=new
        weight=t.exp2(x-peak)
        mass=mass*gain+weight.sum(-1,True)
        rounded=e4(weight*3.5) if alg==4 else weight.to(dt).float()
        num=num*gain
        for w,z in zip(rounded.split(32,-1),y.split(32,-2)):
            partial=w @ z
            num+=partial.half().float() if alg==4 and q.size(-1)!=256 else partial
    z=num/mass
    return (z*(scale/3.5)+mean if alg==4 else z).to(dt)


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
            for n in (75,64):
                # Preserve pairs in the full-tile case as well.
                idx=t.arange(32,device="cuda")
                rows=t.cat([idx,idx+37]) if n==64 else t.arange(n,device="cuda")
                keys=k.index_select(2,rows)
                values=v.index_select(2,rows)
                for alg in (3,4,5,6,7):
                    z=mw.op(q,keys,values,d**-.5,alg)
                    target=reference(q,keys,values,alg)
                    err=(target.float()-z.float()).abs()
                    print(d,dt,n,alg,err.max().item(),err.mean().item(),flush=True)
                    assert t.isfinite(z).all() and (z[...,0]==1).all()
                    assert err.mean()<2e-5 and err.max()<=2*t.finfo(dt).eps


if __name__=="__main__":
    main()
