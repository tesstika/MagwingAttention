# SPDX-License-Identifier: Apache-2.0
"""Numerics, graph and stream contracts for the additive operators."""
import itertools
import json
import sys
import torch as t
from grid import reference, stats
import magwing_attn as mw


def inputs(d, dt, n, m, transposed, b=1, h=2):
    def make(l):
        x = t.randn(b,l,h,d,device="cuda",dtype=dt).transpose(1,2)
        return x if transposed else x.contiguous()
    return make(n), make(m), make(m)


def tables(n, m, d, width, affine):
    def trig(l):
        angle = t.randn(l,width//2,device="cuda")
        return angle.cos(), angle.sin()
    def weight():
        if affine is None:
            return t.empty(0,device="cuda")
        return (1 + t.randn(d,device="cuda")*.1).to(affine)
    return *trig(n), *trig(m), weight(), weight()


def rms(x,g,eps):
    x = x.float()
    x = x*t.rsqrt(x.square().mean(-1,True)+eps)
    return x*g.float() if g.numel() else x


def unfused(x,c,s,g,eps,mode):
    x = rms(x,g,eps)
    w = c.size(1)*2
    z = x[...,:w]
    a,b = z.chunk(2,-1) if mode else (z[...,::2], z[...,1::2])
    u,v = a*c-b*s, a*s+b*c
    out = t.cat((u,v),-1) if mode else t.stack((u,v),-1).flatten(-2)
    return t.cat((out,x[...,w:]),-1) if w<x.size(-1) else out


def numerical(log):
    failed = static = rotary = 0
    for alg in (1,2):
        q,k,v=inputs(128,t.float16,65,77,True,b=2)
        def padded(x):
            projection=t.empty(2,77,18,128,dtype=x.dtype,device=x.device)
            return projection[:,:,-2:].transpose(1,2).copy_(x)
        cache=mw.StaticKV(padded(k),padded(v),alg)
        assert t.equal(cache.data,mw.StaticKV(k,v,alg).data)
        assert t.equal(cache(q),mw.op(q,k,v,128**-.5,alg))

    for d,dt,tr,alg in itertools.product(mw.widths,mw.types,(False,True),(1,2)):
        for n,m in [(65,129),(77,77),(4095,4095)]:
            q,k,v = inputs(d,dt,n,m,tr)
            scale = d**-.5
            cache = mw.StaticKV(k,v,alg)
            snapshot = cache.data.clone()
            assert t.equal(cache(q),mw.op(q,k,v,scale,alg))
            assert t.equal(cache.data,snapshot)
            static += 1
            if d not in (64,128):
                continue
            for mode,(width,affine) in itertools.product((0,1),(
                    (d,None),(d,t.float32),(d-14,t.float16),(d//2,t.bfloat16))):
                cq,sq,ck,sk,gq,gk = args = tables(n,m,d,width,affine)
                eps = 1e-6 if width==d else 1e-4
                out = mw.rotary(q,k,v,*args,eps,mode,scale,alg)
                a = unfused(q,cq,sq,gq,eps,mode)
                b = unfused(k,ck,sk,gk,eps,mode)
                ref = reference(a,b,v,scale,t.float32).double()
                errors,_ = stats(out,ref)
                assert t.isfinite(errors).all()
                worst = [errors[:,0].max().item(),errors[:,1].max().item(),errors[:,2].min().item()]
                limits = (.005,.002,.99999) if dt==t.float16 else (.04,.01,.9999)
                if alg==2:
                    limits = (.15,.05,.9985)
                passed = worst[0]<=limits[0] and worst[1]<=limits[1] and worst[2]>=limits[2]
                rotary += 1
                failed += not passed
                print(json.dumps(dict(d=d,n=n,m=m,dtype=str(dt),blhd=tr,algorithm=alg,
                      mode=mode,width=width,gamma=str(affine),eps=eps,worst=worst,passed=passed)),
                      file=log,flush=True)
    print(f"{static} static comparisons and {rotary} rotary fixtures completed",flush=True)
    assert failed==0, failed


def check_graph(fn,q):
    stream = t.cuda.Stream()
    a,b = q,t.randn_like(q)
    static = a.clone()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        expected = [fn(a),fn(b)]
        assert not t.equal(*expected)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=stream):
            result = fn(static)
        checks = []
        for i in range(1000):
            static.copy_((a,b)[i%2])
            graph.replay()
            checks.append((result.view(t.uint8)==expected[i%2].view(t.uint8)).all())
        assert t.stack(checks).all()


def consumers(alg):
    main = t.cuda.current_stream()
    producer,one,two = [t.cuda.Stream() for _ in range(3)]
    with t.cuda.stream(producer):
        a,k,v = inputs(128,t.bfloat16,129,231,True)
        b = t.randn_like(a)
        static = mw.StaticKV(k,v,alg)
        original = static.data.clone()
        ready = producer.record_event()
    one.wait_event(ready)
    two.wait_event(ready)
    with t.cuda.stream(one):
        y = static(a)
        finished = one.record_event()
    with t.cuda.stream(two):
        z = static(b)
        other = two.record_event()
    main.wait_event(finished)
    main.wait_event(other)
    assert t.equal(y,mw.op(a,k,v,128**-.5,alg))
    assert t.equal(z,mw.op(b,k,v,128**-.5,alg))
    assert t.equal(original,static.data)
    print("two concurrent KV readers passed",alg,flush=True)


def contracts():
    for alg in (1,2):
        consumers(alg)
        q,k,v = inputs(64,t.float16,65,77,True)
        data = mw.prepare_kv(k,v,alg)
        aux = tables(65,77,64,50,t.float32)
        for fn,args in [(mw.prepare_kv,(k,v,alg)),(mw.sdpa_prepacked,(q,data,77,.125,alg)),
                        (mw.rotary,(q,k,v,*aux,1e-6,1,.125,alg))]:
            print(alg,fn,t.library.opcheck(fn,args),flush=True)
        for d,dt in itertools.product((64,128),mw.types):
            q,k,v = inputs(d,dt,65,77,True)
            aux = tables(65,77,d,d-14,t.float32)
            cache = mw.StaticKV(k,v,alg)
            check_graph(cache,q)
            check_graph(lambda x: mw.rotary(x,k,v,*aux,1e-6,int(d==128),d**-.5,alg),q)
            check_graph(lambda x: mw.prepare_kv(x,x,alg),q)
            print(alg,d,dt,"3 x 1000 graph replays passed",flush=True)
        for fn in (lambda: mw.sdpa_prepacked(q,cache.data[:-1],77,.125,alg),
                   lambda: mw.rotary(q,k,v,*aux,-1.,0,.125,alg),
                   lambda: mw.rotary(q,k,v,*aux,1e-6,2,.125,alg)):
            try:
                fn()
            except RuntimeError:
                continue
            raise AssertionError("invalid input accepted")


if __name__=="__main__":
    t.manual_seed(2026)
    if "--contracts" in sys.argv:
        contracts()
    else:
        with t.inference_mode(), open(sys.argv[1],"w",encoding="utf-8") as log:
            numerical(log)
    t.cuda.synchronize()
    mw.close()
