# SPDX-License-Identifier: Apache-2.0
import importlib.util
import torch as t
import magwing_attn as mw
from torch._subclasses.fake_tensor import FakeTensorMode


def inputs(d=64,n=65,dt=t.float16,m=77):
    return tuple(t.randn(2,z,8,d,dtype=dt,device="cuda").transpose(1,2) for z in (n,m,m))


def streams(dt,d,algorithm,m=77):
    a,b = inputs(d,65,dt,m),inputs(d,65,dt,m)
    main = t.cuda.current_stream()
    s,u = t.cuda.Stream(),t.cuda.Stream()
    ready = main.record_event()
    s.wait_event(ready)
    u.wait_event(ready)
    with t.cuda.stream(s):
        fn,label = mw.select(*a,algorithm=algorithm)
        assert label.startswith("sm89")
        static = tuple(x.clone() for x in a)
        ya = fn(*a)
        for _ in range(3):
            fn(*static)
        done = s.record_event()
    with t.cuda.stream(u):
        yb = fn(*b)
        other = u.record_event()
    main.wait_event(done)
    main.wait_event(other)
    assert t.equal(ya,fn(*a)) and t.equal(yb,fn(*b)) and not t.equal(ya,yb)
    assert ya.is_contiguous()
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=s):
        result = fn(*static)
    checks = []
    with t.cuda.stream(s):
        for i in range(1000):
            for dest,src in zip(static, b if i%2 == 0 else a):
                dest.copy_(src)
            graph.replay()
            checks.append((result.view(t.int16) == (ya if i%2 else yb).view(t.int16)).all())
        finished = s.record_event()
    main.wait_event(finished)
    assert t.stack(checks).all()
    del graph
    print(label, "concurrent streams and 1000 replays passed", flush=True)


def routing(args):
    # A pointer offset changes alignment without changing sizes or strides.
    q,k,v = args
    raw = t.empty(q.numel()+1,dtype=q.dtype,device=q.device)
    offset = t.as_strided(raw,q.shape,q.stride(),storage_offset=1).copy_(q)
    assert mw.select(offset,k,v)[1] == "stock/alignment"
    # Cache identity includes scale, even when storage and strides are reused.
    cold_args = inputs(80,71)
    before = mw.op(*cold_args,0.,1)
    different = mw.op(*cold_args,0.5,1)
    assert not t.equal(before,different)
    assert t.equal(before,mw.op(*cold_args,0.,1))
    # No C diagnostic plans should be needed by the functional operator.
    assert not mw._cache
    print("scale cache, offset fallback and native dispatch passed")


def main():
    t.manual_seed(7091)
    for b in (1,2):
        for m in (1,77,512,4096):
            q,k,v = (t.randn(b,n,16,128,device="cuda",dtype=t.float16).transpose(1,2) for n in (4096,m,m))
            for alg in (1,3,4):
                ref=mw.op(q,k,v,128**-.5,alg)
                y=t.ops.magwing_attn.sdpa_blhd(q,k,v,128**-.5,alg)
                assert y.is_contiguous() and t.equal(y,ref.transpose(1,2))
    args = inputs()
    print("triton present", importlib.util.find_spec("triton") is not None)
    for alg in (1,2,3,4):
        print("opcheck",alg,t.library.opcheck(mw.op,(*args,0.125,alg)),flush=True)
    assert mw.select(*args)[1] == "stock/grad"
    with t.no_grad():
        routing(args)
        for dt in mw.types:
            for d in mw.widths:
                for alg in (1,2,3,4):
                    streams(dt,d,alg)
                    if d in (64,128,256) and alg in (3,4):
                        streams(dt,d,alg,128)
                        streams(dt,d,alg,1024)
        streams(t.float16,40,8,77)
        streams(t.bfloat16,128,9,65)
        streams(t.float16,64,9,128)
        streams(t.bfloat16,256,9,128)
        for alg in (5,6,7):
            streams(t.float16,80,alg,77)
            streams(t.bfloat16,128,alg,1024)
            streams(t.bfloat16,256,alg,1071)
        for a,kws,why in [(inputs(48),{},"width"), (args,{"algorithm":99},"algorithm"),
                          (args,dict(attn_mask=t.ones(65,77,device="cuda",dtype=t.bool)),"mask"),
                          (args,dict(is_causal=True),"causal"),
                          (tuple(z[...,::2] for z in inputs(128)),{},"stride")]:
            fn,label = mw.select(*a,**kws)
            assert label == "stock/"+why,label
            kws.pop("algorithm",None)
            assert t.equal(fn(*a),mw.stock(*a,**kws))
            print(label)
        with FakeTensorMode() as mode:
            y = mw.op(*(mode.from_tensor(x) for x in args),0.125,1)
            assert y.is_contiguous() and y.shape == args[0].shape
        fn,_ = mw.select(*args)
        compiled = t.compile(fn,backend="eager",fullgraph=True)
        for n in (65,127,65):
            a = inputs(n=n)
            assert t.equal(fn(*a),compiled(*a))
        a = inputs(48)
        fb,_ = mw.select(*a)
        assert t.equal(fb(*a),t.compile(fb,backend="eager",fullgraph=True)(*a))
        print("Dynamo eager fullgraph, changed shapes and stock passed")
    t.cuda.synchronize()
    mw.close()
    assert not mw._cache


if __name__ == "__main__":
    main()
