"""Static KV and fused rotary comparisons with forced Flash on BLHD FP16."""
from functools import partial
import itertools
import json
import os
import random
import sys
import time

import torch as t
from torch.nn.attention import sdpa_kernel, SDPBackend
from paired import arm, emit, invalid, nv, sample
from workloads import inputs, mw, setup


def baseline(q,k,v,cq,sq,ck,sk,gq,gk,eps):
    def transform(x,c,s,g):
        y = t.nn.functional.rms_norm(x.float(),(x.size(-1),),g,eps)
        a,b = y[...,::2], y[...,1::2]
        return t.stack((a*c-b*s,a*s+b*c),-1).flatten(-2).to(x.dtype)
    return mw.stock(transform(q,cq,sq,gq),transform(k,ck,sk,gk),v)


def calls(shape,kind,alg):
    b,h,n,m,d = shape
    q,k,v = inputs(shape)
    scale = d**-.5
    if kind=="rotary":
        angle = t.randn(n,d//2,device="cuda")
        c,s = angle.cos(),angle.sin()
        weights = [1+.1*t.randn(d,device="cuda") for _ in range(2)]
        args = (q,k,v,c,s,c,s,*weights,1e-6)
        return (partial(baseline,*args),partial(mw.rotary,*args,0,scale,alg),None,None)
    pack = partial(mw.prepare_kv,k,v,alg)
    if kind=="reuse24":
        def batch_stock():
            for _ in range(24):
                mw.stock(q,k,v)

        def batch_candidate():
            data = pack()
            for _ in range(24):
                mw.sdpa_prepacked(q,data,m,scale,alg)
        return batch_stock,batch_candidate,None,None
    cache = pack()
    return (partial(mw.stock,q,k,v),partial(mw.sdpa_prepacked,q,cache,m,scale,alg),
            pack,partial(mw.op,q,k,v,scale,alg))


def bench(shape,kind,alg,completed):
    if len(completed)==16:
        return
    a,b,pack,regular = zip(*(calls(shape,kind,alg) for _ in range(2)))
    fns = {"A":a,"B":b}
    stream = t.cuda.current_stream()
    for i in range(14 if kind=="reuse24" else 300):
        for name in "AB":
            fns[name][i%2]()
    stream.synchronize()
    meta = dict(shape=shape,kind=kind,alg=alg)
    if kind=="kv":
        emit(dict(**meta,prepare=arm(pack),regular=arm(regular)))
    order = ["AB","BA"]*8
    random.Random(2026+sum(shape)).shuffle(order)
    for index,names in enumerate(order):
        if index in completed:
            continue
        if sample()["temp"]>=72:
            time.sleep(2)
            until = time.perf_counter()+float(os.getenv("MW_REWARM_SECONDS","0.1"))
            while time.perf_counter()<until:
                for i in range(2 if kind=="reuse24" else 16):
                    for name in "AB":
                        fns[name][i%2]()
                stream.synchronize()
        pair = {name:arm(fns[name],8 if kind=="reuse24" else 200) for name in names}
        if kind=="reuse24":
            for result in pair.values():
                for metric in ("us","wall","enqueue"):
                    result[metric] /= 24
        reasons = invalid(pair["A"],pair["B"])
        emit(dict(**meta,index=index,order=names,rejected=reasons,**pair))
    print("finished",kind,alg,shape,file=sys.stderr,flush=True)


@t.inference_mode()
def main():
    before = sample()
    if before["external"]>=1536:
        raise RuntimeError(before)
    setup()
    stream = t.cuda.Stream()
    reuse = "--reuse24" in sys.argv
    emit(dict(before=before,torch=t.__version__,cuda=t.version.cuda,driver=nv.nvmlSystemGetDriverVersion(),
              gpu=t.cuda.get_device_name(),rewarm_seconds=float(os.getenv("MW_REWARM_SECONDS","0.1")),
              warm=336 if reuse else 300,prime=240 if reuse else 10,timed=192 if reuse else 200,
              reuse=24 if reuse else 1,layout="BLHD",dtype="float16"))
    done = {}
    for path in filter(None,os.getenv("MW_RESUME","").split(os.pathsep)):
        with open(path,encoding="utf-8-sig") as file:
            for line in file:
                x = json.loads(line)
                if "index" in x and not x["rejected"]:
                    done.setdefault((x["kind"],x["alg"],tuple(x["shape"])),set()).add(x["index"])
    cross = [(2,h,n,m,d) for (h,n),m,d in itertools.product(
             ((10,4096),(20,1024)),(77,231),(64,128))]
    dit = [(1,24,4096,4096,128),(2,16,1024,1024,128),(2,20,4096,4096,64)]
    with t.cuda.stream(stream), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        groups = [("reuse24",cross)] if reuse else [("kv",cross),("rotary",dit)]
        for kind,shapes in groups:
            for shape,alg in itertools.product(shapes,(1,2)):
                bench(shape,kind,alg,done.get((kind,alg,shape),set()))
    stream.synchronize()
    mw.close()
    nv.nvmlShutdown()


if __name__=="__main__":
    main()
