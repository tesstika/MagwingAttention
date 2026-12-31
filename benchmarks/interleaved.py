"""Supplementary AB/BA timing for workloads with unequal sustained power.

Each slot consists of ten repetitions of the same arm order with 20 timed
calls per arm. Retain the individual bursts and apply the original median
clock and throttle exclusions to the pair. Keep these records separate
from the uninterrupted 200-call protocol.
"""
import json
import os
import random
from statistics import median
import sys
import time
from functools import partial

import torch as t
from torch.nn.attention import sdpa_kernel, SDPBackend
from extensions import calls
from workloads import inputs, mw, setup
from paired import emit, invalid, nv, sample


def paired(blocks, order):
    stream = t.cuda.current_stream()
    start,stop = [t.cuda.Event(enable_timing=True) for _ in range(2)]
    for name in order:
        for i in range(10):
            blocks[name][i%2]()
    stream.synchronize()
    records = {name:dict(samples=[],bursts=[]) for name in order}
    for name in order*10:
        group = records[name]
        group["samples"].append(sample())
        begin = time.perf_counter()
        start.record(stream)
        for i in range(20):
            blocks[name][i%2]()
        stop.record(stream)
        queued = time.perf_counter()
        stop.synchronize()
        done = time.perf_counter()
        group["samples"].append(sample())
        group["bursts"].append((start.elapsed_time(stop)*50,(done-begin)*5e4,(queued-begin)*5e4))
    for group in records.values():
        for i,key in enumerate(("us","wall","enqueue")):
            group[key] = sum(x[i] for x in group["bursts"])/10
        for key in ("sm","watts","temp"):
            group[key] = median(x[key] for x in group["samples"])
    return records


def bench(shape,kind,alg,complete,args=None):
    if len(complete)==16:
        return
    if kind=="score":
        if args is None:
            args = [inputs(shape),inputs(shape)]
        arms = dict(A=[partial(mw.stock,*x) for x in args],
                    B=[partial(mw.op,*x,shape[-1]**-.5,alg) for x in args])
    else:
        a,b,_,_ = zip(*(calls(shape,kind,alg) for _ in range(2)))
        arms = dict(A=a,B=b)
    stream = t.cuda.current_stream()
    for i in range(300):
        for name in "AB":
            arms[name][i%2]()
    stream.synchronize()
    schedule = ["AB","BA"]*8
    random.Random(2026+sum(shape)).shuffle(schedule)
    for index,names in enumerate(schedule):
        if index in complete:
            continue
        for attempt in range(3):
            if sample()["temp"]>=77:
                time.sleep(2)
                for i in range(32):
                    for name in "AB":
                        arms[name][i%2]()
                stream.synchronize()
            pair = paired(arms,names)
            reasons = invalid(pair["A"],pair["B"])
            emit(dict(kind=kind,alg=alg,shape=shape,index=index,order=names,
                      attempt=attempt,rejected=reasons,**pair))
            if not reasons:
                complete.add(index)
                break
    print(kind,alg,shape,len(complete),file=sys.stderr,flush=True)


@t.inference_mode()
def main():
    before = sample()
    if before["external"]>=1536:
        raise RuntimeError(before)
    setup()
    stream = t.cuda.Stream()
    emit(dict(before=before,torch=t.__version__,cuda=t.version.cuda,driver=nv.nvmlSystemGetDriverVersion(),
              gpu=t.cuda.get_device_name(),warm=300,prime=10,timed=200,bursts=10,
              layout="BLHD",dtype="float16",seed=2026))
    done = {}
    for path in filter(None,os.getenv("MW_RESUME","").split(os.pathsep)):
        with open(path,encoding="utf-8-sig") as file:
            for line in file:
                x = json.loads(line)
                if "index" in x and not x["rejected"]:
                    done.setdefault((x["kind"],x["alg"],tuple(x["shape"])),set()).add(x["index"])
    dit = [(1,24,4096,4096,128),(2,16,1024,1024,128),(2,20,4096,4096,64)]
    score = [(2,h,n,n,d) for d in mw.widths for h,n in ((20,1024),(10,4096))]+[dit[0]]
    with t.cuda.stream(stream), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for kind,shapes,algs in (("score",score,(2,)),("rotary",dit,(1,2))):
            for shape in shapes:
                for alg in algs:
                    bench(shape,kind,alg,done.get((kind,alg,shape),set()))
    stream.synchronize()
    mw.close()
    nv.nvmlShutdown()


if __name__=="__main__":
    main()
