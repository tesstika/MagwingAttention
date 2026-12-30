"""FP16, two rotating BLHD buffers. Requires pynvml and the budget helper."""
import ctypes as C
import functools
import importlib.metadata
import json
import os
import platform
import random
from statistics import median
import sys
import threading
import time
import pynvml as nv
import torch as t
from torch.nn.attention import sdpa_kernel, SDPBackend
from workloads import shapes, inputs, setup, mw, comparison, algorithm

now = time.perf_counter
budget = C.CDLL(str(mw.path.with_name("budget.dll")))
nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
mib = 2**20


def sample():
    values = (C.c_uint64*4)()
    assert budget.query_budget(values) == 0
    local,limit,shared,nonlocal_limit = [n/mib for n in values]
    mem = nv.nvmlDeviceGetMemoryInfo(gpu,version=nv.nvmlMemory_v2)
    util = nv.nvmlDeviceGetUtilizationRates(gpu)
    return dict(timestamp=now(), local=local, budget=limit, shared=shared,
                shared_budget=nonlocal_limit, used=mem.used/mib, driver_reserved=mem.reserved/mib, free=mem.free/mib,
                external=mem.used/mib-local, sm=nv.nvmlDeviceGetClockInfo(gpu,nv.NVML_CLOCK_SM),
                memory=nv.nvmlDeviceGetClockInfo(gpu,nv.NVML_CLOCK_MEM),
                watts=nv.nvmlDeviceGetPowerUsage(gpu)/1000, util=util.gpu, mem_util=util.memory,
                temp=nv.nvmlDeviceGetTemperature(gpu,nv.NVML_TEMPERATURE_GPU),
                mask=nv.nvmlDeviceGetCurrentClocksEventReasons(gpu))


def monitor(stop, samples):
    while not stop.wait(.055):
        samples.append(sample())


def arm(calls, count=200):
    stream = t.cuda.current_stream()
    start, stop = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
    t.cuda.reset_peak_memory_stats()
    for i in range(10):
        calls[i%2]()
    stream.synchronize()
    samples = [sample()]
    end = threading.Event()
    sampler = threading.Thread(target=monitor,args=(end,samples))
    sampler.start()
    try:
        begin = now()
        start.record(stream)
        for i in range(count):
            calls[i%2]()
        stop.record(stream)
        queued = now()
        stop.synchronize()
        done = now()
    finally:
        end.set()
        sampler.join()
    samples.append(sample())
    return dict(us=start.elapsed_time(stop)*1000/count, wall=(done-begin)*1e6/count,
                enqueue=(queued-begin)*1e6/count, allocated=t.cuda.max_memory_allocated()/mib,
                reserved=t.cuda.max_memory_reserved()/mib, samples=samples,
                sm=median(s["sm"] for s in samples), watts=median(s["watts"] for s in samples),
                temp=max(s["temp"] for s in samples))


def invalid(a,b):
    reasons = []
    samples = a["samples"]+b["samples"]
    if abs(a["sm"]-b["sm"]) > .02*a["sm"]:
        reasons.append("clock")
    shared = [s["shared"] for s in samples]
    if max(shared)-min(shared) > 64:
        reasons.append("shared")
    if max(s["external"] for s in samples) >= 1536:
        reasons.append("external")
    # Ignore idle transitions. Compare sustained throttling in either direction.
    if median([s["mask"] & ~1 for s in a["samples"]]) != median(
            [s["mask"] & ~1 for s in b["samples"]]):
        reasons.append("throttle")
    return reasons


def emit(record):
    print(json.dumps(record),flush=True)


def bench(shape, complete):
    args = [inputs(shape),inputs(shape)]
    if len(complete) == 16:
        return
    stream = t.cuda.current_stream()
    stream.synchronize()
    begin = now()
    fn,label = mw.select(*args[0],algorithm=algorithm)
    plan_us = (now()-begin)*1e6
    assert label.startswith("sm89")
    out = [t.empty(x[0].shape,device="cuda",dtype=x[0].dtype) for x in args]
    descriptor=mw.descriptor(*args[0],shape[-1]**-.5,algorithm=algorithm)
    plan,size=mw.P(),mw.U()
    assert not mw.dll.mw_create_plan_v1(C.byref(descriptor),C.byref(plan),C.byref(size))
    work=t.empty(size.value,device="cuda",dtype=t.uint8)
    base=mw.select(*args[0])[0] if comparison=="dense-e4m3" else mw.stock
    def direct(params):
        assert mw.dll.mw_run_v1(*params) == 0
    native = [functools.partial(direct,(plan,*(z.data_ptr() for z in x),y.data_ptr(),
                                        work.data_ptr() if size.value else None,size.value,stream.cuda_stream)) for x,y in zip(args,out)]
    calls = {"A":[functools.partial(base,*x) for x in args],
             "B":[functools.partial(fn,*x) for x in args]}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for i in range(300):
            for name in "AB":
                calls[name][i%2]()
        stream.synchronize()
    auto=arm([functools.partial(mw.stock,*x) for x in args])
    emit(dict(shape=shape,label=label,plan_us=plan_us,auto=auto,core=arm(native),
              scratch=size.value,comparison=comparison))
    assert not mw.dll.mw_destroy_plan_v1(plan)
    del native,work,out
    order = ["AB","BA"]*8
    random.Random(2026+sum(shape)).shuffle(order)
    # Retry misses in subsequent processes when executing a single sweep.
    attempts = int(os.getenv("MW_ATTEMPTS","8"))
    rewarm = float(os.getenv("MW_REWARM_SECONDS","2.75"))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for index,names in enumerate(order):
            if index in complete:
                continue
            for attempt in range(attempts):
                if attempt or sample()["temp"] >= 72:
                    time.sleep(2)
                    # Restore steady clocks after a cooldown before collecting samples.
                    until = now()+rewarm
                    while now() < until:
                        for i in range(16):
                            for name in "AB":
                                calls[name][i%2]()
                        stream.synchronize()
                pair = {name:arm(calls[name]) for name in names}
                reasons = invalid(pair["A"],pair["B"])
                emit(dict(shape=shape,index=index,order=names,comparison=comparison,attempt=attempt,
                          rejected=reasons,**pair))
                if not reasons:
                    break
            else:
                print("pending",shape,index,file=sys.stderr,flush=True)
    print("finished",shape,file=sys.stderr,flush=True)


@t.inference_mode()
def main():
    before = sample()
    processes = [(p.pid,p.usedGpuMemory) for p in nv.nvmlDeviceGetComputeRunningProcesses(gpu)]
    if before["external"] >= 1536:
        raise RuntimeError((before,processes))
    setup()
    stream = t.cuda.Stream()
    knobs = t.backends.cuda.matmul
    emit(dict(before=before,processes=processes,os=platform.platform(),cpu=platform.processor(),
              python=sys.version,exe=sys.executable,gil=sys._is_gil_enabled(),
              jit=sys._jit.is_enabled(),torch=t.__version__,torch_git=t.version.git_version,
              cuda=t.version.cuda,cudnn=t.backends.cudnn.version(),device=t.cuda.get_device_name(),
              sm=t.cuda.get_device_capability(),driver=nv.nvmlSystemGetDriverVersion(),
              tf32=knobs.allow_tf32,fp16_acc=knobs.allow_fp16_accumulation,
              reduced=knobs.allow_fp16_reduced_precision_reduction,
              deterministic=t.are_deterministic_algorithms_enabled(),inference=t.is_inference_mode_enabled(),
              stream=stream.cuda_stream,seed=2026,layout="BLHD",dtype="float16",comparison=comparison,
              warm=300,prime=10,timed=200,rewarm_seconds=float(os.getenv("MW_REWARM_SECONDS","2.75")),
              attempts=int(os.getenv("MW_ATTEMPTS","8")),packages={d.name:d.version for d in importlib.metadata.distributions()}))
    completed = {shape:set() for shape in shapes}
    for path in filter(None, os.getenv("MW_RESUME","").split(os.pathsep)):
        with open(path, encoding="utf-8-sig") as file:
            for line in file:
                record = json.loads(line)
                assert record.get("comparison","flash-dense")==comparison
                if "index" in record and not record["rejected"]:
                    completed[tuple(record["shape"])].add(record["index"])
    with t.cuda.stream(stream):
        for i,shape in enumerate(shapes):
            if len(sys.argv) == 1 or str(i) in sys.argv[1:]:
                bench(shape,completed[shape])
    stream.synchronize()
    mw.close()
    nv.nvmlShutdown()


if __name__ == "__main__":
    main()
