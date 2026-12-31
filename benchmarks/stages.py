"""Profile the first-party operator alone. CUPTI time and host submit overlap."""
import statistics as st
import time
import torch as t
from workloads import setup, inputs, mw

@t.inference_mode()
def run():
    setup()
    for b,h,n,d in ((2,10,4096,64),(2,10,4096,128),(1,24,4096,128),(1,16,8192,128)):
        q,k,v=inputs((b,h,n,n,d))
        for alg in (3,4):
            def op():
                return mw.op(q,k,v,d**-.5,alg)
            for _ in range(150): op()
            t.cuda.synchronize()
            host=[]
            for _ in range(96):
                begin=time.perf_counter_ns()
                op()
                host.append((time.perf_counter_ns()-begin)*.001)
            t.cuda.synchronize()
            with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(101):op()
                t.cuda.synchronize()
            print(b,h,n,d,alg,'host_us',st.median(host),flush=True)
            groups={}
            for e in prof.events():
                if e.device_type==t.autograd.DeviceType.CUDA:
                    groups.setdefault(e.name,[]).append(e.device_time_total)
            for name,us in groups.items():
                print(name,len(us),st.median(us[1:]),flush=True)
            assert groups
    mw.close()

if __name__=="__main__":
    run()
