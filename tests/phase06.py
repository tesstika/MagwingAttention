"""Clean-room sparse references, lazy torture, and paired GPU experiments.

Run with the locked sage_bench Python, -B, and candidate build on PYTHONPATH.
All evidence goes to --output; the source tree never receives raw results.
"""
import argparse
import ctypes as C
import gc
import itertools
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import time

import torch as t
import magwing_attn as mw
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[1]
P, U = mw.P, mw.U


class SparseDesc(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in ('size_bytes','version','broadcast','schedule')] + [
        ('dense',mw.Descriptor), ('row_ptr',P), ('col_idx',P),
        ('row_count',C.c_int64), ('nnz',C.c_int64), ('reserved',U*4)]


assert C.sizeof(SparseDesc) == 320


class Native:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.dll = C.CDLL(str(self.path))
        for name, args in dict(mw_create_plan_v1=[C.POINTER(mw.Descriptor),C.POINTER(P),C.POINTER(U)],
                               mw_run_v1=[P,P,P,P,P,P,U,P],mw_destroy_plan_v1=[P]).items():
            getattr(self.dll,name).argtypes=args
        if hasattr(self.dll,'magwing_attn_block_sparse_create'):
            self.dll.magwing_attn_block_sparse_create.argtypes=[C.POINTER(SparseDesc),C.POINTER(P)]
            self.dll.magwing_attn_block_sparse_forward.argtypes=[P,P,P,P,P,P,P]
            self.dll.magwing_attn_block_sparse_destroy.argtypes=[P]

    def dense(self, args, alg):
        return Dense(self,args,alg)

    def sparse(self,args,rows,cols,broadcast=True,schedule=False):
        return Sparse(self,args,rows,cols,broadcast,schedule)


class Dense:
    def __init__(self,native,args,alg):
        self.native,self.args=native,args
        self.out=t.empty_like(args[0],memory_format=t.contiguous_format)
        self.desc=mw.descriptor(*args,args[0].size(-1)**-.5,self.out,alg)
        self.plan,self.size=P(),U()
        assert not native.dll.mw_create_plan_v1(C.byref(self.desc),C.byref(self.plan),C.byref(self.size))
        self.work=t.empty(self.size.value,device='cuda',dtype=t.uint8) if self.size.value else None

    def __call__(self):
        assert not self.native.dll.mw_run_v1(self.plan,*(x.data_ptr() for x in self.args),self.out.data_ptr(),
            self.work.data_ptr() if self.work is not None else None,self.size.value,t.cuda.current_stream().cuda_stream)
        return self.out

    def close(self):
        if self.plan:
            assert not self.native.dll.mw_destroy_plan_v1(self.plan)
            self.plan=P()


class Sparse:
    def __init__(self,native,args,rows,cols,broadcast,schedule):
        self.native,self.args=native,args
        self.out=t.empty_like(args[0],memory_format=t.contiguous_format)
        self.lse=t.empty(args[0].shape[:3],device='cuda',dtype=t.float32)
        self.desc=SparseDesc(320,1,int(broadcast),int(schedule))
        self.desc.dense=mw.descriptor(*args,args[0].size(-1)**-.5,self.out)
        self.desc.row_ptr=rows.data_ptr(); self.desc.col_idx=cols.data_ptr()
        self.desc.row_count=rows.numel()-1; self.desc.nnz=cols.numel()
        self.rows,self.cols=rows,cols
        self.plan=P()
        assert not native.dll.magwing_attn_block_sparse_create(C.byref(self.desc),C.byref(self.plan))

    def __call__(self):
        assert not self.native.dll.magwing_attn_block_sparse_forward(self.plan,
            *(x.data_ptr() for x in self.args),self.out.data_ptr(),self.lse.data_ptr(),t.cuda.current_stream().cuda_stream)
        return self.out

    def close(self):
        if self.plan:
            assert not self.native.dll.magwing_attn_block_sparse_destroy(self.plan)
            self.plan=P()


def emit(record):
    with CONFIG.output.open('a',encoding='utf8') as fp:
        print(json.dumps(record,allow_nan=False),file=fp)


def inputs(shape,dt=t.float16):
    return tuple(t.randn(shape,device='cuda',dtype=dt) for _ in range(3))


def csr(n,kind,heads=1,density=.25,descending=False):
    blocks=(n+63)//64
    rows=[0]; cols=[]
    rng=random.Random(2026+n+heads)
    for head in range(heads):
        for q in range(blocks):
            if kind=='full': active=list(range(blocks))
            elif kind=='empty': active=[]
            elif kind.startswith('local'): active=list(range(max(0,q-int(kind[5:])+1),q+1))
            elif kind=='sink': active=sorted({0,*range(max(0,q-3),q+1)})
            elif kind=='band': active=sorted({*range(0,blocks,8),*range(max(0,q-1),min(blocks,q+2))})
            elif kind=='uneven':
                # Dense heads, genuinely uneven rows, and empty rows.
                active=(list(range(blocks)) if head%4==0 else [] if q%11==0 else
                        sorted(rng.sample(range(blocks),max(1,blocks//8))))
            elif kind=='ragged':
                active=list(range(blocks)) if head%4==0 else sorted(rng.sample(range(blocks),max(1,blocks//8)))
            else: active=sorted(rng.sample(range(blocks),max(1,round(blocks*density))))
            if descending: active=active[::-1]
            cols.extend(active); rows.append(len(cols))
    return t.tensor(rows,dtype=t.int32),t.tensor(cols,dtype=t.int32)


def reference(args,rows,cols,broadcast):
    q,k,v=[x.float() for x in args]
    b,h,n,d=q.shape
    mask=t.zeros((1 if broadcast else b*h,(n+63)//64,k.size(2)),device='cuda',dtype=t.bool)
    rp,ci=rows.tolist(),cols.tolist()
    for head in range(mask.size(0)):
        for qb in range(mask.size(1)):
            r=head*mask.size(1)+qb
            for col in ci[rp[r]:rp[r+1]]:
                mask[head,qb,col*64:min((col+1)*64,k.size(2))]=True
    outputs=[]; lses=[]
    for begin in range(0,n,128):
        x=(q[:,:,begin:begin+128] @ k.transpose(-2,-1))*(d**-.5)
        ids=t.arange(begin,min(begin+128,n),device='cuda')//64
        keep=mask[:,ids].reshape((1,1,-1,k.size(2)) if broadcast else (b,h,-1,k.size(2)))
        x=x.masked_fill(~keep,-t.inf)
        lse=x.logsumexp(-1)
        p=t.where(t.isfinite(lse)[...,None],(x-lse[...,None]).exp(),0.)
        outputs.append(p @ v); lses.append(lse)
    return t.cat(outputs,2),t.cat(lses,2)


def check(actual,target,dt):
    assert t.isfinite(actual).all()
    diff=(actual.float()-target).abs()
    limit=.005 if dt==t.float16 else .04
    assert diff.max()<=limit,(diff.max().item(),limit)
    return diff.max().item()


def sparse_suite():
    native=Native(ROOT/'build06/magwing_attn.dll')
    num=0
    for n,dt,d,kind in itertools.product((127,128,129,1000,4096,8192,16384),mw.types,
                                       (64,80,128,160),('full','empty','local2','local4','local8','sink','band','uneven')):
        args=inputs((1,2,n,d),dt)
        broadcast=kind!='uneven'
        rows,cols=csr(n,kind,heads=1 if broadcast else 2,descending=(n%2==1))
        target,lse=reference(args,rows,cols,broadcast)
        arms=[]; results=[]
        for scheduled in (False,True):
            arm=native.sparse(args,rows,cols,broadcast,scheduled); arms.append(arm)
            y=arm()
            err=check(y,target,dt)
            assert t.equal(t.isneginf(arm.lse),t.isneginf(lse))
            valid=t.isfinite(lse)
            le=(arm.lse[valid]-lse[valid]).abs().max().item() if valid.any() else 0.
            assert le<3e-4,le
            if kind=='empty': assert t.count_nonzero(y)==0 and not t.isnan(arm.lse).any()
            if kind=='full':
                dense=native.dense(args,1); dense()
                check(y,dense.out.float(),dt); dense.close()
            results.append(dict(schedule=scheduled,error=err,lse_error=le))
        assert t.equal(arms[0].out,arms[1].out) and t.equal(arms[0].lse,arms[1].lse)
        t.cuda.synchronize()
        for arm in arms: arm.close()
        num+=1
        emit(dict(test='sparse',n=n,d=d,dtype=str(dt),kind=kind,results=results,passed=True))
        if num%16==0: print('sparse',num,flush=True)
    # Native and dispatcher capture use distinct plans. Replay checks are queued
    # on-device for every replay, not just the final state.
    for scheduled in (False,True):
        args=inputs((1,4,129,128))
        rows,cols=csr(129,'uneven',4)
        arm=native.sparse(args,rows,cols,False,scheduled)
        expected=arm().clone(); expected_lse=arm.lse.clone()
        stream=t.cuda.Stream(); stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            for _ in range(3): arm()
        t.cuda.current_stream().wait_stream(stream)
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=stream): arm()
        checks=[]
        for i in range(1000):
            graph.replay(); checks.extend((t.equal(arm.out,expected),t.equal(arm.lse,expected_lse)))
        assert all(checks)
        del graph
        t.cuda.synchronize(); arm.close()
        out,lse=mw.block_sparse_forward(*args,rows,cols,128**-.5,False,scheduled)
        assert t.equal(out,expected) and t.equal(lse,expected_lse)
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=stream):
            out,lse=mw.block_sparse_forward(*args,rows,cols,128**-.5,False,scheduled)
        checks=[]
        for i in range(1000):
            graph.replay(); checks.extend((t.equal(out,expected),t.equal(lse,expected_lse)))
        assert all(checks)
        del graph
        emit(dict(test='graphs',scheduled=scheduled,replays=1000,native=True,torch=True,passed=True))
    print('sparse complete',num,flush=True)


def torture():
    # Exercise exact score patterns in unquantized M1 and check quantized paths
    # separately against baseline: their existing unquantized gate is known bad.
    base=Native(ROOT/'build051/magwing_attn.dll')
    for label in ('tau0','tau2','tau4','tau8','row0'):
        native=Native(ROOT/f'build06-{label}/magwing_attn.dll')
        for n,dt,d,mode in itertools.product((129,8192,16384),mw.types,(64,128),('creep','jump','cancel','tail','prefix')):
            args=list(inputs((1,1,n,d),dt)); q,k,v=args
            if mode in ('creep','jump'):
                q.zero_(); q[...,0]=1
                k.zero_()
                logit=(t.arange(n,device='cuda')//32)*.4
                if mode=='jump': logit=(t.arange(n,device='cuda')>=n//2).float()*40
                # score = QK/sqrt(D). Convert base-two increments to
                # natural scores; the giant jump is already natural-log 40.
                k[...,0]=logit*math.sqrt(d)*(math.log(2) if mode=='creep' else 1.)
            if mode=='cancel':
                q.zero_(); k.zero_(); v[:,:,1::2]=-v[:,:,::2][:,:,:n//2]
                v[:,:,-1]=0
            if mode=='tail':
                backing=[]
                for tensor in (q,k,v):
                    raw=t.full((1,1,n+64,d),t.nan,device='cuda',dtype=dt)
                    raw[:,:,:n]=tensor; raw[:,:,n+32:]=-t.inf
                    backing.append(raw.flatten()[:n*d].view(1,1,n,d))
                args=backing; q,k,v=args
            rows,cols=csr(n,'full')
            if mode=='prefix':
                # First two Q blocks are entirely empty, later blocks skip
                # the initial key blocks. No score or V read from masked KV.
                blocks=(n+63)//64
                rp=[0]; ci=[]
                for qb in range(blocks):
                    if qb>=2: ci.extend(range(2,blocks))
                    rp.append(len(ci))
                rows=t.tensor(rp,dtype=t.int32); cols=t.tensor(ci,dtype=t.int32)
            target,lse=reference(args,rows,cols,True)
            arm=native.sparse(args,rows,cols,True,False); y=arm()
            error=check(y,target,dt)
            valid=t.isfinite(lse)
            le=(lse[valid]-arm.lse[valid]).abs().max().item() if valid.any() else 0.
            assert le<.006,(label,mode,n,le)
            assert t.equal(t.isneginf(lse),t.isneginf(arm.lse))
            t.cuda.synchronize(); arm.close()
            # Compare quantized outputs with their actual quantized control.
            # Positive tau changes P rounding and is evaluated, not assumed exact.
            delta=[]
            if mode!='prefix':
                for alg in (1,3,4):
                    a=base.dense(args,alg); b=native.dense(args,alg)
                    a(); b()
                    finite=t.isfinite(b.out).all().item()
                    diff=(a.out.float()-b.out.float()).abs().max().item()
                    delta.append(dict(algorithm=alg,finite=finite,baseline_delta=diff))
                    assert finite
                    t.cuda.synchronize(); a.close(); b.close()
            emit(dict(test='torture',label=label,n=n,d=d,dtype=str(dt),mode=mode,error=error,lse_error=le,delta=delta,passed=True))
        print('torture',label,flush=True)


def contracts():
    native=Native(mw.path)
    args=inputs((1,2,129,64))
    rows,cols=csr(129,'full')
    arm=native.sparse(args,rows,cols,True,False)
    # Header fields and CSR errors must be rejected synchronously, with a
    # null plan. All pointers below refer to valid host allocations.
    for field,value in (('size_bytes',0),('version',2),('broadcast',2),('schedule',2),('row_count',2),('nnz',-1)):
        x=SparseDesc.from_buffer_copy(arm.desc)
        setattr(x,field,value)
        plan=P(1)
        assert native.dll.magwing_attn_block_sparse_create(C.byref(x),C.byref(plan)) and not plan.value
    for rp,ci in (([1,3,6,9],cols.tolist()),([0,4,3,9],cols.tolist()),
                  ([0,3,6,9],[0,0,2]*3),([0,3,6,9],[0,2,1]*3),([0,3,6,9],[0,1,3]*3)):
        r=t.tensor(rp,dtype=t.int32); c=t.tensor(ci,dtype=t.int32)
        x=SparseDesc.from_buffer_copy(arm.desc); x.row_ptr=r.data_ptr(); x.col_idx=c.data_ptr()
        plan=P(1)
        assert native.dll.magwing_attn_block_sparse_create(C.byref(x),C.byref(plan))==2 and not plan.value
    native.dll.magwing_attn_block_sparse_forward.restype=C.c_int32
    q,k,v=args
    for out,lse in ((q.data_ptr(),arm.lse.data_ptr()),(arm.out.data_ptr(),q.data_ptr()),
                    (arm.out.data_ptr(),arm.out.data_ptr()),(arm.out.data_ptr()+2,arm.lse.data_ptr())):
        assert native.dll.magwing_attn_block_sparse_forward(arm.plan,q.data_ptr(),k.data_ptr(),v.data_ptr(),out,lse,
                        t.cuda.current_stream().cuda_stream)==2
    arm.close()
    for dt,d in itertools.product(mw.types,(64,128)):
        q=t.randn(1,129,2,d,device='cuda',dtype=dt).transpose(1,2)
        k,v=[t.randn(1,77,2,d,device='cuda',dtype=dt).transpose(1,2) for _ in range(2)]
        rp=t.tensor([0,2,4,6],dtype=t.int32); ci=t.tensor([0,1]*3,dtype=t.int32)
        expected,lse=reference((q,k,v),rp,ci,True)
        a=native.sparse((q,k,v),rp,ci,True,True)
        check(a(),expected,dt)
        assert (a.lse-lse).abs().max()<3e-4
        t.cuda.synchronize(); a.close()
        emit(dict(test='cross_blhd',dtype=str(dt),d=d,nq=129,nk=77,passed=True))
    for d,n,seed in itertools.product((64,80,128,160),(1024,4096),(42,1337,2026)):
        t.manual_seed(seed)
        args=list(inputs((1,1,n,d))); args[2].zero_()
        for alg in (1,3,4):
            a=native.dense(args,alg); out=a()
            assert t.isfinite(out).all() and t.count_nonzero(out)==0
            t.cuda.synchronize(); a.close()
            emit(dict(test='zero',d=d,n=n,seed=seed,algorithm=alg,passed=True))
    emit(dict(test='contracts',invalid_descriptors=11,invalid_outputs=4,passed=True))


def graphs_long():
    native=Native(ROOT/'build06/magwing_attn.dll')
    for n,dt,scheduled in itertools.product((8192,16384),mw.types,(False,True)):
        args=inputs((1,4,n,128),dt)
        rows,cols=csr(n,'uneven',4)
        arm=native.sparse(args,rows,cols,False,scheduled)
        expected=arm().clone(); expected_lse=arm.lse.clone()
        graph=capture(arm)
        for i in range(1000):
            graph.replay()
            assert t.equal(arm.out,expected) and t.equal(arm.lse,expected_lse)
        del graph
        t.cuda.synchronize(); arm.close()
        # Also capture through the stable dispatcher with its owned plan.
        def call():
            nonlocal result
            result=mw.block_sparse_forward(*args,rows,cols,128**-.5,False,scheduled)
        result=None
        graph=capture(call)
        for i in range(1000):
            graph.replay()
            assert t.equal(result[0],expected) and t.equal(result[1],expected_lse)
        del graph
        emit(dict(test='graphs_long',n=n,dtype=str(dt),scheduled=scheduled,replays=1000,
                  native=True,torch=True,passed=True))
        print('long graphs',n,dt,scheduled,flush=True)


def quant_creep():
    base=Native(ROOT/'build051/magwing_attn.dll')
    for label in ('tau0','tau2','tau4','tau8','row0'):
        native=Native(ROOT/f'build06-{label}/magwing_attn.dll')
        for n,dt,d,alg in itertools.product((8192,16384),mw.types,(64,128),(3,4)):
            tile=64 if d==64 or alg==4 else 32
            q,k,v=inputs((1,1,n,d),dt)
            q.zero_(); q[...,0]=1; k.zero_()
            k[...,0]=(t.arange(n,device='cuda')//tile)*.4*math.sqrt(d)*math.log(2)
            a=base.dense((q,k,v),alg); b=native.dense((q,k,v),alg)
            a(); b()
            assert t.isfinite(a.out).all() and t.isfinite(b.out).all()
            delta=(a.out.float()-b.out.float()).abs().max().item()
            target=(k[0,0,:,0].float()*(d**-.5)).softmax(0) @ v[0,0].float()
            error=(b.out.float()-target).abs().max().item()
            baseline_error=(a.out.float()-target).abs().max().item()
            t.cuda.synchronize(); a.close(); b.close()
            emit(dict(test='quant_creep',label=label,n=n,d=d,dtype=str(dt),algorithm=alg,
                      physical_tile=tile,log2_increment=.4,baseline_delta=delta,
                      fp32_error=error,baseline_fp32_error=baseline_error,passed=True))


def torch_edges():
    for n,dt,d,scheduled in itertools.product((127,129),mw.types,(64,128),(False,True)):
        args=inputs((1,2,n,d),dt)
        rows=t.zeros((n+63)//64+1,dtype=t.int32)
        cols=t.empty(0,dtype=t.int32)
        out,lse=mw.block_sparse_forward(*args,rows,cols,d**-.5,True,scheduled)
        assert t.count_nonzero(out)==0 and t.isneginf(lse).all()
        emit(dict(test='torch_empty',n=n,d=d,dtype=str(dt),scheduled=scheduled,passed=True))
    for dt,d,broadcast,scheduled in itertools.product(mw.types,(64,128),(False,True),(False,True)):
        q=t.randn(2,129,3,d,device='cuda',dtype=dt).transpose(1,2)
        k,v=[t.randn(2,77,3,d,device='cuda',dtype=dt).transpose(1,2) for _ in range(2)]
        rp=[0]; ci=[]
        for r in range(3*(1 if broadcast else 6)):
            if r%5: ci.extend([1,0] if r%3==0 else [r%2])
            rp.append(len(ci))
        rows=t.tensor(rp,dtype=t.int32); cols=t.tensor(ci,dtype=t.int32)
        expected,target_lse=reference((q,k,v),rows,cols,broadcast)
        out,lse=mw.block_sparse_forward(q,k,v,rows,cols,d**-.5,broadcast,scheduled)
        check(out,expected,dt)
        valid=t.isfinite(target_lse)
        assert t.equal(t.isneginf(lse),t.isneginf(target_lse)) and (lse[valid]-target_lse[valid]).abs().max()<3e-4
        emit(dict(test='torch_batched_cross',b=2,h=3,nq=129,nk=77,d=d,dtype=str(dt),
                  broadcast=broadcast,scheduled=scheduled,passed=True))


def telemetry():
    import pynvml as nv
    h=nv.nvmlDeviceGetHandleByIndex(0)
    return dict(sm=nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM),
                temp=nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU),
                watts=nv.nvmlDeviceGetPowerUsage(h)/1000,
                throttle=nv.nvmlDeviceGetCurrentClocksEventReasons(h),
                used_mib=nv.nvmlDeviceGetMemoryInfo(h,version=nv.nvmlMemory_v2).used/2**20,
                peak_allocated_mib=t.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=t.cuda.max_memory_reserved()/2**20)


def capture(fn):
    stream=t.cuda.Stream(); stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3): fn()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph,stream=stream): fn()
    return graph


def timing(graph,count=30):
    for _ in range(4): graph.replay()
    a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
    before=telemetry()
    a.record()
    for _ in range(count): graph.replay()
    b.record(); b.synchronize()
    return dict(us=a.elapsed_time(b)*1000/count,before=before,after=telemetry())


def pairs(graphs,metadata,rounds=8):
    # Each candidate/control pair gets alternating AB then BA. Keep every
    # sample, flag clock mismatch, never silently discard or cherry-pick.
    for name in list(graphs)[1:]:
        for i in range(rounds):
            order=('control',name) if i%2==0 else (name,'control')
            results={key:timing(graphs[key]) for key in order}
            clocks=[v[s]['sm'] for v in results.values() for s in ('before','after')]
            emit(dict(test='timing',**metadata,candidate=name,index=i,order=order,
                      flagged_clock=max(clocks)-min(clocks)>.02*max(clocks),results=results))


def lazy_bench():
    base=Native(ROOT/'build051/magwing_attn.dll')
    variants={label:Native(ROOT/f'build06-{label}/magwing_attn.dll') for label in ('tau0','tau2','tau4','tau8','row0')}
    for n,d,dt in itertools.product((1024,4096,8192,16384),(64,80,128,160),mw.types):
        if n==16384 and d!=128: continue
        b,h=(1,16) if n==16384 else (2,10)
        args=inputs((b,h,n,d),dt)
        for alg in (1,3,4):
            arms={'control':base.dense(args,alg),**{label:obj.dense(args,alg) for label,obj in variants.items()}}
            graphs={label:capture(arm) for label,arm in arms.items()}
            for label,arm in arms.items():
                arm()
                finite=t.isfinite(arm.out).all().item()
                delta=(arm.out.float()-arms['control'].out.float()).abs().max().item()
                emit(dict(test='lazy_delta',shape=[b,h,n,d],dtype=str(dt),algorithm=alg,label=label,finite=finite,delta=delta))
            pairs(graphs,dict(experiment='lazy',shape=[b,h,n,d],dtype=str(dt),algorithm=alg))
            graphs.clear(); gc.collect(); t.cuda.synchronize()
            for arm in arms.values(): arm.close()
        print('lazy bench',n,d,dt,flush=True)


def baseline_bench():
    base=Native(ROOT/'build051/magwing_attn.dll')
    native=Native(ROOT/'build06/magwing_attn.dll')
    for n,d,dt in itertools.product((1024,4096,8192,16384),(64,80,128,160),mw.types):
        if n==16384 and d!=128: continue
        b,h=(1,16) if n==16384 else (2,10)
        args=inputs((b,h,n,d),dt)
        for alg in (1,3,4):
            a=base.dense(args,alg); c=native.dense(args,alg)
            graphs=dict(control=capture(a),standard=capture(c))
            assert t.equal(a(),c()),(n,d,dt,alg)
            pairs(graphs,dict(experiment='standard',shape=[b,h,n,d],dtype=str(dt),algorithm=alg))
            graphs.clear(); gc.collect(); t.cuda.synchronize(); a.close(); c.close()
        print('standard bench',n,d,dt,flush=True)


def build_bench():
    native=Native(ROOT/'build06/magwing_attn.dll')
    shapes=((2,10,4096,64),(2,10,4096,128),(1,16,8192,128),(1,8,16384,128))
    buckets=[(shape,density,False) for shape in shapes
             for density in ((1.,.5,.25,.125) if shape[2]<16384 else (.5,.25,.125,.0625))]
    buckets += [((1,h,n,128),None,True) for n,h in ((8192,16),(16384,8))]
    for shape,density,ragged in buckets:
        b,h,n,d=shape; args=inputs(shape)
        for i in range(8):
            start=time.perf_counter()
            rows,cols=csr(n,'ragged' if ragged else 'random',h if ragged else 1,density or .25)
            csr_us=(time.perf_counter()-start)*1e6
            measured={}
            order=(False,True) if i%2==0 else (True,False)
            for scheduled in order:
                start=time.perf_counter(); arm=native.sparse(args,rows,cols,not ragged,scheduled)
                measured['sorted' if scheduled else 'static']=(time.perf_counter()-start)*1e6
                arm.close(); del arm
            emit(dict(test='build',shape=shape,density=density,ragged=ragged,index=i,
                      order=order,csr_us=csr_us,**measured))


def ragged_events():
    native=Native(ROOT/'build06/magwing_attn.dll')
    for n,h in ((8192,16),(16384,8)):
        args=inputs((1,h,n,128)); rows,cols=csr(n,'ragged',h)
        a=native.sparse(args,rows,cols,False,False); b=native.sparse(args,rows,cols,False,True)
        graphs=dict(control=capture(a),sorted=capture(b))
        events=[(t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)) for _ in range(512)]
        # Initialize all event handles before any timed replay.
        for start,stop in events: start.record(); stop.record()
        for _ in range(50):
            graphs['control'].replay(); graphs['sorted'].replay()
        t.cuda.synchronize()
        cursor=0
        for chunk in range(16):
            before=telemetry(); pending=[]
            for slot in range(16):
                index=chunk*16+slot
                order=('control','sorted') if index%2==0 else ('sorted','control')
                measured={}
                for name in order:
                    start,stop=events[cursor]; cursor+=1
                    start.record(); graphs[name].replay(); stop.record()
                    measured[name]=(start,stop)
                pending.append((index,order,measured))
            stop.synchronize(); after=telemetry()
            flagged=abs(before['sm']-after['sm'])>.02*max(before['sm'],after['sm'])
            for index,order,measured in pending:
                results={name:dict(us=start.elapsed_time(stop)*1000,before=before,after=after)
                         for name,(start,stop) in measured.items()}
                emit(dict(test='timing',experiment='ragged_events',shape=[1,h,n,128],index=index,
                          order=order,chunk=chunk,flagged_clock=flagged,results=results))
        graphs.clear(); gc.collect(); t.cuda.synchronize(); a.close(); b.close()
        print('individual ragged events',n,'256 AB/BA pairs',flush=True)


def sparse_bench():
    native=Native(ROOT/'build06/magwing_attn.dll')
    for b,h,n,d in ((2,10,4096,64),(2,10,4096,128),(1,16,8192,128),(1,8,16384,128)):
        args=inputs((b,h,n,d))
        for density in ((1.,.5,.25,.125) if n<16384 else (.5,.25,.125,.0625)):
            builds=[]; plans=[]; sorts=[]
            for _ in range(7):
                start=time.perf_counter(); rows,cols=csr(n,'random',density=density)
                builds.append((time.perf_counter()-start)*1e6)
                start=time.perf_counter(); arm=native.sparse(args,rows,cols,True,False)
                plans.append((time.perf_counter()-start)*1e6)
                start=time.perf_counter(); scheduled=native.sparse(args,rows,cols,True,True)
                sorts.append((time.perf_counter()-start)*1e6)
                arm.close(); scheduled.close()
            csr_us=median(builds); plan_us=median(plans); scheduled_us=median(sorts)
            arm=native.sparse(args,rows,cols,True,False)
            scheduled=native.sparse(args,rows,cols,True,True)
            dense=native.dense(args,1); mixed=native.dense(args,4)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                # Flash is intentionally full dense: its result differs under
                # a sparse mask. This compares work removed, not an exact mask backend.
                graphs=dict(control=capture(lambda:mw.stock(*args)),sparse=capture(arm),scheduled=capture(scheduled),M1=capture(dense),M4=capture(mixed))
            pairs(graphs,dict(experiment='sparse',shape=[b,h,n,d],density=density,
                             csr_us=csr_us,plan_us=plan_us,scheduled_plan_us=scheduled_us,
                             build_samples=builds,plan_samples=plans,sorted_samples=sorts))
            graphs.clear(); gc.collect(); t.cuda.synchronize()
            for obj in (arm,scheduled,dense,mixed): obj.close()
        print('sparse bench',b,h,n,d,flush=True)
    for n,h in ((8192,16),(16384,8)):
        args=inputs((1,h,n,128))
        start=time.perf_counter(); rows,cols=csr(n,'ragged',h)
        csr_us=(time.perf_counter()-start)*1e6
        build=[]; sorted_build=[]
        for _ in range(7):
            start=time.perf_counter(); a=native.sparse(args,rows,cols,False,False)
            build.append((time.perf_counter()-start)*1e6)
            start=time.perf_counter(); b=native.sparse(args,rows,cols,False,True)
            sorted_build.append((time.perf_counter()-start)*1e6)
            a.close(); b.close()
        a=native.sparse(args,rows,cols,False,False); b=native.sparse(args,rows,cols,False,True)
        graphs=dict(control=capture(a),sorted=capture(b))
        pairs(graphs,dict(experiment='ragged',shape=[1,h,n,128],csr_us=csr_us,
                         plan_us=median(build),scheduled_plan_us=median(sorted_build)),rounds=32)
        graphs.clear(); gc.collect(); t.cuda.synchronize(); a.close(); b.close()


@t.inference_mode()
def main():
    t.manual_seed(2026)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    t.backends.cuda.matmul.allow_fp16_accumulation=False
    import pynvml as nv
    nv.nvmlInit()
    emit(dict(test='environment',torch=t.__version__,cuda=t.version.cuda,gpu=t.cuda.get_device_name(),
              driver=nv.nvmlSystemGetDriverVersion(),python=os.sys.executable,seed=2026,telemetry=telemetry(),mode=CONFIG.mode))
    globals()[CONFIG.mode]()
    t.cuda.synchronize(); mw.close(); nv.nvmlShutdown()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('sparse_suite','torture','lazy_bench','sparse_bench','baseline_bench','build_bench','contracts','graphs_long','quant_creep','torch_edges','ragged_events'))
    parser.add_argument('--output',type=Path,required=True)
    CONFIG=parser.parse_args()
    main()
