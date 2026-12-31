"""Forced Flash and conversion-inclusive dense, INT8 and mixed precision."""
import json
import os
import torch as t
from torch.nn.attention import sdpa_kernel, SDPBackend
from workloads import inputs, mw, setup
from paired import emit, nv, sample
from interleaved import bench


def accuracy(shape,args):
    scale=shape[-1]**-.5
    for i,(q,k,v) in enumerate(args):
        kt=k.float().transpose(-1,-2)
        vf=v.float()
        ref=t.cat([((chunk.float() @ kt)*scale).softmax(-1) @ vf
                   for chunk in q.split(256,2)],2).double()
        for alg in (0,1,3,4):
            out=(mw.stock(q,k,v) if not alg else mw.op(q,k,v,scale,alg)).double()
            diff=out-ref
            def norm(x):
                return t.linalg.vector_norm(x,dim=(-2,-1))
            heads=t.stack((diff.abs().amax((-2,-1)),norm(diff)/norm(ref),
                           (ref*out).sum((-2,-1))/(norm(out)*norm(ref))),-1)
            assert t.isfinite(heads).all()
            emit(dict(shape=shape,alg=alg,buffer=i,heads=heads.flatten(0,1).tolist()))


@t.inference_mode()
def main():
    before=sample()
    if before["external"]>=1536:
        raise RuntimeError(before)
    setup()
    stream=t.cuda.Stream()
    emit(dict(before=before,torch=t.__version__,cuda=t.version.cuda,driver=nv.nvmlSystemGetDriverVersion(),
              gpu=t.cuda.get_device_name(),warm=300,prime=10,timed=200,bursts=10,
              layout="BLHD",dtype="float16",seed=2026))
    done={}
    for path in filter(None,os.getenv("MW_RESUME","").split(os.pathsep)):
        with open(path,encoding="utf-8-sig") as file:
            for line in file:
                x=json.loads(line)
                if "index" in x and not x["rejected"]:
                    done.setdefault((x["alg"],tuple(x["shape"])),set()).add(x["index"])
    shapes=[(2,h,n,n,d) for d in (64,80,160,128) for h,n in ((20,1024),(10,4096))]
    shapes.extend([(1,24,4096,4096,128),(1,16,8192,8192,128)])
    with t.cuda.stream(stream), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for shape in shapes:
            args=[inputs(shape),inputs(shape)]
            accuracy(shape,args)
            for alg in (1,3,4):
                bench(shape,"score",alg,done.get((alg,shape),set()),args)
    stream.synchronize()
    mw.close()
    nv.nvmlShutdown()


if __name__=="__main__":
    main()
