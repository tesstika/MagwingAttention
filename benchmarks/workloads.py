import os
import torch
import magwing_attn as mw

shapes = [(2,10,4096,4096,64),(2,10,4096,77,64),(2,20,1024,1024,64),(2,20,1024,77,64)]
shapes += [(2,h,n,n,d) for d in (80,96,128,160) for h,n in ((20,1024),(10,4096))]


comparison = os.getenv("MW_COMPARE","flash-dense")
if comparison not in ("flash-dense","flash-e4m3","dense-e4m3"):
    raise ValueError(comparison)
algorithm = 1 if comparison=="flash-dense" else 2
if algorithm==2:
    shapes = [(2,h,n,n,d) for d in mw.widths for h,n in ((20,1024),(10,4096))]
    shapes += [(2,20,512,512,d) for d in (64,128)]
    shapes += [(1,24,4096,4096,128)] + [(1,16,8192,8192,d) for d in (64,128)]


def inputs(shape):
    b,h,n,m,d = shape
    return tuple(torch.randn(b,z,h,d,device="cuda",dtype=torch.float16).transpose(1,2)
                 for z in (n,m,m))


def setup():
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cudnn.benchmark = False
