# SPDX-License-Identifier: Apache-2.0
"""Seeded numerical rejection tests. Emit one JSON record per fixture."""
import ctypes as C
import itertools as it
import json
import sys
import torch as t
from torch.nn.attention import sdpa_kernel, SDPBackend
import magwing_attn as mw

t.backends.cuda.matmul.allow_tf32 = False
t.backends.cudnn.allow_tf32 = False
t.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
t.backends.cuda.matmul.allow_fp16_accumulation = False
algorithm = (9 if "--fused-rht" in sys.argv else 8 if "--dense-v2" in sys.argv else 4 if "--int8-fp8" in sys.argv else 3 if "--int8" in sys.argv
             else 2 if "--fp8" in sys.argv else 1)
quantized = algorithm not in (1, 8)
seeds = (42, 1337, 2026)
lengths = [(n,n) for n in (1,63,64,65,77,127,154,255,256,1024,4095,4096,4097)]
lengths += list(it.product((256,1024,4096),(1,77,154,231))) + [(65,129)]
if quantized:
    lengths += [(512,512),(8192,8192)]
modes = "normal correlated repeated zeros offset channel ties peaked smallscale".split()


def cases():
    widths = (40, *mw.widths) if algorithm == 8 else (64,128,256) if algorithm == 9 else mw.widths
    layouts = ("BHLD","BLHD","padded") if "--guards" in sys.argv else ("BHLD","BLHD")
    for d, dtype, layout in it.product(widths, mw.types, layouts):
        if "--guards" in sys.argv:
            for n,m in ((1,1),(65,129),(129,97),(256,257)):
                yield 2,3,n,m,d,dtype,layout,"normal"
            continue
        for (n,m), mode in it.product(lengths, modes):
            yield 1,1,n,m,d,dtype,layout,mode
        for b,h in it.product((1,2),(1,8,10,20,24)):
            yield b,h,65,129,d,dtype,layout,"normal"
        for h,n,m in [(10,4096,4096),(10,4096,77),(20,1024,1024),(20,1024,77)]:
            yield 2,h,n,m,d,dtype,layout,"normal"
        if not quantized:
            yield 1,1,8192,8192,d,dtype,layout,"normal"


def reference(q, k, v, scale, dt):
    k, v = k.to(dt).transpose(-1,-2), v.to(dt)
    # All keys participate in every row. Limit live score storage.
    return t.cat([((p.to(dt) @ k)*scale).softmax(-1) @ v for p in q.split(512,2)], 2)


def stats(y, ref):
    y = y.double()
    diff = y-ref
    def metrics(axes):
        ny = t.linalg.vector_norm(y, dim=axes)
        nr = t.linalg.vector_norm(ref, dim=axes)
        err = diff.abs().amax(dim=axes)
        rel = t.linalg.vector_norm(diff, dim=axes)/nr.clamp_min(1e-12)
        cos = t.where(nr == 0, (ny == 0).double(),
                      (y*ref).sum(dim=axes)/(ny*nr).clamp_min(1e-300))
        return t.stack([err, rel, cos, ((nr == 0) & (ny != 0)).double()], -1).flatten(0,-2)
    return metrics((-2,-1)), metrics((-1,))


def fixture(b,h,n,m,d,dt,layout,mode,seed):
    gen = t.Generator(device="cuda").manual_seed(seed)
    def buffer(rows, index):
        if layout == "padded":
            pitch = h*d + (8,24,80,56)[index]
            # Every tensor ends at the final logical column plus the guard.
            # Keep output padding distinct from all three projection pitches.
            span = (b*rows-1)*pitch+h*d
            raw = t.full((32+span,), -13., device="cuda", dtype=dt)
            return raw, raw[16:-16].as_strided((b,h,rows,d), (rows*pitch,d,pitch,1))
        raw = t.full((32+b*h*rows*d,), -13., device="cuda", dtype=dt)
        body = raw[16:-16]
        view = (body.view(b,h,rows,d) if layout == "BHLD" else
                body.view(b,rows,h,d).transpose(1,2))
        return raw, view
    backing, data = zip(*(buffer(z,i) for i,z in enumerate((n,m,m,n))))
    q,k,v,o = data
    for x in (q,k,v):
        x.normal_(generator=gen)
    v.mul_(0.85)
    scale = d**-0.5
    if mode == "correlated":
        k.copy_(q.index_select(2,t.arange(m,device="cuda")%n))
    elif mode == "repeated":
        k.copy_(k[:,:,:1].clone())
        q.copy_(q[:,:,:1].clone())
    elif mode == "zeros":
        q.zero_()
        k.zero_()
        v.zero_()
    elif mode == "offset":
        k.add_(32)
    elif mode == "channel":
        k[:,:,::37,0].mul_(40)
    elif mode == "ties":
        k.mul_(0.001)
    elif mode == "peaked":
        scale *= 12
    elif mode == "smallscale":
        scale *= 0.125
    snapshots = [x.clone() for x in backing[:3]]
    desc = mw.descriptor(q,k,v,scale,o,algorithm)
    p, scratch = mw.P(), mw.U()
    assert mw.dll.mw_create_plan_v1(C.byref(desc), C.byref(p), C.byref(scratch)) == 0
    length = scratch.value
    assert (length>0)==quantized and length%256==0
    workspace=t.full((length+512,),179,dtype=t.uint8,device="cuda")
    ptr=workspace.data_ptr()+256 if length else None
    assert not length or ptr%256==0
    def run():
        assert mw.dll.mw_run_v1(p, *(x.data_ptr() for x in data), ptr, length,
                                t.cuda.current_stream().cuda_stream) == 0
    run()
    first = o.clone()
    run()
    if "--diagnostics" in sys.argv:
        # The diagnostic cubin traps nonfinite intermediates. Fence before teardown.
        assert t.isfinite(o).all() and t.equal(first,o)
        assert mw.dll.mw_destroy_plan_v1(p) == 0
        return dict(shape=[b,h,n,m,d],dtype=str(dt),layout=layout,mode=mode,seed=seed,
                    passed=True,diagnostics=True)
    # Same logical rows even when the guarded core output is BLHD.
    functional = mw.op(q,k,v,scale,algorithm)
    assert functional.is_contiguous()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        flash = mw.stock(q,k,v,scale=scale)
    ref = reference(q,k,v,scale,t.float32).double()
    check64 = reference(q,k,v,scale,t.float64) if max(n,m) <= 129 else None
    heads, rows = stats(o,ref)
    control, _ = stats(flash,ref)
    checks = [(x.view(t.int16) == snap.view(t.int16)).all()
              for x,snap in zip(backing,snapshots)]
    checks += [(backing[3][:16] == -13).all(), (backing[3][-16:] == -13).all(),
               (first.view(t.int16) == o.view(t.int16)).all(),
               (functional.view(t.int16) == o.view(t.int16)).all(), t.isfinite(heads).all(),
               t.isfinite(rows).all(), t.isfinite(control).all()]
    if layout == "padded":
        pitch = o.stride(2)
        gaps = backing[3][16:16+(b*n-1)*pitch].view(-1,pitch)[:,h*d:]
        checks.append((gaps==-13).all())
    checks += [(workspace[:256]==179).all(), (workspace[-256:]==179).all()]
    limits = (.005,.002,.99999) if dt == t.float16 else (.04,.01,.9999)
    if quantized:
        limits = (.15,.05,.9985)
    bad = ((heads[:,0] > limits[0]) | (heads[:,1] > limits[1]) |
           (heads[:,2] < limits[2]) | (heads[:,3] != 0))
    def worst(vals):
        return t.stack([vals[:,0].max(), vals[:,1].max(), vals[:,2].min(),
                        vals[:,0].argmax(), vals[:,1].argmax(), vals[:,2].argmin()])
    values = t.cat([worst(heads), worst(rows), worst(control), t.stack(checks),
                    bad.sum().view(1)]).tolist()
    assert mw.dll.mw_destroy_plan_v1(p) == 0
    return dict(shape=[b,h,n,m,d], dtype=str(dt), layout=layout, mode=mode, seed=seed,
                head=values[:6], row=values[6:12], flash=values[12:18], checks=values[18:-1],
                workspace=length,algorithm=algorithm,bad_heads=int(values[-1]), passed=all(values[18:-1]) and not values[-1],
                fp64_ref_max=None if check64 is None else (check64-ref).abs().max().item())


@t.inference_mode()
def main():
    failed = 0
    with open(sys.argv[1],"w",encoding="utf-8") as log, t.autocast("cuda",enabled=False):
        for i,(case,seed) in enumerate(it.product(cases(),seeds),1):
            result = fixture(*case,seed)
            print(json.dumps(result), file=log)
            if not result["passed"]:
                failed += 1
                if failed <= 5:
                    print(result, flush=True)
            if i%500 == 0:
                log.flush()
                print(i, "failed", failed, flush=True)
    print(i, "fixtures,", failed, "failed")
    assert not failed


if __name__ == "__main__":
    main()
