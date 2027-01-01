# SPDX-License-Identifier: Apache-2.0
"""Check scratch contents independently of attention gate metrics."""
import ctypes as C
import torch as t
import magwing_attn as mw


def check(d,dt,alg,m=129):
    t.manual_seed(2026)
    b,h,n=2,3,65
    q,k,v=[t.randn(b,r,h,d,dtype=dt,device="cuda").transpose(1,2) for r in (n,m,m)]
    k.add_(32)
    k[0,0]=32
    q[0,0]=0
    o=t.empty(q.shape,dtype=dt,device="cuda")
    desc=mw.descriptor(q,k,v,d**-.5,o,alg)
    p,size=mw.P(),mw.U()
    assert not mw.dll.mw_create_plan_v1(C.byref(desc), C.byref(p), C.byref(size))
    work=t.empty(size.value,dtype=t.uint8,device="cuda")
    assert not mw.dll.mw_run_v1(p,*(x.data_ptr() for x in (q,k,v,o,work)),size.value,
                                 t.cuda.current_stream().cuda_stream)
    offset=0
    width=(d+31)//32*32
    def read(count,dtype):
        nonlocal offset
        length=count*t.empty((),dtype=dtype).element_size()
        dst=work[offset:offset+length].view(dtype)
        offset+=(length+255)//256*256
        return dst
    if alg==9:
        positions=[(2*i+1)*m//32 for i in range(16)]
        mean=sum(k[:,:,i:i+1].float() for i in positions)/16
    else:
        mean=read(b*h*d,t.float32).view(b,h,1,d)
        t.testing.assert_close(mean,k.float().mean(2,keepdim=True),rtol=0,atol=5e-6)
    inline=(alg==9 or m%64==0 and (alg==4 or alg==3 and d==64) and d in (64,128)
            or m%32==0 and alg==4 and d==256)
    a=None if inline else read(b*h*n*width,t.uint8).view(b,h,n,width)
    c=read(b*h*m*width,t.uint8).view(b,h,m,width)
    for x,packed,block in ((q.float(),a,1),(k.float()-mean,c,16 if alg==2 else 1)):
        if packed is None:
            continue
        scales=read(b*h*((x.size(2)+block-1)//block),t.float32).view(b,h,-1)
        if alg in (5,6,7,9):
            from precision071 import pack
            val,expected=pack(x,5 if alg==9 else alg)
            if alg==9:
                expected=t.where(x.abs().amax(-1,keepdim=True)==0,d**-.5,expected)
            t.testing.assert_close(scales,expected.squeeze(-1),rtol=1e-6,atol=0)
            assert t.equal(val.view(t.uint8),packed[...,:d])
            assert not packed[...,d:].any()
            continue
        sat=0
        for i,z in enumerate(x.split(block,2)):
            peak=z.abs().amax((2,3))
            limit=448 if alg==2 else 127
            scale=t.where(peak==0,1.,(peak.double()/limit).float())
            t.testing.assert_close(scales[:,:,i],scale,rtol=0,atol=0)
            val=(z/scale[:,:,None,None]).clamp(-limit,limit)
            val=val.to(t.float8_e4m3fn) if alg==2 else val.round().to(t.int8)
            y=packed[:,:,i*block:i*block+z.size(2)]
            assert t.equal(val.view(t.uint8),y[:,:,:,:d])
            assert not y[:,:,:,d:].any()
            sat+=int((val.float().abs()==limit).sum())
        print(d,dt,block,"endpoint count",sat)
    if alg==4:
        stats=read(b*h*d*2,t.float32).view(b,h,1,d,2)
        mu,sv=stats.unbind(-1)
        t.testing.assert_close(mu,v.float().mean(2,keepdim=True),atol=1e-6,rtol=0)
        z=v.float()-mu
        expected=(z.abs().amax(2,keepdim=True).double()/448).float()
        t.testing.assert_close(sv,expected,rtol=0,atol=0)
        blocks=(m+31)//32
        raw=read(b*h*blocks*d*32,t.uint8).view(b,h,blocks,d,32)
        # Reconstruct natural key order from each lane's two pairs.
        raw=raw.view(b,h,blocks,d,2,4,2,2).transpose(-3,-2).reshape(b,h,blocks,d,32)
        values=raw.transpose(-1,-2).reshape(b,h,-1,d)
        assert not values[:,:,m:].any()
        assert t.equal(values[:,:,:m],(z/sv).clamp(-448,448).to(t.float8_e4m3fn).view(t.uint8))
    assert offset==size.value
    assert t.isfinite(o).all()
    assert not mw.dll.mw_destroy_plan_v1(p)


for width in mw.widths:
    for dtype in mw.types:
        for algorithm in (2,3,4):
            check(width,dtype,algorithm)


# Exercise both the inline and separate Q layouts with split statistics.
for width in (64,128,256):
    for dtype in mw.types:
        for algorithm in (3,4):
            for keys in ((1024,1056,1071) if width==256 else (1024,1056)):
                check(width,dtype,algorithm,keys)


# Fused preconditioning, including 80-wide padding, a 64-wide full tile
# where M3 normally inlines Q, and partial tiles after split reduction.
for width in mw.widths:
    for dtype in mw.types:
        for algorithm in (5,6,7):
            for keys in (77,128,1071 if width==256 else 1024):
                check(width,dtype,algorithm,keys)

for width in (64,128,256):
    for dtype in mw.types:
        for keys in (1,31,32,63,64,129,1071):
            check(width,dtype,9,keys)
