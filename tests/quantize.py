"""Check scratch contents independently of attention gate metrics."""
import ctypes as C
import torch as t
import magwing_attn as mw


def check(d,dt):
    t.manual_seed(2026)
    b,h,n,m=2,3,65,129
    q,k,v=[t.randn(b,r,h,d,dtype=dt,device="cuda").transpose(1,2) for r in (n,m,m)]
    k.add_(32)
    k[0,0]=32
    q[0,0]=0
    o=t.empty(q.shape,dtype=dt,device="cuda")
    desc=mw.descriptor(q,k,v,d**-.5,o,2)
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
    mean=read(b*h*d,t.float32).view(b,h,1,d)
    t.testing.assert_close(mean,k.float().mean(2,keepdim=True),rtol=0,atol=5e-6)
    a,c=[read(b*h*r*width,t.uint8).view(b,h,r,width) for r in (n,m)]
    for x,packed,block in ((q.float(),a,64),(k.float()-mean,c,64 if d==80 else 32)):
        scales=read(b*h*((x.size(2)+block-1)//block),t.float32).view(b,h,-1)
        sat=0
        for i,z in enumerate(x.split(block,2)):
            peak=z.abs().amax((2,3))
            scale=t.where(peak==0,1.,(peak.double()/448).float())
            t.testing.assert_close(scales[:,:,i],scale,rtol=0,atol=0)
            val=(z/scale[:,:,None,None]).clamp(-448,448).to(t.float8_e4m3fn)
            y=packed[:,:,i*block:i*block+z.size(2)]
            assert t.equal(val.view(t.uint8),y[:,:,:,:d])
            assert not y[:,:,:,d:].any()
            sat+=int((val.float().abs()==448).sum())
        print(d,dt,block,"endpoint count",sat)
    assert offset==size.value
    assert t.isfinite(o).all()
    assert not mw.dll.mw_destroy_plan_v1(p)


for width in mw.widths:
    for dtype in mw.types:
        check(width,dtype)
