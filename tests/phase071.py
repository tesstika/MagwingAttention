"""RHT and scale-fit evaluation. Run as tests/phase07.py with the 0.7.1 bridge."""
import json
import sys
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import magwing_attn as mw
from phase07 import error, flash
from precision071 import butterfly


@torch.inference_mode()
def validate(old_core=False):
    torch.manual_seed(4071)
    for d in mw.widths:
        for dtype in mw.types:
            def make(n, transposed):
                x = torch.randn(2,n,2,d,device='cuda',dtype=dtype).transpose(1,2)
                return x if transposed else x.contiguous()
            for n,m in [(1,1),(17,31),(65,32),(77,63),(64,64),(129,97),(111,1024),(63,1056),(129,1071)]:
                q,k,v = make(n,n%2), make(m,m%2), make(m,not m%2)
                logits = q.double() @ k.double().mT
                rotated = (butterfly(q.double()) @ butterfly(k.double()).mT)/(d & -d)
                torch.testing.assert_close(rotated, logits, rtol=0, atol=1e-10)
                scale = d**-.5
                ref = (logits*scale).softmax(-1)@v.double()
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    base = flash(q,k,v)
                for alg in (3,5,6,7):
                    f,label = mw.select(q,k,v,algorithm=alg)
                    x = f(q,k,v)
                    if old_core and alg>=5:
                        assert label=='stock/plan' and torch.equal(x,flash(q,k,v))
                        continue
                    assert not label.startswith('stock/'),label
                    z = torch.ops.magwing_attn.sdpa_blhd(q,k,v,scale,alg)
                    assert z.is_contiguous() and torch.equal(x,z.transpose(1,2))
                    assert torch.equal(x,f(q,k,v))
                    e = error(x,ref)
                    print(json.dumps(dict(d=d,n=n,m=m,dtype=str(dtype),alg=alg,ref=e,
                                          flash=error(x,base),flash_ref=error(base,ref))),flush=True)
                    assert e['relative']<.04,e
            for alg in (5,6,7):
                x = make(64,False)
                for kw in [dict(attn_mask=torch.ones(64,64,device='cuda',dtype=torch.bool)),
                           dict(is_causal=True),dict(dropout_p=.1),dict(enable_gqa=True)]:
                    assert mw.select(x,x,x,algorithm=alg,**kw)[1].startswith('stock/')
                assert mw.select(x[...,::2],x[...,::2],x[...,::2],algorithm=alg)[1].startswith('stock/')
                y = make(128,False)[:,:,::2]
                assert mw.select(y,y,y,algorithm=alg)[1]=='stock/stride'
                assert mw.select(x.float(),x,x,algorithm=alg)[1]=='stock/dtype'


if __name__=='__main__':
    validate('--old-core' in sys.argv)
    torch.cuda.synchronize()
    mw.close()
