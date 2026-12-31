"""Stress shared-stage reuse, constant inputs and the largest signed partial."""
import torch as t
import magwing_attn as mw


@t.inference_mode()
def run():
    t.manual_seed(2026)
    for dt in mw.types:
        for d in mw.widths:
            for transposed in (False,True):
                def matrix():
                    shape=(1,4096,2,d) if transposed else (1,2,4096,d)
                    x=t.randn(shape,device="cuda",dtype=dt)
                    return x.transpose(1,2) if transposed else x
                q,k,v=matrix(),matrix(),matrix()
                for alg in (3,4):
                    def op(x,y,z):
                        return mw.op(x,y,z,d**-.5,alg)
                    expected=op(q,k,v)
                    assert t.isfinite(expected).all()
                    checks=[(op(q,k,v).view(t.int16)==expected.view(t.int16)).all()
                            for _ in range(100)]
                    assert t.stack(checks).all()
                    zero=t.zeros_like(q)
                    assert (op(q,k,zero)==0).all()
                    assert t.isfinite(op(zero,k,v)).all()
                    # Identical keys give P=1 before normalization. Every 32-key
                    # partial has uniform sign and saturates the V magnitude.
                    signs=t.ones_like(v)
                    signs[:,:,2048:]=-1
                    assert (op(zero,zero,signs)==0).all()
                    print(d,dt,transposed,alg,'100 repeats, zero and extremal passed',flush=True)
    mw.close()


if __name__=="__main__":
    run()
