# SPDX-License-Identifier: Apache-2.0
"""Probe graph lowering without treating a missing native backend as a pass."""
import importlib.util
import torch as t
import magwing_attn as mw


@t.no_grad()
def main(algorithm):
    t.manual_seed(42)
    args = tuple(t.randn(1,2,65,64,dtype=t.float16,device="cuda") for _ in range(3))
    fn,label = mw.select(*args,algorithm=algorithm)
    expected = fn(*args)
    print(label)
    print("triton importable",importlib.util.find_spec("triton") is not None)
    for backend in ("aot_eager","inductor"):
        try:
            actual = t.compile(fn,backend=backend,fullgraph=True)(*args)
        except Exception as error:
            print(backend,type(error).__name__,str(error))
            if backend != "inductor" or "triton" not in str(error).lower():
                raise
        else:
            assert t.equal(actual,expected)
            print(backend,"opaque op parity passed")
    t.cuda.synchronize()
    mw.close()


if __name__ == "__main__":
    main(1)
    main(2)
    main(8)
    main(9)
