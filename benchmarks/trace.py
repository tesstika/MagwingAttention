"""Run in a separate process from paired timing."""
from contextlib import nullcontext
import json
import torch as t
from torch.nn.attention import sdpa_kernel, SDPBackend
from workloads import shapes, inputs, setup, mw, algorithm


@t.inference_mode()
def main():
    setup()
    stream = t.cuda.Stream()
    with t.cuda.stream(stream):
        for shape in shapes:
            args = inputs(shape)
            fn,label = mw.select(*args,algorithm=algorithm)
            assert label.startswith("sm89")
            for backend in ("auto","flash","candidate"):
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if backend == "flash" else nullcontext():
                    call = fn if backend == "candidate" else mw.stock
                    choice = None if call == fn else t._fused_sdp_choice(*args)
                    call(*args)
                    stream.synchronize()
                    with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU,
                                                        t.profiler.ProfilerActivity.CUDA]) as prof:
                        call(*args)
                        stream.synchronize()
                    rows = [(e.name,e.device_resource_id) for e in prof.events()
                            if e.device_type == t.autograd.DeviceType.CUDA]
                    print(json.dumps(dict(shape=shape,backend=backend,choice=choice,rows=rows)),flush=True)
                    assert rows
                    if backend == "flash":
                        assert choice == int(SDPBackend.FLASH_ATTENTION)
                    if backend == "candidate" and algorithm==2:
                        assert len(rows)==4 and "center" in rows[0][0] and "Lb1E" in rows[-1][0]
                    if backend == "candidate":
                        assert any("dense" in r[0] for r in rows)
    mw.close()


if __name__ == "__main__":
    main()
