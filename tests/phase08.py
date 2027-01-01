# SPDX-License-Identifier: Apache-2.0
"""SM89 dense v2 and fused INT8 regression probes. See README for the DLL setup."""
import json
import sys
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import magwing_attn as mw
from phase07 import error, flash


@torch.inference_mode()
def validate(old):
    torch.manual_seed(4080)
    for d in (40, *mw.widths):
        for dtype in mw.types:
            def make(n, layout):
                x = torch.randn(2, n, 3, d, device="cuda", dtype=dtype).transpose(1, 2)
                if layout == 0:
                    return x.contiguous()
                if layout == 1:
                    return x
                # A nonzero offset and no spare storage after the final row.
                projection = torch.empty(2, n, 27, d, device="cuda", dtype=dtype)
                return projection[:, :, -3:].transpose(1, 2).copy_(x)

            for i, (n, m) in enumerate(((1, 1), (17, 15), (65, 32), (63, 64), (77, 77),
                                        (128, 128), (129, 97), (111, 1024), (64, 1071))):
                q, k, v = make(n, i%2), make(m, i%2), make(m, i%3)
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    base = flash(q, k, v)
                scale = d**-.5
                ref = ((q.double() @ k.double().mT)*scale).softmax(-1) @ v.double()
                control = error(base, ref)["relative"]
                for alg in ([8, 1] if d == 40 else [8, 9] if d in (64, 128, 256) else [8]):
                    fn, label = mw.select(q, k, v, algorithm=alg)
                    if old:
                        assert label == "stock/plan" and torch.equal(fn(q, k, v), base)
                        continue
                    assert not label.startswith("stock/"), label
                    y = fn(q, k, v)
                    assert torch.equal(y, fn(q, k, v)) and torch.isfinite(y).all()
                    out = torch.ops.magwing_attn.sdpa_blhd(q, k, v, scale, alg)
                    assert torch.equal(out.transpose(1, 2), y)
                    relative = error(y, ref)["relative"]
                    print(json.dumps(dict(d=d, dtype=str(dtype), n=n, m=m, alg=alg,
                                          relative=relative, flash=control, stride=v.stride())), flush=True)
                    assert relative <= (.04 if alg == 9 else 1.1*control + 1e-12)
            if not old:
                x = make(128, 1)
                for opt in (dict(attn_mask=x), dict(enable_gqa=True), dict(is_causal=True), dict(dropout_p=.1)):
                    assert mw.select(x, x, x, algorithm=8, **opt)[1].startswith("stock/")
                assert mw.select(x, x, x[:, :, ::3], algorithm=8)[1].startswith("stock/")


if __name__ == "__main__":
    validate("--old-core" in sys.argv)
    torch.cuda.synchronize()
    mw.close()
