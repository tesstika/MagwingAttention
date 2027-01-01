"""Independent signed, normalized Sylvester transform for experiments only."""
import torch


def rotation(d, device, dtype, seed=704):
    """Right multiply row vectors by diag(random signs) @ H / sqrt(d)."""
    assert d in (128, 256)
    rng = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (d, 1), generator=rng).double()*2-1
    h = torch.ones(1, 1, dtype=torch.float64)
    while len(h) < d:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    r = signs*h/(d**.5)
    torch.testing.assert_close(r.T@r, torch.eye(d, dtype=r.dtype), rtol=0, atol=1e-14)
    return r.to(device=device, dtype=dtype)
