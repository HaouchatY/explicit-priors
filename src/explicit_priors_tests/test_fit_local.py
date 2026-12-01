import torch

import explicit_priors as ep


def _images(n, size=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.full((size, size), 0.3)
        i, j = torch.randint(4, size // 2, (2,), generator=g).tolist()
        x[i : i + size // 2, j : j + size // 2] = 0.7
        out.append(x + 0.02 * torch.randn(size, size, generator=g))
    return out


def test_fit_local(device):
    sigma = 0.1
    prior = ep.fit_local(_images(24), sigma, ep.filters.dct(5), val=0.25, crop=48, device=device)
    assert isinstance(prior, ep.LocalFoE) and prior.objective == "mse" and prior.sigma == sigma
    x = _images(1, seed=1)[0].to(device)
    y = x + sigma * torch.randn(x.shape, generator=torch.Generator().manual_seed(2)).to(device)
    xh = ep.denoise(prior, y)
    assert ((xh - x) ** 2).mean() < 0.5 * ((y - x) ** 2).mean()


def test_fit_local_save_load(device, tmp_path):
    prior = ep.fit_local(_images(8), 0.1, ep.filters.dct(3), reg=(1e-5, 100.0, 0.0), val=[], crop=48, device=device)
    prior.save(tmp_path / "p.pt")
    q = ep.LocalFoE.load(tmp_path / "p.pt", map_location=device)
    y = _images(1, seed=3)[0].to(device)
    assert torch.allclose(prior.grad(y), q.grad(y))
