import torch

import explicit_priors as ep


def test_pretrained(device):
    assert "map_0.1" in ep.available()
    prior = ep.pretrained("map_0.1", map_location=device)
    assert prior.objective == "map" and abs(prior.sigma - 0.1) < 1e-12
    y = torch.rand(48, 48, device=device)
    x = ep.denoise(prior, y, iters=5)
    assert x.shape == y.shape and torch.isfinite(x).all()


def test_pretrained_mmse(device):
    prior = ep.pretrained("mmse_482", map_location=device)
    assert isinstance(prior, ep.LocalFoE) and prior.objective == "mse"
    g = torch.Generator().manual_seed(0)
    x = torch.zeros(80, 80)
    x[20:60, 20:60] = 0.6
    x = (x + 0.2).to(device)
    y = x + prior.sigma * torch.randn(x.shape, generator=g).to(device)
    xh = ep.denoise(prior, y)
    assert xh.shape == y.shape and ((xh - x) ** 2).mean() < 0.5 * ((y - x) ** 2).mean()


def test_explicit482():
    f, g = ep.filters.explicit482()
    assert f.shape == (482, 61, 61) and g.shape == (482,) and int(g.max()) == 145
