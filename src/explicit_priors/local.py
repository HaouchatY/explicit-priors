"""Fields of experts with a local-energy term: :py:class:`LocalFoE`."""

import torch
import torch.nn.functional as F

from .foe import batched


def _box(v, r):
    """Circular (2r+1) x (2r+1) window sums over the last two dimensions."""
    shape = v.shape
    v = v.reshape(-1, 1, *shape[-2:])
    k = torch.ones(1, 1, 1, 2 * r + 1, dtype=v.dtype, device=v.device)
    v = F.conv2d(F.pad(v, (r, r, 0, 0), mode="circular"), k)
    v = F.conv2d(F.pad(v, (0, 0, r, r), mode="circular"), k.transpose(2, 3))
    return v.reshape(shape)


def _spectra(filters, shape):
    """(K, H, W // 2 + 1) transfer functions of the centred (K, s, s) filters, s odd, for (H, W) images."""
    s = filters.shape[-1]
    h = torch.zeros((filters.shape[0], *shape), device=filters.device, dtype=torch.float64)
    h[:, :s, :s] = filters.double()
    h = torch.roll(h, (-(s // 2), -(s // 2)), dims=(1, 2))
    return torch.fft.rfft2(h).to(torch.complex64)


class LocalFoE(torch.nn.Module):
    r"""
    Fields of experts with a local-energy term.

    .. math::

       \Phi(x) = \sum_k \sum_i \phi_k\big((h_k * x)_i\big)
               + \frac{1}{m} \sum_k \sum_i \chi_k\big(\log a_{k,i}(x)\big),
       \qquad
       a_{k,i}(x) = \frac{1}{e_k} \sum_{j \in B_i} (h_k * x)_j^2,

    with :math:`*` the circular convolution by the centred filter :math:`h_k`, :math:`B_i` the
    :math:`(2r+1) \times (2r+1)` window around pixel :math:`i` and :math:`m = (2r+1)^2`. Only the gradient is
    implemented, for one-step denoisers:

    .. math::

       \nabla \Phi(x) = \sum_k h_k^{\top} \Big(\psi_k(z_k)
           + \frac{2}{m e_k}\, z_k \odot B\big[\chi_k'(\log a_k) / a_k\big]\Big),
       \qquad z_k = h_k * x,

    where :math:`B` is the window sum. :math:`\psi_k = \phi_k'` is odd and piecewise linear in :math:`|z| / s_k` on
    shared knots, constant beyond the last one. :math:`\chi_k'` is piecewise constant on a uniform grid in
    :math:`\log a`. Filters may share their functions: ``groups[k]`` is the function index of filter :math:`k`.

    Shipped as ``pretrained("mmse_482")``, a one-step MMSE denoiser.

    Parameters
    ----------
    filters: Tensor
        (K, s, s) filters, s odd, centred.
    groups: Tensor
        (K,) function index of every filter.
    scale: Tensor
        (G,) scale :math:`s_g` of :math:`\psi_g`.
    knots: Tensor
        (n,) knots of :math:`\psi` in :math:`|z| / s_g`, increasing from 0.
    psi: Tensor
        (G, n) values of :math:`\psi_g` at the knots.
    energy_scale: Tensor
        (G,) normalisation :math:`e_g` of the local energy.
    chi_slope: Tensor
        (G, L) values of :math:`\chi_g'` on the cells of the :math:`\log a` grid.
    log_start: float
        Left end of the :math:`\log a` grid.
    log_step: float
        Cell width of the :math:`\log a` grid.
    radius: int
        Window radius :math:`r`.
    """

    def __init__(self, filters, groups, scale, knots, psi, energy_scale, chi_slope, log_start, log_step, radius):
        super().__init__()
        f32 = dict(dtype=torch.float32)
        self.register_buffer("filters", torch.as_tensor(filters, **f32))
        self.register_buffer("groups", torch.as_tensor(groups, dtype=torch.long))
        self.register_buffer("scale", torch.as_tensor(scale, **f32))
        self.register_buffer("knots", torch.as_tensor(knots, **f32))
        self.register_buffer("psi_values", torch.as_tensor(psi, **f32))
        self.register_buffer("energy_scale", torch.as_tensor(energy_scale, **f32))
        self.register_buffer("chi_slope", torch.as_tensor(chi_slope, **f32))
        self.log_start, self.log_step, self.radius = float(log_start), float(log_step), int(radius)
        self.sigma, self.objective = None, None
        self._spec = {}

    @property
    def size(self) -> int:
        """Filter support s."""
        return self.filters.shape[-1]

    def spectra(self, shape):
        """(K, H, W // 2 + 1) transfer functions of the centred filters for images of this shape (cached)."""
        key = (tuple(shape), self.filters.device)
        if key not in self._spec:
            self._spec = {key: _spectra(self.filters, shape)}
        return self._spec[key]

    def psi(self, z, g):
        r""":math:`\psi_g(z)` for (B, k, H, W) responses of the filters with function indices g (k,)."""
        s = z.abs() / self.scale[g].view(1, -1, 1, 1)
        t = self.knots
        i = (torch.searchsorted(t, s.contiguous(), right=True) - 1).clamp(0, len(t) - 2)
        w = ((s - t[i]) / (t[i + 1] - t[i])).clamp(0.0, 1.0)
        v = self.psi_values[g]
        off = (torch.arange(len(g), device=z.device) * v.shape[1]).view(1, -1, 1, 1)
        v0, v1 = v.take(i + off), v.take(i + 1 + off)
        return torch.sign(z) * (v0 + (v1 - v0) * w)

    def chi_slope_at(self, log_a, g):
        r""":math:`\chi_g'` at :math:`\log a` for (B, k, H, W) local energies."""
        n = self.chi_slope.shape[1]
        j = ((log_a - self.log_start) / self.log_step).floor().clamp(0, n - 1).long()
        off = (torch.arange(len(g), device=log_a.device) * n).view(1, -1, 1, 1)
        return self.chi_slope[g].take(j + off)

    def grad(self, x, chunk: int = 64):
        r""":math:`\nabla \Phi(x)`, same shape as x, with circular boundaries; ``chunk`` filters at a time."""
        xb, out = batched(x)
        shape = tuple(xb.shape[-2:])
        X = torch.fft.rfft2(xb)[:, None]
        spec = self.spectra(shape)
        m = (2 * self.radius + 1) ** 2
        g_all = torch.zeros_like(xb)
        for k0 in range(0, self.filters.shape[0], chunk):
            sl = slice(k0, min(k0 + chunk, self.filters.shape[0]))
            g = self.groups[sl]
            e = self.energy_scale[g].view(1, -1, 1, 1)
            z = torch.fft.irfft2(spec[sl] * X, s=shape)
            a = _box(z * z / e, self.radius).clamp_min(1e-20)
            p = self.psi(z, g) + (2.0 / (m * e)) * z * _box(self.chi_slope_at(torch.log(a), g) / a, self.radius)
            g_all += torch.fft.irfft2((spec[sl].conj() * torch.fft.rfft2(p)).sum(1), s=shape)
        return out(g_all)

    def save(self, path):
        """Save the model and its fit settings to a file."""
        torch.save(
            dict(
                model="local",
                filters=self.filters.cpu(),
                groups=self.groups.cpu(),
                scale=self.scale.cpu(),
                knots=self.knots.cpu(),
                psi=self.psi_values.cpu(),
                energy_scale=self.energy_scale.cpu(),
                chi_slope=self.chi_slope.cpu(),
                log_start=self.log_start,
                log_step=self.log_step,
                radius=self.radius,
                sigma=self.sigma,
                objective=self.objective,
            ),
            path,
        )

    @classmethod
    def load(cls, path, map_location=None):
        """A model saved by :py:meth:`save`, on the device map_location."""
        d = torch.load(path, map_location=map_location, weights_only=True)
        keys = ("filters", "groups", "scale", "knots", "psi", "energy_scale", "chi_slope", "log_start", "log_step")
        m = cls(*(d[k] for k in keys), d["radius"])
        m.sigma, m.objective = d["sigma"], d["objective"]
        return m

    def extra_repr(self) -> str:
        K, s = self.filters.shape[0], self.size
        return (
            f"filters={K}x{s}x{s}, functions={self.scale.shape[0]}, window={2 * self.radius + 1}, "
            f"objective={self.objective}, sigma={self.sigma}"
        )
