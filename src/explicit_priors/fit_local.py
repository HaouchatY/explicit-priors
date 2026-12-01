r"""
Closed-form fit of a :py:class:`~explicit_priors.LocalFoE`, the one-step MMSE denoiser
:math:`y - \sigma^2 \nabla \Phi(y)` with a local-energy term.

The gradient is linear in the coefficients of :math:`\psi_g` and :math:`\chi_g'`, so the fit of
:math:`E\|y - \sigma^2 \nabla \Phi(y) - x\|^2` is one linear system :math:`A c = d` with
:math:`A = E[G(y)^\top G(y)]` and :math:`d = E[G(y)^\top (y - x)] / \sigma^2`.

* :math:`\psi_g(z) = \operatorname{sign}(z) f_g(|z| / s_g)`, :math:`f_g` piecewise linear through 0 on 28 knots
  geometric between 0.002 and 1, continued linearly beyond 1. :math:`s_g` is 1.05 times the 99.9 % quantile of the
  responses, the largest over the filters of the group.
* :math:`\chi_g'` is piecewise linear on 16 knots spread over the 0.2 % to 99.8 % range of :math:`\log a`, with an
  exponential left arm and a constant right tail.
* Responses are circular on square crops. Only pixels at least max(16, s / 2 + 2) pixels from the edge of the crop
  enter A and d.
* A ridge and two roughness weights (one per block) are chosen on held-out images by the same objective.
"""

import math

import numpy as np
import torch

from .local import LocalFoE, _box, _spectra

N_KNOTS, INNER = 28, 2e-3  # knots of f: 0, geomspace(INNER, 1, N_KNOTS)
N_CHI = 16  # knots of chi'
N_LOG, LOG_PAD = 4096, 8.0  # grid of log a for chi', and its margin beyond the outer knots
RIDGES = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
ROUGH_PSI = (0.0, 1.0, 10.0, 100.0, 1e3, 1e4)
ROUGH_CHI = (0.0, 1e-2, 1.0, 1e2, 1e4)


# ---------------------------------------------------------------------------- bases
def _psi_knots():
    t = np.concatenate([[0.0], np.geomspace(INNER, 1.0, N_KNOTS)])
    t[-1] = 1.0
    return t


def _psi_basis(z, scale, t):
    """(k, n_psi, H, W) basis functions of psi at responses z (k, H, W): hats on t (the one at 0 dropped) and the
    linear tail beyond 1, odd in z."""
    k = z.shape[0]
    s = z.abs() / scale.view(-1, 1, 1)
    sc = s.clamp(max=1.0)
    i = (torch.searchsorted(t, sc.reshape(-1).contiguous(), right=True).reshape(s.shape) - 1).clamp(0, N_KNOTS - 1)
    w = (sc - t[i]) / (t[i + 1] - t[i])
    sg = torch.sign(z)
    B = z.new_zeros(k, N_KNOTS + 2, *z.shape[1:])
    B.scatter_add_(1, i.unsqueeze(1), ((1 - w) * sg).unsqueeze(1))
    B.scatter_add_(1, (i + 1).unsqueeze(1), (w * sg).unsqueeze(1))
    B[:, N_KNOTS + 1] = sg * (s - 1.0).clamp(min=0.0)
    return B[:, 1:]


def _psi_roughness(t):
    """Squared changes of slope of f between knots, and of the tail slope against the last one."""
    n = N_KNOTS + 1
    dt = np.diff(t)
    S = np.zeros((n, n))
    for j in range(1, n):
        S[j - 1, j - 1] += 1.0 / dt[j - 1]
        if j >= 2:
            S[j - 1, j - 2] -= 1.0 / dt[j - 1]
    S[n - 1, n - 1] = 1.0
    C = np.diff(np.eye(n), axis=0) @ S
    return C.T @ C


def _chi_basis(knots):
    """(n_chi, N_LOG - 1) cell values of the basis functions of chi' on the log a grid, and the grid start and
    step."""
    t = np.asarray(knots, float)
    nb = len(t)
    L = np.linspace(t[0] - LOG_PAD, t[-1] + LOG_PAD, N_LOG)
    dL = float(L[1] - L[0])
    b = np.zeros((nb, N_LOG))
    left = np.exp(np.minimum(L - t[0], 0.0))  # chi ~ a as a -> 0 (the Gaussian limit)
    b[0] = np.where(L <= t[0], left, np.clip(1.0 - (L - t[0]) / (t[1] - t[0]), 0, 1))
    for j in range(1, nb - 1):
        b[j] = np.clip((L - t[j - 1]) / (t[j] - t[j - 1]), 0, 1) - np.clip((L - t[j]) / (t[j + 1] - t[j]), 0, 1)
    b[-1] = np.clip((L - t[-2]) / (t[-1] - t[-2]), 0, 1)
    Bint = np.zeros((nb, N_LOG))
    Bint[:, 1:] = np.cumsum(0.5 * (b[:, 1:] + b[:, :-1]) * dL, 1)
    return np.diff(Bint, axis=1) / dL, float(L[0]), dL


# ---------------------------------------------------------------------------- features
class _Features:
    """Gradient fields of all basis functions on (H, W) crops, summed over the filters of each group."""

    def __init__(self, filters, groups, scale, energy_scale, chi_cells, log_start, log_step, radius, shape, chunk=32):
        self.spec = _spectra(filters, shape)
        self.groups, self.n_groups = groups, len(scale)
        self.t = torch.as_tensor(_psi_knots(), dtype=torch.float32, device=filters.device)
        self.chi = torch.as_tensor(chi_cells, dtype=torch.float32, device=filters.device)
        self.scale_k = torch.as_tensor(scale, dtype=torch.float32, device=filters.device)[groups]
        self.e_k = torch.as_tensor(energy_scale, dtype=torch.float32, device=filters.device)[groups]
        self.log_start, self.log_step, self.radius, self.shape, self.chunk = log_start, log_step, radius, shape, chunk
        self.n_psi, self.n_chi = N_KNOTS + 1, self.chi.shape[0]
        self.D1 = self.n_groups * self.n_psi
        self.D = self.D1 + self.n_groups * self.n_chi

    def __call__(self, x):
        """(H, W) -> (D, H, W)."""
        H, W = self.shape
        K = self.groups.shape[0]
        m = (2 * self.radius + 1) ** 2
        X = torch.fft.rfft2(x)
        G1 = torch.zeros(self.n_groups, self.n_psi, H, W // 2 + 1, dtype=self.spec.dtype, device=x.device)
        G2 = torch.zeros(self.n_groups, self.n_chi, H, W // 2 + 1, dtype=self.spec.dtype, device=x.device)
        nL = self.chi.shape[1]
        for k0 in range(0, K, self.chunk):
            sl = slice(k0, min(k0 + self.chunk, K))
            spec = self.spec[sl]
            z = torch.fft.irfft2(spec * X, s=(H, W))
            B = _psi_basis(z, self.scale_k[sl], self.t)
            G1.index_add_(0, self.groups[sl], torch.fft.rfft2(B) * spec[:, None].conj())
            e = self.e_k[sl].view(-1, 1, 1)
            a = _box(z * z / e, self.radius).clamp_min(1e-20)
            j = ((torch.log(a) - self.log_start) / self.log_step).floor().clamp(0, nL - 1).long()
            bv = self.chi[:, j] / a  # (n_chi, k, H, W)
            acc = _box(bv.transpose(0, 1).contiguous(), self.radius)  # (k, n_chi, H, W)
            P = ((2.0 / m) * z / e)[:, None] * acc
            G2.index_add_(0, self.groups[sl], torch.fft.rfft2(P) * spec[:, None].conj())
        G = torch.cat([G1.reshape(-1, H, W // 2 + 1), G2.reshape(-1, H, W // 2 + 1)])
        return torch.fft.irfft2(G, s=(H, W))


def _normal_equations(feat, crops, sigma, seed, border, log=None):
    """A, d over the interior pixels of every crop, with one fixed noise draw per crop."""
    D = feat.D
    dev = feat.spec.device
    A = torch.zeros(D, D, device=dev, dtype=torch.float64)
    d = torch.zeros(D, device=dev, dtype=torch.float64)
    g = torch.Generator(device=dev).manual_seed(seed)
    blocks = [D * i // 16 for i in range(17)]
    n = 0
    for x in crops:
        x = x.to(dev, torch.float32)
        y = x + sigma * torch.randn(x.shape, device=dev, generator=g)
        G = feat(y)[:, border:-border, border:-border].reshape(D, -1).double()
        t = ((y - x) / sigma**2)[border:-border, border:-border].reshape(-1).double()
        for a, b in zip(blocks[:-1], blocks[1:]):
            A[a:b, a:].addmm_(G[a:b], G[a:].T)
        d += G @ t
        n += G.shape[1]
    A = A.triu() + A.triu(1).T
    return A / n, d / n


def _select(A, d, Av, dv, O1, O2, D1, log):
    """Ridge and roughness weights by coordinate search on the held-out objective 1/2 c'Av c - dv'c."""
    D = A.shape[0]
    tr = torch.trace(A) / D
    w1 = torch.trace(A[:D1, :D1]) / torch.trace(O1)
    w2 = torch.trace(A[D1:, D1:]) / torch.trace(O2)
    eye = torch.eye(D, device=A.device, dtype=torch.float64)
    cache = {}

    def ev(hp):
        if hp not in cache:
            rg, m1, m2 = hp
            M = A + rg * tr * eye
            M[:D1, :D1] += m1 * w1 * O1
            M[D1:, D1:] += m2 * w2 * O2
            try:
                c = torch.linalg.solve(M, d)
                j = float(0.5 * c @ (Av @ c) - dv @ c)
            except RuntimeError:
                c, j = None, math.inf
            cache[hp] = (c, j if math.isfinite(j) else math.inf)
        return cache[hp]

    cur = [1e-5, 1e3, 1e-2]
    for _ in range(4):
        prev = list(cur)
        for i, vals in enumerate((RIDGES, ROUGH_PSI, ROUGH_CHI)):
            cur = list(min((tuple(cur[:i] + [v] + cur[i + 1 :]) for v in vals), key=lambda hp: ev(hp)[1]))
        if cur == prev:
            break
    hp = tuple(cur)
    log(f"fit_local: ridge {hp[0]:g}, roughness of psi {hp[1]:g}, of chi {hp[2]:g}")
    return cache[hp][0], hp


# ---------------------------------------------------------------------------- data
def _crops(images, size):
    """Non-overlapping size x size crops of every image (tensor (N, H, W) or list of (H, W))."""
    out = []
    for x in images:
        x = torch.as_tensor(x, dtype=torch.float32)
        H, W = x.shape
        for i in range(0, H - size + 1, size):
            for j in range(0, W - size + 1, size):
                out.append(x[i : i + size, j : j + size])
    return out


# ---------------------------------------------------------------------------- fit
def fit_local(
    images,
    sigma: float,
    filters=None,
    groups=None,
    val=0.1,
    radius: int = 5,
    crop: int = 180,
    reg="auto",
    device=None,
    seed: int = 0,
    verbose: bool = False,
) -> LocalFoE:
    r"""
    Fit the one-step MMSE denoiser of a :py:class:`~explicit_priors.LocalFoE` in closed form.

    Parameters
    ----------
    images: Tensor | list
        Clean training images in [0, 1]: (N, H, W), or a list of (H, W). Cut into crop x crop tiles.
    sigma: float
        Noise std.
    filters: Tensor
        (K, s, s) filters, s odd (default: the 482 explicit filters of
        :py:func:`~explicit_priors.filters.explicit482`, with their groups).
    groups: Tensor
        (K,) function index of every filter (default: one per filter).
    val: float | Tensor | list
        Fraction of the images held out to choose the regularisation, or the held-out images themselves.
    radius: int
        Window radius of the local energy (11 x 11 for 5).
    crop: int
        Tile size. Must exceed 2 max(16, s / 2 + 2).
    reg: str | tuple
        "auto", or (ridge, roughness of psi, roughness of chi).
    device: str
        Default: CUDA if available.

    Returns
    -------
    prior: LocalFoE
        With ``objective="mse"``: use it with :py:func:`~explicit_priors.denoise`.
    """
    from .filters import explicit482

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    log = print if verbose else (lambda *a: None)
    if filters is None:
        filters, groups = explicit482()
    filters = torch.as_tensor(filters, dtype=torch.float32, device=device)
    K, s = filters.shape[0], filters.shape[-1]
    groups = torch.arange(K) if groups is None else torch.as_tensor(groups, dtype=torch.long)
    groups = groups.to(device)
    n_groups = int(groups.max()) + 1
    border = max(16, s // 2 + 2)
    if crop <= 2 * border:
        raise ValueError(f"crop must exceed {2 * border} for {s} x {s} filters")
    if isinstance(val, float):
        images = list(images) if not torch.is_tensor(images) else images
        n_val = int(round(val * len(images)))
        train, held = images[: len(images) - n_val], images[len(images) - n_val :]
    else:
        train, held = images, val
    train, held = _crops(train, crop), _crops(held, crop)
    if reg == "auto" and not held:
        raise ValueError("reg='auto' needs held-out images")
    log(f"fit_local: {len(train)} training and {len(held)} held-out crops of {crop} x {crop}, {K} filters")

    with torch.no_grad():
        # scales from the noisy responses of the first 64 training crops
        spec = _spectra(filters, (crop, crop))
        g = torch.Generator(device=device).manual_seed(seed + 7)
        zs = []
        for x in train[:64]:
            x = x.to(device)
            y = x + sigma * torch.randn(x.shape, device=device, generator=g)
            zs.append(torch.fft.irfft2(spec * torch.fft.rfft2(y), s=(crop, crop)))
        z = torch.stack(zs, 1)  # (K, n, crop, crop)
        zi = z[..., border:-border, border:-border].reshape(K, -1)
        za = zi.abs()[:, ::5]
        c = (1.05 * za.kthvalue(int(0.999 * za.shape[1]), dim=1).values).double()
        e = zi.double().var(1)
        a = _box(z.transpose(0, 1) ** 2 / e.float().view(1, -1, 1, 1), radius).clamp_min(1e-20)
        logs = torch.log(a[..., border:-border, border:-border]).flatten()[::97].cpu().numpy()
        del z, zi, za, a
        cg = torch.zeros(n_groups, device=device, dtype=torch.float64).scatter_reduce(0, groups, c, "amax")
        eg = torch.zeros(n_groups, device=device, dtype=torch.float64).index_add(0, groups, e) / torch.bincount(
            groups, minlength=n_groups
        )
        chi_cells, log_start, log_step = _chi_basis(np.linspace(*np.quantile(logs, (0.002, 0.998)), N_CHI))
        feat = _Features(filters, groups, cg.float(), eg.float(), chi_cells, log_start, log_step, radius, (crop, crop))
        A, d = _normal_equations(feat, train, sigma, seed + 11, border)
        Av, dv = _normal_equations(feat, held, sigma, seed + 12, border) if held else (A, d)
        log(f"fit_local: normal equations of size {feat.D}")
        # equal scales for the two blocks (a reparametrisation that keeps one ridge fair)
        D1 = feat.D1
        dg = torch.diagonal(A)
        sc = torch.sqrt(dg[:D1].mean() / dg[D1:].mean())
        Ds = torch.cat(
            [
                torch.ones(D1, device=device, dtype=torch.float64),
                torch.full((feat.D - D1,), float(sc), device=device, dtype=torch.float64),
            ]
        )
        A, Av, d, dv = A * Ds[:, None] * Ds, Av * Ds[:, None] * Ds, d * Ds, dv * Ds
        O1 = torch.block_diag(*[torch.as_tensor(_psi_roughness(_psi_knots()), device=device)] * n_groups)
        Dm = np.diff(np.eye(feat.n_chi), axis=0)
        O2 = torch.block_diag(*[torch.as_tensor(Dm.T @ Dm, device=device)] * n_groups)
        if reg == "auto":
            coef, reg = _select(A, d, Av, dv, O1, O2, D1, log)
        else:
            rg, m1, m2 = reg
            M = A + rg * torch.trace(A) / A.shape[0] * torch.eye(A.shape[0], device=device, dtype=torch.float64)
            M[:D1, :D1] += m1 * torch.trace(A[:D1, :D1]) / torch.trace(O1) * O1
            M[D1:, D1:] += m2 * torch.trace(A[D1:, D1:]) / torch.trace(O2) * O2
            coef = torch.linalg.solve(M, d)
        coef = (coef * Ds).view(-1)
        v = coef[:D1].view(n_groups, N_KNOTS + 1).cpu().numpy()  # f at t_1 .. t_M, then the tail slope
        psi = np.concatenate([np.zeros((n_groups, 1)), v[:, :-1], (v[:, -2] + v[:, -1])[:, None]], 1)
        chi_slope = coef[D1:].view(n_groups, feat.n_chi).cpu().numpy() @ chi_cells
    knots = np.concatenate([_psi_knots(), [2.0]])
    prior = LocalFoE(
        filters.cpu(), groups.cpu(), cg.cpu(), knots, psi, eg.cpu(), chi_slope, log_start, log_step, radius
    )
    prior.sigma, prior.objective = sigma, "mse"
    return prior.to(device)
