"""
Priors shipped with the package, fitted in closed form on the 400 BSD training images. Use them with
:py:func:`~explicit_priors.denoise` at their noise level.

* ``"map_*"``: MAP priors on 485 analytic filters (31 x 31) with monotone potentials (8 Gauss-Newton steps), also
  regularisers for inverse problems.
* ``"mmse_482"``: one-step MMSE denoiser on 482 analytic filters (61 x 61) with a local-energy term
  (:py:class:`~explicit_priors.LocalFoE`), 28.82 dB on BSD68.

====================  ==========
name                  noise std
====================  ==========
``"map_0.05"``        0.05
``"map_0.1"``         0.1
``"map_0.2"``         0.2
``"mmse_482"``        25 / 255
====================  ==========
"""

from pathlib import Path

import torch

from .foe import FoE
from .local import LocalFoE

WEIGHTS = Path(__file__).resolve().parent / "weights"


def available() -> list:
    """Names of the shipped priors."""
    return sorted(p.stem for p in WEIGHTS.glob("*.pt"))


def pretrained(name: str, map_location=None):
    """
    A shipped prior.

    Parameters
    ----------
    name: str
        One of :py:func:`available`, e.g. ``"map_0.1"``.
    map_location: str
        Device to load to.

    Returns
    -------
    prior: FoE | LocalFoE
    """
    path = WEIGHTS / f"{name}.pt"
    if not path.exists():
        raise ValueError(f"unknown prior '{name}', available: {', '.join(available())}")
    kind = torch.load(path, map_location="cpu", weights_only=True).get("model", "foe")
    return (LocalFoE if kind == "local" else FoE).load(path, map_location=map_location)
