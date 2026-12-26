"""Inputs measured with noise, passed as a distribution around the observed values (private)."""

from __future__ import annotations

from torch import Tensor
from torch.distributions import Distribution

from .._predictions import rows2d
from ..distributions._support import with_moments
from ..distributions.operators import _covariance
from ..utils.numerics import to_f64

__all__ = ["noisy_rows"]


def noisy_rows(x: Distribution, least: int = 0) -> tuple[Tensor, Tensor]:
    """Observed inputs ``[N, D]`` and their noise, in float64, with at least ``least`` rows.

    The noise is a variance ``[N, D]`` for a scalar family such as ``Normal(w, sigma)`` and a
    covariance ``[N, D, D]`` for a distribution over the ``D`` inputs, with a first axis of 1
    when all rows have the same.
    """
    if not isinstance(x, Distribution):
        raise TypeError(
            f"x must be a distribution such as Normal(w, sigma), got {type(x).__name__}"
        )
    x = with_moments(x)
    w = x.mean
    if w.dim() not in (1, 2):
        raise ValueError(f"x must hold rows [N] or [N, D], got shape {tuple(w.shape)}")
    if len(w) < least:
        raise ValueError(f"the variance of the inputs needs at least {least} rows, got {len(w)}")
    if x.event_shape:
        noise = _covariance(x)
        if noise is None:
            raise TypeError(f"the covariance of a {type(x).__name__} is not known in closed form")
    else:
        noise = rows2d(x.variance)
    if (noise == noise[:1]).all():
        noise = noise[:1]
    return to_f64(rows2d(w)), to_f64(noise)
