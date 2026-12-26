r"""Probabilities, quantiles and central prediction intervals of predictive distributions.

:func:`cdf`, its inverse :func:`quantile`, and :func:`interval`, the central
:math:`1 - \alpha` interval

.. math::

    \bigl[F^{-1}(\alpha / 2),\; F^{-1}(1 - \alpha / 2)\bigr],

take any predictive distribution; without an ``icdf`` of its own, quantiles come from a search on
its CDF.
:func:`contains` says whether targets lie in the interval.

The output of a conformal predictor carries its calibrated set and the level of that set, and
these functions then take no other level. :func:`interval` is the set, or the smallest interval
that encloses it (a box for vector targets), and :func:`contains` is membership in the set itself.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Optional, Protocol, Union

import torch
from torch import Tensor
from torch.distributions import Distribution

from ..utils.numerics import as_like, traced
from ..utils.validation import as_dist
from ._univariate import _cdf, _quantile
from .operators import _per_target
from .pytree import _SET, _candidates, _reference_tensor

__all__ = ["cdf", "contains", "interval", "quantile"]


class _CarriedSet(Protocol):
    """A calibrated prediction set carried by a distribution (one set per row)."""

    alphas: tuple[float, ...]

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]: ...

    def contains(self, y: Tensor, alpha: float) -> Tensor: ...

    def map(self, fn: Any, *others: Any) -> _CarriedSet:
        """The set of ``tree_map(fn, carrier, *others' carriers)``."""
        ...


def _level(dist: Any, alpha: Optional[float], who: str, default: Optional[float] = None) -> float:
    """``alpha``, or the level of the set that a conformal output carries, which has no other.
    ``default`` is for the functions that show which level they took."""
    carried: Optional[_CarriedSet] = getattr(dist, _SET, None)
    levels = () if carried is None else carried.alphas
    if alpha is None:
        if len(levels) == 1:
            return levels[0]
        if levels:
            raise ValueError(
                f"{who}: this prediction carries sets at several levels, alpha={list(levels)}: "
                "pass alpha= to choose one"
            )
        if default is not None:
            return default
        raise ValueError(
            f"{who} needs a level, such as alpha=0.1 for a 90% interval. Only the output of a "
            "conformal predictor has one of its own, which truncate, convolve, mixture and tables "
            "drop"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    for level in levels:
        if math.isclose(level, alpha, rel_tol=1e-6):
            return level
    if levels:
        raise ValueError(
            f"{who}: this prediction is calibrated at alpha={', '.join(f'{a:g}' for a in levels)}, "
            f"not at {alpha:g}. Fit a predictor for that level, or take quantile(dist, q), which "
            "no guarantee covers"
        )
    return float(alpha)


def cdf(dist: Distribution, x: Union[float, Tensor]) -> Tensor:
    r"""Probability :math:`F(x) = P(Y \le x)` of a predictive distribution.

    Of any of them, also where ``dist.cdf`` is missing, as in torch's Student-t, Beta and counts.
    For several targets it is that of each :func:`marginal`, from draws where that has no closed
    form. :func:`quantile` is its inverse.

    Args:
        dist: A predictive distribution of one target or of a vector of targets.
        x: Values that broadcast to ``batch_shape + event_shape``: a number, one value for each
            row, or ``[K, 1]`` for ``K`` values that all rows share. ``[N]`` is one value for each
            row also where the prediction has the shape ``[N, 1]``.

    Returns:
        A tensor of the broadcast shape.

    Example:
        >>> import torch
        >>> from torch.distributions import StudentT
        >>> from torchregress.distributions import cdf
        >>> 1.0 - cdf(StudentT(5.0, torch.tensor([0.0, 2.0])), 2.0)  # the chance of more than 2
        tensor([0.0510, 0.5000])
    """
    base = _per_target(as_dist(dist, "cdf(dist, x)"))
    ref = _reference_tensor(base)
    x = as_like(x, ref)
    if x.shape + (1,) == base.batch_shape:  # one value for each row, not all for all of them
        x = x.unsqueeze(-1)
    return _cdf(base, x.expand(torch.broadcast_shapes(x.shape, base.batch_shape)))


def quantile(dist: Distribution, q: Union[float, Sequence[float], Tensor]) -> Tensor:
    r"""Quantiles :math:`F^{-1}(q)` of a predictive distribution, the inverse of :func:`cdf`.

    Families without an ``icdf`` are solved from their CDF :math:`F`, and carry the gradient of the
    implicit function theorem,
    :math:`\partial x / \partial \theta = -(\partial F / \partial \theta) / f(x)`. Those of counts
    are counts: the smallest whose CDF reaches ``q``. For several targets they are those of each
    :func:`marginal`, from draws where that has no closed form.

    Args:
        dist: A predictive distribution of one target or of a vector of targets.
        q: Probabilities in ``(0, 1)``: a number, or a list or tensor of them.

    Returns:
        A tensor of shape ``q.shape + batch_shape + event_shape``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import mixture, quantile
        >>> pred = mixture([Normal(torch.tensor([0.0, 5.0]), 1.0), Normal(torch.zeros(2), 1.0)])
        >>> quantile(pred, 0.5)  # the medians
        tensor([0.0000, 2.5000])
        >>> quantile(pred, [0.05, 0.5, 0.95]).shape
        torch.Size([3, 2])
    """
    base = _per_target(as_dist(dist, "quantile(dist, q)"))
    ref = _reference_tensor(base)
    q = torch.as_tensor(q, dtype=None if isinstance(q, Tensor) else torch.float64)
    if not traced() and not bool(((q > 0.0) & (q < 1.0)).all()):
        raise ValueError(f"q must lie in (0, 1), got {q.tolist()}")
    upper = q > 0.5  # counted from the nearer tail, where the level has more digits
    level = torch.where(upper, 1.0 - q, q)

    def of_rows(t: Tensor) -> Tensor:
        return t.reshape(q.shape + (1,) * len(base.batch_shape)).expand(q.shape + base.batch_shape)

    return _quantile(base, of_rows(level.to(ref)), of_rows(upper.to(ref.device)))


def interval(dist: Distribution, *, alpha: Optional[float] = None) -> tuple[Tensor, Tensor]:
    r"""Central ``1 - alpha`` prediction interval of a predictive distribution.

    ``alpha`` is the miscoverage rate, as everywhere in torchregress: ``alpha=0.1`` gives the 90%
    interval :math:`[F^{-1}(\alpha/2), F^{-1}(1 - \alpha/2)]`, from the :func:`quantile` of each
    target. The bounds have its gradients, so an interval score can train a mixture head. Those of
    counts are counts, and hold at least ``1 - alpha``. See :mod:`torchregress.joint` for regions
    of several targets.

    The output of a conformal predictor has the level it was calibrated for, and its interval is
    the conformal set, with its coverage guarantee. Where that set is not an interval
    (:class:`~torchregress.conformal.CTI`, joint regions) it is the smallest interval, or box, that
    holds it; :func:`contains` tests membership in the set itself.

    Args:
        dist: A predictive distribution of one target or of a vector of targets, or an
            output of :mod:`torchregress.conformal`.
        alpha: Miscoverage rate in ``(0, 1)``. Needed, except for the output of a conformal
            predictor, which takes only its own.

    Returns:
        ``(lower, upper)``, each of shape ``batch_shape + event_shape``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import interval
        >>> lo, hi = interval(Normal(torch.zeros(2), torch.ones(2)), alpha=0.1)
        >>> hi
        tensor([1.6449, 1.6449])
    """
    dist = as_dist(dist, "interval(dist, alpha=)")
    return _central(dist, _level(dist, alpha, "interval"))


def _central(dist: Distribution, alpha: float) -> tuple[Tensor, Tensor]:
    """:func:`interval` at any level: that of the distribution where the calibrated set has
    another."""
    carried: Optional[_CarriedSet] = getattr(dist, _SET, None)
    if carried is not None and alpha in carried.alphas:
        return carried.interval(alpha)
    base = _per_target(dist)
    ref = _reference_tensor(base)
    level = torch.full(base.batch_shape, alpha / 2.0, dtype=ref.dtype, device=ref.device)
    low = torch.zeros_like(level, dtype=torch.bool)
    return _quantile(base, level, low), _quantile(base, level, ~low)


def contains(dist: Distribution, y: Any, *, alpha: Optional[float] = None) -> Tensor:
    r"""Whether ``y`` lies in the prediction set of ``dist``.

    For a prediction, in the closed central ``1 - alpha`` interval of :func:`interval`, target by
    target: ``y [*S, *batch, *event] -> [*S, *batch, *event]``.

    For the output of a conformal predictor, in the calibrated set. A set for the whole vector of
    several targets gives one answer per row, ``y [*S, n, ...] -> [*S, n]``: joint regions, and
    intervals that were not made ``per_target``. The mean over test rows estimates what the
    predictor guarantees.

    Args:
        dist: A predictive distribution, or an output of :mod:`torchregress.conformal`.
        y: Targets, optionally with leading sample axes.
        alpha: Miscoverage rate in ``(0, 1)``. Needed, except for the output of a conformal
            predictor, which takes only its own.

    Returns:
        A boolean tensor.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import contains
        >>> contains(Normal(torch.zeros(3), 1.0), torch.tensor([0.0, 1.0, 2.0]), alpha=0.1)
        tensor([ True,  True, False])
    """
    dist = as_dist(dist, "contains(dist, y, alpha=)")
    alpha = _level(dist, alpha, "contains")
    carried: Optional[_CarriedSet] = getattr(dist, _SET, None)
    if carried is not None:
        return carried.contains(torch.as_tensor(y), alpha)
    lower, upper = _central(dist, alpha)
    y = _candidates(y, lower.shape, lower)
    return (lower <= y) & (y <= upper)
