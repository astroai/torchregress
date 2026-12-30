r"""Scores of prediction intervals.

``pred`` is a ``(lower, upper)`` tuple or a :class:`torch.distributions.Distribution`. As
everywhere in torchregress, ``alpha`` is the miscoverage rate: ``alpha=0.1`` scores the central 90%
interval of a distribution, :func:`torchregress.distributions.interval`. The output of a
conformal predictor needs no ``alpha``. It has one level, that of its calibrated set, and
:func:`coverage` counts membership in the set itself (:func:`torchregress.distributions.contains`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Distribution

from torchregress.distributions.intervals import _level, contains, interval
from torchregress.distributions.pytree import _reference_tensor
from torchregress.utils.numerics import as_float, as_like, to_tensor, traced
from torchregress.utils.reduction import align
from torchregress.utils.validation import carrier

from ._common import reduce_scores

__all__ = ["coverage", "interval_score", "interval_width"]


def _bounds(pred: Any, alpha: float | None) -> tuple[Tensor, Tensor]:
    """``(lower, upper)`` of a tuple, or of a distribution at ``alpha``."""
    pred = carrier(pred)
    if isinstance(pred, Distribution):
        return interval(pred, alpha=alpha)
    if not isinstance(pred, (tuple, list)) or len(pred) != 2:
        raise TypeError(
            f"pred must be a (lower, upper) tuple or a Distribution, got {type(pred).__name__}"
        )
    lo = as_float(pred[0])
    lo, hi = torch.broadcast_tensors(lo, as_like(pred[1], lo))
    if not traced() and bool((hi < lo).any()):
        raise ValueError("upper bounds must be greater than or equal to lower bounds")
    return lo, hi


def _targets(y_true: ArrayLike, lo: Tensor) -> Tensor:
    """``y_true`` shaped as the bounds; ``[N]`` and ``[N, 1]`` match."""
    y = as_like(y_true, lo)
    if y.shape == lo.shape + (1,):
        y = y.squeeze(-1)
    elif lo.shape == y.shape + (1,):
        y = y.unsqueeze(-1)
    if y.shape != torch.broadcast_shapes(y.shape, lo.shape):
        raise ValueError(f"y_true shape {tuple(y.shape)} does not fit bounds {tuple(lo.shape)}")
    return y


def interval_score(
    pred: Distribution | tuple[ArrayLike, ArrayLike],
    y_true: ArrayLike,
    /,
    *,
    alpha: float | None = None,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Interval (Winkler) score: the width, plus a penalty for each target outside.

    .. math:: (u - l) + \tfrac{2}{\alpha}\big[(l - y)_+ + (y - u)_+\big]

    Args:
        pred: A distribution, or a tuple ``(lower, upper)``, which is used as given.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        alpha: Miscoverage rate, 0.1 for a 90% interval, which sets the penalty. Needed for a
            tuple too: only the output of a conformal predictor knows its own.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per target.

    Example:
        >>> import torch
        >>> from torchregress.metrics import interval_score
        >>> interval_score((torch.zeros(2), torch.ones(2)), torch.tensor([0.5, 2.0]), alpha=0.5)
        tensor(3.)
    """
    pred = carrier(pred)
    alpha = _level(pred, alpha, "interval_score")
    lo, hi = _bounds(pred, alpha)
    y = _targets(y_true, lo)
    miss = (lo - y).clamp_min(0) + (y - hi).clamp_min(0)
    score = (hi - lo) + (2.0 / alpha) * miss
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def coverage(
    pred: Distribution | tuple[ArrayLike, ArrayLike],
    y_true: ArrayLike,
    /,
    *,
    alpha: float | None = None,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Fraction of targets inside the prediction set, :math:`\overline{\mathbf 1\{y \in C(x)\}}`.

    For a distribution, membership is :func:`~torchregress.distributions.contains`: in the
    central ``1 - alpha`` interval, target by target, or in the set of a conformal output. That
    set may cover whole rows, and the result is then the fraction of rows with every target
    inside, which is what the predictor guarantees (of the rows without a masked target).

    Args:
        pred: A distribution, or a tuple ``(lower, upper)``, which is used as given.
        y_true: Targets.
        alpha: Miscoverage rate of the interval of a distribution. Needed, except for the output
            of a conformal predictor.
        mask: True where a target was observed.
        weights: Weights of the rows or of the targets.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import coverage
        >>> coverage((torch.zeros(4), torch.ones(4)), torch.tensor([0.0, 0.5, 1.0, 2.0]))
        tensor(0.7500)
    """
    pred = carrier(pred)
    if isinstance(pred, Distribution):
        inside = contains(pred, y_true, alpha=alpha)
        inside = inside.to(as_float(_reference_tensor(pred)).dtype)
    else:
        lo, hi = _bounds(pred, alpha)
        y = _targets(y_true, lo)
        inside = ((y >= lo) & (y <= hi)).to(lo.dtype)
    seen = align(~to_tensor(y_true).isnan(), inside, "y_true")  # NaN as in the other scores
    inside = torch.where(seen, inside, math.nan)
    return reduce_scores(inside, mask=mask, weights=weights, reduction=reduction)


def interval_width(
    pred: Distribution | tuple[ArrayLike, ArrayLike],
    /,
    *,
    alpha: float | None = None,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Mean width of the intervals, :math:`\overline{u(x) - l(x)}`: lower is sharper.

    For the output of a level-set conformal predictor, the width of the smallest interval
    that holds its set.

    Args:
        pred: A distribution, or a tuple ``(lower, upper)``, which is used as given.
        alpha: Miscoverage rate, 0.1 for a 90% interval. Needed for a distribution, except for the
            output of a conformal predictor.
        mask: True where a target counts.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per target.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import interval_width
        >>> interval_width(Normal(torch.zeros(3), torch.ones(3)), alpha=0.1)  # 2 * 1.645
        tensor(3.2897)
    """
    lo, hi = _bounds(pred, alpha)
    return reduce_scores(hi - lo, mask=mask, weights=weights, reduction=reduction)
