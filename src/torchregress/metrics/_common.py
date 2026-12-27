"""Inputs, draws and reductions shared by the metrics."""

from __future__ import annotations

import math

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Distribution

from torchregress.distributions import Empirical, quantile
from torchregress.distributions._support import with_moments
from torchregress.distributions.crps import beside
from torchregress.distributions.pytree import _draw
from torchregress.utils.numerics import as_float, to_tensor, traced, work_dtype
from torchregress.utils.reduction import effective_weights, reduce_values
from torchregress.utils.validation import carrier, match_rows


def point_of(pred: Distribution | ArrayLike, middle: bool = False) -> Tensor:
    """Point predictions: a tensor as it is, or the mean of a distribution, or its median."""
    pred = carrier(pred)
    if not isinstance(pred, Distribution):
        return as_float(pred)
    return quantile(pred, 0.5) if middle else with_moments(pred).mean


def finite(values: Tensor, name: str) -> Tensor:
    """``values``, or an error if one of them is NaN or infinite."""
    if not traced() and not bool(values.isfinite().all()):
        raise ValueError(f"{name} contains NaN or infinite values; mask= leaves them out")
    return values


def point_pair(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    mask: ArrayLike | None = None,
    *,
    middle: bool = False,
) -> tuple[Tensor, Tensor]:
    """Point predictions (:func:`point_of`) and targets of one shape and dtype, zero where
    ``mask`` is false. One prediction is repeated for every row of the targets."""
    pred, true = point_of(pred, middle), as_float(y_true)
    dtype = torch.promote_types(pred.dtype, true.dtype)
    dtype = work_dtype(pred.device) if dtype == torch.float64 else dtype
    pred = pred.to(dtype)
    true = match_rows(true.to(device=pred.device, dtype=dtype), pred.shape)
    pred, true = torch.broadcast_tensors(pred, true)
    if mask is not None:
        keep = effective_weights(true, mask) > 0
        pred, true = (torch.where(keep, t, 0.0) for t in (pred, true))
    return finite(pred, "pred"), finite(true, "y_true")


def draws_of(dist: Distribution, n_samples: int, y: Tensor) -> Tensor:
    """Draws ``[S, *batch, *event]`` of ``dist``, its own for ``Empirical``, else sampled, that
    broadcast against ``y``: one prediction may have many targets."""
    return beside(dist.samples if isinstance(dist, Empirical) else _draw(dist, n_samples), y)


def _check_weights(weights: ArrayLike | None) -> None:
    if weights is not None and not traced():
        w = to_tensor(weights)
        if not bool((torch.isfinite(w) & (w >= 0)).all()):
            raise ValueError("weights must be finite and non-negative")


def entry_weights(
    values: Tensor, mask: ArrayLike | None = None, weights: ArrayLike | None = None
) -> Tensor:
    """Weight of each entry of ``values`` (0 where masked), after checking the weights."""
    _check_weights(weights)
    return effective_weights(values, mask, weights)


def reduce_scores(
    values: Tensor,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    """Reduce per-entry scores as the losses do, after checking the weights. The mean of no entry
    is NaN: 0 would be a perfect score."""
    _check_weights(weights)
    return reduce_values(values, mask, weights, reduction, nothing=math.nan)
