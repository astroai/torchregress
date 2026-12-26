"""What post-hoc objects ask of the predictions and targets they are given (private).

A calibrator, a conformal predictor or a test-time adapter takes a distribution or a tensor of
point predictions, one per row, and targets of the same shape. These helpers read shapes,
moments, quantiles and densities off them, with errors that name the caller (``who``).
"""

from __future__ import annotations

from typing import Any, Union

import torch
from torch import Tensor
from torch.distributions import Distribution, Independent

from .distributions._support import atoms, is_a, with_moments
from .distributions.pytree import _reference_tensor
from .utils.numerics import to_tensor
from .utils.validation import as_dist, match_shape

Prediction = Union[Distribution, Tensor]


def value_shape(pred: Prediction, who: str) -> torch.Size:
    """Shape of the targets that ``pred`` predicts: ``batch_shape + event_shape`` of a
    distribution (rows on the first batch axis), or the shape of a tensor of points."""
    if isinstance(pred, Distribution):
        if not pred.batch_shape:
            raise ValueError(
                f"{who} needs one prediction per row: a distribution with a batch axis, "
                f"got {type(pred).__name__} with batch shape ()"
            )
        return torch.Size(pred.batch_shape + pred.event_shape)
    if not pred.shape:
        raise ValueError(f"{who} needs one prediction per row, got a scalar")
    return pred.shape


def device_of(pred: Prediction) -> torch.device:
    if isinstance(pred, Distribution):
        return _reference_tensor(pred).device
    return pred.device


def target_like(y: Any, shape: torch.Size, device: torch.device, who: str) -> Tensor:
    """The ``y`` of a fit with the value shape of the predictions (``[n]`` and ``[n, 1]`` agree)."""
    if isinstance(y, Distribution):
        raise TypeError(f"{who}: the targets are a {type(y).__name__}; the prediction goes first")
    if not shape.numel():
        raise ValueError(f"{who}: there are no rows")
    target = to_tensor(y, device=device)
    try:
        return match_shape(target, shape)
    except ValueError:
        raise ValueError(
            f"{who}: y has shape {tuple(target.shape)}, the predictions predict targets of "
            f"shape {tuple(shape)} (one per row)"
        ) from None


def rows2d(t: Tensor) -> Tensor:
    """``[n, ...] -> [n, k]``: the layout of the predictors' internal tensors."""
    return t.unsqueeze(-1).flatten(1)  # also for no rows, unlike a reshape


def _lacks(dist: Distribution, what: str, who: str, err: Exception) -> TypeError:
    why = f": {err}" if str(err) else ""
    return TypeError(f"{who} needs the {what} of {type(dist).__name__}, which has none{why}")


def center(pred: Prediction, who: str) -> Tensor:
    """Point predictions: a tensor as it is, or the mean of a distribution."""
    if isinstance(pred, Distribution):
        try:
            return with_moments(pred).mean
        except NotImplementedError as err:
            raise _lacks(pred, "mean", who, err) from err
    return pred


def mean_and_variance(dist: Distribution, who: str) -> tuple[Tensor, Tensor]:
    """Both from one integral, for the distributions that have no formula."""
    known = with_moments(dist)
    base: Any = scalar_base(known)
    try:
        if getattr(base, "_by_quadrature", False):
            return base._moments()
        return known.mean, known.variance
    except NotImplementedError as err:
        raise _lacks(dist, "mean and variance", who, err) from err


def scalar_base(dist: Distribution) -> Distribution:
    """The distribution of one component of an ``Independent`` one."""
    while is_a(dist, Independent):
        dist = dist.base_dist
    return dist


def continuous(dist: Distribution, who: str) -> None:
    """Refuse counts and limits, which a map of the values would move."""
    base = scalar_base(as_dist(dist, who))
    if atoms(base):
        raise TypeError(
            f"{who} moves the values of a prediction, and those of {type(base).__name__} with a "
            "probability (counts, or a limit) must stay; use PITCalibrator, which leaves them"
        )
