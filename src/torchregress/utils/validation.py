"""Checks of arguments shared by the whole library (private)."""

from collections.abc import Sequence
from typing import Any, TypeVar

import torch
from torch.distributions import Distribution

from .numerics import not_half, traced

_Value = TypeVar("_Value", bound=float | torch.Tensor)


def carrier(pred: Any) -> Any:
    """``pred``, or the prediction that carries it if it is a joint region."""
    return getattr(pred, "_carrier", pred)


def as_dist(pred: Any, what: str) -> Distribution:
    """``pred``, checked to be a distribution. A joint region gives the one that carries it."""
    from ..distributions.pytree import _adopt

    pred = carrier(pred)
    if isinstance(pred, Distribution):
        _adopt(pred)
        return not_half(pred)
    raise TypeError(
        f"{what} needs a torch.distributions.Distribution, got {type(pred).__name__}. For a "
        "Gaussian use torch.distributions.Normal(mean, std), for draws or quantiles "
        "Empirical(samples) or QuantileDistribution(levels, values) of torchregress.distributions."
    )


def match_shape(target: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """``target`` in ``shape``, adding or dropping one trailing singleton axis.

    ``[N]`` and ``[N, 1]`` match; any other difference raises, because broadcasting
    ``[N, 1]`` against ``[N]`` would pair every prediction with every target.
    """
    shape = tuple(shape)
    if target.shape == shape:
        return target
    if target.shape == shape + (1,):
        return target.squeeze(-1)
    if target.shape + (1,) == shape:
        return target.unsqueeze(-1)
    raise ValueError(f"target has shape {tuple(target.shape)} but the prediction needs {shape}")


def match_rows(target: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """:func:`match_shape`, except that one prediction takes the targets of any number of rows.

    One prediction has no axis of rows, or one of size one: ``[]``, ``[1]``, ``[D]`` or
    ``[1, D]``. Then ``target``, ``[N]`` or ``[N, D]``, keeps its shape and broadcasts.
    """
    try:
        return match_shape(target, shape)
    except ValueError:
        one = tuple(shape[next((i for i, n in enumerate(shape) if n != 1), len(shape)) :])
        if tuple(target.shape[target.dim() - len(one) :]) == one:
            return target
        raise


def alpha_levels(alpha: float | Sequence[float]) -> tuple[tuple[float, ...], bool]:
    """Miscoverage levels as a tuple, and whether ``alpha`` was a single number."""
    scalar = isinstance(alpha, (int, float))
    levels = (float(alpha),) if scalar else tuple(float(a) for a in alpha)  # type: ignore
    if not levels or any(not 0.0 < a < 1.0 for a in levels):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if len(set(levels)) != len(levels):
        raise ValueError(f"the levels of alpha must be distinct, got {alpha}")
    return levels, scalar


def refuse_missing(
    who: str, name: str, value: torch.Tensor, seen: torch.Tensor | None = None
) -> None:
    """Raise if ``value`` holds NaN, the mark of a missing value; with a mask, where it is true."""
    missing = value.isnan() if seen is None else value.isnan() & seen
    if bool(missing.any()):
        hint = "" if seen is None else ", or mask them"
        raise ValueError(f"{who}: NaN in {name}; leave out rows with missing values{hint}")


def validate_reduction(reduction: str) -> str:
    """``reduction``, refused if it is not ``"none"``, ``"mean"`` or ``"sum"``."""
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"reduction must be 'none', 'mean' or 'sum', got {reduction!r}")
    return reduction


def validate_positive(value: _Value, name: str, allow_zero: bool = False) -> _Value:
    """``value``, refused with its ``name`` if any of it is NaN, negative, or zero unless
    ``allow_zero``."""
    if isinstance(value, torch.Tensor):
        if traced():  # no checks on values
            return value
        ok = bool(((value >= 0) if allow_zero else (value > 0)).all())
    else:
        ok = (value >= 0) if allow_zero else (value > 0)
    if not ok:
        found = str(value)
        if isinstance(value, torch.Tensor):
            found = "a tensor with NaN" if value.isnan().any() else f"a minimum of {value.min()}"
        raise ValueError(
            f"{name} must be {'non-negative' if allow_zero else 'positive'}, got {found}"
        )
    return value
