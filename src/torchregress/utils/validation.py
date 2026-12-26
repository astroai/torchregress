"""Checks of arguments shared by the whole library (private)."""

from collections.abc import Sequence
from typing import Any, TypeVar, Union

import numpy as np
import torch
from torch.distributions import Distribution

from .numerics import traced

_Value = TypeVar("_Value", bound=Union[float, torch.Tensor])


def to_tensor(data: Any) -> torch.Tensor:
    """``data`` as a tensor: a tensor (returned as it is) or anything NumPy reads.

    NumPy arrays, nested lists and numbers go through :func:`torch.as_tensor`.  Any
    other object that converts to an array (a pandas or polars frame or series, an
    xarray array) is converted by NumPy first; torch alone rejects a frame and reads
    a series element by element.  A read-only array is copied, so the tensor never
    aliases memory torch may not write to, and a column-major one (what a polars
    frame gives) is copied to row-major, so the same numbers give the same fit to the
    last bit whatever container they came in.
    """
    if isinstance(data, torch.Tensor):
        return data
    if not isinstance(data, (np.ndarray, list, tuple, int, float, bool)) and hasattr(
        data, "__array__"
    ):
        data = np.asarray(data)
    if isinstance(data, np.ndarray) and not (data.flags.writeable and data.flags.c_contiguous):
        data = np.array(data, order="C")  # a writable, row-major copy
    return torch.as_tensor(data)


def carrier(pred: Any) -> Any:
    """``pred``, or the prediction that carries it if it is a joint region."""
    return getattr(pred, "_carrier", pred)


def as_dist(pred: Any, what: str) -> Distribution:
    """``pred``, checked to be a distribution. A joint region gives the one that carries it."""
    from ..distributions.pytree import _adopt

    pred = carrier(pred)
    if isinstance(pred, Distribution):
        _adopt(pred)
        return pred
    raise TypeError(
        f"{what} needs a torch.distributions.Distribution, got {type(pred).__name__}. "
        "Wrap draws in Empirical(samples), quantiles in QuantileDistribution(levels, "
        "values), a Gaussian in Normal(mean, std)."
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


def alpha_levels(alpha: Union[float, Sequence[float]]) -> tuple[tuple[float, ...], bool]:
    """Miscoverage levels as a tuple, and whether ``alpha`` was a single number."""
    scalar = isinstance(alpha, (int, float))
    levels = (float(alpha),) if scalar else tuple(float(a) for a in alpha)  # type: ignore
    if not levels or any(not 0.0 < a < 1.0 for a in levels):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if len(set(levels)) != len(levels):
        raise ValueError(f"the levels of alpha must be distinct, got {alpha}")
    return levels, scalar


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
