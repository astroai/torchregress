"""Checks of arguments."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from torchregress.utils.numerics import to_tensor
from torchregress.utils.validation import (
    alpha_levels,
    match_shape,
    validate_positive,
    validate_reduction,
)


def test_match_shape_moves_one_trailing_axis_only() -> None:
    y = torch.arange(4.0)
    assert match_shape(y, (4,)) is y
    assert match_shape(y, (4, 1)).shape == (4, 1)
    assert match_shape(y[:, None], (4,)).shape == (4,)
    for shape in [(4, 2), (1, 4), (2, 2)]:
        with pytest.raises(ValueError, match="target has shape"):
            match_shape(y, shape)


def test_to_tensor_reads_what_numpy_reads() -> None:
    column_major = np.asfortranarray(np.arange(6.0).reshape(2, 3))
    out = to_tensor(column_major)
    assert out.is_contiguous() and out.tolist() == column_major.tolist()
    locked = np.arange(3.0)
    locked.flags.writeable = False
    to_tensor(locked)[0] = 5.0  # a copy
    assert locked[0] == 0.0
    t = torch.ones(2)
    assert to_tensor(t) is t
    assert to_tensor([1, 2.5]).tolist() == [1.0, 2.5]
    assert to_tensor([1, 2.1]).dtype == to_tensor(2.1).dtype == torch.float64  # as in NumPy
    assert to_tensor([1, 2]).dtype == torch.int64
    assert to_tensor([1, 0], torch.bool, torch.device("cpu")).tolist() == [True, False]


def test_alpha_levels() -> None:
    assert alpha_levels(0.1) == ((0.1,), True)
    assert alpha_levels([0.1, 0.2]) == ((0.1, 0.2), False)
    for bad in (0.0, 1.0, -0.1, math.nan, [], [0.1, 0.1]):
        with pytest.raises(ValueError, match="alpha"):
            alpha_levels(bad)


def test_validate_reduction() -> None:
    assert validate_reduction("sum") == "sum"
    with pytest.raises(ValueError, match="reduction must be"):
        validate_reduction("max")


@pytest.mark.parametrize("value", [1.0, 3, torch.tensor([0.5, 2.0])])
def test_validate_positive_accepts(value: float | torch.Tensor) -> None:
    assert validate_positive(value, "scale") is value


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan])
def test_validate_positive_refuses_numbers_and_tensors(value: float) -> None:
    for bad in (value, torch.tensor([1.0, value])):
        with pytest.raises(ValueError, match="scale must be positive, got"):
            validate_positive(bad, "scale")
        if value == 0.0:
            assert validate_positive(bad, "scale", allow_zero=True) is bad
        else:
            with pytest.raises(ValueError, match="scale must be non-negative, got"):
                validate_positive(bad, "scale", allow_zero=True)
