"""The reduction that every loss and metric uses."""

from __future__ import annotations

import pytest
import torch

from torchregress.utils.reduction import by_row, effective_weights, reduce_values

VALUES = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


@pytest.mark.parametrize(
    "mask, weights, want",
    [
        (None, None, 21.0 / 6),
        (None, [2.0, 1.0, 0.0], (2 * 3.0 + 7.0) / 6),
        ([True, False, True], None, (3.0 + 11.0) / 4),
        ([[1, 0], [1, 1], [0, 0]], [1.0, 2.0, 3.0], (1.0 + 2 * 7.0) / 5),
        ([[[1, 1], [1, 0]], [[1, 1], [1, 1]], [[0, 0], [1, 1]]], None, (1.0 + 7.0 + 6.0) / 4),
        ([False] * 3, None, 0.0),
    ],
)
def test_mean_is_the_weighted_sum_over_the_sum_of_weights(mask, weights, want) -> None:
    mask = None if mask is None else torch.tensor(mask)
    weights = None if weights is None else torch.tensor(weights)
    assert reduce_values(VALUES, mask, weights).item() == pytest.approx(want)
    each = reduce_values(VALUES, mask, weights, "none")
    assert each.shape == VALUES.shape
    assert reduce_values(VALUES, mask, weights, "sum") == each.sum()
    assert torch.equal(each, effective_weights(VALUES, mask, weights) * VALUES)


def test_entries_of_zero_weight_contribute_nothing_whatever_their_value() -> None:
    values = torch.tensor([1.0, float("nan"), float("inf")], requires_grad=True)
    out = reduce_values(values, torch.tensor([True, False, True]), torch.tensor([1.0, 1.0, 0.0]))
    out.backward()
    assert out == 1.0
    assert values.grad.tolist() == [1.0, 0.0, 0.0]


def test_wrong_shapes_and_reductions_raise() -> None:
    with pytest.raises(ValueError, match="mask shape"):
        reduce_values(VALUES, torch.ones(2, dtype=torch.bool))
    with pytest.raises(ValueError, match="weights shape"):
        reduce_values(VALUES, weights=torch.ones(3, 3))
    row = torch.ones(1, 3)  # one row of three, which is not one value for each of three rows
    with pytest.raises(ValueError, match=r"weights shape \(1, 3\) does not fit .* \(3,\)"):
        reduce_values(VALUES[:, 0], weights=row)
    for given in ({"mask": row, "weights": None}, {"mask": None, "weights": row}):
        with pytest.raises(ValueError, match=r"shape \(1, 3\) does not fit .* \(3,\)"):
            by_row(VALUES[:, 0], **given)
    with pytest.raises(ValueError, match="reduction must be"):
        reduce_values(VALUES, reduction="median")


def test_one_weight_per_row_fits_a_mask_of_single_targets() -> None:
    """``[N]``, ``[N, 1]`` and ``[N, D]`` weights that say the same give the same."""
    rows, mask = VALUES.sum(1), torch.tensor([[True, False], [True, True], [False, False]])
    w = torch.tensor([1.0, 2.0, 3.0])
    want = by_row(rows, mask, w)
    for same in (w[:, None], w[:, None].expand(3, 2)):
        got = by_row(rows, mask, same)
        assert torch.equal(got[0], want[0])
        assert torch.equal(got[1][got[0]], want[1][want[0]])
