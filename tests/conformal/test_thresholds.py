"""The conformal quantile against its definition, with exact ranks and brute force."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from torchregress.conformal import finite_sample_quantile
from torchregress.conformal._thresholds import Calibration, rank, rows_needed

F64 = torch.float64


def _scores(n: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(n, generator=torch.Generator().manual_seed(seed), dtype=F64)


@pytest.mark.parametrize("alpha", ["0.1", "0.05", "0.2", "0.3", "1/3", "0.01"])
def test_the_rank_is_exact(alpha: str) -> None:
    """``(n + 1)(1 - alpha)`` in floating point can end just above an integer."""
    exact = Fraction(alpha)
    for n in range(1, 1000):
        assert rank(n, float(exact)) == math.ceil((n + 1) * (1 - exact)), n
    need = rows_needed(float(exact))
    assert rank(need, float(exact)) <= need
    assert need == 1 or rank(need - 1, float(exact)) > need - 1


@pytest.mark.parametrize(("n", "alpha"), [(19, 0.1), (100, 0.1), (57, 0.32), (9, 0.1)])
def test_threshold_is_an_order_statistic(n: int, alpha: float) -> None:
    s = _scores(n)
    k = math.ceil((n + 1) * (1 - Fraction(str(alpha))))
    assert float(finite_sample_quantile(s, alpha)) == np.sort(s.numpy())[k - 1]
    columns = torch.stack([s, -s], -1)
    want = [np.sort(c.numpy())[k - 1] for c in columns.unbind(-1)]
    assert finite_sample_quantile(columns, alpha).tolist() == want
    assert finite_sample_quantile(torch.arange(n), alpha) == k - 1  # whole numbers


def test_too_few_rows_give_an_infinite_threshold() -> None:
    assert finite_sample_quantile(_scores(8), 0.1) == math.inf
    assert torch.isfinite(finite_sample_quantile(_scores(9), 0.1))


@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.2])
def test_constant_weights_change_nothing(alpha: float) -> None:
    for n in range(1, 200):
        s, w = _scores(n), torch.full((n,), 0.3)
        got = finite_sample_quantile(s, alpha, weights=w, test_weights=w[:1])
        assert got == finite_sample_quantile(s, alpha)


def test_weighted_threshold_matches_its_definition() -> None:
    """The smallest score that leaves at least ``1 - alpha`` of all the weight, with the weight
    of the new row at infinity, at or below it."""
    n, alpha = 60, 0.2
    s, w = _scores(n), torch.rand(n, generator=torch.Generator().manual_seed(1), dtype=F64)
    new = torch.tensor([0.0, 0.3, 2.0, 8.0], dtype=F64)
    got = finite_sample_quantile(s, alpha, weights=w, test_weights=new)
    for q, own in zip(got.tolist(), new.tolist(), strict=True):
        need = (1 - alpha) * (float(w.sum()) + own)
        reached = [v for v in s.sort().values.tolist() if float(w[s <= v].sum()) >= need]
        assert q == (reached[0] if reached else math.inf)
    assert got[-1] == math.inf  # too much weight on the new row
    assert finite_sample_quantile(s, alpha, weights=w, test_weights=0.3) == got[1]


def test_ties_keep_coverage_at_least_nominal() -> None:
    s = torch.tensor([0.0, 1.0, 1.0, 1.0, 2.0] * 8, dtype=F64)
    q = finite_sample_quantile(s, 0.3)
    assert float((s <= q).double().mean()) >= 0.7


def test_one_threshold_per_group() -> None:
    s, groups = _scores(200)[:, None], torch.arange(200) % 3 * 5  # labels 0, 5, 10
    cal = Calibration(s, (0.1,), "test", groups=groups)
    want = [finite_sample_quantile(s[groups == g, 0], 0.1).item() for g in (0, 5, 10)]
    assert cal.table[:, 0, 0].tolist() == want
    assert cal.at(3, groups=torch.tensor([10, 0, 10]))[:, 0, 0].tolist() == [
        want[2],
        want[0],
        want[2],
    ]
    with pytest.raises(ValueError, match=r"group\(s\) \[7\] had no calibration rows"):
        cal.at(2, groups=torch.tensor([5, 7]))


def test_local_thresholds_follow_the_scores_nearby() -> None:
    """Far from the other rows, the local threshold is that of the rows nearby."""
    torch.manual_seed(0)
    x = torch.cat([torch.randn(500) - 50, torch.randn(500) + 50])
    s = torch.where(x < 0, 1.0, 10.0) * torch.rand(1000, dtype=F64)
    cal = Calibration(s[:, None], (0.1,), "test", x=x, bandwidth=0.1)
    q = cal.at(2, x=torch.tensor([-50.0, 50.0]))[:, 0, 0]
    assert q.tolist() == pytest.approx([0.9, 9.0], rel=0.1)
    wide = Calibration(s[:, None], (0.1,), "test", x=x, bandwidth=1e6)  # every row counts
    assert wide.at(1, x=torch.zeros(1)).item() == finite_sample_quantile(s, 0.1).item()


@pytest.mark.parametrize(("n", "p"), [(150, 8), (900, 4), (900, 40)])
def test_the_default_bandwidth_leaves_enough_rows(n: int, p: int) -> None:
    torch.manual_seed(0)
    x = torch.randn(n, p, dtype=F64)
    cal = Calibration(_scores(n)[:, None], (0.1,), "test", x=x)
    assert cal.local is not None
    near, own = cal.local.near(torch.randn(400, p, dtype=F64))
    rows = near.sum(-1).square() / near.square().sum(-1)
    assert 80 < rows.median() < 150  # 10 / alpha = 100
    assert (own < 0.1 * (near.sum(-1) + own)).double().mean() > 0.93  # finite thresholds


def test_a_constant_feature_says_nothing() -> None:
    s = _scores(100)[:, None]
    cal = Calibration(s, (0.1,), "test", x=torch.ones(100, 2))
    assert cal.at(1, x=torch.ones(1, 2)).item() == finite_sample_quantile(s[:, 0], 0.1).item()


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda s: finite_sample_quantile(s, 1.0), r"alpha must lie in \(0, 1\)"),
        (lambda s: finite_sample_quantile(s[:0], 0.1), "no calibration rows"),
        (lambda s: finite_sample_quantile(s[0], 0.1), "got a scalar"),
        (lambda s: finite_sample_quantile(s, 0.1, weights=-s.abs()), "non-negative"),
        (lambda s: finite_sample_quantile(s, 0.1, weights=1 / (s - s[0]).abs()), "finite, non-"),
        (lambda s: finite_sample_quantile(s, 0.1, weights=0 * s), "sum to zero"),
        (lambda s: finite_sample_quantile(s, 0.1, weights=s[:3].abs()), r"must be \[50\]"),
        (lambda s: finite_sample_quantile(s, 0.1, weights=s.abs()), "needs test_weights="),
        (lambda s: Calibration(s[:, None], (0.1,), "it", groups=s), "integers"),
        (lambda s: Calibration(s[:, None], (0.1,), "it", bandwidth=1.0), "pass x= too"),
        (lambda s: Calibration(s[:, None], (0.1,), "it", x=s, bandwidth=0.0), "positive"),
    ],
)
def test_errors(call, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        call(_scores(50))
