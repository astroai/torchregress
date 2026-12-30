"""``cp.update(pred, y)``: thresholds that follow a stream.

The threshold is checked against the recursion of its documentation, written out for each row, and
the share of rows outside against the bound that holds for every sequence.
"""

from __future__ import annotations

import math
import pickle
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.distributions import Independent, Normal

from torchregress import ConformalRegressor
from torchregress.calibration import VarianceTemperatureScaler
from torchregress.conformal import CQR, CTI, DistributionalConformal, SplitConformal
from torchregress.distributions import contains, interval, tree_map

ALPHA, RATE = 0.1, 0.1
F64 = torch.float64
PREDICTORS = {
    "split": SplitConformal,
    "cqr": CQR,
    "cqr_normalized": lambda alpha, **kw: CQR(alpha, normalize=True, **kw),
    "distributional": DistributionalConformal,
    "cti": CTI,
}


def _normal(shape: tuple[int, ...], seed: int, scale: Any = 1.0) -> tuple[Normal, Tensor]:
    """Predictions with a standard deviation of 1, and targets with one of ``scale``."""
    g = torch.Generator().manual_seed(seed)
    mean = torch.randn(shape, generator=g, dtype=F64)
    return Normal(mean, 1.0), mean + scale * torch.randn(shape, generator=g, dtype=F64)


def _rows(pred: Any, idx: Any) -> Any:
    return tree_map(lambda t: t[idx] if t.dim() else t, pred)


def _spread(scores: Tensor) -> Tensor:
    """Distance between the quantiles of the scores at (1 - alpha) / 2 and 1 - alpha / 2."""
    ordered = scores.sort(0).values
    return ordered[int((1 - ALPHA / 2) * len(scores))] - ordered[int((1 - ALPHA) / 2 * len(scores))]


def _stream(cp: Any, pred: Any, y: Tensor, **options: Any) -> Tensor:
    """Which rows ``[T]`` lie in their sets, when each is predicted before it is learned from."""
    inside = []
    for i in range(len(y)):
        row = _rows(pred, slice(i, i + 1))
        inside.append(contains(cp(row), y[i : i + 1]).reshape(1, -1).all(-1))
        cp.update(row, y[i : i + 1], **options)
    return torch.cat(inside)


@pytest.mark.parametrize("name", PREDICTORS)
def test_the_share_outside_returns_to_alpha_after_a_change(name: str) -> None:
    """The noise doubles: without ``update`` 41% of the rows are outside their sets."""
    cp = PREDICTORS[name](ALPHA).fit(*_normal((400,), 0))
    pred, y = _normal((1500,), 1, scale=2.0)
    assert contains(cp(pred), y).double().mean() < 0.65
    inside = _stream(cp, pred, y).double()
    assert 0.87 < inside.mean() < 0.9 + 1e-3
    assert abs(inside[200:].mean() - 0.9) < 0.02


@pytest.mark.parametrize("name", PREDICTORS)
def test_the_threshold_follows_its_recursion(name: str) -> None:
    cal, new = _normal((300,), 2), _normal((200,), 3, scale=1.5)
    cp = PREDICTORS[name](ALPHA).fit(*cal)
    step, q = _spread(cp._scores(*cal)), cp.threshold_.clone()
    for score in cp._scores(*new)[:, 0]:
        q = q + RATE * step[0] * ((score > q).double() - ALPHA)
    assert torch.allclose(cp.update(*new, rate=RATE).threshold_, q, rtol=0, atol=1e-10)


@pytest.mark.parametrize("sequence", ["worst", "far", "drift"])
@pytest.mark.parametrize("rate", [0.02, 0.1, 0.5])
def test_the_bound_holds_for_every_sequence(sequence: str, rate: float) -> None:
    """The share outside is within ``(1 + B / rate) / T`` of alpha, also when the targets are
    chosen against the threshold."""
    cal = _normal((400,), 4)
    cp = SplitConformal(ALPHA).fit(*cal)
    q, step, big_t = float(cp.threshold_), float(_spread(cp._scores(*cal))), 600
    outside, largest, pred = 0, 0.0, Normal(torch.zeros(1, dtype=F64), 1.0)
    for t in range(big_t):
        now = float(cp.threshold_)
        score = {
            "worst": now + 1e-3 if t % 2 else max(now - 1e-3, 0.0),  # just outside, just inside
            "far": 30.0 if (t // 100) % 2 else 0.0,
            "drift": 0.02 * t,
        }[sequence]
        outside += score > now
        largest = max(largest, abs(score - q) / step)
        cp.update(pred, torch.tensor([score], dtype=F64), rate=rate)
    assert abs(outside / big_t - ALPHA) <= (1 + largest / rate) / big_t


def test_one_call_is_one_row_after_the_other() -> None:
    cal, (pred, y) = _normal((200,), 5), _normal((90,), 6, scale=3.0)
    whole = SplitConformal(ALPHA).fit(*cal).update(pred, y)
    parts = SplitConformal(ALPHA).fit(*cal)
    for i in range(0, 90, 7):
        parts.update(_rows(pred, slice(i, i + 7)), y[i : i + 7])
    assert torch.allclose(whole.threshold_, parts.threshold_, rtol=1e-12)


@pytest.mark.parametrize("per_target", [False, True])
@pytest.mark.parametrize("name", ["split", "cqr", "distributional"])
def test_targets_move_together_or_one_by_one(name: str, per_target: bool) -> None:
    """One target gets four times the noise. Alone it widens its own interval; for whole vectors
    all intervals widen by the same factor."""
    cal = _normal((400, 2), 7)
    pred, y = _normal((1500, 2), 8, scale=torch.tensor([1.0, 4.0], dtype=F64))
    cp = PREDICTORS[name](ALPHA, per_target=per_target).fit(*cal)
    before = interval(cp(pred))[1] - interval(cp(pred))[0]
    inside = []
    for i in range(len(y)):
        row = _rows(pred, slice(i, i + 1))
        inside.append(contains(cp(row), y[i : i + 1]))
        cp.update(row, y[i : i + 1])
    covered = torch.cat(inside)[300:].double()  # per target, or of whole vectors
    factor = ((interval(cp(pred))[1] - interval(cp(pred))[0]) / before).mean(0)
    if per_target:
        assert ((covered.mean(0) - 0.9).abs() < 0.02).all()
        assert abs(factor[0] - 1) < 0.25 and factor[1] > 3
    else:
        assert abs(covered.mean() - 0.9) < 0.02
        assert factor.min() > 2 and factor[0] / factor[1] == pytest.approx(1, abs=0.15)


def test_each_group_follows_its_own_rows() -> None:
    pred, y = _normal((600,), 9)
    cp = SplitConformal(ALPHA).fit(pred, y, groups=torch.arange(600) % 2)
    q = cp.threshold_.clone()
    new, y_new = _normal((400,), 10, scale=3.0)
    cp.update(new, y_new, groups=torch.ones(400, dtype=torch.long))
    assert cp.threshold_[0] == q[0] and cp.threshold_[1] > 2 * q[1]
    lower, upper = interval(cp(new, groups=torch.arange(400) % 2))
    assert torch.allclose((upper - lower)[:2] / 2, cp.threshold_)


def test_weights_and_neighbourhoods_keep_their_own_thresholds() -> None:
    """``update`` moves the threshold of each new row by the same amount."""
    torch.manual_seed(0)
    (pred, y), (new, y_new) = _normal((400,), 11), _normal((200,), 12, scale=2.0)
    weights, own = torch.rand(400, dtype=F64), torch.linspace(0.1, 10, 200, dtype=F64)
    cp = SplitConformal(ALPHA).fit(pred, y, weights=weights)
    before = interval(cp(new, test_weights=own))[1]
    cp.update(new, y_new, test_weights=own)
    moved = interval(cp(new, test_weights=own))[1] - before
    assert moved[0] > 0.1 and torch.allclose(moved, moved[0].expand(200))
    q = cp.threshold_.clone()
    cp.update(new, 100 * y_new, test_weights=own + 1000)  # unbounded sets hold every target
    assert cp.threshold_ < q
    x = torch.linspace(-1, 1, 400, dtype=F64)[torch.randperm(400)]
    local = SplitConformal(ALPHA).fit(pred, y, x=x, bandwidth=1.0).update(new, y_new, x=x[:200])
    assert (interval(local(new, x=x[:200]))[1] - new.mean).mean() > 2.0


@pytest.mark.parametrize("unit", [1e-17, 1e12])
def test_units_do_not_matter(unit: float) -> None:
    cal, (pred, y) = _normal((200,), 13), _normal((100,), 14, scale=2.0)
    points = SplitConformal(ALPHA).fit(cal[0].mean, cal[1]).update(pred.mean, y)
    scaled = SplitConformal(ALPHA).fit(unit * cal[0].mean, unit * cal[1])
    scaled.update(unit * pred.mean, unit * y)
    assert float(scaled.threshold_) == pytest.approx(unit * float(points.threshold_), rel=1e-9)


def test_the_precision_and_the_guarantee_of_split_conformal_stay() -> None:
    (pred, y), (new, y_new) = _normal((200,), 15), _normal((50,), 16)
    single = Normal(pred.mean.float(), 1.0), y.float()
    cp = SplitConformal(ALPHA).fit(*single)
    assert cp.threshold_ == torch.sort((single[0].mean - single[1]).abs()).values[180]  # rank 181
    cp.update(Normal(new.mean.float(), 1.0), y_new.float())
    assert cp.threshold_.dtype == torch.float32
    assert interval(cp(Normal(new.mean.float(), 1.0)))[0].dtype == torch.float32
    assert cp.fit(*single)._moved is None  # a new fit starts again


def test_the_state_is_saved() -> None:
    cal, (pred, y) = _normal((200,), 17), _normal((100,), 18, scale=2.0)
    cp = CQR(ALPHA).fit(*cal).update(pred, y)
    copy = pickle.loads(pickle.dumps(cp))
    for a, b in zip(interval(cp(pred)), interval(copy(pred))):
        assert torch.equal(a, b)
    assert torch.equal(cp.update(pred, y).threshold_, copy.update(pred, y).threshold_)


def test_the_rows_of_an_update_are_remembered() -> None:
    """They shaped the sets, so a later step cannot be calibrated on them."""
    cal, (pred, y) = _normal((200,), 19), _normal((100,), 20)
    cp = SplitConformal(ALPHA).fit(*cal).update(pred, y)
    with pytest.raises(ValueError, match="already used"):
        SplitConformal(ALPHA).fit(cp(pred), y)
    with pytest.raises(ValueError, match="no record of its fit"):
        SplitConformal(ALPHA).fit(cp(pred), y, folds=5)


def test_errors_say_what_to_do() -> None:
    (pred, y), (new, y_new) = _normal((200,), 21), _normal((20,), 22)
    with pytest.raises(RuntimeError, match="must be fitted"):
        SplitConformal(ALPHA).update(new, y_new)
    cp = SplitConformal(ALPHA).fit(pred, y)
    for rate in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="rate must be positive"):
            cp.update(new, y_new, rate=rate)
    with pytest.raises(ValueError, match="groups="):
        cp.update(new, y_new, groups=torch.zeros(20, dtype=torch.long))
    with pytest.raises(ValueError, match="NaN"):
        cp.update(new, y_new * math.nan)
    scaled = VarianceTemperatureScaler().fit(pred, y)
    with pytest.raises(ValueError, match="no threshold to move"):
        SplitConformal(ALPHA).fit(scaled(pred), y, folds=5).update(new, y_new)
    with pytest.raises(ValueError, match="same score"):
        SplitConformal(ALPHA).fit(y, y).update(new.mean, y_new)


def test_joint_level_sets_follow_too() -> None:
    cal = _normal((400, 3), 23)
    pred, y = _normal((800, 3), 24, scale=1.5)
    cp = CTI(ALPHA).fit(Independent(cal[0], 1), cal[1])
    assert contains(cp(Independent(pred, 1)), y).double().mean() < 0.7
    cp.update(Independent(pred, 1), y)
    fresh = _normal((2000, 3), 25, scale=1.5)
    assert abs(contains(cp(Independent(fresh[0], 1)), fresh[1]).double().mean() - 0.9) < 0.06


def test_a_model_of_scikit_learn_follows_a_stream() -> None:
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 2))
    noise = np.where(np.arange(1500) < 500, 1.0, 3.0) * rng.normal(size=1500)
    y = X[:, 0] + noise
    model = ConformalRegressor(Ridge()).fit(X[:500], y[:500])
    before = np.subtract(*model.predict_interval(X[500:])[::-1])
    model.update(X[500:1000], y[500:1000])
    lower, upper = model.predict_interval(X[1000:])
    assert ((lower <= y[1000:]) & (y[1000:] <= upper)).mean() > 0.85
    assert ((upper - lower) > 2 * before[500:]).all()
    with pytest.raises(ValueError, match="cv= has no threshold"):
        ConformalRegressor(Ridge(), cv=5).fit(X, y).update(X, y)
    with pytest.raises(RuntimeError, match="must be fitted"):
        ConformalRegressor(Ridge()).update(X, y)
