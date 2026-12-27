"""The conformal predictors: ``cp.fit(pred, y)``, then ``cp(pred)``.

The interval of the output is checked against the formula of each predictor, with a sorted list
for the threshold, and its coverage on new rows by simulation.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.distributions import Bernoulli, Independent, LogNormal, Normal, StudentT

import torchregress.metrics as M
from torchregress.calibration import VarianceTemperatureScaler
from torchregress.conformal import (
    CQR,
    CTI,
    CVPlus,
    DistributionalConformal,
    SplitConformal,
    finite_sample_quantile,
)
from torchregress.conformal._thresholds import rank
from torchregress.conformal.predictors import _box_scores
from torchregress.distributions import (
    Empirical,
    QuantileDistribution,
    SkewNormal,
    contains,
    interval,
    mixture,
    quantile,
    tree_map,
)

ALPHA = 0.1
F64 = torch.float64


def _problem(n: int, seed: int) -> tuple[Tensor, Tensor, Normal]:
    """Noise that grows with ``x``, and predictions that are too narrow."""
    g = torch.Generator().manual_seed(seed)
    x = 3 * torch.rand(n, generator=g, dtype=F64)
    sigma = 0.2 + 0.5 * x
    y = x + sigma * torch.randn(n, generator=g, dtype=F64)
    return x, y, Normal(x, 0.8 * sigma)


def _rows(pred: Any, idx: Any) -> Any:
    return tree_map(lambda t: t[idx], pred)


def _covered(out: Any, y: Tensor) -> float:
    lower, upper = interval(out)
    return float(((lower <= y) & (y <= upper)).double().mean())


Z = Normal(torch.zeros((), dtype=F64), 1.0)
# predictor -> its score of ``y`` under ``Normal(m, s)`` and its bounds at threshold ``q``
PREDICTORS: dict[str, tuple[Callable[..., Any], Callable, Callable]] = {
    "split": (
        SplitConformal,
        lambda y, m, s, z: (y - m).abs() / s,
        lambda q, m, s, z: (m - q * s, m + q * s),
    ),
    "cqr": (
        CQR,
        lambda y, m, s, z: (y - m).abs() - z * s,
        lambda q, m, s, z: (m - z * s - q, m + z * s + q),
    ),
    "cqr_normalized": (
        lambda **kw: CQR(normalize=True, **kw),
        lambda y, m, s, z: ((y - m).abs() - z * s) / (2 * z * s),
        lambda q, m, s, z: (m - z * s * (1 + 2 * q), m + z * s * (1 + 2 * q)),
    ),
    "distributional": (
        DistributionalConformal,
        lambda y, m, s, z: (y - m).abs() / s,
        lambda q, m, s, z: (m - q * s, m + q * s),
    ),
}


@pytest.mark.parametrize("name", list(PREDICTORS))
def test_the_interval_of_the_output_is_the_conformal_set(name: str) -> None:
    make, score, bounds = PREDICTORS[name]
    _, y, pred = _problem(600, 0)
    cal, new = slice(0, 400), slice(400, None)
    cp = make(alpha=ALPHA).fit(_rows(pred, cal), y[cal])
    out = cp(_rows(pred, new))
    z = float(Z.icdf(torch.tensor(1 - ALPHA / 2, dtype=F64)))
    scores = score(y[cal], pred.loc[cal], pred.scale[cal], z)
    q = scores.sort().values[math.ceil(401 * (1 - ALPHA)) - 1]
    torch.testing.assert_close(cp.threshold_, q)
    want = bounds(q, pred.loc[new], pred.scale[new], z)
    for got, ref in zip(interval(out), want, strict=True):  # the calibrated level by default
        torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-9)
    assert type(out) is Normal  # a Normal stays one, so that every score applies to it
    torch.testing.assert_close(out.mean, pred.loc[new], atol=1e-9, rtol=0)


# 60 splits of 200 calibration and 2,000 new rows: a standard error of 0.003 on the mean
@pytest.mark.filterwarnings("ignore:.*unbounded")
@pytest.mark.parametrize("option", ["plain", "groups", "weights", "x"])
@pytest.mark.parametrize("name", [*PREDICTORS, "cti"])
def test_coverage_of_new_rows(name: str, option: str) -> None:
    make = CTI if name == "cti" else PREDICTORS[name][0]
    torch.manual_seed(0)
    hits = []
    for seed in range(60):
        x, y, pred = _problem(2200, 100 + seed)
        fit: dict[str, Tensor] = {}
        call: dict[str, Tensor] = {}
        cal, new = slice(0, 200), slice(200, None)
        if option == "groups":
            g = (x > 1.0).long()
            fit, call = {"groups": g[cal]}, {"groups": g[new]}
        if option == "x":
            fit, call = {"x": x[cal]}, {"x": x[new]}
        if option == "weights":  # the new rows have more noise: density ratio x / mean(x)
            keep = torch.rand(2200, dtype=F64) < x / 3
            keep[cal] = True
            w = x / 1.5
            fit, call = {"weights": w[cal]}, {"test_weights": w[new][keep[new]]}
            new = keep.nonzero()[200:, 0]
        cp = make(alpha=ALPHA).fit(_rows(pred, cal), y[cal], **fit)
        out = cp(_rows(pred, new), **call)
        hits.append(contains(out, y[new]).double().mean())
    # exact methods sit within 1 / (n + 1) above 1 - alpha, per group and per weight more
    assert 1 - ALPHA - 0.01 < float(torch.stack(hits).mean()) < 1 - ALPHA + 0.025


def test_groups_cover_each_group() -> None:
    x, y, pred = _problem(12_000, 6)
    g, pred = (x > 1.5).long(), pred.mean  # points, so one width for all rows of a group
    cal, new = slice(0, 6000), slice(6000, None)
    grouped = SplitConformal(alpha=ALPHA).fit(_rows(pred, cal), y[cal], groups=g[cal])
    assert grouped.threshold_.shape == (2,) and grouped.groups_.tolist() == [0, 1]
    out = grouped(_rows(pred, new), groups=g[new])
    plain = SplitConformal(alpha=ALPHA).fit(_rows(pred, cal), y[cal])(_rows(pred, new))
    per_group = [_covered(_rows(out, g[new] == k), y[new][g[new] == k]) for k in (0, 1)]
    assert per_group == pytest.approx([0.9, 0.9], abs=0.02)
    assert _covered(_rows(plain, g[new] == 1), y[new][g[new] == 1]) < 0.86  # the noisy half


def test_local_weights_widen_where_the_errors_are_large() -> None:
    x, y, _ = _problem(4000, 6)
    cal, new = slice(0, 2000), slice(2000, None)
    torch.manual_seed(0)
    out = SplitConformal(alpha=ALPHA).fit(x[cal], y[cal], x=x[cal])(x[new], x=x[new])
    lower, upper = interval(out)
    noisy = x[new] > 1.5
    assert float((upper - lower)[noisy].mean()) > 1.7 * float((upper - lower)[~noisy].mean())
    for rows in (noisy, ~noisy):
        assert _covered(_rows(out, rows), y[new][rows]) == pytest.approx(0.9, abs=0.04)


@pytest.mark.parametrize("name", [*PREDICTORS, "CTI"])
def test_one_target_keeps_its_layout(name: str) -> None:
    """``[n]`` or ``[n, 1]``, as for a prediction that is not calibrated."""
    make = CTI if name == "CTI" else PREDICTORS[name][0]
    x, y, _ = _problem(400, 9)
    inside = {}
    for shape in ((-1,), (-1, 1)):
        pred, target = Normal(x.reshape(shape), 0.5), y.reshape(shape)
        out = make(alpha=ALPHA).fit(_rows(pred, slice(0, 200)), target[:200])
        inside[shape] = contains(out(_rows(pred, slice(200, None))), target[200:])
        assert inside[shape].shape == target[200:].shape
        groups = M.coverage_by_group(inside[shape], torch.arange(200) % 2)
        assert groups["count"].tolist() == [100, 100]
    assert inside[-1, 1].squeeze(1).equal(inside[-1,])


def _vectors(n: int) -> tuple[Tensor, Independent]:
    g = torch.Generator().manual_seed(5)
    mean = torch.randn(n, 2, generator=g, dtype=F64)
    y = mean + torch.randn(n, 2, generator=g, dtype=F64) * torch.tensor([1.0, 3.0])
    return y, Independent(Normal(mean, torch.tensor([1.0, 2.0], dtype=F64).expand(n, 2)), 1)


@pytest.mark.parametrize("name", list(PREDICTORS))
def test_vector_targets_are_covered_together_or_one_by_one(name: str) -> None:
    make = PREDICTORS[name][0]
    y, pred = _vectors(6000)
    cal, new = slice(0, 2000), slice(2000, None)
    together = make(alpha=ALPHA).fit(_rows(pred, cal), y[cal])
    assert together.threshold_.shape == (2,)
    lower, upper = interval(together(_rows(pred, new)))
    inside = (lower <= y[new]) & (y[new] <= upper)
    assert lower.shape == (4000, 2)
    assert float(inside.all(-1).double().mean()) == pytest.approx(0.9, abs=0.02)
    out = together(_rows(pred, new))  # one answer per row: the guarantee is for the whole vector
    assert contains(out, y[new]).equal(inside.all(-1))
    assert float(M.coverage(out, y[new])) == float(inside.all(-1).double().mean())
    # each target as often as the other, though the model is right for the first one only
    assert inside.double().mean(0).tolist() == pytest.approx([0.95, 0.95], abs=0.015)

    each = make(alpha=ALPHA, per_target=True).fit(_rows(pred, cal), y[cal])
    assert each.threshold_.shape == (2,)
    out = each(_rows(pred, new))
    assert isinstance(out, Independent) and out.event_shape == (2,)
    share = contains(out, y[new]).double().mean(0)
    assert share.tolist() == pytest.approx([0.9, 0.9], abs=0.02)
    single = make(alpha=ALPHA).fit(_rows(pred.base_dist, cal), y[cal])  # batch [n, 2]: the same
    torch.testing.assert_close(single.threshold_, together.threshold_)


@pytest.mark.parametrize("name", [*PREDICTORS, "points", "cv+", "folds="])
def test_each_target_keeps_its_units(name: str) -> None:
    """A length in metres and a mass in kilograms: neither sets the width of the other."""
    y, pred = _vectors(600)
    units = torch.tensor([1.0, 1e6], dtype=F64)
    cal, new = slice(0, 400), slice(400, None)

    def limits(c: Tensor) -> Tensor:
        law = Independent(Normal(pred.mean * c, pred.stddev * c), 1)
        now, then, target = _rows(law, cal), _rows(law, new), y[cal] * c
        if name == "cv+":
            cv = CVPlus(CQR(ALPHA)).fit(now, target, folds=torch.arange(400) % 4)
            return torch.stack(interval(cv([then] * 4)))
        if name == "folds=":
            scaler = VarianceTemperatureScaler().fit(now, target)
            step = CQR(ALPHA).fit(scaler(now), target, folds=4)
            return torch.stack(interval(step(scaler(then))))
        if name == "points":
            return torch.stack(interval(SplitConformal(ALPHA).fit(now.mean, target)(then.mean)))
        return torch.stack(interval(PREDICTORS[name][0](alpha=ALPHA).fit(now, target)(then)))

    torch.testing.assert_close(limits(units) / units, limits(torch.ones_like(units)))


def _tables(kind: str, n: int, d: int, g: torch.Generator) -> tuple[Tensor, Tensor]:
    """Scores and distances to the centre of ``n`` rows, in units of a different size each."""
    away = torch.randn(n, d, generator=g, dtype=F64).abs() * 10.0 ** torch.arange(d)
    if kind == "often zero":
        away = away * (torch.rand(n, d, generator=g) < 0.15)
    if kind == "heavy tails":
        away = away / torch.rand(n, d, generator=g, dtype=F64)
    if kind == "outside of a support":
        away = torch.where(torch.rand(n, d, generator=g) < 0.02, math.inf, away)
    if kind == "inside of an interval":  # as in CQR, negative there
        half = torch.rand(n, d, generator=g, dtype=F64) * 3 * 10.0 ** torch.arange(d)
        return away - half, away
    return away, away


def _quantile(values: Tensor) -> Tensor:
    """Conformal quantile of rows that include the new one."""
    place = min(max(rank(len(values) - 1, ALPHA), 2), len(values) - 1)
    return values.sort().values[place - 1] if place > 0 else torch.zeros((), dtype=F64)


KINDS = ["plain", "often zero", "heavy tails", "outside of a support", "inside of an interval"]


@pytest.mark.parametrize("kind", KINDS)
def test_boxes_hold_the_exact_conformal_set(kind: str) -> None:
    """With the new row among the others in the unit of each target, coverage is exact: a row in
    that set must be in the box, which does not know the new row."""
    g = torch.Generator().manual_seed(KINDS.index(kind))
    members = inside = 0
    for _ in range(400):
        n, d = int(torch.randint(9, 60, (), generator=g)), int(torch.randint(2, 5, (), generator=g))
        scores, away = _tables(kind, n + 1, d, g)
        box = finite_sample_quantile(_box_scores(scores[:n], away[:n], ALPHA), ALPHA)
        out = torch.empty_like(scores)
        for j in range(d):
            base, unit = _quantile(scores[:, j]), _quantile(away[away[:, j] > 0, j])
            gap = scores[:, j] - base
            out[:, j] = torch.where(gap == 0, 0.0, gap / unit)
        out = torch.where(scores.isinf(), scores, out).amax(-1)
        member = bool(out[n] <= finite_sample_quantile(out[:n], ALPHA))
        within = bool((scores[n] <= box).all())
        assert within or not member
        members, inside = members + member, inside + within
    assert 0.85 < members / 400 <= inside / 400 < members / 400 + 0.08


# ── unbounded sets ────────────────────────────────────────────────────────────


def test_a_new_row_with_most_of_the_weight_has_an_unbounded_set() -> None:
    _, y, pred = _problem(2000, 6)
    cal, new = slice(0, 1200), slice(1200, None)
    w = torch.ones(1200, dtype=F64)
    cp = SplitConformal(alpha=ALPHA).fit(_rows(pred, cal), y[cal], weights=w)
    with pytest.raises(ValueError, match="needs test_weights=, the weights of the new rows"):
        cp(_rows(pred, new))
    same = cp(_rows(pred, new), test_weights=1.0)  # one number for all rows
    plain = SplitConformal(alpha=ALPHA).fit(_rows(pred, cal), y[cal])(_rows(pred, new))
    torch.testing.assert_close(interval(same), interval(plain))
    heavy = torch.ones(800, dtype=F64)
    heavy[0] = 1e6
    with pytest.warns(UserWarning, match="1 of 800 prediction sets are unbounded") as caught:
        out = cp(_rows(pred, new), test_weights=heavy)
    assert caught[0].filename == __file__  # the warning points at the call
    lower, upper = interval(out)
    assert lower[0] == -math.inf and upper[0] == math.inf
    torch.testing.assert_close((lower[1:], upper[1:]), interval(_rows(same, slice(1, None))))
    assert bool(contains(out, torch.full((800,), 1e300, dtype=F64))[0])
    # that row keeps its distribution, and the bounds follow a selection of rows
    torch.testing.assert_close(out.mean[0], pred.mean[1200])
    assert interval(_rows(out, slice(0, 3)))[1][0] == math.inf


def test_a_spread_that_is_not_finite_is_no_scale() -> None:
    """A Student-t with two degrees of freedom has no variance, and with one no mean."""
    x, y, _ = _problem(1000, 9)

    def law(df: float, rows: slice) -> StudentT:
        return StudentT(torch.full_like(x[rows], df), x[rows], 0.2 + 0.5 * x[rows])

    cal, new = slice(0, 500), slice(500, None)
    for df in (1.0, 2.0):
        with pytest.raises(ValueError, match="500 of 500 predictions have no finite.*use CQR"):
            SplitConformal(alpha=ALPHA).fit(law(df, cal), y[cal])
        for cls in (CQR, DistributionalConformal):
            covered = contains(cls(alpha=ALPHA).fit(law(df, cal), y[cal])(law(df, new)), y[new])
            assert covered.double().mean() == pytest.approx(0.9, abs=0.04)
    # among new rows, only those without a scale get the whole line
    cp = SplitConformal(alpha=ALPHA).fit(law(5.0, cal), y[cal])
    q = cp.threshold_.clone()
    some = tree_map(lambda a, b, c: torch.cat([a, b[:1], c[:1]]), *(law(d, new) for d in (5, 1, 2)))
    with pytest.warns(UserWarning, match="2 of 502 prediction sets.*no finite mean or standard"):
        lower, upper = interval(cp(some))
    want = interval(cp(law(5.0, new)))
    torch.testing.assert_close((lower[:500], upper[:500]), want)
    assert lower[500:].tolist() == [-math.inf] * 2 and upper[500:].tolist() == [math.inf] * 2
    cp.update(law(1.0, new), y[new])  # each of them holds its target
    assert cp.threshold_ < q


def test_intervals_that_are_points_are_calibrated_like_the_others() -> None:
    """Claims that are mostly zero: on many rows every tree predicts 0."""
    _, y, pred = _problem(2000, 8)
    zero = torch.rand(2000, generator=torch.Generator().manual_seed(8)) < 0.4
    y = torch.where(zero & (y < 2.0), 0.0, y)
    low, high = (torch.where(zero, 0.0, q) for q in interval(pred, alpha=ALPHA))
    law = Empirical(torch.stack([low] * 10 + [high] * 10))
    cal, new = slice(0, 1000), slice(1000, None)
    cp = CQR(alpha=ALPHA).fit(_rows(law, cal), y[cal])
    score = torch.maximum(low - y, y - high)[cal].sort().values
    q = score[math.ceil(1001 * (1 - ALPHA)) - 1]
    assert q > 0
    out = cp(_rows(law, new))
    torch.testing.assert_close(interval(out), (low[new] - q, high[new] + q))
    assert M.coverage(out, y[new]) == contains(out, y[new]).double().mean()
    torch.testing.assert_close(out.mean[zero[new]], torch.zeros(int(zero[new].sum()), dtype=F64))
    # scaled by its width, such an interval stays a point, and the others are those of the formula
    scaled = CQR(alpha=ALPHA, normalize=True).fit(_rows(law, cal), torch.where(zero, 0.0, y)[cal])
    width = high - low
    lower, upper = interval(scaled(_rows(law, new)))
    torch.testing.assert_close(lower, (low - scaled.threshold_ * width)[new])
    torch.testing.assert_close(upper, (high + scaled.threshold_ * width)[new])
    # members that agree on some rows, pooled by CV+
    folds = torch.arange(1000) % 5
    cv = CVPlus(CQR(alpha=ALPHA)).fit(_rows(law, cal), y[cal], folds=folds)
    lower, upper = interval(cv([_rows(law, new)] * 5))
    assert bool((upper > lower).all())
    assert ((lower <= y[new]) & (y[new] <= upper)).double().mean() > 0.87
    with pytest.raises(ValueError, match="NaN"):
        cp(Empirical(torch.full((20, 3), math.nan, dtype=F64)))


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("name", [*PREDICTORS, "cv+", "cv+cqr"])
def test_targets_that_tie_with_the_threshold_are_inside(name: str, dtype: torch.dtype) -> None:
    """Most claims are zero, and a tree has few leaves: the threshold is the score of all the
    zeros of a leaf, and rounding must not put them outside."""
    g = torch.Generator().manual_seed(9)
    leaf = torch.randint(2, (600,), generator=g)
    rare = torch.rand(600, generator=g) < 0.05
    folds, cal, new = torch.arange(400) % 4, slice(0, 400), slice(400, None)
    for origin in (-0.21, 0.0, 1.7, -31.8):  # what the claims are standardized to
        y = torch.where(rare, origin + 9.0, torch.tensor(origin, dtype=dtype))
        loc = (origin + torch.tensor([0.7, 1.1], dtype=dtype))[leaf]
        scale = torch.tensor([0.4, 0.31], dtype=dtype)[leaf]
        for law in (
            Normal(loc, scale),
            SkewNormal(loc, scale, torch.full_like(loc, 2.0)),
            mixture(
                Normal(torch.stack([loc, loc + scale]), torch.stack([scale, scale / 3])), dim=0
            ),
            QuantileDistribution(
                [0.05, 0.4, 0.95], torch.stack([loc - scale, loc, loc + scale / 3], -1)
            ),
        ):
            if name.startswith("cv"):
                cv = CVPlus(CQR(ALPHA) if name == "cv+cqr" else SplitConformal(ALPHA))
                cv.fit(_rows(law, cal), y[cal], folds=folds)
                out = cv([_rows(law, new)] * 4)
            else:
                out = PREDICTORS[name][0](alpha=ALPHA).fit(_rows(law, cal), y[cal])(_rows(law, new))
            assert contains(out, y[new])[~rare[new]].all(), (origin, type(law).__name__)


def test_distributional_conformal_far_in_the_tails() -> None:
    """A model with scales fifteen times too small: levels underflow in single precision."""
    x, y, _ = _problem(1500, 10)
    x, y = x.float(), y.float()
    cal, new = slice(0, 1000), slice(1000, None)
    law = mixture(Normal(torch.stack([x, x + 0.01]), 0.06), dim=0)
    cp = DistributionalConformal(ALPHA).fit(_rows(law, cal), y[cal])
    out = cp(_rows(law, new))
    assert 13.0 < cp.threshold_ < 37.0
    assert M.coverage(out, y[new]).item() == pytest.approx(0.9, abs=0.03)
    assert M.interval_width(out).item() < 5.0
    # beyond the smallest number no level tells two values apart, so the set holds all
    law = SkewNormal(x, torch.full_like(x, 0.06), torch.ones_like(x))
    with pytest.warns(UserWarning, match="beyond the tails that numbers can resolve"):
        out = DistributionalConformal(ALPHA).fit(_rows(law, cal), y[cal])(_rows(law, new))
    assert bool(contains(out, y[new]).all())


def test_too_few_rows_raise_at_fit() -> None:
    _, y, pred = _problem(40, 7)
    with pytest.raises(ValueError, match="too few calibration rows for alpha=0.01.*at least 99"):
        SplitConformal(alpha=0.01).fit(pred, y)
    groups = torch.zeros(40, dtype=torch.long)
    groups[:3] = 1
    with pytest.raises(ValueError, match=r"in group\(s\) \[1\]"):
        SplitConformal(alpha=ALPHA).fit(pred, y, groups=groups)


# ── what the predictors take ──────────────────────────────────────────────────


def test_points_get_the_law_of_the_residuals() -> None:
    x, y, _ = _problem(3000, 1)
    cal, new = slice(0, 1000), slice(1000, None)
    out = SplitConformal(alpha=ALPHA).fit(x[cal], y[cal])(x[new])
    assert out.batch_shape == (2000,) and out.event_shape == ()
    half = (y[cal] - x[cal]).abs().sort().values
    q = half[math.ceil(1001 * 0.9) - 1]
    torch.testing.assert_close(interval(out), (x[new] - q, x[new] + q))
    # its quantiles are nearly the split-conformal sets of other levels: the shape is the law of
    # the residuals, not a Normal
    lower, upper = quantile(out, torch.tensor([0.25, 0.75]))
    q50 = half[math.ceil(1001 * 0.5) - 1]
    torch.testing.assert_close((upper - lower) / 2, q50.expand(2000), rtol=0.05, atol=0.0)
    assert bool(torch.isfinite(out.mean).all()) and bool(torch.isfinite(out.variance).all())
    assert math.isfinite(float(M.nll(out, y[new])))


def test_a_mean_and_its_distribution_give_the_same_sets() -> None:
    _, y, pred = _problem(1500, 2)
    pred = Normal(pred.mean, 0.7)  # one spread for all rows, as for points
    cp = SplitConformal(alpha=ALPHA).fit(_rows(pred, slice(0, 1000)), y[:1000])
    new = _rows(pred, slice(1000, None))
    cp_points = SplitConformal(alpha=ALPHA).fit(pred.mean[:1000], y[:1000])
    torch.testing.assert_close(interval(cp_points(new.mean)), interval(cp(new)))


def test_cqr_on_predicted_quantiles_and_on_draws() -> None:
    _, y, pred = _problem(1500, 3)
    cal, new = slice(0, 1000), slice(1000, None)
    levels = torch.tensor([ALPHA / 2, 1 - ALPHA / 2], dtype=F64)
    bands = QuantileDistribution(levels, pred.icdf(levels[:, None]).T)
    out = CQR(alpha=ALPHA).fit(_rows(bands, cal), y[cal])(_rows(bands, new))
    want = interval(CQR(alpha=ALPHA).fit(_rows(pred, cal), y[cal])(_rows(pred, new)))
    torch.testing.assert_close(interval(out), want, rtol=1e-9, atol=1e-9)
    torch.manual_seed(0)
    draws = Empirical(pred.sample((400,)))
    out = CQR(alpha=ALPHA).fit(_rows(draws, cal), y[cal])(_rows(draws, new))
    assert isinstance(out, Empirical) and out.batch_shape == (500,)
    assert _covered(out, y[new]) == pytest.approx(0.9, abs=0.04)


def test_distributional_intervals_keep_the_shape_and_the_support() -> None:
    """The central interval of the prediction itself, at a level that covers."""
    torch.manual_seed(0)
    y = LogNormal(torch.zeros(3000, dtype=F64), 1.0).sample()
    narrow = LogNormal(torch.zeros(3000, dtype=F64), 0.5)
    cp = DistributionalConformal(alpha=ALPHA).fit(_rows(narrow, slice(0, 1000)), y[:1000])
    out = cp(_rows(narrow, slice(1000, None)))
    lower, upper = interval(out)
    q = float(cp.threshold_)
    torch.testing.assert_close(lower.log(), torch.full_like(lower, -0.5 * q))
    torch.testing.assert_close(upper.log(), torch.full_like(upper, 0.5 * q))
    assert _covered(out, y[1000:]) == pytest.approx(0.9, abs=0.03)
    y[0] = -1.0  # no quantile of a log-normal reaches it
    cp.fit(_rows(narrow, slice(0, 1000)), y[:1000])
    y[:200] = -1.0
    with pytest.raises(ValueError, match="200 targets lie outside the support"):
        cp.fit(_rows(narrow, slice(0, 1000)), y[:1000])


def test_reused_calibration_rows_are_refused() -> None:
    _, y, pred = _problem(2000, 8)
    a, b = slice(0, 1000), slice(1000, None)
    scaler = VarianceTemperatureScaler().fit(_rows(pred, a), y[a])
    with pytest.raises(ValueError, match="1000 of 1000 calibration rows were already used"):
        SplitConformal(alpha=ALPHA).fit(scaler(_rows(pred, a)), y[a])
    out = SplitConformal(alpha=ALPHA).fit(scaler(_rows(pred, b)), y[b])(scaler(_rows(pred, b)))
    for predictor in (CQR(alpha=ALPHA), CTI(alpha=ALPHA)):  # the output carries both fits
        with pytest.raises(ValueError, match="already used"):
            predictor.fit(out, y[b])
    ids = torch.arange(1000)  # ids of the rows count, whatever the predictions
    scaler = VarianceTemperatureScaler().fit(_rows(pred, a), y[a], rows=ids)
    with pytest.raises(ValueError, match="already used"):
        SplitConformal(alpha=ALPHA).fit(scaler(_rows(pred, b)), y[b], rows=ids)


def test_errors_say_what_to_do() -> None:
    _, y, pred = _problem(200, 9)
    with pytest.raises(RuntimeError, match="SplitConformal must be fitted before use"):
        SplitConformal(alpha=ALPHA)(pred)
    with pytest.raises(TypeError, match=r"QuantileDistribution\(\[0.05, 0.95\]"):
        CQR(alpha=ALPHA).fit(pred.mean, y)
    with pytest.raises(TypeError, match="the targets are a Normal; the prediction goes first"):
        SplitConformal().fit(torch.zeros(20), Normal(torch.zeros(20), 1.0))
    with pytest.raises(TypeError, match="DistributionalConformal needs a torch.distributions"):
        DistributionalConformal().fit(pred.mean, y)
    coin = Bernoulli(probs=torch.full((200,), 0.5, dtype=F64))
    with pytest.raises(NotImplementedError, match="Bernoulli has no cdf"):
        DistributionalConformal().fit(coin, (y > 0).double())
    with pytest.raises(TypeError, match="needs the tails of a CDF, and draws have none; use CQR"):
        DistributionalConformal().fit(Empirical(pred.sample((9,))), y)
    halves = mixture([Empirical(pred.sample((9,))), Empirical(pred.sample((9,)))])
    with pytest.raises(TypeError, match="needs the tails of a CDF, and draws have none; use CQR"):
        DistributionalConformal().fit(halves, y)
    with pytest.raises(ValueError, match="y has shape"):
        SplitConformal().fit(pred, y[:100])
    with pytest.raises(ValueError, match="some scores are NaN"):
        SplitConformal().fit(pred, torch.where(y > 1, math.nan, y))
    with pytest.raises(ValueError, match=r"alpha must lie in \(0, 1\)"):
        SplitConformal(alpha=90)
    cp = SplitConformal().fit(pred, y)
    with pytest.raises(ValueError, match="pass groups= to fit and to the call"):
        cp(pred, groups=torch.zeros(200, dtype=torch.long))
    with pytest.raises(TypeError, match="was fitted on distributions, got a tensor"):
        cp(pred.mean)


def test_gradients_reach_the_new_predictions() -> None:
    _, y, pred = _problem(1200, 10)
    cp = CQR(alpha=ALPHA).fit(_rows(pred, slice(0, 1000)), y[:1000])
    loc = pred.loc[1000:].clone().requires_grad_()
    out = cp(Normal(loc, pred.scale[1000:]))
    lower, upper = interval(out)
    (grad,) = torch.autograd.grad(lower.sum() + upper.sum(), loc)
    torch.testing.assert_close(grad, torch.full_like(loc, 2.0))
    M.nll(cp(Normal(loc, pred.scale[1000:])), y[1000:]).backward()
    assert loc.grad is not None and bool(torch.isfinite(loc.grad).all())


# ── CV+ ───────────────────────────────────────────────────────────────────────


def _cross_validated(n: int, k: int, m: int):
    g = torch.Generator().manual_seed(9)
    x = torch.randn(n + m, 1, generator=g, dtype=F64)
    y = 2 * x + torch.randn(n + m, 1, generator=g, dtype=F64)
    folds = torch.arange(n) % k
    slopes = [
        torch.linalg.lstsq(x[:n][folds != j], y[:n][folds != j]).solution.item() for j in range(k)
    ]
    held_out = x[:n, 0] * torch.tensor(slopes, dtype=F64)[folds]
    return y[:, 0], folds, held_out, [x[n:, 0] * slope for slope in slopes]


@pytest.mark.parametrize("k", [5, 60])
def test_cv_plus_bounds_are_its_order_statistics(k: int) -> None:
    """``k = n`` is the jackknife+."""
    n = 60 if k == 60 else 200
    y, folds, held_out, members = _cross_validated(n, k, 30)
    lower, upper = interval(
        CVPlus(SplitConformal(alpha=0.2)).fit(held_out, y[:n], folds=folds)(members)
    )
    scores = (y[:n] - held_out).abs().numpy()
    at = torch.stack(members).numpy()[folds]  # [n, m]
    low, high = math.floor(0.2 * (n + 1)), math.ceil(0.8 * (n + 1))
    np.testing.assert_allclose(lower, np.sort(at - scores[:, None], 0)[low - 1])
    np.testing.assert_allclose(upper, np.sort(at + scores[:, None], 0)[high - 1])


def test_cv_plus_members_as_a_list_a_tensor_or_distributions() -> None:
    y, folds, held_out, members = _cross_validated(200, 5, 30)
    cp = CVPlus(CQR(alpha=ALPHA)).fit(Normal(held_out, 0.3), y[:200], folds=folds)
    out = cp([Normal(m, 0.3) for m in members])
    stacked = cp(Normal(torch.stack(members), 0.3), dim=0)
    torch.testing.assert_close(interval(stacked), interval(out))
    assert out.batch_shape == (30,) and bool(torch.isfinite(out.log_prob(y[200:])).all())
    points = CVPlus().fit(held_out, y[:200], folds=folds)
    torch.testing.assert_close(
        interval(points(torch.stack(members, -1), dim=-1)), interval(points(members))
    )
    with pytest.raises(ValueError, match="fitted with 5 folds"):
        points(members[:3])
    with pytest.raises(ValueError, match="pass dim="):
        points(torch.stack(members))
    with pytest.raises(TypeError, match="of the kind that was fitted"):
        CVPlus().fit(Normal(held_out, 0.3), y[:200], folds=folds)(members)
    with pytest.raises(ValueError, match=r"folds must be \[200\] integers"):
        CVPlus().fit(held_out, y[:200], folds=torch.arange(10))
    with pytest.raises(TypeError, match="CVPlus takes SplitConformal, CQR"):
        CVPlus(CTI())  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match=r"fit\(pred, y, folds=folds\)"):
        CVPlus()(members)
