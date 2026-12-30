"""Joint conformal regions: thresholds, coverage, masks, volumes, draws and boxes."""

from __future__ import annotations

import math

import pytest
import torch
from scipy.stats import chi2
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Binomial,
    Categorical,
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    Poisson,
    TransformedDistribution,
    Uniform,
)

from torchregress.conformal import finite_sample_quantile
from torchregress.distributions import (
    Empirical,
    censor,
    contains,
    interval,
    marginal,
    mixture,
    tree_map,
)
from torchregress.distributions._special import _lower_factor
from torchregress.joint import (
    ConformalScore,
    CrossConformalRegion,
    DensityScore,
    HPDScore,
    JointConformal,
    LatentScore,
    MahalanobisScore,
    MaxResidualScore,
    as_joint,
)
from torchregress.joint.predictive import smoothed
from torchregress.metrics import (
    calibration_error,
    coverage,
    interval_score,
    interval_width,
    nll,
    report,
    rmse,
)

F64 = torch.float64
D = 3
# A correlated factor, scaled per row, so that ellipsoids are smaller than boxes.
TRIL = torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [-0.5, 0.3, 0.4]], dtype=F64)
SCORES = (DensityScore, HPDScore, LatentScore, MahalanobisScore, MaxResidualScore)


def _problem(n: int, seed: int, narrow: float = 1.0) -> tuple[MultivariateNormal, Tensor]:
    """Predictions and targets; ``narrow``: a shifted mean, and so many times too narrow."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=gen, dtype=F64)
    mean = torch.sin(3.0 * x) * torch.tensor([1.0, -0.5, 2.0], dtype=F64) + x
    tril = (0.5 + x).unsqueeze(-1) * TRIL
    eps = torch.randn(n, D, generator=gen, dtype=F64)
    y = mean + (tril @ eps.unsqueeze(-1)).squeeze(-1)
    if narrow != 1:
        mean, tril = mean + 0.5, tril / narrow
    return MultivariateNormal(mean, scale_tril=tril), y


def _rows(pred: Distribution, idx) -> Distribution:
    return tree_map(lambda t: t[idx], pred)


def _tolerance(n_cal: int, n_test: int, alpha: float = 0.1) -> float:
    """Four standard errors of a coverage: the test rows and the calibration (a beta law)."""
    return 4 * math.sqrt(alpha * (1 - alpha) * (1 / n_test + 1 / (n_cal + 2)))


def _mean(inside: Tensor) -> float:
    return float(inside.double().mean())


# -- coverage and thresholds ---------------------------------------------------


@pytest.mark.parametrize("narrow", [1, 2])
@pytest.mark.parametrize("score", SCORES)
def test_coverage(score, narrow):
    torch.manual_seed(1)
    cal, y_cal = _problem(4000, 10, narrow)
    test, y_test = _problem(8000, 11, narrow)
    inside = contains(JointConformal(0.1, score()).fit(cal, y_cal)(test), y_test)
    assert inside.shape == (8000,) and inside.dtype == torch.bool
    assert abs(_mean(inside) - 0.9) <= _tolerance(4000, 8000)


@pytest.mark.parametrize("narrow", [1, 5])
@pytest.mark.parametrize("dims", [[0], [0, 1, 2]])
def test_regions_of_draws(dims, narrow):
    """Draws get a density: their region covers, and is not much larger than the best one."""
    torch.manual_seed(2)
    (cal, y_cal), (test, y_test) = _problem(1000, 10, narrow), _problem(1000, 11, narrow)
    y_cal, y_test = y_cal[:, dims], y_test[:, dims]
    exact = JointConformal(0.1).fit(marginal(cal, dims), y_cal).region(marginal(test, dims))
    cal, test = (Empirical(p.sample((256,))[..., dims], event_dims=1) for p in (cal, test))
    cp = JointConformal(0.1).fit(cal, y_cal)
    region = cp.region(test)
    assert type(cp.score_) is HPDScore
    assert abs(_mean(region.contains(y_test)) - 0.9) <= _tolerance(1000, 1000)
    excess = (region.log_volume(256)[0] - exact.log_volume()[0]).mean() / len(dims)
    assert float(excess.exp()) < 1.2  # per target


def test_the_highest_density_level_goes_on_beyond_the_reference_draws():
    torch.manual_seed(0)
    pred = Independent(Normal(torch.zeros(1, 2, dtype=F64), 1.0), 1)
    r = torch.linspace(0.3, 30.0, 200, dtype=F64)
    y = torch.stack([r, torch.zeros_like(r)], -1).unsqueeze(1)
    score = HPDScore(20000).score(pred, y)[:, 0]
    assert bool((score.diff() > 0).all())  # the order of the densities, however far out
    near = r < 3.5
    torch.testing.assert_close(score[near], 1 - (-0.5 * r[near] ** 2).exp(), atol=0.015, rtol=0)
    far = r > 10  # one more nat below the least likely draw is one more in the score
    torch.testing.assert_close(score[far].diff(), 0.5 * (r[far] ** 2).diff())
    box = Independent(Uniform(torch.zeros(1, 2), 1.0), 1)  # every point inside is as likely
    y = torch.tensor([[[0.5, 0.5]], [[0.1, 0.9]], [[0.5, 1.5]]])
    assert HPDScore().score(box, y).flatten().tolist() == [0.0, 0.0, math.inf]


def test_the_density_of_draws():
    gen = torch.Generator().manual_seed(0)
    draws = torch.randn(200, 5, D, generator=gen, dtype=F64) @ TRIL.mT + 100
    y = draws[:7] + torch.randn(7, 5, D, generator=gen, dtype=F64)
    law = smoothed(as_joint(Empirical(draws, event_dims=1)))
    width = draws.std(0) * (4 / 5 / 200) ** (1 / 7)
    kernels = Independent(Normal(draws.movedim(0, 1), width.unsqueeze(1).expand(5, 200, D)), 1)
    truth = as_joint(MixtureSameFamily(Categorical(torch.ones(5, 200, dtype=F64)), kernels))
    torch.testing.assert_close(law.log_prob(y), truth.log_prob(y))
    mask = torch.rand(5, D, generator=gen) < 0.5
    seen = torch.where(mask, y, math.nan)
    torch.testing.assert_close(law.log_prob(seen, mask), truth.log_prob(y, mask))
    pair = law.marginal([2, 0]).log_prob(y[..., [2, 0]])
    torch.testing.assert_close(pair, truth.marginal([2, 0]).log_prob(y[..., [2, 0]]))
    torch.manual_seed(0)
    again = law.sample((40000,))
    torch.testing.assert_close(again.mean(0), truth.mean, atol=0.03, rtol=0)
    torch.testing.assert_close(again.std(0), truth.stddev, atol=0, rtol=0.03)
    same = smoothed(as_joint(Empirical(torch.full((9, 1, 2), 3.0), event_dims=1)))  # no spread
    far = same.log_prob(torch.tensor([[[3.0, 3.0]], [[3.1, 3.0]], [[9.0, 3.0]]])).flatten()
    assert bool(torch.isfinite(far).all() and (far.diff() < 0).all())


def test_the_default_score_follows_the_prediction():
    pred, y = _problem(100, 0)
    low_rank = LowRankMultivariateNormal(pred.loc, pred.scale_tril[..., :1], torch.ones(100, D))
    two = mixture([pred, MultivariateNormal(pred.loc + 3, scale_tril=pred.scale_tril)])
    for dist, kind in [
        (pred, MahalanobisScore),
        (low_rank, MahalanobisScore),
        (two, HPDScore),
        (Empirical(pred.sample((50,)), event_dims=1), HPDScore),
    ]:
        assert type(JointConformal().fit(dist, y).score_) is kind
    masked = JointConformal().fit(two, y, mask=torch.ones(100, D, dtype=torch.bool))
    assert type(masked.score_) is MahalanobisScore


def test_thresholds_are_the_conformal_quantiles_of_the_scores():
    pred, y = _problem(120, 1)
    weights = torch.rand(120, dtype=F64) + 0.05
    new, _ = _problem(7, 2)
    test_weights = 3 * torch.rand(7, dtype=F64)
    alphas = [k / 40 for k in range(1, 40)]
    scores = DensityScore().score(pred, y)
    torch.testing.assert_close(scores, -pred.log_prob(y))
    plain = JointConformal(alphas, DensityScore()).fit(pred, y)
    weighted = JointConformal(alphas, DensityScore()).fit(pred, y, weights=weights)
    region = weighted.region(new, test_weights=test_weights)
    for i, alpha in enumerate(alphas):
        assert plain.threshold_[i] == finite_sample_quantile(scores, alpha)
        expected = finite_sample_quantile(scores, alpha, weights=weights, test_weights=test_weights)
        torch.testing.assert_close(region.threshold[:, i], expected, rtol=0, atol=0)
    assert JointConformal(0.1, DensityScore()).fit(pred, y).threshold_ == plain.threshold_[3]


def test_groups_equal_a_calibration_per_group():
    pred, y = _problem(300, 6)
    groups = 5 * torch.randint(0, 3, (300,), generator=torch.Generator().manual_seed(0))
    cp = JointConformal([0.1, 0.2], DensityScore()).fit(pred, y, groups=groups)
    assert cp.groups_.tolist() == [0, 5, 10] and cp.threshold_.shape == (3, 2)
    for i, g in enumerate((0, 5, 10)):
        alone = JointConformal([0.1, 0.2], DensityScore()).fit(
            _rows(pred, groups == g), y[groups == g]
        )
        assert torch.equal(cp.threshold_[i], alone.threshold_)
    new, _ = _problem(3, 7)
    region = cp.region(new, groups=torch.tensor([10, 0, 5]))
    assert torch.equal(region.threshold, cp.threshold_[[2, 0, 1]])
    with pytest.raises(ValueError, match="group"):
        cp(new, groups=torch.tensor([10, 0, 99]))


def test_local_thresholds_widen_where_the_errors_are_large():
    gen = torch.Generator().manual_seed(3)
    x = torch.rand(4000, 1, generator=gen, dtype=F64)
    y = (0.2 + 2 * x) * torch.randn(4000, 2, generator=gen, dtype=F64)
    pred = MultivariateNormal(torch.zeros(4000, 2, dtype=F64), torch.eye(2, dtype=F64))
    cp = JointConformal(0.1).fit(_rows(pred, slice(2000)), y[:2000], x=x[:2000])
    region = cp.region(_rows(pred, slice(2000, None)), x=x[2000:])
    inside, right = region.contains(y[2000:]), x[2000:, 0] > 0.5
    plain = JointConformal(0.1).fit(_rows(pred, slice(2000)), y[:2000])
    before = plain.region(_rows(pred, slice(2000, None))).contains(y[2000:])
    assert _mean(inside) > 0.9 - _tolerance(2000, 2000)
    assert abs(_mean(inside[right]) - _mean(inside[~right])) < 0.06
    assert _mean(before[~right]) - _mean(before[right]) > 0.12


def test_a_region_that_is_the_whole_space():
    pred, y = _problem(5, 0)  # rank ceil(6 * 0.9) = 6 of 5 scores
    with pytest.raises(ValueError, match="too few calibration rows for alpha=0.1"):
        JointConformal(0.1).fit(pred, y)
    pred, y = _problem(300, 36)
    cp = JointConformal(0.1).fit(pred, y, weights=torch.ones(300))
    weights = torch.tensor([1.0, math.inf, 1e12], dtype=F64)
    region = cp.region(_rows(pred, slice(3)), test_weights=weights)
    assert torch.isinf(region.threshold[:, 0]).tolist() == [False, True, True]
    assert region.contains(y[:3] + 1e6).tolist() == [False, True, True]
    assert torch.isposinf(region.log_volume()[0]).tolist() == [False, True, True]
    lower, upper = region.bounding_box()
    assert bool(torch.isneginf(lower[1:]).all() and torch.isposinf(upper[1:]).all())
    with pytest.raises(ValueError, match="2 of 3 prediction sets are unbounded"):
        cp(_rows(pred, slice(3)), test_weights=weights)
    for bad in (math.nan, -1.0):
        with pytest.raises(ValueError, match="non-negative"):
            cp.region(_rows(pred, slice(1)), test_weights=torch.tensor([bad]))


def test_levels_are_nested():
    pred, y = _problem(400, 2)
    cp = JointConformal([0.05, 0.1, 0.3], LatentScore()).fit(pred, y)
    inside = cp.region(pred).contains(y)
    assert inside.shape == (400, 3)
    assert bool((inside[:, 0] >= inside[:, 1]).all() and (inside[:, 1] >= inside[:, 2]).all())
    assert torch.equal(contains(cp(pred), y, alpha=0.1), inside[:, 1])


def test_some_targets_only():
    pred, y = _problem(4000, 31)
    new, y_new = _problem(8000, 32)
    cp = JointConformal(0.1).fit(marginal(pred, [0, 2]), y[:, [0, 2]])
    inside = contains(cp(marginal(new, [0, 2])), y_new[:, [0, 2]])
    assert abs(_mean(inside) - 0.9) <= _tolerance(4000, 8000)
    with pytest.raises(ValueError, match="calibrated on 2 targets, but the prediction has 3"):
        cp(new)


# -- the regions ---------------------------------------------------------------


def _log_ball(d: int) -> float:
    return 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1)


def _ellipsoid(pred: MultivariateNormal, score: type, threshold: float) -> Tensor:
    """The radius of the ellipsoid that a score cuts out of a Gaussian, per row."""
    half_log_det = pred.scale_tril.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    if score is DensityScore:  # -log p <= t
        return (2 * (threshold - 0.5 * D * math.log(2 * math.pi) - half_log_det)).sqrt()
    return torch.full_like(half_log_det, threshold)


@pytest.mark.parametrize("narrow", [1, 2, 5])
@pytest.mark.parametrize("score", [DensityScore, LatentScore, MahalanobisScore])
def test_volumes_of_ellipsoids(score, narrow):
    torch.manual_seed(3)
    cal, y = _problem(500, 12, narrow)
    test, _ = _problem(20, 13, narrow)
    region = JointConformal(0.1, score()).fit(cal, y).region(test)
    radius = _ellipsoid(test, score, float(region.threshold[0, 0]))
    expected = _log_ball(D) + D * radius.log() + 0.5 * torch.logdet(test.covariance_matrix)
    log_v, se = region.log_volume(n_samples=4096)
    if score is MahalanobisScore:
        torch.testing.assert_close(log_v, expected)
        assert bool((se == 0).all())
        return
    assert bool((se < 0.1).all() and ((log_v - expected).abs() <= 4 * se).all())
    if score is LatentScore:
        return

    def same(pred):  # torch's mixture has no latent map, and neither do its draws
        tril = pred.scale_tril.unsqueeze(1).expand(-1, 2, -1, -1)
        each = MultivariateNormal(pred.loc.unsqueeze(1).expand(-1, 2, -1), scale_tril=tril)
        return MixtureSameFamily(Categorical(torch.ones(len(pred.loc), 2, dtype=F64)), each)

    for twice in (lambda pred: mixture([pred, pred]), same):  # the same law without a latent map
        region = JointConformal(0.1, score()).fit(twice(cal), y).region(twice(test))
        assert not region.predictive.has_latent
        log_v, se = region.log_volume(n_samples=4096)
        assert bool((se < 0.15).all() and ((log_v - expected).abs() <= 4 * se).all())


def test_the_ellipsoid_of_strongly_correlated_targets():
    torch.manual_seed(0)
    root = torch.cat([torch.randn(50, D, 1), 1e-3 * torch.eye(D).expand(50, D, D)], dim=-1)
    pred = as_joint(MultivariateNormal(torch.randn(50, D), scale_tril=_lower_factor(root)))
    exact = tree_map(torch.Tensor.double, pred)
    y, mask = pred.sample(), torch.rand(50, D) < 0.7
    for m in (None, mask):
        want = MahalanobisScore().score(exact, y.double(), m).float()
        torch.testing.assert_close(MahalanobisScore().score(pred, y, m), want, rtol=1e-3, atol=0)


def test_volume_of_a_box():
    pred, y = _problem(500, 14)
    region = JointConformal([0.1, 0.2], MaxResidualScore()).fit(pred, y).region(pred)
    lower, upper = region.bounding_box()
    half = region.threshold.unsqueeze(-1) * pred.stddev.unsqueeze(1)
    torch.testing.assert_close(upper, pred.mean.unsqueeze(1) + half)
    torch.testing.assert_close(lower, pred.mean.unsqueeze(1) - half)
    log_v, se = region.log_volume()
    torch.testing.assert_close(log_v, (upper - lower).log().sum(-1))
    assert log_v.shape == (500, 2) and bool((se == 0).all())


@pytest.mark.parametrize("narrow", [1, 5])
def test_volume_of_the_regions_of_draws(narrow):
    """Points from wide kernels and a fine grid agree."""
    torch.manual_seed(4)
    (cal, y), (test, _) = _problem(500, 16, narrow), _problem(3, 17, narrow)
    cal, test = (Empirical(p.sample((60,))[..., :2], event_dims=1) for p in (cal, test))
    region = JointConformal(0.2).fit(cal, y[:, :2]).region(test)
    log_v, se = region.log_volume(8192)
    steps = torch.linspace(-9.0, 9.0, 721, dtype=F64)
    offsets = torch.cartesian_prod(steps, steps).unsqueeze(1)
    inside = region.contains(test.mean + offsets)  # [721^2, 3]
    area = inside.sum(0) * float(steps[1] - steps[0]) ** 2
    assert bool((se < 0.1).all() and ((log_v - area.log()).abs() <= 4 * se + 0.01).all())


def test_level_sets_are_smaller_than_the_box():
    torch.manual_seed(5)
    pred, y = _problem(2000, 18)
    test, _ = _problem(200, 19)
    volume = {
        score: float(JointConformal(0.1, score()).fit(pred, y).region(test).log_volume()[0].mean())
        for score in (DensityScore, LatentScore, MahalanobisScore, MaxResidualScore)
    }
    box = volume.pop(MaxResidualScore)
    assert max(volume.values()) < box


@pytest.mark.parametrize("narrow", [1.0, 4.0])
@pytest.mark.parametrize("score", SCORES)
def test_draws_and_boxes_of_regions(score, narrow):
    torch.manual_seed(6)
    pred, y = _problem(500, 24, narrow)
    test, _ = _problem(5, 25, narrow)
    region = JointConformal(0.2, score()).fit(pred, y).region(test)
    draws = region.sample((300,))
    assert draws.shape == (300, 5, D) and bool(region.contains(draws).all())
    lower, upper = region.bounding_box()
    assert lower.shape == upper.shape == (5, D)
    if score in (MahalanobisScore, MaxResidualScore):
        assert bool(((draws >= lower) & (draws <= upper)).all())
    if score in (DensityScore, LatentScore, MahalanobisScore):
        radius = _ellipsoid(test, score, float(region.threshold[0, 0]))
        half = radius.unsqueeze(-1) * test.stddev
        if score is MahalanobisScore:
            torch.testing.assert_close(upper - test.mean, half)
        else:  # found by a search: never outside the exact box, and within 2% of it
            assert bool((lower >= test.mean - half).all() and (upper <= test.mean + half).all())
            assert bool((upper - lower >= 1.96 * half).all())


def test_the_box_of_a_region_in_two_pieces():
    torch.manual_seed(7)
    centres = torch.tensor([[-3.0, 0.0], [3.0, 1.0]], dtype=F64)

    def predict(n):
        each = MultivariateNormal(centres.expand(n, 2, 2), 0.04 * torch.eye(2, dtype=F64))
        weights = torch.tensor([0.9, 0.1], dtype=F64).expand(n, 2)
        return MixtureSameFamily(Categorical(weights), each)

    cp = JointConformal(0.05, DensityScore()).fit(predict(2000), predict(2000).sample())
    region = cp.region(predict(4))
    levels = -region.threshold - torch.tensor([0.9, 0.1], dtype=F64).log()
    peak = -math.log(2 * math.pi * 0.04)
    radius = 0.2 * (2 * (peak - levels)).sqrt()  # of each disc, [4, 2]
    assert bool((radius > 0.1).all())
    lower, upper = region.bounding_box()
    exact = torch.stack([-3.0 - radius[:, 0], torch.minimum(-radius[:, 0], 1 - radius[:, 1])], 1)
    torch.testing.assert_close(lower, exact, atol=0.01, rtol=0)
    exact = torch.stack([3.0 + radius[:, 1], 1 + radius[:, 1]], 1)
    torch.testing.assert_close(upper, exact, atol=0.01, rtol=0)


@pytest.mark.parametrize("score", [DensityScore, HPDScore])
def test_boxes_far_outside_a_prediction(score):
    torch.manual_seed(8)
    pred = Independent(Normal(torch.zeros(400, 3, dtype=F64), 1.0), 1)
    y = 300.0 * torch.randn(400, 3, dtype=F64)
    region = JointConformal(0.1, score()).fit(pred, y).region(_rows(pred, slice(0, 20)))
    low, high = torch.zeros(20, dtype=F64), torch.full((20,), 2000.0, dtype=F64)
    for _ in range(50):  # the regions are balls: how far does each reach along an axis?
        half = 0.5 * (low + high)
        inside = region.contains(half.unsqueeze(-1) * torch.eye(3, dtype=F64)[0])
        low, high = torch.where(inside, half, low), torch.where(inside, high, half)
    assert float(low.min()) > 300.0
    lower, upper = region.bounding_box()
    assert bool((-lower <= high[:, None]).all() and (upper <= high[:, None]).all())
    assert bool((upper - lower >= 0.98 * 2 * low[:, None]).all())


def _counts(kind: str, row: slice) -> Distribution:
    gen = torch.Generator().manual_seed(9)
    x = torch.randn(300, 2, generator=gen, dtype=F64)[row]
    rate, logits = (0.4 * x + 1.0).exp(), torch.stack([x, -x, 0 * x, x + 1], -1)
    if kind == "classes":
        return Independent(Categorical(logits=logits), 1)
    if kind == "certain":  # some rows have a probability of 0 or 1
        return Independent(Binomial(8, probs=torch.sigmoid(4 * x).round(decimals=1)), 1)
    if kind == "mixture":
        return mixture([Independent(Poisson(c * rate), 1) for c in (0.5, 1.5)])
    if kind == "mixture of torch":
        each = Independent(Poisson(torch.stack([0.5 * rate, 1.5 * rate], 1)), 1)
        return MixtureSameFamily(Categorical(torch.ones(len(x), 2, dtype=F64)), each)
    if kind == "censored":
        return Independent(censor(Poisson(rate), high=4.0), 1)
    if kind == "scaled":  # in tenths
        tenths = TransformedDistribution(Poisson(rate), AffineTransform(0.0, 0.1))
        return Independent(tenths, 1)
    return Independent(Poisson(rate), 1)


@pytest.mark.parametrize("wide", [1, 3], ids=["right", "too narrow"])
@pytest.mark.parametrize(
    "kind", ["Poisson", "classes", "certain", "mixture", "mixture of torch", "censored", "scaled"]
)
def test_regions_of_counts(kind, wide):
    """Their boxes and volumes, against a list of all points."""
    torch.manual_seed(10)
    cal, test = _counts(kind, slice(0, 292)), _counts(kind, slice(292, 300))
    top = {"classes": 3, "certain": 8, "censored": 4}.get(kind, 40)
    unit = 0.1 if kind == "scaled" else 1.0
    y = (cal.sample() * wide).clamp(max=top * unit)
    region = JointConformal(0.1).fit(cal, y).region(test)
    points = unit * torch.cartesian_prod(*2 * [torch.arange(top + 1.0, dtype=F64)])
    inside = region.contains(points.unsqueeze(1).expand(-1, 8, 2))  # [(top + 1)^2, 8]
    each = torch.where(inside.unsqueeze(-1), points.unsqueeze(1), math.nan)
    lower, upper = region.bounding_box()
    assert lower.dtype == F64 and not bool(torch.signbit(lower).any())
    slack = float(kind.startswith("mixture"))  # a search in a region of another shape
    short = lower - each.nan_to_num(math.inf).amin(0), each.nan_to_num(-math.inf).amax(0) - upper
    assert all(bool((s >= -1e-9).all() and (s <= slack + 1e-9).all()) for s in short)
    log_v, se = region.log_volume(8192)
    if kind != "scaled" or wide == 1:
        gap = (log_v - inside.sum(0).log()).abs()
        assert bool((se < 0.1).all() and (gap <= 4 * se + 1e-9).all())
    draws = region.sample((50,))
    assert draws.shape == (50, 8, 2) and bool(region.contains(draws).all())


@pytest.mark.parametrize("high", [None, 1.0])
def test_regions_of_censored_targets(high):
    """The box ends at the limit, which adds nothing to the volume."""
    torch.manual_seed(11)

    def predict(x):
        return Independent(censor(Normal(x, 0.5), low=0.0, high=high), 1)

    x = 0.5 + 0.7 * torch.randn(300, 2, dtype=F64)
    y = (x + torch.randn_like(x)).clamp(0.0, high)
    test = torch.tensor([[0.3, 0.6], [0.0, 1.0], [0.5, -0.2]], dtype=F64)
    region = JointConformal(0.1).fit(predict(x), y).region(predict(test))
    lower, upper = region.bounding_box()
    assert bool((lower == 0).all()) and (high is None or bool((upper <= high).all()))
    steps = torch.arange(0.005, 6.0 if high is None else high, 0.01, dtype=F64)
    inside = region.contains(torch.cartesian_prod(steps, steps).unsqueeze(1).expand(-1, 3, 2))
    log_v, se = region.log_volume(16384)
    area = inside.sum(0) * 0.01**2
    assert bool((se < 0.1).all() and ((log_v - area.log()).abs() <= 4 * se + 0.02).all())


def test_draws_of_a_region_the_prediction_hardly_reaches():
    pred = MultivariateNormal(torch.zeros(1, 2), torch.eye(2))
    region = (
        JointConformal(0.5, MaxResidualScore())
        .fit(pred.expand((3,)), 1e-3 * torch.ones(3, 2))
        .region(pred)
    )
    with pytest.warns(RuntimeWarning, match="accepted fewer than 100 draws in 1 rounds"):
        draws = region.sample((100,), max_rounds=1)
    assert bool(draws.isnan().all())


def test_shapes_with_one_and_two_levels():
    pred, y = _problem(300, 28)
    test, y_test = _problem(7, 29)
    probe = test.sample((11,))
    one = JointConformal(0.1, DensityScore()).fit(pred, y).region(test)
    two = JointConformal((0.1, 0.2), DensityScore()).fit(pred, y).region(test)
    for region, levels in ((one, ()), (two, (2,))):
        assert region.contains(y_test).shape == (7, *levels)
        assert region.contains(probe).shape == (11, 7, *levels)
        assert region.log_volume(256)[0].shape == (7, *levels)
        assert region.bounding_box(256)[0].shape == (7, *levels, D)
    assert one.sample((5,)).shape == two.sample((5,), level=1).shape == (5, 7, D)
    assert two.sample(level=0).shape == (7, D)
    with pytest.raises(ValueError, match="several levels: pass level="):
        two.sample((5,))
    with pytest.raises(ValueError, match="level must be in"):
        two.sample((5,), level=2)


def test_membership_of_a_region_does_not_change_between_calls():
    pred, y = _problem(200, 26)
    pred = Empirical(pred.sample((40,)), event_dims=1)
    region = JointConformal(0.1).fit(pred, y).region(pred)
    probe = y + torch.randn(40, 200, D, dtype=F64)
    assert torch.equal(region.contains(probe), region.contains(probe))


@pytest.mark.parametrize("score", [MahalanobisScore, MaxResidualScore, LatentScore])
def test_intervals_are_the_bounding_boxes(score):
    pred, y = _problem(300, 4)
    one, two = (JointConformal(a, score()).fit(pred, y) for a in (0.1, [0.5, 0.1]))
    box = one.region(pred).bounding_box()
    torch.testing.assert_close(interval(one(pred)), box, rtol=0, atol=0)  # the search as well
    torch.testing.assert_close(interval(two(pred), alpha=0.1), box, rtol=0.02, atol=0.02)
    assert (interval(two(pred), alpha=0.5)[1] < box[1]).all()


def test_the_metrics_take_a_region():
    pred, y = _problem(300, 4)
    new, y_new = _problem(2000, 5)
    cp = JointConformal([0.5, 0.1], HPDScore()).fit(pred, y)
    region = cp.region(new)
    inside = region.contains(y_new)
    assert float(coverage(region, y_new, alpha=0.1)) == pytest.approx(_mean(inside[:, 1]))
    assert torch.equal(contains(region, y_new, alpha=0.5), inside[:, 0])
    lower, upper = region.bounding_box()
    torch.testing.assert_close(interval(region, alpha=0.5), (lower[:, 0], upper[:, 0]))
    assert float(interval_width(region, alpha=0.5)) == pytest.approx(
        float((upper - lower)[:, 0].mean())
    )
    assert interval_score(region, y_new, alpha=0.1) > interval_width(region, alpha=0.1)
    torch.testing.assert_close(nll(region, y_new), nll(new, y_new))
    with pytest.raises(ValueError, match="several levels"):
        coverage(region, y_new)
    assert rmse(region, y_new) == rmse(new, y_new)
    assert calibration_error(region, y_new) == calibration_error(new, y_new)
    cp = JointConformal(0.1, HPDScore()).fit(pred, y)
    torch.manual_seed(0)
    carried = report(cp(new), y_new)
    torch.manual_seed(0)
    scores = report(cp.region(new), y_new)
    assert scores == pytest.approx(carried)
    assert scores["alpha"] == 0.1 and scores["coverage"] == pytest.approx(0.9, abs=0.05)


def test_the_targets_of_one_target_may_come_without_an_axis():
    pred = Independent(Normal(torch.zeros(300, 1), 1.0), 1)
    y = pred.sample()
    region = JointConformal(0.1).fit(pred, y[:, 0]).region(pred)
    assert torch.equal(region.contains(y[:, 0]), region.contains(y))
    draws = pred.sample((7,))
    assert torch.equal(region.contains(draws[..., 0]), region.contains(draws))
    with pytest.raises(ValueError, match="n = 300 and d = 1"):
        region.contains(y[:299, 0])


# -- missing targets -----------------------------------------------------------


@pytest.mark.parametrize("score", [MahalanobisScore, MaxResidualScore, DensityScore])
def test_coverage_with_missing_targets(score):
    gen = torch.Generator().manual_seed(20)
    cal, y_cal = _problem(4000, 21, narrow=2)
    test, y_test = _problem(8000, 22, narrow=2)
    mask, mask_test = (torch.rand(n, D, generator=gen) > 0.3 for n in (4000, 8000))
    y_cal = torch.where(mask, y_cal, math.nan)
    cp = JointConformal(0.1, score()).fit(cal, y_cal, mask=mask)
    observed = mask.any(-1)  # rows with nothing observed do not count
    alone = JointConformal(0.1, score()).fit(
        _rows(cal, observed), y_cal[observed], mask=mask[observed]
    )
    assert cp.threshold_ == alone.threshold_
    inside = cp.region(test).contains(torch.where(mask_test, y_test, math.nan), mask=mask_test)
    observed = mask_test.any(-1)
    assert bool(inside[~observed].all())
    assert abs(_mean(inside[observed]) - 0.9) <= _tolerance(4000, 8000)


@pytest.mark.parametrize("score", [DensityScore, MaxResidualScore])
def test_a_threshold_of_incomplete_rows_is_refused_for_complete_rows(score):
    gen = torch.Generator().manual_seed(30)
    pred = MultivariateNormal(torch.zeros(4000, 5, dtype=F64), torch.eye(5, dtype=F64))
    y, y_test = torch.randn(2, 4000, 5, generator=gen, dtype=F64)
    mask = torch.rand(4000, 5, generator=gen) < 0.5
    region = JointConformal(0.1, score()).fit(pred, y, mask=mask).region(pred)
    assert not region.covers_complete_rows
    for call in (
        lambda: region.contains(y_test),
        lambda: region.log_volume(),
        lambda: region.sample((4,)),
        lambda: region.bounding_box(),
    ):
        with pytest.raises(ValueError, match="calibrated on rows with missing targets"):
            call()
    # what the error prevents: these scores grow with the number of observed targets
    complete = torch.ones_like(mask)
    assert _mean(region.contains(y_test, mask=complete)) < 0.86
    ellipsoid = JointConformal(0.1, MahalanobisScore()).fit(pred, y, mask=mask).region(pred)
    assert ellipsoid.covers_complete_rows
    assert abs(_mean(ellipsoid.contains(y_test)) - 0.9) <= _tolerance(3800, 4000)


def test_the_masked_mahalanobis_score_is_the_chi_square_log_survival_function():
    from torchregress.joint.regions import _chi2_isf_from_neg_log, _chi2_neg_log_sf

    distance = torch.tensor([0.5, 3.0, 10.0, 1e2, 1e3, 1e4])
    for dtype in (torch.float32, F64):
        pred = MultivariateNormal(torch.zeros(6, 3, dtype=dtype), torch.eye(3, dtype=dtype))
        y = torch.zeros(6, 3, dtype=dtype)
        y[:, 0] = distance
        mask = torch.ones(6, 3, dtype=torch.bool)
        mask[:, 2] = False  # two targets observed: -log sf = q / 2, however far
        score = MahalanobisScore().score(pred, y, mask)
        torch.testing.assert_close(score, 0.5 * y[:, 0].square(), rtol=1e-6, atol=1e-6)
    q = torch.cat([torch.linspace(0.01, 40.0, 50), torch.logspace(1.7, 5.0, 50)]).double()
    for k in (1, 3, 8, 32, 128):
        got = _chi2_neg_log_sf(q, torch.full_like(q, k))
        assert bool((got[1:] > got[:-1]).all())
        reference = torch.as_tensor(-chi2.logsf(q.numpy(), k))
        ok = reference < 600
        torch.testing.assert_close(got[ok], reference[ok], rtol=1e-7, atol=1e-12)
        back = torch.as_tensor(_chi2_isf_from_neg_log(got.numpy(), k))
        torch.testing.assert_close(back, q, rtol=1e-9, atol=1e-9)


def test_volume_and_box_after_a_calibration_with_a_mask():
    pred, y = _problem(500, 8)
    plain = JointConformal(0.1).fit(pred, y).region(pred)
    mask = torch.ones(500, D, dtype=torch.bool)
    masked = JointConformal(0.1).fit(pred, y, mask=mask).region(pred)
    torch.testing.assert_close(masked.log_volume()[0], plain.log_volume()[0])
    torch.testing.assert_close(masked.bounding_box(), plain.bounding_box())
    assert torch.equal(masked.contains(y), plain.contains(y))


def test_an_overconfident_model_keeps_a_finite_region_with_missing_targets():
    """The chi-square level of most rows rounds to 1 in single precision, their score does not."""
    gen = torch.Generator().manual_seed(11)
    y = torch.randn(3000, 4, generator=gen)
    mask = torch.rand(3000, 4, generator=gen) > 0.3
    pred = MultivariateNormal(torch.zeros(3000, 4), scale_tril=0.05 * torch.eye(4))
    cp = JointConformal(0.1).fit(_rows(pred, slice(1500)), y[:1500], mask=mask[:1500])
    region = cp.region(_rows(pred, slice(1500, None)))
    assert 0.86 < _mean(region.contains(y[1500:], mask=mask[1500:])) < 0.94
    assert not bool(region.contains(torch.full((1500, 4), 50.0)).any())


# -- edge cases ----------------------------------------------------------------


def test_a_constant_target():
    """Its predicted spread is zero: the covariance is singular, a residual is 0 or infinite."""
    gen = torch.Generator().manual_seed(34)
    draws = torch.randn(40, 50, 3, generator=gen)
    y = torch.randn(50, 3, generator=gen)
    draws[..., 2] = y[:, 2] = 1.0
    pred = Empirical(draws, event_dims=1)
    mask = torch.ones(50, 3, dtype=torch.bool)
    for score in (MahalanobisScore(), MaxResidualScore()):
        for m in (None, mask):
            assert bool(torch.isfinite(JointConformal(0.1, score).fit(pred, y, mask=m).threshold_))
    radius = MahalanobisScore().score(pred, y)
    level = MahalanobisScore().score(pred, y, mask)
    want = torch.as_tensor(-chi2.logsf(radius.square().double().numpy(), 3), dtype=level.dtype)
    torch.testing.assert_close(level, want, rtol=1e-4, atol=1e-6)
    score = MaxResidualScore()
    torch.testing.assert_close(score.score(pred, y), score.score(marginal(pred, [0, 1]), y[:, :2]))
    y[:3, 2] = 1.5
    assert torch.isposinf(score.score(pred, y)).tolist() == [True] * 3 + [False] * 47


def test_scores_that_are_nan_count_as_infinite():
    class Broken(MaxResidualScore):
        def _evaluate(self, predictive, y, mask, state):
            out = super()._evaluate(predictive, y, mask, state)
            return torch.where(y[..., 0] < 0, math.nan, out)

    pred = Independent(Normal(torch.zeros(40, 1), 1.0), 1)
    y = torch.linspace(-0.5, 3.0, 40).unsqueeze(1)
    cp = JointConformal(0.5, Broken()).fit(pred, y)
    finite = JointConformal(0.5, MaxResidualScore()).fit(pred, y.abs() + 10 * (y < 0))
    assert cp.threshold_ == finite.threshold_
    assert not bool(cp.region(pred).contains(-torch.ones(40, 1)).any())
    with pytest.raises(ValueError, match="alpha=0.1"):  # 6 of 40 scores are infinite
        JointConformal(0.1, Broken()).fit(pred, y)


def test_errors():
    pred, y = _problem(30, 30)
    draws = Empirical(pred.sample((50,)), event_dims=1)
    with pytest.raises(ValueError, match="needs a predictive with a latent map"):
        JointConformal(0.1, LatentScore()).fit(draws, y)
    mask = torch.ones(30, D, dtype=torch.bool)
    for score in (HPDScore(), LatentScore()):
        with pytest.raises(ValueError, match="does not support missing-target masks"):
            JointConformal(0.1, score).fit(pred, y, mask=mask)
    with pytest.raises(ValueError, match="calibrated without a mask"):
        JointConformal(0.1).fit(pred, y).region(pred).contains(y, mask=mask)
    with pytest.raises(ValueError, match="alpha"):
        JointConformal(1.5)
    with pytest.raises(TypeError, match="score must be a ConformalScore"):
        JointConformal(0.1, "density")
    with pytest.raises(RuntimeError, match="must be fitted before use"):
        JointConformal(0.1).region(pred)
    with pytest.raises(ValueError, match="n_samples must be at least 2"):
        HPDScore(1)
    with pytest.raises(TypeError, match="abstract"):
        ConformalScore()


# -- cross-conformal regions ---------------------------------------------------


def _folds(n: int, k: int, seed: int, m: int = 200):
    """Out-of-fold scores of ``n`` rows for ``k`` shifted models, and their test predictions."""
    gen = torch.Generator().manual_seed(seed)
    y, y_test = torch.randn(n, 2, generator=gen), torch.randn(m, 2, generator=gen)
    shifts = 0.3 * torch.randn(k, 2, generator=gen)
    parts = y.chunk(k)
    own = [MultivariateNormal(s.expand(len(p), 2), torch.eye(2)) for s, p in zip(shifts, parts)]
    test = [MultivariateNormal(s.expand(m, 2), torch.eye(2)) for s in shifts]
    return own, parts, test, y_test


def test_cross_conformal_membership_is_the_p_value():
    own, parts, test, y_test = _folds(95, 5, 0)
    score = MahalanobisScore()
    scores = [score.score(p, y) for p, y in zip(own, parts)]
    alphas = [0.05, 0.1, 0.2, 0.5]
    region = CrossConformalRegion(mixture(test), score, alphas, test, scores)
    worse = sum((s[:, None] >= score.score(p, y_test)).sum(0) for s, p in zip(scores, test))
    p_value = (1 + worse) / 96
    expected = torch.stack([p_value > a + 1e-6 for a in alphas], dim=-1)
    assert torch.equal(region.contains(y_test), expected)
    assert region.n_calibration_ == 95


def test_one_fold_gives_the_split_region():
    pred, y = _problem(200, 3)
    test, y_test = _problem(300, 4)
    score = LatentScore()
    split = JointConformal([0.1, 0.2], score).fit(pred, y).region(test)
    cross = CrossConformalRegion(test, score, [0.1, 0.2], [test], [score.score(pred, y)])
    assert torch.equal(split.contains(y_test), cross.contains(y_test))
    torch.manual_seed(0)
    (exact, _), (log_v, _) = split.log_volume(4096), cross.log_volume(4096)
    assert bool(((log_v - exact).abs() < 0.15).all())
    assert bool(cross.contains(cross.sample((20,), level=0))[..., 0].all())


def test_cross_conformal_coverage_and_volume_from_draws():
    hits, finite = [], []
    for seed in range(20):
        torch.manual_seed(seed)
        own, parts, test, y_test = _folds(100, 5, seed)
        own, test = ([Empirical(p.sample((40,)), event_dims=1) for p in q] for q in (own, test))
        score = HPDScore()
        scores = [score.score(p, y) for p, y in zip(own, parts)]
        region = CrossConformalRegion(mixture(test), score, 0.2, test, scores)
        hits.append(_mean(region.contains(y_test)))
        if seed < 2:
            finite.append(bool(torch.isfinite(region.log_volume(256)[0]).all()))
    # above 1 - alpha here: the draws of the fold models differ, which widens the regions
    assert 0.78 < sum(hits) / 20 < 0.95 and all(finite)


def test_cross_conformal_errors():
    own, parts, test, _ = _folds(40, 4, 1)
    score = MahalanobisScore()
    scores = [score.score(p, y) for p, y in zip(own, parts)]
    with pytest.raises(ValueError, match="one score tensor is needed per fold"):
        CrossConformalRegion(mixture(test), score, 0.1, test, scores[:3])
    with pytest.raises(ValueError, match="one score is needed per fold"):
        CrossConformalRegion(mixture(test), [score] * 3, 0.1, test, scores)
    with pytest.raises(ValueError, match="rows and targets of predictive"):
        CrossConformalRegion(_rows(mixture(test), slice(5)), score, 0.1, test, scores)
    with pytest.raises(ValueError, match="does not support missing-target masks"):
        CrossConformalRegion(mixture(test), LatentScore(), 0.1, test, scores, masked=True)
    unbounded = CrossConformalRegion(mixture(test), score, 0.01, test, scores)
    assert bool(torch.isposinf(unbounded.threshold).all())
