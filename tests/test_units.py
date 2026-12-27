"""Results in any units: a flux of 1e-17, a mass of 1e11 and a Julian date are predicted and
scored as values near 1 are.

The units here are powers of two, so that a change of units rounds nothing: a result that
differs has a constant in units of the data somewhere, such as a smallest scale or a tolerance.
Far from zero it has a difference of large numbers, or a tolerance relative to the values.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Categorical,
    Cauchy,
    Distribution,
    Gamma,
    Independent,
    Laplace,
    LogNormal,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    Poisson,
    StudentT,
)

import torchregress.metrics as metrics
from torchregress.algorithms import RegressionCalibration, iteratively_reweighted_fit, simex
from torchregress.calibration import (
    BinnedPITCalibrator,
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceTemperatureScaler,
)
from torchregress.conformal import CQR, CTI, DistributionalConformal, SplitConformal
from torchregress.distributions import (
    GEV,
    AsymmetricLaplace,
    Empirical,
    FlowDistribution,
    Histogram,
    JohnsonSU,
    QuantileDistribution,
    SinhArcsinh,
    SkewNormal,
    SkewT,
    StudentTMixture,
    censor,
    convolve,
    interval,
    mixture,
    propagate,
    tree_map,
    truncate,
)
from torchregress.distributions._support import massive
from torchregress.ensemble import stacking_weights
from torchregress.inference import (
    CriticalValueRegressor,
    doubly_robust_scores,
    null_outcomes,
    partially_linear_effect,
    ppi_mean,
    ppi_quantile,
)
from torchregress.joint import (
    HPDScore,
    JointConformal,
    JointRegressor,
    LatentRecalibrator,
    MahalanobisScore,
    ScaleRecalibrator,
)
from torchregress.models import create_flow_model
from torchregress.test_time import BayesianLinearHead, DensityRatio, LabelShift

UNITS = {torch.float32: (2.0**-56, 2.0**37), torch.float64: (2.0**-200, 2.0**-56, 2.0**200)}
N, D = 120, 3
HALF = N // 2


def _assert_free_of_units(
    run: Callable[[float, torch.dtype], Any], single: float = 2e-5, double: float = 1e-9
) -> None:
    """``run(c, dtype)`` is the same for data near 1, of 1e-17 (or 1e-60) and 1e11 (or 1e60),
    within the tolerance of its precision."""
    for dtype, units in UNITS.items():
        tol = single if dtype == torch.float32 else double
        want = run(1.0, dtype)
        for c in units:
            torch.testing.assert_close(run(c, dtype), want, rtol=tol, atol=tol, equal_nan=True)


def _normal(*shape: int, seed: int = 0) -> Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


# ------------------------------------------------------------ predictions of one target

LOC, SCALE = _normal(N), 0.5 + 0.5 * _normal(N, seed=1).sigmoid()
Y = LOC + 1.4 * SCALE * _normal(N, seed=2)
Z = _normal(N, 3, seed=3)
LEVELS = torch.linspace(0.05, 0.95, 19, dtype=torch.float64)

# Name -> prediction of the N rows in units c, from their location, scale and 3 more numbers,
# and quantile levels. Shapes are tensors: a number would be in single precision.
LAWS: dict[str, Callable[[Any, Tensor, Tensor, Tensor, Tensor], Distribution]] = {
    "Normal": lambda c, m, s, z, q: Normal(c * m, c * s),
    "StudentT": lambda c, m, s, z, q: StudentT(5 * c / c, c * m, c * s),
    "Gamma": lambda c, m, s, z, q: Gamma(3 * c / c, 1 / (c * s)),
    "SkewNormal": lambda c, m, s, z, q: SkewNormal(c * m, c * s, 2 * c / c),
    "SkewT": lambda c, m, s, z, q: SkewT(c * m, c * s, 2 * c / c, 1.5 * c / c),
    "SinhArcsinh": lambda c, m, s, z, q: SinhArcsinh(c * m, c * s, 0.3 * c / c, 1.1 * c / c),
    "JohnsonSU": lambda c, m, s, z, q: JohnsonSU(c * m, c * s, 0.5 * c / c, 1.2 * c / c),
    "AsymmetricLaplace": lambda c, m, s, z, q: AsymmetricLaplace(c * m, c * s, 1.3 * c / c),
    "GEV": lambda c, m, s, z, q: GEV(c * m, c * s, 0.2 * c / c),
    "mixture of one family": lambda c, m, s, z, q: MixtureSameFamily(
        Categorical(logits=z), Normal(c * (m[:, None] + z), c * s[:, None].expand_as(z))
    ),
    "mixture of two families": lambda c, m, s, z, q: mixture(
        [Normal(c * m, c * s), Laplace(c * (m + 1), c * s)]
    ),
    "mixture of heavy tails": lambda c, m, s, z, q: mixture(
        [Cauchy(c * m, c * s), GEV(c * m, c * s, 0.7 * c / c)]
    ),
    "known noise": lambda c, m, s, z, q: convolve(Laplace(c * m, c * s), Normal(0 * c, c / 2)),
    "known noise, heavy tails": lambda c, m, s, z, q: convolve(
        Cauchy(c * m, c * s), Laplace(0 * c, c / 2)
    ),
    "truncated": lambda c, m, s, z, q: truncate(Normal(c * m, c * s), low=-5 * c),
    "truncated heavy tails": lambda c, m, s, z, q: truncate(
        StudentT(3 * c / c, c * m, c * s), low=-5 * c, high=6 * c
    ),
    "propagated": lambda c, m, s, z, q: propagate(
        AffineTransform(2 * c, 4 * c), Laplace(m / 4 - 0.5, s / 4)
    ),
    "draws": lambda c, m, s, z, q: Empirical(c * (m + s * q.logit()[:, None])),
    "weighted draws": lambda c, m, s, z, q: truncate(
        mixture([Empirical(c * (m + k * s * q.logit()[:, None])) for k in (0.7, 1.5)], z[:, :2]),
        low=-2 * c,
    ),
    "quantiles": lambda c, m, s, z, q: QuantileDistribution(
        q, c * (m[:, None] + s[:, None] * q.logit())
    ),
    "histogram": lambda c, m, s, z, q: Histogram(
        c * torch.linspace(-8, 8, 33).to(q), (z[:, :1] * torch.linspace(0, 1, 32).to(q)).exp()
    ),
    "counts": lambda c, m, s, z, q: propagate(AffineTransform(0 * c, c), Poisson((m + 1).exp())),
    "limited": lambda c, m, s, z, q: censor(Normal(c * m, c * s), low=-c / 2),
    "often zero": lambda c, m, s, z, q: propagate(
        AffineTransform(0 * c, c), mixture([Poisson(0 * m), LogNormal(m, s)], z[:, :2])
    ),
}
# Name -> the targets of a prediction that cannot take every value.
TARGETS: dict[str, Callable[[Tensor], Tensor]] = {
    "Gamma": lambda y: y.abs(),
    "counts": lambda y: y.abs().round(),
    "limited": lambda y: y.clamp_min(-0.5),
    "often zero": lambda y: torch.where(y < 0.2, 0.0, y),
}
each = {"reduction": "none"}


def _nll(d: Distribution, y: Tensor, c: Tensor) -> Tensor:
    """Only a density has units, and not the probability of a count or of what is at a limit."""
    return metrics.nll(d, y, **each) - torch.where(massive(d, y), 0.0, c.log())


SCORES: dict[str, Callable[[Distribution, Tensor, Tensor], Any]] = {
    "nll": _nll,
    "crps": lambda d, y, c: metrics.crps(d, y, **each) / c,
    "pit": lambda d, y, c: metrics.pit(d, y),
    "stddev": lambda d, y, c: d.stddev / c,
    "interval": lambda d, y, c: torch.stack(interval(d, alpha=0.1)) / c,
    "interval_score": lambda d, y, c: metrics.interval_score(d, y, alpha=0.1, **each) / c,
}
STEPS: dict[str, Callable[[], Any]] = {  # fitted on half of the rows
    "SplitConformal": lambda: SplitConformal(0.2),
    "CQR": lambda: CQR(0.2),
    "CTI": lambda: CTI(0.2),
    "DistributionalConformal": lambda: DistributionalConformal(0.2),
    "PITCalibrator": PITCalibrator,
    "BinnedPITCalibrator": lambda: BinnedPITCalibrator(n_bins=2, min_count=20),
    "IsotonicMeanCalibrator": IsotonicMeanCalibrator,
    "VarianceTemperatureScaler": lambda: VarianceTemperatureScaler(floor=True),
    "LabelShift": lambda: LabelShift(n_bins=10),
}
NO_VARIANCE = {"SkewT", "mixture of heavy tails", "known noise, heavy tails", "limited"}
MASSES = {"counts", "limited", "often zero"}
REFUSED = (
    {
        (name, f"{law}draws")
        for name in ("nll", "CTI", "DistributionalConformal")
        for law in ("", "weighted ")
    }
    | {("IsotonicMeanCalibrator", law) for law in NO_VARIANCE - {"SkewT"} | MASSES}
    | {(name, law) for name in ("SplitConformal", "stddev") for law in NO_VARIANCE}
    | {("VarianceTemperatureScaler", law) for law in NO_VARIANCE | MASSES}
    # A density set would compare a probability with a density, and two cells of targets do not
    # work where half of the targets are equal.
    | {("CTI", "limited"), ("CTI", "often zero")}
    | {("BinnedPITCalibrator", "counts"), ("BinnedPITCalibrator", "often zero")}
)


def _halves(law: Distribution) -> list[Distribution]:
    if isinstance(law, Empirical):
        return [Empirical(draws) for draws in law.samples.split(HALF, 1)]
    halves = slice(HALF), slice(HALF, None)
    return [
        tree_map(lambda t: t[rows] if t.dim() and len(t) == N else t, law)  # noqa: B023
        for rows in halves
    ]


def _after(name: str, law: Distribution, y: Tensor) -> Distribution:
    """The prediction of the second half of the rows after a step fitted on the first half."""
    (first, second), step = _halves(law), STEPS[name]()
    if name == "LabelShift":
        return step.fit(first, second)(second)
    if name == "BinnedPITCalibrator":
        return step.fit(first, y[:HALF], y[:HALF])(second, y[HALF:])
    return step.fit(first, y[:HALF])(second)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("name", [*SCORES, *STEPS])
def test_predictions_their_scores_and_post_hoc_steps(name: str, law: str) -> None:
    if (name, law) in REFUSED:
        pytest.skip(f"{name} has no use for {law}")

    def run(c: float, dtype: torch.dtype) -> Any:
        unit = torch.tensor(c, dtype=dtype)
        pred = LAWS[law](unit, *(t.to(dtype) for t in (LOC, SCALE, Z, LEVELS)))
        y = unit * TARGETS.get(law, torch.clone)(Y).to(dtype)
        if name in SCORES:
            return SCORES[name](pred, y, unit)
        return torch.stack(interval(_after(name, pred, y), alpha=0.2)) / unit

    _assert_free_of_units(run)


# Zero and unit of the targets: a wavelength, whose neighbours in single precision are 5e-4 apart,
# and seconds around a Julian date, which single precision does not tell from each other.
FAR = {torch.float32: (4096.0, 1.0), torch.float64: (2.0**21, 2.0**-16)}
# The density of quantiles has steps, two of these means become equal, and two targets meet a draw.
ROUNDED = {
    ("CTI", "quantiles"),
    ("IsotonicMeanCalibrator", "mixture of one family"),
    ("pit", "weighted draws"),
}


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("name", [*SCORES, *STEPS])
def test_predictions_far_from_zero(name: str, law: str) -> None:
    """A network in single precision, with targets whose values are large for their spread."""
    if (name, law) in REFUSED:
        pytest.skip(f"{name} has no use for {law}")
    if (name, law) in ROUNDED:
        pytest.skip("a rounding of the values moves a row across a step")
    m, s, z, y = ((t * 1024).round().float() / 1024 for t in (LOC, SCALE, Z, Y))
    output = LAWS[law](torch.tensor(1.0), m, s, z, LEVELS.float())
    y = TARGETS.get(law, torch.clone)(y)

    def run(zero: Tensor, unit: Tensor) -> Any:
        pred, target = propagate(AffineTransform(zero, unit), output), zero + unit * y.to(unit)
        if name in SCORES and name != "interval":
            return SCORES[name](pred, target, unit)
        ends = interval(pred if name == "interval" else _after(name, pred, target), alpha=0.2)
        return (torch.stack(ends) - zero) / unit

    # A miss of the interval counts tenfold, and a factor and a floor trade against each other.
    # What is within ten steps of a zero counts as zero. A level may lie between two draws, or
    # beyond them all.
    loose = name in ("interval_score", "VarianceTemperatureScaler") or law == "often zero"
    loose = loose or (name, law) == ("LabelShift", "draws")
    loose = loose or (name, law) == ("BinnedPITCalibrator", "weighted draws")
    tol = 1e-2 if loose else 5e-3
    if (name, law) == ("IsotonicMeanCalibrator", "weighted draws"):
        tol = 5e-2  # two means that are almost equal make a steep step
    for dtype, units in FAR.items():
        near, far = (run(*torch.tensor(at, dtype=dtype)) for at in ((0.0, 1.0), units))
        assert far.dtype == dtype
        torch.testing.assert_close(far, near, rtol=0.0, atol=tol)


# ------------------------------------------------------------ several targets, each in its units

MEANS, ROOT = _normal(N, D), _normal(N, D, D, seed=4).tril(-1) * 0.4 + torch.eye(D).double() * 0.7
ROWS = MEANS + (ROOT @ _normal(N, D, 1, seed=5)).squeeze(-1)
DRAWS = MEANS + (ROOT @ _normal(100, N, D, 1, seed=6)).squeeze(-1)


def _flow(like: Tensor) -> FlowDistribution:
    torch.manual_seed(3)
    flow = create_flow_model(D, D, n_transforms=1).to(like).requires_grad_(False)
    return FlowDistribution(flow, MEANS.to(like))


JOINT: dict[str, Callable[[Tensor, Tensor, Tensor, Tensor], Distribution]] = {
    "Gaussian": lambda u, m, r, x: MultivariateNormal(u * m, scale_tril=u[:, None] * r),
    "covariance": lambda u, m, r, x: MultivariateNormal(
        u * m, u[:, None] * (r @ r.mT + 0.1 * torch.eye(D).to(r)) * u
    ),
    "low rank": lambda u, m, r, x: LowRankMultivariateNormal(
        u * m, u[:, None] * r[..., :1], (u / 2).square().expand_as(m)
    ),
    "independent": lambda u, m, r, x: Independent(Normal(u * m, (0.6 * u).expand_as(m)), 1),
    "Student-t mixture": lambda u, m, r, x: StudentTMixture(
        m[:, :2], u * torch.stack([m, m + 1], 1), scale_tril=u[:, None] * torch.stack([r, r], 1)
    ),
    "draws": lambda u, m, r, x: Empirical(u * x, event_dims=1),
    "flow": lambda u, m, r, x: propagate(AffineTransform(0 * u, u), _flow(m)),
}


def _region(score: Any) -> Callable[[Distribution, Tensor, Tensor], Any]:
    def run(d: Distribution, y: Tensor, u: Tensor) -> Any:
        region = JointConformal(0.2, score).fit(d, y).region(d)
        volume, low_high = region.log_volume(256)[0], torch.stack(region.bounding_box(256))
        return region.contains(y), volume - u.log().sum(), low_high / u

    return run


JOINT_FUNCTIONS: dict[str, Callable[[Distribution, Tensor, Tensor], Any]] = {
    "nll": lambda d, y, u: metrics.nll(d, y) - u.log().sum(),
    "dawid_sebastiani": lambda d, y, u: metrics.dawid_sebastiani(d, y) - 2 * u.log().sum(),
    "hpd_level": lambda d, y, u: metrics.hpd_level(d, y),
    "multivariate_ranks": lambda d, y, u: metrics.multivariate_ranks(d, y),
    "MahalanobisScore": _region(MahalanobisScore()),
    "HPDScore": _region(HPDScore()),
    "ScaleRecalibrator[nll]": lambda d, y, u: ScaleRecalibrator("nll").fit(d, y).scale_,
    "ScaleRecalibrator[variance]": lambda d, y, u: ScaleRecalibrator().fit(d, y).scale_,
    "LatentRecalibrator": lambda d, y, u: (
        LatentRecalibrator().fit(d, y)(d).log_prob(y) + u.log().sum()
    ),
}
REGIONS = {"MahalanobisScore", "HPDScore"}
NOT_JOINT = {("LatentRecalibrator", "Student-t mixture"), ("dawid_sebastiani", "flow")} | {
    (name, "draws") for name in ("nll", "hpd_level", "ScaleRecalibrator[nll]", "LatentRecalibrator")
}


@pytest.mark.parametrize("law", JOINT)
@pytest.mark.parametrize("name", JOINT_FUNCTIONS)
def test_joint_predictions_with_targets_in_different_units(name: str, law: str) -> None:
    if (name, law) in NOT_JOINT:
        pytest.skip(f"{name} has no use for {law}")

    def run(c: float, dtype: torch.dtype) -> Any:
        units = torch.tensor([c, 1.0, c**0.5], dtype=dtype)
        pred = JOINT[law](units, *(t.to(dtype) for t in (MEANS, ROOT, DRAWS)))
        torch.manual_seed(0)
        return JOINT_FUNCTIONS[name](pred, units * ROWS.to(dtype), units)

    # A log density carries the logarithm of the units: single precision rounds that sum, which
    # moves an optimum, a draw across the edge of a region, or a draw into a tie (half a rank).
    tol = {"HPDScore": 5e-2, "ScaleRecalibrator[nll]": 2e-3, "hpd_level": 0.51 / 256}
    _assert_free_of_units(run, tol.get(name, 2e-5))


@pytest.mark.parametrize("law", JOINT)
@pytest.mark.parametrize("name", JOINT_FUNCTIONS)
def test_joint_predictions_far_from_zero(name: str, law: str) -> None:
    if (name, law) in NOT_JOINT:
        pytest.skip(f"{name} has no use for {law}")
    m, r, x, y = ((t * 1024).round().float() / 1024 for t in (MEANS, ROOT, DRAWS, ROWS))
    output = JOINT[law](torch.ones(D), m, r, x)

    def run(zero: Tensor, unit: Tensor) -> Any:
        pred, target = propagate(AffineTransform(zero, unit), output), zero + unit * y.to(unit)
        torch.manual_seed(0)
        out = JOINT_FUNCTIONS[name](pred, target, unit.expand(D))
        return (*out[:2], out[2] - zero / unit) if name in REGIONS else out

    # The rounding of a value moves it past a draw, or a draw across the edge of a region.
    tol = {"multivariate_ranks": 5.0, "HPDScore": 0.1}.get(name, 5e-3)
    for dtype, units in FAR.items():
        near, far = (run(*torch.tensor(at, dtype=dtype)) for at in ((0.0, 1.0), units))
        torch.testing.assert_close(far, near, rtol=0.0, atol=tol)


# ------------------------------------------------------------ estimates from features


class _Linear:
    """scikit-learn's least squares on standardized features: its own rank depends on units."""

    def fit(self, x: Any, y: Any) -> None:
        self.scale = x.std(0)
        self.model = LinearRegression().fit(x / self.scale, y)

    def predict(self, x: Any) -> Any:
        return self.model.predict(x / self.scale)


class _Logistic(LogisticRegression):  # type: ignore[misc]
    def fit(self, x: Any, y: Any) -> None:
        self.scale = x.std(0)
        super().fit(x / self.scale, y)

    def predict_proba(self, x: Any) -> Any:
        return super().predict_proba(x / self.scale)


FEATURES, NEAR = _normal(N, D, seed=7), _normal(N, seed=8)
OUTCOME = FEATURES @ torch.tensor([1.0, -0.5, 0.2]).double() + 0.4 + 0.5 * NEAR
GUESS = OUTCOME + 0.3 * _normal(N, seed=9)
HIT = (OUTCOME - GUESS).abs() < 0.4


def _numbers(law: Distribution) -> Tensor:
    return torch.stack([*interval(law, alpha=0.2), law.mean])


def _robust_line(x: Tensor, y: Tensor) -> Tensor:
    size = x.abs().amax(0)

    def refit(coef: Tensor, weight: Tensor) -> Tensor:
        root = weight.sqrt()[:, None]
        return torch.linalg.lstsq(root * x / size, root * y[:, None]).solution[:, 0] / size

    out = iteratively_reweighted_fit(lambda coef: y - x @ coef, refit, 0 * x[0])
    return out["state"]


# Name -> f(x, y, guess) in units k of the features and c of the targets, and the powers of
# both by which its results scale.
ESTIMATES: dict[str, tuple[Callable[[Tensor, Tensor, Tensor], Any], int, int]] = {
    "nmad": (lambda x, y, p: metrics.nmad(p, y), 0, 1),
    "conditional_coverage": (
        lambda x, y, p: metrics.conditional_coverage(HIT, x[:, 0], x[:9, 0])["coverage"],
        0,
        0,
    ),
    "conditional_coverage_gap": (
        lambda x, y, p: metrics.conditional_coverage_gap(HIT, x, alpha=0.2)["gap"],
        0,
        0,
    ),
    "worst_slab_coverage": (
        lambda x, y, p: metrics.worst_slab_coverage(HIT, x)["coverage"],
        0,
        0,
    ),
    "stacking_weights": (
        lambda x, y, p: stacking_weights([Normal(p, y.std()), Laplace(-p, y.std())], y),
        0,
        0,
    ),
    "stacking_weights[crps]": (
        lambda x, y, p: stacking_weights(
            [Normal(p, y.std()), Normal(-p, y.std())], y, score="crps"
        ),
        0,
        0,
    ),
    "iteratively_reweighted_fit": (lambda x, y, p: _robust_line(x[:, :1], y), -1, 1),
    "simex": (
        lambda x, y, p: simex(
            lambda z: (z * y).mean() / z.square().mean(), Normal(x[:, 0], 0.3 * x[:, 0].std())
        )["estimate"],
        -1,
        1,
    ),
    "RegressionCalibration": (
        lambda x, y, p: (
            RegressionCalibration()
            .fit(Independent(Normal(x, 0.3 * x.std(0).expand_as(x)), 1))
            .covariance_
        ),
        2,
        0,
    ),
    "partially_linear_effect": (
        lambda x, y, p: _numbers(partially_linear_effect(y, x[:, 0], x[:, 1:])),
        -1,
        1,
    ),
    "null_outcomes": (
        lambda x, y, p: null_outcomes(y, x, model=_Linear(), draws=9),
        0,
        1,
    ),
    "doubly_robust_scores": (
        lambda x, y, p: doubly_robust_scores(
            y, x[:, 0] > 0, x[:, 1:], outcome_model=_Linear(), propensity_model=_Logistic()
        )["scores"],
        0,
        1,
    ),
    "ppi_mean": (lambda x, y, p: _numbers(ppi_mean(y[:40], p[:40], p[40:])), 0, 1),
    "ppi_quantile": (lambda x, y, p: _numbers(ppi_quantile(y[:40], p[:40], p[40:], 0.3)), 0, 1),
    "DensityRatio": (lambda x, y, p: DensityRatio().fit(x[:60], x[60:])(x), 0, 0),
    "BayesianLinearHead": (
        lambda x, y, p: _numbers(
            BayesianLinearHead().fit(FEATURES.to(y), y).distribution(FEATURES.to(y))
        ),
        0,
        1,
    ),
    "CriticalValueRegressor[knn]": (
        lambda x, y, p: CriticalValueRegressor(method="knn").fit(x, y.square())(x[:9]),
        0,
        2,
    ),
    "CriticalValueRegressor[mlp]": (
        lambda x, y, p: CriticalValueRegressor(max_epochs=2).fit(x, y.square())(x[:9]),
        0,
        2,
    ),
}


@pytest.mark.parametrize("name", ESTIMATES)
def test_estimates_from_features(name: str) -> None:
    estimate, of_x, of_y = ESTIMATES[name]

    def run(c: float, dtype: torch.dtype) -> Any:
        k, x, y, p = 1 / c, *(t.to(dtype) for t in (FEATURES, OUTCOME, GUESS))
        torch.manual_seed(0)
        return (torch.as_tensor(estimate(k * x, c * y, c * p)) / k**of_x) / c**of_y

    _assert_free_of_units(run)


# Estimates that stay (0) or move with the targets (1) when zero is elsewhere.
MOVED = {
    "nmad": 0,
    "conditional_coverage": 0,
    "conditional_coverage_gap": 0,
    "worst_slab_coverage": 0,
    "partially_linear_effect": 0,
    "null_outcomes": 1,
    "ppi_mean": 1,
    "ppi_quantile": 1,
    "DensityRatio": 0,
}


@pytest.mark.parametrize("name", MOVED)
def test_estimates_far_from_zero(name: str) -> None:
    estimate = ESTIMATES[name][0]
    for dtype, zero in ((torch.float32, 4096.0), (torch.float64, 2.0**40)):
        near = [(t * 1024).round().to(dtype) / 1024 for t in (FEATURES, OUTCOME, GUESS)]
        results = []
        for b in (0.0, zero):
            torch.manual_seed(0)
            out = torch.as_tensor(estimate(*(b + t for t in near)))
            results.append(out - b * MOVED[name])
        torch.testing.assert_close(*results, rtol=0.0, atol=5e-3)


# ------------------------------------------------------------ the joint regressor


# The factors of the recalibration of a density are those of ``ScaleRecalibrator[nll]`` above.
@pytest.mark.parametrize("method, single", [("gaussian", 5e-3), ("energy", 2e-5), ("gp", 5e-3)])
def test_joint_regressor(method: Any, single: float) -> None:
    targets = torch.stack([OUTCOME, GUESS], 1)

    def run(c: float, dtype: torch.dtype) -> Any:
        x, units = 1 / c * FEATURES.to(dtype), torch.tensor([c, 1.0], dtype=dtype)
        y = units * targets.to(dtype)
        model = JointRegressor(method, hidden_dim=8, n_blocks=1, max_epochs=3, device="cpu")
        pred = model.fit(x, y).predict(x[:20])
        torch.manual_seed(0)
        draws = pred.sample((50,)) / units
        assert draws.dtype == dtype
        torch.manual_seed(0)
        return draws, model.region(x[:20], 0.3).contains(y[:20]), model.scale_

    _assert_free_of_units(run, single)


def test_joint_regressor_keeps_the_digits_of_dates() -> None:
    model = JointRegressor("gaussian", hidden_dim=8, n_blocks=1, max_epochs=3, device="cpu")
    plain = metrics.nll(model.fit(FEATURES, OUTCOME).predict(FEATURES), OUTCOME[:, None])
    # Seconds as Julian days: neighbouring numbers of single precision are 0.25 days apart there.
    day, epoch = 1 / 86_400, 2_461_000.5
    x, y = epoch + FEATURES, epoch + day * OUTCOME
    dated = metrics.nll(model.fit(x, y).predict(x), y[:, None])
    assert float(dated) - math.log(day) == pytest.approx(float(plain), abs=1e-3)
