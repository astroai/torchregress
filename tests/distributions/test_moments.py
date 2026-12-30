"""Means and variances against scipy, for families that torch lacks and for what a map or a
truncation makes of a family."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import integrate, stats
from torch.distributions import (
    AffineTransform,
    Beta,
    ExpTransform,
    Gamma,
    Independent,
    Laplace,
    LogNormal,
    MultivariateNormal,
    Normal,
    Poisson,
    SigmoidTransform,
    StudentT,
    TransformedDistribution,
)

from torchregress._predictions import center, mean_and_variance
from torchregress.distributions import (
    GEV,
    FlowDistribution,
    SinhArcsinh,
    SkewNormal,
    SkewT,
    _quadrature,
    censor,
    convolve,
    interval,
    marginal,
    mixture,
    propagate,
    truncate,
)
from torchregress.joint import as_joint
from torchregress.metrics import (
    crps,
    dawid_sebastiani,
    reduced_chi2,
    report,
    rmse,
    uncertainty_decomposition,
)
from torchregress.models import create_flow_model

F64 = torch.float64


def _t(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=F64)


@pytest.mark.parametrize("shape", [-1.5, -0.3, -1e-3, -1e-5, 0.0, 1e-7, 2e-4, 0.01, 0.2, 0.45])
def test_the_moments_of_a_gev(shape: float) -> None:
    law = GEV(_t(2.0), _t(3.0), _t(shape))
    if abs(shape) > 0.1:
        mean, variance = stats.genextreme(-shape, 2.0, 3.0).stats("mv")
    else:  # a function of a Gumbel variable; the formulas of scipy lose their digits here
        g = np.linspace(-5.0, 60.0, 6501)
        w, y = (
            np.exp(-g - np.exp(-g)) * 0.01,
            2.0 + 3.0 * (np.expm1(shape * g) / shape if shape else g),
        )
        mean = w @ y
        variance = w @ (y - mean) ** 2
    torch.testing.assert_close(law.mean, _t(mean), rtol=1e-8, atol=0.0)
    torch.testing.assert_close(law.variance, _t(variance), rtol=2e-7, atol=0.0)


def test_a_gev_with_a_heavy_tail_has_infinite_moments() -> None:
    law = GEV(0.0, 1.0, _t(0.4, 0.5, 0.9, 1.0, 2.0))
    assert law.variance.isinf().tolist() == [False, True, True, True, True]
    assert law.mean.isinf().tolist() == [False, False, False, True, True]


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_the_moments_of_a_sinh_arcsinh(dtype: torch.dtype) -> None:
    skewness, tailweight = torch.meshgrid(
        _t(-2.0, 0.0, 0.5, 6.0), _t(1e-3, 0.4, 1.0, 3.0), indexing="ij"
    )
    law = SinhArcsinh(*(t.to(dtype) for t in (_t(1.0), _t(2.0), skewness, tailweight)))
    z = np.linspace(-12.0, 12.0, 4801)
    y = np.sinh(tailweight.numpy()[..., None] * np.arcsinh(z) + skewness.numpy()[..., None])
    w = stats.norm.pdf(z) * 0.005
    mean = y @ w
    variance = (y - mean[..., None]) ** 2 @ w
    tolerance = {"rtol": 1e-11 if dtype == F64 else 3e-6, "atol": 0.0}
    torch.testing.assert_close(law.mean.to(F64), torch.from_numpy(1.0 + 2.0 * mean), **tolerance)
    torch.testing.assert_close(law.variance.to(F64), torch.from_numpy(4.0 * variance), **tolerance)


def _moments(value, density, low: float, high: float) -> tuple[float, float]:
    def mean_of(h):
        cuts = [low, *(c for c in (-3.0, 0.0, 1.0, 5.0) if low < c < high), high]
        parts = (integrate.quad(h, a, b, epsabs=0, limit=200)[0] for a, b in zip(cuts, cuts[1:]))
        return sum(parts)

    mass = mean_of(density)
    mean = mean_of(lambda t: value(t) * density(t)) / mass
    return mean, mean_of(lambda t: (value(t) - mean) ** 2 * density(t)) / mass


INF = math.inf
LAWS = {
    "exp of a skew-normal": (
        lambda: propagate(ExpTransform(), SkewNormal(_t(0.2), _t(0.5), _t(3.0))),
        (np.exp, stats.skewnorm(3.0, 0.2, 0.5).pdf, -40.0, 40.0),
    ),
    "sigmoid of a normal": (
        lambda: propagate(SigmoidTransform(), Normal(_t(1.0), 2.0)),
        (lambda t: 1.0 / (1.0 + np.exp(-t)), stats.norm(1.0, 2.0).pdf, -40.0, 40.0),
    ),
    "log of a gamma": (
        lambda: propagate(ExpTransform().inv, Gamma(_t(2.5), 0.5)),
        (np.log, stats.gamma(2.5, scale=2.0).pdf, 0.0, INF),
    ),
    "truncated Student-t": (
        lambda: truncate(StudentT(_t(2.5), 0.5, 1.0), low=-1.0, high=4.0),
        (lambda t: t, stats.t(2.5, 0.5, 1.0).pdf, -1.0, 4.0),
    ),
    "truncated gamma, one end": (
        lambda: truncate(Gamma(_t(2.0), 1.0), low=3.0),
        (lambda t: t, stats.gamma(2.0).pdf, 3.0, INF),
    ),
    "truncated beta": (
        lambda: truncate(Beta(_t(2.0), 5.0), high=0.2),
        (lambda t: t, stats.beta(2.0, 5.0).pdf, 0.0, 0.2),
    ),
}


@pytest.mark.parametrize("name", LAWS)
def test_moments_from_the_cdf(name: str) -> None:
    make, reference = LAWS[name]
    law, (mean, variance) = make(), _moments(*reference)
    assert float((law.mean - mean).abs()) < 1e-4 * variance**0.5
    torch.testing.assert_close(law.variance, _t(variance), rtol=1e-3, atol=0.0)


T0 = _t(0.0)
HEAVY = {  # mean, variance
    "exp(Student-t)": (lambda: propagate(ExpTransform(), StudentT(_t(3.0), T0, 1.0)), INF, INF),
    "exp(Laplace)": (lambda: propagate(ExpTransform(), Laplace(T0, 0.5)), 4 / 3, INF),
    "half of a Cauchy": (lambda: truncate(StudentT(_t(1.0), T0, 1.0), low=0.0), INF, INF),
    "half of a t(2)": (lambda: truncate(StudentT(_t(2.0), T0, 1.0), low=0.0), 2**0.5, INF),
    "half of a t(3)": (
        lambda: truncate(StudentT(_t(3.0), T0, 1.0), low=0.0),
        2 * 3**0.5 / math.pi,
        3 - 12 / math.pi**2,
    ),
    "middle of a Cauchy": (
        lambda: truncate(StudentT(_t(1.0), T0, 1.0), low=-1.0, high=1.0),
        0.0,
        4 / math.pi - 1,
    ),
    "Frechet": (lambda: propagate(ExpTransform(), GEV(T0, 1.0, T0)), INF, INF),
    "exp(noisy Student-t)": (
        lambda: propagate(ExpTransform(), convolve(StudentT(_t(3.0), T0, 1.0), Normal(T0, 0.1))),
        INF,
        INF,
    ),
}


@pytest.mark.parametrize("name", HEAVY)
def test_heavy_tails_count_to_the_end_or_are_infinite(name: str) -> None:
    make, mean, variance = HEAVY[name]
    law = make()
    torch.testing.assert_close(law.mean, _t(mean), rtol=2e-4, atol=1e-9)
    torch.testing.assert_close(law.variance, _t(variance), rtol=5e-4, atol=0.0)


def test_the_mean_of_a_tail_that_is_almost_too_heavy() -> None:
    """From the CDF alone, in panels that grow like the distance from the median."""
    loc, scale, alpha = _t(-3.0, 0.0, 20.0), _t(0.5, 1.0, 3.0), _t(-2.0, 0.0, 2.0)
    for law, off in (
        (SkewT(loc, scale, alpha, _t(1.2)), 1e-2),
        (SkewT(loc, scale, alpha, _t(2.5)), 1e-5),
        (GEV(loc, scale, _t(0.7)), 4e-4),
    ):
        mean, _ = _quadrature.moments(law)
        assert float(((mean - law.mean) / scale).abs().max()) < off


def test_a_score_needs_no_moments(monkeypatch) -> None:
    """The mean of a truncated Student-t is an integral, which costs more than the score."""

    def moments(law):
        raise AssertionError("integrated")

    law = truncate(StudentT(torch.full((50,), 3.0, dtype=F64), torch.randn(50), 1.0), low=-1.0)
    want = crps(law, torch.ones(50))
    monkeypatch.setattr(_quadrature, "moments", moments)
    assert crps(law, torch.ones(50)) == want
    interval(law, alpha=0.1)


def test_moments_of_truncated_counts() -> None:
    law = truncate(Poisson(_t(3.0)), low=1.0, high=6.0)
    k = np.arange(1, 7)
    p = stats.poisson(3.0).pmf(k) / stats.poisson(3.0).pmf(k).sum()
    torch.testing.assert_close(law.mean, _t(p @ k))
    torch.testing.assert_close(law.variance, _t(p @ (k - p @ k) ** 2))


def test_moments_of_a_transformed_prediction_have_slopes() -> None:
    loc = _t(0.3).requires_grad_()
    propagate(SigmoidTransform(), Normal(loc, 1.0)).mean.sum().backward()
    slope, step = loc.grad, 1e-4
    ends = [
        float(propagate(SigmoidTransform(), Normal(_t(0.3 + h), 1.0)).mean) for h in (-step, step)
    ]
    torch.testing.assert_close(slope, _t((ends[1] - ends[0]) / (2 * step)), rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("shape", [0.1, 0.3, 0.9])
def test_slopes_of_moments_where_the_density_is_infinite(shape: float, dtype: torch.dtype) -> None:
    """It is so at ``loc``, which moves: the mean moves with it and the spread stays."""
    loc = torch.tensor([-1.0, 0.0, 3.0], dtype=dtype, requires_grad=True)
    scale = torch.tensor([0.5, 1.0, 2.0], dtype=dtype, requires_grad=True)
    law = propagate(AffineTransform(loc, scale), Gamma(torch.full_like(loc, shape), 1.0))
    law = truncate(law, high=loc + 3.0 * scale)
    mean, std = law.mean, law.stddev
    slopes = torch.autograd.grad(mean.sum(), (loc, scale), retain_graph=True)
    slopes += torch.autograd.grad(std.sum(), (loc, scale))
    ones, by_scale = torch.ones_like(loc), (mean - loc) / scale
    for got, want in zip(slopes, (ones, by_scale, 0.0 * ones, std / scale), strict=True):
        torch.testing.assert_close(got, want.detach(), rtol=0, atol=1e-2)


def test_a_vector_after_a_map_and_a_limited_value() -> None:
    vector = propagate(SigmoidTransform(), Independent(Normal(torch.zeros(4, 2), 1.0), 1))
    torch.testing.assert_close(vector.mean, torch.full((4, 2), 0.5))
    assert vector.variance.shape == (4, 2)
    limited = mixture(
        [censor(Normal(torch.zeros(3), 1.0), low=0.0), Normal(torch.zeros(3), 1.0)], torch.zeros(2)
    )
    for law in (limited, limited.components[0], propagate(ExpTransform(), limited)):
        for moment in ("mean", "variance"):
            with pytest.raises(NotImplementedError, match="beyond a limit are not known"):
                getattr(law, moment)
    with pytest.raises(TypeError, match=r"needs the mean of Censored.*quantile\(dist, 0.5\)"):
        center(limited.components[0], "this")


@pytest.mark.parametrize("name", ["nsf", "maf"])
def test_a_flow_over_one_target_has_the_moments_of_its_density(name: str) -> None:
    torch.manual_seed(0)
    flow = FlowDistribution(create_flow_model(1, 2, name).double(), torch.randn(6, 2).double())
    y = torch.linspace(-40.0, 40.0, 200_001, dtype=F64)
    p = flow.log_prob(y.reshape(-1, 1, 1).expand(-1, 6, 1)).exp()
    mean = torch.trapezoid(p * y[:, None], y, dim=0)
    variance = torch.trapezoid(p * (y[:, None] - mean).square(), y, dim=0)
    torch.testing.assert_close(flow.mean, mean[:, None], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(flow.variance, variance[:, None], rtol=1e-3, atol=0.0)
    torch.testing.assert_close(flow.covariance_matrix[:, 0], flow.variance)
    torch.testing.assert_close(marginal(flow, 0).mean, flow.mean[:, 0])
    context = torch.randn(3, 2, dtype=F64, requires_grad=True)
    (slope,) = torch.autograd.grad(FlowDistribution(flow.flow, context).mean.sum(), context)
    assert bool(slope.isfinite().all()) and bool((slope != 0).all())


@torch.no_grad()
def test_a_flow_over_several_targets_has_the_moments_of_draws() -> None:
    torch.manual_seed(0)
    flow = FlowDistribution(create_flow_model(3, 2), torch.randn(40, 2))
    many = flow.sample((20_000,))
    error = (flow.mean - many.mean(0)) / many.std(0)
    assert float(error.square().mean().sqrt()) < 1.3 / math.sqrt(512)
    assert float((flow.variance / many.var(0)).log().abs().mean()) < 0.1
    torch.testing.assert_close(flow.covariance_matrix.diagonal(dim1=1, dim2=2), flow.variance)
    torch.testing.assert_close(as_joint(flow).mean, flow.mean)
    before = torch.get_rng_state()
    again = FlowDistribution(flow.flow, flow.context)  # an equal prediction
    torch.testing.assert_close(again.mean, flow.mean, rtol=0.0, atol=0.0)
    assert torch.equal(before, torch.get_rng_state())
    y = many[0]
    assert float(rmse(flow, y)) == report(flow, y)["rmse"]
    shifted = propagate(AffineTransform(torch.arange(3.0), 2.0), flow)
    torch.testing.assert_close(shifted.mean, torch.arange(3.0) + 2.0 * flow.mean)


def test_moments_of_a_map_of_several_targets() -> None:
    root = torch.tensor([[1.0, 0.0], [0.6, 0.5]], dtype=F64)
    gauss = MultivariateNormal(torch.tensor([[0.2, -0.4]], dtype=F64), scale_tril=root)
    law = propagate(ExpTransform(), gauss)
    half = 0.5 * gauss.variance
    mean = (gauss.mean + half).exp()
    torch.testing.assert_close(law.mean, mean, rtol=1e-6, atol=0.0)
    torch.testing.assert_close(
        law.variance, mean.square() * (2.0 * half).expm1(), rtol=3e-5, atol=0.0
    )
    torch.testing.assert_close(law.covariance_matrix.diagonal(dim1=1, dim2=2), law.variance)
    limited = propagate(
        ExpTransform(), censor(Independent(Normal(torch.zeros(4, 2), 1.0), 1), low=0.0)
    )
    with pytest.raises(NotImplementedError, match="beyond a limit are not known"):
        _ = limited.mean


def test_the_scores_of_points_take_a_transformed_distribution_of_torch() -> None:
    torch.manual_seed(0)
    loc, y = torch.randn(50), torch.randn(50).exp()
    plain = TransformedDistribution(Normal(loc, 0.5), ExpTransform())
    exact = LogNormal(loc, 0.5)
    torch.testing.assert_close(rmse(plain, y), rmse(exact, y), rtol=1e-5, atol=0.0)
    vector = Independent(
        TransformedDistribution(Normal(loc.reshape(25, 2), 0.5), ExpTransform()), 1
    )
    torch.testing.assert_close(rmse(vector, y.reshape(25, 2)), rmse(exact, y), rtol=1e-5, atol=0.0)
    assert report(plain, y)["rmse"] == pytest.approx(report(exact, y)["rmse"], rel=1e-5)


def test_parts_that_have_no_moments_of_their_own() -> None:
    """torch's TransformedDistribution inside the operators, and in the scores of moments."""
    torch.manual_seed(0)
    loc, y = torch.randn(50, 1), torch.randn(50, 1).exp()
    other = Normal(loc, 1.0)
    inside = (
        lambda law: mixture([law, other]),
        lambda law: mixture(law, dim=0),
        lambda law: convolve(law, Normal(0.0, 0.3)),
        lambda law: convolve(other, law),
        lambda law: propagate(AffineTransform(1.0, -2.0), law),
        lambda law: marginal(Independent(law, 1), 0),
        lambda law: propagate(torch.square, law),
    )
    laws = TransformedDistribution(Normal(loc, 0.5), ExpTransform()), LogNormal(loc, 0.5)
    for make in inside:
        for got, want in zip(*(mean_and_variance(make(law), "this") for law in laws), strict=True):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    for score in (dawid_sebastiani, reduced_chi2):
        torch.testing.assert_close(score(laws[0], y), score(laws[1], y), rtol=1e-5, atol=0.0)
    parts = [uncertainty_decomposition([law, other]) for law in laws]
    for name, got in parts[0].items():
        torch.testing.assert_close(got, parts[1][name], rtol=1e-5, atol=1e-6)
