"""Families with a formula for each tail: densities, tails and quantiles at any distance from the
centre, in single precision too, where torch's own round, underflow or overflow."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.distributions as D
from scipy import stats

from torchregress.distributions import GEV, AsymmetricLaplace, propagate, tree_map
from torchregress.distributions._support import log_density
from torchregress.distributions._univariate import (
    _cdf,
    _from_normal_scores,
    _log_tail,
    _normal_scores,
    _quantile,
)
from torchregress.metrics import nll

F64 = torch.float64
DTYPES = [torch.float32, F64]


def _t(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=F64)


class _Kumaraswamy:
    """The formulas of a family that scipy does not have."""

    def __init__(self, a: float, b: float) -> None:
        self.a, self.b = a, b

    def logsf(self, x: np.ndarray) -> np.ndarray:
        return self.b * np.log1p(-(x**self.a))

    def logcdf(self, x: np.ndarray) -> np.ndarray:
        return np.log(-np.expm1(self.logsf(x)))

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        rest = (self.b - 1) * np.log1p(-(x**self.a))
        return np.log(self.a * self.b) + (self.a - 1) * np.log(x) + rest


# name: (distribution, the same in scipy, values near and far from its centre)
CASES = {
    "Normal": (D.Normal(_t(0.3), _t(1.2)), stats.norm(0.3, 1.2), (-30, -5, 0.4, 9, 30)),
    "StudentT": (D.StudentT(_t(4.0), _t(0.3)), stats.t(4.0, 0.3), (-1e6, -5, 0.4, 100, 1e6)),
    "Laplace": (D.Laplace(_t(0.3), _t(1.2)), stats.laplace(0.3, 1.2), (-300, -5, 0.4, 40, 300)),
    "Cauchy": (D.Cauchy(_t(0.3), _t(1.2)), stats.cauchy(0.3, 1.2), (-1e12, -5, 0.4, 1e6, 1e12)),
    "Gumbel": (D.Gumbel(_t(0.3), _t(1.2)), stats.gumbel_r(0.3, 1.2), (-4, -2, 0.4, 20, 90)),
    "Exponential": (D.Exponential(_t(1.0)), stats.expon(), (1e-20, 1e-6, 0.3, 40, 300)),
    "HalfNormal": (D.HalfNormal(_t(1.0)), stats.halfnorm(), (1e-20, 1e-6, 0.3, 9, 30)),
    "HalfCauchy": (D.HalfCauchy(_t(1.0)), stats.halfcauchy(), (1e-20, 1e-6, 0.3, 1e6, 1e12)),
    "Weibull": (
        D.Weibull(_t(1.0), _t(10.0)),
        stats.weibull_min(10.0),
        (1e-6, 1e-2, 0.9, 1.5, 1.6),
    ),
    "Kumaraswamy": (
        D.Kumaraswamy(_t(2.0), _t(5.0)),
        _Kumaraswamy(2.0, 5.0),
        (1e-4, 1e-2, 0.4, 0.99, 1 - 2.0**-20),
    ),
    "GEV": (GEV(_t(0.3), _t(1.2), _t(0.2)), stats.genextreme(-0.2, 0.3, 1.2), (-4, -2, 1, 90, 1e5)),
    "GeneralizedPareto": (
        D.GeneralizedPareto(_t(0.0), _t(1.2), _t(0.2)),
        stats.genpareto(0.2, 0.0, 1.2),
        (1e-20, 1e-6, 0.3, 90, 1e5),
    ),
    "AsymmetricLaplace": (
        AsymmetricLaplace(_t(0.3), _t(1.2), _t(1.7)),
        stats.laplace_asymmetric(1.0 / 1.7, 0.3, 1.2 / math.sqrt(2.0)),
        (-90, -5, 0.4, 40, 200),
    ),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CASES)
def test_densities_and_tails_at_any_distance(name: str, dtype: torch.dtype) -> None:
    dist, ref, x = CASES[name]
    dist = tree_map(lambda p: p.to(dtype, copy=True).requires_grad_(), dist)
    y = _t(*x).to(dtype).requires_grad_()
    parameters = [y, *(getattr(dist, n) for n in type(dist).arg_constraints if n != "logits")]
    rtol = 1e-9 if dtype == F64 else 1e-5
    for got, want in (
        (log_density(dist, y), ref.logpdf),
        (_log_tail(dist, y, False), ref.logcdf),
        (_log_tail(dist, y, True), ref.logsf),
    ):
        want = torch.as_tensor(want(y.detach().double().numpy()))
        torch.testing.assert_close(got.double(), want, rtol=rtol, atol=rtol)
        for slope in torch.autograd.grad(got.sum(), parameters, retain_graph=True):
            assert slope.isfinite().all()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CASES)
def test_quantiles_leave_out_the_probability_they_are_asked_for(
    name: str, dtype: torch.dtype
) -> None:
    dist, ref, _ = CASES[name]
    dist = tree_map(lambda p: p.to(dtype), dist)
    level = _t(0.3, 1e-2, 1e-6, 1e-12, 1e-20, 1e-30).to(dtype)
    want = level.double().log()
    for upper, tail in ((False, ref.logcdf), (True, ref.logsf)):
        x = _quantile(dist, level, torch.full_like(level, upper, dtype=torch.bool))
        if name == "Kumaraswamy" and upper:  # values above 1 - 1e-7 round to 1
            x, want = x[:2], want[:2]
        got = torch.as_tensor(tail(x.double().numpy()))
        torch.testing.assert_close(got, want, rtol=1e-9 if dtype == F64 else 2e-5, atol=0)


@pytest.mark.parametrize("name", CASES)
def test_a_decreasing_map_exchanges_the_tails(name: str) -> None:
    dist, _, x = CASES[name]
    dist, y = tree_map(torch.Tensor.float, dist), torch.tensor(x)
    mirrored = D.TransformedDistribution(dist, D.AffineTransform(0.0, torch.tensor([-2.0])))
    level = torch.tensor([1e-12, 0.2])
    for upper in (False, True):
        got = _log_tail(mirrored, -2.0 * y, upper)
        torch.testing.assert_close(got, _log_tail(dist, y, not upper), rtol=1e-6, atol=1e-6)
        ends = [torch.full((2,), side) for side in (upper, not upper)]
        got = _quantile(mirrored, level, ends[0])
        torch.testing.assert_close(got, -2.0 * _quantile(dist, level, ends[1]))


@pytest.mark.parametrize("dtype", DTYPES)
def test_generalized_pareto_with_and_without_an_end(dtype: torch.dtype) -> None:
    """Shapes of a bounded, a uniform and an exponential one; torch's own take single precision."""
    for shape, y in ((-0.3, _t(1e-6, 0.4, 6.0)), (-1.0, _t(0.4, 1.9, 2.0)), (0.0, _t(0.4, 9.0))):
        parameters = [_t(v).to(dtype).expand(len(y)) for v in (0.0, 2.0, shape)]
        dist, ref = D.GeneralizedPareto(*parameters), stats.genpareto(shape, 0.0, 2.0)
        y = y.to(dtype)
        at = y.double().numpy()
        for got, want in (
            (log_density(dist, y), ref.logpdf(at)),
            (_log_tail(dist, y, False), ref.logcdf(at)),
            (_quantile(dist, _t(0.3).to(dtype)), ref.ppf(0.3)),
        ):
            np.testing.assert_allclose(got, want, rtol=1e-9 if dtype == F64 else 2e-6, atol=1e-6)
        moved = propagate(D.AffineTransform(5.0, 3.0), dist)
        torch.testing.assert_close(nll(moved, 5.0 + 3.0 * y), nll(dist, y) + math.log(3.0))


def test_maps_with_a_sign_for_every_row_and_maps_of_maps() -> None:
    df, y = torch.tensor(3.0, dtype=F64), _t(-30.0, 0.7, 2.0, 1e-4)
    scale = _t(2.0, -2.0, -0.5, 3.0)
    dist = D.TransformedDistribution(D.Gumbel(0.0 * scale, 1.0), D.AffineTransform(1.0, scale))
    z = ((y - 1.0) / scale).numpy()
    up = (scale > 0).numpy()
    want = np.where(up, stats.gumbel_r.logcdf(z), stats.gumbel_r.logsf(z))
    np.testing.assert_allclose(_log_tail(dist, y, False), want, rtol=1e-12)
    np.testing.assert_allclose(
        _quantile(dist, _t(1e-3) + 0.0 * scale),
        1.0 + scale.numpy() * np.where(up, stats.gumbel_r.ppf(1e-3), stats.gumbel_r.isf(1e-3)),
    )
    # 1 / (1 + exp(-(2 - T))) for a Student-t T: increasing, decreasing, increasing.
    maps = [D.AffineTransform(2.0, -1.0), D.SigmoidTransform()]
    dist = D.TransformedDistribution(D.StudentT(df), maps)
    y = _t(1e-3, 0.4, 0.999)
    t = (2.0 - y.logit()).numpy()
    np.testing.assert_allclose(_cdf(dist, y), stats.t.sf(t, 3.0), rtol=1e-12)
    np.testing.assert_allclose(_normal_scores(dist, y), stats.norm.isf(stats.t.cdf(t, 3.0)))
    np.testing.assert_allclose(_from_normal_scores(dist, _normal_scores(dist, y)), y, rtol=1e-9)
    assert _cdf(dist, _t(-0.5, 7.0)).tolist() == [0.0, 1.0]


def test_counts_in_other_units() -> None:
    dist = propagate(D.AffineTransform(3.0, 0.5), D.Poisson(_t(4.0)))
    k = torch.arange(12.0, dtype=F64)
    cdf = _cdf(dist, 3.0 + 0.5 * k)
    torch.testing.assert_close(cdf, torch.as_tensor(stats.poisson.cdf(k, 4.0)))
    assert torch.equal(_cdf(dist, 3.2 + 0.5 * k), cdf)  # between two of its values
    assert torch.equal(_quantile(dist, cdf), 3.0 + 0.5 * k)


def test_the_shape_of_a_gev_learns_from_zero() -> None:
    """A network whose last layer starts at zero predicts the shape 0, a Gumbel."""
    z = torch.linspace(-2.0, 6.0, 9, dtype=F64)
    shape = torch.zeros(9, dtype=F64, requires_grad=True)
    log_f = GEV(0.0 * z, 1.0, shape).log_prob(z)
    torch.testing.assert_close(log_f, D.Gumbel(0.0 * z, 1.0).log_prob(z))
    (slope,) = torch.autograd.grad(log_f.sum(), shape)
    h = 1e-5
    up, down = (torch.as_tensor(stats.genextreme.logpdf(z, -s)) for s in (h, -h))
    torch.testing.assert_close(slope, (up - down) / (2 * h), rtol=1e-6, atol=1e-6)
    # Its mean, a difference of two numbers near 1 / shape, in single precision.
    shape = torch.tensor([-0.3, -1e-3, -1e-5, 1e-7, 1e-4, 0.4])
    want = torch.as_tensor(stats.genextreme.mean(-shape.double()))
    torch.testing.assert_close(GEV(0 * shape, 1.0, shape).mean.double(), want, rtol=1e-6, atol=0)
