"""The scalar families torch does not have, against scipy and against their own CDFs."""

from __future__ import annotations

import math

import mpmath
import numpy as np
import pytest
import torch
from scipy import integrate, stats

from torchregress.distributions import (
    GEV,
    AsymmetricLaplace,
    JohnsonSU,
    SinhArcsinh,
    SkewNormal,
    SkewT,
    ZeroInflatedPoisson,
    interval,
    tree_map,
)
from torchregress.distributions._univariate import (
    _from_normal_scores,
    _normal_scores,
    _quantile,
)

F64 = torch.float64


def _t(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=F64)


SQRT2 = math.sqrt(2.0)
CONTINUOUS = {
    "SkewNormal": (SkewNormal(_t(0.3), _t(1.2), _t(-2.0)), stats.skewnorm(-2.0, 0.3, 1.2)),
    "JohnsonSU": (
        JohnsonSU(_t(0.3), _t(1.2), _t(-0.7), _t(1.5)),
        stats.johnsonsu(-0.7, 1.5, 0.3, 1.2),
    ),
    "GEV": (GEV(_t(0.3), _t(1.2), _t(0.2)), stats.genextreme(-0.2, 0.3, 1.2)),
    "GEV_bounded": (GEV(_t(0.3), _t(1.2), _t(-0.4)), stats.genextreme(0.4, 0.3, 1.2)),
    "Gumbel": (GEV(_t(0.3), _t(1.2), _t(0.0)), stats.gumbel_r(0.3, 1.2)),
    "AsymmetricLaplace": (
        AsymmetricLaplace(_t(0.3), _t(1.2), _t(1.7)),
        stats.laplace_asymmetric(1.0 / 1.7, 0.3, 1.2 / SQRT2),
    ),
    "SinhArcsinh": (SinhArcsinh(_t(0.3), _t(1.2), _t(0.4), _t(1.3)), None),
    "SkewT": (SkewT(_t(0.3), _t(1.2), _t(2.0), _t(6.0)), None),
}


@pytest.mark.parametrize("name", [n for n, (_, ref) in CONTINUOUS.items() if ref is not None])
def test_scipy_agrees(name) -> None:
    dist, ref = CONTINUOUS[name]
    y = np.linspace(-6.0, 6.0, 61)
    want = torch.from_numpy(ref.logpdf(y))
    torch.testing.assert_close(dist.log_prob(torch.from_numpy(y)), want, rtol=1e-9, atol=1e-9)
    assert dist.mean.item() == pytest.approx(ref.mean(), rel=1e-9)
    if name in ("SkewNormal", "JohnsonSU", "AsymmetricLaplace"):
        assert dist.variance.item() == pytest.approx(ref.var(), rel=1e-7)
    cdf = dist.cdf(torch.from_numpy(y))
    torch.testing.assert_close(cdf, torch.from_numpy(ref.cdf(y)), rtol=1e-9, atol=1e-11)
    for alpha in (0.02, 0.5):
        low, high = interval(dist, alpha=alpha)
        assert low.item() == pytest.approx(ref.ppf(alpha / 2), abs=1e-8)
        assert high.item() == pytest.approx(ref.ppf(1 - alpha / 2), abs=1e-8)


@pytest.mark.parametrize("name", CONTINUOUS)
def test_density_mass_mean_and_draws(name) -> None:
    dist, _ = CONTINUOUS[name]

    def density(y: float) -> float:
        return dist.log_prob(_t(y)).exp().item()

    low, high = (-math.inf, math.inf) if name != "GEV_bounded" else (-math.inf, 0.3 + 1.2 / 0.4)
    assert integrate.quad(density, low, high, limit=200)[0] == pytest.approx(1.0, abs=1e-6)
    mean = integrate.quad(lambda y: y * density(y), low, high, limit=200)[0]
    if name != "SinhArcsinh":  # its mean has no closed form
        assert dist.mean.item() == pytest.approx(mean, abs=1e-5)
    torch.manual_seed(0)
    draws = dist.sample((20_000,))
    below = integrate.quad(density, low, 0.7, limit=200)[0]
    assert (draws <= 0.7).double().mean().item() == pytest.approx(below, abs=0.012)
    assert draws.mean().item() == pytest.approx(mean, abs=0.05)


@pytest.mark.parametrize("name", CONTINUOUS)
def test_cdf_quantiles_and_density_belong_together(name) -> None:
    dist, _ = CONTINUOUS[name]
    p = torch.linspace(0.02, 0.98, 25, dtype=F64)
    y = _quantile(dist, p).detach().requires_grad_()
    torch.testing.assert_close(dist.cdf(y), p, rtol=1e-9, atol=1e-9)
    (slope,) = torch.autograd.grad(dist.cdf(y).sum(), y)
    torch.testing.assert_close(slope, dist.log_prob(y).exp().detach(), rtol=1e-6, atol=1e-8)


def _skew_log_tails(z: float, alpha: float, df: float) -> tuple[float, float]:
    """log P(Z < z) and log P(Z > z) of a skew-normal (df = inf) or skew-t, by 20-digit
    quadrature."""
    z, a, nu = mpmath.mpf(z), mpmath.mpf(alpha), mpmath.mpf(df)

    def density(t: mpmath.mpf) -> mpmath.mpf:
        if math.isinf(df):
            return 2 * mpmath.npdf(t) * mpmath.ncdf(a * t)
        w = a * t * mpmath.sqrt((nu + 1) / (nu + t * t))
        x = (nu + 1) / (nu + 1 + w * w)
        half = mpmath.betainc((nu + 1) / 2, 0.5, 0, x, regularized=True) / 2
        c = mpmath.gamma((nu + 1) / 2) / (mpmath.sqrt(nu * mpmath.pi) * mpmath.gamma(nu / 2))
        return 2 * c * (1 + t * t / nu) ** (-(nu + 1) / 2) * (half if w < 0 else 1 - half)

    with mpmath.workdps(20):
        scale = 1 / ((1 + abs(z)) * (1 + a * a))  # of a tail that the skew cuts short
        steps = [k * scale for k in (1, 5, 30, 200) if k * scale < 1] + [1, 5]
        cuts = sorted({z, mpmath.mpf(0), *(z + s for s in steps), *(z - s for s in steps)})
        low = mpmath.quad(density, [-mpmath.inf, *(c for c in cuts if c <= z)])
        high = mpmath.quad(density, [*(c for c in cuts if c >= z), mpmath.inf])
        return float(mpmath.log(low)), float(mpmath.log(high))


@pytest.mark.parametrize(
    "alpha, df", [(-3.0, math.inf), (40.0, math.inf), (0.5, 0.7), (-3.0, 4.0), (30.0, 5.0)]
)
def test_both_tails_of_the_skewed_families_are_accurate(alpha, df) -> None:
    dist = SkewNormal(_t(0.0), _t(1.0), _t(alpha))
    if math.isfinite(df):
        dist = SkewT(_t(0.0), _t(1.0), _t(alpha), _t(df))
    single = tree_map(lambda v: v.float(), dist)
    for z in (-6.0, -0.5, 0.0, 1e-3, 5.0):
        for upper, want in zip((False, True), _skew_log_tails(z, alpha, df), strict=True):
            assert dist._log_tail(_t(z), upper).item() == pytest.approx(want, rel=1e-9, abs=1e-12)
            got = single._log_tail(_t(z).float(), upper).item()
            assert got == pytest.approx(want, rel=2e-6, abs=2e-5)


def test_derivatives_of_the_skewed_tails() -> None:
    """Also the second ones, and those of ``torch.func``."""
    z = torch.tensor([-6.0, -1.3, -0.4, 0.3, 2.1, 5.0], dtype=F64)
    alpha = torch.tensor([3.0, -2.0, 0.0, 0.7, -5.0, 1.0], dtype=F64)
    df = torch.tensor([1.3, 2.0, 30.0, 4.0, 2.7, 9.0], dtype=F64)
    zero, one = torch.zeros(6, dtype=F64), torch.ones(6, dtype=F64)
    for args in ((z, alpha), (z, alpha, df)):
        for upper in (False, True):

            def tail(z: torch.Tensor, alpha: torch.Tensor, *df: torch.Tensor) -> torch.Tensor:
                law = SkewT if df else SkewNormal
                return law(zero, one, alpha, *df, validate_args=False)._log_tail(z, upper)

            leaves = [t.clone().requires_grad_() for t in args]
            assert torch.autograd.gradcheck(tail, leaves)
            assert torch.autograd.gradgradcheck(tail, leaves, atol=1e-4)
            slopes = torch.autograd.grad(tail(*leaves).sum(), leaves)
            plain = torch.func.grad(lambda *a: tail(*a).sum(), argnums=tuple(range(len(args))))
            for got, want in zip(slopes, plain(*args), strict=True):
                torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-12)


def test_moments_of_a_skew_t_without_finite_ones() -> None:
    df = torch.tensor([0.8, 1.0, 1.5, 2.0, 2.5, 5.0], dtype=torch.float64)
    for alpha in (0.0, 1.0, -3.0):
        law, sym = SkewT(_t(0.3), _t(1.2), _t(alpha), df), torch.distributions.StudentT(df)
        assert torch.equal(law.mean.isnan(), sym.mean.isnan())
        assert torch.equal(law.variance.isnan(), sym.variance.isnan())
        assert torch.equal(law.variance.isinf(), sym.variance.isinf())


@pytest.mark.parametrize("name", ["JohnsonSU", "SinhArcsinh", "SkewNormal", "SkewT"])
def test_quantiles_far_in_both_tails(name: str) -> None:
    """The CDF rounds to 1 at a normal score of 9, the score itself does not."""
    dist, _ = CONTINUOUS[name]
    z = torch.tensor([-20.0, -9.0, 9.0, 20.0], dtype=F64)
    torch.testing.assert_close(_normal_scores(dist, _from_normal_scores(dist, z)), z)


def test_limits_are_the_simpler_families() -> None:
    y = torch.linspace(-4, 4, 17, dtype=F64)
    normal = torch.distributions.Normal(_t(0.3), _t(1.2)).log_prob(y)
    torch.testing.assert_close(SkewNormal(_t(0.3), _t(1.2), _t(0.0)).log_prob(y), normal)
    torch.testing.assert_close(SinhArcsinh(_t(0.3), _t(1.2), _t(0.0), _t(1.0)).log_prob(y), normal)
    student = torch.distributions.StudentT(_t(5.0), _t(0.3), _t(1.2)).log_prob(y)
    torch.testing.assert_close(SkewT(_t(0.3), _t(1.2), _t(0.0), _t(5.0)).log_prob(y), student)
    single = [torch.tensor(v) for v in (0.3, 1.2, 2.0)]
    skew, many = SkewNormal(*single), SkewT(*single, torch.tensor(1e8))  # in single precision
    torch.testing.assert_close(many.mean, skew.mean, rtol=1e-6, atol=0.0)
    torch.testing.assert_close(many.log_prob(y.float()), skew.log_prob(y.float()))
    laplace = torch.distributions.Laplace(_t(0.3), _t(1.2 / SQRT2)).log_prob(y)
    torch.testing.assert_close(AsymmetricLaplace(_t(0.3), _t(1.2), _t(1.0)).log_prob(y), laplace)
    # The shape of a GEV may cross zero without a jump.
    near = [GEV(_t(0.3), _t(1.2), _t(s)).log_prob(y) for s in (-1.1e-6, 0.9e-6, 1.1e-6)]
    torch.testing.assert_close(near[0], near[1], rtol=0, atol=1e-3)
    torch.testing.assert_close(near[2], near[1], rtol=0, atol=1e-3)


def test_gev_outside_its_support() -> None:
    """For a shape of 0.5 the support starts at loc - scale / 0.5."""
    dist = GEV(torch.zeros(2), torch.ones(2), torch.tensor([0.5, -0.5]))
    y = torch.tensor([-3.0, 3.0])
    assert (dist.log_prob(y) == -math.inf).all()
    assert dist.cdf(y).tolist() == [0.0, 1.0]
    shape = torch.tensor([0.5, -0.5, 0.0], requires_grad=True)
    GEV(torch.zeros(3), 1.0, shape).log_prob(torch.tensor([1.0, 1.0, 1.0])).sum().backward()
    assert shape.grad.isfinite().all()


def test_zero_inflated_poisson() -> None:
    dist = ZeroInflatedPoisson(_t(2.5), _t(-0.8))
    gate = 1 / (1 + math.exp(0.8))
    k = torch.arange(40, dtype=F64)
    want = (1 - gate) * stats.poisson(2.5).pmf(k.numpy())
    want[0] += gate
    torch.testing.assert_close(dist.log_prob(k).exp(), torch.from_numpy(want))
    assert dist.mean.item() == pytest.approx((k.numpy() * want).sum())
    assert dist.variance.item() == pytest.approx(
        (k.numpy() ** 2 * want).sum() - dist.mean.item() ** 2
    )
    torch.manual_seed(0)
    draws = dist.sample((20_000,))
    assert (draws == 0).double().mean().item() == pytest.approx(want[0], abs=0.012)
    with pytest.raises(NotImplementedError):
        dist.rsample()


@pytest.mark.parametrize("name", CONTINUOUS)
def test_batches_expand_and_validate(name) -> None:
    dist, _ = CONTINUOUS[name]
    wide = dist.expand((3, 2))
    assert wide.batch_shape == (3, 2) and wide.sample((5,)).shape == (5, 3, 2)
    torch.testing.assert_close(wide.log_prob(_t(0.5)), dist.log_prob(_t(0.5)).expand(3, 2))
    broken = {n: getattr(dist, n) for n in dist.arg_constraints} | {"scale": _t(-1.0)}
    with pytest.raises(ValueError, match="scale"):
        type(dist)(**broken, validate_args=True)
