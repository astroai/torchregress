"""The operators: mixture, convolve, censor, truncate and marginal.

Closed forms are checked against the generic path or scipy, the wrappers
against Monte Carlo, and the censored and truncated Normal CRPS against
scoringrules.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import scoringrules as sr
import torch
import torch.distributions as D
import torch.utils._pytree as pytree
from scipy import special, stats
from torch.func import vmap

import torchregress.metrics as M
from torchregress.distributions import (
    AsymmetricLaplace,
    Empirical,
    Histogram,
    QuantileDistribution,
    SinhArcsinh,
    SkewNormal,
    StudentTMixture,
    censor,
    contains,
    convolve,
    interval,
    marginal,
    mixture,
    propagate,
    quantile,
    tree_map,
    truncate,
)
from torchregress.distributions._affine import AffineTransformed
from torchregress.distributions._support import log_density
from torchregress.distributions.operators import Censored, Convolved, Mixture, Truncated

F64 = torch.float64


def _g(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _r(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=_g(seed), dtype=F64)


def _pos(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.rand(*shape, generator=_g(seed), dtype=F64) + 0.5


def _tril(*batch: int, p: int = 3, seed: int = 0) -> torch.Tensor:
    a = _r(*batch, p, p, seed=seed)
    return torch.linalg.cholesky(a @ a.transpose(-1, -2) + p * torch.eye(p, dtype=F64))


# --------------------------------------------------------------------- mixture


def test_mixture_of_one_family_is_mixture_same_family() -> None:
    comps = [D.Normal(_r(4, seed=i), _pos(4, seed=i)) for i in range(3)]
    logits = _r(3, seed=9)
    mix = mixture(comps, logits)
    assert isinstance(mix, D.MixtureSameFamily) and mix.batch_shape == (4,)
    y = _r(4, seed=5)
    expected = torch.logsumexp(
        torch.stack([c.log_prob(y) for c in comps], -1) + logits.log_softmax(-1), -1
    )
    torch.testing.assert_close(mix.log_prob(y), expected)
    torch.manual_seed(0)
    assert mix.sample((7,)).shape == (7, 4)  # shared weights are expanded, so sampling works


def test_mixture_along_a_member_axis() -> None:
    members = D.Normal(_r(5, 3), _pos(5, 3))  # 5 members, 3 rows
    mix = mixture(members, dim=0)
    assert mix.batch_shape == (3,)
    y = _r(3, seed=4)
    expected = torch.logsumexp(members.log_prob(y), 0) - math.log(5)
    torch.testing.assert_close(mix.log_prob(y), expected)
    with pytest.raises(ValueError, match="dim="):
        mixture(members)


def test_mixture_of_mixed_families_against_monte_carlo() -> None:
    comps = [D.Normal(_r(3), _pos(3)), D.StudentT(4.0 + _pos(3), _r(3, seed=1), _pos(3, seed=1))]
    comps.append(D.Laplace(_r(3, seed=2), _pos(3, seed=2)))
    logits = torch.tensor([0.2, -0.3, 0.1], dtype=F64)
    mix = mixture(comps, logits)
    assert isinstance(mix, Mixture)
    torch.manual_seed(0)
    draws = mix.sample((200_000,))
    assert draws.shape == (200_000, 3)
    y = torch.tensor([0.1, -0.4, 0.7], dtype=F64)
    torch.testing.assert_close(mix.cdf(y), (draws <= y).to(F64).mean(0), atol=4e-3, rtol=0)
    torch.testing.assert_close(mix.mean, draws.mean(0), atol=2e-2, rtol=0)
    torch.testing.assert_close(mix.variance, draws.var(0), atol=5e-2, rtol=2e-2)
    q = torch.tensor([0.1, 0.5, 0.9], dtype=F64)
    torch.testing.assert_close(mix.cdf(mix.icdf(q)), q, atol=1e-6, rtol=0)
    # The density integrates to one.
    grid = torch.linspace(-40, 40, 40_001, dtype=F64).unsqueeze(-1)
    mass = torch.trapezoid(mix.log_prob(grid).exp(), grid.squeeze(-1), dim=0)
    torch.testing.assert_close(mass, torch.ones(3, dtype=F64), atol=2e-3, rtol=0)


def test_mixture_of_vector_events() -> None:
    a = D.MultivariateNormal(_r(4, 3), scale_tril=_tril(4))
    b = D.Independent(D.Laplace(_r(4, 3, seed=1), _pos(4, 3)), 1)
    mix = mixture([a, b])
    assert isinstance(mix, Mixture) and mix.event_shape == (3,)
    torch.manual_seed(0)
    draws = mix.sample((100_000,))
    assert draws.shape == (100_000, 4, 3)
    torch.testing.assert_close(mix.mean, draws.mean(0), atol=3e-2, rtol=0)


@pytest.mark.parametrize("law", [D.Normal, D.Laplace])
@pytest.mark.parametrize("operator", [convolve, lambda d, e: mixture([d, e])])
def test_a_law_of_plain_numbers_takes_the_dtype_of_the_other(operator, law) -> None:
    """``Normal(0.0, 0.5)`` is in single precision, in which 1e4 + 1e-4 is 1e4."""
    x = D.Laplace(1e4 + _r(20, seed=8), 1.0)
    y = x.loc + _r(20, seed=9)
    exact = law(torch.zeros((), dtype=F64), torch.full((), 0.5, dtype=F64))
    got, want = operator(x, law(0.0, 0.5)), operator(x, exact)
    for f in ("log_prob", "cdf"):
        torch.testing.assert_close(getattr(got, f)(y), getattr(want, f)(y), rtol=0.0, atol=0.0)
    assert operator(law(0.0, 0.5), D.Laplace(0.0, 1.0)).mean.dtype == torch.float32


def test_mixture_wrapper_is_a_pytree() -> None:
    mix = mixture([D.Normal(_r(4), _pos(4)), D.StudentT(5.0 + _pos(4), _r(4), _pos(4))])
    y = _r(4, seed=3)
    rows = tree_map(lambda t: t[1:3], mix)
    torch.testing.assert_close(rows.log_prob(y[1:3]), mix.log_prob(y)[1:3])
    stacked = tree_map(lambda *t: torch.stack(t), mix, mix)
    out = vmap(lambda m: m.log_prob(y))(stacked)
    torch.testing.assert_close(out, torch.stack([mix.log_prob(y)] * 2))


# -------------------------------------------------------------------- convolve


def test_convolve_closed_forms_match_quadrature() -> None:
    d, e = D.Normal(_r(5), _pos(5)), D.Normal(0.1 * _r(5, seed=1), _pos(5, seed=1))
    exact = convolve(d, e)
    assert isinstance(exact, D.Normal)
    generic = Convolved(d, e)
    y = _r(5, seed=2)
    torch.testing.assert_close(exact.log_prob(y), generic.log_prob(y), atol=1e-5, rtol=0)
    torch.testing.assert_close(exact.cdf(y), generic.cdf(y), atol=1e-6, rtol=0)


def test_convolve_gaussian_vectors() -> None:
    mvn = D.MultivariateNormal(_r(4, 3), scale_tril=_tril(4))
    noise_mvn = D.MultivariateNormal(torch.zeros(3, dtype=F64), scale_tril=_tril(seed=1))
    out = convolve(mvn, noise_mvn)
    assert isinstance(out, D.MultivariateNormal)
    torch.testing.assert_close(
        out.covariance_matrix, mvn.covariance_matrix + noise_mvn.covariance_matrix
    )
    sigma = _pos(4, 3, seed=2)
    diag = D.Independent(D.Normal(torch.zeros(4, 3, dtype=F64), sigma), 1)
    out = convolve(mvn, diag)
    torch.testing.assert_close(
        out.covariance_matrix,
        mvn.covariance_matrix + torch.diag_embed(sigma.square()).to(device=sigma.device, dtype=F64),
    )
    lowrank = D.LowRankMultivariateNormal(_r(4, 3), _r(4, 3, 2), _pos(4, 3))
    out = convolve(lowrank, diag)
    assert isinstance(out, D.LowRankMultivariateNormal)
    torch.testing.assert_close(
        out.covariance_matrix,
        lowrank.covariance_matrix
        + torch.diag_embed(sigma.square()).to(device=sigma.device, dtype=F64),
    )
    both = convolve(D.Independent(D.Normal(_r(4, 3), _pos(4, 3)), 1), diag)
    assert isinstance(both, D.Independent) and isinstance(both.base_dist, D.Normal)
    shared = D.LowRankMultivariateNormal(_r(3), _r(3, 1, seed=5), _pos(3))  # for every row
    for d, family in ((lowrank, D.LowRankMultivariateNormal), (mvn, D.MultivariateNormal)):
        for out in (convolve(d, shared), convolve(shared, d)):
            assert isinstance(out, family) and out.batch_shape == (4,)
            torch.testing.assert_close(
                out.covariance_matrix, d.covariance_matrix + shared.covariance_matrix
            )


@pytest.mark.parametrize("model", ["low_rank", "diagonal"])
def test_known_noise_covariance_per_row_with_missing_targets(model: str) -> None:
    """A model covariance plus a known one per row, scored on the observed targets."""
    n, d = 6, 4
    mean, y, noise = _r(n, d), _r(n, d, seed=1), _tril(n, p=d, seed=2)
    if model == "low_rank":
        pred = D.LowRankMultivariateNormal(mean, _r(n, d, 2, seed=3), _pos(n, d))
        cov = pred.covariance_matrix
    else:
        pred = D.Independent(D.Normal(mean, _pos(n, d)), 1)
        cov = torch.diag_embed(pred.variance)
    observed = convolve(pred, D.MultivariateNormal(torch.zeros(d, dtype=F64), scale_tril=noise))
    total, seen = (cov + noise @ noise.mT).numpy(), _r(n, d, seed=4) > -0.5
    seen[0] = True
    want = [
        -stats.multivariate_normal(mean[i, m].numpy(), total[i][np.ix_(m, m)]).logpdf(y[i, m])
        for i, m in enumerate(seen.numpy())
    ]
    got = M.nll(observed, torch.where(seen, y, math.nan), mask=seen, reduction="none")
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-10)


def test_convolve_gaussian_mixture_per_row_noise() -> None:
    mix = D.MixtureSameFamily(D.Categorical(logits=_r(6, 3)), D.Normal(_r(6, 3), _pos(6, 3)))
    sigma = _pos(6, seed=4)
    out = convolve(mix, D.Normal(torch.zeros(6, dtype=F64), sigma))
    assert isinstance(out, D.MixtureSameFamily)
    torch.testing.assert_close(
        out.component_distribution.scale,
        torch.sqrt(mix.component_distribution.scale.square() + sigma.unsqueeze(-1).square()),
    )
    y = _r(6, seed=8)
    generic = Convolved(mix, D.Normal(torch.zeros(6, dtype=F64), sigma))
    torch.testing.assert_close(out.log_prob(y), generic.log_prob(y), atol=1e-5, rtol=0)


def test_convolve_quadrature_against_monte_carlo() -> None:
    base = SinhArcsinh(_r(3), _pos(3), _r(3, seed=1), _pos(3, seed=1))
    noise = D.Normal(torch.zeros(3, dtype=F64), 0.5 * _pos(3, seed=2))
    conv = convolve(base, noise)
    assert isinstance(conv, Convolved)
    torch.manual_seed(0)
    draws = conv.sample((400_000,))
    y = torch.tensor([-0.3, 0.2, 0.9], dtype=F64)
    torch.testing.assert_close(conv.cdf(y), (draws <= y).to(F64).mean(0), atol=3e-3, rtol=0)
    grid = torch.linspace(-15, 15, 30_001, dtype=F64).unsqueeze(-1)
    dens = conv.log_prob(grid).exp()
    mass = torch.trapezoid(dens, grid.squeeze(-1), dim=0)
    torch.testing.assert_close(mass, torch.ones(3, dtype=F64), atol=1e-4, rtol=0)
    mean = torch.trapezoid(dens * grid, grid.squeeze(-1), dim=0)
    torch.testing.assert_close(mean, draws.mean(0), atol=1e-2, rtol=0)


_WIDTHS = [0.01, 0.1, 0.5, 2.0, 10.0, 100.0]


@pytest.mark.parametrize("sigma", _WIDTHS)
def test_convolve_follows_the_narrower_law(sigma: float) -> None:
    """Laws with jumps and heavy tails, with noise from much narrower to much wider."""
    z = torch.tensor([-4.0, -2.0, -1.0, -0.3, 0.0, 0.4, 1.0, 2.5, 6.0, 30.0], dtype=F64)
    noise = D.Normal(torch.zeros((), dtype=F64), sigma)
    y = 1.0 + math.hypot(sigma, 1.0) * z
    got = convolve(D.Exponential(torch.ones((), dtype=F64)), noise)
    exact = stats.exponnorm(1.0 / sigma, scale=sigma)
    seen = exact.logpdf(y.numpy()) > -50
    np.testing.assert_allclose(got.log_prob(y)[seen], exact.logpdf(y.numpy())[seen], atol=5e-3)
    np.testing.assert_allclose(got.cdf(y), exact.cdf(y.numpy()), atol=2e-6)

    edges, probs = torch.linspace(-2, 2, 9, dtype=F64), torch.arange(1.0, 9.0, dtype=F64) / 36
    steps = stats.norm.cdf((y.numpy()[:, None] - edges.numpy()) / sigma)
    want = ((steps[:, :-1] - steps[:, 1:]) * probs.numpy() / 0.5).sum(-1)
    got = convolve(Histogram(edges, probs), noise)
    np.testing.assert_allclose(got.log_prob(y).exp(), want, rtol=3e-3, atol=1e-12)

    # Cauchy + Cauchy is a Cauchy: marks and tails of a noise that is not Gaussian.
    base = D.StudentT(torch.ones((), dtype=F64), 1.0, 1.0)
    got = convolve(base, D.StudentT(torch.ones((), dtype=F64), 0.0, sigma))
    exact = stats.cauchy(1.0, 1.0 + sigma)
    np.testing.assert_allclose(got.log_prob(y), exact.logpdf(y.numpy()), atol=2e-2)
    np.testing.assert_allclose(got.cdf(y), exact.cdf(y.numpy()), rtol=2e-4)


def test_a_latent_measured_through_an_exponential() -> None:
    """The recipe of the changelog and of the guide, against a sum over the latent."""
    mean, std = _r(40), 0.1 + 0.5 * _pos(40, seed=1)
    y = (mean + 1.5 * std * _r(40, seed=2)).exp() + 0.2 * _r(40, seed=3)
    law = propagate(D.ExpTransform(), D.Normal(mean, std))
    t = torch.linspace(-9, 9, 20_001, dtype=F64)[:, None]
    inside = D.Normal((mean + std * t).exp(), 0.15).log_prob(y) - 0.5 * t.square()
    want = inside.logsumexp(0) - (-0.5 * t.square()).logsumexp(0)
    got = convolve(law, D.Normal(0.0, 0.15)).log_prob(y)
    torch.testing.assert_close(got, want, atol=2e-3, rtol=0)


def test_convolve_of_two_positive_laws() -> None:
    rate, y = torch.ones((), dtype=F64), torch.tensor([-1.0, 0.0, 0.5, 4.0, 20.0], dtype=F64)
    got = convolve(D.Gamma(2.0 * rate, rate), D.Gamma(3.0 * rate, rate))
    exact = stats.gamma(5.0)
    np.testing.assert_allclose(got.log_prob(y).exp(), exact.pdf(y.numpy()), atol=1e-6)
    np.testing.assert_allclose(got.cdf(y), exact.cdf(y.numpy()), atol=1e-6)


@pytest.mark.parametrize("sigma", [0.05, 1.0, 20.0])
def test_convolve_gradients(sigma: float) -> None:
    """The derivatives of an exponential with Gaussian noise, by both parameters and the value."""
    rate, scale, y = (torch.tensor(v, dtype=F64, requires_grad=True) for v in (1.3, sigma, 0.7))
    convolve(D.Exponential(rate), D.Normal(torch.zeros((), dtype=F64), scale)).log_prob(
        y
    ).backward()

    def exact(r: float, s: float, v: float) -> float:
        return float(stats.exponnorm(1.0 / (r * s), scale=s).logpdf(v))

    at = [1.3, sigma, 0.7]
    for k, p in enumerate((rate, scale, y)):
        h = 1e-5 * at[k]
        up, down = [*at], [*at]
        up[k], down[k] = at[k] + h, at[k] - h
        slope = (exact(*up) - exact(*down)) / (2 * h)
        np.testing.assert_allclose(p.grad, slope, rtol=2e-2, atol=1e-4)


def test_convolve_gradients_where_the_density_jumps() -> None:
    """The quantiles of a prediction move its jumps, and the gradient knows it."""
    levels = torch.tensor([0.1, 0.4, 0.6, 0.9], dtype=F64)
    values = torch.tensor([-1.0, -0.2, 0.4, 1.5], dtype=F64)

    def loss(v: torch.Tensor) -> torch.Tensor:
        noise = D.Normal(torch.zeros((), dtype=F64), 0.3)
        return convolve(QuantileDistribution(levels, v), noise).log_prob(0.35 * values.new_ones(()))

    assert torch.autograd.gradcheck(loss, values.requires_grad_(), eps=1e-5, atol=1e-3)


def test_convolve_gradients_where_a_density_is_zero() -> None:
    """A bin whose probability underflows, or the end of a support, is no NaN."""
    logits = torch.tensor([0.0, -2000.0, 1.0, 0.5], dtype=F64, requires_grad=True)
    noise = D.Normal(torch.zeros((), dtype=F64), 0.3)
    y = torch.tensor([-3.0, 0.5, 1.5, 9.0], dtype=F64)

    def of_bins(raw: torch.Tensor) -> torch.Tensor:
        bins = Histogram(torch.arange(5.0, dtype=F64), raw.softmax(-1))
        return convolve(bins, noise).log_prob(y)

    kept = torch.tensor([True, False, True, True])
    (slope,) = torch.autograd.grad(of_bins(logits).sum(), logits)
    moved = torch.where(kept, logits, -40.0).detach().requires_grad_()  # as empty, but no 0
    (other,) = torch.autograd.grad(of_bins(moved).sum(), moved)
    torch.testing.assert_close(slope[kept], other[kept])
    assert slope[1] == 0

    def of_waits(log_rate: torch.Tensor) -> torch.Tensor:
        return convolve(D.Exponential(log_rate.exp()), noise).cdf(y)

    assert torch.autograd.gradcheck(of_waits, torch.zeros((), dtype=F64, requires_grad=True))

    several = mixture([Histogram(torch.arange(5.0, dtype=F64), logits.softmax(-1))] * 2)
    lp = log_density(several, y)
    assert lp[0] == lp[2] == lp[3] == -math.inf
    assert torch.autograd.grad(lp.exp().sum(), logits)[0].isfinite().all()


def _noisy(ref: Any, sigma: float, y: float) -> tuple[float, float]:
    """Density and CDF at ``y`` of ``ref`` with Gaussian noise, by the substitution ``t = F(x)``,
    which has no infinite density."""
    z, w = np.polynomial.legendre.leggauss(40)
    cuts = np.unique([0.0, 1.0, *ref.cdf(y + sigma * np.linspace(-12, 12, 97))])
    width = np.diff(cuts)[:, None]
    e = (y - ref.ppf(cuts[:-1, None] + width * (0.5 + 0.5 * z))) / sigma
    share = 0.5 * w * width
    return (share * stats.norm.pdf(e) / sigma).sum(), (share * stats.norm.cdf(e)).sum()


_INFINITE = {
    "gamma 0.1": (D.Gamma, (0.1, 1.0), stats.gamma(0.1)),
    "gamma 0.5": (D.Gamma, (0.5, 1.0), stats.gamma(0.5)),
    "weibull 0.3": (D.Weibull, (1.0, 0.3), stats.weibull_min(0.3)),
    "beta 0.3 0.5": (D.Beta, (0.3, 0.5), stats.beta(0.3, 0.5)),
    "beta 2 0.4": (D.Beta, (2.0, 0.4), stats.beta(2.0, 0.4)),
}


@pytest.mark.parametrize("sigma", [1e-3, 0.03, 1.0, 10.0])
@pytest.mark.parametrize("name", _INFINITE)
def test_noise_around_a_density_that_is_infinite_at_a_bound(name: str, sigma: float) -> None:
    family, values, ref = _INFINITE[name]
    y = [-2.0 * sigma, 0.0, 0.4 * sigma, *ref.ppf([0.2, 0.7, 0.99]), ref.ppf(0.99) + 2 * sigma]
    pdf, cdf = np.array([_noisy(ref, sigma, v) for v in y]).T
    base = family(*(torch.full((len(y),), v, dtype=F64) for v in values))
    dist = convolve(base, D.Normal(0.0, sigma))
    np.testing.assert_allclose(dist.log_prob(torch.tensor(y, dtype=F64)), np.log(pdf), atol=2e-3)
    np.testing.assert_allclose(dist.cdf(torch.tensor(y, dtype=F64)), cdf, atol=3e-5)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_the_shape_of_a_noisy_gamma_learns(dtype: torch.dtype) -> None:
    """Against the closed form, a parabolic cylinder function, for a density that is infinite at
    zero."""

    def exact(k: float, rate: float, sigma: float, y: float) -> float:
        b = sigma * rate - y / sigma
        scale = k * math.log(rate * sigma) - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)
        return scale + 0.25 * b * b - 0.5 * (y / sigma) ** 2 + math.log(special.pbdv(-k, b)[0])

    at = [0.3, 1.3, 0.2]
    for y in (-0.3, 0.0, 0.05, 1.0):
        k, rate, sigma = (torch.tensor(v, dtype=dtype, requires_grad=True) for v in at)
        got = convolve(D.Gamma(k, rate), D.Normal(0.0 * sigma, sigma)).log_prob(rate.new_tensor(y))
        assert got.item() == pytest.approx(exact(*at, y), abs=1e-4)
        for i, slope in enumerate(torch.autograd.grad(got, (k, rate, sigma))):
            up, down = ([v * (1 + h * (i == j)) for j, v in enumerate(at)] for h in (1e-5, -1e-5))
            want = (exact(*up, y) - exact(*down, y)) / (2e-5 * at[i])
            assert slope.item() == pytest.approx(want, rel=2e-3, abs=1e-3)


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("sigma", [1e-3, 0.3, 30.0])
def test_noise_around_a_peak_with_a_corner(sigma: float, turned: bool) -> None:
    """The two sides of an asymmetric Laplace with noise are exponentially modified Gaussians."""
    kappa = 1 / 1.7 if turned else 1.7
    base = AsymmetricLaplace(*(torch.tensor(v, dtype=F64) for v in (0.0, 1.2, kappa)))
    if turned:
        base = propagate(D.AffineTransform(0.0, -1.0), base)
    up, down = math.sqrt(2.0) / (1.7 * 1.2), math.sqrt(2.0) * 1.7 / 1.2
    y = np.concatenate([sigma * np.array([-3.0, -0.5, 0.0, 0.2, 2.0]), [-1.5, 0.1, 3.0]])
    sides = [
        stats.exponnorm.logpdf(sign * y, 1.0 / (rate * sigma), scale=sigma) + math.log(share)
        for sign, rate, share in ((1, up, down / (up + down)), (-1, down, up / (up + down)))
    ]
    got = convolve(base, D.Normal(0.0, sigma)).log_prob(torch.from_numpy(y))
    np.testing.assert_allclose(got, np.logaddexp(*sides), atol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("width", [1e-3, 1e-6, 1e-10])
@pytest.mark.parametrize("family", [D.Laplace, D.Gumbel, D.StudentT])
def test_a_law_far_narrower_than_the_other(family, width: float, dtype: torch.dtype) -> None:
    """In single precision ``y - e`` keeps nothing of a law a million times narrower than ``e``."""
    df = (8.0,) if family is D.StudentT else ()
    z = torch.tensor([-6.0, -1.0, 0.0, 0.3, 1.5, 4.0], dtype=dtype)
    at = torch.full((6,), 3.0, dtype=dtype, requires_grad=True)
    narrow, wide = (lambda loc, s: family(*df, loc, s)), (lambda loc: D.Normal(loc, 1.0))
    y = 3.0 + z
    for dist in (
        convolve(narrow(at, width), wide(0.0 * z)),
        convolve(wide(at), narrow(0 * z, width)),
    ):
        log_f = dist.log_prob(y)
        torch.testing.assert_close(log_f, wide(at).log_prob(y), rtol=0, atol=10 * width + 2e-5)
        torch.testing.assert_close(dist.cdf(y), wide(at).cdf(y), rtol=0, atol=width + 2e-6)
        (slope,) = torch.autograd.grad(log_f.sum(), at)
        torch.testing.assert_close(slope, z, rtol=0, atol=10 * width + 2e-4)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("sigma", [1e-3, 0.23, 5.0])
def test_a_target_on_the_edge_of_a_bin(sigma: float, dtype: torch.dtype) -> None:
    """There a node of the noise meets a jump of the prediction."""
    edges, probs = torch.tensor([0.0, 0.5, 1.0, 2.0], dtype=dtype), torch.tensor([0.2, 0.5, 0.3])
    y = edges.clone().requires_grad_()
    bins = Histogram(edges, probs.to(dtype).expand(4, 3))
    z = (y.detach().double()[:, None] - edges.double()) / sigma
    height = probs.double() / edges.double().diff()
    pdf = -(height * torch.special.ndtr(z).diff()).sum(-1)
    slope = -(height * D.Normal(0.0, 1.0).log_prob(z).exp().diff()).sum(-1) / sigma
    log_f = convolve(bins, D.Normal(0.0, sigma)).log_prob(y)
    torch.testing.assert_close(log_f.double(), pdf.log(), rtol=0, atol=1e-5)
    (got,) = torch.autograd.grad(log_f.sum(), y)
    torch.testing.assert_close(sigma * got.double(), sigma * slope / pdf, rtol=0, atol=1e-5)
    # A quantile of the prediction that equals the target.
    levels, values = [0.1, 0.4, 0.6, 0.9], torch.tensor([-1.0, -0.2, 0.4, 1.5], dtype=F64)

    def loss(v: torch.Tensor) -> torch.Tensor:
        noise = D.Normal(0.0, sigma)
        return convolve(QuantileDistribution(levels, v), noise).log_prob(v.new_tensor(0.4))

    want = [(loss(values + h) - loss(values - h)) / 2e-6 for h in 1e-6 * torch.eye(4, dtype=F64)]
    at = values.to(dtype, copy=True).requires_grad_()
    (got,) = torch.autograd.grad(loss(at), at)
    torch.testing.assert_close(sigma * got.double(), sigma * torch.stack(want), rtol=0, atol=1e-4)


@pytest.mark.parametrize("base", [D.StudentT(3.0, _r(3), 1.0), D.Poisson(4.0 * _pos(3))])
def test_a_sum_for_many_values_in_blocks(base: D.Distribution, monkeypatch) -> None:
    law, y = convolve(base, D.Normal(0.0, _pos(3))), 6.0 * _r(50, 3, seed=1)
    calls = (
        law.log_prob,
        law.cdf,
        censor(law, low=-1.0, high=2.0).log_prob,
        truncate(law, 0.0).cdf,
    )
    want = [f(y) for f in calls]
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", 5000)  # a few values at a time
    for f, whole in zip(calls, want, strict=True):
        torch.testing.assert_close(f(y), whole, rtol=1e-12, atol=0)


def test_convolve_keeps_both_tails_of_the_result() -> None:
    """A censored row far out has the log mass of the tail, not the rounding of 1 - F."""
    wide = SkewNormal(torch.zeros(2), torch.full((2,), 0.1), torch.full((2,), 2.0))
    law = convolve(wide, D.Normal(torch.zeros(2), 1.0))
    limit = torch.tensor([-7.0, 7.0])
    got = censor(law, low=limit[:1].expand(2), high=limit[1:].expand(2)).log_prob(limit)
    mean = 0.1 * math.sqrt(2 / math.pi) * 2 / math.sqrt(5)  # its shape does not matter here
    near = [stats.norm.logcdf(-7.0 - mean), stats.norm.logsf(7.0 - mean)]
    np.testing.assert_allclose(got, near, atol=0.3)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("sigma", [1e-3, 0.03, 0.3])
def test_far_tails_with_a_narrow_noise(sigma: float, dtype: torch.dtype) -> None:
    """Laplace + normal: beyond a few ``sigma``, ``F(-y) = 1 - F(y) = exp(sigma^2 / 2 - y) / 2``."""
    y = torch.tensor([3.0, 5.0, 9.0, 15.0, 30.0], dtype=dtype)
    law = convolve(D.Laplace(torch.zeros((), dtype=dtype), 1.0), D.Normal(0.0, sigma))
    want = 0.5 * sigma**2 - y - math.log(2.0)
    torch.testing.assert_close(censor(law, high=y).log_prob(y), want, atol=0, rtol=1e-6)
    torch.testing.assert_close(censor(law, low=-y).log_prob(-y), want, atol=0, rtol=1e-6)
    torch.testing.assert_close(law.icdf(want.exp()), -y, atol=0, rtol=2e-6)


def _cut_peaks(y, w, loc, scale, sigma, low):
    """Log density of a Gaussian mixture above ``low`` plus normal noise, in closed form."""
    variance = scale**2 + sigma**2
    middle = (loc * sigma**2 + y[:, None] * scale**2) / variance
    width = scale * sigma / variance.sqrt()
    each = D.Normal(loc, variance.sqrt()).log_prob(y[:, None])
    each = each + torch.special.log_ndtr((middle - low) / width) + w.log()
    return each.logsumexp(-1) - (w * torch.special.ndtr((loc - low) / scale)).sum().log()


@pytest.mark.parametrize("sigma", [0.1, 1.0, 10.0])
def test_noise_around_peaks_that_lie_apart(sigma: float) -> None:
    w, loc, scale = (torch.tensor(v, dtype=F64) for v in ([0.3, 0.7], [1.0, 30.0], [0.2, 2.0]))
    peaks = D.MixtureSameFamily(D.Categorical(w), D.Normal(loc, scale))
    y = torch.linspace(-1.0, 40.0, 60, dtype=F64)
    noise = D.Normal(torch.zeros_like(y), sigma)
    near = _cut_peaks(y, w, loc, scale, sigma, 0.5) > -20.0
    law = convolve(truncate(peaks.expand(y.shape), low=0.5), noise)
    exact = _cut_peaks(y, w, loc, scale, sigma, 0.5)
    torch.testing.assert_close(law.log_prob(y)[near], exact[near], atol=1e-4, rtol=0)
    log_scale = propagate(
        D.ExpTransform(), D.MixtureSameFamily(peaks.mixture_distribution, D.Normal(loc.log(), 0.1))
    )
    parts = [convolve(D.LogNormal(m.log(), 0.1), D.Normal(0.0, sigma)) for m in loc]
    both = torch.stack([p.log_prob(y) for p in parts], -1)
    exact = (both + w.log()).logsumexp(-1)
    near = exact > -20.0
    found = convolve(log_scale.expand(y.shape), noise).log_prob(y)
    torch.testing.assert_close(found[near], exact[near], atol=1e-6, rtol=0)


def test_noise_can_be_a_mixture() -> None:
    loc, scale, y = _r(5), _pos(5), _r(5, seed=1)
    w = torch.tensor([0.9, 0.1], dtype=F64)
    gross = D.MixtureSameFamily(D.Categorical(w), D.Normal(0.0, torch.tensor([0.3, 5.0]).to(F64)))
    law = convolve(D.Normal(loc, scale), gross)
    assert isinstance(law, D.MixtureSameFamily)
    assert type(law.component_distribution) is D.Normal
    each = [D.Normal(loc, (scale**2 + s**2).sqrt()).log_prob(y).exp() for s in (0.3, 5.0)]
    torch.testing.assert_close(law.log_prob(y).exp(), 0.9 * each[0] + 0.1 * each[1])
    twice = convolve(convolve(D.Normal(loc, scale), gross), gross)
    assert twice.component_distribution.loc.shape == (5, 4)
    torch.testing.assert_close(twice.variance, scale**2 + 2 * gross.variance)
    heavy = convolve(D.StudentT(4.0, loc, scale), gross)
    parts = [convolve(D.StudentT(4.0, loc, scale), D.Normal(0.0, s)) for s in (0.3, 5.0)]
    exact = 0.9 * parts[0].cdf(y) + 0.1 * parts[1].cdf(y)
    torch.testing.assert_close(heavy.cdf(y), exact, atol=1e-6, rtol=0)
    joint = D.MultivariateNormal(_r(3, 2), torch.eye(2, dtype=F64))
    noise = D.MixtureSameFamily(
        D.Categorical(w), D.Independent(D.Normal(torch.zeros(2, 2, dtype=F64), 1.0), 1)
    )
    assert convolve(joint, noise).component_distribution.batch_shape == (3, 2)


def _noisy_bins(y, edges, p, sigma):
    """Density of a histogram plus normal noise."""
    below = torch.special.ndtr((y[:, None] - edges) / sigma)
    return ((below[:, :-1] - below[:, 1:]) * p / edges.diff()).sum(-1)


@pytest.mark.parametrize("sigma", [0.05, 1.0, 10.0])
def test_noise_around_cut_and_rescaled_bins(sigma: float) -> None:
    edges, p = torch.linspace(-2.0, 6.0, 13, dtype=F64), _pos(12) / _pos(12).sum()
    y = torch.linspace(-6.0, 12.0, 41, dtype=F64)
    noise = D.Normal(torch.zeros_like(y), sigma)
    bins = Histogram(edges, p).expand(y.shape)
    mirrored = propagate(D.AffineTransform(9.0, -2.0), bins)
    exact = _noisy_bins(y, (9.0 - 2.0 * edges).flip(0), p.flip(0), sigma)
    torch.testing.assert_close(
        convolve(mirrored, noise).log_prob(y).exp(), exact, atol=1e-6, rtol=0
    )
    low = edges[3] + 0.25
    kept = torch.cat([low[None], edges[4:]])
    mass = torch.cat([p[3:4] * (edges[4] - low) / (edges[4] - edges[3]), p[4:]])
    exact = _noisy_bins(y, kept, mass / mass.sum(), sigma)
    found = convolve(truncate(bins, low=low), noise).log_prob(y).exp()
    torch.testing.assert_close(found, exact, atol=1e-6, rtol=0)


@pytest.mark.parametrize("sigma", [0.03, 1.0])
def test_noise_around_limits_of_a_base_and_in_other_units(sigma: float) -> None:
    """A density jumps where that of its base does, wherever a cut or a map puts that place."""
    y = torch.linspace(4.5, 6.5, 21, dtype=F64)
    noise = D.Normal(torch.zeros_like(y), sigma)
    one = torch.ones_like(y)
    exact = convolve(D.Uniform(5.0 * one, 6.0), noise).log_prob(y)
    half = truncate(D.Uniform(0.0 * one, 1.0), low=0.5)
    laws = [
        truncate(D.Uniform(5.0 * one, 6.0), low=2.0),
        truncate(mixture([D.Uniform(0.0 * one, 1.0), D.Uniform(5.0 * one, 6.0)]), low=2.0),
        propagate(D.AffineTransform(4.0, 2.0), half),
        propagate(D.AffineTransform(7.0, -2.0), half),
        propagate(
            D.ExpTransform().inv,
            propagate(D.ExpTransform(), truncate(D.Uniform(3.0 * one, 6.0), low=5.0)),
        ),
    ]
    for law in laws:
        torch.testing.assert_close(convolve(law, noise).log_prob(y), exact, atol=1e-4, rtol=0)


@pytest.mark.parametrize("scale", [2.0, -2.0])
@pytest.mark.parametrize(
    "law",
    [
        D.Gamma(2.0, 1.0),
        D.Gamma(0.5, 1.0),
        D.Beta(2.0, 5.0),
        D.Exponential(1.0),
        D.HalfNormal(1.0),
        D.Weibull(1.0, 1.5),
    ],
    ids=lambda law: type(law).__name__,
)
def test_noise_does_not_depend_on_the_units(law, scale: float) -> None:
    """Densities near a limit were up to 5% off for a prediction in other units."""
    levels = torch.linspace(0.001, 0.999, 41, dtype=F64)
    law = tree_map(lambda t: t.to(F64), law.expand(levels.shape))
    one, units = torch.ones_like(levels), D.AffineTransform(3.0, scale)
    own = convolve(law, D.Normal(0.0 * one, 0.1))
    both = convolve(propagate(units, law), D.Normal(0.0 * one, 0.2))
    y = own.icdf(levels)
    torch.testing.assert_close(both.log_prob(units(y)) + math.log(2.0), own.log_prob(y))
    torch.testing.assert_close(both.cdf(units(y)), levels if scale > 0 else 1.0 - levels)
    score = M.crps(both, units(y), reduction="none")
    torch.testing.assert_close(score, 2.0 * M.crps(own, y, reduction="none"), rtol=1e-5, atol=0)


@pytest.mark.parametrize("count", [9, 19])
def test_gradients_of_noisy_quantile_predictions(count: int) -> None:
    """Whether or not a level of the prediction is one of those of the marks."""
    levels = torch.linspace(0.0, 1.0, count + 2, dtype=F64)[1:-1]
    values = (_r(4, 1) + _pos(4, 1) * torch.special.ndtri(levels)).requires_grad_()
    sigma = _pos(4).requires_grad_()
    y = _r(4, seed=3)

    def nll(values, sigma):
        noise = D.Normal(torch.zeros(4, dtype=F64), sigma)
        return -convolve(QuantileDistribution(levels, values), noise).log_prob(y)

    assert torch.autograd.gradcheck(nll, (values, sigma), atol=1e-5)


def test_convolve_draws_mixtures_and_a_second_noise() -> None:
    torch.manual_seed(0)
    noise, y = D.Normal(torch.zeros(4, dtype=F64), 0.3), _r(4, seed=9)
    draws = Empirical(_r(50, 4))
    got = convolve(draws, noise)
    want = torch.logsumexp(noise.log_prob(y - draws.samples), 0) - math.log(50)
    torch.testing.assert_close(got.log_prob(y), want)
    joint = Empirical(_r(50, 4, 2), event_dims=1)
    error = D.MultivariateNormal(torch.zeros(2, dtype=F64), scale_tril=_tril(p=2, seed=3))
    want = torch.logsumexp(error.log_prob(_r(4, 2, seed=1) - joint.samples), 0) - math.log(50)
    torch.testing.assert_close(convolve(joint, error).log_prob(_r(4, 2, seed=1)), want)

    parts = [D.Normal(_r(4), 0.5), D.Laplace(_r(4, seed=1), 0.5)]
    mixed = convolve(mixture(parts), noise)
    want = torch.stack([convolve(p, noise).log_prob(y) for p in parts]).logsumexp(0) - math.log(2)
    torch.testing.assert_close(mixed.log_prob(y), want)

    twice = convolve(convolve(parts[1], noise), D.Normal(0.0, 0.4))
    torch.testing.assert_close(
        twice.log_prob(y), convolve(parts[1], D.Normal(0.0, 0.5)).log_prob(y)
    )


def test_convolve_refuses_other_point_masses() -> None:
    with pytest.raises(ValueError, match="point masses"):
        convolve(censor(D.Normal(0.0, 1.0), low=0.0), D.Normal(0.0, 0.3))
    # The recipe of the error, here for the waiting time until the first count.
    rate, y = torch.tensor([0.5, 3.0]), torch.tensor([1.2, 4.4])
    dist, k = truncate(D.Poisson(rate), low=1.0), torch.arange(1.0, 40.0)
    with pytest.raises(ValueError, match="w = dist.log_prob"):
        convolve(dist, D.Normal(0.0, 0.3))
    w = dist.log_prob(k[:, None]).T
    got = mixture(D.Normal(k, 0.3).expand(w.shape), w, dim=-1).log_prob(y)
    lp = D.Poisson(rate[:, None]).log_prob(k) + D.Normal(k, 0.3).log_prob(y[:, None])
    want = lp.logsumexp(-1) - torch.log(-torch.expm1(-rate))
    torch.testing.assert_close(got, want)


def test_convolve_dependent_targets_need_n_samples() -> None:
    base = D.MultivariateNormal(_r(2, 3), scale_tril=_tril(2))
    noise = D.Independent(D.Laplace(torch.zeros(2, 3, dtype=F64), _pos(2, 3)), 1)
    with pytest.raises(ValueError, match="n_samples"):
        convolve(base, noise)
    torch.manual_seed(0)
    conv = convolve(base, noise, n_samples=20_000)
    y = _r(2, 3, seed=5)
    shifts = noise.sample((200_000,))
    reference = torch.logsumexp(base.log_prob(y - shifts), 0) - math.log(200_000)
    torch.testing.assert_close(conv.log_prob(y), reference, atol=3e-2, rtol=0)


def test_convolve_trains_the_noise_free_distribution() -> None:
    """Deconvolution: fit Normal(mu, s) to y = f + e with known per-row noise."""
    torch.manual_seed(0)
    n = 20_000
    sigma = 0.2 + 1.5 * torch.rand(n, dtype=F64)
    y = 1.0 + 0.5 * torch.randn(n, dtype=F64) + sigma * torch.randn(n, dtype=F64)
    mu = torch.zeros((), dtype=F64, requires_grad=True)
    log_s = torch.zeros((), dtype=F64, requires_grad=True)
    opt = torch.optim.Adam([mu, log_s], lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        model = D.Normal(mu, log_s.exp())
        loss = -convolve(model, D.Normal(0.0, sigma)).log_prob(y).mean()
        loss.backward()
        opt.step()
    assert abs(mu.item() - 1.0) < 0.05
    assert abs(log_s.exp().item() - 0.5) < 0.05


def _gaussian_mixture(stm: StudentTMixture, noise_cov: torch.Tensor) -> D.MixtureSameFamily:
    """The convolution of a Gaussian-component StudentTMixture, written out."""
    tril = stm.scale_tril
    cov = tril @ tril.transpose(-1, -2) + noise_cov
    return D.MixtureSameFamily(
        D.Categorical(logits=stm.log_weights), D.MultivariateNormal(stm.loc, cov)
    )


def test_convolve_gaussian_mdn_head_is_exact() -> None:
    """An MDN head (StudentTMixture, df = inf) + Gaussian noise stays a StudentTMixture."""
    logits, loc = _r(6, 3), _r(6, 3, 2, seed=1)
    sigma = 0.5 * _pos(6, 2, seed=2)
    diag_noise = D.Independent(D.Normal(torch.zeros(6, 2, dtype=F64), sigma), 1)
    y = _r(6, 2, seed=3)
    for head in (
        StudentTMixture(logits, loc, scale_diag=_pos(6, 3, 2, seed=4), df=math.inf),
        StudentTMixture(logits, loc, scale_tril=_tril(6, 3, p=2, seed=5), df=math.inf),
    ):
        exact = convolve(head, diag_noise)
        assert isinstance(exact, StudentTMixture)
        reference = _gaussian_mixture(
            head,
            torch.diag_embed(sigma.square())
            .to(device=sigma.device, dtype=sigma.dtype)
            .unsqueeze(-3),
        )
        torch.testing.assert_close(exact.log_prob(y), reference.log_prob(y))
    full_noise = D.MultivariateNormal(torch.zeros(2, dtype=F64), scale_tril=_tril(p=2, seed=6))
    exact = convolve(head, full_noise)
    assert isinstance(exact, StudentTMixture)
    reference = _gaussian_mixture(head, full_noise.covariance_matrix)
    torch.testing.assert_close(exact.log_prob(y), reference.log_prob(y))
    # One target: the closed form agrees with the one-coordinate quadrature.
    one = StudentTMixture(logits, loc[..., :1], scale_diag=_pos(6, 3, 1, seed=7), df=math.inf)
    noise = D.Independent(D.Normal(torch.zeros(6, 1, dtype=F64), sigma[:, :1]), 1)
    torch.testing.assert_close(
        convolve(one, noise).log_prob(y[:, :1]),
        Convolved(one, noise).log_prob(y[:, :1]),
        atol=1e-4,
        rtol=0,
    )


def test_convolve_student_t_mdn_head_needs_quadrature_or_draws() -> None:
    logits, loc = _r(4, 2), _r(4, 2, 2, seed=1)
    heavy = StudentTMixture(logits, loc, scale_diag=_pos(4, 2, 2, seed=2), df=5.0)
    noise = D.Independent(D.Normal(torch.zeros(4, 2, dtype=F64), _pos(4, 2, seed=3)), 1)
    with pytest.raises(ValueError, match="n_samples"):
        convolve(heavy, noise)
    # One target: quadrature, no draws needed.
    one = StudentTMixture(logits, loc[..., :1], scale_diag=_pos(4, 2, 1, seed=2), df=5.0)
    noise = D.Independent(D.Normal(torch.zeros(4, 1, dtype=F64), _pos(4, 1, seed=3)), 1)
    conv = convolve(one, noise)
    assert isinstance(conv, Convolved)
    torch.manual_seed(0)
    shifts = noise.sample((200_000,))
    y = _r(4, 1, seed=4)
    reference = torch.logsumexp(one.log_prob(y - shifts), 0) - math.log(200_000)
    torch.testing.assert_close(conv.log_prob(y), reference, atol=1e-2, rtol=0)


def test_convolve_one_element_event_matches_the_scalar_event() -> None:
    params = (_r(3), _pos(3), _r(3, seed=1), _pos(3, seed=1))
    sigma = 0.5 * _pos(3, seed=2)
    scalar = convolve(SinhArcsinh(*params), D.Normal(torch.zeros(3, dtype=F64), sigma))
    vector = convolve(
        D.Independent(SinhArcsinh(*(t.unsqueeze(-1) for t in params)), 1),
        D.Independent(D.Normal(torch.zeros(3, 1, dtype=F64), sigma.unsqueeze(-1)), 1),
    )
    assert isinstance(vector, D.Independent) and isinstance(vector.base_dist, Convolved)
    y = _r(4, 6, 3, seed=3)  # sample axes in front of the batch
    torch.testing.assert_close(vector.log_prob(y.unsqueeze(-1)), scalar.log_prob(y))


def test_convolve_flow_head_with_label_noise_and_gross_errors() -> None:
    """Known label noise on a normalizing-flow head, plus a wide component for wrong labels."""
    from torchregress.losses import NormalizingFlowLoss
    from torchregress.models import create_flow_model

    torch.manual_seed(1)
    head = NormalizingFlowLoss(create_flow_model(1, 4, n_transforms=2, hidden_dims=(16, 16)))
    context = torch.randn(12, 4, requires_grad=True)
    y = torch.randn(12, 1)
    pred = head.distribution(context)
    tiny = D.Independent(D.Normal(torch.zeros(12, 1), 1e-6), 1)
    torch.testing.assert_close(
        convolve(pred, tiny).log_prob(y), pred.log_prob(y), atol=1e-4, rtol=1e-4
    )
    sigma = 0.1
    observed = convolve(pred, D.Independent(D.Normal(torch.zeros(12, 1), sigma), 1))
    x, w = np.polynomial.hermite.hermgauss(32)
    shifted = torch.stack([pred.log_prob(y - math.sqrt(2.0) * sigma * float(t)) for t in x])
    reference = torch.logsumexp(
        shifted + torch.tensor(np.log(w) - 0.5 * math.log(math.pi), dtype=y.dtype)[:, None], 0
    )
    torch.testing.assert_close(observed.log_prob(y), reference, atol=1e-3, rtol=1e-3)
    bad = D.Independent(D.StudentT(3.0, torch.zeros(12, 1), 2.0), 1)
    contaminated = mixture([observed, bad], logits=torch.tensor([0.95, 0.05]).log())
    loss = M.nll(contaminated, y)
    loss.backward()
    assert context.grad is not None and torch.isfinite(context.grad).all()


def test_mixture_with_a_wide_component_is_the_contamination_likelihood() -> None:
    y = torch.tensor([[4.0]], dtype=F64)
    clean = D.Independent(D.Normal(torch.zeros(1, 1, dtype=F64), 1.0), 1)
    bad = D.Independent(D.StudentT(3.0, torch.zeros(1, 1, dtype=F64), 2.0), 1)
    observed = mixture([clean, bad], logits=torch.tensor([0.9, 0.1], dtype=F64).log())
    expected = torch.logaddexp(math.log(0.9) + clean.log_prob(y), math.log(0.1) + bad.log_prob(y))
    torch.testing.assert_close(observed.log_prob(y), expected)


# ---------------------------------------------------------------------- censor


def test_censor_log_prob_is_the_tobit_likelihood() -> None:
    base = D.Normal(_r(4), _pos(4))
    low = torch.tensor([-0.5, -math.inf, 0.0, -1.0], dtype=F64)
    high = torch.tensor([math.inf, 1.0, 2.0, 0.5], dtype=F64)
    d = censor(base, low, high)
    y = torch.tensor([-0.5, 1.0, 1.3, -2.0], dtype=F64)  # at low, at high, inside, below low
    expected = torch.stack(
        [
            torch.log(base.cdf(low))[0],
            torch.log1p(-base.cdf(high))[1],
            base.log_prob(y)[2],
            torch.log(base.cdf(low))[3],
        ]
    )
    torch.testing.assert_close(d.log_prob(y), expected)


def test_censor_masses_against_monte_carlo() -> None:
    base = D.StudentT(4.0, _r(3), _pos(3))
    low, high = torch.tensor([-0.5, -1.0, 0.0], dtype=F64), torch.tensor(1.0, dtype=F64)
    d = censor(base, low, high)
    torch.manual_seed(0)
    draws = d.sample((300_000,))
    at_low = (draws == low).to(F64).mean(0)
    at_high = (draws == high).to(F64).mean(0)
    loc, scale = base.loc.numpy(), base.scale.numpy()
    ref_low = stats.t.cdf(low.numpy(), 4.0, loc, scale)
    ref_high = stats.t.sf(1.0, 4.0, loc, scale)
    np.testing.assert_allclose(at_low.numpy(), ref_low, atol=3e-3)
    np.testing.assert_allclose(at_high.numpy(), ref_high, atol=3e-3)
    np.testing.assert_allclose(
        d.log_prob(low).numpy(), stats.t.logcdf(low.numpy(), 4.0, loc, scale), rtol=1e-9
    )


FAR = {  # a limit far above the bulk of each law
    "exponential": (D.Exponential(2.0), stats.expon(scale=0.5), 40.0),
    "weibull": (D.Weibull(2.0, 1.5), stats.weibull_min(1.5, scale=2.0), 40.0),
    "gamma": (D.Gamma(3.0, 1.0), stats.gamma(3.0), 70.0),
    "chi2": (D.Chi2(torch.tensor(3.0)), stats.chi2(3.0), 90.0),
    "gumbel": (D.Gumbel(1.0, 2.0), stats.gumbel_r(1.0, 2.0), 90.0),
    "pareto": (D.Pareto(1.0, 2.0), stats.pareto(2.0), 1e6),
    "beta": (D.Beta(2.0, 9.0), stats.beta(2.0, 9.0), 0.99),
    "poisson": (D.Poisson(3.0), stats.poisson(3.0), 40.0),
    "negative binomial": (
        D.NegativeBinomial(torch.tensor(3.0), probs=torch.tensor(0.3)),
        stats.nbinom(3.0, 0.7),
        60.0,
    ),
    "binomial": (D.Binomial(30, torch.tensor(0.1)), stats.binom(30, 0.1), 25.0),
}


@pytest.mark.parametrize("name", FAR)
def test_a_limit_far_in_the_tail_keeps_its_mass_and_gradient(name) -> None:
    """In single precision, where ``1 - F`` is zero: at least ``limit`` has a finite log mass."""
    law, ref, limit = FAR[name]
    counts = name in ("poisson", "negative binomial", "binomial")
    expected = ref.logsf(limit - 1.0 if counts else limit)
    assert expected < -17.0  # below the rounding of 1 - F
    parameters, spec = pytree.tree_flatten(law)
    leaves = [leaf.detach().clone().requires_grad_(leaf.is_floating_point()) for leaf in parameters]
    value = censor(pytree.tree_unflatten(leaves, spec), high=limit).log_prob(torch.tensor(limit))
    assert value.item() == pytest.approx(expected, rel=2e-5)
    grads = torch.autograd.grad(value, [v for v in leaves if v.requires_grad], allow_unused=True)
    grads = [g for g in grads if g is not None]
    assert (
        grads and all(g.isfinite().all() for g in grads) and any(g.abs().max() > 0 for g in grads)
    )


def test_gamma_waiting_times_learn_their_shape() -> None:
    """torch has no derivative of the incomplete gamma function in its first argument."""
    shape = torch.tensor([0.4, 1.5, 30.0], dtype=F64, requires_grad=True)
    y = torch.tensor([0.1, 4.0, 45.0], dtype=F64)
    for bounds in ({"high": y}, {"low": y}):

        def log_mass(a: torch.Tensor, bounds=bounds) -> torch.Tensor:
            return censor(D.Gamma(a, 1.0), **bounds).log_prob(y)

        got = torch.autograd.grad(log_mass(shape).sum(), shape)[0]
        step = 1e-5
        expected = (log_mass(shape + step) - log_mass(shape - step)) / (2 * step)
        torch.testing.assert_close(got, expected, rtol=1e-3, atol=0)


COUNTS = {
    "poisson": (D.Poisson(torch.tensor(3.0, dtype=F64)), stats.poisson(3.0)),
    "negative binomial": (
        D.NegativeBinomial(torch.tensor(3.0, dtype=F64), logits=torch.tensor(-0.8, dtype=F64)),
        stats.nbinom(3.0, 1.0 / (1.0 + math.exp(-0.8))),
    ),
}


@pytest.mark.parametrize("name", COUNTS)
@pytest.mark.parametrize(("low", "high"), [(1.0, None), (None, 4.0), (2.0, 5.0)])
def test_bounded_counts_match_scipy(name, low, high) -> None:
    """A bound belongs to the counts beyond it: 4 stands for "4 or more"."""
    law, ref = COUNTS[name]
    k = np.arange(low or 0.0, (high or 16.0) + 1.0)
    p, y = ref.pmf(k), torch.as_tensor(k)
    mass = ref.cdf(high or math.inf) - ref.cdf((low or 0.0) - 1.0)
    cut = truncate(law, low, high)
    np.testing.assert_allclose(cut.log_prob(y).exp(), p / mass, atol=1e-12)
    np.testing.assert_allclose(cut.cdf(y), p.cumsum() / mass, atol=1e-12)
    np.testing.assert_array_equal(cut.icdf(torch.as_tensor(p.cumsum() - 0.5 * p) / mass), k)
    assert cut.cdf(y[0] - 0.5) == 0 and cut.cdf(torch.tensor(1e3)) == 1
    assert cut.support.is_discrete and not cut.has_rsample
    seen = p.copy()
    seen[0] = ref.cdf(low) if low else p[0]
    seen[-1] = ref.sf(high - 1.0) if high else p[-1]
    np.testing.assert_allclose(censor(law, low, high).log_prob(y).exp(), seen, atol=1e-12)


def test_draws_of_a_count_that_is_not_zero() -> None:
    torch.manual_seed(0)
    draws = truncate(D.Poisson(torch.full((100_000,), 1.2)), low=1.0).sample()
    assert draws.min() == 1.0
    assert float(draws.mean()) == pytest.approx(1.2 / (1.0 - math.exp(-1.2)), abs=0.01)


def test_censored_normal_crps_matches_scoringrules() -> None:
    loc, scale = _r(6), _pos(6)
    low = torch.tensor([-0.5, -math.inf, -1.0, 0.2, -2.0, -0.1], dtype=F64)
    high = torch.tensor([1.0, 0.7, math.inf, 3.0, 2.0, 0.4], dtype=F64)
    y = torch.tensor([-0.5, 0.7, 0.3, 1.1, 2.5, 0.0], dtype=F64)
    d = censor(D.Normal(loc, scale), low, high)
    expected = sr.crps_cnormal(y.numpy(), loc.numpy(), scale.numpy(), low.numpy(), high.numpy())
    np.testing.assert_allclose(
        M.crps(d, y, reduction="none").numpy(), expected, rtol=1e-9, atol=1e-12
    )
    np.testing.assert_allclose(M.crps(d, y, reduction="none").numpy(), expected, rtol=1e-9)


def test_censor_gradients_stay_finite_with_open_bounds() -> None:
    loc = _r(3).requires_grad_()
    d = censor(D.Normal(loc, 1.0), low=torch.tensor([-math.inf, 0.0, -math.inf], dtype=F64))
    y = torch.tensor([0.3, 0.0, -0.2], dtype=F64)
    (-d.log_prob(y).sum() + M.crps(d, y)).backward()
    assert torch.isfinite(loc.grad).all()


def test_censor_independent_is_per_component() -> None:
    base = D.Independent(D.Normal(_r(2, 3), _pos(2, 3)), 1)
    d = censor(base, high=torch.tensor([0.0, 1.0, 2.0], dtype=F64))
    assert isinstance(d, D.Independent) and isinstance(d.base_dist, Censored)
    y = torch.tensor([[0.0, 0.5, 2.0], [-1.0, 1.0, 0.1]], dtype=F64)
    assert d.log_prob(y).shape == (2,)


def test_interval_censoring_is_the_log_mass_of_a_truncation() -> None:
    """A target known only to lie in ``[low, high]``, far in either tail as well."""
    mean = torch.zeros(3, dtype=F64, requires_grad=True)
    low = torch.tensor([-1.0, 7.0, -12.0], dtype=F64)
    high = torch.tensor([1.0, 8.0, -11.0], dtype=F64)
    got = truncate(D.Normal(mean, 1.0), low=low, high=high).log_mass
    want = [
        stats.norm.cdf(1.0) - stats.norm.cdf(-1.0),
        stats.norm.sf(7.0) - stats.norm.sf(8.0),
        stats.norm.cdf(-11.0) - stats.norm.cdf(-12.0),
    ]
    np.testing.assert_allclose(got.detach().numpy(), np.log(want), rtol=1e-8)
    got.sum().backward()
    assert torch.isfinite(mean.grad).all()

    y, width = _r(4), 2e-6  # a narrow interval is an exact observation
    d = D.Normal(_r(4, seed=1), _pos(4))
    torch.testing.assert_close(
        truncate(d, y - width / 2, y + width / 2).log_mass - math.log(width),
        d.log_prob(y),
        atol=1e-6,
        rtol=0,
    )


# -------------------------------------------------------------------- truncate


def test_truncated_normal_matches_scipy() -> None:
    loc, scale = _r(5), _pos(5)
    low = torch.tensor([-1.0, 0.0, -math.inf, 0.5, -3.0], dtype=F64)
    high = torch.tensor([1.0, math.inf, 0.3, 4.0, -2.0], dtype=F64)
    d = truncate(D.Normal(loc, scale), low, high)
    a, b = ((low - loc) / scale).numpy(), ((high - loc) / scale).numpy()
    ref = stats.truncnorm(a, b, loc.numpy(), scale.numpy())
    y = torch.clamp(_r(5, seed=7), low + 1e-3, high - 1e-3)
    np.testing.assert_allclose(d.log_prob(y).numpy(), ref.logpdf(y.numpy()), rtol=1e-8)
    np.testing.assert_allclose(d.cdf(y).numpy(), ref.cdf(y.numpy()), atol=1e-10)
    np.testing.assert_allclose(d.mean.numpy(), ref.mean(), rtol=1e-8)
    np.testing.assert_allclose(d.variance.numpy(), ref.var(), rtol=1e-7)
    u = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9], dtype=F64)
    np.testing.assert_allclose(d.icdf(u).numpy(), ref.ppf(u.numpy()), rtol=1e-6, atol=1e-8)
    assert torch.isinf(d.log_prob(high + 1.0)).all()


def test_truncate_far_tail_keeps_precision() -> None:
    d = truncate(D.Normal(torch.zeros((), dtype=F64), 1.0), low=9.0)
    torch.testing.assert_close(d.log_mass, torch.special.log_ndtr(torch.tensor(-9.0, dtype=F64)))
    torch.testing.assert_close(
        d.log_prob(torch.tensor(9.0, dtype=F64)).exp(),
        torch.tensor(9.0, dtype=F64),
        rtol=2e-2,
        atol=0,
    )


@pytest.mark.parametrize(
    ("low", "high"),
    [(5.0, None), (30.0, None), (None, -30.0), (8.0, 8.2), (-8.2, -8.0), (0.1, 0.101), (-9.0, 9.0)],
)
@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_truncated_normal_in_the_tails(low, high, dtype) -> None:
    ref = stats.truncnorm(-math.inf if low is None else low, math.inf if high is None else high)
    d = truncate(D.Normal(torch.zeros((), dtype=dtype), 1.0), low, high)
    spread, tol = ref.std(), 5e-3 if dtype == torch.float32 else 1e-6
    u = torch.tensor([0.01, 0.3, 0.5, 0.9], dtype=dtype)
    y = torch.as_tensor(ref.ppf(u.numpy()), dtype=dtype)
    np.testing.assert_allclose((d.icdf(u) - y).numpy() / spread, 0.0, atol=tol)
    np.testing.assert_allclose(d.cdf(y).numpy(), u.numpy(), atol=tol)
    np.testing.assert_allclose((float(d.mean) - ref.mean()) / spread, 0.0, atol=tol)
    # SciPy's variance cancels for the narrow interval.
    np.testing.assert_allclose(float(d.stddev) / spread, 1.0, rtol=max(tol, 1e-5))
    x, w = np.polynomial.legendre.leggauss(200)

    def integral(fn, a, b):
        return 0.5 * (b - a) * (w @ fn(a + 0.5 * (b - a) * (x + 1.0)))

    first, last = ref.ppf(1e-13), ref.isf(1e-13)
    crps = [
        integral(lambda t: ref.cdf(t) ** 2, first, v) + integral(lambda t: ref.sf(t) ** 2, v, last)
        for v in y.double().numpy()
    ]
    np.testing.assert_allclose(M.crps(d, y, reduction="none").numpy(), crps, rtol=tol)
    torch.manual_seed(0)
    draws = d.sample((20_000,)).double()
    assert bool(draws.isfinite().all())
    np.testing.assert_allclose((draws.mean() - ref.mean()) / spread, 0.0, atol=0.03)


def test_truncate_samples_against_moments() -> None:
    d = truncate(
        D.Gamma(2.0 * _pos(3), _pos(3)), low=0.5, high=torch.tensor([2.0, 3.0, 4.0], dtype=F64)
    )
    torch.manual_seed(0)
    draws = d.sample((100_000,))
    assert bool((draws >= 0.5).all()) and bool(
        (draws <= torch.tensor([2.0, 3.0, 4.0], dtype=F64)).all()
    )
    grid = torch.linspace(0.5, 4.0, 20_001, dtype=F64).unsqueeze(-1)
    dens = d.log_prob(grid).exp()
    mean = torch.trapezoid(dens * grid, grid.squeeze(-1), dim=0)
    torch.testing.assert_close(draws.mean(0), mean, atol=1e-2, rtol=0)


SEARCHED = {  # laws whose quantiles take a search, and limits that keep much of them, or little
    "student": lambda low: truncate(D.StudentT(3.0 + 0.0 * low, 0.0, 1.0), low=low),
    "skewed": lambda low: truncate(SkewNormal(0.0 * low, 1.0, 2.0), low=0.3 * low, high=4.0),
    "sum": lambda low: truncate(
        convolve(D.StudentT(3.0 + 0.0 * low), D.Normal(0.0, 0.5)), low=low, high=low + 9.0
    ),
    "draws and a normal": lambda low: truncate(
        mixture([Empirical(_r(40, *low.shape)), D.Normal(low, 1.0)]), low=low
    ),
    "counts": lambda low: truncate(D.Poisson(4.0 + 0.0 * low), low=low),
}


@pytest.mark.parametrize("name", SEARCHED)
def test_draws_of_a_truncated_law_follow_its_cdf(name: str) -> None:
    low = torch.tensor([-1.0, 0.5, 8.0], dtype=F64)
    law, n = SEARCHED[name](low), 2000
    torch.manual_seed(0)
    x = law.sample((n,))
    assert bool((law.low <= x).all()) and (law.high is None or bool((x <= law.high).all()))
    below = (x[:, None] <= x[:99]).double().mean(0)  # against the CDF at values it did not see
    p = law.cdf(x[:99])
    z = (below - p).abs() / (p * (1.0 - p) / n + 1.0 / n**2).sqrt()
    assert float(z.max()) < 4.5
    for shape in ((), (0,), (4, 2)):
        assert law.sample(shape).shape == (*shape, 3)
    many = SEARCHED[name](low.reshape(3, 1).expand(3, 2))
    assert many.sample((5,)).shape == (5, 3, 2)
    assert SEARCHED[name](low[1]).sample().shape == ()
    assert SEARCHED[name](low[:0]).sample((4,)).shape == (4, 0)


def test_draws_of_a_truncated_law_take_no_search_where_most_of_it_is_left(monkeypatch) -> None:
    def search(self: Truncated, shape: torch.Size) -> None:
        raise AssertionError("a million quantiles of a sum take minutes")

    monkeypatch.setattr(Truncated, "rsample", search)
    law = truncate(convolve(D.StudentT(torch.full((4,), 3.0)), D.Normal(0.0, 0.5)), low=0.0)
    assert law.sample((250_000,)).min() >= 0.0


def test_truncated_normal_crps_matches_scoringrules() -> None:
    loc, scale = _r(5), _pos(5)
    low = torch.tensor([-1.0, 0.0, -math.inf, 0.5, -3.0], dtype=F64)
    high = torch.tensor([1.0, math.inf, 0.3, 4.0, 2.0], dtype=F64)
    y = torch.tensor([0.2, 0.4, -0.5, 4.0, -3.5], dtype=F64)
    d = truncate(D.Normal(loc, scale), low, high)
    expected = sr.crps_tnormal(y.numpy(), loc.numpy(), scale.numpy(), low.numpy(), high.numpy())
    np.testing.assert_allclose(
        M.crps(d, y, reduction="none").numpy(), expected, rtol=1e-8, atol=1e-12
    )


@pytest.mark.parametrize("low", [-1.0, 0.0])
def test_a_bound_that_cuts_nothing_changes_no_gradient(low: float) -> None:
    """Every component has probability 0 below it, and a logarithm of 0 there."""
    y = torch.tensor([0.3, 2.0, 9.0], dtype=F64)
    logits, k, rate = (_pos(3, 2, seed=i).requires_grad_() for i in range(3))
    dist = D.MixtureSameFamily(D.Categorical(logits=logits), D.Gamma(k, rate))
    for cut in (truncate, censor):
        want, got = (d.log_prob(y) for d in (dist, cut(dist, low=low)))
        torch.testing.assert_close(got, want)
        for a, b in zip(
            *(
                torch.autograd.grad(v.sum(), (logits, k, rate), retain_graph=True)
                for v in (got, want)
            ),
            strict=True,
        ):
            torch.testing.assert_close(a, b)


def test_truncate_gradients_stay_finite_with_open_bounds() -> None:
    loc = _r(3).requires_grad_()
    d = truncate(D.Normal(loc, 1.0), low=torch.tensor([-math.inf, 0.0, -1.0], dtype=F64))
    y = torch.tensor([0.3, 0.1, -0.2], dtype=F64)
    (-d.log_prob(y).sum() + M.crps(d, y)).backward()
    assert torch.isfinite(loc.grad).all()


def test_censored_and_truncated_are_pytrees() -> None:
    low = torch.tensor([-0.5, -math.inf, 0.0, -1.0], dtype=F64)
    y = torch.tensor([0.1, 0.3, 0.0, 0.2], dtype=F64)
    for make in (censor, truncate):
        d = make(D.Normal(_r(4), _pos(4)), low=low, high=2.0)
        assert type(d) in (Censored, Truncated)
        rows = tree_map(lambda t: t[1:3], d)
        torch.testing.assert_close(rows.log_prob(y[1:3]), d.log_prob(y)[1:3])
        leaves, spec = pytree.tree_flatten(d)
        assert len(leaves) == 4  # loc, scale, low, high


def test_operators_nest_when_one_part_has_more_batch_axes() -> None:
    """The inner result is expanded, whichever operator made it."""
    normal, family = D.Normal(_r(4), _pos(4)), SkewNormal(_r(4), _pos(4), _r(4))
    inner = {
        Mixture: mixture([normal, family]),
        Convolved: convolve(family, D.Laplace(_r(4), 0.5)),
        Censored: censor(normal, low=-1.0),
        Truncated: truncate(family, high=2.0),
        AffineTransformed: propagate(D.AffineTransform(1.0, 2.0), D.Gamma(_pos(4), _pos(4))),
    }
    y, bound = 1.5 + _pos(4), torch.tensor([[-math.inf], [1.0]], dtype=F64)
    for kind, d in inner.items():
        assert type(d) is kind
        both = truncate(d, low=bound)
        assert both.batch_shape == (2, 4)
        expected = torch.stack([d.log_prob(y), truncate(d, low=1.0).log_prob(y)])
        torch.testing.assert_close(both.log_prob(y), expected)


# ------------------------------------------------------ one target in any layout


def _flat(family: str) -> D.Distribution:
    """A prediction of one target with batch shape ``[N]``."""
    loc, scale = _r(6), _pos(6, seed=1)
    if family == "normal":
        return D.Normal(loc, scale)
    if family == "student":
        return D.StudentT(5.0, loc, scale)
    parts = D.Normal(_r(6, 2, seed=2), _pos(6, 2, seed=3))
    return D.MixtureSameFamily(D.Categorical(logits=_r(6, 2, seed=4)), parts)


def _in_layouts(family: str) -> dict[str, D.Distribution]:
    """The same prediction with batch shape ``[N]``, ``[N, 1]``, and with event shape ``[1]``."""
    flat = _flat(family)
    column = tree_map(lambda t: t.unsqueeze(1), flat)
    vector: D.Distribution = D.Independent(column, 1)
    if family == "mixture":  # what an MDN head returns
        parts, weights = flat.component_distribution, flat.mixture_distribution.logits
        loc, scale = parts.loc.unsqueeze(-1), parts.scale.unsqueeze(-1)
        vector = StudentTMixture(weights, loc, scale_diag=scale, df=math.inf)
    return {"[N]": flat, "[N, 1]": column, "event [1]": vector}


_OPERATORS = {
    "convolve": lambda d, r: convolve(d, D.Normal(0.0, r.exp())),
    "censor": lambda d, r: censor(d, low=r),
    "truncate": lambda d, r: truncate(d, low=r - 2.0, high=r + 2.0),
    "propagate": lambda d, r: propagate(D.AffineTransform(r, r.exp()), d),
    "mixture": lambda d, r: mixture([D.Laplace(r, 1.0), d]),
    "weighted mixture": lambda d, r: mixture([d, D.Normal(0.0, 1.0)], torch.stack([r, -r], -1)),
}


@pytest.mark.parametrize("operator", list(_OPERATORS))
@pytest.mark.parametrize("family", ["normal", "student", "mixture"])
def test_rows_stay_rows_in_every_layout_of_one_target(family: str, operator: str) -> None:
    """One value per row, ``[N]`` or ``[N, 1]``, meets its own row of any prediction."""
    op, rows, y = _OPERATORS[operator], _r(6, seed=5), _r(6, seed=6)
    y = torch.maximum(torch.minimum(y, rows + 2.0), rows - 2.0)
    expected = M.nll(op(_flat(family), rows), y, reduction="none")
    for layout, d in _in_layouts(family).items():
        for value in (rows, rows.unsqueeze(1)):
            out = op(d, value)
            assert len(out.event_shape) == (layout == "event [1]")
            assert out.batch_shape in ((6,), (6, 1))
            if operator != "mixture":  # the layout of the prediction
                assert out.batch_shape == d.batch_shape
            got = M.nll(out, y, reduction="none")
            torch.testing.assert_close(got.reshape(-1), expected)


def test_flow_of_one_target_censored_and_mixed() -> None:
    from torchregress.losses import NormalizingFlowLoss
    from torchregress.models import create_flow_model

    torch.manual_seed(0)
    head = NormalizingFlowLoss(create_flow_model(1, 4, n_transforms=2, hidden_dims=(16, 16)))
    flow = head.distribution(torch.randn(6, 4))
    limit = torch.linspace(-1.0, 1.0, 6)
    y = torch.where(torch.arange(6) % 2 == 0, limit, limit + 0.5)
    log_f = flow.log_prob(y.unsqueeze(1))
    below = marginal(flow, 0).cdf(limit).log()
    censored = censor(flow, low=limit)
    torch.testing.assert_close(
        censored.log_prob(y.unsqueeze(1)), torch.where(y == limit, below, log_f)
    )
    normal = D.Normal(torch.zeros(6, 1), 1.0)
    pool = mixture([flow, normal, D.Normal(0.0, 1.0)])
    assert pool.batch_shape == (6,) and pool.event_shape == (1,)
    each = torch.stack([log_f, *2 * [normal.log_prob(y.unsqueeze(1)).squeeze(1)]])
    torch.testing.assert_close(pool.log_prob(y.unsqueeze(1)), each.logsumexp(0) - math.log(3.0))


def test_operators_refuse_predictions_of_different_targets() -> None:
    joint = D.MultivariateNormal(torch.zeros(6, 3), torch.eye(3))
    each = D.Normal(torch.zeros(6, 3), 1.0)
    for combine in (convolve, lambda d, e: mixture([d, e])):
        for d, e in ((joint, each), (each, joint), (joint, D.Independent(each, 2))):
            with pytest.raises(ValueError, match=r"same event shape.*Independent\(dist, 1\)"):
                combine(d, e)
        assert combine(joint, D.Independent(each, 1)).event_shape == (3,)
    # Three predictions of one target against one of three targets.
    with pytest.raises(ValueError, match="same event shape"):
        mixture(
            [D.Independent(D.Normal(torch.zeros(3, 1), 1.0), 1), D.Normal(torch.zeros(3, 3), 1.0)]
        )


# -------------------------------------------------------------------- marginal


def test_marginal_of_gaussians() -> None:
    mvn = D.MultivariateNormal(_r(4, 3), scale_tril=_tril(4))
    one = marginal(mvn, 1)
    assert isinstance(one, D.Normal)
    torch.testing.assert_close(one.scale.square(), mvn.covariance_matrix[..., 1, 1])
    two = marginal(mvn, [2, 0])
    assert isinstance(two, D.MultivariateNormal) and two.event_shape == (2,)
    torch.testing.assert_close(
        two.covariance_matrix, mvn.covariance_matrix[..., [2, 0]][..., [2, 0], :]
    )
    lowrank = D.LowRankMultivariateNormal(_r(4, 3), _r(4, 3, 2), _pos(4, 3))
    torch.testing.assert_close(
        marginal(lowrank, [0, 2]).covariance_matrix,
        lowrank.covariance_matrix[..., [0, 2]][..., [0, 2], :],
    )
    torch.testing.assert_close(marginal(lowrank, -1).variance, lowrank.variance[..., -1])


def test_marginal_of_independent_mixture_and_draws() -> None:
    ind = D.Independent(D.Laplace(_r(4, 3), _pos(4, 3)), 1)
    y = _r(4, 3, seed=1)
    torch.testing.assert_close(
        marginal(ind, 1).log_prob(y[..., 1]), ind.base_dist.log_prob(y)[..., 1]
    )
    torch.testing.assert_close(
        marginal(ind, [0, 2]).log_prob(y[..., [0, 2]]),
        ind.base_dist.log_prob(y)[..., [0, 2]].sum(-1),
    )
    mix = D.MixtureSameFamily(
        D.Categorical(logits=_r(4, 2)), D.MultivariateNormal(_r(4, 2, 3), scale_tril=_tril(4, 2))
    )
    m = marginal(mix, 0)
    assert isinstance(m, D.MixtureSameFamily) and m.event_shape == ()
    torch.manual_seed(0)
    draws = mix.sample((200_000,))
    torch.testing.assert_close(
        m.cdf(y[..., 0]), (draws[..., 0] <= y[..., 0]).to(F64).mean(0), atol=4e-3, rtol=0
    )
    emp = Empirical(draws, event_dims=1)
    torch.testing.assert_close(
        marginal(emp, 0).cdf(y[..., 0]), (draws[..., 0] <= y[..., 0]).to(F64).mean(0)
    )


@pytest.mark.parametrize("form", ["scale_tril", "scale_diag", "precision_tril"])
def test_marginal_of_student_t_mixture(form: str) -> None:
    factor = _pos(4, 2, 3) if form == "scale_diag" else _tril(4, 2)
    d = StudentTMixture(_r(4, 2), _r(4, 2, 3), df=_pos(4, 2) + 3.0, **{form: factor})
    one = marginal(d, 1)
    keep = marginal(d, [1])
    y = _r(4, seed=3)
    torch.testing.assert_close(one.log_prob(y), keep.log_prob(y.unsqueeze(-1)))
    torch.manual_seed(0)
    draws = d.sample((200_000,))
    grid = torch.linspace(-60, 0, 60_001, dtype=F64).unsqueeze(-1) + y  # [G, 4], ending at y
    cdf = torch.trapezoid(one.log_prob(grid).exp(), grid, dim=0)
    torch.testing.assert_close(cdf, (draws[..., 1] <= y).to(F64).mean(0), atol=4e-3, rtol=0)


def test_marginal_of_student_t_and_gaussian_components_together() -> None:
    """Some components have finite ``df``: which ones may change from row to row."""
    df = torch.tensor([[4.0, 8.0, math.inf], [math.inf, 5.0, math.inf], [3.0, 6.0, 9.0]])
    logits, loc, scale = _r(3, 3), _r(3, 3, 2, seed=1), _pos(3, 3, 2, seed=2)
    joint = StudentTMixture(logits, loc, scale_diag=scale, df=df.to(F64))
    y = _r(3, 2, seed=3)
    one = marginal(joint, 1)
    want = joint.log_prob(y, mask=torch.tensor([False, True]))
    torch.testing.assert_close(one.log_prob(y[:, 1]), want)
    torch.testing.assert_close(one.mean, joint.mean[:, 1])
    torch.testing.assert_close(one.variance, joint.variance[:, 1])
    low, high = interval(joint, alpha=0.2)
    torch.testing.assert_close(low[:, 1], interval(one, alpha=0.2)[0])
    torch.testing.assert_close(M.pit(one, high[:, 1]), torch.full((3,), 0.9, dtype=F64))
    draws = one.sample((40_000,))
    torch.testing.assert_close(draws.quantile(0.9, 0), high[:, 1], atol=0.05, rtol=0.03)


def test_marginal_of_convolution_and_mixture_wrapper() -> None:
    base = D.MultivariateNormal(_r(4, 3), scale_tril=_tril(4))
    noise = D.Independent(D.Laplace(torch.zeros(4, 3, dtype=F64), _pos(4, 3)), 1)
    conv = convolve(base, noise, n_samples=64)
    m = marginal(conv, 2)
    assert isinstance(m, Convolved) and m.event_shape == ()
    mix = mixture([base, noise])
    assert isinstance(marginal(mix, [0, 1]), Mixture)


def test_operators_name_what_is_not_a_distribution() -> None:
    law, y = D.Normal(torch.zeros(3), 1.0), torch.zeros(3)
    slips = {
        "convolve(dist, noise)": lambda: convolve(law, 0.1),
        "propagate(fn, dist)": lambda: propagate(law, D.AffineTransform(0.0, 2.0)),
        "mixture(components)": lambda: mixture([y, y]),
        "truncate(dist, low, high)": lambda: truncate(y, 0.0),
        "marginal(dist, dims)": lambda: marginal(y, 0),
        "interval(dist, alpha=)": lambda: interval(y, alpha=0.1),
        "quantile(dist, q)": lambda: quantile(y, 0.5),
        "contains(dist, y, alpha=)": lambda: contains(interval(law, alpha=0.1), y),
    }
    for call, slip in slips.items():
        with pytest.raises(TypeError) as error:
            slip()
        assert f"{call} needs a torch.distributions.Distribution, got " in str(error.value)
    with pytest.raises(ValueError, match="pass a list of distributions"):
        mixture(law, law)
    with pytest.raises(ValueError, match=r"low=2\.0 is above high=1\.0"):
        truncate(law, 2.0, 1.0)


def test_marginal_rejects_what_it_cannot_do() -> None:
    with pytest.raises(ValueError, match="has one target"):
        marginal(D.Normal(0.0, 1.0), 0)
    with pytest.raises(ValueError, match="out of range"):
        marginal(D.MultivariateNormal(torch.zeros(2), torch.eye(2, dtype=torch.float32)), 2)


class _Rotation(D.Transform):
    """A transform that mixes the targets, whose parameters torchregress does not know."""

    domain = codomain = D.constraints.real_vector
    bijective = True
    matrix = torch.tensor([[0.8, -0.6], [0.6, 0.8]])

    def _call(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.matrix.mT

    def _inverse(self, y: torch.Tensor) -> torch.Tensor:
        return y @ self.matrix

    def log_abs_det_jacobian(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return x.new_zeros(x.shape[:-1])


@pytest.mark.parametrize("cls", [D.TransformedDistribution, propagate])
def test_marginals_through_a_transform_that_mixes_the_targets(cls: Any) -> None:
    torch.manual_seed(0)
    base = D.Independent(D.Normal(torch.zeros(4, 2), torch.tensor([1.0, 2.0])), 1)
    law = cls(_Rotation(), base) if cls is propagate else cls(base, [_Rotation()])
    one = marginal(law, 0)
    assert isinstance(one, Empirical) and one.batch_shape == (4,)
    exact = math.hypot(0.8 * 1.0, 0.6 * 2.0)
    torch.testing.assert_close(one.stddev, torch.full((4,), exact), rtol=0.1, atol=0.0)
    lower, upper = interval(law, alpha=0.1)
    assert lower.shape == (4, 2) and (lower < upper).all()


def test_without_a_closed_form_the_marginal_is_that_of_kept_draws() -> None:
    torch.manual_seed(0)
    law = D.Dirichlet(torch.tensor([[1.0, 2.0, 3.0], [4.0, 0.5, 0.5]]))
    one, pair = marginal(law, 0), marginal(law, [0, 2])
    assert isinstance(one, Empirical) and one.batch_shape == (2,) and one.event_shape == ()
    assert isinstance(pair, Empirical) and pair.event_shape == (2,)
    assert torch.equal(pair.samples[..., 0], one.samples)  # the same draws
    # 1,000 of them: within four standard errors of the Beta marginal.
    exact = D.Beta(torch.tensor([1.0, 4.0]), torch.tensor([5.0, 1.0]))
    x = exact.sample((50,))
    u = torch.from_numpy(stats.beta.cdf(x, exact.concentration1, exact.concentration0))
    assert float((one.cdf(x) - u).abs().max()) < 4 * 0.5 / math.sqrt(1000)
