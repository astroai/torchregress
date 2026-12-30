"""Distribution and interval scores against scoringrules, SciPy, quadrature and closed forms.

Where torchregress differs from a reference by convention: ensemble CRPS and energy score use
the fair spread estimator, and the variogram score sums over pairs ``i < j`` once.
"""

import math
from functools import partial

import numpy as np
import pytest
import scipy.stats as st
import sklearn.metrics as skm
import torch
from scipy.integrate import quad
from torch.distributions import (
    Categorical,
    Distribution,
    Gumbel,
    Independent,
    Laplace,
    LowRankMultivariateNormal,
    MultivariateNormal,
    Normal,
    StudentT,
)

import torchregress.metrics as M
from torchregress.distributions import (
    Empirical,
    Histogram,
    QuantileDistribution,
    convolve,
    mixture,
)

from ._reference import normal, t


def _gaussian(n=200, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=n), rng.uniform(0.1, 3, n), 2 * rng.normal(size=n)


# ── one target ────────────────────────────────────────────────────────────────


def test_gaussian_scores():
    sr = pytest.importorskip("scoringrules", minversion="0.11")
    mu, sd, y = _gaussian()
    pred = normal(mu, sd)
    nll = -st.norm.logpdf(y, mu, sd)
    got = {f: f(pred, t(y), reduction="none").numpy() for f in (M.nll, M.crps, M.dawid_sebastiani)}
    np.testing.assert_allclose(got[M.nll], nll, rtol=1e-10)
    np.testing.assert_allclose(got[M.crps], sr.crps_normal(y, mu, sd), rtol=1e-10)
    np.testing.assert_allclose(got[M.dawid_sebastiani], 2 * nll - math.log(2 * math.pi), rtol=1e-9)
    assert float(M.nll(pred, t(y))) == pytest.approx(nll.mean())


def test_nll_of_a_mixture_and_of_a_convolution():
    rng = np.random.default_rng(16)
    means, sds, y = rng.normal(size=(5, 200)), rng.uniform(0.2, 1, (5, 200)), rng.normal(size=200)
    want = -np.log(st.norm.pdf(y, means, sds).mean(0)).mean()
    assert float(M.nll(mixture(normal(means, sds), dim=0), t(y))) == pytest.approx(want, rel=1e-10)
    noisy = convolve(normal(means[0], sds[0]), normal(np.zeros(200), sds[1]))
    want = -st.norm.logpdf(y, means[0], np.hypot(sds[0], sds[1])).mean()
    assert float(M.nll(noisy, t(y))) == pytest.approx(want, rel=1e-12)


def test_small_scales_are_not_floored():
    s = 1e-5
    y = s * torch.randn(100, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    pred = Normal(torch.zeros_like(y), s)
    assert float(M.nll(pred, y)) == pytest.approx(-st.norm.logpdf(y.numpy(), 0, s).mean())


def test_crps_of_draws_is_the_fair_estimator():
    sr = pytest.importorskip("scoringrules", minversion="0.11")
    rng = np.random.default_rng(3)
    draws, y = rng.normal(size=(40, 300)), rng.normal(size=300) * 1.5
    got = M.crps(Empirical(t(draws)), t(y), reduction="none").numpy()
    np.testing.assert_allclose(got, sr.crps_ensemble(y, draws.T, estimator="fair"), rtol=1e-10)
    np.testing.assert_allclose(
        M.energy_score(Empirical(t(draws)), t(y), reduction="none").numpy(), got, rtol=1e-9
    )
    one = Empirical(t([[1.0, 2.0]]))  # one draw is a point mass
    assert float(M.crps(one, t([0.0, 0.0]))) == 1.5


@pytest.mark.parametrize("family", ["laplace", "student_t", "normal_mixture", "independent"])
def test_crps_closed_forms_match_the_integral(family):
    rng = np.random.default_rng(5)
    mu, sd, y = rng.normal(size=8), rng.uniform(0.5, 2, 8), 2 * rng.normal(size=8)
    pred, cdf = {
        "laplace": (Laplace(t(mu), t(sd)), lambda z: st.laplace.cdf(z, mu, sd)),
        "student_t": (StudentT(3.5, t(mu), t(sd)), lambda z: st.t.cdf(z, 3.5, mu, sd)),
        "normal_mixture": (
            mixture([normal(mu, sd), normal(mu + 2, sd / 2)], torch.tensor([0.3, 0.7]).log()),
            lambda z: 0.3 * st.norm.cdf(z, mu, sd) + 0.7 * st.norm.cdf(z, mu + 2, sd / 2),
        ),
        "independent": (  # one CRPS per target
            Independent(Laplace(t(mu), t(sd)), 1),
            lambda z: st.laplace.cdf(z, mu, sd),
        ),
    }[family]
    want = [
        quad(lambda z: cdf(z)[i] ** 2, -np.inf, y[i], epsabs=1e-10)[0]
        + quad(lambda z: (1 - cdf(z)[i]) ** 2, y[i], np.inf, epsabs=1e-10)[0]
        for i in range(8)
    ]
    np.testing.assert_allclose(M.crps(pred, t(y), reduction="none").numpy(), want, atol=1e-7)


@pytest.mark.parametrize("df", [2.0, 1e3, 1e5, 1e7, 1e9])
def test_student_t_scores_in_single_precision(df):
    # log-gamma of a large df has no digits left for the difference that the scores need.
    y = np.array([0.0, 0.4, -3.0])
    pred, target = StudentT(df, torch.zeros(3), 1.0), torch.tensor(y, dtype=torch.float32)
    crps = [
        quad(lambda z: st.t.cdf(z, df) ** 2, -np.inf, v)[0]
        + quad(lambda z: st.t.sf(z, df) ** 2, v, np.inf)[0]
        for v in y
    ]
    for score, want in ((M.nll, -st.t.logpdf(y, df)), (M.crps, crps)):
        np.testing.assert_allclose(score(pred, target, reduction="none"), want, rtol=1e-6)
    far = torch.tensor([-1e20, 1e10, 1e20])  # the square of 1e20 overflows
    torch.testing.assert_close(M.crps(pred, far, reduction="none"), far.abs())


def _crps_by_quadrature(knots, cdf, y):
    lo, hi = min(knots[0], y), max(knots[-1], y)
    points = np.unique([*knots, y])

    def gap2(z):
        return (np.interp(z, knots, cdf, left=0.0, right=1.0) - (z >= y)) ** 2

    return quad(gap2, lo, hi, points=points, limit=400, epsabs=1e-12)[0]


@pytest.mark.parametrize("per_row", [False, True])
def test_crps_of_a_histogram_is_exact(per_row):
    rng = np.random.default_rng(3)
    edges = np.sort(rng.uniform(-2, 2, size=(20, 9) if per_row else 9), axis=-1)
    probs = rng.dirichlet(np.ones(8), 20)
    probs[:3] = np.eye(8)[:3]  # empty bins
    y = rng.uniform(-2.5, 2.5, size=20)
    y[0], y[1] = np.broadcast_to(edges, (20, 9))[0, 3], 9.0  # on an edge, outside the range
    got = M.crps(Histogram(t(edges), t(probs)), t(y), reduction="none").numpy()
    cdf = np.concatenate([np.zeros((20, 1)), probs.cumsum(1)], 1)
    grid = np.broadcast_to(edges, (20, 9))
    want = [_crps_by_quadrature(grid[i], cdf[i], y[i]) for i in range(20)]
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_crps_of_quantiles_is_exact_with_their_exponential_tails():
    rng = np.random.default_rng(4)
    levels = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    y = 2 * rng.normal(size=20)
    pred = QuantileDistribution(levels, t(rng.normal(size=(20, 1)) + st.norm.ppf(levels)))

    def gap2(z, i):
        cdf = pred.cdf(torch.full((20,), z, dtype=torch.float64))[i]
        return (float(cdf) - (z >= y[i])) ** 2

    want = []
    for i in range(20):
        knots = np.unique([-60.0, *pred.values[i].numpy(), y[i], 60.0])
        pieces = zip(knots[:-1], knots[1:], strict=True)
        want.append(sum(quad(gap2, a, b, args=(i,), epsabs=1e-10)[0] for a, b in pieces))
    np.testing.assert_allclose(M.crps(pred, t(y), reduction="none").numpy(), want, atol=1e-8)


def test_crps_of_ordered_classes_is_the_ranked_probability_score():
    rng = np.random.default_rng(6)
    probs, y = rng.dirichlet(np.ones(5), 40), rng.integers(0, 5, 40)
    k = np.arange(5)
    want = (probs * abs(k - y[:, None])).sum(1) - 0.5 * np.einsum(
        "ni,nj,ij->n", probs, probs, abs(k[:, None] - k)
    )
    logits = t(np.log(probs)).requires_grad_()
    got = M.crps(Categorical(logits=logits), torch.as_tensor(y), reduction="none")
    np.testing.assert_allclose(got.detach().numpy(), want, rtol=1e-10)
    got.sum().backward()  # a loss for the logits of ordered classes
    assert bool(logits.grad.any())
    members = Categorical(probs=t(rng.dirichlet(np.ones(5), (3, 40))))
    pooled = Categorical(probs=members.probs.mean(0))
    got, want = (M.crps(d, torch.as_tensor(y)) for d in (mixture(members, dim=0), pooled))
    torch.testing.assert_close(got, want)


def test_crps_without_a_cdf_is_estimated_without_bias():
    want = quad(lambda x: (st.gumbel_r.cdf(x) - (x >= 0.7)) ** 2, -10, 0.7)[0]
    want += quad(lambda x: (st.gumbel_r.cdf(x) - (x >= 0.7)) ** 2, 0.7, 40)[0]
    torch.manual_seed(0)
    y = t(np.full(20_000, 0.7))
    pred = _UsersLaw(Gumbel(torch.zeros_like(y), 1.0))
    for n_samples in (2, 256):
        got = M.crps(pred, y, n_samples=n_samples, reduction="none")
        assert abs(got.mean() - want) < 4 * got.std() / 20_000**0.5


def test_crps_of_draws_in_a_mixture_has_no_bias():
    torch.manual_seed(0)
    n, log_w = 40_000, torch.tensor([0.3, 0.7], dtype=torch.float64).log()
    y = 1.3 * torch.randn(n, dtype=torch.float64)
    known, other = Normal(torch.zeros_like(y), 1.0), Normal(torch.ones_like(y), 0.5)
    exact = M.crps(mixture([known, other], log_w), y, reduction="none")
    drawn = M.crps(mixture([known, Empirical(other.sample((10,)))], log_w), y, reduction="none")
    error = drawn - exact  # 0.7**2 * 0.28 / 10 = 0.014 if the ten draws were the distribution
    assert abs(float(error.mean())) < 3.5 * float(error.std()) / math.sqrt(n) < 0.003


def test_crps_of_a_vector_is_that_of_each_marginal():
    cov = torch.tensor([[1.0, 0.8], [0.8, 4.0]], dtype=torch.float64)
    mu, y = t(np.random.default_rng(0).normal(size=(2, 9, 2)))
    got = M.crps(MultivariateNormal(mu, cov), y, reduction="none")
    want = M.crps(Normal(mu, cov.diagonal().sqrt()), y, reduction="none")
    torch.testing.assert_close(got, want)


def test_pinball():
    rng = np.random.default_rng(9)
    y = rng.normal(size=120)
    levels = [0.1, 0.5, 0.8]
    q = y[:, None] + rng.normal(size=(120, 1)) + st.norm.ppf(levels)
    want = np.mean([skm.mean_pinball_loss(y, q[:, i], alpha=a) for i, a in enumerate(levels)])
    assert float(M.pinball(QuantileDistribution(levels, t(q)), t(y))) == pytest.approx(want)
    mu, sd, y = _gaussian()
    want = skm.mean_pinball_loss(y, st.norm.ppf(0.8, mu, sd), alpha=0.8)
    assert float(M.pinball(normal(mu, sd), t(y), levels=[0.8])) == pytest.approx(want, rel=1e-12)
    levels = np.arange(0.05, 1.0, 0.05)
    want = np.mean([skm.mean_pinball_loss(y, st.norm.ppf(a, mu, sd), alpha=a) for a in levels])
    assert float(M.pinball(normal(mu, sd), t(y))) == pytest.approx(want, rel=1e-7)


def test_cde_loss_of_a_fine_histogram_is_the_density_loss():
    rng = np.random.default_rng(13)
    mu, sd = rng.normal(size=100) / 2, rng.uniform(0.5, 1.5, 100)
    y = mu + sd * rng.normal(size=100)
    edges = np.linspace(-10, 10, 8001)
    probs = np.diff(st.norm.cdf(edges, mu[:, None], sd[:, None]), axis=-1)
    want = 1 / (2 * math.sqrt(math.pi) * sd) - 2 * st.norm.pdf(y, mu, sd)
    got = M.cde_loss(Histogram(t(edges), t(probs)), t(y), reduction="none")
    np.testing.assert_allclose(got.numpy(), want, atol=5e-3)
    with pytest.raises(TypeError, match="Histogram"):
        M.cde_loss(normal(mu, sd), t(y))


# ── vectors of targets ────────────────────────────────────────────────────────


def _vectors(n=60, d=3, seed=5):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, d, d))
    cov = a @ np.swapaxes(a, 1, 2) + 0.5 * np.eye(d)
    mean = rng.normal(size=(n, d))
    return mean, cov, mean + rng.normal(size=(n, d))


@pytest.mark.parametrize("block", [1 << 22, 1000])  # all at once; one row or 5 draws at once
def test_energy_and_variogram_scores_of_draws(monkeypatch, block):
    sr = pytest.importorskip("scoringrules", minversion="0.11")
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", block)
    rng = np.random.default_rng(5)
    draws, y = rng.normal(size=(30, 60, 3)), rng.normal(size=(60, 3))
    pred, rows = Empirical(t(draws), event_dims=1), np.swapaxes(draws, 0, 1)
    got = M.energy_score(pred, t(y), reduction="none").numpy()
    np.testing.assert_allclose(got, sr.es_ensemble(y, rows, estimator="fair"), rtol=1e-9)
    got = M.variogram_score(pred, t(y), reduction="none").numpy()
    want = sr.vs_ensemble(y, rows, p=0.5, estimator="nrg") / 2
    np.testing.assert_allclose(got, want, rtol=1e-9)


@pytest.mark.parametrize("beta", [0.5, 1.0, 1.5])
def test_energy_score_prefers_the_truth_for_every_beta(beta):
    g = torch.Generator().manual_seed(11)
    draws, y = torch.randn(500, 200, 3, generator=g), torch.randn(200, 3, generator=g)
    right, shifted = (Empirical(draws + b, event_dims=1) for b in (0.0, 0.5))
    assert 0 < M.energy_score(right, y, beta=beta) < M.energy_score(shifted, y, beta=beta)
    one = Empirical(torch.zeros(1, 1, 2), event_dims=1)
    assert float(M.energy_score(one, torch.tensor([[3.0, 4.0]]), beta=beta)) == pytest.approx(
        5.0**beta
    )
    with pytest.raises(ValueError, match="beta"):
        M.energy_score(right, y, beta=2.0)


def test_energy_score_keeps_float32_accuracy_far_from_the_origin():
    rng = np.random.default_rng(3)
    draws = torch.as_tensor(20 + 0.01 * rng.normal(size=(200, 50, 2)), dtype=torch.float32)
    y = torch.as_tensor(20 + 0.01 * rng.normal(size=(50, 2)), dtype=torch.float32)
    want = float(M.energy_score(Empirical(draws.double(), event_dims=1), y.double()))
    assert float(M.energy_score(Empirical(draws, event_dims=1), y)) == pytest.approx(want, rel=1e-4)


@pytest.mark.parametrize("p", [1.0, 2.0])
@pytest.mark.parametrize("family", ["full", "low_rank", "diagonal"])
def test_gaussian_variogram_closed_form_is_the_limit_of_draws(family, p):
    mean, cov, y = (t(v[:4]) for v in _vectors())
    if family == "full":
        pred = MultivariateNormal(mean, cov)
    elif family == "low_rank":
        pred = LowRankMultivariateNormal(mean, cov[..., :1], torch.ones_like(mean))
    else:
        pred = Independent(Normal(mean, cov.diagonal(dim1=1, dim2=2).sqrt()), 1)
    torch.manual_seed(0)
    draws = Empirical(pred.sample((100_000,)), event_dims=1)
    got = M.variogram_score(pred, y, p=p, reduction="none")
    want = M.variogram_score(draws, y, p=p, reduction="none")
    torch.testing.assert_close(got, want, rtol=0.05, atol=0.05)


def test_dawid_sebastiani_of_a_vector():
    mean, cov, y = _vectors()
    want = [
        np.linalg.slogdet(c)[1] + (v - m) @ np.linalg.solve(c, v - m)
        for m, c, v in zip(mean, cov, y)
    ]
    got = M.dawid_sebastiani(MultivariateNormal(t(mean), t(cov)), t(y), reduction="none")
    np.testing.assert_allclose(got.numpy(), want, rtol=1e-9)


# ── masks and weights ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "score",
    [
        M.nll,
        M.crps,
        M.dawid_sebastiani,
        partial(M.coverage, alpha=0.1),
        partial(M.interval_score, alpha=0.1),
    ],
)
def test_masked_rows_are_left_out(score):
    mu, sd, y = _gaussian(50)
    keep = np.arange(50) % 3 > 0
    w = np.random.default_rng(0).uniform(size=50)
    got = score(normal(mu, sd), t(y), mask=torch.as_tensor(keep), weights=t(w))
    want = score(normal(mu[keep], sd[keep]), t(y[keep]), weights=t(w[keep]))
    assert float(got) == pytest.approx(float(want), rel=1e-12)


def test_a_partly_observed_row_is_scored_by_its_marginal():
    mean, cov, y = _vectors(20)
    seen = np.random.default_rng(0).random((20, 3)) > 0.4
    seen[0] = False  # nothing observed
    want = [
        -st.multivariate_normal(m[s], c[np.ix_(s, s)]).logpdf(v[s])
        for m, c, v, s in zip(mean[1:], cov[1:], y[1:], seen[1:])
        if s.any()
    ]
    y[~seen] = np.nan
    got = M.nll(MultivariateNormal(t(mean), t(cov)), t(y), mask=torch.as_tensor(seen))
    assert float(got) == pytest.approx(np.mean(want), rel=1e-9)


class _UsersLaw(Distribution):
    """A law written by a user: plain tuples as shapes, a density and draws, nothing else."""

    arg_constraints = {}

    def __init__(self, law):
        self.law = law
        super().__init__(tuple(law.batch_shape), tuple(law.event_shape), validate_args=False)

    def log_prob(self, value):
        return self.law.log_prob(value)

    def sample(self, sample_shape=torch.Size()):
        return self.law.sample(sample_shape)


def test_a_law_of_the_user_is_scored():
    loc = torch.randn(50, 3)
    y, weights = loc + torch.randn(50, 3), torch.rand(50)
    gaussian = MultivariateNormal(loc, torch.eye(3))
    law = _UsersLaw(gaussian)
    assert float(M.nll(law, y, weights=weights)) == float(M.nll(gaussian, y, weights=weights))
    torch.testing.assert_close(
        M.energy_score(law, y), M.energy_score(gaussian, y), atol=0.05, rtol=0
    )
    torch.testing.assert_close(M.hpd_level(law, y), M.hpd_level(gaussian, y), atol=0.2, rtol=0)
    torch.testing.assert_close(M.crps(law, y), M.crps(gaussian, y), atol=0.03, rtol=0)
    torch.testing.assert_close(M.pit(law, y), M.pit(gaussian, y), atol=0.08, rtol=0)
    with pytest.raises(NotImplementedError, match="Empirical"):  # one target needs its CDF
        M.pit(_UsersLaw(Normal(loc, 1.0)), y)


def test_scores_reject_bare_tensors():
    for score in (M.nll, M.crps, M.energy_score, M.pit):
        with pytest.raises(TypeError, match="Empirical"):
            score(torch.zeros(3), torch.zeros(3))


# ── intervals ─────────────────────────────────────────────────────────────────


def _intervals(n=300):
    rng = np.random.default_rng(15)
    y, half = rng.normal(size=n), rng.uniform(0.2, 2.0, n)
    centre = y + rng.normal(size=n) * 0.8
    centre[0] = y[0] + half[0]  # on the lower bound: inside
    return centre - half, centre + half, y


def test_interval_scores_of_bounds():
    sr = pytest.importorskip("scoringrules", minversion="0.11")
    lo, hi, y = _intervals()
    pred = t(lo), t(hi)
    got = M.interval_score(pred, t(y), alpha=0.2, reduction="none").numpy()
    np.testing.assert_allclose(got, sr.interval_score(y, lo, hi, 0.2), rtol=1e-10)
    assert float(M.coverage(pred, t(y))) == pytest.approx(np.mean((lo <= y) & (y <= hi)))
    assert float(M.interval_width(pred)) == pytest.approx(np.mean(hi - lo))
    assert torch.equal(M.coverage(pred, t(y)[:, None]), M.coverage(pred, t(y)))
    with pytest.raises(ValueError, match="upper"):
        M.coverage((pred[1], pred[0]), t(y))


@pytest.mark.parametrize("alpha", [0.1, 0.32])
def test_interval_scores_of_a_distribution_use_its_central_interval(alpha):
    mu, sd, y = _gaussian()
    z = st.norm.ppf(1 - alpha / 2)
    pred, bounds = normal(mu, sd), (t(mu - z * sd), t(mu + z * sd))
    for score in (M.coverage, M.interval_score):
        want = score(bounds, t(y), alpha=alpha)
        assert float(score(pred, t(y), alpha=alpha)) == pytest.approx(float(want), rel=1e-10)
    assert float(M.interval_width(pred, alpha=alpha)) == pytest.approx(np.mean(2 * z * sd))


def test_no_interval_score_assumes_a_level():
    mu, sd, y = _gaussian()
    pred, bounds = normal(mu, sd), (t(mu - sd), t(mu + sd))
    for score in (M.coverage, M.interval_score, lambda p, y: M.interval_width(p)):
        with pytest.raises(ValueError, match="needs a level, such as alpha=0.1"):
            score(pred, t(y))
    with pytest.raises(ValueError, match="interval_score needs a level"):
        M.interval_score(bounds, t(y))  # its penalty is 2 / alpha
    inside = (mu - sd <= y) & (y <= mu + sd)
    assert float(M.coverage(bounds, t(y))) == inside.mean()


def test_scores_carry_gradients():
    y = torch.randn(20, dtype=torch.float64)
    scale = torch.ones(20, dtype=torch.float64, requires_grad=True)
    pred = StudentT(5.0, torch.zeros(20, dtype=torch.float64), scale)
    for score in (M.nll, M.crps, partial(M.interval_score, alpha=0.1), M.dawid_sebastiani):
        (grad,) = torch.autograd.grad(score(pred, y), scale)
        assert torch.isfinite(grad).all() and bool(grad.abs().sum() > 0), score
