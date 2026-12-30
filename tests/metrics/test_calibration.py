"""Calibration levels, their distances from uniform and simulation-based calibration."""

import math

import numpy as np
import pytest
import scipy.stats as st
import torch
from torch.distributions import Independent, MultivariateNormal, Normal, Poisson, StudentT

import torchregress.metrics as M
from torchregress.distributions import (
    Empirical,
    Histogram,
    QuantileDistribution,
    StudentTMixture,
    censor,
    mixture,
    tree_map,
    truncate,
)

from ._reference import normal, t

F64 = torch.float64


def _gaussian(n=500, seed=12, spread=1.3):
    rng = np.random.default_rng(seed)
    mu, sd = rng.normal(size=n), rng.uniform(0.5, 2, n)
    return mu, sd, mu + spread * sd * rng.normal(size=n)


# ── levels ────────────────────────────────────────────────────────────────────


def test_pit_is_the_cdf_for_every_family():
    mu, sd, y = _gaussian()
    np.testing.assert_allclose(M.pit(normal(mu, sd), t(y)), st.norm.cdf(y, mu, sd), rtol=1e-10)
    np.testing.assert_allclose(
        M.pit(StudentT(t(5.0), t(mu), t(sd)), t(y)), st.t.cdf(y, 5, mu, sd), rtol=1e-6
    )
    np.testing.assert_allclose(
        M.pit(mixture([normal(mu, sd), normal(mu + 1, sd)]), t(y)),
        (st.norm.cdf(y, mu, sd) + st.norm.cdf(y, mu + 1, sd)) / 2,
        rtol=1e-10,
    )
    cov = torch.tensor([[1.0, 0.8], [0.8, 4.0]], dtype=F64)  # one value per target
    np.testing.assert_allclose(
        M.pit(MultivariateNormal(t(np.c_[mu, mu]), cov), t(np.c_[y, y])),
        st.norm.cdf(np.c_[y, y], np.c_[mu, mu], [1.0, 2.0]),
        atol=1e-14,
    )


def _with_atoms(n):
    """Laws with point masses, for which the CDF at a draw is not uniform."""
    rng = np.random.default_rng(3)
    mu, rate, limit = t(rng.normal(size=n)), t(6 * rng.random(n)), t(rng.normal(size=n))
    some = torch.where(t(rng.random(n)) < 0.5, limit, math.inf)
    gauss, counts = Normal(mu, 1.0), torch.distributions.Poisson(rate)
    pairs = Normal(mu.reshape(-1, 2), 1.0)
    return {
        "right-censored": censor(gauss, high=some),
        "both sides": censor(gauss, low=-0.5, high=0.7),
        "counts": counts,
        "4 or more": censor(counts, high=4.0),
        "not zero": truncate(counts, low=1.0),
        "mixture": mixture([gauss, censor(StudentT(4.0, mu, 1.0), low=0.2)]),
        "stacked mixture": mixture([censor(gauss, low=0.2), censor(Normal(mu, 2.0), low=0.2)]),
        "two targets": Independent(censor(pairs, high=0.4), 1),
    }


@pytest.mark.parametrize("name", list(_with_atoms(2)))
def test_pit_is_uniform_with_point_masses(name):
    """Censored rows spread over the levels beyond their limit (D-calibration)."""
    dist = _with_atoms(20_000)[name]
    torch.manual_seed(0)
    u = M.pit(dist, dist.sample()).flatten()
    assert float(M.pit_ks(u)) < 1.63 / math.sqrt(20_000)  # 1% critical value


def test_pit_of_quantiles_is_uniform_when_calibrated():
    """The targets beyond the outer quantiles do not pile up at 0 and 1."""
    levels = torch.arange(0.05, 0.951, 0.05, dtype=F64)
    y = torch.randn(20_000, generator=torch.Generator().manual_seed(1), dtype=F64)
    pred = QuantileDistribution(levels, Normal(0.0, 1.0).icdf(levels).expand(20_000, -1))
    u = M.pit(pred, y)
    assert float(M.pit_ks(u)) < 1.63 / math.sqrt(20_000)  # 1% critical value
    assert 0 < float(u.min()) and float(u.max()) < 1


def test_hpd_level_of_gaussians():
    mu, sd, y = _gaussian()
    want = 2 * st.norm.cdf(np.abs(y - mu) / sd) - 1
    np.testing.assert_allclose(M.hpd_level(normal(mu, sd), t(y)), want, atol=1e-12)
    cov = t([[1.0, 0.6, 0.0], [0.6, 2.0, 0.3], [0.0, 0.3, 0.5]])
    y3 = torch.randn(50, 3, dtype=F64)
    q = np.einsum("ni,ij,nj->n", y3, np.linalg.inv(cov), y3)
    got = M.hpd_level(MultivariateNormal(torch.zeros(50, 3, dtype=F64), cov), y3)
    np.testing.assert_allclose(got, st.chi2.cdf(q, 3), atol=1e-10)
    diagonal = Independent(Normal(torch.zeros(50, 3, dtype=F64), 1.0), 1)
    np.testing.assert_allclose(
        M.hpd_level(diagonal, y3), st.chi2.cdf(y3.square().sum(1), 3), atol=1e-10
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hpd_level_counts_half_of_the_bin_of_the_target(dtype):
    gen, rows = torch.Generator().manual_seed(0), torch.arange(500)
    edges = (torch.rand(500, 13, generator=gen, dtype=dtype) + 0.1).cumsum(1)
    pred = Histogram(edges, torch.rand(500, 12, generator=gen, dtype=dtype))
    k = torch.randint(12, (500,), generator=gen)
    y = (edges[rows, k] + edges[rows, k + 1]) / 2
    higher = pred.density > pred.density[rows, k][:, None]
    want = (pred.probs * higher).sum(1) + pred.probs[rows, k] / 2
    torch.testing.assert_close(M.hpd_level(pred, y), want)


def test_equal_densities_are_ties_whatever_their_rounding():
    y = torch.linspace(-0.99, 1.99, 200, dtype=F64)
    flat = Histogram(torch.linspace(-1.0, 2.0, 31, dtype=F64), torch.ones(200, 30, dtype=F64))
    torch.testing.assert_close(M.hpd_level(flat, y), torch.full_like(y, 0.5))
    # Counts of 3 and 4 have the same probability at a rate of 4.
    level = M.hpd_level(Poisson(t([4.0, 4.0])), t([3.0, 4.0]), n_samples=4000)
    torch.testing.assert_close(level, torch.full_like(level, 0.1954), atol=0.02, rtol=0)


def test_hpd_level_of_a_histogram_and_from_draws():
    pred = Histogram(t([0.0, 1.0, 3.0, 4.0]), t([[0.5, 0.3, 0.2]] * 3))
    # densities 0.5, 0.15, 0.2: ties inside the target's own bin count half
    np.testing.assert_allclose(M.hpd_level(pred, t([0.5, 2.0, 3.5])), [0.25, 0.85, 0.6])
    mu, sd, y = _gaussian(60)
    torch.manual_seed(0)
    as_t = StudentTMixture(
        torch.zeros(60, 1, dtype=F64), t(mu)[:, None, None], scale_diag=t(sd)[:, None, None]
    )
    exact = M.hpd_level(normal(mu, sd), t(y))
    drawn = M.hpd_level(as_t, t(y)[:, None], n_samples=20_000)
    torch.testing.assert_close(drawn, exact, atol=0.02, rtol=0)
    with pytest.raises(NotImplementedError, match="tarp_level"):
        M.hpd_level(Empirical(torch.randn(10, 60)), t(y), n_samples=5)


def _posterior(n=4000, s=100, d=2, scale=1.0, shift=0.0, seed=0):
    """Exact draws of a Gaussian posterior, then rescaled and shifted; and the truth."""
    g = torch.Generator().manual_seed(seed)
    truth = torch.randn(n, d, generator=g)
    data = truth + torch.randn(n, d, generator=g)
    draws = data / 2 + shift + scale * math.sqrt(0.5) * torch.randn(s, n, d, generator=g)
    return Empirical(draws, event_dims=1), truth


def test_tarp_level_is_the_share_of_draws_closer_to_the_reference():
    rng = np.random.default_rng(7)
    draws, y, ref = rng.normal(size=(51, 20, 2)), rng.normal(size=(20, 2)), rng.normal(size=(20, 2))
    draws[0] = y  # a tie counts half
    near = np.linalg.norm(draws - ref, axis=2)
    own = np.linalg.norm(y - ref, axis=1)
    want = (near < own).mean(0) + 0.5 * (near == own).mean(0)
    pred = Empirical(t(draws), event_dims=1)
    np.testing.assert_allclose(M.tarp_level(pred, t(y), t(ref)), want)
    one = M.tarp_level(pred, t(y), t(ref[0]))  # one reference for every row
    np.testing.assert_allclose(one, M.tarp_level(pred, t(y), t(ref[:1]).expand(20, 2)))


@pytest.mark.parametrize("wrong", [{}, {"scale": 0.6}, {"scale": 1.6}, {"shift": 0.4}])
def test_tarp_and_sbc_flag_wrong_posteriors_only(wrong):
    pred, truth = _posterior(**wrong)
    reference = torch.randn(4000, 2, generator=torch.Generator().manual_seed(5))
    gap = float(M.pit_ks(M.tarp_level(pred, truth, reference)))
    p = M.rank_pvalues(M.sbc_ranks(pred, truth), 100)
    assert p.shape == (2,)
    if wrong:
        assert gap > 0.05 and float(p.max()) < 1e-6
    else:
        assert gap < 1.63 / math.sqrt(4000) and float(p.min()) > 0.01


# ── distance from uniform ─────────────────────────────────────────────────────


def test_pit_ks_matches_scipy():
    u = np.random.default_rng(0).beta(1.2, 1.0, 500)
    assert float(M.pit_ks(u)) == pytest.approx(st.kstest(u, "uniform").statistic, rel=1e-12)
    assert bool(M.pit_ks([]).isnan())
    for bad in ([float("nan")], [-0.1], [1.1]):
        with pytest.raises(ValueError, match="levels"):
            M.pit_ks(bad)


# ── nominal against empirical ─────────────────────────────────────────────────


def test_calibration_error_is_the_mean_gap_of_quantile_coverage():
    mu, sd, y = _gaussian(400)
    levels = np.array([0.1, 0.25, 0.5, 0.75, 0.9])

    def gap(tau, rows=slice(None), w=None):
        below = y[rows, None] <= st.norm.ppf(tau, mu[rows, None], sd[rows, None])
        return np.abs(np.average(below, axis=0, weights=w) - tau).mean()

    pred = normal(mu, sd)
    assert float(M.calibration_error(pred, t(y))) == pytest.approx(gap(np.linspace(0.05, 0.95, 19)))
    assert float(M.calibration_error(pred, t(y), levels=levels)) == pytest.approx(gap(levels))
    keep = np.arange(400) % 2 == 0
    w = np.random.default_rng(0).uniform(size=400)
    got = M.calibration_error(pred, t(y), levels=levels, mask=torch.as_tensor(keep), weights=t(w))
    assert float(got) == pytest.approx(gap(levels, keep, w[keep]))
    # A quantile set is checked at its own levels.
    q = QuantileDistribution(levels, t(st.norm.ppf(levels, mu[:, None], sd[:, None])))
    assert float(M.calibration_error(q, t(y))) == pytest.approx(gap(levels))
    vector = Independent(QuantileDistribution(levels, q.values[:, None]), 1)
    assert float(M.calibration_error(vector, t(y))) == pytest.approx(gap(levels))
    first = tree_map(lambda v: v[:200], q)  # a copy of the levels for each row
    assert float(M.calibration_error(first, t(y[:200]))) == pytest.approx(gap(levels, slice(200)))


def test_hpd_coverage():
    mu, sd, y = _gaussian()
    level = 2 * st.norm.cdf(np.abs(y - mu) / sd) - 1
    got = M.hpd_coverage(normal(mu, sd), t(y), credibility=[0.5, 0.9])
    np.testing.assert_allclose(got, [np.mean(level <= 0.5), np.mean(level <= 0.9)])
    assert M.hpd_coverage(normal(mu, sd), t(y), credibility=0.9).shape == (1,)


# ── simulation-based calibration ──────────────────────────────────────────────


def test_sbc_ranks_count_the_draws_below():
    rng = np.random.default_rng(1234)
    draws, truth = rng.normal(size=(41, 9, 2)), rng.normal(size=(9, 2))
    want = (draws < truth).sum(0)
    np.testing.assert_array_equal(M.sbc_ranks(Empirical(t(draws), event_dims=1), t(truth)), want)
    np.testing.assert_array_equal(
        M.sbc_ranks(Empirical(t(draws[..., 0])), t(truth[:, 0])), want[:, 0]
    )
    torch.manual_seed(0)
    drawn = M.sbc_ranks(Normal(torch.zeros(9), 1.0), torch.zeros(9), n_samples=1000)
    assert drawn.shape == (9,) and bool((drawn - 500).abs().max() < 100)


def test_sbc_ranks_break_ties_at_random():
    """Ranks of tied values are uniform, so a discrete target can be tested as well."""
    ties = Empirical(torch.zeros(9, 5000))
    ranks = M.sbc_ranks(ties, torch.zeros(5000))
    assert ranks.min() == 0 and ranks.max() == 9
    assert float(M.rank_pvalues(ranks, 9)) > 0.01
    assert torch.equal(ranks, M.sbc_ranks(ties, torch.zeros(5000)))  # one seed by default
    assert not torch.equal(ranks, M.sbc_ranks(ties, torch.zeros(5000), seed=1))
    counts = torch.distributions.Poisson(torch.full((5000,), 1.5))
    y = torch.poisson(counts.rate, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(1)
    assert float(M.rank_pvalues(M.sbc_ranks(counts, y, n_samples=99), 99)) > 0.01


@pytest.mark.parametrize("n_bins", [10, 7])
def test_rank_pvalues_match_scipy(n_bins):
    ranks = np.random.default_rng(99).integers(0, 10, size=(400, 2))
    edges = np.arange(n_bins + 1) * 10 // n_bins
    got = M.rank_pvalues(ranks, 9, n_bins=n_bins)
    for j in range(2):
        counts, _ = np.histogram(ranks[:, j], bins=np.r_[edges[:-1], 10.5])
        want = st.chisquare(counts, 400 * np.diff(edges) / 10).pvalue
        assert float(got[j]) == pytest.approx(want, rel=1e-6)
    assert M.rank_pvalues(ranks[:, 0], 9).shape == ()


def test_rank_pvalues_reject_what_they_cannot_test():
    ranks = np.random.default_rng(0).integers(0, 10, size=60)
    with pytest.raises(ValueError, match="expected ranks"):
        M.rank_pvalues(ranks[:20], 9, n_bins=10)
    with pytest.raises(ValueError, match="n_bins"):
        M.rank_pvalues(ranks, 9, n_bins=11)
    with pytest.raises(ValueError, match="n_samples"):
        M.rank_pvalues(ranks, 5)
