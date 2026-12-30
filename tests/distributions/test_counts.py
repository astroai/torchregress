"""Counts: the CDFs torch leaves out, integer intervals, the randomized PIT and the CRPS."""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest
import scoringrules
import torch
from scipy import stats
from torch.distributions import (
    Beta,
    Binomial,
    Categorical,
    Chi2,
    Gamma,
    Geometric,
    Independent,
    MixtureSameFamily,
    NegativeBinomial,
    Poisson,
)

from torchregress.distributions import ZeroInflatedPoisson, contains, interval
from torchregress.distributions._support import log_density
from torchregress.distributions._univariate import _cdf, _log_tail
from torchregress.metrics import crps, pit, pit_ks

F64 = torch.float64


def _t(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=F64)


COUNTS = {
    "Poisson": (Poisson(_t(3.7)), stats.poisson(3.7)),
    "Poisson_large": (Poisson(_t(5e4)), stats.poisson(5e4)),
    # torch counts successes before `total_count` failures, scipy the other way around.
    "NegativeBinomial": (NegativeBinomial(_t(2.5), probs=_t(0.6)), stats.nbinom(2.5, 0.4)),
    "Binomial": (Binomial(_t(12.0), probs=_t(0.3)), stats.binom(12, 0.3)),
}


@pytest.mark.parametrize("name", COUNTS)
def test_cdf_and_intervals_match_scipy(name) -> None:
    dist, ref = COUNTS[name]
    k = np.unique(np.concatenate([ref.ppf([1e-6, 0.01, 0.3, 0.5, 0.9, 1 - 1e-6]), [-3.0]]))
    for shift in (0.0, 0.4):  # flat between the integers
        got = _cdf(dist, torch.from_numpy(k + shift))
        torch.testing.assert_close(got, torch.from_numpy(ref.cdf(k)), rtol=1e-9, atol=1e-12)
    for alpha in (0.5, 0.1, 0.01):
        low, high = interval(dist, alpha=alpha)
        assert (low.item(), high.item()) == (ref.ppf(alpha / 2), ref.ppf(1 - alpha / 2))
        assert ref.cdf(high.item()) - ref.cdf(low.item() - 1) >= 1 - alpha


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("alpha", [0.3, 0.05, 2e-9])
def test_an_interval_leaves_out_no_more_than_asked(alpha: float, dtype: torch.dtype) -> None:
    """Its ends are the first count with enough mass up to it and the first with little enough
    above it: also where the range of the counts is a power of two, and for a tiny ``alpha``."""
    torch.manual_seed(0)
    n, r, p = 2.0 ** torch.randint(0, 6, (500,)), 60.0 * torch.rand(500).square(), torch.rand(500)
    n, r, p = n.to(dtype), r.to(dtype), p.to(dtype).clamp(0.02, 0.98)
    rate, prob = r.double().numpy(), p.double().numpy()
    for law, exact, zero in (
        (Binomial(n, probs=p), stats.binom(n.numpy(), prob), 0.0),
        (Poisson(r), stats.poisson(rate), 0.0),
        (NegativeBinomial(n, probs=p), stats.nbinom(n.numpy(), 1.0 - prob), 0.0),
        (Geometric(p), stats.nbinom(1, prob), 0.0),
        (ZeroInflatedPoisson(r, torch.logit(p)), stats.poisson(rate), prob),
    ):
        low, high = (end.numpy() for end in interval(law, alpha=alpha))
        upto, before = (zero + (1.0 - zero) * exact.cdf(k) for k in (low, low - 1.0))
        above, more = ((1.0 - zero) * exact.sf(k) for k in (high, high - 1.0))
        least, most = 0.5 * alpha * (1.0 - 1e-4), 0.5 * alpha * (1.0 + 1e-4)
        assert (upto >= least).all() and ((before < most) | (low == 0)).all()
        assert (above <= most).all() and ((more > least) | (high == 0)).all()


@pytest.mark.parametrize("size", [100.0, 1e5, 1e7])
def test_large_counts_and_shapes_in_single_precision(size: float) -> None:
    """Terms as large as the count cancel: torch's own densities are 0.2 nats off at 1e5."""
    n, zero = torch.tensor(size), torch.tensor(0.0)
    for law, exact in (
        (Poisson(n), stats.poisson(size)),
        (ZeroInflatedPoisson(n, torch.tensor(-40.0)), stats.poisson(size)),
        (NegativeBinomial(n, logits=zero), stats.nbinom(size, 0.5)),
        (Binomial(n, logits=zero), stats.binom(size, 0.5)),
        (Gamma(n, torch.tensor(1.0)), stats.gamma(size)),
        (Chi2(n), stats.chi2(size)),
        (Beta(n, n), stats.beta(size, size)),
    ):
        y = law.mean + law.stddev * torch.tensor([-2.0, 0.4, 3.0])
        counts = isinstance(exact.dist, stats.rv_discrete)
        y = y.round() if counts else y
        want = torch.from_numpy((exact.logpmf if counts else exact.logpdf)(y.double().numpy()))
        torch.testing.assert_close(log_density(law, y).double(), want, atol=2e-6, rtol=2e-7)


def test_tails_of_a_negative_binomial_with_a_large_mean() -> None:
    """``probs`` is within 1e-4 of 1, where single precision keeps three digits of ``1 - probs``."""
    logits = torch.tensor([9.0, 13.0])
    law = NegativeBinomial(torch.tensor([0.3, 4.0]), logits=logits)
    exact = stats.nbinom([0.3, 4.0], torch.sigmoid(-logits.double()).numpy())
    y = torch.tensor([2e4, 4e6])
    for upper, want in ((False, exact.logcdf(y.numpy())), (True, exact.logsf(y.numpy()))):
        got = _log_tail(law, y, upper).double()
        torch.testing.assert_close(got, torch.from_numpy(want), atol=0, rtol=1e-5)


def test_zero_inflated_and_mixed_counts() -> None:
    zip_ = ZeroInflatedPoisson(_t(2.5), _t(-0.8))
    k = torch.arange(-1.0, 12.0, dtype=F64)
    masses = torch.cat([_t(0.0)[None], zip_.log_prob(k[1:]).exp()])
    torch.testing.assert_close(zip_.cdf(k), masses.cumsum(0))
    mixed = MixtureSameFamily(
        Categorical(torch.tensor([0.3, 0.7])), Poisson(torch.tensor([1.0, 9.0]))
    )
    low, high = interval(mixed, alpha=0.1)
    assert low == low.round() and high == high.round()
    torch.manual_seed(0)
    assert contains(mixed, mixed.sample((20_000,)), alpha=0.1).float().mean() >= 0.9


def test_a_batch_of_counts_keeps_its_gradient() -> None:
    rate = torch.tensor([0.5, 3.0, 40.0], dtype=F64, requires_grad=True)
    y = torch.tensor([0.0, 5.0, 38.0], dtype=F64)
    _cdf(Poisson(rate), y).sum().backward()
    want = -torch.from_numpy(stats.poisson(rate.detach().numpy()).pmf(y.numpy()))
    torch.testing.assert_close(rate.grad, want)
    low, high = interval(Independent(Poisson(rate.expand(2, 3)), 1), alpha=0.1)
    assert low.shape == high.shape == (2, 3) and (low <= high).all()


def test_a_probability_of_zero_or_one_has_no_undefined_slope() -> None:
    """A rate of 0 and a certain success, where a network's output underflows or saturates."""
    y = torch.tensor([0.0, 1.0, 4.0], dtype=F64)
    for make, slope in (
        (Poisson, -1.0),
        (lambda t: ZeroInflatedPoisson(t, _t(0.0)), -0.5),
        (lambda t: Geometric(1.0 - t), -1.0),
    ):
        t = torch.zeros(3, dtype=F64, requires_grad=True)
        (grad,) = torch.autograd.grad(log_density(make(t), y)[0], t)
        assert log_density(make(t), y).tolist() == [0.0, -math.inf, -math.inf]
        assert grad.tolist() == [slope, 0.0, 0.0]
        for of in (_cdf, partial(_log_tail, upper=True), partial(_log_tail, upper=False)):
            (grad,) = torch.autograd.grad(of(make(t), y).sum(), t)
            assert grad.isfinite().all()


def test_the_probability_of_zero_falls_as_the_rate_leaves_zero() -> None:
    rate, k = torch.zeros(3, dtype=F64, requires_grad=True), torch.tensor([0.0, 1.0, 4.0])
    for of in (_cdf, partial(_log_tail, upper=False)):
        (grad,) = torch.autograd.grad(of(Poisson(rate), k.double()).sum(), rate)
        torch.testing.assert_close(grad, torch.tensor([-1.0, 0.0, 0.0], dtype=F64))


def test_the_randomized_pit_is_uniform() -> None:
    torch.manual_seed(0)
    rate = 0.2 + 4 * torch.rand(20_000)
    y = Poisson(rate).sample()
    levels = pit(Poisson(rate), y)
    assert pit_ks(levels) < 0.015  # the 1% critical value is 0.0115 without ties
    assert pit_ks(pit(Poisson(1.3 * rate), y)) > 0.05
    torch.testing.assert_close(levels, pit(Poisson(rate), y))  # the same seed


def test_poisson_crps_matches_scoringrules() -> None:
    rate = torch.tensor([0.3, 2.0, 7.5], dtype=F64)
    y = torch.tensor([0.0, 4.0, 5.0], dtype=F64)
    want = torch.tensor(
        [scoringrules.crps_poisson(b.item(), a.item()) for a, b in zip(rate, y, strict=True)]
    )
    torch.testing.assert_close(crps(Poisson(rate), y, reduction="none"), want.double())
    # E|X - y| - E|X - X'| / 2 by summing over the counts, also between two counts.
    k = np.arange(1200)
    for mean, value in ((2.0, 4.0), (2.0, 2.5), (2.0, -1.0), (800.0, 790.0)):
        p = stats.poisson(mean).pmf(k)
        brute = (p * np.abs(k - value)).sum() - 0.5 * (
            p[:, None] * p * np.abs(k[:, None] - k)
        ).sum()
        got = crps(Poisson(_t(mean)), _t(value))
        assert got.item() == pytest.approx(brute, rel=1e-9)


def test_count_cdfs_under_vmap() -> None:
    k = torch.arange(6.0)
    for make in (Poisson, lambda r: NegativeBinomial(r, probs=torch.tensor(0.4))):
        rate = torch.tensor([1.0, 4.0])
        got = torch.vmap(
            lambda r, make=make: _cdf(
                make(r, validate_args=False) if make is Poisson else make(r), k
            )
        )(rate)
        torch.testing.assert_close(got[1], _cdf(make(rate[1]), k))
