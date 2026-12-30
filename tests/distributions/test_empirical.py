"""``Empirical``, ``QuantileDistribution`` and ``Histogram``: predictions stored as numbers."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from scipy.stats import norm, rv_histogram
from torch import Tensor
from torch.distributions import AffineTransform, Distribution, ExpTransform, Normal

from torchregress.distributions import (
    Empirical,
    Histogram,
    QuantileDistribution,
    cdf,
    censor,
    convolve,
    interval,
    mixture,
    propagate,
    quantile,
    tree_map,
    truncate,
)
from torchregress.distributions._recalibrated import Reweighted
from torchregress.distributions._univariate import _cdf_ends, _normal_scores
from torchregress.metrics import crps, pit, pit_ks

F64 = torch.float64
LEVELS = torch.arange(1, 32, dtype=F64) / 32


def _quantiles(seed: int = 0) -> QuantileDistribution:
    """Three rows of eleven irregular quantiles."""
    gen = torch.Generator().manual_seed(seed)
    levels = torch.rand(12, generator=gen, dtype=F64).add(0.2).cumsum(0)
    steps = torch.rand(3, 11, generator=gen, dtype=F64) ** 2 + 0.05
    return QuantileDistribution(levels[:-1] / levels[-1], steps.cumsum(-1) - 2)


def _integral(density: Tensor, y: Tensor) -> Tensor:
    return torch.trapezoid(density, y, dim=0)


# ----------------------------------------------------------------------- draws


def test_draws_have_the_empirical_cdf_and_the_quantiles_of_one_more_draw() -> None:
    draws = torch.randn(101, 4, dtype=F64)
    dist = Empirical(draws)
    at = torch.randn(7, 4, dtype=F64)
    expected = (draws.unsqueeze(1) <= at).double().mean(0)
    torch.testing.assert_close(dist.cdf(at), expected)
    for level in (0.0, 0.025, 0.37, 1.0):
        q = torch.tensor(level, dtype=F64)
        expected = np.quantile(draws.numpy(), level, axis=0, method="weibull")
        torch.testing.assert_close(dist.icdf(q), torch.from_numpy(expected))
    torch.testing.assert_close(dist.mean, draws.mean(0))
    torch.testing.assert_close(dist.variance, draws.var(0))
    joint = Empirical(draws, event_dims=1)
    assert joint.batch_shape == () and joint.event_shape == (4,)
    torch.testing.assert_close(joint.covariance_matrix, torch.cov(draws.T))
    for call in (joint.cdf, joint.icdf):
        with pytest.raises(NotImplementedError, match="event_dims=0"):
            call(at)
    with pytest.raises(NotImplementedError, match="no density"):
        dist.log_prob(at)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, F64])
def test_shares_of_draws_count_ties_and_name_the_unknown(dtype: torch.dtype) -> None:
    draws = torch.randint(0, 4, (30, 5)).to(dtype)
    draws[3, 1] = math.nan
    dist = Empirical(draws)
    at = torch.arange(-1, 5).to(dtype).unsqueeze(-1)  # six values for every row
    below, upto = _cdf_ends(dist, at)
    for share, compare in ((below, torch.lt), (upto, torch.le), (dist.cdf(at), torch.le)):
        expected = compare(draws.unsqueeze(1), at).to(dtype).mean(0)
        expected[:, 1] = math.nan  # one draw of this row is NaN
        torch.testing.assert_close(share, expected, equal_nan=True)
    assert dist.cdf(torch.full((5,), math.nan, dtype=dtype)).isnan().all()
    one, five = Empirical(draws[:, :1]), at[:5, 0]  # five values widen its single row
    torch.testing.assert_close(one.cdf(five), one.cdf(at[:5])[:, 0])


def test_sorted_draws_are_kept_unless_they_carry_gradients() -> None:
    dist = Empirical(torch.randn(50, 3))
    q = torch.tensor(0.3)
    assert dist._ordered() is dist._ordered()
    draws = torch.randn(50, 3, requires_grad=True)
    dist = Empirical(draws)
    for _ in range(2):  # a kept graph would be gone the second time
        (grad,) = torch.autograd.grad(dist.icdf(q).sum(), draws)
        torch.testing.assert_close(grad.sum(0), torch.ones(3))


def test_the_axis_of_the_draws_can_be_anywhere() -> None:
    draws = torch.randn(5, 20, 3)  # rows, draws, targets
    dist = Empirical(draws, sample_dim=1, event_dims=1)
    assert dist.batch_shape == (5,) and dist.event_shape == (3,) and dist.n_samples == 20
    assert torch.equal(dist.sample((20,)), draws.movedim(1, 0))
    for bad in (3, -1):
        with pytest.raises(ValueError, match="does not fit samples"):
            Empirical(draws, event_dims=bad)
    with pytest.raises(ValueError, match="at least one axis"):
        Empirical(torch.tensor(1.0))


# ------------------------------------------------------------------- quantiles


def test_the_cdf_goes_through_the_quantiles_and_is_linear_between_them() -> None:
    dist = _quantiles()
    knots = dist.values.T  # [Q, 3]
    levels = dist.levels.unsqueeze(-1).expand(-1, 3)
    torch.testing.assert_close(dist.cdf(knots), levels)
    torch.testing.assert_close(dist.icdf(levels), knots)
    middle = (knots[1:] + knots[:-1]) / 2
    torch.testing.assert_close(dist.cdf(middle), (levels[1:] + levels[:-1]) / 2)
    slope = levels.diff(dim=0) / knots.diff(dim=0)
    torch.testing.assert_close(dist.log_prob(middle), slope.log())


def test_beyond_the_quantiles_the_tails_are_exponential() -> None:
    dist = QuantileDistribution(
        torch.tensor([0.1, 0.2, 0.8, 0.9], dtype=F64),
        torch.tensor([[-2.0, -1.0, 1.0, 3.0]], dtype=F64),
    )
    # The mass doubles between the two outer quantiles: one unit on the left, two on the right.
    left, right = 1.0 / math.log(2.0), 2.0 / math.log(2.0)
    at = torch.tensor([[-5.0], [6.0]], dtype=F64)
    expected = at.new_tensor([0.1 * math.exp(-3 / left), 1 - 0.1 * math.exp(-3 / right)])
    torch.testing.assert_close(dist.cdf(at)[:, 0], expected)
    density = at.new_tensor([0.1 / left * math.exp(-3 / left), 0.1 / right * math.exp(-3 / right)])
    torch.testing.assert_close(dist.log_prob(at)[:, 0], density.log())


def test_density_cdf_quantiles_and_moments_belong_together() -> None:
    dist = _quantiles()
    y = torch.linspace(-30, 30, 200_001, dtype=F64).unsqueeze(-1)
    density = dist.log_prob(y).exp()
    torch.testing.assert_close(_integral(density, y), torch.ones(3, dtype=F64), atol=5e-4, rtol=0)
    mean = _integral(density * y, y)
    torch.testing.assert_close(dist.mean, mean, atol=1e-3, rtol=0)
    spread = _integral(density * (y - mean) ** 2, y)
    torch.testing.assert_close(dist.variance, spread, atol=2e-3, rtol=0)
    u = torch.linspace(1e-9, 1 - 1e-9, 999, dtype=F64).unsqueeze(-1).expand(-1, 3)
    torch.testing.assert_close(dist.cdf(dist.icdf(u)), u)
    torch.manual_seed(0)
    draws = dist.sample((100_000,))
    torch.testing.assert_close(draws.mean(0), dist.mean, atol=0.02, rtol=0)
    assert float((dist.cdf(draws).mean(0) - 0.5).abs().max()) < 0.005


def test_crossed_and_tied_quantiles_become_valid() -> None:
    levels = torch.tensor([0.1, 0.5, 0.9], dtype=F64)
    ordered = QuantileDistribution(levels, torch.tensor([[-1.0, 0.0, 1.0]], dtype=F64))
    crossed = QuantileDistribution(levels, torch.tensor([[0.0, 1.0, -1.0]], dtype=F64))
    y = torch.linspace(-3, 3, 13, dtype=F64).unsqueeze(-1)
    torch.testing.assert_close(ordered.cdf(y), crossed.cdf(y))
    # A point mass: the density is high and finite, and the quantiles are its value.
    for dtype in (torch.float32, F64):
        atom = QuantileDistribution(levels, torch.full((1, 3), 1000.0, dtype=dtype))
        y = atom.icdf(torch.linspace(0.01, 0.99, 99, dtype=dtype).unsqueeze(-1))
        assert bool((y[9:-9] == 1000.0).all())
        assert bool(torch.isfinite(atom.log_prob(y)).all())
        torch.testing.assert_close(y, torch.full_like(y, 1000.0), rtol=1e-4, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("zero", [0.0, 4096.0])
def test_equal_quantiles_are_a_narrow_peak_around_their_value(
    zero: float, dtype: torch.dtype
) -> None:
    levels = torch.arange(1, 200, dtype=dtype) / 200
    values = zero + torch.arange(199.0, dtype=dtype).div(50, rounding_mode="floor")  # 0, 1, 2, 3
    dist = QuantileDistribution(levels, values)
    assert torch.equal(dist.values, values)
    apart = 1e-4 if zero == 0.0 or dtype == F64 else 0.03  # neighbouring numbers are 5e-4 apart
    ends = zero + torch.tensor([-apart, 0.0, apart], dtype=dtype)
    expected = torch.tensor([0.0, levels[49], levels[49]], dtype=dtype)
    torch.testing.assert_close(dist.cdf(ends), expected, rtol=0.0, atol=2e-2)
    assert bool(torch.isfinite(dist.log_prob(values)).all())


@pytest.mark.parametrize("limit", [0.0, 2.5])
def test_the_cdf_rises_through_equal_and_nearly_equal_quantiles(limit: float) -> None:
    # As from boosted trees at the limit of a target: some equal, others off by rounding.
    levels = torch.tensor([0.05, 0.25, 0.5, 0.6, 0.75, 0.9, 0.95, 0.975, 0.99], dtype=F64)
    off = torch.tensor([-3.0, -1.0, -6e-7, -4e-7, -2e-7, -2e-12, 0.0, 0.0, 0.06], dtype=F64)
    dist = QuantileDistribution(levels, limit + off)
    u = torch.linspace(0.001, 0.999, 999, dtype=F64)
    x = dist.icdf(u)
    assert bool((x.diff() >= 0.0).all())
    below, upto = _cdf_ends(dist, x)
    assert bool(((below <= u + 1e-3) & (u <= upto + 1e-3)).all())
    torch.testing.assert_close(dist.cdf(dist.values[:6]), levels[:6], atol=1e-3, rtol=0.0)
    torch.testing.assert_close(dist.cdf(dist.values[6]), levels[7])
    y = torch.cat([x, limit + torch.tensor([-1e-14, 1e-14], dtype=F64)]).sort().values
    assert bool((dist.cdf(y).diff() >= 0.0).all())


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_the_value_of_several_quantiles_is_a_point_mass(dtype: torch.dtype) -> None:
    # An amount: zero with probability 0.6, else exponential.
    levels = torch.arange(1, 100, dtype=dtype) / 100
    units = torch.tensor([[1.0], [1e-17]], dtype=dtype)
    amounts = torch.where(levels < 0.605, 0.0, -torch.log((1 - levels) / 0.4))
    dist = QuantileDistribution(levels, amounts * units)
    zero = torch.zeros(2, dtype=dtype)
    below, upto = _cdf_ends(dist, zero)
    torch.testing.assert_close(below, zero + levels[0])
    torch.testing.assert_close(upto, zero + 0.6)
    assert torch.equal(dist.cdf(zero), upto) and torch.equal(dist.icdf(zero + 0.3), zero)
    draws = dist.sample((20_000,))
    assert abs(float((draws == 0.0).double().mean()) - 0.59) < 0.01  # one level lies below zero
    # An interval holds zero wherever its end falls among the zeros, and nothing else moves.
    for alpha in (0.05, 0.5, 0.9, 1.0 - 1e-3):
        lower, upper = interval(dist, alpha=alpha)
        assert bool((lower <= 0.0).all() and (upper >= 0.0).all())
        torch.testing.assert_close(lower / dist.values[:, -1], zero, rtol=0.0, atol=1e-4)
    # The PIT of zeros is uniform up to 0.6.
    many = tree_map(lambda t: t[:1].expand((4000,) + t.shape[1:]), dist)
    u = pit(many, torch.zeros(4000, dtype=dtype))
    assert 0.0 < float(u.min()) < 0.02 and 0.58 < float(u.max()) < 0.61
    assert abs(float(u.mean()) - 0.305) < 0.01


@pytest.mark.parametrize("n", [19, 20, 100])
def test_intervals_of_draws_cover_one_more_draw(n: int) -> None:
    z = torch.randn(n + 1, 40_000, generator=torch.Generator().manual_seed(n))
    for alpha in (0.1, 0.4):
        lower, upper = interval(Empirical(z[:n]), alpha=alpha)
        cover = float(((z[n] >= lower) & (z[n] <= upper)).double().mean())
        assert cover == pytest.approx(1.0 - alpha, abs=0.006)
    if n == 19:
        ends = z[:n].amin(0), z[:n].amax(0)
        torch.testing.assert_close(interval(Empirical(z[:n]), alpha=0.1), ends)


def test_the_pit_among_draws() -> None:
    draws = Empirical(torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 5.0]).unsqueeze(1))
    y = torch.tensor([0.0, 1.0, 2.0, 4.0, 6.0, -1.0]).unsqueeze(1)
    below, upto = _cdf_ends(draws, y)
    torch.testing.assert_close(below[:, 0], torch.tensor([0.0, 3.0, 5.0, 7.0, 8.0, 0.0]) / 8)
    torch.testing.assert_close(upto[:, 0], torch.tensor([3.0, 5.0, 6.0, 7.0, 8.0, 0.0]) / 8)
    many = Empirical(draws.samples.expand(8, 5000))
    for value, first, last in ((0.0, 0, 4), (1.0, 3, 6), (4.0, 7, 8), (6.0, 8, 9), (-1.0, 0, 1)):
        u = pit(many, torch.full((5000,), value))
        torch.testing.assert_close(u.min(), torch.tensor(first / 9), rtol=0.0, atol=1e-3)
        torch.testing.assert_close(u.max(), torch.tensor(last / 9), rtol=0.0, atol=1e-3)
    # Uniform for one more draw, however few there are and however many are equal.
    g = torch.Generator().manual_seed(0)
    for z in (torch.randn(5, 20_000, generator=g), torch.poisson(torch.ones(5, 20_000), g)):
        assert float(pit_ks(pit(Empirical(z[:4]), z[4]))) < 0.012


LIMITS: dict[str, tuple[Callable[[Empirical], Distribution], Callable[[Tensor], Tensor]]] = {
    "truncated": (
        lambda d: truncate(d, low=0.0, high=2.0),
        lambda x: x[(x >= 0.0) & (x <= 2.0)],
    ),
    "above only": (lambda d: truncate(d, low=0.0), lambda x: x[x >= 0.0]),
    "censored": (lambda d: censor(d, low=0.0, high=2.0), lambda x: x.clamp(0.0, 2.0)),
    "truncated, then censored": (
        lambda d: censor(truncate(d, low=-1.0), high=1.0),
        lambda x: x[x >= -1.0].clamp(max=1.0),
    ),
}


@pytest.mark.parametrize("name", LIMITS)
def test_draws_between_limits(name: str) -> None:
    """Those left, some of them at a limit, are draws like any others."""
    gen = torch.Generator().manual_seed(3)
    x = torch.cat([torch.randn(40, 6, generator=gen), torch.randint(-2, 4, (30, 6), generator=gen)])
    y, levels = (
        torch.tensor([-0.3, 0.0, 0.4, 1.0, 2.0, 2.5]).double(),
        torch.linspace(0.01, 0.99, 9),
    )
    limit, left = LIMITS[name]
    d = limit(Empirical(x.double()))
    drawn = d.sample((2000,))
    for i in range(6):
        want, row = Empirical(left(x[:, i].double())), tree_map(lambda t, i=i: t[i], d)
        assert set(drawn[:, i].tolist()) == set(want.samples.tolist())
        for got, value in (
            (cdf(d, y)[i], cdf(want, y[i])),
            (crps(d, y, reduction="none")[i], crps(want, y[i])),
            (quantile(d, levels)[:, i], quantile(want, levels)),
            (pit(row, y[i].expand(50)), pit(want, y[i].expand(50))),
        ):
            torch.testing.assert_close(got, value, rtol=1e-12, atol=1e-12)
        if "censored" not in name:  # which has no mean
            for got, value in ((d.mean[i], want.mean), (d.stddev[i], want.stddev)):
                torch.testing.assert_close(got, value, rtol=1e-12, atol=1e-12)


def test_a_truncation_that_leaves_no_draw() -> None:
    x = torch.tensor([[0.0, 5.0], [1.0, 6.0], [2.0, 7.0]], dtype=F64)
    d, y = truncate(Empirical(x), high=3.0), torch.ones(2, dtype=F64)
    for value in (d.mean, d.stddev, cdf(d, y), crps(d, y, reduction="none"), d.sample()):
        assert value.isnan().tolist() == [False, True]
    assert quantile(d, 0.5).isnan().tolist() == [False, True]
    slope = torch.autograd.grad(truncate(Empirical(x.requires_grad_()), high=1.0).mean[0], x)[0]
    torch.testing.assert_close(slope[:, 0], torch.tensor([0.5, 0.5, 0.0], dtype=F64))


EDGES = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.5], dtype=F64)
LOG_RATIO = torch.tensor([1.5, -0.5, 1.0, -2.0, 0.3, 2.0], dtype=F64)
DOWN = AffineTransform(0.5, -2.0)


def _shifted(d: Distribution) -> Distribution:
    """``d`` after a label shift: a factor for each bin, which holds its upper edge."""
    return Reweighted.by_bin(d, EDGES.to(torch.get_default_dtype()), LOG_RATIO)


def _ratio(x: Tensor) -> Tensor:
    return LOG_RATIO.exp()[torch.searchsorted(EDGES, x)]


def _mixed(d: Any) -> Distribution:
    """A mixture of 25 of the draws and of the 15 others, one higher."""
    parts = [Empirical(d.samples[:25]), Empirical(d.samples[25:] + 1.0)]
    return mixture(parts, d.samples.new_tensor([0.3, 0.7]).log())


def _of_two(x: Tensor) -> tuple[Tensor, Tensor]:
    share = torch.tensor([0.3 / 25] * 25 + [0.7 / 15] * 15, dtype=F64)
    return torch.cat([x[:25], x[25:] + 1.0]), share[:, None].expand_as(x)


# The law of the draws, and what it is made of: values and their weights.
WEIGHTED: dict[str, tuple[Callable[[Any], Any], Callable[[Tensor], tuple[Tensor, Tensor]]]] = {
    "shifted": (_shifted, lambda x: (x, _ratio(x))),
    "truncated, shifted": (
        lambda d: _shifted(truncate(d, low=-0.7, high=1.5)),
        lambda x: (x, _ratio(x) * (x >= -0.7) * (x <= 1.5)),
    ),
    "shifted, truncated": (
        lambda d: truncate(_shifted(d), low=-0.5),
        lambda x: (x, _ratio(x) * (x >= -0.5)),
    ),
    "censored, shifted": (
        lambda d: _shifted(censor(d, high=0.5)),
        lambda x: (x.clamp(max=0.5), _ratio(x.clamp(max=0.5))),
    ),
    "shifted, censored": (
        lambda d: censor(_shifted(d), low=-0.5, high=0.5),
        lambda x: (x.clamp(-0.5, 0.5), _ratio(x)),
    ),
    "shifted twice": (lambda d: _shifted(_shifted(d)), lambda x: (x, _ratio(x) ** 2)),
    "a map of truncated ones": (
        lambda d: propagate(ExpTransform().inv, truncate(d, low=0.2, high=1.2)),
        lambda x: (x.clamp_min(1e-9).log(), (x >= 0.2).double() * (x <= 1.2)),
    ),
    "turned round, shifted": (
        lambda d: _shifted(propagate(DOWN, truncate(d, high=1.0))),
        lambda x: (0.5 - 2.0 * x, _ratio(0.5 - 2.0 * x) * (x <= 1.0)),
    ),
    "shifted, turned round": (
        lambda d: propagate(DOWN, _shifted(d)),
        lambda x: (0.5 - 2.0 * x, _ratio(x)),
    ),
    "mixture": (_mixed, _of_two),
    "mixture, shifted": (
        lambda d: _shifted(_mixed(d)),
        lambda x: (_of_two(x)[0], _of_two(x)[1] * _ratio(_of_two(x)[0])),
    ),
    "mixture, truncated": (
        lambda d: truncate(_mixed(d), low=0.0),
        lambda x: (_of_two(x)[0], _of_two(x)[1] * (_of_two(x)[0] >= 0.0)),
    ),
    "mixture, censored, turned round": (
        lambda d: propagate(DOWN, censor(_mixed(d), low=0.0)),
        lambda x: (0.5 - 2.0 * _of_two(x)[0].clamp(min=0.0), _of_two(x)[1]),
    ),
}


def _apart(v: Tensor, w: Tensor, name: str, power: int = 1) -> Tensor:
    """Half the mean distance, or squared distance, of two independent draws. A pair of a draw with
    itself stands for two draws of the same component."""
    pairs = 0.5 * w.unsqueeze(1) * w * (v.unsqueeze(1) - v).abs() ** power
    out = pairs.sum((0, 1))
    for own in (slice(25), slice(25, 40)) if "mixture" in name else (slice(40),):
        same = w[own].square().sum(0)
        out = out + pairs[own, own].sum((0, 1)) * same / (w[own].sum(0).square() - same)
    return out


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("name", WEIGHTED)
def test_draws_with_weights(name: str, dtype: torch.dtype) -> None:
    """Sums over the draws, which each have a weight: the scores and the variance over the pairs of
    different ones, as for draws of equal weight. Random values are among them as often."""
    gen, tol = torch.Generator().manual_seed(5), 1e-11 if dtype is F64 else 3e-5
    x = torch.randn(40, 6, generator=gen, dtype=F64)
    x[:, ::2] = 0.5 * (2.0 * x[:, ::2]).round() + 0.0  # many are equal, or at an edge or a limit
    make, parts = WEIGHTED[name]
    d, (v, w) = make(Empirical(x.to(dtype))), parts(x)
    w = w / w.sum(0)
    y = v[w.argmax(0), torch.arange(6)] + torch.tensor([0.0, 0.1, 0.0, -0.3, 1.0, 0.0])

    def close(got: Tensor, want: Tensor) -> None:
        torch.testing.assert_close(got.to(F64), want, rtol=tol, atol=tol)

    upto = (w * (v <= y)).sum(0)
    close(cdf(d, y.to(dtype)), upto)
    score = (w * (v - y).abs()).sum(0) - _apart(v, w, name)
    close(crps(d, y.to(dtype), reduction="none"), score)
    if "censored" not in name:  # which has no mean
        close(d.mean, (w * v).sum(0))
        if name != "mixture":  # which adds the variance of the means
            close(d.variance, _apart(v, w, name, 2))
    noisy = (w * (Normal(v, 0.3).log_prob(y)).exp()).sum(0)
    close(convolve(d, Normal(torch.zeros(6, dtype=dtype), 0.3)).log_prob(y.to(dtype)).exp(), noisy)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        drawn = d.sample((4000,)).to(F64)
    assert ((drawn[:200].unsqueeze(1) - v).abs().amin(1) < 1e-6).all()
    assert ((drawn <= y + 1e-6).double().mean(0) - upto).abs().max() < 0.04


@pytest.mark.parametrize("name", WEIGHTED)
def test_slopes_of_draws_with_weights(name: str) -> None:
    make, parts = WEIGHTED[name]
    x = torch.randn(40, 6, generator=torch.Generator().manual_seed(6), dtype=F64)
    y = torch.tensor([-0.4, -0.1, 0.0, 0.2, 0.4, 3.0], dtype=F64)

    def score(x: Tensor) -> Tensor:
        v, w = parts(x)
        w = w / w.sum(0)
        return (w * (v - y).abs()).sum(0) - _apart(v, w, name)

    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    crps(make(Empirical(a)), y, reduction="sum").backward()
    score(b).sum().backward()
    torch.testing.assert_close(a.grad, b.grad, rtol=0.0, atol=1e-12)


def test_a_mixture_of_draws_has_their_quantiles() -> None:
    """Those of all of them together if they count the same, so that its intervals cover one more
    draw from few of them, and so they do with other weights."""
    z = torch.randn(11, 40_000, generator=torch.Generator().manual_seed(0), dtype=F64)
    q = torch.linspace(0.02, 0.98, 25, dtype=F64)
    for k in (5, 3):  # as many draws in both parts, or not
        parts = [Empirical(z[:k]), Empirical(z[k:10])]
        d = mixture(parts, z.new_tensor([k, 10.0 - k]).log())
        torch.testing.assert_close(quantile(d, q), quantile(Empirical(z[:10]), q))
        for share in (0.5, 0.3):
            d = mixture(parts, z.new_tensor([share, 1.0 - share]).log())
            lower, upper = interval(d, alpha=0.2)
            cover = ((z[10] >= lower) & (z[10] <= upper)).double().mean()
            assert float(cover) == pytest.approx(0.8, abs=0.02)


@pytest.mark.parametrize("name", ["mixture", "mixture, truncated", "mixture, shifted"])
def test_slopes_of_the_quantiles_of_weighted_draws(name: str) -> None:
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(40, 3, generator=gen, dtype=F64).requires_grad_()
    logits = torch.randn(3, 2, generator=gen, dtype=F64).requires_grad_()

    def ends(x: Tensor, logits: Tensor) -> Tensor:
        d = mixture([Empirical(x[:25]), Empirical(x[25:] + 1.0)], logits)
        d = truncate(d, low=0.0) if "truncated" in name else d
        return quantile(_shifted(d) if "shifted" in name else d, [0.03, 0.4, 0.98])

    assert torch.autograd.gradcheck(ends, (x, logits), eps=1e-7, atol=1e-5)


def test_quantiles_among_infinite_draws() -> None:
    """The logarithm of zeros: infinite up to the first draw that is not, and never NaN."""
    x = torch.tensor([-math.inf, -math.inf, -math.inf, 1.0, 2.0], dtype=F64)
    q = torch.tensor([0.1, 0.4, 0.6, 0.7, 0.75, 0.9], dtype=F64)
    want = torch.tensor([-math.inf] * 3 + [1.2, 1.5, 2.0], dtype=F64)
    halves = mixture([Empirical(x[:3]), Empirical(x[3:])], x.new_tensor([3.0, 2.0]).log())
    for d in (Empirical(x), truncate(Empirical(x), high=3.0), halves):
        torch.testing.assert_close(quantile(d, q), want)
        torch.testing.assert_close(-quantile(propagate(DOWN, d), 1.0 - q), -DOWN(want))


def test_the_pit_among_draws_with_weights() -> None:
    """Draws of equal weight count as in an ``Empirical`` of those that are left, and a truncation
    is a weight of 0."""
    gen = torch.Generator().manual_seed(1)
    x, y = torch.randn(20, 500, generator=gen), 0.2 + torch.rand(500, generator=gen)
    ratio = torch.tensor([-math.inf, 0.0])
    weighted = Reweighted.by_bin(Empirical(x), torch.tensor([0.2]), ratio)
    torch.testing.assert_close(pit(weighted, y), pit(truncate(Empirical(x), low=0.2), y))


def test_outer_quantiles_that_coincide_do_not_end_the_density() -> None:
    values = Normal(0.0, 1.0).icdf(LEVELS)
    exact = QuantileDistribution(LEVELS, values)
    values = values.clone()
    values[1], values[-2] = values[0] + 1e-3, values[-1] - 1e-3
    collapsed = QuantileDistribution(LEVELS, values)
    # Half the scale tau / phi(z) of the normal tail with the same interquartile range.
    z = norm.ppf(1 / 32)
    floor = 0.5 * (1 / 32) / norm.pdf(z)
    for sign in (-1.0, 1.0):
        y = torch.tensor(sign * (2.0 - z), dtype=F64)  # two units beyond the last quantile
        expected = math.log(1 / 32 / floor) - 2.0 / floor
        assert float(collapsed.log_prob(y)) == pytest.approx(expected, rel=1e-3)
        # The tail through two exact quantiles is wider than the floor, which leaves it alone.
        scale = float(exact.values[1] - exact.values[0]) / math.log(2.0)
        assert float(exact.log_prob(y)) == pytest.approx(math.log(1 / 32 / scale) - 2.0 / scale)
        assert scale > floor


def test_draws_become_a_density_with_a_few_dozen_levels() -> None:
    torch.manual_seed(0)
    draws, y = torch.randn(200, 4000, dtype=F64), torch.randn(4000, dtype=F64)
    levels = torch.arange(1, 28, dtype=F64) / 28
    dist = QuantileDistribution(levels, draws.quantile(levels, 0).movedim(0, -1))
    loss = (Normal(0.0, 1.0).log_prob(y) - dist.log_prob(y)).mean()
    assert 0.02 < float(loss) < 0.12  # with one level per draw: 1 - gamma = 0.42
    every = torch.arange(1, 201, dtype=F64) / 201
    dense = QuantileDistribution(every, draws.sort(0).values.movedim(0, -1))
    loss = (Normal(0.0, 1.0).log_prob(y) - dense.log_prob(y)).mean()
    assert float(loss) == pytest.approx(1 - 0.5772, abs=0.06)


def test_quantiles_are_checked() -> None:
    with pytest.raises(ValueError, match="strictly increasing inside"):
        QuantileDistribution([0.0, 0.5], torch.zeros(2))
    with pytest.raises(
        ValueError, match=r"strictly increasing inside \(0, 1\), got \[10.0, 90.0\]"
    ):
        QuantileDistribution([10, 90], torch.zeros(2))
    with pytest.raises(ValueError, match="at least two entries"):
        QuantileDistribution([0.5], torch.zeros(1))
    with pytest.raises(ValueError, match=r"one quantile per level \(2\)"):
        QuantileDistribution([0.4, 0.5], torch.zeros(5, 3))


# ------------------------------------------------------------------ histograms


def test_a_histogram_is_that_of_scipy() -> None:
    edges = torch.tensor([-1.0, 0.0, 1.0, 3.0, 4.0], dtype=F64)
    counts = torch.tensor([[2.0, 0.0, 5.0, 3.0], [1.0, 1.0, 1.0, 1.0]], dtype=F64)
    dist = Histogram(edges, counts)
    y = torch.linspace(-2, 5, 71, dtype=F64) + 1e-3
    u = torch.linspace(0.01, 0.99, 37, dtype=F64)
    for i in range(2):
        ref = rv_histogram((counts[i].numpy(), edges.numpy()), density=False)
        row = Histogram(edges, counts[i])
        for ours, theirs in (
            (row.cdf(y), ref.cdf(y)),
            (row.log_prob(y).exp(), ref.pdf(y)),
            (row.icdf(u), ref.ppf(u)),
            (dist.mean[i], ref.mean()),
            (dist.variance[i], ref.var()),
        ):
            torch.testing.assert_close(ours, torch.as_tensor(theirs, dtype=F64))
    # Both ends belong to the support, and nothing beyond them.
    ends = dist.log_prob(torch.tensor([[-1.0], [4.0], [-1.01], [4.01]], dtype=F64))
    assert bool(torch.isfinite(ends[:2]).all()) and bool((ends[2:] == -math.inf).all())
    torch.manual_seed(0)
    draws = dist.sample((50_000,))[:, 0]
    assert bool(((draws <= 0.0) | (draws >= 1.0)).all())  # the empty bin stays empty
    torch.testing.assert_close(draws.mean(), dist.mean[0], atol=0.03, rtol=0)


def test_a_narrow_histogram_with_edges_far_out_keeps_the_digits_of_its_spread() -> None:
    edges = torch.cat(
        [torch.tensor([-2000.0]), torch.linspace(0.99, 1.01, 41), torch.tensor([9.0])]
    )
    probs = torch.cat([torch.zeros(1), torch.rand(40), torch.zeros(1)])
    single, exact = (Histogram(edges.to(t), probs.to(t)) for t in (torch.float32, F64))
    torch.testing.assert_close(single.stddev.double(), exact.stddev, rtol=1e-4, atol=0)
    torch.testing.assert_close(single.mean.double(), exact.mean, rtol=1e-6, atol=0)


def test_normal_scores_are_infinite_outside_a_histogram() -> None:
    dist = Histogram(torch.tensor([0.0, 1.0, 2.0]), torch.tensor([[0.5, 0.5]]).expand(5, -1))
    y = torch.tensor([-1.0, 0.0, 1.0, 2.0, 3.0])
    inf = math.inf
    assert _normal_scores(dist, y).tolist() == pytest.approx([-inf, -inf, 0.0, inf, inf], abs=1e-6)


def test_tails_replace_the_outer_bins_of_a_histogram() -> None:
    edges = torch.tensor([-9.0, -1.0, 0.0, 1.0, 9.0], dtype=F64)
    h = Histogram(edges, torch.tensor([[0.1, 0.4, 0.3, 0.2]], dtype=F64))
    dist = QuantileDistribution(h.cdf_knots[..., 1:-1], h.edges[..., 1:-1])
    inside = torch.linspace(-1, 1, 11, dtype=F64).unsqueeze(-1)
    torch.testing.assert_close(dist.cdf(inside), h.cdf(inside))
    assert bool(torch.isfinite(dist.log_prob(torch.tensor([[-50.0], [50.0]], dtype=F64))).all())


def test_histograms_are_checked() -> None:
    edges = torch.tensor([0.0, 1.0, 2.0])
    for bad_edges, probs, message in (
        (edges.flip(0), torch.ones(2), "edges must be strictly increasing"),
        (edges, torch.tensor([1.0, -1.0]), "non-negative"),
        (edges, torch.zeros(3, 2), "every row of probs needs positive mass"),
        (edges, torch.ones(3), "one more entry than probs"),
    ):
        with pytest.raises(ValueError, match=message):
            Histogram(bad_edges, probs)


# ------------------------------------------------------------ rows and gradients


@pytest.mark.parametrize("kind", ["quantiles", "histogram"])
def test_rows_with_their_own_knots_and_shared_ones(kind: str) -> None:
    if kind == "quantiles":
        dist = _quantiles()
        rows = QuantileDistribution(dist.levels.expand(3, -1).clone(), dist.values)
    else:
        edges = torch.tensor([0.0, 1.0, 1.5, 4.0], dtype=F64)
        dist = Histogram(edges, torch.rand(3, 3, dtype=F64) + 0.1)
        rows = Histogram(edges.expand(3, -1).clone(), dist.probs)
    y = 3 * torch.rand(6, 3, dtype=F64)
    for name in ("cdf", "log_prob"):
        torch.testing.assert_close(getattr(rows, name)(y), getattr(dist, name)(y))
    grown = dist.expand((2, 3))
    torch.testing.assert_close(grown.cdf(y[:2]), dist.cdf(y[:2]))
    torch.testing.assert_close(dist.cdf(torch.tensor(1.2, dtype=F64)), dist.cdf(y * 0 + 1.2)[0])


def test_gradients_of_the_scores_reach_the_quantiles_and_the_masses() -> None:
    values = torch.randn(4, 9, dtype=F64).sort(-1).values.requires_grad_()
    levels = torch.arange(1, 10, dtype=F64) / 10
    y = torch.tensor([-4.0, 0.1, 0.2, 5.0], dtype=F64)

    def score(v: Tensor) -> Tensor:
        dist = QuantileDistribution(levels, v, validate_args=False)
        return torch.cat([dist.cdf(y), dist.log_prob(y), dist.mean, dist.variance])

    assert torch.autograd.gradcheck(score, values)
    probs = (torch.rand(4, 5, dtype=F64) + 0.1).requires_grad_()
    edges = torch.linspace(-5, 5, 6, dtype=F64)

    def histogram(p: Tensor) -> Tensor:
        dist = Histogram(edges, p, validate_args=False)
        return torch.cat([dist.cdf(y), dist.log_prob(y), dist.mean, dist.variance])

    assert torch.autograd.gradcheck(histogram, probs)


def test_draws_with_the_rows_first_are_named() -> None:
    with pytest.raises(ValueError, match="an Empirical has its draws on the first axis"):
        crps(Empirical(torch.randn(5, 3)), torch.randn(5))
