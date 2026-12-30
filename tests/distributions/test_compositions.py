"""Operators on what other operators made: noise on mapped predictions, draws in every operator,
limits in one part of a mixture. The references are sums over the values that a part can take.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.distributions as D
from torch.distributions.transforms import (
    AffineTransform,
    ComposeTransform,
    ExpTransform,
    SigmoidTransform,
    SoftplusTransform,
    TanhTransform,
)

from torchregress.distributions import (
    AsymmetricLaplace,
    Empirical,
    QuantileDistribution,
    SkewNormal,
    cdf,
    censor,
    convolve,
    mixture,
    propagate,
    quantile,
    truncate,
)
from torchregress.distributions.operators import Convolved
from torchregress.metrics import crps, nll

F64 = torch.float64
ZERO, ONE = torch.zeros(4, dtype=F64), torch.ones(4, dtype=F64)


def _draws(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=F64)


def _slopes(value: torch.Tensor, *params: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return torch.autograd.grad(value.sum(), params, retain_graph=True)


def _near(got: torch.Tensor, want: torch.Tensor, atol: float, rtol: float = 0.0) -> None:
    torch.testing.assert_close(got.double(), want.double(), atol=atol, rtol=rtol)


# ----------------------------------------------------------------- noise after a map


MAPS = {
    "sigmoid": SigmoidTransform(),
    "tanh": TanhTransform(),
    "softplus": SoftplusTransform(),
    "between 5 and 15": ComposeTransform([SigmoidTransform(), AffineTransform(5.0, 10.0)]),
}


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("name", MAPS)
def test_noise_on_a_mapped_prediction(name: str, dtype: torch.dtype) -> None:
    """The density of ``g(X)`` may be infinite at the ends of its range; with noise it is smooth."""
    g, unit = MAPS[name], 10.0 if name.startswith("between") else 1.0
    grid = torch.cartesian_prod(torch.tensor([0.3, 2.0, 6.0]), torch.tensor([0.04, 0.4]))
    spread, sigma = grid.to(dtype).T
    loc, spread = torch.full_like(spread, 0.5).requires_grad_(), spread.requires_grad_()
    noisy = convolve(propagate(g, D.Normal(loc, spread)), D.Normal(0.0 * sigma, unit * sigma))
    z = torch.linspace(-8.0, 8.0, 2401, dtype=F64)
    x = g(loc.double().unsqueeze(-1) + spread.double().unsqueeze(-1) * z)
    around = D.Normal(x, unit * sigma.double().unsqueeze(-1))
    exact = mixture(around, (-0.5 * z.square()).expand_as(x), dim=-1)
    for at, off in ((-1.0, -0.5), (0.0, 0.0), (0.2, 1.0), (1.5, 0.3)):
        y = (g(loc + at * spread) + off * unit * sigma).detach()
        _near(noisy.log_prob(y), exact.log_prob(y.double()), 1e-2)
        _near(cdf(noisy, y), cdf(exact, y.double()), 1e-3)
        got, want = (crps(d, y.to(t), reduction="none") for d, t in ((noisy, dtype), (exact, F64)))
        _near(got, want, 0.0, 2e-3)
        for a, b in zip(_slopes(got, loc, spread), _slopes(want, loc, spread), strict=True):
            _near(a, b, 2e-3 * unit, 1e-2)


@pytest.mark.parametrize("name", MAPS)
def test_the_ends_of_the_range_of_a_map(name: str) -> None:
    d = propagate(MAPS[name], D.Normal(torch.zeros(5, dtype=F64), 1.0))
    low, high = {"sigmoid": (0.0, 1.0), "tanh": (-1.0, 1.0), "softplus": (0.0, math.inf)}.get(
        name, (5.0, 15.0)
    )
    middle = MAPS[name](ZERO[0]).item()
    y = torch.tensor([low - 1.0, low, middle, high, high + 1.0], dtype=F64)
    _near(cdf(d, y), torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0]), 1e-12)
    assert (nll(d, y, reduction="none")[[0, 1, 3, 4]] > 100.0).all()


def test_the_slope_of_a_noisy_law_by_the_units_of_its_limit() -> None:
    """A truncation in new units moves the place where the density jumps."""
    unit = torch.tensor([0.5, 1.0, 1.0, 3.0], dtype=F64, requires_grad=True)
    noise = D.Normal(ZERO, 0.4)
    noisy = convolve(
        propagate(AffineTransform(0.0, unit), truncate(D.Normal(ZERO, ONE), low=-0.5)), noise
    )
    z = torch.linspace(-0.5, 8.0, 3401, dtype=F64)
    weight = (-0.5 * z.square()).exp()
    weight[[0, -1]] *= 0.5  # the trapezoidal rule
    around = D.Normal(unit.unsqueeze(-1) * z, noise.scale.unsqueeze(-1))
    exact = mixture(around, weight.log().expand(4, -1), dim=-1)
    y = torch.tensor([-0.3, -0.6, 1.0, 2.0], dtype=F64)
    for f in (nll, crps):
        got, want = (f(d, y, reduction="none") for d in (noisy, exact))
        _near(got, want, 1e-4)
        _near(*(_slopes(v, unit)[0] for v in (got, want)), 1e-3)


def test_counts_with_two_noises() -> None:
    """The sum over the counts stays outside, whatever the order of the sums."""
    rate = torch.tensor([0.3, 2.0, 7.0, 40.0], dtype=F64)
    gain, read = D.Gamma(2.0 * ONE, 4.0 * ONE), D.Laplace(ZERO, 0.3)
    y = rate + torch.tensor([0.5, -0.8, 1.7, 6.0], dtype=F64)
    k = torch.arange(100.0, dtype=F64).unsqueeze(-1)
    both = convolve(gain, read)
    want = (D.Poisson(rate).log_prob(k) + both.log_prob(y - k)).logsumexp(0)
    for noisy in (
        convolve(convolve(D.Poisson(rate), gain), read),
        convolve(read, convolve(gain, D.Poisson(rate))),
    ):
        _near(noisy.log_prob(y), want, 1e-5)
        _near(cdf(noisy, y), (D.Poisson(rate).log_prob(k).exp() * cdf(both, y - k)).sum(0), 1e-6)


def test_the_counts_of_a_source_and_of_its_background() -> None:
    """They are Poisson counts of the sum of the rates, whatever the order of the sums."""
    rate, sky = torch.tensor([0.3, 2.0, 7.0, 40.0], dtype=F64), 3.0 * ONE
    read, y = D.Normal(ZERO, 0.4), torch.tensor([2.8, 5.5, 8.1, 47.0], dtype=F64)
    assert isinstance(convolve(D.Poisson(rate), D.Poisson(sky)), D.Poisson)
    want = convolve(D.Poisson(rate + sky), read)
    for noisy in (
        convolve(D.Poisson(rate), convolve(D.Poisson(sky), read)),
        convolve(convolve(read, D.Poisson(rate)), D.Poisson(sky)),
        convolve(
            convolve(D.Poisson(rate), D.Normal(ZERO, 0.24)),
            convolve(D.Normal(ZERO, 0.32), D.Poisson(sky)),
        ),
    ):
        _near(noisy.log_prob(y), want.log_prob(y), 1e-9)
    gain = AffineTransform(10.0 * ONE, 2.0 * ONE)
    noisy = convolve(propagate(gain, convolve(D.Poisson(rate), D.Poisson(sky))), read)
    want = propagate(gain, convolve(D.Poisson(rate + sky), D.Normal(ZERO, 0.2)))
    _near(noisy.log_prob(gain(y)), want.log_prob(gain(y)), 1e-9)


def test_sums_of_sums() -> None:
    """Two laws of counts and other units: each takes a sum of its own."""
    one, two, noise = D.Poisson(3.0 * ONE), D.Binomial(5, 0.3 * ONE), D.Normal(ZERO, 0.4)
    units = AffineTransform(ONE, -2.0 * ONE)
    y = torch.tensor([-1.0, 0.8, 2.5, 6.0], dtype=F64)
    j, k = torch.arange(30.0).double()[:, None, None], torch.arange(6.0).double()[:, None]
    log_w = one.log_prob(j) + two.log_prob(k)
    both, wide = D.Normal(ZERO, 0.4 * 2**0.5), D.Normal(ZERO, 0.4 * 5**0.5)
    for noisy, around, at in (
        (convolve(convolve(one, noise), convolve(two, noise)), both, y - j - k),
        (convolve(convolve(two, noise), convolve(noise, one)), both, y - j - k),
        (
            convolve(convolve(one, noise), propagate(units, convolve(two, noise))),
            wide,
            y - 1.0 - j + 2.0 * k,
        ),
        (
            convolve(propagate(units, convolve(one, noise)), convolve(two, noise)),
            wide,
            y - 1.0 - k + 2.0 * j,
        ),
    ):
        _near(noisy.log_prob(y), (log_w + around.log_prob(at)).logsumexp((0, 1)), 1e-6)
        _near(cdf(noisy, y), (log_w.exp() * around.cdf(at)).sum((0, 1)), 1e-6)
    peaks = [convolve(D.Laplace(ZERO, ONE), D.Gamma(2.0 * ONE, s * ONE)) for s in (1.0, 3.0)]
    in_turn = convolve(peaks[0], propagate(units, peaks[1]))
    other = convolve(
        convolve(peaks[0], propagate(units, D.Gamma(2.0 * ONE, 3.0 * ONE))),
        D.Laplace(ONE * 0, 2.0 * ONE),
    )
    _near(cdf(in_turn, y), cdf(other, y), 1e-5)
    _near(in_turn.mean, other.mean, 1e-9)


def test_sums_that_stay_in_their_family() -> None:
    """A skew-normal takes normal noise, also far from round; two Cauchy laws make one."""
    y, alpha = torch.tensor([-1.0, 0.8, 2.5, 6.0], dtype=F64), torch.tensor([-3.0, 0.0, 1.0, 20.0])
    peak, noise = SkewNormal(0.5 * ONE, ONE, alpha.double()), D.Normal(ZERO + 0.3, 0.7)
    z = torch.linspace(-9.0, 9.0, 4001, dtype=F64).unsqueeze(-1)
    log_w = (-0.5 * z.square()).log_softmax(0)
    for closed in (convolve(peak, noise), convolve(noise, peak)):
        assert isinstance(closed, SkewNormal)
        want = (log_w + peak.log_prob(y - 0.3 - 0.7 * z)).logsumexp(0)
        _near(closed.log_prob(y), want, 1e-9)
        _near(closed.mean, peak.mean + noise.mean, 1e-12)
        _near(closed.variance, peak.variance + noise.variance, 1e-12)
    one, two = D.Cauchy(ONE, 0.5), D.Cauchy(ZERO, ONE)
    closed = convolve(one, two)
    assert isinstance(closed, D.Cauchy)
    _near(closed.log_prob(y), Convolved(one, two).log_prob(y), 1e-3)


# ------------------------------------------------------------------------------ draws


NOISES = {
    "normal": D.Normal(ZERO, 0.7),
    "heavy": D.StudentT(3.0 * ONE, ZERO, ONE),
    "positive": D.LogNormal(ZERO, ONE),
    "turned": propagate(AffineTransform(0.0, -1.0), AsymmetricLaplace(ZERO, ONE, 2.0 * ONE)),
    "mapped": propagate(TanhTransform(), D.Normal(ZERO, ONE)),
    "gross errors": mixture([D.Normal(ZERO, 0.3), D.Laplace(ZERO, 3.0)], torch.tensor([2.0, 0.0])),
    "sum": convolve(D.Gamma(2.0 * ONE, ONE), D.Normal(ZERO, 0.3)),
    "quantiles": QuantileDistribution(
        torch.tensor([0.1, 0.5, 0.9]).double(), _draws(4, 3).sort(-1).values
    ),
}


@pytest.mark.usefixtures("no_checks")  # torch refuses what lies below a bound
@pytest.mark.parametrize("name", NOISES)
def test_draws_with_noise(name: str) -> None:
    """The mixture of the noise around each draw, in either order of the sum."""
    x, noise, y = 2.0 * _draws(30, 4), NOISES[name], torch.tensor([-1.0, 0.3, 1.7, 4.0]).double()
    for noisy in (convolve(Empirical(x), noise), convolve(noise, Empirical(x))):
        log_p = noise.log_prob(y - x).nan_to_num(-math.inf)  # torch has NaN below a bound
        _near(noisy.log_prob(y), log_p.logsumexp(0) - math.log(30.0), 1e-9)
        _near(cdf(noisy, y), cdf(noise, y - x).mean(0), 1e-9)
        _near(cdf(noisy, quantile(noisy, 0.2)), 0.2 * ONE, 1e-9)
        _near(noisy.mean, x.mean(0) + noise.mean, 1e-3)
        _near(noisy.variance, x.var(0, unbiased=False) + noise.variance, 0.0, 1e-2)


def test_draws_between_limits_with_noise() -> None:
    """Those that a truncation leaves, and no others."""
    x, noise, y = _draws(30, 4), D.Normal(ZERO, 0.4), torch.tensor([-1.0, 0.0, 0.5, 2.0]).double()
    left = truncate(Empirical(x), low=-0.3)
    for noisy in (convolve(left, noise), convolve(noise, left)):
        for i in range(4):
            some = Empirical(x[x[:, i] >= -0.3, i])
            want = convolve(some, D.Normal(ZERO[i], 0.4)).log_prob(y[i])
            _near(noisy.log_prob(y)[i], want, 1e-9)
    some = Empirical((x[x[:, 0] >= -0.3, 0].unsqueeze(-1) + x[:5, 0]).flatten())
    _near(cdf(convolve(left, Empirical(x[:5])), y)[0], cdf(some, y[0]), 1e-9)


def test_sums_of_draws() -> None:
    """The sums of all pairs, or of 1,000 different ones with every draw in about as many."""

    def pairs(x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return (x.unsqueeze(1) + e).flatten(0, 1).sort(0).values

    x, e = 2.0 * _draws(180, 4), _draws(60, 4, seed=1)
    few = convolve(Empirical(e[:7]), Empirical(x[:30]))
    assert isinstance(few, Empirical)
    _near(few.samples.sort(0).values, pairs(x[:30], e[:7]), 1e-12)
    many = convolve(Empirical(e), Empirical(x))
    assert many.n_samples == 1080 == len(many.samples[:, 0].unique())
    _near(many.samples.mean(0), x.mean(0) + e.mean(0), 1e-12)
    y = torch.linspace(-4.0, 4.0, 9, dtype=F64).unsqueeze(-1).expand(-1, 4)
    _near(cdf(many, y), cdf(Empirical(pairs(x, e)), y), 0.03)
    torch.testing.assert_close(convolve(Empirical(e), Empirical(x)).samples, many.samples)


@pytest.mark.parametrize("low", [None, 0.5])
@pytest.mark.parametrize("n", [20, 45])
def test_sums_of_draws_with_weights(n: int, low: float | None) -> None:
    """All pairs, each with the product of the two weights. The other term has 20 draws, as the
    first part of the mixture; the second part has ``n``."""
    x, e = torch.cat([_draws(20, 4), 1.0 + _draws(n, 4, seed=1)]), 0.5 * _draws(20, 4, seed=2)
    p = torch.tensor([0.3 / 20] * 20 + [0.7 / n] * n, dtype=F64).unsqueeze(-1).expand_as(x)
    logits = torch.tensor([0.3, 0.7], dtype=F64).log()
    law: D.Distribution = mixture([Empirical(x[:20]), Empirical(x[20:])], logits)
    if low is not None:
        law, p = truncate(law, low=low), p * (x >= low)
    y = torch.linspace(-2.0, 3.0, 9, dtype=F64).unsqueeze(-1).expand(-1, 4)
    below = (x + e.unsqueeze(1) <= y.reshape(9, 1, 1, 4)).double().mean(1)
    want = (p / p.sum(0) * below).sum(1)
    for terms in ((law, Empirical(e)), (Empirical(e), law)):
        _near(cdf(convolve(*terms), y), want, 1e-12)


def test_draws_of_one_target_in_a_column() -> None:
    x, noise, y = _draws(30, 4), D.Normal(ZERO, 0.7), _draws(4, seed=2)
    want = convolve(Empirical(x), noise).log_prob(y)
    column, vector = Empirical(x.unsqueeze(-1)), Empirical(x.unsqueeze(-1), event_dims=1)
    _near(convolve(column, noise).log_prob(y.unsqueeze(-1)), want.unsqueeze(-1), 1e-12)
    _near(convolve(vector, noise).log_prob(y.unsqueeze(-1)), want, 1e-12)
    rows = D.Independent(D.Normal(ZERO.unsqueeze(-1), 0.7), 1)
    _near(convolve(rows, Empirical(x)).log_prob(y.unsqueeze(-1)), want, 1e-12)


def test_a_map_or_a_function_takes_each_draw() -> None:
    x = _draws(30, 4)
    for fn in (ExpTransform(), torch.sin):
        out = propagate(fn, Empirical(x))
        assert isinstance(out, Empirical)
        _near(out.samples, fn(x), 1e-12)
    pairs = _draws(30, 4, 2)
    out = propagate(lambda v: v[..., :1] * v[..., 1:], Empirical(pairs, event_dims=1))
    _near(out.samples, pairs[..., :1] * pairs[..., 1:], 1e-12)


def _score(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The unbiased CRPS of draws, from all pairs."""
    n = len(x)
    pairs = (x.unsqueeze(1) - x).abs().sum((0, 1)) / (n * (n - 1))
    return (x - y).abs().mean(0) - 0.5 * pairs


@pytest.mark.parametrize("units", [None, AffineTransform(1.0, -2.0)])
def test_the_crps_of_draws_with_limits(units: Any) -> None:
    """The score of the draws moved to the limits, or of those that are left between them."""
    x, y = _draws(30, 4).requires_grad_(), torch.tensor([-1.0, -0.4, 0.3, 1.5]).double()
    move = units or AffineTransform(0.0, 1.0)
    limited = censor(Empirical(x), low=-0.4, high=0.9)
    clamped = _score(move(x.clamp(-0.4, 0.9)), move(y))
    got = crps(limited if units is None else propagate(units, limited), move(y), reduction="none")
    _near(got, clamped, 2e-3)
    _near(_slopes(got, x)[0], _slopes(clamped, x)[0], 2e-3)
    if units is None:
        kept = crps(truncate(Empirical(x), low=-0.4), y, reduction="none")
        for i in range(4):
            left = x[x[:, i] >= -0.4, i].unsqueeze(-1)
            _near(kept[i : i + 1], _score(left, y[i]), 1e-9)


def test_a_map_goes_into_the_parts_of_a_mixture_with_draws() -> None:
    """Also those that are left within a limit: the CRPS stays without the bias of few draws."""
    x, y = _draws(30, 4), torch.tensor([0.2, 0.7, 1.5, 4.0], dtype=F64)
    for part in (Empirical(x), truncate(Empirical(x), low=-0.5)):
        parts = [part, D.Normal(ZERO, 1.0)]
        got = crps(propagate(ExpTransform(), mixture(parts)), y, reduction="none")
        each = mixture([propagate(ExpTransform(), p) for p in parts])
        _near(got, crps(each, y, reduction="none"), 1e-12)


def test_the_crps_of_draws_in_a_mixture() -> None:
    """``E|Y - y| - E|Y - Y'| / 2`` with the pairs of different draws, and its slopes."""

    def mean_abs(loc: torch.Tensor, scale: float) -> torch.Tensor:  # E|X| of a normal X
        z = D.Normal(0.0, 1.0)
        return loc * (2.0 * z.cdf(loc / scale) - 1.0) + 2.0 * scale * z.log_prob(loc / scale).exp()

    x, loc = _draws(40, 4).requires_grad_(), (0.5 * ONE).requires_grad_()
    logits, y = torch.tensor([0.4, 0.0], dtype=F64), torch.tensor([-2.0, 0.0, 0.5, 3.0]).double()
    got = crps(mixture([Empirical(x), D.Normal(loc, 1.5)], logits), y, reduction="none")
    a, b = logits.softmax(0)
    n = len(x)
    pairs = a**2 * (x.unsqueeze(1) - x).abs().sum((0, 1)) / (n * (n - 1))
    pairs = (
        pairs + 2.0 * a * b * mean_abs(x - loc, 1.5).mean(0) + b**2 * mean_abs(ZERO, 1.5 * 2**0.5)
    )
    want = a * (x - y).abs().mean(0) + b * mean_abs(loc - y, 1.5) - 0.5 * pairs
    _near(got, want, 1e-4)
    (by_x, by_loc), (exact, by_loc_too) = (_slopes(v, x, loc) for v in (got, want))
    _near(by_x, exact, 1e-12)
    _near(by_loc, by_loc_too, 1e-4)


@pytest.mark.parametrize("name", ["as it is", "truncated", "censored"])
def test_draws_in_a_mixture_of_their_own_beside_another_law(name: str) -> None:
    """The CRPS and its slopes, by the inner weights too, as in one mixture of three parts."""
    limit = {"truncated": truncate, "censored": censor}.get(name, lambda d, low: d)
    x, z = _draws(12, 4).requires_grad_(), (1.0 + _draws(9, 4, seed=1)).requires_grad_()
    inner, outer = (_draws(4, 2, seed=k).requires_grad_() for k in (2, 3))
    normal, y = D.Normal(ZERO, 0.7), torch.tensor([-0.5, 0.0, 0.4, 2.0], dtype=F64)
    nested = mixture([limit(mixture([Empirical(x), Empirical(z)], inner), low=-0.2), normal], outer)
    left = [(v >= -0.2).double().mean(0) if name == "truncated" else ONE for v in (x, z)]
    own = (inner + torch.stack(left, -1).log()).log_softmax(-1)
    a, b = outer.log_softmax(-1).split(1, -1)
    parts = [*(limit(Empirical(v), low=-0.2) for v in (x, z)), normal]
    got, want = (
        crps(d, y, reduction="none") for d in (nested, mixture(parts, torch.cat([own + a, b], -1)))
    )
    _near(got, want, 1e-3)
    at = (x, z, inner, outer)
    for g, w in zip(_slopes(got, *at), _slopes(want, *at), strict=True):
        _near(g, w, 1e-3)


# ------------------------------------------------------------------- limits in one part


def test_a_value_beyond_the_limit_of_one_part() -> None:
    """It has the density of the other part. The limit itself has a probability."""
    a, b = D.Normal(ZERO, 2.0), D.Normal(ONE, ONE)
    y = torch.tensor([-1.0, 0.0, 0.5, 2.0], dtype=F64)
    pa, pb = (0.5 * d.log_prob(y).exp() for d in (a, b))
    below = [0.5 * d.cdf(t * ONE)[0] for d, t in ((a, 0.0), (b, 0.0), (b, 1.0))]
    for units in (AffineTransform(0.0, 1.0), AffineTransform(3.0, -2.0)):

        def prob(*parts: D.Distribution) -> torch.Tensor:
            return propagate(units, mixture(parts)).log_prob(units(y)).exp()

        size = abs(units.scale)  # a density is per unit, a probability is not
        one = torch.stack([pa[0] / size, below[1], (pa + pb)[2] / size, (pa + pb)[3] / size])
        _near(prob(a, censor(b, low=0.0)), one, 1e-9)
        same = torch.stack([below[0] + below[1]] * 2 + [(pa + pb)[2] / size, (pa + pb)[3] / size])
        _near(prob(censor(a, low=0.0), censor(b, low=0.0)), same, 1e-9)
        apart = torch.stack([below[0], pa[2] / size, (pa + pb)[3] / size])
        _near(prob(censor(a, low=0.0), censor(b, low=1.0))[1:], apart, 1e-9)


def test_quantiles_of_a_mixture_with_limited_draws() -> None:
    x, q = _draws(50, 4), torch.linspace(0.05, 0.95, 19, dtype=F64)
    d = mixture([censor(Empirical(x), low=0.0), D.Normal(ONE, ONE)])
    at = quantile(d, q)
    held = (cdf(d, at - 1e-9) <= q.unsqueeze(-1)) & (q.unsqueeze(-1) <= cdf(d, at + 1e-9))
    assert held.all() and (at.diff(dim=0) >= 0.0).all()
    assert (at == 0.0).any(0).all()  # exactly the limit


def test_one_value_for_every_row() -> None:
    d = mixture([D.Normal(torch.arange(4.0), 1.0), D.Laplace(torch.zeros(4), 1.0)])
    torch.testing.assert_close(d.log_prob(torch.tensor(0.5)), d.log_prob(torch.full((4,), 0.5)))
    column = D.Normal(torch.arange(4.0).unsqueeze(-1), 1.0)
    torch.testing.assert_close(cdf(column, torch.arange(4.0)), torch.full((4, 1), 0.5))


def test_the_slope_of_a_mean_by_the_units_of_a_mapped_law() -> None:
    """The mean of ``c g(X)`` is ``c`` times that of ``g(X)``, and its spread too."""
    unit = torch.tensor([0.5, 1.0, 20.0, 1e3], dtype=F64, requires_grad=True)
    share = propagate(SigmoidTransform(), D.StudentT(4.0 * ONE, ZERO, 2.0 * ONE))
    amount = propagate(AffineTransform(0.0, unit), share)
    _near(amount.mean, unit * share.mean, 0.0, 1e-9)
    _near(_slopes(amount.mean, unit)[0], share.mean, 0.0, 1e-6)
    _near(_slopes(amount.stddev, unit)[0], share.stddev, 0.0, 1e-6)
