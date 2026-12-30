"""Counts with known noise: ``convolve`` against sums over every whole number."""

from __future__ import annotations

import math

import pytest
import torch
import torch.distributions as D
import torch.utils._pytree as pytree
from torch.func import grad, vmap

from torchregress.distributions import (
    Empirical,
    ZeroInflatedPoisson,
    censor,
    convolve,
    interval,
    mixture,
    propagate,
)
from torchregress.distributions._univariate import _log_tail
from torchregress.metrics import crps

F64 = torch.float64
K = torch.arange(6000.0, dtype=F64)
MEAN = torch.tensor([0.02, 0.7, 6.2, 150.3], dtype=F64)


def _negative_binomial(count: float) -> D.NegativeBinomial:
    return D.NegativeBinomial(torch.full_like(MEAN, count), logits=(MEAN / count).log())


def _binomial(p: float) -> D.Binomial:
    n = torch.tensor([1.0, 4.0, 30.0, 500.0], dtype=F64)
    return D.Binomial(n, torch.full_like(n, p))


COUNTS = {
    "Poisson": D.Poisson(MEAN),
    "NegativeBinomial": _negative_binomial(5.0),
    "a wide NegativeBinomial": _negative_binomial(0.5),
    "Geometric": D.Geometric(1.0 / (1.0 + MEAN)),
    "Binomial": _binomial(0.3),
    "Binomial close to 1": _binomial(0.97),
}
NOISE = {
    "Normal": lambda s: D.Normal(0.0 * s, s),
    "Laplace": lambda s: D.Laplace(0.0 * s, s),
    "StudentT": lambda s: D.StudentT(3.0 + 0.0 * s, 0.0 * s, s),
    "Gamma": lambda s: D.Gamma(2.0 + 0.0 * s, 1.0 / s),
    "Uniform": lambda s: D.Uniform(-s, s),
}


def _single(d: D.Distribution) -> D.Distribution:
    return pytree.tree_map(lambda t: t.float(), d)


def _log_pmf(d: D.Distribution) -> torch.Tensor:
    """``[4, K]``, with 0 beyond the last value of a binomial."""
    k = K.expand(4, -1)
    n = getattr(d, "total_count", None) if isinstance(d, D.Binomial) else None
    inside = k <= (math.inf if n is None else n[:, None])
    lp = d.expand((len(K), 4)).log_prob(torch.where(inside, k, 0.0).T).T
    return torch.where(inside, lp, -math.inf)


def _log_noise(e: D.Distribution, gap: torch.Tensor) -> torch.Tensor:
    """The log density, also outside the support."""
    if isinstance(e, D.Uniform):
        inside = gap.abs() < e.high
    else:
        inside = (gap > 0) | (not isinstance(e, D.Gamma))
    return torch.where(inside, e.log_prob(torch.where(inside, gap, 0.01)), -math.inf)


@pytest.mark.parametrize("noise", NOISE)
@pytest.mark.parametrize("name", COUNTS)
def test_density_and_tails_are_sums_over_the_counts(name: str, noise: str) -> None:
    counts = COUNTS[name]
    lp = _log_pmf(counts)
    z = torch.tensor([-3.0, -1.0, 0.0, 0.4, 2.0, 5.0], dtype=F64)[:, None]
    for s in torch.tensor([0.05, 1.03, 25.7], dtype=F64):
        e = NOISE[noise](s)
        y = counts.mean + e.mean + z * (counts.variance + e.variance).sqrt()
        y = y.float().double()
        gap = y[..., None] - K
        wants = [_log_noise(e, gap), _log_tail(e, gap, False), _log_tail(e, gap, True)]
        for law, value in (
            (convolve(counts, e), y),
            (convolve(_single(counts), _single(e)), y.float()),
        ):
            got = [law.log_prob(value), _log_tail(law, value, False), _log_tail(law, value, True)]
            for g, w in zip(got, wants, strict=True):
                want = torch.logsumexp(lp + w, -1)
                seen = want > -20.0
                torch.testing.assert_close(g.double()[seen], want[seen], atol=5e-4, rtol=0)
                near = want > -7.0
                torch.testing.assert_close(g.double()[near], want[near], atol=1e-4, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("noise", ["Normal", "Laplace"])
def test_a_million_counts(noise: str, dtype: torch.dtype) -> None:
    """In single precision a whole number is still exact, but nothing between two of them."""
    rate, k = torch.tensor(1e6, dtype=dtype), 1e6 + torch.arange(-9000.0, 9000.0, dtype=F64)
    lp = D.Poisson(rate.double()).log_prob(k)
    y = 1e6 + torch.tensor([-3000.0, -10.0, 0.5, 1500.0], dtype=F64)
    for s in (0.3, 40.0, 3000.0):
        e = NOISE[noise](torch.tensor(s, dtype=F64))
        law = convolve(D.Poisson(rate), NOISE[noise](torch.tensor(s, dtype=dtype)))
        want = torch.logsumexp(lp + e.log_prob(y[:, None] - k), -1)
        torch.testing.assert_close(law.log_prob(y.to(dtype)).double(), want, atol=2e-5, rtol=0)


@pytest.mark.parametrize("noise", ["Normal", "Laplace", "Gamma"])
@pytest.mark.parametrize("name", COUNTS)
def test_gradients_are_those_of_the_sums(name: str, noise: str) -> None:
    leaves, spec = pytree.tree_flatten(COUNTS[name])
    s = torch.tensor([0.1, 0.8, 1.3, 7.0], dtype=F64)
    y = COUNTS[name].mean + s * torch.tensor([0.4, 1.7, 2.3, 3.13], dtype=F64)
    inputs = [t.clone().requires_grad_() for t in (leaves[-1], s, y)]  # the rate or the logits
    counts, e = pytree.tree_unflatten([*leaves[:-1], inputs[0]], spec), NOISE[noise](inputs[1])
    lp = convolve(counts, e).log_prob(inputs[2])
    got = torch.autograd.grad(lp.sum(), inputs, retain_graph=True)
    each = pytree.tree_map(lambda t: t.unsqueeze(-1), e)
    want = torch.logsumexp(_log_pmf(counts) + _log_noise(each, inputs[2][:, None] - K), -1)
    want = torch.autograd.grad(want.sum(), inputs)
    torch.testing.assert_close(got, want, atol=2e-4, rtol=2e-4)


def test_other_units_zeros_classes_and_mixtures() -> None:
    noise, y = D.Normal(torch.tensor(0.0, dtype=F64), 0.7), MEAN + 0.3
    gate = torch.tensor([0.3, -1.0, 0.0, 2.0], dtype=F64)
    logits = torch.randn(4, 5, dtype=F64, generator=torch.Generator().manual_seed(0))
    other = D.Poisson(MEAN + 3.0)
    for law in (
        ZeroInflatedPoisson(MEAN, gate),
        D.Bernoulli(torch.tensor([0.0, 0.2, 0.9, 1.0], dtype=F64)),
        D.Categorical(logits=logits),
        mixture([D.Poisson(MEAN), other]),
        mixture([D.Poisson(MEAN), _negative_binomial(2.0)], gate[:, None] * torch.ones(2)),
    ):
        lp = torch.full((4, 1000), -math.inf, dtype=F64)
        last = {D.Bernoulli: 2, D.Categorical: 5}.get(type(law), 1000)
        for j in range(last):
            lp[:, j] = law.log_prob(torch.full((4,), float(j), dtype=F64))
        for e in (noise, D.Laplace(noise.loc, 0.7)):
            want = torch.logsumexp(lp + e.log_prob(y[:, None] - K[:1000]), -1)
            torch.testing.assert_close(convolve(law, e).log_prob(y), want, atol=1e-5, rtol=0)
        # In other units, one gain for each row; the noise is in those units.
        gain = torch.tensor([2.0, 0.1, 30.0, 1.0], dtype=F64)
        reading = propagate(D.AffineTransform(100.0, gain), law)
        got = convolve(reading, D.Normal(0.0, 0.7 * gain)).log_prob(100.0 + gain * y)
        torch.testing.assert_close(got + gain.log(), convolve(law, noise).log_prob(y))


def test_a_mixture_of_counts_and_a_density() -> None:
    parts, e = [D.Poisson(MEAN), D.Normal(MEAN, 2.0)], D.Laplace(torch.tensor(0.0, dtype=F64), 0.5)
    want = torch.stack([convolve(p, e).log_prob(MEAN + 1.0) for p in parts]).logsumexp(0)
    got = convolve(mixture(parts), e).log_prob(MEAN + 1.0)
    torch.testing.assert_close(got, want - math.log(2.0))


@pytest.mark.parametrize("shape", [(4,), (4, 1)])
def test_quantiles_scores_and_draws(shape: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    law = convolve(D.Poisson(MEAN.reshape(shape)), D.Normal(torch.tensor(0.0, dtype=F64), 0.5))
    low, high = interval(law, alpha=0.1)
    torch.testing.assert_close(law.cdf(low), torch.full(shape, 0.05, dtype=F64))
    torch.testing.assert_close(law.cdf(high), torch.full(shape, 0.95, dtype=F64))
    draws = law.sample((20_000,))
    torch.testing.assert_close(draws.mean(0), law.mean, atol=0.35, rtol=0.01)
    torch.testing.assert_close(draws.var(0), law.variance, rtol=0.05, atol=0)
    y = draws[0]
    want = crps(Empirical(draws), y, reduction="none")
    torch.testing.assert_close(crps(law, y, reduction="none"), want, atol=0.02, rtol=0.02)
    leaves, spec = pytree.tree_flatten(law)
    torch.testing.assert_close(pytree.tree_unflatten(leaves, spec).log_prob(y), law.log_prob(y))
    # A detector that stops at 0: the mass below it.
    zero = torch.zeros(shape, dtype=F64)
    torch.testing.assert_close(censor(law, low=0.0).log_prob(zero), law.cdf(zero).log())


@pytest.mark.parametrize("noise", ["Normal", "Laplace"])
def test_per_row_gradients(noise: str) -> None:
    e, y = NOISE[noise](torch.tensor(1.3, dtype=F64)), MEAN + 0.4

    def log_prob(rate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return convolve(D.Poisson(rate, validate_args=False), e).log_prob(value)

    rate = MEAN.clone().requires_grad_()
    want = torch.autograd.grad(log_prob(rate, y).sum(), rate)[0]
    torch.testing.assert_close(vmap(grad(log_prob))(MEAN, y), want)


def test_a_rate_of_zero_can_grow() -> None:
    rate, y = torch.zeros(2, dtype=F64, requires_grad=True), torch.tensor([0.4, 1.8], dtype=F64)
    e = D.Laplace(torch.tensor(0.0, dtype=F64), 0.5)
    lp = convolve(D.Poisson(rate), e).log_prob(y)
    torch.testing.assert_close(lp.detach(), e.log_prob(y))
    lp.sum().backward()
    torch.testing.assert_close(rate.grad, (e.log_prob(y - 1.0) - e.log_prob(y)).exp() - 1.0)


@pytest.mark.parametrize("pair", [(D.Poisson(3.0), D.Geometric(0.4)), (D.Poisson(3.0), None)])
def test_counts_need_a_noise_with_a_density(pair) -> None:
    counts, noise = pair
    noise = censor(D.Normal(0.0, 1.0), low=0.0) if noise is None else noise
    with pytest.raises(ValueError, match="point masses"):
        convolve(counts, noise)
