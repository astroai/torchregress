"""Counts, limits and amounts that are often zero, in other units, on other scales and in mixtures.

A map moves a value and keeps its probability, so everything about the image follows from the
distribution of ``x``: only the density between two limits takes the slope of the map.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.distributions import (
    Binomial,
    Categorical,
    Distribution,
    Gamma,
    Geometric,
    Independent,
    Laplace,
    LogNormal,
    MixtureSameFamily,
    NegativeBinomial,
    Normal,
    Poisson,
    TransformedDistribution,
)
from torch.distributions.transforms import (
    AffineTransform,
    ComposeTransform,
    ExpTransform,
    IndependentTransform,
    PowerTransform,
    SigmoidTransform,
    Transform,
)

from torchregress.calibration import IsotonicMeanCalibrator, VarianceTemperatureScaler
from torchregress.distributions import (
    ZeroInflatedPoisson,
    censor,
    interval,
    mixture,
    propagate,
    quantile,
    truncate,
)
from torchregress.distributions._support import atoms, log_density, nearest
from torchregress.distributions._univariate import _cdf_ends, _log_tail, _quantile
from torchregress.metrics import crps, nll

F64 = torch.float64
LOG = ExpTransform().inv
LOG1P = ComposeTransform([AffineTransform(1.0, 1.0), LOG])


def _power(exponent: float, like: Tensor) -> Transform:
    return PowerTransform(like.new_tensor(exponent))


COUNTS: dict[str, Callable[[Tensor], Distribution]] = {
    "Poisson": Poisson,
    "NegativeBinomial": lambda r: NegativeBinomial(r, torch.full_like(r, 0.4)),
    "ZeroInflatedPoisson": lambda r: ZeroInflatedPoisson(r, torch.zeros_like(r)),
    "truncated": lambda r: truncate(Poisson(r), low=1.5),
    "censored": lambda r: censor(Poisson(r), high=6.0),
    "censored[low]": lambda r: censor(NegativeBinomial(r, torch.full_like(r, 0.4)), low=2.0),
    "mixture": lambda r: mixture([Poisson(r), Poisson(r + 9.0)]),
    "mixture[two families]": lambda r: mixture([Poisson(r), Geometric(1.0 / (1.0 + r))]),
    "mixture[one censored]": lambda r: mixture([Poisson(r), censor(Poisson(r), high=6.0)]),
}
LIGHT_TAILS = {"Poisson", "truncated", "censored", "mixture", "mixture[one censored]"}
MAPS: dict[str, Callable[[Tensor], Transform]] = {
    "2 + 3k": lambda like: AffineTransform(2.0, 3.0),
    "0.3k": lambda like: AffineTransform(0.0, 0.3),
    "1e4 + 0.7k": lambda like: AffineTransform(1e4, 0.7),
    "root": lambda like: _power(0.5, like),
    "log(1 + k)": lambda like: LOG1P,
    "exp": lambda like: ExpTransform(),
    "1 / (1 + k)": lambda like: ComposeTransform([AffineTransform(1.0, 1.0), _power(-1.0, like)]),
}


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("units", MAPS)
@pytest.mark.parametrize("name", COUNTS)
def test_counts_under_a_map(name: str, units: str, dtype: torch.dtype) -> None:
    rate = torch.tensor([0.4, 2.5, 6.0], dtype=dtype)
    base, f = COUNTS[name](rate), MAPS[units](rate)
    k = torch.arange(0.0, 60.0, dtype=dtype)[:, None].expand(-1, 3)
    image, y, down = propagate(f, base), f(k), units.startswith("1 /")
    close = {"rtol": 2e-5 if dtype is torch.float32 else 1e-10, "atol": 2e-6}

    p = log_density(base, k)
    torch.testing.assert_close(image.log_prob(y), p, **close)
    torch.testing.assert_close(nll(image, y[3], reduction="none"), -p[3], **close)
    between = log_density(base, k + 0.5)  # 0, but beyond a limit
    torch.testing.assert_close(image.log_prob(f(k + 0.5)), between, **close)

    below, upto = _cdf_ends(base, k)
    want = (1.0 - upto, 1.0 - below) if down else (below, upto)
    for got, exact in zip(_cdf_ends(image, y), want, strict=True):
        torch.testing.assert_close(got, exact, rtol=0.0, atol=3e-6)

    low, high = (f(end) for end in interval(base, alpha=0.1))
    got = interval(image, alpha=0.1)
    torch.testing.assert_close(got, (high, low) if down else (low, high), rtol=1e-6, atol=0.0)

    if units == "exp" and name not in LIGHT_TAILS:
        return  # the CRPS is infinite
    at = torch.tensor([1.0, 3.0, 4.0], dtype=dtype)
    steps = (f(k.double() + 1.0) - f(k.double())).abs()
    exact = ((upto.double() - (k >= at).double()).square() * steps).sum(0)
    got = crps(image, f(at), reduction="none").double()
    torch.testing.assert_close(got, exact, rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("units", MAPS)
@pytest.mark.parametrize("cut", [4.0, 4.5])
@pytest.mark.parametrize("operator", [censor, truncate])
def test_limits_in_the_units_of_the_image(operator: Any, cut: float, units: str) -> None:
    """A limit set before the map and one set after it say the same."""
    rate = torch.tensor([0.4, 2.5, 6.0])
    base, f = Poisson(rate), MAPS[units](rate)
    cut = torch.tensor(cut)
    k = torch.arange(0.0, 20.0)[:, None].expand(-1, 3)
    for side, other in (("low", "high"), ("high", "low")):
        inner = operator(base, **{side: cut})
        x = inner._clamp(k) if operator is censor else k
        first = propagate(f, inner)
        after = operator(propagate(f, base), **{other if "/" in units else side: f(cut)})
        torch.testing.assert_close(after.log_prob(f(x)), log_density(inner, x))
        torch.testing.assert_close(first.log_prob(f(x)), log_density(inner, x))
        torch.testing.assert_close(interval(after, alpha=0.2), interval(first, alpha=0.2))


def test_maps_in_a_row() -> None:
    rate, k = torch.tensor([0.4, 2.5, 6.0], dtype=F64), torch.tensor([0.0, 3.0, 5.0], dtype=F64)
    units = AffineTransform(1.0, 0.5)
    for base, x in ((Poisson(rate), k), (censor(Normal(rate, 1.0), low=1.0), k.clamp_min(1.0))):
        for start in (propagate(units, base), TransformedDistribution(base, units)):
            image = propagate(units, propagate(ExpTransform(), start))
            y = units(ExpTransform()(units(x)))
            assert atoms(image) == min(2, atoms(base))
            slope = units.scale * units(x).exp() * units.scale
            limit = torch.ones_like(x, dtype=torch.bool) if x is k else x == 1.0
            want = log_density(base, x) - torch.where(limit, 0.0, slope.log())
            torch.testing.assert_close(image.log_prob(y), want)
            torch.testing.assert_close(_cdf_ends(image, y)[1], _cdf_ends(base, x)[1])


LIMITS: dict[str, tuple[float | None, float | None, Callable[[Tensor], Transform]]] = {
    "exp": (0.0, None, lambda like: ExpTransform()),
    "square": (0.0, 2.0, lambda like: _power(2.0, like)),  # at the end of the domain
    "root": (0.0, None, lambda like: _power(0.5, like)),
    "log(1 + x)": (0.0, None, lambda like: LOG1P),
    "log": (0.3, 2.0, lambda like: LOG),
    "sigmoid": (0.0, 1.0, lambda like: SigmoidTransform()),
    "1 / x": (0.5, 2.0, lambda like: _power(-1.0, like)),
}


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("name", LIMITS)
@pytest.mark.parametrize("operator", [censor, truncate])
def test_limits_of_a_continuous_distribution_under_a_map(
    operator: Any, name: str, dtype: torch.dtype
) -> None:
    low, high, make = LIMITS[name]
    loc = torch.linspace(-0.5, 1.5, 6, dtype=dtype)
    base = operator(Laplace(loc, 0.8), low=low, high=high)
    f = make(loc)
    image, down = propagate(f, base), name.startswith("1 /")
    x = base._clamp(torch.arange(-8, 25, dtype=dtype)[:, None].expand(-1, 6) / 8.0)
    if operator is truncate:
        x = x[(x[:, 0] > (low or 0.0)) & (x[:, 0] < (high or 9.0))]
    y, close = f(x), {"rtol": 1e-4 if dtype is torch.float32 else 1e-9, "atol": 1e-5}

    limit = (x == base._clamp(torch.full_like(x, -9.0))) | (x == base._clamp(x + 9.0))
    slope = x.clone().requires_grad_()
    (slope,) = torch.autograd.grad(f(slope).sum(), slope)
    want = log_density(base, x) - torch.where(limit, 0.0, slope.abs().log())
    torch.testing.assert_close(image.log_prob(y), want, **close)

    below, upto = _cdf_ends(base, x)
    want = (1.0 - upto, 1.0 - below) if down else (below, upto)
    torch.testing.assert_close(_cdf_ends(image, y), want, **close)

    ends = tuple(f(end) for end in interval(base, alpha=0.1))
    torch.testing.assert_close(interval(image, alpha=0.1), ends[::-1] if down else ends, **close)

    torch.manual_seed(0)
    draws = f(base.sample((100,)))
    torch.manual_seed(0)
    torch.testing.assert_close(image.sample((100,)), draws)

    at = x[len(x) // 2]
    top = 40.0 if high is None else high
    grid = torch.cat([low + (top - low) * torch.linspace(0.0, 1.0, 40001) ** 2])[:, None]
    grid = torch.cat([grid.to(loc).expand(-1, 6), at[None]]).sort(0).values.double()
    wide = operator(Laplace(loc.double(), 0.8), low=low, high=high)
    cdf = _cdf_ends(wide, grid)[1]
    middle = 0.5 * (cdf[1:] + _cdf_ends(wide, grid)[1][:-1])
    size = (middle - (grid[:-1] >= at).double()).square()
    exact = (size * f(grid).diff(dim=0).abs().nan_to_num(0.0)).sum(0)
    got = crps(image, f(at), reduction="none").double()
    if name != "exp" or operator is censor:
        torch.testing.assert_close(got, exact, rtol=2e-3, atol=1e-5)


def test_a_mixture_takes_the_slope_of_the_map_only_between_its_limits() -> None:
    loc = torch.linspace(-0.5, 1.5, 5, dtype=F64)
    parts = [censor(Normal(loc, 1.0), low=0.0), censor(Laplace(-loc, 1.0), low=0.0)]
    same = [censor(Normal(loc, 1.0), low=0.0), censor(Normal(-loc, 2.0), low=0.0)]
    for group in (parts, same, [parts[0], Normal(loc, 0.5)]):
        image, base = propagate(ExpTransform(), mixture(group)), mixture(group)
        for x in (torch.full_like(loc, 0.4), torch.full_like(loc, 3.0)):
            torch.testing.assert_close(image.log_prob(x.exp()), base.log_prob(x) - x)
        zero, one = torch.zeros_like(loc), torch.ones_like(loc)
        torch.testing.assert_close(_cdf_ends(image, one), _cdf_ends(base, zero))
        torch.testing.assert_close(image.log_prob(one), base.log_prob(zero))  # slope 1 at x = 0
        ends = interval(image, alpha=0.1)[1], interval(base, alpha=0.1)[1].exp()
        torch.testing.assert_close(*ends)


def test_limits_of_several_targets() -> None:
    loc = torch.tensor([[0.0, 1.0, 2.0], [1.0, -1.0, 0.5]], dtype=F64)
    base = Independent(censor(Normal(loc, 1.0), low=0.5), 1)
    x = torch.tensor([[0.5, 0.7, 0.5], [0.5, 0.5, 3.0]], dtype=F64)
    slope = torch.where(x == 0.5, 0.0, x)
    want, seen = base.base_dist.log_prob(x) - slope, x > 0.6
    wrapped = IndependentTransform(ExpTransform(), 1)
    for image in (
        propagate(ExpTransform(), base),
        propagate(wrapped, base),
        TransformedDistribution(base, ExpTransform()),
        TransformedDistribution(base, wrapped),
    ):
        torch.testing.assert_close(nll(image, x.exp(), reduction="none"), -want.sum(-1))
        some = nll(image, x.exp(), mask=seen, reduction="none")
        torch.testing.assert_close(some, -torch.where(seen, want, 0.0).sum(-1))


def test_a_limit_that_is_a_value_of_the_base() -> None:
    """``truncate`` keeps the point mass at its own limit, and ``censor`` adds to it."""
    loc = torch.tensor([-0.5, 0.0, 1.0], dtype=F64)
    zero = torch.zeros_like(loc)
    limited = censor(Normal(loc, 1.0), low=0.0, high=2.0)
    torch.testing.assert_close(truncate(limited, low=0.0).log_mass, zero)
    torch.testing.assert_close(truncate(limited, low=0.0).log_prob(zero), limited.log_prob(zero))
    torch.testing.assert_close(
        censor(limited, high=2.0).log_prob(zero + 2.0), limited.log_prob(zero + 2.0)
    )
    image = truncate(propagate(ExpTransform(), limited), low=1.0)
    torch.testing.assert_close(image.log_prob(zero.exp()), limited.log_prob(zero))


def test_counts_with_different_supports_in_a_mixture() -> None:
    few, many = Binomial(torch.tensor(5.0), torch.tensor(0.5)), Poisson(torch.tensor(20.0))
    both = mixture([few, many])
    k = torch.arange(0.0, 60.0)
    cdf = 0.5 * (few.log_prob(k.clamp_max(5.0)).exp().cumsum(0).clamp_max(1.0))
    cdf = torch.where(k >= 5.0, 0.5, cdf) + 0.5 * many.log_prob(k).exp().cumsum(0)
    for level in (0.1, 0.45, 0.7, 0.95):
        want = k[(cdf >= level).nonzero()[0]].squeeze()
        assert _quantile(both, torch.tensor(level)) == want


def test_the_cdf_between_two_counts() -> None:
    below, upto = _cdf_ends(Poisson(torch.tensor(3.0)), torch.tensor([2.0, 2.5, 3.0]))
    torch.testing.assert_close(below, torch.tensor([0.199148, 0.423190, 0.423190]))
    torch.testing.assert_close(upto, torch.tensor([0.423190, 0.423190, 0.647232]))


def test_gradients_at_counts_and_limits() -> None:
    rate = torch.tensor([0.4, 2.5, 6.0], dtype=F64, requires_grad=True)
    k = torch.tensor([0.0, 3.0, 8.0], dtype=F64)
    (want,) = torch.autograd.grad(Poisson(rate).log_prob(k).sum(), rate)
    for f in (LOG1P, _power(0.5, rate)):  # the slope of the root is infinite at 0
        (got,) = torch.autograd.grad(propagate(f, Poisson(rate)).log_prob(f(k)).sum(), rate)
        torch.testing.assert_close(got, want)
        (got,) = torch.autograd.grad(crps(propagate(f, Poisson(rate)), f(k)), rate)
        assert got.isfinite().all()
    base = censor(Normal(rate, 1.0), low=0.0)
    (want,) = torch.autograd.grad(base.log_prob(k).sum(), rate, retain_graph=True)
    for f in (_power(2.0, rate), _power(0.5, rate), LOG1P):
        (got,) = torch.autograd.grad(
            propagate(f, base).log_prob(f(k)).sum(), rate, retain_graph=True
        )
        torch.testing.assert_close(got, want)


def test_calibrators_that_move_values_refuse_counts_and_limits() -> None:
    rate = torch.full((50,), 3.0)
    limited = censor(Normal(rate, 1.0), low=2.0)
    for cal in (VarianceTemperatureScaler(), IsotonicMeanCalibrator()):
        for units in (AffineTransform(1.0, 2.0), LOG1P):
            for dist in (Poisson(rate), limited):
                with pytest.raises(TypeError, match="must stay; use PITCalibrator"):
                    cal.fit(propagate(units, dist), units(rate))


# ── a value with a probability among those with a density ────────────

P0 = torch.tensor([0.15, 0.5, 0.8], dtype=F64)
LOC = torch.tensor([-0.4, 0.2, 1.0], dtype=F64)
AMOUNTS: dict[str, Callable[[Tensor], Distribution]] = {
    "LogNormal": lambda t: LogNormal(t, 0.5),
    "Gamma": lambda t: Gamma(torch.full_like(t, 0.7), t.exp()),  # infinite density at zero
    "Normal": lambda t: Normal(t, 0.5),  # which has a density at zero, too
}


def _often_zero(part: Distribution, p0: Tensor = P0) -> Distribution:
    return mixture([Poisson(torch.zeros_like(p0)), part], torch.stack([p0, 1.0 - p0], -1).log())


@pytest.mark.parametrize("units", ["1", "1e-17", "log(1 + y)"])
@pytest.mark.parametrize("name", AMOUNTS)
def test_an_amount_that_is_often_zero(name: str, units: str) -> None:
    if name == "Normal" and units == "log(1 + y)":
        pytest.skip("a Normal has values below -1")
    f = LOG1P if units == "log(1 + y)" else AffineTransform(0.0, float(units))
    part = AMOUNTS[name](LOC)
    d, zero = propagate(f, _often_zero(part)), torch.zeros(3, dtype=F64)
    assert atoms(d) == 1
    assert torch.equal(nearest(d, f(zero + 3.0), masses=1), zero)  # 3 is not a count of this one

    y = torch.tensor([0.2, 0.7, 2.5], dtype=F64)
    want = torch.log1p(-P0) + part.log_prob(y) - f.log_abs_det_jacobian(y, f(y))
    torch.testing.assert_close(d.log_prob(f(y)), want)
    torch.testing.assert_close(d.log_prob(zero), P0.log())

    under = (1.0 - P0) * (Normal(LOC, 0.5).cdf(zero) if name == "Normal" else 0.0)
    torch.testing.assert_close(_cdf_ends(d, zero), (under, under + P0))
    q = torch.linspace(0.02, 0.98, 24, dtype=F64)[:, None].expand(-1, 3)
    rest = torch.where(q < under, q, q - P0) / (1.0 - P0)
    on = (q > under) & (q < under + P0)
    exact = _quantile(part, rest.clamp(1e-9, 1.0 - 1e-9))
    got = _quantile(d, q)
    assert torch.equal(got == 0.0, on) and 0.4 < on.double().mean() < 0.6
    torch.testing.assert_close(got, torch.where(on, 0.0, f(exact)), rtol=1e-9, atol=0.0)

    torch.manual_seed(0)
    share = (d.sample((4000,)) == 0.0).double().mean(0)
    torch.testing.assert_close(share, P0, rtol=0.0, atol=0.03)
    if units == "log(1 + y)":
        return
    mean = (1.0 - P0) * part.mean
    second = (1.0 - P0) * (part.variance + part.mean.square())
    torch.testing.assert_close(d.mean, f(mean))
    torch.testing.assert_close(d.variance, f(f(second - mean.square())))


@pytest.mark.parametrize("name", AMOUNTS)
def test_the_crps_of_an_amount_that_is_often_zero(name: str) -> None:
    part = AMOUNTS[name](LOC)
    grid = torch.linspace(-5.0 if name == "Normal" else 0.0, 30.0, 400_001, dtype=F64)[:, None]
    cdf = (1.0 - P0) * _cdf_ends(part, grid.expand(-1, 3))[1] + P0 * (grid >= 0.0)
    for y in (0.0, 0.7, 2.5):
        size = (cdf - (grid >= y).double()).square()
        want = torch.trapezoid(size, grid, dim=0)
        got = crps(_often_zero(part), torch.full((3,), y, dtype=F64), reduction="none")
        torch.testing.assert_close(got, want, rtol=2e-3, atol=1e-4)


def test_quantiles_at_a_value_with_a_probability_carry_no_gradient() -> None:
    loc = LOC.clone().requires_grad_()
    level = torch.tensor([0.1, 0.9, 0.5], dtype=F64)  # a zero, an amount and a zero
    (got,) = torch.autograd.grad(_quantile(_often_zero(LogNormal(loc, 0.5)), level).sum(), loc)
    rest = LogNormal(loc, 0.5).icdf((0.9 - P0) / (1.0 - P0))
    (want,) = torch.autograd.grad(rest[1], loc)
    torch.testing.assert_close(got, want)


def test_components_of_one_family_with_their_own_limits() -> None:
    """The second component has a density at the limit of the first one."""
    loc, zero = torch.stack([LOC, -LOC], -1), torch.zeros(3, dtype=F64)
    logits = torch.tensor([[0.3, -0.2]], dtype=F64).expand(3, -1)
    parts = censor(Normal(loc, 1.0), low=torch.tensor([0.0, -torch.inf], dtype=F64))
    same = MixtureSameFamily(Categorical(logits=logits), parts)
    apart = mixture([censor(Normal(LOC, 1.0), low=0.0), Normal(-LOC, 1.0)], logits)
    log_w = logits.log_softmax(-1)
    for d in (same, apart):
        torch.testing.assert_close(
            log_density(d, zero), log_w[:, 0] + Normal(LOC, 1.0).cdf(zero).log()
        )
        torch.testing.assert_close(log_density(d, zero + 1.0), log_density(apart, zero + 1.0))
        step = _cdf_ends(d, zero)
        torch.testing.assert_close((step[1] - step[0]).log(), log_density(d, zero))
        assert torch.equal(_quantile(d, step[0] + 0.5 * (step[1] - step[0])), zero)


def test_probabilities_on_either_side_of_a_value() -> None:
    """``P(Y < y)`` and ``P(Y >= y)`` keep their digits where the other one rounds to 1."""

    def t(*v: float) -> Tensor:
        return torch.tensor(v, dtype=F64)

    normal, counts = Normal(t(0.0), t(1.0)), Poisson(t(3.0))
    amounts = _often_zero(LogNormal(t(0.0), 0.5), t(0.3))
    minus = TransformedDistribution(amounts, AffineTransform(0.0, -1.0))
    tail = 0.35 * math.erfc(2.0 * math.log(200.0) / math.sqrt(2.0))  # of the amounts above 200
    cases: list[tuple[Distribution, list[float], list[float], list[float]]] = [
        (censor(normal, high=10.0), [10.0, 11.0], [1.0, 1.0], [7.61985302416047e-24, 0.0]),
        (censor(normal, low=-10.0), [-10.0, -9.0], [0.0, 1.1285884059538324e-19], [1.0, 1.0]),
        # A limit between two counts: P(Y < 3) includes what is reported as 2.5.
        (
            censor(counts, low=2.5),
            [2.0, 2.5, 3.0, 4.0],
            [0.0, 0.0, 0.42319008112684353, 0.6472318887822312],
            [1.0, 1.0, 0.5768099188731565, 0.35276811121776874],
        ),
        (amounts, [-1.0, 0.0, 1e-9, 200.0], [0.0, 0.0, 0.3, 1.0], [1.0, 1.0, 0.7, tail]),
        (minus, [-200.0, -1e-9, 0.0, 1.0], [tail, 0.7, 0.7, 1.0], [1.0, 0.3, 0.3, 0.0]),
        (
            truncate(amounts, high=1.0),
            [0.0, 1e-9, 2.0],
            [0.0, 0.3 / 0.65, 1.0],
            [1.0, 0.35 / 0.65, 0.0],
        ),
    ]
    for d, at, below, above in cases:
        for upper, want in ((False, below), (True, above)):
            got = _log_tail(d, t(*at), upper, before=True).exp()
            torch.testing.assert_close(got, t(*want), rtol=1e-6, atol=0.0)
        torch.testing.assert_close(_cdf_ends(d, t(*at))[0], t(*below), rtol=1e-6, atol=1e-14)


def test_exact_values_of_mixtures_of_counts_in_other_units() -> None:
    rate, tenth = torch.tensor([0.4, 2.5, 6.0], dtype=F64), AffineTransform(0.0, 0.1)
    parts = [Poisson(rate), Geometric(1.0 / (1.0 + rate))]
    counts, image = mixture(parts), mixture([propagate(tenth, p) for p in parts])
    for level in (0.1, 0.5, 0.9):
        q = torch.full((3,), level, dtype=F64)
        assert torch.equal(image.icdf(q), tenth(counts.icdf(q)))


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("units", ["exp", "expm1", "1/2 - 2 y"])
def test_quantiles_on_both_sides_of_a_limit_in_a_mixture(units: str, dtype: torch.dtype) -> None:
    """Exact at the limit, and right beside it where it has most of the probability."""
    t: Transform = AffineTransform(0.5, -2.0)
    if units != "1/2 - 2 y":
        t = ComposeTransform([ExpTransform(), AffineTransform(-float(units == "expm1"), 1.0)])
    loc = torch.tensor([0.3, -0.5, -1.0, -1.5, -2.0, -3.0], dtype=dtype)  # 0.9987 at the limit
    q = torch.tensor([1e-3, 0.05, 0.3, 0.72, 0.9, 0.97, 0.99, 0.9995], dtype=dtype)
    slack = 1e-8 if dtype == F64 else 1e-3
    for d in (censor(Normal(loc, 1.0), low=0.0), censor(Normal(-loc, 1.0), high=0.0)):
        want = t(quantile(d, q if t.sign > 0 else 1.0 - q))
        two = [propagate(t, d), propagate(t, d)]
        for law in (mixture(two), propagate(t, mixture([d, d])), truncate(mixture(two), low=-99.0)):
            got = quantile(law, q)
            torch.testing.assert_close(got, want, rtol=slack, atol=slack)
            limit = t(torch.zeros((), dtype=dtype))
            assert torch.equal(got == limit, want == limit)


def test_a_zero_far_from_zero() -> None:
    """Quantiles of a mixture are exact at a value with a probability, whatever its size."""
    units = AffineTransform(torch.tensor(2.0**21, dtype=F64), torch.tensor(2.0**-16, dtype=F64))
    d = propagate(units, _often_zero(LogNormal(LOC, 0.5)))
    q = torch.linspace(0.02, 0.98, 24, dtype=F64)[:, None].expand(-1, 3)
    assert torch.equal(_quantile(d, q) == 2.0**21, q < P0)
    low, _ = interval(d, alpha=0.1)
    assert torch.equal(low == 2.0**21, 0.05 < P0)
