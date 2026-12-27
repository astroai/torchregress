"""Gradients of the CRPS, the mean, the spread and the CDF of distributions, also where a target
meets a limit, a knot or the centre of one.

Where ``loc`` and ``scale`` move all of a distribution, ``Y = loc + scale Z`` with its limits, point
masses and draws, its CDF, its score and its moments give their own slopes exactly.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from functools import partial

import pytest
import torch
from torch import Tensor
from torch.autograd.graph import saved_tensors_hooks
from torch.distributions import (
    AffineTransform,
    Categorical,
    Distribution,
    Gamma,
    Gumbel,
    Laplace,
    MixtureSameFamily,
    Normal,
    Pareto,
    Poisson,
    StudentT,
    Uniform,
)

from torchregress.distributions import (
    AsymmetricLaplace,
    Empirical,
    Histogram,
    QuantileDistribution,
    SkewNormal,
    cdf,
    censor,
    convolve,
    interval,
    mixture,
    propagate,
    quantile,
    truncate,
)
from torchregress.distributions._quadrature import crps_by_quadrature
from torchregress.distributions._support import with_moments
from torchregress.distributions._univariate import _cdf_ends, _log_tail, _normal_scores
from torchregress.distributions.crps import exact_crps
from torchregress.metrics import crps

F64 = torch.float64
# Draws in standard units, one column for all rows.
DRAWS = torch.tensor([-1.4, -0.6, -0.55, 0.1, 0.7, 0.72, 1.9], dtype=F64)[:, None]
MANY = torch.special.ndtri(torch.linspace(0.0, 1.0, 1002, dtype=F64)[1:-1])[:, None]


def _counts(loc: Tensor, scale: Tensor, rate: float) -> Distribution:
    return propagate(AffineTransform(loc, scale), Poisson(torch.full_like(loc, rate)))


def _gamma(loc: Tensor, scale: Tensor, shape: float) -> Distribution:
    """Its density is infinite at ``loc`` for a shape below 1."""
    return propagate(AffineTransform(loc, scale), Gamma(torch.full_like(loc, shape), 1.0))


def _uniform(loc: Tensor, scale: Tensor) -> Distribution:
    return propagate(AffineTransform(loc, scale), Uniform(torch.zeros_like(loc), 1.0))


def _draws(loc: Tensor, scale: Tensor, draws: Tensor = DRAWS) -> Distribution:
    return Empirical(loc + scale * draws.to(loc.dtype))


def _at(z: list[float], loc: Tensor, scale: Tensor) -> Tensor:
    """The values ``[rows, K]`` at ``z`` in standard units."""
    return loc[:, None] + scale[:, None] * torch.tensor(z, dtype=loc.dtype)


def _histogram(loc: Tensor, scale: Tensor) -> Distribution:
    probs = torch.tensor([0.2, 0.5, 0.3], dtype=loc.dtype).expand(len(loc), -1)
    return Histogram(_at([0.0, 0.53, 1.0, 2.0], loc, scale), probs)


def _quantiles(loc: Tensor, scale: Tensor) -> Distribution:
    return QuantileDistribution([0.1, 0.4, 0.7, 0.9], _at([0.0, 0.53, 1.0, 2.0], loc, scale))


def _nine_to_one(first: Distribution, second: Distribution) -> Distribution:
    return mixture([first, second], torch.tensor([0.9, 0.1]).log())


Law = Callable[[Tensor, Tensor], Distribution]

LAWS: dict[str, Law] = {
    "gamma(0.1) up to a limit": lambda m, s: truncate(_gamma(m, s, 0.1), high=m + 3 * s),
    "gamma(0.5) up to a limit": lambda m, s: truncate(_gamma(m, s, 0.5), high=m + 3 * s),
    "censored gamma(0.1)": lambda m, s: censor(_gamma(m, s, 0.1), high=m + 3 * s),
    "gumbel between limits": lambda m, s: truncate(Gumbel(m, s), low=m - s, high=m + 2 * s),
    "exponentials": lambda m, s: mixture([_gamma(m, s, 1.0), _gamma(m, s / 2, 1.0)]),
    "uniform and a normal": lambda m, s: mixture([_uniform(m, s), Normal(m, s)]),
    "gamma(0.1) and a normal": lambda m, s: mixture([_gamma(m, s, 0.1), Normal(m + s, s / 2)]),
    "censored skew normal": lambda m, s: censor(SkewNormal(m, s, 3.0), high=m + s),
    "counts": lambda m, s: _counts(m, s, 2.0),
    "counts in two units": lambda m, s: mixture([_counts(m, s, 2.0), _counts(m, s / 1.3, 2.0)]),
    "counts and a normal": lambda m, s: mixture([_counts(m, s, 2.0), Normal(m, s)]),
    "500 counts and a normal": lambda m, s: mixture([_counts(m, s / 200, 500.0), Normal(m, s)]),
    "counts and gamma(0.1)": lambda m, s: mixture([_counts(m, s, 2.0), _gamma(m, s, 0.1)]),
    "draws": _draws,
    "draws and a normal": lambda m, s: mixture([_draws(m, s), Normal(m, s)]),
    "a thousand draws and a normal": lambda m, s: _nine_to_one(_draws(m, s, MANY), Normal(m, s)),
    # With a closed form, and targets at both ends
    "uniform": lambda m, s: _uniform(m, 2 * s),
    "histogram": _histogram,
    "quantiles": _quantiles,
    "normal between limits": lambda m, s: truncate(Normal(m, s), low=m, high=m + 2 * s),
    "laplace between limits": lambda m, s: truncate(Laplace(m, s), low=m, high=m + 2 * s),
    "histogram between limits": lambda m, s: truncate(_histogram(m, s), low=m, high=m + 0.53 * s),
    "censored normal": lambda m, s: censor(Normal(m, s), low=m, high=m + 2 * s),
    "censored laplace": lambda m, s: censor(Laplace(m, s), low=m, high=m + 2 * s),
}
LAWS |= {
    f"{name}, {how}": partial(lambda law, cut, m, s: cut(law(m, s), high=m + 2.6 * s), law, cut)
    for how, cut in (("truncated", truncate), ("censored", censor))
    for name, law in list(LAWS.items())
    if name.startswith(("counts", "draws"))
}
del LAWS["counts"]  # a closed form, with the slope of one side where the target is a count


def _leaves(dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
    """``loc``, ``scale`` and targets in standard units; 0 is a limit and a count, 2 a count."""
    grid = [[-1.0, 0.0, 3.0], [0.5, 2.0], [-5.0, 0.0, 0.02, 0.53, 2.0, 2.31, 20.0]]
    loc, scale, z = torch.cartesian_prod(*(torch.tensor(v, dtype=dtype) for v in grid)).T
    return loc.clone().requires_grad_(), scale.clone().requires_grad_(), z


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("name", LAWS)
def test_slopes_of_a_law_that_moves(name: str, dtype: torch.dtype) -> None:
    loc, scale, z = _leaves(dtype)
    law = LAWS[name](loc, scale)
    y = (loc + scale * z).detach().requires_grad_()
    score = crps(law, y, reduction="none")
    slope = partial(torch.autograd.grad, inputs=(loc, scale), materialize_grads=True)
    got = torch.autograd.grad(score.sum(), (y, loc, scale), retain_graph=True)
    by_loc = 1.0 - sum(_cdf_ends(law, y))  # at a point mass, the mean of both sides
    want = [-by_loc, by_loc, (score + (y - loc) * by_loc) / scale]
    if "censored" not in name:  # the mean of a censored law is not known
        moments = with_moments(law)
        mean, std = moments.mean, moments.stddev
        got += slope(mean.sum(), retain_graph=True) + slope(std.sum())
        want += [torch.ones_like(loc), (mean - loc) / scale, torch.zeros_like(loc), std / scale]
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b.detach(), rtol=0, atol=1e-2)


CENTRED: dict[str, Law] = {
    "normal": Normal,
    "laplace": Laplace,
    "asymmetric laplace": lambda m, s: AsymmetricLaplace(m, s, torch.full_like(m, 0.3)),
    "laplaces": lambda m, s: mixture([Laplace(m, s), Laplace(m, 3 * s)]),
    "histogram": lambda m, s: Histogram(
        _at([-2.0, -1.0, 0.0, 1.0, 2.0], m, s), torch.tensor([0.1, 0.4, 0.4, 0.1]).to(m)
    ),
    "quantiles": lambda m, s: QuantileDistribution(
        [0.1, 0.3, 0.5, 0.7, 0.9], _at([-2.0, -1.0, 0.0, 1.0, 2.0], m, s)
    ),
}


@pytest.mark.parametrize("name", CENTRED)
def test_slopes_at_the_centre(name: str) -> None:
    """Where a network that starts at 0 meets a target, a limit or a level: at the peak of a
    Laplace, at a knot and at the median."""
    loc, scale = (t.requires_grad_() for t in torch.tensor([[0.0, 1.5], [1.0, 0.5]], dtype=F64))
    law, y = CENTRED[name](loc, scale), loc.detach()
    slope = partial(torch.autograd.grad, inputs=(loc, scale), retain_graph=True)
    p, below = law.log_prob(y).exp(), cdf(law, y)
    score = _normal_scores(law, y)
    pdf = torch.exp(-0.5 * score.square()) / (2.0 * torch.pi) ** 0.5
    near = y + 0.5 * scale.detach()
    by_log_density = slope(law.log_prob(near).sum())[0]
    cases = {
        "cdf": (below, -p),
        "log cdf": (_log_tail(law, y, upper=False), -p / below),
        "log sf": (_log_tail(law, y, upper=True), p / (1.0 - below)),
        "normal score": (score, -p / pdf),
        "quantile": (quantile(law, below[0].item()), torch.ones_like(y)),
        "censored below": (censor(law, low=y).log_prob(y), -p / below),
        "censored above": (censor(law, high=y).log_prob(y), p / (1.0 - below)),
        "truncated": (truncate(law, low=y).log_prob(near), by_log_density - p / (1.0 - below)),
        "crps": (crps(law, y, reduction="none"), 1.0 - 2.0 * below),
    }
    for what, (value, want) in cases.items():
        got, tol = slope(value.sum())[0], 1e-2 if what == "crps" else 1e-6
        torch.testing.assert_close(got, want.detach(), rtol=tol, atol=tol, msg=what)


def test_slopes_of_a_histogram_with_empty_bins() -> None:
    """``F = sum_{j <= k} p_j / sum_j p_j``, and an empty bin beyond the others counts too."""
    p = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=F64, requires_grad=True)
    law = Histogram(torch.arange(5.0, dtype=F64), p)
    for at, want in ((1.0, [0.5, -0.5, -0.5, -0.5]), (2.0, [0.0, 0.0, -1.0, -1.0])):
        (got,) = torch.autograd.grad(cdf(law, torch.tensor(at)), p, retain_graph=True)
        torch.testing.assert_close(got, torch.tensor(want, dtype=F64))


SMOOTH: dict[str, Law] = {
    "normal": Normal,
    "skew normal": lambda m, s: SkewNormal(m, s, 3.0),
    "normal and gumbel": lambda m, s: mixture([Normal(m, s), Gumbel(m + s, s / 2)]),
    "gumbel with noise": lambda m, s: convolve(Gumbel(m, s), Normal(0.0 * m, s)),
}


@pytest.mark.parametrize("name", SMOOTH)
def test_second_derivatives(name: str) -> None:
    """That by the target is twice the density, and those by ``loc`` and ``scale`` follow."""
    loc, scale, z = _leaves(F64)
    law = SMOOTH[name](loc, scale)
    y = (loc + scale * z).detach().requires_grad_()
    leaves = (y, loc, scale)
    first = torch.autograd.grad(crps_by_quadrature(law, y).sum(), leaves, create_graph=True)
    with torch.no_grad():
        twice, speeds = 2.0 * law.log_prob(y).exp(), (-torch.ones_like(z), torch.ones_like(z), z)
    for g, a in zip(first, speeds, strict=True):
        second = torch.autograd.grad(g.sum(), leaves, retain_graph=True)
        for h, b in zip(second, speeds, strict=True):
            torch.testing.assert_close(h, a * b * twice, rtol=0, atol=2e-3)


@pytest.mark.parametrize("name", ["draws and a normal", "counts and a normal", "draws, truncated"])
def test_slopes_of_quantiles_on_a_point_mass(name: str) -> None:
    loc, scale = (torch.tensor([v], dtype=F64, requires_grad=True) for v in (0.3, 1.7))
    for level in (0.12, 0.3, 0.55, 0.8, 0.95):
        q = quantile(LAWS[name](loc, scale), level)
        by_loc, by_scale = torch.autograd.grad(q.sum(), (loc, scale))
        torch.testing.assert_close(by_loc, torch.ones_like(loc))
        torch.testing.assert_close(by_scale, ((q - loc) / scale).detach())


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_slopes_of_quantiles_near_level_one(dtype: torch.dtype) -> None:
    """They are those of the mirror image near level 0, where the CDF keeps its digits."""
    level = 2.0 * torch.finfo(dtype).eps
    others: tuple[Callable[[Tensor, Tensor], Distribution], ...]
    others = (Normal, Laplace, partial(StudentT, torch.tensor(5.0, dtype=dtype)))
    for other in others:
        ends = []
        for sign in (1.0, -1.0):
            start = torch.tensor([[0.3, -1.7], [0.0, 0.2], [0.0, 0.0]], dtype=dtype)
            loc, log_scale, logits = (t.requires_grad_() for t in start)
            m, s = sign * loc, log_scale.exp()
            law = mixture([Normal(m[0], s[0]), other(m[1], s[1])], logits)
            end = interval(law, alpha=2.0 * level)[int(sign > 0)]
            ends.append(torch.autograd.grad(sign * end, (loc, log_scale, logits)))
        for got, want in zip(*ends, strict=True):
            torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_slopes_of_a_spread_that_is_almost_infinite(dtype: torch.dtype) -> None:
    """A Pareto above a limit is a Pareto from there. With an index of 2.1, half of the slope of its
    spread lies where the probability is below 1e-15. The slopes come from terms of 1e14 that
    cancel, so that the rounding of another computer moves them by up to 1%."""
    index, low = (torch.tensor(v, dtype=dtype, requires_grad=True) for v in (2.1, 2.0))
    cut = with_moments(truncate(Pareto(torch.ones_like(low), index), low=low)).stddev
    want = torch.autograd.grad(Pareto(low, index).stddev, (index, low))
    torch.testing.assert_close(torch.autograd.grad(cut, (index, low)), want, rtol=3e-2, atol=0)


def test_slopes_of_weights_and_of_narrow_and_distant_parts() -> None:
    """Against the closed form of a mixture of normals: a part that is a thousandth as wide as
    another one, and a gap between two of them."""

    def t(*values: float) -> Tensor:
        return torch.tensor(values, dtype=F64)

    leaves = [t(0.3, -0.2, 0.1), t(-2.0, 0.3, 9.0), t(1e-3, 1.0, 0.02).log()]
    y, slopes = t(-3.0, -2.0, 0.0, 5.0, 9.0, 12.0), []
    for score in (exact_crps, crps_by_quadrature):
        logits, loc, log_scale = (t.expand(6, 3).clone().requires_grad_() for t in leaves)
        law = MixtureSameFamily(Categorical(logits=logits), Normal(loc, log_scale.exp()))
        slopes.append(torch.autograd.grad(score(law, y).sum(), (logits, loc, log_scale)))
    for want, got in zip(*slopes, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=5e-3)


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("name", ["draws", "draws and a normal", "draws, truncated"])
def test_what_is_read_without_gradients_leaves_those_of_a_score(name: str, mode: type) -> None:
    slopes = []
    for first in (False, True):
        loc, scale, z = _leaves(F64)
        law, y = LAWS[name](loc, scale), (loc + scale * z).detach()
        if first:
            with mode():
                interval(law, alpha=0.1)
                crps(law, y)
        slopes.append(torch.autograd.grad(crps(law, y), (loc, scale)))
    for want, got in zip(*slopes, strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("name", ["gamma(0.5) up to a limit", "counts and a normal, truncated"])
def test_a_score_inside_a_checkpoint(name: str) -> None:
    """Such hooks, also those of ``save_on_cpu``, are refused by ``torch.func``."""
    loc, scale, z = _leaves(F64)
    y, slopes = (loc + scale * z).detach(), []
    for hooks in (nullcontext(), saved_tensors_hooks(lambda t: t, lambda t: t)):
        with hooks:
            score = crps(LAWS[name](loc, scale), y)
        slopes.append(torch.autograd.grad(score, (loc, scale)))
    for want, got in zip(*slopes, strict=True):
        torch.testing.assert_close(got, want)
