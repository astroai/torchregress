r"""The CRPS of a distribution: a closed form by type, else a quadrature of the CDF.

:func:`exact_crps` looks a closed form up, walking the class hierarchy, and integrates the CDF of
the types that have none. :func:`torchregress.metrics.crps` uses the fair estimator from draws
for what is left: distributions without a CDF.

Formulas: Gneiting & Raftery (2007) (Normal), Jordan, Krueger & Lerch (2019,
``scoringRules``) (Laplace, Student-t, Gamma, Beta), Wei & Held (2014) (Poisson), Murphy (1971)
(ordered classes), Grimit et al. (2006) (Normal mixtures), Ferro et al. (2008) (fair ensemble
estimator).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import torch
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Beta,
    Categorical,
    Cauchy,
    Distribution,
    Gamma,
    Independent,
    Laplace,
    MixtureSameFamily,
    Normal,
    Poisson,
    StudentT,
    TransformedDistribution,
)

from ..utils.numerics import as_like, row_blocks, work_dtype
from ._quadrature import crps_by_quadrature
from ._special import _lgamma_ratio, _student_t_log_cdf_vec, _t_log_density
from ._support import (
    _is_transformed,
    law_of,
    log_density,
    ours,
    plain,
    student_t,
    undo,
)
from ._univariate import _cdf
from .empirical import Empirical, _LinearCDF, half_apart, together, weighted_draws

_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

_CRPSFn = Callable[[Any, Tensor], Tensor | None]
_REGISTRY: dict[type, _CRPSFn] = {}


def closed_form(cls: type) -> Callable[[_CRPSFn], _CRPSFn]:
    """Take ``fn(dist, y)`` for the CRPS of ``cls``. It returns the shape ``dist.batch_shape``
    broadcast with ``y``, or ``None`` for an instance that it cannot score."""

    def decorator(fn: _CRPSFn) -> _CRPSFn:
        _REGISTRY[cls] = fn
        return fn

    return decorator


def exact_crps(dist: Distribution, y: Tensor) -> Tensor | None:
    """CRPS of ``dist`` at ``y`` by a closed form or a quadrature of the CDF, or ``None`` without a
    CDF. It is infinite where ``y`` is."""
    score, finite = None, y.isfinite()
    at = torch.where(finite, y, 0.0)
    try:
        dist = plain(dist)
        law = law_of(type(dist))
        if law is not Empirical and (found := weighted_draws(dist)) is not None:
            x, p = together(found)
            score = mean_distance(x, at, p=p) - half_apart(found)[0]
        for cls in law.__mro__ if ours(law) else ():
            if cls in _REGISTRY and score is None:
                score = _REGISTRY[cls](dist, at)
        score = crps_by_quadrature(dist, at) if score is None else score
    except NotImplementedError:
        return None
    return torch.where(finite, score, y.abs())


def ensemble_crps(draws: Tensor, y: Tensor) -> Tensor:
    """Fair CRPS of draws ``[S, ...]``: ``E|X - y| - E|X - X'| / 2`` without a bias."""
    return _crps_empirical(Empirical(draws, validate_args=False), y)


def beside(draws: Tensor, y: Tensor) -> Tensor:
    """``draws [S, *shape]`` with axes of size one after the first where ``y`` has more axes than
    ``shape``: each draw of one prediction meets each of its targets."""
    more = max(0, y.dim() + 1 - draws.dim())
    return draws.reshape(draws.shape[:1] + (1,) * more + draws.shape[1:])


def mean_distance(
    draws: Tensor,
    y: Tensor,
    size: Callable[[Tensor], Tensor] = torch.abs,
    p: Tensor | None = None,
) -> Tensor:
    """``E|X - y|`` over ``draws [S, *shape]``, with the probabilities ``p``, in blocks of them: one
    prediction for many targets has more pairs than draws. ``size`` is that of a difference."""
    x = beside(draws, y)
    blocks = row_blocks(len(x), max(x[:1].numel(), y.numel()))
    if p is None:
        return cast(Tensor, sum(size(x[b] - y).sum(0) for b in blocks)) / len(x)
    p = beside(p, y)
    return cast(Tensor, sum((p[b] * size(x[b] - y)).sum(0) for b in blocks))


def half_difference(d: Empirical) -> Tensor:
    """``E|X - X'| / 2`` from the ``S`` draws of ``d``, by the unbiased ``1 / (S (S - 1))`` average
    over pairs, in sorted-rank form. 0 for one draw."""
    ordered, s = d._ordered(), d.n_samples
    rank = 2.0 * torch.arange(s, device=ordered.device, dtype=ordered.dtype) - s + 1.0
    return (rank * ordered).sum(-1) / max(s * (s - 1), 1)


def _half_ratio(x: Tensor) -> Tensor:
    r"""``Γ(x + 1/2) / Γ(x)``."""
    return x.sqrt() * _lgamma_ratio(x, 0.5).exp()


# For these three, with mean m, the score is (y - m) (2 F(y) - 1) + 2 E(X - m)^+ over X > y
# - E|X - X'| / 2, where the second term is a factor of the density or mass at y. In double
# precision, as the logarithm of a mass subtracts terms as large as the mean.


@closed_form(Poisson)
def _crps_poisson(d: Any, y: Tensor) -> Tensor:
    work = work_dtype(y.device)
    at, rate = y.floor().to(work), d.rate.to(work)
    bessel = torch.special.i0e(2.0 * rate) + torch.special.i1e(2.0 * rate)  # times exp(-2 rate)
    mass = log_density(Poisson(rate, validate_args=False), at).exp()
    rest = rate * (2.0 * mass - bessel)
    return (y - d.mean) * (2.0 * _cdf(d, y) - 1.0) + rest.to(y)


@closed_form(Gamma)
def _crps_gamma(d: Any, y: Tensor) -> Tensor:
    work = work_dtype(y.device)
    k, x = d.concentration.to(work), (d.rate * y).to(work)
    density = log_density(Gamma(k, torch.ones_like(k), validate_args=False), x).exp()
    rest = 2.0 * x * density - _half_ratio(k) / math.sqrt(math.pi)
    return (y - d.mean) * (2.0 * _cdf(d, y) - 1.0) + rest.to(y) / d.rate


@closed_form(Beta)
def _crps_beta(d: Any, y: Tensor) -> Tensor:
    work = work_dtype(y.device)
    a, b, x = d.concentration1.to(work), d.concentration0.to(work), y.to(work)
    density = log_density(Beta(a, b, validate_args=False), x).exp()
    pair = _half_ratio(a) * _half_ratio(b) / _half_ratio(a + b) / math.sqrt(math.pi)
    rest = (2.0 * x * (1.0 - x) * density - pair) / (a + b)
    return (y - d.mean) * (2.0 * _cdf(d, y) - 1.0) + rest.to(y)


@closed_form(Categorical)
def _crps_categorical(d: Any, y: Tensor) -> Tensor:
    """Ranked probability score of the ordered classes ``0 .. K - 1``."""
    cdf = d.probs.cumsum(-1)[..., :-1]
    k = torch.arange(cdf.shape[-1], device=cdf.device)
    return (cdf - (y.unsqueeze(-1) <= k).to(cdf)).square().sum(-1)


@closed_form(Normal)
def _crps_normal(d: Any, y: Tensor) -> Tensor:
    z = (y - d.loc) / d.scale
    pdf = torch.exp(-0.5 * z.square()) * _INV_SQRT_2PI
    return d.scale * (z * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * pdf - _INV_SQRT_PI)


@closed_form(Laplace)
def _crps_laplace(d: Any, y: Tensor) -> Tensor:
    z = (y - d.loc).abs() / d.scale
    return d.scale * (z + torch.exp(-z) - 0.75)


@closed_form(StudentT)
def _crps_student_t(d: Any, y: Tensor) -> Tensor:
    """Finite for ``df > 1/2``, also where the mean is not."""
    nu, z = torch.broadcast_tensors(d.df, (y - d.loc) / d.scale)
    work = work_dtype(z.device)
    wide, square = nu.to(work), z.to(work).square().clamp_max(torch.finfo(work).max)
    at_one = (wide - 1.0).abs() < torch.finfo(work).eps ** 0.5  # where the quotient is 0 / 0
    safe = torch.where(at_one | (wide <= 0.5), 2.0, wide)
    pdf = _t_log_density(square, torch.zeros_like(wide), safe, torch.ones_like(wide)).exp()
    # 2 sqrt(nu) B(1/2, nu - 1/2) / B(1/2, nu / 2)^2, by differences of lgamma that keep their
    # precision for large nu
    ratio = 2.0 * _lgamma_ratio(0.5 * safe, 0.5) - _lgamma_ratio(safe - 0.5, 0.5)
    const = (safe**3 / (safe - 0.5) / math.pi).sqrt() * ratio.exp()
    rest = (2.0 * pdf * (safe + square) - const) / (safe - 1.0)
    rest = torch.where(at_one, (math.log(4.0) - torch.log1p(square)) / math.pi, rest)
    rest = torch.where(wide > 0.5, rest, math.inf).to(z)
    return d.scale * (z * (2.0 * _student_t_log_cdf_vec(z, nu).exp() - 1.0) + rest)


@closed_form(Cauchy)
def _crps_cauchy(d: Any, y: Tensor) -> Tensor | None:
    return _crps_student_t(student_t(1.0, d.loc, d.scale), y)


def _a_term(m: Tensor, s: Tensor) -> Tensor:
    """``E|X|`` for ``X ~ N(m, s^2)``."""
    z = m / s
    return (
        m * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * s * torch.exp(-0.5 * z * z) * _INV_SQRT_2PI
    )


@closed_form(MixtureSameFamily)
def _crps_mixture(d: Any, y: Tensor) -> Tensor | None:
    comp = d.component_distribution
    w = d.mixture_distribution.probs  # [..., K]
    if isinstance(comp, Categorical):
        probs = (w.unsqueeze(-1) * comp.probs).sum(-2)
        return _crps_categorical(Categorical(probs=probs, validate_args=False), y)
    if type(comp) is not Normal:
        from .operators import _crps_with_noise

        return _crps_with_noise(d, y)
    k = w.shape[-1]
    if k > 128:  # more pairs than components at the nodes of an integral
        return None
    mu, sd = comp.loc, comp.scale
    score = (w * (_a_term(y.unsqueeze(-1) - mu, sd) - w * sd * _INV_SQRT_PI)).sum(-1)
    first, other = torch.triu_indices(k, k, 1, device=w.device)
    for b in row_blocks(len(first), w[..., 0].numel()):
        i, j = first[b], other[b]
        apart = _a_term(mu[..., i] - mu[..., j], (sd[..., i].square() + sd[..., j].square()).sqrt())
        score = score - (w[..., i] * w[..., j] * apart).sum(-1)
    return score


@closed_form(Independent)
def _crps_independent(d: Any, y: Tensor) -> Tensor | None:
    return exact_crps(d.base_dist, y)


@closed_form(TransformedDistribution)
def _crps_affine(d: Any, y: Tensor) -> Tensor | None:
    """An affine map of the outcome scales the score."""
    *rest, last = d.transforms
    if type(last) is not AffineTransform or not _is_transformed(d):
        return None
    base = TransformedDistribution(d.base_dist, rest, validate_args=False) if rest else d.base_dist
    score = exact_crps(base, undo(last, y))
    return None if score is None else score * abs(last.scale)


@closed_form(Empirical)
def _crps_empirical(d: Any, y: Tensor) -> Tensor:
    return mean_distance(d.samples, y) - half_difference(d)


@closed_form(_LinearCDF)
def _crps_linear_cdf(d: Any, y: Tensor) -> Tensor:
    """Exact CRPS of a CDF that is linear between knots, with exponential tails or none:
    the integral of ``(F(t) - 1{y <= t})^2`` over each piece."""
    x, f = d._q, d._f
    y = as_like(y, x)
    y = y.expand(torch.broadcast_shapes(y.shape, d.batch_shape)).unsqueeze(-1)
    a, b, fa, fb = x[..., :-1], x[..., 1:], f[..., :-1], f[..., 1:]
    # A target at a knot counts for the slope in one place only: the piece before it, or the way
    # to the first knot.
    c = torch.where(y <= a, a, torch.where(y > b, b, y))
    fc = fa + (fb - fa) * (c - a) / (b - a).masked_fill(a == b, 1.0)  # equal quantiles
    below = (c - a) * (fa * fa + fa * fc + fc * fc) / 3.0
    gc, gb = 1.0 - fc, 1.0 - fb
    above = (b - c) * (gc * gc + gc * gb + gb * gb) / 3.0
    out = (below + above).sum(-1)
    first, last = x[..., :1], x[..., -1:]
    left, right = torch.where(y <= first, first - y, 0.0), torch.where(y > last, y - last, 0.0)
    if d._tails is not None:
        _, m0, b0, _, m1, b1 = d._tail_terms(x)
        left = left - 2.0 * b0 * m0 * -torch.expm1(-left / b0) + 0.5 * b0 * m0.square()
        right = right - 2.0 * b1 * m1 * -torch.expm1(-right / b1) + 0.5 * b1 * m1.square()
    return out + (left + right).squeeze(-1)
