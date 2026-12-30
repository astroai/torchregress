"""CDF, quantiles and normal scores of any univariate distribution (private).

torch gives a CDF or an inverse CDF to some families only. The helpers here cover all: families
with a formula by :mod:`._elementary`, Student-t's, Betas and counts by the incomplete beta and
gamma functions, mixtures from their components, transforms from their base, and quantiles by
Newton steps (mixtures of Normals and Student-t's) or by a search on the CDF, once for rows that
share their shape. In the tails, where
``F`` or ``1 - F`` rounds to 1, they work with logarithms.

A distribution that knows more about itself says so by methods: ``_log_tail(x, upper)`` and
``_tail_quantile(q, upper)`` for its tails, or ``_to_normal(y)`` and ``_from_normal(z)`` when it
is a map of a standard normal. Univariate transforms of another distribution need neither.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from functools import partial
from statistics import NormalDist
from typing import Any, cast

import torch
from torch import Tensor
from torch.distributions import (
    Beta,
    Binomial,
    Cauchy,
    Distribution,
    Exponential,
    Gamma,
    Geometric,
    Gumbel,
    Kumaraswamy,
    Laplace,
    MixtureSameFamily,
    NegativeBinomial,
    Normal,
    Poisson,
    StudentT,
    Weibull,
)

from ..utils.numerics import (
    as_like,
    mills_ratio,
    normal_cdf,
    normal_icdf,
    normal_log_cdf,
    row_blocks,
    traced,
    work_dtype,
)
from . import _elementary
from ._special import _reg_inc_beta, _reg_inc_gamma
from ._support import (
    _bounds,
    _constraint,
    _is_transformed,
    _pull,
    _push,
    atoms,
    gives,
    has_moments,
    into_support,
    is_a,
    is_discrete,
    jumps,
    limits,
    log_density,
    log_sum,
    massive,
    nearest,
    plain,
    unchecked,
)
from .empirical import draws_quantile, weighted_draws
from .families import SkewNormal, SkewT
from .pytree import _kind
from .student_t_mixture import _mixture_tail_quantile


def _sign(d: Any, like: Tensor) -> Tensor:
    """1 where the map of a transformed ``d`` increases, else -1."""
    sign = 1
    for t in d.transforms:
        sign = sign * t.sign
    return torch.as_tensor(sign, device=like.device)


def _by_sign(sign: Any, up: Callable[[], Tensor], down: Callable[[], Tensor]) -> Tensor:
    """``up()`` where a map increases, and ``down()`` where it decreases."""
    if not isinstance(sign, Tensor):
        return up() if sign > 0 else down()
    if not traced() and bool((sign > 0).all()):
        return up()
    return torch.where(sign > 0, up(), down())


def _inside(d: Distribution, x: Tensor) -> tuple[Tensor, Tensor | None]:
    """:func:`into_support` for a CDF. A discrete ``d`` also has one between its values, and
    that of a continuous one is 0 or 1 at the ends of the support."""
    discrete = is_discrete(d)
    return into_support(_constraint(d), x.floor() if discrete else x, ends=discrete)


def _own_tail(d: Any, x: Tensor, upper: bool = False, log: bool = False) -> Tensor:
    """``F(x)`` inside the support, or ``log F(x)`` if ``log``, or ``log(1 - F(x))`` if ``upper``
    too. Exact in both tails for torch's families, some of which have no CDF there."""
    if is_a(d, Gamma):  # a Chi2 too
        return _reg_inc_gamma(d.concentration, d.rate * x, upper, log, shape_gradient=True)
    if type(d) is Poisson:
        tail = _reg_inc_gamma(x + 1.0, d.rate, not upper, log)
        return torch.where(d.rate == 0, -math.inf, tail) if log and upper else tail
    if type(d) is Beta:
        return _reg_inc_beta(d.concentration1, d.concentration0, x, 1.0 - x, upper, log)
    if type(d) in (NegativeBinomial, Binomial):
        if _kind(d) == "logits":  # 1 - probs keeps its digits if probs is close to 1
            p, q = d.logits.sigmoid(), (-d.logits).sigmoid()
        else:
            p, q = d.probs, 1.0 - d.probs
        if type(d) is NegativeBinomial:
            return _reg_inc_beta(d.total_count, x + 1.0, q, p, upper, log)
        more = d.total_count - x  # none left at the last value, where F is 1
        tail = _reg_inc_beta(more.clamp_min(1.0), x + 1.0, q, p, upper, log)
        last = 0.0 if upper else 1.0
        return torch.where(more > 0, tail, (-math.inf if upper else 0.0) if log else last)
    if type(d) is Normal and not log:
        return normal_cdf((x - d.loc) / d.scale)
    fast = not log and type(d) in (Exponential, Geometric, Weibull, Kumaraswamy)
    log_tail = _elementary.log_tail(d, x, upper or fast)
    if log_tail is not None:
        return log_tail if log else -torch.expm1(log_tail) if fast else log_tail.exp()
    try:
        if not gives(d, "cdf"):
            raise NotImplementedError
        with unchecked():
            c = d.cdf(x)
    except NotImplementedError as err:
        draws = next((name for name in ("sample", "rsample") if gives(d, name)), None)
        use = f"use draws of it, Empirical(dist.{draws}((1000,)))" if draws else "write one"
        raise NotImplementedError(f"{type(d).__name__} has no cdf of its own; {use}") from err
    if upper:  # a multiple of eps / 2: 0 only says that it is smaller
        c = (1.0 - c).clamp_min(torch.finfo(c.dtype).eps / 2)
    return c.clamp_min(torch.finfo(c.dtype).tiny).log() if log else c


def _log_tail(d: Any, x: Tensor, upper: bool, before: bool = False) -> Tensor:
    """``log P(Y <= x)``, or ``log P(Y > x)`` if ``upper``: accurate in that tail for torch's
    families, their mixtures and transforms, and distributions with a method for it. With
    ``before`` a jump at ``x`` lies above it: ``log P(Y < x)`` and ``log P(Y >= x)``."""
    d = plain(d)
    if before and is_discrete(d):
        x, before = x.ceil() - 1.0, False
    split = {"before": True} if before and jumps(d) else {}
    if hasattr(d, "_to_normal"):
        z = d._to_normal(x, **split)
        return normal_log_cdf(-z if upper else z)
    if hasattr(d, "_log_tail"):
        return d._log_tail(x, upper, **split)
    if is_a(d, MixtureSameFamily) and not d.event_shape:
        each = _log_tail(d.component_distribution, x.unsqueeze(-1), upper, before)
        log_w = torch.log_softmax(cast(Tensor, d.mixture_distribution.logits), dim=-1)
        return log_sum(log_w + each, -1)
    if _is_transformed(d):
        x, sign, side = _pull(d, x)
        up = partial(_log_tail, d.base_dist, x, upper, before)
        down = partial(_log_tail, d.base_dist, x, not upper, not before)
        log_tail = _by_sign(sign, up, down)
    else:
        x, side = _inside(d, x)
        log_tail = _own_tail(d, x, upper, log=True)
    if side is None:
        return log_tail
    return torch.where(side == 0, log_tail, torch.where((side > 0) == upper, -math.inf, 0.0))


def _log_cdf(d: Distribution, x: Tensor) -> Tensor:
    """``log F(x)`` (see :func:`_log_tail`)."""
    return _log_tail(d, x, upper=False)


def _log_sf(d: Distribution, x: Tensor) -> Tensor:
    """``log(1 - F(x))`` (see :func:`_log_tail`)."""
    return _log_tail(d, x, upper=True)


def _cdf(d: Any, x: Tensor) -> Tensor:
    """``d.cdf(x)``, also outside the support, and for torch's Student-t, Beta and counts, which
    have none, their mixtures and transforms."""
    d = plain(d)
    if is_a(d, MixtureSameFamily) and not d.event_shape:
        each = _cdf(d.component_distribution, x.unsqueeze(-1))
        return (each * cast(Tensor, d.mixture_distribution.probs)).sum(-1)
    if _is_transformed(d):
        x, sign, side = _pull(d, x)
        rest = partial(_log_tail, d.base_dist, x, upper=True, before=True)
        c = _by_sign(sign, partial(_cdf, d.base_dist, x), lambda: rest().exp())
    else:
        x, side = _inside(d, x)
        c = _own_tail(d, x)
    return c if side is None else torch.where(side == 0, c, (side > 0).to(c.dtype))


def _cdf_ends(d: Any, x: Tensor, wide: bool = False) -> tuple[Tensor, Tensor]:
    """``P(Y < x)`` and ``P(Y <= x)``: one tensor for a ``d`` whose CDF does not jump. Beyond
    quantiles that are all equal up to an end, whose tail has no width, nothing is known: with
    ``wide`` the two are 0 and the first level there, or the last level and 1."""
    d = plain(d)
    if hasattr(d, "_cdf_ends"):
        return d._cdf_ends(x, wide)
    if is_a(d, MixtureSameFamily) and not d.event_shape:
        w = cast(Tensor, d.mixture_distribution.probs)
        ends = _cdf_ends(d.component_distribution, x.unsqueeze(-1), wide)
        upto = (ends[1] * w).sum(-1)
        return upto if ends[0] is ends[1] else (ends[0] * w).sum(-1), upto
    if _is_transformed(d) and jumps(d):
        x, sign, side = _pull(d, x)
        ends = torch.stack(_cdf_ends(d.base_dist, x, wide))
        ends = _by_sign(sign, lambda: ends, lambda: 1.0 - ends.flip(0))
        if side is not None:
            ends = torch.where(side == 0, ends, (side > 0).to(ends.dtype))
        return ends[0], ends[1]
    upto = _cdf(d, x)
    if is_discrete(d):
        return _cdf(d, x.ceil() - 1.0), upto
    return _log_tail(d, x, upper=False, before=True).exp() if jumps(d) else upto, upto


def _quantile(d: Any, q: Tensor, upper: Tensor | None = None, wide: Tensor | None = None) -> Tensor:
    r"""``F^{-1}(q)`` of a univariate ``d``, and ``F^{-1}(1 - q)`` where ``upper`` is true;
    for a discrete ``d`` the smallest value whose CDF reaches the level. ``wide`` is ``q`` in
    double precision, where a level underflows in the precision of ``d``.

    From a formula or ``d.icdf`` where there is one. Student-t's and mixtures of Normals or
    Student-t's are solved by safeguarded Newton steps, the rest by :func:`_search`, both on the
    nearer tail when ``upper`` is given, so extreme quantiles keep their relative accuracy, and an
    interval holds the point masses at its ends. Solved quantiles carry the gradient of the
    implicit function theorem.
    """
    d = plain(d)
    if hasattr(d, "_from_normal"):
        z = normal_icdf(q)
        return d._from_normal(z if upper is None else torch.where(upper, -z, z))
    if _is_transformed(d):
        down = _sign(d, q) < 0
        return _push(d, _quantile(d.base_dist, q, down if upper is None else upper ^ down, wide))
    side = torch.zeros_like(q, dtype=torch.bool) if upper is None else upper
    x = _elementary.quantile(d, q, side)
    if x is not None:
        return x
    parts = _standardized(d)
    if parts is None or traced():  # under vmap no shape may depend on values
        return _solved_quantile(d, q, upper, wide)
    loc, scale, family, shapes = parts
    return loc + scale * _standard_quantile(family, shapes, q, upper, wide)


def _solved_quantile(d: Any, q: Tensor, upper: Tensor | None, wide: Tensor | None) -> Tensor:
    """:func:`_quantile` of a ``d`` without a formula, row by row."""
    if upper is None:
        level = q
    elif hasattr(d, "_tail_quantile"):
        return d._tail_quantile(q, upper)
    else:
        level = _below_one(q, upper)
    solved = _solve_mixture(d, q if wide is None else wide, upper)
    if solved is not None:
        return _implicit_gradient(d, solved, q, upper)
    if gives(d, "icdf"):
        with contextlib.suppress(NotImplementedError), unchecked():
            return d.icdf(level)
    return _solve(d, q, upper)


def _below_one(q: Tensor, upper: Tensor) -> Tensor:
    """``q``, or ``1 - q`` where ``upper``; not 1, whose quantile may be infinite."""
    return torch.where(upper, 1.0 - q, q).clamp(max=1.0 - torch.finfo(q.dtype).eps / 2)


def _solve(
    d: Distribution,
    q: Tensor,
    upper: Tensor | None = None,
    log_tail: Callable[[Tensor, bool], Tensor] | None = None,
) -> Tensor:
    """:func:`_quantile` by :func:`_search`. With ``upper`` on the logarithm of the mass in that
    tail, since a level near 1 has too few digits left. ``log_tail(x, upper)`` stands for
    :func:`_log_tail` where ``d`` has a faster way to call it many times. Mixtures of draws need no
    search."""
    if (draws := weighted_draws(d)) is not None:
        return draws_quantile(draws, q if upper is None else torch.where(upper, 1.0 - q, q))
    tail = log_tail or partial(_log_tail, d)

    def cdf(x: Tensor, *before: bool) -> Tensor:
        return tail(x, False, *before).exp() if log_tail or before else _cdf(d, x)

    level = q if upper is None else _below_one(q, upper)
    if upper is None:
        x = _search(d, level, cdf)
    else:
        below, above = (True, True) if traced() else (not bool(upper.all()), bool(upper.any()))

        def log_mass(x: Tensor, *before: bool) -> Tensor:  # increasing in x on both sides
            if not above:
                return tail(x, False, *before)
            right = -tail(x, True, *before)
            return torch.where(upper, right, tail(x, False, *before)) if below else right

        x = _search(d, torch.where(upper, -q.log(), q.log()), log_mass, upper)
    if atoms(d) > 1:  # single values, onto which a map brings what is close to them
        return nearest(d, x)
    return _implicit_gradient(d, x, q, upper, log_tail)


def _implicit_gradient(
    d: Distribution,
    x: Tensor,
    q: Tensor,
    upper: Tensor | None,
    log_tail: Callable[[Tensor, bool], Tensor] | None = None,
) -> Tensor:
    r"""``x``, where ``F(x) = q`` or, if ``upper``, ``1 - F(x) = q``, with the gradient of the
    implicit function theorem.

    The value stays ``x``; the gradient is that of one Newton step from the root,
    :math:`\partial x / \partial \theta = -(\partial F / \partial \theta) / f(x)` and
    :math:`\partial x / \partial q = 1 / f(x)`. Rows where the density vanishes (``q``
    falls in a gap between mixture components) get no gradient. Where the CDF jumps, the quantile
    is that value whatever the parameters, and moves with it.
    """
    if not torch.is_grad_enabled() or is_discrete(d):
        return x
    at = nearest(d, x, masses=2) if jumps(d) else x
    level = _cdf(d, x) if log_tail is None else log_tail(x, False).exp()
    if not (level.requires_grad or q.requires_grad or at.requires_grad):
        return x
    missing = (q if upper is None else _below_one(q, upper)) - level
    if upper is not None:  # this close to 1, F has too few digits left for a slope
        far = upper & (q < 128.0 * torch.finfo(q.dtype).eps)
        if traced() or bool(far.any()):
            above = (log_tail or partial(_log_tail, d))(x, True).exp()
            missing = torch.where(far, above - q, missing)
    with torch.no_grad():
        density = density_of_parts(d, x)
        some = density > torch.finfo(density.dtype).tiny
        if jumps(d):
            some &= ~((at == x) | massive(d, x))
    step = torch.where(some, missing / torch.where(some, density, 1.0), 0.0)
    if jumps(d):
        step = step + torch.where(at == x, at, 0.0)
    return x + (step - step.detach())


def density_of_parts(d: Any, x: Tensor) -> Tensor:
    """The slope of the CDF of ``d`` at ``x``, without a gradient: its density, or that of its other
    parts where some of them are point masses or draws."""
    if not jumps(d):
        return log_density(d, x).exp()
    if hasattr(d, "_beyond") and not jumps(d.base):  # censored
        return torch.where(d._beyond(x), 0.0, log_density(d.base, x).exp())
    if traced():
        slope = torch.func.vjp(partial(_cdf, d), x)[1]
        return slope(torch.ones_like(x))[0]
    with torch.enable_grad():  # torch.func.vjp refuses the hooks of torch.utils.checkpoint
        x = x.detach().requires_grad_()
        return torch.autograd.grad((_cdf(d, x) + 0.0 * x).sum(), x)[0]


def _bracket(
    d: Distribution, cdf: Callable[[Tensor], Tensor], low: Tensor, high: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Values ``a`` and ``b`` where ``cdf``, an increasing function of the values of ``d``, is at
    most ``low`` and at least ``high``, and what it is there.

    They start at ``mean -/+ 10 stddev`` (see :func:`_centre_and_spread`), and move out by the
    length of the bracket, up to the :func:`limits` of the values. If ``cdf`` stays below ``high``,
    ``b`` is where it was last seen to grow.
    """
    if d.event_shape:
        raise NotImplementedError(f"{type(d).__name__} has no icdf, and more than one target")
    mean, std = _centre_and_spread(d, low)
    first, last = (
        as_like(end if bound is None else bound, low)
        for bound, end in zip(limits(d, low), (-math.inf, math.inf), strict=True)
    )
    a, b = (torch.minimum(torch.maximum(mean + k * std, first), last) for k in (-10.0, 10.0))
    fa, fb = cdf(a), cdf(b)
    a, b, _ = torch.broadcast_tensors(a, b, low)
    fixed, end = traced(), b
    for _ in range(24 if fixed else 60):
        below, above = (fa > low) & (a > first), (fb < high) & (b < last)
        if not fixed and not bool((below | above).any()):
            break
        width = torch.maximum(b - a, std)
        a = torch.where(below, torch.maximum(a - width, first), a)
        b = torch.where(above, torch.minimum(b + width, last), b)
        fa, before, fb = cdf(a), fb, cdf(b)
        end = torch.where(fb > before, b, end)
    return a, torch.where(fb < high, end, b), fa, fb


def _centre_and_spread(d: Distribution, like: Tensor) -> tuple[Tensor, Tensor]:
    """The mean and the standard deviation of ``d``, or where a heavy tail leaves none another
    value and length in its units."""
    mean = std = like.new_tensor(math.nan)
    if not _integrated(d):
        try:
            mean, std = d.mean, d.stddev
        except NotImplementedError:
            pass
    known = torch.isfinite(mean) & torch.isfinite(std)
    if traced() or not bool(known.all()):
        centre, length = _location_and_scale(d, like)
        mean, std = torch.where(known, mean, centre), torch.where(known, std, length)
    mean, info = mean.to(like), torch.finfo(like.dtype)
    return mean, torch.maximum(std.to(like), info.eps * mean.abs()).clamp_min(info.tiny)


def _integrated(d: Any) -> bool:
    """Whether the mean of ``d`` is an integral of its CDF, which costs more than the search or the
    score that asks where ``d`` has mass."""
    parts = [getattr(d, name, None) for name in ("base", "noise", "base_dist")]
    parts += [getattr(d, "component_distribution", None), *getattr(d, "components", [])]
    if getattr(d, "_by_quadrature", False) or not has_moments(d):
        return True
    return any(_integrated(p) for p in parts if isinstance(p, Distribution))


def _location_and_scale(d: Any, like: Tensor) -> tuple[Tensor, Tensor]:
    """A value where ``d`` has mass and a length of that size: from its parts, from quantiles that
    need no bracket of their own, or ``loc`` and ``scale`` (0 and 1 without them)."""
    part = partial(_centre_and_spread, like=like)
    if hasattr(d, "noise"):  # a sum
        (a, s), (b, t) = part(d.base), part(d.noise)
        return a + b, s + t
    if hasattr(d, "base"):  # with limits, or recalibrated
        return part(d.base)
    if _is_transformed(d) or hasattr(d, "_from_normal"):
        low, high = (_quantile(d, like.new_tensor(q)) for q in (0.16, 0.84))
        for q in (0.02, 1e-3, 1e-5):  # further out where one value has most of the probability
            apart = low < high
            if not traced() and bool(apart.all()):
                break
            low = torch.where(apart, low, _quantile(d, like.new_tensor(q)))
            high = torch.where(apart, high, _quantile(d, like.new_tensor(1.0 - q)))
        return 0.5 * (low + high), 0.5 * (high - low)
    if hasattr(d, "components"):
        parts = torch.broadcast_tensors(*(t for c in d.components for t in part(c)))
        a, s = torch.stack(parts[::2], -1), torch.stack(parts[1::2], -1)
    elif is_a(d, MixtureSameFamily):
        a, s = part(d.component_distribution)
    else:
        return getattr(d, "loc", like.new_zeros(())), getattr(d, "scale", like.new_ones(()))
    low, high = (a - s).amin(-1), (a + s).amax(-1)
    return 0.5 * (low + high), 0.5 * (high - low)


def _standardized(d: Any) -> tuple[Any, Any, Callable[..., Distribution], list[Tensor]] | None:
    """``loc``, ``scale``, the family of ``Z`` and its shape parameters, for a ``d`` that is the
    distribution of ``loc + scale * Z``."""
    if type(d) in (Normal, Laplace, Cauchy, Gumbel):
        return d.loc, d.scale, partial(type(d), 0.0, 1.0), []
    if type(d) is StudentT:
        return d.loc, d.scale, StudentT, [d.df]
    if type(d) is SkewNormal:
        return d.loc, d.scale, partial(SkewNormal, 0.0, 1.0), [d.alpha]
    if type(d) is SkewT:
        return d.loc, d.scale, partial(SkewT, 0.0, 1.0), [d.alpha, d.df]
    if is_a(d, Gamma):  # a Chi2 too
        return 0.0, d.rate.reciprocal(), partial(Gamma, rate=1.0), [d.concentration]
    if type(d) is Beta:
        return 0.0, 1.0, Beta, [d.concentration1, d.concentration0]
    return None


def _standard_quantile(
    family: Callable[..., Distribution],
    shapes: list[Tensor],
    q: Tensor,
    upper: Tensor | None,
    wide: Tensor | None,
) -> Tensor:
    """:func:`_quantile` of ``family(*shapes)``, solved once for each distinct combination of
    shapes and level: predictions often share theirs, however many rows there are."""
    batch = torch.broadcast_shapes(q.shape, shapes[0].shape)
    rows = [None if t is None else t.expand(batch).reshape(-1) for t in (q, upper, wide, *shapes)]
    with torch.no_grad():
        one, back = _distinct([t for t in rows if t is not None])
        level, side, fine, *own = (None if t is None else t[one] for t in rows)
        law = family(*own, validate_args=False)
        z = _solved_quantile(law, cast(Tensor, level), side, fine)[back].reshape(batch)
    if any(t.requires_grad for t in (q, *shapes)):
        return _implicit_gradient(family(*shapes, validate_args=False), z, q, upper)
    return z


def _distinct(keys: list[Tensor]) -> tuple[Tensor, Tensor]:
    """The index of one row for each distinct combination of the flat ``keys``, and which of
    these combinations each row has."""
    code = torch.zeros_like(keys[0], dtype=torch.long)
    for key in keys:
        values, inverse = torch.unique(key, return_inverse=True)
        code = torch.unique(code * len(values) + inverse, return_inverse=True)[1]
    one = code.new_zeros(int(code.max()) + 1 if len(code) else 0)
    return one.scatter_(0, code, torch.arange(len(code), device=code.device)), code


@torch.no_grad()
def _search(
    d: Distribution,
    q: Tensor,
    cdf: Callable[..., Tensor],
    upper: Tensor | None = None,
) -> Tensor:
    """Where ``cdf``, an increasing function of the values of ``d``, reaches ``q``, down to its
    rounding. For a discrete ``d`` the smallest value where it does. Where ``cdf`` jumps past
    ``q``, the value is just before the jump if ``upper`` is false, and at or just after it
    otherwise, so that an interval holds the point masses at its ends. A single value with a
    probability is exact: that whose step ``[cdf(x, True), cdf(x)]`` holds ``q``.

    The bracket of :func:`_bracket` shrinks by the method of Chandrupatla (1997,
    https://doi.org/10.1016/S0965-9978(96)00051-8): to the root of the inverse quadratic through
    three points where they are fit for one, else to the middle. ``vmap`` and ``torch.compile``
    cannot stop on a value, and always take the middle.
    """
    a, b, fa, fb = _bracket(d, cdf, q, q)
    unknown = fa.isnan() | fb.isnan()  # a parameter is NaN: no value, not the end of the search
    eps, fixed = torch.finfo(q.dtype).eps, traced()
    # Where 1 - F has too few digits for the level, its last step stands for it.
    q = torch.where(fb < q, fb - 4.0 * eps * fb.abs(), q)
    fa, fb = fa - q, fb - q
    low, close = _bounds(_constraint(d))[0], None
    if low is not None and not is_discrete(d):
        # Where the density is infinite at the bound, a quantile may be many decades closer to it
        # than the spread: those rows look for the logarithm of the distance.
        low = as_like(low, q)
        point = low + 2.0**-7 * (b - low)
        f = cdf(point) - q
        close = f > 0
        a = torch.where(close, math.log(torch.finfo(q.dtype).tiny), a)
        b = torch.where(close, (point - low).log(), b)
        fa, fb = torch.where(close, -math.inf, fa), torch.where(close, f, fb)

    def value(t: Tensor) -> Tensor:
        return t if close is None else torch.where(close, low + t.exp(), t)

    n_steps = 80 if q.dtype == torch.float64 else 48
    least = (b - a) * 2.0**-n_steps  # as narrow as that many halvings make it
    enough = eps * q.abs()
    whole, single = is_discrete(d), atoms(d) < 2 and jumps(d)
    if whole:  # from here on a and b are whole numbers, and the CDF reaches q at b, not at a
        a, b = torch.where(fa < 0, a.floor(), a.ceil() - 1.0), b.floor()
        fa = torch.where(fa < 0, fa, -math.inf)
        least, enough = torch.full_like(least, 1.5), torch.full_like(enough, -1.0)

    def on_mass(x: Tensor) -> tuple[Tensor, Tensor]:
        mass, slack = nearest(d, x, masses=2), 4.0 * enough
        return mass, (cdf(mass, True) <= q + slack) & (q - slack <= cdf(mass))

    t, left = torch.full_like(least, 0.5), torch.ones_like(q, dtype=torch.bool)
    for step in range(n_steps if fixed else 4 * n_steps):
        x = a + t * (b - a)  # a is the newest point from here on, and b the other end
        x = x.round() if whole else x
        f = cdf(value(x)) - q
        same = (f < 0) == left
        c, fc = torch.where(same, a, b), torch.where(same, fa, fb)
        b, fb = torch.where(same, b, a), torch.where(same, fb, fa)
        a, fa, left = x, f, f < 0
        if fixed:
            continue
        if single and close is None and step % 8 == 7:
            mass, found = on_mass(x)
            a, b = torch.where(found, mass, a), torch.where(found, mass, b)
        nearer = torch.where(fa.abs() < fb.abs(), a, b)
        tight = (2.0 * eps * nearer.abs() + least) / (b - a).abs()
        done = ~(tight <= 1.0) | (torch.minimum(fa.abs(), fb.abs()) <= enough)
        if bool(done.all()):
            break
        xi, phi = (a - b) / (c - b), (fa - fb) / (fc - fb)
        fit = (phi.square() < xi) & ((1.0 - phi).square() < 1.0 - xi)
        root = fa / (fb - fa) * fc / (fb - fc)
        root = root + (c - a) / (b - a) * fa / (fc - fa) * fb / (fc - fb)
        t = torch.where(fit, root, 0.5).clamp(0.5 * tight, 1.0 - 0.5 * tight)
        t = torch.where(done, 0.0, t)
    if whole:
        return torch.where(left, b, a).masked_fill(unknown, math.nan)
    a, b = value(a), value(b)
    x = torch.where(fa.abs() < fb.abs(), a, b)
    after = left if upper is None else left == upper  # whether b is on the side to take
    jump = torch.minimum(fa.abs(), fb.abs()) > enough
    x = torch.where(jump, torch.where(after, b, a), x)
    if single:
        mass, found = on_mass(x)
        x = torch.where(found, mass, x)
    return x.masked_fill(unknown, math.nan)


@torch.no_grad()
def landmarks(d: Any, like: Tensor) -> Tensor:
    """A few values ``[L, *d.batch_shape]`` that enclose all but 1e-6 of the mass on either side
    and lie where most of it is: quantiles where they are cheap, those of the components for a
    mixture, else the ends of :func:`_bracket`, values up to three standard deviations from the
    mean and those of its base."""
    if hasattr(d, "_landmarks"):
        return d._landmarks(like)
    if is_a(d, MixtureSameFamily):
        parts = landmarks(d.component_distribution, like)  # [L, *batch, K]
        return some_of(parts.movedim(-1, 1).flatten(0, 1))
    image = _is_transformed(d)
    if image and has_quantiles(d, parts=True):
        return _push(d, landmarks(d.base_dist, like))
    scores = image or has_quantiles(d)
    z = [1.3, 2.3, 3.7, 6.5] if scores else [0.5, 1.5, 3.0]
    z = [-v for v in z] + [0.0] * scores + z
    at = as_like(z, like).reshape((-1,) + (1,) * len(d.batch_shape))
    if scores:
        return _from_normal_scores(d, at.expand((-1,) + d.batch_shape))
    level = like.new_full(d.batch_shape, 1e-6)
    a, b, _, _ = _bracket(d, lambda x: _cdf(d, x), level, 1.0 - level)
    mean, std = _centre_and_spread(d, like)
    middle = (mean + at * std).expand((-1,) + d.batch_shape)
    out = torch.cat([a.unsqueeze(0), middle, b.unsqueeze(0)])
    if hasattr(d, "base"):  # truncated, or a sum
        out = some_of(torch.cat([out, landmarks(d.base, like)]))
    out = torch.minimum(torch.maximum(out, a), b)
    return out.round() if is_discrete(d) else out


def has_quantiles(d: Any, parts: bool = False) -> bool:
    """Whether the quantiles of ``d``, or with ``parts`` those of all components of a mixture, come
    from a formula and take no search."""
    if _is_transformed(d):
        return has_quantiles(d.base_dist, parts)
    if parts and is_a(d, MixtureSameFamily):
        return has_quantiles(d.component_distribution, parts)
    if parts and hasattr(d, "components"):
        return all(has_quantiles(c, parts) for c in d.components)
    return type(d) in _elementary.FAMILIES or hasattr(d, "_from_normal")


def some_of(values: Tensor) -> Tensor:
    """At most 18 of ``values [L, *shape]``, sorted: both ends, and evenly spread ranks."""
    most = min(len(values), 18)
    ranks = torch.linspace(0, len(values) - 1, most, dtype=torch.float32, device=values.device)
    return values.sort(dim=0).values[ranks.round().long()]


@torch.no_grad()
def _solve_mixture(d: Distribution, q: Tensor, upper: Tensor | None) -> Tensor | None:
    """Quantiles of a Student-t, or of a mixture of Normals or Student-t's, else ``None``.

    Also ``None`` under ``vmap`` and ``torch.compile``, which cannot stop the solver on a value.
    """
    mixed = is_a(d, MixtureSameFamily)
    part: Any = d.component_distribution if mixed else d
    if type(part) not in ((Normal, StudentT) if mixed else (StudentT,)):
        return None
    if traced():
        return None
    if mixed:
        log_w = torch.log_softmax(cast(Tensor, d.mixture_distribution.logits), dim=-1)
    else:
        log_w = torch.zeros_like(part.loc).unsqueeze(-1)
    df = part.df if type(part) is StudentT else torch.full_like(part.loc, math.inf)
    params = [p if mixed else p.unsqueeze(-1) for p in (part.loc, part.scale, df)]
    shape = torch.broadcast_shapes(q.shape, d.batch_shape)
    k = log_w.shape[-1]
    rows = shape[len(shape) - len(d.batch_shape) :]
    work = work_dtype(q.device)
    flat = [p.expand(rows + (k,)).reshape(-1, k).to(work) for p in (log_w, *params)]
    if upper is None:
        upper = q > 0.5
        q = torch.where(upper, 1.0 - q, q)
    tail = q.to(work).expand(shape).reshape(-1)
    side = upper.expand(shape).reshape(-1)
    out = []
    # Sample axes lead and batch axes trail, so point e belongs to row e modulo their number.
    for b in row_blocks(tail.numel(), 4 * k):  # the solver holds several numbers per component
        row = torch.arange(b.start, b.stop, device=q.device) % max(1, flat[0].shape[0])
        at = [p[row] for p in flat]
        out.append(_mixture_tail_quantile(tail[b], side[b], *at, tol=1e-12, max_iter=100))
    return torch.cat(out).reshape(shape).to(part.loc.dtype)


def _ndtri_exp(log_p: Tensor) -> Tensor:
    r""":math:`\Phi^{-1}(e^{\ell})` for :math:`\ell \le \log \tfrac12`, also where
    :math:`e^{\ell}` underflows: there by Newton steps on :math:`\log \Phi`."""
    info = torch.finfo(log_p.dtype)
    none = log_p < -info.max / 32  # -inf, or so far that the square of the score overflows
    log_p = torch.where(none, -1.0, log_p)
    floor = math.log(2.0 * info.tiny)  # whose exponential is not rounded to 0 anywhere
    near = normal_icdf(log_p.clamp_min(floor).exp())
    if not traced() and not bool((none | (log_p < floor)).any()):
        return near  # no tail to solve
    fixed = log_p.detach()
    t = (-2.0 * fixed).clamp_min(-floor)
    z = -(t - (2.0 * math.pi * t).log()).sqrt()  # from the tail expansion of Phi
    for _ in range(3):
        z = z - (normal_log_cdf(z) - fixed) * mills_ratio(z)
    # The slope is the ratio Phi / phi, and that of the ratio is 1 + z times it.
    slope, step = mills_ratio(z), log_p - fixed
    z = z + slope * step * (1.0 + 0.5 * step * (1.0 + z * slope))
    return torch.where(none, -math.inf, torch.where(log_p < floor, z, near))


def _quantile_exp(d: Any, log_q: Tensor, upper: Tensor) -> Tensor:
    """:func:`_quantile` at the level ``exp(log_q)``, which may underflow for a Normal and for
    transforms of one."""
    if _is_transformed(d):
        return _push(d, _quantile_exp(d.base_dist, log_q, upper ^ (_sign(d, log_q) < 0)))
    if type(d) is not Normal and not hasattr(d, "_from_normal"):
        return _quantile(d, _level(log_q), upper, _level(log_q.to(work_dtype(log_q.device))))
    z = _ndtri_exp(log_q)
    z = torch.where(upper, -z, z)
    return d.loc + d.scale * z if type(d) is Normal else d._from_normal(z)


def _level(log_q: Tensor) -> Tensor:
    return log_q.exp().clamp_min(torch.finfo(log_q.dtype).tiny)


def _nearer_tail(below: Tensor, above: Tensor) -> Tensor:
    """The normal score with the log probabilities ``below`` and ``above`` it."""
    upper = above < below  # not torch.minimum: at the median its slope is the mean of the two, 0
    z = _ndtri_exp(torch.where(upper, above, below))
    return torch.where(upper, -z, z)


def _score(d: Any, y: Tensor, before: bool = False) -> Tensor:
    r""":math:`\Phi^{-1}(P(Y \le y))`, or :math:`\Phi^{-1}(P(Y < y))` if ``before``."""
    return _nearer_tail(*(_log_tail(d, y, upper, before) for upper in (False, True)))


def _normal_scores(d: Any, y: Tensor, eps: float = 0.0) -> Tensor:
    r""":math:`\Phi^{-1}(F(y))`, with ``F(y)`` kept in ``[eps, 1 - eps]``; affine for a Normal,
    where nothing is clipped. At a value that several quantiles share it is the score of the
    middle of the step, as one number for all of it."""
    if type(d) is Normal:
        return (y - d.loc) / d.scale
    if _is_transformed(d) and not atoms(d):
        x, sign, side = _pull(d, y)
        z = sign * _normal_scores(d.base_dist, x)
        z = z if side is None else torch.where(side == 0, z, side * math.inf)
    elif jumps(d) and not atoms(d):
        tails = ([_log_tail(d, y, up, before) for before in (True, False)] for up in (False, True))
        z = _nearer_tail(*(torch.logaddexp(*ends) - math.log(2.0) for ends in tails))
    else:
        z = d._to_normal(y) if hasattr(d, "_to_normal") else _score(d, y)
    return _clip(z, eps)


def _score_ends(d: Distribution, y: Tensor, wide: bool = False) -> tuple[Tensor, Tensor]:
    """The normal scores of the two of :func:`_cdf_ends`: one tensor for a ``d`` whose CDF does not
    jump."""
    if not jumps(d):
        score = _normal_scores(d, y)
        return score, score
    if atoms(d):
        return _score(d, y, before=True), _normal_scores(d, y)
    ends, upto = _cdf_ends(d, y, wide), _score(d, y)
    jump = ends[0] < ends[1]

    def score(p: Tensor) -> Tensor:  # infinite at the levels 0 and 1, without a slope
        inner = jump & (p > 0.0) & (p < 1.0)
        z = normal_icdf(torch.where(inner, p, 0.5))
        return torch.where(inner, z, torch.where(jump, (p.detach() - 0.5) * math.inf, upto))

    return score(ends[0]), score(ends[1])


def _from_normal_scores(d: Any, z: Tensor, eps: float = 0.0) -> Tensor:
    r"""Inverse of :func:`_normal_scores`: :math:`F^{-1}(\Phi(z))`, in blocks of draws or of
    levels ``z [S, *batch]``."""
    if type(d) is Normal:
        return d.loc + d.scale * z
    if z.dim() > len(d.batch_shape):
        blocks = row_blocks(len(z), 16 * z[:1].numel())
        if len(blocks) > 1:
            return torch.cat([_from_normal_scores(d, z[b], eps) for b in blocks])
    z = _clip(z, eps)
    if hasattr(d, "_from_normal"):
        return d._from_normal(z)
    if _is_transformed(d):
        return _push(d, _from_normal_scores(d.base_dist, _sign(d, z) * z))
    return _quantile_exp(d, normal_log_cdf(-z.abs()), upper=z > 0)


def _clip(z: Tensor, eps: float) -> Tensor:
    return z.clamp(NormalDist().inv_cdf(eps), NormalDist().inv_cdf(1.0 - eps)) if eps else z
