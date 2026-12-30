r"""The CRPS and the moments of a univariate distribution, from its CDF, and the distribution of
one target of a joint density once the others are known (private).

The CRPS and the moments are integrals of the probability beyond a value, or of its square, over the
values. As a CDF never decreases, a panel between two values bounds its own error, so the panels can
be halved where that matters: in the gaps of a mixture, or in a heavy tail.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from typing import Any, NamedTuple

import torch
from torch import Tensor

from ..utils.numerics import normal_log_cdf, row_blocks, seeded, traced, work_dtype
from ._support import (
    _is_transformed,
    _push,
    atoms,
    counts,
    is_discrete,
    jumps,
    log_density,
    massive,
    nearest,
    origin,
)
from ._univariate import (
    _cdf,
    _cdf_ends,
    _from_normal_scores,
    _quantile,
    density_of_parts,
    landmarks,
)
from .empirical import Histogram, half_apart, together, weighted_draws
from .pytree import _draw, _map_params, _reference_tensor

#: The Gauss-Legendre rule of three nodes between 0 and 1: the nodes and their weights.
_NODES, _WEIGHTS = (0.5 - math.sqrt(0.15), 0.5, 0.5 + math.sqrt(0.15)), (5 / 18, 8 / 18, 5 / 18)

#: The inner nodes of the Lobatto rule of four nodes, for whole numbers, from either end of a panel.
_NODE = 0.5 - 0.5 / math.sqrt(5.0)

#: Normal scores of the first nodes for moments, which leave out 1e-15 of the probability.
_SCORES = (-8.0, -5.5, -3.7, -2.3, -1.3, 0.0, 1.3, 2.3, 3.7, 5.5, 8.0)


def crps_by_quadrature(dist: Any, y: Tensor) -> Tensor:
    r"""The integral of :math:`F^2` below ``y`` and of :math:`(1 - F)^2` above, for a ``dist`` with
    a CDF ``F``."""
    y = y.expand(torch.broadcast_shapes(dist.batch_shape, y.shape))
    at, _, weight, tail, _ = _rule(dist, y)
    rest = torch.where((y == at) & y.isinf(), 0.0, y - at)  # 0 but between single values
    moves = rest - rest.detach()  # 0, with the slope by y: 2 F(y) - 1, whose own slope is 2 F'(y)
    below, upto = _cdf_ends(dist, y - 0.5 * moves)
    # At a point mass, the slope is the mean of those on its two sides.
    out = (weight * tail.square()).sum((0, 1))
    return out + rest * (2.0 * below - 1.0) + moves * (upto - below)


UNKNOWN_BEYOND = (
    "values beyond a limit are not known, nor is their mean; quantile(dist, 0.5) is the median"
)


def _limited(d: Any) -> bool:
    """Whether some values of ``d`` are censored."""
    parts = [getattr(d, name, None) for name in ("base", "base_dist", "component_distribution")]
    parts += getattr(d, "components", [])
    return hasattr(d, "_beyond") or any(_limited(p) for p in parts if p is not None)


def moments(dist: Any) -> tuple[Tensor, Tensor]:
    r"""The mean and the variance of a ``dist`` of one target, computed in double precision from
    :math:`E[h(Y)] = h(m) + \int_m^\infty h' (1 - F) - \int_{-\infty}^m h' F` with its median. For
    draws with weights they are sums, the variance without a bias."""
    if _limited(dist):
        raise NotImplementedError(UNKNOWN_BEYOND)
    if (found := weighted_draws(dist)) is not None:
        x, p = together(found)
        return (p * x).sum(0), half_apart(found, squares=True)[0]
    ref = _reference_tensor(dist)
    double = work_dtype(ref.device)
    dist = _map_params(
        lambda t: t.to(double) if isinstance(t, Tensor) and t.is_floating_point() else t, dist
    )
    at, x, weight, tail, above = _rule(dist)
    area = torch.where(above, weight, -weight) * tail
    index, area_beyond, x_beyond = _ends(dist, at.detach())
    area, x = torch.cat([area.flatten(0, 1), area_beyond]), torch.cat([x.flatten(0, 1), x_beyond])
    mean = at + area.sum(0)
    variance = (at - mean).square() + 2.0 * (area * (x - mean)).sum(0)
    low, high = index <= 1.0
    mean = torch.where(high, math.inf, torch.where(low, -math.inf, mean))
    mean = mean.masked_fill(low & high, math.nan)
    return mean.to(ref.dtype), variance.masked_fill((index <= 2.0).any(0), math.inf).to(ref.dtype)


def _ends(dist: Any, at: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    r"""What :func:`moments` has beyond its last nodes, below and above ``[2, *shape]``: the index
    :math:`a` of the power law :math:`p \propto |x - m|^{-a}` that the tail follows there, from its
    last two scores; the integral of the probability; and the place that gives the second moment
    with it. For light tails :math:`a` is large and nothing is left; the mean is infinite for
    :math:`a \le 1` and the variance for :math:`a \le 2`."""
    z = at.new_tensor([[-8.0, 8.0], [-7.0, 7.0]]).reshape((4,) + (1,) * at.dim())
    far, near = (_from_normal_scores(dist, z.expand(4, *at.shape)) - at).unflatten(0, (2, 2))
    log_p = normal_log_cdf(-z.abs()).unflatten(0, (2, 2))
    endless = far.isinf()
    ends = ~endless & ((far == near) | (near == 0.0))
    far, near = (torch.where(ends | endless, v, x) for v, x in ((2.0, far), (1.0, near)))
    index = (log_p[1] - log_p[0]) / (far / near).log() - 1e-6
    place = far.detach()  # which stays as the law moves, like the nodes
    area = (log_p[0] + index * (far / place).log()).exp() * place / (index - 1.0)
    beyond = at + place * (index - 1.0) / (index - 2.0)
    area, beyond = (torch.where(ends, v, x) for v, x in ((0.0, area), (at, beyond)))
    index = torch.where(ends, math.inf, torch.where(endless, 0.0, index))
    return index, area, beyond


class _Panels(NamedTuple):
    """Panels ``[P, *shape]``, in any order, with ``P(Y <= start)`` and ``P(Y < end)``."""

    start: Tensor
    end: Tensor
    first: Tensor
    last: Tensor

    def split(self, j: Tensor, at: Tensor, f: Tensor) -> _Panels:
        """With the panels ``j [J, *shape]`` cut at ``at``, where ``f`` is ``P(Y < at)`` and
        ``P(Y <= at)``."""
        return _Panels(
            torch.cat([self.start, at]),
            torch.cat([self.end.scatter(0, j, at), self.end.gather(0, j)]),
            torch.cat([self.first, f[1]]),
            torch.cat([self.last.scatter(0, j, f[0]), self.last.gather(0, j)]),
        )


def _rule(dist: Any, y: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""``y`` (or the median) and, for the integral of the squared (or the plain) probability beyond
    a value over the values of ``dist``: nodes ``[n, P, *shape]``, weights, the probabilities, which
    are ``F`` below ``y`` and ``1 - F`` above it, and which panels are above.

    The panels end at ``y`` and at a few :func:`landmarks`. As ``F`` never decreases, the error of a
    panel is at most its length times the change of the integrand; for moments the length is that of
    the squared distance from the median. Rounds of splitting the eight with the largest such bounds
    go on until none is above 1% of the integral, or 0.1% for a long panel of a steep tail or one
    where ``F`` jumps inside. Then come three Gauss-Legendre nodes in every panel. None lies on an
    end, so a jump of ``F`` between two panels costs nothing, nor does one of the density, and
    panels are split at a jump if they can. For counts, also on another scale or with limits, a
    panel is a sum over whole numbers, exact for up to four of them. Panels of any other
    distribution of single values are split at one of these. For a gradient the panels must also be
    :func:`_resolved`.
    """
    image = _is_transformed(dist) and counts(dist.base_dist)
    d = dist.base_dist if image else dist
    whole, steps, power = counts(d), atoms(d) == 2, 1 if y is None else 2
    some = jumps(d) and not (whole or steps)

    def place(t: Tensor) -> Tensor:  # a whole number, or the limit that it is beyond
        return nearest(d, t) if whole and not is_discrete(d) else t

    def value(t: Tensor) -> Tensor:  # of the target
        return _push(dist, place(t)) if image else place(t)

    def ends(t: Tensor) -> Tensor:  # P(Y < t) and P(Y <= t), with slopes where they are nodes
        with contextlib.nullcontext() if whole else torch.no_grad():
            return torch.stack(_cdf_ends(d, place(t)))

    def from_centre(t: Tensor) -> Tensor:
        v = value(t)
        return v if power == 2 else (v - centre) * (v - centre).abs()

    if y is None:
        z = _reference_tensor(d).new_tensor(_SCORES).reshape((-1,) + (1,) * len(d.batch_shape))
        t = _from_normal_scores(d, z.expand((-1,) + d.batch_shape)).detach()
    else:
        with torch.no_grad():
            t = landmarks(d, y)
    if some:  # a value that is a point mass up to rounding
        t = torch.where(massive(d, t), nearest(d, t, masses=2).detach(), t)
    at = centre = t[len(t) // 2] if y is None else y.detach()
    if whole:
        t = torch.cat([t.floor(), t[-1:].floor() + 1.0]).clamp_min(0.0)
        at = (origin(dist, at) if image and y is not None else at).floor()
        at = torch.where(at == math.inf, t[-1], at).clamp_min(0.0)
    elif steps:
        t = nearest(d, t).detach()
    centre = value(at)

    def in_blocks(fn: Callable[[Tensor], Tensor], t: Tensor, dim: int = 0) -> Tensor:
        """``fn`` of panels ``t [P, *shape]``; a CDF may hold dozens of numbers for each value."""
        if torch.compiler.is_compiling():
            return fn(t)
        return torch.cat([fn(t[b]) for b in row_blocks(len(t), 32 * at.numel())], dim)

    if y is not None:
        big = torch.finfo(t.dtype).max / 8.0
        t = torch.stack([v.expand(at.shape) for v in (*t.clamp(-big, big), at)])
    t = t.sort(dim=0).values
    f, fixed, body = in_blocks(ends, t, 1), traced(), t[len(t) // 2]
    panels = _Panels(t[:-1], t[1:], f[1, :-1], f[0, 1:])
    enough = 1e-3 if steps else 1e-2 if power == 2 else 3e-3
    for _ in range(6 if fixed else 40):
        with torch.no_grad():  # which panels to split, and where
            start, end, first, last = panels
            width, above = (from_centre(end) - from_centre(start)).abs(), start >= at
            size = torch.where(above, 1.0 - 0.5 * (first + last), 0.5 * (first + last))
            split = end - start > (4.0 if whole else _shortest(end))  # else it is exact
            change = power * (last - first) * size ** (power - 1)
            middle, low, high = 0.5 * (start + end), start - body, end - body
            if not whole:  # in a tail, at the mean of the logarithms of the distances
                near, far = low.abs().minimum(high.abs()), low.abs().maximum(high.abs())
                wide = (low * high.sign() > 0.0) & (1e-6 * far < near) & (near < 0.25 * far)
                middle = torch.where(wide, body + low.sign() * near.sqrt() * far.sqrt(), middle)
                # Few nodes miss more of an integrand that falls faster than 1 / distance, but not
                # where the far end of a panel is at most twice as far out as the near one. Between
                # the body and the target the integrand is (1 - p)^2, which falls like p.
                upper = start >= body
                p_near = torch.where(upper, 1.0 - first, last)
                p_far = torch.where(upper, 1.0 - last, first)
                k = torch.where(upper == above, float(power), 1.0)
                steep = (near < 0.49 * far) & (p_near**k * near > p_far**k * far)
                change = torch.where(steep, 10.0 * change, change)
            if some:  # a panel with a jump inside has the error that its bound says
                jump, inside = _inside(d, start, end, middle)
                middle = torch.where(inside, jump, middle)
                change = torch.where(inside, 10.0 * change, change)
            bound, j = torch.where(split, width * change, 0.0).topk(min(8, len(width)), dim=0)
            total = (width * size**power).sum(0)
            if not fixed and not bool((bound[0] > enough * total).any()):
                break
            middle = middle.gather(0, j)
            if steps:  # a value inside: close to one of two middles, or the median of the panel
                low, high = start.gather(0, j), end.gather(0, j)
                middle, half = nearest(d, middle), nearest(d, 0.5 * (low + high))
                middle = torch.where((low < middle) & (middle < high), middle, half)
                out = (middle <= low) | (high <= middle)
                if fixed or bool((out & (bound > enough * total)).any()):
                    half = nearest(d, _quantile(d, 0.5 * (first + last).gather(0, j)))
                    middle = torch.where(out, half, middle)
                middle = middle.maximum(low).minimum(high)
            middle = middle.floor() if whole else middle
        panels = panels.split(j, middle, in_blocks(ends, middle, 1))

    def density(x: Tensor) -> Tensor:  # with 0 where it is infinite
        p = in_blocks(lambda t: density_of_parts(d, t), x.flatten(0, 1)).reshape(x.shape)
        return torch.where(p.isinf(), 0.0, p)

    missed = None
    if not (fixed or whole or steps) and _cdf(d, at).requires_grad:
        panels, missed = _resolved(d, panels, density, lambda t: in_blocks(ends, t, 1))
    start, end, first, last = panels
    width, above = end - start, start >= at
    tails = torch.stack([first, last])  # at both ends, from inside
    tails = torch.where(above, 1.0 - tails, tails)
    if not whole:
        nodes, weight = _gauss(start, end)
        tail = in_blocks(lambda t: _cdf(d, t), nodes.flatten(0, 1)).reshape(nodes.shape)
        tail = torch.where(above, 1.0 - tail, tail)
        if missed is not None:
            large = missed > _MISSED
            if some:  # what a panel with a jump inside misses is the jump
                large &= ~_inside(d, start, end)[1]
            if bool(large.any()):
                with torch.no_grad():
                    share = weight * density(nodes) * power * tail ** (power - 1)
                    seen, change = share.sum(0), (tails[0] ** power - tails[1] ** power).abs()
                    scale = (change / seen).clamp_max(20.0) * (share > 0.0)
                    scale = torch.where(large & (seen > 0.0), scale, 1.0)
                tail = tail.detach() + scale * (tail - tail.detach())
        if (some or steps) and torch.is_grad_enabled():
            held = torch.ones_like(start) if steps else torch.zeros_like(start)
            if missed is not None:  # the part of a panel's probability in point masses
                held = missed / (last - first).clamp_min(torch.finfo(start.dtype).tiny)
            drop = held * (tails[0] ** power - tails[1] ** power)
            at, more = _places(d, at, start, end, tails, drop)
            if more:
                rule = zip((nodes, weight, tail), more, strict=True)
                nodes, weight, tail = (torch.cat(pair) for pair in rule)
        return at, nodes, weight, tail, above
    # `width` whole numbers from the start of the panel; exact for cubics
    most = (width - 1.0).clamp_min(0.0)
    gap = (_NODE * most).round()
    inner = width * most * (width - 2.0) / (gap * (most - gap)).clamp_min(1.0) / 12.0
    nodes = torch.stack([start, start + most, start + gap, start + most - gap])
    weight = torch.stack([0.5 * width - inner, inner]).repeat_interleave(2, 0)
    middle = in_blocks(lambda t: _cdf(d, place(t)), nodes[2:].flatten(0, 1))
    middle = middle.reshape(2, *width.shape)
    tail = torch.cat([tails, torch.where(above, 1.0 - middle, middle)])
    # The weight of a whole number is the step after it, and those of a panel sum to its length.
    x, after = value(nodes), value(nodes + 1.0)
    weight = weight * (after - x).abs()
    total = weight.sum(0)
    weight = weight * ((value(end) - value(start)).abs() / torch.where(total > 0, total, 1.0))
    x = 0.5 * (x + after)
    return centre, x, weight, tail, x > centre  # not `above` where a map decreases


def _shortest(end: Tensor) -> Tensor:
    """The length of a panel that is not split, as too few numbers lie inside."""
    return 4.0 * torch.finfo(end.dtype).eps * end.abs()


def _gauss(start: Tensor, end: Tensor) -> tuple[Tensor, Tensor]:
    """The nodes ``[3, P, *shape]`` of the panels, and the weights."""
    width = end - start
    return torch.stack([start + x * width for x in _NODES]), torch.stack(
        [w * width for w in _WEIGHTS]
    )


def _inside(
    d: Any, start: Tensor, end: Tensor, middle: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """The jump of the CDF of ``d`` that is closest to the middle of each panel, and whether it lies
    inside."""
    jump = nearest(d, 0.5 * (start + end) if middle is None else middle, masses=2)
    return jump, (start < jump) & (jump < end)


def _places(
    d: Any, at: Tensor, start: Tensor, end: Tensor, tails: Tensor, drop: Tensor
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """``at``, and three more nodes for each panel, their weights, which are 0, and probabilities:
    these give the slopes by the places of the point masses of ``d``, if they move. One at an end of
    a panel moves that end. Those inside take ``drop`` from the integrand, and move like the one
    that is closest to the middle."""
    place = nearest(d, torch.stack([start, end, 0.5 * (start + end)]), masses=2)
    if not place.requires_grad:
        return at, ()
    here = nearest(d, at, masses=2)
    at = at + torch.where(here == at, here - here.detach(), 0.0)
    here = torch.stack([place[0] == start, place[1] == end, (start < place[2]) & (place[2] < end)])
    moves = torch.where(here & (start < end), place - place.detach(), 0.0)
    return at, (
        torch.stack([start, end, torch.where(here[2], place[2], start).detach()]),
        torch.stack([-moves[0], moves[1], moves[2] * drop]),
        torch.cat([tails, torch.ones_like(start)[None]]),
    )


#: The probability that the density at the nodes of a panel may miss where slopes are asked for, and
#: that of the point masses inside a panel, which move like one of them.
_MISSED, _HELD = 5e-4, 1e-2


def _resolved(
    d: Any, panels: _Panels, density: Callable[[Tensor], Tensor], ends: Callable[[Tensor], Tensor]
) -> tuple[_Panels, Tensor]:
    """The panels, split until the density at the nodes of each gives its probability to within
    :data:`_MISSED`, or :data:`_HELD` if the CDF jumps inside, and what it misses. A panel is split
    at the closest of these jumps, else in the middle.

    The integral needs no such thing: a CDF never decreases. But the slope of a CDF is its density
    times the speed of the values, and nodes that do not see a narrow peak, or an end where the
    density is infinite, do not see it move. At such an end the last panel is as short as the
    numbers allow and may still miss much; its slopes are scaled by what its nodes see.
    """

    def error(start: Tensor, end: Tensor, mass: Tensor) -> tuple[Tensor, Tensor]:
        x, weight = _gauss(start, end)
        missed = (mass - (weight * density(x)).sum(0)).abs()
        if not jumps(d):
            return missed, missed > _MISSED
        return missed, missed > torch.where(_inside(d, start, end)[1], _HELD, _MISSED)

    with torch.no_grad():
        start, end, first, last = panels
        missed, over = error(start, end, last - first)
    for _ in range(30):
        with torch.no_grad():
            start, end, first, last = panels
            over = over & (end - start > _shortest(end))
            count = int(over.sum(0).max()) if over.numel() else 0
            if not count:
                break
            j = torch.where(over, missed, -1.0).topk(min(8, count), dim=0).indices
            low, high = start.gather(0, j), end.gather(0, j)
            middle, more = 0.5 * (low + high), True
            if jumps(d):
                jump, inside = _inside(d, low, high)
                more = inside | ~massive(d, middle)  # else the same as an end, up to rounding
                middle = torch.where(more, torch.where(inside, jump, middle), high)
            f = ends(middle)
            left, over_left = error(low, middle, f[0] - first.gather(0, j))
            right, over_right = error(middle, high, last.gather(0, j) - f[1])
            missed = torch.cat([missed.scatter(0, j, left), right])
            over = torch.cat([over.scatter(0, j, more & over_left), more & over_right])
            panels = panels.split(j, middle, f)
    return panels, missed


@torch.no_grad()
def along(dist: Any, known: list[int], j: int, y: Tensor) -> Histogram:
    """The law of target ``j`` of a joint density once the others, ``known``, are ``y [*batch, k]``:
    a histogram of the density along that target, without gradients.

    Its first bins are narrow near the median of the target and wide far out. Four rounds then look
    for the peaks, and 512 more bins follow the density that they found.
    """
    order = [[*known, j].index(i) for i in range(len(known) + 1)]

    def log_p(t: Tensor) -> Tensor:
        points = torch.cat([y.expand(*t.shape, -1), t.unsqueeze(-1)], dim=-1)[..., order]
        blocks = row_blocks(len(t), 64 * t[0].numel())
        return torch.cat([log_density(dist, points[b]) for b in blocks])

    with contextlib.nullcontext() if traced() else seeded(0):
        low, mid, high = _draw(dist, 64)[..., j].sort(dim=0)[0][[10, 32, 53]].to(y)
    info, axes = torch.finfo(y.dtype), (...,) + (None,) * mid.dim()
    spread = torch.maximum(0.5 * (high - low), info.eps * mid.abs()).clamp_min(info.tiny)
    grid = torch.linspace(-9.0, 9.0, 128, dtype=y.dtype, device=y.device).sinh()
    first = t = mid + spread * grid[axes]
    p = log_p(t)
    for _ in range(4):
        new = _follow(t, p, 96, deep=500.0)
        t, places = torch.cat([t, new]).sort(dim=0)
        p = torch.cat([p, log_p(new)]).gather(0, places)
    t = torch.cat([first, _follow(t, p, 512, deep=25.0)]).sort(dim=0)[0]
    return Histogram(t.movedim(0, -1), _between(t, log_p(t)).movedim(0, -1), validate_args=False)


def _follow(t: Tensor, p: Tensor, n: int, deep: float) -> Tensor:
    """``n`` values for a density with logarithm ``p`` at the sorted nodes ``t``: half of them where
    it has its mass, half where its logarithm changes, down to ``deep`` below the peak."""
    rise = (p - p.amax(0)).clamp_min(-deep).diff(dim=0).abs()
    beside = torch.cat([rise[:1], rise, rise[-1:]])  # a peak may hide between two slopes
    rise = torch.stack([beside[:-2], rise, beside[2:]]).amax(0)
    mass = _between(t, p)
    share = mass / mass.sum(0) + rise / rise.sum(0).clamp_min(torch.finfo(p.dtype).tiny)
    bins = Histogram(t.movedim(0, -1), share.movedim(0, -1), validate_args=False)
    level = (torch.arange(n, dtype=t.dtype, device=t.device) + 0.5) / n
    return bins.icdf(level[(...,) + (None,) * (t.dim() - 1)].expand(-1, *t.shape[1:]))


def _between(t: Tensor, p: Tensor) -> Tensor:
    """The mass between neighbouring nodes ``t`` of a density whose logarithm ``p`` is linear
    between them, up to one factor for each row."""
    p = (p - p.amax(0)).clamp_min(-1e6)  # -inf outside the support has no differences
    step = p.diff(dim=0).abs()
    large = step > 1e-3
    safe = torch.where(large, step, 1.0)
    mean = torch.where(large, -torch.expm1(-safe) / safe, 1.0 - 0.5 * step)
    return t.diff(dim=0) * torch.maximum(p[1:], p[:-1]).exp() * mean
