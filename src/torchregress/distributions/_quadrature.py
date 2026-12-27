r"""The CRPS and the moments of a univariate distribution, from its CDF, and the distribution of
one target of a joint density once the others are known (private).

The CRPS and the moments are integrals of the probability beyond a value, or of its square, over the
values. As a CDF never decreases, a panel between two values bounds its own error, so the panels can
be halved where that matters: in the gaps of a mixture, or in a heavy tail.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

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
    nearest,
    origin,
)
from ._univariate import _cdf, _cdf_ends, _from_normal_scores, _quantile, landmarks
from .empirical import Histogram
from .pytree import _draw, _map_params, _reference_tensor

#: The inner nodes of the Lobatto rule of four nodes, from either end of a panel.
_NODE = 0.5 - 0.5 / math.sqrt(5.0)

#: Normal scores of the first nodes for moments, which leave out 1e-15 of the probability.
_SCORES = (-8.0, -5.5, -3.7, -2.3, -1.3, 0.0, 1.3, 2.3, 3.7, 5.5, 8.0)


def crps_by_quadrature(dist: Any, y: Tensor) -> Tensor:
    r"""The integral of :math:`F^2` below ``y`` and of :math:`(1 - F)^2` above, for a ``dist`` with
    a CDF ``F``."""
    y = y.expand(torch.broadcast_shapes(dist.batch_shape, y.shape))
    at, x, weight, tail, _ = _rule(dist, y)
    out = (weight * tail.square()).sum((0, 1))
    if atoms(dist) == 1 and torch.is_grad_enabled():  # limits may have a gradient, nodes have not
        mass = nearest(dist, x[:2].detach(), masses=1)
        moves = torch.where((mass == x[:2]) & (x[0] < x[1]), mass - mass.detach(), 0.0)
        start, end = (moves * tail[:2].square()).sum(1)
        out = out + end - start
    if at is y:
        return out
    return out + (y - at) * (2.0 * _cdf_ends(dist, y)[0] - 1.0)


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
    :math:`E[h(Y)] = h(m) + \int_m^\infty h' (1 - F) - \int_{-\infty}^m h' F` with its median."""
    if _limited(dist):
        raise NotImplementedError(UNKNOWN_BEYOND)
    ref = _reference_tensor(dist)
    double = work_dtype(ref.device)
    dist = _map_params(
        lambda t: t.to(double) if isinstance(t, Tensor) and t.is_floating_point() else t, dist
    )
    at, x, weight, tail, above = _rule(dist)
    area = torch.where(above, weight, -weight) * tail
    index, area_beyond, x_beyond = _ends(dist, at)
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
    x = _from_normal_scores(dist, z.expand(4, *at.shape)).detach() - at
    (far, near), log_p = x.unflatten(0, (2, 2)), normal_log_cdf(-z.abs()).unflatten(0, (2, 2))
    index = (log_p[1] - log_p[0]) / (far / near).log() - 1e-6
    index = torch.where((far == near) | (near == 0.0), math.inf, index).masked_fill(
        far.isinf(), 0.0
    )
    area = torch.where(far == 0.0, 0.0, log_p[0].exp() * far / (index - 1.0))
    beyond = torch.where(index == math.inf, 1.0, (index - 1.0) / (index - 2.0))
    return index, area, at + far * beyond


def _rule(dist: Any, y: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    r"""``y`` (or the median) and, for the integral of the squared (or the plain) probability beyond
    a value over the values of ``dist``: nodes ``[4, P, *shape]``, weights, the probabilities, which
    are ``F`` below ``y`` and ``1 - F`` above it, and which panels are above.

    The panels end at ``y`` and at a few :func:`landmarks`. As ``F`` never decreases, the error of a
    panel is at most its length times the change of the integrand; for moments the length is that of
    the squared distance from the median. Rounds of splitting the eight with the largest such bounds
    go on until none is above 1% of the integral, or 0.1% for a long panel of a steep tail or one
    where ``F`` jumps inside. Then comes a Lobatto rule with four nodes in every panel, and the
    limits of ``F`` from inside at its ends: a jump between two panels costs nothing, and panels are
    split at one if they can. For counts, also on another scale or with limits, a panel is a sum
    over whole numbers, exact for up to four of them. Panels of any other distribution of single
    values are split at the value that halves their probability.
    """
    image = _is_transformed(dist) and counts(dist.base_dist)
    d = dist.base_dist if image else dist
    whole, steps, power = counts(d), atoms(d) == 2, 1 if y is None else 2
    some = jumps(d) and not (whole or steps)

    def place(t: Tensor) -> Tensor:  # a whole number, or the limit that it is beyond
        return nearest(d, t) if whole and not is_discrete(d) else t

    def value(t: Tensor) -> Tensor:  # of the target
        return _push(dist, place(t)) if image else place(t)

    def ends(t: Tensor) -> Tensor:  # P(Y < t) and P(Y <= t)
        return torch.stack(_cdf_ends(d, place(t)))

    def lengths(t: Tensor) -> Tensor:  # of the panels
        v = value(t)
        v = v if power == 2 else (v - centre) * (v - centre).abs()
        return v.diff(dim=0).abs()

    if y is None:
        z = _reference_tensor(d).new_tensor(_SCORES).reshape((-1,) + (1,) * len(d.batch_shape))
        t = _from_normal_scores(d, z.expand((-1,) + d.batch_shape)).detach()
        at = centre = t[len(t) // 2]
    else:
        at = centre = y
        with torch.no_grad():
            t = landmarks(d, y)
    if whole:
        t = torch.cat([t.floor(), t[-1:].floor() + 1.0]).clamp_min(0.0)
        at = (origin(dist, y) if image and y is not None else at).floor()
        at = torch.where(at == math.inf, t[-1], at).clamp_min(0.0)
    elif steps:
        t = nearest(d, t)
    centre = value(at)

    def in_blocks(fn: Callable[[Tensor], Tensor], t: Tensor, dim: int) -> Tensor:
        """``fn`` of panels ``t [P, *shape]``; a CDF may hold dozens of numbers for each value."""
        if torch.compiler.is_compiling():
            return fn(t)
        return torch.cat([fn(t[b]) for b in row_blocks(len(t), 32 * at.numel())], dim)

    t = torch.stack([v.expand(at.shape) for v in (*t, at)]).sort(dim=0).values
    f, fixed = in_blocks(ends, t, 1), traced()
    enough = 1e-3 if steps else 1e-2 if power == 2 else 3e-3
    for _ in range(6 if fixed else 40):
        with torch.no_grad():  # which panels to split, and where
            width, first, last, above = lengths(t), f[1, :-1], f[0, 1:], t[:-1] >= at
            size = torch.where(above, 1.0 - 0.5 * (first + last), 0.5 * (first + last))
            least = 4.0 if whole else 4.0 * torch.finfo(t.dtype).eps * t[1:].abs()
            split = t.diff(dim=0) > least  # else exact, or as short as the numbers allow
            change = power * (last - first) * size ** (power - 1)
            middle, low, high = 0.5 * (t[:-1] + t[1:]), t[:-1] - at, t[1:] - at
            if not whole:  # in a tail, at the mean of the logarithms of the distances
                near, far = low.abs().minimum(high.abs()), low.abs().maximum(high.abs())
                wide = (low * high.sign() > 0.0) & (1e-6 * far < near) & (near < 0.25 * far)
                middle = torch.where(wide, at + low.sign() * near.sqrt() * far.sqrt(), middle)
                # Four nodes miss more of an integrand that falls faster than 1 / distance, but not
                # over the outer half of a panel from the centre: near = far / 2 is not long.
                p_near = torch.where(above, 1.0 - first, last)
                p_far = torch.where(above, 1.0 - last, first)
                steep = (near < 0.49 * far) & (p_near**power * near > p_far**power * far)
                change = torch.where(steep, 10.0 * change, change)
            if some:  # a panel with a jump inside has the error that its bound says
                jump = nearest(d, middle, masses=2)
                inside = (t[:-1] < jump) & (jump < t[1:])
                middle = torch.where(inside, jump, middle)
                change = torch.where(inside, 10.0 * change, change)
            bound = torch.where(split, width * change, 0.0).topk(min(8, len(width)), dim=0)
            total = (width * size**power).sum(0)
            if not fixed and not bool((bound.values[0] > enough * total).any()):
                break
            if steps:
                middle = nearest(d, _quantile(d, 0.5 * (first + last).gather(0, bound.indices)))
            else:
                middle = middle.gather(0, bound.indices)
                middle = middle.floor() if whole else middle
        t, order = torch.cat([t, middle]).sort(dim=0)
        f = torch.cat([f, in_blocks(ends, middle, 1)], 1).gather(1, order.expand(2, *order.shape))

    width, above = t.diff(dim=0), t[:-1] >= at
    if whole:  # `width` whole numbers from the start of the panel; exact for cubics
        most = (width - 1.0).clamp_min(0.0)
        gap = (_NODE * most).round()
        inner = width * most * (width - 2.0) / (gap * (most - gap)).clamp_min(1.0) / 12.0
        nodes = torch.stack([t[:-1], t[:-1] + most, t[:-1] + gap, t[:-1] + most - gap])
    else:
        inner, step = width * 5.0 / 12.0, _NODE * width
        nodes = torch.stack([t[:-1], t[1:], t[:-1] + step, t[1:] - step])
    middle = in_blocks(lambda t: _cdf(d, place(t)), nodes[2:].flatten(0, 1), 0)
    tail = torch.stack([f[1, :-1], f[0, 1:], *middle.reshape(2, *width.shape)])
    tail = torch.where(above, 1.0 - tail, tail)
    weight = torch.stack([0.5 * width - inner, inner]).repeat_interleave(2, 0)
    if not whole:
        return at, nodes, weight, tail, above
    # The weight of a whole number is the step after it, and those of a panel sum to its length.
    x, after = value(nodes), value(nodes + 1.0)
    weight = weight * (after - x).abs()
    total = weight.sum(0)
    weight = weight * (value(t).diff(dim=0).abs() / torch.where(total > 0, total, 1.0))
    x = 0.5 * (x + after)
    return centre, x, weight, tail, x > centre  # not `above` where a map decreases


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

    with nullcontext() if traced() else seeded(0):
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
