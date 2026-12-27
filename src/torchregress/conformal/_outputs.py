r"""What the conformal predictors return when called (private).

An interval predictor returns a distribution whose central :math:`1 - \alpha` interval is the
conformal set, row by row (per target for vector targets): the input distribution mapped by
the increasing affine map that sends its own central interval onto the conformal one.
Location-scale families stay in their family. A tensor of point predictions stands for the
point plus the law of the calibration residuals, symmetrised (the conformal predictive
distribution of the absolute residual, Vovk et al. 2019), so a point model gets a distribution
as well.

A level-set predictor returns the input distribution unchanged (a shallow copy) carrying
its calibrated set: an object with ``alphas``, ``contains(y, alpha)`` and
``interval(alpha)``, which :func:`~torchregress.distributions.contains` and
:func:`~torchregress.distributions.interval` use.

A set can be unbounded on some rows (a test weight too large, too little weight near a row):
those rows get an infinite interval and a warning, and the rest of the batch is calibrated as
usual. An interval predictor then leaves their distributions as given and carries the exact
bounds (:class:`BoundsSet`). It does so for counts and censored predictions too, whose values
with a probability a map would move. Where the interval of the input is a point (trees that all
predict no claim), it carries the exact bounds, and the distribution moves to their middle.
"""

from __future__ import annotations

import copy
import math
import os
import warnings
from collections.abc import Callable
from functools import cached_property
from typing import Any

import torch
from torch import Tensor
from torch.distributions import Distribution, Normal

from .._predictions import scalar_base
from ..distributions._affine import onto
from ..distributions._draws import kept_draws
from ..distributions._recalibrated import Recalibrated, _Spline, score_map
from ..distributions._support import atoms, jumps, log_density, nearest
from ..distributions._univariate import _from_normal_scores
from ..distributions.empirical import Empirical, Histogram
from ..distributions.intervals import _central
from ..distributions.operators import _per_target
from ..distributions.pytree import (
    _SET,
    BoundsSet,
    _candidates,
    _reference_tensor,
    _same_levels,
    tree_map,
)
from ..utils.numerics import row_blocks, to_f64, traced
from ..utils.validation import alpha_levels


class ResidualLaw:
    """The calibration residuals of point predictions, symmetrised, per component.

    The law of ``|y - yhat|`` with a random sign: a ``Normal(0, s)`` reference
    recalibrated through its PIT values, so it keeps a smooth density and finite moments,
    and a small size whatever the number of calibration rows.
    """

    def __init__(self, maps: tuple[_Spline, ...], scale: Tensor) -> None:
        self.maps = maps
        self.scale = scale

    @classmethod
    def fit(cls, point: Tensor, target: Tensor) -> ResidualLaw:
        r = to_f64((target.detach() - point.detach()).reshape(point.shape[0], -1))
        scale = r.square().mean(0).sqrt()
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        z = torch.cat([r, -r]) / scale
        return cls(tuple(score_map(z[:, j]) for j in range(r.shape[1])), scale)

    def distribution(self, point: Tensor, who: str) -> Distribution:
        trailing = point.shape[1:]
        d = math.prod(trailing)
        if d != len(self.maps):
            raise ValueError(
                f"{who} was fitted on {len(self.maps)} targets per row, got predictions "
                f"of shape {tuple(point.shape)}"
            )
        dtype = point.dtype if point.is_floating_point() else torch.get_default_dtype()
        point = point.to(dtype)
        scale = self.scale.to(device=point.device, dtype=dtype).reshape(trailing)
        cell = torch.arange(d, device=point.device).reshape(trailing)
        reference = Normal(point, scale.expand(point.shape), validate_args=False)
        return Recalibrated(reference, self.maps, cell.expand(point.shape))


UNBOUNDED_HINT = "test weights too large; raise alpha or calibrate on more rows"
LOCAL_HINT = "too few calibration rows near them; widen bandwidth= or calibrate on more rows"
TAIL_HINT = "the threshold is beyond the tails that numbers can resolve; use CQR"
SPREAD_HINT = "no finite mean or standard deviation; use CQR or DistributionalConformal"


# Warnings point at the first frame outside the package: the user's call.
_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


def warn_unbounded(unbounded: Tensor, alpha: float, who: str, hint: str, what: str) -> bool:
    """Warn when some prediction sets are unbounded (``unbounded``, one flag per set),
    saying ``what`` becomes of them; whether any is. Values are not checked under
    ``torch.compile``."""
    if traced() or not bool(unbounded.any()):
        return False
    warnings.warn(
        f"{who}: {int(unbounded.sum())} of {unbounded.numel()} prediction sets are "
        f"unbounded at alpha={alpha:g}, so {what} ({hint})",
        UserWarning,
        skip_file_prefixes=(_PACKAGE,),
    )
    return True


def require_bounded(
    threshold: Tensor, alpha: float, who: str, hint: str = UNBOUNDED_HINT
) -> Tensor:
    """``threshold`` (one per row), after checking that every set it gives is bounded:
    for regions, whose geometry needs a finite threshold."""
    unbounded = ~torch.isfinite(threshold)
    if not traced() and bool(unbounded.any()):
        raise ValueError(
            f"{who}: {int(unbounded.sum())} of {unbounded.numel()} prediction sets are "
            f"unbounded at alpha={alpha:g} ({hint})"
        )
    return threshold


def warn_unbounded_sets(threshold: Tensor, alpha: float, who: str, hint: str) -> Tensor:
    """``threshold`` (one per row), with a warning when some sets it gives hold every
    value (an infinite threshold)."""
    warn_unbounded(~torch.isfinite(threshold), alpha, who, hint, "their sets hold every value")
    return threshold


def rounding(*values: Tensor) -> Tensor:
    """What the rounding of these values, and of a score made of them, may add to a bound."""
    size = torch.stack(values).abs()
    return 2 * torch.finfo(size.dtype).eps * size.masked_fill(size.isinf(), 0.0).amax(0)


def pin(
    base: Distribution,
    alpha: float,
    lower: Tensor,
    upper: Tensor,
    who: str,
    hint: str = UNBOUNDED_HINT,
    joint: bool = False,
) -> Distribution:
    """``base`` mapped affinely so that its central ``1 - alpha`` interval is
    ``[lower, upper]`` (value shape), and carrying these bounds (:class:`BoundsSet`), one box
    for the targets of each row if ``joint``.

    Where no such map exists, the distribution only comes close: it stays as it is where the
    set is unbounded, with a warning, and if it has point masses, and it moves to the middle of
    the set where the interval of ``base`` is a point."""
    q_lo, q_hi = _central(base, alpha)
    width = q_hi - q_lo
    if not traced() and not bool((width >= 0).all()):
        raise ValueError(f"{who}: some predicted {1 - alpha:.0%} intervals are NaN")
    lower, upper = lower.to(width.dtype), upper.to(width.dtype)
    # an empty set (possible with CQR) becomes its midpoint
    empty, mid = upper < lower, 0.5 * (lower + upper)
    lower, upper = torch.where(empty, mid, lower), torch.where(empty, mid, upper)
    # Rounded outward: with many equal targets (claims of zero) the threshold is the score of
    # all of them, and one unit in the last place would put all of them outside.
    slack = rounding(q_lo, q_hi, lower, upper)
    several = joint and math.prod(lower.shape[1:]) > 1
    carried = BoundsSet(lower - slack, upper + slack, alpha, lower.dim() - 1 if several else 0)
    unbounded = ~(torch.isfinite(lower) & torch.isfinite(upper))
    warn_unbounded(
        unbounded,
        alpha,
        who,
        hint,
        "their intervals are infinite and their distributions stay as given",
    )
    if atoms(base):
        return with_set(base, carried)
    lower, upper = torch.where(unbounded, q_lo, lower), torch.where(unbounded, q_hi, upper)
    # a sliver of width keeps the map invertible
    upper = torch.maximum(upper, lower + torch.finfo(width.dtype).eps * width)
    return with_set(onto(base, (q_lo, q_hi), (lower, upper)), carried)


# ---------------------------------------------------------------------------
# Level sets: the input distribution carrying its calibrated set
# ---------------------------------------------------------------------------


def with_set(dist: Distribution, carried: Any) -> Distribution:
    """A shallow copy of ``dist`` (the same parameters) that carries ``carried``."""
    out = copy.copy(dist)
    try:
        setattr(out, _SET, carried)
    except AttributeError:
        pass
    return out


def _by_rows(t: Tensor, batch: tuple[int, ...], event: int = 0) -> Tensor:
    """``t`` with the batch shape first: a value shared by every row is expanded (no
    copy), so that a function of each leaf maps it as it maps the rows."""
    return t.expand(tuple(batch) + tuple(t.shape[t.dim() - event :]) if event else tuple(batch))


class DensitySet:
    """The density level set ``{y : -log p(y) <= t}`` of each row (:class:`CTI`)."""

    def __init__(self, dist: Distribution, threshold: Tensor, alpha: float, grid_size: int) -> None:
        self.dist = dist
        self.threshold = threshold
        self.alphas = (float(alpha),)
        self.grid_size = int(grid_size)

    def contains(self, y: Tensor, alpha: float) -> Tensor:
        dist = self.dist
        ref = _reference_tensor(dist)
        y = _candidates(y, torch.Size(dist.batch_shape + dist.event_shape), ref)
        with torch.no_grad():
            score = -log_density(dist, y.to(ref.dtype) if y.is_floating_point() else y)
        return score <= self.threshold.to(score)

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        event = self.dist.event_shape
        if event.numel() != 1:
            raise TypeError(
                "the density level set of a vector target has no interval; test membership "
                "with contains(out, y), or use torchregress.joint.JointConformal for joint "
                "regions with volumes and bounding boxes"
            )
        lower, upper = density_hull(self.dist, self.threshold, self.grid_size)
        shape = self.dist.batch_shape + event
        return lower.reshape(shape), upper.reshape(shape)

    def map(self, fn: Callable[..., Any], *others: DensitySet) -> DensitySet:
        sets = (self, *others)
        _same_levels(sets)
        dist = tree_map(fn, self.dist, *(s.dist for s in others))
        threshold = fn(*(_by_rows(s.threshold, s.dist.batch_shape) for s in sets))
        return DensitySet(dist, threshold, self.alphas[0], self.grid_size)


_BISECTIONS = 50
# Normal scores of the quantiles of a search grid: less than an eighth of the mass is between two.
_SCORES = (-4.75, -3.2, -2.1, -1.4, -0.95, -0.6, -0.3, 0.0, 0.3, 0.6, 0.95, 1.4, 2.1, 3.2, 4.75)


def _search_grid(dist: Distribution, like: Tensor, size: int) -> Tensor:
    """About ``size`` increasing values ``[G, *batch]`` of each row: quantiles from the level 1e-6
    to 1 - 1e-6, and values evenly spaced between any two of them. Heavy tails reach a million
    times further than most of the mass, and a narrow mode holds a quantile. Without a CDF, the
    quantiles are those of draws, the same for equal predictions."""
    batch, base = tuple(dist.batch_shape), _per_target(dist)
    rows = base.batch_shape
    z = like.new_tensor(_SCORES).reshape((-1,) + (1,) * len(rows)).expand((-1,) + rows)
    try:
        knots = _from_normal_scores(base, z)
    except NotImplementedError:
        knots = _from_normal_scores(Empirical(kept_draws(base), validate_args=False), z)
    largest = torch.finfo(like.dtype).max / 4
    knots = knots.reshape((len(_SCORES),) + batch).to(like.dtype).clamp(-largest, largest)
    per = max(1, size // (len(_SCORES) - 1))
    share = torch.arange(per).to(like).div(per).reshape((-1,) + (1,) * len(batch))
    between = knots[:-1, None] + share * knots.diff(dim=0)[:, None]
    return torch.cat([between.flatten(0, 1), knots[-1:]])


@torch.no_grad()
def density_hull(dist: Distribution, threshold: Tensor, grid_size: int) -> tuple[Tensor, Tensor]:
    """Lowest and highest point of ``{y : -log p(y) <= t}`` for each row of a distribution over
    one value (a scalar event, or an event of one element), with the batch shape.

    Exact for a histogram. Otherwise found on the grid of :func:`_search_grid`, walking outward
    when the set reaches past it, and refined by bisection. A bound is a value of the set for
    counts and at the limit of a censored distribution, else it sits just outside. A row whose set
    holds no grid point gets its densest point of the grid, twice, and a row with an infinite
    threshold gets infinite bounds.
    """
    ref = _reference_tensor(dist)
    batch, event = dist.batch_shape, dist.event_shape
    t = threshold.to(ref).expand(batch)
    if isinstance(base := scalar_base(dist), Histogram):
        lower, upper = _bins_hull(base, t.reshape(base.batch_shape))
        return lower.reshape(batch), upper.reshape(batch)
    every = t == math.inf  # the set holds every value

    def possible(v: Tensor, masses: int = 0) -> Tensor:  # the closest value, or jump of the CDF
        near = nearest(base, v.reshape(v.shape + event), masses) if masses or atoms(base) else v
        return near.reshape(v.shape)

    def score_of(v: Tensor) -> Tensor:  # v [*S, *batch] -> [*S, *batch]
        return -log_density(dist, possible(v).reshape(v.shape + event))

    def outside(v: Tensor) -> Tensor:
        return score_of(v) > t

    def scores(v: Tensor) -> Tensor:
        if torch.compiler.is_compiling():
            return score_of(v)
        # a density may hold dozens of numbers for each value, such as those of a mixture
        return torch.cat([score_of(v[b]) for b in row_blocks(len(v), 32 * batch.numel())])

    grid = _search_grid(dist, ref, grid_size)
    top = len(grid) - 1
    score = scores(grid)
    inside = score <= t
    has = inside.any(0)
    first = inside.to(torch.uint8).argmax(0, keepdim=True)
    last = top - inside.flip(0).to(torch.uint8).argmax(0, keepdim=True)
    in_lo = grid.gather(0, first).squeeze(0)
    in_hi = grid.gather(0, last).squeeze(0)
    out_lo = grid.gather(0, (first - 1).clamp(min=0)).squeeze(0)
    out_hi = grid.gather(0, (last + 1).clamp(max=top)).squeeze(0)
    span = grid[-1] - grid[0]
    span = torch.where(span > 0, span, 1.0)
    ends = (possible(torch.full_like(t, end)) for end in (-math.inf, math.inf))
    more_lo, more_hi = (has & ~every & (at != end) for at, end in zip((in_lo, in_hi), ends))
    out_lo = _walk_out(outside, in_lo, -span, more_lo & (first.squeeze(0) == 0), out_lo)
    out_hi = _walk_out(outside, in_hi, span, more_hi & (last.squeeze(0) == top), out_hi)
    finite_lo, finite_hi = torch.isfinite(out_lo), torch.isfinite(out_hi)
    for _ in range(_BISECTIONS):
        mid = torch.where(finite_lo, 0.5 * (out_lo + in_lo), in_lo)
        away = outside(mid)
        out_lo, in_lo = torch.where(away, mid, out_lo), torch.where(away, in_lo, mid)
        mid = torch.where(finite_hi, 0.5 * (out_hi + in_hi), in_hi)
        away = outside(mid)
        out_hi, in_hi = torch.where(away, mid, out_hi), torch.where(away, in_hi, mid)
    best = possible(grid.gather(0, score.argmin(0, keepdim=True)).squeeze(0))
    last_lo, last_hi = possible(in_lo), possible(in_hi)
    out_lo = torch.where(last_lo == in_lo, possible(out_lo), last_lo)
    out_hi = torch.where(last_hi == in_hi, possible(out_hi), last_hi)
    lower, upper = torch.where(has, out_lo, math.inf), torch.where(has, out_hi, -math.inf)
    if atoms(base) < 2 and jumps(base):  # single values with a probability: a grid passes by
        mass = possible(grid, masses=2)
        held = scores(mass) <= t
        lower = torch.minimum(lower, torch.where(held, mass, math.inf).amin(0))
        upper = torch.maximum(upper, torch.where(held, mass, -math.inf).amax(0))
    lower, upper = (torch.where(lower > upper, best, end) for end in (lower, upper))
    return torch.where(every, -math.inf, lower), torch.where(every, math.inf, upper)


def _bins_hull(dist: Histogram, threshold: Tensor) -> tuple[Tensor, Tensor]:
    """:func:`density_hull` of a histogram, from the edges of the bins in the set."""
    density, edges = dist.density, dist.edges
    kept = -density.log() <= threshold.unsqueeze(-1)
    lower = torch.where(kept, edges[..., :-1], math.inf).amin(-1)
    upper = torch.where(kept, edges[..., 1:], -math.inf).amax(-1)
    middle = (0.5 * (edges[..., :-1] + edges[..., 1:])).expand(density.shape)
    best = middle.gather(-1, density.argmax(-1, keepdim=True)).squeeze(-1)
    every, none = threshold == math.inf, ~kept.any(-1)
    lower, upper = torch.where(none, best, lower), torch.where(none, best, upper)
    return torch.where(every, -math.inf, lower), torch.where(every, math.inf, upper)


def _walk_out(
    outside: Callable[[Tensor], Tensor], start: Tensor, step: Tensor, need: Tensor, given: Tensor
) -> Tensor:
    """For rows in ``need``, a point outside the set beyond ``start`` (doubling steps), or
    an infinite bound when none is found; other rows keep ``given``. ``torch.compile`` and
    ``vmap`` cannot stop on a value: they take a fixed 24 steps (2**24 spans out)."""
    fixed = traced()
    if not fixed and not bool(need.any()):
        return given
    found = ~need
    point = given.clone()
    for k in range(24 if fixed else 64):
        candidate = start + step * 2.0**k
        away = outside(candidate) & ~found
        point = torch.where(away, candidate, point)
        found = found | away
        if not fixed and bool(found.all()):
            break
    infinite = torch.full_like(point, math.inf) * torch.sign(step)
    return torch.where(found, point, infinite)


class RegionSet:
    """A :class:`~torchregress.joint.JointRegion` as the set of a joint predictive."""

    def __init__(self, region: Any) -> None:
        self.region = region
        self.alphas, self._scalar = alpha_levels(region.alpha)

    def contains(self, y: Tensor, alpha: float) -> Tensor:
        inside = self.region.contains(y)
        return inside if self._scalar else inside[..., self.alphas.index(alpha)]

    @cached_property
    def _box(self) -> tuple[Tensor, Tensor]:
        return self.region.bounding_box()

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        lower, upper = self._box
        if self._scalar:
            return lower, upper
        level = self.alphas.index(alpha)
        return lower[:, level], upper[:, level]

    def map(self, fn: Callable[..., Any], *others: RegionSet) -> RegionSet:
        raise TypeError(
            "the region of a JointConformal output does not follow tree_map; call the "
            "predictor on the selected or moved predictive instead"
        )
