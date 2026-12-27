r"""Distributions recalibrated through their CDF (private).

:class:`Recalibrated` is a univariate distribution whose CDF :math:`F` went through a map
:math:`G` fitted on held-out targets, and :class:`RecalibratedJoint` a joint distribution
whose marginals did, with its dependence between targets (its copula) unchanged. They are what
the PIT calibrators of :mod:`torchregress.calibration` return. The maps act on normal scores,
:math:`\tilde G = \Phi^{-1} \circ G \circ \Phi`, so nothing is lost where :math:`F` rounds
to 1.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Distribution, Normal
from torch.types import _size

from ..utils.numerics import (
    clip,
    draws_first,
    normal_cdf,
    normal_icdf,
    normal_log_cdf,
    to_f64,
    traced,
    work_dtype,
)
from ._quadrature import moments
from ._support import (
    Density,
    Integrated,
    atoms,
    density,
    jumps,
    limits,
    log_density,
    nearest,
    shown,
    within,
)
from ._univariate import (
    _cdf,
    _distinct,
    _from_normal_scores,
    _nearer_tail,
    _normal_scores,
    _score,
    _score_ends,
    _standardized,
)
from .empirical import draws_quantile, some_draws, weighted_draws
from .masking import _observed, exact_marginals
from .operators import _log_interval_mass, _register_marginal, _with_few_knots, marginal
from .pytree import _expanded, _lean, _map_params, _reference_tensor, _register

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_END = 8.2  # where the density at an end of the support is taken: the last level that is not 1
_ROUNDS = 30  # of EM for targets of which only a range of scores is known
_MORE = 0.003  # share of further targets in that EM, spread as the random scores are


class _Spline:
    r"""A strictly increasing :math:`C^1` map of the real line through knots :math:`(x_k, y_k)`.

    Monotone rational-quadratic between the knots (Gregory and Delbourgo 1982), with the
    harmonic mean of the neighbouring secants as slope at each inner knot, so it is monotone
    for any increasing knots and exact where they lie on a line. Beyond the outer knots it is
    linear, with the secant over ``tail_span`` intervals as slope, which steadies the tails of
    noisy knots. Value, inverse (a quadratic root) and slope are in closed form.
    """

    def __init__(self, x: Any, y: Any, tail_span: int = 1) -> None:
        x, y = (to_f64(t).detach().cpu() for t in (x, y))
        if x.dim() != 1 or x.shape != y.shape or x.shape[0] < 2:
            raise ValueError("knots must be two 1-D tensors of the same length >= 2")
        if not bool((x.diff() > 0).all() and (y.diff() > 0).all()):
            raise ValueError("knots must be strictly increasing in both coordinates")
        s = y.diff() / x.diff()
        m = min(max(tail_span, 1), x.shape[0] - 1)
        left = (y[m] - y[0]) / (x[m] - x[0])
        right = (y[-1] - y[-1 - m]) / (x[-1] - x[-1 - m])
        inner = 2.0 * s[:-1] * s[1:] / (s[:-1] + s[1:])
        self.x, self.y = x, y
        self.slope = torch.cat([left.reshape(1), inner, right.reshape(1)])
        self.args = (tuple(x.tolist()), tuple(y.tolist()), tail_span)

    def through(self, most: int) -> _Spline:
        """The map through ``most`` of its knots, if it has more, and smooth between these."""
        n = len(self.x)
        if n <= most:
            return self
        keep = torch.linspace(0.0, n - 1.0, most).round().long()
        return _Spline(self.x[keep], self.y[keep], max(1, round(self.args[2] * most / n)))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Spline) and self.args == other.args

    def __hash__(self) -> int:
        return hash(self.args)

    def __call__(self, v: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
        """``y(v)``, or ``x(v)`` with ``inverse``, and ``log dy/dx`` at that point."""
        x, y, slope = (t.to(v.device, v.dtype) for t in (self.x, self.y, self.slope))
        knots = y if inverse else x
        at = clip(v, knots[0], knots[-1])
        k = torch.searchsorted(knots, at.contiguous(), right=True).sub(1).clamp(0, len(x) - 2)
        width, height, d0, d1 = (t[k] for t in (x.diff(), y.diff(), slope[:-1], slope[1:]))
        s = height / width
        bend = d0 + d1 - 2.0 * s
        if inverse:
            up = at - y[k]
            a, b, c = height * (s - d0) + up * bend, height * d0 - up * bend, -s * up
            t = clip(2.0 * c / (-b - (b.square() - 4.0 * a * c).clamp_min(0.0).sqrt()), 0.0, 1.0)
        else:
            t = (at - x[k]) / width
        u = t * (1.0 - t)
        den = s + bend * u
        log_slope = 2.0 * (s / den).log()
        log_slope = log_slope + (d1 * t * t + 2.0 * s * u + d0 * (1.0 - t).square()).log()
        out = x[k] + t * width if inverse else y[k] + height * (s * t * t + d0 * u) / den
        for beyond, end in ((v < knots[0], 0), (v > knots[-1], -1)):
            step = (v - knots[end]) / slope[end] if inverse else (v - knots[end]) * slope[end]
            out = torch.where(beyond, (x if inverse else y)[end] + step, out)
            log_slope = torch.where(beyond, slope[end].log(), log_slope)
        return out, log_slope


def score_map(scores: Tensor, n_knots: int | None | Literal["all"] = None) -> _Spline:
    r"""The map :math:`\tilde G` fitted on the normal scores ``w`` of ``m`` held-out targets.

    A :class:`_Spline` through :math:`(w_{(k)}, \Phi^{-1}(k / (m + 1)))` at ``n_knots`` ranks
    :math:`k` from 1 to ``m``, those whose :math:`\Phi^{-1}(k / (m + 1))` come closest to an even
    spacing. Even ranks would leave one interval of the spline for all levels below 0.07 at
    ``m`` = 1000. Tied scores share one knot at their mean rank, and a single distinct score
    gives a shift.
    """
    w = to_f64(scores.detach().reshape(-1)).cpu().sort().values
    m = w.numel()
    if m == 0:
        raise ValueError("need at least one held-out target")
    value, count = torch.unique_consecutive(w, return_counts=True)
    rank = (count.cumsum(0) - 0.5 * (count - 1)).double()
    if n_knots is None:
        n_knots = 2 * min(50, max(5, round(0.25 * math.sqrt(m))))
    if n_knots != "all" and n_knots < value.numel():
        end = normal_icdf(torch.tensor(m / (m + 1), dtype=torch.float64)).item()
        near = torch.linspace(-end, end, n_knots, dtype=torch.float64)
        near = ((m + 1) * normal_cdf(near)).round()
        half = near[: n_knots // 2]
        low = torch.searchsorted(rank, near[: (n_knots + 1) // 2])
        high = value.numel() - 1 - torch.searchsorted((m + 1 - rank).flip(0), half)
        keep = torch.cat([low, high]).unique()
        value, rank = value[keep], rank[keep]
    level = normal_icdf(rank / (m + 1))
    if value.numel() == 1:
        value, level = (torch.cat([t, t + 1.0]) for t in (value, level))
    return _Spline(value, level, tail_span=round(math.sqrt(value.numel())))


def _standard_mass(low: Tensor, high: Tensor) -> Tensor:
    """The log probability of a standard normal between ``low`` and ``high``."""
    return _log_interval_mass(Normal(low.new_zeros(()), 1.0, validate_args=False), low, high)


def _apart(low: Tensor, high: Tensor) -> Tensor:
    """Whether two scores differ by more than rounding. A smaller step is as good as a density."""
    tol = math.sqrt(torch.finfo(low.dtype).eps)
    return (high - low) > tol * (1.0 + torch.minimum(low.abs(), high.abs()).clamp(max=1e3))


def range_map(low: Tensor, high: Tensor, n_knots: int | None | Literal["all"] = None) -> _Spline:
    r""":func:`score_map` for targets of which only a range ``low < w <= high`` of scores is known,
    as for counts and at the limit of a censored prediction; ``low = high`` elsewhere.

    The knots come from one score within each range, leaving out the ranges without an end on
    one side unless hardly any other is there. Those of equal ranges are spread evenly, by the
    multiples of the golden ratio, whatever the order of the rows. The shares of the bins between
    the knots have the largest likelihood, by EM: each round spreads a target over its range as the
    map of the last one does (Turnbull 1976). So the recalibrated prediction hardly depends on how
    wrong the spread of the first one was. A few targets more, spread as the drawn scores are, keep
    the map increasing.
    """
    low, high = (to_f64(t.detach().reshape(-1)).cpu() for t in (low, high))
    order = high.argsort()
    order = order[low[order].argsort(stable=True)]
    low, high = low[order], high[order]
    m, wide = high.numel(), _apart(low, high)
    if not bool(wide.any()):
        return score_map(high, n_knots)
    low = torch.where(wide, low, high)
    u = (0.5 + 0.6180339887498949 * torch.arange(m, dtype=torch.float64)).frac()
    log_mass = _standard_mass(low, high)
    below = torch.logaddexp(normal_log_cdf(low), u.log() + log_mass)
    above = torch.logaddexp(normal_log_cdf(-high), torch.log1p(-u) + log_mass)
    drawn = torch.where(wide, _nearer_tail(below, above), high)
    closed = drawn[low.isfinite() & high.isfinite()]
    spline = score_map(closed if closed.numel() >= 10 else drawn, n_knots)

    knots = spline.x  # bin j is (knots[j - 1], knots[j]], and the last one has no end
    first, last = torch.searchsorted(knots, low, right=True), torch.searchsorted(knots, high)
    inner = first >= last  # the range lies in one bin
    n_bins = len(knots) + 1
    share = torch.bincount(torch.searchsorted(knots, drawn), minlength=n_bins) + 0.5
    share = share.double() / share.sum()
    counts = torch.bincount(last[inner], minlength=n_bins) + _MORE * m * share
    first, last, low, high = (t[~inner] for t in (first, last, low, high))
    for _ in range(_ROUNDS):
        ends = F.pad(normal_cdf(spline.y), (1, 1))
        ends[-1] = 1.0
        part, before = share / ends.diff(), F.pad(share.cumsum(0), (1, 0))
        a = part[first] * (ends[first + 1] - normal_cdf(spline(low)[0])).clamp_min(0.0)
        b = part[last] * (normal_cdf(spline(high)[0]) - ends[last]).clamp_min(0.0)
        weight = 1.0 / (a + b + before[last] - before[first + 1])
        between = torch.zeros_like(share)
        between = between.index_add(0, first + 1, weight).index_add(0, last, -weight).cumsum(0)
        share = (counts + share * between).index_add(0, first, a * weight)
        share = share.index_add(0, last, b * weight)
        share[0].clamp_(min=1.0)  # the target at the first knot
        share = share / share.sum()
        level = share.cumsum(0)[:-1] * (m / (m + 1))  # k / (m + 1) at rank k, as in score_map
        spline = _Spline(knots, normal_icdf(level), spline.args[2])
    return spline


class Recalibrated(Integrated):
    r"""The univariate distribution with CDF :math:`\Phi(\tilde G(\Phi^{-1}(F(y))))`.

    :math:`F` is the CDF of ``base``. ``maps`` holds the fitted :math:`\tilde G`, and ``cell``
    (an integer per element of the batch) says which one an element uses: a single map for all
    of them, one per target or one per covariate cell. ``mean`` and ``variance`` are integrals of
    the new CDF, between the normal scores -8 and 8. A value to which ``base`` gives a probability
    gets the step of the new CDF there.
    """

    arg_constraints: dict = {}
    __repr__ = shown
    has_rsample = False

    def __init__(
        self,
        base: Distribution,
        maps: Sequence[_Spline],
        cell: Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        if base.event_shape:
            raise ValueError("Recalibrated needs a scalar-event base distribution")
        self.base, self.maps = base, tuple(maps)
        ref = _reference_tensor(base)
        if cell is None:
            cell = torch.zeros((), dtype=torch.long, device=ref.device)
        self.cell = cell.expand(base.batch_shape)
        super().__init__(base.batch_shape, validate_args=False)
        self._dtype, self._device = ref.dtype, ref.device

    @property
    def support(self) -> Any:  # type: ignore[override]
        return self.base.support

    def _limits(self, like: Tensor) -> list[Tensor | None]:
        return limits(self.base, like)

    def expand(self, batch_shape: _size, _instance: Any = None) -> Recalibrated:
        return self.on(_expanded(self.base, torch.Size(batch_shape)))

    def _work(self, value: Any) -> Tensor:
        return torch.as_tensor(value, dtype=work_dtype(self._device), device=self._device)

    def _map(self, w: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
        r""":math:`\tilde G`, or its inverse, of ``w [*S, *batch]``, and the log slope there."""
        if len(self.maps) == 1:
            return self.maps[0](w, inverse)
        shape = torch.broadcast_shapes(w.shape, self.cell.shape)
        w = draws_first(w.expand(shape), self.cell.shape).unsqueeze(-1).flatten(1)
        out, log_slope = torch.zeros_like(w), torch.zeros_like(w)
        for spline, rows in zip(self.maps, self._cells(), strict=True):
            out[:, rows], log_slope[:, rows] = spline(w[:, rows], inverse)
        return out.reshape(shape), log_slope.reshape(shape)

    def _cells(self) -> Sequence[Tensor]:
        """Which elements of the flat batch each map is for."""
        cell, n = self.cell.reshape(-1), len(self.maps)
        if traced():  # a list of sizes would depend on the values
            return [(cell == c).nonzero()[:, 0] for c in range(n)]
        return cell.argsort(stable=True).split(torch.bincount(cell, minlength=n).tolist())

    def on(self, base: Distribution) -> Recalibrated:
        """The same map on another ``base``, which may have more rows."""
        return Recalibrated(base, self.maps, self.cell)

    def through(self, most: int) -> Recalibrated:
        """This law with maps through at most ``most`` knots, also in its base."""
        few = self.on(_with_few_knots(self.base, most))
        few.maps = tuple(spline.through(most) for spline in self.maps)
        return few

    def _kinks(self) -> Tensor:
        """The values ``[*batch, K]`` at the knots of the map, where the density bends."""
        most = max((len(spline.x) for spline in self.maps), default=0)
        at = [F.pad(s.x, (0, most - len(s.x)), value=s.x[-1].item()) for s in self.maps]
        with torch.no_grad():
            w = self._work(torch.stack(at) if at else torch.zeros(1, 0))[self.cell]
            return _from_normal_scores(self.base, w.movedim(-1, 0)).movedim(0, -1).to(self._dtype)

    @property
    def _atoms(self) -> int:
        return atoms(self.base)

    @property
    def _jumps(self) -> bool:
        return jumps(self.base)

    def _nearest(self, x: Tensor, masses: int) -> Tensor:
        return nearest(self.base, x, masses)

    def _cdf_ends(self, y: Tensor, wide: bool) -> tuple[Tensor, Tensor]:
        """``P(Y < y)`` and ``P(Y <= y)``."""
        ends = _score_ends(self.base, self._work(y), wide)
        upto = normal_cdf(self._map(ends[1])[0]).to(self._dtype)
        if ends[0] is ends[1]:
            return upto, upto
        return normal_cdf(self._map(ends[0])[0]).to(self._dtype), upto

    def _to_normal(self, y: Tensor, before: bool = False) -> Tensor:
        """The normal scores of ``y``, or those of what lies ``before`` it: in double precision if
        ``y`` is."""
        at, dtype = self._work(y), torch.promote_types(y.dtype, self._dtype)
        w = _score(self.base, at, before) if jumps(self.base) else _normal_scores(self.base, at)
        return self._map(w)[0].to(dtype)

    def _from_normal(self, z: Tensor) -> Tensor:
        """The values with normal scores ``z``."""
        w = self._map(self._work(z), inverse=True)[0]
        return _from_normal_scores(self.base, w).to(self._dtype)

    def _scored(self, y: Tensor) -> tuple[Tensor, Density]:
        """The normal scores that ``y`` has here, its log density and whether it lies in the
        support."""
        lp, inside = density(self.base, y)
        w = _normal_scores(self.base, y).nan_to_num(math.nan, _END, -_END)
        w = w if inside is None else torch.where(inside, w, 0.0)
        new, log_slope = self._map(w)
        return new, (lp + log_slope + 0.5 * (w.square() - new.square()), inside)

    def pull(self, y: Tensor) -> tuple[Tensor, Density]:
        """The value ``v`` that has under ``base`` the level that ``y`` has here, ``log dv/dy``,
        and whether ``y`` lies in the support."""
        new, (lp, inside) = self._scored(self._work(y))
        v = _from_normal_scores(self.base, new)
        return v, (lp - density(self.base, v)[0], inside)

    def push(self, v: Tensor) -> Tensor:
        """The value here at the level that ``v`` has under ``base``: the inverse of ``pull``."""
        return _from_normal_scores(self, _normal_scores(self.base, self._work(v)))

    def cdf(self, value: Tensor) -> Tensor:
        return normal_cdf(self._to_normal(self._work(value))).to(self._dtype)

    def icdf(self, value: Tensor) -> Tensor:
        return _from_normal_scores(self, normal_icdf(self._work(value)))

    def _density(self, value: Tensor) -> Density:
        y = self._work(value)
        lp, inside = self._scored(y)[1]
        if atoms(self.base):
            low, high = _score_ends(self.base, nearest(self.base, y.detach()))
            mass = _standard_mass(self._map(low)[0], self._map(high)[0])
            lp = torch.where(_apart(low, high), mass, lp)
        return lp.to(self._dtype), inside

    def log_prob(self, value: Tensor) -> Tensor:
        return log_density(self, value)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = torch.Size(sample_shape) + self.batch_shape
        with torch.no_grad():
            if (found := weighted_draws(self)) is not None:
                return some_draws(found, shape)
            return _from_normal_scores(self, torch.randn(shape, device=self._device))

    def _moments(self) -> tuple[Tensor, Tensor]:
        law, loc, scale, back = self, 0.0, 1.0, ...
        parts = None if traced() or type(self) is not Recalibrated else _standardized(self.base)
        if parts is not None and not any(shape.requires_grad for shape in parts[3]):
            # loc + scale * Z: once for all the rows with the same shape and map
            loc, scale, family, shapes = parts
            cell, *own = (t.expand(self.batch_shape).reshape(-1) for t in (self.cell, *shapes))
            one, back = _distinct([cell, *own])
            rows = family(*(shape[one] for shape in own), validate_args=False).expand((len(one),))
            law = Recalibrated(rows, self.maps, cell[one])
        mean, variance = (t[back].reshape(self.batch_shape).to(self._dtype) for t in moments(law))
        return loc + scale * mean, scale * scale * variance


def _values(edges: Tensor, base: Distribution) -> Tensor:
    """The edges ``[K - 1]`` as values ``[K - 1, *batch]`` of ``base``."""
    device, batch = _reference_tensor(base).device, base.batch_shape
    edges = edges.to(device, work_dtype(device))
    return edges.reshape((-1,) + (1,) * len(batch)).expand((-1,) + batch)


def log_bin_masses(base: Distribution, edges: Tensor) -> Tensor:
    """The log probability ``[*batch, K]`` of each bin between the inner ``edges [K - 1]``."""
    at = _values(edges, base)
    end = torch.full_like(at[:1], math.inf)
    low, high = torch.cat([-end, at]), torch.cat([at, end])  # each bin holds its upper edge
    return _log_interval_mass(base, low, high, (False, False)).movedim(0, -1)


class Reweighted(Recalibrated):
    r"""``base`` with its density multiplied by a factor that is constant in each of ``K`` bins.

    Its CDF is that of ``base`` after a map that is linear within each bin. ``old`` and ``new``
    hold the normal scores ``[*batch, K - 1]`` of the inner edges before and after this map, and
    ``log_factor`` the logarithm ``[*batch, K]`` of the factors.
    """

    def __init__(
        self,
        base: Distribution,
        old: Tensor,
        new: Tensor,
        log_factor: Tensor,
        validate_args: bool | None = None,
    ) -> None:
        super().__init__(base, ())  # and all in one precision, that of the law
        self.old, self.new, self.log_factor = (t.to(self._dtype) for t in (old, new, log_factor))

    @classmethod
    def by_bin(cls, base: Distribution, edges: Tensor, log_ratio: Tensor) -> Reweighted:
        """``base`` times ``exp(log_ratio [K])`` between the inner ``edges [K - 1]``, normalized."""
        old = _score_ends(base, _values(edges, base))[1].movedim(0, -1)  # with a draw at an edge
        log_mass = log_bin_masses(base, edges)
        log_ratio = log_ratio.to(log_mass)
        total = (log_mass + log_ratio).logsumexp(-1, keepdim=True)
        # Not -inf in a bin beyond the support: the slope of logcumsumexp would be NaN.
        log_mass = (log_mass + log_ratio - total).clamp_min(torch.finfo(log_mass.dtype).min / 8.0)
        below = log_mass.logcumsumexp(-1)[..., :-1]
        above = log_mass.flip(-1).logcumsumexp(-1).flip(-1)[..., 1:]
        return cls(base, old, _nearer_tail(below, above), log_ratio - total)

    def _edges(self) -> Tensor:
        """The inner edges ``[*batch, K - 1]``, or the end of the support that they are beyond."""
        with torch.no_grad():
            at = _from_normal_scores(self.base, self.old.movedim(-1, 0))
            return at.movedim(0, -1).to(self._dtype)

    def on(self, base: Distribution) -> Reweighted:
        batch, rows = base.batch_shape, (self.old, self.new, self.log_factor)
        return Reweighted(base, *(t.expand(batch + t.shape[-1:]) for t in rows))

    def _from_normal(self, z: Tensor) -> Tensor:
        if (draws := weighted_draws(self)) is not None:
            return draws_quantile(draws, normal_cdf(z))
        return super()._from_normal(z)

    def _on_draws(self, x: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        middle = (_cdf(self.base, x) - 0.5 * p).movedim(0, -1).contiguous()  # of the step at each
        k = torch.searchsorted(normal_cdf(self.old).to(middle).contiguous(), middle)
        return x, p * self.log_factor.gather(-1, k).movedim(-1, 0).exp()

    def _density(self, value: Tensor) -> Density:
        """That of the base times the factor of the bin."""
        batch, shape = self.batch_shape, torch.broadcast_shapes(value.shape, self.batch_shape)
        if shape[len(shape) - len(batch) :] != batch:
            return self.expand(shape)._density(value)
        y = self._work(value)
        lp, inside = density(self.base, y)
        with torch.no_grad():
            w = draws_first(_normal_scores(self.base, y).expand(shape), batch).movedim(0, -1)
            k = torch.searchsorted(self.old.contiguous(), w.to(self.old).contiguous())
        factor = self.log_factor.gather(-1, k).movedim(-1, 0).reshape(shape)
        return (lp + factor).to(self._dtype), inside

    def _map(self, w: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
        batch, shape = self.batch_shape, torch.broadcast_shapes(w.shape, self.batch_shape)
        if shape[len(shape) - len(batch) :] != batch:  # the points widen a batch axis of 1
            return self.expand(shape)._map(w, inverse)
        w = draws_first(w.expand(shape), batch).movedim(0, -1).contiguous()  # [*batch, M]
        start, end, factor = self.old, self.new, self.log_factor
        if inverse:
            start, end, factor = end, start, -factor
        k = torch.searchsorted(start.contiguous(), w.to(start))  # an edge is rounded as they are
        start, end, factor = (t.to(w) for t in (start, end, factor))

        def edges(t: Tensor, beyond: float, upper: bool) -> Tensor:
            """``t`` at the lower or upper edge of each value's bin."""
            return F.pad(t, (int(not upper), int(upper)), value=beyond).gather(-1, k)

        factor, normal = factor.gather(-1, k), Normal(w.new_zeros(()), 1.0, validate_args=False)
        at = torch.where(w.isinf(), 0.0, w)  # an end stays where it is, without a slope
        left = _log_interval_mass(normal, edges(start, -math.inf, False), at)
        right = _log_interval_mass(normal, at, edges(start, math.inf, True))
        below = torch.logaddexp(edges(normal_log_cdf(end), -math.inf, False), factor + left)
        above = torch.logaddexp(edges(normal_log_cdf(-end), -math.inf, True), factor + right)
        out = torch.where(w.isinf(), w, _nearer_tail(below, above))
        log_slope = factor + 0.5 * (out.square() - w.square())
        return out.movedim(-1, 0).reshape(shape), log_slope.movedim(-1, 0).reshape(shape)


class Rescored(Recalibrated):
    r"""The law of :math:`F^{-1}(\Phi(Z))` for the CDF :math:`F` of ``base`` and :math:`Z \sim`
    ``scores``: it is ``base`` if :math:`Z` is standard normal."""

    def __init__(
        self, base: Distribution, scores: Distribution, validate_args: bool | None = None
    ) -> None:
        super().__init__(base, ())
        self.scores = scores

    def on(self, base: Distribution) -> Rescored:
        return Rescored(base, _expanded(self.scores, base.batch_shape))

    def _map(self, w: Tensor, inverse: bool = False) -> tuple[Tensor, Tensor]:
        out = (_from_normal_scores if inverse else _normal_scores)(self.scores, w)
        z, new = (out, w) if inverse else (w, out)
        log_slope = density(self.scores, z)[0] + 0.5 * new.square() + _HALF_LOG_2PI
        return out, log_slope


class RecalibratedJoint(Integrated):
    r"""A joint distribution with ``marginals`` for those of ``base``, and the copula of ``base``.

    With :math:`F_j` the marginal CDFs of ``base`` and :math:`F'_j` the new ones, it is the law
    of :math:`Y_j = F_j'^{-1}(F_j(V_j))` for :math:`V \sim` ``base``, so

    .. math::
        \log p(y) = \log p_{\mathrm{base}}(v) + \sum_j \log \frac{dv_j}{dy_j}, \qquad
        v_j = F_j^{-1}(F'_j(y_j)),

    and missing targets are integrated out exactly wherever ``base`` can do it.
    """

    arg_constraints: dict = {}
    __repr__ = shown
    has_rsample = False

    def __init__(
        self, base: Distribution, marginals: Recalibrated, validate_args: bool | None = None
    ) -> None:
        self.base, self.marginals = base, marginals
        super().__init__(base.batch_shape, base.event_shape, validate_args=False)

    @property
    def support(self) -> Any:  # type: ignore[override]
        return self.base.support

    @property
    def has_density(self) -> bool:
        return bool(getattr(self.base, "has_density", True))

    @property
    def exact_marginals(self) -> bool:
        return self.has_density and exact_marginals(self.base)

    def _per_target(self) -> Distribution:
        return self.marginals

    def expand(self, batch_shape: _size, _instance: Any = None) -> RecalibratedJoint:
        batch_shape = torch.Size(batch_shape)
        marginals = self.marginals.expand(batch_shape + self.event_shape)
        return RecalibratedJoint(_expanded(self.base, batch_shape), marginals)

    def _density(self, value: Tensor, mask: Tensor | None = None) -> Density:
        dtype = self.marginals._dtype
        v, (change, inside) = self.marginals.pull(value)
        v, change = v.to(dtype), change.to(dtype)
        if mask is None:
            lp, seen = density(self.base, v)[0], torch.ones_like(v, dtype=torch.bool)
        else:
            lp, seen = _observed(self.base, v, mask)[0], mask
        inside = None if inside is None else (inside | ~seen).all(-1)
        return lp + torch.where(seen, change, 0.0).sum(-1), inside

    def log_prob(self, value: Tensor, mask: Tensor | None = None) -> Tensor:
        return within(*self._density(value, mask))

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self.marginals.push(_lean(self.base).sample(torch.Size(sample_shape)))


@_register_marginal(RecalibratedJoint)
def _marginal_recalibrated(d: RecalibratedJoint, idx: list[int], squeeze: bool) -> Distribution:
    axis = len(d.batch_shape)
    if squeeze:
        return _map_params(lambda t: t.select(axis, idx[0]), d.marginals)
    at = torch.as_tensor(idx, device=d.marginals.cell.device)
    marginals = _map_params(lambda t: t.index_select(axis, at.to(t.device)), d.marginals)
    return RecalibratedJoint(marginal(d.base, idx), marginals)


_register(
    Recalibrated,
    lambda d: (("base", "cell"), [d.base, d.cell], d.maps),
    lambda c, maps: Recalibrated(c[0], maps, c[1]),
    dump=lambda maps: [spline.args for spline in maps],
    load=lambda args: tuple(_Spline(*a) for a in args),
)
_register(
    Reweighted,
    lambda d: (("base", "old", "new", "log_factor"), [d.base, d.old, d.new, d.log_factor], None),
    lambda c, _: Reweighted(*c),
)
_register(
    Rescored,
    lambda d: (("base", "scores"), [d.base, d.scores], None),
    lambda c, _: Rescored(*c),
)
_register(
    RecalibratedJoint,
    lambda d: (("base", "marginals"), [d.base, d.marginals], None),
    lambda c, _: RecalibratedJoint(*c),
)
