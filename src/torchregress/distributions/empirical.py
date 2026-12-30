"""Predictive draws and quantile sets as :class:`torch.distributions.Distribution` objects.

Wrapping draws or quantiles states their layout once, so every metric and loss
reads them the same way, and scores that have an exact form for them (CRPS of
an ensemble, CRPS of a piecewise-linear quantile function) use it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Self, cast

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Distribution, MixtureSameFamily, constraints
from torch.types import _size

from ..utils.numerics import (
    as_like,
    between,
    clip,
    draws_first,
    interp,
    normal_icdf,
    not_half,
    to_tensor,
    traced,
)
from ._support import _is_transformed, _push, is_a, shown

__all__ = ["Empirical", "Histogram", "QuantileDistribution"]


def _validating(validate_args: bool | None) -> bool:
    """Whether to run the argument checks that read tensor values: unless ``validate_args=False``
    or the code is :func:`~torchregress.utils.numerics.traced`. They ignore torch's global
    default, which importing zuko turns off."""
    return validate_args is not False and not traced()


def _floating(data: Any) -> Tensor:
    """``data`` as a floating tensor: lists and integers in torch's default precision."""
    t = to_tensor(data)
    default = isinstance(data, (list, tuple)) or not t.is_floating_point()
    return t.to(torch.get_default_dtype()) if default else t


def _one_row(t: Tensor) -> Tensor | None:
    """``[K]``: the edges or levels ``[..., K]`` that all rows share, ``None`` if some differ or
    there are no rows. Rows that :func:`~torchregress.distributions.tree_map` takes from a
    prediction have a copy each."""
    rows = t.reshape(-1, t.shape[-1])
    return rows[0] if len(rows) and (traced() or bool((rows == rows[:1]).all())) else None


class Empirical(Distribution):
    r"""A prediction given by draws, all of the same weight.

    .. math::
        F(y) = \frac1S \sum_{s=1}^S \mathbf 1\{y^{(s)} \le y\}

    Args:
        samples: Draws, with the draw axis at ``sample_dim``.
        sample_dim: Axis of ``samples`` that indexes the draws. Default 0, so
            ``[S, N]`` or ``[S, N, D]``, the layout of ``sample((S,))`` of any
            torch distribution, :class:`~torchregress.joint.JointPredictive`
            included.
        event_dims: Number of trailing axes that form one joint outcome
            (``1`` for ``[S, N, D]`` draws scored jointly, e.g. by the energy
            score). Default 0: every trailing axis is a batch axis.

    ``log_prob`` is undefined (draws have no density) and ``cdf`` is the empirical CDF.
    ``icdf`` puts the ``k``-th smallest draw at the level :math:`k / (S + 1)`, linear between
    them: the probability that one more draw falls below it. The interval between two draws thus
    covers a target from the predicted distribution as often as it says, for any :math:`S`
    (definition 6 of Hyndman & Fan 1996; ``torch.quantile`` makes 90% intervals of 100 draws that
    cover 88%). Beyond the levels :math:`1 / (S + 1)` and :math:`S / (S + 1)` it stays at the
    outer draws.

    A mixture of such predictions, a truncation and a label shift give the draws weights
    :math:`w_s`, which add up to 1. They count as :math:`S' = 1 / \sum_s w_s^2` of equal weight:
    the level of a draw at which the CDF goes from :math:`a` to :math:`b` is
    :math:`(S' \tfrac{a + b}{2} + \tfrac12) / (S' + 1)`.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> draws = torch.tensor([[0.0, 10.0], [1.0, 11.0], [2.0, 12.0]])  # [S=3, N=2]
        >>> d = Empirical(draws)
        >>> d.batch_shape, d.mean
        (torch.Size([2]), tensor([ 1., 11.]))
    """

    arg_constraints: dict = {}
    __repr__ = shown
    support = constraints.real
    has_rsample = True
    _jumps = True  # its CDF, at every draw

    def __init__(
        self,
        samples: ArrayLike,
        sample_dim: int = 0,
        event_dims: int = 0,
        validate_args: bool | None = None,
    ) -> None:
        samples = _floating(samples)
        if samples.dim() < 1:
            raise ValueError("samples needs at least one axis (the draws)")
        samples = samples.movedim(sample_dim, 0)
        if event_dims < 0 or event_dims > samples.dim() - 1:
            raise ValueError(
                f"event_dims={event_dims} does not fit samples of shape {tuple(samples.shape)}"
            )
        self.samples = samples
        self.event_dims = event_dims
        rest = samples.shape[1:]
        split = len(rest) - event_dims
        super().__init__(
            batch_shape=rest[:split], event_shape=rest[split:], validate_args=validate_args
        )

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def mean(self) -> Tensor:
        return self.samples.mean(dim=0)

    @property
    def variance(self) -> Tensor:
        if self.n_samples < 2:
            return torch.zeros_like(self.samples[0])
        return self.samples.var(dim=0, correction=1)

    @property
    def covariance_matrix(self) -> Tensor:
        if self.event_dims != 1:
            raise NotImplementedError("covariance_matrix needs event_dims=1")
        centred = self.samples - self.mean
        denom = max(self.n_samples - 1, 1)
        return torch.einsum("s...i,s...j->...ij", centred, centred) / denom

    def expand(self, batch_shape: _size, _instance: Distribution | None = None) -> Empirical:
        draws = self.samples.movedim(0, -1)  # expand adds axes in front
        draws = draws.expand(torch.Size(batch_shape) + self.event_shape + draws.shape[-1:])
        return Empirical(draws, -1, self.event_dims, validate_args=False)

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        """Draws of the predictive: all stored ones for ``(n_samples,)``, a random subset of
        them, chosen for each row, for fewer, and repeated ones for more."""
        shape = self._extended_shape(torch.Size(sample_shape))
        n, stored = torch.Size(sample_shape).numel(), self.n_samples
        if n == stored:
            return self.samples.reshape(shape)
        batch, device = self.batch_shape, self.samples.device
        if n < stored:  # one random order of the draws, which each row reads from its own start
            start = torch.randint(stored, (1,) + batch, device=device)
            step = torch.arange(n, device=device).reshape((n,) + (1,) * len(batch))
            idx = torch.randperm(stored, device=device)[(start + step) % stored]
        else:
            idx = torch.randint(stored, (n,) + batch, device=device)
        idx = idx.reshape(idx.shape + (1,) * self.event_dims)
        return torch.gather(self.samples, 0, idx.expand((n,) + self.samples.shape[1:])).reshape(
            shape
        )

    def log_prob(self, value: Tensor) -> Tensor:
        raise NotImplementedError(
            "Empirical draws have no density; score them with crps, energy_score or "
            "variogram_score, or fit a density first"
        )

    def _univariate(self, what: str) -> None:
        if self.event_dims:
            raise NotImplementedError(f"{what} is defined for event_dims=0 only")

    def _ordered(self) -> Tensor:
        """The draws of each row from the smallest to the largest, ``[*batch, S]``, NaN last. It
        keeps them where no gradient is asked for, as a quantile of a mixture asks many times."""

        def ordered() -> Tensor:
            return self.samples.movedim(0, -1).contiguous().sort(dim=-1).values

        if traced() or self.samples.requires_grad and torch.is_grad_enabled():
            return ordered()
        if "_order" not in vars(self):
            with torch.inference_mode(False), torch.no_grad():  # to use it also outside of the mode
                self._order = ordered()
        return self._order

    def _by_row(self, value: Tensor) -> tuple[Tensor, Tensor, torch.Size]:
        """The sorted draws and ``value [*S, *batch]`` as ``[*batch, M]``, the layout in which the
        points of a row share its draws, and the shape of the output."""
        self._univariate("cdf")
        with torch.no_grad():
            ordered, batch = self._ordered().detach(), self.batch_shape
        value = as_like(value, ordered)
        shape = torch.broadcast_shapes(value.shape, batch)
        if shape[len(shape) - len(batch) :] != batch:  # the points widen a batch axis of 1
            ordered, batch = ordered.expand(shape + ordered.shape[-1:]).contiguous(), shape
        points = draws_first(value.detach().expand(shape), batch).movedim(0, -1).contiguous()
        return ordered, points, shape

    def _share(self, value: Tensor, right: bool) -> Tensor:
        """Share of the draws below ``value``, with those equal to it if ``right``."""
        ordered, points, shape = self._by_row(value)
        share = torch.searchsorted(ordered, points, right=right).to(ordered) / self.n_samples
        share = share.masked_fill(ordered[..., -1:].isnan() | points.isnan(), torch.nan)
        return share.movedim(-1, 0).reshape(shape)

    def _log_tail(self, x: Tensor, upper: bool, before: bool = False) -> Tensor:
        share = self._share(x, right=not before)
        return (1.0 - share if upper else share).log()

    def _nearest(self, x: Tensor, masses: int) -> Tensor:
        """The draw closest to ``x`` for ``masses`` of 2. None is a value with a probability."""
        if masses < 2:
            return torch.full_like(x, math.nan) if masses else x
        ordered, points, shape = self._by_row(x)
        k = torch.searchsorted(ordered, points)
        ordered = self._ordered().expand_as(ordered)  # with the slopes of the draws
        a, b = (ordered.gather(-1, at.clamp(0, self.n_samples - 1)) for at in (k - 1, k))
        return torch.where(points - a < b - points, a, b).movedim(-1, 0).reshape(shape)

    def cdf(self, value: Tensor) -> Tensor:
        return self._share(value, right=True)

    def _cdf_ends(self, value: Tensor, wide: bool) -> tuple[Tensor, Tensor]:
        """``P(Y < y)`` and ``P(Y <= y)``, which differ where ``y`` is one of the draws."""
        return self._share(value, right=False), self._share(value, right=True)

    def icdf(self, value: Tensor) -> Tensor:
        self._univariate("icdf")
        value = as_like(value, self.samples)
        return self._at(value * (self.n_samples + 1) - 1.0)

    def _at(self, rank: Tensor) -> Tensor:
        """The draw with ``rank`` draws of its row below it; for a fraction, between two."""
        ordered, last = self._ordered(), self.n_samples - 1
        rank = rank.expand(torch.broadcast_shapes(rank.shape, self.batch_shape)).clamp(0, last)
        ordered, low = ordered.expand(rank.shape + (self.n_samples,)), rank.floor()
        k = low.long()
        below = ordered.gather(-1, k.unsqueeze(-1)).squeeze(-1)
        above = ordered.gather(-1, (k + 1).clamp(max=last).unsqueeze(-1)).squeeze(-1)
        return between(below, above, rank - low)


Draws = Sequence[tuple[Tensor, Tensor]]


def weighted_draws(d: Any) -> Draws | None:
    """The draws ``[S, *batch]`` of an :class:`Empirical`, or of each component of a mixture of
    such, also behind limits, new weights or a map of the values, and the probability of each draw.
    ``None`` for any other distribution."""
    if d.event_shape:
        return None
    if type(d) is Empirical:
        p = torch.full_like(d.samples, 1.0 / d.n_samples)
        return [(d.samples, p.masked_fill(d.samples.isnan().any(0), math.nan))]
    if is_a(d, MixtureSameFamily):
        found, w = weighted_draws(d.component_distribution), cast(Any, d).mixture_distribution.probs
        parts = range(w.shape[-1])
        return found and [(x[..., k], p[..., k] * w[..., k]) for x, p in found for k in parts]
    if hasattr(d, "components"):
        out: list[tuple[Tensor, Tensor]] = []
        for k, c in enumerate(d.components):
            if (found := weighted_draws(c)) is None:
                return None
            out += [(x, p * d.probs[..., k]) for x, p in found]
        return out
    image = _is_transformed(d)
    if not (image or hasattr(d, "_on_draws")):
        return None
    if (found := weighted_draws(d.base_dist if image else d.base)) is None:
        return None
    if image:
        return [(_push(d, x), p) for x, p in found]
    found = [d._on_draws(x, p) for x, p in found]
    total = torch.stack([p.sum(0) for _, p in found]).sum(0)
    return [(x, p / total) for x, p in found]


def together(draws: Draws) -> tuple[Tensor, Tensor]:
    """The :func:`weighted_draws` of all components, and the probability of each."""
    x, p = (torch.cat(t) for t in zip(*draws, strict=True))
    return x, p


def at_levels(x: Tensor, p: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    r"""Draws ``x [S, *batch]`` with the probabilities ``p`` in order, ``[*batch, S]``, their levels
    and probabilities.

    The rule is that of :class:`Empirical`: :math:`k / (S + 1)` for equal weights. A draw without
    weight, as one beyond a limit, goes to the place of the one before it, or of the first."""
    x, order = x.movedim(0, -1).sort(-1)
    p = p.movedim(0, -1).gather(-1, order)
    size = 1.0 / p.square().sum(-1, keepdim=True)
    level = ((p.cumsum(-1) - 0.5 * p) * size + 0.5) / (size + 1.0)
    k = torch.where(p > 0.0, torch.arange(p.shape[-1], device=p.device), -1).cummax(-1).values
    k = torch.where(k < 0, (p > 0.0).long().argmax(-1, keepdim=True), k)
    return x.gather(-1, k) + 0.0 * size, level.gather(-1, k), p


def draws_quantile(draws: Draws, q: Tensor) -> Tensor:
    """The quantiles ``q [*S, *batch]`` of the :func:`weighted_draws`: linear between the draws,
    each at its level, and the outer draws beyond theirs."""
    x, level, _ = at_levels(*together(draws))
    batch = x.shape[:-1]
    shape = torch.broadcast_shapes(q.shape, batch)
    q = draws_first(q.to(x).expand(shape), batch).movedim(0, -1)
    return interp(q, level, x).movedim(-1, 0).reshape(shape)


def some_draws(draws: Draws, shape: torch.Size) -> Tensor:
    """Random ones ``[*S, *batch]`` of the :func:`weighted_draws`."""
    x, p = together(draws)
    batch = torch.Size(x.shape[1:])
    x, upto = x.movedim(0, -1), p.cumsum(0).movedim(0, -1)
    u = draws_first(torch.rand(shape, dtype=x.dtype, device=x.device), batch)
    k = torch.searchsorted(
        (upto / upto[..., -1:]).contiguous(), u.movedim(0, -1).contiguous(), right=True
    )
    out = x.gather(-1, k.clamp(max=x.shape[-1] - 1)).masked_fill(upto[..., -1:].isnan(), math.nan)
    return out.movedim(-1, 0).reshape(shape)


def _half_apart(x: Tensor, p: Tensor, squares: bool) -> Tensor:
    """``sum_ij p_i p_j |x_i - x_j| / 2``, or that of the ``squares`` of the differences."""
    total = p.sum(0)
    x = x - (p * x).sum(0) / (total + (total == 0.0))
    if squares:
        return total * (p * x.square()).sum(0)
    x, order = x.sort(0)
    p = p.gather(0, order)
    return (p * (2.0 * p.cumsum(0) - p - total) * x).sum(0)


def half_apart(draws: Draws, squares: bool = False) -> tuple[Tensor, Tensor]:
    """Half the mean distance, or squared distance, of two independent ones of the
    :func:`weighted_draws`, without a bias, and its value with the pairs of a draw with itself."""
    each = [_half_apart(x, p, squares) for x, p in draws]
    plain = each[0] if len(each) == 1 else _half_apart(*together(draws), squares)
    fair = plain
    for (_, p), part in zip(draws, each, strict=True):  # these stand for two of one component
        others = 2.0 * (p * (p.cumsum(0) - p)).sum(0)  # sum_ij p_i p_j without them
        fair = fair + part * p.square().sum(0) / (others + (others == 0.0))
    return fair, plain


class _LinearCDF(Distribution):
    """A CDF through knots, linear between them, with exponential tails where it has mass
    beyond them. The parent of :class:`QuantileDistribution` and :class:`Histogram`."""

    arg_constraints: dict = {}
    __repr__ = shown
    support = constraints.real
    has_rsample = True

    _x: Tensor  # knots of the density, [K] (shared by every row) or [*batch, K]
    _f: Tensor  # CDF at the knots, same shapes
    _mass: Tensor  # probability between neighbouring knots, [K - 1] or [*batch, K - 1]
    _tails: tuple[Tensor, Tensor] | None = None  # scales [*batch] of the two tails

    def _points(self, value: Tensor) -> tuple[Self, Tensor, torch.Size]:
        """``value [*S, *batch]`` as ``[*batch, M]``, the layout in which the points of a
        row share its knots, with this distribution and the output shape."""
        value = as_like(value, self._x)
        batch = self.batch_shape
        shape = torch.broadcast_shapes(value.shape, batch)
        dist = self
        if shape[len(shape) - len(batch) :] != batch:  # the points widen a batch axis of 1
            dist, batch = cast(Self, self.expand(shape)), shape
        return dist, draws_first(value.expand(shape), batch).movedim(0, -1), shape

    def _search(self, knots: Tensor, points: Tensor, right: bool) -> Tensor:
        """Number of ``knots`` below each point (or equal to it, if ``right``)."""
        if knots.dim() > 1:
            knots = knots.expand(points.shape[:-1] + knots.shape[-1:])
        knots, points = knots.detach().contiguous(), points.detach().contiguous()
        return torch.searchsorted(knots, points, right=right)

    def _take(self, t: Tensor, idx: Tensor) -> Tensor:
        if t.dim() == 1:
            return t[idx]
        return torch.gather(t.expand(idx.shape[:-1] + t.shape[-1:]), -1, idx)

    def _join(
        self, k: Tensor, inside: Tensor, left: Tensor, right: Tensor, shape: torch.Size
    ) -> Tensor:
        """``left`` before the first knot, ``right`` after the last, ``inside`` between."""
        out = torch.where(k == 0, left, torch.where(k == self._x.shape[-1], right, inside))
        return out.movedim(-1, 0).reshape(shape)

    @property
    def _q(self) -> Tensor:
        """Knots of the CDF, which may be equal: the values where it reaches ``_f``."""
        return self._x

    def _tail_terms(self, knots: Tensor) -> tuple[Tensor, ...]:
        """Outer knots, mass beyond each and tail scales, ``[*batch, 1]``."""
        assert self._tails is not None
        left, right = (t.unsqueeze(-1) for t in self._tails)
        return (
            *(knots[..., :1], self._f[..., :1], left),
            *(knots[..., -1:], 1.0 - self._f[..., -1:], right),
        )

    def cdf(self, value: Tensor) -> Tensor:
        return self._upto(value)

    def _upto(self, value: Tensor, before: bool = False) -> Tensor:
        """``P(Y <= y)``, or ``P(Y < y)`` if ``before``."""
        d, y, shape = self._points(value)
        k = d._search(d._q, y, right=True)
        seg = (k - 1).clamp(0, d._mass.shape[-1] - 1)
        a, b = d._take(d._q, seg), d._take(d._q, seg + 1)
        fa, fb = d._take(d._f, seg), d._take(d._f, seg + 1)
        width = (b - a).masked_fill(a == b, 1.0)  # equal only where a tail follows
        inside = fa + (fb - fa) * clip((y - a) / width, 0.0, 1.0)
        if d._tails is None:
            return inside.movedim(-1, 0).reshape(shape)
        x0, m0, b0, x1, m1, b1 = d._tail_terms(d._q)
        left = m0 * torch.exp(clip((y - x0) / b0, high=0.0))
        right = 1.0 - m1 * torch.exp(clip((x1 - y) / b1, high=0.0))
        return self._join(k, inside, left, right, shape)

    def icdf(self, value: Tensor) -> Tensor:
        d, u, shape = self._points(value)
        k = d._search(d._f, u, right=False)  # a flat stretch gives its left end
        seg = (k - 1).clamp(0, d._mass.shape[-1] - 1)
        a, b = d._take(d._q, seg), d._take(d._q, seg + 1)
        fa, fb = d._take(d._f, seg), d._take(d._f, seg + 1)
        gap = (fb - fa).masked_fill(fa == fb, 1.0)
        inside = torch.lerp(a, b, clip((u - fa) / gap, 0.0, 1.0))
        if d._tails is None:
            return inside.movedim(-1, 0).reshape(shape)
        x0, m0, b0, x1, m1, b1 = d._tail_terms(d._q)
        left = x0 + b0 * torch.log(clip(u / m0, high=1.0))
        right = x1 - b1 * torch.log(clip((1.0 - u) / m1, high=1.0))
        return self._join(k, inside, left, right, shape)

    def _log_tail(self, x: Tensor, upper: bool, before: bool = False) -> Tensor:
        """``log F(x)``, or ``log(1 - F(x))`` if ``upper``, exact in the exponential tails."""
        c = self._upto(x, before)
        info = torch.finfo(c.dtype)
        # 1 - c is a multiple of eps / 2: 0 only says that it is smaller.
        out = ((1.0 - c).clamp_min(info.eps / 2) if upper else c.clamp_min(info.tiny)).log()
        if self._tails is None:
            beyond = x >= self._x[..., -1] if upper else x <= self._x[..., 0]
            return torch.where(beyond, -math.inf, out)
        x0, m0, b0, x1, m1, b1 = (t.squeeze(-1) for t in self._tail_terms(self._q))
        if upper:
            return torch.where(x > x1, m1.log() + (x1 - x) / b1, out)
        return torch.where(x < x0, m0.log() + (x - x0) / b0, out)

    def _tail_quantile(self, q: Tensor, upper: Tensor) -> Tensor:
        """``F^{-1}(q)``, and ``F^{-1}(1 - q)`` where ``upper``, for levels near 1 too."""
        q = as_like(q, self._x)
        below_one = 1.0 - torch.finfo(q.dtype).eps / 2
        x = self.icdf(torch.where(upper, 1.0 - q, q).clamp(max=below_one))
        if self._tails is None:
            return x
        _, _, _, x1, m1, b1 = (t.squeeze(-1) for t in self._tail_terms(self._q))
        return torch.where(upper & (q < m1), x1 - b1 * (q / m1).log(), x)

    def log_prob(self, value: Tensor) -> Tensor:
        d, y, shape = self._points(value)
        k = d._search(d._x, y, right=True) - (y == d._x[..., -1:]).long()  # both ends are inside
        seg = (k - 1).clamp(0, d._mass.shape[-1] - 1)
        width = d._take(d._x, seg + 1) - d._take(d._x, seg)
        density = d._take(d._mass, seg) / width
        # A bin whose probability underflows to 0 passes no gradient: 1 / 0 would become NaN
        # as soon as the density is averaged with others.
        empty = density == 0
        inside = density.masked_fill(empty, 1.0).log().masked_fill(empty, -math.inf)
        if d._tails is None:
            outside = torch.where(y.isnan(), y, -math.inf)
            return self._join(k, inside, outside, outside, shape)
        x0, m0, b0, x1, m1, b1 = d._tail_terms(d._x)
        left = (m0 / b0).log() + clip((y - x0) / b0, high=0.0)
        right = (m1 / b1).log() + clip((x1 - y) / b1, high=0.0)
        return self._join(k, inside, left, right, shape)

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        u = torch.rand(shape, dtype=self._x.dtype, device=self._x.device)
        if self._tails is not None:  # 0 and 1 are at infinity
            info = torch.finfo(u.dtype)
            u = u.clamp(info.tiny, 1.0 - info.eps)
        return self.icdf(u)

    def _moments(self) -> tuple[Tensor, Tensor, Tensor]:
        """Mean and second moment about the middle of the mass between the knots, and that value.
        Knots far from a narrow distribution would cost the digits of its spread about any other.
        """
        middle = 0.5 * (self._x[..., :-1] + self._x[..., 1:])
        total = self._mass.sum(-1, keepdim=True)
        centre = ((self._mass * middle).sum(-1, keepdim=True) / total).detach()
        x = self._x - centre
        a, b = x[..., :-1], x[..., 1:]
        first = (self._mass * (a + b) / 2.0).sum(-1)
        second = (self._mass * (a * a + a * b + b * b) / 3.0).sum(-1)
        if self._tails is not None:
            _, m0, b0, _, m1, b1 = (t.squeeze(-1) for t in self._tail_terms(self._x))
            x0, x1 = x[..., 0], x[..., -1]
            first = first + m0 * (x0 - b0) + m1 * (x1 + b1)
            second = second + m0 * ((x0 - b0).square() + b0.square())
            second = second + m1 * ((x1 + b1).square() + b1.square())
        return first, second, centre.squeeze(-1)

    @property
    def mean(self) -> Tensor:
        first, _, centre = self._moments()
        return first + centre

    @property
    def variance(self) -> Tensor:
        first, second, _ = self._moments()
        return (second - first.square()).clamp_min(0.0)


def _least_gap(v: Tensor) -> Tensor:
    """The smallest step ``[*, 1]`` of a CDF between the sorted quantiles ``v``: ``1e-6`` of their
    spread, and at least two ulps."""
    size, spread = v.detach().abs().amax(dim=-1, keepdim=True), (v[..., -1:] - v[..., :1]).detach()
    size = torch.where(size > 0, size, 1.0)
    gap = 1e-6 * torch.where(spread > 0, spread, size)
    return torch.maximum(gap, 2.0 * torch.finfo(v.dtype).eps * size)


def _separated(v: Tensor) -> Tensor:
    r"""The sorted values ``v`` with ties moved apart around their middle.

    With :math:`\delta` from :func:`_least_gap` and :math:`u_k = v_k - k \delta`, the result is
    :math:`\tfrac12 (\max_{j \le k} u_j + \min_{j \ge k} u_j) + k \delta`: the values themselves
    where neighbours are at least :math:`\delta` apart.
    """
    gap = _least_gap(v)
    if not traced() and not bool((v.diff(dim=-1) < gap).any()):
        return v
    step = torch.arange(v.shape[-1], device=v.device, dtype=v.dtype) * gap
    u = v - step
    low, high = -torch.cummax(-u.flip(-1), dim=-1).values.flip(-1), torch.cummax(u, dim=-1).values
    return 0.5 * (low + high) + step


class QuantileDistribution(_LinearCDF):
    r"""Distribution given by quantiles: a CDF linear between them, with exponential tails.

    Args:
        levels: Strictly increasing quantile levels in ``(0, 1)``, shape ``[Q]``
            (shared by every row) or ``[..., Q]``, with ``Q >= 2``.
        values: Quantiles, shape ``[..., Q]`` (the level axis last). They are
            sorted along that axis, so crossed quantiles become valid (Chernozhukov
            et al. 2010). Equal ones, as of an amount that is often zero, are a point mass, all of
            which ``cdf`` counts at their value; the density there is that of a peak whose width is
            ``1e-6`` of the spread.

    With levels :math:`\tau_1 < \dots < \tau_Q` and values :math:`q_1 < \dots < q_Q`, the
    CDF interpolates linearly inside and

    .. math::
        F(y) = \tau_1\, e^{(y - q_1)/b_1} \quad (y < q_1), \qquad
        1 - F(y) = (1 - \tau_Q)\, e^{-(y - q_Q)/b_Q} \quad (y > q_Q),

    so the density is positive everywhere. Each tail scale is the least-squares fit of
    :math:`\log(\tau_k / \tau_1) = (q_k - q_1) / b_1` over the outer
    :math:`\max(2, Q / 50)` quantiles, and symmetrically on the right (the tails of TabICL,
    Qu et al. 2025). It is at least half the scale :math:`\hat\sigma\, \tau_1 /
    \varphi(\Phi^{-1}(\tau_1))` of a Gaussian tail with the interquartile range of the
    prediction, so two outer quantiles that nearly coincide do not end the density there.
    The CRPS (:func:`torchregress.metrics.crps`), mean and variance are exact.

    Two other predictions become quantile distributions in one line. Draws ``[S, ...]`` get a
    density as ``QuantileDistribution(levels, draws.quantile(levels, 0).movedim(0, -1))``,
    with a few dozen levels at most (about :math:`2 \sqrt S`: fewer draws per gap make the
    density noisy). A :class:`Histogram` ``h`` gets tails in place of its two outer bins as
    ``QuantileDistribution(h.cdf_knots[..., 1:-1], h.edges[..., 1:-1])``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import QuantileDistribution
        >>> levels = torch.tensor([0.25, 0.5, 0.75])
        >>> d = QuantileDistribution(levels, torch.tensor([[-1.0, 0.0, 1.0]]))
        >>> d.cdf(torch.tensor([0.5])), d.icdf(torch.tensor([0.5]))
        (tensor([0.6250]), tensor([0.]))
        >>> d.log_prob(torch.tensor([10.0])).isfinite()  # beyond the outer quantiles
        tensor([True])
    """

    def __init__(
        self,
        levels: ArrayLike,
        values: ArrayLike,
        validate_args: bool | None = None,
    ) -> None:
        values = not_half(_floating(values))
        levels = as_like(levels, values)
        if levels.dim() < 1 or levels.shape[-1] < 2:
            raise ValueError("levels needs at least two entries on its last axis")
        if values.dim() < 1 or values.shape[-1] != levels.shape[-1]:
            raise ValueError(
                f"values needs one quantile per level ({levels.shape[-1]}) on its last axis, "
                f"got shape {tuple(values.shape)}"
            )
        if _validating(validate_args):
            inside = ((levels > 0) & (levels < 1)).all()
            if not bool(inside & (levels.diff(dim=-1) > 0).all()):
                some = levels.flatten()[:9].tolist()
                raise ValueError(f"levels must be strictly increasing inside (0, 1), got {some}")
        batch_shape = torch.broadcast_shapes(values.shape[:-1], levels.shape[:-1])
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)
        self.levels = levels
        self.values = values.expand(batch_shape + values.shape[-1:]).sort(dim=-1).values
        self._x, self._f, self._mass = _separated(self.values), levels, levels.diff(dim=-1)
        self._tails = self._tail_scales()

    def _tail_scales(self) -> tuple[Tensor, Tensor]:
        q, tau = self._x, self.levels
        m = max(2, round(q.shape[-1] / 50))

        def fit(x: Tensor, mass: Tensor) -> Tensor:
            """Scale through the outer knot: ``x`` and ``mass`` start there."""
            log_ratio = (mass[..., 1:] / mass[..., :1]).log()
            slope = (x[..., 1:] - x[..., :1]).abs() * log_ratio
            return slope.sum(-1) / log_ratio.square().sum(-1)

        left = fit(q[..., :m], tau[..., :m])
        right = fit(q[..., -m:].flip(-1), 1.0 - tau[..., -m:].flip(-1))
        self._tails = (left, right)
        quarter = torch.full(self.batch_shape, 0.25, dtype=q.dtype, device=q.device)
        half_sigma = 0.5 * (self.icdf(1.0 - quarter) - self.icdf(quarter)) / 1.3489795
        # F / f of a standard normal where it has the mass of the tail beyond it.
        outer = torch.stack([tau[..., 0], 1.0 - tau[..., -1]])
        ratio = outer * math.sqrt(2.0 * math.pi) * (0.5 * normal_icdf(outer).square()).exp()
        return torch.maximum(left, half_sigma * ratio[0]), torch.maximum(
            right, half_sigma * ratio[1]
        )

    @property
    def _q(self) -> Tensor:
        return self.values

    @property
    def _jumps(self) -> bool:
        return self._x is not self.values

    def _around(self, value: Tensor) -> tuple[Tensor, ...]:
        """The levels of the first and the last quantile equal to ``y``, whether there are several,
        and whether ``y`` lies beyond quantiles that are all equal up to an end, so that the tail
        has no width and nothing is known there."""
        d, y, shape = self._points(value)
        first, after = (d._search(d.values, y, right=side) for side in (False, True))
        size = d.values.shape[-1]
        low, high = torch.minimum(first, after - 1), torch.maximum(first, after - 1)
        assert d._tails is not None
        left, right = (t.unsqueeze(-1) <= size * _least_gap(d.values) for t in d._tails)
        out = (
            torch.where(low < 0, 0.0, d._take(d.levels, low.clamp(min=0))),
            torch.where(high == size, 1.0, d._take(d.levels, high.clamp(max=size - 1))),
            after - first > 1,
            ((low < 0) & left) | ((high == size) & right),
        )
        return tuple(t.movedim(-1, 0).reshape(shape) for t in out)

    def _upto(self, value: Tensor, before: bool = False) -> Tensor:
        c = super()._upto(value)
        if not self._jumps:
            return c
        low, high, several, _ = self._around(value)
        return torch.where(several, low if before else high, c)

    def _cdf_ends(self, value: Tensor, wide: bool) -> tuple[Tensor, Tensor]:
        """``P(Y < y)`` and ``P(Y <= y)``: the value of several quantiles is a point mass."""
        c = super()._upto(value)
        if not self._jumps:
            return c, c
        low, high, several, unknown = self._around(value)
        apart = several | unknown if wide else several
        return torch.where(apart, low, c), torch.where(apart, high, c)

    def _nearest(self, x: Tensor, masses: int) -> Tensor:
        """The quantile closest to ``x`` for ``masses`` of 2, or NaN if it is a single one."""
        if masses < 2 or not self._jumps:
            return torch.full_like(x, math.nan) if masses else x
        d, x, shape = self._points(x)
        k, last = d._search(d.values, x, right=False), d.values.shape[-1] - 1
        a, b = (d._take(d.values, at.clamp(0, last)) for at in (k - 1, k))
        near = torch.where(x - a < b - x, a, b)
        first, after = (d._search(d.values, near, right=side) for side in (False, True))
        near = torch.where(after - first > 1, near, math.nan)
        return near.movedim(-1, 0).reshape(shape)

    def expand(
        self, batch_shape: _size, _instance: Distribution | None = None
    ) -> QuantileDistribution:
        batch_shape = torch.Size(batch_shape)
        levels = self.levels
        if levels.dim() > 1:
            levels = levels.expand(batch_shape + levels.shape[-1:])
        values = self.values.expand(batch_shape + self.values.shape[-1:])
        return QuantileDistribution(levels, values, validate_args=False)


class Histogram(_LinearCDF):
    r"""Distribution with a density that is constant in each bin.

    .. math::
        f(y) = \frac{p_k}{e_{k+1} - e_k} \quad \text{for } e_k \le y < e_{k+1}

    Args:
        edges: Strictly increasing bin edges, shape ``[K + 1]`` (shared by every
            row) or ``[..., K + 1]``.
        probs: Non-negative bin masses, shape ``[..., K]``. Each row is divided
            by its sum, so unnormalised counts are fine.

    The mass of each bin is spread uniformly over it, so the CDF is linear
    between edges and the support is ``[edges[0], edges[-1]]``. CRPS
    (:func:`torchregress.metrics.crps`) and the highest-density level
    (:func:`torchregress.metrics.hpd_level`) are exact.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Histogram
        >>> d = Histogram(torch.tensor([0.0, 1.0, 2.0]), torch.tensor([[1.0, 3.0]]))
        >>> d.cdf(torch.tensor([1.5])), d.mean
        (tensor([0.6250]), tensor([1.2500]))
    """

    def __init__(
        self,
        edges: ArrayLike,
        probs: ArrayLike,
        validate_args: bool | None = None,
    ) -> None:
        probs = not_half(_floating(probs))
        edges = as_like(edges, probs)
        if probs.dim() < 1 or edges.dim() < 1 or edges.shape[-1] != probs.shape[-1] + 1:
            raise ValueError(
                f"edges must have one more entry than probs on the last axis, got "
                f"{tuple(edges.shape)} and {tuple(probs.shape)}"
            )
        total = probs.sum(-1, keepdim=True)
        if _validating(validate_args):
            if not bool((edges.diff(dim=-1) > 0).all()):
                raise ValueError("edges must be strictly increasing")
            if bool((probs < 0).any()):
                raise ValueError("probs must be non-negative")
            if bool((total <= 0).any()):
                raise ValueError("every row of probs needs positive mass")
        batch_shape = torch.broadcast_shapes(probs.shape[:-1], edges.shape[:-1])
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)
        self.edges = edges
        self.probs = probs / total
        zero = self.probs.new_zeros(self.probs.shape[:-1] + (1,))
        knots = torch.cat([zero, self.probs.cumsum(-1)], dim=-1)
        self.cdf_knots = knots - (knots - 1.0).clamp_min(0.0).detach()  # rounding: the slope stays
        self._x, self._f, self._mass = edges, self.cdf_knots, self.probs

    def expand(self, batch_shape: _size, _instance: Distribution | None = None) -> Histogram:
        batch_shape = torch.Size(batch_shape)
        edges = self.edges
        if edges.dim() > 1:
            edges = edges.expand(batch_shape + edges.shape[-1:])
        probs = self.probs.expand(batch_shape + self.probs.shape[-1:])
        return Histogram(edges, probs, validate_args=False)

    @constraints.dependent_property(is_discrete=False, event_dim=0)
    def support(self) -> constraints.Constraint:
        return constraints.interval(self.edges[..., 0], self.edges[..., -1])

    @property
    def widths(self) -> Tensor:
        return self.edges.diff(dim=-1)

    @property
    def density(self) -> Tensor:
        """Density in each bin, shape ``[..., K]``."""
        return self.probs / self.widths.clamp_min(torch.finfo(self.probs.dtype).tiny)
