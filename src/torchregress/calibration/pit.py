"""Recalibration of whole predictive distributions through their PIT values."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Distribution, Independent

from .._predictions import target_like
from .._rows import mark, not_fitted, records_fit, row_keys
from .._state import _Saved
from ..distributions._draws import MARGINALS, kept_draws
from ..distributions._recalibrated import Recalibrated, RecalibratedJoint, _Spline, range_map
from ..distributions._support import density, is_a
from ..distributions._univariate import _score_ends
from ..distributions.empirical import (
    Empirical,
    QuantileDistribution,
    _least_gap,
    at_levels,
    together,
    weighted_draws,
)
from ..distributions.masking import fill_masked
from ..distributions.operators import _has_density, _per_target
from ..distributions.pytree import _reference_tensor
from ..utils.numerics import full_precision, row_blocks, to_f64, traced, work_dtype
from ..utils.validation import as_dist, refuse_missing

__all__ = ["BinnedPITCalibrator", "PITCalibrator"]

_Knots = int | Literal["all"] | None


def _univariate(
    dist: Distribution, n_samples: int, who: str
) -> tuple[Distribution, Tensor | None, Tensor | None]:
    """The marginals of ``dist`` as one univariate distribution. Where those have no density in
    closed form, also draws ``[S, rows, *event]`` of it, and their probabilities ``[S, rows]`` if
    they are not all equal."""
    if len(as_dist(dist, who).event_shape) > 1:
        raise TypeError(
            f"{who} recalibrates one target or a vector of targets, not an event of shape "
            f"{tuple(dist.event_shape)}. Elements on batch axes share one map: pass "
            "dist.base_dist of an Independent distribution"
        )
    p = None
    with MARGINALS.of(n_samples):
        base = _per_target(dist)
        if isinstance(base, Empirical):
            draws = base.samples
        elif _has_density(base):
            return base, None, None
        elif found := weighted_draws(base):
            draws, p = together(found)
        else:  # a mixture with draws in it
            draws = kept_draws(dist)
    event = tuple(dist.event_shape)
    draws = draws.reshape((len(draws), -1, *event))
    return base, draws, None if p is None else p.reshape(draws.shape)


class _Smoothed(QuantileDistribution):
    """The law whose quantiles at the levels ``k / (S + 1)`` are the sorted ``draws [S, ...]``: a
    target that is one more draw falls between any two neighbours equally often. The scale of a
    tail is the mean excess of the :math:`\\sqrt S` outer draws. Draws with the probabilities
    ``p [S, ...]`` have the levels of :func:`at_levels`."""

    def __init__(self, draws: Tensor, p: Tensor | None = None) -> None:
        draws = draws.to(work_dtype(draws.device))
        if p is None:
            s = len(draws)
            levels = torch.arange(1, s + 1, dtype=draws.dtype, device=draws.device) / (s + 1)
            values, self._p = draws.movedim(0, -1), None
        else:
            values, levels, self._p = at_levels(draws, p.to(draws))
        super().__init__(levels, values, validate_args=False)

    def _tail_scales(self) -> tuple[Tensor, Tensor]:
        def excess(x: Tensor, p: Tensor | None) -> Tensor:
            """The mean distance of the first draws from the next one."""
            if p is None:
                n = round(math.sqrt(x.shape[-1]))
                return (x[..., n:][..., :1] - x[..., :n]).abs().mean(-1)
            outer = p.cumsum(-1) <= p.square().sum(-1, keepdim=True).sqrt()
            after = outer.sum(-1, keepdim=True).clamp(max=x.shape[-1] - 1)
            p = p * outer
            return (p * (x.gather(-1, after) - x).abs()).sum(-1) / p.sum(-1)

        x, p = self._x, self._p
        return excess(x, p), excess(x.flip(-1), p if p is None else p.flip(-1))

    def settled(self, x: Tensor) -> Tensor:
        """``x [S, ...]`` on the value of several draws where rounding keeps it off."""
        x, v = x.movedim(0, -1).contiguous(), self.values.contiguous()
        gap = _least_gap(v)
        near = v.gather(-1, torch.searchsorted(v, x - gap).clamp(max=v.shape[-1] - 1))
        first, after = (torch.searchsorted(v, near, right=side) for side in (False, True))
        among = (after - first > 1) & ((near - x).abs() <= gap)
        return torch.where(among, near, x).movedim(-1, 0)


def _whole(draws: Tensor) -> Tensor:
    """Which elements of ``draws [S, ...]`` have draws of counts, which stay counts."""
    return (draws == draws.round()).all(0)


def _smooth_rows(
    draws: Tensor, p: Tensor | None, n: int = 1
) -> Iterator[tuple[slice, _Smoothed, Tensor]]:
    """By blocks of the rows of ``draws [S, rows, *event]``, for work on ``n`` values of each: the
    smooth law through the draws of a row, and whether they are counts."""
    for b in row_blocks(draws.shape[1], max(n, len(draws)) * draws[:1, :1].numel()):
        law = _Smoothed(draws[:, b], None if p is None else p[:, b])
        yield b, law, _whole(law.values.movedim(-1, 0))


@torch.no_grad()
def _fit_maps(
    dist: Distribution,
    y: Tensor,
    cell: Tensor,
    n_cells: int,
    n_knots: Any,
    n_samples: int,
    who: str,
) -> tuple[_Spline, ...]:
    """One recalibration map per cell; ``cell`` says which one each element of ``y`` is in,
    and is negative for a missing element."""
    base, draws, p = _univariate(dist, n_samples, who)
    y = target_like(y, base.batch_shape, _reference_tensor(base).device, who)
    refuse_missing(who, "y", y, cell >= 0)
    y = fill_masked(base, y, cell >= 0)
    if draws is None:
        low, high = _score_ends(base, y, wide=True)
        lp, inside = density(base, y)
        possible = torch.isfinite(lp) & (torch.isfinite(high) | (low < high))
        possible = possible if inside is None else possible & inside
    else:
        rows, parts = y.reshape(draws.shape[1:]), []
        for b, law, whole in _smooth_rows(draws, p):
            low, high = _score_ends(law, rows[b], wide=True)
            before = torch.minimum(low, _score_ends(law, rows[b] - 1.0, wide=True)[1])
            parts.append((torch.where(whole, before, low), high))
        low, high = (torch.cat(ends).reshape(y.shape) for ends in zip(*parts, strict=True))
        possible = torch.isfinite(high) | (low < high)
    refuse_missing(who, "pred", high, cell >= 0)
    maps = []
    for c in range(n_cells):
        mine = cell == c
        ends, ok = torch.stack([low[mine], high[mine]]), possible[mine]
        if not bool(ok.any()):
            raise ValueError(f"{who}: no calibration target has a density under its prediction")
        # A target at or beyond an end of the prediction counts as the most extreme of the others.
        others = ends[:, ok].nan_to_num(0.0, 0.0, 0.0).aminmax()
        maps.append(range_map(*torch.where(ok, ends, ends.clamp(*others)), n_knots))
    return tuple(maps)


def _apply_maps(
    dist: Distribution, maps: tuple[_Spline, ...], cell: Tensor, n_samples: int, who: str
) -> Distribution:
    """``dist`` recalibrated, each element by the map of its cell."""
    base, draws, p = _univariate(dist, n_samples, who)
    if draws is None:
        new = Recalibrated(base, maps, cell)
        if not dist.event_shape:
            return new
        if is_a(dist, Independent):
            return Independent(new, 1, validate_args=False)
        return RecalibratedJoint(dist, new)
    n = len(draws) if p is None else n_samples
    cell = cell.expand(base.batch_shape).reshape(draws.shape[1:])
    out = draws.new_empty((n, *cell.shape))
    for b, law, whole in _smooth_rows(draws, p, n):
        k = torch.arange(1, n + 1, device=draws.device).reshape((-1,) + (1,) * cell.dim())
        levels = k.to(law.values).expand((n, *cell[b].shape)) / (n + 1)
        moved = law.settled(Recalibrated(law, maps, cell[b]).icdf(levels))
        moved = torch.where(whole, moved.round(), moved).to(out)
        if p is None:  # each draw goes to the new quantile at its level: the ranks stay
            moved = moved.scatter(0, draws[:, b].argsort(dim=0), moved)
        out[:, b] = moved
    shape = (n, *base.batch_shape)
    return Empirical(out.reshape(shape), 0, len(dist.event_shape), validate_args=False)


def _check_knots(n_knots: Any) -> None:
    if n_knots not in (None, "all") and not (isinstance(n_knots, int) and n_knots >= 2):
        raise ValueError(f"n_knots must be an integer >= 2, 'all' or None, got {n_knots!r}")


@dataclass(repr=False)
class PITCalibrator(_Saved):
    r"""Recalibrates each target of a prediction through its PIT values (Kuleshov et al. 2018).

    ``fit(pred, y)`` takes the probability integral transforms :math:`u_i = F(y_i \mid x_i)` of
    ``m`` held-out rows, sorted as :math:`u_{(1)} < \dots < u_{(m)}`, and builds a smooth
    increasing map :math:`G` of :math:`[0, 1]` through the points :math:`(u_{(k)}, k / (m + 1))`
    at :math:`K` ranks :math:`k`, from 1 to ``m``. Calling the fitted calibrator on a
    distribution returns the one with CDF :math:`G(F(y))`, whose PIT values are uniform on rows
    like the calibration rows.

    With several targets (an event of shape ``[d]``) each has its own map, and the dependence
    between targets, the copula of ``pred``, is unchanged:

    .. math::
        \log p'(y) = \log p(v) + \sum_j \log \frac{\partial v_j}{\partial y_j}, \qquad
        v_j = F_j^{-1}\bigl(G_j(F_j(y_j))\bigr).

    The elements of a distribution with scalar events share one map, whatever its batch shape.
    Stored PIT values are the targets of ``Uniform(0., 1.)``, and that law comes back with
    :math:`G` as its CDF. Store them in double precision: a ``float32`` CDF rounds the tails to 0
    and 1.
    A prediction whose marginals have no density in closed form (a normalizing flow, draws) is
    recalibrated through ``n_samples`` draws per row, or its own, and the result holds the
    moved draws: the ``k``-th smallest of ``S`` goes to the new quantile at the level
    :math:`k / (S + 1)`. Draws with weights, as in a mixture of
    :class:`~torchregress.distributions.Empirical` predictions, give ``n_samples`` of equal weight.

    **Counts, limits, exact zeros.** Where :math:`F` jumps at a target, its PIT is known only to
    lie between :math:`P(Y < y)` and :math:`P(Y \le y)`. :math:`G` then follows the
    maximum-likelihood distribution of levels known up to such ranges (Turnbull 1976). Values with
    a probability of their own keep their place and get a new probability,
    :math:`G(P(Y \le y)) - G(P(Y < y))`.

    **Finite-sample property.** If calibration and test rows are exchangeable, no earlier step
    was fitted on the calibration rows and :math:`F` is continuous, the rank of a test PIT among
    the calibration ones is uniform, so the recalibrated PIT :math:`V = G(F(Y \mid X))` of each
    target has

    .. math::
        P\bigl(V \le k / (m + 1)\bigr) = k / (m + 1) \quad \text{at each knot } k .

    With ``n_knots="all"`` that is calibration to within :math:`1 / (m + 1)` at every level. It
    holds on average over :math:`x`, for one target at a time: neither at a given :math:`x`
    (:class:`BinnedPITCalibrator` does it by cells) nor for the dependence between targets.

    **Knots.** :math:`G` is a monotone rational-quadratic spline between normal scores,
    :math:`\Phi^{-1}(u) \mapsto \Phi^{-1}(G(u))`, linear beyond the end knots. The scores
    :math:`\Phi^{-1}(k / (m + 1))` of its knots are evenly spaced, so the tails, where the ends of
    90 and 95% intervals lie, have knots too. With more knots it follows the calibration sample,
    noise included, and the density suffers: on predictions that were calibrated to begin with,
    the default costs 0.020, 0.006 and 0.003 nats per target at ``m`` = 300, 2000 and 8000, and a
    knot at every rank 0.45 nats at each of them.

    Args:
        n_knots: Number of knots :math:`K`. Default: about :math:`\sqrt m / 2`, between 10 and
            100. ``"all"`` puts one at every rank.
        n_samples: Draws per row of a prediction whose marginals have no closed form, or whose
            draws have weights.

    Attributes:
        maps_: One fitted map per target.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.calibration import PITCalibrator
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> y = 2.0 * torch.randn(2000)  # the model below is too narrow by half
        >>> cal = PITCalibrator().fit(Normal(torch.zeros(2000), 1.0), y)
        >>> lo, hi = interval(cal(Normal(torch.zeros(1), 1.0)), alpha=0.1)
        >>> bool(abs(hi.item() - 1.645 * 2.0) < 0.3)  # the true 95 % quantile
        True

    References:
        Kuleshov, Fenner & Ermon (2018). Accurate Uncertainties for Deep Learning Using
        Calibrated Regression. *ICML*. https://arxiv.org/abs/1807.00263

        Vovk, Petej, Toccaceli, Gammerman, Ahlberg & Carlsson (2020). Conformal calibrators.
        *COPA*, PMLR 128, 84-99. https://proceedings.mlr.press/v128/vovk20a.html

        Gregory & Delbourgo (1982). Piecewise rational quadratic interpolation to monotonic
        data. *IMA Journal of Numerical Analysis* 2, 123-130.
        https://doi.org/10.1093/imanum/2.2.123

        Turnbull (1976). The empirical distribution function with arbitrarily grouped, censored
        and truncated data. *J. R. Stat. Soc. B* 38, 290-295.
        https://doi.org/10.1111/j.2517-6161.1976.tb01597.x
    """

    n_knots: _Knots = None
    n_samples: int = 1000

    def __post_init__(self) -> None:
        _check_knots(self.n_knots)
        self.maps_: tuple[_Spline, ...] = ()
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    @records_fit
    def fit(
        self,
        pred: Distribution,
        y: ArrayLike,
        mask: ArrayLike | None = None,
        *,
        rows: ArrayLike | None = None,
    ) -> PITCalibrator:
        """Fit the maps on held-out rows.

        Args:
            pred: Their predictions, any distribution with a CDF for each target.
            y: Their targets, ``batch_shape + event_shape``.
            mask: ``True`` for observed targets.
            rows: Integer ids of the rows, for the check that conformal predictors make.
        """
        who = "PITCalibrator.fit"
        shape = as_dist(pred, who).batch_shape + pred.event_shape
        y = target_like(y, shape, _reference_tensor(pred).device, who)
        cell = _target_index(pred, y.device).expand(shape)
        if mask is not None:
            seen = target_like(mask, shape, y.device, who).to(torch.bool)
            cell = torch.where(seen, cell, -1)
        n = math.prod(pred.event_shape)
        self.maps_ = _fit_maps(pred, y, cell, n, self.n_knots, self.n_samples, who)
        self._rows = row_keys(pred, y, rows)
        return self

    @full_precision
    def __call__(self, pred: Distribution) -> Distribution:
        """The recalibrated distribution, with CDF ``G(F(y))`` for each target."""
        who = "PITCalibrator"
        if not self.maps_:
            raise not_fitted(self)
        d = math.prod(as_dist(pred, who).event_shape)
        if d != len(self.maps_):
            raise ValueError(f"{who} was fitted on {len(self.maps_)} targets, not {d}")
        cell = _target_index(pred, _reference_tensor(pred).device)
        return mark(_apply_maps(pred, self.maps_, cell, self.n_samples, who), pred, self)


def _target_index(pred: Distribution, device: torch.device) -> Tensor:
    """The target that each element of the event is: ``[0, .., d - 1]``, or 0 without event."""
    return torch.arange(math.prod(pred.event_shape), device=device).reshape(pred.event_shape)


@dataclass(repr=False)
class BinnedPITCalibrator(_Saved):
    r"""Recalibrates through PIT values separately in bins of covariates.

    One map makes the PIT values uniform on average, and trades a region where the predictions
    are too wide against one where they are too narrow. This calibrator cuts the calibration
    rows at quantiles of the covariates and fits the map of :class:`PITCalibrator` in each cell
    :math:`c`. The calibrated CDF :math:`G_{c(x)}(F(y \mid x))` has PIT values that are uniform
    given the cell (the taxonomies of Vovk et al. 2005).
    ``fit(pred, y, x)`` and ``cal(pred, x)`` take one row ``[n]`` or ``[n, d]`` of covariates for
    each prediction of one target. They are functions of the inputs or of the prediction, such
    as its width, never of the target.

    Args:
        n_bins: Quantile bins of each covariate column, or a tuple with one number per column.
            The cells are their product.
        min_count: Fewest calibration rows in a cell; ``fit`` raises an error below it.
        nested: Take the quantiles of each column within the cells of the columns before it.
            Every cell then holds about as many rows, even with correlated covariates, for
            which a product grid leaves cells nearly empty.
        n_knots, n_samples: As in :class:`PITCalibrator`.

    Attributes:
        edges_: The inner edges ``[1, n_bins - 1]`` of the bins of each covariate column. With
            ``nested`` they have a row for each cell of the columns before it.
        maps_: One fitted map per cell.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.calibration import BinnedPITCalibrator
        >>> _ = torch.manual_seed(0)
        >>> width = torch.rand(5000) + 0.5  # the true scale; the model says 1
        >>> y = width * torch.randn(5000)
        >>> model = Normal(torch.zeros(5000), 1.0)
        >>> cal = BinnedPITCalibrator(n_bins=5).fit(model, y, width)
        >>> cal(model, width).stddev[:3], width[:3]
        (tensor([0.9922, 1.2267, 0.6102]), tensor([0.9963, 1.2682, 0.5885]))

    References:
        Vovk, Gammerman & Shafer (2005). *Algorithmic Learning in a Random World*, section 4.5.
        Springer.
    """

    n_bins: int | tuple[int, ...] = 5
    min_count: int = 100
    nested: bool = False
    n_knots: _Knots = None
    n_samples: int = 1000

    def __post_init__(self) -> None:
        _check_knots(self.n_knots)
        self.edges_: tuple[Tensor, ...] = ()
        self.maps_: tuple[_Spline, ...] = ()
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    @staticmethod
    def _columns(x: ArrayLike) -> Tensor:
        c = to_f64(x).detach()
        if c.ndim == 1:
            c = c[:, None]
        if c.ndim != 2:
            raise ValueError(f"x must be [n] or [n, d], got {tuple(c.shape)}")
        if not traced() and not torch.isfinite(c).all():
            raise ValueError("x must be finite")
        return c

    def cells(self, x: ArrayLike) -> Tensor:
        """Cell index of each row, in ``[0, prod(n_bins))``."""
        if not self.edges_:
            raise not_fitted(self, "fit(pred, y, x)")
        c = self._columns(x)
        if c.shape[1] != len(self.edges_):
            raise ValueError(f"fitted on {len(self.edges_)} columns of x, got {c.shape[1]}")
        cell = torch.zeros(c.shape[0], dtype=torch.long, device=c.device)
        for column, edges in zip(c.unbind(1), self.edges_, strict=True):
            cell = cell * (edges.shape[1] + 1) + self._column_bin(column, edges.to(c.device), cell)
        return cell

    def _column_bin(self, column: Tensor, edges: Tensor, parent: Tensor) -> Tensor:
        """Bin of each value, among ``edges [parent cells, bins - 1]``: one row of edges for
        each cell of the columns before it, or a single one for all (not ``nested``)."""
        own = edges[parent if self.nested else torch.zeros_like(parent)]
        return torch.searchsorted(own, column[:, None].contiguous(), right=True)[:, 0]

    @records_fit
    def fit(
        self,
        pred: Distribution,
        y: ArrayLike,
        x: ArrayLike,
        *,
        rows: ArrayLike | None = None,
    ) -> BinnedPITCalibrator:
        """Fit the cells and one map per cell on held-out rows.

        Args:
            pred: Their predictions, one target per row.
            y: Their targets.
            x: What the cells depend on, one row each: features, or the predicted spread.
            rows: Integer ids of the rows, for the check that conformal predictors make.
        """
        who = "BinnedPITCalibrator.fit"
        n = self._n_rows(pred, who)
        y = target_like(y, pred.batch_shape, _reference_tensor(pred).device, who)
        c = self._columns(x)
        if c.shape[0] != n:
            raise ValueError(f"{n} predictions but {c.shape[0]} rows of x")
        bins = (self.n_bins,) * c.shape[1] if isinstance(self.n_bins, int) else tuple(self.n_bins)
        if len(bins) != c.shape[1] or min(bins) < 1:
            raise ValueError(f"n_bins {self.n_bins!r} does not fit {c.shape[1]} columns of x")
        edges: list[Tensor] = []
        cell = torch.zeros(n, dtype=torch.long, device=c.device)
        for j, (column, b) in enumerate(zip(c.unbind(1), bins, strict=True)):
            levels = torch.linspace(0, 1, b + 1, dtype=c.dtype, device=c.device)[1:-1]
            groups = [column]
            if self.nested:
                groups = [column[cell == k] for k in range(math.prod(bins[:j]))]
                small = [k for k, g in enumerate(groups) if g.numel() < max(self.min_count, 1)]
                if small:
                    raise ValueError(
                        f"column {j}: parent cell {small[0]} holds {groups[small[0]].numel()} "
                        f"calibration rows (< min_count={self.min_count}); use fewer bins"
                    )
            edges.append(torch.stack([torch.quantile(g, levels) for g in groups]))
            cell = cell * b + self._column_bin(column, edges[j], cell)
        counts = torch.bincount(cell, minlength=math.prod(bins))
        if int(counts.min()) < self.min_count:
            k = int(counts.argmin())
            raise ValueError(
                f"cell {k} holds {int(counts[k])} calibration rows (< min_count={self.min_count}); "
                "use fewer bins"
            )
        cell = cell.reshape(pred.batch_shape).to(y.device)
        self.maps_ = _fit_maps(pred, y, cell, len(counts), self.n_knots, self.n_samples, who)
        self.edges_ = tuple(edges)
        self._rows = row_keys(pred, y, rows)
        return self

    @staticmethod
    def _n_rows(pred: Distribution, who: str) -> int:
        if as_dist(pred, who).event_shape:
            raise TypeError(f"{who} takes a scalar-event distribution")
        return math.prod(pred.batch_shape)

    @full_precision
    def __call__(self, pred: Distribution, x: ArrayLike) -> Distribution:
        """The recalibrated distribution: CDF ``G_c(F(y))`` with each row's cell ``c``."""
        who = "BinnedPITCalibrator"
        n = self._n_rows(pred, who)
        cell = self.cells(x)
        if cell.shape[0] != n:
            raise ValueError(f"{n} predictions but {cell.shape[0]} rows of x")
        cell = cell.reshape(pred.batch_shape).to(_reference_tensor(pred).device)
        out = _apply_maps(pred, self.maps_, cell, self.n_samples, who)
        return mark(out, pred, self, x=x)
