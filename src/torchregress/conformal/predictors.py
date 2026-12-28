"""The conformal predictors: intervals, density level sets, and CV+."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Self, cast

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Distribution

from .. import _predictions as _pred
from .._parameters import Shown
from .._rows import (
    Prediction,
    check_fresh,
    forget_fit,
    mark,
    not_fitted,
    provenance,
    records_fit,
    row_keys,
)
from ..distributions._support import log_density
from ..distributions._univariate import _from_normal_scores, _score_ends
from ..distributions.empirical import weighted_draws
from ..distributions.intervals import _central
from ..distributions.operators import _per_target, mixture
from ..distributions.pytree import _reference_tensor, tree_map
from ..utils.numerics import full_precision, read, to_f64, to_tensor, traced
from ..utils.validation import as_dist
from . import _crossfit
from . import _outputs as _out
from ._thresholds import Calibration, rank, rows_needed

__all__ = ["CQR", "CTI", "CVPlus", "DistributionalConformal", "SplitConformal"]


class _Predictor(Shown):
    """What the predictors share: calibration on held-out rows, and the call.

    A predictor says which predictions it takes (:meth:`_shape`), how it scores the targets of
    the calibration rows (:meth:`_scores`), and what it returns at given thresholds
    (:meth:`_output`).
    """

    _cross_fits = False

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.threshold_: Tensor | None = None
        self.groups_: Tensor | None = None
        self._calibration: Calibration | None = None
        self._cv: tuple[_crossfit.CrossFit, list[Tensor]] | None = None
        self._law: _out.ResidualLaw | None = None
        # after update: how far the thresholds have moved [G, K or 1], and in what steps [G, K]
        self._moved: tuple[Tensor, Tensor] | None = None
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    @property
    def _who(self) -> str:
        return type(self).__name__

    @records_fit
    def fit(
        self,
        pred: Prediction,
        y: ArrayLike,
        *,
        groups: ArrayLike | None = None,
        weights: ArrayLike | None = None,
        x: ArrayLike | None = None,
        bandwidth: float | None = None,
        folds: int | ArrayLike | None = None,
        rows: ArrayLike | None = None,
    ) -> Self:
        """Calibrate on held-out rows.

        Args:
            pred: Predictions of ``n`` rows that the model was not trained on: a distribution
                with the rows on its first batch axis, or a tensor of points (interval
                predictors that say so).
            y: Their targets.
            groups: ``[n]`` integers, for one threshold per group.
            weights: ``[n]`` weights of the rows, for covariate shift: the density ratio of the
                new inputs to these inputs, on any scale. The call then needs ``test_weights``.
            x: ``[n, p]`` features, for thresholds that count the rows near a new row more.
            bandwidth: Width of these neighbourhoods, in standard deviations of each feature.
                Default: Scott's rule ``n ** (-1 / (p + 4))``, or what leaves about ``10 / alpha``
                rows in each if that is wider.
            folds: To cross-fit the post-hoc steps that made ``pred`` and were fitted on these same
                rows: a number of folds, or the fold of each row (interval predictors, without
                ``groups``, ``weights`` or ``x``). There is then no single threshold, and
                ``threshold_`` is ``None``. It cannot make up for a model that was trained on these
                rows: that takes :class:`CVPlus`.
            rows: Integer ids of the rows, if these are what tells a repeated row, rather than
                equal predictions and targets.

        Raises:
            ValueError: If a step upstream of ``pred`` was fitted on some of these rows and
                ``folds`` is not given, if it is given and there is no such step, or if the rows are
                too few for ``alpha``.
        """
        who = self._who
        shape = self._shape(pred)
        target = _pred.target_like(y, shape, _pred.device_of(pred), who)
        keys, ids = row_keys(pred, target, rows)
        self._calibration = self._cv = self._law = self.threshold_ = self.groups_ = None
        self._moved = cross = None
        if folds is not None:
            if not self._cross_fits:
                raise TypeError(f"{who} takes no folds=; the interval predictors do")
            if not (groups is None and weights is None and x is None):
                raise ValueError(f"{who}: folds= does not combine with groups=, weights= or x=")
            labels = _crossfit.fold_ids(folds, int(shape[0]), who)
            cross = _crossfit.CrossFit(pred, keys, ids, labels, who)
            if not cross.active:
                raise ValueError(
                    f"{who}: folds= has nothing to refit: no step that made this prediction was "
                    "fitted on these rows. Leave it out if they are new to the model too; if the "
                    "model was trained on them, use CVPlus or ConformalRegressor(cv=)"
                )
            self._cv = cross, self._fold_scores(cross, target)
            cross.freeze()
        else:
            check_fresh(pred, keys, ids, who, cross_fits=self._cross_fits)
            scores = self._scores(pred, target)
            self._calibration = Calibration(
                scores, (self.alpha,), who, groups=groups, weights=weights, x=x, bandwidth=bandwidth
            )
            self._calibration.require_bounded()
            self.groups_ = self._calibration.group_ids
            self.threshold_ = self._shown()
        if not isinstance(pred, Distribution):
            self._law = _out.ResidualLaw.fit(pred, target)
        self._rows = (keys, ids)
        return self

    @full_precision
    def __call__(
        self,
        pred: Prediction,
        *,
        groups: ArrayLike | None = None,
        test_weights: ArrayLike | None = None,
        x: ArrayLike | None = None,
    ) -> Distribution:
        """The calibrated predictions of new rows.

        Args:
            pred: Predictions of ``m`` new rows, of the kind that was fitted.
            groups: ``[m]`` groups of the new rows, after a fit with ``groups``.
            test_weights: ``[m]`` weights of the new rows, on the scale of ``weights``, after a fit
                with these; or a single number, such as the largest weight where that of a new row
                is not known (label shift).
            x: ``[m, p]`` features of the new rows, after a fit with ``x``.

        Returns:
            A distribution whose :func:`~torchregress.distributions.interval` and
            :func:`~torchregress.distributions.contains` are those of the conformal sets.

        Warns:
            UserWarning: If some sets are unbounded, because too little weight is left to the
                calibration rows. Their intervals are infinite.
        """
        pred, call = read(pred), {"groups": groups, "test_weights": test_weights, "x": x}
        if self._cv is not None:
            if any(value is not None for value in call.values()):
                raise ValueError(f"{self._who}: a fit with folds= takes no {', '.join(call)}")
            out = self._cross_output(pred)
        elif self._calibration is None:
            raise not_fitted(self)
        else:
            q = self._calibration.at(int(self._shape(pred)[0]), **call)[:, 0]
            if self._moved is not None:
                q = q + self._offset(groups, q)
            out = self._output(pred, q, _out.UNBOUNDED_HINT if x is None else _out.LOCAL_HINT)
        return mark(out, pred, self, **call)

    def update(
        self,
        pred: Prediction,
        y: ArrayLike,
        *,
        rate: float = 0.1,
        groups: ArrayLike | None = None,
        test_weights: ArrayLike | None = None,
        x: ArrayLike | None = None,
    ) -> Self:
        r"""Follow a stream: learn from new rows once their targets are known.

        For a time series, or any rows in order that the calibration rows stop standing for. A row
        outside its set makes the sets that follow larger, and a row inside makes them a little
        smaller:

        .. math::
            \hat q \;\leftarrow\; \hat q + \eta\, w\, (\mathbf 1[\text{outside}] - \alpha),

        with :math:`\eta` the ``rate`` and :math:`w` the spread of the calibration scores (the
        distance between their quantiles at :math:`(1 - \alpha)/2` and :math:`1 - \alpha/2`). For
        rows that are each predicted after the update with the row before, the share outside tends
        to :math:`\alpha` whatever the sequence: of :math:`T` rows it is within
        :math:`(1 + B / \eta) / T`, if no score is further than :math:`B w` from the threshold of
        ``fit``.

        Args:
            pred: Predictions of ``m`` new rows, of the kind that was fitted.
            y: Their targets. The rows count one after the other, from the first to the last.
            rate: Size of a step. A larger one follows a change sooner, with widths that vary more.
            groups: ``[m]`` groups of the rows, after a fit with ``groups``. A row moves the
                threshold of its group.
            test_weights: ``[m]`` weights of the rows, as in the call.
            x: ``[m, p]`` features of the rows, after a fit with ``x``.

        Example:
            >>> import torch
            >>> from torchregress.conformal import SplitConformal
            >>> from torchregress.metrics import coverage
            >>> _ = torch.manual_seed(0)
            >>> cp = SplitConformal(alpha=0.1).fit(torch.zeros(200), torch.randn(200))
            >>> pred, y = torch.zeros(1000), 2 * torch.randn(1000)  # the noise has doubled
            >>> round(coverage(cp(pred), y).item(), 2)
            0.59
            >>> inside = []
            >>> for new, label in zip(pred.split(1), y.split(1)):
            ...     inside.append(coverage(cp(new), label))
            ...     _ = cp.update(new, label)
            >>> round(torch.stack(inside).mean().item(), 2)
            0.89

        References:
            Gibbs & Candès (2021). Adaptive Conformal Inference Under Distribution Shift.
            *NeurIPS*. https://arxiv.org/abs/2106.00170

            Angelopoulos, Candès & Tibshirani (2023). Conformal PID Control for Time Series
            Prediction. *NeurIPS*. https://arxiv.org/abs/2307.16895
        """
        who = self._who
        if self._cv is not None:
            raise ValueError(f"{who}: a fit with folds= has no threshold to move; fit without it")
        if self._calibration is None:
            raise not_fitted(self)
        if not rate > 0:
            raise ValueError(f"rate must be positive, got {rate}")
        pred = read(pred)
        shape = self._shape(pred)
        target = _pred.target_like(y, shape, _pred.device_of(pred), who)
        n = int(shape[0])
        base = self._calibration.at(n, groups=groups, test_weights=test_weights, x=x)[:, 0]
        index = self._calibration.position(groups, n)
        if self._moved is None:
            step = self._calibration.spread()
            self._moved = torch.zeros_like(step if self._each else step[:, :1]), step
        moved, step = self._moved
        excess = to_f64(self._new_scores(pred, target) - base).cpu() / step[index]
        excess = torch.where(base.cpu() == math.inf, -math.inf, excess)
        if not self._each:  # outside with one target is outside
            excess = excess.amax(-1, keepdim=True)
        now = moved.tolist()
        for g, row in zip(index.tolist(), excess.tolist()):
            now[g] = [h + rate * ((e > h) - self.alpha) for h, e in zip(now[g], row)]
        self._moved = moved.new_tensor(now), step
        self.threshold_ = self._shown()
        seen, ids = self._rows
        keys = [k for k in (seen, row_keys(pred, target)[0]) if k is not None]
        self._rows = (torch.cat([k.to(keys[0]) for k in keys]) if keys else None, ids)
        forget_fit(self)  # the record of the fit no longer makes this object again
        return self

    def _offset(self, groups: ArrayLike | None, like: Tensor) -> Tensor:
        """How far :meth:`update` has moved the thresholds ``like [n, K]`` of new rows."""
        assert self._calibration is not None and self._moved is not None
        moved, step = self._moved
        return (moved * step)[self._calibration.position(groups, len(like))].to(like)

    def _shown(self) -> Tensor:
        """The attribute ``threshold_``: without the axes of one group and of one target."""
        assert self._calibration is not None
        table = self._calibration.table[:, 0]
        if self._moved is not None:
            table = table + (self._moved[0] * self._moved[1]).to(table)
        table = table.squeeze(-1) if table.shape[-1] == 1 else table
        return table[0] if self.groups_ is None else table

    @property
    def _each(self) -> bool:
        """Whether each threshold covers a target of its own, not the row."""
        return False

    def _new_scores(self, pred: Prediction, y: Tensor) -> Tensor:
        """Scores ``[m, K]`` of new rows, to compare with their thresholds."""
        return self._scores(pred, y)

    def _shape(self, pred: Prediction) -> torch.Size:
        """Shape of the targets of ``pred``, which is refused if it cannot be scored."""
        return _pred.value_shape(pred, self._who)

    def _scores(self, pred: Prediction, y: Tensor) -> Tensor:
        """Scores ``[n, K]`` of targets ``y``, one threshold for each of the ``K`` columns."""
        raise NotImplementedError

    def _output(self, pred: Prediction, q: Tensor, hint: str) -> Distribution:
        """The sets at thresholds ``q [m, K]``; ``hint`` says why some may be infinite."""
        raise NotImplementedError

    def _fold_scores(self, cross: _crossfit.CrossFit, y: Tensor) -> list[Tensor]:
        raise NotImplementedError

    def _cross_output(self, pred: Prediction) -> Distribution:
        raise NotImplementedError


def _around(values: Tensor, skip: Tensor, alpha: float, below: float) -> tuple[Tensor, Tensor]:
    """The neighbours between which the conformal quantile of each column lies once a new row
    counts too, whatever its value; without the ``skip`` smallest values of the column."""
    n = len(values)
    place = [k + min(max(rank(n - k, alpha), 2), n - k) for k in skip.tolist()]
    ordered = torch.cat([torch.full_like(values[:1], below), values.sort(0).values])
    at = skip.new_tensor([place])
    return ordered.gather(0, (at - 1).clamp_min(0)), ordered.gather(0, at)


def _box_scores(scores: Tensor, distance: Tensor, alpha: float) -> Tensor:
    r"""Scores ``[n, D]`` of whole vectors: how far out a row is, in the units of each target.

    With :math:`b_j` the conformal quantile of the scores of target :math:`j`, and :math:`c_j` that
    of its distances to the centre (without those that are zero), a row is out by
    :math:`t = \max_j (s_j - b_j) / c_j`, and its column :math:`j` is :math:`b_j + t\, c_j`.
    Coverage is exact when the new row counts in :math:`b` and :math:`c`. It is not known, but it
    only moves them between two neighbouring values of the calibration rows, of which each step
    here takes the one with the larger sets (after Rousseau & Messoudi 2026, Algorithm 1, for
    scores that are distances).
    """
    distance = torch.where(scores == -math.inf, 0.0, distance)  # an interval that is the whole line
    zeros = (distance == 0).sum(0)
    low, high = _around(scores, torch.zeros_like(zeros), alpha, -math.inf)
    small, large = _around(distance, zeros, alpha, 0.0)
    out = scores - low
    out = torch.where(out == 0, 0.0, out / torch.where(out < 0, large, small))
    out = torch.where(scores.isinf(), scores, out).amax(-1, keepdim=True)
    shift = out.clamp_min(torch.finfo(out.dtype).min) * torch.where(out < 0, small, large)
    return torch.where(out == math.inf, out, high + shift.nan_to_num(0.0, math.inf, -math.inf))


class _IntervalPredictor(_Predictor):
    """Nested intervals ``[l(q), u(q)]`` per target, from a score that is ``q`` on their edge."""

    _cross_fits = True
    _hint = _out.UNBOUNDED_HINT  # why sets may be infinite though their thresholds are not

    def __init__(self, alpha: float, per_target: bool) -> None:
        super().__init__(alpha)
        self.per_target = per_target

    @property
    def _each(self) -> bool:
        return self.per_target

    def _score(self, pred: Prediction, y: Tensor) -> tuple[Tensor, Tensor]:
        """Scores of ``y``, target by target, and its distance to the centre in the same units
        (the score itself, if that is never negative)."""
        raise NotImplementedError

    def _bounds(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        """``l(q), u(q)`` for ``q [*S, *value shape]``."""
        raise NotImplementedError

    def _target_scores(self, pred: Prediction, y: Tensor) -> tuple[Tensor, Tensor]:
        """What :meth:`_score` gives, as ``[n, D]``."""
        with torch.no_grad():
            scores, distance = (_pred.rows2d(t) for t in self._score(pred, y))
        if bool(torch.isnan(scores).any()):
            raise ValueError(
                f"{self._who}: some scores are NaN; leave out rows with missing targets, and "
                "check the predictions"
            )
        return scores, distance

    def _columns(self, scores: Tensor, distance: Tensor) -> Tensor:
        """The scores behind the threshold of each target: its own, or of whole vectors."""
        if self.per_target or scores.shape[1] == 1:
            return scores
        return _box_scores(scores, distance, self.alpha)

    def _scores(self, pred: Prediction, y: Tensor) -> Tensor:
        return self._columns(*self._target_scores(pred, y))

    def _new_scores(self, pred: Prediction, y: Tensor) -> Tensor:
        return self._target_scores(pred, y)[0]

    def _limits(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        """Bounds ``[*S, *value shape]`` at thresholds ``q [*S, m, K]``."""
        shape = self._shape(pred)
        lead = q.shape[:-2]
        q = q.expand(lead + (shape[0], math.prod(shape[1:]))).reshape(lead + shape)
        every = q == math.inf
        lower, upper = self._bounds(pred, torch.where(every, 0.0, q))
        return torch.where(every, -math.inf, lower), torch.where(every, math.inf, upper)

    def _output(self, pred: Prediction, q: Tensor, hint: str) -> Distribution:
        finite = not traced() and bool(torch.isfinite(q).all())
        return self._pinned(pred, *self._limits(pred, q), self._hint if finite else hint)

    def _pinned(
        self, pred: Prediction, lower: Tensor, upper: Tensor, hint: str = _out.UNBOUNDED_HINT
    ) -> Distribution:
        """``pred`` mapped onto the intervals ``[lower, upper]``."""
        if not isinstance(pred, Distribution):
            if self._law is None:
                raise TypeError(f"{self._who} was fitted on distributions, got a tensor")
            pred = self._law.distribution(pred, self._who)
        return _out.pin(pred, self.alpha, lower, upper, self._who, hint, joint=not self.per_target)

    def _enough_rows(self, n: int) -> None:
        if rank(n, self.alpha) > n:
            raise ValueError(
                f"{self._who}: too few calibration rows for alpha={self.alpha} (it needs at "
                f"least {rows_needed(self.alpha)}), so the prediction sets would be unbounded; "
                "raise alpha or calibrate on more rows"
            )

    def _fold_scores(self, cross: _crossfit.CrossFit, y: Tensor) -> list[Tensor]:
        """Scores of the rows of each fold, by the copies of the steps that never saw it."""
        assert cross.prov is not None
        self._enough_rows(len(y))
        rows = [(cross.folds == k).nonzero().squeeze(1) for k in range(cross.k)]
        parts = [
            self._target_scores(cross.apply(cross.prov, k, idx), y[idx.to(y.device)])
            for k, idx in enumerate(rows)
        ]
        scores = self._columns(*(torch.cat(part) for part in zip(*parts)))
        return list(scores.split([len(idx) for idx in rows]))

    def _cross_output(self, pred: Prediction) -> Distribution:
        assert self._cv is not None
        cross, by_fold = self._cv
        prov = provenance(pred)
        cross.check_chain(prov)
        lower, upper = _crossfit.cv_plus(
            lambda k, idx: cross.predict(prov, k, idx),
            self._shape(pred),
            by_fold,
            self.alpha,
            self._limits,
            _crossfit.splits_by_rows(prov.base),
        )
        return self._pinned(pred, lower, upper)


class SplitConformal(_IntervalPredictor):
    r"""Split conformal prediction: intervals around point predictions, or around a mean.

    .. math::
        s_j(y) = \frac{|y_j - \mu_j|}{\sigma_j}, \qquad \mu_j \pm \hat q_j\, \sigma_j,

    where :math:`\hat q_j` is the conformal quantile of the scores of the calibration rows
    (:func:`finite_sample_quantile`). For a predicted distribution, :math:`\mu` and
    :math:`\sigma` are its mean and its standard deviation, so the width follows what the model
    says about each row: ``Empirical(draws)`` for draws, ``Normal(mu, sigma)`` for a difficulty of
    your own. For point predictions :math:`\sigma = 1`: all rows have the same width, as with
    ``pred.mean`` in place of ``pred``.

    With several targets the intervals of a row together cover its whole vector, each in its own
    units: :math:`\hat q_j = \lambda c_j`, where :math:`c_j` is the conformal quantile of
    :math:`s_j`, and one factor :math:`\lambda` widens all until they do (Rousseau & Messoudi
    2026). With ``per_target``, :math:`\lambda = 1`.

    The mean and the standard deviation have to be finite: a Cauchy or a Student-t with
    :math:`\nu \le 2` needs :class:`CQR` or :class:`DistributionalConformal`, which take quantiles.

    Points become a distribution in the output: the points plus the law of the residuals of the
    calibration rows, with a random sign.

    Args:
        alpha: Miscoverage rate.
        per_target: Each interval covers its own target. Default: together they cover the whole
            vector.

    Attributes:
        threshold_: The thresholds :math:`\hat q_j`: ``[]`` for one target, ``[D]`` for several,
            with a leading axis for the groups.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torchregress.conformal import SplitConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(400)
        >>> y = x + 0.5 * torch.randn(400)
        >>> cp = SplitConformal(alpha=0.1).fit(x[:200], y[:200])  # points, targets
        >>> lower, upper = interval(cp(x[200:]))
        >>> round(((lower <= y[200:]) & (y[200:] <= upper)).float().mean().item(), 2)
        0.9

    References:
        Vovk, Gammerman & Shafer (2005). Algorithmic Learning in a Random World. Springer.

        Lei, G'Sell, Rinaldo, Tibshirani & Wasserman (2018). Distribution-Free Predictive
        Inference for Regression. *JASA* 113(523). https://arxiv.org/abs/1604.04173

        Rousseau & Messoudi (2026). Scaling-Score Conformal Prediction for Multi-Target
        Regression. *COPA*. https://arxiv.org/abs/2609.17091
    """

    def __init__(self, alpha: float = 0.1, *, per_target: bool = False) -> None:
        super().__init__(alpha, per_target)

    _hint = _out.SPREAD_HINT

    def _center_and_scale(self, pred: Prediction) -> tuple[Tensor, Tensor]:
        """The scale is infinite where a distribution has no finite mean or standard deviation."""
        if not isinstance(pred, Distribution):
            return pred, torch.ones((), device=pred.device)
        center, variance = _pred.mean_and_variance(pred, self._who)
        known = torch.isfinite(center) & torch.isfinite(variance)
        scale = variance.sqrt().clamp_min(torch.finfo(variance.dtype).tiny)
        return torch.where(known, center, 0.0), torch.where(known, scale, math.inf)

    def _score(self, pred: Prediction, y: Tensor) -> tuple[Tensor, Tensor]:
        center, scale = self._center_and_scale(pred)  # below every threshold if there is none
        score = torch.where(scale == math.inf, -math.inf, (y - center).abs() / scale)
        return score, score

    def _columns(self, scores: Tensor, distance: Tensor) -> Tensor:
        unknown = scores == -math.inf
        if bool(unknown.any()):
            raise ValueError(
                f"{self._who}: {int(unknown.sum())} of {unknown.numel()} predictions have no "
                "finite mean or standard deviation; use CQR or DistributionalConformal, which "
                "take quantiles"
            )
        return super()._columns(scores, distance)

    def _bounds(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        center, scale = self._center_and_scale(pred)
        half = torch.where(scale == math.inf, math.inf, q * scale)
        return center - half, center + half


class CQR(_IntervalPredictor):
    r"""Conformalized quantile regression: the interval of the model, widened or narrowed.

    With :math:`[\ell_j, u_j]` the central :math:`1 - \alpha` interval of target :math:`j`,

    .. math::
        s_j(y) = \frac{\max(\ell_j - y_j,\; y_j - u_j)}{w_j}, \qquad
        [\ell_j - \hat q_j\, w_j,\; u_j + \hat q_j\, w_j],

    where :math:`w_j = 1`, or :math:`u_j - \ell_j` with ``normalize`` (CQR-r), so that wide
    intervals change more than narrow ones.

    With several targets the intervals of a row together cover its whole vector, each in its own
    units: :math:`\hat q_j = c_j + \lambda d_j`, where :math:`c_j` is the conformal quantile of
    :math:`s_j`, :math:`d_j` that of the distance of :math:`y_j` to the middle of its interval, in
    units of :math:`w_j`, and one factor :math:`\lambda` widens all until they do (after Rousseau &
    Messoudi 2026). With ``per_target``, :math:`\lambda = 0`.

    Args:
        alpha: Miscoverage rate.
        normalize: Scale the scores by the width of the interval.
        per_target: Each interval covers its own target. Default: together they cover the whole
            vector.

    Attributes:
        threshold_: The thresholds :math:`\hat q_j`: ``[]`` for one target, ``[D]`` for several,
            with a leading axis for the groups.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torchregress.conformal import CQR
        >>> from torchregress.distributions import QuantileDistribution, interval
        >>> _ = torch.manual_seed(0)
        >>> x = 3 * torch.rand(400)
        >>> y = x + (0.2 + 0.5 * x) * torch.randn(400)
        >>> def predict(x):  # the quantiles of a model, too narrow
        ...     return QuantileDistribution([0.05, 0.95], torch.stack([0.7 * x, 1.3 * x], -1))
        >>> cp = CQR(alpha=0.1).fit(predict(x[:200]), y[:200])
        >>> lower, upper = interval(cp(predict(x[200:])))
        >>> round(((lower <= y[200:]) & (y[200:] <= upper)).float().mean().item(), 2)
        0.9

    References:
        Romano, Patterson & Candès (2019). Conformalized Quantile Regression. *NeurIPS*.
        https://arxiv.org/abs/1905.03222

        Sesia & Candès (2020). A comparison of some conformal quantile regression methods.
        *Stat* 9(1), e261. https://arxiv.org/abs/1909.05433

        Rousseau & Messoudi (2026). Scaling-Score Conformal Prediction for Multi-Target
        Regression. *COPA*. https://arxiv.org/abs/2609.17091
    """

    def __init__(
        self, alpha: float = 0.1, *, normalize: bool = False, per_target: bool = False
    ) -> None:
        super().__init__(alpha, per_target)
        self.normalize = normalize

    def _shape(self, pred: Prediction) -> torch.Size:
        if not isinstance(pred, Distribution):
            level = self.alpha / 2
            raise TypeError(
                "CQR takes distributions, got a tensor; for predicted quantiles pass "
                f"QuantileDistribution([{level:g}, {1 - level:g}], torch.stack([lower, upper], -1))"
            )
        return super()._shape(pred)

    def _band(self, pred: Prediction) -> tuple[Tensor, Tensor, Tensor | float]:
        lower, upper = _central(cast(Distribution, pred), self.alpha)
        # not -0.0, which has infinite scores of the wrong sign
        return lower, upper, (upper - lower).abs() if self.normalize else 1.0

    def _score(self, pred: Prediction, y: Tensor) -> tuple[Tensor, Tensor]:
        lower, upper, width = self._band(pred)
        excess = torch.maximum(lower - y, y - upper)
        # an interval of zero width holds its point, and no factor makes it hold another
        score = torch.where(excess == 0, 0.0, excess / width)
        return score, score + (0.5 if self.normalize else 0.5 * (upper - lower))

    def _bounds(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        lower, upper, width = self._band(pred)
        return lower - q * width, upper + q * width


class DistributionalConformal(_IntervalPredictor):
    r"""Distributional conformal prediction: the central interval at a calibrated level.

    .. math::
        s_j(y) = \bigl|\Phi^{-1}\bigl(F_j(y_j)\bigr)\bigr|, \qquad
        \bigl[F_j^{-1}(\Phi(-\hat q_j)),\; F_j^{-1}(\Phi(\hat q_j))\bigr],

    with :math:`F_j` the CDF of target :math:`j` and :math:`\Phi` that of a standard normal,
    which only sets the scale of the scores. A model with the right shape has intervals with
    the right coverage at each input, not only on average. Where :math:`F_j` jumps, as for counts,
    limits and equal quantiles, the score is the smallest :math:`q` whose interval holds the
    target.

    No level widens a prediction that is one point, such as quantiles that are all equal. If more
    than :math:`\alpha` of the targets miss such predictions, no bounded sets cover enough, and a
    warning or an error says so; :class:`CQR` widens every interval by the same amount instead.

    With several targets the intervals of a row together cover its whole vector, each in its own
    units: :math:`\hat q_j = \lambda c_j`, where :math:`c_j` is the conformal quantile of
    :math:`s_j`, and one factor :math:`\lambda` widens all until they do (Rousseau & Messoudi
    2026). With ``per_target``, :math:`\lambda = 1`.

    Args:
        alpha: Miscoverage rate.
        per_target: Each interval covers its own target. Default: together they cover the whole
            vector.

    Attributes:
        threshold_: The thresholds :math:`\hat q_j`: ``[]`` for one target, ``[D]`` for several,
            with a leading axis for the groups.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.conformal import DistributionalConformal
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(400)
        >>> y = x + 0.5 * torch.randn(400)
        >>> cp = DistributionalConformal(alpha=0.1).fit(Normal(x[:200], 0.3), y[:200])
        >>> cp(Normal(torch.zeros(1), 0.3))  # the noise has scale 0.5
        Normal(loc: tensor([0.]), scale: tensor([0.5196]))

    References:
        Chernozhukov, Wüthrich & Zhu (2021). Distributional conformal prediction. *PNAS*
        118(48). https://arxiv.org/abs/1909.07889

        Rousseau & Messoudi (2026). Scaling-Score Conformal Prediction for Multi-Target
        Regression. *COPA*. https://arxiv.org/abs/2609.17091
    """

    _hint = _out.TAIL_HINT

    def __init__(self, alpha: float = 0.1, *, per_target: bool = False) -> None:
        super().__init__(alpha, per_target)

    def _univariate(self, pred: Prediction) -> Distribution:
        """One univariate distribution per target."""
        base = _per_target(as_dist(pred, self._who))
        if weighted_draws(base) is not None:
            raise TypeError(f"{self._who} needs the tails of a CDF, and draws have none; use CQR")
        return base

    def _score(self, pred: Prediction, y: Tensor) -> tuple[Tensor, Tensor]:
        base = self._univariate(pred)
        below, upto = _score_ends(base, y.to(_reference_tensor(base).dtype))
        score = torch.maximum(below, -upto).clamp_min(0.0)  # infinite outside the support
        return score, score

    def _bounds(self, pred: Prediction, q: Tensor) -> tuple[Tensor, Tensor]:
        base = self._univariate(pred)
        q = q.to(_reference_tensor(base).dtype)
        beyond = q + 128 * torch.finfo(q.dtype).eps * (1 + q)  # outward, as in _outputs.pin
        lower, upper = (_from_normal_scores(base, z) for z in (-beyond, beyond))
        lower, upper = lower - _out.rounding(lower), upper + _out.rounding(upper)
        # Values outside the interval must score more than q. Where the bound does not, the tail is
        # too thin for a number: all values beyond the bound score the same, and the set holds them.
        below, upto = _score_ends(base, lower)[0], _score_ends(base, upper)[1]
        return (
            torch.where(below < -q, lower, -math.inf),
            torch.where(upto > q, upper, math.inf),
        )


class CTI(_Predictor):
    r"""Conformal thresholded intervals: density level sets, the smallest prediction sets.

    .. math::
        s(y) = -\log p(y \mid x), \qquad \{\, y : p(y \mid x) \ge e^{-\hat q} \,\}.

    Of all sets with their coverage these have the smallest average size when the model is right.
    They split into several intervals when the density has several modes, and rows with a
    narrow density are covered more often than rows with a wide one. A call returns the
    predictions, unchanged, carrying their sets: :func:`~torchregress.distributions.contains`
    tests membership, and :func:`~torchregress.distributions.interval` gives the smallest
    interval that holds a set.

    With a :class:`~torchregress.distributions.Histogram`, the sets are its densest bins, and
    with a distribution over counts its most probable values.
    For several targets (an event axis), the sets are joint: they have ``contains`` but no
    interval; :class:`~torchregress.joint.JointConformal` also gives their volumes and
    bounding boxes, and scores whose sets adapt to each row.

    Args:
        alpha: Miscoverage rate.
        grid_size: Values of each row, closest where its mass is, among which
            :func:`~torchregress.distributions.interval` looks for the ends of a set before it
            refines them by bisection.

    Attributes:
        threshold_: The threshold :math:`\hat q`, ``[]``, or one per group.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torch.distributions import Categorical, MixtureSameFamily, Normal
        >>> from torchregress.conformal import CTI
        >>> from torchregress.distributions import contains, interval
        >>> _ = torch.manual_seed(0)
        >>> def predict(n):  # modes at -2 and 2
        ...     modes = Normal(torch.tensor([-2.0, 2.0]).expand(n, 2), 0.5)
        ...     return MixtureSameFamily(Categorical(torch.ones(n, 2)), modes)
        >>> cp = CTI(alpha=0.1).fit(predict(500), predict(500).sample())
        >>> out = cp(predict(3))
        >>> contains(out, torch.tensor([2.0, 0.0, -2.0]))  # the gap between the modes is out
        tensor([ True, False,  True])
        >>> lower, upper = interval(out)
        >>> bool((lower < -2.5).all() and (upper > 2.5).all())
        True

    References:
        Luo & Zhou (2025). Conformal Thresholded Intervals for Efficient Regression. *AAAI*.
        https://arxiv.org/abs/2407.14495

        Guha, Natarajan, Möllenhoff, Khan & Ndiaye (2024). Conformal Prediction via
        Regression-as-Classification. *ICLR*. https://arxiv.org/abs/2404.08168
    """

    def __init__(self, alpha: float = 0.1, *, grid_size: int = 500) -> None:
        super().__init__(alpha)
        self.grid_size = grid_size

    def _shape(self, pred: Prediction) -> torch.Size:
        dist = as_dist(pred, self._who)
        if math.prod(dist.batch_shape[1:]) != 1:
            raise ValueError(
                f"CTI scores one density per row: the batch shape must be [n] or [n, 1], got "
                f"{tuple(dist.batch_shape)}; Independent(dist, k) makes the last k axes one event"
            )
        return super()._shape(dist)

    def _scores(self, pred: Prediction, y: Tensor) -> Tensor:
        dist = cast(Distribution, pred)
        with torch.no_grad():
            y = y.to(_reference_tensor(dist).dtype) if y.is_floating_point() else y
            scores = -log_density(dist, y)
        if bool(torch.isnan(scores).any()):
            raise ValueError("CTI: some log-densities are NaN; leave out rows with missing targets")
        return _pred.rows2d(scores)

    def _output(self, pred: Prediction, q: Tensor, hint: str) -> Distribution:
        dist = cast(Distribution, pred)
        threshold = _out.warn_unbounded_sets(q[:, 0], self.alpha, self._who, hint)
        threshold = threshold.reshape(dist.batch_shape)  # [n] or [n, 1]
        return _out.with_set(dist, _out.DensitySet(dist, threshold, self.alpha, self.grid_size))


class CVPlus(Shown):
    r"""CV+ and jackknife+: conformal intervals from the models of a cross-validation.

    No rows are set aside. Model :math:`k` of :math:`K` is trained without fold :math:`k`, each
    row is scored by the model that did not see it, and a new row is predicted by all of them.
    With :math:`[\ell_k(x, q), u_k(x, q)]` the interval of model :math:`k` at threshold
    :math:`q`, and :math:`s_i` the score of row :math:`i`, of fold :math:`k(i)`, the interval is

    .. math::
        \Bigl[\, \lfloor \alpha (n+1) \rfloor \text{-th smallest } \ell_{k(i)}(x, s_i),\;
        \lceil (1-\alpha)(n+1) \rceil \text{-th smallest } u_{k(i)}(x, s_i) \,\Bigr].

    Coverage is at least :math:`1 - 2\alpha`, minus a term that vanishes with the size of the
    folds, and in practice near :math:`1 - \alpha`. With one row per fold this is the jackknife+.

    To cross-fit a calibrator, not the model, pass ``folds=`` to the ``fit`` of the predictor.

    Args:
        predictor: The predictor that scores and builds the intervals:
            :class:`SplitConformal`, :class:`CQR` or :class:`DistributionalConformal`, with its
            ``alpha``. Default: ``SplitConformal()``.

    Example:
        >>> import torch
        >>> from torchregress.conformal import CVPlus, SplitConformal
        >>> from torchregress.distributions import interval
        >>> _ = torch.manual_seed(0)
        >>> x, folds = torch.randn(200, 1), torch.arange(200) % 5
        >>> y = 2 * x + 0.5 * torch.randn(200, 1)
        >>> slopes = [torch.linalg.lstsq(x[folds != k], y[folds != k]).solution for k in range(5)]
        >>> held_out = x * torch.stack(slopes)[folds, 0]  # each row by the model without it
        >>> cp = CVPlus(SplitConformal(alpha=0.1)).fit(held_out, y, folds=folds)
        >>> x_new = torch.tensor([[0.0], [1.0]])
        >>> lower, upper = interval(cp([x_new @ slope for slope in slopes]))
        >>> upper - lower
        tensor([[1.7680],
                [1.7766]])

    References:
        Barber, Candès, Ramdas & Tibshirani (2021). Predictive inference with the jackknife+.
        *Annals of Statistics* 49(1). https://arxiv.org/abs/1905.02928

        Gupta, Kuchibhotla & Ramdas (2022). Nested conformal prediction and quantile
        out-of-bag ensemble methods. *Pattern Recognition* 127.
        https://arxiv.org/abs/1910.10562
    """

    def __init__(self, predictor: _IntervalPredictor | None = None) -> None:
        predictor = SplitConformal() if predictor is None else predictor
        if not isinstance(predictor, _IntervalPredictor):
            raise TypeError(
                "CVPlus takes SplitConformal, CQR or DistributionalConformal, got "
                f"{predictor!r}; CVPlus(SplitConformal(alpha)) sets the miscoverage rate"
            )
        self.predictor = predictor
        self.alpha = predictor.alpha
        self._by_fold: list[Tensor] | None = None
        self._law: _out.ResidualLaw | None = None
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    @records_fit
    def fit(
        self, pred: Prediction, y: ArrayLike, *, folds: ArrayLike, rows: ArrayLike | None = None
    ) -> Self:
        """Calibrate on out-of-fold predictions.

        Args:
            pred: Predictions of the ``n`` training rows, each by the model that was trained
                without its fold.
            y: Their targets.
            folds: ``[n]`` integers, the fold of each row, from 0 to ``K - 1``.
            rows: Integer ids of the rows, as for the other predictors.
        """
        spec, who = self.predictor, "CVPlus"
        shape = spec._shape(pred)
        target = _pred.target_like(y, shape, _pred.device_of(pred), who)
        fold = to_tensor(folds, device=target.device)
        if fold.shape != shape[:1] or fold.is_floating_point() or bool((fold < 0).any()):
            raise ValueError(f"{who}: folds must be [{shape[0]}] integers from 0 to K - 1")
        keys, ids = row_keys(pred, target, rows)
        check_fresh(pred, keys, ids, who, cross_fits=False)
        spec._enough_rows(len(target))
        scores = spec._scores(pred, target)
        self._by_fold = [scores[fold == k] for k in range(int(fold.max()) + 1)]
        self._law = None
        if not isinstance(pred, Distribution):
            self._law = _out.ResidualLaw.fit(pred, target)
        self._rows = (keys, ids)
        return self

    @full_precision
    def __call__(
        self, members: Prediction | Sequence[Prediction], *, dim: int | None = None
    ) -> Distribution:
        """The calibrated predictions of new rows: the members pooled, on the CV+ intervals.

        Args:
            members: Predictions of the new rows by each of the ``K`` models, in the order of
                the folds they left out: a sequence, or one prediction with the models on its
                axis ``dim``.
            dim: The axis of the models, when ``members`` is one prediction.
        """
        spec, who = self.predictor, "CVPlus"
        if self._by_fold is None:
            raise not_fitted(self, "fit(pred, y, folds=folds)")
        preds = _member_list(members, dim, who)
        if len(preds) != len(self._by_fold):
            raise ValueError(
                f"{who} was fitted with {len(self._by_fold)} folds, so it takes one member for "
                f"each, got {len(preds)}"
            )
        shape = spec._shape(preds[0])
        if any(spec._shape(p) != shape for p in preds[1:]):
            raise ValueError(f"{who}: the members predict values of different shapes")
        lower, upper = _crossfit.cv_plus(
            lambda k, idx: preds[k] if idx is None else _crossfit.take_rows(preds[k], idx),
            shape,
            self._by_fold,
            self.alpha,
            spec._limits,
            all(_crossfit.splits_by_rows(p) for p in preds),
        )
        if all(isinstance(p, Distribution) for p in preds):
            pooled = mixture(cast(list[Distribution], preds))
        elif self._law is not None and not any(isinstance(p, Distribution) for p in preds):
            points = torch.stack(cast(list[Tensor], preds)).mean(0)
            pooled = self._law.distribution(points, who)
        else:
            raise TypeError(f"{who}: the members must be of the kind that was fitted")
        out = _out.pin(pooled, self.alpha, lower, upper, who, joint=not spec.per_target)
        return mark(out, pooled, self)


def _member_list(members: Any, dim: int | None, who: str) -> list[Prediction]:
    """The members of an ensemble as a list: a sequence as it is, or one prediction split along
    its axis ``dim``."""
    if not isinstance(members, Distribution) and not hasattr(members, "__array__"):
        if dim is not None:
            raise ValueError(f"{who}: dim= is for one prediction with an axis for the members")
        return [read(member) for member in members]
    if dim is None:
        raise ValueError(f"{who}: pass dim=, the axis of the members in this prediction")
    if not isinstance(members, Distribution):
        return list(to_tensor(members).unbind(dim))
    axes = len(members.batch_shape)
    if not -axes <= dim < axes:
        raise ValueError(f"{who}: dim={dim} is not a batch axis of {tuple(members.batch_shape)}")
    axis, k = dim % axes, members.batch_shape[dim]
    return [tree_map(lambda t, j=j: t.select(axis, j), members) for j in range(k)]
