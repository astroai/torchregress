"""A new predictive variance, from the errors on held-out rows."""

from __future__ import annotations

import math
import os
import warnings
from typing import Any

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Distribution, Independent, Normal
from torch.utils._pytree import tree_leaves

from .._predictions import continuous, mean_and_variance, target_like
from .._rows import mark, not_fitted, records_fit, row_keys
from .._state import _Saved
from ..distributions._affine import scale_about, shift
from ..distributions._support import is_a, log_density, student_t
from ..distributions.empirical import Empirical, _LinearCDF
from ..distributions.operators import _per_target
from ..distributions.pytree import _map_params
from ..metrics.distribution import crps
from ..utils.numerics import full_precision, lbfgs, median, to_f64, to_tensor
from ..utils.validation import refuse_missing

__all__ = ["VarianceTemperatureScaler"]

_STEPS = (Empirical, _LinearCDF)
# Warnings point at the user's call, not at a frame in here or in a decorator of torch.
_INSIDE = tuple(os.path.dirname(f) + os.sep for f in (os.path.dirname(__file__), torch.__file__))


def _is_smooth(dist: Distribution, far: Tensor, seen: Tensor) -> bool:
    """Whether the density of ``dist`` has no steps, and does not end within ``far`` of zero."""
    parts = tree_leaves(dist, is_leaf=lambda part: isinstance(part, _STEPS))
    if any(isinstance(part, _STEPS) for part in parts):
        return False
    return all(bool(log_density(dist, at)[seen].isfinite().all()) for at in (-far, far))


def _alone(weight: Tensor) -> Tensor:
    """The rows, at most one in a hundred, that each weigh more than all lighter rows together, and
    those above them. In a sum with a finite mean the share of one row goes to zero with ``n``."""
    top, order = weight.sort(descending=True)
    lighter = top.flip(0).cumsum(0).flip(0)[1:]
    more = ((top[:-1] > lighter) & (lighter > 0))[: len(weight) // 100]
    return order[: int(more.nonzero().max()) + 1 if bool(more.any()) else 0]


def _plain(t: Any) -> Any:
    """``t`` in double precision, without its graph, and not one of ``torch.inference_mode``, which
    autograd cannot save."""
    if not isinstance(t, Tensor):
        return t
    t = to_f64(t) if t.is_floating_point() else t
    return t.clone() if t.is_inference() else t.detach()


class VarianceTemperatureScaler(_Saved):
    r"""Rescales the predictive variance to the errors of held-out rows.

    A prediction with mean :math:`\mu` and variance :math:`v` gets the variance :math:`T v`, and
    keeps its mean and its shape: a ``Normal`` stays a ``Normal``, and any other distribution is
    stretched about its mean. The temperature maximizes the likelihood of the calibration targets
    under the new predictions. For a ``Normal`` that is

    .. math::
        T = \frac{1}{n} \sum_{i=1}^n \frac{(y_i - \mu_i)^2}{v_i} .

    Draws have no density, quantiles and histograms one with steps, and a bound of the support
    would decide a likelihood alone. For these, :math:`T` minimizes the CRPS of the new
    predictions. Their variance is no guide: it depends on a few outer draws or quantiles. Where
    most targets equal a value that several quantiles share, as for an amount that is often zero,
    that is :math:`T = 1`, and the predictions stay as they are.

    One number cannot repair every error model. The options add parameters to the variance,

    .. math::
        v' = T\, v_0 \Bigl(\frac{v}{v_0}\Bigr)^{1 + c} + f ,

    with :math:`v_0` the median variance of the calibration rows, and are fitted together with
    :math:`T` in the same way.

    Args:
        floor: Fit :math:`f \ge 0`, an error that the prediction leaves out for every row, such
            as a systematic one. Without it the sharpest predictions stay too narrow.
        power: Fit :math:`c`, for a miscalibration that changes steadily with the width:
            :math:`c < 0` widens the sharpest predictions relative to the broadest.
        student_t: Predict a Student t with squared scale :math:`v'` and fitted degrees of
            freedom, for errors with heavier tails than a Gaussian.

    Attributes:
        temperature_, floor_, power_, unit_, df_: The fitted :math:`T`, :math:`f` (in squared
            units of the target), :math:`c`, :math:`v_0` and degrees of freedom (``inf`` without
            ``student_t``).

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.calibration import VarianceTemperatureScaler
        >>> _ = torch.manual_seed(0)
        >>> mean = torch.randn(5000)
        >>> y = mean + 2.0 * torch.randn(5000)  # the true variance is 4, the model says 1
        >>> cal = VarianceTemperatureScaler().fit(Normal(mean, 1.0), y)
        >>> cal(Normal(torch.zeros(1), 1.0)).variance
        tensor([4.0769])

    References:
        Guo, Pleiss, Sun & Weinberger (2017). On Calibration of Modern Neural Networks. *ICML*.
        https://arxiv.org/abs/1706.04599

        Gneiting, Raftery, Westveld & Goldman (2005). Calibrated Probabilistic Forecasting Using
        Ensemble Model Output Statistics and Minimum CRPS Estimation. *Monthly Weather Review*
        133(5). https://doi.org/10.1175/MWR2904.1
    """

    def __init__(
        self, *, floor: bool = False, power: bool = False, student_t: bool = False
    ) -> None:
        self.floor = floor
        self.power = power
        self.student_t = student_t
        self.temperature_: float | None = None
        self.floor_ = 0.0
        self.power_ = 0.0
        self.df_ = math.inf
        self.unit_ = 1.0
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    @records_fit
    def fit(
        self,
        pred: Distribution,
        y: ArrayLike,
        mask: ArrayLike | None = None,
        *,
        target_var: ArrayLike | None = None,
        inlier_prob: ArrayLike | None = None,
        rows: ArrayLike | None = None,
    ) -> VarianceTemperatureScaler:
        """Fit on the predictions and targets of held-out rows.

        Args:
            pred: Any distribution with a mean and a variance.
            y: Targets in the shape of ``pred.mean``.
            mask: ``True`` for observed targets.
            target_var: Noise variance of each label. It is added to :math:`v'` in the fit, so
                the noise is not attributed to the prediction, which describes the noise-free
                target.
            inlier_prob: Probability that a label is right, a number or one per target, so that
                wrong labels and catastrophic failures do not widen every prediction. In a
                likelihood the others are uniform over the range of the residuals; in a CRPS,
                which grows only linearly with an error, it is the weight of the row. Without it,
                a label that would decide a likelihood alone, with more weight than all other rows
                together, is left out with a warning, at most one in a hundred.
                ``inlier_prob=1`` keeps every label.
            rows: Integer ids of the rows, for the check that conformal predictors make.
        """
        who = "VarianceTemperatureScaler.fit"
        continuous(pred, who)
        mean, var = mean_and_variance(pred, who)
        shape, device = mean.shape, mean.device
        y = target_like(y, shape, device, who)
        seen = torch.ones(shape, dtype=torch.bool, device=device)
        if mask is not None:
            seen = target_like(mask, shape, device, who).to(torch.bool)
        refuse_missing(who, "pred", mean, seen)
        residual = to_f64((y - mean).detach()[seen])
        v = to_f64(var.detach().expand(shape)[seen])
        if len(residual) < 2 or not bool(torch.isfinite(residual).all()):
            raise ValueError(f"{who} needs at least two targets, all finite; mask missing ones")
        if not bool((torch.isfinite(v) & (v > 0)).all()):
            raise ValueError(f"{who}: every predictive variance must be positive and finite")

        def per_target(value: ArrayLike, name: str) -> Tensor:
            t = to_tensor(value, device=device)
            t = t.expand(shape) if t.dim() == 0 else target_like(t, shape, device, f"{who} {name}")
            t = to_f64(t[seen])
            if not bool((t >= 0).all()) or (name == "inlier_prob" and not bool((t <= 1).all())):
                raise ValueError(f"{name} out of range")
            return t

        unit = float(median(v))  # numbers of order one for the optimizer, whatever the units
        r, log_v = residual / math.sqrt(unit), (v / unit).log()
        each, center = _map_params(_plain, _per_target(pred)), _plain(mean)
        gaussian, spot = type(each) is Normal, seen.to(center.device)
        each = scale_about(shift(each, -center), 0.0, unit**-0.5)
        far = torch.zeros_like(center).index_put((spot,), 30.0 * (0.5 * log_v).exp())
        smooth = gaussian or _is_smooth(each, far, spot)
        noise = (
            v.new_zeros(()) if target_var is None else per_target(target_var, "target_var") / unit
        )
        prior = None if inlier_prob is None else per_target(inlier_prob, "inlier_prob")
        if prior is not None and bool((prior == 1.0).all()):
            prior = None
        names = ["log_t"] + ["log_f"] * self.floor + ["c"] * self.power
        names += ["log_df"] * self.student_t

        def unpack(theta: Tensor) -> dict[str, Tensor]:
            p = {"log_t": theta[0], "log_f": -theta.new_tensor(math.inf), "c": theta.new_zeros(())}
            return p | dict(zip(names, theta.unbind()))

        def loss(theta: Tensor) -> Tensor:
            p = unpack(theta)
            total = (p["log_t"] + (1.0 + p["c"]) * log_v).exp() + p["log_f"].exp() + noise
            zero, scale = torch.zeros_like(r), total.sqrt()
            if self.student_t:
                log_p = student_t(p["log_df"].exp(), zero, scale).log_prob(r)
            elif gaussian:
                log_p = Normal(zero, scale, validate_args=False).log_prob(r)
            else:  # the score of a stretched prediction is that of the old one, further inside
                k = scale / (0.5 * log_v).exp()
                at = torch.zeros_like(center).index_put((spot,), r / k)
                if not smooth:
                    score = k * crps(each, at, reduction="none")[spot]
                    return (weight * score).sum() / weight.sum()
                log_p = log_density(each, at)[spot] - k.log()
            if prior is not None:
                log_q = -(r.max() - r.min()).log()
                log_p = torch.logaddexp(prior.log() + log_p, torch.log1p(-prior) + log_q)
            return -log_p.mean()

        weight = torch.ones_like(r) if prior is None else prior
        start = (weight * ((r.square() - noise).clamp_min(0.0) / log_v.exp())).sum() / weight.sum()
        first = {"log_t": float(start.clamp_min(1e-6).log()), "log_f": -1.0, "c": 0.0}
        theta = r.new_tensor([first.get(name, math.log(10.0)) for name in names])
        smooth = smooth and bool(loss(theta).isfinite())  # no target beyond a bound
        still = theta.new_tensor([-math.inf if name == "log_f" else 0.0 for name in names])
        if inlier_prob is None and (gaussian or smooth):  # no row has much say in a CRPS
            with torch.enable_grad():
                r.requires_grad_()
                (slope,) = torch.autograd.grad(loss(still), r)
                r = r.detach()
            alone = _alone((r * slope).abs())
            if len(alone):
                at = seen.nonzero()[alone]
                far = float((r.abs() / (0.5 * log_v).exp())[alone].min())
                warnings.warn(
                    f"{who} leaves out {len(alone)} of {len(r)} targets, at "
                    f"{at.squeeze(-1)[:3].tolist()}{' and others' * (len(alone) > 3)}: errors of "
                    f"{far:,.0f} predicted standard deviations or more would decide the fit alone. "
                    "If the labels are right, keep them with inlier_prob=1.",
                    skip_file_prefixes=_INSIDE,
                )
                seen = seen.index_put(tuple(at.T), seen.new_zeros(()))
                return self.fit(pred, y, seen, target_var=target_var, inlier_prob=1.0, rows=rows)
        if not gaussian or names != ["log_t"] or target_var is not None or prior is not None:
            theta = lbfgs(loss, theta, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-10)
        elif float(start) > 0:
            theta = start.log().reshape(1)
        if not (gaussian or smooth or self.student_t):  # a value of several quantiles is a kink
            theta = still if bool(loss(still) <= loss(theta)) else theta
        fitted = unpack(theta)
        self.temperature_ = float(fitted["log_t"].exp())
        self.floor_ = float(fitted["log_f"].exp()) * unit
        self.power_, self.unit_ = float(fitted["c"]), unit
        self.df_ = min(float(fitted["log_df"].exp()), 1e6) if self.student_t else math.inf
        self._rows = row_keys(pred, y, rows)
        return self

    @full_precision
    def __call__(self, pred: Distribution) -> Distribution:
        """The prediction with its new variance."""
        if self.temperature_ is None:
            raise not_fitted(self)
        who = "VarianceTemperatureScaler"
        continuous(pred, who)
        mean, var = mean_and_variance(pred, who)
        new = self.temperature_ * var * (var / self.unit_) ** self.power_ + self.floor_
        base = pred.base_dist if is_a(pred, Independent) else pred
        if type(base) is not Normal and not self.student_t:
            if (self.temperature_, self.floor_, self.power_) == (1.0, 0.0, 0.0):
                return mark(_map_params(lambda t: t, pred), pred, self)  # to the last digit
            ratio = (new / var.clamp_min(torch.finfo(var.dtype).tiny)).sqrt()
            return mark(scale_about(pred, mean, ratio), pred, self)
        scale = new.clamp_min(torch.finfo(var.dtype).tiny).sqrt()
        out: Distribution = Normal(mean, scale, validate_args=False)
        if self.student_t:
            out = student_t(torch.full_like(mean, self.df_), mean, scale)
        if pred.event_shape:
            out = Independent(out, len(pred.event_shape), validate_args=False)
        return mark(out, pred, self)
