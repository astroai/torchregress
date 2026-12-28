r"""Recalibration of joint predictive distributions on held-out rows.

``recal.fit(dist, y)`` takes the predictions and targets of calibration rows, and
``recal(dist)`` corrects any prediction of the same model:

* :class:`ScaleRecalibrator` widens or narrows each target by one factor. The cheapest
  correction, for a model that is over- or under-confident by about as much everywhere.
* :class:`~torchregress.calibration.PITCalibrator` gives each target the CDF that its
  calibration rows ask for, which corrects shapes too. It has a finite-sample guarantee.
* :class:`LatentRecalibrator` corrects how far the residuals lie from the centre, over all
  targets together (Dheur and Ben Taieb 2025).

The first two leave the dependence between targets unchanged. None gives calibration at each
individual :math:`x`: they correct what is wrong on average over the calibration rows, for test
rows exchangeable with them.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import torch
from numpy.typing import ArrayLike
from scipy.special import gammaincinv
from torch import Tensor
from torch.distributions import Distribution
from torch.types import _size

from .._rows import mark, not_fitted, records_fit, row_keys
from .._state import _Saved
from ..distributions._recalibrated import _Spline, score_map
from ..distributions.pytree import _register
from ..utils.numerics import full_precision, lbfgs, normal_cdf, to_f64
from ..utils.validation import refuse_missing
from .predictive import JointPredictive, as_joint, rescale

__all__ = ["LatentRecalibrator", "ScaleRecalibrator"]

_LOG_TINY = -700.0  # log of the smallest latent norm (exp(-700) > 0 in float64)


def _targets(joint: JointPredictive, y: Any) -> Tensor:
    """Targets ``[n, d]`` in the dtype and on the device of ``joint``."""
    y = joint._check(y)
    if y.dim() != 2:
        raise ValueError(f"y must be [n, d], got {tuple(y.shape)}")
    return y


# ═══════════════════════════════════════════════════════════════════════════════
# per-target scale
# ═══════════════════════════════════════════════════════════════════════════════


class ScaleRecalibrator(_Saved):
    r"""One scale factor per target about the centre of the prediction.

    The recalibrated distribution is the law of

    .. math::
        Y' = c(x) + s \odot \big(Y - c(x)\big), \qquad Y \sim p(\cdot \mid x),

    with factors :math:`s \in \mathbb R^d_{>0}` shared by all rows, and :math:`c(x)` the
    ``center`` of :class:`~torchregress.joint.JointPredictive`: the mean or, for a flow, the image
    of the latent origin, which costs no draws. Its density is
    :math:`\log p'(y) = \log p\big(c + (y - c) / s\big) - \sum_j \log s_j` and its covariance
    :math:`S\, \Sigma(x)\, S` with :math:`S = \mathrm{diag}(s)`. The factors are

    * ``"variance"``: :math:`s_j^2 = \frac1{n_j}\sum_i (y_{ij} - c_{ij})^2 / \mathbb E\big[
      (Y_{ij} - c_{ij})^2\big]` over the :math:`n_j` rows where target ``j`` is observed;
    * ``"nll"``: the :math:`s` with the highest log density of the calibration rows, found by
      L-BFGS on :math:`\log s`, and by a search that compares values where the density has steps,
      as between quantiles. It needs a density, and exact marginals where targets are missing.

    A target whose residuals are all zero keeps :math:`s_j = 1`, and a row whose prediction has no
    spread in a target, which no factor changes, does not count for it.

    Args:
        objective: ``"variance"`` or ``"nll"``.

    Attributes:
        scale_: Fitted factors ``[d]``.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import ScaleRecalibrator
        >>> _ = torch.manual_seed(0)
        >>> y = 2.0 * torch.randn(400, 2)  # the true spread is 2
        >>> too_narrow = MultivariateNormal(torch.zeros(400, 2), torch.eye(2))
        >>> recal = ScaleRecalibrator().fit(too_narrow, y)
        >>> recal.scale_.round(decimals=1)  # about 2 per target
        tensor([1.9000, 2.2000])
        >>> recal(too_narrow).batch_shape
        torch.Size([400])
    """

    def __init__(self, objective: Literal["variance", "nll"] = "variance") -> None:
        if objective not in ("variance", "nll"):
            raise ValueError(f"objective must be 'variance' or 'nll', got {objective!r}")
        self.objective = objective
        self.scale_: Tensor | None = None
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    @records_fit
    def fit(
        self,
        dist: Distribution,
        y: ArrayLike,
        mask: ArrayLike | None = None,
        *,
        rows: ArrayLike | None = None,
    ) -> ScaleRecalibrator:
        """Fit the factors on held-out rows.

        Args:
            dist: Their predictions.
            y: Their targets ``[n, d]``.
            mask: ``True`` for observed targets.
            rows: Integer ids of the rows, for the check that conformal predictors make.
        """
        joint = as_joint(dist)
        y = _targets(joint, y)
        if mask is None:
            seen = torch.ones_like(y, dtype=torch.bool)
        else:
            seen = joint._check_mask(y, mask, density=self.objective == "nll")
        refuse_missing("ScaleRecalibrator.fit", "y", y, seen)
        if not bool(seen.any(0).all()):
            raise ValueError("every target needs at least one observed calibration value")
        with torch.no_grad():
            var = joint.variance if self.objective == "variance" else None
            centre = joint.center.detach()
            spread = torch.ones_like(y) if var is None else var + (joint.mean - centre).square()
            rounding = 0.0 if var is None else torch.finfo(y.dtype).eps * centre
        refuse_missing("ScaleRecalibrator.fit", "dist", centre, seen)
        if var is not None and not bool((var.isfinite() | ~seen).all()):
            raise ValueError(
                "ScaleRecalibrator.fit: some predictions have no finite variance; use "
                "objective='nll'"
            )
        resid = torch.where(seen, y - centre, 0.0)
        told = seen & (spread > rounding * rounding)
        ratio = torch.where(told, resid.square() / spread, 0.0).sum(0) / told.sum(0)
        free = torch.isfinite(ratio) & (ratio > 0)
        scale = torch.where(free, ratio.sqrt(), 1.0)
        if self.objective == "nll":
            if not joint.has_density:
                raise ValueError("objective='nll' needs a prediction with a density")

            def loss(log_s: Tensor) -> Tensor:
                log_p = joint.log_prob(centre + resid / log_s.exp(), None if mask is None else seen)
                return -(log_p - torch.where(seen, log_s, 0.0).sum(-1)).mean()

            scale = self._minimise(loss, free.to(ratio)).exp()
        self.scale_ = scale.detach()
        self._rows = row_keys(dist, y, rows)
        return self

    def _minimise(self, loss: Callable[[Tensor], Tensor], free: Tensor) -> Tensor:
        """``log s`` with the lowest ``loss``, zero where ``free`` is (and one elsewhere)."""

        def value(log_s: Tensor) -> float:
            with torch.no_grad():
                out = float(loss(log_s))
            return out if math.isfinite(out) else math.inf

        none = torch.zeros_like(free)
        fitted = free * lbfgs(lambda t: loss(free * t), none, max_iter=100)
        best_value, best = min(((value(t), t) for t in (fitted, none)), key=lambda pair: pair[0])

        # A density with steps, as between quantiles, has only the slope of the Jacobian. The
        # values along a common factor then show another one: search by values there.
        at = best.clone().requires_grad_()
        with torch.enable_grad():
            slope = float((free * torch.autograd.grad(loss(at), at)[0]).sum())
        rise = (value(best + 0.05 * free) - value(best - 0.05 * free)) / 0.1
        if abs(rise - slope) <= 0.1 * (float(free.sum()) + abs(slope)):
            return best
        single = torch.eye(len(free)).to(free)[free > 0] if len(free) <= 64 else []
        for size in (0.4, 0.2, 0.1, 0.05, 0.025):
            moved = True
            while moved:
                moved = False
                for step in (free, *single):
                    for trial in (best + size * step, best - size * step):
                        new = value(trial)
                        if new < best_value - 1e-9:
                            best, best_value, moved = trial, new, True
                            break
        return best

    @full_precision
    def __call__(self, dist: Distribution) -> Distribution:
        """The law of :math:`c + s \\odot (Y - c)`, with all that ``dist`` can do."""
        if self.scale_ is None:
            raise not_fitted(self)
        joint, d = as_joint(dist), len(self.scale_)
        if joint.event_dim != d:
            raise ValueError(f"dist has {joint.event_dim} targets, the fitted one had {d}")
        centre = joint.center
        scale = self.scale_.to(centre)
        return mark(rescale(joint, (1.0 - scale) * centre, scale), dist, self)


# ═══════════════════════════════════════════════════════════════════════════════
# latent norm
# ═══════════════════════════════════════════════════════════════════════════════


def _latent_joint(dist: Distribution) -> JointPredictive:
    joint = as_joint(dist)
    if not joint.has_latent:
        raise ValueError(f"{type(dist).__name__} has no map to a standard-normal latent space")
    return joint


def _log_norm(z: Tensor) -> Tensor:
    return to_f64(z).norm(dim=-1).log().clamp_min(_LOG_TINY)


class LatentRecalibratedJoint(JointPredictive):
    r"""A predictive whose latent norm went through an increasing map :math:`r`.

    With :math:`T` the latent map of ``base`` and
    :math:`R(z) = r(\lVert z\rVert)\, z / \lVert z\rVert`, it is the law of
    :math:`T^{-1}(R(Z))` for :math:`Z \sim \mathcal N(0, I_d)`, with latent map
    :math:`R^{-1} \circ T`. The radial map stretches one direction by :math:`r'(l)` and
    :math:`d - 1` by :math:`r(l) / l`, so with :math:`l' = \lVert T(y)\rVert` and
    :math:`l = r^{-1}(l')`

    .. math::
        \log f'(y) = \log f(y) - \tfrac12(l^2 - l'^2) - (d - 1)\log\frac{l'}{l} - \log r'(l).

    ``spline`` holds :math:`g` in :math:`\log r = g(\log l)`, where the last two terms are
    :math:`-d \log(l' / l) - \log g'(\log l)`.
    """

    has_latent = has_rsample = True

    def __init__(self, base: JointPredictive, spline: _Spline) -> None:
        self.base, self.spline = base, spline
        super().__init__(base.batch_shape, base.event_shape)
        self.has_density = base.has_density

    def _radial(self, z: Tensor, inverse: bool) -> Tensor:
        log_norm = _log_norm(z)
        ratio = (self.spline(log_norm, inverse)[0] - log_norm).exp()
        return (to_f64(z) * ratio.unsqueeze(-1)).to(z)

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(sample_shape)
        return self.from_latent(torch.randn(shape, device=self.device, dtype=self.dtype))

    def to_latent(self, y: Tensor) -> Tensor:
        return self._radial(self.base.to_latent(self._check(y)), inverse=True)

    def from_latent(self, z: Tensor) -> Tensor:
        return self.base.from_latent(self._radial(self._check(z), inverse=False))

    def log_prob(self, value: Tensor, mask: Tensor | None = None) -> Tensor:
        y = self._check(value)
        if mask is not None:
            self._check_mask(y, mask)  # raises: a radial map mixes the targets
        log_new = _log_norm(self.base.to_latent(y))
        log_old, log_slope = self.spline(log_new, inverse=True)
        change = 0.5 * ((2.0 * log_new).exp() - (2.0 * log_old).exp())
        change = change - self.event_dim * (log_new - log_old) - log_slope
        return self.base.log_prob(y) + change.to(y)


_register(
    LatentRecalibratedJoint,
    lambda d: (("base",), [d.base], d.spline),
    lambda c, spline: LatentRecalibratedJoint(c[0], spline),
    dump=lambda spline: spline.args,
    load=lambda args: _Spline(*args),
)


class LatentRecalibrator(_Saved):
    r"""Recalibrates the norm of the latent residuals (Dheur and Ben Taieb 2025).

    For a prediction with a latent map :math:`T` to a standard normal, the norm
    :math:`L = \lVert T(Y; X)\rVert_2` follows the :math:`\chi_d` distribution when the
    prediction is calibrated. ``fit`` estimates the CDF :math:`\hat F_L` of :math:`L` on
    calibration rows, and the recalibrated distribution is the law of

    .. math::
        T^{-1}\!\left(r(\lVert Z\rVert)\,\frac{Z}{\lVert Z\rVert}\right), \quad
        Z \sim \mathcal N(0, I_d), \qquad r(l) = \hat F_L^{-1}\big(F_{\chi_d}(l)\big),

    whose latent norm has CDF :math:`\hat F_L`. It keeps the density and the latent map. In
    :math:`\log l` and :math:`\log r`, the map is a monotone rational-quadratic spline from the
    :math:`\chi_d` quantiles at the levels :math:`k / (n + 1)` to the :math:`k`-th smallest of the
    ``n`` norms, at the ranks :math:`k` that :class:`~torchregress.calibration.PITCalibrator`
    takes, and linear (a power law) beyond them.

    The map is radial: it corrects over- and under-confidence and the weight of the tails, not
    the direction or shape of the residuals, and it is fitted on average over :math:`x`.

    Args:
        n_knots: Number of knots :math:`K`. Default: about :math:`\sqrt n / 2`, between 10 and
            100. The noise of the density grows like :math:`\sqrt{K / n}`.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import LatentRecalibrator
        >>> from torchregress.metrics import nll
        >>> _ = torch.manual_seed(0)
        >>> y = 1.5 * torch.randn(400, 2)
        >>> pred = MultivariateNormal(torch.zeros(400, 2), torch.eye(2))
        >>> recal = LatentRecalibrator().fit(pred, y)
        >>> bool(nll(recal(pred), y) < nll(pred, y))
        True

    References:
        - Dheur, V., & Ben Taieb, S. (2025). Multivariate Latent Recalibration for Conditional
          Normalizing Flows. *NeurIPS*. https://arxiv.org/abs/2505.16636
    """

    def __init__(self, n_knots: int | None = None) -> None:
        if n_knots is not None and n_knots < 2:
            raise ValueError("n_knots must be at least 2")
        self.n_knots = n_knots
        self.spline_: _Spline | None = None
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    @records_fit
    def fit(
        self, dist: Distribution, y: ArrayLike, *, rows: ArrayLike | None = None
    ) -> LatentRecalibrator:
        """Fit ``r`` on held-out rows.

        Args:
            dist: Their predictions, with a latent space.
            y: Their targets ``[n, d]``.
            rows: Integer ids of the rows, for the check that conformal predictors make.
        """
        joint = _latent_joint(dist)
        y = _targets(joint, y)
        refuse_missing("LatentRecalibrator.fit", "y", y)
        with torch.no_grad():
            norm = _log_norm(joint.to_latent(y))
        refuse_missing("LatentRecalibrator.fit", "dist", norm)
        found = score_map(norm, self.n_knots)
        half = gammaincinv(0.5 * joint.event_dim, normal_cdf(found.y).numpy())
        self.spline_ = _Spline(0.5 * (2.0 * torch.as_tensor(half)).log(), found.x, found.args[2])
        self._rows = row_keys(dist, y, rows)
        return self

    @full_precision
    def __call__(self, dist: Distribution) -> Distribution:
        """The recalibrated distribution, with a density where ``dist`` has one."""
        if self.spline_ is None:
            raise not_fitted(self)
        return mark(LatentRecalibratedJoint(_latent_joint(dist), self.spline_), dist, self)
