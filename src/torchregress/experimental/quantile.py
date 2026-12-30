"""Adaptive quantile regression: the quantiles of targets that are smoothed by a learned scale."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ..distributions.empirical import QuantileDistribution
from ..losses.base import BaseLoss
from ..losses.quantile import Levels, _checked_levels
from ..utils.validation import validate_positive

__all__ = ["AdaptiveQuantileLoss"]


class AdaptiveQuantileLoss(BaseLoss):
    r"""Adaptive quantile regression (AdaQR): pinball loss with learned target smoothing.

    The model predicts ``Q`` quantiles :math:`q_1 \le \dots \le q_Q` at levels
    :math:`\tau_i` plus one extra output that sets a per-input smoothing scale
    :math:`\sigma_\ell(x)`. The observed target is replaced by the Gaussian
    :math:`\mathcal N(y, \sigma_\ell^2)` and the loss is half the squared energy
    distance between the predicted quantile distribution :math:`F` and that Gaussian,
    plus a penalty on the scale (Rudenko et al. 2026, eq. 1):

    .. math::

        \ell = \frac{1}{Q}\sum_{i=1}^{Q}\Big[(q_i - y)\big(2\Phi(z_i) - 1\big)
            + 2\sigma_\ell\,\varphi(z_i) + (2\tau_i - 1)(y - q_i)\Big]
            - \frac{\sigma_\ell}{\sqrt{\pi}} + \lambda\,\sigma_\ell,
        \qquad z_i = \frac{q_i - y}{\sigma_\ell}.

    As :math:`\sigma_\ell \to 0` the loss is twice
    :class:`~torchregress.losses.MultiQuantileLoss`. Larger
    :math:`\sigma_\ell` makes the quantile updates less sensitive to single labels,
    and under Gaussian noise the optimal :math:`\sigma_\ell^2` is proportional to
    :math:`\operatorname{Var}[y \mid x]` (the paper's Proposition 1). The aim is to
    slow overfitting in noisy regions while quiet regions keep learning, so that one
    early-stopping epoch suits both. The scale is only used in training; the paper's point
    prediction is the mean of the predicted quantiles, ``y_pred[..., :-1].mean(-1)``. On the
    tables of our benchmark its errors were level with those of the plain quantile loss.

    Args:
        quantiles: Ascending quantile levels, or an integer ``Q`` for the ``Q``
            equally spaced levels ``(i - 1/2) / Q``. The paper uses 999 levels from
            0.001 to 0.999.
        scale_penalty: :math:`\lambda \ge 0`. The authors' code tunes
            ``regularizer = 1 - lambda * sqrt(pi)`` instead; their tuned values span
            about 0.01 to 0.7, i.e. :math:`\lambda` from about 0.17 to 0.56.
        scale_offset: Added to the raw scale output before
            :math:`\sigma_\ell = |a(x) + b_0| + \epsilon`, so that a head
            initialised near zero starts at :math:`\sigma_\ell \approx b_0` (the
            paper starts at 0.5, in standardised target units).
        min_scale: :math:`\epsilon`, the floor of :math:`\sigma_\ell`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., Q + 1]``: the quantiles, then the raw scale. ``target`` is
        ``[...]``, as in :class:`~torchregress.losses.MultiQuantileLoss`.

    Example:
        >>> import torch
        >>> from torchregress.experimental.quantile import AdaptiveQuantileLoss
        >>> loss_fn = AdaptiveQuantileLoss(quantiles=3, scale_penalty=0.4)
        >>> y_pred = torch.tensor([[-1.0, 0.0, 1.0, 0.0]])  # 3 quantiles + raw scale
        >>> loss_fn(y_pred, torch.tensor([0.2]))
        tensor(0.2923)
        >>> loss_fn.distribution(y_pred).icdf(torch.tensor(0.5))
        tensor([0.])

    Reference:
        Rudenko et al. (2026), arXiv:2610.13909.
    """

    proper = False  # fits the quantiles of a smoothed target
    _parameter_axes = 1
    quantiles: Tensor

    def __init__(
        self,
        quantiles: int | Levels = 99,
        scale_penalty: float = 0.4,
        scale_offset: float = 0.5,
        min_scale: float = 1e-5,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if isinstance(quantiles, int):
            quantiles = (torch.arange(quantiles) + 0.5) / max(quantiles, 1)
        self.register_buffer("quantiles", _checked_levels(quantiles, "quantiles"))
        self.n_outputs = self.quantiles.numel() + 1
        self.scale_penalty = float(validate_positive(scale_penalty, "scale_penalty", True))
        self.scale_offset = float(scale_offset)
        self.min_scale = float(validate_positive(min_scale, "min_scale"))

    def _split(self, y_pred: Tensor) -> tuple[Tensor, Tensor]:
        """Quantiles ``[..., Q]`` and smoothing scale ``[...]`` of a network output."""
        y_pred = self._outputs(y_pred)
        return y_pred[..., :-1], (y_pred[..., -1] + self.scale_offset).abs() + self.min_scale

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        q, sigma = self._split(y_pred)
        err = q - target.unsqueeze(-1)
        z = err / sigma.unsqueeze(-1)
        smoothed_abs = err * torch.erf(z / math.sqrt(2.0)) + sigma.unsqueeze(-1) * math.sqrt(
            2.0 / math.pi
        ) * torch.exp(-0.5 * z.square())
        per_level = smoothed_abs - (2.0 * self.quantiles.to(q) - 1.0) * err
        return per_level.mean(-1) + (self.scale_penalty - 1.0 / math.sqrt(math.pi)) * sigma

    def distribution(self, y_pred: Tensor) -> QuantileDistribution:
        """The predictive distribution through the predicted quantiles."""
        return QuantileDistribution(self.quantiles, self._split(y_pred)[0], validate_args=False)
