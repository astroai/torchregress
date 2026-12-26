"""Counts read out with Gaussian noise: the photon-counting detector likelihood."""

from __future__ import annotations

import math
from typing import Any, Optional, Union

import torch
import torch.nn as nn
from torch import Tensor
from torch.distributions import AffineTransform, Distribution, Normal, Poisson

from ..distributions.operators import convolve
from ..distributions.propagation import propagate
from ..utils.numerics import as_like
from ..utils.reduction import effective_weights
from ..utils.validation import validate_positive
from .base import DistributionLoss

__all__ = ["PoissonGaussianLoss"]


class PoissonGaussianLoss(DistributionLoss):
    r"""Negative log likelihood of a Poisson count read out with Gaussian noise.

    The expected count :math:`\lambda` is the prediction; the detector returns

    .. math::

        y = g K + b + \varepsilon, \qquad K \sim \mathrm{Poisson}(\lambda), \quad
        \varepsilon \sim \mathcal N(0, \sigma^2),

    so the loss is minus the log of the convolution

    .. math::

        p(y) = \sum_{k=0}^{\infty} \mathrm{Poisson}(k; \lambda)\;
               \mathcal N(y;\, g k + b,\, \sigma^2) .

    Use it for shot noise plus read noise: CCD and CMOS images, photon counting,
    microscopy. ``y`` is in output units, so it may be fractional or negative. At high counts
    the reading tends to :math:`\mathcal N(g\lambda + b,\, g^2\lambda + \sigma^2)`.

    :func:`~torchregress.distributions.convolve` takes the sum, with 32 terms around the most
    likely count whatever the rate, to a relative error below :math:`10^{-5}`.

    Args:
        gain: Output units per count :math:`g > 0`.
        offset: Bias level :math:`b`, in output units.
        read_noise_variance: :math:`\sigma^2 > 0`, in output units squared.
        learn_gain: Train the gain, starting from ``gain``.
        learn_offset: Train the offset, starting from ``offset``.
        learn_read_noise: Train the read-noise variance.
        log_input: ``y_pred`` is :math:`\log \lambda` instead of :math:`\lambda`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` and ``target`` have the same shape. ``gain``, ``offset`` and
        ``read_noise_variance`` can also be given per call, as tensors that broadcast to
        ``target`` (calibration maps); they replace the values of the module.

    Example:
        >>> import torch
        >>> from torchregress.losses import PoissonGaussianLoss
        >>> loss_fn = PoissonGaussianLoss(gain=2.0, offset=100.0, read_noise_variance=9.0)
        >>> expected_count = torch.tensor([3.0, 40.0])
        >>> loss_fn(expected_count, torch.tensor([104.5, 181.0]))
        tensor(2.9738)
        >>> loss_fn.distribution(expected_count).mean
        tensor([106., 180.])

    Reference:
        Snyder, Hammoud & White (1993), "Image recovery from data acquired with a
        charge-coupled-device camera", JOSA A 10, 1014-1023.
    """

    proper = True

    def __init__(
        self,
        gain: float = 1.0,
        offset: float = 0.0,
        read_noise_variance: float = 1.0,
        *,
        learn_gain: bool = False,
        learn_offset: bool = False,
        learn_read_noise: bool = False,
        log_input: bool = False,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        log_gain = math.log(validate_positive(float(gain), "gain"))
        log_var = math.log(validate_positive(float(read_noise_variance), "read_noise_variance"))
        # Fixed values stay Python floats: exact in float64 and free of any device.
        self.log_gain: Union[Tensor, float] = log_gain
        self.offset: Union[Tensor, float] = float(offset)
        self.log_read_noise_variance: Union[Tensor, float] = log_var
        if learn_gain:
            self.log_gain = nn.Parameter(torch.tensor(log_gain))
        if learn_offset:
            self.offset = nn.Parameter(torch.tensor(float(offset)))
        if learn_read_noise:
            self.log_read_noise_variance = nn.Parameter(torch.tensor(log_var))
        self.log_input = log_input

    def distribution(
        self,
        y_pred: Tensor,
        *,
        gain: Optional[Tensor] = None,
        offset: Optional[Tensor] = None,
        read_noise_variance: Optional[Tensor] = None,
    ) -> Distribution:
        """The distribution of the reading, in output units."""
        rate = self._outputs(y_pred)
        rate = rate.exp() if self.log_input else validate_positive(rate, "y_pred", allow_zero=True)

        def each(value: Union[Tensor, float]) -> Tensor:
            return as_like(value, rate).expand(rate.shape)

        g = each(self.log_gain).exp() if gain is None else validate_positive(each(gain), "gain")
        if read_noise_variance is None:
            variance = each(self.log_read_noise_variance).exp()
        else:
            variance = validate_positive(each(read_noise_variance), "read_noise_variance")
        noise = Normal(torch.zeros_like(rate), variance.sqrt() / g, validate_args=False)
        counts = convolve(Poisson(rate, validate_args=False), noise)
        return propagate(
            AffineTransform(each(self.offset if offset is None else offset), g), counts
        )

    def forward(
        self,
        y_pred: Any,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        *,
        gain: Optional[Tensor] = None,
        offset: Optional[Tensor] = None,
        read_noise_variance: Optional[Tensor] = None,
    ) -> Tensor:
        if not isinstance(y_pred, Distribution):
            if mask is not None:  # any prediction will do for a dead pixel
                y_pred = torch.where(effective_weights(y_pred, mask) > 0, y_pred, 1.0)
            y_pred = self.distribution(
                y_pred, gain=gain, offset=offset, read_noise_variance=read_noise_variance
            )
        return super().forward(y_pred, target, mask, weights)
