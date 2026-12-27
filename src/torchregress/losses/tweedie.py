"""Tweedie deviance: Gaussian, Poisson, Gamma and inverse Gaussian regression in one loss."""

from __future__ import annotations

import torch
from torch import Tensor

from ..utils.numerics import traced
from .base import BaseLoss

__all__ = ["TweedieLoss"]


class TweedieLoss(BaseLoss):
    r"""Unit deviance of the Tweedie family, whose variance grows as :math:`\mu^p`.

    .. math::

        d_p(y, \mu) = 2 \left[ \frac{y^{2-p}}{(1-p)(2-p)} - \frac{y\,\mu^{1-p}}{1-p}
            + \frac{\mu^{2-p}}{2-p} \right],
        \qquad \operatorname{Var}(y) = \phi\,\mu^p ,

    with the limits :math:`d_1 = 2\,[y \log(y/\mu) - y + \mu]` and
    :math:`d_2 = 2\,[\log(\mu/y) + y/\mu - 1]`. Its expectation is minimised by the
    conditional mean for every :math:`p`; :math:`p` sets how much a large target counts.

    =============  =========================  ===============================
    ``p``          distribution               targets
    =============  =========================  ===============================
    0              Gaussian                   any
    1              Poisson                    counts, :math:`y \ge 0`
    1 to 2         compound Poisson-Gamma     zeros and positive amounts
    2              Gamma                      :math:`y > 0`
    3              inverse Gaussian           :math:`y > 0`
    =============  =========================  ===============================

    The value equals scikit-learn's ``mean_tweedie_deviance``. At :math:`p = 1` it is the
    likelihood-ratio statistic of Baker and Cousins for binned counts.

    Args:
        p: Variance power, 0 or at least 1.
        log_input: ``y_pred`` is :math:`\log\mu` (default) instead of :math:`\mu`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.losses import TweedieLoss
        >>> mu, y = torch.tensor([1.0, 2.0]), torch.tensor([0.0, 3.0])
        >>> TweedieLoss(p=1.0, log_input=False, reduction="none")(mu, y)
        tensor([2.0000, 0.4328])
        >>> TweedieLoss(p=1.0, reduction="none")(mu.log(), y)
        tensor([2.0000, 0.4328])

    Reference:
        Jorgensen (1987), "Exponential Dispersion Models", JRSS-B 49, 127-162.
        Baker & Cousins (1984), "Clarification of the use of chi-square and likelihood
        functions in fits to histograms", Nucl. Instrum. Meth. 221, 437-442.
    """

    proper = True

    def __init__(self, p: float = 1.5, log_input: bool = True, reduction: str = "mean") -> None:
        super().__init__(reduction)
        if not (p == 0 or p >= 1):
            raise ValueError(f"no Tweedie distribution has variance power {p}: use 0 or p >= 1")
        self.p = float(p)
        self.log_input = log_input

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        p, y = self.p, target
        if p == 0:
            return ((y_pred.exp() if self.log_input else y_pred) - y).square()
        tiny = torch.finfo(y_pred.dtype).tiny
        log_mu = y_pred if self.log_input else y_pred.clamp_min(tiny).log()
        if p == 1:
            return 2.0 * (torch.xlogy(y, y) - y * log_mu - y + log_mu.exp())
        if p == 2:
            return 2.0 * (log_mu - y.log() + y * (-log_mu).exp() - 1.0)
        return 2.0 * (
            y ** (2.0 - p) / ((1.0 - p) * (2.0 - p))
            - y * ((1.0 - p) * log_mu).exp() / (1.0 - p)
            + ((2.0 - p) * log_mu).exp() / (2.0 - p)
        )

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        y_pred = self._outputs(y_pred)
        y = self._observed_target(y_pred, target, mask)
        if self.p and not traced():
            if bool((y <= 0).any() if self.p >= 2 else (y < 0).any()):
                sign = "positive" if self.p >= 2 else "nonnegative"
                raise ValueError(f"TweedieLoss(p={self.p:g}) needs {sign} targets")
        return self._reduce(self.elementwise(y_pred, y), mask, weights)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, log_input={self.log_input}, {super().extra_repr()}"
