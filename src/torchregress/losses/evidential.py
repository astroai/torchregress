"""Evidential regression: a prior over the Gaussian parameters, predicted by the network."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor
from torch.distributions import StudentT

from ..distributions._support import log_density
from ..utils.validation import validate_positive
from .base import DistributionLoss

__all__ = ["EvidentialRegressionLoss"]


class EvidentialRegressionLoss(DistributionLoss):
    r"""Student-t likelihood of a normal-inverse-gamma head, plus a penalty on evidence.

    The network predicts the parameters of a normal-inverse-gamma law over the mean and
    variance of a Gaussian,

    .. math::

        \sigma^2 \sim \mathrm{InvGamma}(\alpha, \beta), \qquad
        \mu \mid \sigma^2 \sim \mathcal N(\gamma, \sigma^2 / \nu),

    which integrates to a Student-t predictive for :math:`y`. The loss is its negative log
    likelihood plus :math:`\lambda` times the evidence placed on a wrong prediction:

    .. math::

        \ell = -\log t_{2\alpha}\!\left(y;\, \gamma, \frac{\beta (1 + \nu)}{\nu \alpha}\right)
            + \lambda\, |y - \gamma|\, (2\nu + \alpha) .

    :meth:`evidence` returns the four parameters. The usual split of the variance is
    :math:`\beta / (\alpha - 1)` for the noise and :math:`\beta / (\nu (\alpha - 1))` for the
    mean. The likelihood fixes only the Student-t, not :math:`\nu`, so the second depends on
    :math:`\lambda`: treat it as a score that ranks predictions, not as a variance.

    Args:
        coeff_nig: Weight :math:`\lambda \ge 0` of the penalty.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., 4 D]``: ``D`` values each of :math:`\gamma`, :math:`\nu`,
        :math:`\alpha` and :math:`\beta`, before the softplus that makes the last three
        positive; or a ``StudentT``, which has no penalty. ``target`` is ``[..., D]``.

    Example:
        >>> import torch
        >>> from torchregress.losses import EvidentialRegressionLoss
        >>> loss_fn = EvidentialRegressionLoss()
        >>> output = torch.nn.Linear(10, 4)(torch.randn(32, 10))
        >>> loss_fn(output, torch.randn(32)).shape
        torch.Size([])
        >>> gamma, nu, alpha, beta = loss_fn.evidence(output)
        >>> epistemic = beta / (nu * (alpha - 1))
        >>> loss_fn.distribution(output).stddev.shape
        torch.Size([32, 1])

    Reference:
        Amini et al. (2020), "Deep Evidential Regression", NeurIPS, arXiv:1910.02600.
        Meinert, Gawlikowski & Lavin (2023), "The Unreasonable Effectiveness of Deep
        Evidential Regression", AAAI, arXiv:2205.10060 (on :math:`\nu`).
    """

    accepts = (StudentT,)

    def __init__(self, coeff_nig: float = 0.01, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.coeff_nig = float(validate_positive(coeff_nig, "coeff_nig", allow_zero=True))
        self.proper = self.coeff_nig == 0.0

    def evidence(self, y_pred: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        r"""The parameters :math:`(\gamma, \nu, \alpha, \beta)`, each ``[..., D]``."""
        y_pred = self._outputs(y_pred)
        if y_pred.shape[-1] % 4:
            raise ValueError(
                f"y_pred needs 4 values per target on its last axis, got {tuple(y_pred.shape)}"
            )
        gamma, nu, alpha, beta = y_pred.chunk(4, dim=-1)
        return gamma, F.softplus(nu) + 0.01, F.softplus(alpha) + 1.01, F.softplus(beta) + 0.01

    def distribution(self, y_pred: Tensor) -> StudentT:
        gamma, nu, alpha, beta = self.evidence(y_pred)
        scale = (beta * (1.0 + nu) / (nu * alpha)).sqrt()
        return StudentT(2.0 * alpha, gamma, scale, validate_args=False)

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        if not isinstance(y_pred, Tensor) or not self.coeff_nig:
            return super().forward(y_pred, target, mask, weights)
        gamma, nu, alpha, _ = self.evidence(y_pred)
        target = self._observed_target(gamma, target, mask)
        penalty = (target - gamma).abs() * (2.0 * nu + alpha)
        loss = self.coeff_nig * penalty - log_density(self.distribution(y_pred), target)
        return self._reduce(loss, mask, weights)
