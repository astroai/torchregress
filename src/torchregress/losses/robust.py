"""Losses that bound the pull of outliers, and two that focus on the worst rows or groups."""

from __future__ import annotations

import copy
import math
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..utils.numerics import as_like
from ..utils.reduction import by_row, effective_weights
from ..utils.validation import validate_positive
from .base import BaseLoss, WeightedMSELoss

__all__ = ["CVaRLoss", "GroupDROLoss", "RobustLoss", "TukeyBiweightLoss"]


def barron_rho(
    residual: Tensor, alpha: Union[Tensor, float], scale: Union[Tensor, float]
) -> Tensor:
    r"""Barron's :math:`\rho(r; \alpha, c)`, smooth in :math:`\alpha` through 0 and 2."""
    alpha = as_like(alpha, residual)
    # |alpha - 2| rounded off below 1e-4, which keeps the gradient at alpha = 2 finite.
    beta = torch.sqrt((alpha - 2.0).square() + 1e-8)
    lam = torch.log1p((residual / scale).square() / beta)
    u = alpha * lam / 2.0
    near_zero = (beta / 2.0) * lam * (1.0 + u / 2.0 + u * u / 6.0)
    safe = torch.where(alpha.abs() > 1e-2, alpha, 1.0)
    return torch.where(alpha.abs() > 1e-2, (beta / safe) * torch.expm1(u), near_zero)


def _log_partition(alpha: Tensor) -> Tensor:
    r""":math:`\log Z(\alpha) = \log \int e^{-\rho(r; \alpha, 1)}\,dr`, to about 1e-6.

    The trapezoid rule on :math:`r = \sinh t` converges exponentially for this integrand.
    """
    t = torch.linspace(0.0, 40.0, 129, dtype=alpha.dtype, device=alpha.device)
    log_cosh = F.softplus(2.0 * t) - t - math.log(2.0)
    width = torch.full_like(t, 2.0 * 40.0 / 128)
    width[0] = width[0] / 2.0
    return torch.logsumexp(log_cosh + width.log() - barron_rho(torch.sinh(t), alpha, 1.0), 0)


class RobustLoss(BaseLoss):
    r"""One robust loss from squared error to Cauchy and beyond (Barron 2019).

    For a residual :math:`r = \hat y - y`, a shape :math:`\alpha` and a scale :math:`c`,

    .. math::

        \rho(r; \alpha, c) = \begin{cases}
        \tfrac12 (r/c)^2 & \alpha = 2 \\
        \log\!\left(1 + \tfrac12 (r/c)^2\right) & \alpha = 0 \\
        \dfrac{|\alpha - 2|}{\alpha} \left[ \left( \dfrac{(r/c)^2}{|\alpha - 2|} + 1
        \right)^{\alpha/2} - 1 \right] & \text{otherwise.}
        \end{cases}

    The smaller :math:`\alpha`, the less an outlier pulls:

    ============  ==============================================================
    ``alpha``     loss
    ============  ==============================================================
    2             squared error
    1             pseudo-Huber :math:`\sqrt{1 + (r/c)^2} - 1` (also called Charbonnier)
    0             Cauchy, :math:`\log(1 + r^2 / 2c^2)`
    -2            Geman-McClure
    ============  ==============================================================

    With ``adaptive=True`` the shape :math:`\alpha \in (0, 2)` and the scale are trained with
    the model, by the negative log likelihood of the density that belongs to the loss,

    .. math::

        \ell = \rho(r; \alpha, c) + \log c + \log Z(\alpha),
        \qquad Z(\alpha) = \int e^{-\rho(r; \alpha, 1)}\,dr ,

    so the tails of the data choose the robustness. Give the optimiser
    ``loss_fn.parameters()`` as well. No density exists for :math:`\alpha < 0`.

    Args:
        alpha: Shape :math:`\alpha`, or its starting value in ``(0, 2)`` when adaptive.
        scale: Scale :math:`c > 0`, the residual size where the loss leaves the quadratic
            regime, or its starting value when adaptive.
        adaptive: Train the shape and the scale.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.losses import RobustLoss
        >>> r = torch.tensor([0.1, 1.0, 100.0])
        >>> for alpha in (2.0, 1.0, 0.0):
        ...     print(RobustLoss(alpha, reduction="none")(r, torch.zeros(3)))
        tensor([5.0000e-03, 5.0000e-01, 5.0000e+03])
        tensor([4.9876e-03, 4.1421e-01, 9.9005e+01])
        tensor([4.9875e-03, 4.0547e-01, 8.5174e+00])
        >>> loss_fn = RobustLoss(adaptive=True)
        >>> round(loss_fn.alpha.item(), 3), round(loss_fn.scale.item(), 3)
        (1.0, 1.0)

    Reference:
        Barron (2019), "A General and Adaptive Robust Loss Function", CVPR,
        arXiv:1701.03077.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        scale: float = 1.0,
        adaptive: bool = False,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        validate_positive(scale, "scale")
        self.adaptive = adaptive
        if not math.isfinite(alpha) or (adaptive and not 0.0 < alpha < 2.0):
            raise ValueError(f"alpha must be finite, and in (0, 2) when adaptive, got {alpha}")
        if adaptive:
            self._alpha_logit = nn.Parameter(torch.tensor(math.log(alpha / (2.0 - alpha))))
            self._log_scale = nn.Parameter(torch.tensor(math.log(scale)))
        else:
            self._alpha, self._scale = float(alpha), float(scale)

    @property
    def alpha(self) -> Union[float, Tensor]:
        """The shape: a tensor when trained."""
        return 2.0 * torch.sigmoid(self._alpha_logit) if self.adaptive else self._alpha

    @property
    def scale(self) -> Union[float, Tensor]:
        """The scale: a tensor when trained."""
        return self._log_scale.exp() if self.adaptive else self._scale

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        alpha, scale = as_like(self.alpha, y_pred), as_like(self.scale, y_pred)
        rho = barron_rho(y_pred - target, alpha, scale)
        return rho + scale.log() + _log_partition(alpha) if self.adaptive else rho


class TukeyBiweightLoss(BaseLoss):
    r"""Tukey's biweight: residuals beyond :math:`c` stop pulling altogether.

    .. math::

        \ell = \begin{cases} \frac{c^2}{6}\left[1 - \left(1 - (r/c)^2\right)^3\right]
        & |r| \le c \\ \frac{c^2}{6} & |r| > c \end{cases}

    The loss is not convex and rows with :math:`|r| > c` get no gradient, so start from a
    model trained with a convex loss.

    Args:
        c: Cut-off :math:`c`; 4.685 times the noise scale keeps 95% efficiency under
            Gaussian noise.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.losses import TukeyBiweightLoss
        >>> TukeyBiweightLoss(reduction="none")(torch.tensor([0.5, 10.0, 99.0]), torch.zeros(3))
        tensor([0.1236, 3.6582, 3.6582])

    Reference:
        Beaton & Tukey (1974), "The Fitting of Power Series, Meaning Polynomials,
        Illustrated on Band-Spectroscopic Data", Technometrics 16, 147-185.
    """

    def __init__(self, c: float = 4.685, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.c = float(validate_positive(c, "c"))

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        u = ((y_pred - target) / self.c).square().clamp_max(1.0)
        return self.c**2 / 6.0 * u * (3.0 - u * (3.0 - u))  # 1 - (1 - u)^3 without cancellation


def _unreduced(base_loss: Optional[BaseLoss]) -> BaseLoss:
    """A copy of the loss that shares its parameters and returns one value per entry."""
    loss = copy.copy(base_loss or WeightedMSELoss())
    loss.reduction = "none"
    return loss


def _row_losses(
    loss: BaseLoss,
    y_pred: Tensor,
    target: Tensor,
    mask: Optional[Tensor],
    weights: Optional[Tensor],
) -> tuple[Tensor, Tensor]:
    """The loss of each row, averaged over its observed targets, and the weight of the row: 0 if
    it has none. A joint loss gives one value for the observed targets of a row."""
    rows = loss(y_pred, target, mask=mask)
    if rows.dim() > 1:
        count = effective_weights(rows, mask).flatten(1).sum(-1)
        rows = rows.flatten(1).sum(-1) / count.clamp_min(1.0)
    return rows, effective_weights(rows, *by_row(rows, mask, weights))


class CVaRLoss(BaseLoss):
    r"""Conditional value at risk: the mean loss of the worst fraction of the rows.

    With row losses :math:`\ell_i` of weight :math:`w_i`,

    .. math::

        \operatorname{CVaR}_\alpha
            = \min_{t} \; t + \frac{1}{\alpha \sum_i w_i} \sum_i w_i\,(\ell_i - t)_+ ,

    which averages the largest losses until they hold a share :math:`\alpha` of the weight.
    It trains for the hard rows instead of the average one; :math:`\alpha = 1` is the plain
    mean.

    Args:
        alpha: Fraction :math:`\alpha \in (0, 1]` of the rows to average.
        base_loss: Any loss of this package or callable of it; its value per row (averaged
            over the targets of a row) is ranked. Default: :class:`WeightedMSELoss`.
        reduction: ``"mean"`` for the CVaR, ``"sum"`` for the weighted sum of the worst
            losses, ``"none"`` for the loss of each row.

    Example:
        >>> import torch
        >>> from torchregress.losses import CVaRLoss, WeightedL1Loss
        >>> r = torch.arange(10.0)
        >>> CVaRLoss(0.2, WeightedL1Loss())(r, torch.zeros(10))  # the mean of 8 and 9
        tensor(8.5000)

    Reference:
        Rockafellar & Uryasev (2000), "Optimization of conditional value-at-risk",
        Journal of Risk 2, 21-41.
    """

    def __init__(
        self, alpha: float = 0.1, base_loss: Optional[BaseLoss] = None, reduction: str = "mean"
    ) -> None:
        super().__init__(reduction)
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.base_loss = _unreduced(base_loss)

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        rows, w = _row_losses(self.base_loss, y_pred, target, mask, weights)
        if self.reduction == "none":
            return rows * w
        order = rows.detach().argsort(descending=True)
        rows, w = rows[order], w[order]
        budget = self.alpha * w.sum()
        taken = torch.minimum(w, (budget - (w.cumsum(0) - w)).clamp_min(0.0))
        total = (taken * rows).sum()
        if self.reduction == "sum":
            return total
        return total / budget.clamp_min(torch.finfo(budget.dtype).tiny)  # 0 if no row has weight

    def extra_repr(self) -> str:
        return f"alpha={self.alpha}, {super().extra_repr()}"


class GroupDROLoss(BaseLoss):
    r"""Group distributionally robust loss: train for the worst group instead of the average row.

    With the mean loss :math:`L_g` of the rows of group :math:`g` in the batch,

    .. math::

        \mathcal{L} = \sum_g q_g L_g, \qquad
        q_g \leftarrow \frac{q_g\, e^{\eta L_g}}{\sum_h q_h\, e^{\eta L_h}} .

    The group weights :math:`q` follow the groups that do badly, one step at every call in
    training mode, so that the model approaches
    :math:`\min_\theta \max_g L_g(\theta)`. A group can be a survey, a detector, or a range of
    the target: ``group=torch.bucketize(y, inner_edges)``.

    Unlike :class:`CVaRLoss`, which follows the worst single rows and so also their noise,
    the mean over a group averages the noise out. A group with noisier targets still gets
    more weight, since its loss cannot fall below the noise. A network that can fit every row
    fits every group, and the weights then change nothing: use weight decay or stop early
    (Sagawa et al.).

    Args:
        n_groups: Number of groups.
        step_size: Step :math:`\eta` of the group weights, in units of one over the loss.
        base_loss: Any loss of this package; its value per row, averaged over the targets of
            the row, is what a group averages. Default: :class:`WeightedMSELoss`.
        reduction: ``"mean"`` for :math:`\mathcal L`, ``"sum"`` for :math:`\mathcal L` times
            the total weight of the batch, ``"none"`` for the loss of each row.

    Shapes:
        ``group`` is ``[N]``, integers from 0 to ``n_groups - 1``. A group that is not in the
        batch adds nothing to the loss and keeps its weight up to the normalisation, so draw
        batches in which every group is common.

    Example:
        >>> import torch
        >>> from torchregress.losses import GroupDROLoss
        >>> loss_fn = GroupDROLoss(n_groups=2, step_size=0.5)
        >>> y_pred, y = torch.zeros(4), torch.tensor([0.0, 1.0, 2.0, 2.0])
        >>> loss_fn(y_pred, y, group=torch.tensor([0, 0, 1, 1]))
        tensor(3.4818)
        >>> loss_fn.group_weights  # the second group does worse
        tensor([0.1480, 0.8520])

    Reference:
        Sagawa et al. (2020), "Distributionally Robust Neural Networks for Group Shifts: On
        the Importance of Regularization for Worst-Case Generalization", ICLR,
        arXiv:1911.08731.
    """

    log_q: Tensor

    def __init__(
        self,
        n_groups: int,
        step_size: float = 0.01,
        base_loss: Optional[BaseLoss] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if n_groups < 1:
            raise ValueError(f"n_groups must be at least 1, got {n_groups}")
        self.step_size = float(validate_positive(step_size, "step_size"))
        self.base_loss = _unreduced(base_loss)
        self.register_buffer("log_q", torch.full((n_groups,), -math.log(n_groups)))

    @property
    def group_weights(self) -> Tensor:
        """The weights :math:`q` of the groups, which sum to one."""
        return self.log_q.exp()

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        *,
        group: Tensor,
    ) -> Tensor:
        rows, w = _row_losses(self.base_loss, y_pred, target, mask, weights)
        if group.shape != rows.shape or group.is_floating_point():
            raise ValueError(
                f"group must hold one integer per row, shape {tuple(rows.shape)}, got "
                f"{group.dtype} of shape {tuple(group.shape)}"
            )
        if self.reduction == "none":
            return rows * w
        group = torch.where(w > 0, group.to(rows.device), 0)  # a masked row may hold any group
        mass = rows.new_zeros(len(self.log_q)).index_add(0, group, w)
        total = rows.new_zeros(len(self.log_q)).index_add(0, group, w * rows)
        mean = total / torch.where(mass > 0, mass, 1.0)
        if self.training:
            log_q = self.log_q + self.step_size * mean.detach().to(self.log_q)
            self.log_q.copy_(log_q - log_q.logsumexp(0))
        objective = (self.group_weights.to(mean) * mean).sum()
        return objective * w.sum() if self.reduction == "sum" else objective

    def extra_repr(self) -> str:
        return f"n_groups={len(self.log_q)}, step_size={self.step_size}, {super().extra_repr()}"
