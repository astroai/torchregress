"""Quantile and expectile losses: ``[..., Q]`` outputs, one level per entry of the last axis."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from ..distributions.empirical import QuantileDistribution
from ..utils.numerics import pinball
from ..utils.validation import validate_positive
from .base import BaseLoss

__all__ = ["MultiExpectileLoss", "MultiQuantileLoss"]

Levels = int | Sequence[float] | Tensor


def _checked_levels(levels: Levels, name: str) -> Tensor:
    if isinstance(levels, int):
        levels = torch.arange(1, levels + 1) / (levels + 1)
    out = torch.as_tensor(levels, dtype=torch.get_default_dtype()).reshape(-1)
    if out.numel() == 0 or not bool(((out > 0) & (out < 1)).all() & (out.diff() > 0).all()):
        raise ValueError(f"{name} must be strictly increasing inside (0, 1), got {out.tolist()}")
    return out


class _LevelLoss(BaseLoss):
    """Mean loss over levels, plus a penalty on outputs that decrease from level to level."""

    proper = True
    _parameter_axes = 1

    def __init__(self, crossing_penalty: float, reduction: str) -> None:
        super().__init__(reduction)
        self.crossing_penalty = float(
            validate_positive(crossing_penalty, "crossing_penalty", allow_zero=True)
        )

    def _with_penalty(self, loss: Tensor, y_pred: Tensor) -> Tensor:
        if not self.crossing_penalty:
            return loss
        return loss + self.crossing_penalty * F.relu(-y_pred.diff(dim=-1)).sum(-1)


class MultiQuantileLoss(_LevelLoss):
    r"""Pinball loss of one or several quantiles.

    For predicted quantiles :math:`q_1, \dots, q_Q` at levels :math:`\tau_k`,

    .. math::

        \ell = \frac{1}{Q} \sum_{k=1}^{Q} \max\{\tau_k (y - q_k),\, (\tau_k - 1)(y - q_k)\}
            + \lambda \sum_{k=1}^{Q-1} (q_k - q_{k+1})_+ .

    The first term is minimised by the conditional quantiles; with many equally spaced
    levels, twice its value approaches the CRPS. The second penalises crossed quantiles.

    Args:
        quantiles: Strictly increasing levels :math:`\tau_k \in (0, 1)`, or their number
            :math:`Q` for :math:`\tau_k = k / (Q + 1)`. Default: 0.05, 0.10, ..., 0.95.
        crossing_penalty: :math:`\lambda \ge 0`. :meth:`distribution` sorts the quantiles,
            so crossings never reach a prediction; the penalty discourages them in training.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., Q]`` and ``target`` ``[...]``: ``[N, Q]`` for one target,
        ``[N, D, Q]`` for ``D`` targets.

    Example:
        >>> import torch
        >>> from torchregress.losses import MultiQuantileLoss
        >>> loss_fn = MultiQuantileLoss([0.1, 0.5, 0.9])
        >>> y_pred = torch.tensor([[-1.0, 0.0, 1.0], [0.0, 1.0, 2.0]])
        >>> loss_fn(y_pred, torch.tensor([0.0, 3.0]))
        tensor(0.4000)
        >>> loss_fn.distribution(y_pred).icdf(torch.tensor(0.5))
        tensor([0., 1.])

    Reference:
        Koenker & Bassett (1978), "Regression Quantiles", Econometrica 46, 33-50.
    """

    quantiles: Tensor

    def __init__(
        self, quantiles: Levels = 19, crossing_penalty: float = 0.0, reduction: str = "mean"
    ) -> None:
        super().__init__(crossing_penalty, reduction)
        self.register_buffer("quantiles", _checked_levels(quantiles, "quantiles"))
        self.n_outputs = self.quantiles.numel()

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        loss = pinball(y_pred, target.unsqueeze(-1), self.quantiles).mean(-1)
        return self._with_penalty(loss, y_pred)

    def distribution(self, y_pred: Tensor) -> QuantileDistribution:
        """The predictive distribution through the predicted quantiles (two or more)."""
        y_pred = self._outputs(y_pred)
        return QuantileDistribution(self.quantiles, y_pred, validate_args=False)


class MultiExpectileLoss(_LevelLoss):
    r"""Asymmetric squared error of one or several expectiles.

    For predicted expectiles :math:`e_1, \dots, e_K` at levels :math:`\tau_k`,

    .. math::

        \ell = \frac{1}{K} \sum_{k=1}^{K} \bigl|\tau_k - \mathbb 1\{y < e_k\}\bigr| (y - e_k)^2
            + \lambda \sum_{k=1}^{K-1} (e_k - e_{k+1})_+ .

    The 0.5 expectile is the mean. Expectiles react to the size of the tail errors, where
    quantiles only count them, and they are the one coherent and elicitable risk measure.

    Args:
        expectiles: Strictly increasing levels :math:`\tau_k \in (0, 1)`, or their number, as in
            :class:`MultiQuantileLoss`. Default: 0.05, 0.10, ..., 0.95.
        crossing_penalty: :math:`\lambda \ge 0`, the weight of the crossing penalty.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., K]`` and ``target`` ``[...]``, as in :class:`MultiQuantileLoss`.

    Example:
        >>> import torch
        >>> from torchregress.losses import MultiExpectileLoss
        >>> loss_fn = MultiExpectileLoss([0.1, 0.5, 0.9])
        >>> loss_fn(torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([2.0]))
        tensor(0.0667)

    Reference:
        Newey & Powell (1987), "Asymmetric Least Squares Estimation and Testing",
        Econometrica 55, 819-847.
    """

    expectiles: Tensor

    def __init__(
        self, expectiles: Levels = 19, crossing_penalty: float = 0.0, reduction: str = "mean"
    ) -> None:
        super().__init__(crossing_penalty, reduction)
        self.register_buffer("expectiles", _checked_levels(expectiles, "expectiles"))
        self.n_outputs = self.expectiles.numel()

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        residual = target.unsqueeze(-1) - y_pred
        tau = self.expectiles.to(y_pred)
        weight = torch.where(residual < 0, 1.0 - tau, tau)
        return self._with_penalty((weight * residual.square()).mean(-1), y_pred)
