"""A contrastive regularizer for regression with rare target values.

See :mod:`torchregress.losses` for the established remedies: density weights, balanced MSE,
RankSim and Rank-N-Contrast.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from ..losses.base import BaseLoss
from ..utils.reduction import effective_weights
from ..utils.validation import validate_positive

__all__ = ["ConRLoss"]


class ConRLoss(BaseLoss):
    r"""ConR: push apart the features of rows that the model confuses.

    For an anchor :math:`j`, the positives :math:`P_j` are the rows with a target within the
    ``width`` :math:`\omega` of its own, and the negatives :math:`Q_j` those with a target
    farther away but a prediction within :math:`\omega`. With the cosine similarity
    :math:`s` of two feature vectors and the temperature :math:`\tau`,

    .. math::

        \ell_j = -\log \frac{1}{|P_j|} \frac{\sum_{i \in P_j} \exp(s_{ij} / \tau)}
        {\sum_{i \in P_j} \exp(s_{ij} / \tau)
         + \sum_{q \in Q_j} \eta_j |y_j - y_q| \exp(s_{jq} / \tau)},

    and zero for a row without positives or without negatives. The push :math:`\eta_j` is
    ``push`` times the weight of the row, which :class:`~torchregress.losses.DensityWeights`
    raises for rare targets. Add it to a regression loss:
    ``mse(p, y) + weight * conr(features, y, weights=balance(y), prediction=p)``.

    Args:
        width: Distance :math:`\omega` below which two targets, or two predictions, are alike.
        temperature: Temperature :math:`\tau`.
        push: Strength of the push per unit of the target.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``, over the rows.

    Shapes:
        ``y_pred`` holds the features ``[N, F]``; ``target``, ``prediction``, ``mask`` and
        ``weights`` are ``[N]`` or ``[N, 1]``.

    Example:
        >>> import torch
        >>> from torchregress.experimental.imbalanced import ConRLoss
        >>> y = torch.tensor([0.0, 0.1, 5.0, 5.1])
        >>> features = torch.tensor([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0], [0.1, 1.0]])
        >>> loss = ConRLoss(width=1.0, push=1.0)
        >>> loss(features, y, prediction=y)  # nothing is confused
        tensor(0.)
        >>> loss(features, y, prediction=torch.tensor([2.0, 0.1, 2.0, 5.1]))
        tensor(0.0170)

    Reference:
        Keramati, Meng & Evans (2024), "ConR: Contrastive Regularizer for Deep Imbalanced
        Regression", ICLR, arXiv:2309.06651.
    """

    def __init__(
        self,
        width: float,
        *,
        temperature: float = 0.2,
        push: float = 0.01,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        self.width = float(validate_positive(width, "width"))
        self.temperature = float(validate_positive(temperature, "temperature"))
        self.push = float(validate_positive(push, "push"))

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        *,
        prediction: Tensor,
    ) -> Tensor:
        z = self._outputs(y_pred)
        n = len(z)
        if z.dim() != 2 or target.numel() != n or prediction.numel() != n:
            raise ValueError(
                f"need features [N, F] with targets and predictions [N], got {tuple(z.shape)}, "
                f"{tuple(target.shape)} and {tuple(prediction.shape)}"
            )
        rows = effective_weights(z[:, 0].detach(), mask) > 0
        y, p = (torch.where(rows, t.detach().reshape(n).to(z), 0.0) for t in (target, prediction))
        eta = self.push * (torch.ones_like(y) if weights is None else weights.reshape(n).to(z))
        gap = (y[:, None] - y).abs()
        pairs = rows & rows[:, None] & ~torch.eye(n, dtype=torch.bool, device=z.device)
        positive = pairs & (gap < self.width)
        negative = pairs & (gap >= self.width) & ((p[:, None] - p).abs() < self.width)
        negative = negative & (eta[:, None] > 0)  # a row of weight 0 pushes nothing away
        anchor = (positive.any(1) & negative.any(1))[:, None]

        z = F.normalize(torch.where(rows[:, None], z, 0.0), dim=1)
        s = z @ z.T / self.temperature
        log_push = (eta[:, None] * gap).log()
        # A row that is no anchor gets finite terms, so that its zero has a finite gradient.
        pull = torch.where(positive | ~anchor, s, -math.inf).logsumexp(1)
        repel = torch.where(negative, s + log_push, torch.where(anchor, -math.inf, s)).logsumexp(1)
        loss = F.softplus(repel - pull) + positive.sum(1).clamp_min(1).log()
        return self._reduce(torch.where(anchor[:, 0], loss, 0.0), rows)

    def extra_repr(self) -> str:
        return (
            f"width={self.width}, temperature={self.temperature}, push={self.push}, "
            f"{super().extra_repr()}"
        )
