"""Output head for ordered classes."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["CORALHead"]


class CORALHead(nn.Module):
    r"""Cumulative logits of ``K`` ordered classes that share one slope.

    .. math::

        \operatorname{logit} P(y > k \mid x) = s\, (w^\top x + b_k), \qquad
        b_0 \ge b_1 \ge \dots \ge b_{K-2}, \quad s > 0 .

    The thresholds stay in order by construction, so the exceedance probabilities never
    cross. The factor :math:`s` adds nothing to the model: it lets Adam, whose steps have a
    fixed size, reach the large thresholds of well-separated classes. Train the head with
    :class:`~torchregress.losses.CumulativeLinkLoss`.

    Args:
        in_features: Number of input features.
        n_classes: Number of classes ``K``.

    Example:
        >>> import torch
        >>> from torchregress.models import CORALHead
        >>> CORALHead(in_features=8, n_classes=5)(torch.randn(3, 8)).shape
        torch.Size([3, 4])

    Reference:
        Cao, Mirjalili & Raschka (2020), "Rank Consistent Ordinal Regression for Neural
        Networks with Application to Age Estimation", Pattern Recognition Letters 140,
        325-331, arXiv:1901.07884.
    """

    def __init__(self, in_features: int, n_classes: int) -> None:
        super().__init__()
        if n_classes < 2:
            raise ValueError(f"n_classes must be at least 2, got {n_classes}")
        self.in_features, self.n_classes = int(in_features), int(n_classes)
        self.weight = nn.Parameter(torch.empty(1, self.in_features))
        self.bias = nn.Parameter(torch.empty(()))  # b_0
        self.raw_gaps = nn.Parameter(torch.empty(self.n_classes - 2))  # b_{k-1} - b_k
        self.log_scale = nn.Parameter(torch.empty(()))  # log s
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.log_scale)
        # Evenly spaced thresholds; the two end classes start with probability 1 / K.
        top = math.log(self.n_classes - 1)
        nn.init.constant_(self.bias, top)
        if self.n_classes > 2:
            gap = 2.0 * top / (self.n_classes - 2)
            nn.init.constant_(self.raw_gaps, math.log(math.expm1(gap)))

    def forward(self, x: Tensor) -> Tensor:
        below = F.pad(F.softplus(self.raw_gaps).cumsum(0), (1, 0))
        return self.log_scale.exp() * (F.linear(x, self.weight) + self.bias - below)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, n_classes={self.n_classes}"
