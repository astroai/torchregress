"""Losses that order the features of the rows by their distance in the target."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from .._predictions import rows2d
from ..utils.reduction import effective_weights
from ..utils.validation import validate_positive
from .base import BaseLoss

__all__ = ["RankNContrastLoss", "RankSimLoss"]


class RankNContrastLoss(BaseLoss):
    r"""Rank-N-Contrast: features of rows with close targets should be similar.

    For an anchor :math:`i` and another row :math:`j`, every row whose target is at least as
    far from :math:`y_i` as :math:`y_j` is a negative. With the similarity :math:`s` of two
    feature vectors and the temperature :math:`\tau`,

    .. math::

        \ell_i = \frac{1}{N - 1} \sum_{j \ne i} -\log \frac{\exp(s_{ij} / \tau)}
        {\sum_{k \in S_{ij}} \exp(s_{ik} / \tau)}, \qquad
        S_{ij} = \{k \ne i : \lvert y_i - y_k \rvert \ge \lvert y_i - y_j \rvert\} .

    It trains an encoder; fit a regression head on its features, or add a regression loss.

    Args:
        temperature: Temperature :math:`\tau`.
        similarity: ``"l2"``, minus the Euclidean distance, or ``"cosine"``.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``, over the anchors.

    Shapes:
        ``y_pred`` holds the features ``[N, F]``. ``target`` is ``[N]``, or ``[N, D]`` with
        the L1 distance between targets. ``mask`` and ``weights`` are ``[N]``; a masked row
        is neither an anchor nor a negative.

    Example:
        >>> import torch
        >>> from torchregress.losses import RankNContrastLoss
        >>> features = torch.tensor([[0.0], [1.0], [3.0]])
        >>> RankNContrastLoss()(features, torch.tensor([0.0, 1.0, 3.0]))  # ordered features
        tensor(0.2102)
        >>> RankNContrastLoss()(features, torch.tensor([0.0, 3.0, 1.0]))
        tensor(0.5436)

    Reference:
        Zha et al. (2023), "Rank-N-Contrast: Learning Continuous Representations for
        Regression", NeurIPS, arXiv:2210.01189.
    """

    def __init__(
        self, temperature: float = 2.0, similarity: str = "l2", reduction: str = "mean"
    ) -> None:
        super().__init__(reduction)
        self.temperature = float(validate_positive(temperature, "temperature"))
        if similarity not in ("l2", "cosine"):
            raise ValueError(f"similarity must be 'l2' or 'cosine', got {similarity!r}")
        self.similarity = similarity

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        z = self._outputs(y_pred)
        if z.dim() != 2 or target.shape[:1] != z.shape[:1]:
            raise ValueError(
                f"need features [N, F] and targets [N] or [N, D], got {tuple(z.shape)} and "
                f"{tuple(target.shape)}"
            )
        n, y = len(z), rows2d(target).to(z)
        if self.similarity == "l2":
            score = -torch.cdist(z, z)
        else:
            z = F.normalize(z, dim=-1)
            score = z @ z.T
        excluded = torch.eye(n, dtype=torch.bool, device=z.device)  # an anchor and itself
        if mask is not None:
            mask = mask.to(excluded).reshape(n)
            excluded = excluded | ~mask | ~mask.unsqueeze(1)
        # Rows from the farthest target to the nearest; the excluded ones sort last.
        distance = torch.cdist(y, y, p=1).masked_fill(excluded, -torch.inf)
        distance, order = distance.sort(dim=1, descending=True)
        score = (score / self.temperature).gather(1, order)
        # Negatives of the pair at a position: everything up to the last tie of its distance.
        last = torch.searchsorted(-distance, -distance, right=True) - 1
        pairs = distance > -torch.inf
        terms = (score.logcumsumexp(1).gather(1, last) - score).where(pairs, 0.0)
        loss = terms.sum(1) / pairs.sum(1).clamp_min(1)
        return self._reduce(loss.masked_fill(y.isnan().any(1), torch.nan), mask, weights)

    def extra_repr(self) -> str:
        return (
            f"temperature={self.temperature}, similarity={self.similarity!r}, "
            f"{super().extra_repr()}"
        )


class RankSimLoss(BaseLoss):
    r"""RankSim: neighbours in the target should be neighbours, in the same order, in the features.

    For an anchor :math:`i`, rank the :math:`M` distinct targets of the batch by their
    closeness to :math:`y_i`, and their features by their cosine similarity to those of
    :math:`i` (rank 1 is the closest). The loss compares the two rankings,

    .. math::

        \ell_i = \frac{1}{M} \sum_j \Delta_{ij}^2, \qquad
        \Delta_{ij} = \frac{\operatorname{rk}(s_i)_j - \operatorname{rk}(-|y_i - y|)_j}{M} .

    Ranks are piecewise constant, so their gradient is that of the blackbox interpolation of
    Vlastelica et al.: the similarities are moved to :math:`s_i + \lambda \Delta_i` and

    .. math::

        \frac{\partial \ell_i}{\partial s_i} \approx
        -\frac{2}{\lambda M} \cdot
        \frac{\operatorname{rk}(s_i) - \operatorname{rk}(s_i + \lambda \Delta_i)}{M} .

    Add it to a regression loss: ``mse(head(z), y) + weight * ranksim(z, y)``. It lets rare
    targets borrow from the ordering of the frequent ones.

    Args:
        interpolation: The largest move :math:`\lambda` of a similarity, which lies in
            :math:`[-1, 1]`. A larger value gives a denser gradient, a smaller one a gradient
            closer to the ranks.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` holds the features ``[N, F]`` and ``target`` is ``[N]`` or ``[N, 1]``.
        Rows with the same target count as one anchor with their mean feature, and share its
        loss. ``mask`` and ``weights`` are ``[N]``; a masked row takes no part in the ranks.

    Example:
        >>> import torch
        >>> from torchregress.losses import RankSimLoss
        >>> y = torch.tensor([0.0, 1.0, 3.0, 9.0])
        >>> features = torch.stack([(y / 10).cos(), (y / 10).sin()], dim=1)
        >>> RankSimLoss()(features, y)  # the features turn with the target
        tensor(0.)
        >>> RankSimLoss()(features, torch.tensor([0.0, 9.0, 3.0, 1.0]))
        tensor(0.1094)

    Reference:
        Gong, Mori & Tung (2022), "RankSim: Ranking Similarity Regularization for Deep
        Imbalanced Regression", ICML, arXiv:2205.15236. Vlastelica et al. (2020),
        "Differentiation of Blackbox Combinatorial Solvers", ICLR, arXiv:1912.02175.
    """

    def __init__(self, interpolation: float = 2.0, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.interpolation = float(validate_positive(interpolation, "interpolation"))

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        z = self._outputs(y_pred)
        if z.dim() != 2 or target.shape not in ((len(z),), (len(z), 1)):
            raise ValueError(
                f"need features [N, F] and targets [N], got {tuple(z.shape)} and "
                f"{tuple(target.shape)}"
            )
        w = effective_weights(z[:, 0].detach(), mask, weights)
        rows = effective_weights(w, mask) > 0
        y, label, count = target.reshape(-1)[rows].unique(return_inverse=True, return_counts=True)
        mean = z.new_zeros(len(y), z.shape[1]).index_add(0, label, z[rows])
        anchors = self._per_anchor(mean / count[:, None], y)
        loss = z.new_zeros(len(z)).masked_scatter(rows, anchors[label])
        per_label = w.new_zeros(len(z)).masked_scatter(rows, 1.0 / count[label].to(w))
        loss = loss.masked_fill(target.reshape(-1).isnan(), torch.nan)
        return self._reduce(loss, None, w * per_label)

    def _per_anchor(self, z: Tensor, y: Tensor) -> Tensor:
        z = F.normalize(z, dim=1)
        s = z @ z.T
        with torch.no_grad():
            m, rank = len(y), _normalized_ranks(s)
            delta = rank - _normalized_ranks(-(y[:, None] - y).abs().to(s))
            moved = _normalized_ranks(s + self.interpolation * delta)
            slope = (moved - rank) * 2.0 / (self.interpolation * max(m, 1))
        # The value of the ranks with the gradient of their interpolation.
        return delta.square().mean(1) + ((s - s.detach()) * slope).sum(1)

    def extra_repr(self) -> str:
        return f"interpolation={self.interpolation}, {super().extra_repr()}"


def _normalized_ranks(a: Tensor) -> Tensor:
    """Rank of each entry within its row, over the row length: 1/M for the largest."""
    order = a.sort(dim=1, descending=True).values
    larger = torch.searchsorted(-order, -a.contiguous())
    return (larger + 1).to(a) / a.shape[1]
