"""Ordered classes 0, 1, ..., K - 1."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Categorical

from ..utils.numerics import traced
from .base import BaseLoss

__all__ = ["CumulativeLinkLoss"]


class CumulativeLinkLoss(BaseLoss):
    r"""Loss for ordered classes, through the probabilities :math:`P(y > k)` of lying above each.

    For classes :math:`y \in \{0, \dots, K-1\}` the network outputs :math:`K - 1` logits
    :math:`z_k`, and :math:`\sigma(z_k)` is the probability that the class exceeds :math:`k`:

    .. math::

        \ell = -\frac{1}{K-1} \sum_{k=0}^{K-2} \bigl[ \mathbb 1\{y > k\} \log \sigma(z_k)
            + \mathbb 1\{y \le k\} \log(1 - \sigma(z_k)) \bigr].

    Errors by several classes cost more than errors by one, which cross-entropy on class
    logits ignores. A head with one shared slope (``CORALHead``) keeps the exceedance
    probabilities in order; with free logits, :meth:`distribution` puts them in order.

    Args:
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., K - 1]`` and ``target`` ``[...]``, holding class indices.

    Example:
        >>> import torch
        >>> from torchregress.losses import CumulativeLinkLoss
        >>> loss_fn = CumulativeLinkLoss()
        >>> logits = torch.tensor([[2.0, -1.0], [0.0, -3.0]])  # 3 classes
        >>> loss_fn(logits, torch.tensor([1, 0]))
        tensor(0.2955)
        >>> loss_fn.distribution(logits).probs
        tensor([[0.1192, 0.6119, 0.2689],
                [0.5000, 0.4526, 0.0474]])

    Reference:
        Cao, Mirjalili & Raschka (2020), "Rank consistent ordinal regression for neural
        networks with application to age estimation", Pattern Recognition Letters 140,
        325-331, arXiv:1901.07884.
    """

    proper = True
    _parameter_axes = 1

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        levels = y_pred.shape[-1]
        if not traced():
            index = (target >= 0) & (target <= levels) & (target == target.round())
            if not bool(index.all()):  # nor is NaN one
                raise ValueError(f"targets must be class indices 0 to {levels} for {levels} logits")
        above = target.unsqueeze(-1) > torch.arange(levels, device=target.device)
        return F.binary_cross_entropy_with_logits(y_pred, above.to(y_pred), reduction="none").mean(
            -1
        )

    def distribution(self, y_pred: Tensor) -> Categorical:
        """The predicted class probabilities."""
        exceed = torch.sigmoid(self._outputs(y_pred)).cummin(-1).values
        ends = exceed.new_ones(exceed.shape[:-1] + (1,))
        probs = torch.cat([ends, exceed], -1) - torch.cat([exceed, 0.0 * ends], -1)
        return Categorical(probs=probs, validate_args=False)
