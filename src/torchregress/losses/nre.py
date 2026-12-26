r"""Neural ratio estimation: learn a likelihood ratio by classification.

A classifier :math:`s(\theta, x)` that tells pairs drawn together,
:math:`(\theta, x) \sim p(\theta) p(x \mid \theta)`, from pairs drawn apart,
:math:`(\theta, x) \sim p(\theta) p(x)`, converges to
:math:`\log p(x \mid \theta) - \log p(x)`. The second term does not depend on
:math:`\theta`, so :math:`s` ranks parameters by their likelihood whatever the training prior.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import nullcontext
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from ..utils.numerics import seeded
from ..utils.validation import match_shape, validate_positive
from .base import BaseLoss

__all__ = ["NeuralRatioLoss"]

_CRITERIA = ("bce", "multiclass", "cnre")


def _other_rows(n: int, k: int, keep: Optional[Tensor], device: torch.device) -> Tensor:
    """Index ``[n, k]`` of ``k`` other rows for each row, among those to ``keep``.

    The rows stand in random order on a ring, and each takes the ``k`` that follow it: distinct
    ones, and each row serves ``k`` times. Where fewer than ``k`` others are kept, they repeat.
    """
    key = torch.rand(n, device=device)
    order = (key if keep is None else torch.where(keep, key, 2.0)).argsort()  # the kept rows first
    place = torch.empty_like(order).scatter_(0, order, torch.arange(n, device=device))
    step = torch.arange(k, device=device)
    if keep is None:
        return order[(place.unsqueeze(1) + step + 1) % n]
    size = keep.sum()
    return order[(place.unsqueeze(1) + step % (size - 1).clamp_min(1) + 1) % size.clamp_min(1)]


class NeuralRatioLoss(BaseLoss):
    r"""Classification loss that trains a score :math:`s(\theta, x)` as a log likelihood ratio.

    Each observation :math:`x` comes with the :math:`\theta_+` that generated it and with
    ``K`` negatives :math:`\theta_k` drawn from the prior, independently of :math:`x`. Write
    :math:`s_+ = s(\theta_+, x)` and :math:`s_k = s(\theta_k, x)`.

    ``criterion="bce"``: balanced binary classification,

    .. math::

        \ell = -\log \sigma(s_+) - \frac{1}{K} \sum_k \log \sigma(-s_k) ,

    whose optimum is :math:`s = \log p(x \mid \theta) - \log p(x)`.

    ``criterion="multiclass"``: which of the ``K + 1`` parameters generated :math:`x`,

    .. math::

        \ell = -s_+ + \log \Bigl( e^{s_+} + \sum_k e^{s_k} \Bigr) .

    Its optimum is the same up to a function of :math:`x`, so it ranks parameters but its
    ratios are not absolute. The score may then be a log density
    :math:`\log p(x \mid \theta)`, such as that of a flow,
    ``lambda theta, x: flow(theta).log_prob(x)``.

    ``criterion="cnre"``: the contrastive loss with one more class, "none of them", which
    makes the ratio absolute for every ``K``. With prior odds :math:`\gamma`,

    .. math::

        \ell = -\frac{\gamma}{1 + \gamma} \log
            \frac{\frac{\gamma}{K} e^{s_+}}
                 {1 + \frac{\gamma}{K} \bigl(e^{s_+} + \sum_{k < K} e^{s_k}\bigr)}
            + \frac{1}{1 + \gamma} \log
            \Bigl(1 + \frac{\gamma}{K} \sum_{k \le K} e^{s_k}\Bigr) .

    Args:
        score: The score :math:`s`, called as ``score(theta, x)`` on pairs ``[M, C]`` and
            ``[M, D]`` and returning ``[M]``: a
            :class:`~torchregress.models.RatioClassifier`, or any module or function.
        criterion: ``"bce"``, ``"multiclass"`` or ``"cnre"``.
        gamma: Prior odds :math:`\gamma > 0` of ``"cnre"``.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` holds the parameters :math:`\theta_+`, ``[N, C]`` or ``[N]``. ``target``
        holds the observations :math:`x`, ``[N, D]`` or ``[N]``. ``mask`` and ``weights`` are
        ``[N]``.

        ``negatives`` is their number ``K`` (8 by default): the parameters of ``K`` other rows
        of the batch, chosen at random, and the same at every call in ``eval()`` mode. This
        needs rows that are independent draws of :math:`(\theta, x)`, and costs ``K + 1``
        scores per row. Or draws of the prior, ``[N, K, C]``, or ``[1, K, C]`` for the same
        ones in every row.

    Example:
        >>> import torch
        >>> from torchregress.losses import NeuralRatioLoss
        >>> from torchregress.models import RatioClassifier
        >>> loss_fn = NeuralRatioLoss(RatioClassifier(context_dim=3, x_dim=2), criterion="cnre")
        >>> theta, x = torch.randn(16, 3), torch.randn(16, 2)
        >>> loss_fn(theta, x).shape
        torch.Size([])
        >>> loss_fn.score(theta, x).shape  # the log ratio
        torch.Size([16])

    Reference:
        Hermans, Begy & Louppe (2020), "Likelihood-free MCMC with Amortized Approximate Ratio
        Estimators", ICML, arXiv:1903.04057 (``"bce"``).
        Durkan, Murray & Papamakarios (2020), "On Contrastive Learning for Likelihood-free
        Inference", ICML, arXiv:2002.03712 (``"multiclass"``).
        Miller, Weniger & Forré (2022), "Contrastive Neural Ratio Estimation", NeurIPS,
        arXiv:2210.06170 (``"cnre"``).
    """

    proper = True  # the cross-entropy of a classifier

    def __init__(
        self,
        score: Callable[[Tensor, Tensor], Tensor],
        criterion: str = "bce",
        *,
        gamma: float = 1.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if criterion not in _CRITERIA:
            raise ValueError(f"criterion must be one of {list(_CRITERIA)}, got {criterion!r}")
        self.score = score
        self.criterion = criterion
        self.gamma = float(validate_positive(gamma, "gamma"))

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        *,
        negatives: Union[int, Tensor] = 8,
    ) -> Tensor:
        theta = y_pred.unsqueeze(-1) if y_pred.dim() == 1 else y_pred
        x = target.unsqueeze(-1) if target.dim() == 1 else target
        n, c = theta.shape
        if x.shape[0] != n:
            raise ValueError(f"theta and x need the same rows, got {n} and {x.shape[0]}")
        if mask is not None:
            mask = match_shape(mask, (n,)).to(torch.bool)
            theta, x = (torch.where(mask.unsqueeze(-1), t, 0.0) for t in (theta, x))
        if isinstance(negatives, int):
            if n < 2 or negatives < 1:
                raise ValueError(f"cannot take {negatives} negatives from a batch of {n} rows")
            with nullcontext() if self.training else seeded(0):
                others = _other_rows(n, min(negatives, n - 1), mask, theta.device)
            negatives = theta[others]
        elif negatives.dim() != 3 or negatives.shape[-1] != c:
            raise ValueError(f"negatives must be [N, K, {c}], got {tuple(negatives.shape)}")
        negatives = negatives.expand(n, -1, -1)
        k = negatives.shape[1]
        positive = self.score(theta, x)
        repeated = x.unsqueeze(1).expand(-1, k, -1).flatten(0, 1)
        negative = self.score(negatives.flatten(0, 1), repeated)
        return self._reduce(self._classify(positive, negative.reshape(n, k)), mask, weights)

    def _classify(self, positive: Tensor, negative: Tensor) -> Tensor:
        """Loss per row from the scores ``[N]`` and ``[N, K]``."""
        if self.criterion == "bce":
            return -F.logsigmoid(positive) - F.logsigmoid(-negative).mean(1)
        if self.criterion == "multiclass":
            return torch.logsumexp(torch.cat([positive[:, None], negative], 1), 1) - positive
        log_odds = math.log(self.gamma / negative.shape[1])
        among = torch.cat([positive[:, None], negative[:, :-1]], 1)
        dependent = F.softplus(log_odds + torch.logsumexp(among, 1)) - log_odds - positive
        independent = F.softplus(log_odds + torch.logsumexp(negative, 1))
        return (self.gamma * dependent + independent) / (1.0 + self.gamma)

    def extra_repr(self) -> str:
        return f"criterion={self.criterion!r}, {super().extra_repr()}"
