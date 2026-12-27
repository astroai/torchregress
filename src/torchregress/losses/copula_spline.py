"""Gaussian copula with one monotone spline per target."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import MultivariateNormal, TransformedDistribution
from zuko.transforms import MonotonicRQSTransform  # type: ignore[import-untyped]

from ..utils.validation import validate_positive
from .base import DistributionLoss
from .gaussian import regression_factor

__all__ = ["GaussianCopulaSplineLoss"]


class GaussianCopulaSplineLoss(DistributionLoss):
    r"""Negative log likelihood of a correlated Gaussian after one monotone spline per target.

    .. math::

        y_j = T_j(u_j), \quad u \sim \mathcal N(\mu, \Sigma), \qquad
        \ell = -\log \mathcal N\bigl(u; \mu, \Sigma\bigr) + \sum_j \log T_j'(u_j)

    The marginals can take any shape and the dependence is that of a Gaussian: no tail
    dependence, and no curved or multimodal dependence, for which use
    :class:`NormalizingFlowLoss`. In exchange, a target that is missing (``mask``) is
    integrated out exactly, and marginals and their quantiles are exact.

    Args:
        n_targets: Number of targets ``D``.
        bins: Bins ``K`` of each rational-quadratic spline.
        bound: The splines act on ``[-bound, bound]`` and are the identity beyond:
            standardize the targets. A spread of :math:`u_j` above ``bound`` grows like a
            logarithm, or an unusual row could get an absurd one: the regressions in
            :math:`\Sigma` multiply.
        min_scale: Smallest spread of a regression in :math:`\Sigma`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., n_outputs]`` with
        ``n_outputs = D + D (D + 1) / 2 + D (3 K - 1)``: :math:`\mu` and :math:`\Sigma` in the
        layout of :class:`MultivariateGaussianLoss`, but with spreads before softplus, then the
        splines. ``target`` and ``mask`` are ``[..., D]``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import interval
        >>> from torchregress.losses import GaussianCopulaSplineLoss
        >>> loss_fn = GaussianCopulaSplineLoss(n_targets=3)
        >>> net = torch.nn.Linear(8, loss_fn.n_outputs)
        >>> x, y = torch.randn(16, 8), torch.randn(16, 3)
        >>> observed = torch.rand(16, 3) < 0.8
        >>> loss_fn(net(x), y, mask=observed).shape
        torch.Size([])
        >>> low, high = interval(loss_fn.distribution(net(x)), alpha=0.1)
        >>> low.shape
        torch.Size([16, 3])

    Reference:
        Durkan et al. (2019), "Neural Spline Flows", NeurIPS, arXiv:1906.04032 (the splines).
    """

    proper = True
    accepts = (TransformedDistribution,)

    def __init__(
        self,
        n_targets: int,
        *,
        bins: int = 8,
        bound: float = 5.0,
        min_scale: float = 1e-4,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if n_targets < 1 or bins < 2:
            raise ValueError("need n_targets >= 1 and bins >= 2")
        self.n_targets, self.bins = int(n_targets), int(bins)
        self.bound = validate_positive(bound, "bound")
        self.min_scale = validate_positive(min_scale, "min_scale")
        if not math.isfinite(self.bound):
            raise ValueError("bound must be finite")
        self._sizes = (
            self.n_targets,
            self.n_targets * (self.n_targets + 1) // 2,
            self.n_targets * (3 * self.bins - 1),
        )
        self.n_outputs = sum(self._sizes)

    def distribution(self, y_pred: Tensor) -> TransformedDistribution:
        """The predicted density: exact marginals, quantiles and missing targets."""
        y_pred = self._outputs(y_pred)
        mean, factor, splines = y_pred.split(self._sizes, -1)
        splines = splines.unflatten(-1, (self.n_targets, 3 * self.bins - 1))
        widths, heights, slopes = splines.split((self.bins, self.bins, self.bins - 1), -1)
        factor = regression_factor(factor, self.n_targets, self.min_scale, F.softplus)
        largest = factor.detach().abs().amax(-1, keepdim=True)  # whose square may overflow
        size = largest * torch.linalg.vector_norm(factor / largest, dim=-1, keepdim=True)
        over = (size / self.bound).clamp_min(1.0)
        base = MultivariateNormal(
            mean, scale_tril=factor / over * (1.0 + over.log()), validate_args=False
        )
        spline = MonotonicRQSTransform(widths, heights, slopes, bound=self.bound)
        return TransformedDistribution(base, [spline], validate_args=False)

    def extra_repr(self) -> str:
        return (
            f"n_targets={self.n_targets}, bins={self.bins}, bound={self.bound}, "
            f"{super().extra_repr()}"
        )
