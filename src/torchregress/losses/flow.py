"""Negative log likelihood of a conditional normalizing flow."""

from __future__ import annotations

import warnings
from typing import Any

from torch import Tensor, nn
from zuko.distributions import NormalizingFlow  # type: ignore[import-untyped]
from zuko.flows import NSF  # type: ignore[import-untyped]

from ..distributions.flow import FlowDistribution
from ..utils.numerics import traced
from .base import DistributionLoss

__all__ = ["NormalizingFlowLoss"]


class NormalizingFlowLoss(DistributionLoss):
    r"""Negative log likelihood of targets under a flow conditioned on the network output.

    The flow :math:`f_c` maps the targets to a standard normal, given the context :math:`c`
    that the network outputs:

    .. math::

        \ell = -\log p_Z\bigl(f_c(y)\bigr)
            - \log \left| \det \frac{\partial f_c(y)}{\partial y} \right| .

    It fits any density over several targets, with their dependence. The parameters of the
    flow belong to this loss: give the optimiser ``loss_fn.parameters()`` along with those of
    the network.

    Args:
        flow: Flow over the targets, from :func:`~torchregress.models.create_flow_model` or
            any :class:`zuko.flows.Flow`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is the context ``[..., C]``, or a ``FlowDistribution``. ``target`` is
        ``[..., D]``, or ``[...]`` when ``D = 1``. A mask drops whole rows: a flow has no
        closed-form marginal for a row with some of its targets missing.

    Standardize the targets. A spline flow with a fixed bound, such as :class:`zuko.flows.NSF`,
    is the identity beyond it and cannot fit what lies there; the loss warns once about such
    targets. The flows of :func:`~torchregress.models.create_flow_model` have no such bound
    unless you give one.

    Example:
        >>> import torch
        >>> from torchregress.losses import NormalizingFlowLoss
        >>> from torchregress.models import create_flow_model
        >>> net = torch.nn.Linear(5, 10)
        >>> loss_fn = NormalizingFlowLoss(create_flow_model(n_targets=2, context_dim=10))
        >>> x, y = torch.randn(32, 5), torch.randn(32, 2)
        >>> loss_fn(net(x), y).shape
        torch.Size([])
        >>> loss_fn.distribution(net(x)).sample((100,)).shape
        torch.Size([100, 32, 2])

    Reference:
        Papamakarios et al. (2021), "Normalizing Flows for Probabilistic Modeling and
        Inference", JMLR 22 (57), 1-64, arXiv:1912.02762.
    """

    proper = True
    accepts = (NormalizingFlow,)

    def __init__(self, flow: nn.Module, reduction: str = "mean") -> None:
        super().__init__(reduction)
        if not isinstance(flow, nn.Module):
            raise TypeError(f"flow must be a torch.nn.Module, got {type(flow).__name__}")
        self.flow = flow
        self.n_outputs = getattr(flow, "context", None) or None
        self._bound: float | None = getattr(
            flow, "tail_bound", 5.0 if isinstance(flow, NSF) else None
        )
        self._warned = False

    def distribution(self, y_pred: Tensor) -> FlowDistribution:
        """The predicted density, which samples and, for one target, gives quantiles."""
        y_pred = self._outputs(y_pred)
        return FlowDistribution(self.flow, y_pred)

    def forward(
        self,
        y_pred: Any,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        if self._bound is not None and not self._warned and not traced():
            if bool((target.abs() > self._bound).any()):
                self._warned = True
                warnings.warn(
                    f"some targets lie beyond {self._bound:g}, the bound of this spline flow, "
                    "which cannot fit them: standardize the targets, or use create_flow_model "
                    "without a bound",
                    UserWarning,
                    stacklevel=2,
                )
        return super().forward(y_pred, target, mask, weights)
