"""Conditional flow matching: learn the velocity that carries noise to the targets."""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from torch import Tensor, nn
from torch.distributions import Transform, constraints
from zuko.distributions import DiagNormal, NormalizingFlow  # type: ignore[import-untyped]

from ..distributions.flow import FlowDistribution
from ..utils.numerics import seeded
from ..utils.validation import match_shape
from .base import DistributionLoss

__all__ = ["FlowMatchingLoss"]


class _Path(Transform):
    """The map of the targets, at time 1, to the noise at time 0, or back with ``draw``: midpoint
    steps along a velocity field, on times that crowd towards 1 (private)."""

    domain = codomain = constraints.real_vector
    bijective = True

    def __init__(self, field: _VelocityFlow, context: Tensor, draw: bool = False) -> None:
        super().__init__()
        self.field, self.context, self.draw = field, context, draw

    @property
    def inv(self) -> _Path:
        return _Path(self.field, self.context, not self.draw)

    def _call(self, x: Tensor) -> Tensor:
        return self._follow(x, density=False)[0]

    def _inverse(self, y: Tensor) -> Tensor:
        return self.inv._call(y)

    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        return self._follow(x, density=True)[1]

    def call_and_ladj(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self._follow(x, density=True)

    def _follow(self, y: Tensor, density: bool) -> tuple[Tensor, Tensor]:
        """The end of the path from ``y`` and, with ``density``, the integral of the divergence
        along it, which is the log-determinant of the map."""
        shape = torch.broadcast_shapes(y.shape[:-1], self.context.shape[:-1])
        y = y.expand(*shape, -1)
        context = self.context.expand(*shape, -1)
        velocity, n = self.field.velocity, self.field.n_steps
        inputs = (y, context, *velocity.parameters())
        graph = torch.is_grad_enabled() and any(t.requires_grad for t in inputs)
        # A narrow law of width s only takes shape in the last s of the time.
        times = [1.0 - (1.0 - k / n) ** 2 for k in range(n + 1)]
        times = times if self.draw else times[::-1]
        log_det = y.new_zeros(shape)
        for start, stop in zip(times, times[1:]):
            step = stop - start
            half = y + 0.5 * step * velocity(y, y.new_full(shape, start), context)
            t = y.new_full(shape, start + 0.5 * step)
            if density:
                slope, divergence = _divergence(velocity, half, t, context, graph)
                log_det = log_det + step * divergence
            else:
                slope = velocity(half, t, context)
            y = y + step * slope
        return y, log_det


def _divergence(
    velocity: nn.Module, y: Tensor, t: Tensor, context: Tensor, graph: bool
) -> tuple[Tensor, Tensor]:
    """``v(y, t, c)`` and its divergence in ``y``, by one backward pass per target."""
    with torch.inference_mode(False), torch.enable_grad():
        if not graph:  # nor may autograd save the tensors of torch.inference_mode
            y, t, context = y.detach().clone(), t.clone(), context.detach().clone()
        y = y if y.requires_grad else y.requires_grad_()
        slope = velocity(y, t, context)
        divergence = torch.zeros_like(t)
        for i in range(y.shape[-1]):
            (row,) = torch.autograd.grad(
                slope[..., i].sum(), y, create_graph=graph, retain_graph=True
            )
            divergence = divergence + row[..., i]
    return (slope, divergence) if graph else (slope.detach(), divergence.detach())


class _VelocityFlow(nn.Module):
    """The flow along a velocity field, in the form that ``FlowDistribution`` takes (private)."""

    def __init__(self, velocity: nn.Module, n_targets: int, n_steps: int) -> None:
        super().__init__()
        self.velocity, self.n_targets, self.n_steps = velocity, n_targets, n_steps
        # A residual block of width W has 2 W^2 weights and holds 6 W numbers for a gradient.
        self.held = 64 + 8 * math.isqrt(sum(p.numel() for p in velocity.parameters()))

    def forward(self, context: Tensor) -> NormalizingFlow:
        zero = context.new_zeros(*context.shape[:-1], self.n_targets)
        return NormalizingFlow(_Path(self, context), DiagNormal(zero, torch.ones_like(zero)))


class FlowMatchingLoss(DistributionLoss):
    r"""Conditional flow-matching loss: a density over the targets, trained by least squares.

    A velocity field :math:`v(y, t, c)` carries normal noise :math:`y_0` at :math:`t = 0` to
    the targets at :math:`t = 1`, given the context :math:`c` that the network outputs. It
    regresses the velocity of the straight lines between the two,

    .. math::

        \ell = \frac{1}{D} \bigl\lVert v(y_t, t, c) - (y - y_0) \bigr\rVert^2 ,
        \qquad y_t = (1 - t)\, y_0 + t\, y ,
        \quad y_0 \sim \mathcal N(0, I), \quad t \sim \mathcal U(0, 1) ,

    averaged over ``n_samples`` pairs :math:`(y_0, t)` for each row. In ``eval()`` mode the
    pairs are the same at every call, so that the validation losses of two epochs can be
    compared.

    Training needs no Jacobian, so the field is any network; :class:`NormalizingFlowLoss`
    needs one that is invertible, but its density takes a single pass. Here
    :meth:`distribution` solves

    .. math::

        \dot y_t = v(y_t, t, c) ,
        \qquad \log p(y \mid c) = \log \mathcal N(y_0; 0, I)
            - \int_0^1 \nabla_y \cdot v(y_t, t, c) \, dt

    in ``n_steps`` steps of the midpoint rule, which shrink towards :math:`t = 1`, where a
    narrow density takes shape. A draw takes two evaluations of the field per step, and
    ``log_prob`` one backward pass per step and target as well.

    Standardize the targets: the noise has mean 0 and standard deviation 1.

    Args:
        velocity: The field, called as ``velocity(y, t, context)`` on ``[..., D]``, ``[...]``
            and ``[..., C]``: a :class:`~torchregress.models.FlowMatchingMLP` or any module.
        n_targets: Number of targets ``D``.
        n_samples: Pairs of noise and time for each row and call.
        n_steps: Steps of the solver. The error falls as their square: with 16 it is 0.1% of
            the width of a density as narrow as 0.1, and 2% at 0.01.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is the context ``[..., C]``, ``target`` is ``[..., D]``, or ``[...]`` when
        ``D = 1``. ``mask`` and ``weights`` are ``[...]``: a mask drops whole rows.

    Example:
        >>> import torch
        >>> from torchregress.losses import FlowMatchingLoss
        >>> from torchregress.models import FlowMatchingMLP
        >>> net = torch.nn.Linear(5, 8)
        >>> loss_fn = FlowMatchingLoss(FlowMatchingMLP(n_targets=2, context_dim=8), n_targets=2)
        >>> x, y = torch.randn(32, 5), torch.randn(32, 2)
        >>> loss_fn(net(x), y).shape
        torch.Size([])
        >>> dist = loss_fn.distribution(net(x))
        >>> dist.sample((100,)).shape, dist.log_prob(y).shape
        (torch.Size([100, 32, 2]), torch.Size([32]))

    Reference:
        Lipman et al. (2023), "Flow Matching for Generative Modeling", ICLR,
        arXiv:2210.02747.
    """

    def __init__(
        self,
        velocity: nn.Module,
        n_targets: int,
        *,
        n_samples: int = 16,
        n_steps: int = 16,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if min(n_targets, n_samples, n_steps) < 1:
            raise ValueError("n_targets, n_samples and n_steps must be positive")
        self.n_targets, self.n_samples = int(n_targets), int(n_samples)
        self.flow = _VelocityFlow(velocity, self.n_targets, int(n_steps))

    def distribution(self, y_pred: Tensor) -> FlowDistribution:
        """The predicted density, which samples and, for one target, gives quantiles."""
        return FlowDistribution(self.flow, self._outputs(y_pred))

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        context = self._outputs(y_pred)
        rows = context.shape[:-1]
        target = match_shape(target, rows + (self.n_targets,)).to(context)
        if mask is not None:
            mask = match_shape(mask, rows).to(torch.bool)
            target = torch.where(mask.unsqueeze(-1), target, 0.0)
        with nullcontext() if self.training else seeded(0):
            noise = target.new_empty(self.n_samples, *target.shape).normal_()
            t = target.new_empty(self.n_samples, *rows).uniform_()
        y_t = torch.lerp(noise, target, t.unsqueeze(-1))
        context = context.expand(self.n_samples, *context.shape)
        error = self.flow.velocity(y_t, t, context) - (target - noise)
        return self._reduce(error.square().mean(-1).mean(0), mask, weights)
