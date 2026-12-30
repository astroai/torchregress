"""Velocity network of a flow-matching model."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ._residual import ResidualNetwork

__all__ = ["FlowMatchingMLP"]


class FlowMatchingMLP(nn.Module):
    r"""Velocity field :math:`v(y, t, c)` for :class:`~torchregress.losses.FlowMatchingLoss`.

    A residual network. Its blocks normalize their input and add two linear layers to it. The
    time enters every block through sines and cosines of :math:`\pi k t`,
    :math:`k = 1, 2, \dots`. A plain MLP of the same size learns the outline of a density and
    then stops, short of its narrow peaks.

    Args:
        n_targets: Number of targets ``D``.
        context_dim: Size ``C`` of the context.
        hidden_dim: Width of the network.
        n_blocks: Number of residual blocks.
        time_embedding: Number of time features.

    Shapes:
        ``y`` is ``[..., D]``, ``t`` is ``[...]``, ``context`` is ``[..., C]``; returns
        ``[..., D]``.

    Example:
        >>> import torch
        >>> from torchregress.models import FlowMatchingMLP
        >>> velocity = FlowMatchingMLP(n_targets=2, context_dim=3, hidden_dim=32)
        >>> velocity(torch.randn(16, 2), torch.rand(16), torch.randn(16, 3)).shape
        torch.Size([16, 2])
    """

    frequencies: Tensor

    def __init__(
        self,
        n_targets: int,
        context_dim: int,
        *,
        hidden_dim: int = 64,
        n_blocks: int = 4,
        time_embedding: int = 16,
    ) -> None:
        super().__init__()
        self.time_embedding = int(time_embedding)
        size = int(n_targets) + int(context_dim), int(n_targets), hidden_dim, n_blocks
        self.net = ResidualNetwork(*size, extra_dim=self.time_embedding)
        k = torch.arange(1, (self.time_embedding + 1) // 2 + 1)
        self.register_buffer("frequencies", torch.pi * k)

    def forward(self, y: Tensor, t: Tensor, context: Tensor) -> Tensor:
        phase = t.unsqueeze(-1) * self.frequencies.to(y.dtype)
        time = torch.cat([phase.sin(), phase.cos()], dim=-1)[..., : self.time_embedding]
        return self.net(torch.cat([y, context], dim=-1), time)  # type: ignore[no-any-return]
