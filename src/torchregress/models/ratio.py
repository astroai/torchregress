"""Classifier that scores pairs of a context and an observation."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ._residual import ResidualNetwork

__all__ = ["RatioClassifier"]


class RatioClassifier(nn.Module):
    r"""A residual network over ``(context, x)`` pairs that returns one logit per pair.

    Trained with :class:`~torchregress.losses.NeuralRatioLoss`, the logit estimates
    :math:`\log p(x \mid \theta) - \log p(x)` for the context :math:`\theta`. It is a score
    function, as :mod:`torchregress.inference` takes them.

    Args:
        context_dim: Size ``C`` of the context.
        x_dim: Size ``D`` of the observation.
        hidden_dim: Width of the network.
        n_blocks: Number of residual blocks.

    Shapes:
        ``context`` is ``[..., C]`` and ``x`` is ``[..., D]``; their leading axes broadcast.
        ``[N]`` stands for ``[N, 1]`` when ``C`` or ``D`` is 1.

    Example:
        >>> import torch
        >>> from torchregress.models import RatioClassifier
        >>> classifier = RatioClassifier(context_dim=2, x_dim=3)
        >>> classifier(torch.randn(5, 2), torch.randn(5, 3)).shape
        torch.Size([5])
    """

    def __init__(
        self,
        context_dim: int,
        x_dim: int,
        *,
        hidden_dim: int = 64,
        n_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.context_dim, self.x_dim = int(context_dim), int(x_dim)
        if min(self.context_dim, self.x_dim) < 1:
            raise ValueError("context_dim and x_dim must be positive")
        size = self.context_dim + self.x_dim, 1, hidden_dim, n_blocks
        self.net = ResidualNetwork(*size, normalize=False)

    def forward(self, context: Tensor, x: Tensor) -> Tensor:
        pair = [
            t.unsqueeze(-1) if size == 1 and t.shape[-1:] != (1,) else t
            for t, size in ((context, self.context_dim), (x, self.x_dim))
        ]
        lead = torch.broadcast_shapes(pair[0].shape[:-1], pair[1].shape[:-1])
        joined = torch.cat([t.expand(*lead, t.shape[-1]) for t in pair], dim=-1)
        return self.net(joined).squeeze(-1)  # type: ignore[no-any-return]
