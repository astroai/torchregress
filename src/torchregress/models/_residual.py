"""The network behind the models that the library builds itself."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.functional import silu


class _Block(nn.Module):
    """``h + W a(V norm(h))``, the identity before training."""

    def __init__(self, hidden_dim: int, extra_dim: int, normalize: bool) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim) if normalize else nn.Identity()
        self.inner = nn.Linear(hidden_dim + extra_dim, hidden_dim)
        self.outer = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.outer.weight)
        nn.init.zeros_(self.outer.bias)

    def forward(self, h: Tensor, extra: Tensor | None) -> Tensor:
        z = self.norm(h)
        if extra is not None:
            z = torch.cat([z, extra], dim=-1)
        return h + self.outer(silu(self.inner(z)))


class ResidualNetwork(nn.Module):
    """``n_blocks`` residual blocks of width ``hidden_dim`` between two linear layers.

    A block adds two linear layers to its input (He et al. 2016, arXiv:1603.05027; on tables,
    Gorishniy et al. 2021, arXiv:2106.11959), so the network starts linear. ``normalize``
    puts a layer norm in every block, which fits abrupt changes better but bounds what a block
    can add: leave it out where the output has to curve far from the data, as a log ratio does.
    ``extra`` enters every block, such as the time of a flow or the noise of a generator.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        n_blocks: int,
        *,
        extra_dim: int = 0,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        if min(in_dim, out_dim, hidden_dim) < 1 or n_blocks < 0:
            raise ValueError(
                "a network needs positive sizes and n_blocks >= 0, got "
                f"{in_dim} inputs, {out_dim} outputs, {hidden_dim=} and {n_blocks=}"
            )
        if extra_dim and not n_blocks:
            raise ValueError("n_blocks must be at least 1: a part of the input enters the blocks")
        self.first = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            _Block(hidden_dim, extra_dim, normalize) for _ in range(n_blocks)
        )
        self.last = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: Tensor, extra: Tensor | None = None) -> Tensor:
        h = self.first(x)
        for block in self.blocks:
            h = block(h, extra)
        return self.last(h)  # type: ignore[no-any-return]
