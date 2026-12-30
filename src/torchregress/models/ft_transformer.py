"""Lean FT-Transformer for tabular regression and representation learning."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _uniform(*shape: int) -> Tensor:
    """Starting tokens, uniform up to ``1 / sqrt(d_token)``. With offsets of zero, the first
    normalization would keep no more of a feature than its sign."""
    bound = shape[-1] ** -0.5
    return nn.init.uniform_(torch.empty(*shape), -bound, bound)


class FeatureTokenizer(nn.Module):
    """Map each numeric feature to a token with its own scale and bias.

    Args:
        n_features: Number of features :math:`P` of the input ``[N, P]``.
        d_token: Size of a token; the output is ``[N, P, d_token]``.

    Examples:
        >>> import torch
        >>> from torchregress.models import FeatureTokenizer
        >>> FeatureTokenizer(5, d_token=8)(torch.randn(4, 5)).shape
        torch.Size([4, 5, 8])
    """

    def __init__(self, n_features: int, d_token: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(_uniform(n_features, d_token))
        self.bias = nn.Parameter(_uniform(n_features, d_token))

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 2 or x.shape[1] != self.weight.shape[0]:
            raise ValueError(f"x must be [B, {self.weight.shape[0]}], got {tuple(x.shape)}")
        return x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class FTTransformer(nn.Module):
    """Feature-tokenizer Transformer for tables (Gorishniy et al. 2021, arXiv:2106.11959).

    Args:
        n_features: Number of features :math:`P` of the input ``[N, P]``.
        d_token: Size of a token, a multiple of ``n_heads``.
        n_layers: Number of transformer layers.
        n_heads: Number of attention heads.
        dropout: Dropout rate of the layers.
        out_dim: Number of outputs, such as ``loss_fn.n_outputs``. ``None`` returns the features of
            the last layer, ``[N, d_token]``.

    Examples:
        >>> import torch
        >>> from torchregress.models import FTTransformer
        >>> model = FTTransformer(5, d_token=16, n_layers=1, n_heads=2, out_dim=2)
        >>> model(torch.randn(4, 5)).shape
        torch.Size([4, 2])
    """

    def __init__(
        self,
        n_features: int,
        *,
        d_token: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.1,
        out_dim: int | None = None,
    ) -> None:
        super().__init__()
        if d_token % n_heads != 0:
            raise ValueError("d_token must be divisible by n_heads")
        self.tokenizer = FeatureTokenizer(n_features, d_token)
        self.cls = nn.Parameter(_uniform(1, 1, d_token))
        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=4 * d_token,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # norm_first layers cannot use the nested-tensor fast path; say so up front
        # instead of letting TransformerEncoder warn on every construction.
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_token)
        self.out_dim = out_dim
        self.head = nn.Linear(d_token, out_dim) if out_dim is not None else None

    def forward(self, x: Tensor) -> Tensor:
        tokens = self.tokenizer(x)
        cls = self.cls.expand(x.shape[0], -1, -1)
        z = self.encoder(torch.cat([cls, tokens], dim=1))
        features = self.norm(z[:, 0])
        return self.head(features) if self.head is not None else features
