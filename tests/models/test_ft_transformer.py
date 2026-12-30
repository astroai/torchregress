"""Tests for the lean FT-Transformer."""

from __future__ import annotations

import warnings

import torch

from torchregress.models import FeatureTokenizer, FTTransformer


def test_ft_transformer_shapes() -> None:
    model = FTTransformer(8, d_token=16, n_layers=1, n_heads=4, out_dim=3)
    out = model(torch.randn(5, 8))
    assert out.shape == (5, 3)


def test_construction_emits_no_nested_tensor_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        FTTransformer(8, d_token=16, n_layers=2, n_heads=4, out_dim=1)


def test_the_scale_of_a_feature_reaches_the_first_layer() -> None:
    # With a bias much smaller than the weights, a layer norm sees the sign of x only.
    torch.manual_seed(0)
    tokens = FeatureTokenizer(200, d_token=64)(torch.tensor([[1.0], [3.0]]).expand(2, 200))
    one, three = torch.nn.functional.layer_norm(tokens, (64,))
    apart = (one - three).square().mean().sqrt()
    assert apart > 0.3  # 0.01 with a bias of a hundredth of the weights
