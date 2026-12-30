"""BatchEnsemble and variational layers against the networks they stand for."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal, kl_divergence

from torchregress.ensemble import BatchEnsembleLinear, VariationalLinear, posterior_predictive
from torchregress.losses import GaussianNLLLoss

F64 = torch.float64


@pytest.mark.parametrize("bias", [True, False])
def test_batch_ensemble_is_one_linear_map_per_member(bias):
    torch.manual_seed(0)
    layer = BatchEnsembleLinear(3, 5, n_members=4, bias=bias, dtype=F64)
    for scale in (layer.input_scale, layer.output_scale):
        assert bool((scale.abs() == 1).all())
        nn.init.normal_(scale)
    shared = torch.randn(7, 3, dtype=F64)
    own = torch.randn(7, 4, 3, dtype=F64)
    for m in range(4):
        weight = layer.output_scale[m, :, None] * layer.weight * layer.input_scale[m]
        offset = layer.bias[m] if bias else None
        torch.testing.assert_close(layer(shared)[:, m], F.linear(shared, weight, offset))
        torch.testing.assert_close(layer(own)[:, m], F.linear(own[:, m], weight, offset))


def test_batch_ensemble_members_learn_apart():
    torch.manual_seed(1)
    net = nn.Sequential(BatchEnsembleLinear(3, 8, 3), nn.ReLU(), BatchEnsembleLinear(8, 2, 3))
    out = net(torch.randn(6, 3))
    assert out.shape == (6, 3, 2) and out.std(1).min().item() > 0
    out[:, 1].square().sum().backward()
    for name in ("input_scale", "output_scale", "bias"):
        used = getattr(net[2], name).grad.abs().sum(1) > 0
        assert used.tolist() == [False, True, False]
    with pytest.raises(ValueError, match=r"\[N, 3, 3\]"):
        net(torch.randn(6, 2, 3))
    assert "n_members=3" in repr(net[0])


@pytest.mark.parametrize("bias", [True, False])
def test_variational_layer_has_the_moments_of_random_weights(bias):
    torch.manual_seed(2)
    layer = VariationalLinear(3, 2, bias, dtype=F64)
    nn.init.uniform_(layer.weight_log_sigma, -2.0, 0.5)
    x = torch.randn(4, 3, dtype=F64)
    draws = layer(x.expand(40_000, 4, 3))
    n = 40_000
    weights = Normal(layer.weight_mu, layer.weight_log_sigma.exp()).sample((n,))
    direct = torch.einsum("soi,ni->sno", weights, x)
    if bias:
        direct = direct + Normal(layer.bias_mu, layer.bias_log_sigma.exp()).sample((n, 1))
    std = direct.std(0)
    assert ((draws.mean(0) - direct.mean(0)) / std).abs().max().item() < 6 * (2 / n) ** 0.5
    torch.testing.assert_close(draws.std(0), std, rtol=0.025, atol=0)


def test_variational_kl_and_prediction():
    torch.manual_seed(3)
    layer = VariationalLinear(3, 2, prior_std=0.7, dtype=F64)
    expected = sum(
        kl_divergence(Normal(mu, log_sigma.exp()), Normal(torch.zeros_like(mu), 0.7)).sum()
        for mu, log_sigma in (
            (layer.weight_mu, layer.weight_log_sigma),
            (layer.bias_mu, layer.bias_log_sigma),
        )
    )
    torch.testing.assert_close(layer.kl_divergence(), expected)
    no_bias = VariationalLinear(3, 2, bias=False, prior_std=1.0)
    nn.init.zeros_(no_bias.weight_mu)
    nn.init.zeros_(no_bias.weight_log_sigma)
    assert no_bias.kl_divergence().item() == pytest.approx(0.0, abs=1e-6)
    x = torch.randn(5, 3, dtype=F64)
    dist = posterior_predictive(layer, x, GaussianNLLLoss().distribution, n_samples=9)
    assert dist.component_distribution.mean.std(-1).min() > 0
    with pytest.raises(ValueError, match="prior_std"):
        VariationalLinear(3, 2, prior_std=0.0)
