"""Marginal engines of the Sklar route and the choice between them."""

from __future__ import annotations

import math

import pytest
import torch
from scipy.stats import kstest
from torch import Tensor, nn
from torch.distributions import Categorical, LogNormal, MixtureSameFamily, Normal

from torchregress.distributions import QuantileDistribution
from torchregress.joint import JointRegressor, MixtureNetworkEngine, QuantileNetworkEngine
from torchregress.utils.numerics import seeded

ENGINES = {"quantile": QuantileNetworkEngine, "mixture": MixtureNetworkEngine}
SMALL = {"hidden_dim": 16, "n_blocks": 1, "max_epochs": 5, "patience": 3}


def _truth(x: Tensor) -> tuple[MixtureSameFamily, LogNormal]:
    """A bimodal target and a skewed one, both with parameters that follow ``x``."""
    centre = torch.sin(x[:, :1]) + torch.tensor([-1.0, 1.0])
    weights = torch.stack([x[:, 1], -x[:, 1]], -1)
    bimodal = MixtureSameFamily(Categorical(logits=weights), Normal(centre, 0.3))
    return bimodal, LogNormal(0.3 * x[:, 2], 0.3 + 0.1 * x[:, 0].abs())


def _data(n: int, seed: int) -> tuple[Tensor, Tensor]:
    with seeded(seed):
        x = torch.randn(n, 3)
        return x, torch.stack([dist.sample() for dist in _truth(x)], -1)


@pytest.mark.parametrize("name", ENGINES)
def test_a_seed_gives_one_fit_and_leaves_the_callers_generator_alone(name: str) -> None:
    x, y = _data(200, 0)
    torch.manual_seed(1)
    untouched = torch.rand(3)
    torch.manual_seed(1)
    fits = [ENGINES[name](**SMALL, seed=seed).fit(x, y).predict(x[:20]) for seed in (7, 7, 8)]
    assert torch.equal(torch.rand(3), untouched)
    first, second, other = (fit.log_prob(y[:20]) for fit in fits)
    assert first.shape == (20, 2) and bool(torch.isfinite(first).all())
    assert torch.equal(first, second) and not torch.equal(first, other)


@pytest.mark.parametrize("name", ENGINES)
def test_what_sits_in_a_missing_slot_changes_nothing(name: str) -> None:
    x, y = _data(200, 1)
    mask = torch.rand(y.shape, generator=torch.Generator().manual_seed(0)) > 0.3
    fits = [
        ENGINES[name](**SMALL).fit(x, torch.where(mask, y, fill), mask).predict(x[:20])
        for fill in (0.0, 1e6, math.nan)
    ]
    first, *others = (fit.log_prob(y[:20]) for fit in fits)
    assert bool(torch.isfinite(first).all())
    for other in others:
        assert torch.equal(first, other)


@pytest.mark.parametrize("name", ENGINES)
def test_the_first_epoch_starts_from_a_standard_normal_shape(name: str) -> None:
    x, y = torch.randn(2, 60, 2, generator=torch.Generator().manual_seed(2))
    dist = ENGINES[name](max_epochs=0).fit(x, y).predict(x[:4])
    torch.testing.assert_close(dist.mean, torch.zeros(4, 2), atol=1e-5, rtol=0)
    # the exponential tails of the quantile grid are a little heavier than the normal ones
    tolerance = 0.04 if name == "quantile" else 1e-5
    torch.testing.assert_close(dist.variance, torch.ones(4, 2), atol=tolerance, rtol=0)
    if isinstance(dist, MixtureSameFamily):  # equal components would stay equal for ever
        assert bool((dist.component_distribution.mean.diff(dim=-1) > 0.1).all())


def test_quantiles_never_cross() -> None:
    x, y = _data(200, 3)
    dist = QuantileNetworkEngine(n_quantiles=9, **SMALL).fit(x, y).predict(100.0 * x)
    assert isinstance(dist, QuantileDistribution)
    values = dist.icdf(torch.linspace(0.05, 0.95, 19).view(-1, 1, 1).expand(-1, 200, 2))
    assert bool((values.diff(dim=0) >= 0).all())


def test_mixture_components_stay_within_the_range_of_their_target() -> None:
    x, y = _data(300, 4)
    y = y * torch.tensor([1.0, 50.0])  # two targets on different scales
    engine = MixtureNetworkEngine(hidden_dim=16, max_epochs=2, patience=5).fit(x, y)
    bound = 1.25 * (y - y.mean(0)).abs().amax(0)
    nn.init.normal_(engine._net.last.weight, 0.0, 1e4)  # a network with absurd outputs
    pred = engine.predict(x[:8])
    assert isinstance(pred, MixtureSameFamily)
    parts = pred.component_distribution
    assert bool((parts.stddev.amax((0, 2)) <= bound * (1 + 1e-5)).all())
    reach = (parts.mean - y.mean(0).view(1, 2, 1)).abs().amax((0, 2))
    assert bool((reach <= bound * (1 + 1e-5)).all())
    # The bounds are per target: the second one needs far more room than the first.
    assert float(parts.stddev[:, 1].amax()) > float(bound[0])


def test_the_mixture_engine_learns_bimodal_and_skewed_targets() -> None:
    x, y = _data(3000, 5)
    x_new, y_new = _data(2000, 6)
    mean, std = y.mean(0), y.std(0)
    engine = MixtureNetworkEngine(hidden_dim=64, max_epochs=60, patience=10)
    dist = engine.fit(x, (y - mean) / std).predict(x_new)
    log_density = dist.log_prob((y_new - mean) / std) - std.log()
    truth = torch.stack([d.log_prob(t) for d, t in zip(_truth(x_new), y_new.T)], -1)
    gap = (truth - log_density).mean(0)
    # measured: 0.06 and 0.04 nats, against 0.51 and 0.12 for one Gaussian per target
    assert float(gap[0]) < 0.12 and float(gap[1]) < 0.08, gap
    pit = dist.cdf((y_new - mean) / std)
    assert min(kstest(pit[:, j].numpy(), "uniform").pvalue for j in range(2)) > 1e-3


def test_the_engine_with_the_best_validation_score_is_used() -> None:
    x, y = _data(800, 7)
    budget = {"hidden_dim": 32, "max_epochs": 40, "patience": 10, "device": "cpu"}
    model = JointRegressor("sklar", **budget).fit(x, y)
    assert set(model.marginal_scores_) == {"quantile", "mixture", "gaussian"}
    assert model.marginal_engine_ == max(model.marginal_scores_, key=model.marginal_scores_.get)
    assert model.marginal_scores_["mixture"] > model.marginal_scores_["gaussian"] + 0.1


def test_a_users_engine_is_copied_and_used_as_it_is() -> None:
    x, y = _data(200, 9)
    engine = QuantileNetworkEngine(n_quantiles=15, **SMALL)
    tiny = {**SMALL, "device": "cpu"}
    model = JointRegressor("sklar", marginals=engine, **tiny).fit(x, y)
    assert model.marginal_engine_ == "QuantileNetworkEngine"
    assert list(model.marginal_scores_) == ["QuantileNetworkEngine"]
    assert model.predict(x[:3]).sample((4,)).shape == (4, 3, 2)
    with pytest.raises(RuntimeError, match="must be fitted"):  # yours is a template, never fitted
        engine.predict(x)
    other = JointRegressor("gaussian", marginals=engine, **tiny).fit(x, y)
    assert other.marginal_engine_ is None and other.marginal_scores_ == {}


def test_settings_are_checked() -> None:
    for kwargs, message in (
        ({"n_components": 0}, "n_components must be at least 1"),
        ({"min_std": 0.0}, "min_std must be positive"),
    ):
        with pytest.raises(ValueError, match=message):
            MixtureNetworkEngine(**kwargs)
    with pytest.raises(ValueError, match="n_quantiles must be at least 3"):
        QuantileNetworkEngine(2)
