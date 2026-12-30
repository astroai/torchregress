"""Conformal regions of super-level-set models."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from torchregress.conformal import finite_sample_quantile
from torchregress.experimental.sls import SLSConformal, SLSLoss


def _loss(n_components: int, seed: int = 0) -> SLSLoss:
    """An untrained frontier whose components have different centres and bends."""
    torch.manual_seed(seed)
    loss = SLSLoss(n_targets=2, context_dim=3, hidden_dim=16, n_components=n_components)
    with torch.no_grad():
        for p in loss.parameters():
            p.add_(0.15 * torch.randn_like(p))
    return loss.eval()


def _data(n: int, seed: int) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, generator=gen)
    y = torch.randn(n, 2, generator=gen) * (0.5 + x[:, :1].abs()) + x[:, 1:]
    return x, y


@pytest.mark.parametrize("n_components", [1, 2])
def test_threshold_and_membership(n_components):
    loss = _loss(n_components)
    x, y = _data(300, 1)
    cp = SLSConformal(loss, alpha=[0.1, 0.3]).fit(x, y)
    with torch.no_grad():
        scores = loss.frontier(x, y) / loss.level(x)
        x_new, y_new = _data(50, 2)
        new = loss.frontier(x_new, y_new) / loss.level(x_new)
    expected = torch.stack([finite_sample_quantile(scores, a) for a in (0.1, 0.3)])
    torch.testing.assert_close(cp.threshold_, expected)
    inside = cp(x_new).contains(y_new)
    assert torch.equal(inside, new.unsqueeze(-1) <= expected)
    assert SLSConformal(loss).alpha == loss.alpha


@pytest.mark.parametrize("n_components", [1, 2])
def test_coverage_with_and_without_groups(n_components):
    loss = _loss(n_components)
    x, y = _data(24_000, 3)
    groups = (x[:, 0] > 0.5).long()
    y[groups == 1] *= 2  # the learned level is wrong for one group
    region = SLSConformal(loss, 0.1).fit(x[:4000], y[:4000])(x[4000:])
    inside = region.contains(y[4000:]).double()
    assert abs(float(inside.mean()) - 0.9) < 4 * math.sqrt(0.09 / 4000)
    by_group = SLSConformal(loss, 0.1).fit(x[:4000], y[:4000], groups=groups[:4000])
    inside = by_group(x[4000:], groups=groups[4000:]).contains(y[4000:]).double()
    for g in (0, 1):
        n_cal = int((groups[:4000] == g).sum())
        rows = groups[4000:] == g
        assert abs(float(inside[rows].mean()) - 0.9) < 4 * math.sqrt(0.09 / n_cal)


@pytest.mark.parametrize("n_components", [1, 2])
def test_volume_and_draws_against_uniform_points(n_components):
    loss = _loss(n_components, seed=1)
    x, y = _data(400, 4)
    region = SLSConformal(loss, [0.1, 0.4]).fit(x, y)(x[:4])
    torch.manual_seed(0)
    draws = torch.stack([region.sample((20_000,), level=k) for k in range(2)], dim=2)
    lower, upper = draws.amin(0) - 0.5, draws.amax(0) + 0.5  # [n, L, d]
    area = (upper - lower).prod(-1)
    log_v, se = region.log_volume(20_000)
    for k in range(2):
        points = lower[:, k] + (upper - lower)[:, k] * torch.rand(40_000, 4, 2)
        inside = region.contains(points)[..., k].double()
        share = inside.mean(0)
        volume, error = area[:, k] * share, area[:, k] * (share * (1 - share) / 40_000).sqrt()
        assert bool(((log_v[:, k].exp() - volume).abs() < 4 * (error + se[:, k] * volume)).all())
        # uniform in the region: the same share of both in every half plane
        assert bool(region.contains(draws[:, :, k])[..., k].all())
        mean = (inside.unsqueeze(-1) * points).sum(0) / inside.sum(0).unsqueeze(-1)
        spread = draws[:, :, k].std(0)
        assert bool(((draws[:, :, k].mean(0) - mean).abs() < 0.05 * spread).all())
    assert bool((se == 0).all()) is (n_components == 1)


@pytest.mark.parametrize("n_components", [1, 2])
def test_bounding_box_against_draws(n_components):
    loss = _loss(n_components, seed=1)
    x, y = _data(400, 4)
    region = SLSConformal(loss, [0.1, 0.4]).fit(x, y)(x[:4])
    torch.manual_seed(0)
    draws = torch.stack([region.sample((20_000,), level=k) for k in range(2)], dim=2)
    low, high = draws.amin(0), draws.amax(0)  # [n, L, d], a little inside the region
    torch.manual_seed(1)
    lower, upper = region.bounding_box(2048)
    assert lower.shape == upper.shape == (4, 2, 2)
    slack = 0.05 if n_components == 1 else 0.15  # the edge itself, or draws from inside
    assert bool(((lower - low).abs() < slack * (high - low)).all())
    assert bool(((upper - high).abs() < slack * (high - low)).all())
    if n_components == 1:  # few points on the edge beat many inside
        lower, upper = region.bounding_box(256)
        assert bool(((upper - lower) > 0.97 * (high - low)).all())


def test_a_region_that_is_the_whole_space():
    loss = _loss(1)
    x, y = _data(5, 5)
    with pytest.raises(ValueError, match="too few calibration rows"):
        SLSConformal(loss, 0.1).fit(x, y)
    x, y = _data(100, 5)
    cp = SLSConformal(loss, 0.1).fit(x, y, weights=torch.ones(100))
    weights = torch.tensor([1.0, 1e9])
    region = cp.region(x[:2], test_weights=weights)
    assert region.contains(1e3 * torch.ones(2, 2)).tolist() == [False, True]
    assert torch.isposinf(region.log_volume()[0]).tolist() == [False, True]
    assert torch.isposinf(region.bounding_box()[1]).tolist() == [[False, False], [True, True]]
    with pytest.raises(ValueError, match="unbounded"):
        cp(x[:2], test_weights=weights)


def test_errors():
    loss = _loss(1)
    x, y = _data(50, 6)
    with pytest.raises(ValueError, match=r"takes contexts \[n, 3\], got \(50, 2\)"):
        SLSConformal(loss).fit(x[:, :2], y)
    with pytest.raises(RuntimeError, match=r"call fit\(x, y\) first"):
        SLSConformal(loss)(x)
    with pytest.raises(ValueError, match="does not support missing-target masks"):
        SLSConformal(loss).fit(x, y, mask=torch.ones(50, 2, dtype=torch.bool))
    region = SLSConformal(loss).fit(x, y)(x)
    with pytest.raises(NotImplementedError, match="no predictive distribution"):
        region.predictive.sample()
