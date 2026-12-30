"""The adaptive quantile loss."""

from __future__ import annotations

import pytest
import torch
from scipy import integrate, stats

from torchregress.experimental.quantile import AdaptiveQuantileLoss
from torchregress.losses import MultiQuantileLoss


def test_adaptive_loss_is_the_pinball_loss_smoothed_by_a_normal() -> None:
    """The loss of level tau is 2 E[pinball(q + sigma Z)] + (lambda - 1 / sqrt(pi)) sigma."""
    loss = AdaptiveQuantileLoss([0.2, 0.7], scale_penalty=0.4, scale_offset=0.0, min_scale=1e-9)
    q, sigma, y = (0.3, 1.1), 0.8, 0.5
    want = 0.0
    for level, value in zip((0.2, 0.7), q, strict=True):

        def pinball(z: float, v: float = value, tau: float = level) -> float:
            r = y - (v + sigma * z)
            return 2 * max(tau * r, (tau - 1) * r) * stats.norm.pdf(z)

        want += integrate.quad(pinball, -12, 12, points=[(y - value) / sigma])[0] / 2
    want += (0.4 - 1 / torch.pi**0.5) * sigma
    got = loss(torch.tensor([[*q, sigma]], dtype=torch.float64), torch.tensor([y]))
    assert got.item() == pytest.approx(want, abs=1e-7)


def test_adaptive_loss_without_smoothing_is_twice_the_pinball_loss() -> None:
    q, y = torch.randn(20, 5).double(), torch.randn(20).double()
    loss = AdaptiveQuantileLoss(5, scale_offset=0.0, min_scale=1e-9)
    levels = (torch.arange(5) + 0.5) / 5
    raw = torch.cat([q, torch.zeros(20, 1)], -1)
    torch.testing.assert_close(loss(raw, y), 2 * MultiQuantileLoss(levels)(q, y), atol=1e-7, rtol=0)
    assert loss.distribution(raw).batch_shape == (20,)
