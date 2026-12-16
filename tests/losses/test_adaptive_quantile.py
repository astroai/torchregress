"""AdaptiveQuantileLoss (AdaQR, Rudenko et al. 2026, arXiv:2610.13909)."""

import math

import numpy as np
import pytest
import torch

from torchregress.losses import AdaptiveQuantileLoss, MultiQuantileLoss


def _gaussian_abs_mean(
    q: torch.Tensor, y: torch.Tensor, s: float, n: int = 400_000
) -> torch.Tensor:
    """Monte Carlo E|q - Y| for Y ~ N(y, s^2)."""
    g = torch.Generator().manual_seed(0)
    draws = y + s * torch.randn(n, generator=g, dtype=torch.float64)
    return (q.reshape(-1, 1) - draws.reshape(1, -1)).abs().mean(dim=1)


def test_sigma_to_zero_is_twice_pinball():
    torch.manual_seed(0)
    q = torch.randn(6, 9).sort(dim=1).values
    y = torch.randn(6)
    loss = AdaptiveQuantileLoss(9, scale_penalty=0.0, scale_offset=0.0, min_scale=1e-9)
    y_pred = torch.cat([q, torch.zeros(6, 1)], dim=1)
    pinball = MultiQuantileLoss(loss.quantiles.tolist())(q, y)
    assert torch.allclose(loss(y_pred, y), 2 * pinball, atol=1e-6)


def test_closed_form_matches_half_energy_distance():
    """With levels (i - 1/2)/Q the loss is half the squared energy distance + lambda sigma."""
    q = torch.tensor([-0.7, -0.1, 0.4, 1.3], dtype=torch.float64)
    y, s, lam = torch.tensor(0.2, dtype=torch.float64), 0.6, 0.3
    loss = AdaptiveQuantileLoss(4, scale_penalty=lam, scale_offset=0.0, min_scale=1e-12)
    raw = torch.tensor([s], dtype=torch.float64)
    value = loss(torch.cat([q, raw]).reshape(1, -1), y.reshape(1)).item()
    e_xy = _gaussian_abs_mean(q, y, s).mean().item()
    e_xx = (q.reshape(-1, 1) - q.reshape(1, -1)).abs().mean().item()
    e_yy = 2 * s / math.sqrt(math.pi)
    tau = loss.quantiles.double()
    const = ((2 * tau - 1) * y).mean().item()  # model-free term kept in the loss
    expected = e_xy - 0.5 * e_xx - 0.5 * e_yy + lam * s + const
    assert value == pytest.approx(expected, abs=3e-3)


def test_gradients_match_authors_parameterisation():
    """regularizer r = 1 - lambda sqrt(pi) in the authors' code gives the same gradients."""
    torch.manual_seed(1)
    r = 0.3
    loss = AdaptiveQuantileLoss(7, scale_penalty=(1 - r) / math.sqrt(math.pi), min_scale=1e-4)
    y_pred = torch.randn(5, 8, requires_grad=True)
    y = torch.randn(5)
    g1 = torch.autograd.grad(loss(y_pred, y), y_pred)[0]
    y2 = y_pred.detach().clone().requires_grad_()
    preds, sigma = y2[:, :-1], (y2[:, -1:] + 0.5).abs() + 1e-4
    err = preds - y[:, None]
    phi = torch.distributions.Normal(0.0, 1.0).cdf
    external = (
        math.sqrt(2 / math.pi) * sigma * torch.exp(-(err**2) / 2 / sigma**2)
        + err * (2 * phi(err / sigma) - 1)
    ).mean()
    internal = (
        preds.mean()
        - 2 * (loss.quantiles[None] * preds).mean()
        - sigma.mean() * r / math.sqrt(math.pi)
    )
    g2 = torch.autograd.grad(external + internal, y2)[0]
    assert torch.allclose(g1, g2, atol=1e-6)


def test_shapes_multi_target_mask_and_helpers():
    loss = AdaptiveQuantileLoss(5, reduction="none")
    y_pred = torch.randn(4, 6, 3)
    target = torch.randn(4, 3)
    out = loss(y_pred, target)
    assert out.shape == (4, 3)
    assert loss.point_prediction(y_pred).shape == (4, 3)
    assert (loss.smoothing_scale(y_pred) > 0).all()
    target[0, 1] = float("nan")
    mask = torch.isfinite(target)
    y_pred.requires_grad_()
    total = AdaptiveQuantileLoss(5)(y_pred, target, mask=mask)
    total.backward()
    assert torch.isfinite(total) and torch.isfinite(y_pred.grad).all()


@pytest.mark.parametrize(
    "bad", [dict(quantiles=[0.5, 0.2]), dict(scale_penalty=-1.0), dict(min_scale=0.0)]
)
def test_invalid_arguments(bad):
    with pytest.raises(ValueError):
        AdaptiveQuantileLoss(**bad)


def test_wrong_head_width():
    with pytest.raises(ValueError, match="1 scale"):
        AdaptiveQuantileLoss(5)(torch.randn(3, 5), torch.randn(3))


def test_learned_scale_tracks_noise():
    """The smoothing head should give larger scales where the label noise is larger."""
    torch.manual_seed(0)
    n = 4000
    x = torch.rand(n, 1)
    noise = 0.05 + 0.6 * x[:, 0]
    y = torch.sin(3 * x[:, 0]) + noise * torch.randn(n)
    model = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Linear(64, 22))
    loss = AdaptiveQuantileLoss(21, scale_penalty=0.2)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(600):
        idx = torch.randint(0, n, (256,))
        opt.zero_grad()
        loss(model(x[idx]), y[idx]).backward()
        opt.step()
    with torch.no_grad():
        grid = torch.linspace(0.05, 0.95, 50).reshape(-1, 1)
        scale = loss.smoothing_scale(model(grid))[:, 0].numpy()
    rho = np.corrcoef(np.argsort(np.argsort(scale)), np.arange(50))[0, 1]
    assert rho > 0.8
