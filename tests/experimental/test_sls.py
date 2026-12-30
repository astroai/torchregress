"""Super-level-set regression: the frontier function, its schedule and what it learns."""

from __future__ import annotations

import copy
import math

import pytest
import torch
from torch.distributions import MultivariateNormal

from torchregress.experimental.sls import SLSLoss, _Component

F64 = torch.float64


@pytest.mark.parametrize("n_targets, rank", [(1, None), (3, None), (3, 1)])
def test_each_component_is_an_ellipsoid_behind_a_volume_preserving_flow(n_targets, rank) -> None:
    torch.manual_seed(0)
    part = _Component(n_targets, 4, rank, hidden=16, n_transforms=4).double()
    y, context = torch.randn(5, n_targets, dtype=F64), torch.randn(5, 4, dtype=F64)
    # It starts as an ellipsoid: the flow is the identity.
    torch.testing.assert_close(part.push(y, context), y)
    for p in part.parameters():
        p.data += 0.3 * torch.randn_like(p)
    z = part.push(y, context)
    assert n_targets == 1 or (z - y).abs().max() > 0.01
    torch.testing.assert_close(part.pull(z, context), y)
    jacobian = torch.autograd.functional.jacobian(lambda v: part.push(v, context[:1]), y[:1])
    assert torch.linalg.det(jacobian[0, :, 0]).item() == pytest.approx(1.0)
    # The squared radius and the log volume come from one matrix, P = L L^T.
    centre, factor = part.ellipsoid(context)
    value, half_log_det = part(y, context)
    precision = factor @ factor.mT
    r = z - centre
    torch.testing.assert_close(value, torch.einsum("ni,nij,nj->n", r, precision, r))
    torch.testing.assert_close(half_log_det, 0.5 * torch.logdet(precision))


def test_schedule_counts_training_steps_only_and_is_saved() -> None:
    torch.manual_seed(0)
    loss = SLSLoss(2, 3, warmup_steps=2)
    context, y = torch.randn(8, 3), torch.randn(8, 2)
    for _ in range(5):
        loss(context, y)
    assert loss.step_counter == 5
    loss.eval()
    assert loss(context, y) == loss(context, y) and loss.step_counter == 5
    fresh = SLSLoss(2, 3, warmup_steps=2)
    fresh.load_state_dict(loss.state_dict())
    assert fresh.eval()(context, y) == loss(context, y)
    # The window narrows from 0.4 to 0.05 after the warmup.
    loss.step_counter = 0
    assert loss._half_width() == 0.4
    loss.step_counter = 10_000
    assert loss._half_width() == pytest.approx(0.05)


def test_a_late_step_of_a_long_run_is_finite() -> None:
    torch.manual_seed(0)
    loss = SLSLoss(2, 3, n_components=3, warmup_steps=0)
    loss.step_counter = 10**7
    context = torch.randn(8, 3, requires_grad=True)
    value = loss(context, 50 * torch.randn(8, 2))
    value.backward()
    assert value.isfinite() and context.grad.isfinite().all()


def test_the_level_set_covers_and_is_nearly_the_smallest() -> None:
    """One Gaussian: the best 80% region is an ellipse of known area."""
    torch.manual_seed(0)
    cov = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
    y = MultivariateNormal(torch.tensor([1.0, -2.0]), cov).sample((4000,))
    context = torch.ones(4000, 1)
    loss = SLSLoss(2, 1, alpha=0.2, n_components=2, hidden_dim=32, warmup_steps=100)
    optimizer = torch.optim.Adam(loss.parameters(), lr=3e-3)
    for _ in range(500):
        rows = torch.randint(0, 4000, (512,))
        optimizer.zero_grad()
        loss(context[rows], y[rows]).backward()
        optimizer.step()
    loss.eval()
    inside = loss.frontier(context, y) <= loss.level(context)
    assert inside.float().mean().item() == pytest.approx(0.8, abs=0.04)
    grid = 5 * (2 * torch.rand(200_000, 2) - 1) + torch.tensor([1.0, -2.0])
    ones = torch.ones(200_000, 1)
    area = 100 * (loss.frontier(ones, grid) <= loss.level(ones)).float().mean().item()
    best = math.pi * -2 * math.log(0.2) * cov.det().sqrt().item()
    assert 0.85 * best < area < 1.2 * best


def test_settings_are_checked() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        SLSLoss(0, 3)
    with pytest.raises(ValueError, match=r"alpha must lie in \(0, 1\)"):
        SLSLoss(2, 3, alpha=1.0)
    loss = SLSLoss(2, 3)
    assert copy.deepcopy(loss).n_targets == 2
