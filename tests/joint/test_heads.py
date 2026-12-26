"""The networks that ``JointRegressor`` trains, and the energy score of the generator."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from tests.accelerator import DEVICE, captured
from torchregress.distributions import Empirical, tree_map
from torchregress.joint._heads import (
    EnergyHead,
    FlowHead,
    GaussianHead,
    Head,
    MixtureHead,
    masked_energy_score,
)
from torchregress.metrics import energy_score

P, D = 3, 4  # features, targets
HEADS: dict[str, Callable[[], Head]] = {
    "gaussian": lambda: GaussianHead(P, D, 16, 1, None),
    "low-rank gaussian": lambda: GaussianHead(P, D, 16, 1, 2),
    "mixture": lambda: MixtureHead(P, D, 16, 1, 3, max_std=5.0),
    "flow": lambda: FlowHead(P, D, 16, 1, n_transforms=2),
    "energy": lambda: EnergyHead(P, D, 16, 1, D, 2),
}
MASKED = [name for name, make in HEADS.items() if make().supports_missing]


def _rows(n: int, seed: int = 0) -> tuple[Tensor, Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x, y = torch.randn(n, P, generator=gen), torch.randn(n, D, generator=gen)
    mask = torch.rand(n, D, generator=gen) > 0.4
    mask[0], mask[1] = False, True  # nothing and everything observed
    return x, y, mask


@pytest.mark.parametrize("name", HEADS)
def test_a_training_step_can_be_captured(name: str) -> None:
    """See ``test_a_step_of_a_loss_can_be_captured`` in ``tests/test_device_parity.py``."""
    head = HEADS[name]().to(DEVICE)
    x, y, mask = (t.to(DEVICE) for t in _rows(8))

    def step() -> None:
        head.loss(x, y, None).backward()
        if name in MASKED:
            head.loss(x, y, mask).backward()

    step()
    with captured():
        step()


@pytest.mark.parametrize("name", MASKED)
def test_missing_targets_do_not_enter_the_loss(name: str) -> None:
    torch.manual_seed(0)
    head = HEADS[name]()
    x, y, mask = _rows(12)
    losses, grads = [], []
    for fill in (0.0, 1e6):
        head.zero_grad()
        torch.manual_seed(1)  # the energy head draws its noise
        loss = head.loss(x, torch.where(mask, y, fill), mask)
        loss.backward()
        losses.append(loss.detach())
        grads.append(torch.cat([p.grad.flatten() for p in head.parameters()]))
    assert torch.equal(losses[0], losses[1]) and torch.equal(grads[0], grads[1])
    assert bool(torch.isfinite(grads[0]).all()) and float(grads[0].abs().sum()) > 0


@pytest.mark.parametrize("name", [name for name in HEADS if name != "energy"])
def test_the_loss_is_the_mean_negative_log_density(name: str) -> None:
    torch.manual_seed(0)
    head = HEADS[name]()
    x, y, _ = _rows(12)
    with torch.no_grad():
        expected = -head.distribution(x).log_prob(y).mean()
        torch.testing.assert_close(head.loss(x, y, None), expected)
        assert head.predictive(x).batch_shape == (12,)


def test_the_gaussian_head_starts_at_the_standard_normal() -> None:
    dist = HEADS["gaussian"]().distribution(_rows(5)[0])
    torch.testing.assert_close(dist.mean, torch.zeros(5, D))
    torch.testing.assert_close(
        dist.covariance_matrix, torch.eye(D).expand(5, D, D), atol=3e-4, rtol=0
    )
    # The low-rank factor starts small but not at zero, where its gradient would vanish.
    low_rank = HEADS["low-rank gaussian"]().distribution(_rows(5)[0]).covariance_matrix
    off = low_rank - torch.diag_embed(low_rank.diagonal(dim1=-2, dim2=-1))
    assert 0 < off.abs().max().item() < 0.01


# ------------------------------------------------------------------ the generator


def test_the_energy_loss_is_the_energy_score() -> None:
    gen = torch.Generator().manual_seed(0)
    draws, y = torch.randn(40, 5, 3, generator=gen), torch.randn(40, 3, generator=gen)
    ours = masked_energy_score(draws, y, None)
    # the formula of Shen and Meinshausen (2024), over the pairs j != k
    distance = (draws - y.unsqueeze(1)).norm(dim=-1).mean(1)
    spread = (draws.unsqueeze(1) - draws.unsqueeze(2)).norm(dim=-1).sum((1, 2))
    torch.testing.assert_close(ours, distance - spread / (2 * 5 * 4))


def test_with_missing_targets_it_is_the_energy_score_of_the_observed_ones() -> None:
    x, y, mask = _rows(30, seed=1)
    draws = torch.randn(30, 4, D, generator=torch.Generator().manual_seed(2))
    ours = masked_energy_score(draws, y, mask)
    assert float(ours[0]) == 0.0
    for i in range(1, 30):
        if bool(mask[i].any()):
            seen = Empirical(draws[i, :, mask[i]].unsqueeze(1), event_dims=1)
            assert float(ours[i]) == pytest.approx(
                float(energy_score(seen, y[i : i + 1, mask[i]])), abs=1e-6
            )


def test_a_draw_on_the_observation_has_a_finite_gradient() -> None:
    head = EnergyHead(P, D, 8, 1, noise_dim=2, n_draws=2)
    x, _, mask = _rows(6)
    eps = torch.randn(6, 2, 2)
    with torch.no_grad():
        y = head.generate(x, eps)[:, 0].clone()
    head._mean_score(x, y, mask, eps).backward()
    assert all(bool(torch.isfinite(p.grad).all()) for p in head.parameters())


def test_draws_come_in_blocks_and_follow_the_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    head = EnergyHead(P, D, 16, 1, D, 2)
    x = _rows(9)[0]
    pred = head.predictive(x)
    assert not pred.has_density
    with pytest.raises(NotImplementedError, match="no density"):
        pred.log_prob(torch.zeros(9, D))
    numbers = 9 * head._width * 100  # of 100 draws
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", numbers)
    torch.manual_seed(1)
    draws = pred.sample((250,))
    assert draws.shape == (250, 9, D)
    torch.manual_seed(1)
    whole = torch.cat([head.draw(x, 100), head.draw(x, 100), head.draw(x, 50)], 1)
    assert torch.equal(draws, whole.movedim(1, 0))
    # A tree of the features: rows can be selected, and the network is shared.
    some = tree_map(lambda t: t[2:4], pred)
    assert some.batch_shape == (2,) and torch.equal(some.x, x[2:4]) and some.head is head


def test_the_scores_of_the_generator_are_in_the_units_of_the_data() -> None:
    torch.manual_seed(0)
    head = EnergyHead(P, D, 16, 1, D, 2)
    x, y, mask = _rows(20)
    unit = head.row_scores(x, y, mask, torch.ones(D), seed=3)
    assert math.isnan(float(unit[0]))  # nothing observed
    scaled = head.row_scores(x, y, mask, torch.full((D,), 100.0), seed=3)
    torch.testing.assert_close(scaled[1:], 100.0 * unit[1:], equal_nan=True)
    torch.testing.assert_close(
        unit[1:].nanmean(), head.validation(x[1:], y[1:], mask[1:], 3)(), rtol=0.2, atol=0
    )
