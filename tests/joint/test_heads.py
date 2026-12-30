"""The networks that ``JointRegressor`` trains, and the energy score of the generator."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, Matern
from torch import Tensor

from tests.accelerator import DEVICE, captured
from torchregress.distributions import Empirical, tree_map
from torchregress.joint._heads import (
    EnergyHead,
    FlowHead,
    GaussianHead,
    GaussianProcessHead,
    Head,
    MixtureHead,
    _student_errors,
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


# ═══════════════════════════════════════════════════════════════ Gaussian process


def _smooth(n: int, seed: int = 0) -> tuple[Tensor, Tensor]:
    """A wave in the first of three features with noise 0.1, and a line in the second with 0.3."""
    gen = torch.Generator().manual_seed(seed)
    x, e = torch.randn(n, 3, generator=gen), torch.randn(n, 2, generator=gen)
    wave = torch.sin(2.0 * x[:, 0]) + 0.1 * e[:, 0]
    return x, torch.stack([wave, x[:, 1] + 0.3 * (0.8 * e[:, 0] + 0.6 * e[:, 1])], 1)


def _with_weights(n: int, seed: int) -> tuple[GaussianProcessHead, Tensor, Tensor, Tensor, Tensor]:
    """A fitted head, solved again for errors with a given weight in each row: with the targets in
    its units, the covariance of its functions, the weights and the leave-one-out residuals."""
    x, y = _smooth(n, seed)
    head = GaussianProcessHead(x, y)
    units = (y.double() - head.loc) / head.scale
    signal = head._covariance(head.x, head.lengths, head.trend)
    weight = torch.linspace(0.2, 1.8, n).double().unsqueeze(1)
    return head, units, signal, weight, head._solve(signal, units, weight)


def test_a_gaussian_process_predicts_as_in_scikit_learn() -> None:
    head, units, _, weight, _ = _with_weights(80, seed=0)
    x_new, _ = _smooth(9, seed=1)
    centers, spreads = head._moments(x_new.double())
    for j, (size, noise) in enumerate(zip(head.size.tolist(), head.noise.tolist())):
        trend = ConstantKernel(size * float(head.trend) / 3) * DotProduct(1e-6)
        smooth = ConstantKernel(size) * Matern(head.lengths.numpy(), nu=2.5)
        errors = (size * noise / weight.squeeze(1)).numpy()
        same = GaussianProcessRegressor(
            ConstantKernel(size) + trend + smooth, optimizer=None, alpha=errors
        ).fit(head.x, units[:, j])
        mean, spread = same.predict(x_new.double(), return_std=True)
        spread = (spread**2 + size * noise) ** 0.5  # of a new row, whose weight is 1
        torch.testing.assert_close(centers[:, j], head.loc[j] + head.scale[j] * torch.tensor(mean))
        torch.testing.assert_close(spreads[:, j], head.scale[j] * torch.tensor(spread))


def test_the_noise_of_a_gaussian_process_has_the_best_leave_one_out_score() -> None:
    head, units, signal, weight, residuals = _with_weights(30, seed=2)
    grid = torch.logspace(-6.0, 3.0, 28).double()
    scores, sizes, expected = [], [], []
    for noise in grid:
        errors, variances = [], []
        for i in range(30):  # predict each row from the 29 others
            rest = torch.arange(30) != i
            covariance = signal[rest][:, rest] + torch.diag(noise / weight[rest, 0])
            solved = torch.linalg.solve(covariance, signal[rest, i])
            errors.append(units[i] - solved @ units[rest])
            variances.append(signal[i, i] - solved @ signal[rest, i])
        e, v = torch.stack(errors), torch.stack(variances).unsqueeze(1)
        size = (e.square() / (v + noise / weight)).mean(0)
        scores.append(-0.5 * (size * (v + noise / weight)).log().mean(0))
        sizes.append(size)
        expected.append(e / (size * (v + noise)).sqrt())
    best, both = torch.stack(scores).argmax(0), torch.arange(2)
    torch.testing.assert_close(head.noise, grid[best])
    torch.testing.assert_close(head.size, torch.stack(sizes)[best, both])
    torch.testing.assert_close(residuals, torch.stack(expected)[best, :, both].mT)


def test_student_errors_are_found_and_outliers_weigh_little() -> None:
    torch.manual_seed(0)
    root = torch.tensor([[0.5, 0.0], [1.2, 1.6]]).double()
    scale = (4.0 / torch.distributions.Chi2(4.0).sample((6000, 1))).sqrt()
    z = scale * torch.randn(6000, 2) @ root.mT.float()
    df, found, weight = _student_errors(z.double())
    assert df == 4.0
    torch.testing.assert_close(found, root, rtol=0.06, atol=0.02)
    distance = torch.linalg.solve_triangular(found, z.double().mT, upper=False).square().sum(0)
    torch.testing.assert_close(weight[:, 0], 6.0 / (4.0 + distance), rtol=1e-3, atol=0)
    z = torch.randn(200, 3).double()
    z[5, 1] = 60.0
    weight = _student_errors(z)[2]
    assert float(weight[5]) < 0.02 and float(weight[torch.arange(200) != 5].min()) > 0.2


@pytest.mark.parametrize("glitch", [0.0, 80.0])
def test_a_gaussian_process_finds_the_features_that_matter(glitch: float) -> None:
    x, y = _smooth(150, seed=3)
    x_new, y_new = _smooth(1000, seed=4)
    y[7] += glitch  # one row, far off in both targets
    head = GaussianProcessHead(x, y)
    assert float(head.lengths[0]) < 2.0 < 4.0 < float(head.lengths[1:].min())
    law = head.distribution(x_new)
    inside = (x_new.abs() < 2.0).all(1)
    error = (law.mean - y_new)[inside].square().mean(0).sqrt()
    torch.testing.assert_close(error, torch.tensor([0.1, 0.3]), rtol=0.3, atol=0)
    torch.testing.assert_close(law.stddev[inside].mean(0), error, rtol=0.4, atol=0)
    assert 0.5 < float(head.root[1, 0]) < 0.9  # 0.8 for the errors of the data
    # It is less sure where it has seen nothing, up to the spread of the prior.
    far = head.distribution(torch.tensor([[4.0, 0.0, 0.0], [12.0, 0.0, 0.0]])).stddev[:, 0]
    assert float(far[1]) > float(far[0]) > 3.0 * float(error[0])


def test_a_gaussian_process_takes_constant_targets_and_repeated_rows() -> None:
    x, y = _smooth(40, seed=5)
    x, y = torch.cat([x, x]), torch.cat([y, y])
    y[:, 1] = 7.0
    law = GaussianProcessHead(x, y).distribution(x[:4])
    torch.testing.assert_close(law.mean[:, 1], torch.full((4,), 7.0))
    assert float(law.stddev[:, 1].max()) < 1e-3
    assert bool(torch.isfinite(law.log_prob(y[:4])).all())
    one = GaussianProcessHead(x[:, :1], y[:, :1]).distribution(x[:4, :1])
    assert one.event_shape == (1,) and float((one.mean - law.mean[:, :1]).abs().max()) < 0.2
    # Without noise it goes through the points.
    exact = GaussianProcessHead(x[:40], torch.sin(x[:40]))
    torch.testing.assert_close(exact.distribution(x[:40]).mean, x[:40].sin(), atol=2e-3, rtol=0)


def test_a_gaussian_process_is_the_same_in_blocks_and_on_every_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y = _smooth(60, seed=6)
    x_new, _ = _smooth(50, seed=7)
    law = GaussianProcessHead(x, y).distribution(x_new)
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", 600)  # 10 rows at once
    other = GaussianProcessHead(x.to(DEVICE), y.to(DEVICE)).distribution(x_new.to(DEVICE))
    assert other.mean.device.type == torch.device(DEVICE).type
    torch.testing.assert_close(other.mean.cpu(), law.mean, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(other.stddev.cpu(), law.stddev, atol=1e-4, rtol=1e-4)
