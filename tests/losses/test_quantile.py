"""Quantile and expectile losses."""

from __future__ import annotations

import pytest
import torch

from torchregress.losses import MultiExpectileLoss, MultiQuantileLoss

LEVELS = [0.1, 0.5, 0.9]


def test_quantile_loss_is_the_mean_pinball_loss() -> None:
    q, y = torch.tensor([[-1.0, 0.0, 2.0]]), torch.tensor([0.5])
    want = (0.1 * 1.5 + 0.5 * 0.5 + (1 - 0.9) * 1.5) / 3
    assert MultiQuantileLoss(LEVELS)(q, y).item() == pytest.approx(want)


def test_expectile_loss_is_the_mean_asymmetric_squared_error() -> None:
    q, y = torch.tensor([[-1.0, 0.0, 2.0]]), torch.tensor([0.5])
    want = (0.1 * 1.5**2 + 0.5 * 0.5**2 + (1 - 0.9) * 1.5**2) / 3
    assert MultiExpectileLoss(LEVELS)(q, y).item() == pytest.approx(want)


@pytest.mark.parametrize(
    "loss, truth",
    [
        (MultiQuantileLoss, lambda y: torch.quantile(y, torch.tensor(LEVELS, dtype=y.dtype))),
        (MultiExpectileLoss, None),
    ],
)
def test_the_minimiser_is_the_quantile_or_the_expectile(loss, truth) -> None:
    y = torch.distributions.Exponential(1.0).sample((4001,)).double()
    q = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    fn = loss(LEVELS).double()
    optimizer = torch.optim.LBFGS([q], max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        value = fn(q.expand(len(y), 3), y)
        value.backward()
        return value

    optimizer.step(closure)
    if truth is not None:
        torch.testing.assert_close(q[0].detach(), truth(y), rtol=0, atol=0.04)
        return
    tau = torch.tensor(LEVELS, dtype=torch.float64)  # tau E(Y - e)+ = (1 - tau) E(e - Y)+
    above, below = (y[:, None] - q).clamp_min(0).mean(0), (q - y[:, None]).clamp_min(0).mean(0)
    torch.testing.assert_close(tau * above, (1 - tau) * below, rtol=0, atol=1e-4)


@pytest.mark.parametrize("loss", [MultiQuantileLoss, MultiExpectileLoss])
def test_crossing_is_penalised_by_its_size(loss) -> None:
    y = torch.zeros(2)
    ordered, crossed = torch.tensor([[-1.0, 0.0, 1.0]]), torch.tensor([[-1.0, 0.5, 0.2]])
    plain, penalised = loss(LEVELS, reduction="none"), loss(LEVELS, 2.0, reduction="none")
    q = torch.cat([ordered, crossed])
    torch.testing.assert_close(penalised(q, y) - plain(q, y), torch.tensor([0.0, 2.0 * 0.3]))


def test_several_targets_use_the_last_axis_for_the_levels() -> None:
    q, y = torch.randn(5, 2, 3), torch.randn(5, 2)
    loss = MultiQuantileLoss(LEVELS, reduction="none")
    torch.testing.assert_close(loss(q, y)[:, 1], loss(q[:, 1], y[:, 1]))


def test_the_distribution_has_the_predicted_quantiles() -> None:
    q = torch.randn(5, 3).sort(-1).values
    dist = MultiQuantileLoss(LEVELS).distribution(q)
    torch.testing.assert_close(dist.icdf(torch.tensor(LEVELS)[:, None]).T, q)


@pytest.mark.parametrize("loss", [MultiQuantileLoss, MultiExpectileLoss])
@pytest.mark.parametrize("levels", [[0.5, 0.1], [0.5, 0.5], [0.0, 0.5], [0.5, 1.0], []])
def test_levels_must_increase_inside_the_unit_interval(loss, levels) -> None:
    with pytest.raises(ValueError, match="strictly increasing inside"):
        loss(levels)


@pytest.mark.parametrize("loss", [MultiQuantileLoss, MultiExpectileLoss])
def test_levels_by_their_number(loss) -> None:
    torch.testing.assert_close(next(loss(3).buffers()), torch.tensor([0.25, 0.5, 0.75]))
    default = next(loss().buffers())
    torch.testing.assert_close(default, torch.linspace(0.05, 0.95, 19))
    assert loss().n_outputs == 19
