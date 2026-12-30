"""Prediction-powered estimates of a mean and of a quantile."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.distributions import Normal

from torchregress.distributions import interval
from torchregress.inference import ppi_mean, ppi_quantile

F64 = torch.float64
POWERS = (0.0, 1.0, None)


def _samples(
    n: int, m: int, *columns: int, noise: float = 0.3, scale: float = 1.0, seed: int = 0
) -> tuple[Tensor, Tensor, Tensor]:
    """Outcomes N(0, 1), noisy predictions of them, and predictions for other rows."""
    g = torch.Generator().manual_seed(seed)

    def draw(rows: int) -> Tensor:
        return torch.randn(rows, *columns, generator=g, dtype=F64)

    y = draw(n)
    other = scale * math.sqrt(1.0 + noise**2) * draw(m)
    return y, scale * (y + noise * draw(n)), other


# ------------------------------------------------------------------------- mean


@pytest.mark.parametrize("power", POWERS)
@pytest.mark.parametrize("n", [8, 40])
def test_mean_covers_the_truth_with_few_labels(n: int, power: float | None) -> None:
    low, high = interval(ppi_mean(*_samples(n, 500, 6000), power=power), alpha=0.1)
    covered = ((low <= 0.0) & (high >= 0.0)).double().mean()
    assert abs(float(covered) - 0.9) < 0.018  # standard error 0.004


def test_tuned_mean_is_the_most_precise() -> None:
    for scale in (1.0, 0.2, -1.0):  # -1: predictions with the wrong sign
        samples = _samples(50, 2000, 2000, scale=scale)
        spread = {p: float(ppi_mean(*samples, power=p).loc.std()) for p in POWERS}
        assert spread[None] < 0.45 * spread[0.0]
        assert spread[None] < 1.02 * spread[1.0]


def test_useless_predictions_cost_almost_nothing() -> None:
    y, _, other = _samples(100, 1000, 2000)
    pred = torch.randn(100, 2000, dtype=F64, generator=torch.Generator().manual_seed(5))
    tuned, labels = ppi_mean(y, pred, other), ppi_mean(y, pred, other, power=0.0)
    assert float(tuned.loc.std() / labels.loc.std()) < 1.02


def test_power_one_is_the_mean_of_the_predictions_plus_the_mean_error() -> None:
    y, f, u = _samples(30, 400)
    est = ppi_mean(y, f, u, power=1.0)
    assert float(est.loc) == pytest.approx(float(u.mean() + (y - f).mean()), rel=1e-12)
    a, b = float((y - f).var() / 30), float(u.var() / 400)
    assert float(est.scale) == pytest.approx(math.sqrt(a + b), rel=1e-12)
    assert float(est.df) == pytest.approx((a + b) ** 2 / (a**2 / 29 + b**2 / 399), rel=1e-12)


def test_power_zero_is_the_t_interval_of_the_labels() -> None:
    from scipy import stats

    y, f, u = _samples(12, 400)
    low, high = interval(ppi_mean(y, f, u, power=0.0), alpha=0.05)
    want = stats.t.interval(0.95, 11, float(y.mean()), float(y.std()) / math.sqrt(12))
    assert (float(low), float(high)) == pytest.approx(want, rel=1e-9)


def test_tuned_mean_is_unchanged_by_a_linear_map_of_the_predictions() -> None:
    y, f, u = _samples(40, 300)
    one, two = ppi_mean(y, f, u), ppi_mean(y, 5.0 - 3.0 * f, 5.0 - 3.0 * u)
    torch.testing.assert_close(two.loc, one.loc)
    torch.testing.assert_close(two.scale, one.scale)
    torch.testing.assert_close(two.df, one.df)


def test_mean_follows_the_units_of_the_outcome() -> None:
    y, f, u = _samples(40, 300)
    one = ppi_mean(y, f, u)
    for shift, unit in ((1e6, 1.0), (0.0, 1e-20), (0.0, 1e20)):
        two = ppi_mean(shift + unit * y, shift + unit * f, shift + unit * u)
        torch.testing.assert_close((two.loc - shift) / unit, one.loc, rtol=1e-6, atol=1e-9)
        torch.testing.assert_close(two.scale / unit, one.scale, rtol=1e-6, atol=0.0)


def test_perfect_predictions_use_every_row() -> None:
    y, _, other = _samples(100, 900)
    est = ppi_mean(y, y, other)
    assert float(est.loc) == pytest.approx(float(torch.cat([y, other]).mean()), abs=0.01)
    assert float(est.scale) == pytest.approx(1.0 / math.sqrt(1000), rel=0.1)


def test_constant_predictions_give_the_mean_of_the_labels() -> None:
    y, _, other = _samples(20, 50)
    est = ppi_mean(y, torch.ones_like(y), torch.ones_like(other))
    assert float(est.loc) == pytest.approx(float(y.mean()), rel=1e-12)
    assert float(est.scale) == pytest.approx(float(y.std()) / math.sqrt(20), rel=0.05)


@pytest.mark.parametrize("n", [7, 50, 200])
def test_the_value_of_constant_predictions_does_not_matter(n: int) -> None:
    y, _, other = _samples(n, 777)
    zero = ppi_mean(y, torch.zeros_like(y), torch.zeros_like(other))
    for value in (0.1, 1.1, 1e-3, 123.456, -0.7):  # their mean is off by rounding
        est = ppi_mean(y, torch.full_like(y, value), torch.full_like(other, value))
        for name in ("loc", "scale", "df"):
            torch.testing.assert_close(getattr(est, name), getattr(zero, name), rtol=1e-9, atol=0.0)


def test_mean_of_integers_arrays_and_columns() -> None:
    y = np.array([0, 1, 1, 0, 1])
    pred = np.array([0.1, 0.8, 0.7, 0.3, 0.9])
    est = ppi_mean(y, pred, np.linspace(0.0, 1.0, 50))
    assert est.loc.dtype == torch.float64 and 0.4 < float(est.loc) < 0.8
    ys, f, u = _samples(30, 60, 3)
    both = ppi_mean(ys, f, u)
    assert both.batch_shape == (3,)
    torch.testing.assert_close(both.loc[1], ppi_mean(ys[:, 1], f[:, 1], u[:, 1]).loc)


# --------------------------------------------------------------------- quantile


@pytest.mark.parametrize("q", [0.5, 0.9])
def test_quantile_covers_the_truth_and_is_narrower_than_with_labels_alone(q: float) -> None:
    truth = float(Normal(0.0, 1.0).icdf(torch.tensor(q, dtype=F64)))
    covered, width = [], {0.0: 0.0, None: 0.0}
    for seed in range(300):
        samples = _samples(150, 800, seed=seed)
        for power in width:
            low, high = interval(ppi_quantile(*samples, q, power=power), alpha=0.1)
            width[power] += float(high - low)
            if power is None:
                covered.append(float(low <= truth <= high))
    assert 0.84 < np.mean(covered) < 0.95  # standard error 0.017
    assert width[None] < 0.8 * width[0.0]


def test_quantile_of_the_labels_alone_is_an_order_statistic() -> None:
    y, f, u = _samples(101, 50)
    est = ppi_quantile(y, f, u, 0.5, power=0.0)
    assert float(est.icdf(torch.tensor(0.5, dtype=F64))) == pytest.approx(
        float(y.median()), abs=1e-4
    )
    for end in interval(est, alpha=0.1):
        assert float((y - end).abs().min()) < 1e-4


def test_quantile_follows_an_increasing_map() -> None:
    y, f, u = _samples(80, 300)
    one = interval(ppi_quantile(y, f, u, 0.7), alpha=0.2)
    two = interval(ppi_quantile(y.exp(), f.exp(), u.exp(), 0.7), alpha=0.2)
    torch.testing.assert_close(torch.stack(two), torch.stack(one).exp(), rtol=1e-4, atol=0.0)


def test_quantile_of_a_million_predictions() -> None:
    truth = torch.randn(1_000_200, generator=torch.Generator().manual_seed(0))
    est = ppi_quantile(truth[:200], truth[:200], truth[200:], 0.25)  # perfect predictions
    middle, (low, high) = est.icdf(torch.tensor(0.5)), interval(est, alpha=0.1)
    assert float(middle) == pytest.approx(-0.6745, abs=0.005)
    assert float(high - low) < 0.02


# ----------------------------------------------------------------------- errors


def test_wrong_inputs_are_refused() -> None:
    y, f, u = _samples(10, 20)
    with pytest.raises(ValueError, match="same shape"):
        ppi_mean(y, f[:5], u)
    with pytest.raises(ValueError, match="same shape"):
        ppi_mean(y, f, u.unsqueeze(-1))
    with pytest.raises(ValueError, match="at least 3 labelled"):
        ppi_mean(y[:2], f[:2], u)
    with pytest.raises(ValueError, match="finite"):
        ppi_mean(y, f, torch.full((5,), torch.nan))
    with pytest.raises(ValueError, match="q must be"):
        ppi_quantile(y, f, u, 1.0)
    with pytest.raises(ValueError, match="one outcome"):
        ppi_quantile(y.unsqueeze(-1), f.unsqueeze(-1), u.unsqueeze(-1), 0.5)
