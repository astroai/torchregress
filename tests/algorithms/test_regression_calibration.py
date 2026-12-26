from __future__ import annotations

import pytest
import torch
from torch import Tensor
from torch.distributions import MultivariateNormal, Normal

from torchregress.algorithms import RegressionCalibration

DTYPE = torch.float64
CORRELATED = torch.tensor([[1.0, 0.6], [0.6, 1.0]], dtype=DTYPE)


def clean_inputs(n: int) -> Tensor:
    z = torch.randn(n, 2, dtype=DTYPE)
    return z @ torch.linalg.cholesky(CORRELATED).T + torch.tensor([3.0, -1.0], dtype=DTYPE)


def slopes(x: Tensor, y: Tensor) -> Tensor:
    x = x - x.mean(0)
    return torch.linalg.solve(x.T @ x, x.T @ (y - y.mean()))


def test_linear_coefficients_of_the_clean_inputs() -> None:
    torch.manual_seed(0)
    x = clean_inputs(20_000)
    y = x @ torch.tensor([1.0, -2.0], dtype=DTYPE) + 0.1 * torch.randn(len(x), dtype=DTYPE)
    sigma = torch.tensor([0.8, 0.3], dtype=DTYPE)
    observed = Normal(x + sigma * torch.randn_like(x), sigma)
    calibrated = RegressionCalibration().fit(observed)(observed)
    assert (slopes(observed.mean, y) - torch.tensor([1.0, -2.0])).abs().max() > 0.3
    assert (slopes(calibrated.mean, y) - torch.tensor([1.0, -2.0])).abs().max() < 0.05


def test_one_noise_level_gives_the_moment_estimator() -> None:
    torch.manual_seed(1)
    noise = torch.tensor([[0.3, 0.1], [0.1, 0.2]], dtype=DTYPE)
    x = clean_inputs(4000)
    w = MultivariateNormal(x, noise).sample()
    rc = RegressionCalibration().fit(MultivariateNormal(w, noise))
    centred = w - w.mean(0)
    torch.testing.assert_close(rc.mean_, w.mean(0))
    torch.testing.assert_close(rc.covariance_, centred.T @ centred / len(w) - noise)


def test_the_posterior_is_the_gaussian_one_for_every_row() -> None:
    torch.manual_seed(2)
    root = 0.5 * torch.randn(500, 2, 2, dtype=DTYPE)
    noise = root @ root.mT + 0.01 * torch.eye(2, dtype=DTYPE)
    x = clean_inputs(500)
    w = MultivariateNormal(x, noise).sample()
    rc = RegressionCalibration().fit(MultivariateNormal(w, noise))
    posterior = rc(MultivariateNormal(w, noise))
    precision = torch.linalg.inv(rc.covariance_) + torch.linalg.inv(noise)
    torch.testing.assert_close(
        posterior.covariance_matrix, torch.linalg.inv(precision), rtol=1e-6, atol=1e-9
    )
    pull = torch.linalg.solve(noise, (w - rc.mean_).unsqueeze(-1))
    mean = rc.mean_ + torch.linalg.solve(precision, pull).squeeze(-1)
    torch.testing.assert_close(posterior.mean, mean)


def test_the_truth_is_drawn_from_the_posterior() -> None:
    torch.manual_seed(3)
    x = clean_inputs(20_000)
    sigma = 0.05 * 40 ** torch.rand_like(x)  # noise over a factor of 40
    observed = Normal(x + sigma * torch.randn_like(x), sigma)
    posterior = RegressionCalibration().fit(observed)(observed)
    residual = (x - posterior.mean).unsqueeze(-1)
    z = torch.linalg.solve_triangular(posterior.scale_tril, residual, upper=False).squeeze(-1)
    assert z.mean(0).abs().max() < 0.03
    assert (torch.cov(z.T) - torch.eye(2)).abs().max() < 0.05


def test_rows_with_little_noise_count_more() -> None:
    torch.manual_seed(4)
    clean = torch.randn(200, 2000, dtype=DTYPE)
    sigma = 0.05 * 100 ** torch.rand_like(clean)
    w = clean + sigma * torch.randn_like(clean)
    fits = [RegressionCalibration().fit(Normal(a, s)).covariance_ for a, s in zip(w, sigma)]
    variance = torch.stack(fits).ravel()
    unweighted = w.var(1) - sigma.square().mean(1)
    assert variance.mean().item() == pytest.approx(1.0, abs=0.02)
    assert variance.std() < 0.4 * unweighted.std()


@pytest.mark.parametrize("unit", [1e3, 1e-4])
def test_the_units_of_the_inputs_do_not_matter(unit: float) -> None:
    torch.manual_seed(5)
    x = clean_inputs(3000)
    sigma = torch.tensor([0.5, 0.2], dtype=DTYPE)
    w = x + sigma * torch.randn_like(x)
    units = torch.tensor([1.0, unit], dtype=DTYPE)
    plain = RegressionCalibration().fit(Normal(w, sigma))(Normal(w, sigma))
    scaled = Normal(w * units, sigma * units)
    scaled = RegressionCalibration().fit(scaled)(scaled)
    torch.testing.assert_close(scaled.mean / units, plain.mean, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(scaled.stddev / units, plain.stddev, rtol=1e-6, atol=1e-8)


def test_exact_and_constant_inputs_are_kept() -> None:
    torch.manual_seed(6)
    x = clean_inputs(1000)
    inputs = torch.cat([x, torch.ones(1000, 1, dtype=DTYPE)], 1)
    sigma = torch.tensor([0.7, 0.0, 0.0], dtype=DTYPE)
    observed = Normal(inputs + sigma * torch.randn_like(inputs), sigma, validate_args=False)
    posterior = RegressionCalibration().fit(observed)(observed)
    torch.testing.assert_close(posterior.mean[:, 1:], inputs[:, 1:], atol=1e-5, rtol=0)
    assert (posterior.stddev[:, 1:] < 1e-5).all()
    # The exact input helps to predict the noisy one that it is correlated with.
    error = (posterior.mean - inputs)[:, 0].square().mean()
    alone = Normal(observed.mean[:, 0], observed.stddev[:, 0])
    assert error < (RegressionCalibration().fit(alone)(alone).mean - x[:, 0]).square().mean()


def test_noise_that_hides_everything_gives_the_mean() -> None:
    torch.manual_seed(7)
    observed = Normal(torch.randn(50), 3.0)
    posterior = RegressionCalibration().fit(observed)(observed)
    assert isinstance(posterior, Normal) and posterior.mean.dtype == torch.float32
    assert posterior.mean.std() < 1e-3 and posterior.stddev.max() < 1e-3


def test_new_rows_and_errors() -> None:
    torch.manual_seed(8)
    x = clean_inputs(100)
    rc = RegressionCalibration()
    with pytest.raises(RuntimeError, match=r"fitted before use: call fit\(x\) first"):
        rc(Normal(x, 0.1))
    rc.fit(Normal(x, 0.1))
    assert rc(Normal(x[:3], 0.5)).mean.shape == (3, 2)
    with pytest.raises(ValueError, match="fitted on 2 inputs, got 1"):
        rc(Normal(x[:, :1], 0.5))
    with pytest.raises(TypeError, match=r"such as Normal\(w, sigma\), got Tensor"):
        rc.fit(x)
    for few in (0, 1):
        with pytest.raises(ValueError, match=f"at least 2 rows, got {few}"):
            rc.fit(Normal(x[:few], 0.1))
    assert rc(Normal(x[:0], 0.1)).sample().shape == (0, 2)
    alone = RegressionCalibration().fit(Normal(x[:, 0], 0.1))
    assert alone(Normal(x[:0, 0], 0.1)).sample().shape == (0,)
