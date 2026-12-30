"""Evidential regression: a normal-inverse-gamma head and its Student-t predictive."""

from __future__ import annotations

import math

import pytest
import torch
from scipy import integrate, stats
from torch.distributions import StudentT

from torchregress.losses import EvidentialRegressionLoss

F64 = torch.float64


def test_predictive_is_the_integral_over_the_normal_inverse_gamma() -> None:
    raw = torch.tensor([0.3, 0.2, 0.7, -0.4], dtype=F64)
    loss = EvidentialRegressionLoss(coeff_nig=0.0)
    gamma, nu, alpha, beta = (v.item() for v in loss.evidence(raw))
    dist = loss.distribution(raw)
    assert isinstance(dist, StudentT)
    y = 1.7

    def integrand(variance: float) -> float:
        # The mean integrates to a Gaussian with variance s^2 (1 + 1 / nu).
        return stats.norm.pdf(y, gamma, math.sqrt(variance * (1 + 1 / nu))) * stats.invgamma.pdf(
            variance, alpha, scale=beta
        )

    want = -math.log(integrate.quad(integrand, 0, math.inf)[0])
    target = torch.tensor([y], dtype=F64)
    assert loss(raw, target).item() == pytest.approx(want, rel=1e-8)
    assert loss.proper and not EvidentialRegressionLoss().proper


def test_regularizer_is_the_error_times_the_evidence() -> None:
    torch.manual_seed(0)
    raw, y = torch.randn(6, 4, dtype=F64), torch.randn(6, 1, dtype=F64)
    gamma, nu, alpha, _ = EvidentialRegressionLoss().evidence(raw)
    extra = (y - gamma).abs() * (2 * nu + alpha)
    plain = EvidentialRegressionLoss(0.0, reduction="none")(raw, y)
    torch.testing.assert_close(
        EvidentialRegressionLoss(0.3, reduction="none")(raw, y), plain + 0.3 * extra
    )


def test_single_precision_is_enough_for_much_evidence() -> None:
    raw = torch.tensor([[0.0, 1.0, 1e6, 1e6]])
    loss, y = EvidentialRegressionLoss(1e-9), torch.tensor([[0.5]])
    torch.testing.assert_close(
        loss(raw, y).double(), loss(raw.double(), y.double()), rtol=1e-6, atol=0.0
    )


def test_parameters_stay_in_their_domain() -> None:
    raw = torch.full((2, 8), -1e3)
    gamma, nu, alpha, beta = EvidentialRegressionLoss().evidence(raw)
    assert gamma.shape == (2, 2)
    assert (nu > 0).all() and (alpha > 1).all() and (beta > 0).all()
    with pytest.raises(ValueError, match="4 values per target"):
        EvidentialRegressionLoss().evidence(torch.zeros(2, 6))


def test_it_learns_the_noise() -> None:
    torch.manual_seed(0)
    y = 2.0 + 0.5 * torch.randn(2000, 1)
    raw = torch.zeros(4, requires_grad=True)
    loss = EvidentialRegressionLoss()
    optimizer = torch.optim.Adam([raw], lr=0.05)
    for _ in range(500):
        optimizer.zero_grad()
        loss(raw.expand(2000, 4), y).backward()
        optimizer.step()
    dist = loss.distribution(raw.detach())
    assert dist.mean.item() == pytest.approx(2.0, abs=0.05)
    assert dist.scale.item() == pytest.approx(0.5, rel=0.15)
