"""Unit tests for the weighted split conformal regressor."""

from __future__ import annotations

import pytest
import torch

from torchregress.losses.conformal import (
    NonExchangeableConformalRegressor,
    finite_sample_quantile,
)


def test_uniform_weights_recover_finite_sample_quantile() -> None:
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float64):
        scores = torch.randn(300, dtype=dtype)
        alpha = 0.1
        nexc = NonExchangeableConformalRegressor(alpha).calibrate(
            scores, torch.ones(300, dtype=dtype)
        )
        assert float(nexc.threshold_) == float(finite_sample_quantile(scores, alpha))
        # None-weights path is identical by construction.
        nexc_none = NonExchangeableConformalRegressor(alpha).calibrate(scores)
        assert float(nexc_none.threshold_) == float(finite_sample_quantile(scores, alpha))
        diag = nexc.weight_diagnostics()
        assert diag["tv_from_uniform"] == 0.0
        assert diag["effective_sample_size"] == pytest.approx(300.0)
        assert diag["max_weight_ratio"] == pytest.approx(1.0 / 300.0)
        assert nexc_none.weight_diagnostics() == {
            "n": 300.0,
            "effective_sample_size": 300.0,
            "max_weight_ratio": 1.0 / 300.0,
            "tv_from_uniform": 0.0,
        }


def test_oracle_weights_cover_under_covariate_shift() -> None:
    """Covariate shift with the true density ratio: coverage >= 1 - alpha.

    Source x ~ N(0, 1), target x ~ N(1, 1), residual noise sigma(x) = 0.3 + 0.2|x|,
    w(x) = exp(x - 1/2), absolute-residual scores and the test point's own weight
    (Tibshirani et al. 2019).  One test point per calibration draw, 3000 draws;
    the bound is 1 - alpha minus three binomial standard errors.
    """
    alpha, shift, n_cal, reps = 0.1, 1.0, 250, 3000
    g = torch.Generator().manual_seed(0)
    covered = 0
    for _ in range(reps):
        x_cal = torch.randn(n_cal, generator=g, dtype=torch.float64)
        r_cal = (0.3 + 0.2 * x_cal.abs()) * torch.randn(n_cal, generator=g, dtype=torch.float64)
        w_cal = torch.exp(shift * x_cal - 0.5 * shift**2)
        nexc = NonExchangeableConformalRegressor(alpha).calibrate(r_cal.abs(), w_cal)
        x_new = torch.randn(1, generator=g, dtype=torch.float64) + shift
        r_new = (0.3 + 0.2 * x_new.abs()) * torch.randn(1, generator=g, dtype=torch.float64)
        thr = nexc.thresholds(torch.exp(shift * x_new - 0.5 * shift**2))
        covered += int(bool(r_new.abs() <= thr))
    sd = (alpha * (1.0 - alpha) / reps) ** 0.5
    assert covered / reps >= 1.0 - alpha - 3.0 * sd


def test_weights_cannot_see_conditional_drift() -> None:
    """Same inputs, changed p(y | x): no weighting of x restores coverage.

    100 calibration residuals of zero and target residuals of one: the threshold
    is zero for uniform and for unequal weights alike, so target coverage is
    zero.  The class reports no coverage bound for this reason.
    """
    scores = torch.zeros(100, dtype=torch.float64)
    target_scores = torch.ones(1000, dtype=torch.float64)
    for w in (None, torch.linspace(0.5, 2.0, 100, dtype=torch.float64)):
        nexc = NonExchangeableConformalRegressor(0.1).calibrate(scores, w)
        assert float(nexc.threshold_) == 0.0
        assert float((target_scores <= nexc.threshold_).double().mean()) == 0.0
    assert not hasattr(nexc, "two_sided_coverage_bounds")


def test_interval_from_model_matches_manual_scores() -> None:
    torch.manual_seed(1)
    X = torch.randn(120, 4)
    y = X.sum(dim=-1, keepdim=True) + 0.1 * torch.randn(120, 1)
    Xt = torch.randn(40, 4)

    class Const(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[0], 1)

    model = Const().eval()
    nexc = NonExchangeableConformalRegressor(0.2)
    lo, hi = nexc.interval_from_model(model, X, y, Xt, alpha=0.2)
    ref = float(finite_sample_quantile(y.reshape(-1).abs(), 0.2))
    assert torch.allclose(hi - lo, torch.full_like(lo, 2.0 * ref))


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        NonExchangeableConformalRegressor(0.0)
    with pytest.raises(ValueError):
        NonExchangeableConformalRegressor(1.5)
    nexc = NonExchangeableConformalRegressor(0.1)
    with pytest.raises(RuntimeError):
        nexc.weight_diagnostics()
    with pytest.raises(ValueError):
        nexc.calibrate(torch.randn(10), torch.ones(11))
    with pytest.raises(ValueError):
        nexc.calibrate(torch.randn(10), -torch.ones(10))
    model = torch.nn.Linear(2, 1)
    with pytest.raises(ValueError):
        nexc.interval_from_model(model, torch.randn(5, 2), torch.randn(7, 1), torch.randn(3, 2))
