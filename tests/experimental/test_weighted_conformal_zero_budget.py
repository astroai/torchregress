"""Weighted split conformal (Tibshirani et al. 2019) through ``DriftRobustConformal``.

At zero drift budget ``DriftRobustConformal`` is the weighted split conformal
threshold; these tests replace the ones of the removed
``NonExchangeableConformalRegressor`` (deprecated in 0.4, removed in 0.5).
"""

from __future__ import annotations

import pytest
import torch

from torchregress.conformal import finite_sample_quantile
from torchregress.experimental.drift import DriftRobustConformal


def test_uniform_weights_recover_finite_sample_quantile() -> None:
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float64):
        scores = torch.rand(300, dtype=dtype)
        alpha = 0.1
        ref = float(finite_sample_quantile(scores, alpha))
        drc = DriftRobustConformal(alpha).fit(scores, torch.ones(300, dtype=dtype))
        assert float(drc.thresholds()) == pytest.approx(ref)
        drc_none = DriftRobustConformal(alpha).fit(scores)
        assert float(drc_none.thresholds()) == pytest.approx(ref)
        diag = drc.weight_diagnostics()
        assert diag["tv_from_uniform"] == pytest.approx(0.0, abs=1e-12)
        assert diag["effective_sample_size"] == pytest.approx(300.0)
        assert diag["max_weight_ratio"] == pytest.approx(1.0 / 300.0)


def test_scale_invariant_threshold() -> None:
    scores = torch.arange(1.0, 101.0, dtype=torch.float64)
    a = DriftRobustConformal(0.1).fit(scores, torch.full((100,), 0.01, dtype=torch.float64))
    b = DriftRobustConformal(0.1).fit(scores, torch.ones(100, dtype=torch.float64))
    assert float(a.thresholds()) == float(b.thresholds()) == 91.0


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
        drc = DriftRobustConformal(alpha).fit(r_cal.abs(), w_cal)
        x_new = torch.randn(1, generator=g, dtype=torch.float64) + shift
        r_new = (0.3 + 0.2 * x_new.abs()) * torch.randn(1, generator=g, dtype=torch.float64)
        thr = drc.thresholds(torch.exp(shift * x_new - 0.5 * shift**2))
        covered += int(bool(r_new.abs() <= thr))
    sd = (alpha * (1.0 - alpha) / reps) ** 0.5
    assert covered / reps >= 1.0 - alpha - 3.0 * sd


def test_weights_cannot_see_conditional_drift() -> None:
    """Same inputs, changed p(y | x): no weighting of x restores coverage at zero budget."""
    scores = torch.zeros(100, dtype=torch.float64)
    target_scores = torch.ones(1000, dtype=torch.float64)
    for w in (None, torch.linspace(0.5, 2.0, 100, dtype=torch.float64)):
        thr = DriftRobustConformal(0.1).fit(scores, w).thresholds()
        assert float(thr) == 0.0
        assert float((target_scores <= thr).double().mean()) == 0.0
