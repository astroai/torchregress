"""Prediction-powered population distributions: GREG, transport (AIPW) and diagonal PPI++."""

from __future__ import annotations

import math

import pytest
import torch

from torchregress.inference import (
    DistributionPPI,
    EstimatingEquationPPI,
    cross_fit_density_ratio,
    grid_expectation,
)
from torchregress.utils import CDFBasis, HistogramBasis, LinearSplineBasis

DT = torch.float64
EDGES = torch.linspace(-4.0, 6.0, 11, dtype=DT)
GRID = torch.linspace(-4.0, 6.0, 401, dtype=DT)


def _population(n, g, shift=0.0):
    x = torch.randn(n, generator=g, dtype=DT) + shift
    y = 1.0 + 0.8 * x + 0.4 * torch.randn(n, generator=g, dtype=DT)
    return x, y.clamp(-3.99, 5.99)


def _pred_masses(x, bias=0.0, sd=0.5):
    """Gaussian predictive masses on GRID (cell masses by CDF differences)."""
    mid = torch.cat([GRID[:1] - 1e9, 0.5 * (GRID[1:] + GRID[:-1]), GRID[-1:] + 1e9])
    mu = (1.0 + 0.8 * x + bias)[:, None]
    cdf = 0.5 * (1 + torch.erf((mid[None, :] - mu) / (sd * math.sqrt(2))))
    return cdf[:, 1:] - cdf[:, :-1]


def _truth(basis, g):
    _, y = _population(400_000, g)
    return basis.evaluate(y).mean(0)


def test_bases():
    h = HistogramBasis(torch.tensor([0.0, 1.0, 2.0], dtype=DT))
    out = h.evaluate(torch.tensor([-0.1, 0.0, 0.99, 1.0, 2.0, 2.1], dtype=DT))
    assert out.tolist() == [[0, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 0]]
    lin = LinearSplineBasis(torch.tensor([0.0, 1.0, 3.0], dtype=DT))
    v = lin.evaluate(torch.tensor([0.0, 0.5, 2.0, 3.0, 3.5], dtype=DT))
    assert torch.allclose(v[:4].sum(1), torch.ones(4, dtype=DT))
    assert torch.allclose(v[1], torch.tensor([0.5, 0.5, 0.0], dtype=DT))
    assert torch.allclose(v[2], torch.tensor([0.0, 0.5, 0.5], dtype=DT))
    assert float(v[4].sum()) == 0.0
    c = CDFBasis(torch.tensor([0.0, 1.0], dtype=DT)).evaluate(torch.tensor([0.5], dtype=DT))
    assert c.tolist() == [[0.0, 1.0]]
    with pytest.raises(ValueError):
        HistogramBasis(torch.tensor([0.0, 0.0, 1.0]))


def test_lam_one_is_classical_ppi_formula():
    g = torch.Generator().manual_seed(0)
    basis = HistogramBasis(EDGES)
    xg, yg = _population(300, g)
    xu, _ = _population(5_000, g)
    mg = grid_expectation(_pred_masses(xg, bias=0.3), GRID, basis)
    mu = grid_expectation(_pred_masses(xu, bias=0.3), GRID, basis)
    est = DistributionPPI(basis, yg, mg, mu, lam=1.0).fit()
    manual = mu.mean(0) + (basis.evaluate(yg) - mg).mean(0)
    assert torch.allclose(est.theta, manual, atol=1e-10)
    assert float(est.theta.sum()) == pytest.approx(1.0, abs=1e-12)
    assert est.cov.shape == (10, 10)
    assert float(est.cov.sum()) == pytest.approx(0.0, abs=1e-12)


def test_auto_diag_picks_per_component_weights():
    g = torch.Generator().manual_seed(1)
    n, big_n = 400, 20_000
    y = torch.randn(n, 2, generator=g, dtype=DT)
    f = torch.stack(
        [
            y[:, 0] + 0.1 * torch.randn(n, generator=g, dtype=DT),
            torch.randn(n, generator=g, dtype=DT),
        ],
        1,
    )  # coord 1: useless prediction
    fu = torch.randn(big_n, 2, generator=g, dtype=DT)
    ee = EstimatingEquationPPI(lambda th, z: z - th, y, f, fu, lam="auto_diag")
    est = ee.fit(torch.zeros(2))
    assert isinstance(est.lam, torch.Tensor) and est.lam.shape == (2,)
    assert float(est.lam[0]) > 0.9 and float(est.lam[1]) < 0.2
    scalar = EstimatingEquationPPI(lambda th, z: z - th, y, f, fu, lam="auto").fit(torch.zeros(2))
    assert float(est.cov.trace()) <= float(scalar.cov.trace()) + 1e-12
    # fixed vector lam reproduces the coordinate-wise formula
    lam = torch.tensor([0.7, 0.2], dtype=DT)
    fixed = EstimatingEquationPPI(lambda th, z: z - th, y, f, fu, lam=lam).fit(torch.zeros(2))
    assert torch.allclose(fixed.theta, lam * fu.mean(0) + (y - lam * f).mean(0), atol=1e-10)
    reg = ee.region(
        est, torch.tensor([[0.0]], dtype=DT), interest=[0], critical="block_bootstrap", n_boot=99
    )
    assert reg.statistic.shape == (1,)


def test_design_based_greg_is_unbiased_under_informative_sampling():
    g = torch.Generator().manual_seed(2)
    basis = HistogramBasis(EDGES)
    truth = _truth(basis, g)
    errs_w, errs_naive = [], []
    for _ in range(20):
        x, y = _population(20_000, g)
        pi = torch.sigmoid(1.5 * x - 3.0)  # bright (large x) objects over-targeted
        take = torch.rand(x.numel(), generator=g, dtype=DT) < pi
        m = grid_expectation(_pred_masses(x, bias=0.4), GRID, basis)  # biased model
        w = DistributionPPI(basis, y[take], m[take], m, labeled_weights=1 / pi[take]).fit()
        naive = basis.evaluate(y[take]).mean(0)
        errs_w.append(w.theta - truth)
        errs_naive.append(naive - truth)
    bias_w = torch.stack(errs_w).mean(0).abs().max()
    bias_naive = torch.stack(errs_naive).mean(0).abs().max()
    assert float(bias_w) < 0.01 < float(bias_naive)


def test_transport_aipw_with_cross_fit_density_ratio():
    g = torch.Generator().manual_seed(3)
    basis = HistogramBasis(EDGES)
    truth = _truth(basis, g)
    xt, _ = _population(30_000, g)
    xg, yg = _population(1_500, g, shift=0.8)  # gold is covariate-shifted
    folds_g = torch.arange(xg.numel()) % 5
    folds_t = torch.arange(xt.numel()) % 5
    r = cross_fit_density_ratio(xg, xt, folds_g, folds_t)
    true_r = torch.exp(-0.5 * xg**2 + 0.5 * (xg - 0.8) ** 2)
    assert float(torch.corrcoef(torch.stack([r.log(), true_r.log()]))[0, 1]) > 0.99
    m_t = grid_expectation(_pred_masses(xt, bias=0.4), GRID, basis)
    m_g = grid_expectation(_pred_masses(xg, bias=0.4), GRID, basis)
    est = DistributionPPI(basis, yg, m_g, m_t, labeled_weights=r).fit()
    stack_err = (m_t.mean(0) - truth).abs().max()
    err = (est.theta - truth).abs().max()
    assert float(err) < 0.5 * float(stack_err)
    keep = est.gold_support >= 10
    assert not bool(keep.all())  # the shifted gold misses the low tail
    z = ((est.theta - truth)[keep] / est.se[keep]).abs()
    assert float(z.max()) < 4.5
    with pytest.raises(ValueError, match="degenerate"):
        est.constrained("simplex")  # empty gold bins: no Mahalanobis metric there
    simplex = est.constrained("simplex", metric="euclidean")
    assert float(simplex.sum()) == pytest.approx(1.0, abs=1e-10) and bool((simplex >= 0).all())


def test_region_and_mean_functional():
    g = torch.Generator().manual_seed(4)
    xg, yg = _population(500, g)
    xu, _ = _population(10_000, g)
    mean_pred_g = (1.0 + 0.8 * xg + 0.2).unsqueeze(-1)
    mean_pred_u = (1.0 + 0.8 * xu + 0.2).unsqueeze(-1)
    ppi = DistributionPPI(lambda y: y, yg, mean_pred_g, mean_pred_u, lam="auto")
    est = ppi.fit()
    reg = ppi.region(est, torch.tensor([[1.0], [3.0]], dtype=DT), interest=[0], critical="chi2")
    assert bool(reg.contains[0]) and not bool(reg.contains[1])


def test_cdf_basis_monotone_summary():
    g = torch.Generator().manual_seed(5)
    basis = CDFBasis(torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0], dtype=DT))
    xg, yg = _population(200, g)
    xu, _ = _population(5_000, g)
    ppi = DistributionPPI(
        basis,
        yg,
        grid_expectation(_pred_masses(xg), GRID, basis),
        grid_expectation(_pred_masses(xu), GRID, basis),
    )
    est = ppi.fit()
    mono = est.constrained("monotone")
    assert bool((mono[1:] >= mono[:-1] - 1e-12).all())


def test_fail_closed():
    basis = HistogramBasis(torch.tensor([0.0, 1.0, 2.0], dtype=DT))
    pred = torch.full((4, 2), 0.5, dtype=DT)
    with pytest.raises(ValueError, match="sum to one"):
        DistributionPPI(basis, torch.tensor([0.5, 1.5, 0.2, 3.0], dtype=DT), pred, pred)
    with pytest.raises(ValueError):
        grid_expectation(
            torch.tensor([[0.5, 0.6]], dtype=DT), torch.tensor([0.0, 1.0], dtype=DT), basis
        )
    xg = torch.tensor([0.0, 0.1, 0.2, 0.3], dtype=DT)
    xt = torch.tensor([5.0, 5.1, 5.2, 5.3], dtype=DT)  # separable
    with pytest.raises(RuntimeError, match="converge"):
        cross_fit_density_ratio(xg, xt, torch.tensor([0, 1, 0, 1]), torch.tensor([0, 1, 0, 1]))
