"""Tests for prediction-powered estimating equations with block resampling."""

from __future__ import annotations

import math

import pytest
import torch

from torchregress.inference import (
    EstimatingEquationPPI,
    block_folds,
    cross_fit_predict,
    ppi_pp_mean_ci,
)

DT = torch.float64


def mean_score(theta, z):
    return z - theta  # [rows, Q] with z [rows, Q]


def linear_score(theta, batch):
    x, y = batch["x"], batch["y"]
    return x * (y - x @ theta).unsqueeze(-1)


def _mean_data(n=300, big_n=20_000, seed=0, d=1):
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(n, d, generator=g, dtype=DT) + 1.0
    f = y + 0.5 * torch.randn(n, d, generator=g, dtype=DT)
    yu = torch.randn(big_n, d, generator=g, dtype=DT) + 1.0
    fu = yu + 0.5 * torch.randn(big_n, d, generator=g, dtype=DT)
    return y, f, fu


def test_mean_matches_ppi_pp():
    y, f, fu = _mean_data()
    est = EstimatingEquationPPI(mean_score, y, f, fu).fit([0.0])
    ref = ppi_pp_mean_ci(y[:, 0], f[:, 0], fu[:, 0], lambdas=[est.lam])
    assert est.converged
    assert est.theta.item() == pytest.approx(ref["estimate"], abs=1e-6)
    # ppi_pp_mean_ci uses unbiased per-sample variances; ours uses a K/(K-1) factor.
    assert est.se.item() == pytest.approx(ref["se"], rel=1e-2)
    assert 0.0 < est.lam <= 1.0
    assert est.variance_ratio.item() < 1.0


def test_gold_only_is_weighted_mean():
    y, f, fu = _mean_data()
    w = torch.rand(y.shape[0], dtype=DT) + 0.5
    est = EstimatingEquationPPI(mean_score, y, f, fu, labeled_weights=w, lam=0.0).fit([0.0])
    assert est.theta.item() == pytest.approx(float((w * y[:, 0]).sum() / w.sum()), abs=1e-10)


def test_linear_score_and_one_step():
    g = torch.Generator().manual_seed(1)
    beta = torch.tensor([0.5, -1.0, 2.0], dtype=DT)
    n, big_n = 400, 30_000

    def draw(m):
        x = torch.cat([torch.ones(m, 1, dtype=DT), torch.randn(m, 2, generator=g, dtype=DT)], 1)
        y = x @ beta + torch.randn(m, generator=g, dtype=DT)
        return x, y

    x, y = draw(n)
    xu, yu = draw(big_n)
    f = y + 0.3 * torch.randn(n, generator=g, dtype=DT) + 0.2  # biased predictions
    fu = yu + 0.3 * torch.randn(big_n, generator=g, dtype=DT) + 0.2
    ee = EstimatingEquationPPI(
        linear_score, {"x": x, "y": y}, {"x": x, "y": f}, {"x": xu, "y": fu}, lam=1.0
    )
    solved = ee.fit(torch.zeros(3))
    one = ee.fit(torch.zeros(3), method="one_step")
    # Linear score: one Gauss-Newton step is exact.
    torch.testing.assert_close(one.theta, solved.theta, atol=1e-8, rtol=0)
    assert torch.all((solved.theta - beta).abs() < 4 * solved.se)


def _brute_force_score(ee, theta, lam, rows_g, rows_u):
    """Score recomputed from resampled rows (block bootstrap by duplication)."""
    psi = ee.score_fn(theta, ee.labeled[rows_g])
    mg = ee.score_fn(theta, ee.labeled_pred[rows_g])
    mu = ee.score_fn(theta, ee.unlabeled_pred[rows_u])
    return (psi - lam * mg).mean(0) + lam * mu.mean(0)


def test_exact_bootstrap_matches_resampling():
    y, f, fu = _mean_data(n=60, big_n=400, d=2)
    gb = torch.arange(60) % 7
    ub = torch.arange(400) % 7
    ee = EstimatingEquationPPI(mean_score, y, f, fu, labeled_blocks=gb, unlabeled_blocks=ub)
    theta = torch.tensor([0.9, 1.1], dtype=DT)
    tot = ee.block_totals(theta)
    lam = 0.7
    gen = torch.Generator().manual_seed(3)
    counts = ee._counts(5, gen)
    u_fast, _ = ee._resampled_statistic(tot, lam, counts, None, tot.score(lam))
    for b in range(5):
        rows_g = torch.cat(
            [
                torch.nonzero(ee.gold_block == k).reshape(-1).repeat(int(c))
                for k, c in enumerate(counts[b])
            ]
        )
        rows_u = torch.cat(
            [
                torch.nonzero(ee.unlabeled_block == k).reshape(-1).repeat(int(c))
                for k, c in enumerate(counts[b])
            ]
        )
        torch.testing.assert_close(u_fast[b], _brute_force_score(ee, theta, lam, rows_g, rows_u))


def _clustered(seed, n_blocks=40, per_gold=10, per_unl=200, tau=0.6):
    """Mean estimation with a shared block effect in labels and predictions."""
    g = torch.Generator().manual_seed(seed)
    eff = tau * torch.randn(n_blocks, 2, generator=g, dtype=DT)
    gb = torch.arange(n_blocks).repeat_interleave(per_gold)
    ub = torch.arange(n_blocks).repeat_interleave(per_unl)
    y = eff[gb] + torch.randn(gb.numel(), 2, generator=g, dtype=DT)
    yu = eff[ub] + torch.randn(ub.numel(), 2, generator=g, dtype=DT)
    f = y + 0.5 * torch.randn(gb.numel(), 2, generator=g, dtype=DT) + 0.3
    fu = yu + 0.5 * torch.randn(ub.numel(), 2, generator=g, dtype=DT) + 0.3
    return y, f, fu, gb, ub


def test_blocks_widen_covariance():
    y, f, fu, gb, ub = _clustered(0)
    iid = EstimatingEquationPPI(mean_score, y, f, fu, lam=1.0).fit(torch.zeros(2))
    blk = EstimatingEquationPPI(
        mean_score, y, f, fu, labeled_blocks=gb, unlabeled_blocks=ub, lam=1.0
    ).fit(torch.zeros(2))
    torch.testing.assert_close(iid.theta, blk.theta)
    assert torch.all(blk.se > 1.5 * iid.se)


@pytest.mark.parametrize("critical", ["chi2", "block_bootstrap"])
def test_block_region_coverage(critical):
    """The true mean (0, 0) is covered near the nominal 90% under block dependence."""
    hits = 0
    reps = 60
    for seed in range(reps):
        y, f, fu, gb, ub = _clustered(seed)
        ee = EstimatingEquationPPI(mean_score, y, f, fu, labeled_blocks=gb, unlabeled_blocks=ub)
        est = ee.fit(torch.zeros(2))
        stat, crit, pval, _ = ee.test(
            torch.zeros(2), lam=est.lam, critical=critical, alpha=0.1, n_boot=199, seed=seed
        )
        hits += int(pval > 0.1)
    # Binomial sd at 0.9 with 60 reps is ~0.04.
    assert hits / reps >= 0.78


def test_profiled_region_matches_wald_for_linear_score():
    y, f, fu = _mean_data(d=2)
    ee = EstimatingEquationPPI(mean_score, y, f, fu, lam=1.0)
    est = ee.fit(torch.zeros(2))
    centre = float(est.theta[0])
    half = 1.6448536269514722 * float(est.se[0])  # 90% two-sided
    grid = torch.tensor(
        [centre - 0.98 * half, centre + 0.98 * half, centre + 1.02 * half], dtype=DT
    )
    reg = ee.region(est, grid, interest=[0], alpha=0.1, critical="chi2")
    assert reg.dof == 1
    assert reg.contains.tolist() == [True, True, False]
    # The nuisance is profiled to its own estimate (independent coordinates up to
    # the sample correlation).
    assert torch.all((reg.theta[:, 1] - est.theta[1]).abs() < 3 * est.se[1])


def test_overidentified_j_statistic_small():
    g = torch.Generator().manual_seed(4)
    y = torch.randn(500, generator=g, dtype=DT)
    f = y + 0.3 * torch.randn(500, generator=g, dtype=DT)
    fu = torch.randn(20_000, generator=g, dtype=DT) * 1.04

    def score(theta, z):  # mean and second moment of a unit-variance variable
        return torch.stack([z - theta[0], (z - theta[0]) ** 2 - 1.0], dim=-1)

    est = EstimatingEquationPPI(score, y, f, fu).fit(torch.zeros(1))
    assert est.converged
    assert est.statistic < 10.0  # chi2_1 under correct specification


def test_block_folds_keep_blocks_together():
    blocks = torch.arange(50).repeat_interleave(
        torch.randint(1, 10, (50,), generator=torch.Generator().manual_seed(0))
    )
    folds = block_folds(blocks, 5, seed=1)
    for b in torch.unique(blocks):
        assert torch.unique(folds[blocks == b]).numel() == 1
    sizes = torch.bincount(folds)
    assert sizes.numel() == 5 and int(sizes.max() - sizes.min()) <= 9


def test_cross_fit_predict_is_out_of_fold():
    x = torch.arange(20, dtype=DT).unsqueeze(-1)
    y = x[:, 0].clone()
    folds = torch.arange(20) % 4

    def fit(xt, yt):
        return yt.mean()

    def predict(model, xt):
        return model.expand(xt.shape[0])

    pl, pu = cross_fit_predict(fit, predict, x, y, x[:3], folds)
    for i in range(20):
        assert pl[i].item() == pytest.approx(float(y[folds != folds[i]].mean()))
    assert pu[0].item() == pytest.approx(sum(float(y[folds != k].mean()) for k in range(4)) / 4)


def test_input_validation():
    y, f, fu = _mean_data(n=10, big_n=20)
    with pytest.raises(ValueError):
        EstimatingEquationPPI(mean_score, y, f[:5], fu)
    with pytest.raises(ValueError):
        EstimatingEquationPPI(
            mean_score, y, f, fu, labeled_blocks=torch.zeros(10, dtype=torch.long)
        )
    with pytest.raises(ValueError):
        EstimatingEquationPPI(mean_score, y, f, fu, lam=math.nan)


def test_one_step_reports_convergence_from_the_tolerance():
    # Linear score: one step is exact, so a second would not move.
    g = torch.Generator().manual_seed(2)
    x = torch.cat([torch.ones(300, 1, dtype=DT), torch.randn(300, 1, generator=g, dtype=DT)], 1)
    y = x @ torch.tensor([1.0, -0.5], dtype=DT) + torch.randn(300, generator=g, dtype=DT)
    xu = torch.cat([torch.ones(5000, 1, dtype=DT), torch.randn(5000, 1, generator=g, dtype=DT)], 1)
    yu = xu @ torch.tensor([1.0, -0.5], dtype=DT)
    linear = EstimatingEquationPPI(
        linear_score, {"x": x, "y": y}, {"x": x, "y": y}, {"x": xu, "y": yu}, lam=1.0
    )
    assert linear.fit(torch.zeros(2), method="one_step", tol=1e-8).converged
    # Mean of exp(y): a non-linear score, one step from far away is not converged.
    y1, f1, fu1 = _mean_data()

    def exp_mean_score(theta, z):
        return z.exp() - theta.exp()

    far = EstimatingEquationPPI(exp_mean_score, y1, f1, fu1).fit([5.0], method="one_step")
    assert not far.converged
