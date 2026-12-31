"""Tests for prediction-powered estimating equations with block resampling."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy.optimize import curve_fit

from tests.accelerator import DEVICE
from torchregress.inference import (
    EstimatingEquationPPI,
    block_folds,
    ppi_mean,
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
    ref = ppi_mean(y[:, 0], f[:, 0], fu[:, 0], power=est.lam)
    assert est.converged
    assert est.theta.item() == pytest.approx(float(ref.loc), abs=1e-6)
    # The jackknife divides by n - 1 once more than the sample variance of a mean does.
    assert est.se.item() == pytest.approx(float(ref.scale), rel=1e-2)
    assert 0.0 < est.lam <= 1.0
    assert est.variance_ratio.item() < 1.0


def test_accelerator_matches_cpu():
    """In double precision on every device: the sums of an Apple GPU, which has none, are taken on
    the CPU."""
    data = [t.float() for t in _mean_data(d=2)]
    on_cpu, on_device = (
        EstimatingEquationPPI(mean_score, *(t.to(where) for t in data)) for where in ("cpu", DEVICE)
    )
    want, got = on_cpu.fit([0.0, 0.0]), on_device.fit([0.0, 0.0])
    assert got.theta.dtype == DT and (got.theta.device.type == DEVICE or DEVICE == "mps")
    torch.testing.assert_close(got.theta.cpu(), want.theta)
    torch.testing.assert_close(got.cov.cpu(), want.cov)
    want, got = (e.test([1.0, 1.0], lam=0.5) for e in (on_cpu, on_device))  # the same resamples
    assert got[:3] == pytest.approx(want[:3])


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


def test_single_precision_rows_reach_the_score_in_double():
    g = torch.Generator().manual_seed(2)
    x = torch.stack([torch.ones(2000), torch.randn(2000, generator=g)], dim=-1)
    y = x @ torch.tensor([1.0, 2.0]) + torch.randn(2000, generator=g)
    block = torch.arange(2000) // 10

    def fit(x, y):
        labeled = {"x": x[:300], "y": y[:300], "row": torch.arange(300)}
        rest = {"x": x[300:], "y": y[300:], "row": torch.arange(1700)}
        ppi = EstimatingEquationPPI(
            linear_score,
            labeled,
            labeled,
            rest,
            labeled_blocks=block[:300],
            unlabeled_blocks=block[300:],
        )
        return ppi.fit(torch.zeros(2))

    single, double = fit(x, y), fit(x.double(), y.double())
    torch.testing.assert_close(single.theta, double.theta)
    torch.testing.assert_close(single.se, double.se)


def _some_without_prediction(n, kind):
    """Which of ``n`` gold rows have a prediction: all, or a share that differs between blocks."""
    return torch.ones(n, dtype=torch.bool) if kind == "all" else torch.arange(n) % 11 % 3 > 0


def _brute_force_score(theta, lam, y, f, fu, has, rows_g, rows_u):
    """Score recomputed from resampled rows (block bootstrap by duplication)."""
    psi, m = y[rows_g] - theta, torch.where(has[:, None], f - theta, 0.0)[rows_g]
    share = has[rows_g].double().mean()
    return (psi - lam * m).mean(0) + lam * share * (fu[rows_u] - theta).mean(0)


@pytest.mark.parametrize("predicted", ["all", "some"])
def test_exact_bootstrap_matches_resampling(predicted):
    y, f, fu = _mean_data(n=60, big_n=400, d=2)
    gb = torch.arange(60) % 7
    ub = torch.arange(400) % 7
    has = _some_without_prediction(60, predicted)
    ee = EstimatingEquationPPI(
        mean_score,
        y,
        torch.where(has[:, None], f, math.nan),
        fu,
        labeled_pred_mask=has,
        labeled_blocks=gb,
        unlabeled_blocks=ub,
    )
    theta = torch.tensor([0.9, 1.1], dtype=DT)
    tot = ee._block_totals(theta, jacobian=True)
    lam = 0.7
    counts = ee._counts(5, torch.Generator().manual_seed(3))
    u_fast, _ = ee._resampled_statistic(tot, lam, counts, torch.zeros(5, 0), ())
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
        want = _brute_force_score(theta, lam, y, f, fu, has, rows_g, rows_u)
        torch.testing.assert_close(u_fast[b], want)


@pytest.mark.parametrize("predicted", ["all", "some"])
@pytest.mark.parametrize("lam", [0.7, torch.tensor([0.2, 0.9], dtype=DT)])
def test_influence_is_the_derivative_by_the_weight_of_a_block(predicted, lam):
    y, f, fu = _mean_data(n=60, big_n=400, d=2)
    gb, ub = torch.arange(60) % 7, torch.arange(400) % 9
    has = _some_without_prediction(60, predicted)
    theta = torch.tensor([0.9, 1.1], dtype=DT)

    def totals(block, change):  # with the weights of one block changed by a small factor
        ppi = EstimatingEquationPPI(
            mean_score,
            y,
            f,
            fu,
            labeled_pred_mask=has,
            labeled_weights=1.0 + change * (gb == block).double(),
            unlabeled_weights=1.0 + change * (ub == block).double(),
            labeled_blocks=gb,
            unlabeled_blocks=ub,
        )
        return ppi._block_totals(theta)

    def slope(block, step=1e-5):
        up, down = (totals(block, change).score(lam) for change in (step, -step))
        return (up - down) / (2 * step)

    labels, predictions, others = totals(0, 0.0).influences
    want = labels + lam * predictions
    changes = torch.stack([slope(block) for block in range(9)])
    torch.testing.assert_close(changes[:7], want, rtol=1e-6, atol=1e-9)
    # The blocks without gold rows count by the sum of their squares.
    rest = changes[7:].T @ changes[7:]
    torch.testing.assert_close(lam * (lam * others).T, rest, rtol=1e-6, atol=1e-12)


def test_gold_rows_without_a_prediction_count_with_their_label():
    g = torch.Generator().manual_seed(7)
    y, yu = (1.0 + torch.randn(m, 1, generator=g, dtype=DT) for m in (300, 20_000))
    f, fu = (v + 2.0 * torch.randn(len(v), 1, generator=g, dtype=DT) for v in (y, yu))
    has = _some_without_prediction(300, "some")
    f = torch.where(has[:, None], f, math.nan)
    est = EstimatingEquationPPI(mean_score, y, f, fu, labeled_pred_mask=has).fit([0.0])
    share = float(has.double().mean())
    want = y.mean() - est.lam * share * (f[has].mean() - fu.mean())
    assert est.theta.item() == pytest.approx(float(want), abs=1e-9)
    # Var = [sum of (1 - rho^2) over the rows with a prediction + the others] / n^2, rho^2 = 1/5.
    assert est.variance_ratio.item() == pytest.approx(1 - share / 5, abs=0.05)
    fewer = EstimatingEquationPPI(mean_score, y[has], f[has], fu).fit([0.0])
    assert est.se.item() < 0.9 * fewer.se.item()
    with pytest.raises(ValueError, match="no gold row has a prediction"):
        EstimatingEquationPPI(mean_score, y, f, fu, labeled_pred_mask=~has & has)
    with pytest.raises(ValueError, match="300 entries"):
        EstimatingEquationPPI(mean_score, y, f, fu, labeled_pred_mask=has[1:])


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


@pytest.mark.parametrize("n_blocks, predicted", [(None, 1.0), (8, 1.0), (8, 0.6)])
def test_covariance_is_that_of_refits_without_each_block(n_blocks, predicted):
    """Least squares with rows of high leverage. Without blocks and predictions it is HC3."""
    g = torch.Generator().manual_seed(5)
    x, xu = (torch.randn(m, 3, generator=g, dtype=DT) ** 3 for m in (40, 90))
    beta = torch.tensor([1.0, -2.0, 0.5], dtype=DT)
    y = x @ beta + torch.randn(40, generator=g, dtype=DT)
    lam = 0.0 if n_blocks is None else 0.6
    block, block_u = (torch.arange(m) % (n_blocks or m) for m in (40, 90))
    has = torch.rand(40, generator=g) < predicted

    def fit(keep, keep_u):
        blocks = (block[keep], block_u[keep_u]) if n_blocks else (None, None)
        return EstimatingEquationPPI(
            linear_score,
            {"x": x[keep], "y": y[keep]},
            {"x": x[keep], "y": 0.8 * (x @ beta)[keep]},
            {"x": xu[keep_u], "y": 0.8 * (xu @ beta)[keep_u]},
            labeled_pred_mask=has[keep],
            labeled_blocks=blocks[0],
            unlabeled_blocks=blocks[1],
            lam=lam,
        ).fit(torch.zeros(3))

    everything = torch.ones(90, dtype=torch.bool)
    est = fit(everything[:40], everything)
    changes = torch.stack(
        [
            fit(block != k, block_u != k if n_blocks else everything).theta - est.theta
            for k in range(n_blocks or 40)
        ]
    )
    torch.testing.assert_close(est.cov, changes.T @ changes)
    if n_blocks is None:
        inverse = torch.linalg.inv(x.T @ x)
        leverage = ((x @ inverse) * x).sum(1)
        meat = (x.T * ((y - x @ est.theta) / (1 - leverage)) ** 2) @ x
        torch.testing.assert_close(est.cov, inverse @ meat @ inverse)
        torch.testing.assert_close(est.cov_gold, est.cov)


def logistic_score(theta, batch):
    x, y = batch["x"], batch["y"]
    return x * (y - torch.sigmoid(x @ theta)).unsqueeze(-1)


@pytest.mark.parametrize("lam", ["auto", "auto_diag"])
@pytest.mark.parametrize("score", [linear_score, logistic_score])
def test_the_units_of_a_covariate_do_not_matter(score, lam):
    """An intercept next to a covariate such as a mass of 1e11 or a length of 1e-9."""
    g = torch.Generator().manual_seed(7)
    x, xu = (torch.randn(m, 3, generator=g, dtype=DT) for m in (200, 2000))
    x[:, 0] = xu[:, 0] = 1.0
    beta = torch.tensor([0.5, -1.0, 0.8], dtype=DT)
    y, yu = ((z @ beta + torch.randn(len(z), generator=g, dtype=DT)) for z in (x, xu))
    f, fu = (0.7 * v + 0.2 * torch.randn(len(v), generator=g, dtype=DT) for v in (y, yu))
    if score is logistic_score:
        y, f, fu = (y > 0).to(DT), torch.sigmoid(2 * f), torch.sigmoid(2 * fu)

    def run(unit):
        ppi = EstimatingEquationPPI(
            score,
            {"x": x * unit, "y": y},
            {"x": x * unit, "y": f},
            {"x": xu * unit, "y": fu},
            lam=lam,
        )
        est = ppi.fit(torch.zeros(3))
        assert est.converged
        grid = est.theta[1] + est.se[1] * torch.tensor([-2.0, 0.5, 1.0], dtype=DT)
        kind = "block_bootstrap" if score is linear_score else "chi2"
        region = ppi.region(est, grid, interest=[1], critical=kind, n_boot=99)
        scaled = est.theta * unit, est.se * unit, est.cov_gold.diagonal().sqrt() * unit
        return *scaled, torch.as_tensor(est.lam), region.statistic, region.pvalue

    want = run(torch.ones(3, dtype=DT))
    for a, b in ((1e11, 1.0), (1e-9, 1e4)):
        got = run(torch.tensor([1.0, a, b], dtype=DT))
        for value, right in zip(got, want, strict=True):
            torch.testing.assert_close(value, right, rtol=1e-7, atol=1e-9)


def test_the_power_has_the_smallest_mean_variance_ratio():
    """Of all parameters, also of one that has a much smaller variance than the others."""
    g = torch.Generator().manual_seed(8)
    x, xu = (torch.randn(m, 2, generator=g, dtype=DT) for m in (3000, 9000))
    x, xu = (z * torch.tensor([1.0, 100.0], dtype=DT) for z in (x, xu))
    y = x.sum(1) + (1 + x[:, 0].abs()) * torch.randn(3000, generator=g, dtype=DT)
    yu = xu.sum(1) + (1 + xu[:, 0].abs()) * torch.randn(9000, generator=g, dtype=DT)
    rows = {"x": x, "y": y}, {"x": x, "y": y + x[:, 0].sin()}, {"x": xu, "y": yu + xu[:, 0].sin()}

    def ratio(lam):
        est = EstimatingEquationPPI(linear_score, *rows, lam=lam).fit(torch.zeros(2))
        return est.variance_ratio.mean().item(), est.lam

    best, lam = ratio("auto")
    assert 0.2 < lam < 0.95 and best < 0.6
    assert best < min(ratio(lam - 0.05)[0], ratio(lam + 0.05)[0])


@pytest.mark.parametrize("mean", [torch.clone, torch.sigmoid, torch.exp])
@pytest.mark.parametrize("lam", ["auto", "auto_diag"])
def test_a_group_without_an_event_does_not_decide_the_power_for_all(mean, lam):
    """Its labels fit a rate of 0 exactly, and in a logistic or a Poisson regression they have no
    finite estimate of its coefficient: neither is a standard error to compare with."""
    g = torch.Generator().manual_seed(4)
    share = torch.tensor([0.0, 0.3, 0.4, 0.5, 0.6], dtype=DT)

    def score(theta, batch):
        return batch["x"] * (batch["y"] - mean(batch["x"] @ theta)).unsqueeze(-1)

    def rows(n):
        group = torch.arange(n) % 5
        y, other = (torch.rand(n, generator=g, dtype=DT) < share[group] for _ in range(2))
        wrong = torch.rand(n, generator=g, dtype=DT) < 0.1
        x = torch.eye(5, dtype=DT)[group]
        # some predictions of an event also in the first group
        f = torch.where(wrong, other | (group == 0), y)
        return {"x": x, "y": y.to(DT)}, {"x": x, "y": f.to(DT)}

    (gold, pred), (_, unlabeled) = rows(200), rows(4000)
    est = EstimatingEquationPPI(score, gold, pred, unlabeled, lam=lam).fit(torch.zeros(5))
    kept = [
        {"x": b["x"][b["x"][:, 0] == 0, 1:], "y": b["y"][b["x"][:, 0] == 0]}
        for b in (gold, pred, unlabeled)
    ]
    common = EstimatingEquationPPI(score, *kept).fit(torch.zeros(4)).lam
    others = EstimatingEquationPPI(score, *kept, lam=lam).fit(torch.zeros(4))
    power = torch.as_tensor(est.lam).expand(5)
    assert power[0].item() == pytest.approx(common, rel=0.02) and common > 0.5
    torch.testing.assert_close(power[1:], torch.as_tensor(others.lam).expand(4), rtol=0.02, atol=0)
    torch.testing.assert_close(est.variance_ratio[1:], others.variance_ratio, rtol=0.05, atol=0.0)


@pytest.mark.parametrize("lam", ["auto", "auto_diag"])
def test_labels_that_separate_the_classes_still_use_the_predictions(lam):
    """They have no finite estimate of any coefficient: then all of them count."""
    g = torch.Generator().manual_seed(1)

    def rows(n):
        x = torch.stack([torch.ones(n, dtype=DT), torch.randn(n, generator=g, dtype=DT)], 1)
        rate = torch.sigmoid(8 * x[:, 1])
        y, other = (torch.rand(n, generator=g, dtype=DT) < rate for _ in range(2))
        f = torch.where(torch.rand(n, generator=g, dtype=DT) < 0.1, other, y)
        return {"x": x, "y": y.to(DT)}, {"x": x, "y": f.to(DT)}

    (gold, pred), (_, unlabeled) = rows(30), rows(3000)
    with pytest.raises(ValueError, match="do not identify"):
        EstimatingEquationPPI(logistic_score, gold, pred, unlabeled, lam=0.0).fit(torch.zeros(2))
    est = EstimatingEquationPPI(logistic_score, gold, pred, unlabeled, lam=lam).fit(torch.zeros(2))
    assert est.converged and bool((torch.as_tensor(est.lam) > 0.5).all())
    assert abs(est.theta[1].item() - 8) < 1 and est.se[1].item() < 1


@pytest.mark.parametrize("lam", [0.5, "auto", "auto_diag"])
def test_a_fit_that_holds_every_parameter_measures_the_score_there(lam):
    y, f, fu = _mean_data(d=2)
    ppi = EstimatingEquationPPI(mean_score, y, f, fu, lam=lam)
    est = ppi.fit(torch.zeros(2), fixed=[0, 1])
    assert est.theta.tolist() == [0.0, 0.0] and not bool(est.cov.any())
    statistic, *_ = ppi.test(torch.zeros(2), lam=est.lam, critical="chi2")
    assert est.statistic == pytest.approx(statistic) and est.statistic > 0


def test_equal_predictions_are_no_difference_between_the_samples():
    """Rounding errors of their sums are all that differs."""
    y, f, fu = _mean_data(d=2)
    f, fu = (torch.stack([p[:, 0], torch.full_like(p[:, 0], 0.1)], 1) for p in (f, fu))
    est = EstimatingEquationPPI(mean_score, y, f, fu, lam="auto_diag").fit(torch.zeros(2))
    one = EstimatingEquationPPI(mean_score, y[:, :1], f[:, :1], fu[:, :1]).fit(torch.zeros(1))
    assert est.balance[1].item() == 0.0 and est.lam[1].item() == 0.0
    torch.testing.assert_close(est.balance[:1], one.balance)
    assert est.balance_pvalue == pytest.approx(one.balance_pvalue)


def poisson_score(theta, batch):
    x, y = batch["x"], batch["y"]
    return x * (y - torch.exp(x @ theta)).unsqueeze(-1)


def _exact_category(rows, label):
    """An intercept, a covariate and a category with ``rows`` gold rows of one label, that its
    coefficient fits exactly."""
    g = torch.Generator().manual_seed(6)
    x, xu = (torch.randn(m, 3, generator=g, dtype=DT) for m in (40, 300))
    x[:, 0] = xu[:, 0] = 1.0
    x[:, 2], xu[:, 2] = 0.0, (xu[:, 2] > 1).to(DT)
    x[:rows, 1], x[:rows, 2] = 0.5, 1.0
    y, f = (torch.poisson(torch.exp(0.8 + 0.4 * x[:, 1]), generator=g) for _ in range(2))
    y[:rows] = label
    return {"x": x, "y": y}, {"x": x, "y": f}, {"x": xu, "y": torch.exp(0.8 + 0.4 * xu[:, 1])}


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("score, label", [(linear_score, 0.0), (poisson_score, 1.0)])
def test_a_category_that_fits_exactly_leaves_the_others_as_they_are(score, label, rows):
    """From a start where it already fits: its equation has no variance there, and none at the
    solution. A single row leaves its coefficient without a standard error."""
    gold, pred, unlabeled = _exact_category(rows, label)
    est = EstimatingEquationPPI(score, gold, pred, unlabeled, lam=0.0).fit(torch.zeros(3))
    others = [{"x": b["x"][rows:, :2], "y": b["y"][rows:]} for b in (gold, pred)]
    unlabeled = {"x": unlabeled["x"][:, :2], "y": unlabeled["y"]}
    want = EstimatingEquationPPI(score, *others, unlabeled, lam=0.0).fit(torch.zeros(2))
    assert est.converged and want.converged
    torch.testing.assert_close(est.theta[:2], want.theta)
    level = torch.tensor([1.0, 0.5], dtype=DT)
    fitted = label if score is linear_score else math.log(label)
    assert (est.theta @ torch.tensor([1.0, 0.5, 1.0], dtype=DT)).item() == pytest.approx(fitted)
    for cov in (est.cov, est.cov_gold):
        torch.testing.assert_close(cov[:2, :2], want.cov)
        variance = math.inf if rows == 1 else (level @ want.cov @ level).item()
        assert cov[2, 2].item() == pytest.approx(variance)


@pytest.mark.parametrize("lam", [0.0, "auto"])
def test_a_mixture_of_the_equations_changes_nothing(lam):
    """Also where one equation has no variance, in the sample or in a resample of its blocks."""
    rows = _exact_category(1, 0.0)
    mix = torch.tensor([[1.0, 0.5, -0.3], [0.2, 1.0, 0.4], [-0.6, 0.1, 1.0]], dtype=DT)
    results = []
    for matrix in (torch.eye(3, dtype=DT), mix):
        ppi = EstimatingEquationPPI(
            lambda theta, z, m=matrix: linear_score(theta, z) @ m.T, *rows, lam=lam
        )
        est = ppi.fit(torch.zeros(3))
        grid = 0.4 + torch.tensor([-0.5, 0.2, 0.6], dtype=DT)
        region = ppi.region(est, grid, interest=[1], n_boot=199)
        results.append((est.theta, est.cov[:2, :2], region.statistic, region.critical))
    for got, want in zip(*results, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)


def test_covariance_where_one_block_has_the_only_row_of_a_category():
    """The other coefficients change by leaving it out as in a refit that holds this one."""
    gold, pred, unlabeled = _exact_category(1, 2.0)
    block, block_u = torch.arange(40) % 8, torch.arange(300) % 8

    def fit(keep, keep_u, **kwargs):
        rows = [{k: v[keep] for k, v in b.items()} for b in (gold, pred)]
        return EstimatingEquationPPI(
            linear_score,
            *rows,
            {k: v[keep_u] for k, v in unlabeled.items()},
            labeled_blocks=block[keep],
            unlabeled_blocks=block_u[keep_u],
            lam=0.0,
        ).fit(torch.zeros(3), **kwargs)

    est = fit(block >= 0, block_u >= 0)
    changes = torch.stack(
        [
            fit(block != k, block_u != k, fixed=[2] if k == 0 else None).theta - est.theta
            for k in range(8)
        ]
    )[:, :2]
    torch.testing.assert_close(est.cov[:2, :2], changes.T @ changes)
    assert est.se.tolist()[2] == math.inf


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


def test_labels_from_another_population_need_weights_on_the_unlabeled_rows():
    """A regression holds in every population, so the unlabeled rows can be weighted to the gold
    ones.  Without weights the estimate is biased, and the balance says so."""
    g = torch.Generator().manual_seed(8)

    def rows(m, mean):
        x = torch.stack([torch.ones(m, dtype=DT), mean + torch.randn(m, generator=g, dtype=DT)], 1)
        y = x @ torch.tensor([0.5, 1.0], dtype=DT) + 0.5 * torch.randn(m, generator=g, dtype=DT)
        return {"x": x, "y": y}, {"x": x, "y": 0.6 * y + 0.2 * x[:, 1] ** 2}

    (gold, gold_pred), (_, rest) = rows(400, 0.0), rows(20_000, 1.0)
    ratio = torch.exp(0.5 - rest["x"][:, 1])  # p(x) of the gold rows over that of the others
    plain = EstimatingEquationPPI(linear_score, gold, gold_pred, rest, lam=1.0).fit(torch.zeros(2))
    weighted = EstimatingEquationPPI(
        linear_score, gold, gold_pred, rest, unlabeled_weights=ratio
    ).fit(torch.zeros(2))
    truth = torch.tensor([0.5, 1.0], dtype=DT)
    assert float(((plain.theta - truth) / plain.se).abs().max()) > 5
    assert plain.balance_pvalue < 1e-6 and float(plain.balance.abs().max()) > 5
    assert float(((weighted.theta - truth) / weighted.se).abs().max()) < 3
    assert weighted.balance_pvalue > 0.01
    assert plain.n_eff == pytest.approx((400, 20_000))
    share = float(ratio.sum() ** 2 / ratio.square().sum()) / 20_000
    assert weighted.n_eff == pytest.approx((400, 20_000 * share)) and 0.2 < share < 0.6


def test_balance_has_its_level_with_few_blocks():
    """Hotelling's test on 12 blocks with a shared effect: a p-value below 0.1 in 10 % of them."""
    low = 0
    for seed in range(200):
        y, f, fu, gb, ub = _clustered(seed, n_blocks=12, per_gold=8, per_unl=40)
        ppi = EstimatingEquationPPI(mean_score, y, f, fu, labeled_blocks=gb, unlabeled_blocks=ub)
        low += ppi._block_totals(torch.zeros(2)).balance()[1] < 0.1
    assert 0.05 < low / 200 < 0.16  # binomial sd 0.02


@pytest.mark.parametrize("unit", [1.0, 1e-7, 1e7])
def test_an_external_measurement_joins_with_its_inverse_variance(unit):
    """A mean from rows and a Gaussian measurement of it, in any units of the score."""
    y, f, fu = _mean_data()
    rows = EstimatingEquationPPI(mean_score, y, f, fu, lam=0.8)
    alone = rows.fit([0.0])
    totals = rows._block_totals(alone.theta, jacobian=True)
    plain = totals.covariance(0.8).item()  # what the fit weights with
    value, var = 1.2, 0.003
    ppi = EstimatingEquationPPI(
        lambda theta, z: unit * mean_score(theta, z),
        y,
        f,
        fu,
        lam=0.8,
        external=[(lambda theta: theta - value, torch.tensor([[var]], dtype=DT))],
    )
    est = ppi.fit([0.0])
    share = var / (plain + var)
    assert est.converged
    assert est.theta.item() == pytest.approx(share * alone.theta.item() + (1 - share) * value)
    both = share**2 * alone.cov.item() + (1 - share) ** 2 * var
    assert est.cov.item() == pytest.approx(both)
    # The misfit of the two is one degree of freedom, and the test of theta does not count it.
    misfit = (alone.theta.item() - value) ** 2 / (plain + var)
    assert est.statistic == pytest.approx(misfit)
    away = est.theta + 2 * math.sqrt(share * plain)
    stat, critical, _, _ = ppi.test(away, lam=0.8, critical="chi2")
    assert stat == pytest.approx(4.0) and critical == pytest.approx(3.841, abs=1e-3)


def test_a_measurement_without_error_is_a_constraint():
    """The sum of two coefficients to 1e-5 of its value, which is almost exact, and to 1e-12."""
    rows = _exact_category(1, 2.0)

    def fit(error):
        cov = torch.tensor([[error**2]], dtype=DT)
        total = (lambda theta: theta[:1] + theta[1:2] - 2.0, cov)
        ppi = EstimatingEquationPPI(linear_score, *rows, external=[total])
        est = ppi.fit(torch.zeros(3))
        region = ppi.region(est, est.theta[:1] + torch.tensor([0.0, 0.1]), interest=[0])
        return est, region

    (almost, region), (exact, exact_region) = fit(1e-5), fit(1e-12)
    assert exact.converged and exact.theta[:2].sum().item() == pytest.approx(2.0, abs=1e-12)
    torch.testing.assert_close(exact.theta, almost.theta, rtol=1e-6, atol=0)
    torch.testing.assert_close(exact.se, almost.se, rtol=1e-6, atol=0)
    assert exact.statistic == pytest.approx(almost.statistic, rel=1e-6)
    torch.testing.assert_close(exact_region.statistic, region.statistic, rtol=1e-6, atol=1e-6)
    assert region.pvalue[0].item() == exact_region.pvalue[0].item() == 1.0


def test_an_external_measurement_may_bring_a_parameter_of_its_own():
    """The rows give a mean, the measurement its product with a factor that the rows ignore."""
    y, f, fu = _mean_data()
    alone = EstimatingEquationPPI(mean_score, y, f, fu).fit([0.0])
    value, var = 3.0, 0.004
    product = (lambda theta: theta[:1] * theta[1:] - value, torch.tensor([[var]], dtype=DT))
    ppi = EstimatingEquationPPI(
        lambda theta, z: mean_score(theta[:1], z), y, f, fu, external=[product]
    )
    est = ppi.fit([0.5, 1.0])
    mean, factor = est.theta.tolist()
    assert est.lam == pytest.approx(alone.lam)
    assert mean == pytest.approx(alone.theta.item())
    assert est.se[0].item() == pytest.approx(alone.se.item())
    assert factor == pytest.approx(value / mean)
    propagated = var / mean**2 + (factor / mean * alone.se.item()) ** 2
    assert est.cov[1, 1].item() == pytest.approx(propagated)


def test_region_with_external_measurements_has_the_chi2_critical_value():
    """Two parameters from one mean and three measurements, with many blocks."""
    y, f, fu = _mean_data(n=600, big_n=6000, seed=2)
    design = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=DT)
    value = design @ torch.tensor([1.0, 2.0], dtype=DT) + torch.tensor([0.05, -0.05, 0.02])
    cov = 0.003 * (torch.eye(3, dtype=DT) + 0.3)
    ppi = EstimatingEquationPPI(
        lambda theta, z: mean_score(theta[:1], z),
        y,
        f,
        fu,
        labeled_blocks=torch.arange(600) % 300,
        unlabeled_blocks=torch.arange(6000) % 300,
        external=[(lambda theta: design @ theta - value, cov)],
    )
    est = ppi.fit([0.0, 0.0])
    grid = est.theta + torch.tensor([[0.0, 0.0], [0.04, 0.0], [0.0, 0.04]], dtype=DT)
    region = ppi.region(est, grid, interest=[0, 1], n_boot=4000)
    assert region.dof == 2
    wald = [((x - est.theta) @ torch.linalg.solve(est.cov, x - est.theta)).item() for x in grid]
    # The covariance of the jackknife is a little wider than that of the test.
    assert region.statistic.tolist() == pytest.approx(wald, abs=1e-6, rel=1e-2)
    assert region.critical.tolist() == pytest.approx([5.99] * 3, rel=0.08)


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
    one = torch.zeros(20, dtype=torch.long)
    with pytest.raises(ValueError, match="gold rows need a positive weight in at least 2 blocks"):
        EstimatingEquationPPI(
            mean_score, y, f, fu, labeled_blocks=one[:10], unlabeled_blocks=torch.arange(20)
        )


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


@pytest.mark.parametrize("outside", ["raises", "is NaN"])
def test_a_step_out_of_the_domain_of_the_score_is_shortened(outside):
    # The rate 1 of an exponential, from a start at 5: the first full step goes to -15.
    g = torch.Generator().manual_seed(6)
    y, yu = (-torch.log(torch.rand(m, 1, generator=g, dtype=DT)) for m in (400, 4000))

    def score(rate, z):
        if outside == "raises" and bool((rate <= 0).any()):
            raise ValueError("a rate is positive")
        return z - torch.exp(-torch.log(rate))

    est = EstimatingEquationPPI(score, y, 0.5 * y, 0.5 * yu, lam=1.0).fit([5.0])
    assert est.converged
    mean = float(0.5 * yu.mean() + 0.5 * y.mean())
    assert est.theta.item() == pytest.approx(1 / mean, rel=1e-9)


def test_an_equation_without_a_solution_in_the_domain_does_not_converge():
    y, f, fu = _mean_data()

    def score(theta, z):
        if bool((theta >= 0.5).any()):
            raise ValueError("outside")
        return z - theta  # solved by the mean, near 1

    est = EstimatingEquationPPI(score, y, f, fu).fit([0.0], tol=1e-6)
    assert not est.converged
    assert 0.4 < est.theta.item() < 0.5


def test_rounding_errors_do_not_stall_the_solver():
    # Two equations for one parameter: the objective is not zero at the solution, and the last
    # steps change it by less than its rounding errors.
    calls = []

    def score(theta, z):
        calls.append(theta)
        return z - torch.exp(theta)

    prior = (lambda theta: theta - 0.3, torch.tensor([[0.01**2]], dtype=DT))
    for seed in range(20):
        g = torch.Generator().manual_seed(seed)
        y, yu = (1 + torch.randn(m, 1, generator=g, dtype=DT) for m in (400, 4000))
        ppi = EstimatingEquationPPI(score, y, 0.5 * y, 0.5 * yu, external=[prior])
        assert ppi.fit([0.5]).converged
    assert len(calls) < 20 * 100


def decay_score(theta, batch):
    """Least squares for ``height * exp(-rate * x) + floor``."""
    height, rate, floor = theta
    fall = torch.exp(-rate * batch["x"])
    slopes = torch.stack([fall, -height * batch["x"] * fall, torch.ones_like(fall)], 1)
    return slopes * (batch["y"] - height * fall - floor).unsqueeze(-1)


def _decay(seed, far, predictions):
    """Rows of ``2 exp(-x / 2) + 1`` for ``x`` up to ``far``. Below a few times 2 the curve is
    almost a line, and height, rate and floor can hardly be told apart."""
    g = torch.Generator().manual_seed(seed)

    def rows(n):
        x = far * torch.rand(n, generator=g, dtype=DT)
        return x, 2 * torch.exp(-0.5 * x) + 1 + 0.1 * torch.randn(n, generator=g, dtype=DT)

    def predicted(y):
        at = y if predictions == "good" else torch.full_like(y, 2.0)
        spread = 0.05 if predictions == "good" else 0.1
        return at + spread * torch.randn(len(y), generator=g, dtype=DT)

    (x, y), (xu, yu) = rows(100), rows(2000)
    return {"x": x, "y": y}, {"x": x, "y": predicted(y)}, {"x": xu, "y": predicted(yu)}


@pytest.mark.parametrize("lam", [0.0, 1.0, "auto"])
def test_the_solver_goes_on_where_parameters_are_hardly_told_apart(lam):
    """The way to the solution is a narrow valley, whose floor falls by little per step."""
    truth = torch.tensor([2.0, 0.5, 1.0], dtype=DT)
    for seed in (2, 5, 7, 9, 10):
        gold, pred, unlabeled = _decay(seed, 2.0, "good")
        est = EstimatingEquationPPI(decay_score, gold, pred, unlabeled, lam=lam).fit(truth)
        assert est.converged and est.score_norm < 1e-10
        assert bool(((est.theta - truth).abs() < 3 * est.se).all())
        if lam == 0.0:

            def curve(x, height, rate, floor):
                return height * np.exp(-rate * x) + floor

            want, _ = curve_fit(curve, gold["x"].numpy(), gold["y"].numpy(), p0=truth.numpy())
            torch.testing.assert_close(est.theta, torch.as_tensor(want), rtol=1e-4, atol=0.0)


@pytest.mark.parametrize("lam", ["auto", "auto_diag"])
def test_predictions_that_say_nothing_do_not_lead_the_solver_astray(lam):
    """They put the solution at full power far off: the wrong place to compute the power, and to
    start the last search. The gold rows alone have a better one."""
    truth = torch.tensor([2.0, 0.5, 1.0], dtype=DT)
    for seed in range(10):
        rows = _decay(seed, 3.0, "constant")
        est = EstimatingEquationPPI(decay_score, *rows, lam=lam).fit(truth)
        assert est.converged and bool((torch.as_tensor(est.lam) < 0.2).all())
        assert bool(((est.theta - truth).abs() < 3 * est.se).all())


def _heavy(seed, columns=8):
    """Rows of a linear model, a few with large regressors, and predictions that say nothing."""
    g = torch.Generator().manual_seed(seed)

    def rows(n):
        size = torch.exp(0.8 * torch.randn(n, 1, generator=g, dtype=DT))
        x = size * torch.randn(n, columns - 1, generator=g, dtype=DT)
        x = torch.cat([torch.ones(n, 1, dtype=DT), x], 1)
        noise, other = torch.randn(2, n, generator=g, dtype=DT)
        return {"x": x, "y": x.sum(1) + noise}, {"x": x, "y": 1.5 * other}

    (gold, predicted), (_, unlabeled) = rows(100), rows(2000)
    return gold, predicted, unlabeled


@pytest.mark.parametrize("lam", ["auto", "auto_diag"])
def test_useless_predictions_do_not_spoil_the_estimate(lam):
    """At the solution of full power, far off, a third of it seems best: the squared error would
    be ten times that of the gold rows alone."""
    errors = torch.zeros(2, dtype=DT)
    for seed in range(12):
        rows = _heavy(seed)
        for i, power in enumerate((lam, 0.0)):
            est = EstimatingEquationPPI(linear_score, *rows, lam=power).fit(torch.zeros(8))
            errors[i] += (est.theta - 1).square().sum()
    assert float(errors[0] / errors[1]) < 1.1


def saturation_score(theta, batch):
    """Least squares for ``top * x / (half + x)``."""
    top, half = theta
    part = batch["x"] / (half + batch["x"])
    slopes = torch.stack([part, -top * part / (half + batch["x"])], 1)
    return slopes * (batch["y"] - top * part).unsqueeze(-1)


def test_small_standard_errors_do_not_draw_the_power():
    """Where a curve saturates early its parameters have small standard errors, with predictions
    or without: no reason to give weight to predictions that say nothing."""
    powers = []
    for seed in range(12):
        g = torch.Generator().manual_seed(seed)
        x, xu = (4 * torch.rand(n, generator=g, dtype=DT) for n in (60, 2000))
        y = 2 * x / (3 + x) + 0.2 * torch.randn(60, generator=g, dtype=DT)
        f, fu = (0.7 + 0.3 * torch.randn(n, generator=g, dtype=DT) for n in (60, 2000))
        rows = {"x": x, "y": y}, {"x": x, "y": f}, {"x": xu, "y": fu}
        est = EstimatingEquationPPI(saturation_score, *rows).fit([2.0, 3.0])
        assert est.converged
        powers.append(est.lam)
    assert sum(powers) / len(powers) < 0.05


@pytest.mark.parametrize("lam, columns", [("auto", 1), ("auto_diag", 2)])
def test_the_jackknife_chooses_the_power_again_without_each_block(lam, columns):
    """A power that makes a variance small has seen its rows: refits without each of them move
    more than with the power held fixed."""
    g = torch.Generator().manual_seed(0)
    y, yu = (torch.randn(n, columns, generator=g, dtype=DT) for n in (25, 20_000))
    f, fu = (v + torch.randn(v.shape, generator=g, dtype=DT) for v in (y, yu))

    def fit(kept, power=lam):
        ppi = EstimatingEquationPPI(mean_score, y[kept], f[kept], fu, lam=power)
        return ppi.fit(torch.zeros(columns))

    rows = torch.arange(25)
    est = fit(rows)
    refits = torch.stack([fit(rows != i).theta for i in rows])
    want = (refits - est.theta).square().sum(0).sqrt()
    torch.testing.assert_close(est.se, want, rtol=0.025, atol=0.0)
    assert bool((fit(rows, est.lam).se < 0.97 * want).all())


@pytest.mark.parametrize("lam", ["auto", "auto_diag"])
def test_labels_that_are_all_equal_leave_the_predictions_their_weight(lam):
    """Without an event in 60 rows, they alone give a rate of 0 with an error of 0."""
    g = torch.Generator().manual_seed(1)
    f, fu = (0.05 * torch.rand(n, 1, generator=g, dtype=DT) for n in (60, 5000))
    est = EstimatingEquationPPI(mean_score, torch.zeros(60, 1), f, fu, lam=lam).fit([0.0])
    assert bool((torch.as_tensor(est.lam) == 1).all())
    want = f.std() / math.sqrt(60)
    assert est.se.item() == pytest.approx(float(want), rel=0.03)


def test_the_power_with_a_score_that_is_not_defined_everywhere():
    """At the solution of these gold rows alone, the curve ends before the last unlabeled rows."""

    def root_score(theta, batch):
        curve = torch.sqrt(1 + theta * batch["x"])
        return (batch["x"] / curve * (batch["y"] - curve)).unsqueeze(-1)

    outside = 0
    for seed in range(8):
        g = torch.Generator().manual_seed(seed)

        def rows(n, far, g=g):
            x = far * torch.rand(n, generator=g, dtype=DT)
            y = torch.sqrt(1 - 0.2 * x) + 0.1 * torch.randn(n, generator=g, dtype=DT)
            return {"x": x, "y": y}, {"x": x, "y": y + 0.03 * torch.randn(n, generator=g)}

        (gold, predicted), (_, unlabeled) = rows(30, 1.0), rows(3000, 4.0)
        alone = EstimatingEquationPPI(root_score, gold, gold, gold).fit([0.0])
        outside += float(alone.theta) < -0.25
        est = EstimatingEquationPPI(root_score, gold, predicted, unlabeled).fit([0.0])
        assert est.converged and est.lam > 0.8
        assert abs(float(est.theta) + 0.2) < 3 * est.se.item()
    assert outside > 0


def test_a_tuned_fit_calls_the_score_a_few_times():
    """A linear equation is solved by one step per power, each from the solution before."""
    calls = []

    def counted(theta, batch):
        calls.append(1)
        return linear_score(theta, batch)

    rows = _heavy(0)
    for lam, most in ((1.0, 10), ("auto", 30), ("auto_diag", 36)):
        calls.clear()
        assert EstimatingEquationPPI(counted, *rows, lam=lam).fit(torch.zeros(8)).converged
        assert len(calls) <= most


def normal_score(theta, y):
    """Likelihood of a normal law with unknown mean and log width."""
    mean, log_width = theta
    z = (y[:, 0] - mean) * torch.exp(-log_width)
    return torch.stack([z * torch.exp(-log_width), z.square() - 1], 1)


def rate_score(theta, batch):
    """Least squares for ``exp(-rate * x)``."""
    fall = torch.exp(-theta * batch["x"])
    return (-batch["x"] * fall * (batch["y"] - fall)).unsqueeze(-1)


def square_score(theta, y):
    """Least squares for ``theta**2``, whose loss has a top at 0 between its two solutions."""
    return 2 * theta * (y - theta.square())


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("lam", [1.0, "auto"])
@pytest.mark.parametrize(
    "score, truth, starts",
    [
        (normal_score, [1.0, math.log(0.3)], [[0.0, 0.0], [10.0, 1.0], [2.0, -4.0], [-3.0, 3.0]]),
        (rate_score, [0.5], [[0.0], [2.0], [5.0], [10.0]]),
        (square_score, [2.0], [[0.1], [0.5], [10.0]]),
    ],
)
def test_rough_starts_lead_to_the_best_fit(score, truth, starts, lam, sign):
    """Where a likelihood curves the wrong way, plain Newton steps lead to a saddle, to the worst
    fit or to infinity. A score may be the slope of a likelihood or of a loss."""
    g = torch.Generator().manual_seed(0)

    def rows(n):
        x, noise = 3 * torch.rand(n, generator=g, dtype=DT), torch.randn(n, generator=g, dtype=DT)
        if score is rate_score:
            return {"x": x, "y": torch.exp(-0.5 * x) + 0.2 * noise}
        return ((1 if score is normal_score else 4) + 0.3 * noise)[:, None]

    gold, unlabeled = rows(80), rows(1000)
    ppi = EstimatingEquationPPI(
        lambda theta, batch: sign * score(theta, batch), gold, gold, unlabeled, lam=lam
    )
    fits = [ppi.fit(start) for start in starts]
    assert all(est.converged for est in fits)
    assert bool(((fits[0].theta - torch.tensor(truth)).abs() < 4 * fits[0].se).all())
    for est in fits[1:]:
        torch.testing.assert_close(est.theta, fits[0].theta, rtol=1e-6, atol=1e-6)


def test_a_lagrange_multiplier_is_solved_for_like_a_parameter():
    """Two means that add up to 1: the solution is a saddle, which no search for the top or the
    bottom of something would find."""
    y, f, fu = _mean_data(d=2)
    calls = []

    def score(theta, y):
        calls.append(1)
        total = (theta[0] + theta[1] - 1).expand(len(y), 1)
        return torch.cat([y - theta[:2] + theta[2], total], 1)

    est = EstimatingEquationPPI(score, y, f, fu).fit([0.0, 0.0, 0.0])
    assert est.converged and len(calls) <= 40
    first, second = (ppi_mean(y[:, i], f[:, i], fu[:, i], power=est.lam).loc for i in (0, 1))
    assert float(est.theta[0]) == pytest.approx(float(first - second + 1) / 2, abs=1e-9)
    assert float(est.theta[1]) == pytest.approx(float(second - first + 1) / 2, abs=1e-9)


def test_a_search_that_runs_to_infinity_finds_nothing():
    """The more the rate grows the smaller this score, but it is nowhere zero."""

    def score(rate, y):
        if bool(rate <= 0):
            raise ValueError("a rate is positive")
        return y / rate - 1

    g = torch.Generator().manual_seed(0)
    f, fu = (torch.rand(n, 1, generator=g, dtype=DT) for n in (20, 200))
    with pytest.raises(ValueError, match="do not identify"):
        EstimatingEquationPPI(score, torch.zeros(20, 1), f, fu).fit([1.0])


def _regression(columns, seed=5, n=400, big_n=4000):
    """Rows of a linear model whose design is ``columns(u)`` for two standard normals ``u``."""
    g = torch.Generator().manual_seed(seed)

    def rows(m):
        x = columns(torch.randn(m, 2, generator=g, dtype=DT))
        y = x.sum(1) + torch.randn(m, generator=g, dtype=DT)
        return {"x": x, "y": y}

    gold, rest = rows(n), rows(big_n)
    return gold, {"x": gold["x"], "y": 0.8 * gold["y"]}, {"x": rest["x"], "y": 0.8 * rest["y"]}


@pytest.mark.parametrize("method", ["solve", "one_step"])
@pytest.mark.parametrize("lam", ["auto", 0.0])
def test_fit_refuses_parameters_that_the_rows_do_not_identify(method, lam):
    # Columns 0 and 2 are the same up to their units: only one combination of the two slopes is
    # identified, and the solution would depend on the start.
    data = _regression(lambda u: torch.stack([u[:, 0], u[:, 1], 1e6 * u[:, 0]], 1))
    ppi = EstimatingEquationPPI(linear_score, *data, lam=lam)
    with pytest.raises(ValueError, match=r"\[0, 2\].*rank 2 of 3"):
        ppi.fit(torch.zeros(3), method=method)
    held = ppi.fit(torch.zeros(3), method=method, fixed=[2])
    assert held.converged or method == "one_step"
    assert bool((held.se[:2] > 0).all()) and float(held.se[2]) == 0.0


def test_region_refuses_nuisances_that_the_rows_do_not_identify():
    data = _regression(lambda u: torch.stack([u[:, 1], u[:, 0], -u[:, 0]], 1))
    ppi = EstimatingEquationPPI(linear_score, *data, lam=0.5)
    with pytest.raises(ValueError, match=r"\[1, 2\].*rank 1 of 2"):
        ppi.test(torch.zeros(3), lam=0.5, nuisance=[1, 2], critical="chi2")
    _, _, pvalue, _ = ppi.test(torch.zeros(3), lam=0.5, nuisance=[1], critical="chi2")
    assert 0.0 <= pvalue <= 1.0


def test_gold_rows_that_do_not_identify_a_parameter_leave_it_an_infinite_variance():
    gold, gold_pred, rest = _regression(lambda u: u)
    for rows in (gold, gold_pred):
        rows["x"] = rows["x"] * torch.tensor([1.0, 0.0], dtype=DT)
    est = EstimatingEquationPPI(linear_score, gold, gold_pred, rest, lam=1.0).fit(torch.zeros(2))
    assert math.isfinite(float(est.cov_gold[0, 0])) and math.isinf(float(est.cov_gold[1, 1]))
    assert float(est.variance_ratio[1]) == 0.0 < float(est.variance_ratio[0])
    assert bool(torch.isfinite(est.cov).all())
