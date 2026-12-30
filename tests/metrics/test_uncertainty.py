"""Variance decomposition, selective prediction and the report."""

import math

import numpy as np
import pytest
import sklearn.metrics as skm
import torch
from torch.distributions import (
    Exponential,
    Gumbel,
    Independent,
    MultivariateNormal,
    Normal,
    StudentT,
)

import torchregress.metrics as M
from torchregress.conformal import SplitConformal
from torchregress.distributions import Empirical, interval, mixture, tree_map

from ._reference import normal, t


@pytest.mark.parametrize("weights", [None, "shared", "per_row"])
@pytest.mark.parametrize("event", [False, True])
def test_uncertainty_decomposition_adds_up_to_the_mixture_variance(weights, event):
    g = torch.Generator().manual_seed(0)
    mean = torch.randn(5, 20, 3, generator=g, dtype=torch.float64)
    sd = torch.rand(5, 20, 3, generator=g, dtype=torch.float64) + 0.1
    members = Independent(Normal(mean, sd), 1) if event else Normal(mean[..., 0], sd[..., 0])
    logits = {None: None, "shared": torch.randn(5), "per_row": torch.randn(20, 5)}[weights]
    parts = M.uncertainty_decomposition(members, logits, dim=0)
    pooled = mixture(members, logits, dim=0)
    torch.testing.assert_close(parts["total"], pooled.variance)
    torch.testing.assert_close(parts["mean"], pooled.mean)
    torch.testing.assert_close(parts["aleatoric"] + parts["epistemic"], parts["total"])
    if weights is None:
        torch.testing.assert_close(parts["epistemic"], members.mean.var(0, correction=0))
        torch.testing.assert_close(parts["aleatoric"], members.variance.mean(0))


def test_uncertainty_decomposition_of_a_list_and_other_axes():
    mean, sd = torch.randn(20, 5), torch.rand(20, 5) + 0.1
    by_axis = M.uncertainty_decomposition(Normal(mean, sd), dim=-1)
    by_list = M.uncertainty_decomposition([Normal(mean[:, k], sd[:, k]) for k in range(5)])
    for name, value in by_axis.items():
        torch.testing.assert_close(value, by_list[name])
    with pytest.raises(ValueError, match="dim="):
        M.uncertainty_decomposition(Normal(mean, sd))


@pytest.mark.parametrize("measure", ["variance", "entropy"])
def test_members_with_one_target_in_any_layout(measure):
    loc, logits = torch.linspace(-1.0, 1.0, 20), torch.randn(20, 2)
    first, second = Normal(loc, 1.0), Normal(loc + 1.0, 2.0)
    column = Normal(second.loc.unsqueeze(1), 2.0)

    def split(members, weights):
        torch.manual_seed(0)
        return M.uncertainty_decomposition(members, weights, measure=measure, n_samples=64)

    expected = split([first, second], logits)
    for other in (column, Independent(column, 1)):
        for weights in (logits, logits.unsqueeze(1)):
            for name, value in split([first, other], weights).items():
                torch.testing.assert_close(value.reshape(-1), expected[name])


@pytest.mark.parametrize("weights", [None, [0.2, 0.8]])
def test_entropy_decomposition_in_its_limits(weights):
    """Members that agree have no epistemic part; members far apart have the entropy of the
    weights; the aleatoric part is the mean entropy of the members."""
    torch.manual_seed(0)
    logits = None if weights is None else torch.tensor(weights).log()
    w = torch.tensor(weights or [0.5, 0.5])
    scale = torch.tensor([[0.5, 2.0], [0.5, 3.0]])  # [2 members, 2 rows]
    entropy = (w[:, None] * Normal(0.0, scale).entropy()).sum(0)
    apart = Normal(torch.tensor([[0.0, 0.0], [100.0, 100.0]]), scale)
    out = M.uncertainty_decomposition(apart, logits, dim=0, measure="entropy", n_samples=20_000)
    torch.testing.assert_close(out["aleatoric"], entropy, atol=0.02, rtol=0)
    torch.testing.assert_close(out["epistemic"], -(w * w.log()).sum().expand(2), atol=1e-3, rtol=0)
    torch.testing.assert_close(out["total"], out["aleatoric"] + out["epistemic"])
    same = [Normal(torch.zeros(2), scale[0])] * 2
    out = M.uncertainty_decomposition(same, logits, measure="entropy")
    torch.testing.assert_close(out["epistemic"], torch.zeros(2), atol=1e-5, rtol=0)


def test_entropy_decomposition_of_joint_members():
    """The epistemic part is a mutual information: check it by quadrature for one target, and
    see that it adds up over two independent targets when only one of them has disagreement."""
    torch.manual_seed(1)
    loc = torch.tensor([[-1.0], [1.0]])
    members = Normal(loc, 1.0)
    y = torch.linspace(-9, 9, 4001)
    pool = mixture(members, dim=0)
    density = pool.log_prob(y[:, None])[:, 0]
    total = -torch.trapezoid(density.exp() * density, y)
    out = M.uncertainty_decomposition(members, dim=0, measure="entropy", n_samples=40_000)
    assert float(out["total"]) == pytest.approx(float(total), abs=0.02)
    joint = Independent(Normal(torch.cat([loc, loc * 0], 1).unsqueeze(1), 1.0), 1)
    both = M.uncertainty_decomposition(joint, dim=0, measure="entropy", n_samples=40_000)
    assert float(both["epistemic"]) == pytest.approx(float(out["epistemic"]), abs=0.02)
    with pytest.raises(ValueError, match="measure"):
        M.uncertainty_decomposition(members, dim=0, measure="std")


def test_risk_coverage_curve_is_the_running_mean_of_sorted_risks():
    rng = np.random.default_rng(0)
    risk, score = rng.random(80), rng.random(80)
    curve = M.risk_coverage_curve(risk, score, n_points=80)
    kept = np.arange(1, 81)
    np.testing.assert_allclose(curve["coverage"], kept / 80)
    np.testing.assert_allclose(curve["risk"], np.cumsum(risk[np.argsort(score)]) / kept)
    assert float(curve["aurc"]) == pytest.approx(np.trapezoid(curve["risk"], curve["coverage"]))
    best = M.risk_coverage_curve(risk, risk)
    assert best["aurc"] < curve["aurc"] < M.risk_coverage_curve(risk, -risk)["aurc"]
    with pytest.raises(ValueError, match="one value per row"):
        M.risk_coverage_curve(rng.random((80, 2)), score)


def test_rows_with_the_same_uncertainty_count_with_their_mean_risk():
    risk, score = torch.tensor([4.0, 1.0, 3.0, 2.0, 6.0]), torch.tensor([2.0, 1.0, 2.0, 2.0, 5.0])
    curve = M.risk_coverage_curve(risk, score, n_points=5)
    torch.testing.assert_close(curve["risk"], torch.tensor([1.0, 2.0, 7 / 3, 2.5, 3.2]))
    orders = torch.stack([torch.randperm(5) for _ in range(20)])
    for order in orders:  # whatever the order of the rows
        again = M.risk_coverage_curve(risk[order], score[order], n_points=5)
        torch.testing.assert_close(again["risk"], curve["risk"])
    flat = M.risk_coverage_curve(risk, torch.ones(5))
    torch.testing.assert_close(flat["risk"], risk.mean().expand(100))


# ── report ────────────────────────────────────────────────────────────────────

POINT = {"rmse", "mae", "r2", "bias", "nmad"}
INTERVAL = {"alpha", "coverage", "interval_width", "interval_score"}


def test_report_of_each_kind_of_prediction():
    rng = np.random.default_rng(14)
    mu, sd = rng.normal(size=200), rng.uniform(0.5, 2, 200)
    y = t(mu + sd * rng.normal(size=200))
    pred = normal(mu, sd)
    assert set(M.report(pred.mean, y)) == POINT
    assert set(M.report(interval(pred, alpha=0.1), y)) == INTERVAL
    full = M.report(pred, y, alpha=0.2)
    assert set(full) == POINT | INTERVAL | {"nll", "crps", "calibration_error", "pit_ks"}
    assert full["rmse"] == pytest.approx(skm.root_mean_squared_error(y, mu))
    for name in ("nll", "crps", "calibration_error"):
        assert full[name] == float(getattr(M, name)(pred, y))
    for name in ("coverage", "interval_score"):
        assert full[name] == float(getattr(M, name)(pred, y, alpha=0.2))
    assert full["alpha"] == 0.2 and M.report(pred, y)["alpha"] == 0.1
    assert full["pit_ks"] == float(M.pit_ks(M.pit(pred, y)))
    w = torch.rand(200)
    assert M.report(pred, y, weights=w)["crps"] == float(M.crps(pred, y, weights=w))


def test_report_scores_vectors_jointly_and_skips_what_does_not_apply():
    y = torch.randn(50, 2)
    mean, sd = torch.randn(50, 2), torch.tensor([1.0, 2.0])
    joint = MultivariateNormal(mean, sd.square().diag())
    one_target = POINT | INTERVAL | {"nll", "crps", "calibration_error"}
    out = M.report(joint, y, n_samples=64)
    assert set(out) == one_target | {"energy_score", "hpd_ks"}
    apart = [M.report(Normal(mean[:, j], sd[j]), y[:, j]) for j in range(2)]
    for name in ("crps", "coverage", "interval_width", "interval_score"):  # means over targets
        assert out[name] == pytest.approx(sum(a[name] for a in apart) / 2, rel=1e-5)
    draws = Empirical(torch.randn(64, 50, 2), event_dims=1)
    assert set(M.report(draws, y)) == one_target - {"nll"} | {"energy_score"}  # no density
    y = torch.randn(50)
    assert "nll" not in M.report(Empirical(torch.randn(64, 50)), y)
    assert "crps" in M.report(Gumbel(torch.zeros(50), 1.0), y)
    heavy = M.report(StudentT(1.0, torch.zeros(50), 1.0), y)  # no mean, but a median
    assert "rmse" not in heavy and heavy["mae"] == pytest.approx(float(y.abs().mean()))


def test_report_scores_the_median_and_the_calibrated_level():
    y = torch.rand(400).log().neg()
    skewed = Exponential(torch.ones(400))
    out = M.report(skewed, y)
    assert out["rmse"] == pytest.approx(float((y - 1.0).square().mean().sqrt()))
    assert out["mae"] == pytest.approx(float((y - math.log(2.0)).abs().mean()))
    cp = SplitConformal(alpha=0.3).fit(tree_map(lambda v: v[:200], skewed), y[:200])
    out = M.report(cp(tree_map(lambda v: v[200:], skewed)), y[200:])
    assert out["alpha"] == 0.3 and abs(out["coverage"] - 0.7) < 0.12
    with pytest.raises(ValueError, match="NaN"):  # points are not left out
        M.report(torch.full((400,), torch.nan), y)


def test_report_scores_the_observed_targets_only():
    rng = np.random.default_rng(3)
    mu, sd = t(rng.normal(size=(60, 1))), t(rng.uniform(0.5, 2, (60, 1)))
    y, seen = mu + sd * torch.randn(60, 1), torch.arange(60)[:, None] % 5 > 0
    rows = seen[:, 0]
    holes = torch.where(seen, y, torch.nan)
    for mask in (seen, rows):
        assert M.report(Normal(mu, sd), holes, mask=mask) == pytest.approx(
            M.report(Normal(mu[rows], sd[rows]), y[rows])
        )
    y = torch.randn(60, 2)
    pair, seen = MultivariateNormal(torch.zeros(60, 2), torch.eye(2)), torch.rand(60, 2) > 0.2
    out = M.report(pair, torch.where(seen, y, torch.nan), mask=seen)
    rows = seen.all(-1)
    complete = M.report(MultivariateNormal(torch.zeros(int(rows.sum()), 2), torch.eye(2)), y[rows])
    assert out["hpd_ks"] == pytest.approx(complete["hpd_ks"])
    assert out["mae"] == pytest.approx(float(y[seen].abs().mean()))


def test_report_does_not_hide_real_errors():
    with pytest.raises(ValueError, match="shape"):
        M.report(torch.zeros(3), torch.zeros(4))
