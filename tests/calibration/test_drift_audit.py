"""Choosing and checking drift budgets (``torchregress.calibration.drift_audit``)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from torchregress.calibration import (
    BudgetCheck,
    BudgetMonitor,
    DriftBudget,
    DriftRobustConformal,
    SubgroupBudget,
    check_budget,
    labels_needed,
    worst_subgroup_budget,
)
from torchregress.losses.conformal import finite_sample_quantile

ALPHA = 0.1


def _binom_sf_ge(k: int, m: int, p: float) -> float:
    """P(Binom(m, p) >= k) by direct summation."""
    return sum(math.comb(m, j) * p**j * (1 - p) ** (m - j) for j in range(max(k, 0), m + 1))


# ---------------------------------------------------------------------------
# Worst subgroup
# ---------------------------------------------------------------------------


def _grouped_scores(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    sizes = {"a": 600, "b": 300, "c": 100, "tiny": 5}
    shifts = {"a": 0.0, "b": 0.4, "c": 0.9, "tiny": 3.0}
    scores, labels = [], []
    for name, size in sizes.items():
        z = torch.randn(size, generator=g, dtype=torch.float64) + shifts[name]
        scores.append(z.abs())
        labels += [name] * size
    return torch.cat(scores), labels


@pytest.mark.parametrize("family", ["kl", "chi2", "tv", "odds_tilt", "levy_prokhorov"])
def test_worst_subgroup_budget_reaches_every_group(family: str) -> None:
    scores, labels = _grouped_scores()
    local = 0.05 if family == "levy_prokhorov" else 0.0
    res = worst_subgroup_budget(scores, labels, family, ALPHA, local=local)  # type: ignore[arg-type]
    assert isinstance(res, SubgroupBudget)
    assert math.isnan(res.per_group["tiny"])
    assert res.worst_group == "c"
    assert res.group_sizes == {"a": 600, "b": 300, "c": 100, "tiny": 5}
    assert res.coverage_at_zero["c"] < 0.9 < res.coverage_at_zero["a"]
    assert "backtested" in str(res).lower()
    cp = DriftRobustConformal(ALPHA, res.budget).calibrate(scores)
    thr = float(cp.threshold_)
    arr = np.asarray(labels)
    for name in ("a", "b", "c"):
        q_g = float(finite_sample_quantile(scores[torch.from_numpy(arr == name)], ALPHA))
        assert thr >= q_g - 1e-12, (family, name)
    # One pooled order statistic less would miss the worst group.
    n = scores.numel()
    k = int(round((1 - res.budget.effective_alpha(ALPHA)) * (n + 1)))
    smaller = DriftBudget(res.budget.family, res.budget.value, res.budget.local)
    beta_prev = (k - 1) / (n + 1)
    if beta_prev > 1 - ALPHA:
        prev = smaller.budget_for_level(beta_prev, 1 - ALPHA)
        below = DriftRobustConformal(ALPHA, smaller.with_value(prev)).calibrate(scores)
        q_c = float(finite_sample_quantile(scores[torch.from_numpy(arr == "c")], ALPHA))
        assert float(below.threshold_) < q_c


def test_worst_subgroup_budget_null_when_groups_agree() -> None:
    g = torch.Generator().manual_seed(1)
    scores = torch.randn(2000, generator=g, dtype=torch.float64).abs()
    labels = torch.arange(2000) % 2
    res = worst_subgroup_budget(scores, labels, "odds_tilt", ALPHA)
    assert set(res.per_group) == {0, 1}
    assert res.worst >= 1.0 and res.worst < 1.5
    with pytest.raises(ValueError):
        worst_subgroup_budget(scores, labels, "none", ALPHA)
    with pytest.raises(ValueError):
        worst_subgroup_budget(scores, labels[:10], "kl", ALPHA)
    with pytest.raises(ValueError):
        worst_subgroup_budget(scores[:10], labels[:10], "kl", ALPHA)


# ---------------------------------------------------------------------------
# Binomial check and label budget
# ---------------------------------------------------------------------------


def test_check_budget_is_the_exact_binomial_test() -> None:
    covered = torch.ones(60, dtype=torch.bool)
    covered[:12] = False
    res = check_budget(covered, ALPHA)
    assert isinstance(res, BudgetCheck)
    assert res.misses == 12 and res.n_labels == 60
    assert res.p_value == pytest.approx(_binom_sf_ge(12, 60, ALPHA), rel=1e-10)
    assert res.rejected == (res.p_value <= 0.05)
    # Clopper-Pearson upper bound: P(Binom(60, u) <= 12) = level.
    u = res.miss_rate_upper
    assert 1 - _binom_sf_ge(13, 60, u) == pytest.approx(0.05, rel=1e-8)
    assert "certifies nothing" in str(check_budget([True] * 50, ALPHA))
    assert check_budget([False] * 3, ALPHA).miss_rate_upper == 1.0
    with pytest.raises(ValueError):
        check_budget([], ALPHA)


def test_check_budget_type_one_error_and_power() -> None:
    rng = np.random.default_rng(0)
    reps, m = 3000, 150
    null_rej = np.mean([check_budget(rng.random(m) >= ALPHA, ALPHA).rejected for _ in range(reps)])
    assert null_rej <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / reps)
    alt_rej = np.mean([check_budget(rng.random(m) >= 0.2, ALPHA).rejected for _ in range(500)])
    assert alt_rej > 0.8


def test_labels_needed_matches_exact_power() -> None:
    for alpha, miss, power in [(0.1, 0.2, 0.8), (0.1, 0.3, 0.9), (0.05, 0.15, 0.8)]:
        m = labels_needed(alpha, miss, power=power)
        k = next(k for k in range(m + 2) if _binom_sf_ge(k, m, alpha) <= 0.05)
        assert _binom_sf_ge(k, m, miss) >= power
        # No smaller count reaches the power.
        for m2 in range(1, m):
            k2 = next(k for k in range(m2 + 2) if _binom_sf_ge(k, m2, alpha) <= 0.05)
            assert _binom_sf_ge(k2, m2, miss) < power
    assert labels_needed(0.1, 0.4) < labels_needed(0.1, 0.2)
    with pytest.raises(ValueError):
        labels_needed(0.1, 0.05)
    with pytest.raises(ValueError):
        labels_needed(0.1, 0.101, max_labels=50)


# ---------------------------------------------------------------------------
# Anytime-valid monitor
# ---------------------------------------------------------------------------


def test_monitor_controls_false_alarms_at_every_time() -> None:
    rng = np.random.default_rng(1)
    streams, length = 400, 1500
    alarms = 0
    for _ in range(streams):
        mon = BudgetMonitor(ALPHA).update(rng.random(length) >= ALPHA)
        alarms += int(mon.rejected)
    assert alarms / streams <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / streams)


def test_monitor_detects_a_doubled_miss_rate() -> None:
    rng = np.random.default_rng(2)
    detected, times = 0, []
    for _ in range(100):
        mon = BudgetMonitor(ALPHA).update(rng.random(1500) >= 2 * ALPHA)
        detected += int(mon.rejected)
        if mon.rejected_at is not None:
            times.append(mon.rejected_at)
    assert detected >= 95
    assert np.median(times) < 600


def test_monitor_bookkeeping() -> None:
    mon = BudgetMonitor(0.2)
    assert mon.e_value == 1.0 and not mon.rejected
    mon.update(True).update([True, False]).update(torch.tensor([False, False]))
    assert mon.n_seen == 5 and mon.misses == 3
    # Recompute the wealth by hand.
    wealth, misses = 1.0, 0
    for i, x in enumerate([0, 0, 1, 1, 1]):
        mu = (0.2 + misses) / (1 + i)
        gap = mu - 0.2
        lam = 0.0 if gap <= 0 else min(gap / (mu * (1 - mu) + gap * gap), 0.5 / 0.2)
        wealth *= 1 + lam * (x - 0.2)
        misses += x
    assert mon.e_value == pytest.approx(wealth, rel=1e-12)
    assert "BudgetMonitor" in repr(mon)
    with pytest.raises(ValueError):
        BudgetMonitor(0.1, max_bet=1.0)
