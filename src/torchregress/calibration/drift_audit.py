"""Choosing and checking a drift budget from data.

:class:`~torchregress.calibration.DriftRobustConformal` needs a declared
budget.  The routines here help choose one and check it, and each says what it
proves:

- :func:`worst_subgroup_budget` (backtested): the smallest budget at which the
  pooled threshold reaches every labelled subgroup's own threshold
  (Cauchois et al. 2024, §3, with user groups).  It describes drift seen
  between source subgroups; it covers a target only if the target drifts no
  more than they differ.
- :func:`check_budget` (falsification): an exact one-sided binomial test of
  whether the miss rate on a few labelled target rows exceeds ``alpha``.
  A rejection falsifies the budget; a non-rejection certifies nothing.
- :func:`labels_needed`: how many target labels that test needs to detect a
  given miss rate with a given power (exact binomial power).
- :class:`BudgetMonitor`: the same test when labels arrive one at a time,
  anytime-valid (a betting e-process; Waudby-Smith and Ramdas 2024), so it can
  be checked after every label without inflating the false-alarm rate.

The tests are exact for the miss rate given the calibration set.  With a
marginal guarantee that rate fluctuates around ``alpha`` by about
``sqrt(alpha (1 - alpha) / n)``, so a test run against a marginal
:class:`~torchregress.calibration.DriftRobustConformal` can reject at a small
rate even when the budget holds; ``calibration_conditional=delta`` removes
this.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from scipy.special import betaincinv
from scipy.stats import binom
from torch import Tensor

from torchregress.losses.conformal import finite_sample_quantile

from .drift import BudgetFamily, DriftBudget

__all__ = [
    "BudgetCheck",
    "BudgetMonitor",
    "SubgroupBudget",
    "check_budget",
    "labels_needed",
    "worst_subgroup_budget",
]


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return alpha


def _check_level(level: float) -> float:
    level = float(level)
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    return level


# ---------------------------------------------------------------------------
# Worst subgroup
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubgroupBudget:
    """Per-group budgets backtested on labelled source subgroups.

    Attributes:
        family: Budget family.
        alpha: Requested miscoverage.
        local: Lévy–Prokhorov local radius used (0 otherwise).
        per_group: Budget per group label; ``NaN`` for groups below
            ``min_group_size``; the family's null value (0, or 1 for the odds
            tilt) when the pooled zero-budget threshold already reaches it.
        coverage_at_zero: Empirical coverage of each group by the pooled
            zero-budget threshold.
        group_sizes: Rows per group.
        worst: Largest per-group budget.
        worst_group: Its group label.
        n: Pooled calibration size.
    """

    family: BudgetFamily
    alpha: float
    local: float
    per_group: Dict[object, float]
    coverage_at_zero: Dict[object, float]
    group_sizes: Dict[object, int]
    worst: float
    worst_group: object
    n: int

    @property
    def budget(self) -> DriftBudget:
        """The worst per-group budget as a :class:`DriftBudget`."""
        if self.family == "levy_prokhorov":
            return DriftBudget.levy_prokhorov(local=self.local, mass=self.worst)
        return DriftBudget(self.family, self.worst)

    def __str__(self) -> str:
        lines = [
            f"Backtested {self.family} budget over {len(self.per_group)} groups "
            f"(n = {self.n}, alpha = {self.alpha:g}): worst {self.worst:.4g} "
            f"(group {self.worst_group!r}).",
            "Covers a target only if it drifts no more than these groups differ.",
        ]
        for g, b in self.per_group.items():
            lines.append(
                f"  {g!r}: budget {b:.4g}, size {self.group_sizes[g]}, "
                f"coverage at zero budget {self.coverage_at_zero[g]:.3f}"
            )
        return "\n".join(lines)


def worst_subgroup_budget(
    scores: Tensor,
    groups: Union[Tensor, np.ndarray, List[object]],
    family: BudgetFamily,
    alpha: float,
    *,
    local: float = 0.0,
    min_group_size: int = 20,
) -> SubgroupBudget:
    """Smallest budget at which the pooled threshold reaches every subgroup's own.

    For each group ``g``, its own split-conformal threshold ``q_g`` (level
    ``1 - alpha`` from its ``n_g`` scores) is compared with the pooled
    drift-robust threshold.  The group's budget is the smallest budget of
    ``family`` at which the pooled threshold (plus ``local`` for
    Lévy–Prokhorov) reaches ``q_g``, to the resolution ``1/(n+1)`` of the
    pooled level.  The result is labelled backtested: it describes drift seen
    between source subgroups, with no guarantee for an unseen target.

    Args:
        scores: Pooled calibration scores ``[n]``.
        groups: Group label per score (environment, survey, instrument, period).
        family: Budget family (not ``"none"``).
        alpha: Requested miscoverage.
        local: Lévy–Prokhorov local radius (only for that family).
        min_group_size: Groups smaller than this get ``NaN``: their own
            threshold is too noisy to backtest against.

    Returns:
        A :class:`SubgroupBudget`.
    """
    alpha = _check_alpha(alpha)
    if family == "none":
        raise ValueError("worst_subgroup_budget needs a budget family other than 'none'")
    template = (
        DriftBudget.levy_prokhorov(local=local, mass=0.0)
        if family == "levy_prokhorov"
        else DriftBudget(family, 1.0 if family == "odds_tilt" else 0.0)
    )
    flat = scores.reshape(-1).detach().to(torch.float64).cpu()
    n = int(flat.numel())
    if n == 0:
        raise ValueError("Input scores tensor is empty.")
    labels = (
        groups.reshape(-1).cpu().tolist()
        if isinstance(groups, Tensor)
        else np.asarray(groups).reshape(-1).tolist()
    )
    if len(labels) != n:
        raise ValueError(f"scores and groups disagree: {n} vs {len(labels)}")
    c = 1.0 - alpha
    null = 1.0 if family == "odds_tilt" else 0.0
    pooled = torch.sort(flat).values
    zero_thr = float(finite_sample_quantile(flat, alpha))
    label_arr = np.asarray(labels, dtype=object)
    per_group: Dict[object, float] = {}
    coverage: Dict[object, float] = {}
    sizes: Dict[object, int] = {}
    for g in dict.fromkeys(labels):
        mask = torch.from_numpy(label_arr == g)
        sg = flat[mask]
        sizes[g] = int(sg.numel())
        coverage[g] = float((sg <= zero_thr).to(torch.float64).mean())
        if sg.numel() < min_group_size:
            per_group[g] = float("nan")
            continue
        q_g = float(finite_sample_quantile(sg, alpha))
        if math.isinf(q_g):
            per_group[g] = float("nan")
            continue
        # Smallest pooled order statistic k (1-based) with s_(k) + local >= q_g.
        k = int(torch.searchsorted(pooled, torch.tensor([q_g - local], dtype=torch.float64))[0]) + 1
        if k > n:
            per_group[g] = float("inf")
            continue
        beta = k / (n + 1)
        per_group[g] = null if beta <= c else template.budget_for_level(beta, c)
    finite = {g: b for g, b in per_group.items() if not math.isnan(b)}
    if not finite:
        raise ValueError(f"no group has at least {min_group_size} scores")
    worst_group = max(finite, key=lambda key: finite[key])
    return SubgroupBudget(
        family=family,
        alpha=alpha,
        local=float(local) if family == "levy_prokhorov" else 0.0,
        per_group=per_group,
        coverage_at_zero=coverage,
        group_sizes=sizes,
        worst=finite[worst_group],
        worst_group=worst_group,
        n=n,
    )


# ---------------------------------------------------------------------------
# A few target labels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetCheck:
    """Exact one-sided binomial test of ``H0: target miss rate <= alpha``.

    Attributes:
        n_labels: Labelled target rows checked.
        misses: Rows outside their set.
        miss_rate: ``misses / n_labels``.
        alpha: Miss rate the budget allows.
        level: Test level.
        p_value: ``P(Binom(n_labels, alpha) >= misses)``.
        rejected: ``p_value <= level``: the budget is falsified.
        miss_rate_upper: One-sided Clopper–Pearson upper bound on the miss
            rate at confidence ``1 - level``.
    """

    n_labels: int
    misses: int
    miss_rate: float
    alpha: float
    level: float
    p_value: float
    rejected: bool
    miss_rate_upper: float

    def __str__(self) -> str:
        verdict = (
            "rejected: the budget is too small for this target"
            if self.rejected
            else "not rejected (this certifies nothing)"
        )
        return (
            f"{self.misses}/{self.n_labels} misses (rate {self.miss_rate:.3f}, allowed "
            f"{self.alpha:g}); p = {self.p_value:.3g}, {verdict}. Miss rate <= "
            f"{self.miss_rate_upper:.3f} at {1 - self.level:.0%} confidence."
        )


def check_budget(
    covered: Union[Tensor, np.ndarray, List[bool]], alpha: float, *, level: float = 0.05
) -> BudgetCheck:
    """Test whether a few labelled target rows miss more often than the budget allows.

    Args:
        covered: Per-row coverage indicators (``True`` = inside the set).
        alpha: Miss rate the budget allows (the requested miscoverage).
        level: Test level.

    Returns:
        A :class:`BudgetCheck`.
    """
    alpha = _check_alpha(alpha)
    level = _check_level(level)
    cov = torch.as_tensor(np.asarray(covered) if not isinstance(covered, Tensor) else covered)
    cov = cov.reshape(-1).to(torch.bool).cpu()
    m = int(cov.numel())
    if m == 0:
        raise ValueError("covered is empty")
    misses = int((~cov).sum())
    p_value = float(binom.sf(misses - 1, m, alpha))
    upper = 1.0 if misses == m else float(betaincinv(misses + 1, m - misses, 1.0 - level))
    return BudgetCheck(
        n_labels=m,
        misses=misses,
        miss_rate=misses / m,
        alpha=alpha,
        level=level,
        p_value=min(p_value, 1.0),
        rejected=p_value <= level,
        miss_rate_upper=upper,
    )


def labels_needed(
    alpha: float,
    miss_rate: float,
    *,
    level: float = 0.05,
    power: float = 0.8,
    max_labels: int = 100_000,
) -> int:
    """Fewest target labels for :func:`check_budget` to detect ``miss_rate`` with ``power``.

    Exact binomial power (the label-budget question of Moussa 2026).  Power
    is a sawtooth in the number of labels, so a few more labels than the
    answer can have slightly less power; the answer is the first count that
    reaches ``power``.

    Args:
        alpha: Miss rate the budget allows.
        miss_rate: True target miss rate to detect (greater than ``alpha``).
        level: Test level.
        power: Required probability of rejecting.
        max_labels: Search limit.

    Returns:
        The number of labels.
    """
    alpha = _check_alpha(alpha)
    level = _check_level(level)
    if not alpha < miss_rate <= 1.0:
        raise ValueError(f"miss_rate must be in (alpha, 1], got {miss_rate}")
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power}")
    start = 1
    width = 64
    while start <= max_labels:
        stop = min(start + width, max_labels + 1)
        ms = np.arange(start, stop)
        # Reject when misses >= k(m), the smallest count with P(Binom(m, alpha) >= k) <= level.
        k = binom.isf(level, ms, alpha) + 1
        pw = binom.sf(k - 1, ms, miss_rate)
        hit = np.nonzero(pw >= power)[0]
        if hit.size:
            return int(ms[hit[0]])
        start = stop
        width *= 2
    raise ValueError(f"more than {max_labels} labels needed")


class BudgetMonitor:
    """Anytime-valid check of ``H0: target miss rate <= alpha`` as labels arrive.

    Wealth ``K_t = prod_i (1 + lambda_i (X_i - alpha))``, with ``X_i`` the
    miss indicator and ``lambda_i`` a predictable bet (aGRAPA-style, from the
    miss rate so far shrunk towards ``alpha``, capped at ``max_bet / alpha``).
    Under ``H0`` the wealth is a nonnegative supermartingale, so by Ville's
    inequality it ever reaches ``1 / level`` with probability at most
    ``level`` (Waudby-Smith and Ramdas 2024).  The monitor can be read after
    every label; a rejection is final.

    Args:
        alpha: Miss rate the budget allows.
        level: Test level.
        max_bet: Largest bet as a fraction of ``1 / alpha``, in ``(0, 1)``.
    """

    def __init__(self, alpha: float, *, level: float = 0.05, max_bet: float = 0.5) -> None:
        self.alpha = _check_alpha(alpha)
        self.level = _check_level(level)
        if not 0.0 < max_bet < 1.0:
            raise ValueError(f"max_bet must be in (0, 1), got {max_bet}")
        self.max_bet = float(max_bet)
        self.n_seen = 0
        self.misses = 0
        self.log_wealth = 0.0
        self.max_log_wealth = 0.0
        self.rejected_at: Optional[int] = None

    def _bet(self) -> float:
        a = self.alpha
        mu = (a + self.misses) / (1.0 + self.n_seen)
        gap = mu - a
        if gap <= 0.0:
            return 0.0
        lam = gap / (mu * (1.0 - mu) + gap * gap)
        return min(lam, self.max_bet / a)

    def update(self, covered: Union[bool, Tensor, np.ndarray, List[bool]]) -> "BudgetMonitor":
        """Add coverage indicators in arrival order (``True`` = inside the set)."""
        values = torch.as_tensor(
            np.asarray(covered) if not isinstance(covered, Tensor) else covered
        ).reshape(-1)
        threshold = -math.log(self.level)
        for inside in values.to(torch.bool).tolist():
            x = 0.0 if inside else 1.0
            lam = self._bet()
            self.log_wealth += math.log1p(lam * (x - self.alpha))
            self.n_seen += 1
            self.misses += int(x)
            self.max_log_wealth = max(self.max_log_wealth, self.log_wealth)
            if self.rejected_at is None and self.log_wealth >= threshold:
                self.rejected_at = self.n_seen
        return self

    @property
    def e_value(self) -> float:
        """Current wealth ``K_t`` (an e-value at every time)."""
        return math.exp(self.log_wealth)

    @property
    def rejected(self) -> bool:
        """True once the wealth has reached ``1 / level``."""
        return self.rejected_at is not None

    def __repr__(self) -> str:
        return (
            f"BudgetMonitor(alpha={self.alpha:g}, n_seen={self.n_seen}, misses={self.misses}, "
            f"e_value={self.e_value:.3g}, rejected={self.rejected})"
        )
