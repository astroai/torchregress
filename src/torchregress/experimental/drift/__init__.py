"""Conformal thresholds under a declared drift of ``p(y | x)`` (research track).

- :class:`DriftRobustConformal` and :class:`DriftBudget`: split or weighted
  conformal thresholds that keep ``1 - alpha`` under every target within a
  declared budget (KL, chi-square, TV, odds tilt, Lévy–Prokhorov).
- :func:`check_budget`, :func:`worst_subgroup_budget`, :func:`labels_needed`: choose a
  budget and back-test it on labelled subgroups.

With a zero budget, :class:`DriftRobustConformal` is ordinary (weighted) split
conformal; :class:`torchregress.conformal.SplitConformal` with ``weights`` is the
stable path for covariate shift alone.
"""

from .audit import (
    BudgetCheck,
    SubgroupBudget,
    check_budget,
    labels_needed,
    worst_subgroup_budget,
)
from .budget import (
    DriftBudget,
    DriftRobustConformal,
    DriftStatement,
)

__all__ = [
    "BudgetCheck",
    "DriftBudget",
    "DriftRobustConformal",
    "DriftStatement",
    "SubgroupBudget",
    "check_budget",
    "labels_needed",
    "worst_subgroup_budget",
]
