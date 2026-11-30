"""Unified calibration surface for torchregress.

This package groups three related concerns:

- **posthoc** — validation-set transforms for means, variances, and PIT values
- **metrics** — calibration scoring rules (ECE, marginal error, reports)
- **shift** — representation-shift temperature scaling at test time
- **drift** — conformal thresholds under a declared drift of ``p(y | x)``

EIV measurement-error calibration lives in ``torchregress.algorithms.rc.RegressionCalibration``.
"""

from .drift import (
    DriftBudget,
    DriftRobustConformal,
    DriftStatement,
    selection_weight_box,
)
from .drift_audit import (
    BudgetCheck,
    BudgetMonitor,
    SubgroupBudget,
    check_budget,
    labels_needed,
    worst_subgroup_budget,
)
from .metrics import (
    ExpectedCalibrationError,
    MarginalCalibrationError,
    bias,
    calibration_metrics_report,
    calibration_score,
    expected_calibration_error,
    marginal_calibration_error,
)
from .multisource import (
    CommonScaleSplineHead,
    ConditionBiasHead,
    RelativeSurveySplineHead,
    bspline_basis_with_derivative,
)
from .posthoc import (
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceRestoringCalibrator,
    VarianceTemperatureScaler,
)
from .semicp import SemiConformalCalibrator
from .shift import BinnedLabelShiftEstimator, RepresentationShiftInflator

__all__ = [
    "CommonScaleSplineHead",
    "ConditionBiasHead",
    "RelativeSurveySplineHead",
    "bspline_basis_with_derivative",
    # posthoc transforms
    "VarianceTemperatureScaler",
    "IsotonicMeanCalibrator",
    "PITCalibrator",
    "VarianceRestoringCalibrator",
    # conformal calibration under shift
    "SemiConformalCalibrator",
    # conformal thresholds under a declared drift of p(y | x)
    "DriftBudget",
    "DriftRobustConformal",
    "DriftStatement",
    "selection_weight_box",
    # choosing and checking a drift budget
    "SubgroupBudget",
    "worst_subgroup_budget",
    "BudgetCheck",
    "check_budget",
    "labels_needed",
    "BudgetMonitor",
    # calibration metrics
    "ExpectedCalibrationError",
    "MarginalCalibrationError",
    "bias",
    "calibration_metrics_report",
    "calibration_score",
    "expected_calibration_error",
    "marginal_calibration_error",
    # shift-aware test-time calibration
    "RepresentationShiftInflator",
    "BinnedLabelShiftEstimator",
]
