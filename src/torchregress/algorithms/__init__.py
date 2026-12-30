"""Algorithms around a fit: robust reweighting, noisy inputs, and many small problems at once.

- Robust fits: :func:`iteratively_reweighted_fit`, :func:`robust_weights`, and
  :func:`batched_iteratively_reweighted_fit` with :class:`BatchedIRLSProblem` for many
  independent rows, on :func:`solve_normal_equations`.
- Inputs measured with noise: :func:`simex`, :class:`RegressionCalibration`.
"""

from .irls import iteratively_reweighted_fit, robust_weights
from .irls_batched import (
    BatchedIRLSFitConfig,
    BatchedIRLSFitResult,
    BatchedIRLSProblem,
    BatchedIRLSStep,
    IRLSRowStatus,
    batched_iteratively_reweighted_fit,
)
from .normal_equations import NormalEquationsSolution, solve_normal_equations
from .regression_calibration import RegressionCalibration
from .simex import simex

__all__ = [
    "BatchedIRLSFitConfig",
    "BatchedIRLSFitResult",
    "BatchedIRLSProblem",
    "BatchedIRLSStep",
    "IRLSRowStatus",
    "NormalEquationsSolution",
    "RegressionCalibration",
    "batched_iteratively_reweighted_fit",
    "iteratively_reweighted_fit",
    "robust_weights",
    "simex",
    "solve_normal_equations",
]
