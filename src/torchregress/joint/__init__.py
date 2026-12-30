"""Joint predictions of several targets: dependence, recalibration and conformal regions.

:class:`JointRegressor` does everything in one call: arrays in, a calibrated joint distribution
and regions with a guaranteed coverage out. Its parts also work alone, on the predictions of any
model:

- **A joint distribution from one distribution per target**: :class:`SklarJoint` ties them
  together with a model of their dependence. :class:`GaussianCopula` has one correlation matrix for
  all rows, :class:`ConditionalGaussianCopula` one that changes with the inputs,
  :class:`MixtureDependence` several regimes and :class:`FlowDependence` any shape;
  :class:`SchaakeShuffle` borrows the ranks of the training rows, and
  :class:`IndependenceDependence` is the baseline.
- **The distributions per target**, for tables: :class:`MixtureNetworkEngine` and
  :class:`QuantileNetworkEngine`.
- **Recalibration**: :class:`ScaleRecalibrator` for the width of each target,
  :class:`LatentRecalibrator` for all of them at once.
- **Regions**: :class:`JointConformal` takes a score, which gives the region its shape:
  :class:`HPDScore`, :class:`MahalanobisScore`, :class:`MaxResidualScore`, :class:`LatentScore` or
  :class:`DensityScore`. It returns a :class:`JointRegion`; the models of a cross-validation give a
  :class:`CrossConformalRegion`.
- **To extend it**: :class:`JointPredictive` is the class of all joint predictions (:func:`as_joint`
  makes one of any distribution); :class:`Dependence`, :class:`MarginalEngine` and
  :class:`ConformalScore` are the interfaces of the other parts.
"""

from .calibration import LatentRecalibrator, ScaleRecalibrator
from .dependence import (
    ConditionalGaussianCopula,
    Dependence,
    FlowDependence,
    GaussianCopula,
    IndependenceDependence,
    MixtureDependence,
    SchaakeShuffle,
    SklarJoint,
)
from .engines import MarginalEngine, MixtureNetworkEngine, QuantileNetworkEngine
from .estimator import JointRegressor
from .predictive import JointPredictive, as_joint
from .regions import (
    ConformalScore,
    CrossConformalRegion,
    DensityScore,
    HPDScore,
    JointConformal,
    JointRegion,
    LatentScore,
    MahalanobisScore,
    MaxResidualScore,
)

__all__ = [
    "ConditionalGaussianCopula",
    "ConformalScore",
    "CrossConformalRegion",
    "DensityScore",
    "Dependence",
    "FlowDependence",
    "GaussianCopula",
    "HPDScore",
    "IndependenceDependence",
    "JointConformal",
    "JointPredictive",
    "JointRegion",
    "JointRegressor",
    "LatentRecalibrator",
    "LatentScore",
    "MahalanobisScore",
    "MarginalEngine",
    "MaxResidualScore",
    "MixtureDependence",
    "MixtureNetworkEngine",
    "QuantileNetworkEngine",
    "ScaleRecalibrator",
    "SchaakeShuffle",
    "SklarJoint",
    "as_joint",
]
