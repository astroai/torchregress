"""Estimates of a parameter with their uncertainty.

- Prediction-powered inference: a few labelled rows and many predictions give a mean, a quantile,
  the solution of an estimating equation, or a whole distribution.
- Likelihoods and likelihood ratios, analytic or learned from simulations: maximum, profile
  intervals, critical values with the right coverage, marginal posteriors.
- Effects of a treatment with confounders adjusted for by any regression method.

An estimate is returned as the distribution that describes its uncertainty, so
``interval(estimate, alpha=0.1)`` of :mod:`torchregress.distributions` is a 90% confidence interval.
"""

from .likelihood import (
    ProfileInterval,
    ScoreMaximum,
    likelihood_ratio_statistic,
    maximize_score,
    profile_interval,
)
from .marginal_ratio import MarginalRatioEstimator, RatioPosterior
from .neyman import CriticalValueRegressor
from .orthogonal import doubly_robust_scores, null_outcomes, partially_linear_effect
from .ppi import ppi_mean, ppi_quantile
from .ppi_distribution import DistributionEstimate, DistributionPPI, cross_fit_density_ratio
from .ppi_ee import (
    EstimatingEquationPPI,
    PPIEstimate,
    PPIRegion,
    block_folds,
)

__all__ = [
    "CriticalValueRegressor",
    "DistributionEstimate",
    "DistributionPPI",
    "EstimatingEquationPPI",
    "MarginalRatioEstimator",
    "PPIEstimate",
    "PPIRegion",
    "ProfileInterval",
    "RatioPosterior",
    "ScoreMaximum",
    "block_folds",
    "cross_fit_density_ratio",
    "doubly_robust_scores",
    "likelihood_ratio_statistic",
    "maximize_score",
    "null_outcomes",
    "partially_linear_effect",
    "ppi_mean",
    "ppi_quantile",
    "profile_interval",
]
