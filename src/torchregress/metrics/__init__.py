"""Scores for regression: point predictions, intervals and predictive distributions.

Every metric is a function ``metric(pred, y_true)`` that returns a tensor. The arguments that many
of them share mean the same everywhere:

- ``pred``: a distribution, an array of point predictions, or a pair ``(lower, upper)`` of
  intervals, as each entry says.
- ``mask``: true where a target counts. The others may hold NaN. Without a mask, a target that is
  NaN makes the score NaN.
- ``weights``: zero or more, one per row or one per target; a mean divides by their sum.
- ``reduction``: ``"mean"``, ``"sum"``, or ``"none"`` for one score per target (per row, where a
  score judges the targets of a row together).
- ``n_samples``: draws, used only for a distribution whose score has no closed form.

Which one to use:

- **How far off are the predictions?** :func:`rmse`, :func:`mse`, :func:`mae`, :func:`bias`,
  :func:`nmad`, :func:`outlier_fraction`, :func:`r2`; :func:`concordance_index` looks at the order
  alone.
- **How good is the distribution?** :func:`crps`, :func:`nll`, :func:`pinball` and
  :func:`cde_loss`; for several targets at once :func:`nll`, :func:`energy_score`,
  :func:`variogram_score` and :func:`dawid_sebastiani`. The truth has the lowest expected score.
- **Do intervals hold what they promise?** :func:`coverage`, :func:`interval_width`, and
  :func:`interval_score` for both in one number. For groups and regions of the inputs:
  :func:`coverage_by_group`, :func:`conditional_coverage`, :func:`conditional_coverage_gap`,
  :func:`worst_slab_coverage`.
- **Are the probabilities right at every level?** :func:`calibration_error`, :func:`pit`,
  :func:`pit_ks`, :func:`reduced_chi2`; for several targets :func:`hpd_coverage`,
  :func:`hpd_level`, :func:`dependence_error`, :func:`multivariate_ranks`; for posteriors
  :func:`sbc_ranks`, :func:`rank_pvalues`, :func:`tarp_level`.
- **Does the model know where it is unsure?** :func:`risk_coverage_curve`,
  :func:`uncertainty_decomposition`.
- **For any of them**: :func:`report` runs all that apply, :func:`block_bootstrap_ci` gives a
  confidence interval, and :func:`tail_mask` picks the rows with extreme targets.
"""

from .bootstrap import block_bootstrap_ci
from .calibration import (
    calibration_error,
    dependence_error,
    hpd_coverage,
    hpd_level,
    multivariate_ranks,
    pit,
    pit_ks,
    rank_pvalues,
    sbc_ranks,
    tarp_level,
)
from .conditional import (
    conditional_coverage,
    conditional_coverage_gap,
    coverage_by_group,
    worst_slab_coverage,
)
from .distribution import (
    cde_loss,
    crps,
    dawid_sebastiani,
    energy_score,
    nll,
    pinball,
    reduced_chi2,
    variogram_score,
)
from .interval import coverage, interval_score, interval_width
from .point import (
    bias,
    concordance_index,
    mae,
    mse,
    nmad,
    outlier_fraction,
    r2,
    rmse,
    tail_mask,
)
from .report import report
from .uncertainty import risk_coverage_curve, uncertainty_decomposition

__all__ = [
    # Point predictions
    "bias",
    "concordance_index",
    "mae",
    "mse",
    "nmad",
    "outlier_fraction",
    "r2",
    "rmse",
    "tail_mask",
    # Distributions
    "cde_loss",
    "crps",
    "dawid_sebastiani",
    "energy_score",
    "nll",
    "pinball",
    "reduced_chi2",
    "variogram_score",
    # Intervals
    "coverage",
    "interval_score",
    "interval_width",
    # Calibration
    "calibration_error",
    "dependence_error",
    "hpd_coverage",
    "hpd_level",
    "multivariate_ranks",
    "pit",
    "pit_ks",
    "rank_pvalues",
    "sbc_ranks",
    "tarp_level",
    # Conditional coverage
    "conditional_coverage",
    "conditional_coverage_gap",
    "coverage_by_group",
    "worst_slab_coverage",
    # Uncertainty
    "risk_coverage_curve",
    "uncertainty_decomposition",
    # Bootstrap
    "block_bootstrap_ci",
    # Everything at once
    "report",
]
