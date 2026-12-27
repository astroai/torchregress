r"""Conformal prediction: sets with a guaranteed coverage, for any model.

A predictor is fitted on held-out rows and called on new predictions::

    cp = CQR(alpha=0.1).fit(model(x_cal), y_cal)
    out = cp(model(x_test))      # a torch distribution
    lower, upper = interval(out)  # the conformal sets
    contains(out, y_test).float().mean()

What the model predicts decides which predictor to use:

- :class:`SplitConformal`: points, for intervals of one width; or a mean and a spread.
- :class:`CQR`: quantiles, whose interval is widened or narrowed by one amount.
- :class:`DistributionalConformal`: a full distribution, whose central interval is taken at another
  level.
- :class:`CTI`: a density with several modes, or bins; the smallest set, in pieces if need be.
- :class:`CVPlus`: the models of a cross-validation, so that no rows are held out.

If the calibration rows and the new row are exchangeable, the set of the new row holds its target
with probability at least :math:`1 - \alpha`, whatever the model (:class:`CVPlus`:
:math:`1 - 2\alpha`). Calibration rows that an earlier step (a calibrator, say) was fitted on void
this, and ``fit`` refuses them; ``folds=`` cross-fits that step on the same rows.

The guarantee is an average over rows. Three arguments of ``fit``, repeated in the call, change
which rows count:

- ``groups``: one threshold per group, so the coverage holds within each group.
- ``weights`` and ``test_weights``: the density ratio of the new inputs to the calibration
  inputs, for covariate shift (Tibshirani et al. 2019).
- ``x``: features. Calibration rows near the new row count more, so that sets are wide where the
  errors are large. Each neighbourhood has a random centre, which keeps the guarantee (Hore &
  Barber 2025), and a few informative features work better than many.

In a time series or another stream the rows are not exchangeable. ``cp.update(pred, y)`` after each
new target moves the threshold, and the share of rows outside their sets returns to ``alpha``.

For regions of several targets see :mod:`torchregress.joint`; for a score of your own,
:func:`finite_sample_quantile` is the threshold.

References:
    Tibshirani, Barber, Candès & Ramdas (2019). Conformal Prediction Under Covariate Shift.
    *NeurIPS*. https://arxiv.org/abs/1904.06019

    Hore & Barber (2025). Conformal prediction with local weights: randomization enables robust
    guarantees. *JRSS B* 87(2). https://arxiv.org/abs/2310.07850
"""

from ._thresholds import finite_sample_quantile
from .predictors import CQR, CTI, CVPlus, DistributionalConformal, SplitConformal

__all__ = [
    "CQR",
    "CTI",
    "CVPlus",
    "DistributionalConformal",
    "SplitConformal",
    "finite_sample_quantile",
]
