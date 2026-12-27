"""Shifts between training and use: of the labels, of the inputs, and drifts over time.

- :class:`DensityRatio`: the inputs are spread differently, and the relation of the targets to them
  is the same. Its weights go to the conformal predictors and to any metric or loss.
- :class:`LabelShift`: some targets are more common than before, and look the same as before.
- :class:`BayesianLinearHead`: the relation itself drifts, and labels keep coming.
"""

from .bayes import BayesianLinearHead
from .density_ratio import DensityRatio
from .label_shift import LabelShift

__all__ = ["BayesianLinearHead", "DensityRatio", "LabelShift"]
