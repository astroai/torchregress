"""Post-hoc calibration of predictive distributions.

Fit an object on the predictions of held-out rows, ``cal.fit(pred, y)``, and call it on others:
``cal(pred)`` returns calibrated distributions. What the held-out rows show decides which one:

- :class:`VarianceTemperatureScaler`: spreads that are too small or too large everywhere.
- :class:`PITCalibrator`: the wrong shape, in the same way for every row.
- :class:`BinnedPITCalibrator`: errors that depend on the inputs or on the predicted width.
- :class:`IsotonicMeanCalibrator`: means in the right order but biased.
- :class:`DirichletCalibrator`: a histogram with mass in the wrong bins.

Calls chain, ``pit(scaler(model(x)))``, and each prediction remembers the rows its calibrators were
fitted on, so that a conformal predictor downstream refuses to reuse them. For the dependence of
several targets see :mod:`torchregress.joint`.
"""

from .dirichlet import DirichletCalibrator
from .isotonic import IsotonicMeanCalibrator
from .pit import BinnedPITCalibrator, PITCalibrator
from .scaling import VarianceTemperatureScaler

__all__ = [
    "BinnedPITCalibrator",
    "DirichletCalibrator",
    "IsotonicMeanCalibrator",
    "PITCalibrator",
    "VarianceTemperatureScaler",
]
