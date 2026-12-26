"""Post-hoc calibration of predictive distributions.

Fit an object on the predictions of held-out rows, ``cal.fit(pred, y)``, and call it on others:
``cal(pred)`` returns calibrated distributions. Calls chain, ``pit(scaler(model(x)))``, and each
prediction remembers the rows its calibrators were fitted on, so that a conformal predictor
downstream refuses to reuse them.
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
