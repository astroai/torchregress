"""Isotonic regression of the targets on point predictions."""

from __future__ import annotations

from typing import TypeVar, cast

import numpy as np
import torch
from numpy.typing import ArrayLike
from scipy.optimize import isotonic_regression
from torch import Tensor
from torch.distributions import Distribution

from .._predictions import center, continuous, target_like
from .._rows import Prediction, mark, not_fitted, records_fit, row_keys
from .._state import _Saved
from ..distributions._affine import shift
from ..utils.numerics import full_precision, interp, read, to_f64
from ..utils.validation import refuse_missing

__all__ = ["IsotonicMeanCalibrator"]

PredictionT = TypeVar("PredictionT", Distribution, Tensor)


class IsotonicMeanCalibrator(_Saved):
    r"""Corrects predictive means that are ordered well but biased.

    ``fit(pred, y)`` finds the non-decreasing map :math:`g` with the smallest squared error,

    .. math::
        \min_{g \,\uparrow} \sum_i \bigl(y_i - g(\mu_i)\bigr)^2 ,

    a step function of the predictions (tensors, or the means of distributions). Between its
    steps :math:`g` is interpolated linearly, and beyond the calibration rows it is constant,
    as in ``sklearn.isotonic.IsotonicRegression(out_of_bounds="clip")``. Calling the object
    returns :math:`g(\mu)`, or the distribution shifted to that mean. The shift also moves a
    value that several quantiles or draws share: for an amount that is often zero, use
    :class:`~torchregress.calibration.PITCalibrator`, which leaves the zeros in place.

    Attributes:
        x_, y_: The knots of :math:`g`: both ends of every step.

    Example:
        >>> import torch
        >>> from torchregress.calibration import IsotonicMeanCalibrator
        >>> _ = torch.manual_seed(0)
        >>> pred = torch.rand(3000)
        >>> y = pred**2 + 0.05 * torch.randn(3000)
        >>> cal = IsotonicMeanCalibrator().fit(pred, y)
        >>> cal(torch.tensor([0.1, 0.5, 0.9]))  # the truth: 0.01, 0.25, 0.81
        tensor([0.0077, 0.2476, 0.7948])

    References:
        Barlow, Bartholomew, Bremner & Brunk (1972). *Statistical Inference under Order
        Restrictions*. Wiley.

        Zadrozny & Elkan (2002). Transforming classifier scores into accurate multiclass
        probability estimates. *KDD*. https://doi.org/10.1145/775047.775151
    """

    def __init__(self) -> None:
        self.x_: Tensor | None = None
        self.y_: Tensor | None = None
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    @records_fit
    def fit(
        self, pred: Prediction, y: ArrayLike, *, rows: ArrayLike | None = None
    ) -> IsotonicMeanCalibrator:
        """Fit :math:`g` on held-out rows.

        Args:
            pred: Their predictions, distributions or points.
            y: Their targets.
            rows: Integer ids of the rows, for the check that conformal predictors make.
        """
        who = "IsotonicMeanCalibrator.fit"
        point = _mean(pred, who)
        y = target_like(y, point.shape, point.device, who)
        refuse_missing(who, "pred", point)
        refuse_missing(who, "y", y)
        if bool(point.isinf().any()):  # as of the exponential of a Student-t
            some = f"{int(point.isinf().sum())} of {point.numel()}"
            raise ValueError(f"{who}: {some} predictive means are infinite; use PITCalibrator")
        x, inverse, counts = np.unique(_numpy(point), return_inverse=True, return_counts=True)
        mean = np.bincount(inverse, weights=_numpy(y)) / counts  # equal predictions share a step
        step = isotonic_regression(mean, weights=counts)
        ends = np.stack([step.blocks[:-1], step.blocks[1:] - 1], 1).reshape(-1)
        self.x_, self.y_ = torch.from_numpy(x[ends]), torch.from_numpy(step.x[ends])
        self._rows = row_keys(pred, y, rows)
        return self

    @full_precision
    def __call__(self, pred: PredictionT) -> PredictionT:
        """``g(pred)`` for a tensor, or the distribution with mean ``g(pred.mean)``."""
        if self.x_ is None or self.y_ is None:
            raise not_fitted(self)
        pred = read(pred)
        point = _mean(pred, "IsotonicMeanCalibrator")
        x = to_f64(point)
        new = interp(x, self.x_.to(x.device), self.y_.to(x.device)).to(point)
        if isinstance(pred, Distribution):
            return cast(PredictionT, mark(shift(pred, new - point), pred, self))
        return cast(PredictionT, mark(new, point, self))


def _mean(pred: Prediction, who: str) -> Tensor:
    """The mean of a prediction whose values can move, or the tensor of points."""
    if isinstance(pred, Distribution):
        continuous(pred, who)
    return center(pred, who)


def _numpy(t: Tensor) -> np.ndarray:
    return t.detach().cpu().double().reshape(-1).numpy()
