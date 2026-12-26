"""Conformal prediction for models with the interface of scikit-learn.

:class:`ConformalRegressor` trains a model that has ``fit`` and ``predict``, calibrates a predictor
of :mod:`torchregress.conformal` on rows that the model did not see, and returns intervals. For a
torch model, use the predictors themselves on its predictions.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Optional, Self, Union

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Distribution

from ._parameters import Parameters
from .conformal import CQR, CTI, CVPlus, SplitConformal
from .conformal.predictors import _IntervalPredictor
from .distributions import QuantileDistribution, interval, tree_map
from .utils.numerics import to_tensor

__all__ = ["ConformalRegressor"]


class ConformalRegressor(Parameters):
    r"""A regression model with conformal prediction intervals.

    ``fit`` holds rows out, trains a copy of the model on the others, and calibrates the
    predictor on the rows held out. With ``cv``, no row is held out: a copy is trained without each
    fold, and the intervals are those of :class:`~torchregress.conformal.CVPlus`.

    Args:
        model: An object with ``fit(X, y)`` and ``predict(X)``, or two of them, for the lower and
            the upper quantile that :class:`~torchregress.conformal.CQR` corrects.
        predictor: The conformal predictor, with its ``alpha``. Default:
            ``SplitConformal(alpha=0.1)``, and ``CQR(alpha=0.1)`` for two models.
        predict: Function ``(model, X)`` that returns what the predictor takes, one distribution or
            point per row. Default: ``model.predict(X)`` as points, and two models as the quantiles
            at :math:`\alpha/2` and :math:`1 - \alpha/2`.
        cv: Number of folds.
        held_out: Share of the rows held out for the calibration, without ``cv``.
        prefit: The model is trained: ``fit`` takes calibration rows only.
        seed: Seed of the split.

    Attributes:
        models_: The trained copies of the model, one, or one per fold.
        predictor_: The calibrated predictor.

    Example:
        >>> import numpy as np
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> from torch.distributions import Normal
        >>> from torchregress import ConformalRegressor, SplitConformal
        >>> rng = np.random.default_rng(0)
        >>> X = rng.uniform(-2, 2, size=(2000, 2))
        >>> y = X[:, 0] + (0.2 + 0.5 * abs(X[:, 1])) * rng.normal(size=2000)
        >>> forest = RandomForestRegressor(min_samples_leaf=10, random_state=0)
        >>> cr = ConformalRegressor(forest, SplitConformal(alpha=0.1)).fit(X[:1000], y[:1000])
        >>> lower, upper = cr.predict_interval(X[1000:])
        >>> float(np.mean((lower <= y[1000:]) & (y[1000:] <= upper)))
        0.892

        A forest also knows where it is unsure, and ``predict`` can say so:

        >>> def spread(forest, X):
        ...     trees = np.stack([tree.predict(X) for tree in forest.estimators_])
        ...     return Normal(torch.tensor(trees.mean(0)), torch.tensor(trees.std(0)))
        >>> cr = ConformalRegressor(forest, predict=spread).fit(X[:1000], y[:1000])
        >>> cr.distribution(X[1000:]).batch_shape
        torch.Size([1000])
    """

    _fitted_by = "predictor_"

    def __init__(
        self,
        model: Any,
        predictor: Union[_IntervalPredictor, CTI, None] = None,
        *,
        predict: Optional[Callable[[Any, Any], Any]] = None,
        cv: Optional[int] = None,
        held_out: float = 0.25,
        prefit: bool = False,
        seed: int = 0,
    ) -> None:
        if cv is not None and prefit:
            raise ValueError("cv= trains a model per fold, so it takes no trained model")
        if not 0.0 < held_out < 1.0:
            raise ValueError(f"held_out must lie in (0, 1), got {held_out}")
        self.model = model
        self.predictor = predictor
        self.predict_fn = predict
        self.cv = cv
        self.held_out = held_out
        self.prefit = prefit
        self.seed = seed
        self.models_: list[Any] = []
        self.predictor_: Any = None

    def fit(self, X: Any, y: Any, **rows: Any) -> Self:
        """Train the model and calibrate the intervals.

        Args:
            X: Features, an array or a data frame.
            y: Targets, ``[n]`` or ``[n, d]``.
            **rows: What the ``fit`` of the predictor takes for each row, given for every row
                of ``X``: ``groups``, ``weights`` or ``x``.
        """
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        n, predictor = len(y), self._predictor()
        for name, value in {"X": X, **rows}.items():
            size = _array(value).shape[0]
            if size != n:
                raise ValueError(f"{name} and y must have the same rows, got {size} and {n}")
        order = np.random.default_rng(self.seed).permutation(n)
        if self.cv is not None:
            if rows:
                raise TypeError(f"cv= does not combine with {', '.join(rows)}")
            if not 2 <= self.cv <= n:
                raise ValueError(f"cv must lie between 2 and {n}, the number of rows")
            folds = [np.sort(order[k :: self.cv]) for k in range(self.cv)]
            self.models_ = [self._trained(X, y, np.setdiff1d(order, fold)) for fold in folds]
            preds = [self._predict(m, _take(X, fold)) for m, fold in zip(self.models_, folds)]
            held_out = np.concatenate(folds)
            labels = torch.arange(n) % self.cv
            self.predictor_ = CVPlus(predictor).fit(
                tree_map(lambda *parts: torch.cat(parts), *preds),
                torch.as_tensor(y[held_out]),
                folds=labels.sort().values,
            )
            return self
        if self.prefit:
            held_out, self.models_ = np.arange(n), [self.model]
        else:
            size = max(1, round(self.held_out * n))
            held_out, self.models_ = order[:size], [self._trained(X, y, order[size:])]
        self.predictor_ = predictor.fit(
            self._predict(self.models_[0], _take(X, held_out)),
            torch.as_tensor(y[held_out]),
            **{name: to_tensor(v)[held_out] for name, v in rows.items()},
        )
        return self

    def update(self, X: Any, y: Any, *, rate: float = 0.1, **rows: Any) -> Self:
        """Follow a stream: move the intervals after new rows whose targets are now known, with
        the ``update`` of the predictor. The model stays as it is.

        Args:
            X: Features of the new rows, the oldest first.
            y: Their targets.
            rate: Size of a step.
            **rows: What the call of the predictor takes for each row, as in :meth:`distribution`.
        """
        if self.cv is not None:
            raise ValueError("cv= has no threshold to move; fit with held_out= to follow a stream")
        self._fitted().update(
            self._predict(self.models_[0], X),
            to_tensor(y, torch.float64),
            rate=rate,
            **{name: to_tensor(value) for name, value in rows.items()},
        )
        return self

    def distribution(self, X: Any, **rows: Any) -> Distribution:
        """The calibrated predictive distributions of new rows.

        Args:
            X: Features.
            **rows: What the call of the predictor takes for each row: ``groups``,
                ``test_weights`` or ``x``.
        """
        predictor = self._fitted()
        preds = [self._predict(model, X) for model in self.models_]
        call = {name: to_tensor(value) for name, value in rows.items()}
        return predictor(preds if self.cv is not None else preds[0], **call)

    def predict(self, X: Any) -> np.ndarray:
        """Point predictions: the means of :meth:`distribution`."""
        return self.distribution(X).mean.numpy()

    def predict_interval(self, X: Any, **rows: Any) -> tuple[np.ndarray, np.ndarray]:
        """The conformal intervals ``(lower, upper)`` of new rows, with the arguments of
        :meth:`distribution`."""
        lower, upper = interval(self.distribution(X, **rows))
        return lower.numpy(), upper.numpy()

    def _predictor(self) -> Union[_IntervalPredictor, CTI]:
        """A copy of the predictor, or the default one."""
        if self.predictor is not None:
            return copy.deepcopy(self.predictor)
        pair = isinstance(self.model, (list, tuple)) and self.predict_fn is None
        return CQR() if pair else SplitConformal()

    def _fitted(self) -> Any:
        """The calibrated predictor."""
        if self.predictor_ is None:
            raise RuntimeError("ConformalRegressor must be fitted before use: call fit(X, y) first")
        return self.predictor_

    def _trained(self, X: Any, y: np.ndarray, idx: np.ndarray) -> Any:
        """A copy of the model (or of each of two) trained on rows ``idx``."""
        model = copy.deepcopy(self.model)
        for part in model if isinstance(model, (list, tuple)) else (model,):
            part.fit(_take(X, idx), y[idx])
        return model

    @torch.no_grad()
    def _predict(self, model: Any, X: Any) -> Union[Tensor, Distribution]:
        """The predictions of rows ``X``, on the CPU as the rows are."""
        if self.predict_fn is not None:
            pred = self.predict_fn(model, X)
        elif isinstance(model, (list, tuple)):
            level = self._predictor().alpha / 2
            values = np.stack([np.asarray(m.predict(X), dtype=np.float64) for m in model], axis=-1)
            pred = QuantileDistribution([level, 1.0 - level], torch.as_tensor(values))
        else:
            pred = model.predict(X)
        if isinstance(pred, (Distribution, Tensor)):
            return tree_map(lambda t: t.cpu() if isinstance(t, Tensor) else t, pred)
        return to_tensor(pred, torch.float64)


def _array(X: Any) -> Any:
    """``X`` if it is a data frame, an array, a tensor or a sparse matrix, else as an array."""
    return X if hasattr(X, "shape") else np.asarray(X)


def _take(X: Any, idx: np.ndarray) -> Any:
    """Rows ``idx`` of ``X``, of the same kind."""
    return X.iloc[idx] if hasattr(X, "iloc") else _array(X)[idx]
