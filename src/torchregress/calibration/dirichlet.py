"""Bin probabilities corrected with the targets of held-out rows."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor

from .._predictions import target_like
from .._rows import mark, not_fitted, records_fit, row_keys
from .._state import _Saved
from ..distributions import Histogram
from ..distributions.empirical import _one_row
from ..utils.numerics import full_precision, lbfgs, to_f64, to_tensor, traced
from ..utils.validation import refuse_missing

__all__ = ["DirichletCalibrator"]

FLOOR = 1e-4  #: masses below this are not told apart


class DirichletCalibrator(_Saved):
    r"""Corrects a histogram that takes targets of one bin for targets of another.

    A prediction with the bin masses :math:`p_1, \dots, p_K` gets

    .. math::
        p'_k \propto p_k \exp\Bigl(b_k + \sum_{j=1}^K W_{kj} \log p_j\Bigr) ,

    with :math:`b` and :math:`W` fitted to the held-out rows (Kull et al. 2019). That is Bayes'
    rule where the masses predicted for the targets of each bin follow a Dirichlet law. A bin
    takes mass from any other, however far, so a network that confuses two peaks of its
    prediction is corrected, which no map of the PIT values can do. With :math:`W = 0` only the
    frequencies of the bins change. A mass below 0.0001 counts as 0.0001.

    The fit maximizes the log-likelihood less :math:`\lambda (\lVert W - \bar w I \rVert^2 +
    \lVert b \rVert^2)`, so that bins with few targets keep their masses. The mean :math:`\bar w`
    of the diagonal of :math:`W` is free: with a large :math:`\lambda` it alone is left, which is
    temperature scaling (Guo et al. 2017) and needs few rows.

    Args:
        penalty: The :math:`\lambda`. Of several numbers, tried from the largest down, the last
            one that predicts the left-out half of the rows better than the one before. The
            halves are every other row: shuffle rows that come in some order.

    Attributes:
        weight_: The fitted :math:`W`, shape ``[K, K]``.
        bias_: The fitted :math:`b`, shape ``[K]``.
        edges_: The edges of the bins of the calibration rows.
        penalty_: The :math:`\lambda` that was taken.

    Example:
        >>> import torch
        >>> from torchregress.calibration import DirichletCalibrator
        >>> from torchregress.distributions import Histogram
        >>> _ = torch.manual_seed(0)
        >>> k = torch.randint(3, (6000,))  # the bin, taken for the next one in 3 rows of 10
        >>> seen = torch.where(torch.rand(6000) < 0.3, (k + 1) % 3, k)
        >>> edges = torch.arange(4.0)
        >>> pred = Histogram(edges, torch.eye(3)[seen] + 0.02)  # much too sure
        >>> cal = DirichletCalibrator().fit(pred, k + 0.5)
        >>> new = cal(Histogram(edges, torch.tensor([1.02, 0.02, 0.02])))
        >>> new.probs.round(decimals=2)  # the truth: 0.7, 0, 0.3
        tensor([0.7200, 0.0000, 0.2800])

    References:
        Guo, Pleiss, Sun & Weinberger (2017). On Calibration of Modern Neural Networks. *ICML*.
        https://arxiv.org/abs/1706.04599

        Kull, Perello-Nieto, Kängsepp, Silva Filho, Song & Flach (2019). Beyond temperature
        scaling: Obtaining well-calibrated multiclass probabilities with Dirichlet calibration.
        *NeurIPS*. https://arxiv.org/abs/1910.12656
    """

    def __init__(
        self, penalty: float | Sequence[float] = (1e4, 1e3, 100.0, 10.0, 1.0, 0.1)
    ) -> None:
        self.penalty = penalty
        self.weight_: Tensor | None = None
        self.bias_: Tensor | None = None
        self.edges_: Tensor | None = None
        self.penalty_: float | None = None
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    @records_fit
    def fit(
        self,
        pred: Histogram,
        y: ArrayLike,
        mask: ArrayLike | None = None,
        *,
        inlier_prob: ArrayLike | None = None,
        rows: ArrayLike | None = None,
    ) -> DirichletCalibrator:
        """Fit on the predictions and targets of held-out rows.

        Args:
            pred: Histograms with the same edges in every row.
            y: Targets in the shape of ``pred.mean``. Beyond the outer edges they count in the
                outer bins.
            mask: ``True`` for observed targets.
            inlier_prob: Probability that a label is right, a number or one per target. The
                others fall in the bins as often as all targets do.
            rows: Integer ids of the rows, for the check that conformal predictors make.
        """
        who = "DirichletCalibrator.fit"
        edges = _edges(pred, who)
        shape, device = pred.batch_shape, edges.device
        y = target_like(y, shape, device, who)
        seen = torch.ones(shape, dtype=torch.bool, device=device)
        if mask is not None:
            seen = target_like(mask, shape, device, who).to(torch.bool)
        target = to_f64(y.detach()[seen])
        if len(target) < 2 or not bool(target.isfinite().all()):
            raise ValueError(f"{who} needs at least two targets, all finite; mask missing ones")
        k = torch.searchsorted(to_f64(edges)[1:-1], target, right=True)
        probs = pred.probs.detach().expand(*shape, -1)
        refuse_missing(who, "pred", probs.sum(-1), seen)
        data = [to_f64(_logs(probs[seen])), k]
        if inlier_prob is not None:
            trust = to_tensor(inlier_prob, device=device)
            trust = (
                trust.expand(shape) if not trust.dim() else target_like(trust, shape, device, who)
            )
            trust = to_f64(trust[seen])
            if not bool(((trust >= 0) & (trust <= 1)).all()):
                raise ValueError("inlier_prob out of range")
            often = torch.bincount(k, minlength=len(edges) - 1) + 1.0
            data += [trust.log(), torch.log1p(-trust) + (often / often.sum()).log()[k]]
        choices = sorted(np.atleast_1d(self.penalty).astype(float).tolist(), reverse=True)
        if not choices or not all(c > 0 for c in choices):
            raise ValueError("penalty must be positive")
        taken, lowest = choices[0], math.inf
        if len(choices) > 1:
            halves = [[t[i::2] for t in data] for i in (0, 1)]
            for c in choices:
                left_out = sum(
                    float(_nll(_solve(a, c), *b).sum()) for a, b in (halves, halves[::-1])
                )
                if not left_out < lowest:
                    break
                taken, lowest = c, left_out
        theta = _solve(data, taken)
        self.weight_, self.bias_ = theta[:, 1:].clone(), theta[:, 0].clone()
        self.edges_, self.penalty_ = edges.detach().clone(), taken
        self._rows = row_keys(pred, y, rows)
        return self

    @full_precision
    def __call__(self, pred: Histogram) -> Histogram:
        """The histogram with its new masses."""
        if self.weight_ is None or self.bias_ is None or self.edges_ is None:
            raise not_fitted(self)
        edges = _edges(pred, "DirichletCalibrator")
        if edges.shape != self.edges_.shape or not (
            traced() or torch.equal(edges, self.edges_.to(edges))
        ):
            raise ValueError("DirichletCalibrator was fitted on histograms with other edges")
        logs = _logs(pred.probs)
        theta = torch.cat([self.bias_[:, None], self.weight_], 1).to(logs)
        out = Histogram(pred.edges, _new(theta, logs).exp(), validate_args=False)
        return cast(Histogram, mark(out, pred, self))


def _edges(pred: Any, who: str) -> Tensor:
    """``[K + 1]``: the edges that all rows of a histogram share."""
    if not isinstance(pred, Histogram):
        raise TypeError(f"{who} needs a Histogram, got {type(pred).__name__}")
    edges = _one_row(pred.edges)
    if edges is None:
        raise ValueError(f"{who} needs histograms that share their edges, and at least one row")
    return edges


def _logs(probs: Tensor) -> Tensor:
    return probs.clamp_min(FLOOR).log()


def _new(theta: Tensor, logs: Tensor) -> Tensor:
    """``[..., K]``: the logarithms of the new masses; ``theta`` holds ``[b, W]``."""
    return torch.log_softmax(logs + theta[:, 0] + logs @ theta[:, 1:].mT, -1)


def _nll(
    theta: Tensor, logs: Tensor, k: Tensor, right: Tensor | None = None, wrong: Any = None
) -> Tensor:
    out = _new(theta, logs).gather(-1, k[:, None])[:, 0]
    return -(out if right is None else torch.logaddexp(right + out, wrong))


def _solve(data: Sequence[Tensor], penalty: float) -> Tensor:
    logs = data[0]
    n, bins = logs.shape

    def loss(theta: Tensor) -> Tensor:
        size = theta.square().sum() - theta[:, 1:].trace().square() / bins
        total: Tensor = _nll(theta, *data).sum() + penalty * size
        return total / n

    start = logs.new_zeros(bins, bins + 1)
    return lbfgs(loss, start, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-9)
