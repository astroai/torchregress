r"""Scores of point predictions, ``metric(pred, y_true, *, mask=None, weights=None)``.

``pred`` is a tensor of the shape of ``y_true`` (``[N]`` and ``[N, 1]`` match, and a single
prediction counts for every row; nothing else broadcasts), or a distribution, which is scored at
the point that does best: its mean in the squared scores (:func:`mse`, :func:`rmse`, :func:`r2`)
and :func:`bias`, its median in :func:`mae`, :func:`nmad`, :func:`outlier_fraction` and
:func:`concordance_index`.

``mask`` (``True`` = scored) and ``weights`` align on the leading axes, so ``[N]`` weights apply
to ``[N, D]`` targets, and ``"mean"`` divides by the total effective weight, as in the losses. It
is NaN if nothing is scored. Every function returns a tensor.
"""

from __future__ import annotations

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Distribution

from torchregress._predictions import rows2d
from torchregress.utils.numerics import MAD_TO_SIGMA, as_float, median, row_blocks, to_tensor

from ._common import entry_weights, point_pair, reduce_scores

__all__ = [
    "bias",
    "concordance_index",
    "mae",
    "mse",
    "nmad",
    "outlier_fraction",
    "r2",
    "rmse",
    "tail_mask",
]


def _residual(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    relative: bool,
    mask: ArrayLike | None,
    middle: bool = True,
) -> Tensor:
    """``pred - y_true``, divided by ``1 + y_true`` when ``relative``."""
    pred, true = point_pair(pred, y_true, mask, middle=middle)
    return (pred - true) / (1.0 + true) if relative else pred - true


def bias(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    /,
    *,
    relative: bool = False,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> Tensor:
    r"""Mean residual :math:`\overline{\hat y - y}`.

    Args:
        pred: Point predictions, or a distribution, which is scored at its mean.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        relative: Divide the residuals by :math:`1 + y`.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.

    Example:
        >>> import torch
        >>> from torchregress.metrics import bias
        >>> bias(torch.tensor([1.0, 2.0]), torch.tensor([0.5, 1.5]))
        tensor(0.5000)
    """
    e = _residual(pred, y_true, relative, mask, middle=False)
    return reduce_scores(e, mask=mask, weights=weights)


def mse(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Mean squared error, :math:`\overline{(\hat y - y)^2}`.

    Args:
        pred: Point predictions, or a distribution, which is scored at its mean.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per target.

    Example:
        >>> import torch
        >>> from torchregress.metrics import mse
        >>> mse(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 4.0]))
        tensor(2.)
    """
    pred, true = point_pair(pred, y_true, mask)
    return reduce_scores((pred - true).square(), mask=mask, weights=weights, reduction=reduction)


def rmse(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> Tensor:
    r"""Root mean squared error, :math:`\sqrt{\overline{(\hat y - y)^2}}`.

    Several targets are pooled: this is not the mean of the per-target RMSEs.

    Args:
        pred: Point predictions, or a distribution, which is scored at its mean.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.

    Example:
        >>> import torch
        >>> from torchregress.metrics import rmse
        >>> rmse(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 5.0]))
        tensor(1.1547)
    """
    return mse(pred, y_true, mask=mask, weights=weights).sqrt()


def mae(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Mean absolute error, :math:`\overline{|\hat y - y|}`.

    Args:
        pred: Point predictions, or a distribution, which is scored at its median.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per target.

    Example:
        >>> import torch
        >>> from torchregress.metrics import mae
        >>> mae(torch.tensor([1.0, 2.0, 4.0]), torch.tensor([1.0, 3.0, 2.0]))
        tensor(1.)
    """
    pred, true = point_pair(pred, y_true, mask, middle=True)
    return reduce_scores((pred - true).abs(), mask=mask, weights=weights, reduction=reduction)


def r2(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> Tensor:
    r"""Coefficient of determination :math:`1 - \sum (y - \hat y)^2 / \sum (y - \bar y)^2`.

    Several targets average their own R² (scikit-learn's ``uniform_average``), of those with a row
    that counts. The prediction comes first, unlike in scikit-learn. A constant target gives 1 when
    it is predicted exactly and 0 otherwise.

    Args:
        pred: Point predictions, or a distribution, which is scored at its mean.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.

    Example:
        >>> import torch
        >>> from torchregress.metrics import r2
        >>> y = torch.tensor([1.0, 2.0, 3.0, 4.0])
        >>> r2(y, y), r2(torch.full((4,), 2.5), y)
        (tensor(1.), tensor(0.))
    """
    pred, true = point_pair(pred, y_true, mask)
    pred, true, w = (rows2d(t) for t in (pred, true, entry_weights(true, mask, weights)))
    count = w.sum(0)
    mean = (w * true).sum(0) / torch.where(count > 0, count, 1.0)
    residual, total = ((w * (true - at).square()).sum(0) for at in (pred, mean))
    varies = total > count * (4.0 * torch.finfo(mean.dtype).eps * mean).square()  # beyond rounding
    score = 1.0 - residual / torch.where(varies, total, 1.0)
    score = torch.where(varies, score, (residual == 0).to(score.dtype))
    return torch.where(count > 0, score, 0.0).sum() / (count > 0).sum()


def nmad(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    /,
    *,
    relative: bool = False,
    mask: ArrayLike | None = None,
) -> Tensor:
    r"""Normalised median absolute deviation of the residuals, a robust standard deviation.

    .. math:: 1.4826 \cdot \operatorname{med} |e - \operatorname{med}(e)|,\quad e = \hat y - y

    Medians average the two middle values, as in NumPy and SciPy. With ``relative=True`` it is
    the :math:`\sigma_\mathrm{NMAD}` of photometric redshifts.

    Args:
        pred: Point predictions, or a distribution, which is scored at its median.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        relative: Divide the residuals by :math:`1 + y`.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.

    Example:
        >>> import torch
        >>> from torchregress.metrics import nmad
        >>> nmad(torch.tensor([0.0, 1.0, 2.0, 30.0]), torch.zeros(4))  # unmoved by the outlier
        tensor(1.4826)
    """
    e = _residual(pred, y_true, relative, mask).reshape(-1)
    if mask is not None:
        e = e[entry_weights(as_float(y_true), mask).reshape(-1) > 0]
    return MAD_TO_SIGMA * median((e - median(e)).abs())


def outlier_fraction(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    /,
    *,
    threshold: float,
    relative: bool = False,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> Tensor:
    r"""Fraction of residuals with :math:`|\hat y - y|` above ``threshold``.

    Photometric redshifts are usually quoted with ``threshold=0.15, relative=True``.

    Args:
        pred: Point predictions, or a distribution, which is scored at its median.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        threshold: Largest residual that is not an outlier.
        relative: Divide the residuals by :math:`1 + y`.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.

    Example:
        >>> import torch
        >>> from torchregress.metrics import outlier_fraction
        >>> outlier_fraction(torch.tensor([0.0, 0.1, 2.0, 0.2]), torch.zeros(4), threshold=0.5)
        tensor(0.2500)
    """
    e = _residual(pred, y_true, relative, mask)
    return reduce_scores((e.abs() > threshold).to(e.dtype), mask=mask, weights=weights)


def tail_mask(y_true: ArrayLike, /, *, quantile: float = 0.9, tail: str = "upper") -> Tensor:
    """Rows whose target lies in a tail of the target distribution, a ``mask`` for any metric.

    Several targets ``[N, D]`` are masked each in its own tail.

    Args:
        y_true: Targets, ``[N]`` or ``[N, D]``.
        quantile: Level at which the tail begins, in ``(0, 1)``.
        tail: ``"upper"`` for the targets at or above that quantile, ``"lower"`` for those at or
            below the ``1 - quantile`` quantile, ``"both"`` for the ``1 - quantile`` share farthest
            from the median.

    Example:
        >>> import torch
        >>> from torchregress.metrics import mae, tail_mask
        >>> y = torch.arange(10.0)
        >>> pred = torch.where(y > 7, y - 2.0, y)  # wrong for the largest targets only
        >>> mae(pred, y), mae(pred, y, mask=tail_mask(y, quantile=0.8))
        (tensor(0.4000), tensor(2.))
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must lie in (0, 1), got {quantile}")
    y = as_float(y_true)
    if tail == "upper":
        return y >= torch.quantile(y, quantile, dim=0)
    if tail == "lower":
        return y <= torch.quantile(y, 1.0 - quantile, dim=0)
    if tail == "both":
        gap = (y - torch.quantile(y, 0.5, dim=0)).abs()
        return gap >= torch.quantile(gap, quantile, dim=0)
    raise ValueError(f"tail must be 'upper', 'lower' or 'both', got {tail!r}")


def concordance_index(
    pred: Distribution | ArrayLike,
    y_true: ArrayLike,
    /,
    *,
    censoring: ArrayLike | None = None,
) -> Tensor:
    r"""Harrell's concordance index: the share of comparable pairs ranked correctly.

    A pair counts when the data fix its order: row ``i`` observed, and either ``j`` observed with
    :math:`y_i < y_j` or ``j`` right-censored with :math:`y_i \le y_j`. Tied predictions
    count one half. NaN when no pair is comparable. It looks at every pair, which takes about
    a minute for 100,000 rows on a CPU.

    Args:
        pred: Point predictions, or a distribution, which is scored at its median.
        y_true: Targets, ``[N]``: times, or limits on them where censored.
        censoring: Code of each row: 0 observed, 1 right-censored (the truth is at least
            ``y_true``), -1 left-censored (at most ``y_true``). Default: all observed.

    Example:
        >>> import torch
        >>> from torchregress.metrics import concordance_index
        >>> times = torch.tensor([1.0, 2.0, 3.0, 4.0])
        >>> concordance_index(times, times, censoring=torch.tensor([0, 0, 1, 0]))
        tensor(1.)
    """
    pred, true = (t.reshape(-1) for t in point_pair(pred, y_true, middle=True))
    c = torch.zeros_like(true) if censoring is None else to_tensor(censoring).reshape(-1)
    c = c.to(true.device)
    if c.shape != true.shape:
        raise ValueError("censoring needs one code per row")
    seen = c == 0
    firsts, p_firsts = true[seen].unsqueeze(1), pred[seen].unsqueeze(1)
    counts = torch.zeros(3, dtype=torch.long, device=true.device)  # pairs right, tied and in all
    for b in row_blocks(len(firsts), len(true)):
        pairs = (seen & (firsts[b] < true)) | ((c == 1) & (firsts[b] <= true))
        right, tied = pairs & (p_firsts[b] < pred), pairs & (p_firsts[b] == pred)
        counts += torch.stack([right.sum(), tied.sum(), pairs.sum()])
    right, tied, total = counts.to(pred.dtype)
    return (right + 0.5 * tied) / total
