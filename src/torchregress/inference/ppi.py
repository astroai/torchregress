r"""Prediction-powered inference for a mean and for a quantile.

A small labelled sample carries the outcome :math:`y` and a prediction :math:`f`; a large
unlabelled one carries the prediction :math:`\tilde f` only. Averaging the predictions over the
large sample has little noise and the bias of the model; the labelled sample measures that bias:

.. math::

    \hat\theta_\lambda = \lambda\, \overline{\tilde f}
        + \overline{y - \lambda f}, \qquad
    \widehat{\operatorname{Var}} = \lambda^2\, \frac{s^2_{\tilde f}}{N}
        + \frac{s^2_{y - \lambda f}}{n}.

It is unbiased for every power :math:`\lambda`, however wrong the model. :math:`\lambda = 1` is
prediction-powered inference and :math:`\lambda = 0` ignores the predictions. The default takes
the power with the smallest variance (PPI++),

.. math::

    \hat\lambda = \frac{\widehat{\operatorname{Cov}}(y, f)}{s^2_f + (n / N)\, s^2_{\tilde f}},

which is never worse than the labelled sample alone in large samples, and also repairs
predictions on the wrong scale.

The estimates are returned as distributions that describe their uncertainty: ``interval(est,
alpha)`` covers the truth in a share :math:`1 - \alpha` of repeated experiments. They are Student
t, with the degrees of freedom of the few labels and the error of the fitted :math:`\hat\lambda`
counted as in a linear regression of :math:`y` on :math:`f`, which matters below about 30 labels.

The labelled rows must be a random part of the population, and must not have trained the model that
predicts them: without rows to spare, train one model per fold, predict each labelled row with the
model that has not seen it, and average the models for the unlabelled rows. For weights,
blocks of dependent rows, regression coefficients or any other parameter see
:class:`~torchregress.inference.EstimatingEquationPPI`.
"""

from __future__ import annotations

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import StudentT

from ..distributions._support import student_t
from ..distributions._univariate import _cdf
from ..distributions.empirical import QuantileDistribution
from ..utils.numerics import as_float, to_f64

_MAX_POINTS = 4096
# Levels at which the distribution of a quantile is stored: every half per cent, so that the
# usual intervals (50, 68, 80, 90, 95, 99 %) need no interpolation.
_LEVELS = 200


def _samples(
    y: ArrayLike, pred: ArrayLike, pred_unlabeled: ArrayLike, least: int
) -> tuple[Tensor, Tensor, Tensor]:
    """The three samples in float64, with matching columns."""
    y, pred, other = (to_f64(as_float(v).detach()) for v in (y, pred, pred_unlabeled))
    if y.dim() < 1 or y.shape != pred.shape or y.shape[1:] != other.shape[1:]:
        raise ValueError(
            "y and pred need the same shape [n] or [n, D] and pred_unlabeled [N] or [N, D], got "
            f"{tuple(y.shape)}, {tuple(pred.shape)} and {tuple(other.shape)}"
        )
    if len(y) < least or len(other) < 2:
        raise ValueError(
            f"needs at least {least} labelled and 2 unlabelled rows, got {len(y)} and {len(other)}"
        )
    if not all(bool(v.isfinite().all()) for v in (y, pred, other)):
        raise ValueError("outcomes and predictions must be finite")
    return y, pred, other


def _combine(
    n: int,
    m: int,
    means: tuple[Tensor, Tensor, Tensor],
    variances: tuple[Tensor, Tensor, Tensor],
    covariance: Tensor,
    power: float | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Estimate, standard error and degrees of freedom, from the moments of the samples."""
    var_y, var_f, var_u = variances
    var_f = torch.where(var_f > (1e-14 * means[1]).square(), var_f, 0.0)  # equal up to rounding
    gap = means[2] - means[1]
    tiny = torch.finfo(torch.float64).tiny
    if power is None:
        slope = torch.where(var_f > 0, covariance / var_f.clamp_min(tiny), 0.0)
        share = torch.where(var_f > 0, var_f / (var_f + n / m * var_u).clamp_min(tiny), 0.0)
        lam, df = share * slope, n - 2
        # The slope comes from the same rows: it costs a degree of freedom, and its error counts.
        residual = (var_y - slope * covariance).clamp_min(0.0) * (n - 1) / (n - 2)
        leverage = (share * gap).square() / ((n - 1) * var_f.clamp_min(tiny))
        labelled = residual * (1.0 / n + leverage) + (slope - lam).square() * var_f / n
    else:
        lam, df = torch.full_like(var_y, float(power)), n - 1
        labelled = (var_y - 2.0 * lam * covariance + lam.square() * var_f).clamp_min(0.0) / n
    variance = labelled + lam.square() * var_u / m
    part = labelled / variance.clamp_min(tiny)
    df = 1.0 / (part.square() / df + (1.0 - part).square() / (m - 1))  # Welch-Satterthwaite
    return means[0] + lam * gap, variance.sqrt(), df


def ppi_mean(
    y: ArrayLike, pred: ArrayLike, pred_unlabeled: ArrayLike, *, power: float | None = None
) -> StudentT:
    r"""Mean of an outcome, from a few labels and many predictions.

    Args:
        y: Outcomes of the labelled rows ``[n]``, or ``[n, D]`` for ``D`` means at once.
        pred: Predictions for the same rows, in the shape of ``y``.
        pred_unlabeled: Predictions for the unlabelled rows ``[N]`` or ``[N, D]``.
        power: Weight :math:`\lambda` of the predictions: 1 for plain prediction-powered
            inference, 0 for the labels alone. By default the one with the smallest variance.

    Returns:
        ``StudentT(df, loc=estimate, scale=standard error)``, of shape ``[]`` or ``[D]``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import interval
        >>> from torchregress.inference import ppi_mean
        >>> _ = torch.manual_seed(0)
        >>> truth = torch.randn(10_200) + 1.0
        >>> pred = 0.8 * truth + 0.5 + 0.3 * torch.randn(10_200)  # a biased model
        >>> y = truth[:200]  # only 200 rows are labelled
        >>> est = ppi_mean(y, pred[:200], pred[200:])
        >>> est.loc, est.scale, y.std() / 200**0.5  # estimate, its error, error of y.mean()
        (tensor(0.9760), tensor(0.0271), tensor(0.0675))
        >>> interval(est, alpha=0.1)
        (tensor(0.9312), tensor(1.0207))

    References:
        Angelopoulos, Bates, Fannjiang, Jordan & Zrnic (2023), "Prediction-powered inference",
        Science 382, 669, `arXiv:2301.09633 <https://arxiv.org/abs/2301.09633>`_.

        Angelopoulos, Duchi & Zrnic (2023), "PPI++: Efficient Prediction-Powered Inference",
        `arXiv:2311.01453 <https://arxiv.org/abs/2311.01453>`_.
    """
    like = as_float(y)
    y, pred, other = _samples(y, pred, pred_unlabeled, 3)
    n, m = len(y), len(other)
    means = (y.mean(0), pred.mean(0), other.mean(0))
    covariance = ((y - means[0]) * (pred - means[1])).sum(0) / (n - 1)
    variances = (y.var(0), pred.var(0), other.var(0))
    loc, scale, df = _combine(n, m, means, variances, covariance, power)
    scale = scale.to(like).clamp_min(torch.finfo(like.dtype).tiny)
    return student_t(df.to(like), loc.to(like), scale)


def ppi_quantile(
    y: ArrayLike,
    pred: ArrayLike,
    pred_unlabeled: ArrayLike,
    q: float,
    *,
    power: float | None = None,
) -> QuantileDistribution:
    r"""Quantile of an outcome, from a few labels and many predictions.

    The share of outcomes below a point :math:`u` is a mean, so :func:`ppi_mean` estimates it,
    with its standard error. The points where it is compatible with ``q`` form the interval,

    .. math::

        \Bigl\{ u : \bigl|\hat F(u) - q\bigr| \le t_{1 - \alpha / 2}\, \hat\sigma(u) \Bigr\},

    and the returned distribution holds these intervals for every :math:`\alpha`: its CDF at
    :math:`u` is that of the Student t at :math:`(\hat F(u) - q) / \hat\sigma(u)`.

    Args:
        y: Outcomes of the labelled rows ``[n]``. The normal approximation needs about ten
            of them on each side of the quantile.
        pred: Predictions for the same rows ``[n]``.
        pred_unlabeled: Predictions for the unlabelled rows ``[N]``.
        q: Level of the quantile, in ``(0, 1)``.
        power: As in :func:`ppi_mean`; by default the best one at every point.

    Returns:
        A :class:`~torchregress.distributions.QuantileDistribution`; its median is the estimate.

    Example:
        >>> import torch
        >>> from torchregress.distributions import interval
        >>> from torchregress.inference import ppi_quantile
        >>> _ = torch.manual_seed(0)
        >>> truth = torch.randn(10_200)
        >>> pred = truth + 0.3 * torch.randn(10_200)
        >>> est = ppi_quantile(truth[:200], pred[:200], pred[200:], q=0.9)  # truth: 1.28
        >>> est.icdf(torch.tensor(0.5)), interval(est, alpha=0.1)
        (tensor(1.1630), (tensor(1.0541), tensor(1.3718)))

    Reference:
        Angelopoulos, Bates, Fannjiang, Jordan & Zrnic (2023), "Prediction-powered inference",
        Science 382, 669, `arXiv:2301.09633 <https://arxiv.org/abs/2301.09633>`_.
    """
    if not 0.0 < q < 1.0:
        raise ValueError(f"q must be in (0, 1), got {q}")
    like = as_float(y)
    y, pred, other = _samples(y, pred, pred_unlabeled, 3)
    if y.dim() != 1:
        raise ValueError(f"ppi_quantile takes one outcome [n], got {tuple(y.shape)}")
    n, m = len(y), len(other)
    # The estimates only change at observed values.
    points = torch.cat([_thinned(v) for v in (y, pred, other)]).unique()

    def share(values: Tensor) -> Tensor:
        below = torch.searchsorted(values.sort().values, points, right=True)
        return below.to(torch.float64) / len(values)

    means = share(y), share(pred), share(other)
    covariance = (share(torch.maximum(y, pred)) - means[0] * means[1]) * n / (n - 1)
    variances = tuple(p * (1.0 - p) * k / (k - 1) for p, k in zip(means, (n, n, m)))
    cdf, scale, df = _combine(n, m, means, variances, covariance, power)
    # Without spread the share is exactly 0 or 1, and the limits are the right values.
    z = (cdf - q) / scale.clamp_min(torch.finfo(torch.float64).tiny)
    # Differences of shares can decrease: sorting is the monotone rearrangement.
    level = _cdf(student_t(df), z).sort().values
    levels = torch.arange(1, _LEVELS, dtype=torch.float64, device=y.device) / _LEVELS
    at = points[torch.searchsorted(level, levels).clamp_max(len(points) - 1)]
    # The CDF jumps at a point: the lowest and the highest level there say all.
    ends = torch.ones_like(at, dtype=torch.bool)
    ends[1:-1] = at[2:] != at[:-2]
    return QuantileDistribution(levels[ends].to(like), at[ends].to(like))


def _thinned(v: Tensor) -> Tensor:
    """At most ``_MAX_POINTS`` evenly spaced order statistics."""
    v = v.sort().values
    if len(v) <= _MAX_POINTS:
        return v
    return v[torch.linspace(0, len(v) - 1, _MAX_POINTS, device=v.device).round().long()]


__all__ = ["ppi_mean", "ppi_quantile"]
