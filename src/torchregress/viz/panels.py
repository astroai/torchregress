"""One-panel plots of a one-target prediction against the observed values."""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np
from matplotlib.axes import Axes
from torch import Tensor
from torch.distributions import Distribution

from torchregress.distributions import interval
from torchregress.distributions._support import with_moments
from torchregress.distributions.intervals import _level
from torchregress.metrics import calibration_error, coverage, pit
from torchregress.utils.validation import as_dist, carrier

from ._common import ALERT, BAND, GREY, MAIN, as_numpy, panel

__all__ = ["plot_calibration", "plot_intervals", "plot_pit", "plot_uncertainty"]


def plot_intervals(
    pred: Union[Distribution, tuple[Tensor, Tensor]],
    y_true: Tensor,
    *,
    x: Optional[Tensor] = None,
    alpha: Optional[float] = None,
    ax: Optional[Axes] = None,
) -> Axes:
    r"""Prediction intervals with the observed values, misses in orange.

    Args:
        pred: A one-target predictive distribution, or an interval ``(lower, upper)``.
        y_true: Observed values, one per row.
        x: Horizontal position of the rows, such as a feature (default: rows sorted by
            interval centre).
        alpha: Draws the central :math:`1 - \alpha` interval of a distribution, and names the
            level of an interval. Default: the level of a conformal output, 0.1 for any other
            distribution.
        ax: Axes to draw on (default: a new figure).

    Returns:
        The axes.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.viz import plot_intervals
        >>> _ = torch.manual_seed(0)
        >>> x = torch.linspace(0, 1, 100)
        >>> ax = plot_intervals(Normal(x, 0.1), x + 0.1 * torch.randn(100), x=x)
        >>> ax.get_legend().get_texts()[0].get_text()
        '90% interval (covers 91%)'
    """
    pred = carrier(pred)
    if isinstance(pred, Distribution):
        alpha = _level(pred, alpha, "plot_intervals", default=0.1)
        pred = interval(pred, alpha=alpha)
    name = "Interval" if alpha is None else f"{100 * (1 - alpha):.4g}% interval"
    lower, upper = pred
    covered = float(coverage((lower, upper), y_true))
    y = as_numpy(y_true).reshape(-1)
    lo, hi = (np.broadcast_to(as_numpy(v).reshape(-1), y.shape) for v in (lower, upper))
    if x is None:
        order = np.argsort(lo + hi, kind="stable")
        pos = np.empty(y.size)
        pos[order] = np.arange(y.size)
    else:
        pos = as_numpy(x).reshape(-1)
    inside = (y >= lo) & (y <= hi)
    ax = panel(ax)
    ax.vlines(pos, lo, hi, color=MAIN, alpha=0.3, lw=1.5, label=f"{name} (covers {covered:.0%})")
    ax.scatter(pos[inside], y[inside], s=9, color="#333333", lw=0, label="Observed", zorder=3)
    ax.scatter(pos[~inside], y[~inside], s=14, color=ALERT, lw=0, label="Missed", zorder=4)
    ax.set_xlabel("Row, sorted by interval centre" if x is None else "x")
    ax.set_ylabel("y")
    ax.margins(y=0.12)  # room for the legend above the data
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=3, columnspacing=1.2)
    return ax


def plot_pit(
    pred: Distribution, y_true: Tensor, *, bins: int = 20, ax: Optional[Axes] = None
) -> Axes:
    r"""Histogram of the PIT values :math:`F(y \mid x)`, flat when the prediction is calibrated.

    A U shape means too narrow, a hump too wide, a slope biased.  The band holds 95% of the bars
    of a calibrated prediction (binomial, bar by bar).

    Args:
        pred: A one-target predictive distribution with a CDF.
        y_true: Observed values, one per row.
        bins: Number of bars.
        ax: Axes to draw on (default: a new figure).

    Returns:
        The axes.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.viz import plot_pit
        >>> ax = plot_pit(Normal(torch.zeros(500), 1.0), torch.randn(500), bins=10)
        >>> ax.get_xlabel(), ax.get_ylabel()
        ('PIT', 'Density')
    """
    u = as_numpy(pit(pred, y_true)).reshape(-1)
    half = 1.96 * math.sqrt((bins - 1) / u.size)
    ax = panel(ax)
    ax.axhspan(max(1 - half, 0.0), 1 + half, color=BAND, lw=0, zorder=0)
    ax.hist(u, bins=bins, range=(0, 1), density=True, color=MAIN, edgecolor="white", lw=0.8)
    ax.axhline(1.0, color=GREY, lw=1.2, ls="--")
    ax.set_xlim(0, 1)
    ax.set_xlabel("PIT")
    ax.set_ylabel("Density")
    return ax


def plot_calibration(
    pred: Distribution,
    y_true: Tensor,
    *,
    label: str = "Prediction",
    color: str = MAIN,
    ax: Optional[Axes] = None,
) -> Axes:
    r"""Reliability curve: the share of targets below each predicted quantile against its level.

    On the diagonal the prediction is calibrated.  Below it, the predicted quantiles are too low.
    Call it again with the same ``ax`` to compare predictions.

    Args:
        pred: A one-target predictive distribution with a CDF.
        y_true: Observed values, one per row.
        label: Name of the curve; its :func:`~torchregress.metrics.calibration_error` is added.
        color: Colour of the curve.
        ax: Axes to draw on (default: a new figure).

    Returns:
        The axes.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.viz import plot_calibration
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(500)
        >>> ax = plot_calibration(Normal(torch.zeros(500), 1.0), y, label="Exact")
        >>> ax = plot_calibration(Normal(torch.zeros(500), 0.5), y, label="Narrow", ax=ax)
        >>> [t.get_text() for t in ax.get_legend().get_texts()]
        ['Exact (error 0.016)', 'Narrow (error 0.102)']
    """
    grid = np.linspace(0.0, 1.0, 201)
    u = np.sort(as_numpy(pit(pred, y_true)).reshape(-1))
    error = float(calibration_error(pred, y_true))
    first = ax is None or not ax.lines
    ax = panel(ax)
    if first:
        ax.plot([0, 1], [0, 1], color=GREY, lw=1.2, ls="--")
    share = np.searchsorted(u, grid, side="right") / u.size
    ax.plot(grid, share, color=color, lw=2, label=f"{label} (error {error:.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.set_xlabel("Quantile level")
    ax.set_ylabel("Share of targets below")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    return ax


def plot_uncertainty(
    pred: Distribution,
    y_true: Tensor,
    *,
    bins: int = 10,
    label: str = "Prediction",
    color: str = MAIN,
    ax: Optional[Axes] = None,
) -> Axes:
    """Root mean squared error against the predicted standard deviation, in bins of equal size.

    On the diagonal the predicted spread matches the errors; above it the prediction is
    over-confident.  A flat curve means that the spread does not say which rows are hard.

    Args:
        pred: A one-target predictive distribution with a mean and a standard deviation.
        y_true: Observed values, one per row.
        bins: Number of bins of the predicted standard deviation.
        label: Name of the curve.
        color: Colour of the curve.
        ax: Axes to draw on (default: a new figure).

    Returns:
        The axes.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.viz import plot_uncertainty
        >>> sd = torch.linspace(0.1, 1.0, 1000)
        >>> ax = plot_uncertainty(Normal(0.0, sd), sd * torch.randn(1000), bins=5)
        >>> len(ax.lines[-1].get_xdata())
        5
    """
    pred, y = with_moments(as_dist(pred, "plot_uncertainty")), as_numpy(y_true).reshape(-1)
    mean = np.broadcast_to(as_numpy(pred.mean).reshape(-1), y.shape)
    sd = np.broadcast_to(as_numpy(pred.stddev).reshape(-1), y.shape)
    groups = np.array_split(np.argsort(sd, kind="stable"), min(bins, y.size))
    spread = np.array([np.sqrt(np.mean(sd[g] ** 2)) for g in groups])
    rmse = np.array([np.sqrt(np.mean((y[g] - mean[g]) ** 2)) for g in groups])
    first = ax is None or not ax.lines
    ax = panel(ax)
    if first:
        ax.axline((0, 0), slope=1, color=GREY, lw=1.2, ls="--")
    ax.plot(spread, rmse, color=color, lw=2, marker="o", ms=6, mec="white", label=label)
    top = 1.05 * max(ax.dataLim.x1, ax.dataLim.y1, float(spread.max()), float(rmse.max()))
    ax.set(xlim=(0, top), ylim=(0, top))
    ax.set_xlabel("Predicted standard deviation")
    ax.set_ylabel("Root mean squared error")
    if len(ax.lines) > 2:
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    return ax
