"""Corner plot of a joint prediction: 1-D marginals and 2-D highest-density contours.

Densities are Gaussian kernel estimates on a fixed grid, by FFT: ``O(n + G^2 log G)`` for ``n``
draws on a ``G x G`` grid, fast up to ``10^6`` draws.
"""

from __future__ import annotations

import math
import textwrap
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MaxNLocator, ScalarFormatter
from numpy.typing import ArrayLike
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve
from torch.distributions import Distribution

from torchregress.conformal._crossfit import n_rows, take_rows
from torchregress.distributions.pytree import _lean
from torchregress.joint.regions import JointRegion, MahalanobisScore, MaxResidualScore

from ._common import MAIN, PALETTE, as_numpy

__all__ = ["plot_corner"]

_TRUTH = "#CC3311"
_REGION = "#1a1a1a"
_HALO = [pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()]
_STYLES = ("--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 3)))
_REGION_STYLES = ((0, (6, 2, 1.5, 2)), (0, (2, 1.5)), (0, (8, 3)))

_Range = tuple[float, float]


# -- draws and densities --------------------------------------------------------------------


def _draws(obj: Any, row: int, n_samples: int, name: str) -> np.ndarray:
    """Finite draws ``[S, d]`` of one row."""
    n = n_rows(obj) if isinstance(obj, Distribution) else np.ndim(obj) == 3 and obj.shape[1]
    if n and not 0 <= row < n:
        raise ValueError(f"row must be in [0, {n}), got {row}")
    if isinstance(obj, Distribution):
        try:  # sample that row only
            obj, row = take_rows(obj, torch.tensor([row])), 0
        except TypeError:
            pass
        with torch.no_grad():
            obj = _lean(obj).sample((n_samples,)).reshape(n_samples, -1, *obj.event_shape)
    out = as_numpy(obj)
    if out.ndim == 3 or isinstance(obj, Distribution):
        out = out[:, row]
    out = out.reshape(out.shape[0], -1)
    finite = np.isfinite(out).all(axis=1)
    if not finite.all():
        warnings.warn(f"{name}: dropped {(~finite).sum()} non-finite draws", stacklevel=3)
        out = out[finite]
    if out.shape[0] < 2:
        raise ValueError(f"{name} needs at least two finite draws")
    return out


def _spread(v: np.ndarray) -> float:
    """The smaller of the standard deviation and the scaled interquartile range."""
    q25, q75 = np.quantile(v, [0.25, 0.75])
    scales = [s for s in ((q75 - q25) / 1.349, float(np.std(v))) if s > 0]
    return min(scales, default=0.0)


def _range(columns: Sequence[np.ndarray], marks: Sequence[float]) -> _Range:
    """Axis range: the central 99.6% of every column, padded, and any mark not too far away."""
    lo = min(float(np.quantile(c, 0.002)) for c in columns)
    hi = max(float(np.quantile(c, 0.998)) for c in columns)
    span = hi - lo
    if not span > 0:  # constant target
        half = max(abs(lo) * 0.05, 1e-3) if lo else 0.5
        return lo - half, lo + half
    near = [m for m in marks if lo - 2 * span <= m <= hi + 2 * span]
    lo = min([lo - 0.1 * span] + [m - 0.05 * span for m in near])
    return lo, max([hi + 0.1 * span] + [m + 0.05 * span for m in near])


def _kde(
    x: np.ndarray, ranges: Sequence[_Range], smooth: float
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    r"""Kernel density (up to a constant) of draws ``[S, d]`` of one or two targets.

    The bandwidth matrix is Scott's rule with robust scales and the Spearman correlation,
    widened by 1.3 (one target) or 1.7 (two), and never below one grid cell.  The grid reaches
    30% beyond the plotted ranges, so draws just outside still count.

    Returns the cell centres of each axis, the density on the grid and the density at the draws.
    """
    n, d = x.shape
    cells = 800 if d == 1 else 240
    lo, hi = np.array(ranges, dtype=np.float64).T
    lo, hi = lo - 0.3 * (hi - lo), hi + 0.3 * (hi - lo)
    width = (hi - lo) / cells
    pos = (x - lo) / width  # in cells
    factor = smooth * (1.3 if d == 1 else 1.7) * n ** (-1.0 / (d + 4))
    bandwidth = np.maximum([factor * _spread(pos[:, j]) for j in range(d)], 1.0)
    corr = np.eye(d)
    if d == 2:
        ranks = pos[:: max(n // 20_000, 1)].argsort(0).argsort(0)
        rho = 2.0 * math.sin(math.pi / 6.0 * np.corrcoef(ranks.T)[0, 1])
        corr[0, 1] = corr[1, 0] = np.clip(rho, -0.97, 0.97)
    half = np.minimum(np.ceil(4.0 * bandwidth), cells).astype(int)
    offsets = np.stack(np.meshgrid(*(np.arange(-h, h + 1) for h in half), indexing="ij"), -1)
    precision = np.linalg.inv(corr * np.outer(bandwidth, bandwidth))
    kernel = np.exp(-0.5 * np.einsum("...i,ij,...j", offsets, precision, offsets))
    counts, _ = np.histogramdd(pos, bins=cells, range=[(0, cells)] * d)
    density = np.clip(fftconvolve(counts, kernel / kernel.sum(), mode="same"), 0.0, None)
    at_draws = map_coordinates(density, pos.T - 0.5, order=1, mode="constant")
    return [a + (np.arange(cells) + 0.5) * w for a, w in zip(lo, width)], density, at_draws


def _thresholds(at_draws: np.ndarray, masses: Sequence[float]) -> list[float]:
    """Ascending density levels whose super-level sets hold ``masses`` of the draws."""
    levels = {float(np.quantile(at_draws, 1.0 - m, method="higher")) for m in masses}
    return sorted(t for t in levels if t > 0)


# -- drawing ----------------------------------------------------------------------------------


def _tint(color: str, white: float) -> tuple[float, ...]:
    """``color`` mixed with white (``white`` = 1 gives white)."""
    return tuple(c + (1.0 - c) * white for c in mcolors.to_rgb(color))


def _draw_pair(
    ax: Axes,
    draws: np.ndarray,
    ranges: Sequence[_Range],
    masses: Sequence[float],
    color: str,
    style: Any,
    smooth: float,
    filled: bool,
) -> None:
    """Highest-density contours of two targets; with ``filled``, also the draws outside them."""
    (gx, gy), density, at_draws = _kde(draws, ranges, smooth)
    levels = _thresholds(at_draws, masses)
    if not levels:
        return
    if filled:
        fills = [_tint(color, w) for w in np.linspace(0.8, 0.25, len(levels))]
        top = max(float(density.max()), levels[-1]) * 1.0001
        ax.contourf(gx, gy, density.T, levels=[*levels, top], colors=fills, zorder=1)
        out = draws[at_draws < levels[0]][:2500]
        ax.scatter(*out.T, s=1.6, color=color, alpha=0.45, lw=0, rasterized=True, zorder=0)
    kw: dict[str, Any] = dict(colors=[color], linestyles=[style], zorder=3)
    ax.contour(gx, gy, density.T, levels=levels, linewidths=1.2 if filled else 1.5, **kw)


class _RegionLevel:
    """One level of a conformal region at one row: its box and its outline in two targets."""

    def __init__(self, region: JointRegion, row: int, level: int, index: int) -> None:
        alpha = region.alpha if isinstance(region.alpha, (int, float)) else region.alpha[level]
        self.label = f"{100 * (1 - float(alpha)):.3g}% conformal region ({region.score.name})"
        self.style = _REGION_STYLES[index % len(_REGION_STYLES)]
        self.box: np.ndarray | None = None  # [d, 2]
        self.draws: np.ndarray | None = None
        self.ellipse: tuple[np.ndarray, np.ndarray] | None = None  # centre, image of a sphere
        score, state = region.score, region._state
        if math.isinf(float(region.threshold[row, level])):
            self.label += " (unbounded, not drawn)"
        elif isinstance(score, (MahalanobisScore, MaxResidualScore)):
            lower, upper = region.bounding_box()
            lower, upper = (b.reshape(b.shape[0], -1, b.shape[-1]) for b in (lower, upper))
            self.box = as_numpy(torch.stack([lower[row, level], upper[row, level]], -1))
            if isinstance(score, MahalanobisScore):
                mean, factor = as_numpy(state["mean"][row]), as_numpy(state["chol"][row])
                radius = (self.box[0, 1] - mean[0]) / np.linalg.norm(factor[0])
                self.ellipse = mean, factor * radius
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                draws = region.sample((4000,), level=level)[:, row]
            kept = as_numpy(draws)
            self.draws = kept[np.isfinite(kept).all(1)]
            self.box = np.stack([self.draws.min(0), self.draws.max(0)], -1)
            self.label += ", outline of accepted draws"

    def outline(self, ax: Axes, pair: list[int], ranges: Sequence[_Range]) -> None:
        """Draw the projection onto the targets ``pair``."""
        kw: dict[str, Any] = dict(color=_REGION, linestyle=self.style, linewidth=1.4, zorder=5)
        if self.draws is not None:
            (gx, gy), density, at_draws = _kde(self.draws[:, pair], ranges, 0.7)
            kw = dict(colors=[_REGION], linestyles=[self.style], linewidths=1.4, zorder=5)
            ax.contour(gx, gy, density.T, levels=_thresholds(at_draws, [0.99]), **kw)
        elif self.ellipse is not None:
            mean, factor = self.ellipse
            vectors, axes, _ = np.linalg.svd(factor[pair], full_matrices=False)
            angle = np.linspace(0.0, 2.0 * math.pi, 200)
            circle = np.stack([np.cos(angle), np.sin(angle)])
            pts = mean[pair, None] + vectors * axes @ circle
            ax.plot(*pts, **kw)
        elif self.box is not None:
            (x0, x1), (y0, y1) = self.box[pair]
            ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], **kw)


def _estimate(median: float, minus: float, plus: float) -> str:
    """``median^{+plus}_{-minus}`` in mathtext, two significant digits of the smaller error."""
    errors = [e for e in (minus, plus) if e > 0]
    if not errors:
        return f"${median:.4g}$"
    big = max(abs(median), *errors)
    power = int(math.floor(math.log10(big))) if big >= 1e4 or big < 1e-3 else 0
    scale = 10.0**power
    digits = 1 - int(math.floor(math.log10(min(errors) / scale)))
    parts = [f"{round(v / scale, digits) + 0.0:.{max(digits, 0)}f}" for v in (median, plus, minus)]
    core = "{}^{{+{}}}_{{-{}}}".format(*parts)
    return rf"$({core})\times 10^{{{power}}}$" if power else f"${core}$"


def _ticks(lo: float, hi: float) -> FixedLocator:
    """Round ticks away from both ends, so that neighbouring panels never collide."""
    ticks = MaxNLocator(4).tick_values(lo, hi)
    pad = 0.1 * (hi - lo)
    inner = ticks[(ticks >= lo + pad) & (ticks <= hi - pad)]
    return FixedLocator(inner if inner.size >= 2 else ticks[(ticks >= lo) & (ticks <= hi)])


def plot_corner(
    samples: Distribution | ArrayLike,
    *,
    row: int = 0,
    n_samples: int = 10_000,
    dims: Sequence[int] | None = None,
    names: Sequence[str] | None = None,
    truth: ArrayLike | None = None,
    label: str = "Prediction",
    others: Mapping[str, Any] | None = None,
    region: JointRegion | None = None,
    levels: Sequence[float] = (0.68, 0.95),
    smooth: float = 1.0,
) -> tuple[Figure, np.ndarray]:
    r"""Corner plot of one row of a joint prediction, or of posterior draws.

    The contour of mass :math:`m` is the level :math:`t` of a smoothed density with
    :math:`\frac1S \sum_s \mathbf 1[\hat p(y_s) \ge t] = m`, so it encloses a share :math:`m` of
    the draws.  The diagonal shows each marginal with its median and the central interval of mass
    ``levels[0]``, which is also the error in the title.  The legend states the levels: for the
    "1σ, 2σ" contours of a two-dimensional Gaussian pass ``levels=(0.393, 0.865)``.

    Args:
        samples: A distribution over a vector of targets, draws ``[S, d]``, or draws
            ``[S, n, d]`` of several rows (draws first).
        row: Row to plot.
        n_samples: Draws taken from a distribution.
        dims: Targets to show, by index (default: all).
        names: Target names; a trailing ``" [unit]"`` follows the value in the title.
        truth: True or observed values ``[d]``.
        label: Legend entry of ``samples``.
        others: Overlays ``{label: distribution or draws}``, such as a prior or a second model.
        region: A :class:`~torchregress.joint.JointRegion` whose row ``row`` is outlined: the
            exact ellipse or box of the Mahalanobis and max-residual scores, otherwise the
            outline of accepted draws.
        levels: Probability masses of the contours, in ``(0, 1)``.
        smooth: Multiplier of the kernel bandwidth.

    Returns:
        The figure and its ``[k, k]`` array of axes (upper triangle hidden).

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.viz import plot_corner
        >>> cov = torch.tensor([[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 0.5]])
        >>> dist = MultivariateNormal(torch.zeros(4, 3), cov)  # 4 rows, 3 targets
        >>> fig, axes = plot_corner(dist, row=2, truth=torch.zeros(3), names=["a", "b", "c [m]"])
        >>> axes.shape
        (3, 3)
    """
    masses = sorted(float(m) for m in levels)
    if not masses or masses[0] <= 0 or masses[-1] >= 1:
        raise ValueError(f"levels must be probability masses in (0, 1), got {tuple(levels)}")
    inputs = {label: samples, **(others or {})}
    draws = {name: _draws(obj, row, n_samples, name) for name, obj in inputs.items()}
    d = draws[label].shape[1]
    if any(x.shape[1] != d for x in draws.values()):
        raise ValueError(f"every set of draws needs {d} targets")
    all_names = [f"$y_{{{j + 1}}}$" for j in range(d)] if names is None else list(names)
    if len(all_names) != d:
        raise ValueError(f"names must have {d} entries, got {len(all_names)}")
    shown = list(range(d)) if dims is None else [int(j) for j in dims]
    if not shown or len(set(shown)) != len(shown) or not set(shown) <= set(range(d)):
        raise ValueError(f"dims must be distinct indices in [0, {d}), got {dims}")
    values = np.full(d, np.nan) if truth is None else as_numpy(truth).reshape(-1)
    regions: list[_RegionLevel] = []
    if region is not None:
        if region.predictive.event_dim != d or not 0 <= row < region.predictive.batch_size:
            raise ValueError("region must have the rows and targets of samples")
        regions = [_RegionLevel(region, row, k, i) for i, k in enumerate(range(region.n_levels))]

    k = len(shown)
    colors = dict(zip(draws, [MAIN, *PALETTE[1:], *PALETTE]))
    styles = dict(zip(draws, ["-", *_STYLES * 3]))
    boxes = [r.box for r in regions if r.box is not None]
    ranges = {
        j: _range([x[:, j] for x in draws.values()], [values[j], *(v for b in boxes for v in b[j])])
        for j in shown
    }

    # The legend sits in the empty upper triangle, with room added beside one or two panels.
    size = 2.1 if k <= 3 else 1.8 if k <= 5 else 1.5
    extra = {1: 2.9, 2: 1.3}.get(k, 0.0)
    width, height = 1.05 + extra + size * k, 1.25 + size * k
    fig, axes = plt.subplots(k, k, figsize=(width, height), squeeze=False)
    grid = dict(left=0.85 / width, right=1 - (0.2 + extra) / width, wspace=0.07, hspace=0.07)
    fig.subplots_adjust(bottom=0.8 / height, top=1 - 0.45 / height, **grid)

    tails = [0.5 * (1.0 - masses[0]), 0.5, 0.5 * (1.0 + masses[0])]
    for c, j in enumerate(shown):
        ax = axes[c, c]
        for name, x in draws.items():
            (gx,), density, _ = _kde(x[:, [j]], [ranges[j]], smooth)
            curve = density / density.max()
            ax.plot(gx, curve, color=colors[name], ls=styles[name], lw=1.5)
            if name == label:
                low, mid, high = np.quantile(x[:, j], tails)
                inner = (gx >= low) & (gx <= high)
                ax.fill_between(gx, curve, where=inner, color=_tint(MAIN, 0.45), lw=0, zorder=0)
                ax.plot([mid, mid], [0, np.interp(mid, gx, curve)], color=MAIN, lw=1.2)
                base, _, unit = all_names[j].rstrip("]").partition(" [")
                estimate = _estimate(mid, mid - low, high - mid)
                ax.set_title(f"{base} = {estimate} {unit}".rstrip(), fontsize=9, pad=4)
        for i, r in enumerate(regions):
            if r.box is not None:
                height_ = [0.04 + 0.05 * i] * 2
                ax.plot(r.box[j], height_, color=_REGION, ls=r.style, lw=1.3, marker="|", ms=6)
        ax.set_ylim(0, 1.12)
        ax.set_yticks([])
        ax.spines[["left", "right", "top"]].set_visible(False)
    for r_, i in enumerate(shown):
        for c, j in enumerate(shown):
            ax = axes[r_, c]
            if c > r_:
                ax.set_axis_off()
                continue
            ax.set_xlim(*ranges[j])
            ax.tick_params(direction="in", labelsize=7.5, length=3)
            ax.xaxis.set_major_locator(_ticks(*ranges[j]))
            ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            if c < r_:
                pair = [ranges[j], ranges[i]]
                for name, x in reversed(draws.items()):
                    args = (masses, colors[name], styles[name], smooth, name == label)
                    _draw_pair(ax, x[:, [j, i]], pair, *args)
                for region_level in regions:
                    region_level.outline(ax, [j, i], pair)
                ax.set_ylim(*ranges[i])
                ax.yaxis.set_major_locator(_ticks(*ranges[i]))
                ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
                if np.isfinite(values[i]):
                    ax.axhline(values[i], color=_TRUTH, lw=1.1, path_effects=_HALO)
                if np.isfinite(values[[i, j]]).all():
                    ax.plot(values[j], values[i], "s", color=_TRUTH, ms=5, mec="white", zorder=6)
            if np.isfinite(values[j]):
                ax.axvline(values[j], color=_TRUTH, lw=1.1, path_effects=_HALO)
            if r_ == k - 1:
                ax.set_xlabel(all_names[j], fontsize=10)
            else:
                ax.set_xticklabels([])
            if c == 0 and r_ > 0:
                ax.set_ylabel(all_names[i], fontsize=10)
            elif c < r_:
                ax.set_yticklabels([])
    fig.align_labels()

    fill = dict(facecolor=_tint(MAIN, 0.45), edgecolor=MAIN, linewidth=1.2)
    handles: list[Any] = [Patch(label=f"{label} ({draws[label].shape[0]:,} draws)", **fill)]
    for name, x in list(draws.items())[1:]:
        line = dict(color=colors[name], linestyle=styles[name], linewidth=1.5)
        handles.append(Line2D([], [], label=f"{name} ({x.shape[0]:,} draws)", **line))
    if truth is not None:
        handles.append(
            Line2D([], [], color=_TRUTH, marker="s", ms=5, mec="white", label="True value")
        )
    for r in regions:
        handles.append(Line2D([], [], color=_REGION, linestyle=r.style, label=r.label))
    held = ", ".join(f"{100 * m:.3g}%" for m in masses)
    notes = [f"Diagonal: median and central {100 * masses[0]:.3g}% interval"]
    if k > 1:
        notes.insert(0, f"Contours: highest-density regions holding {held} of the draws")
    legend = fig.legend(
        handles=handles,
        title="\n".join(textwrap.fill(note, 44) for note in notes),
        loc="upper right",
        bbox_to_anchor=(1 - 0.1 / width, 1 - 0.4 / height),
        fontsize=8,
        title_fontsize=8,
        alignment="left",
        frameon=False,
    )
    legend.get_title().set_color("#333333")
    return fig, axes
