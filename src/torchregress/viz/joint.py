"""One figure with the calibration of a joint prediction.

Every number on it comes from :mod:`torchregress.metrics` or from the region; this module
only draws. Each panel carries a one-line reading aid.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from scipy.stats import kstest
from torch import Tensor
from torch.distributions import Distribution

from torchregress.distributions import Empirical
from torchregress.distributions.masking import match_target
from torchregress.joint.predictive import as_joint
from torchregress.joint.regions import JointRegion
from torchregress.metrics import (
    conditional_coverage_gap,
    coverage_by_group,
    dependence_error,
    hpd_level,
    multivariate_ranks,
    pit_ks,
    rank_pvalues,
    sbc_ranks,
    tarp_level,
    worst_slab_coverage,
)
from torchregress.utils.numerics import seeded

from ._common import ALERT, BAND, GREY, MAIN, PALETTE, as_numpy

__all__ = ["plot_joint_diagnostics"]

# Title and reading aid of the summaries that see different faults. The other two of
# ``multivariate_ranks`` see those of ``location`` and ``energy``.
_PRERANKS = {
    "location": ("Location", "Slope: off centre. U: too narrow. Hump: too wide."),
    "scale": ("Scale", "Not flat: wrong spread between the targets."),
    "dependence": ("Dependence", "Rising: targets linked more than predicted. Falling: less."),
    "energy": ("Energy", "Rising: too narrow. Falling: too wide."),
}
_COLUMNS = 4  # panels in a row
_GRID = np.linspace(0.0, 1.0, 201)


def _p(p: float) -> str:
    """``"p = 0.123"`` or ``"p < 0.001"``."""
    return "p < 0.001" if p < 1e-3 else f"p = {p:.3f}"


def _holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm's step-down p-values, valid for all the tests together."""
    p = np.asarray(p_values)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(p[order] * np.arange(p.size, 0, -1)), 1.0)
    return adjusted


def _dkw(n: int, n_curves: int = 1) -> float:
    """Half-width of the 95% band that holds ``n_curves`` empirical CDFs of ``n`` levels."""
    return math.sqrt(math.log(2.0 * n_curves / 0.05) / (2.0 * n))


def _ecdf(levels: np.ndarray) -> np.ndarray:
    """Share of ``levels`` at or below each point of the grid."""
    return np.searchsorted(np.sort(levels), _GRID, side="right") / levels.size


def _style(ax: Axes, title: str, aid: str, xlabel: str = "", ylabel: str = "") -> None:
    """Title, and under it two lines on how to read the panel."""
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8, direction="out", length=3)
    place = dict(xy=(0.0, 1.0), xycoords="axes fraction", textcoords="offset points")
    aid = textwrap.fill(aid, 38)
    ax.annotate(aid, xytext=(0, 27), fontsize=8, color="#555555", va="top", **place)
    ax.annotate(title, xytext=(0, 30), fontsize=10, fontweight="bold", va="bottom", **place)


# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------


def _panel_levels(ax: Axes, curves: Mapping[str, Tensor]) -> None:
    """Share of observations inside the regions of each nominal mass."""
    n = len(next(iter(curves.values())))
    eps = _dkw(n)
    ax.fill_between(
        _GRID,
        np.clip(_GRID - eps, 0, 1),
        np.clip(_GRID + eps, 0, 1),
        color=BAND,
        lw=0,
        label="95% band",
    )
    ax.plot([0, 1], [0, 1], color=GREY, lw=1.0, ls="--")
    for (name, levels), colour, line in zip(
        curves.items(), (MAIN, PALETTE[2]), ("-", "-."), strict=False
    ):
        gap = float(pit_ks(levels))
        colour = ALERT if gap > eps else colour
        label = f"{name} (gap {gap:.3f})"
        ax.plot(_GRID, _ecdf(as_numpy(levels)), color=colour, lw=2.0, ls=line, label=label)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.legend(fontsize=8, loc="upper left", frameon=False, borderaxespad=0.1)
    _style(
        ax,
        "Joint coverage",
        "Below the line: regions too small. Above: too large.",
        "Nominal mass",
        "Share inside",
    )


def _panel_matrix(
    ax: Axes, names: Sequence[str], m: np.ndarray, cmap: str, title: str, aid: str
) -> None:
    """Numbers between -1 and 1 for each pair of targets."""
    d = len(m)
    pairs = np.where(np.eye(d, dtype=bool), np.nan, m)
    image = ax.imshow(pairs, cmap=cmap, vmin=-1.0, vmax=1.0, interpolation="nearest")
    if d <= 8:  # with more targets, a colour bar in the place of the numbers
        for (i, j), v in np.ndenumerate(pairs):
            if i != j:
                colour = "white" if abs(v) > 0.6 else "#222222"
                text = f"{round(float(v), 2) + 0.0:.2f}"  # no "-0.00"
                size = 9 if d <= 3 else 8 if d <= 5 else 6.5
                ax.text(j, i, text, ha="center", va="center", fontsize=size, color=colour)
    else:
        ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=8)
    ax.set_xticks(range(d), names if d <= 10 else [""] * d)
    ax.set_yticks(range(d), names if d <= 10 else [""] * d)
    _style(ax, title, aid)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def _panel_ranks(ax: Axes, name: str, ranks: np.ndarray, n_draws: int, p_holm: float) -> None:
    """Counts of the ranks in bins of consecutive ranks, relative to a uniform rank."""
    values, n = n_draws + 1, ranks.size
    edges = np.arange(min(10, values) + 1) * values // min(10, values)
    share = np.diff(edges) / values
    counts = np.histogram(ranks, bins=edges - 0.5)[0] / (n * share)
    half = 1.96 * np.sqrt((1.0 - share) / (n * share))  # pointwise binomial band
    ax.stairs(1.0 + half, edges / values, baseline=1.0 - half, fill=True, color=BAND)
    ax.bar(
        edges[:-1] / values,
        counts,
        width=share,
        align="edge",
        color=ALERT if p_holm < 0.05 else MAIN,
        alpha=0.8,
        edgecolor="white",
        lw=0.6,
    )
    ax.axhline(1.0, color=GREY, lw=1.0, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, max(2.0, 1.1 * float(counts.max()))))
    title, aid = _PRERANKS[name]
    _style(ax, f"{title}, {_p(p_holm)}", aid, "Rank of the observation")


def _panel_pit(
    ax: Axes, levels: np.ndarray, name: str, p_holm: float, eps: float, *, first: bool
) -> None:
    gap = _ecdf(levels) - _GRID
    ax.fill_between(_GRID, -eps, eps, color=BAND, lw=0)
    ax.axhline(0.0, color=GREY, lw=1.0, ls="--")
    ax.plot(_GRID, gap, color=ALERT if p_holm < 0.05 else MAIN, lw=1.8)
    limit = max(1.6 * eps, 1.15 * float(np.abs(gap).max()))
    ax.set(xlim=(0, 1), ylim=(-limit, limit))
    ax.locator_params(axis="y", nbins=5)
    aid = "Hill: predicted too high. Valley: too low. Wave: wrong spread."
    _style(ax, f"PIT of {name}, {_p(p_holm)}", aid if first else "", "PIT")


def _panel_coverage(ax: Axes, covered: Tensor, nominal: np.ndarray) -> None:
    everyone = torch.zeros(len(covered))
    stats = [coverage_by_group(level, everyone) for level in covered.unbind(1)]
    share, lower, upper = (
        np.array([float(s[k]) for s in stats]) for k in ("coverage", "lower", "upper")
    )
    low = max(min(float(nominal.min()), float(lower.min())) - 0.05, 0.0)
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1.0)
    ax.errorbar(
        nominal, share, yerr=[share - lower, upper - share], fmt="o", color=MAIN, ms=5, capsize=3
    )
    ax.set(xlim=(low, 1.0), ylim=(low, 1.0), aspect="equal")
    _style(
        ax,
        "Coverage of the regions",
        "On the line: the guarantee holds on these rows.",
        "Nominal coverage",
        "Share inside",
    )


def _panel_volume(ax: Axes, log_volume: np.ndarray, nominal: np.ndarray) -> None:
    finite = np.isfinite(log_volume)
    low, high = (0.0, 1.0)
    if finite.any():
        low, high = float(log_volume[finite].min()), float(log_volume[finite].max())
    pad = max(0.5 - (high - low) / 2, 1e-9)  # the panel is at least one unit wide
    colours = [c for c in PALETTE if c != ALERT]
    bins = np.linspace(low - pad, high + pad, 35)
    for k, (v, seen) in enumerate(zip(log_volume.T, finite.T, strict=True)):
        if seen.any():
            label = f"{100 * nominal[k]:.3g}%, median {np.median(v[seen]):.2f}"
            colour = colours[k % len(colours)]
            ax.hist(v[seen], bins=bins, histtype="step", lw=1.6, color=colour, label=label)
    ax.set_ylim(0, 1.4 * ax.get_ylim()[1])  # room for the legend
    ax.legend(fontsize=8, frameon=False, loc="upper left", borderaxespad=0.1)
    unbounded = int((~finite).sum())
    _style(
        ax,
        "Size of the regions" + (f", {unbounded} unbounded" if unbounded else ""),
        "At equal coverage, smaller is better.",
        "Log volume",
        "Rows",
    )


def _panel_slab(ax: Axes, slab: Mapping[str, Tensor], n: int, nominal: float) -> None:
    every, worst = float(slab["marginal"]), float(slab["coverage"])
    errors = 1.96 * np.array([math.sqrt(every * (1 - every) / n), float(slab["standard_error"])])
    colours = [MAIN, ALERT if worst + errors[1] < nominal else MAIN]
    ax.bar([0, 1], [every, worst], yerr=errors, color=colours, alpha=0.85, capsize=4, width=0.55)
    ax.axhline(nominal, color=GREY, ls="--", lw=1.0)
    share = 100 * float(slab["mass"])
    ax.set_xticks([0, 1], ["all rows", f"worst slab\n({share:.0f}% of rows)"])
    ax.set_ylim(0.0, 1.05)
    _style(
        ax,
        "Coverage in slabs of x",
        "Worst slab far below the line: coverage depends on x.",
        ylabel="Share inside",
    )


def _panel_gap(ax: Axes, gap: Mapping[str, Tensor], nominal: float) -> None:
    p = float(gap["p_value"])
    bins = np.linspace(0, 1, 41)
    colour = ALERT if p < 0.05 else MAIN
    ax.hist(as_numpy(gap["coverage"]), bins=bins, color=colour, alpha=0.8, ec="white", lw=0.4)
    ax.axvline(nominal, color=GREY, ls="--", lw=1.0)
    ax.set_xlim(0, 1)
    _style(
        ax,
        f"Coverage given x, {_p(p)}",
        "Spread around the line: coverage depends on x.",
        "Predicted share inside",
        "Rows",
    )


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------


def _tarp(draws: Tensor, y: Tensor, seed: int) -> Tensor:
    """TARP levels in units of each target's spread, with another row's targets as reference."""
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    fixed = order == torch.arange(len(y))
    order[fixed] = (order[fixed] + 1) % len(y)  # no row is its own reference
    scale = y.std(0).clamp_min(torch.finfo(y.dtype).tiny)
    reference = (y / scale)[order.to(y.device)]
    return tarp_level(Empirical(draws / scale, event_dims=1), y / scale, reference)


def plot_joint_diagnostics(
    pred: Distribution,
    y_true: ArrayLike,
    *,
    x: ArrayLike | None = None,
    region: JointRegion | None = None,
    names: Sequence[str] | None = None,
    n_samples: int = 256,
    max_targets: int = 8,
    seed: int = 0,
) -> tuple[Figure, dict[str, Axes]]:
    r"""Calibration of a joint prediction in one figure, read top to bottom.

    1. **Joint coverage**: the share of observations inside the regions of each nominal
       mass, by :func:`~torchregress.metrics.hpd_level` (if the prediction has a density) and
       by :func:`~torchregress.metrics.tarp_level` (balls around another row's targets),
       with a band that holds a calibrated curve with probability 95%. Next to it, the
       correlations predicted on average, those of the standardised residuals, and their
       difference (:func:`~torchregress.metrics.dependence_error`), which wrong marginals
       move too.
    2. **Ranks of four summaries of all the targets**
       (:func:`~torchregress.metrics.multivariate_ranks`), relative to a uniform rank.
    3. **PIT of each target**, as the empirical CDF minus the uniform one, with a 95% band
       for all the targets shown: the ``max_targets`` with the smallest p-values.
    4. With ``region``: its **coverage** at each level and its **size**. With ``x`` too: its
       :func:`~torchregress.metrics.worst_slab_coverage`, on the half of the rows that did
       not choose the slab, and the out-of-fold coverage of
       :func:`~torchregress.metrics.conditional_coverage_gap`, both at its highest level.

    Orange marks a departure at the 5% level, with p-values adjusted for the number of
    tests of their kind (Holm). All of it is about calibration on average over the rows, or
    over slabs of ``x``, never at one ``x``.

    Args:
        pred: Distribution of ``n`` held-out rows over ``d >= 2`` targets.
        y_true: Observed targets ``[n, d]``.
        x: Features ``[n, p]`` for the panels of conditional coverage.
        region: A :class:`~torchregress.joint.JointRegion` for the same rows.
        names: Names of the targets.
        n_samples: Draws per row.
        max_targets: Largest number of PIT panels.
        seed: Seed of every random choice; the caller's random state is left as it was.

    Returns:
        The figure and its axes by name: ``"coverage"``, ``"corr_predicted"``,
        ``"corr_empirical"``, ``"corr_difference"``, ``"rank_<summary>"``, ``"pit_<j>"``,
        ``"region_coverage"``, ``"region_volume"``, ``"slab"`` and ``"gap"``.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.viz import plot_joint_diagnostics
        >>> _ = torch.manual_seed(0)
        >>> dist = MultivariateNormal(torch.zeros(300, 2), torch.eye(2))
        >>> fig, axes = plot_joint_diagnostics(dist, torch.randn(300, 2), n_samples=64)
        >>> axes["coverage"].get_xlabel()
        'Nominal mass'
    """
    joint = as_joint(pred)
    n, d = joint.batch_size, joint.event_dim
    if d < 2:
        raise ValueError("plot_joint_diagnostics needs at least two targets; use plot_pit for one")
    names = [f"$y_{{{j + 1}}}$" for j in range(d)] if names is None else list(names)
    if len(names) != d:
        raise ValueError(f"names must have {d} entries, got {len(names)}")
    with seeded(seed), torch.no_grad():
        draws = Empirical(joint.sample(torch.Size([n_samples])), event_dims=1)
    y = match_target(draws, y_true)

    # Statistics.
    curves = {"TARP": _tarp(draws.samples, y, seed + 3)}
    if joint.has_density:
        with seeded(seed + 1), torch.no_grad():
            curves = {"HPD": hpd_level(joint, y, n_samples=n_samples), **curves}
    ranks = multivariate_ranks(draws, y, seed=seed)
    ranks = {name: ranks[name] for name in _PRERANKS}
    rank_p = _holm([float(rank_pvalues(r, n_samples)) for r in ranks.values()])
    noise = np.random.default_rng(seed).random((n, d))
    pit = (as_numpy(sbc_ranks(draws, y, seed=seed + 1)) + noise) / (n_samples + 1)
    pit_p = _holm([float(kstest(column, "uniform").pvalue) for column in pit.T])
    shown = sorted(np.argsort(pit_p, kind="stable")[:max_targets].tolist())
    correlation = {k: as_numpy(v) for k, v in dependence_error(draws, y).items()}

    # Layout, in inches: every row has room for its titles above and for its labels below.
    wide, left, right, gap = 11.0, 0.7, 0.1 if d <= 8 else 0.5, 0.55
    width = (wide - left - right - (_COLUMNS - 1) * gap) / _COLUMNS
    heights = [width] + [1.6] * (1 - (-len(shown) // _COLUMNS))
    if region is not None:
        heights.append(1.8)
    top, above, below = 0.3, 0.7, 0.5
    height = top + sum(heights) + (above + below) * len(heights)
    fig = plt.figure(figsize=(wide, height))
    axes: dict[str, Axes] = {}

    def add(name: str, row: int, column: int) -> Axes:
        bottom = height - top - sum(heights[: row + 1]) - above * (row + 1) - below * row
        start = left + column * (width + gap)
        box = (start / wide, bottom / height, width / wide, heights[row] / height)
        axes[name] = fig.add_axes(box)
        return axes[name]

    _panel_levels(add("coverage", 0, 0), curves)
    predicted, observed = correlation["predicted"], correlation["empirical"]
    residual = "Of the standardised residuals."
    matrices = {
        "predicted": (predicted, "RdBu_r", "Predicted correlation", "Mean over the rows."),
        "empirical": (observed, "RdBu_r", "Observed correlation", residual),
        "difference": (observed - predicted, "PuOr_r", "Observed − predicted", "Near 0: right."),
    }
    for k, (name, matrix) in enumerate(matrices.items(), start=1):
        _panel_matrix(add(f"corr_{name}", 0, k), names, *matrix)

    for k, ((name, r), p) in enumerate(zip(ranks.items(), rank_p, strict=True)):
        _panel_ranks(add(f"rank_{name}", 1, k), name, as_numpy(r), n_samples, p)
    axes["rank_location"].set_ylabel("Count / uniform", fontsize=9)

    for k, j in enumerate(shown):
        ax = add(f"pit_{j}", 2 + k // _COLUMNS, k % _COLUMNS)
        _panel_pit(ax, pit[:, j], names[j], pit_p[j], _dkw(n, len(shown)), first=k == 0)
        if k % _COLUMNS == 0:
            ax.set_ylabel("ECDF − uniform", fontsize=9)

    if region is not None:
        last = len(heights) - 1
        with seeded(seed + 2), torch.no_grad():
            covered = region.contains(y).reshape(n, -1)
            log_volume = as_numpy(region.log_volume()[0]).reshape(n, -1)
        alphas = np.atleast_1d(np.asarray(region.alpha, dtype=float))
        _panel_coverage(add("region_coverage", last, 0), covered, 1.0 - alphas)
        _panel_volume(add("region_volume", last, 1), log_volume, 1.0 - alphas)
        if x is not None:
            alpha = float(alphas.min())
            inside = covered[:, int(alphas.argmin())]
            slab = worst_slab_coverage(inside, x, seed=seed)
            _panel_slab(add("slab", last, 2), slab, n - n // 2, 1.0 - alpha)
            gaps = conditional_coverage_gap(inside, x, alpha=alpha, seed=seed)
            _panel_gap(add("gap", last, 3), gaps, 1.0 - alpha)

    note = f" PIT of the {len(shown)} with the smallest p-values." if len(shown) < d else ""
    fig.text(
        left / wide,
        1 - 0.1 / height,
        f"{n} rows, {d} targets, {n_samples} draws per row.{note} "
        "Orange: a departure at the 5% level.",
        fontsize=9,
        color="#444444",
        va="top",
    )
    return fig, axes
