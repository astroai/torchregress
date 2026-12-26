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

# Title and one-line reading aid of each pre-rank.
_PRERANKS = {
    "location": ("Location", "Slope: mean bias. U shape: too narrow; hump: too wide."),
    "scale": ("Scale", "Not flat: the spread of the targets around their average is off."),
    "dependence": (
        "Dependence",
        "High ranks: targets move together more than predicted; low: less.",
    ),
    "energy": ("Energy", "High ranks: observations outlying (too narrow); low: too wide."),
    "average_rank": ("Average rank", "Slope: mean bias. U shape: too narrow; hump: too wide."),
    "band_depth": (
        "Band depth",
        "Low ranks: observations outlying (too narrow); high: too wide.",
    ),
}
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
    """Bold title above an italic reading aid, both wrapped to the panel."""
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7.5, direction="out", length=3)
    width_in = ax.get_position().width * ax.figure.get_figwidth()
    aid_text = ax.text(
        0.0,
        1.03,
        textwrap.fill(aid, max(24, int(width_in * 15.5))),
        transform=ax.transAxes,
        fontsize=7.3,
        style="italic",
        color="#444444",
        va="bottom",
    )
    ax.annotate(
        textwrap.fill(title, max(20, int(width_in * 13.5))),
        xy=(0.0, 1.0),
        xycoords=aid_text,
        xytext=(0, 2),
        textcoords="offset points",
        fontsize=9.2,
        fontweight="bold",
        va="bottom",
    )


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
    outside = []
    for (name, levels), colour, line in zip(
        curves.items(), (MAIN, PALETTE[2]), ("-", "-."), strict=False
    ):
        gap = float(pit_ks(levels))
        label = f"{name} (gap {gap:.3f})"
        ax.plot(_GRID, _ecdf(as_numpy(levels)), color=colour, lw=2.0, ls=line, label=label)
        if gap > eps:
            outside.append(name)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    verdict = f"{' and '.join(outside)} outside the band" if outside else "inside the band"
    _style(
        ax,
        f"Joint coverage ({verdict})",
        "Below the diagonal: regions too small (over-confident); above: too large.",
        "Nominal mass",
        "Fraction of observations inside",
    )


def _panel_matrix(ax: Axes, m: np.ndarray, names: Sequence[str], limit: float, cmap: str) -> None:
    d = len(m)
    image = ax.imshow(m, cmap=cmap, vmin=-limit, vmax=limit, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
    ax.set_xticks(range(d), names if d <= 10 else [""] * d)
    ax.set_yticks(range(d), names if d <= 10 else [""] * d)
    for (i, j), v in np.ndenumerate(m) if d <= 8 else ():
        colour = "white" if abs(v) > 0.6 * limit else "#222222"
        size = 6.8 if d > 5 else 7.5
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=size, color=colour)


def _finish_matrix(ax: Axes, title: str, aid: str) -> None:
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
    _style(ax, f"{title} (Holm {_p(p_holm)})", aid, "Normalised rank")


def _panel_pit(ax: Axes, levels: np.ndarray, name: str, p_holm: float, eps: float) -> None:
    gap = _ecdf(levels) - _GRID
    ax.fill_between(_GRID, -eps, eps, color=BAND, lw=0)
    ax.axhline(0.0, color=GREY, lw=1.0, ls="--")
    ax.plot(_GRID, gap, color=ALERT if p_holm < 0.05 else MAIN, lw=1.8)
    limit = max(1.6 * eps, 1.15 * float(np.abs(gap).max()))
    ax.set(xlim=(0, 1), ylim=(-limit, limit))
    _style(
        ax,
        f"PIT of {name} (KS, Holm {_p(p_holm)})",
        "∩ above 0: predictive too high; ∪: too low; +/− S: too narrow; −/+ S: too wide.",
        "PIT",
    )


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
        "Region coverage by level",
        "On the diagonal: the conformal guarantee holds on these rows.",
        "Nominal coverage 1 − α",
        "Empirical coverage",
    )


def _panel_volume(ax: Axes, log_volume: np.ndarray, nominal: np.ndarray) -> None:
    finite = np.isfinite(log_volume)
    low, high = (0.0, 1.0)
    if finite.any():
        low, high = float(log_volume[finite].min()), float(log_volume[finite].max())
    pad = max(0.5 - (high - low) / 2, 1e-9)  # the panel is at least one unit wide
    bins = np.linspace(low - pad, high + pad, 35)
    for k, (v, seen) in enumerate(zip(log_volume.T, finite.T, strict=True)):
        if seen.any():
            label = f"{100 * nominal[k]:.3g}% (median {np.median(v[seen]):.2f})"
            colour = PALETTE[k % len(PALETTE)]
            ax.hist(v[seen], bins=bins, histtype="step", lw=1.6, color=colour, label=label)
    ax.set_ylim(0, 1.3 * ax.get_ylim()[1])  # room for the legend
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    unbounded = int((~finite).sum())
    _style(
        ax,
        "Region size" + (f" ({unbounded} unbounded)" if unbounded else ""),
        "Smaller is sharper at equal coverage; a long right tail: very uncertain rows.",
        "log volume of the region",
        "Rows",
    )


def _panel_slab(ax: Axes, slab: Mapping[str, Tensor], n: int, nominal: float) -> None:
    every, worst = float(slab["marginal"]), float(slab["coverage"])
    errors = 1.96 * np.array([math.sqrt(every * (1 - every) / n), float(slab["standard_error"])])
    colours = [MAIN, ALERT if worst + errors[1] < nominal else MAIN]
    ax.bar([0, 1], [every, worst], yerr=errors, color=colours, alpha=0.85, capsize=4, width=0.55)
    ax.axhline(nominal, color=GREY, ls="--", lw=1.0, label=f"Nominal {100 * nominal:.3g}%")
    share = 100 * float(slab["mass"])
    ax.set_xticks([0, 1], ["All rows\n(evaluation half)", f"Worst slab\n({share:.0f}% of rows)"])
    ax.set_ylim(0.0, 1.12)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    _style(
        ax,
        f"Worst-slab coverage (gap {every - worst:+.3f})",
        "Slab well below nominal: coverage depends on x (slab chosen on the other half).",
        ylabel="Coverage",
    )


def _panel_gap(ax: Axes, gap: Mapping[str, Tensor], nominal: float) -> None:
    bins = np.linspace(0, 1, 41)
    ax.hist(as_numpy(gap["coverage"]), bins=bins, color=MAIN, alpha=0.8, edgecolor="white", lw=0.4)
    ax.axvline(nominal, color=GREY, ls="--", lw=1.0, label=f"Nominal {100 * nominal:.3g}%")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    _style(
        ax,
        f"Conditional coverage gap {float(gap['gap']):.4f} ± {float(gap['standard_error']):.4f} "
        f"({_p(float(gap['p_value']))})",
        "Mass away from the nominal line, gap > 0: coverage varies with x.",
        "Out-of-fold P(covered | x)",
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
    max_targets: int = 6,
    seed: int = 0,
) -> tuple[Figure, dict[str, Axes]]:
    r"""Calibration of a joint prediction in one figure, read top to bottom.

    1. **Joint coverage**: the share of observations inside the regions of each nominal
       mass, by :func:`~torchregress.metrics.hpd_level` (if the prediction has a density) and
       by :func:`~torchregress.metrics.tarp_level` (balls around another row's targets),
       with a band that holds a calibrated curve with probability 95%. Next to it, the
       predicted and empirical correlations (:func:`~torchregress.metrics.dependence_error`).
    2. **Ranks of six summaries of all the targets**
       (:func:`~torchregress.metrics.multivariate_ranks`), relative to a uniform rank.
    3. **PIT of each target**, as the empirical CDF minus the uniform one, with a 95% band
       for all the targets shown: the ``max_targets`` with the smallest p-values.
    4. With ``region``: its **coverage by level** and its **log-volumes**. With ``x`` too:
       its :func:`~torchregress.metrics.worst_slab_coverage` and
       :func:`~torchregress.metrics.conditional_coverage_gap` at its highest coverage.

    P-values are adjusted for the number of panels in their row (Holm). All of it is about
    calibration on average over the rows, or over slabs of ``x``, never at one ``x``.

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
    rank_p = _holm([float(rank_pvalues(r, n_samples)) for r in ranks.values()])
    noise = np.random.default_rng(seed).random((n, d))
    pit = (as_numpy(sbc_ranks(draws, y, seed=seed + 1)) + noise) / (n_samples + 1)
    pit_p = _holm([float(kstest(column, "uniform").pvalue) for column in pit.T])
    shown = sorted(np.argsort(pit_p, kind="stable")[:max_targets].tolist())
    correlation = {k: as_numpy(v) for k, v in dependence_error(draws, y).items()}

    # Layout.
    heights = [3.6, 2.5, 2.5] + ([3.4] if region is not None else [])
    height = sum(heights) + 0.75 * len(heights) + 0.3
    fig = plt.figure(figsize=(16.0, height))
    rows = fig.add_gridspec(
        len(heights),
        1,
        height_ratios=heights,
        hspace=0.5,
        left=0.05,
        right=0.98,
        bottom=0.05,
        top=1 - 1.0 / height,
    )
    axes: dict[str, Axes] = {}

    cells = rows[0].subgridspec(1, 4, wspace=0.42)
    axes["coverage"] = fig.add_subplot(cells[0])
    _panel_levels(axes["coverage"], curves)
    difference = correlation["empirical"] - correlation["predicted"]
    limit = max(float(np.abs(difference).max()), 0.05)
    matrices = {
        "predicted": (correlation["predicted"], 1.0, "RdBu_r"),
        "empirical": (correlation["empirical"], 1.0, "RdBu_r"),
        "difference": (difference, limit, "PuOr_r"),
    }
    for cell, (key, matrix) in zip([cells[k] for k in (1, 2, 3)], matrices.items(), strict=True):
        axes[f"corr_{key}"] = fig.add_subplot(cell)
        _panel_matrix(axes[f"corr_{key}"], matrix[0], names, *matrix[1:])
    _finish_matrix(
        axes["corr_predicted"],
        "Predicted correlation",
        "Average over rows of the predictive correlation.",
    )
    _finish_matrix(
        axes["corr_empirical"],
        "Empirical correlation",
        "Correlation of the standardised residuals.",
    )
    _finish_matrix(
        axes["corr_difference"],
        f"Empirical − predicted (Frobenius {float(correlation['frobenius']):.2f})",
        "Near 0: dependence right. Marginal errors also move it: read with the PITs.",
    )

    cells = rows[1].subgridspec(1, len(ranks), wspace=0.32)
    for cell, (name, r), p in zip(cells, ranks.items(), rank_p, strict=True):
        axes[f"rank_{name}"] = fig.add_subplot(cell)
        _panel_ranks(axes[f"rank_{name}"], name, as_numpy(r), n_samples, p)
    axes["rank_location"].set_ylabel("Count / uniform", fontsize=8.5)

    cells = rows[2].subgridspec(1, max(len(shown), 4), wspace=0.32)
    for cell, j in zip(cells, shown, strict=False):
        axes[f"pit_{j}"] = fig.add_subplot(cell)
        _panel_pit(axes[f"pit_{j}"], pit[:, j], names[j], pit_p[j], _dkw(n, len(shown)))
    axes[f"pit_{shown[0]}"].set_ylabel("ECDF − uniform", fontsize=8.5)

    if region is not None:
        with seeded(seed + 2), torch.no_grad():
            covered = region.contains(y).reshape(n, -1)
            log_volume = as_numpy(region.log_volume()[0]).reshape(n, -1)
        alphas = np.atleast_1d(np.asarray(region.alpha, dtype=float))
        cells = rows[3].subgridspec(1, 4, wspace=0.42)
        axes["region_coverage"] = fig.add_subplot(cells[0])
        _panel_coverage(axes["region_coverage"], covered, 1.0 - alphas)
        axes["region_volume"] = fig.add_subplot(cells[1])
        _panel_volume(axes["region_volume"], log_volume, 1.0 - alphas)
        if x is not None:
            alpha = float(alphas.min())
            inside = covered[:, int(alphas.argmin())]
            axes["slab"] = fig.add_subplot(cells[2])
            slab = worst_slab_coverage(inside, x, seed=seed)
            _panel_slab(axes["slab"], slab, n - n // 2, 1.0 - alpha)
            axes["gap"] = fig.add_subplot(cells[3])
            gap = conditional_coverage_gap(inside, x, alpha=alpha, seed=seed)
            _panel_gap(axes["gap"], gap, 1.0 - alpha)

    pits = f"the PITs of {len(shown)} targets" + (
        f" (of {d}, those with the smallest p-values)" if len(shown) < d else ""
    )
    fig.text(
        0.05,
        1 - 0.15 / height,
        f"{n} rows, {d} targets, {n_samples} draws per row. Read top to bottom: joint calibration "
        f"and dependence, ranks of all the targets, {pits}"
        + (", regions." if region is not None else ".")
        + " Orange: a departure at the 5% level.",
        fontsize=8.5,
        color="#444444",
        va="top",
    )
    return fig, axes
