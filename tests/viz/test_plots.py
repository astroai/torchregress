"""Plots of predictive distributions (Agg backend): what is drawn, not how it looks."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib.contour import ContourSet
from matplotlib.patches import StepPatch
from torch.distributions import MultivariateNormal, Normal, StudentT

from torchregress.conformal import SplitConformal
from torchregress.distributions import Empirical, interval, mixture
from torchregress.experimental.sls import SLSConformal, SLSLoss
from torchregress.joint import (
    CrossConformalRegion,
    HPDScore,
    JointConformal,
    MahalanobisScore,
    MaxResidualScore,
)
from torchregress.metrics import calibration_error
from torchregress.viz import (
    plot_calibration,
    plot_corner,
    plot_intervals,
    plot_joint_diagnostics,
    plot_pit,
    plot_uncertainty,
)
from torchregress.viz._common import ALERT
from torchregress.viz.corner import _estimate, _kde, _thresholds

F64 = torch.float64


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _rows(n: int = 400, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, generator=gen, dtype=F64)
    sd = 0.1 + x
    return x, Normal(x, sd), x + sd * torch.randn(n, generator=gen, dtype=F64)


# ── one-panel plots ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("plot", [plot_intervals, plot_pit, plot_calibration, plot_uncertainty])
def test_panels_draw_on_the_given_axes_and_leave_figures_to_the_caller(plot):
    _, pred, y = _rows()
    _, given = plt.subplots()
    assert plot(pred, y, ax=given) is given
    before = len(plt.get_fignums())
    ax = plot(pred, y)
    assert ax is not given and len(plt.get_fignums()) == before + 1  # open: nothing was shown


@pytest.mark.parametrize("plot", [plot_intervals, plot_pit, plot_calibration])
def test_panels_take_any_one_target_distribution(plot):
    _, pred, y = _rows()
    draws = Empirical(pred.sample((200,)))
    for dist in (draws, mixture([pred, StudentT(5.0, pred.mean, pred.stddev)])):
        plot(dist, y)


@pytest.mark.parametrize("plot", [plot_intervals, plot_pit, plot_calibration, plot_uncertainty])
def test_panels_take_one_prediction_for_many_targets(plot):
    y = torch.randn(300, generator=torch.Generator().manual_seed(0), dtype=F64)
    one, each = Normal(torch.zeros(1, dtype=F64), 1.0), Normal(torch.zeros(300, dtype=F64), 1.0)
    for a, b in zip(plot(one, y).lines, plot(each, y).lines, strict=True):
        np.testing.assert_allclose(a.get_xydata(), b.get_xydata())


def test_plot_intervals_separates_covered_and_missed_targets():
    x, pred, y = _rows()
    lower, upper = interval(pred, alpha=0.2)
    inside = ((y >= lower) & (y <= upper)).sum().item()
    for given in (pred, (lower, upper)):
        ax = plot_intervals(given, y, x=x, alpha=0.2)
        observed, missed = ax.collections[1:]
        assert len(observed.get_offsets()) == inside
        assert len(missed.get_offsets()) == 400 - inside
        label = ax.get_legend().get_texts()[0].get_text()
        assert label == f"80% interval (covers {inside / 400:.0%})"
    ax = plot_intervals(pred, y)  # no x: rows sorted by interval centre
    rows = np.sort(np.concatenate([c.get_offsets()[:, 0] for c in ax.collections[1:]]))
    assert np.array_equal(rows, np.arange(400))


def test_plot_intervals_names_the_level():
    x, pred, y = _rows()

    def label(p, **kwargs):
        return plot_intervals(p, y, x=x, **kwargs).get_legend().get_texts()[0].get_text()

    assert label(pred).startswith("90% interval (covers ")
    assert label(pred, alpha=0.32).startswith("68% interval (covers ")
    assert label(SplitConformal(alpha=0.05).fit(pred, y)(pred)).startswith("95% interval")
    assert label(interval(pred, alpha=0.1)).startswith("Interval (covers ")


def test_plot_pit_bars_are_the_density_of_the_pit():
    _, pred, y = _rows()
    ax = plot_pit(pred, y, bins=8)
    heights = np.array([p.get_height() for p in ax.patches])[-8:]
    assert heights.mean() == pytest.approx(1.0)
    counts = np.histogram(pred.cdf(y).numpy(), bins=8, range=(0, 1))[0]
    assert heights == pytest.approx(counts * 8 / 400)


def test_plot_calibration_curve_and_comparison():
    _, pred, y = _rows()
    narrow = Normal(pred.mean, 0.3 * pred.stddev)
    ax = plot_calibration(pred, y, label="A")
    plot_calibration(narrow, y, label="B", ax=ax)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels[0] == f"A (error {float(calibration_error(pred, y)):.3f})"
    assert labels[1].startswith("B (error ")
    diagonal, a, b = ax.lines  # the diagonal is drawn once
    level, share = b.get_data()
    k = 50
    assert share[k] == pytest.approx(float((narrow.cdf(y) <= level[k]).double().mean()))


def test_plot_uncertainty_bins_are_equal_sized_and_on_the_diagonal_when_calibrated():
    _, pred, y = _rows(n=40_000)
    ax = plot_uncertainty(pred, y, bins=5)
    spread, rmse = ax.lines[-1].get_data()
    assert len(spread) == 5 and np.all(np.diff(spread) > 0)
    assert rmse == pytest.approx(spread, rel=0.05)


# ── corner plot ───────────────────────────────────────────────────────────────


def _gaussian_draws(n: int = 20_000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, 0.7, -0.2], [0.7, 1.5, 0.3], [-0.2, 0.3, 0.8]])
    return rng.multivariate_normal([0.0, 1.0, -1.0], cov, size=n)


def _legend(fig) -> str:
    leg = fig.legends[0]
    parts = [leg.get_title().get_text(), *(t.get_text() for t in leg.get_texts())]
    return " ".join(parts).replace("\n", " ")


def _line_contours(ax) -> list:
    return [c for c in ax.collections if isinstance(c, ContourSet) and not c.filled]


def _gaussian_region(score, alpha=0.1, n=400, d=3):
    gen = torch.Generator().manual_seed(0)
    mean = torch.randn(n, d, generator=gen, dtype=F64)
    chol = torch.linalg.cholesky(torch.eye(d, dtype=F64) + 0.5 * torch.ones(d, d, dtype=F64))
    y = mean + torch.randn(n, d, generator=gen, dtype=F64) @ chol.T
    half = n // 2
    test = MultivariateNormal(mean[half:], scale_tril=chol)
    calibration = MultivariateNormal(mean[:half], scale_tril=chol)
    fitted = JointConformal(alpha, score).fit(calibration, y[:half])
    return test, fitted.region(test), y[half:]


@pytest.mark.parametrize("d", [1, 2, 3])
def test_corner_axes_titles_and_caption(d):
    fig, axes = plot_corner(_gaussian_draws(3000)[:, :d])
    assert axes.shape == (d, d)
    assert not any(axes[i, j].axison for i in range(d) for j in range(i + 1, d))
    assert all("=" in axes[i, i].get_title() for i in range(d))
    assert "median and central 68% interval" in _legend(fig)
    assert ("Contours" in _legend(fig)) is (d > 1)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_corner_legend_stays_off_the_panels(d):
    draws = _gaussian_draws(2000)[:, :d]
    fig, axes = plot_corner(draws, truth=draws[0], names=[f"t{j} [m]" for j in range(d)])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.legends[0].get_window_extent(renderer)
    for i in range(d):
        for j in range(i + 1):
            other = axes[i, j].get_tightbbox(renderer)
            assert not box.overlaps(other), (i, j)
    assert box.x1 <= fig.bbox.x1 + 1


@pytest.mark.parametrize(
    "make",
    [
        lambda loc, cov: MultivariateNormal(loc, cov),
        lambda loc, cov: MultivariateNormal(loc, cov).sample((500,)),  # [S, n, d]
        lambda loc, cov: Empirical(MultivariateNormal(loc, cov).sample((500,)), event_dims=1),
    ],
)
def test_corner_plots_the_asked_row(make):
    loc = torch.tensor([[0.0, 0.0], [10.0, -10.0]], dtype=F64)
    _, axes = plot_corner(make(loc, torch.eye(2, dtype=F64)), row=1, n_samples=500)
    lo, hi = axes[1, 0].get_xlim()
    assert lo < 10.0 < hi and lo > 0
    with pytest.raises(ValueError, match="row must be"):
        plot_corner(make(loc, torch.eye(2, dtype=F64)), row=2)


@pytest.mark.parametrize("levels", [(0.68, 0.95), (0.5, 0.9), (0.393, 0.865)])
def test_corner_contours_enclose_the_stated_mass(levels):
    draws = _gaussian_draws()
    fig, axes = plot_corner(draws, levels=levels)
    (lines,) = _line_contours(axes[1, 0])
    held = sorted(float(p.contains_points(draws[:, :2]).mean()) for p in lines.get_paths())
    assert held == pytest.approx(levels, abs=0.015)
    assert f"{100 * levels[0]:.3g}%, {100 * levels[1]:.3g}% of the draws" in _legend(fig)


def test_thresholds_hold_their_mass_of_bimodal_draws():
    rng = np.random.default_rng(6)
    a = rng.normal(size=30_000)
    b = np.where(rng.random(30_000) < 0.4, -2.0, 1.5) + 0.4 * rng.normal(size=30_000)
    _, _, at_draws = _kde(np.stack([a, b], 1), [(-4, 4), (-4, 4)], 1.0)
    for mass, level in zip((0.95, 0.68), _thresholds(at_draws, (0.68, 0.95))):
        assert float(np.mean(at_draws >= level)) == pytest.approx(mass, abs=1e-3)


def test_corner_dims_names_and_units():
    _, axes = plot_corner(_gaussian_draws(2000), dims=[2, 0], names=["a", "b", "mass [kg]"])
    assert axes.shape == (2, 2)
    assert axes[1, 0].get_xlabel() == "mass [kg]"
    assert axes[0, 0].get_title().startswith("mass = ")
    assert axes[0, 0].get_title().endswith(" kg")


def test_corner_survives_constant_and_heavy_tailed_targets():
    draws = _gaussian_draws(2000)
    draws[:, 1] = 3.0
    _, axes = plot_corner(draws)
    lo, hi = axes[1, 1].get_xlim()
    assert axes[1, 1].get_title() == "$y_{2}$ = $3$" and lo < 3.0 < hi
    cauchy = np.random.default_rng(5).standard_cauchy(size=(20_000, 2))
    _, axes = plot_corner(cauchy)
    lo, hi = axes[1, 0].get_xlim()
    assert hi - lo < 0.05 * np.ptp(cauchy[:, 0])


def test_corner_drops_non_finite_draws_with_a_warning():
    draws = _gaussian_draws(100)
    draws[:7, 0] = np.nan
    with pytest.warns(UserWarning, match="dropped 7"):
        fig, _ = plot_corner(draws)
    assert "93 draws" in _legend(fig)


def test_corner_overlays_other_predictions():
    a, b = _gaussian_draws(3000), 2.0 * _gaussian_draws(3000, seed=2)
    joint = Empirical(torch.as_tensor(b).unsqueeze(1), event_dims=1)
    fig, axes = plot_corner(a, label="Posterior", others={"Prior": b, "Prior (joint)": joint})
    text = _legend(fig)
    assert "Posterior (3,000 draws)" in text and "Prior (3,000 draws)" in text
    assert len(_line_contours(axes[1, 0])) == 3


def test_corner_mahalanobis_region_is_the_exact_ellipse():
    test, region, y = _gaussian_region(MahalanobisScore())
    fig, axes = plot_corner(test, region=region, truth=y[0])
    assert "90% conformal region (mahalanobis)" in _legend(fig)
    (ellipse,) = [ln for ln in axes[1, 0].get_lines() if len(ln.get_xdata()) == 200]
    cov = test.covariance_matrix[0, :2, :2].numpy()
    pts = np.column_stack(ellipse.get_data()) - test.mean[0, :2].numpy()
    radius = np.sqrt(np.einsum("ni,ij,nj->n", pts, np.linalg.inv(cov), pts))
    assert radius == pytest.approx(float(region.threshold[0, 0]), rel=1e-6)


def test_corner_box_and_sampled_regions():
    test, region, _ = _gaussian_region(MaxResidualScore(), alpha=[0.2, 0.1])
    fig, axes = plot_corner(test, region=region, n_samples=1000)
    assert "80% conformal region" in _legend(fig) and "90% conformal region" in _legend(fig)
    boxes = [ln for ln in axes[1, 0].get_lines() if len(ln.get_xdata()) == 5]
    upper = region.bounding_box()[1][0]  # [levels, d]
    assert [max(b.get_xdata()) for b in boxes] == pytest.approx(upper[:, 0].tolist())
    test, region, _ = _gaussian_region(HPDScore(n_samples=64), n=200)
    fig, axes = plot_corner(test, region=region, n_samples=1000)
    assert "outline of accepted draws" in _legend(fig)
    assert len(_line_contours(axes[1, 0])) == 2  # density contours and the outline


def test_corner_outlines_cross_conformal_and_frontier_regions():
    gen = torch.Generator().manual_seed(1)
    mean = torch.zeros(4, 2, dtype=F64)
    folds = [MultivariateNormal(mean + shift, torch.eye(2, dtype=F64)) for shift in (0.0, 0.2)]
    scores = [torch.rand(40, generator=gen, dtype=F64) * 3.0 for _ in folds]
    cross = CrossConformalRegion(folds[0], MahalanobisScore(), 0.2, folds, scores)
    loss = SLSLoss(n_targets=2, context_dim=2, hidden_dim=8)
    frontier = SLSConformal(loss).fit(torch.randn(60, 2), torch.randn(60, 2))(torch.randn(4, 2))
    for region in (cross, frontier):
        fig, axes = plot_corner(folds[0], region=region, row=2, n_samples=1000)
        assert "outline of accepted draws" in _legend(fig)
        assert len(_line_contours(axes[1, 0])) == 2


def test_corner_rejects_bad_inputs():
    draws = _gaussian_draws(500)
    with pytest.raises(ValueError, match="levels must be"):
        plot_corner(draws, levels=(1.5,))
    with pytest.raises(ValueError, match="names must have"):
        plot_corner(draws, names=["a"])
    with pytest.raises(ValueError, match="dims must be"):
        plot_corner(draws, dims=[0, 3])
    with pytest.raises(ValueError, match="3 targets"):
        plot_corner(draws, others={"x": np.zeros((10, 2))})
    _, region, _ = _gaussian_region(MahalanobisScore())
    with pytest.raises(ValueError, match="region must have"):
        plot_corner(draws[:, :2], region=region)


def test_title_estimates_keep_two_digits_of_the_smaller_error():
    assert _estimate(1.23456, 0.0123, 0.0456) == "$1.235^{+0.046}_{-0.012}$"
    assert _estimate(0.3, 1.0, 1.0) == "$0.3^{+1.0}_{-1.0}$"
    assert _estimate(1234.0, 56.0, 78.0) == "$1234^{+78}_{-56}$"
    assert _estimate(123456.0, 1200.0, 1500.0) == r"$(1.235^{+0.015}_{-0.012})\times 10^{5}$"
    assert _estimate(-0.001, 0.1, 0.1) == "$0.00^{+0.10}_{-0.10}$"


# ── joint diagnostics ─────────────────────────────────────────────────────────


def test_joint_diagnostics_panels():
    test, region, y = _gaussian_region(MahalanobisScore(), alpha=[0.5, 0.1])
    x = torch.randn(y.shape[0], 2, dtype=F64)
    fig, axes = plot_joint_diagnostics(test, y, x=x, region=region, n_samples=64)
    assert {"coverage", "corr_predicted", "corr_empirical", "corr_difference"} <= set(axes)
    assert {"region_coverage", "region_volume", "slab", "gap"} <= set(axes)
    assert {"pit_0", "pit_1", "pit_2", "rank_location", "rank_energy"} <= set(axes)
    labels = {line.get_label().split(" ")[0] for line in axes["coverage"].get_lines()}
    assert {"HPD", "TARP"} <= labels
    texts = " ".join(t.get_text() for ax in fig.axes for t in ax.texts)
    assert "200 rows, 3 targets, 64 draws per row" in " ".join(t.get_text() for t in fig.texts)
    assert texts  # every panel says how to read it


def test_joint_diagnostics_from_draws_show_the_worst_pits_of_many_targets():
    gen = torch.Generator().manual_seed(0)
    draws = Empirical(torch.randn(30, 60, 9, generator=gen, dtype=F64), event_dims=1)
    y = torch.randn(60, 9, generator=gen, dtype=F64)
    _, axes = plot_joint_diagnostics(draws, y, n_samples=30)
    assert sum(name.startswith("pit_") for name in axes) == 8
    labels = {line.get_label().split(" ")[0] for line in axes["coverage"].get_lines()}
    assert "TARP" in labels and "HPD" not in labels  # draws have no density


def test_joint_diagnostics_input_errors():
    test, _, y = _gaussian_region(MahalanobisScore())
    with pytest.raises(ValueError, match="target has shape"):
        plot_joint_diagnostics(test, y[:, :2])
    with pytest.raises(ValueError, match="names must have"):
        plot_joint_diagnostics(test, y, names=["a"])
    with pytest.raises(ValueError, match="at least two targets"):
        plot_joint_diagnostics(Empirical(torch.randn(40, 80, 1), event_dims=1), torch.randn(80, 1))
    with pytest.raises(TypeError):
        plot_joint_diagnostics(y, y)


def test_joint_diagnostics_seed_makes_the_figure_reproducible():
    test, region, y = _gaussian_region(MahalanobisScore(), alpha=[0.5, 0.1])

    def curves(seed: int) -> list:
        fig, axes = plot_joint_diagnostics(test, y, region=region, n_samples=32, seed=seed)
        out = [line.get_ydata().copy() for line in axes["coverage"].get_lines()]
        steps = [p for p in axes["rank_location"].patches if isinstance(p, StepPatch)]
        assert steps
        return out + [p.get_data().values for p in steps]

    torch.manual_seed(5)
    state = torch.get_rng_state()
    first = curves(3)
    assert torch.equal(torch.get_rng_state(), state)  # the caller's RNG is left alone
    torch.manual_seed(99)  # a different global state must not matter
    second = curves(3)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


@pytest.mark.parametrize("scale, inside", [(1.0, True), (0.5, False)])
def test_joint_coverage_panel_flags_an_over_confident_prediction(scale, inside):
    gen = torch.Generator().manual_seed(2)
    n, d = 800, 3
    y = torch.randn(n, d, generator=gen, dtype=F64)
    pred = MultivariateNormal(
        torch.zeros(n, d, dtype=F64), scale_tril=scale * torch.eye(d, dtype=F64)
    )
    _, axes = plot_joint_diagnostics(pred, y, n_samples=200)
    lines = {line.get_label().split(" ")[0]: line for line in axes["coverage"].get_lines()}
    for name in ("HPD", "TARP"):
        nominal, held = (np.asarray(v) for v in lines[name].get_data())
        mid = (nominal > 0.3) & (nominal < 0.7)
        assert (np.abs(held[mid] - nominal[mid]).max() < 0.08) is np.bool_(inside), name
        assert (lines[name].get_color() != ALERT) is inside, name
