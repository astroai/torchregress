"""Draw the pictures whose code is not on the page: home, concepts and math.

    pixi run python tools/draw_pictures.py                     # all of them
    pixi run python tools/draw_pictures.py home/table concepts/sharpness

The small ones on the cards of the home page have no background, and colours that show on light and
on dark pages. The files are committed in ``docs/assets/``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable

import torch
from matplotlib.ticker import PercentFormatter
from render_figures import DOCS, STYLE, plt, save
from torch.distributions import (
    Beta,
    Distribution,
    Gamma,
    LogNormal,
    MultivariateNormal,
    Normal,
    Poisson,
    StudentT,
)

import torchregress as tr
from torchregress.distributions import cdf, censor, convolve, interval, mixture, quantile

TEAL, NAVY, ORANGE, GREY = "#0f9d8f", "#14345c", "#e07a2e", "#7d8b99"
FILL = {"alpha": 0.45, "lw": 0}


def density(law: Distribution, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The density as the slope of the CDF, so that a point mass is a spike."""
    return (y[1:] + y[:-1]) / 2, cdf(law, y).diff() / y.diff()


def card() -> tuple[plt.Figure, plt.Axes]:
    """An empty picture for a card of the home page."""
    fig, ax = plt.subplots(figsize=(3.3, 1.5))
    ax.set_position((0, 0, 1, 1))
    ax.axis("off")
    ax.margins(0.03, 0.06)
    return fig, ax


def predict() -> plt.Figure:
    """A curve, its bands, and the law at three inputs."""

    def law(x: torch.Tensor) -> Normal:
        return Normal(torch.sin(0.75 * x) + 0.12 * x, 0.12 + 0.05 * x)

    fig, ax = card()
    x, at = torch.linspace(0, 10, 80), 10 * torch.rand(100)
    for alpha in (0.1, 0.5):
        ax.fill_between(x, *interval(law(x), alpha=alpha), color=TEAL, alpha=0.2, lw=0)
    ax.plot(x, law(x).mean, color=TEAL, lw=2)
    ax.scatter(at, law(at).sample(), s=5, color=GREY, lw=0)
    for x0 in torch.tensor([2.0, 5.2, 8.4]):
        y = law(x0).mean + law(x0).stddev * torch.linspace(-3, 3, 60)
        ax.fill_betweenx(y, x0, x0 + 0.55 * law(x0).log_prob(y).exp(), color=ORANGE, **FILL)
        ax.plot([x0, x0], [y[0], y[-1]], color=ORANGE, lw=1.2)
    return fig


def intervals() -> plt.Figure:
    """Calibrated intervals of new rows, and those that miss."""

    def law(n: int) -> Normal:
        mean = torch.linspace(-1.2, 1.2, n) + 0.25 * torch.randn(n)
        return Normal(mean, 0.25 + 0.35 * torch.rand(n))

    fig, ax = card()
    old, new = law(400), law(30)
    out = tr.SplitConformal(alpha=0.1).fit(old, old.sample())(new)
    y, (low, high) = new.sample(), interval(out)
    color = [TEAL if hit else ORANGE for hit in (low <= y) & (y <= high)]
    ax.vlines(range(30), low, high, color=TEAL, alpha=0.45, lw=4)
    ax.scatter(range(30), y, s=13, color=color, zorder=3)
    return fig


def difficult() -> plt.Figure:
    """Labels with error bars, wrong labels, and the line that follows the good ones."""
    fig, ax = card()
    x, error = torch.linspace(0.3, 9.7, 26), 0.15 + 0.5 * torch.rand(26)
    y = 0.42 * x + error * torch.randn(26)
    ax.errorbar(x, y, error, fmt="o", ms=3.2, color=GREY, elinewidth=1)
    bad, height = 5.5 + 4 * torch.rand(7), 0.2 + 0.5 * torch.rand(7)
    ax.scatter(bad, height, s=16, color=ORANGE, marker="X", lw=0)
    ax.plot([0, 10], [0, 4.2], color=TEAL, lw=2.4)
    return fig


def several() -> plt.Figure:
    """Two linked targets, and the law of each alone."""
    fig, ax = card()
    law = MultivariateNormal(torch.zeros(2), torch.tensor([[1.0, 0.55], [0.55, 0.5]]))
    turn = torch.linspace(0, 2 * torch.pi, 80)
    circle = law.scale_tril @ torch.stack([turn.cos(), turn.sin()])
    for radius in (2.45, 1.55, 0.8):
        ax.fill(*(radius * circle), color=TEAL, alpha=0.2, lw=0)
    ax.scatter(*law.sample((90,)).T, s=5, color=GREY, lw=0)
    y = torch.linspace(-2.9, 2.9, 60)
    p = Normal(0.0, 1.0).log_prob(y).exp()
    ax.fill_between(y, 2.05, 2.05 + 1.6 * p, color=ORANGE, **FILL)
    ax.fill_betweenx(y * 0.5**0.5, 3.3, 3.3 + 2.4 * p, color=ORANGE, **FILL)
    return fig


def compose() -> plt.Figure:
    """Two models and a known error make the reading of an instrument with a limit."""
    fig, ax = card()
    p, q, noise = Normal(-0.8, 0.35), Normal(0.9, 0.3), Normal(0.0, 0.45)
    reading = censor(convolve(mixture([p, q]), noise), low=-0.9)
    y = torch.linspace(-2.6, 2.6, 131)
    for i, (laws, color) in enumerate([((p, q), TEAL), ((noise,), GREY), ((reading,), ORANGE)]):
        for law in laws:
            at, height = density(law, y)
            height = (0.75 * height / len(laws) ** 0.5).clamp(max=1.15)
            ax.fill_between(at + 6.4 * i, height, color=color, **FILL)
            ax.plot(at + 6.4 * i, height, color=color, lw=1.8)
    for x, sign in ((3.2, "+"), (9.6, "=")):
        ax.text(x, 0.38, sign, fontsize=20, color=GREY, ha="center", va="center")
    return fig


def table() -> plt.Figure:
    """The rows of a table, and one law for each."""
    fig, ax = card()
    y = torch.linspace(0, 1, 80)
    for row in torch.arange(6) + 0.08:
        for column in range(5):
            shade = 0.12 + 0.5 * torch.rand(()).item()
            ax.barh(row, 0.9, 0.8, column, align="edge", color=GREY, alpha=shade)
        two = [Normal(0.2 + 0.6 * torch.rand(()), 0.05 + 0.08 * torch.rand(())) for _ in "ab"]
        at, height = density(mixture(two), y)
        ax.fill_between(7.5 + 5.5 * at, row, row + 0.95 * height / height.max(), color=TEAL, **FILL)
        ax.plot(7.5 + 5.5 * at, row + 0.95 * height / height.max(), color=TEAL, lw=1.4)
    arrow = {"arrowstyle": "-|>", "color": GREY, "lw": 1.6}
    ax.annotate("", (7.0, 3), (5.4, 3), arrowprops=arrow)
    return fig


def reading() -> plt.Figure:
    """What the functions read off one predicted law."""
    pred = mixture([Normal(2.0, 0.7), Normal(4.2, 1.2)], logits=torch.tensor([0.4, -0.4]))
    mean, top, (low, high) = pred.mean, quantile(pred, 0.9), interval(pred, alpha=0.1)
    y = torch.linspace(-0.5, 8.5, 400)
    p, area = pred.log_prob(y).exp(), y <= 1.5
    fig, ax = plt.subplots(figsize=(8.5, 2.9), layout="constrained")
    ax.plot(y, p, color="C1", lw=2)
    ax.fill_between(y[area], p[area], color="C2", alpha=0.4, lw=0)
    for at, color, style in ((mean, "C1", "--"), (top, "C3", "-")):
        ax.vlines(at, 0, pred.log_prob(at).exp(), color=color, ls=style, lw=1.6)
    ax.plot([low, high], [-0.035, -0.035], color="C0", lw=6, solid_capstyle="butt")
    ax.plot(pred.sample((60,)), torch.full((60,), -0.09), "|", color="C1", ms=9, alpha=0.6)
    line = {"arrowstyle": "-", "color": "0.5", "lw": 0.8}
    for text, at, place in (
        ("cdf(pred, 1.5)\nthe area below a limit", (1.1, 0.12), (-0.5, 0.28)),
        ("pred.mean", (mean, 0.24), (3.5, 0.34)),
        ("quantile(pred, 0.9)", (top, 0.05), (5.4, 0.2)),
    ):
        ax.annotate(text, at, place, arrowprops=line)
    ax.text(high + 0.15, -0.035, "interval(pred, alpha=0.1)", va="center")
    ax.text(6.5, -0.09, "pred.sample((60,))", va="center")
    ax.set(xlim=(-0.5, 8.5), ylim=(-0.12, 0.42), xticks=range(9), yticks=[])
    ax.spines[["left", "bottom"]].set_visible(False)
    return fig


def kinds() -> plt.Figure:
    """Curves that fit the same rows: they agree where there are data, and part elsewhere."""

    def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * ((a[:, None] - b) / 0.8) ** 2)

    x = torch.cat([2.8 * torch.rand(110) - 3.4, 0.8 * torch.rand(40) + 1.8]).double()
    y = torch.sin(1.6 * x) + 0.3 * torch.randn_like(x)
    grid = torch.linspace(-3.6, 3.6, 200).double()
    gain = torch.linalg.solve(kernel(x, x) + 0.09 * torch.eye(150), kernel(x, grid)).T
    cov = kernel(grid, grid) - gain @ kernel(x, grid) + 1e-6 * torch.eye(200)
    curves = MultivariateNormal(gain @ y, cov).sample((12,))

    fig, ax = plt.subplots(figsize=(8.5, 3), layout="constrained")
    ax.plot(grid, curves.T, color="C0", lw=1, alpha=0.8)
    ax.scatter(x, y, s=8, c="C1", zorder=3)
    at = int((grid - 0.55).abs().argmin())
    ends = curves[:, at].aminmax()
    for x0, low, high in ((-3.62, -0.1, 1.05), (0.55, ends.min, ends.max)):
        ax.annotate("", (x0, low), (x0, high), arrowprops={"arrowstyle": "<->", "color": "C2"})
    ax.text(-3.55, -1.6, "noise: targets vary\nat the same x", color="C2")
    ax.text(0.7, -1.6, "ignorance: the curves\ndisagree without data", color="C2")
    ax.set(xlim=(-3.75, 3.6), ylim=(-2.3, 2.3), xlabel="x", ylabel="y")
    return fig


def sharpness() -> plt.Figure:
    """Three models of the same rows: only one is both calibrated and sharp."""
    x = torch.randn(20_000)
    x[:40] = x[:40].sort().values
    y, one = x + 0.5 * torch.randn_like(x), torch.ones_like(x)
    models = {
        "calibrated and sharp": Normal(x, 0.5 * one),
        "calibrated, not sharp": Normal(0 * one, 1.25**0.5 * one),
        "sharp, not calibrated": Normal(x, 0.2 * one),
    }
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.8), sharey=True, layout="constrained")
    for ax, (name, pred) in zip(axes, models.items()):
        low, high = (b[:40] for b in interval(pred, alpha=0.1))
        color = ["C1" if hit else "C2" for hit in (low <= y[:40]) & (y[:40] <= high)]
        ax.vlines(range(40), low, high, color="C0", alpha=0.45, lw=3.2)
        ax.scatter(range(40), y[:40], s=11, c=color, zorder=3)
        inside, score = tr.coverage(pred, y, alpha=0.1), tr.crps(pred, y)
        ax.set_title(f"{name}\n90% intervals hold {inside:.0%}, CRPS {score:.2f}", fontsize=10)
        ax.set(xticks=[], xlabel="new rows")
    axes[0].set_ylabel("target")
    return fig


def panels(n: int, height: float = 2.7, **kwargs: bool) -> tuple[plt.Figure, list[plt.Axes]]:
    """A row of panels, as wide as the text."""
    fig, axes = plt.subplots(1, n, figsize=(8.5, height), layout="constrained", **kwargs)
    return fig, list(axes)


def families() -> plt.Figure:
    """One density for each kind of noise."""
    y = torch.linspace(-4, 6, 400)
    laws = {
        "Gaussian": Normal(1.0, 1.0),
        "Student-t": StudentT(2.0, 1.0, 1.0),
        "mixture": mixture([Normal(-0.8, 0.5), Normal(2.6, 0.9)]),
        "log-normal": LogNormal(0.4, 0.7),
    }
    fig, axes = panels(5, 1.9)
    for ax, (name, law) in zip(axes, laws.items()):
        at, height = density(law, y)
        ax.plot(at, height, color="C0", lw=2)
        ax.fill_between(at, height, color="C0", alpha=0.25, lw=0)
        ax.set_title(name, fontsize=10)
    count = torch.arange(9.0)
    axes[4].bar(count, Poisson(2.5).log_prob(count).exp(), color="C0", alpha=0.6)
    axes[4].set_title("Poisson", fontsize=10)
    for ax in axes:
        ax.set(xticks=[], yticks=[], ylim=(0, None))
        ax.spines["left"].set_visible(False)
    return fig


def scores() -> plt.Figure:
    """The CRPS as an area, and what two scores charge for an outcome far away."""
    law, y, z = Normal(0.0, 1.0), 0.9, torch.linspace(-3, 3.5, 400)
    fig, (left, right) = panels(2)
    step, below = (z >= y).float(), z < y
    left.plot(z, law.cdf(z), color="C1", lw=2, label="F, the predicted CDF")
    left.plot(z, step, color="C2", lw=2, label="the outcome as a step")
    for part in (below, ~below):
        area = (law.cdf(z) - step).square()[part]
        left.fill_between(z[part], area, color="C0", alpha=0.35, lw=0)
    left.text(0.05, 0.09, "CRPS", color="C0", weight="bold")
    left.set(xlabel="z", yticks=[0, 0.5, 1], xlim=(-3, 3.5))
    left.legend(loc="upper left", frameon=False, fontsize=9)
    far = torch.linspace(-5, 5, 200)
    nll, crps = (f(law, far, reduction="none") for f in (tr.nll, tr.crps))
    right.plot(far, nll, color="C2", lw=2, label="log score")
    right.plot(far, crps, color="C0", lw=2, label="CRPS")
    right.set(xlabel="outcome, for the forecast N(0, 1)", ylabel="penalty", ylim=(0, 9))
    right.legend(frameon=False)
    return fig


def quantiles() -> plt.Figure:
    """Pinball and expectile losses, and what they find in a skewed law."""
    r, levels = torch.linspace(-2, 2, 201), (0.1, 0.5, 0.9)
    colors = dict(zip(levels, ("C2", "C1", "C0")))
    fig, axes = panels(3)
    for tau, color in colors.items():
        side = (tau - (r < 0).float()).abs()
        axes[0].plot(r, side * r.abs(), color=color, lw=2, label=rf"$\tau$ = {tau}")
        axes[1].plot(r, side * r.square(), color=color, lw=2)
    axes[0].set(title="pinball loss", xlabel=r"$r = y - q$", ylim=(0, 1.9))
    axes[1].set(title="expectile loss", xlabel=r"$r = y - e$", ylim=(0, 1.9))
    axes[0].legend(frameon=False, loc="upper center")
    law, draws = LogNormal(0.0, 0.7), LogNormal(0.0, 0.7).sample((100_000,))
    y = torch.linspace(0.01, 5, 300)
    axes[2].fill_between(y, law.log_prob(y).exp(), color="0.88", lw=0)
    for tau, color in colors.items():
        e = draws.mean()
        for _ in range(50):  # the weighted mean that defines an expectile
            w = (tau - (draws < e).float()).abs()
            e = (w * draws).sum() / w.sum()
        axes[2].axvline(quantile(law, tau), color=color, lw=2)
        axes[2].axvline(e, color=color, lw=2, ls=":")
    axes[2].set(title="quantiles, expectiles (dotted)", xlabel="y", yticks=[], ylim=(0, None))
    return fig


def robust() -> plt.Figure:
    """What a residual costs, and how much it pulls."""
    c = {"Huber": 1.345, "Cauchy": 1.686, "Tukey": 4.685}
    losses = {
        "squared error": tr.losses.WeightedMSELoss(reduction="none"),
        "Huber": tr.losses.WeightedHuberLoss(delta=c["Huber"], reduction="none"),
        "Cauchy": tr.losses.RobustLoss(alpha=0.0, scale=c["Cauchy"], reduction="none"),
        "Tukey": tr.losses.TukeyBiweightLoss(c=c["Tukey"], reduction="none"),
    }
    fig, (left, right) = panels(2)
    for (name, loss), color in zip(losses.items(), ("0.6", "C1", "C2", "C0")):
        r = torch.linspace(-8, 8, 401).requires_grad_()
        rho = loss(torch.zeros_like(r), r)
        psi = torch.autograd.grad(rho.sum(), r)[0]
        slope = (psi[201] / r[201]).item()  # so that all start as r**2 / 2
        left.plot(r.detach(), rho.detach() / slope, color=color, lw=2, label=name)
        right.plot(r.detach(), psi / slope, color=color, lw=2)
    left.set(title=r"$\rho(r)$: the cost", xlabel="residual r", ylim=(0, 9))
    right.set(title=r"$\psi(r)$: the pull on the fit", xlabel="residual r", ylim=(-3.2, 3.2))
    left.legend(frameon=False, fontsize=9)
    return fig


def split() -> plt.Figure:
    """The threshold, the intervals that it gives, and how far their coverage varies."""
    x, new = 6 * torch.rand(60), 6 * torch.rand(60)
    y, y_new = (torch.sin(v) + 0.3 * torch.randn(60) for v in (x, new))
    q = tr.conformal.finite_sample_quantile((y - torch.sin(x)).abs(), alpha=0.1)
    fig, axes = panels(3)
    size = (y - torch.sin(x)).abs().sort().values
    axes[0].bar(range(60), size, width=1, color=["C0" if v <= q else "C2" for v in size])
    axes[0].axhline(q, color="C1", ls="--")
    axes[0].text(0, q + 0.02, r"$\hat q$, the 55th of 60", color="C1")
    axes[0].set(title="scores of the calibration rows", xticks=[], xlabel="sorted")
    grid = torch.linspace(0, 6, 100)
    axes[1].fill_between(grid, grid.sin() - q, grid.sin() + q, color="C0", alpha=0.3, lw=0)
    axes[1].plot(grid, grid.sin(), color="C0", lw=2)
    hit = (y_new - torch.sin(new)).abs() <= q
    axes[1].scatter(new, y_new, s=9, c=["C1" if h else "C2" for h in hit])
    axes[1].set(title=r"new rows: $\hat y(x) \pm \hat q$", xlabel="x", yticks=[])
    share = torch.linspace(0.75, 1, 400)
    for n, color in ((60, "C2"), (250, "C1"), (1000, "C0")):
        k = math.ceil(0.9 * (n + 1))
        height = Beta(float(k), float(n + 1 - k)).log_prob(share.clamp(max=0.9999)).exp()
        axes[2].plot(share, height, color=color, lw=2, label=f"n = {n}")
    axes[2].set(title="coverage of one calibration set", yticks=[], ylim=(0, None))
    axes[2].xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[2].legend(frameon=False, fontsize=9)
    return fig


def copula() -> plt.Figure:
    """The same dependence under other marginals."""
    corr = torch.tensor([[1.0, 0.85], [0.85, 1.0]])
    z = MultivariateNormal(torch.zeros(2), corr).sample((700,))
    u = Normal(0.0, 1.0).cdf(z)
    y = torch.stack([quantile(Gamma(2.0, 1.0), v) for v in u[:, 0]]), 1 - (1 - u[:, 1]) ** 0.4
    fig, axes = panels(3)
    for ax, (a, b), title in zip(
        axes,
        ((z[:, 0], z[:, 1]), (u[:, 0], u[:, 1]), y),
        ("normal scores: the link", "their levels", "targets: any marginals"),
    ):
        ax.scatter(a, b, s=5, c="C0", alpha=0.6, lw=0)
        ax.set(title=title, xticks=[], yticks=[])
    for ax, name in zip(axes, ("z", "u", "y")):
        ax.set(xlabel=rf"${name}_1$", ylabel=rf"${name}_2$")
    return fig


def conditional() -> plt.Figure:
    """Three joint laws, and the law of the second target once the first is known."""
    corr, known = torch.tensor([[1.0, 0.8], [0.8, 1.0]]), 1.3
    apart = MultivariateNormal(torch.tensor([[-1.2, 0.9], [1.2, -0.6]]), 0.45 * corr)
    root = torch.linalg.cholesky(corr)[None]
    student_t = tr.distributions.StudentTMixture(
        torch.zeros(1), torch.zeros(1, 2), scale_tril=root, df=3.0
    )
    laws = {
        "Gaussian": MultivariateNormal(torch.zeros(2), corr),
        "Student-t": student_t,
        "mixture": mixture(apart, dim=0),
    }
    line = torch.linspace(-3.4, 3.4, 141)
    grid = torch.cartesian_prod(line, line)
    fig, axes = panels(3, sharex=True, sharey=True)
    for ax, (title, law) in zip(axes, laws.items()):
        height = law.log_prob(grid).exp().reshape(141, 141).T
        steps = height.max() * torch.tensor([0.03, 0.15, 0.4, 0.7, 1.0])
        for low in steps[:-1]:
            ax.contourf(line, line, height, (low, steps[-1]), colors="C0", alpha=0.18)
        ax.axvline(known, color="C2", lw=1)
        for part, at, color in (
            (tr.distributions.marginal(law, [1]), -3.4, "C1"),
            (tr.distributions.condition(law, 0, known), known, "C2"),
        ):
            tall = 1.6 * part.log_prob(line[:, None]).exp()
            ax.fill_betweenx(line, at, at + tall, color=color, alpha=0.35, lw=0)
            ax.plot(at + tall, line, color=color, lw=2)
        ax.set(title=title, xticks=[known], yticks=[], xlabel=r"$y_1$", xlim=(-3.4, 3.4))
        ax.set_xticklabels(["known"], color="C2")
    axes[0].set_ylabel(r"$y_2$")
    return fig


def regions() -> plt.Figure:
    """One prediction with two branches, and the regions that three scores make of it."""
    centres = torch.tensor([[-1.3, -0.6], [1.3, 0.9]])
    spread = torch.tensor([[[0.30, 0.20], [0.20, 0.35]], [[0.45, -0.25], [-0.25, 0.30]]])

    def law(n: int) -> Distribution:
        parts = MultivariateNormal(centres.expand(n, 2, 2), spread.expand(n, 2, 2, 2))
        return mixture(parts, dim=-1)

    line = torch.linspace(-3.6, 3.6, 181)
    grid = torch.cartesian_prod(line, line)
    held, dots = law(2000).sample(), law(250).sample()
    fig, axes = panels(3, sharex=True, sharey=True)
    for ax, (title, score) in zip(
        axes,
        {
            "ellipsoid": tr.joint.MahalanobisScore(),
            "highest density": tr.joint.DensityScore(),
            "box": tr.joint.MaxResidualScore(),
        }.items(),
    ):
        fitted = tr.joint.JointConformal(alpha=0.1, score=score).fit(law(2000), held)
        inside = fitted.region(law(len(grid))).contains(grid).reshape(181, 181).T.float()
        ax.contourf(line, line, inside, (0.5, 1.5), colors="C0", alpha=0.3)
        ax.contour(line, line, inside, (0.5,), colors="C0", linewidths=2)
        ax.scatter(*dots.T, s=5, c="C1", lw=0)
        area = inside.mean() * 7.2**2
        ax.set(title=f"{title}: area {area:.0f}", xticks=[], yticks=[], xlabel=r"$y_1$")
    axes[0].set_ylabel(r"$y_2$")
    return fig


def process() -> plt.Figure:
    """A Gaussian process near three glitches, with Gaussian and with Student-t errors."""
    from sklearn.gaussian_process import GaussianProcessRegressor, kernels

    x = torch.cat([3.3 * torch.rand(40), 5 + 3 * torch.rand(25)]).sort().values
    y = torch.sin(1.3 * x) + 0.12 * torch.randn(65)
    y[torch.tensor([12, 24, 55])] += torch.tensor([3.5, 3.0, -3.0])
    grid = torch.linspace(0, 8, 200)
    kernel = kernels.ConstantKernel() * kernels.Matern(nu=2.5) + kernels.WhiteKernel()
    gaussian = GaussianProcessRegressor(kernel).fit(x[:, None], y)
    laws = {
        "Gaussian errors": Normal(
            *map(torch.as_tensor, gaussian.predict(grid[:, None], return_std=True))
        ),
        "Student-t errors": tr.JointRegressor("gp").fit(x[:, None], y).predict(grid[:, None]),
    }
    fig, axes = panels(2, sharex=True, sharey=True)
    for ax, (title, law) in zip(axes, laws.items()):
        low, high = (end.reshape(-1) for end in interval(law, alpha=0.1))
        ax.fill_between(grid, low, high, color="C0", alpha=0.25, lw=0, label="90% interval")
        ax.plot(grid, torch.sin(1.3 * grid), color="C1", lw=1.5, ls="--", label="truth")
        ax.plot(grid, law.mean.reshape(-1), color="C0", lw=2, label="prediction")
        ax.scatter(x, y, s=10, color="0.4", lw=0, zorder=3)
        ax.set(title=title, xlabel="x", ylim=(-2.6, 4.6), xlim=(0, 8))
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    return fig


def limits() -> plt.Figure:
    """A censored law, a truncated one, and ordered classes."""
    law, y = Normal(0.3, 1.0), torch.linspace(-3, 3.5, 500)
    fig, axes = panels(3)
    for ax, new, title in (
        (axes[0], censor(law, low=-0.5), "censored: reported at the limit"),
        (axes[1], tr.distributions.truncate(law, low=-0.5), "truncated: never in the data"),
    ):
        ax.fill_between(y, law.log_prob(y).exp(), color="0.88", lw=0)
        at, height = density(new, y)
        ax.plot(at, height.clamp(max=0.75), color="C0", lw=2)
        ax.set(title=title, xlabel="y", yticks=[], ylim=(0, 0.75))
    cuts, z = (-1.6, 0.0, 1.9), torch.linspace(-5, 5, 400)
    p = torch.sigmoid(z) * torch.sigmoid(-z)
    for k, (low, high) in enumerate(zip((-5, *cuts), (*cuts, 5))):
        part = (z >= low) & (z <= high)
        axes[2].fill_between(z[part], p[part], color=f"C{k}", alpha=0.45, lw=0)
        axes[2].text((low + high) / 2, 0.012, k, ha="center")
    axes[2].set(title="ordered classes: cuts on a scale", yticks=[], xticks=cuts)
    axes[2].set_xticklabels([rf"$\theta_{k}$" for k in range(3)])
    axes[2].set_ylim(0, None)
    return fig


def rare() -> plt.Figure:
    """Few large targets, what a plain and a balanced fit make of a measurement, and their bias."""
    y, seen, error = torch.linspace(0, 10, 501), torch.linspace(-6, 16, 441), 1.4
    likelihood = Normal(y, error).log_prob(seen[:, None]).exp()
    common = torch.exp(-y / 2)
    fits = {
        "plain": (likelihood * common) @ y / (likelihood @ common),
        "balanced": likelihood @ y / likelihood.sum(-1),
    }
    fig, axes = panels(3)
    draws = y[torch.multinomial(common, 5000, replacement=True)]
    axes[0].hist(draws, bins=20, color="0.8", edgecolor="white")
    axes[0].set(title="targets of the training rows", xlabel="y", yticks=[])
    inside = (seen > 0) & (seen < 10)
    for colour, (name, fit) in zip(("C2", "C0"), fits.items(), strict=True):
        axes[1].plot(seen[inside], fit[inside], c=colour, lw=2, label=name)
        weights = likelihood / likelihood.sum(0)
        axes[2].plot(y, fit @ weights - y, c=colour, lw=2)
    axes[1].plot([0, 10], [0, 10], c="0.55", ls=":")
    axes[1].set(title="the answer to a measurement", xlabel="y as measured", ylabel="prediction")
    axes[1].legend(frameon=False, fontsize=9)
    axes[2].axhline(0, c="0.55", ls=":")
    axes[2].set(title="mean error for each target", xlabel="y")
    return fig


def noise() -> plt.Figure:
    """Errors of the targets widen a law; errors of the inputs flatten a line; SIMEX goes back."""
    fig, axes = panels(3)
    law, y = LogNormal(0.0, 0.45), torch.linspace(-1.5, 4, 400)
    for made, color, name in (
        (law, "C0", "the targets"),
        (convolve(law, Normal(0.0, 0.6)), "C2", "the labels"),
    ):
        axes[0].plot(*density(made, y), color=color, lw=2, label=name)
    axes[0].set(title="errors of the targets", xlabel="y", yticks=[], ylim=(0, None))
    axes[0].legend(frameon=False, fontsize=9)

    x, error = torch.randn(4000), 0.7
    y, seen = x + 0.3 * torch.randn(4000), x + error * torch.randn(4000)
    ends = torch.tensor([-2.6, 2.6])
    slope = (seen * y).mean() / seen.square().mean()
    axes[1].scatter(seen[:400], y[:400], s=5, c="0.75", lw=0)
    axes[1].plot(ends, ends, color="C0", lw=2, label="true line")
    axes[1].plot(ends, slope * ends, color="C2", lw=2, label="fit to what is seen")
    axes[1].set(title="errors of the inputs", xlabel="input as measured", xlim=(-2.8, 2.8))
    axes[1].set(yticks=[], ylim=(-3.2, 3.8))
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")

    added, line = torch.arange(4.0), torch.linspace(-1, 3, 100)
    axes[2].plot(line, 1 / (1 + error**2 * (1 + line)), color="C2", lw=2)
    axes[2].scatter(added, 1 / (1 + error**2 * (1 + added)), color="C2", s=30, zorder=3)
    axes[2].scatter([-1], [1], color="C0", s=45, zorder=3)
    axes[2].annotate("no noise", (-1, 1), (-0.2, 0.98), color="C0", va="center")
    axes[2].set(title="SIMEX: more noise, then back", ylabel="slope", ylim=(0, 1.1))
    axes[2].set(xlabel=r"noise added, $\lambda$", xticks=range(-1, 4))
    return fig


def shifts() -> plt.Figure:
    """What can move between the old rows and the new ones."""

    def curve(x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(1.2 * x) + 0.25 * x

    def rows(x: torch.Tensor, lift: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        return x, curve(x) + lift + 0.22 * torch.randn_like(x)

    old, new = -0.6 + 0.8 * torch.randn(250), 1.3 + 0.6 * torch.randn(250)
    many = rows(1.1 * torch.randn(6000))
    high = torch.sigmoid(5 * (many[1] - 0.9)) > torch.rand(6000)
    some = 1.1 * torch.randn(250)
    cases = {
        "the inputs move": (rows(old), rows(new)),
        "the targets move": (rows(some), tuple(v[high][:250] for v in many)),
        "the relation moves": (rows(some), rows(some, lift=0.9)),
    }
    fig, axes = panels(3, sharex=True, sharey=True)
    for ax, (title, (before, after)) in zip(axes, cases.items()):
        ax.scatter(*before, s=6, c="0.7", lw=0, label="old rows")
        ax.scatter(*after, s=6, c="C0", lw=0, label="new rows")
        ax.set(title=title, xticks=[], yticks=[], xlabel="x")
    axes[0].set_ylabel("y")
    axes[0].legend(frameon=False, fontsize=9, markerscale=2, loc="upper left")
    return fig


def levels() -> plt.Figure:
    """Levels that are not uniform, the curve through them, and the law that it makes."""
    truth, guess = Normal(0.6, 1.6), Normal(0.0, 1.0)
    y, n = truth.sample((2000,)), 2000
    fitted = tr.calibration.PITCalibrator().fit(guess.expand((n,)), y)
    line, u = torch.linspace(-5, 6, 500), guess.cdf(y).sort().values
    fig, axes = panels(3)
    axes[0].hist(u, bins=12, range=(0, 1), density=True, color="C2", edgecolor="white")
    axes[0].axhline(1, color="0.55", ls="--")
    axes[0].set(title="levels of the held-out rows", xlabel="u", xticks=(0, 0.5, 1))
    new = fitted(guess)
    axes[1].scatter(u, torch.arange(1, n + 1) / (n + 1), s=8, c="C2", lw=0)
    axes[1].plot(guess.cdf(line), cdf(new, line), color="C1", lw=1.5)
    axes[1].plot([0, 1], [0, 1], color="0.55", ls="--")
    axes[1].set(title="G, the curve through them", xlabel="u", xticks=(0, 0.5, 1))
    axes[2].fill_between(line, truth.log_prob(line).exp(), color="0.88", lw=0, label="truth")
    axes[2].plot(line, guess.log_prob(line).exp(), color="C2", lw=2, label="before")
    axes[2].plot(*density(new, line), color="C0", lw=2, label="after")
    axes[2].set(title="one prediction", xlabel="y", yticks=[], ylim=(0, None))
    axes[2].legend(frameon=False, fontsize=9)
    return fig


def few_labels() -> plt.Figure:
    """Estimates of a mean in many studies, and what a correlation is worth."""
    n, many, studies = 50, 2000, 4000
    y = torch.randn(studies, n)
    f = 0.85 * y + 0.53 * torch.randn(studies, n) + 0.35  # a good model with a bias
    rest = f.mean() + torch.randn(studies) / many**0.5  # the mean of the other predictions
    lam = 0.85 / (1 + n / many)
    means = {
        "predictions alone": (rest, "0.6"),
        "labels alone": (y.mean(1), "C2"),
        "both": (lam * rest + (y - lam * f).mean(1), "C0"),
    }
    fig, axes = panels(2)
    for name, (mean, color) in means.items():
        at = torch.linspace(-0.5, 0.6, 300)
        height = Normal(mean[:, None], 0.02).log_prob(at).exp().mean(0)
        axes[0].plot(at, height, color=color, lw=2, label=name)
    axes[0].axvline(0, color="0.55", ls="--")
    axes[0].set(title="estimates in 4,000 studies with 50 labels", yticks=[], ylim=(0, None))
    axes[0].set_xlabel("estimate minus true mean")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    rho = torch.linspace(0, 1, 200)
    for ratio, color in ((1, "C2"), (4, "C1"), (100, "C0")):
        gain = (1 - ratio / (1 + ratio) * rho**2).sqrt()
        axes[1].plot(rho, gain, color=color, lw=2, label=f"N = {ratio} n" if ratio > 1 else "N = n")
    axes[1].set(title="standard error against that of the labels", ylim=(0, 1.05), xlim=(0, 1))
    axes[1].set_xlabel(r"correlation $\rho$ of targets and predictions")
    axes[1].legend(frameon=False, fontsize=9, loc="lower left")
    return fig


PICTURES: dict[str, Callable[[], plt.Figure]] = {
    "home/predict.svg": predict,
    "home/intervals.svg": intervals,
    "home/difficult.svg": difficult,
    "home/several.svg": several,
    "home/compose.svg": compose,
    "home/table.svg": table,
    "concepts/reading.png": reading,
    "concepts/kinds.png": kinds,
    "concepts/sharpness.png": sharpness,
    "math/families.png": families,
    "math/scores.png": scores,
    "math/quantiles.png": quantiles,
    "math/robust.png": robust,
    "math/split.png": split,
    "math/conditional.png": conditional,
    "math/copula.png": copula,
    "math/regions.png": regions,
    "math/process.png": process,
    "math/limits.png": limits,
    "math/noise.png": noise,
    "math/levels.png": levels,
    "math/rare.png": rare,
    "math/shifts.png": shifts,
    "math/few_labels.png": few_labels,
}


def main(names: list[str]) -> None:
    for file, draw in PICTURES.items():
        if names and file.rsplit(".", 1)[0] not in names:
            continue
        torch.manual_seed(3)
        path = DOCS / "assets" / file
        path.parent.mkdir(parents=True, exist_ok=True)
        with plt.rc_context(STYLE):
            fig = draw()
            if path.suffix == ".svg":
                fig.savefig(path, transparent=True, metadata={"Date": None})
                lines = path.read_text().splitlines()  # matplotlib leaves spaces at their ends
                path.write_text("".join(f"{line.rstrip()}\n" for line in lines))
                print(f"assets/{file}")
            else:
                print(f'assets/{file}  width="{save(fig, path)}"')
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
