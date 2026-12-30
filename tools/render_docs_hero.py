"""Render the docs home-page hero: a predictive fan chart drawn by torchregress.

A small MLP is trained with ``MultiQuantileLoss`` on noisy heteroscedastic data,
then its 5/25/50/75/95 % quantiles are drawn as a fan over the points. The
script writes two SVGs (light and dark) into ``docs/assets/images/``::

    pixi run python tools/render_docs_hero.py

The output is committed; rerun only when the palette or the data change.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from torchregress.losses import MultiQuantileLoss  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "images"
LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]
PALETTES = {
    "light": {"band": "#0f9d8f", "line": "#0b1f3a", "dots": "#14345c"},
    "dark": {"band": "#2dd4bf", "line": "#e8eef6", "dots": "#9aabbd"},
}


def make_data(n: int = 600, seed: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g) * 10.0
    scale = 0.15 + 0.12 * x + 0.5 * torch.exp(-((x - 6.5) ** 2))
    y = torch.sin(x) + 0.25 * x + scale * torch.randn(n, 1, generator=g)
    return x, y


def fit_quantiles(x: torch.Tensor, y: torch.Tensor) -> torch.nn.Module:
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, 64),
        torch.nn.SiLU(),
        torch.nn.Linear(64, len(LEVELS)),
    )
    loss_fn = MultiQuantileLoss(quantiles=LEVELS)
    opt = torch.optim.Adam(net.parameters(), lr=5e-3)
    xs = (x - 5.0) / 3.0
    for _ in range(3000):
        opt.zero_grad()
        loss = loss_fn(net(xs), y)
        loss.backward()
        opt.step()
    return net


def render(x, y, net, scheme: str) -> None:
    pal = PALETTES[scheme]
    grid = torch.linspace(0.0, 10.0, 400).unsqueeze(-1)
    with torch.no_grad():
        q = net((grid - 5.0) / 3.0).sort(dim=-1).values
    g = grid.squeeze(-1).numpy()
    fig, ax = plt.subplots(figsize=(12, 3.2), dpi=100)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    ax.scatter(x.numpy(), y.numpy(), s=5, color=pal["dots"], alpha=0.35, linewidths=0)
    ax.fill_between(g, q[:, 0], q[:, 4], color=pal["band"], alpha=0.18, linewidth=0)
    ax.fill_between(g, q[:, 1], q[:, 3], color=pal["band"], alpha=0.32, linewidth=0)
    ax.plot(g, q[:, 2], color=pal["line"], linewidth=2.0)
    ax.set_xlim(0, 10)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    out = OUT / f"hero-fan-{scheme}.svg"
    fig.savefig(out, format="svg", transparent=True, metadata={"Date": None})
    # Strip trailing whitespace and end with one newline, as the pre-commit hooks expect.
    text = "\n".join(line.rstrip() for line in out.read_text().splitlines())
    out.write_text(text.rstrip("\n") + "\n")
    plt.close(fig)
    print("wrote", out)


def main() -> None:
    plt.rcParams["svg.hashsalt"] = "torchregress"
    x, y = make_data()
    net = fit_quantiles(x, y)
    for scheme in PALETTES:
        render(x, y, net, scheme)


if __name__ == "__main__":
    main()
