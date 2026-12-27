"""Run the code of the docs pages; save the figures that they show and what they print.

The ``python`` blocks of a page run from top to bottom in one namespace. A block followed by an
image, before the next block, must leave that image's matplotlib figure in ``fig``. A ``text``
block right after a ``python`` block holds what that block prints::

    pixi run python tools/render_figures.py                    # every page with figures
    pixi run python tools/render_figures.py examples/split-conformal guide/plots

The figures, the outputs and the gallery index (``docs/examples/index.md``) are committed: rerun
after changing a plot or the code of a page. ``tests/test_docs_code.py`` runs the same blocks.

Computers round differently, and training can make much of little. So the tool runs each page a
second time, with networks that start a thousandth away, and names the outputs that change: print
something steadier there, or train with a smaller learning rate.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import re
import sys
import tempfile
import textwrap
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from unittest import mock

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"

# The groups of the gallery: title, what the group is about, its pages.
GALLERY = {
    "Predict": (
        "A distribution for every row: of an amount, a count, two targets or a whole path.",
        [
            "gaussian-head",
            "conformalized-quantiles",
            "mixture-density",
            "map-from-points",
            "joint-targets",
            "whole-path",
            "rotated-digits",
        ],
    ),
    "Compose": (
        "Whole models from small pieces: laws, instruments, constraints, ensembles, repairs.",
        [
            "operators",
            "measurement-model",
            "two-instruments",
            "change-point",
            "known-laws",
            "repair-chain",
            "pool-models",
            "doctor-visits",
        ],
    ),
    "Trust": (
        "Check what a model promises, and repair it.",
        [
            "split-conformal",
            "pit-diagnostics",
            "recalibration",
            "deep-ensemble",
            "compare-models",
            "selective-prediction",
        ],
    ),
    "Difficult data": (
        "Bad labels, limits, other people, other times.",
        [
            "robust-losses",
            "censored-targets",
            "covariate-shift",
            "time-series",
        ],
    ),
    "Conclude": (
        "Averages and effects with honest intervals.",
        [
            "prediction-powered-mean",
            "causal-effect",
        ],
    ),
}
EXAMPLES = [slug for _, slugs in GALLERY.values() for slug in slugs]
PAGES = [
    *(f"examples/{slug}" for slug in EXAMPLES),
    "getting-started/quickstart",
    "guide/likelihood-free",
    "guide/plots",
    "guide/several-targets",
]

# The package that the blocks of a tab need; other tabs need nothing extra.
TAB_PACKAGES = {
    "scikit-learn": "sklearn",
    "MAPIE": "mapie",
    "torchmetrics": "torchmetrics",
    "FITS": "torchfits",
    "Parquet": "pyarrow",
}

STYLE = {
    "figure.dpi": 100,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(
        color=["#0f9d8f", "#14345c", "#e07a2e", "#7c5cbf", "#c2410c"]
    ),
    "svg.hashsalt": "torchregress",
}

INDEX_HEAD = """---
icon: lucide/images
---

# Examples

Figures with the code that draws them, most of them on real data. Open one, copy its code into a
notebook, or into a script that ends with `plt.show()`, and change the data. Each runs in a few
seconds on a laptop, after

```bash
pip install "torchregress[viz]" scikit-learn statsmodels
```

<!-- generated below: tools/render_figures.py -->
"""

_ITEM = re.compile(
    r'^=== +"(?P<tab>[^"]+)"'
    r"|^(?P<indent> *)```python\n(?P<code>.*?)^(?P=indent)```$"
    r"(?:\n+(?P=indent)```text\n(?P<output>.*?)^(?P=indent)```$)?"
    r"|^!\[[^\]]*\]\((?P<image>[^)]+)\)(?P<size>(?:\{[^}\n]*\})?)",
    re.DOTALL | re.MULTILINE,
)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


@dataclass(frozen=True)
class Block:
    """A ``python`` block of a page."""

    code: str
    indent: str = ""  # that of the tab around it
    tab: str | None = None  # label of the tab
    output: str | None = None  # what the page says that it prints
    span: tuple[int, int] = (0, 0)  # where the page says so
    figure: Path | None = None  # the image that it draws
    size: tuple[int, int] = (0, 0)  # where the page says how wide it is


def blocks(page: Path) -> list[Block]:
    """The ``python`` blocks of a page, in order."""
    out: list[Block] = []
    tab = None
    for m in _ITEM.finditer(page.read_text()):
        if m["tab"]:
            tab = m["tab"]
        elif m["code"] is not None:
            code, output = (m[k] and textwrap.dedent(m[k]) for k in ("code", "output"))
            tab = tab if m["indent"] else None
            out.append(Block(code, m["indent"], tab, output, m.span("output")))
        elif out and out[-1].figure is None:
            image = (page.parent / m["image"]).resolve()
            out[-1] = replace(out[-1], figure=image, size=m.span("size"))
    return out


def run(page: Path) -> Iterator[tuple[Block, plt.Figure | None, str]]:
    """Run a page's blocks; yield each with the figure that it draws and what it prints."""
    torch.manual_seed(0)  # the same draws whatever ran before
    namespace: dict[str, object] = {"__name__": "__docs__"}
    with plt.rc_context(STYLE):
        for i, block in enumerate(blocks(page)):
            code = compile(block.code, f"{page.name}:block{i}", "exec")
            package = TAB_PACKAGES.get(block.tab or "")
            if package and importlib.util.find_spec(package) is None:
                continue
            before = namespace.get("fig")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                exec(code, namespace)
            fig = namespace.get("fig") if block.figure is not None else None
            if block.figure is not None and (not isinstance(fig, plt.Figure) or fig is before):
                raise ValueError(f"{page.name}: block {i} must leave a new figure in `fig`")
            yield block, fig, printed.getvalue()


def agree(output: str, printed: str, share: float = 1.0) -> bool:
    """Whether two outputs say the same, up to the small differences between computers, or up to a
    share of what is allowed."""
    a, b = (_NUMBER.findall(text) for text in (output, printed))
    words = [" ".join(_NUMBER.sub("#", text).split()) for text in (output, printed)]
    return words[0] == words[1] and all(
        math.isclose(float(x), float(y), rel_tol=0.1 * share, abs_tol=0.05 * share)
        for x, y in zip(a, b)
    )


@contextlib.contextmanager
def another_computer() -> Iterator[None]:
    """Networks that start a thousandth away from where they would."""
    start, noise = torch.nn.Linear.reset_parameters, torch.Generator().manual_seed(0)

    def nearby(layer: torch.nn.Linear) -> None:
        start(layer)
        change = torch.randn(layer.weight.shape, generator=noise).to(layer.weight)
        with torch.no_grad():
            layer.weight.mul_(1 + 1e-3 * change)

    with mock.patch.object(torch.nn.Linear, "reset_parameters", nearby):
        yield


def save(fig: plt.Figure, path: Path) -> int:
    """Write a figure, sharp on a dense screen, in 128 colours unless they change it; return its
    width on the page."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = io.BytesIO()
    fig.savefig(raw, dpi=200, bbox_inches="tight")
    box, (width, height) = fig.get_tightbbox(), fig.get_size_inches()
    if min(box.x0, box.y0, width - box.x1, height - box.y1) < 0:
        print('  a window cuts the labels of this figure: give it layout="constrained"')
    image = Image.open(raw).convert("RGB")
    small = image.quantize(128, dither=Image.Dither.NONE)
    change = np.asarray(image, dtype=int) - np.asarray(small.convert("RGB"), dtype=int)
    with_a_colour_map = (np.abs(change).max(-1) > 16).mean() > 0.005
    (image if with_a_colour_map else small).save(path, optimize=True)
    return image.width // 2


def head(slug: str) -> tuple[str, str, str]:
    """The icon, the title and the first paragraph of an example."""
    text = (DOCS / "examples" / f"{slug}.md").read_text()
    m = re.match(r"---\nicon: (\S+)\n---\n\n# ([^\n]+)\n\n(.+?)\n\n", text, re.DOTALL)
    if m is None:
        raise ValueError(f"{slug}.md must start with an icon, a # title and a paragraph")
    return m[1], m[2], " ".join(m[3].split())


def index() -> str:
    """The page of the gallery: a grid of thumbnails for each group of ``GALLERY``."""
    parts = [INDEX_HEAD]
    for group, (about, slugs) in GALLERY.items():
        parts.append(f'## {group}\n\n{about}\n\n<div class="grid cards tr-gallery" markdown>\n')
        for slug in slugs:
            icon, title, problem = head(slug)
            parts.append(
                f"-   [![{title}](../assets/gallery/{slug}.png)]({slug}.md)\n\n"
                f"    :{icon.replace('/', '-')}: **[{title}]({slug}.md)**\n\n"
                f"    {problem}\n"
            )
        parts.append("</div>\n")
    return "\n".join(parts)


def main(pages: list[str]) -> None:
    for name in pages or PAGES:
        start, page, edits = time.perf_counter(), DOCS / f"{name}.md", []
        for block, fig, printed in run(page):
            if block.output is not None:
                edits.append((block.span, textwrap.indent(printed, block.indent)))
            if fig is not None and block.figure is not None:
                edits.append((block.size, f'{{ width="{save(fig, block.figure)}" }}'))
                print(f"  {block.figure.relative_to(DOCS)}")
        text = page.read_text()
        for (a, b), new in reversed(edits):  # from the end, so that the spans stay right
            text = text[:a] + new + text[b:]
        page.write_text(text)
        with another_computer():
            for block, _, printed in run(page):
                if block.output is not None and not agree(block.output, printed, share=0.5):
                    print(f"  another computer may print\n{textwrap.indent(printed, '    ')}")
        plt.close("all")
        print(f"{name}: {time.perf_counter() - start:.1f} s")
    (DOCS / "examples/index.md").write_text(index())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):  # files of the pages
        main(sys.argv[1:])
