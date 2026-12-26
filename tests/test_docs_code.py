"""The code of the README and of the docs pages runs as written and prints what they say."""

from __future__ import annotations

import tomllib
from pathlib import Path

import matplotlib
import pytest

from tools import render_figures as figures

matplotlib.use("Agg", force=True)

# Every page with code, except the fragments of the math pages.
PAGES = sorted(
    path.relative_to(figures.DOCS).with_suffix("").as_posix()
    for path in figures.DOCS.rglob("*.md")
    if path.relative_to(figures.DOCS).parts[0] not in {"api", "benchmarks", "math", "project"}
    and figures.blocks(path)
)
RENDER = "run tools/render_figures.py "


@pytest.mark.filterwarnings("ignore:.*unbounded")  # the page about covariate shift explains it
@pytest.mark.parametrize("name", ["../README", *PAGES])
def test_page_runs(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib.pyplot as plt

    page = (figures.DOCS / f"{name}.md").resolve()
    monkeypatch.chdir(tmp_path)  # a block that writes a file writes it here
    try:
        for block, _, printed in figures.run(page):
            assert block.figure is None or block.figure.is_file(), RENDER + name
            assert block.output is None or figures.agree(block.output, printed), (
                f"{RENDER}{name}; {block.code}\nprints\n{printed}\nnot\n{block.output}"
            )
    finally:
        plt.close("all")


def test_gallery_lists_every_example() -> None:
    pages = {p.stem for p in (figures.DOCS / "examples").glob("*.md")} - {"index"}
    assert sorted(figures.EXAMPLES) == sorted(pages)
    assert (figures.DOCS / "examples/index.md").read_text() == figures.index(), RENDER


def test_navigation_follows_the_gallery() -> None:
    nav = tomllib.loads((figures.DOCS.parent / "zensical.toml").read_text())["project"]["nav"]
    (examples,) = (entry["Examples"] for entry in nav if "Examples" in entry)
    assert examples[1:] == [
        {group: [{figures.head(slug)[1]: f"examples/{slug}.md"} for slug in slugs]}
        for group, (_, slugs) in figures.GALLERY.items()
    ]
