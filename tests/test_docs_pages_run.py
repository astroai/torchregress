"""Whole documentation pages run as written: every python block, in order, in one session.

A page is listed here once its blocks form one runnable script (later blocks may use
names from earlier ones). Pages whose blocks are independent fragments are covered by
``test_docs_snippets_smoke.py`` instead.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg", force=True)

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = (
    "guide/multi-target-regression.md",
    "guide/joint-regression.md",
    "api/joint.md",
    "metrics/multivariate.md",
)
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)


@pytest.mark.parametrize("page", PAGES)
def test_docs_page_runs(page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib.pyplot as plt

    blocks = PYTHON_BLOCK.findall((DOCS / page).read_text())
    assert blocks, f"{page} has no python blocks"
    monkeypatch.chdir(tmp_path)  # a block that saves a figure writes here
    namespace: dict[str, object] = {"__name__": "__docs_page__"}
    try:
        for index, code in enumerate(blocks):
            exec(compile(code, f"{page}:block{index}", "exec"), namespace)
    finally:
        plt.close("all")
