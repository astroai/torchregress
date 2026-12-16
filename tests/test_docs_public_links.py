"""The docs are public: they must not link to the private sibling repositories.

Readers get a 404 for them. Benchmark results reach the docs as generated pages
(``docs/benchmarks/``), not as links into the harness.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIVATE = re.compile(
    r"github\.com/[\w.-]+/(torchregress-harness|torchregress-research|cosmodist|binaria)\b"
)
PAGES = sorted((REPO_ROOT / "docs").rglob("*.md")) + [
    REPO_ROOT / "README.md",
    REPO_ROOT / "CONTRIBUTING.md",
]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_links_to_private_repositories(page: Path) -> None:
    hits = [
        f"{n}: {m.group(0)}"
        for n, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1)
        for m in PRIVATE.finditer(line)
    ]
    assert not hits, f"links to private repositories in {page.name}: {hits}"
