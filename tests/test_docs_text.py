"""Checks on the text of the docs that the site build cannot make."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    *(ROOT / name for name in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md")),
    *sorted((ROOT / "docs").rglob("*.md")),
]
PRIVATE = r"github\.com/[\w.-]+/(torchregress-harness|torchregress-research|cosmodist|binaria)\b"


def _hits(pattern: str, flags: int = 0) -> list[str]:
    return [
        f"{page.relative_to(ROOT)}: {match[0]}"
        for page in PAGES
        for match in re.finditer(pattern, page.read_text(), flags)
    ]


def _lines(page: Path) -> Iterator[tuple[int, str, bool]]:
    """Numbered lines, and whether they are fenced code; without the fences and their indent."""
    fence, indent = "", 0
    for number, line in enumerate(page.read_text().splitlines(), 1):
        mark = re.match(r"(\s*)(```+|~~~+)", line)
        if fence and line.strip() == fence:
            fence = ""
        elif fence:
            yield number, line[indent:], True
        elif mark:
            indent, fence = len(mark[1]), mark[2]
        else:
            yield number, line, False


def _prose(page: Path) -> Iterator[tuple[int, str]]:
    """Numbered lines outside fenced code, without the inline code."""
    for number, line, code in _lines(page):
        if not code:
            yield number, re.sub(r"`[^`]*`", "", line)


def test_no_links_to_private_repositories() -> None:
    """Readers of the public docs get a 404 for them."""
    assert not _hits(PRIVATE)


def test_readme_links_are_absolute() -> None:
    """PyPI shows the README without the files next to it."""
    readme = (ROOT / "README.md").read_text()
    assert not re.findall(r'(?:src|href)="(?!https://)[^"]*|\]\((?!https://)[^)]*', readme)


def test_no_unqualified_claims() -> None:
    assert not _hits(r"\bSOTA\b|state[- ]of[- ]the[- ]art", re.IGNORECASE)


def test_code_fits_the_page() -> None:
    """Up to 88 characters show without a scroll bar on a laptop."""
    wrong = [
        f"{page.relative_to(ROOT)}:{number}: {line}"
        for page in PAGES
        if page.parent.name != "benchmarks"
        for number, line, code in _lines(page)
        if code and len(line) > 88
    ]
    assert not wrong


def test_display_math_stands_alone() -> None:
    """``$$`` is display math only on lines of its own, between blank lines."""
    wrong = []
    for page in PAGES:
        lines = ["", *page.read_text().splitlines(), ""]
        marks = [(n, line) for n, line in _prose(page) if "$$" in line]
        assert len(marks) % 2 == 0, f"{page.name} has an unclosed $$"
        for i, (number, line) in enumerate(marks):
            neighbour = lines[number + (1 if i % 2 else -1)]
            if line.strip() != "$$" or neighbour.strip():
                wrong.append(f"{page.relative_to(ROOT)}:{number}: {line}")
    assert not wrong


def test_inline_math_uses_parentheses() -> None:
    r"""KaTeX reads ``\(x\)``; ``$x$`` stays raw text. In a table, ``|`` ends the cell."""
    wrong = []
    for page in PAGES:
        for number, line in _prose(page):
            dollars = re.search(r"(?<![\\$])\$[^$\s][^$]*(?<!\s)\$(?!\$)", line)
            piped = line.lstrip().startswith("|") and re.search(r"\\\([^)]*(?<!\\)\|.*?\\\)", line)
            if dollars or piped:
                wrong.append(f"{page.relative_to(ROOT)}:{number}: {line.strip()[:100]}")
    assert not wrong


def test_references_are_those_that_the_text_cites() -> None:
    """On the pages of the math: every citation is in the list, and every entry is cited."""
    link = r"\]\((https?://(?:[^()\s]|\([^()\s]*\))+)\)"
    wrong = []
    for page in sorted((ROOT / "docs/math").glob("*.md")):
        body, _, after = page.read_text().partition("\n## References\n")
        if not after:
            continue
        text, refs = " ".join(body.split()), after.split("\n## ")[0]
        for label, url in re.findall(r"\[([^\]]*\b\d{4}\)?)" + link, text):
            if url not in refs:
                wrong.append(f"{page.name}: {label} is not in the list")
        for entry in re.split(r"\n(?=- )", refs.strip()):
            entry = " ".join(entry.split())
            name, year = re.match(r"- ([^,(]+)", entry), re.search(r"\((\d{4})\)", entry)
            assert name and year, f"{page.name}: {entry}"
            by_name = re.search(re.escape(name[1].strip()) + rf"[^;]{{0,60}}\b{year[1]}\b", text)
            if not by_name and not any(url in body for url in re.findall(link, entry)):
                wrong.append(f"{page.name}: nothing cites {entry[:60]}")
    assert not wrong
