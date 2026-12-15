"""Docs math must reach MathJax intact.

Arithmatex only treats ``$$...$$`` as display math when it stands as its own
paragraph, at four-space indentation inside list items; otherwise the page shows
stray ``$`` signs and squeezes the equation inline. A ``|`` inside ``$...$`` in a
table row splits the cell. These checks run on the Markdown sources.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = sorted(DOCS.rglob("*.md"))
_FENCE = re.compile(r"^\s*(```+|~~~+)")
_INLINE = re.compile(r"(?<![\\$])\$(?!\$)([^$\n]+?)(?<![\\$])\$(?!\$)")


def _prose_lines(text: str) -> list[tuple[int, str]]:
    """Lines outside fenced code, with 1-based numbers."""
    out, fence = [], None
    for number, line in enumerate(text.splitlines(), 1):
        match = _FENCE.match(line)
        if match:
            marker = match.group(1)
            if fence is None:
                fence = marker
            elif line.strip().startswith(fence):
                fence = None
            continue
        if fence is None:
            out.append((number, line))
    return out


def _display_problems(text: str) -> list[str]:
    lines = text.splitlines()
    problems = []
    prose = _prose_lines(text)
    opened = None
    for number, line in prose:
        if "$$" not in line or line.lstrip().startswith("|") or re.search(r"`[^`]*\$\$", line):
            continue
        stripped = line.strip()
        count = stripped.count("$$")
        if opened is None:
            if not stripped.startswith("$$"):
                problems.append(f"{number}: text before $$ on the same line")
            indent = len(line) - len(line.lstrip(" "))
            if 0 < indent < 4:
                problems.append(f"{number}: $$ indented {indent} spaces (use 0 or 4+)")
            before = lines[number - 2].strip() if number > 1 else ""
            if before and not re.match(r"^(!!!|\?\?\?|===)", before):
                problems.append(f"{number}: no blank line before $$")
            if count >= 2:
                if not stripped.endswith("$$") or count > 2:
                    problems.append(f"{number}: text after the closing $$")
                closing = number
            else:
                opened = number
                continue
        else:
            if not stripped.endswith("$$") or count > 1:
                problems.append(f"{number}: text after the closing $$")
            closing, opened = number, None
        after = lines[closing].strip() if closing < len(lines) else ""
        if after:
            problems.append(f"{closing}: no blank line after $$")
    return problems


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_display_math_is_its_own_paragraph(page: Path) -> None:
    assert _display_problems(page.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(DOCS)))
def test_inline_math_has_no_padding_or_table_pipes(page: Path) -> None:
    problems = []
    for number, line in _prose_lines(page.read_text(encoding="utf-8")):
        code_free = re.sub(r"`[^`]*`", "", line)
        for match in _INLINE.finditer(code_free):
            body = match.group(1)
            if body[0].isspace() and body[-1].isspace():
                problems.append(f"{number}: padded inline math {match.group(0)[:40]}")
            if code_free.lstrip().startswith("|") and re.search(r"(?<!\\)\|", body):
                problems.append(f"{number}: '|' inside table math, use \\lvert \\rvert")
    assert problems == []
