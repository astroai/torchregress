#!/usr/bin/env python3
"""Choose the git ref for the stable documentation channel.

Stable pages follow the newest final release tag (``vX.Y.Z``, no ``a`` / ``b``
/ ``rc``) reachable from HEAD. ``docs.yml`` starts on the push to ``main``, and
the release tag is often pushed just after it, so the release commit can be
built before ``vX.Y.Z`` exists. When this checkout is itself that release (the
project version is a final ``X.Y.Z`` newer than every final tag,
``CHANGELOG.md`` has ``## [X.Y.Z]``, and ``## [Unreleased]`` is empty), stable
docs are built from HEAD. Adapted from torchfits ``scripts/docs_pages.py``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_VERSION_LINE = re.compile(r'^version = "([^"]+)"$', re.MULTILINE)
_FINAL_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)\Z")
_FINAL_TAG = re.compile(r"v(\d+)\.(\d+)\.(\d+)\Z")
_UNRELEASED = re.compile(r"## \[?Unreleased\]?\s*")


def read_project_version(pyproject: str) -> str | None:
    """Return the first ``version = "..."`` line of a pyproject file."""
    match = _VERSION_LINE.search(pyproject)
    return None if match is None else match.group(1)


def unreleased_body(changelog: str) -> str | None:
    """Return the stripped ``## [Unreleased]`` body, or None when absent."""
    lines = changelog.splitlines()
    start = next((i + 1 for i, line in enumerate(lines) if _UNRELEASED.fullmatch(line)), None)
    if start is None:
        return None
    end = next((j for j in range(start, len(lines)) if lines[j].startswith("## ")), len(lines))
    return "\n".join(lines[start:end]).strip()


def _has_release_section(changelog: str, version: str) -> bool:
    pattern = rf"^## \[{re.escape(version)}\](?:\s|$)"
    return re.search(pattern, changelog, flags=re.MULTILINE) is not None


def _key(match: re.Match[str]) -> tuple[int, int, int]:
    major, minor, patch = match.groups()
    return (int(major), int(minor), int(patch))


def choose_stable_ref(
    *, head_version: str | None, changelog: str, merged_tags: Sequence[str]
) -> str:
    """Return ``HEAD`` or a ``vX.Y.Z`` tag to check out for stable docs."""
    finals = [(_key(m), tag) for tag in merged_tags if (m := _FINAL_TAG.fullmatch(tag))]
    newest = max(finals) if finals else None
    version = _FINAL_VERSION.fullmatch(head_version or "")
    if (
        version is not None
        and unreleased_body(changelog) in ("", None)
        and _has_release_section(changelog, head_version or "")
        and (newest is None or _key(version) > newest[0])
    ):
        return "HEAD"
    return newest[1] if newest is not None else "HEAD"


def list_merged_tags(cwd: Path) -> list[str]:
    """``v*`` tags whose commits are reachable from HEAD."""
    result = subprocess.run(
        ["git", "tag", "--list", "v*", "--merged", "HEAD"],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.split() if result.returncode == 0 else []


def stable_ref(cwd: Path) -> str:
    """Resolve the stable-docs ref for a checkout at *cwd*."""
    pyproject = cwd / "pyproject.toml"
    changelog = cwd / "CHANGELOG.md"
    version = (
        read_project_version(pyproject.read_text(encoding="utf-8")) if pyproject.is_file() else None
    )
    text = changelog.read_text(encoding="utf-8") if changelog.is_file() else ""
    return choose_stable_ref(
        head_version=version, changelog=text, merged_tags=list_merged_tags(cwd)
    )


NavNode = str | dict[str, "NavNode"] | list["NavNode"]


def prune_nav(nav: list[NavNode], docs: Path) -> tuple[list[NavNode], list[str]]:
    """Drop nav pages missing from *docs*, then sections left empty.

    Returns the pruned nav and the dropped page paths. A tag build uses the
    tip-of-main nav pruned this way, so pages added after the release stay out of
    the stable site instead of breaking its nav.
    """
    dropped: list[str] = []

    def walk(node: NavNode) -> NavNode | None:
        if isinstance(node, str):
            if (docs / node).is_file():
                return node
            dropped.append(node)
            return None
        if isinstance(node, list):
            kept = [k for k in (walk(item) for item in node) if k is not None]
            return kept or None
        out = {title: k for title, value in node.items() if (k := walk(value)) is not None}
        return out or None

    pruned = [k for k in (walk(item) for item in nav) if k is not None]
    return pruned, dropped


def nav_toml(nav: list[NavNode]) -> str:
    """Write *nav* as the ``nav = [...]`` block of ``zensical.toml``."""

    def q(text: str) -> str:
        return json.dumps(text, ensure_ascii=False)

    def item(node: NavNode, indent: str) -> list[str]:
        if isinstance(node, str):
            return [f"{indent}{q(node)},"]
        if isinstance(node, list):
            raise ValueError("a nav list must sit under a title")
        lines: list[str] = []
        for title, value in node.items():
            if isinstance(value, str):
                lines.append(f"{indent}{{ {q(title)} = {q(value)} }},")
            else:
                lines.append(f"{indent}{{ {q(title)} = [")
                for child in value if isinstance(value, list) else [value]:
                    lines += item(child, indent + "  ")
                lines.append(f"{indent}] }},")
        return lines

    body: list[str] = []
    for node in nav:
        body += item(node, "  ")
    return "\n".join(["nav = [", *body, "]"])


def replace_nav(config_text: str, nav: list[NavNode]) -> str:
    """Replace the top-level ``nav = [ ... ]`` block (closed by a ``]`` line) in *config_text*."""
    pattern = re.compile(r"^nav = \[\n.*?^\]$", flags=re.MULTILINE | re.DOTALL)
    if len(pattern.findall(config_text)) != 1:
        raise ValueError("expected exactly one multi-line `nav = [` block")
    return pattern.sub(lambda _m: nav_toml(nav), config_text, count=1)


def main(argv: list[str] | None = None) -> int:
    if sys.argv[1:] if argv is None else argv:
        print("usage: docs_pages.py", file=sys.stderr)
        return 2
    print(stable_ref(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
