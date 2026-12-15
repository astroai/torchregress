"""Tests for the stable-docs ref chooser (scripts/docs_pages.py)."""

from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "docs_pages", REPO_ROOT / "scripts" / "docs_pages.py"
)
assert _SPEC is not None and _SPEC.loader is not None
docs_pages = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(docs_pages)

RELEASED = (
    "# Changelog\n\n## [Unreleased]\n\n## [0.6.0] - 2027-02-27\n\n- x\n\n## [0.5.0] - 2026-12-13\n"
)
IN_FLIGHT = "# Changelog\n\n## [Unreleased]\n\n- new thing\n\n## [0.5.0] - 2026-12-13\n"


def test_newest_final_tag_wins_and_prereleases_are_ignored() -> None:
    ref = docs_pages.choose_stable_ref(
        head_version="0.5.0",
        changelog=IN_FLIGHT,
        merged_tags=["v0.4.0", "v0.5.0", "v0.6.0rc1", "v0.3.0b1"],
    )
    assert ref == "v0.5.0"


def test_release_commit_before_its_tag_is_published_from_head() -> None:
    ref = docs_pages.choose_stable_ref(
        head_version="0.6.0", changelog=RELEASED, merged_tags=["v0.5.0"]
    )
    assert ref == "HEAD"


def test_unreleased_notes_keep_stable_on_the_tag() -> None:
    changelog = RELEASED.replace("## [Unreleased]\n", "## [Unreleased]\n\n- pending\n")
    ref = docs_pages.choose_stable_ref(
        head_version="0.6.0", changelog=changelog, merged_tags=["v0.5.0"]
    )
    assert ref == "v0.5.0"


def test_no_tags_falls_back_to_head() -> None:
    assert (
        docs_pages.choose_stable_ref(head_version="0.1.0.dev0", changelog="", merged_tags=[])
        == "HEAD"
    )


def test_repository_resolves_a_ref() -> None:
    ref = docs_pages.stable_ref(REPO_ROOT)
    assert ref == "HEAD" or ref.startswith("v")


def test_prune_nav_drops_missing_pages_and_empty_sections(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    (docs / "guide").mkdir(parents=True)
    for page in ("index.md", "guide/index.md", "guide/a.md"):
        (docs / page).write_text("# x\n", encoding="utf-8")
    nav = [
        {"Home": "index.md"},
        {"Guide": ["guide/index.md", {"A": "guide/a.md"}, {"New": "guide/new.md"}]},
        {"Benchmarks": ["benchmarks/index.md", {"Parity": "benchmarks/parity.md"}]},
    ]
    pruned, dropped = docs_pages.prune_nav(nav, docs)
    assert pruned == [
        {"Home": "index.md"},
        {"Guide": ["guide/index.md", {"A": "guide/a.md"}]},
    ]
    assert dropped == ["guide/new.md", "benchmarks/index.md", "benchmarks/parity.md"]


def test_nav_block_round_trips_the_repository_config() -> None:
    text = (REPO_ROOT / "zensical.toml").read_text(encoding="utf-8")
    nav = tomllib.loads(text)["project"]["nav"]
    assert docs_pages.replace_nav(text, nav) == text


def test_replace_nav_writes_a_pruned_nav_that_parses(tmp_path: Path) -> None:
    text = (REPO_ROOT / "zensical.toml").read_text(encoding="utf-8")
    nav = tomllib.loads(text)["project"]["nav"]
    pruned = [nav[0], {"Only": ["index.md"]}]
    out = tomllib.loads(docs_pages.replace_nav(text, pruned))["project"]
    assert out["nav"] == pruned
    assert out["site_name"] == tomllib.loads(text)["project"]["site_name"]
