"""The generated API reference (docs/api) matches the package ``__all__`` lists."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_api_pages_up_to_date() -> None:
    pytest.importorskip("griffe")  # installed with the docs
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_api_pages.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, (
        "docs/api is stale; run `pixi run python scripts/gen_api_pages.py`\n"
        + result.stdout
        + result.stderr
    )
