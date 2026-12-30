"""The package root loads its names on first use, and the public API is the one written down."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest
import torch.distributions as D

import torchregress as tr


def test_import_loads_no_subpackage() -> None:
    code = (
        "import sys, torchregress; print([m for m in sys.modules if m.startswith('torchregress.')])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_importing_leaves_the_checks_of_torch_as_they_are() -> None:
    """zuko switches them off, and ``Normal(0.0, -1.0)`` would pass from then on."""
    code = (
        "from torch.distributions import Distribution; before = Distribution._validate_args; "
        "import torchregress as tr; [getattr(tr, name) for name in tr.__all__]; "
        "assert before and Distribution._validate_args is before"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_laws_that_the_library_builds_are_not_checked() -> None:
    """A GPU waits for each check of torch, and a check refuses a missing value."""
    laws = {n for n in D.__all__ if D.Distribution in getattr(getattr(D, n), "__mro__", ())}
    found = []
    for path in Path(tr.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and (node.args or node.keywords):
                name = getattr(node.func, "id", getattr(node.func, "attr", None))
                said = {k.arg for k in node.keywords} & {None, "validate_args"}  # None: **kwargs
                if name in laws and not said:
                    found.append(f"{path.name}:{node.lineno}: {name}")
    assert found == []


def test_every_exported_name_resolves() -> None:
    for package in tr._SUBPACKAGES:
        module = getattr(tr, package)
        assert module is importlib.import_module(f"torchregress.{package}")
        assert len(set(module.__all__)) == len(module.__all__), package
        for name in module.__all__:
            assert hasattr(module, name), f"{package}.{name}"


def test_top_level_names_resolve_to_their_subpackage() -> None:
    for name, package in tr._TOP_LEVEL.items():
        assert getattr(tr, name) is getattr(getattr(tr, package), name), name


def test_a_name_sought_at_the_root_is_found() -> None:
    with pytest.raises(AttributeError, match=r"'Empirical'; it is in torchregress\.distributions"):
        _ = tr.Empirical
    with pytest.raises(AttributeError, match="has no attribute 'gaussian_loss'$"):
        _ = tr.gaussian_loss


def test_the_public_api_is_the_snapshot() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "public_api.py"
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    assert not done.stdout, (
        "names, arguments or defaults have changed. If that is meant, run "
        "`pixi run python scripts/public_api.py --write` and add a line to CHANGELOG.md\n"
        + done.stdout
    )
