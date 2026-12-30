"""The public API as text: one line per name, method and property, with its arguments and defaults.

    pixi run python scripts/public_api.py          # print what changed since the snapshot
    pixi run python scripts/public_api.py --write  # accept it

The snapshot is ``tests/public_api.txt``, and ``tests/test_public_api_contracts.py`` compares, so
that no name, argument or default changes unnoticed. A change that is meant goes into the
changelog as well. ``torchregress.experimental`` is left out: nothing is promised there.
"""

from __future__ import annotations

import argparse
import difflib
import enum
import importlib
import inspect
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "tests" / "public_api.txt"


def _arguments(obj: Any) -> str:
    """The signature without annotations. A default that is an object shows its type."""

    def plain(p: inspect.Parameter) -> inspect.Parameter:
        default = p.default
        if default is not p.empty and " at 0x" in repr(default):
            default = type(default)
        return p.replace(annotation=p.empty, default=default)

    try:
        signature = inspect.signature(obj)
    except ValueError:  # a class of another library that has none
        return "(...)"
    params = [plain(p) for p in signature.parameters.values() if p.name != "self"]
    return str(signature.replace(parameters=params, return_annotation=signature.empty))


def _members(cls: type) -> list[str]:
    """The methods and properties of ``cls`` that torchregress defines, bases included."""
    if issubclass(cls, enum.Enum):
        return [f".{name}" for name in cls.__members__]
    out = []
    for name in dir(cls):
        if name.startswith("_") and name != "__call__":
            continue
        value = inspect.getattr_static(cls, name)
        owner = next(c for c in cls.__mro__ if name in vars(c))
        if not owner.__module__.startswith("torchregress"):
            continue
        if isinstance(value, (staticmethod, classmethod)):
            out.append(f".{name}{_arguments(getattr(cls, name))}")
        elif inspect.isfunction(value):
            out.append(f".{name}{_arguments(value)}")
        elif isinstance(value, property):
            out.append(f".{name}")
    return out


def render() -> str:
    import torchregress

    lines = []
    for package in torchregress._SUBPACKAGES:
        if package == "experimental":
            continue
        module = importlib.import_module(f"torchregress.{package}")
        for name in sorted(module.__all__):
            obj, path = getattr(module, name), f"{package}.{name}"
            if not callable(obj):
                lines.append(path)
                continue
            lines.append(path + _arguments(obj))
            if inspect.isclass(obj):
                lines += [f"{path}{member}" for member in _members(obj)]
    lines.append("top level: " + ", ".join(sorted(torchregress._TOP_LEVEL)))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the public API with its snapshot.")
    parser.add_argument("--write", action="store_true", help="accept the changes")
    write = parser.parse_args().write
    old = SNAPSHOT.read_text() if SNAPSHOT.exists() else ""
    new = render()
    sys.stdout.writelines(
        line for line in difflib.unified_diff(old.splitlines(True), new.splitlines(True), n=0)
    )
    if write:
        SNAPSHOT.write_text(new)


if __name__ == "__main__":
    main()
