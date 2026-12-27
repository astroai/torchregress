"""Generate the API reference in ``docs/api/`` from the package ``__all__`` lists.

One page per subpackage: the docstring of the package, a table of its names, and one
mkdocstrings entry per name. Nothing on these pages is written by hand: to change one, change the
docstrings.

    pixi run python scripts/gen_api_pages.py          # write the pages
    pixi run python scripts/gen_api_pages.py --check  # fail if a page is stale

``tests/test_docs_api_reference.py`` runs ``--check``.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import re
import sys
from pathlib import Path

from docstring_markdown import inline

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "docs" / "api"

# Package: title and icon, in the order of the navigation.
PAGES = {
    "losses": ("Losses", "lucide/waves"),
    "distributions": ("Distributions", "lucide/chart-area"),
    "metrics": ("Metrics", "lucide/ruler"),
    "conformal": ("Conformal prediction", "lucide/brackets"),
    "calibration": ("Calibration", "lucide/gauge"),
    "ensemble": ("Ensembles", "lucide/layers"),
    "joint": ("Several targets", "lucide/chart-scatter"),
    "inference": ("Inference", "lucide/sigma"),
    "algorithms": ("Algorithms", "lucide/cog"),
    "test_time": ("Shift", "lucide/radar"),
    "models": ("Models", "lucide/network"),
    "estimators": ("Estimators", "lucide/box"),
    "viz": ("Plots", "lucide/chart-line"),
    "utils": ("Utilities", "lucide/wrench"),
    "experimental": ("Experimental", "lucide/flask-conical"),
}


def _doc(path: str) -> str:
    return (importlib.import_module(path).__doc__ or "").strip()


def _cell(text: str, names: dict[str, str]) -> str:
    """The first paragraph of a docstring as one table cell."""
    line = inline(text.strip().split("\n\n")[0].replace("\n", " "), names)
    line = re.sub(r"\\\(.*?\\\)", lambda m: m[0].replace("|", r"\vert "), line)
    return re.sub(r"(``?)(.*?)\1", lambda m: m[0].replace("|", r"\|"), line)


def _entry(package: str, name: str, level: int) -> str:
    """One mkdocstrings entry. Private base classes have none, so their methods appear here."""
    obj = getattr(importlib.import_module(package), name)
    lines = [f"::: {package}.{name}", "    options:", f"      heading_level: {level}"]
    bases = [b for b in getattr(obj, "__mro__", ())[1:] if b.__name__.startswith("_")]
    if bases:
        methods = {
            member
            for base in bases
            for member, value in vars(base).items()
            if (member == "__call__" or not member.startswith("_"))
            and (inspect.isfunction(value) or isinstance(value, property))
            and value.__doc__
        }
        lines.append("      show_bases: false")
        lines += [f"      inherited_members: [{', '.join(sorted(methods))}]"] if methods else []
    return "\n".join(lines) + "\n"


def _reference(package: str, level: int) -> list[str]:
    """Docstring of ``package``, a table of its names and one entry per name."""
    mod = importlib.import_module(package)
    names = {name: f"{package}.{name}" for name in mod.__all__}
    lines = [
        f"::: {package}",
        "    options:",
        "      show_root_heading: false",
        "      show_root_toc_entry: false",
        "      members: false",
        "",
        "| Name | What it is |",
        "|:--|:--|",
    ]
    for name in mod.__all__:
        text = _cell(inspect.getdoc(getattr(mod, name)) or "", names)
        lines.append(f"| [`{name}`][{package}.{name}] | {text} |")
    return [*lines, "", *(_entry(package, name, level) for name in mod.__all__)]


def _page(package: str) -> str:
    title, icon = PAGES[package]
    path = f"torchregress.{package}"
    lines = ["---", f"icon: {icon}", "---", "", f"# {title} {{#{path}}}", ""]
    if package == "experimental":
        lines += [_doc(path).split("\n\n")[0], ""]
        for name in importlib.import_module(path).__all__:
            lines += [f"## {name} {{#{path}.{name}}}", "", *_reference(f"{path}.{name}", 3)]
    else:
        lines += _reference(path, 2)
    return "\n".join(lines).rstrip() + "\n"


def _index() -> str:
    import torchregress

    top = ", ".join(
        f"[`{name}`][torchregress.{package}.{name}]"
        for name, package in torchregress._TOP_LEVEL.items()
    )
    lines = [
        "---\nicon: lucide/book-open\n---\n",
        "# API reference\n",
        "One entry per public name: its signature, what it computes, its arguments and an example "
        "that the tests run. The definitions are collected in [Math](../math/index.md).\n",
        "Two names in the signatures say what you can pass:\n",
        "- `ArrayLike`: a tensor, a NumPy array, a list, a number, or a pandas or polars column or "
        "frame. Results are tensors on the device of the prediction.",
        "- `Distribution`: any "
        "[`torch.distributions`](https://pytorch.org/docs/stable/distributions.html) object, such "
        "as what `loss.distribution(...)` or an operator returns.\n",
        "| Package | What it holds | Names |",
        "|:--|:--|--:|",
    ]
    for package, (title, icon) in PAGES.items():
        path = f"torchregress.{package}"
        count = len(importlib.import_module(path).__all__)
        lines.append(
            f"| :{icon.replace('/', '-')}: [{title}]({package}.md) | {_cell(_doc(path), {})} "
            f"| {count} |"
        )
    lines += [
        "",
        f"The names of a first model are at the top level too: {top}.\n",
        "Before 1.0, a minor release can still rename or remove things. The names in the "
        "[quick start](../getting-started/quickstart.md) and the [guides](../guide/index.md) are "
        "the ones meant to stay.",
        "",
    ]
    return "\n".join(lines)


def render() -> dict[Path, str]:
    """Path and text of every page."""
    sys.path.insert(0, str(ROOT / "src"))
    return {API / "index.md": _index(), **{API / f"{p}.md": _page(p) for p in PAGES}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if any page is out of date")
    check = parser.parse_args().check
    files = render()
    stale = [p for p, text in files.items() if not p.exists() or p.read_text() != text]
    extra = sorted(set(API.glob("*.md")) - set(files))
    for path in (*stale, *extra):
        print(f"{'stale' if check else 'removed' if path in extra else 'wrote'}: {path.name}")
        if not check:
            path.unlink() if path in extra else path.write_text(files[path])
    return int(check and bool(stale or extra))


if __name__ == "__main__":
    raise SystemExit(main())
