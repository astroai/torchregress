"""Docstrings as Markdown, for the API reference.

The docstrings use the reST of PyTorch and SciPy (``:math:``, ``.. math::``, ``:class:``, simple
tables), which reads well in ``help()``. This griffe extension, named in ``zensical.toml``, turns
them into the Markdown of the site when mkdocstrings loads the package. It also writes out the type
aliases in the signatures: a reader cannot look up ``_Bound``. ``gen_api_pages.py`` uses
:func:`inline` for its tables.
"""

from __future__ import annotations

import dataclasses
import re
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import griffe

_RULE = re.compile(r"\s*=+( +=+)+\s*")
_SECTIONS = {"Example:": "Examples:", "Reference:": "References:"}
_TYPES = {"Callable", "Literal", "tuple"}


def inline(text: str, names: Mapping[str, str]) -> str:
    """Math and cross-reference roles. ``names`` maps a name to the path of its entry."""

    def reference(match: re.Match[str]) -> str:
        path = match[1].lstrip("~")
        shown = path.rsplit(".", 1)[-1] if match[1].startswith("~") else path
        target = names.get(path)
        return f"[`{shown}`][{target}]" if target else f"`{shown}`"

    text = re.sub(r":math:`([^`]*)`", r"\\(\1\\)", text)
    return re.sub(r":(?:class|func|meth|mod|attr|data):`([^`]*)`", reference, text)


def _block(lines: list[str], start: int, indent: int) -> tuple[list[str], int]:
    """Lines from ``start`` that are blank or deeper than ``indent``, and where they end."""
    end = start
    while end < len(lines) and (not lines[end].strip() or _indent(lines[end]) > indent):
        end += 1
    return textwrap.dedent("\n".join(lines[start:end])).strip("\n").split("\n"), end


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _math(source: str) -> Iterator[str]:
    """One display per paragraph, aligned like in Sphinx."""
    for part in re.split(r"\n\s*\n", source.strip()):
        aligned = r"\\" in part and r"\begin{" not in part
        yield from ("", "$$")
        yield from ([r"\begin{aligned}", part, r"\end{aligned}"] if aligned else [part])
        yield from ("$$", "")


def _table(rows: list[str]) -> Iterator[str]:
    """A reST simple table; a row with an empty first cell continues the row above."""
    starts = [m.start() for m in re.finditer(r"=+", rows[0])]
    cells = [
        [row[a:b].strip() for a, b in zip(starts, [*starts[1:], None], strict=True)]
        for row in rows
        if row.strip() and not _RULE.fullmatch(row)
    ]
    merged: list[list[str]] = []
    for row in cells:
        if merged and not row[0]:
            merged[-1] = [f"{a} {b}".strip() for a, b in zip(merged[-1], row, strict=True)]
        else:
            merged.append(row)
    escaped = [[re.sub(r"\|", r"\\vert ", c) if ":math:" in c else c for c in r] for r in merged]
    yield ""
    for i, row in enumerate(escaped):
        yield "| " + " | ".join(c.replace("|", r"\|") for c in row) + " |"
        if i == 0:
            yield "|" + ":--|" * len(row)
    yield ""


def _one_name_each(lines: list[str]) -> list[str]:
    """``a, b: text`` in a list of arguments as one entry per name, with its type and default."""
    out: list[str] = []
    section, i = "", 0
    while i < len(lines):
        section = lines[i] if re.fullmatch(r"\S.*:", lines[i]) else section
        entry = re.fullmatch(r"    (\w+(?:(?:,| /) \w+)+)(: .+)", lines[i])
        i += 1
        if entry is None or section not in ("Args:", "Attributes:"):
            out.append(lines[i - 1])
            continue
        end = i
        while end < len(lines) and _indent(lines[end]) > 4:
            end += 1
        for name in re.split(r", | / ", entry[1]):
            out += [f"    {name}{entry[2]}", *lines[i:end]]
        i = end
    return out


def to_markdown(text: str, names: Mapping[str, str]) -> str:
    """A whole docstring."""
    lines, out, i = _one_name_each(text.split("\n")), [], 0
    while i < len(lines):
        line = lines[i]
        pad = " " * _indent(line)
        new: list[str]
        if directive := re.fullmatch(r"\s*\.\. (math|note)::\s*(.*)", line):
            body, i = _block(lines, i + 1, len(pad))
            source = "\n".join([directive[2], *body]).strip("\n")
            if directive[1] == "math":
                new = list(_math(source))
            else:
                new = ["!!! note", "", *textwrap.indent(source, "    ").split("\n"), ""]
        elif _RULE.fullmatch(line):
            rules = [j for j in range(i, len(lines)) if _RULE.fullmatch(lines[j])][:3]
            new = list(_table([row[len(pad) :] for row in lines[i : rules[-1] + 1]]))
            i = rules[-1] + 1
        elif re.search(r"\S::$", line) and not line.lstrip().startswith((">>>", "...")):
            body, i = _block(lines, i + 1, len(pad))
            new = [line.strip()[:-1], "", "```python", *body, "```", ""]
        else:
            new, i = [_SECTIONS.get(line, line)[len(pad) :]], i + 1
        out += [pad + part if part else "" for piece in new for part in piece.split("\n")]
    return inline("\n".join(out), names)


def _is_type_alias(value: Any) -> bool:
    """Whether a module assigns a type, as in ``Edges = Tensor | Sequence[float]``."""
    if isinstance(value, griffe.ExprBinOp):
        return value.operator == "|"
    return isinstance(value, griffe.ExprSubscript) and str(value.left) in _TYPES


class DocstringMarkdown(griffe.Extension):
    """Convert every docstring and signature once the package is loaded."""

    def __init__(self) -> None:
        self.names: dict[str, str] = {}
        self.types: dict[str, griffe.Expr] = {}

    def on_package(self, *, pkg: griffe.Module, **kwargs: Any) -> None:
        """Learn the public names and the type aliases, then convert."""
        for module in self._modules(pkg):
            for member in module.members.values():
                if not member.is_alias and member.is_attribute and _is_type_alias(member.value):
                    self.types[member.path] = member.value
        for module in pkg.modules.values():
            self.names[module.path] = module.path
            for name in module.exports or ():
                path = f"{module.path}.{name}"
                self.names[str(name)] = self.names[path] = path
        self._convert(pkg)

    def _modules(self, module: griffe.Module) -> Iterator[griffe.Module]:
        yield module
        for inner in module.modules.values():
            yield from self._modules(inner)

    def _convert(self, obj: Any) -> None:
        if obj.is_alias:
            return
        if obj.docstring:
            obj.docstring.value = to_markdown(obj.docstring.value, self.names)
        if obj.is_function:
            obj.returns = self._written_out(obj.returns)
            for parameter in obj.parameters:
                parameter.annotation = self._written_out(parameter.annotation)
        elif obj.is_attribute:
            obj.annotation = self._written_out(obj.annotation)
        for member in obj.members.values():
            self._convert(member)

    def _written_out(self, value: Any) -> Any:
        """An annotation with the type aliases of the package replaced by their values."""
        if isinstance(value, griffe.ExprName):
            alias = self.types.get(value.canonical_path)
            return value if alias is None else self._written_out(alias)
        if isinstance(value, griffe.Expr):
            parts = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
            return dataclasses.replace(
                value, **{name: self._written_out(part) for name, part in parts.items()}
            )
        if isinstance(value, Sequence) and not isinstance(value, str):
            return [self._written_out(part) for part in value]
        return value
