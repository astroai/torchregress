"""Check the archives in ``dist/``: ``python scripts/release/check_dist.py [vX.Y.Z]``.

There is one wheel and one sdist, of the version of the tag if one is given. The wheel holds the
package with its type marker and its licence, and nothing else. Neither holds caches, other output
of a tool, or a file above 5 MB.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path

MAX_BYTES = 5 * 1024 * 1024
OUTPUT = {"__pycache__", ".coverage", ".hypothesis", ".pixi", ".pytest_cache", "site"}


def check(dist: Path, tag: str = "") -> list[str]:
    """What is wrong with the archives of ``dist``."""
    wheels, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        return [f"expected one wheel and one sdist, got {[p.name for p in wheels + sdists]}"]
    with zipfile.ZipFile(wheels[0]) as archive:
        wheel = {info.filename: info.file_size for info in archive.infolist()}
    with tarfile.open(sdists[0]) as archive:
        sdist = {m.name.partition("/")[2]: m.size for m in archive.getmembers() if m.isfile()}
    root, version = sdists[0].name.removesuffix(".tar.gz").rsplit("-", 1)
    info = f"{root}-{version}.dist-info/"
    errors = [
        f"{name} is missing"
        for name, files in (
            (f"{root}/py.typed", wheel),
            (f"{info}licenses/LICENSE", wheel),
            ("README.md", sdist),
            ("pyproject.toml", sdist),
        )
        if name not in files
    ]
    errors += [f"{n} is not of the package" for n in wheel if not n.startswith((f"{root}/", info))]
    for name, size in [*wheel.items(), *sdist.items()]:
        if OUTPUT & set(name.split("/")) or size > MAX_BYTES:
            errors.append(f"{name} ({size} bytes) does not belong in a release")
    if tag and tag != f"v{version}":
        errors.append(f"the tag is {tag}, the version {version}")
    return errors


if __name__ == "__main__":
    sys.exit("\n".join(check(Path("dist"), *sys.argv[1:])) or 0)
