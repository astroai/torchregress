#!/usr/bin/env bash
# Make the release commit and its tag: `./scripts/release/prepare_release.sh X.Y.Z[rcN]`.
# Sets the version, and the date of a release in CHANGELOG.md and ROADMAP.md, runs what the CI
# runs, builds and checks the archives. Pushes nothing.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

version="${1-}"
if ! [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(rc[0-9]+)?$ ]]; then
  echo "usage: $0 X.Y.Z, or X.Y.ZrcN for a candidate" >&2
  exit 2
fi
if [[ -n "$(git status --porcelain)" ]]; then
  echo "$0: commit or stash your changes first" >&2
  exit 1
fi

edit() { sed -i.bak -E "$2" "$1" && rm "$1.bak"; }
edit pyproject.toml "s/^version = .*/version = \"$version\"/"
if [[ "$version" != *rc* ]]; then
  edit CHANGELOG.md "s/^(## \[$version\] - ).*/\1$(date -u +%F)/"
  edit ROADMAP.md "s/^(\| $version, )[0-9-]+/\1$(date -u +%F)/"
fi
pixi run ci
pixi run build
git diff --quiet || git commit --all --message "Release v$version"
git tag --annotate "v$version" --message "Release v$version"
echo "v$version is ready. To publish it: git push origin main v$version"
