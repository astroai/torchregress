#!/usr/bin/env bash
# Build the published site in site_pages/: `pixi run bash scripts/build_docs_pages.sh`.
#   /       stable: the newest release vX.Y.Z before this commit, or this commit before the first one
#   /edge/  edge: this commit, with a banner (overrides/main.html)
# Stable takes docs/benchmarks/ from this commit too: those pages report a dated run, not a release.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
url="https://astroai.github.io/torchregress"
out="$PWD/site_pages"

# build TREE URL NAME CHANNEL DESTINATION
build() (
  cd "$1"
  sed -e "s|^site_url = .*|site_url = \"$2\"|" -e "s|^site_name = .*|site_name = \"$3\"|" \
    zensical.toml > zensical.pages.toml
  printf '\n[project.extra]\ndocs_channel = "%s"\n' "$4" >> zensical.pages.toml
  zensical build --clean --strict -f zensical.pages.toml
  mkdir -p "$5"
  mv site/* "$5"
  rm -r site zensical.pages.toml
)

rm -rf "$out"
stable="$(git tag --merged HEAD --sort=version:refname | grep -Ex 'v[0-9]+\.[0-9]+\.[0-9]+' | tail -n 1 || true)"
tree="$(mktemp -d)"
git worktree add --quiet --detach "$tree" "${stable:-HEAD}"
rm -rf "$tree/docs/benchmarks"
cp -r docs/benchmarks "$tree/docs/"
build "$tree" "$url/" "torchregress" stable "$out"
git worktree remove --force "$tree"
build . "$url/edge/" "torchregress (edge)" edge "$out/edge"
echo "$out: stable is ${stable:-HEAD}, edge is $(git rev-parse --short HEAD)"
