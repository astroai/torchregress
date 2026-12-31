#!/usr/bin/env bash
# Build the published site in site_pages/: `pixi run bash scripts/build_docs_pages.sh`.
#   /       stable: the newest release vX.Y.Z before this commit, or this commit before the first one
#   /edge/  edge: this commit, with a banner (overrides/main.html)
# Stable takes from this commit what does not belong to a release: docs/benchmarks/, which report a dated run,
# and the look of the site (home page, styles, pictures of the theme, tag line, logo). The home page must then
# link only to pages that the newest release has, or the strict build stops.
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
for part in benchmarks index.md stylesheets assets/home assets/images; do
  rm -rf "$tree/docs/$part"
  cp -r "docs/$part" "$tree/docs/$part"
done
line() { grep -m 1 -E "^$1 = \"" zensical.toml; } # logo: the first one is the theme's picture
sed -e "s|^site_description = .*|$(line site_description)|" -e '/^logo = "assets/d' \
  -e "s|^favicon = .*|$(line favicon)\\
$(line logo)|" "$tree/zensical.toml" > "$tree/zensical.look.toml"
mv "$tree/zensical.look.toml" "$tree/zensical.toml"
build "$tree" "$url/" "torchregress" stable "$out"
git worktree remove --force "$tree"
build . "$url/edge/" "torchregress (edge)" edge "$out/edge"
echo "$out: stable is ${stable:-HEAD}, edge is $(git rev-parse --short HEAD)"
