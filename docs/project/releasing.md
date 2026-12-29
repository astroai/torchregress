---
icon: lucide/package-check
---

# Releasing

Pushing a tag publishes the package. `vX.Y.Z` goes to PyPI; a candidate, `vX.Y.ZrcN`, goes to TestPyPI. GitHub
Actions builds the package, installs the wheel on Linux and macOS with Python 3.12 to 3.15, and publishes it with
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/): there is no token to keep. On a fork, a tag only
builds and tests the package.

## Release

1. **GPU.** Run `pixi run -e cuda test-cuda` on a machine with a GPU and commit the report that it writes in
   `reports/cuda/`.
2. **Mac.** For a pull request named `Release X.Y.Z`, or when you start it by hand, the CI runs the tests on Apple
   silicon too.
3. **Changelog.** Move the notes under `## [X.Y.Z] - YYYY-MM-DD`, leave `## [Unreleased]` empty, and set the links at the
   end of the file. Add the release to `ROADMAP.md` too. The script below sets both dates.
4. **Candidate**, for a large release:

    ```bash
    ./scripts/release/prepare_release.sh X.Y.Zrc1
    git push origin main vX.Y.Zrc1
    ```

    Then install it in a new environment, with its dependencies from PyPI:

    ```bash
    pip install --index-url https://test.pypi.org/simple/ \
        --extra-index-url https://pypi.org/simple/ torchregress==X.Y.Zrc1
    python scripts/release/smoke_install.py
    ```

5. **Release:**

    ```bash
    ./scripts/release/prepare_release.sh X.Y.Z
    git push origin main vX.Y.Z
    ```

    Once `main` has the new version, the [release page](https://github.com/astroai/torchregress/releases/new) of GitHub
    can make the tag too.

6. Look at **Actions → Release**, then at [PyPI](https://pypi.org/project/torchregress/). The documentation of the new
   version follows when that workflow has ended.

`prepare_release.sh` sets the version in `pyproject.toml` and the date of a release, runs what the CI runs, builds and
checks the archives, commits and tags. The workflow stops when the tag does not match the version of its commit.

## Set up once

| Where | What |
|:--|:--|
| [PyPI](https://pypi.org/manage/project/torchregress/settings/publishing/) | A GitHub publisher with owner `astroai`, repository `torchregress`, workflow `release.yml`, environment `pypi` |
| [TestPyPI](https://test.pypi.org/manage/account/publishing/) | The same with environment `testpypi`. Before the first candidate, add it as a pending publisher for the project name `torchregress`: that candidate then creates the project |
| GitHub, Settings → Environments | `pypi` and `testpypi`, open to the tags `v*`, with a reviewer for `pypi` |
| GitHub, Settings → Pages | Source: GitHub Actions |

## If it fails

- **Trusted publishing is refused:** the owner, repository, workflow or environment on PyPI differs from the table.
- **The tag does not match the version:** make the commit and the tag together, with `prepare_release.sh`.
- **The archives are refused:** `pixi run build` runs the same checks on your machine.
