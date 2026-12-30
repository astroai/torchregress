# AGENTS.md

Notes for coding agents. Read [CONTRIBUTING.md](CONTRIBUTING.md) first: it has the commands, the conventions of the
API, and how to add a loss, a test or a page of the docs. This file adds what an agent gets wrong without it.

torchregress (lower case) is a PyTorch library for regression: losses, predictive distributions, scores, conformal
prediction, calibration and inference.

## What goes where

| Repository | Holds |
|:--|:--|
| **torchregress**, this one, public | the library, its docs and its tests |
| **torchregress-harness**, private | comparisons with other software, dataset loaders (`trdata`), the agent-usability suite |
| **torchregress-research**, private | papers, their experiments and unpublished methods (`trlab/`) |

- **Unreleased research stays private.** Method code for a paper without a posted preprint lives in `trlab/`, never
  here, not even under `torchregress.experimental`. It moves to `torchregress.experimental` when the preprint is
  posted, or when others have published the method.
- The README and the docs do not link to the private repositories, and do not name unpublished work.
- The library is not about astronomy: no FITS, no qp, no survey formats. It has to be easy for astronomers, so
  recipes in the docs show them with other packages.

## Judging a method

By its soundness in theory for what the code does, then by its use: citations, and whether later work finds that it
helps. A sound and established method belongs in the library, a published but young one in
`torchregress.experimental`, and the rest is dropped. A method that is worse than the plain loss in a fair check does
not stay because it has a paper. Write from the paper: code under the GPL or a non-commercial licence cannot be copied
into this MIT library.

## Layout of `src/torchregress`

| Package | Holds |
|:--|:--|
| `distributions/` | families, the seven operators, `quantile`, `interval`, `to_table`; `pytree.py` registers every distribution |
| `losses/`, `metrics/`, `models/` | what trains, what scores, and the networks that some losses need |
| `conformal/`, `calibration/`, `ensemble/`, `test_time/` | steps after training; `estimators.py` is the scikit-learn interface |
| `joint/` | several targets: `JointPredictive`, copulas, regions, recalibration, `JointRegressor` |
| `inference/`, `algorithms/` | estimates of parameters; IRLS, SIMEX, regression calibration |
| `experimental/` | younger methods, one module each |
| `utils/`, `viz/` | bases, shared helpers; plots (needs matplotlib) |

A new family of distributions needs `_register(...)` in its module, or `vmap`, `tree_map` and the operators do not see
its parameters.

## Easy to miss

- Breaking changes are welcome before 1.0, but **no aliases, shims or deprecation warnings**. Every name that goes
  gets a line in the changelog that says what replaces it.
- Imports are direct. No `try: import x` with a flag: a missing package fails at the import.
- Whatever a user hands in goes through `to_tensor` of `utils/numerics.py` once: it reads tensors, arrays, lists,
  frames and series, read-only ones too (`as_float` and `as_like` build on it). Its type is `ArrayLike`; `Tensor` in
  a signature means a tensor, as for what a network returns.
- A docstring opens with a plain sentence that says what the thing is, then has the formula, and names every argument
  under `Args:`. The reference is made of them, and the tests check that no argument is left out.
- An estimate from a formula with a rounding risk (weighted quantiles, cumulative sums) is computed in float64.
- `utils/numerics.py` has the helpers that every module shares: `to_f64` and `work_dtype` (Apple GPUs have no double
  precision), `full_precision` (a function that must not run in half precision) and `seeded` (a block with its own
  random numbers, which gives the caller's state back on every device).
- Check the claim before writing it. Numbers in the docs come from the code of the page, and "state of the art" does
  not appear in them.
- **Check every arXiv id and DOI** against its title and authors. An audit in December 2026 found about 30 that
  pointed at other papers, or at none.
- `docs/api/` is generated: `python scripts/gen_api_pages.py`. `docs/benchmarks/` is generated in the harness.
- `docs/assets/` holds figures that `tools/render_figures.py` writes, with the printed outputs of the pages, and
  pictures of `tools/draw_pictures.py`; run the first for the pages you changed.

## Before you push

Run `pixi run ci`. For a small local change this is enough:

```bash
pixi run lint
pixi run typecheck
pixi run pytest <the tests of what you changed>
```

Where to test (seb, 2026-12-24): CANFAR or narval first, the maintainer's Mac if really needed, GitHub last. A push to
main starts no GitHub test; the CI runs on a pull request or by hand (`workflow_dispatch`). Do not open a pull request
only for an unused import or white space.

## Env hygiene

- Prefer `pixi run` / `pixi run python` over bare `python3` when Pixi exists.
- Never `pip install --user` or install into `~/.local` / `$HOME/.local` (esp. CANFAR `/arc/home`).
- Headless/batch: `export PYTHONNOUSERSITE=1` and `unset PYTHONPATH`.
- On CANFAR: read skill `canfar-lab-workflow` (mounts, quotas, resources, headless, ports).
