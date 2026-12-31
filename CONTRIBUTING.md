# Contributing

## Set up

torchregress uses [pixi](https://pixi.sh). Python 3.13 is the default; 3.12, 3.14 and 3.15 are tested too.

```bash
pixi install
pixi run format       # ruff
pixi run lint         # ruff
pixi run typecheck    # ty
pixi run test         # one file: pixi run pytest tests/losses/test_robust.py
pixi run docs         # strict build of the site
pixi run ci           # what the CI runs: all of the above and the timings
```

`pre-commit install` runs the formatter and the file checks at each commit.

## What belongs in the library

- **Methods that are sound and in use.** The theory holds for what the code does, the paper is published, and
  others use it. Younger methods go to `torchregress.experimental`, where names can change in any release.
- **One name for each thing.** Nothing that PyTorch already does, and nothing that a composition of the six
  operators of `torchregress.distributions` already gives: a recipe in the docs is enough.
- **No training loops, dataset downloaders or file formats.** Recipes show them with other packages.
- **No aliases before 1.0.** A better design replaces the old one, and the changelog maps the old names to the
  new ones. `tests/public_api.txt` lists every name, argument and default, and a test fails when one changes:
  `pixi run python scripts/public_api.py` prints the difference, and `--write` accepts it.

## Conventions

| | |
|:--|:--|
| Prediction | a `torch.distributions.Distribution`; draws come first, `[S, n]` or `[S, n, d]` |
| Loss | a module, `loss(y_pred, target, mask=None, weights=None)`; the parameters are on the last axis of `y_pred`, `loss.n_outputs` is its width and `loss.distribution(y_pred)` the prediction |
| Metric | a function, `metric(pred, y, *, mask=None, weights=None, reduction="mean")`; several results come as a dict |
| Post-hoc step | an object with its options in the constructor: `step.fit(pred, y)`, then `step(pred)` returns a distribution; fitted attributes end in `_` |
| Estimate | the distribution of its uncertainty, so `interval(estimate, alpha=0.1)` is the confidence interval |
| Mask | `True` = observed; a masked entry counts for nothing, even if it is NaN |
| Mean | the weighted mean over the observed entries, `sum(w * loss) / sum(w)` |
| Names | `alpha` is a miscoverage; counts are `n_outputs`, `n_targets`, `n_components`; layer widths are `hidden_dims` |
| Random numbers | training uses the global generator of torch; a metric takes `seed=0` |

Losses and fitted steps run under `torch.compile(..., fullgraph=True)`: check the values of a tensor only behind
`utils.validation._values_checked()`.

## Add a loss, a metric or a step

1. Write it with a docstring that has the formula, the paper and an example. A loss of one entry subclasses
   `BaseLoss` and defines `elementwise`; one that fits a distribution subclasses `DistributionLoss` and defines
   `distribution`.
2. Add it to the `__all__` and the docstring of its package.
3. Test it against theory: a closed form, SciPy, scoringrules, or the known answer of a simulation. One entry in
   `tests/cases.py` adds it to the shared tests of masks, weights, gradients, `torch.compile` and GPUs.
4. Give it a line in a guide and an equation on a math page, then run
   `pixi run python scripts/gen_api_pages.py`.

## Docs

- **Guides** start with code that runs, then say which method to use. The tests run every Python block, from top
  to bottom of its page. Code lines have at most 88 characters.
- **Examples** show one problem, most often on real data: a short program, a figure, and two or three things to take
  away. A new page goes into `GALLERY` of `tools/render_figures.py` and into `zensical.toml`.
- **Outputs and figures** come from these runs. An empty `text` block below a Python block receives what it prints,
  an image below it the figure in `fig`: `pixi run python tools/render_figures.py guide/plots` writes both. Let the
  code say what a number is, as in `print(f"90% intervals hold {share:.0%}")`, and do not repeat it in the text.
  Print numbers that every computer finds alike, no p-values and no counts of iterations: the tool warns of others.
- **Pictures** without their code on the page (home, concepts, math) come from `tools/draw_pictures.py`.
- **Math pages** are complete: the formula with its number, the property that justifies it, its conditions and its
  reference. Inline math is `\(x\)`; display math is `$$` on lines of its own.
- **API pages** come from the docstrings alone. These are reST for math and links (`:math:`, `:class:`) with
  `Args:`, `Returns:`, `Example:` and `References:` sections.
- **References:** open every arXiv id and DOI, and compare its title and authors with what you cite.
- **Benchmarks** (`docs/benchmarks/`) are generated from a dated run. Do not edit them.

The published site has two channels: [stable](https://astroai.github.io/torchregress/), the newest release, and
[edge](https://astroai.github.io/torchregress/edge/), the tip of `main`. `scripts/build_docs_pages.sh` builds both.
The home page, the styles and the logo of stable come from `main` too.

## GPU tests

`tests/test_device_parity.py` compares every loss, metric and step between the CPU and a GPU. Without one, as in the
CI, `tests/accelerator.py` emulates it: a tensor that the library left on the CPU fails there too. On a Mac,
`TORCHREGRESS_TEST_DEVICE=mps pixi run pytest tests/test_device_parity.py` takes the Apple GPU. Before a release,
`pixi run -e cuda test-cuda` runs the whole suite on a machine with a GPU and writes a report to commit in
`reports/cuda/`.

## Release

See [Releasing](https://astroai.github.io/torchregress/project/releasing/).
