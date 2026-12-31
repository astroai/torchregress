# Roadmap

| Release | What it brings |
|:--|:--|
| 0.3.0, 2026-11-04 | First release on PyPI |
| 0.4.0, 2026-12-05 | Joint predictions of several targets; the same results on CPU and GPU |
| 0.5.0, 2026-12-13 | Conformal prediction and experimental methods in packages of their own |
| 0.7.0, 2026-12-29 | Predictions are `torch.distributions` objects that compose: seven operators, post-hoc steps that chain, storage as tables. Fewer names, one way to do each thing, and new docs. It includes what 0.6 would have been |
| 0.7.1, 2026-12-30 | Repairs of `EstimatingEquationPPI` and `DistributionPPI`: they find the solution from rough starts, and poor predictions no longer spoil it |
| 1.0 | The API is frozen, after two minor releases in a row without an unplanned breaking change, with every family of methods benchmarked |

1.0 is a promise about the API, not about features. Until then a release can rename or remove things, and the
[changelog](https://github.com/astroai/torchregress/blob/main/CHANGELOG.md) maps the old names to the new ones.
