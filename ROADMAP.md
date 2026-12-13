# Roadmap

0.3.0b1 was the API cut; 0.3.0, the release that made that API correct, fast and
documented, shipped on PyPI on 2026-11-04. One public name per behavior.
Compatibility aliases are not added back.

| Release | Theme | Contents | Done when |
|:--|:--|:--|:--|
| 0.3.0b1 (shipped) | Clean API | One name per behavior. Removed duplicate exports, no-op arguments, and agent clutter. Dependency floors match the lockfile. Pre-release tags publish to TestPyPI only. | `pyproject.toml` says `0.3.0b1` and tag `v0.3.0b1` exists |
| 0.3.0 (shipped 2026-11-04) | Correct, fast, documented | Bug fixes and performance work on the code that already exists. Docs that match the code. Harness parity. No new methods. No compatibility shims. Example pairs that differ only by dataset share one script (`--dataset`). | `pip install torchregress` works on Linux and macOS, Python 3.12–3.14, and the harness release run is green |
| 0.4.0 (2026-12-05) | Joint predictions, GPU equality | `torchregress.joint`: joint predictive distributions, the `JointRegressor` estimator, joint conformal regions, recalibration and diagnostics; every multi-target head reaches it through `as_joint`; marginal ratio estimation for parameters of interest among nuisances (`inference.MarginalRatioEstimator`). Self-hosted CUDA runner, CPU–CUDA equality for every loss and metric, OOM guard, MPS decision, bf16/fp16 where it is safe | Every loss and metric passes CPU–CUDA equality: met on 2026-11-28 on a CANFAR GPU (751 parity tests, and the full suite on CUDA: 6,349 passed; `reports/cuda/20261128_86fbf8b.txt`); release tree re-checked on 2026-12-05 (755 parity tests, full suite on CUDA: 6,651 passed; `reports/cuda/20261205_c1186a6.txt`); `torchregress.joint` also fits and samples on MPS |
| 0.5.0 (2026-12-13) | Lean, stable API | No new stable methods (research-track additions only, under `torchregress.experimental`). Conformal predictors in `torchregress.conformal`; research-track code under `torchregress.experimental` (no deprecation promise); WALDO in `inference`; `method_catalog` private; duplicate exports, thin aliases and helper exports removed; `NonExchangeableConformalRegressor` removed. README and docs map stable modules first. No compatibility shims: CHANGELOG lists every moved name | Full suite and the CUDA equality gate pass on CANFAR: met on 2026-12-13 (755 parity tests, full suite on CUDA: 6,653 passed; `reports/cuda/20261212_a6307ab.txt`); harness, research and cosmodist import from the new paths |
| **0.6** (next) | Estimators, structured outputs | scikit-learn-style wrappers for the most-used families (moved from 0.5); censored and errors-in-variables tutorials for survey data | The harness sbi and pzflow one-liners work; harness rows for each tutorial |
| 1.0 | API freeze | Two minor releases with no unplanned breaking change. Every method family benchmarked. Software paper with the harness paper | No unplanned breaking change from 0.5 to 0.6 |

## 0.3.0 docs and harness work

Exception, decided 2026-11-03: the multi-source Gaussian losses and calibration heads,
`GaussianCopulaSplineHead`, and `PoissonGaussianLoss` landed after the beta and ship in
0.3.0. Nothing else new lands before the tag.

Done for 0.3.0:

- Example pairs that shared a harness and differed only by data source are one script
  each with `--dataset {synthetic,diabetes}`: causal, censored, EIV, multimodal,
  noisy-label, OOD selective prediction, ordinal, and uncertain-ground-truth comparisons.
- The overlapping loss, conformal, contrastive-flow, count, Bayesian-linear-head, and
  Wasserstein-bound demos are one script per topic, variants behind a flag.
- External-library comparators are torchregress-harness suites (`conformal`,
  `bayesian_linear`, `tweedie`); the SAGE-Reg Higgs script is in torchregress-research.

## After 0.3.0

Not scheduled inside 0.3.0: a shift-adaptation product surface (covariate shift, label shift, selection bias, calibration drift) beyond the test-time primitives that already exist; a model-card report from `health.py`; a hosted leaderboard.

1.0 is a promise about API stability, not about features.
