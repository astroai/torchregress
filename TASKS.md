# TASKS

Handoff log for work driven from the pixels-to-cosmo project (cosmodist,
torchsky, torchregress). Newest first.

## 2026-12-30: estimating equations that arrive

Done in `inference.EstimatingEquationPPI` and `DistributionPPI`, found by cosmodist's
distance-redshift fits with 0.7.0, of which every fifth stopped before the solution: the solver,
the choice of the power, the standard errors of a tuned fit, and the rare last bin of a
histogram (`CHANGELOG.md`). It is in `main` and comes with the next release.
cosmodist's `pixi.lock` can move to `49a8995` or later; with 0.7.0 its fits would get worse.

- The solver and the power were chosen on 243 nonlinear fits, nine likelihoods from rough starts
  and 192 kinds of linear data. The squared error is 3% above that of the best fixed power on
  average there, and 60% at worst.
- Known and left: predictions that make a mistake too rare to show in any labelled row bias the
  estimate, and no standard error tells.

## 2026-12-26: what noise alone does, with few blocks

Done: `inference.null_outcomes` makes outcomes without any effect, by giving what
the confounders leave of whole blocks random signs (the wild cluster bootstrap),
and `partially_linear_effect` takes many outcomes at once (`y [n, R]`) with a
model that fits them all in one go. cosmodist needs both: its maps of distance
offsets have some 150 cells of sky, but an area of the map only 4 to 30 of them.
Without any effect and at a level of 10%, 390 simulations each: 12 blocks, one
effect: the formula rejects in 34%, the draws in 10%; 20 blocks, three effects:
46% and 10%; 50 blocks, three effects: 22% and 9%. The scatter of the draws is
that of the estimates, or up to 15% more; the formula gives 66 to 93% of it.

Later the same day, documentation and a test: the draws hold a true effect as if
it were noise. So compare statistics with the error of their own draw (`mean /
stddev`), or the test loses its power (on cosmodist's sky, an offset of 3.6 errors
in one area of eight: found in 19% against 62% of the cases at a level of 10%),
and take the estimate off `y` before you draw for the error of an effect.

- Checks: ruff, `ty check src` as before, the tests of effects, units,
  docstrings, API pages, public API, docs text and docs code (the page
  `examples/time-series` needs statsmodels, which is not installed here).

Open questions: none. It changes the library, so the next candidate of 0.7.0
holds it.

## 2026-12-26: candidates of 0.7.0

The candidates were commits of the main branch of `sfabbro/torchregress`, with their
version in `pyproject.toml`. The maintainer releases `0.7.0` from `astroai/torchregress`
(`docs/project/releasing.md`). What comes after it goes under `## [Unreleased]` in
`CHANGELOG.md`.

In `0.7.0`, after the last candidate: `EstimatingEquationPPI` where a coefficient fits its gold
rows exactly, such as a category with one labelled row. The standard errors of all coefficients
were zero, or the estimate stayed at its start; the equations are now solved without a division
by a variance of zero. `DistributionalConformal` covered too few targets (78 to 87% for 90%) if
most rows had quantiles that are all equal and 15 to 30% of those were wrong, or if many counts lay
far beyond their rates. Joint regions of counts had boxes and volumes that were too small. The CI
can run the tests on Apple silicon.

In `0.7.0rc4`: the gradient of a CRPS, a mean or a spread that has no formula. It was wrong, or
zero, where a density is infinite at a limit, for a narrow component, for a target beyond a
limit or exactly at one, and for predicted draws or counts in other units. Models trained with
`CRPSLoss` on truncated, censored, shifted or mixed laws will change; the scores move by less than
0.1%, except for log-normal laws with a log-spread above 4. The density of a calibrated prediction
plus noise was up to 10% off, and its CRPS stopped with an error in single precision. With noise,
the gradient by the location of a law with an infinite density at its end, as a Gamma with a small
shape, was up to 1e10 times too large, and an outlier under a log-normal law got a log density of
-1.6 million in place of -122. The gradient through `LabelShift` was NaN for a law with a limit, and
an `Empirical` that it corrected had a wrong CDF where the edge of a bin fell on draws, as with
whole numbers; its draws have exact weights now. So have those of a mixture of `Empirical`s, whose
intervals were too narrow for few draws. `PITCalibrator` moved draws far away where targets lie
just below draws that end in many equal values. The limit that `0.7.0rc3` put on the spreads of
`GaussianCopulaSplineLoss` also shrank the one that a target has of its own: train such a model
again. Every `fit` works under `torch.no_grad()`, and predictions in half precision are scored in
single precision. `concordance_index` also counts the pairs whose first target is an upper limit.

In `0.7.0rc3`: `condition(p, dims, values)` gives the other targets once some are known.
`JointRegressor()` with at most 2,000 rows trains in five folds and adds a Gaussian process; it
takes about 2.5 times as long, and `cv=None` keeps one split. Its predictions are on the device
of the rows that you give it: for many rows on a GPU, `model.predict(x.cuda())`. Masks and
weights whose rows do not match the predictions raise an error, where some were broadcast in
silence before. Importing the library leaves PyTorch's checks of distributions on: a law with
NaN for a missing label, as in `LatentLabelLoss`, now needs `validate_args=False`. And every
`fit` refuses a missing target, unless it learns from the others, as `JointRegressor` does.

In `0.7.0rc2`, for users of `DirichletCalibrator`: its penalty is chosen from the rows by
default, and with few rows it is temperature scaling. The fixed penalty of 1 made good
predictions worse below about K^2 rows for K bins. The choice takes about three times as
long as one fit; `penalty=1.0` is still one fit, with a free temperature.

## 2026-12-26: several effects at once, and neighbours that are alike

Done: `partially_linear_effect` takes several inputs of interest (`t [n, T]`, one
`MultivariateNormal`) and `blocks=` of rows with dependent noise (Liang & Zeger
1986). cosmodist needs both: how far galaxies look in many areas of the sky, or
along a direction, once the unknown effect of seeing and depth is off, with
patches that resemble their neighbours. With 60 blocks of ten rows the joint 90%
region holds the truth in 80 to 95% of 200 simulations, and in less than half of
them if the blocks are not told.

- Checks: ruff, `ty check src` (89 diagnostics, as before), the tests of effects,
  units, docstrings, API pages, public API and docs text. Others not run.

Open questions: none. A small number of blocks (under 40) would need the
correction of Bell and McCaffrey for blocks (CR2), which is not there.

## 2026-12-26: a histogram with mass in the wrong bins

Done: `calibration.DirichletCalibrator` (Kull et al. 2019) corrects the masses of
a `Histogram` with the targets of held-out rows, whichever bins it confuses, and
takes labels that may be wrong (`inlier_prob=`). cosmodist needs it: its networks
give a galaxy the chances of 40 redshifts, and in fields they never saw these put
galaxies of z 1.1 at 0.65 up to five times too often. There, with 16,000 to
130,000 spectra, the log loss on the other half of a field falls from 2.02, 1.93
to 1.78, 1.70 (DEEP2-3). Checked against Bayes' rule and scikit-learn. A sum over
all pairs of bins needs rows: about 2 K^2 for K bins, or several penalties.

- Checks: ruff check and format, `ty check src` as before, the tests of
  calibration, and of compile, memory, devices, docstrings, API pages and docs
  text for the new step. Others not run: no change touches them.

Open questions: none.

## 2026-12-24: no GitHub tests at a push to main

Done: seb asked for tests on CANFAR or narval first, his Mac if really needed,
GitHub last. The workflows start on a pull request, on a release tag, or by
hand; the docs site builds only upstream. The rule is in AGENTS.md.

## 2026-12-24: recalibration, faster and saved (fa9144a)

Done, from the same audit of cosmodist:

- Quantiles of a Student-t, a skew-normal, a skew-t and a gamma are solved once
  for each distinct shape and level: a million Student-t intervals take 0.6 s
  instead of 43 s (2f37473).
- A recalibrated CDF is 0 and 1 at the ends of the support. It stopped at 0.998
  for bounded laws, and one calibration target exactly at an end turned every
  value into NaN (8407aa7).
- `PITCalibrator` and `BinnedPITCalibrator` are 1.2 to 2.8 times faster, about
  the speed of 0.5 (261c8e8).
- `state_dict()` and `load_state_dict()` on the six fitted calibrators, so that
  cosmodist no longer writes their private attributes (fa9144a).
- Checks: ruff check and format; calibration, conformal, distributions, joint,
  inference, API contracts, estimators, compile, memory, docstring and docs
  tests (2,320 passed, 14 skipped, 3 expected failures); `gen_api_pages.py`
  changes nothing; `ty check src` as before. Losses, models, metrics and viz
  tests not run: no change touches them.
- cosmodist's lock moves to this revision.

Open questions: none.

## 2026-12-24: estimating equations for the cosmology fit (4b3cf20)

Done, all in `inference.EstimatingEquationPPI`, found by the audit of cosmodist:

- A fit whose rows do not identify every parameter raises, and names the
  direction. Before, the pseudo-inverse returned a point and a finite
  covariance (82d8d2d).
- A step that leaves the domain of the score (a negative matter density, for
  one) is shortened instead of ending the fit; 5 to 29 % of realistic small
  samples failed on it (2e4cb9a).
- Rounding errors no longer stall the solver when there are more equations than
  parameters: `converged` came out false after 50 steps of 25 halvings each. A region
  of cosmodist's cosmology fit with 20,000 rows takes 2 s per point instead of 14
  (bc5e99a).
- `labeled_pred_mask`: gold rows without a prediction count with their label
  alone (a980276).
- `PPIEstimate.balance`, `balance_pvalue` and `n_eff`: does the predicted score
  agree between the gold and the unlabelled rows, and how many rows is each
  sample worth after its weights (7ddc01f).
- `external`: independent Gaussian measurements of functions of the same
  parameters, such as BAO distances. The region statistic leaves their misfit
  out, so its degrees of freedom stay the parameters of interest (4b3cf20).
- Why: with gold and unlabelled rows of different depth and default weights,
  the 95 % region of cosmodist's `distance_redshift_ppi` covered the truth 2 to
  57 % of the time. Weights `pi(x)` on the unlabelled rows restore 96 %;
  `balance` shows the problem before it costs a run.
- Checks: ruff check and format; inference, public API, docs reference and docs
  text tests (172 passed), code in docs and docstrings about inference (12
  passed); `ty check src` as before (14 errors, 118 warnings, none in the
  changed file); `gen_api_pages.py` changes nothing. Full suite not run.

Open questions: none.

## 2026-12-10: doubly robust self-training loss

Done:

- `semi_supervised.doubly_robust_pseudo_loss` (Zhu et al. 2023,
  arXiv:2306.00265): labelled loss plus `weight` times (pooled teacher loss
  minus labelled teacher loss), `pool="all"` (paper) or `"unlabeled"`, Hajek
  labelled means with optional `a/pi(x)` gold weights. API doc row, catalog
  entry, regenerated reports, changelog.
- Why: cosmodist's AGENTS (seb, 2026-12-10) lets teacher pseudo-labels train
  local networks only through this rectified loss, so a wrong teacher cannot
  pull the fit away from the labels (cosmodist
  `plans/2026-12-10-darkglow-nz-everywhere.md`, stage 3). Label-shift EM for
  the same plan already exists (`test_time.estimate_target_prior_em`).
- Checks: ruff check and format; semi-supervised, catalog, catalog-render,
  docs-claims, docs-snippet and API-consistency tests (51 passed). Pixi is
  not installed in the cloud session, so `pixi run ci` and typecheck did not
  run; tests ran in a scratch venv.

Next: cosmodist wires it into `p2c_darkglow.py` with fold-nested teachers.

Open questions: none.

## 2026-12-05: binned PIT calibration (0561c8e)

Done:

- `calibration.BinnedPITCalibrator`: one `PITCalibrator` per cell of a grid of
  covariate quantile bins (Mondrian-style), `levels(probs)` for per-cell
  recalibrated interval levels; `PITCalibrator.inverse(probs)`. Docs
  (`docs/methods/calibration.md`, API table), catalog entry, regenerated
  reports, changelog.
- Why: DarkGlow redshift PDFs (cosmodist p2c) are too wide for mid-width
  predictions and about right for the narrowest and widest, so one global PIT
  map over-narrows the deep fields. Binning on predicted width and redshift
  fixes that on a held-out test.
- Checks: lint, format, docs strict build and quality audit, calibration and
  catalog/docs tests (311 passed). `pixi run typecheck`: 73 diagnostics, the
  same as before this change.

Next:

- cosmodist uses it once its lock moves to a torchregress commit at or after
  0561c8e (also brings `block_bootstrap_ci`, below).

Open questions: none.

## 2026-12-01: block bootstrap (800a8ef)

Done:

- `metrics.block_bootstrap_indices` and `metrics.block_bootstrap_ci`: block
  (cluster) bootstrap, any scalar or vector statistic of row indices, paired
  comparisons on shared draws. Docs in `docs/metrics/distribution.md`
  ("Block bootstrap for dependent rows"), API table, changelog, parity
  registry (no external library reference: scipy's bootstrap is iid only).
- Checks: lint, docs (strict build and quality audit), full test suite.
  `pixi run typecheck` reports 71 diagnostics, all from before this change.

Next:

- cosmodist `p2c.anchor_eval` still has its own copy (HSC patches as blocks).
  Switch it to `block_bootstrap_ci` once cosmodist's lock and its CANFAR env
  move to a torchregress commit at or after 800a8ef.

Open questions: none.
