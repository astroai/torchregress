---
name: stats-uq
description: Statistics-principled uncertainty quantification — conformal coverage checks, proper scoring rules, calibration plots, PIT diagnostics, post-hoc calibration
metadata:
  domains: statistics, uncertainty-quantification, astronomy
---

# Stats-principled UQ

The ecosystem's UQ standard (extends science-core): **calibration over
confidence**, proper scoring, honest coverage, reproducibility. torchregress
is the shared implementation (losses, metrics, calibration, viz); torchz and
uspm reuse it. API names below are the current public surface — verify
signatures with `help()` / docstrings against the installed torchregress
version before writing code.

## 1. Report calibrated intervals with conformal prediction

Split conformal (CQR-style), calibration on a held-out split ONLY:

```python
from torchregress.conformal import SplitConformal
from torchregress.distributions import contains, interval

cp = SplitConformal(alpha=0.1).fit(y_pred_cal, y_cal)  # calibration split — never train
pred = cp(y_pred_test)                 # a distribution carrying the calibrated level
lower, upper = interval(pred)          # the 90% conformal interval (Tensor, Tensor)
covered = contains(pred, y_test)       # bool per row
```

Rules:

- The calibration split is held out; tuning `alpha` on the test set is
  leakage and must never happen.
- Predictions are `torch.distributions` objects. `CQR` takes any predictive
  (its central interval) and adapts the width to it, which is what
  heteroscedastic data need; `SplitConformal` on point predictions gives one
  width for all rows.
- For multimodal predictive densities, `CTI` (density level sets) beats
  interval CQR; read its docstring before defaulting to interval form.
- Post-hoc steps chain as calls (`cp(vts(pred))`), and a conformal fit refuses
  rows that a step upstream was fitted on. Fit each step on its own rows, or
  pass `cv=K` to the conformal fit to cross-fit the steps upstream (CV+).

## 2. Coverage checks (non-negotiable)

Verify on the TEST set, never the calibration set:

```python
from torchregress.metrics import (
    coverage,                                    # fraction of rows inside the interval
    interval_score,                              # Winkler score (sharpness + coverage penalty)
    interval_width,
    pit,                                         # F(y) per row
    pit_ks,                                      # distance of those levels from uniform
)

coverage(pred, y_test)                           # a conformal output: its calibrated level
coverage(dist, y_test, alpha=0.1)                # any distribution: its central 90% interval
```

- Empirical coverage must match the stated alpha within sampling error.
- Report `interval_score` AND mean width — coverage alone is meaningless (a
  trivially wide interval hits any coverage).
- PIT check: for a calibrated predictive distribution, PIT values are
  ~ Uniform(0,1); test with `pit_ks`. U-shaped PIT = overconfidence,
  ∩-shaped = underconfidence.

## 3. Proper scoring rules

- Full predictive distribution: `crps(dist, y)` (closed form for Normal,
  Gaussian mixtures, quantile and histogram predictives) and `nll(dist, y)`,
  from `torchregress.metrics`. `report(dist, y)` runs every score that applies.
- Quantile heads: `MultiQuantileLoss` for training; its `distribution(output)`
  sorts the quantiles, so they never cross.
- A point metric (MSE/MAE) is never the headline for a science claim.

## 4. Calibration diagnostics and plots

- Metrics (`torchregress.metrics`): `calibration_error`,
  `marginal_calibration_error`, `coverage_by_group` and
  `conditional_coverage_gap` (is the coverage the same everywhere?).
- Plots (`torchregress.viz`): see `docs/guide/plots.md`.
- Post-hoc fixes (fit on the CALIBRATION split, apply to test — never refit
  on test): `VarianceTemperatureScaler`, `IsotonicMeanCalibrator`,
  `PITCalibrator`. Each is `fit(pred_cal, y_cal)`, then called on test
  predictions, and returns a distribution.

## 5. Measurement errors, upper limits and storage

- Known label errors: train on `nll(convolve(pred, Normal(0, err)), y)`, so
  the model fits the noise-free target (`torchregress.distributions`).
- Upper limits: `censor(pred, low=limits)` scores a row with `y = limit` by
  `F(limit)`; combine with `convolve` for limits on noisy measurements.
- Ensembles: `mixture(member_predictives, dim=0)`.
- Store predictions with `to_table(dist, kind)` and read them back with
  `from_table`; torchfits writes the columns and metadata to FITS as they are.
- Worked example: `docs/guide/compose.md`.

## 6. Semi-supervised and shift-aware calibration

- Covariate shift with unlabelled target inputs: estimate density ratios
  (`DensityRatio`, test_time/) and pass them to the conformal
  fit and call: `SplitConformal(alpha).fit(pred_cal, y_cal, weights=w_cal)`,
  then `cp(pred_test, test_weights=w_test)`.
- Label shift: `LabelShift` corrects the predictions. Report both
  in-distribution and shifted coverage.

## Application per repo

- **torchregress** — the canonical implementations; every new loss/metric
  ships with a test that verifies calibration empirically (simulated ground
  truth where possible).
- **torchz** — photo-z heads (gaussian / quantile / binned_pdf) must report
  sigma_nmad and outlier fraction AND interval coverage + PIT calibration;
  n(z) work uses proper density scoring, not histogram eyeballing.
- **uspm** — latent representations are not point estimates: report
  predictive spread and marginal calibration on held-out spectra/photometry
  before any science claim (rest-frame SEDs, population studies).

## Guardrails

- Never report bare point estimates for science claims.
- Never tune on the test set; state the split scheme exactly.
- Report all trials and seeds; no p-hacking or cherry-picked bins.
- Every number in a report must be reproducible from the session log +
  provenance manifests.
