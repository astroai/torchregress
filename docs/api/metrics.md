# Metrics API

Complete reference for `torchregress.metrics`. Every metric, class, and report function is listed here. For the conceptual guides, see the [Metrics overview](../metrics/index.md) and the per-category pages.

> **Imports.** `MeanSquaredError`, `MeanAbsoluteError`, and `R2Score` are no longer re-exported from torchregress. Import them directly from `torchmetrics` if you want stateful, epoch-accumulating metrics. The torchregress `mean_squared_error`, `mean_absolute_error`, `rmse`, `r2_score`, etc. are **functional** wrappers; most take an optional **`sample_weight`** (not `mask`), and `r2_score` takes neither. For masked reductions, apply masks before calling or use loss utilities in `torchregress.utils.reduction`.

---

---

## Point metrics (`metrics.point`)

→ **Guide:** [Point metrics](../metrics/point.md)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `mean_squared_error` | `mean_squared_error(y_pred, y_true, sample_weight=None, reduction="mean")` | Functional MSE |
| `rmse` | `rmse(y_pred, y_true, sample_weight=None, reduction="mean")` | Functional RMSE |
| `mean_absolute_error` | `mean_absolute_error(y_pred, y_true, sample_weight=None, reduction="mean")` | Functional MAE |
| `r2_score` | `r2_score(y_pred, y_true, as_numpy=False)` | Functional R² (unweighted) |
| `huber_loss` | `huber_loss(y_pred, y_true, delta=1.0, sample_weight=None, reduction="mean")` | Functional Huber loss |
| `median_absolute_error` | `median_absolute_error(y_pred, y_true, multioutput="uniform_average")` | MedAE (matches `sklearn.metrics.median_absolute_error`) |
| `median_absolute_deviation` | `median_absolute_deviation(y_pred, y_true, scale=1.482602218505602)` | MAD |
| `nmad` | `nmad(y_pred, y_true)` | Normalised MAD of residuals: `1.482602218505602 * median(\|r\|)` (NumPy, float64) |
| `normalized_rmse` | `normalized_rmse(y_pred, y_true, normalization="std")` | NRMSE |
| `trimmed_mean_squared_error` | `trimmed_mean_squared_error(y_pred, y_true, proportion=0.1)` | Trimmed MSE (matches `scipy.stats.trim_mean`) |
| `tail_rmse` | `tail_rmse(y_pred, y_true, *, quantile=0.9, tail="upper")` | Tail RMSE |
| `tail_mae` | `tail_mae(y_pred, y_true, *, quantile=0.9, tail="upper")` | Tail MAE |
| `attenuation_factor` | `attenuation_factor(y_pred, y_true, sample_weight=None)` | Regression attenuation factor |
| `regression_metrics_report` | `regression_metrics_report(y_pred, y_true, sample_weight=None)` | Aggregate report dict |

MAPE, MSLE and explained variance are not provided here; use
`torchmetrics.functional.mean_absolute_percentage_error`,
`torchmetrics.functional.mean_squared_log_error` and
`torchmetrics.functional.explained_variance`. For the fraction of outliers use
the stateful `OutlierFraction` below.

**Stateful metric classes** — accumulate over epochs via `update()` / `compute()`:

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `HuberMetric` | `HuberMetric(delta=1.0)` | Stateful Huber loss accumulator |
| `MedianAbsoluteError` | `MedianAbsoluteError()` | Stateful MedAE accumulator |
| `MedianAbsoluteDeviation` | `MedianAbsoluteDeviation()` | Stateful MAD accumulator |
| `NormalizedMedianAbsoluteDeviation` | `NormalizedMedianAbsoluteDeviation()` | Stateful NMAD accumulator |
| `NormalizedRMSE` | `NormalizedRMSE(normalization="std")` | Stateful NRMSE accumulator |
| `OutlierFraction` | `OutlierFraction(threshold=0.15, mode="relative")` | Stateful outlier-fraction accumulator |
| `TrimmedMeanSquaredError` | `TrimmedMeanSquaredError(proportion=0.1)` | Stateful trimmed MSE accumulator |

---

## Distributional metrics (`metrics.distribution`)

→ **Guide:** [Distribution metrics](../metrics/distribution.md)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `crps_gaussian` | `crps_gaussian(mean, y_true, std, reduction="mean")` | Analytic CRPS for Gaussian (μ, σ) |
| `continuous_ranked_probability_score` | `continuous_ranked_probability_score(y_pred_quantiles, y_true, reduction="mean")` | CRPS from quantile forecasts |
| `crps_from_samples` | `crps_from_samples(y_samples, y_true, reduction="mean")` | Empirical CRPS from MC samples |
| `crps_from_binned_cdf` | `crps_from_binned_cdf(bin_edges, cdf, target, reduction="mean")` | Exact piecewise-linear CRPS for binned PDFs |
| `binned_cdf` | `binned_cdf(probabilities)` | CDF values at bin edges from bin masses |
| `pit_cvm` | `pit_cvm(pit, normalized=False)` | PIT Cramér–von Mises distance from uniformity |
| `paired_bootstrap_ci` | `paired_bootstrap_ci(a, b, n_boot=2000, alpha=0.32)` | Paired percentile interval for the mean difference |
| `block_bootstrap_indices` | `block_bootstrap_indices(blocks, n_boot, seed=None)` | Row indices of draws that resample whole blocks |
| `block_bootstrap_ci` | `block_bootstrap_ci(statistic, blocks, n_boot=2000, alpha=0.32, seed=None)` | Block (cluster) bootstrap interval and SE of any scalar or vector statistic |
| `neighbour_target_gap` | `neighbour_target_gap(features, target, k=10)` | Median k-NN target difference / target std |
| `target_ordering` | `target_ordering(features, target)` | Spearman feature-distance vs target-distance correlation |
| `frozen_readout_metrics` | `frozen_readout_metrics(features, target, k=25)` | OLS/k-NN RMSE, MAE, NMAD on frozen features |
| `representation_geometry_report` | `representation_geometry_report(features, target, k=10)` | Aggregate geometry + readout diagnostics |
| `energy_score` | `energy_score(y_samples, y_true, beta=1.0)` | Multivariate energy score |
| `gaussian_nll` | `gaussian_nll(mean, y_true, var, reduction="mean", min_variance=None)` | Diagonal Gaussian NLL (variance, not log-var); variance floor defaults to `finfo(dtype).tiny` |
| `probability_integral_transform` | `probability_integral_transform(cdf_fn, y_true)` | PIT values via CDF callable |
| `kolmogorov_smirnov_uniform_statistic` | `kolmogorov_smirnov_uniform_statistic(pit_values)` | KS-uniform on PIT |
| `distribution_metrics_report` | `distribution_metrics_report(dist, y_true, ..., generator=None)` | Aggregate report (closed-form / fair-sample CRPS; randomised tail PIT for quantile forecasts) |
| `conditional_density_estimation_loss` | `conditional_density_estimation_loss(...)` | Conditional density estimation loss |
| `highest_posterior_density_coverage` | `highest_posterior_density_coverage(support, density, y_true, alpha=0.1)` | HPD coverage metric. **`alpha` is the HPD mass (0.9 = a 90% region), not the miscoverage**; see [HPD coverage](../metrics/distribution.md#highest-posterior-density-hpd-coverage) |
| `highest_posterior_density_level` | `highest_posterior_density_level(support, density, y_true)` | HPD level computation |
| `sample_hpd_level` | `sample_hpd_level(log_prob_target, log_prob_samples)` | Multivariate HPD level from predictive draws; uniform when calibrated. See [sample-based HPD](../metrics/distribution.md#sample-based-multivariate-hpd-coverage) |
| `sample_hpd_coverage` | `sample_hpd_coverage(log_prob_target, log_prob_samples, credibility=(0.5, 0.68, 0.9, 0.95))` | Joint HPD-region coverage per nominal credibility (region mass, not miscoverage) |
| `model_hpd_level` | `model_hpd_level(model, context, target, n_samples=256)` | `sample_hpd_level` for any model with `log_prob(context, y)` and `sample(context, n)` (flows, `DensityEnsemble`) |
| `dss_score` | `dss_score(y_pred_mean, y_pred_std, y_true)` | Dawid-Sebastiani score: `(y − μ)² / σ² + 2·ln σ` |
| `vario_score` | `vario_score(y_samples, y_true, rho=1.0)` | Vario score (Zamo & Naveau) for ensemble forecasts; higher is better (`-CRPS` at `rho=1`) |
| `variogram_score` | `variogram_score(y_samples, y_true, p=0.5, reduction="mean")` | Functional variogram score (Scheuerer & Hamill 2015): dependence-aware proper score for multivariate forecasts |
| `pinball_loss` | `pinball_loss(level, quantile_value, y_true)` | Pinball (quantile) loss at a single level |
| `pinball_metric` | `pinball_metric(quantiles_dict, y_true)` | Mean pinball across quantile levels — CRPS integrand standalone |
| `wasserstein_gaussian_p2` | `wasserstein_gaussian_p2(loc1, scale1, loc2, scale2)` | Exact 2-Wasserstein distance between two Gaussians |

**Stateful distribution metric classes:**

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `ContinuousRankedProbabilityScore` | `ContinuousRankedProbabilityScore()` | Stateful CRPS accumulator (quantile-based) |
| `EnergyScore` | `EnergyScore(beta=1.0)` | Stateful multivariate energy score accumulator |
| `DawidSebastianiScore` | `DawidSebastianiScore()` | Stateful Dawid-Sebastiani accumulator for diagonal-Gaussian predictive distributions |
| `VarioScore` | `VarioScore(...)` | Stateful vario-score accumulator for ensemble forecasts |
| `VariogramScore` | `VariogramScore(p=0.5)` | Stateful variogram score (Scheuerer & Hamill) for multivariate forecasts: sensitive to the dependence structure, unlike marginal scores |
| `PinballMetric` | `PinballMetric(...)` | Stateful mean pinball loss over quantile levels |
| `WassersteinGaussian` | `WassersteinGaussian()` | Stateful mean exact 2-Wasserstein distance between predicted Gaussians and targets |

---

## Interval metrics (`metrics.interval`)

→ **Guide:** [Interval metrics](../metrics/interval.md)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `interval_score` | `interval_score(lower_bound, upper_bound, y_true, alpha=0.1, reduction="mean")` | Functional Winkler interval score |
| `IntervalScore` | `IntervalScore(alpha=0.1)` | Stateful Winkler score |
| `prediction_interval_coverage` | `prediction_interval_coverage(lower_bound, upper_bound, y_true, alpha=0.1, return_diagnostics=False)` | Alias for `prediction_interval_coverage_probability` |
| `prediction_interval_coverage_probability` | `prediction_interval_coverage_probability(lower_bound, upper_bound, y_true, alpha=0.1, return_diagnostics=False)` | Functional PICP |
| `PredictionIntervalCoverageProbability` | `PredictionIntervalCoverageProbability()` | Stateful PICP accumulator |
| `MeanPredictionIntervalWidth` | `MeanPredictionIntervalWidth()` | Stateful MPIW accumulator |
| `interval_metrics_report` | `interval_metrics_report(predictions, y_true, alpha=0.1)` | Aggregate report |
| `sharpness` | `sharpness(intervals)` | Functional sharpness: mean prediction-interval width. Lower is sharper |
| `Sharpness` | `Sharpness()` | Stateful sharpness (mean interval width) accumulator |

---

## Calibration metrics

Defined in `torchregress.calibration.metrics`; import them from
`torchregress.metrics` or `torchregress.calibration`.

→ **Guide:** [Calibration metrics](../metrics/calibration.md)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `expected_calibration_error` | `expected_calibration_error(y_pred_quantiles, y_true, return_diagnostics=False, as_numpy=False)` | ECE for quantile predictions |
| `ExpectedCalibrationError` | `ExpectedCalibrationError()` | Stateful ECE accumulator |
| `marginal_calibration_error` | `marginal_calibration_error(y_pred_samples, y_true, n_bins=20, return_diagnostics=False, as_numpy=False)` | Marginal calibration error |
| `MarginalCalibrationError` | `MarginalCalibrationError()` | Stateful MCE accumulator |
| `bias` | `bias(y_pred, y_true, as_numpy=False)` | Mean signed error |
| `calibration_score` | `calibration_score(y_true, pred_mean, pred_std)` | Combined calibration score |
| `calibration_metrics_report` | `calibration_metrics_report(dist_or_samples, y_true, y_pred_quantiles=None, n_bins=20, n_samples=100)` | Aggregate report |

---

## Posterior calibration diagnostics (`metrics.sbi`)

Defined in `torchregress.metrics.sbi`; import them from `torchregress.metrics`.
These diagnostics require **simulated** data with known ground-truth parameters
(prior + likelihood simulation): they test whether the posterior inference
algorithm is calibrated, not whether predictive intervals cover real targets.

→ **Guide:** [Calibration metrics § Simulation-based calibration (SBC) and TARP](../metrics/calibration.md#simulation-based-calibration-sbc-and-tarp)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `simulation_based_calibration_ranks` | `simulation_based_calibration_ranks(posterior_samples, true_values, *, dim=-1)` | Tie-aware SBC rank of the true parameters among posterior draws; `[N, S, D]` (or `[S, D]` for one observation) → `[N, D]`, uniform on `{0, …, S}` for a calibrated posterior |
| `sbc_rank_histogram` | `sbc_rank_histogram(ranks, *, n_bins=None, n_posterior_samples=None)` | Per-dimension rank histogram over `[0, S + 1]` (flat when calibrated); defaults to one bin per integer rank |
| `sbc_uniformity_pvalue` | `sbc_uniformity_pvalue(ranks, *, n_bins=None, n_posterior_samples=None)` | Chi-square uniformity p-values per parameter dimension, with `min_p_value`, `dof`, `n_ranks` and a Bonferroni-corrected minimum |
| `tarp_coverage` | `tarp_coverage(posterior_samples, true_values, reference_values, *, alphas=None)` | TARP (Lemos et al. 2023) random-credible-region coverage curve `[A]` and `tarp_error = max |coverage − alpha|`; reference points are typically drawn from the prior |

!!! warning "Read the caveats"
    SBC p-values are stochastic finite-sample tests and multiple-testing applies across
    parameter dimensions; TARP requires reference points independent of the truth and
    posterior, and its `tarp_error` is not a p-value. See the
    [SBC and TARP caveats](../metrics/calibration.md#simulation-based-calibration-sbc-and-tarp)
    before using either diagnostic for model selection.

---

## Ensemble metrics (`metrics.ensemble`)

→ **Guide:** [Ensemble metrics](../metrics/ensemble.md)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `ensemble_statistics` | `ensemble_statistics(predictions, dim=0)` | Mean and variance across members |
| `uncertainty_decomposition` | `uncertainty_decomposition(means, variances, dim=0)` | Epistemic/aleatoric/total split |
| `gaussian_nll_ensemble` | `gaussian_nll_ensemble(means, variances, y_true, dim=0, min_variance=None)` | Ensemble NLL |
| `ensemble_interval_bounds` | `ensemble_interval_bounds(means, variances, alpha=0.1, min_variance=None)` | Gaussian prediction interval |
| `ensemble_interval_metrics` | `ensemble_interval_metrics(means, variances, y_true, alpha=0.1, min_variance=None)` | Ensemble PICP + interval score |

**Stateful ensemble metric classes:**

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `GaussianNLLEnsemble` | `GaussianNLLEnsemble()` | Stateful ensemble NLL accumulator |
| `EnsembleIntervalMetrics` | `EnsembleIntervalMetrics(alpha=0.1, min_variance=None)` | Stateful ensemble interval metric accumulator (`reset()` also resets the child metrics) |

**Additional ensemble helpers:**

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `ensemble_mean` | `ensemble_mean(predictions, dim=0)` | Mean across ensemble members |
| `ensemble_std` | `ensemble_std(predictions, dim=0)` | Std across ensemble members |
| `ensemble_variance_decomposition` | `ensemble_variance_decomposition(means, variances)` | Epistemic/aleatoric/total split |

---

## OOD metrics (`metrics.ood`)

→ **Guide:** [OOD metrics](../metrics/ood.md)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `mahalanobis_distance` | `mahalanobis_distance(x, mean, cov, jitter=1e-6)` | Distance to feature centroid (relative diagonal jitter) |
| `typicality_score` | `typicality_score(model_output, x=None, reduction="none")` | Typicality test |
| `entropy_score` | `entropy_score(samples, n_bins=50)` | Predictive entropy |
| `kernel_density_score` | `kernel_density_score(x_test, x_reference, bandwidth=0.5)` | KDE density score |
| `ood_metrics_report` | `ood_metrics_report(...)` | Aggregate report |

**Stateful OOD metric classes:**

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `EntropyScore` | `EntropyScore(n_bins=50)` | Stateful predictive entropy accumulator |
| `KernelDensityScore` | `KernelDensityScore(bandwidth=0.5)` | Stateful KDE score accumulator |
| `MahalanobisDistance` | `MahalanobisDistance()` | Stateful Mahalanobis distance accumulator |
| `TypicalityScore` | `TypicalityScore()` | Stateful typicality test accumulator |

---

## Decision metrics (`metrics.decision`)

→ **Guide:** [Decision metrics](../metrics/decision.md)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `risk_coverage_curve` | `risk_coverage_curve(y_pred, y_true, uncertainty, ...)` | Functional risk-coverage curve |
| `RiskCoverageCurve` | `RiskCoverageCurve(n_points=100)` | Stateful risk-coverage curve |
| `RejectionPolicy` | `RejectionPolicy(fraction=0.1)` or `RejectionPolicy(threshold=0.5)` | Stateful rejection policy |

---

## Censored, ordinal, multivariate & other metrics

→ **Guides:** [Censored](../metrics/censored.md) · [Ordinal](../metrics/ordinal.md) · [Multivariate](../metrics/multivariate.md)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `censoring_rate` | `censoring_rate(censoring)` | Fraction censored |
| `observed_mae` | `observed_mae(y_pred, target, censoring=None)` | MAE on uncensored only |
| `concordance_index` | `concordance_index(y_pred, target, censoring=None)` | Harrell's C-index |
| `interval_overlap_rate` | `interval_overlap_rate(...)` | Predicted interval vs censored interval overlap |
| `ordinal_accuracy` | `ordinal_accuracy(y_pred, y_true, encoding="labels")` | Exact class match rate |
| `mean_absolute_class_error` | `mean_absolute_class_error(y_pred, y_true, encoding="labels")` | Mean class-index distance |
| `quadratic_weighted_kappa` | `quadratic_weighted_kappa(y_pred, y_true, num_classes=None, encoding="labels")` | QWK agreement |
| `MultivariateRMSE` | `MultivariateRMSE()` | Stateful vector RMSE |
| `MultivariateMAE` | `MultivariateMAE()` | Stateful vector MAE |
| `TaskAgnosticCorrelations` | `TaskAgnosticCorrelations()` | Stateful TAC metric |
| `task_agnostic_correlations` | `task_agnostic_correlations(y_pred, y_true, covariance, jitter=1e-6)` | Functional TAC (relative diagonal jitter) |

---

## Uncertain GT metrics

→ **Guide:** [Uncertain ground truth](../losses/uncertain_ground_truth.md)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `noisy_target_gaussian_nll` | `noisy_target_gaussian_nll(...)` | NLL with known target noise |
| `consistency_error` | `consistency_error(...)` | Student-teacher agreement error |
| `pseudo_label_acceptance_rate` | `pseudo_label_acceptance_rate(...)` | Pseudo-label acceptance fraction |
| `uncertain_gt_metrics_report` | `uncertain_gt_metrics_report(...)` | Aggregate report |

## Metric helpers (`metrics.utils`)

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `create_metric_result` | `create_metric_result(result, as_numpy=False)` | Recursively convert metric outputs: scalar tensors → floats, tensors → NumPy when requested |
| `metric_state_tensor` | `metric_state_tensor(state)` | Cast a TorchMetrics state attribute to a tensor for typing-friendly arithmetic |
| `metric_state_list` | `metric_state_list` | Runtime-safe caster for metric state list attributes |
| `prepare_functional_metric` | `prepare_functional_metric(metric, *inputs)` | Move a stateful metric to the device of its inputs before a functional call |
| `float_dtype` | `float_dtype(*tensors)` | Floating dtype for integer / boolean intermediates (promoted dtype of the floating inputs, else the default dtype); same helper as `torchregress.utils.tensor_ops.float_dtype` |
| `validate_inputs` | `validate_inputs(y_pred, y)` | Alias of `validate_metric_inputs`: broadcast-tolerant metric input checks |
