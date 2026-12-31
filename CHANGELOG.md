# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.1] - 2026-12-30

Repairs of `EstimatingEquationPPI`, and of `DistributionPPI` and `experimental.ppi_selection`, which use it. No other code
changes, and no name does.

### Fixed

- `EstimatingEquationPPI.fit` often stopped before the solution of an equation that is not linear, with
  `converged=False`: in 35% of 180 fits of five curves in our tests, and now in none.
- From a rough start it could end at a saddle, at the worst fit or at infinity. If the score is the slope of a likelihood
  or of a loss, the search now goes up the likelihood or down the loss, whatever the sign of the score.
- `lam="auto"` and `"auto_diag"` could give weight to useless predictions, since they computed the power at the solution
  with full weight, which such predictions move far away. With 100 labels, eight covariates with a few large values and
  predictions that say nothing, the squared error was 8 times that of the labels alone, and is now the same. The search
  for the power begins with the labels alone, and gives the predictions more weight as long as the variances fall.
- The standard errors of a tuned fit left out that its power is chosen from the same rows. With 25 labels they were up to
  28% smaller than those from refits without each label; now they agree to 4%.
- Labels that are all equal gave their value with a standard error of 0. The predictions have full weight there now, and
  the standard error is that of their mistakes.
- The last bin of a histogram in `DistributionPPI` had up to 8 times the error of the labels alone if it was rare, because
  it was what the others left. The largest bin is that now, and the order of the bins no longer matters.

### Changed

- Estimates and standard errors with a tuned `lam` move, most with few labels or poor predictions. With a given one they
  are those of 0.7.0, where that converged.
- For features that sum to one, `estimate.ppi.lam` has one power per feature, with `NaN` for the one that is what the
  others leave. It had one less, without the last. `DistributionPPI` takes the same form as its `lam`, also as a list or
  an array: the powers of one fit can be given to another.
- A fit with 100,000 rows or more takes less than half the time.

## [0.7.0] - 2026-12-29

A smaller library in which every prediction is a `torch.distributions.Distribution`. A loss makes one from the output of
a network, operators combine them, calibrators and conformal predictors take one and return one, and every metric scores
one.

- About 190 public names instead of 605, in less than half the code. What PyTorch, SciPy or an operator already does is
  gone, and so are the methods without support in theory or in the literature.
- Old names have no aliases. [Upgrade from 0.5.0](#upgrade-from-050) gives the replacement of each one.
- There was no 0.6 release: this section covers everything since 0.5.0.

### Added

- **Distributions** (`torchregress.distributions`): the families that torch lacks (`SkewNormal`, `SkewT`, `JohnsonSU`,
  `SinhArcsinh`, `GEV`, `AsymmetricLaplace`, `ZeroInflatedPoisson`, `StudentTMixture`), and predictions given as draws
  (`Empirical`), quantiles (`QuantileDistribution`), bins (`Histogram`) or a flow (`FlowDistribution`).
  `cdf(dist, x)`, `quantile(dist, q)`, `interval(dist, alpha=0.1)` and `contains(dist, y, alpha=0.1)` work on all of
  them, and on torch's own that have no `cdf`, such as `StudentT` and `Beta`. Densities, tails and quantiles keep their
  digits far from the centre in single precision too, where some of PyTorch's own do not: the log density of a `Weibull`
  at a small value or of a `Poisson` at 100,000 counts, or the quantiles of a `Laplace` or a `Cauchy` below 1e-7. Every
  distribution of one target has a `mean` and a `variance`, also a flow or one after a transform or a truncation, and
  they are infinite where its tails are that heavy. A flow over several targets takes them from 512 draws, the same ones
  each time.
- **Operators**: `mixture`, `convolve` (add known noise, to counts too), `propagate` (send a distribution through a
  function), `censor`, `truncate`, `marginal` and `condition` (the other targets, once some are known: exact for
  Gaussians, their mixtures, Student-t and Gaussian copulas, also in other units, and by integration for any other
  density, such as that of a flow, once one target is left). They use closed forms where these exist, and quadrature or
  draws elsewhere: intervals and scores of each target also come out of a flow over several targets, or of a mixture
  that holds one. The noise may itself be a mixture, such as a Gaussian with rare gross errors: sums go component by
  component, and `convolve` takes several laws at once, such as a source, a sky and read noise. Draws need no
  approximation either: `convolve` puts the noise around each of them, and `propagate` maps them one by one, through a
  function too. Predictions and values per row of one target combine whether they have shape `[N]` or `[N, 1]`.
  `propagate(transform, dist)` with a torch transform also takes a prediction back to the units of the target, or a log
  flux to a magnitude, whose scale is negative, and counts and limits keep their probabilities under it. With
  `transform.inv` it goes the other way, and a `Normal` stays one. A distribution of plain numbers, such as
  `Normal(0.0, 0.5)`, takes the device and the dtype of the others.
- **Your own distributions and transforms** work in every operator, metric and post-hoc step, like those of PyTorch, with
  nothing to register. A density and a CDF are enough: quantiles, intervals, draws, the mean and the variance come from
  them. The constructor keeps its arguments under their names, and `arg_constraints` lists the tensors. A class derived
  from one of PyTorch with a `log_prob` of its own is not scored by the formulas of its parent, and the distributions of
  GPyTorch and Pyro have those of PyTorch.
- **Storage**: `to_table` and `from_table` keep any prediction as tensor columns and a few header strings, which FITS and
  Parquet files take as they are.
- **torch.func and torch.compile**: every distribution is a pytree, so `torch.func.vmap` returns ensembles and
  `tree_map` selects, moves or stacks predictions. Losses, operators and fitted post-hoc steps compile with
  `fullgraph=True`, and `vmap(grad(loss))` gives the gradient of each row.
- **Losses**: `DistributionNLLLoss(family)` for any family, `FlowMatchingLoss`, `DensityWeights` for skewed targets,
  `crossing_penalty=` for quantiles and expectiles, whose levels may be given by their number (`MultiQuantileLoss(19)`,
  the default: 0.05 to 0.95), and a `proper` flag on every loss. `NeuralRatioLoss` takes its negatives from the batch.
  `experimental.quantile` has the adaptive quantile loss of Rudenko et al. (2026).
  Targets may be in double precision, as NumPy makes them: losses and metrics keep the precision of the prediction.
- **Arrays, lists, and pandas or polars frames** work like tensors in every metric, `fit` and call, with the digits that
  NumPy gives them. One prediction scores any number of targets.
- **Metrics**: `nll`, `crps`, `pinball`, `pit`, `hpd_level`, `coverage`, `interval_score` and the others take any
  distribution, with `mask=` and `weights=`; `report(pred, y)` returns all the scores that apply. `rmse`, `r2` and `bias`
  score the mean of a distribution, `mae` and `nmad` its median, for which they are least. `crps` needs no draws
  for a distribution with a CDF: it uses a closed form, or else a quadrature with an error near 1e-5 of the score.
  Its gradient also holds for densities with infinite peaks, narrow components, draws, and counts in other units.
  `coverage_by_group` and `conditional_coverage` show where intervals fail. `concordance_index` takes upper limits as
  well as lower ones, a `mask` and `weights`.
- **Units**: predictions, scores, intervals and estimates are the same in any units and far from zero, for a flux of
  1e-17, a mass of 1e11, a wavelength of 6562.8 ± 0.1 or a date. With units in double precision, `propagate(units, dist)`
  gives a prediction in double precision, whatever that of the network.
- **Counts, limits and exact zeros** pass through every metric, `PITCalibrator`, `LabelShift` and the conformal
  predictors. A value with a probability of its own gets a new one from a recalibration, and an interval holds the values
  at its ends. `mixture([Poisson(torch.zeros(n)), LogNormal(mu, sigma)], logits)` is an amount that is often zero.
- **Memory**: no operator, metric or post-hoc step needs memory that grows faster than the rows, nor joint distributions
  with full covariances memory that grows faster than the targets. Scores that compare pairs, and draws, work in blocks.
  The memory of a training step is free when it ends, also with a transformed distribution, whose inverse PyTorch would
  keep until Python's garbage collector runs.
- **Speed**: the quantiles of a Student-t, a skew-normal, a skew-t or a gamma are solved once for each distinct shape and
  level, not once per row. A million Student-t intervals with one `df` take a second. So does the CRPS of 50,000
  Student-t predictions with Gaussian noise added. On a CUDA GPU a training step with nearly any loss, also with a
  `mask`, can be captured as a CUDA graph. `JointRegressor` replays such graphs for tables with missing targets too: on
  an L4 a step of its mixture network takes 0.7 ms for ten targets, instead of 6.7 ms. `concordance_index` and the
  intervals of `CVPlus` and `folds=` take seconds for a million rows, because they no longer look at every pair.
- **Evaluation loops**: every `fit` works under `torch.no_grad()` and `torch.inference_mode()`, and no fitted object keeps
  the graph of the network whose predictions it has seen. Metrics and fitted steps compute in single precision inside
  `torch.autocast` and from predictions in half precision, where sums over many rows overflow.
- **Conformal prediction**: every predictor takes `groups=`, `weights=` (covariate shift) and `x=` with `bandwidth=` (local
  intervals with exact marginal coverage, Hore and Barber 2025). `folds=5` fits a recalibrator and a conformal predictor
  on the same rows; without it, a fit refuses rows that an earlier step has already used. `SplitConformal` scales the
  intervals by the spread that a distribution predicts for each row. `update(pred, y)` follows a time series or
  another stream: the share of rows outside returns to `alpha`, however the data drift (Gibbs and Candès 2021;
  Angelopoulos, Candès and Tibshirani 2023).
- **Levels**: `alpha` is the share outside, everywhere, and no function assumes one in silence. Only the output of a
  conformal predictor has a level of its own. It keeps its calibrated intervals when you select rows or change units,
  refuses another level, and loses them in an operator that changes its law, such as `truncate` or `mixture`.
  `censor(out, low=0.0)` cuts them at zero. Its intervals for several targets cover whole rows, and `coverage` counts
  them so. `interval`, `coverage`, `report` and every other function of a prediction also take a joint region.
- **Calibration**: `VarianceTemperatureScaler` stretches a prediction of any shape by the factor with the highest
  likelihood, or with the lowest CRPS for draws, quantiles and histograms. It can fit a floor, a power law of the
  predicted variance and Student-t tails, and takes noisy targets (`target_var=`) and targets that may be wrong
  (`inlier_prob=`); a single label that would decide the factor alone is left out with a warning. `BinnedPITCalibrator`
  can nest its bins. `DirichletCalibrator` corrects a `Histogram` that puts mass in the wrong bins, however far
  (Kull et al. 2019); with few rows it only sharpens or widens. `state_dict()` and `load_state_dict()` save and load a
  fitted calibrator.
- **Ensembles**: `posterior_predictive` for MC dropout, variational layers, SWAG and IVON; `laplace` for the last layer;
  `stacking_weights` for the weights of a mixture.
- **scikit-learn**: `JointRegressor` and `ConformalRegressor` work in its pipelines, `cross_val_score` and `GridSearchCV`.
  Their `score(X, y)` is the R² of the predicted means; give `scoring=` a proper score to compare distributions.
- **Small tables**: with up to 2,000 rows `JointRegressor()` trains in five folds, so that every row trains, weighs the
  heads and calibrates the regions, and its stack has an exact Gaussian process with Student-t errors as well, also
  alone as `JointRegressor("gp")`. On seven real tables with 60 to 1,000 rows its log score is better than with one
  split in nine comparisons of ten and its energy score 6% lower on average, for 2.5 times the training time. `cv=None`
  gives one split again.
- **Printing**: a composed prediction shows its parts, and a calibrator or a conformal predictor the call that makes it.
- **Estimates with uncertainty**: `ppi_mean`, `ppi_quantile` and `partially_linear_effect` return the distribution of the
  estimate, so `interval(estimate, alpha=0.1)` is its confidence interval. `partially_linear_effect` takes several inputs
  of interest at once (`t [n, T]`, a `MultivariateNormal` of their effects) and rows with dependent noise (`blocks=`).
  For few blocks, `null_outcomes` makes outcomes without any effect (the wild bootstrap), whose estimates show what
  noise alone does, for tests and for errors; `partially_linear_effect` takes them all at once (`y [n, R]`).
- **Estimating equations with predictions**: `EstimatingEquationPPI` takes gold rows without a prediction
  (`labeled_pred_mask`), which count with their label alone, and independent Gaussian measurements that depend on the
  same parameters (`external`). `PPIEstimate` has the effective numbers of rows (`n_eff`) and a test that the gold and
  the unlabelled rows agree in their predicted score (`balance`, `balance_pvalue`).
- **Shift**: `LabelShift` and `DensityRatio`, and `BayesianLinearHead(forgetting=...)` for streams that drift.
- **Evidence against a prediction**: in `experimental.multiple_testing`, `shift_log_e_value` gives the e-value of a shift
  of the observation, `combine_log_e_values` averages or multiplies e-values (`drop_largest=k` leaves the `k` largest
  out of a product, which shows whether it rests on a few of them), and `calibrate_log_e_values` makes those of a
  learned density valid with any number of draws under the null.
- **Documentation**: a quick start, short guides, a cookbook, a gallery of 27 examples, most of them on real data, the
  full mathematical definitions with pictures, and an API reference made from the docstrings. The tests run the code of
  every page.

### Upgrade from 0.5.0

In the tables, `Normal`, `StudentT`, `MultivariateNormal`, `Categorical` and the other standard families come from
`torch.distributions`.

#### Everywhere

| 0.5.0 | 0.7.0 |
|:--|:--|
| `metric(mean, y, std)`, `metric(samples, y)`, `metric(quantiles, y)` | `metric(dist, y)`, with `Normal(mean, std)`, `Empirical(samples)` or `QuantileDistribution(levels, quantiles)` |
| `cp.calibrate(pred_cal, y_cal)`; `cp.predict_interval(pred)` | `cp.fit(pred_cal, y_cal)`; `interval(cp(pred))` |
| `calibrator.fit(...)`; `calibrator.transform(...)` | `calibrator.fit(pred_cal, y_cal)`; `calibrator(pred)`, a distribution |
| `model.predict_interval(x, confidence=0.9)` | `interval(model.distribution(x), alpha=0.1)`: `alpha` is the share outside, everywhere |
| Draws `[n, S, d]` | `[S, n, d]`, as `dist.sample((S,))` returns them |
| `sample_weight=`, `as_numpy=` | `weights=` and `mask=`; metrics return tensors |
| Parameters on `split_dim=` | On the last axis: `out.movedim(dim, -1)` |
| `n_features`, `target_dim`, `d` for the number of targets | `n_targets`; a loss tells the width of its input in `loss.n_outputs` |
| `hidden_features=`; `ensemble_size=`; `num_classes=`; `prior_sigma=` | `hidden_dims=`; `n_members=`; `n_classes=`; `prior_std=` |
| `hidden=(128, 128)`, `embedding_hidden=`, `head_hidden=`, `activation=` of a network that the library builds | `hidden_dim=128, n_blocks=2`: these are residual networks now |
| `q_hat`, `temperature`, ... | `threshold_`, `temperature_`, ...: what a fit learns ends in `_` |
| `tr.BaseLoss`, `tr.DistributionLoss`, `tr.iteratively_reweighted_fit` | In `tr.losses` and `tr.algorithms`. The top level has the subpackages and `cdf`, `quantile`, `interval`, `mixture`, `nll`, `crps`, `coverage`, `interval_score`, `rmse`, `GaussianNLLLoss`, `MultiQuantileLoss`, `SplitConformal`, `CQR`, `ConformalRegressor`, `JointRegressor` |

#### Losses

| 0.5.0 | 0.7.0 |
|:--|:--|
| `RegressionLoss` | `BaseLoss`: a loss of your own defines `elementwise(self, y_pred, target)` |
| `get_regression_loss(name)`, `create_loss_from_config(config)`, `list_regression_losses()` | `getattr(torchregress.losses, name)(**options)`, `torchregress.losses.__all__` |
| `WeightedLossWrapper(loss)` | Every loss takes `weights=` |
| `CauchyLoss(c)` | `RobustLoss(alpha=0, scale=c / 2**0.5)` |
| `PseudoHuberLoss(delta)`, `CharbonnierLoss(eps)`, `LogCoshLoss(scale)` | `RobustLoss(alpha=1, scale=delta)`, up to a constant factor |
| `BarronLoss(alpha, scale)`, `AdaptiveRobustLoss()` | `RobustLoss(alpha, scale)`, `RobustLoss(adaptive=True)` |
| `StudentTLoss(nu, scale)` | `nll(StudentT(nu, y_pred, scale), y)` |
| `CVaRLoss(alpha, base_loss="mae")` | `CVaRLoss(alpha, base_loss=WeightedL1Loss())` |
| `QuantileLoss(q)`, `quantile_loss`, `SQRLoss`, `sqr_loss` | `MultiQuantileLoss([q])`, with one output per level |
| `QuantileCrossoverLoss(levels, crossover_penalty=w)` | `MultiQuantileLoss(levels, crossing_penalty=w)` |
| `ExpectileLoss(e)`, `expectile_loss`, `ExpectileCrossoverLoss` | `MultiExpectileLoss([e], crossing_penalty=w)`, half the old value |
| `CensoredQuantileLoss(q)` with the limits `c` | `MultiQuantileLoss([q])(torch.minimum(y_pred, c), y)` |
| `ConformalLoss(method="cqr", alpha=a)` | `MultiQuantileLoss([a / 2, 1 - a / 2])` to train, `CQR(a)` to calibrate |
| `GaussianNLLLoss(log_variance=False)`, `GaussianNLLLoss(fixed_variance=v)` | `nll(Normal(mean, var.sqrt()), y)` |
| `create_gaussian_nll(kind)`, `beta_nll_loss` | `GaussianNLLLoss()`, `BetaNLLLoss(beta)` |
| `MultivariateGaussianLoss()(mean, y, cov)` | `nll(MultivariateNormal(mean, cov), y)`, or `MultivariateGaussianLoss(n_targets)` on the output of a network |
| `LowRankGaussianLoss()(mean, y, factor, diagonal)` | `nll(LowRankMultivariateNormal(mean, factor, diagonal), y)`, or `LowRankGaussianLoss(n_targets, rank)` on the output of a network |
| `low_rank_output_dim(d, rank)`, `split_low_rank_gaussian_output(out, d, rank)` | `loss.n_outputs`, `loss.distribution(out)` |
| `KnownCovarianceGaussianNLL`, `known_covariance_gaussian_nll`, `KnownCovarianceGaussianResult` | `nll(MultivariateNormal(mean, cov), y, mask=mask)`; add the scatter that you learn to `cov` |
| `MarginalizedMultiSourceGaussianNLLLoss`, `PackedObservations` | The same, with the shared error in the covariance: `noise_cov + shared @ shared.mT` |
| `RobustMultiSourceGaussianNLLLoss` | `mixture` of these Gaussians, one for each set of outlying sources |
| `GaussianLatentForwardObservationNLLLoss` | `nll(convolve(propagate(forward, latent), Normal(0.0, sigma)), y)`, with `forward` a torch transform such as `ExpTransform()` |
| `MixtureDensityLoss(k, d)`: `.predict_mean_std(out)`, `.predict_interval(out)`, `.expected_output_size` | `MixtureDensityLoss(k, d)`: `.distribution(out)` with its `mean` and `stddev`, `interval(...)`, `.n_outputs` |
| `EvidentialRegressionLoss.predict_with_uncertainty(out)` | `.distribution(out)` (Student-t), or `.evidence(out)` for the two parts of the variance |
| `SkewNormalNLLLoss`, `SkewTLoss`, `JohnsonSUNLLLoss`, `SinhArcsinhNLLLoss`, `GEVNLLLoss`, `AsymmetricLaplaceNLLLoss`, `BetaRegressionNLLLoss`, `NegativeBinomialNLLLoss`, `ZeroInflatedPoissonNLLLoss` | `DistributionNLLLoss(SkewNormal)` and so on, with the family from `torchregress.distributions` or torch. The networks for `SkewT`, `GEV`, `JohnsonSU` and `SinhArcsinh` have to be trained again: their shapes have links now that keep the variance finite. On taxi fares a few intervals of `JohnsonSU` were 1e6 times too wide |
| `skew_normal_nll`, `skew_t_nll`, `johnson_su_nll`, `sinh_arcsinh_nll`, `gev_nll`, `asymmetric_laplace_nll`, `beta_regression_nll`, `WeightedNLLLoss` | `nll(SkewNormal(loc, scale, alpha), y)` and so on |
| `AFTLoss`, `CensoredGaussianNLLLoss` | `nll(censor(dist, low=low, high=high), y)`, with the limits equal to `y` in the censored rows and infinite elsewhere |
| `TransformedTargetLoss("log")` | `nll(LogNormal(mean, std), y)`; any other transform: `TransformedDistribution` |
| `OrdinalCrossEntropyLoss`, `WeightedCrossEntropyLoss` | `nll(Categorical(logits=out), labels)` |
| `CumulativeCDFLoss(centres)`, `cumulative_cdf_loss` | `crps(BinnedDensityLoss(edges).distribution(out), y)` |
| `BinnedDensityLoss`: `.mean`, `.log_prob`, `.cdf`, `.sample` | `.distribution(out)`, a `Histogram` |
| `GammaLoss()`, `InverseGaussianLoss()`, `CompoundPoissonLoss()`, `tweedie_loss` | `TweedieLoss(p=2)`, `TweedieLoss(p=3)`, `TweedieLoss(p=1.5)`, twice the old value |
| `PoissonDevianceLoss`, `PoissonLikelihoodRatioLoss` | `TweedieLoss(p=1)` |
| `PoissonGaussianLoss(PoissonGaussianConfig(...))` | `PoissonGaussianLoss(gain, offset, read_noise_variance)`; no `tail_sigma` or `max_terms`: any rate takes 32 terms |
| `PoissonGaussianContaminationMixtureLoss`, `EnhancedPoissonGaussianContaminationMixtureLoss` | `nll(mixture([dist, wide], logits), y)` |
| `DensityWeightedLoss`, `LDSLoss`, `BinReweightedMSELoss`, `BalancedMSELoss(bin_edges)` | `WeightedMSELoss()(y_pred, y, weights=DensityWeights().fit(y_train)(y))` |
| `FocalRLoss(beta, gamma)` | `(torch.sigmoid(beta * (y_pred - y).abs()) ** gamma * (y_pred - y) ** 2).mean()` |
| `BalancedMSEBMC()`, its `fit(y)` and `balanced_mse_bmc_loss` | `BalancedMSELoss()`: every batch gives the noise scale, so there is nothing to fit or to train. `BalancedMSELoss(sigma=s)` fixes it |
| `RankSimLoss(gamma=w)`, `rank_sim_regularizer`, `rank_n_contrast_loss` | `w * RankSimLoss()(features, y)`, `RankNContrastLoss()(features, y)` |
| `ConR`, `conr_loss`, `UncertaintyAwareConR` | `torchregress.experimental.imbalanced.ConRLoss` |
| `PropensityWeightedLoss()(y_pred, y, propensity=p)` | `WeightedMSELoss()(y_pred, y, weights=1 / p)` |
| `NoisyTargetGaussianNLL`, `NoiseAwareDensityLoss(head, sigma=s)` | `nll(convolve(dist, Normal(0.0, s)), y)` for any prediction `dist` |
| `OrthogonalDistanceRegressionLoss(model, sigma_x, sigma_y)(x, y)` | `OrthogonalDistanceRegressionLoss(model)(Normal(x, sigma_x), Normal(y, sigma_y))` |
| `FunctionalEIVLoss`, `StructuralEIVLoss`, `EnsembleEIVLoss`, `LatentMarginalizationLoss`, `CorrectedScoreEIVLoss`, `corrected_score_eiv_loss`, `BaseEIVLoss` | To correct the bias: `algorithms.simex` or `algorithms.RegressionCalibration`. For the spread alone: `propagate(net, Normal(x, sigma_x))` |
| `InputNoiseAugmentationLoss`, `InputNoiseMDNLoss`, `InputNoiseBinnedPDFLoss`, `NoisyInputPredictor` | `loss(net(x + sigma_x * torch.randn_like(x)), y)`; average predictions with `mixture` |
| `SplitMeasurementLoss`, `split_measurement_loss` | `((y - net(x1)) * (y - net(x2))).mean()` |
| `PseudoLabelNLL`, `ConsistencyRegLoss`, `PseudoLabelConsistencyLoss` | `loss(y_pred, torch.where(labelled, y, pseudo), weights=...)`; `experimental.semi_supervised.doubly_robust_pseudo_loss` keeps wrong pseudo-labels from biasing the fit |
| `create_flow_model(n_features=...)`, `create_flow_model(..., bound=recommended_tail_bound(y))` | `torchregress.models.create_flow_model(n_targets, context_dim)`: the range of its splines follows the data |
| `create_flow_loss(**options)`; `flow_loss.log_prob(context, y)`, `flow_loss.sample(context, S)` | `NormalizingFlowLoss(create_flow_model(...))`; `flow_loss.distribution(context)` |
| `ContrastiveFlowLoss(flow)`, `create_contrastive_flow_loss` | `NeuralRatioLoss(lambda c, y: flow(c).log_prob(y), criterion="multiclass")` |
| `build_ratio_classifier(...)`; `neural_ratio_logits(classifier, c, x)`; `neural_ratio_loss(classifier, ...)`, `in_batch_negative_index(n, K)` | `torchregress.models.RatioClassifier(context_dim, x_dim)`; `classifier(c, x)`; `NeuralRatioLoss(classifier)(c, x, negatives=K)`, 8 by default |
| `SLSLoss(d, context_dim, K, mode, tau=0.9)`, `UnionFrontier`, `MahalanobisFrontier`, `VolumePreservingFlow` | `torchregress.experimental.sls.SLSLoss(n_targets, context_dim, n_components=K, rank=None, alpha=0.1)` |
| `JointBinnedDensityLoss(bin_edges)` | `BinnedDensityLoss` for each target, with `joint.SklarJoint` for their dependence, or `NormalizingFlowLoss` |
| `MarginalizedNuisanceGaussianNLLLoss`, `marginalize_linear_nuisance(y_pred, y, precision, basis, prior_precision=p)`, `LinearNuisanceMarginal` | `nll(LowRankMultivariateNormal(y_pred, basis / p ** 0.5, 1 / precision), y, mask=mask)` |
| `StructuralSimilarity1dLoss()(y_pred, y)` | `1 - structural_similarity_1d(y_pred, y).mean()` |
| `discrete_wasserstein1(p, q, centres)` | `DiscreteWasserstein1Loss(edges)(p, q)` |
| `losses.StudentTMixture`; `mix.marginal_cdf(x)`, `mix.marginal_quantile([q1, q2])` | `distributions.StudentTMixture`; `cdf(mix, x)`, `quantile(mix, [q1, q2])`, whose axis of levels is the first |

#### Metrics

| 0.5.0 | 0.7.0 |
|:--|:--|
| The torchmetrics classes: `ContinuousRankedProbabilityScore`, `DawidSebastianiScore`, `EnergyScore`, `VariogramScore`, `VarioScore`, `PinballMetric`, `GaussianNLLEnsemble`, `IntervalScore`, `Sharpness`, `MeanPredictionIntervalWidth`, `PredictionIntervalCoverageProbability`, `EnsembleIntervalMetrics`, `RiskCoverageCurve`, `calibration.ExpectedCalibrationError` | The functions. To add up batches, pass `reduction="none"` and update a `torchmetrics.MeanMetric` |
| `mean_squared_error`, `mean_absolute_error`, `r2_score`, `median_absolute_deviation`, `MedianAbsoluteDeviation` | `mse`, `mae`, `r2`, `nmad` |
| `NormalizedMedianAbsoluteDeviation`, `OutlierFraction(threshold=t)` | `nmad(y_pred, y, relative=True)`, `outlier_fraction(y_pred, y, threshold=t, relative=True)` |
| `tail_mae(y_pred, y)`, `tail_rmse(y_pred, y)` | `mae(y_pred, y, mask=tail_mask(y))`, `rmse(y_pred, y, mask=tail_mask(y))` |
| `gaussian_nll(mean, y, var)`, `gaussian_nll_ensemble(means, variances, y)` | `nll(Normal(mean, var.sqrt()), y)`, `nll(mixture(Normal(means, variances.sqrt()), dim=0), y)` |
| `crps_gaussian(mean, y, std)`, `crps_from_samples(samples, y)`, `continuous_ranked_probability_score(quantiles, y)`, `crps_from_binned_cdf`, `binned_cdf` | `crps(dist, y)`, with a `Normal`, an `Empirical`, a `QuantileDistribution` or a `Histogram` |
| `dss_score(mean, std, y)` | `dawid_sebastiani(Normal(mean, std), y)` |
| `pinball_loss(level, q, y)`, `pinball_metric(quantiles, y)` | `pinball(QuantileDistribution(levels, values), y)` |
| `energy_score(samples, y)`, `variogram_score(samples, y)`, `vario_score` | `energy_score(Empirical(samples, event_dims=1), y)`, `variogram_score(Empirical(samples, event_dims=1), y)` |
| `probability_integral_transform(cdf, y)`, `kolmogorov_smirnov_uniform_statistic(u)`, `pit_cvm(u, normalized=True)` | `pit(dist, y)`, `pit_ks(u)`, `6 * scipy.stats.cramervonmises(u, "uniform").statistic` |
| `highest_posterior_density_level`, `sample_hpd_level`, `model_hpd_level` | `hpd_level(dist, y)` |
| `highest_posterior_density_coverage`, `sample_hpd_coverage` | `hpd_coverage(dist, y, credibility=...)` |
| `conditional_density_estimation_loss(support, density, y)` | `cde_loss(Histogram(edges, probs), y)` |
| `interval_score(low, high, y)` | `interval_score((low, high), y, alpha=0.1)`, or `interval_score(dist, y, alpha=0.1)` |
| `prediction_interval_coverage_probability(low, high, y)`, `sharpness(intervals)` | `coverage((low, high), y)`, `interval_width((low, high))` |
| `ensemble_interval_bounds`, `ensemble_interval_metrics`, `ensemble_mean`, `ensemble_std`, `ensemble_statistics` | The metrics, `interval`, `mean` and `stddev` of `mixture(members)` |
| `uncertainty_decomposition(means, variances)`, `ensemble_variance_decomposition` | `uncertainty_decomposition(Normal(means, variances.sqrt()), dim=0)`: `aleatoric`, `epistemic`, `total` |
| `simulation_based_calibration_ranks(samples, truth)`, `sbc_uniformity_pvalue(ranks)`, `sbc_rank_histogram` | `sbc_ranks(posterior, truth)`, `rank_pvalues(ranks, n_samples)`, `torch.bincount(ranks)` |
| `tarp_coverage(samples, truth, reference)` | `tarp_level(posterior, truth, reference)`: uniform when the posterior is calibrated |
| `risk_coverage_curve(y_pred, y, uncertainty)` | `risk_coverage_curve(mse(y_pred, y, reduction="none"), uncertainty)` |
| `ordinal_accuracy(y_pred, y)`, `mean_absolute_class_error(y_pred, y)` | `(y_pred == y).float().mean()`, `mae(y_pred, y)` |
| `concordance_index(y_pred, y, c)`, `observed_mae(y_pred, y, c)` | `concordance_index(y_pred, y, censoring=c)`, `mae(y_pred, y, mask=c == 0)` |
| `paired_bootstrap_ci(a, b)`, `block_bootstrap_indices(blocks, n)` | `block_bootstrap_ci(lambda rows: (a - b)[rows].mean(), range(len(a)))`, `block_bootstrap_ci(statistic, blocks)` |
| `noisy_target_gaussian_nll(mean, var, y, var_y)`, `uncertain_gt_metrics_report` | `nll(convolve(Normal(mean, var.sqrt()), Normal(0.0, var_y.sqrt())), y)` |
| `regression_metrics_report`, `distribution_metrics_report`, `interval_metrics_report`, `calibration.calibration_metrics_report`, `comparison.compute_point_metrics` | `report(pred, y)` |
| `calibration.calibration_score(y, mean, std)`, `calibration.expected_calibration_error(quantiles, y)`, `calibration.bias` | `calibration_error(dist, y)` and `bias(y_pred, y)`, in `metrics` |
| `calibration.marginal_calibration_error(samples, y)`, `calibration.MarginalCalibrationError` | `(dist.cdf(t[:, None]).mean(1) - (y <= t[:, None]).float().mean(1)).abs().mean()` at a few values `t` |
| `quadratic_weighted_kappa(y_pred, y)`, `attenuation_factor(y_pred, y)` | `sklearn.metrics.cohen_kappa_score(y, y_pred, weights="quadratic")`, `numpy.polyfit(y, y_pred, 1)[0]` |
| `mahalanobis_distance(x, mean, cov)`, `MahalanobisDistance` | `scipy.spatial.distance.cdist(x, mean[None], "mahalanobis", VI=numpy.linalg.inv(cov))` |

#### Conformal prediction and calibration

| 0.5.0 | 0.7.0 |
|:--|:--|
| `SplitConformal(alpha, normalize_fn=f)` | `SplitConformal(alpha)` on a distribution, whose standard deviation scales the intervals: `Normal(mean, difficulty)` |
| `MultiTargetConformal(alpha)` | `SplitConformal(alpha, per_target=True)` |
| `MonteCarloConformal(alpha)` on `samples` | `SplitConformal(alpha)` on `Empirical(samples)` |
| `EnsembleBatchCP` | `SplitConformal` on out-of-bag predictions |
| `CQR(alpha)` on `torch.cat([low, high], -1)`; `UACQR(alpha)` | `CQR(alpha)` on `QuantileDistribution([alpha / 2, 1 - alpha / 2], torch.stack([low, high], -1))`; `CQR(alpha, normalize=True)` |
| `CVPlus(alpha).calibrate_ensemble(oof, y, folds)` | `CVPlus(SplitConformal(alpha)).fit(oof, y, folds=folds)` |
| `LocalConformal(alpha, bandwidth=h)`, `LocalConformalMAD` | `SplitConformal(alpha).fit(pred, y, x=x, bandwidth=h)`; the bandwidth is in standard deviations of each feature |
| `CTI(alpha).calibrate(log_p, y)`, `ConformalizedDensity`, `ContrastiveFlowConformal`, `R2CConformal(alpha, bin_edges)` | `CTI(alpha).fit(dist, y)`, on any distribution with a density; bins are a `Histogram(edges, probs)` |
| `DistributionalConformal(alpha).calibrate(...)` | `DistributionalConformal(alpha).fit(dist, y)` |
| `MultivariateScoreConformal(alpha)` | `joint.JointConformal(alpha).fit(MultivariateNormal(mean, cov), y)` |
| `conformal.SLSConformal(loss, alpha)` | `torchregress.experimental.sls.SLSConformal(loss)`: the level is that of the loss |
| `calibration.SemiConformalCalibrator`, `test_time.WeightedSplitConformalAdapter`, `test_time.WeightedConformalRegressionAdapter`, `test_time.weighted_split_classification_predictive_batch` | `cp.fit(pred, y, weights=w)`; `cp(pred_new, test_weights=w_new)` |
| `ConformalPredictor`, `LevelSetConformalPredictor` | No public base class |
| `VarianceTemperatureScaler().fit(mean, var, y)`; `scaler.transform(var)` | `VarianceTemperatureScaler().fit(Normal(mean, var.sqrt()), y)`; `scaler(dist)` |
| `VarianceTemperatureScaler().fit(..., fit_floor=True)` | `VarianceTemperatureScaler(floor=True)` |
| `IsotonicMeanCalibrator().fit(mean, y)`; `.transform(mean)` | The same `fit`; `calibrator(mean)`, or `calibrator(dist)` to shift a distribution |
| `PITCalibrator().fit(u)`; `.transform(u)`; `.inverse(levels)`; `PITCalibrator.pit_from_gaussian(mean, std, y)` | `PITCalibrator().fit(dist, y)`; `calibrator(dist).cdf(y)`; `calibrator(dist).icdf(levels)`; `pit(Normal(mean, std), y)`. With PIT values `u` alone, `dist = Uniform(0., 1.).expand(u.shape)` and `y = u` |
| `BinnedPITCalibrator().fit(u, x)` | `BinnedPITCalibrator().fit(dist, y, x)`; `calibrator(dist, x)` |
| `VarianceRestoringCalibrator(method="quantile")` | `Empirical(y_cal).icdf(Empirical(pred_cal).cdf(pred))` |
| `calibration.CommonScaleSplineHead`, `calibration.ConditionBiasHead`, `calibration.RelativeSurveySplineHead` | `torchregress.experimental.multisource` |
| `ConformalRegressor(model, method="split")`; `"normalized"`; `"cqr"`; `"cv+"`, `"jackknife+"` | `ConformalRegressor(model, SplitConformal(alpha))`; the same with `predict=`, a function that returns a distribution; `[model_low, model_high]` with `CQR(alpha)`; `cv=5`, `cv=len(X)` |
| `CalibratedRegressor`, `calibrated_deep_ensemble` | `VarianceTemperatureScaler().fit(pred_cal, y_cal)`, with `pred_cal` a `Normal` or a `mixture` |

#### Several targets

| 0.5.0 | 0.7.0 |
|:--|:--|
| `GaussianJoint(mean, tril)`, `GaussianMarginals(mean, std)` | `MultivariateNormal(mean, scale_tril=tril)`, `Normal(mean, std)` |
| `SampleJoint(samples)`, `SampleMarginals(samples)`, `TemplateJoint` | `Empirical(samples, event_dims=1)`, `Empirical(samples)` |
| `QuantileMarginals(levels, quantiles)`, `BinnedMarginals(edges, probs)` | `QuantileDistribution(levels, quantiles)`, `Histogram(edges, probs)` |
| `MixtureJoint(members, weights)`, `MixtureMarginals` | `mixture(members, weights.log())` |
| `MaskedMarginalJoint(joint, dims)`, `ProjectedJoint(joint, dims)` | `marginal(joint, dims)` |
| `AffineJoint(joint, loc, scale)` | `propagate(AffineTransform(loc, scale), joint)` |
| `GaussianJoint.condition(dims, values)` | `condition(joint, dims, values)`, for mixtures and copulas too |
| `FlowJoint(loss, context)`, `CopulaSplineJoint(head, context)`, `ConditionalModelJoint(model, context)` | `loss.distribution(context)` |
| `as_joint(loss, output)`, `DistributionJoint(dist)`, `Marginals` | Any distribution over the targets serves as it is; `as_joint(dist)` adds masks of missing targets and latent scores |
| `joint.mean()`, `joint.covariance()`, `joint.hpd_level(y)` | `joint.mean`, `joint.covariance_matrix`, `metrics.hpd_level(joint, y)` |
| `JointRegressor(location="mse")` | `JointRegressor()`: its networks find the centres themselves |
| `JointRegressor(recal_fraction=, max_holdout=, defensive=, n_folds=, noise_dim=, energy_draws=)` | `JointRegressor()`: these are fixed now, and `recalibrate=False` trains on the rows that a recalibration would need |
| `JointConformal(score, alpha).calibrate(joint, y).region(joint_new).contains(y_new)` | `JointConformal(alpha).fit(joint, y).region(joint_new).contains(y_new)`: the prediction chooses the score |
| `SLSRegion(conformal, x)` | `conformal(x)` |
| `SampleBallScore(n_samples)` | `HPDScore()`, which gives a density to the draws of a prediction that has none |
| `MarginalRecalibrator`, `MarginalRecalibratedJoint` | `calibration.PITCalibrator`, with one map per target |
| `ScaleRecalibrator(about="center", n_samples=, max_iter=)`; `marginal_drift(z, x, n_samples)` | `ScaleRecalibrator()`, always about the `center` of the prediction; `marginal_drift(z, x)` |
| `LatentRecalibratedJoint` | What `LatentRecalibrator().fit(joint, y)(joint_new)` returns |
| `prerank_histograms(samples, y)`, `PreRankHistograms` | `metrics.multivariate_ranks(joint, y)` and `metrics.rank_pvalues` |
| `nees_consistency(mean, cov, y)`, `NEESConsistency` | `metrics.reduced_chi2(MultivariateNormal(mean, cov), y)`, near 1 when the covariance is right |
| `hpd_calibration(levels)`, `HPDCalibration`; `latent_calibration_error(joint, y)` | `metrics.pit_ks(levels)`, with `levels = metrics.hpd_level(joint, y)` |
| `coverage_by_mask(covered, mask)`, `CoverageByMask` | `metrics.coverage_by_group(covered, mask)` |
| `worst_slab_coverage(x, covered)`, `WorstSlabCoverage`; `conditional_coverage_gap(x, covered, alpha)`, `CoverageGap`; `dependence_error(samples, y)`, `DependenceError` | `metrics.worst_slab_coverage(covered, x)`; `metrics.conditional_coverage_gap(covered, x, alpha)`; `metrics.dependence_error(joint, y)`; each returns a dictionary |

#### Ensembles and Bayesian networks

`head` turns the output of a network into a distribution, for example `GaussianNLLLoss().distribution`.

| 0.5.0 | 0.7.0 |
|:--|:--|
| `HeteroscedasticEnsembleModel`, `MDNEnsembleModel`, `BinnedPDFEnsembleModel`, `CumulativeLinkEnsembleModel`, `RandomPartitionEnsembleModel`, `BaseEnsembleModel`, `EnsembleFitConfig` | `mixture([head(net(x)) for net in nets])`, with networks that you train |
| `SnapshotEnsemble` | The same, with a copy of the network at the end of each cycle of `CosineAnnealingWarmRestarts` |
| `SoftmaxModelCombiner`, `StackingEnsemble`, `DensityEnsemble` | `mixture(dists, stacking_weights(dists_val, y_val).log())` |
| `BatchEnsembleRegressor`, `HeteroscedasticBatchEnsembleModel`, `BatchEnsembleMLPBackbone`, `BatchEnsembleOutput` | `mixture(head(net(x)), dim=1)`, with `BatchEnsembleLinear` layers in `net` |
| `MCDropoutWrapper(net)`, `enable_dropout` | `posterior_predictive(net, x, head)` |
| `BayesianNeuralNetwork`, `HeteroscedasticBNN` | `posterior_predictive(net, x, head)`, with `VariationalLinear` layers in `net` |
| `SWAG(net, max_num_models=20)`; `collect_model`; `sample` | `SWAG(net, rank=20)`; `update_parameters(net)`; `posterior_predictive(net, x, head, posterior=swag.posterior())` |
| `MultiSWAG` | `mixture` of several of these |
| `FullNetworkLaplace`, `algorithms.HeteroscedasticLaplaceRegressor`, `algorithms.NaturalHeteroscedasticHead`, `algorithms.NaturalReparamHead` | `laplace(last_layer, features, head)`, then `posterior_predictive` |
| `algorithms.IVON(params, lr, ess, beta2=...)` with `sampled_params()` and a scheduler | `ensemble.IVON(params, lr, n_data=n, n_steps=epochs * len(loader))` with `step(closure)`, then `posterior()`: it sets both rates itself. The prior and the start are standard deviations, `prior_std=1.0` and `init_std=0.05`, in the place of `weight_decay=` and `hess_init=`, which meant other widths for every number of rows |
| `parse_heteroscedastic_output(out)` | `GaussianNLLLoss().distribution(out)` |

#### Algorithms

| 0.5.0 | 0.7.0 |
|:--|:--|
| `iteratively_reweighted_fit(IRLSCallbacks(residuals, refit), state, IRLSFitConfig(...))`, `IRLSProblem`, `IRLSFitResult`, `IRLSIteration`, `IRLSBreakdownError` | `iteratively_reweighted_fit(residuals, refit, state, weight="huber")`, a dictionary |
| `IRLSContinuationStage` | Two calls, the second from the state of the first |
| `reweight_fixed_predictions`, `IRLSConfig` | `robust_weights(residuals / sigma, "tukey")` |
| `SIMEX(model_factory, train, sigma_u).fit(x, y).predict(x_new)` | `simex(estimator, Normal(x, sigma_u))["estimate"]`, where `estimator(x)` fits and returns what you want to correct |
| `RegressionCalibration(sigma_u).fit(x).transform(x)` | `RegressionCalibration().fit(noisy)(noisy).mean`, with `noisy = Normal(x, sigma_u)` |
| `ForwardInversionRegressor`, `build_decoder_mlp` | Train a decoder with any loss, then `BatchedIRLSProblem.gauss_newton(decoder)` |
| `LatentNN` | `losses.OrthogonalDistanceRegressionLoss` |
| `NoiseAwareRegressor`, `ErrorAwareFeatureEncoder` | `net(torch.cat([x, sigma_x.log()], -1))` |
| `TaylorInducedCovarianceHead` | `convolve(propagate(net, Normal(x, sigma_x)), Normal(0.0, sigma))` |
| `ContinuousGroupDRO(group_edges)` | `losses.GroupDROLoss(n_groups)(y_pred, y, group=torch.bucketize(y, edges))` |

#### Inference and causal effects

| 0.5.0 | 0.7.0 |
|:--|:--|
| `ppi_mean_ci`, `ppi_pp_mean_ci`, `ppi_calibrated_mean_ci`, `PPIConfig` | `interval(ppi_mean(y, pred, pred_unlabeled), alpha=0.1)`; `power=1` gives plain PPI |
| `ppi_quantile_ci(..., q=0.5)`, `ppi_ols_ci` | `ppi_quantile(y, pred, pred_unlabeled, 0.5)`, `EstimatingEquationPPI` with the score of least squares |
| `ppi_diagnostics` | `ppi_mean(...).scale` against `ppi_mean(..., power=0).scale`, the standard error of the labels alone |
| `orthogonal_partially_linear(y, x, z)`, `OrthogonalEstimate`, `random_fourier_features`, `median_heuristic_bandwidth`, `naive_linear_estimate` | `partially_linear_effect(y, t, z)`, the distribution of the estimate, with splines of each confounder, or any scikit-learn regressor as `model=` |
| `causal.dr_ate`, `causal.dr_cate`, `causal.dr_policy_value`, `causal.causal_overlap_report` | `doubly_robust_scores(y, t, z, outcome_model=..., propensity_model=...)`: the mean of `scores` is the effect, a regression of them on `z` the effect per row, and `propensity` shows the overlap |
| `constraints.project_simplex`, `constraints.project_simplex_euclidean`, `constraints.project_monotone_cdf`, `constraints.active_set_qp` | `DistributionPPI(...).fit().constrained("simplex")` or `"monotone"`, for the estimate of a distribution |
| `cross_fit_predict(fit, predict, x, y, x_unlabeled, folds)` | A loop over `folds = block_folds(blocks, K)`, or `cross_val_predict` of scikit-learn |
| `constraints.NonNegativeHead`, `constraints.BoundedHead`, `constraints.SimplexHead` | `transform_to(constraint)(out)`, with `constraints.positive`, `constraints.interval(a, b)` or `constraints.simplex` of torch |
| `constraints.NonCrossingSort`, `constraints.SpectralNormWrapper` | `out.sort(-1).values`, `torch.nn.utils.parametrizations.spectral_norm` |
| `flow_score(flow)`, `ratio_classifier_score(classifier)` | `lambda theta, x: flow(theta).log_prob(x)`, `classifier` |
| `profile_interval(..., threshold)`, `wilks_threshold(confidence)` | `profile_interval(..., alpha=0.1)` |
| `grid_log_posterior(scores, log_prior=p)`, `posterior_log_weights`, `maximum_likelihood_estimate(scores, hypotheses)`, `grid_expectation(prob, grid, f)`, `effective_sample_size` | `(scores + p).log_softmax(-1)`, `hypotheses[scores.argmax(-1)]`, `prob @ f(grid)`, `RatioPosterior.effective_sample_size()` |
| `NeymanConfidenceSet(critical).contains(theta, statistic)` | `statistic <= critical(theta)`, with a `CriticalValueRegressor` |
| `binned_conditional_coverage`, `BinnedCoverage`; `smooth_conditional_coverage`, `SmoothCoverage` | `metrics.coverage_by_group(covered, bins)`; `metrics.conditional_coverage(covered, theta)` |
| `WaldoConformal`, `WaldoPosteriorCalibrator`, `WaldoDensityConformal` | `joint.JointConformal(alpha, MahalanobisScore())` |
| `WaldoCriticalValueRegressor`, `waldo_statistic(mean, theta, cov)` | `CriticalValueRegressor`, `2 * (dist.log_prob(dist.mean) - dist.log_prob(theta))` with `dist = MultivariateNormal(mean, cov)` |
| `WifiRatioEnsemble`, `MixtureFractionEstimate` | `torchregress.experimental.wifi` |

#### Shift, networks and utilities

| 0.5.0 | 0.7.0 |
|:--|:--|
| `estimate_target_prior_em`, `estimate_target_prior_bbse`, `apply_label_shift_correction`, `estimate_label_shift_weights`, `PosteriorLabelShiftAdapter`, `LabelShiftEMConfig`, `LabelShiftEstimate`, `correct_gaussian_predictions_for_label_shift`, `GaussianLabelShiftConfig`, `gaussian_bin_edges_from_targets`, `gaussian_bin_probabilities`, `gaussian_moments_from_binned_probabilities`, `calibration.BinnedLabelShiftEstimator` | `LabelShift().fit(pred_source, pred_target)`, then `shift(pred)` for predictions and `shift.weights(y)` for a conformal fit |
| `DomainClassifierRatioEstimator`, `ScoreCDFReweighter`, `OptimalTransportCoverageGap` | `DensityRatio().fit(x_source, x_target)`, then `ratio(x)` |
| `RecursiveBayesianHead(d, forgetting_factor=f)`, `partial_fit` | `BayesianLinearHead(forgetting=f)`, `update` |
| `DelayedLabelResidualAdapter` | `BayesianLinearHead(forgetting=f)` on the predictions, updated when the labels arrive |
| `BayesianLinearHead(d, noise_variance=v)`; `.predict(x)` | `BayesianLinearHead(noise_std=v ** 0.5)`, or fit the noise by leaving it out; `.distribution(x)` |
| `ParameterEMA(decay)`, `utils.update_ema_teacher_` | `torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(decay))` |
| `models.GaussianCopulaSplineHead(context_dim, d)` | `losses.GaussianCopulaSplineLoss(n_targets)` on a network of your own |
| `models.cfm_loss(velocity, context, y)`, `models.sample_cfm(velocity, context)` | `losses.FlowMatchingLoss(velocity, n_targets)`; `.distribution(context)`, which draws and now has a density |
| `FlowMatchingMLP(d, c, hidden=(128, 128))` | `FlowMatchingMLP(d, c, hidden_dim=64, n_blocks=4)`: a residual network, much closer to narrow and separate peaks |
| `models.MarginalContrastiveDensity` | A flow for the marginal and `NeuralRatioLoss` for the ratio, combined by `inference.RatioPosterior` |
| `prediction.PredictiveBatch`, `prediction.quantiles_to_density_grid`, `prediction.bars_to_density_grid`, `prediction.samples_to_density_grid` | `QuantileDistribution`, `Histogram`, `Empirical`: `dist.log_prob`, `dist.cdf`; `to_table` to store them |
| `experimental.semi_supervised.build_consensus_predictive_batch(views)`, `experimental.semi_supervised.conformal_width_to_weight(lower, upper, tau)` | `mixture(views)`, `(-(upper - lower) / tau).exp()` |
| `experimental.drift.BudgetFamily`; `experimental.drift.selection_weight_box(propensity, gamma)` | A plain string; `(odds / gamma, odds * gamma)`, with `odds = 1 / propensity - 1` |
| `utils.CORALHead(d, num_classes)`, `utils.ordinal_predict`, `utils.cumulative_logits_to_pmf`, `utils.cumulative_probs_to_pmf` | `models.CORALHead(in_features, n_classes)`, `CumulativeLinkLoss().distribution(logits)` |
| `utils.TargetTransform`, `utils.LogTransform`, `utils.SqrtTransform`, `utils.BoxCoxTransform`, `utils.YeoJohnsonTransform`, `utils.IdentityTransform`, `utils.make_target_transform` | `torch.distributions.transforms` and `propagate(transform, dist)` |
| `utils.ipw_weights(propensity)`, `utils.set_all_seeds(seed)` | `1 / propensity`, `torch.manual_seed(seed)` |
| `utils.EnsemblePerturbationAugmenter` | `x + sigma * torch.randn(n, *x.shape)` |

#### Labels from several sources

`experimental.latent` takes distributions as predictions and as labels. For normal distributions and mixtures of them
its likelihood is exact.

| 0.5.0 | 0.7.0 |
|:--|:--|
| `LatentLabelNLL(measurement, selection)` | `LatentLabelLoss({name: LabelSource(...)})`, called as `loss(pred, {name: Normal(value, error)})` |
| `GaussianMeasurement`, `OutlierMixtureMeasurement`, `MeasurementHead` | `LabelSource(bias=..., slope=..., scatter=..., outliers=Uniform(low, high))` |
| `StudentTMeasurement` | `LabelSource(outliers=...)`: labels with heavy tails are labels that are sometimes wrong |
| `ReportedMeasurement`, `ReportedDistribution`, `report_from_gaussian`, `report_from_mixture`, `report_from_samples`, `report_from_grid`, `report_from_quantiles` | The distribution itself as label: `Normal`, a mixture, `Empirical`, `Histogram` or `QuantileDistribution` |
| `divide_gaussian_prior(report, m, s)` | `LabelSource(interim_prior=Normal(m, s))` |
| `ForwardModelMeasurement(simulator)` | The fit of the simulator as label: `MultivariateNormal(theta, precision_matrix=J.mT @ W @ J)` |
| `SelectionHead`, `LogisticSelection`, `KnownSelection` | `LabelSource(selection=logit)`, with a module or a function of the true label |
| `ConstantSelection`, `LogisticSelection(depends_on_latent=False)` | Nothing: such a choice does not change the fit |
| `LatentNodes`, `gaussian_nodes`, `mixture_nodes`, `grid_nodes`, `sample_nodes`, `focused_nodes`, `concat_nodes`, `gaussian_log_prob` | The prediction itself: `Normal`, a mixture, `Histogram` or `Empirical` |
| `LatentPosterior` | `loss.posterior(pred, labels)`, a distribution, and `loss.outlier_probability(pred, labels)` |
| `label_scores`, `source_holdout_scores`, `gaussian_mixture_crps` | Any metric on `source(pred, noise_std=error)`, the distribution of the labels of a source |
| `leave_one_source_out`, `LeaveOneSourceOutResult` | A loop over the sources |
| `node_moments`, `mixture_moments`, `stacked_moments`, `distribution_distances` | `dist.mean`, `dist.stddev`; the distances are gone |
| `experimental.ppi_selection.latent_selection_probability(head, y)` | `torch.sigmoid(selection(y))` |

#### Plots

| 0.5.0 | 0.7.0 |
|:--|:--|
| `plot_prediction_intervals`, `plot_distribution_comparison` | `plot_intervals(pred, y)` |
| `plot_reliability_diagram`, `plot_gaussian_reliability_diagram` | `plot_calibration(pred, y)` |
| `plot_pit_histogram(mean, std, y)` | `plot_pit(Normal(mean, std), y)` |
| `plot_uncertainty_vs_error`, `plot_binned_metrics` | `plot_uncertainty(pred, y)` |
| `plot_corner_plot(samples, param_names=names, true_vals=truth)` | `plot_corner(samples, names=names, truth=truth)` |
| `plot_risk_coverage_curve` | matplotlib on the output of `metrics.risk_coverage_curve` |

### Removed

These have no replacement.

| Gone | Why |
|:--|:--|
| `losses.GaussianWassersteinBoundLoss`, `losses.gaussian_wasserstein_bound_loss`, `losses.symmetric_spd_matrix_sqrt` | Needs a covariance as target. `torch.distributions.kl_divergence` compares two normal distributions |
| `losses.student_t_efficiency` | Rarely used |
| `losses.FeatureDistributionSmoother` | It often hurts: Puetz et al. (2026), [doi 10.1007/s10462-026-11570-1](https://doi.org/10.1007/s10462-026-11570-1) |
| `losses.PrimeLoss`, `losses.uniform_proxy_targets` | No gain over squared error in our tests |
| `algorithms.VIRLoss`, `algorithms.VIRRegressor` | Worse than squared error in our tests. Puetz et al. (2026) report gains with the code of the authors |
| `algorithms.VIDSRegressor`, `algorithms.AdaptivePriorGuide`, `algorithms.sample_synthetic_environments` | Not the method of the paper that it named |
| `algorithms.NeighborhoodCovariancePseudoLabeler`, `algorithms.NeighborhoodCovarianceConfig`, `models.NormalizingFlowMap`, `losses.PoissonGaussianLikelihoodRatioLoss` | Too little evidence |
| `conformal.DensityConformal` | No theory, and its intervals were narrower where data are rare |
| `conformal.PrevalenceAdjustedCP` | Its score is made for classes; for coverage in each range of the target, use `groups=` |
| `test_time.FeatureStatNormalizer`, `test_time.WeightedSubspaceMomentAligner`, `test_time.SubspaceAlignmentState`, `calibration.RepresentationShiftInflator`, `test_time.LocalConsistencyConfig`, `test_time.local_consistency_weights`, `test_time.pseudo_label_targets`, `test_time.select_high_confidence`, `test_time.confidence_scores`, `test_time.entropy_scores`, `test_time.flatten_adaptation_parameters`, `test_time.AdaptationBatch`, `test_time.SupportsPredictiveBatch`, `test_time.CausalTTAHarness` | Parts of test-time adaptation experiments |
| `experimental.transport` (`ShiftFactoredPredictiveTransport`, `ShiftFactoredTransportConfig`, `ShiftFactoredTransportState`), `experimental.joint_tta` (`JointDistributionalTTA`, `JointTTAResult`) | Research code that is not ready for a library |
| `algorithms.WarmupMCTrainer`, `algorithms.GroupDROTrainer`, `models.fit_tabular`, `models.fit_tabular_ensemble`, `models.TabularFit`, `models.TabularEnsembleFit`, `models.TabularMLP`, `models.PeriodicEmbedding`, `models.TabularPreprocessor` | Training loops and tabular networks: use your own |
| `metrics.huber_loss`, `metrics.HuberMetric`, `metrics.normalized_rmse`, `metrics.NormalizedRMSE`, `metrics.median_absolute_error`, `metrics.MedianAbsoluteError`, `metrics.trimmed_mean_squared_error`, `metrics.TrimmedMeanSquaredError`, `metrics.MultivariateMAE`, `metrics.MultivariateRMSE`, `metrics.wasserstein_gaussian_p2`, `metrics.WassersteinGaussian`, `metrics.censoring_rate`, `metrics.interval_overlap_rate`, `metrics.consistency_error`, `metrics.pseudo_label_acceptance_rate`, `metrics.RejectionPolicy`, `metrics.entropy_score`, `metrics.EntropyScore`, `metrics.kernel_density_score`, `metrics.KernelDensityScore`, `metrics.typicality_score`, `metrics.TypicalityScore`, `metrics.ood_metrics_report` | One line of torch, or a duplicate of another package |
| `joint.select_dependence` | `JointRegressor` chooses its copula itself |
| `calibration.bspline_basis_with_derivative` | A part of the heads in `experimental.multisource` |
| `experimental.drift.BudgetMonitor`, `experimental.drift.environment_threshold`, `experimental.drift.EnvironmentThreshold`, `experimental.drift.ratios_from_class_probs` | Research code that is not ready for a library |
| `metrics.task_agnostic_correlations`, `metrics.TaskAgnosticCorrelations` | Rarely used. `nll` and `energy_score` judge a covariance |
| `metrics.frozen_readout_metrics`, `metrics.representation_geometry_report`, `metrics.target_ordering`, `metrics.neighbour_target_gap` | Diagnostics of learned features, which only our benchmarks used |
| `viz.plot_residuals`, `viz.plot_qq_plot`, `viz.plot_residual_histogram`, `viz.plot_calibration_curve`, `viz.plot_target_density_error_overlap`, `viz.plot_conditional_density_slices`, `viz.plot_censored_survival_curves`, `viz.plot_learning_curves`, `viz.plot_validation_metrics`, `viz.plot_early_stopping`, `viz.plot_lr_find_results`, `viz.plot_performance_comparison`, `viz.plot_parameter_sensitivity`, `viz.plot_feature_importance`, `viz.plot_model_ensemble_contributions`, `viz.plot_simex_extrapolation`, `viz.plot_causal_uplift_qini`, `viz.set_style`, `viz.save_figure` | General plots that say nothing about uncertainty |
| `utils.CDFBasis`, `utils.LinearSplineBasis`, `utils.Augmentation`, `utils.Adversarial`, `utils.generate_pseudo_labels` | Not used by any method of the library |
| `comparison` (`timed_call`, `print_comparison_summary`, `print_fairness_notes`, `set_comparison_seed`, `write_comparison_summary_json`), `torchregress.health` and the command `torchregress-health` | Tools for benchmarks and installation |

### Changed results

The names stay, but the numbers differ from 0.5.0.

- Under `torch.autocast` the losses are computed in single precision, not in the half precision of the network.
- `MultiExpectileLoss` is half and `TweedieLoss` twice what it was, to match the usual definitions. `BetaNLLLoss` averages
  over the targets instead of adding them.
- `BinnedDensityLoss` and `DiscreteWasserstein1Loss` put a target that lies on an edge in the upper bin.
- `GaussianNLLLoss`, `BetaNLLLoss`, `GaussianCRPSLoss` and `FaithfulGaussianLoss` read the last half `s` of the outputs
  of a network as the log variance only up to a standard deviation of 1. Beyond, that is `1 + s / 2`: the exponential
  could multiply the CRPS of a test set by five, all of it on a few unusual rows. Standardize the targets. For a log
  variance of your own, `nll(Normal(mean, (s / 2).exp()), y)`.
- `MultivariateGaussianLoss` and `LowRankGaussianLoss` read the raw output of a network. A full covariance, also in a
  `MixtureDensityLoss` or a `GaussianCopulaSplineLoss`, is a regression of each target on others. Its slopes are divided
  by the number of targets, and low-rank loadings by the square root: with many targets networks learn better that way.
  Partly observed rows are scored by the exact marginal of what was observed. In a `GaussianCopulaSplineLoss` spreads
  beyond `bound` grow like a logarithm: on unusual rows they could reach thousands.
- `iteratively_reweighted_fit` takes the MAD about zero, as statsmodels does. In single precision it stops once only
  rounding moves the weights: for targets such as 1000 ± 1 it made all 50 refits and said that it had not converged.
- `simex` extrapolates in the reliability of the inputs instead of fitting a parabola to the added noise.
- A missing target (`NaN`) without a `mask` gives `NaN` in every metric. The coverage of an interval counted it as a
  miss.
- `metrics.nll` is infinite for a target outside the support of its law, where it raised an error. The losses raise it.
- The `k`-th smallest of `S` draws has the level `k / (S + 1)` in intervals, PIT values and recalibration. The 90%
  intervals from 20 draws of a right model cover 90% of the targets instead of 81%, and those from 100 draws 90% instead
  of 88%.
- The conformal intervals of several targets that together cover the whole vector have one width per target, in the units
  of each (Rousseau and Messoudi 2026). They all had the same width, that of the target with the largest errors.
- Every `fit` refuses a missing target (`NaN`) and says so, except those that learn from the others, such as that of
  `JointRegressor`. Many take a `mask`. One missing target switched `ScaleRecalibrator` off for all rows of it, as did
  one prediction without any spread.
- `BayesianLinearHead` measures the precision of its prior relative to the noise, one for each target, and does not
  shrink the intercept. Features in different units get a prior in units of their spread.
- `JointRegressor`, its marginal engines and the copulas fit residual networks and predict with an average of the last
  weights. On eight data sets their log scores and energy scores are as good as before or better, most of all with many
  targets and little noise.
- `JointRegressor` clamps a feature one standard deviation beyond the range of the training rows, not at the range
  itself. Its predictions and regions are on the device of the rows, on the CPU for an array or a data frame: they were
  on the GPU wherever the networks had been trained there.
- `create_flow_model` starts with a learned location and scale of each target, given the context and the targets before
  it, and a transform that makes heavy tails light. Standardized targets of any range fit, and `bound=` is only for the
  flow without them.
- `JointRegressor` raises an error when there are too few calibration rows for `alpha`, where it returned an unbounded
  region.
- `PITCalibrator` fits a smooth map with a density, through about `sqrt(m) / 2` of the `m` PIT values, where it took the
  empirical distribution of all of them. `LatentRecalibrator` chooses its knots by the same rule. Their normal scores are
  evenly spaced, from the smallest value to the largest, and the coverage of 95% regions is off by a third less in our
  tests.
- `ScaleRecalibrator` scales the prediction of a flow about the image of its latent origin, not about a mean that took
  1,024 draws of each row at every call.
- The mean and the covariance of a joint prediction without closed forms come from draws of a random stream of their own,
  so that equal predictions have equal moments. The variances of a copula are the exact ones of its marginals.
- `HPDScore` ranks the targets that are less likely than all its draws by their density, where they were tied. For draws
  without a density the region is a level set of a kernel density, not balls around the draws: 13% smaller per target
  at the same coverage in our tests.
- `block_bootstrap_ci` gives a 95% interval by default, not 68%, and tensors in the shape of the statistic. The statistic
  receives the numbers of the rows as a tensor.
- `EstimatingEquationPPI` draws the resamples of its bootstrap on the CPU, so that a seed gives the same region on every
  device.
- `cov`, `se` and `cov_gold` of `EstimatingEquationPPI` and `DistributionPPI` are those of the jackknife over the blocks,
  HC3 for least squares. The plain sandwich was too small for few labelled rows: with 100 of them, 90% intervals of the
  coefficients of a regression on the California housing data covered 81%, and now cover 86%. Where a single block
  identifies a coefficient, as with the only labelled row of a category, its variance is infinite.
- `lam="auto"` and `"auto_diag"` of `EstimatingEquationPPI` minimise the variances relative to those of the gold rows
  alone, on average over the parameters. Their plain sum depended on the units of the covariates. A parameter that the
  gold rows fit exactly, such as the mass of a bin without a label, does not count, nor does one that they leave
  infinite, such as the coefficient of a group without an event in a logistic regression. With `"auto_diag"` such a bin
  or group had the power 0, so that its mass was 0 with a standard error of 0. It now has the common power of the others.
- `EstimatingEquationPPI` raises an error if the rows do not identify every free parameter, and names those that they
  leave open. It returned one of the solutions, which one depended on the start, with `converged=True` and a small
  standard error.
- `EstimatingEquationPPI` shortens a step that leaves the domain of the score, where the score raises a `ValueError` or
  returns NaN; the error ended the fit. `converged` is judged by the full step, not by the part of it that was taken.
- A conformal fit with `weights=` needs the weight of each new row, or one bound for all of them, as `test_weights=`. It
  took the mean weight of the calibration rows, with which 80% intervals covered 73% in our test.
  `experimental.drift.DriftRobustConformal` takes their largest weight instead of the mean.
- `plot_joint_diagnostics` fits on a page. It draws four of the six summaries of `multivariate_ranks`, since
  `average_rank` and `band_depth` show the faults of `location` and `energy` again, and up to 8 targets; curves of the
  joint coverage outside their band are orange like the other departures.

### Fixed

Repeat the run if you used one of these in 0.5.0.

- A masked `NaN` target gave `NaN` gradients in most losses, although the loss was finite. A batch without rows gave a
  loss of `NaN`: it is now 0, with a gradient of 0.
- `TeacherStudentTrainer` gave every parameter group of the optimizer the learning rate of the first one.
- `SIMEX.predict` added noise to the inputs that it predicted at. On clean inputs it did no better than an uncorrected
  fit.
- `RegressionCalibration` depended on the units of the features: with one of two correlated features in units a thousand
  times smaller, slopes of 1 and 1 came out as 1.31 and 1.11.
- `FunctionalEIVLoss` and `OrthogonalDistanceRegressionLoss` hardly corrected the attenuation: 1.64 for a slope of 2 at
  equal noise. `OrthogonalDistanceRegressionLoss` now gives 1.98.
- On a GPU, the CDF of the Student-t and the density of the skew-t were `NaN` in the tails from 1e7 degrees of freedom,
  which a network can reach on Gaussian data. One formula now serves every device, and the `Beta`, `Binomial` and
  `NegativeBinomial` CDFs too: it is right to 1e-9 for counts up to 1e12.
- Spline flows and `GaussianCopulaSplineLoss` could give `NaN` in single precision, for a few targets near the knots of
  a steep spline: its inverse took the square root of a difference that rounding made negative.
- `RankSimLoss` had almost no effect at its default strength, because its gradient shrank with the loss.
- `BalancedMSEBMC` counted the density of the targets twice with its default prior.
- `SWAG` sampled from twice the covariance of the paper. The members of `BatchEnsembleLinear` started almost equal and
  shared one bias.
- `BayesianNeuralNetwork`, `MCDropoutWrapper`, `FullNetworkLaplace` and `SnapshotEnsemble` left out the noise of the
  target, so their intervals were too narrow for new observations.
- `MonteCarloConformal` with targets `[n, 1]` and `PrevalenceAdjustedCP` without groups gave intervals of the wrong width
  (94% and 97% coverage in our tests, for 90%), and `LocalConformal` had no coverage guarantee.
- `robust_weights` ignored parameters that it did not know: `{"c": 1.0}` with `"huber"` used the default 1.345.
- Rounding could put the targets that tie with a conformal threshold outside their intervals, all of them at once: with
  many equal targets, such as claims of zero, the coverage could fall to 0. The bounds are now rounded outward.
- The rank of a conformal threshold could be one too high through rounding, for example with 149 rows at `alpha=0.18`.
- `CORALHead` could not give a probability above one half to `P(y > 0)` at zero features, and took thousands of steps to
  learn well-separated classes. A learned factor on its logits fixes the second.
- `SLSLoss` with several components evaluated its frontier at the initial temperature instead of the trained one, and a
  checkpoint did not hold its step counter.
- `RecursiveBayesianHead` forgot once per call, so its answer depended on the batch size, and `auto_noise=True` ignored the
  data.
- On an Apple GPU, which has no double precision, the PPI functions and the stacking weights raised an error. They now
  take their sums on the CPU.
- Neural copulas, `fit_tabular_ensemble`, `ForwardInversionRegressor`, `GroupDROTrainer` and `VIRRegressor` left the
  generator of the GPU at their own seed, so that what a script drew there next did not depend on the seed of the script.
- `energy_score` and `variogram_score` held every pair of draws, or of targets, at once: 5 GB for 20,000 rows of three
  targets with 256 draws. They now work in blocks, within 0.1 GB.
- The volume of a joint region was too small where the prediction is too narrow and has no latent map, as for mixtures:
  with half the right width, by a factor of 1.2 to 1.8 per target. The bounding box of a region without a closed form
  was too small too: by 11% per target for five targets and by 35% for 16, and by 40% for five counts that vary five
  times as much as predicted. The errors are now about 3% and 1%.
- `sample_cfm` took Euler steps, so that its draws were too narrow: by 4% for a standard normal, and by a third for a
  density a thirtieth as wide. Midpoint steps bring the error below 0.4%, at the same cost.
- With strongly correlated targets, marginals, conditional predictions and densities of rows with missing targets lost
  their digits in single precision, or raised an error. For targets whose own noise is a thousandth of what they share,
  log densities were off by up to 2.6, and that of PyTorch's `LowRankMultivariateNormal` by 18 (median) for 40 targets
  with eight factors. The errors are now about 0.001 and 0.002. `OrthogonalDistanceRegressionLoss` with several precise
  targets has the same fix.
- `risk_coverage_curve` ordered rows with the same uncertainty by their position in the data, so that a constant
  uncertainty had an area above or below the mean risk by chance. They now count with their mean risk.
- The standard errors of `batched_iteratively_reweighted_fit` were too small with Student-t weights and other robust
  ones: by 14% for five degrees of freedom, so that 90% intervals covered 84%. They now follow from the curvature of the
  objective.
- In single precision, `solve_normal_equations` gave `NaN` for two equal columns, because rounding swallowed its ridge of
  1e-8. The default ridge is now the square root of the rounding unit: 1.5e-8 in double precision, 3.5e-4 in single.
- `profile_interval` did not reach the values beyond which the likelihood is zero: for one draw of a uniform law on
  `[0, theta]` its lower end was up to 6% below the draw.
- `GEVNLLLoss` gave no gradient to a shape of exactly 0, so that a network whose last layer starts at zero never learned
  it.
- `EstimatingEquationPPI` with a covariate of 1e8 or more, such as a mass, gave an intercept of 0 with a standard error
  of 0 and `converged=True`.
- `constrained` of a `DistributionPPI` estimate stopped with an error, or was wrong, for 2 in 5 histograms whose masses
  differ by a factor of 1e8.
- A `JointRegressor` that was fitted on a GPU could not predict on a machine without one. It now follows the
  `map_location` of `torch.load`. A `DistributionPPI` and the posterior of a `MarginalRatioEstimator` could not be saved
  at all.
- `JointRegressor` needed targets near 1. For fluxes of 1e-17 its predictions were off by a factor of 1e9, and dates
  lost their digits in single precision. The fit is now the same in any units, and the predictions have the precision
  of `Y`.
- Importing torchregress switched off PyTorch's own checks of distributions, through zuko, so that `Normal(0.0, -1.0)`
  passed in silence. They now stay as you have them. As in PyTorch, a distribution that you make with NaN for the rows
  without a value needs `validate_args=False`.
- A data frame with a column of booleans beside its numbers, a nullable one or a big-endian array (as FITS files hold)
  raised an unclear error, and the masked values of a NumPy or Astropy array were read as numbers. A missing value is
  now `NaN` in every table, and text raises an error that says so.
- The networks of `ConditionalGaussianCopula`, `MixtureDependence` and `FlowDependence` extrapolated for covariates far
  outside those of the fit. A few such rows took the mean log density of one benchmark fit from 17 to -1e12. Covariates
  are now clamped to the fitted range, as `JointRegressor` does.
- The log likelihoods of large counts lost their digits in single precision: by up to 0.15 at 100,000 counts and by 1 at a
  million. `PoissonGaussianLoss` refused expected counts above 25,000. It now takes any, in less time (2 µs per value
  instead of 14 to 200 on one core), and its `distribution` gives intervals and the CRPS.
- Far below its centre, PyTorch's logarithm of the normal CDF has the wrong gradient: by 4% at 1,000 standard deviations
  in single precision, and zero at 100,000. Censored and truncated likelihoods now have the exact one. The gradient of
  a histogram with an empty bin and known noise is finite.

### Licence

`IVON` is a new implementation, written from the paper (Shen et al. 2024). The code in 0.3.0, 0.4.0 and 0.5.0 followed the
authors' package, which is under the GPL; torchregress is under the MIT licence.

### Packaging

- `torchmetrics` is no longer a dependency.
- The documentation is built with `mkdocstrings`, and the example scripts are now pages of the gallery.

## [0.5.0] - 2026-12-13

### Added

- Runnable docstring examples for every conformal predictor and post-hoc calibrator,
  run by `tests/test_docstring_examples.py`; README gains a map of the stable modules.
- Multi-target documentation: runnable docstring examples for every public class and
  function of `torchregress.joint` and for the multi-target losses (`MultivariateGaussianLoss`,
  `LowRankGaussianLoss`, `KnownCovarianceGaussianNLL`, `MixtureDensityLoss`, `SLSLoss`,
  `JointBinnedDensityLoss`), metrics (`energy_score`, `variogram_score`, the sample HPD
  metrics, `MultivariateRMSE`/`MAE`, `mahalanobis_distance`), `SLSConformal`,
  `GaussianCopulaSplineHead` and the joint plots, all run by `tests/test_docstring_examples.py`.
  The multi-target guide now has code that runs in
  every section (each head, the three conformal routes, ensembles) and a new section on
  evaluating joint predictions. `tests/test_docs_pages_run.py` runs the multi-target and joint
  guides, `api/joint.md` and `metrics/multivariate.md` as written. The full-covariance and
  low-rank Gaussian examples check the learned covariance against the true noise model,
  calibrate a joint ellipsoid, and have docs pages.
- `torchregress.experimental.multiple_testing`: Benjamini–Hochberg (with the
  Benjamini–Yekutieli correction for arbitrary dependence) and e-BH false-discovery-rate
  control, Donoho–Jin higher criticism (HC and HC⁺, missing tests allowed) and rank
  \(p\)-values against null draws (`empirical_p_values`), for scans that test many cells.
- `torchregress.experimental.semi_supervised.doubly_robust_pseudo_loss`: doubly robust
  self-training (Zhu et al. 2023) from per-row student losses on labelled rows
  (true and pseudo-labels) and unlabelled rows (pseudo-labels), with a correction
  weight, optional \(a/\pi(x)\) gold weights and a pooled or unlabelled-only teacher term.
- `torchregress.experimental.ppi_selection`: PPI when gold labels are
  selected on the label (missing not at random). `selection_gold_weights` gives
  \(a/\pi(x, y)\) gold weights, `latent_selection_probability` evaluates a fitted
  `torchregress.experimental.latent` selection head at the gold labels, and `ppi_selection_bounds`
  returns sharp marginal-sensitivity bounds (`gold_weight_box`, `hajek_bounds`) on every
  coordinate of a `DistributionPPI` estimate, with a block-bootstrap band.
- `TeacherStudentTrainer.fit(val_loader=..., patience=...)`: `val_loader` was accepted
  and ignored; it now evaluates the supervised loss on held-out labelled rows after every
  epoch (`history["val_loss"]`) and restores the best epoch's weights
  (`history["best_epoch"]`). `patience` stops after that many epochs without improvement.

### Changed (import paths)

0.5 splits the library into stable modules and one research-track namespace. There are
no compatibility aliases: update imports as below.

- Conformal predictors moved from `torchregress.losses` to the new `torchregress.conformal`:
  `SplitConformal`, `CQR`, `UACQR`, `CVPlus`, `CTI`, `LocalConformal`, `LocalConformalMAD`,
  `DensityConformal`, `DistributionalConformal`, `EnsembleBatchCP`, `MonteCarloConformal`,
  `MultiTargetConformal`, `MultivariateScoreConformal`, `PrevalenceAdjustedCP`,
  `R2CConformal`, `SLSConformal`, `LevelSetConformalPredictor`, `ConformalPredictor`,
  `ConformalizedDensity` and `ContrastiveFlowConformal`. Module: `losses.conformal` is
  now `conformal.predictors`. `ConformalLoss` stays in `torchregress.losses`.
- WALDO moved from `torchregress.losses` to `torchregress.inference`, beside the other
  Neyman constructions: `WaldoConformal`, `WaldoCriticalValueRegressor`,
  `WaldoDensityConformal`, `WaldoPosteriorCalibrator`, `waldo_statistic`. Module:
  `losses.waldo` is now `inference.waldo`.
- Research-track code moved under `torchregress.experimental` (tested, but names and
  defaults may change between minor releases):

  | 0.4 path | 0.5 path |
  |:--|:--|
  | `torchregress.latent` | `torchregress.experimental.latent` |
  | `torchregress.semi_supervised` | `torchregress.experimental.semi_supervised` |
  | `calibration.DriftRobustConformal`, `DriftBudget`, `DriftStatement`, `selection_weight_box`, `check_budget`, `BudgetCheck`, `BudgetMonitor`, `SubgroupBudget`, `worst_subgroup_budget`, `labels_needed`, `EnvironmentThreshold`, `environment_threshold`, `ratios_from_class_probs` | `torchregress.experimental.drift` |
  | `test_time.JointDistributionalTTA`, `JointTTAResult` | `torchregress.experimental.joint_tta` |
  | `test_time.ShiftFactoredPredictiveTransport`, `ShiftFactoredTransportConfig`, `ShiftFactoredTransportState` | `torchregress.experimental.transport` |
  | `inference.ppi_selection` (new in this release) | `torchregress.experimental.ppi_selection` |

### Removed

- `torchregress.utils.openml_relaxed`: dataset downloaders live outside the library.
  The same functions are `trdata.openml.fetch_openml_regression` and
  `fetch_openml_regression_frame_skip_checksum` in torchregress-harness.
- `torchregress.method_catalog` is no longer public (now the private
  `torchregress._method_catalog`, read by `tools/render_method_catalog.py`). Use the
  Method Catalog report or
  `reports/method_catalog_latest.json` instead of `tr.method_catalog.list_methods`.
- `.github/workflows/trigger-harness.yml`: it dispatched to `astroai/torchregress-harness`
  and, without that token secret on the fork, only printed a warning; harness runs are
  local or on CANFAR.
- `losses.NonExchangeableConformalRegressor` (deprecated in 0.4). For weighted split
  conformal use `conformal.SplitConformal(alpha).calibrate(pred, y, weights=w)` and
  `predict_interval(test_pred, test_weights=w_test)`; `experimental.drift.DriftRobustConformal(alpha)`
  at zero budget gives the same thresholds plus `weight_diagnostics()`.
- `losses.LogTransformLoss`, `BoxCoxTransformLoss`, `SqrtTransformLoss` and
  `YeoJohnsonTransformLoss` (and their registry names `log_transform`, ...): thin
  subclasses of `TransformedTargetLoss`. Use `TransformedTargetLoss("log", eps=...)`,
  `("boxcox", lam=..., eps=...)`, `("sqrt", eps=...)` or `("yeojohnson", lam=...)`.
- `test_time.RepresentationShiftInflator`, a second export of
  `calibration.RepresentationShiftInflator`.
- From the `torchregress.utils` namespace: `masked_mean`, `masked_sum`, `masked_reduction`,
  `split_mean_log_variance`, `variance_from_logvar` and `validate_positive` are internal
  (still importable from `utils.tensor_ops`, `utils.gaussian_output`, `utils.validation`).
- From the `torchregress.viz` namespace: `create_grid_figure`, `create_color_palette`,
  `add_identity_line`, `add_annotations`, `enable_latex_rendering` and
  `format_metric_label` are internal (`viz.utils`); `set_style`, `save_figure` and every
  `plot_*` function stay public.

### Fixed

- `metrics.__all__` listed `frozen_readout_metrics` twice.
- API docs: `tr.latent` and `tr.semi_supervised` (now under `tr.experimental`) and `losses.conformal`
  (now `conformal`) were still named in places; `FTTransformer`, `FeatureTokenizer`, `TransformerFlow`,
  `TransformerAutoregressiveTransform` and `BudgetFamily` had no API entry (API page coverage is now 100%).
- Docs snippets that no longer ran: `docs/metrics/calibration.md` imported the calibration metrics from
  `torchregress.metrics` (they live in `torchregress.calibration`), and `docs/examples/ensemble_methods.md`
  called a nonexistent `prediction_interval_coverage` (now `prediction_interval_coverage_probability`).
  `examples/README.md` lists `drift_robust_conformal.py` and the two latent-label examples.
- The `MixtureDensityLoss.predict_interval` docstring example passed a wrongly sized output; the
  low-rank Gaussian example passed raw (possibly negative) variances to `LowRankGaussianLoss`,
  which clamps them without a gradient (it now applies a softplus, as the guide recommends).

## [0.4.0] - 2026-12-05

Import paths below are those of 0.4.0. The research-track names (drift, environment
threshold, latent labels, semi-supervised) moved to `torchregress.experimental` in 0.5.0;
see the 0.5.0 import-path table.

### Added

- `torchregress.calibration.BinnedPITCalibrator`: one `PITCalibrator` per cell of a grid
  of covariate quantile bins (group-conditional, Mondrian-style PIT calibration), for
  predictors that are too wide in one region and too narrow in another; `levels(probs)`
  gives the per-cell model CDF levels of a recalibrated interval. Fails closed on cells
  with fewer than `min_count` rows. `PITCalibrator.inverse(probs)` inverts a fitted map.
- `torchregress.calibration.environment_threshold`, `EnvironmentThreshold` and
  `ratios_from_class_probs` (research-track): a conformal threshold for a new target
  environment from labelled source environments. With probability at least `1 - delta`
  over environments the target's coverage is at least `1 - alpha`. Unweighted, the
  environments are exchangeable (Duchi et al. 2024); with `ratios` and `target_ratios`
  only `p_e(y | x)` is exchangeable, by rejection to a common reference law. The
  environments kept and the cap are chosen from the target's unlabelled rows and the
  sample sizes only (expected, not realised, accepted counts), as the proof needs.
- `TeacherStudentTrainer.fit(steps_per_epoch=...)`: `"labeled"` (default, as before),
  `"unlabeled"`, `"max"` or an integer, so the unlabelled exposure of an epoch is a
  choice instead of a side effect of the labelled loader's length; `history["unlabeled_rows"]`
  records the unlabelled rows seen per epoch for budget-matched comparisons.
- `JointDistributionalTTA(augment_fn=...)` and `adapt_and_calibrate(...,
  X_align_src=None, y_align_src=None)`: the student's view of the target rows for
  pseudo-label rounds, and a labelled source split, disjoint from calibration, for the
  feature aligner.
- `torchregress.latent` (research track): latent-label regression. `LatentLabelNLL` is the
  marginal likelihood of a latent true label seen through several label sources, each
  with a measurement head (`GaussianMeasurement`, `StudentTMeasurement`,
  `OutlierMixtureMeasurement`, `ForwardModelMeasurement`: bias, slope, extra scatter,
  catastrophic failures) and an optional selection head (`ConstantSelection`,
  `LogisticSelection`, `KnownSelection`; MAR or y-dependent), with unlabelled parent-sample
  rows entering through `∫ p(y|x)(1 − π) dy`. It refuses configurations with no anchored
  source. `posterior` gives denoised labels, EM weights and outlier probabilities.
  Predictives enter as `LatentNodes` (Gauss–Hermite, mixture, grid or sample nodes);
  `adaptive_nodes` / `focused_nodes` keep the quadrature exact for labels far more precise
  than the predictive. `OrthogonalResidualForward` wraps any differentiable cheap model with
  a learned residual projected orthogonal to its Jacobian in the noise metric;
  `parallel_fraction` reports the part of a discrepancy that is degenerate with the
  parameters. `leave_one_source_out` and `source_holdout_scores` evaluate on held-out
  sources. Sources may report distributions instead of values (`ReportedMeasurement`,
  `ReportedDistribution`, from grid PDFs, samples, quantiles or mixtures), with a Gaussian
  interim prior divided out exactly and the report's bias and missing width learned.
  Distribution measurements: `label_scores` (log score, PIT, CRPS, z of a source's
  labels), `distribution_distances` (Wasserstein-1/2, Hellinger, KL, energy, moment
  differences), `mixture_moments`, `node_moments`, `stacked_moments`,
  `gaussian_mixture_crps`. `adaptive_nodes` splits the integral by failure pattern of
  outlier-prone sources and adds a focus per mode of a reported distribution, which keeps
  two disagreeing precise labels and multimodal reports exact. Docs:
  `docs/methods/latent_label.md`; examples: `examples/latent_label_selection.py`,
  `examples/latent_label_distributional.py`.
- `metrics.block_bootstrap_indices` and `metrics.block_bootstrap_ci`: block (cluster)
  bootstrap for rows that share a sky patch, field or subject. Whole blocks are drawn
  with replacement; `block_bootstrap_ci` takes any scalar or vector statistic of the row
  indices, so paired model comparisons use the same draws.
- `torchregress.calibration.DriftRobustConformal` and `DriftBudget` (research-track):
  split or weighted conformal thresholds that keep `1 - alpha` under a declared drift of
  `p(y | x)`, which no weights of `x` can see. Budgets: averaged KL, Pearson chi-square and
  TV balls (Cauchois et al. 2024; Ai & Ren 2024), an odds tilt at every `x`, and a
  Lévy–Prokhorov ball on the score (Aolaritei et al. 2025). Weight boxes take the worst
  case over per-point weight bounds in one sort (`selection_weight_box` for labelling that
  depends on `y`, Jin, Ren & Candès 2023; confidence boxes on estimated weights, Jonkers &
  Ziegel 2026) and compose with any budget. Outputs: per-point thresholds and intervals,
  CDF bands, breakdown budgets (the largest certifiable drift, and the drift that would
  overturn a decision), budget curves, an optional calibration-conditional guarantee, and
  `statement()` listing the assumptions. A zero budget reproduces `finite_sample_quantile`
  and the weighted helper bit for bit. `DriftBudget.effective_alpha` gives the level for
  any other conformal predictor. In `examples/drift_robust_conformal.py`, a 0.6 sd residual
  shift takes split CP to 0.837 coverage; a KL budget at the true drift gives 0.984 and a
  Lévy–Prokhorov radius of 0.6 gives 0.947.
- Choosing and checking drift budgets: `worst_subgroup_budget` (backtested on labelled
  source groups), `check_budget` (exact binomial test on a few target labels; a rejection
  falsifies the budget), `labels_needed` (exact label count for a target power) and
  `BudgetMonitor` (anytime-valid betting test as labels arrive).
- `torchregress.inference.DistributionPPI`: prediction-powered population
  distributions `E_T[h(Y)]` (histogram masses, CDF values, spline coefficients, means,
  kernel integrals) on `EstimatingEquationPPI`, with design weights `a/pi` (GREG) or
  density-ratio weights (doubly robust AIPW), block resampling and score-test regions;
  `grid_expectation`, `cross_fit_density_ratio` (out-of-fold logistic ratio, fails on
  separable samples). Generic for any scalar label; replaces a domain-specific copy
  that lived downstream in torchz. Simulated
  informative sampling (20 replicates): max bin bias below 0.01 against a naive gold
  histogram's larger bias.
- `EstimatingEquationPPI(lam="auto_diag")` and vector `lam`: one PPI++ weight per score
  component, solved exactly over `[0, 1]^Q`.
- `torchregress.utils.HistogramBasis`, `CDFBasis`, `LinearSplineBasis`.
- `torchregress.constraints.project_simplex`, `project_monotone_cdf`,
  `project_simplex_euclidean`, `active_set_qp`: exact projections in any quadratic
  metric (replacing a downstream SciPy SLSQP version).
- `torchregress.inference.EstimatingEquationPPI`: prediction-powered inference for any
  estimating equation `E[psi(theta; Z)] = 0` (`Q >= P` components), with Hájek gold and
  unlabeled weights, PPI++ power tuning from block influence functions, iterated-GMM
  Gauss-Newton (`fit`, or `method="one_step"` to correct a first guess), nuisance
  profiling, and joint confidence regions by inverting a score statistic against
  `chi2` or a studentized block bootstrap computed exactly from block totals. Gold and
  unlabeled rows sharing a block label resample together. `block_folds` and
  `cross_fit_predict` build block-respecting out-of-fold predictions. Simulated 2-D
  means with a shared block effect, 300 replicates, nominal 90%: 15 blocks, coverage
  0.17 treating rows as independent, 0.84 with block covariance and `chi2`, 0.92 with
  the block bootstrap; 40 blocks, 0.11, 0.89 and 0.90.
- `JointRegressor` and the joint predictives take pandas and polars frames (and series, and
  any object NumPy can read) wherever they took arrays: `fit`, `predict`, `region`,
  `calibrate`, `log_prob`, `contains`, masks. Torch alone rejects a frame ("could not
  determine the shape of object type 'DataFrame'") and reads a series element by element. A
  read-only array is copied instead of raising torch's "not writable" warning. A
  one-dimensional `Y` is a single target (`fit`, `calibrate`). `repr(JointRegressor(...))`
  lists the arguments that differ from their defaults.
- `JointRegressor(location="mse")` (off by default): a point model first. Five networks are
  trained by squared error on the training rows, each without one fifth of them; the heads
  (whatever `method` says) then model the residuals in units of their out-of-fold spread, and
  `predict` adds the average of the five back. Training rows use the network that did not see
  them; validation, recalibration and conformal rows use the average, so stacking,
  recalibration and the coverage of `region` hold as before. It exists because the heads'
  centres can be less accurate than a squared-error network's (on the 16-target harness set
  `mt_scm20d` the Gaussian head's mean had a root mean square error of 0.63 standard
  deviations against 0.37), which is what the default's poor energy score there came from.
  Harness suite `joint_regression` on CANFAR, ten sets, three seeds (harness report, section
  4.7): on that set the energy score goes from 425 to 242 (Gaussian head), 300 to 243 (flow),
  279 to 238 (the default) and the log score from 92.4 to 89.7, 88.3 to 88.8 and 86.8 to 87.8.
  A single Gaussian head gets a better log score in every seed on nine of the ten sets, a
  single Sklar head on seven. Off by default: the stacked default without it has the better
  mean log score on all ten sets (by 0.01 to 1.5 nats), and better than every head with a
  point model, so neither turning it on nor adding point-model heads to the stack is
  supported by these runs.
- `MixtureDensityLoss(max_std=...)`: an upper bound on the spread of every component
  (`None`, the default, leaves it unbounded). Diagonal components have every standard
  deviation clamped (a tensor gives one bound per feature); a full-covariance component whose
  average variance `trace(Sigma_k) / n_features` exceeds `max_std**2` is shrunk as a whole to
  that total, in either parametrisation, without a decomposition and with gradients.
  Components within the bound are returned exactly as before.
- Cross-fitting for small data: `JointRegressor(cv=K)`. `K` fold models are fitted, each on
  the other `K - 1` folds (inner validation split for early stopping only, one copy per head
  unless `n_members` is given); the stacking weights and the scale recalibration are fitted on
  the out-of-fold predictive of every row; `predict` is the equal-weight average of the fold
  models; `region` returns a `torchregress.joint.CrossConformalRegion` (cross-conformal
  prediction, Vovk 2015) built from the out-of-fold scores of every training row, with coverage
  at least `1 - 2 alpha - min{2(1 - 1/K)/(N/K + 1), (1 - K/N)/(K + 1)}` for exchangeable data
  (Barber, Candès, Ramdas, Tibshirani 2021, Theorem 4 and Remark 1), not `1 - alpha`.
  `calibrate` keeps working (split conformal on the external rows). New attributes `folds_` and
  `fold_choices_`. On 200 synthetic data sets of 120 rows (`d = 2`, `K = 5`, `alpha = 0.2`,
  Gaussian head) the cross-conformal region covered 0.807 on average with a standard deviation
  of 0.046 across data sets, against 0.846 and 0.107 for the default single split (12 conformal
  rows); the proven bound is 0.536. On two small real data sets (193 and 410 training rows,
  four seeds, `JointRegressor()` against `JointRegressor(cv=5)`) the range of realised 90%
  coverage went from 0.75-0.97 to 0.92-0.96 and from 0.87-0.96 to 0.97-0.99 (conservative),
  and the log score did not change beyond the spread across seeds. `cv=None` (the default)
  leaves every fitted number unchanged.
- `JointRegressor.n_parameters_`: number of network parameters of the fitted model (every
  ensemble copy, and the Sklar route's engine and dependence networks).
- Dependence ladder rung 4, `torchregress.joint.MixtureDependence(n_components=3, ...)`: a
  Gaussian mixture on the normal scores whose weights, means and covariances depend on `x`
  (a mixture density network; constant without `x`), for dependence with a few regimes such
  as targets that move together between modes. Its predictive keeps exact marginals and exact
  densities under missing targets, which the flow rung does not. On the ladder test with a
  hidden-sign mixture (4,000 training, 2,000 held-out rows, 3 targets) it reaches 3.434 nats
  against 3.420 for the truth and 3.479 for the flow rung, and fits four times faster;
  on Gaussian dependence it is within 0.01 nats of the well-specified rung.
  `JointRegressor(method="sklar")` fits it between the conditional Gaussian copula and the
  flow (name `conditional_mixture`); on `examples/joint_regression_comparison.py` the Sklar
  route's gap to the oracle went from 0.56 to 0.42 nats.
- Mixture marginals for the Sklar route of `torchregress.joint`: `MixtureMarginals(weights,
  means, stds)` holds a univariate Gaussian mixture per row and target (`[n, d, K]`), with a
  closed-form CDF (float64, from the log CDF below the median and the log survival above it)
  and density, quantiles by the safeguarded Newton-bisection solver of
  `StudentTMixture.marginal_quantile` (now shared), and normal scores taken on the side of the
  median where the tail probability is small (in float32 the default path moved upper-tail
  scores by up to 3e-3). `MixtureNetworkEngine(n_components=5, ...)` is a marginal engine that
  predicts one mixture per target in the parametrisation of a one-feature `MixtureDensityLoss`
  and trains it by the sum of marginal negative log densities (missing targets left out), with
  the training scaffolding of `QuantileNetworkEngine`. `as_joint` of a one-feature
  `MixtureDensityLoss` applied per target (output `[n, d, 3K]`) gives the `SklarJoint` of its
  `MixtureMarginals` (`dependence=`, `x=`). On the problem of the joint comparison example
  (2,400 training rows) the gap to the true marginal log density is +0.09 nats against +0.32
  for the quantile engine.
- `examples/joint_regression_comparison.py` (docs page "Joint Regression Comparison"): every
  `JointRegressor` head and the stacked default against the true conditional density of a
  three-target problem, next to the oracle and to independent targets: NLL gap, energy and
  variogram scores, coverage and volume of the joint 90% region, runtime, and a summary JSON.
- Energy-score (engression) head for `torchregress.joint.JointRegressor`: `method="energy"`
  fits a generator `g(x, eps)` (Gaussian noise of dimension `noise_dim`, default `d`,
  concatenated to the features; Shen and Meinshausen 2024) by the energy score of
  `energy_draws=2` draws per row with the unbiased cross term (Gneiting and Raftery 2007),
  early-stopped on the validation energy score with the same noise every epoch. Its
  predictive is draws only (no log score, no HPD region, not in `"auto"`): regions use the
  sample-ball score, recalibration the variance objective (kept only if it lowers the
  validation energy score), and `validation_energy_score_` reports the validation score
  (`validation_log_score_` has no entry for it). Missing targets enter through the energy
  score of the observed sub-vector. One forward pass per draw block: 1,000 rows x 200 draws
  take 0.09 s at `d = 16` against 15 s for the flow head (4-core laptop CPU), 0.2 s at
  `d = 64`. `ConditionalModelJoint` now also wraps a model with `sample(context, n)` and no
  `log_prob` (a draws-only predictive, `has_density` per instance), and `as_joint` accepts
  such a generator.

- Marginal neural ratio estimation: `torchregress.inference.MarginalRatioEstimator(n_params,
  marginals, observation_dim=None, *, embedding=None, ...)` learns the posterior of chosen
  subsets of the parameters directly (the marginal estimation of TMNRE, Miller et al. 2021; no
  truncation, no rounds), one `build_ratio_classifier` head per marginal on one shared embedding
  of `x`, each trained by its own `NeuralRatioLoss` (CNRE, `gamma=1` by default) with negatives
  drawn inside the batch (`K` = half the batch). Nuisance parameters are integrated out by the
  simulator, so a head's size and step time do not depend on their number (tested for 2, 14 and
  62 nuisances). `fit` uses the early-stopping trainer of `torchregress.joint`; `univariate`,
  `pairs` and `jointly` build marginal lists. `torchregress.inference.RatioPosterior(log_ratio,
  x, prior_samples, *, prior_log_prob=None, ...)` is the `JointPredictive` of
  `p(theta) r(theta, x)` for any learned log ratio: importance resampling of prior draws with
  its effective sample size and a low-ESS warning, a Monte-Carlo-normalised `log_prob`, and
  `normalisation()` (the CNRE check `E_p[r] = 1`). `MarginalRatioEstimator.posterior(...)` and
  `torchregress.joint.as_joint(estimator, x, prior_samples=..., marginal=...)` return it, so
  joint regions, diagnostics and corner plots apply. On a linear-Gaussian simulator with exact
  answers the learned marginal posteriors match the exact means to 0.1 posterior sd and pass
  SBC and HPD expected-coverage tests. New helper `torchregress.losses.in_batch_negative_index`.
- Every multi-target tool of the library reaches `torchregress.joint` in one call:
  `torchregress.joint.as_joint(obj, inputs, **kwargs)` dispatches on the head, loss (with the
  network output it was trained on), ensemble or distribution and returns its
  `JointPredictive` (Gaussian, low-rank and known-covariance Gaussian losses, MDN and
  Student-t mixtures, input-noise MDN, evidential, every `create_flow_model` flow type,
  contrastive flows, noise-aware and joint-binned densities, multi-quantile heads and
  `Marginals` with a dependence rung, the copula spline head, MCD, flow maps, flow matching,
  density / heteroscedastic / MDN ensembles, `HeteroscedasticBNN`), or the `JointRegion` of a
  calibrated `SLSConformal`; it raises a `TypeError` naming the supported types otherwise.
  New adapters: `CopulaSplineJoint` (density and exact masked densities of
  `GaussianCopulaSplineHead`, batch-first draws, latent map) and `SLSRegion` (super-level-set
  regions as a `JointRegion`: the membership of `SLSConformal`, exact volume of a
  volume-preserving frontier and Monte Carlo volume of a union frontier, uniform draws,
  bounding box, corner plots and diagnostics). `GaussianJoint.from_known_covariance` is the
  predictive of `KnownCovarianceGaussianNLL` (total covariance, learned terms included).
  `SLSConformal.contains(x, y, *, groups=None, test_weights=None)` gives the membership of the
  set `predict_interval_from_grid` bounds. The joint guide has a table of every multi-target
  tool and its one-line call; `tests/joint/test_all_heads.py` checks each row (densities equal
  the head's own, masked densities where it has them, conformal coverage on a well-specified
  case, corner plots).
- `torchregress.viz.plot_joint_diagnostics(predictive, y, *, x=None, region=None, ...)`: a
  one-call figure of joint HPD calibration, pre-rank histograms, per-target PITs with
  simultaneous bands, correlation error, and region coverage, size and conditional coverage,
  all computed by `torchregress.joint.diagnostics`, with a plain-language reading aid on every
  panel. `plot_corner_plot` now accepts a `JointPredictive` (`row=`, `n_samples=`) and draws
  2-D highest-density contours that enclose the stated fraction of the draws (fast FFT KDE,
  10^6 draws), with the convention always stated in the legend: `levels=`,
  `level_convention="mass"` (68% / 95%) or `"sigma"` (39.3% / 86.5%). New options: smoothed or
  histogram 1-D marginals with central or HPD intervals and `median^{+}_{-}` titles;
  conformal-region overlays (`region=`); colour-blind-safe comparisons (`others=`); `dims=`
  and automatic selection of the most dependent targets above `max_dims`; quantile-based
  limits for heavy tails; `return_axes=`. `tools/render_joint_figures.py` regenerates the
  documentation images.
- `torchregress.joint` (lazy submodule, 56 exports): joint predictive distributions over
  `d` targets. `JointPredictive` gives every head one interface (`sample` -> `[n, S, d]`,
  `log_prob` on `[n, d]` or `[n, S, d]`, `marginal(dims)`, latent maps, masks) with declared
  capabilities (`has_density`, `has_latent`, `exact_marginals`); adapters `GaussianJoint`,
  `DistributionJoint`, `FlowJoint`, `SampleJoint`, `ProjectedJoint`, `AffineJoint`,
  `MixtureJoint`, and `ConditionalModelJoint` for any density head with `log_prob(context, y)`
  and `sample(context, n)` (`NormalizingFlowLoss`, `DensityEnsemble`,
  `MarginalContrastiveDensity`, `NormalizingFlowMap`). `SklarJoint` joins any `Marginals` (`GaussianMarginals`,
  `QuantileMarginals`, `BinnedMarginals`, `SampleMarginals`) with a density on normal scores,
  a valid joint density for any score model; the dependence ladder `IndependenceDependence`,
  `SchaakeShuffle`, `GaussianCopula` (Ledoit-Wolf shrinkage, optional low rank),
  `ConditionalGaussianCopula` (modified Cholesky in `x`), `FlowDependence`
  (identity-initialised spline flow) is gated by `select_dependence` (lowest rung within 2
  paired standard errors of the best, never below independence). `JointConformal` /
  `JointRegion`: split conformal regions with `P(Y in R(X)) >= 1 - alpha` under
  exchangeability (marginal over `x`, not per `x`), for density, HPD, latent-ball,
  Mahalanobis (with missing targets via the chi-square CDF), max-residual (box with a joint
  guarantee) and sample-ball scores, weighted and Mondrian variants, nested levels,
  closed-form or importance-sampled log-volumes, rejection sampling and bounding boxes.
  Recalibration: `ScaleRecalibrator`, `LatentRecalibrator` (Dheur and Ben Taieb 2025),
  `MarginalRecalibrator` (per-target conformal calibrators, finite-sample per-target
  calibration). Diagnostics: `prerank_histograms` (six pre-ranks, Holm-adjusted),
  `nees_consistency`, `hpd_calibration`, `coverage_by_mask`, `worst_slab_coverage`,
  `conditional_coverage_gap` (ERT), `dependence_error`, `latent_calibration_error`, with
  their result dataclasses (`PreRankHistograms`, `NEESConsistency`, `HPDCalibration`,
  `CoverageByMask`, `WorstSlabCoverage`, `CoverageGap`, `DependenceError`) exported.
  The package reuses the library's primitives: conformal thresholds from
  `losses.conformal.finite_sample_quantile` and its weighted helper (the same thresholds as
  `MultivariateScoreConformal` for the same scores), HPD levels from
  `metrics.sample_hpd_level`, masked Gaussian densities from
  `known_covariance_gaussian_nll`, `utils.distributions.normal_cdf`,
  `utils.quantile.pinball_residual`, and one mixture-weight EM shared with
  `DensityEnsemble.fit_weights`; `inverse_softplus` moved to `utils.distributions`.
  `JointRegressor().fit(X, Y)` (`NaN` = missing target) fits Gaussian, mixture, flow and Sklar
  heads on standardised targets, stacks them by held-out log score, recalibrates per-target
  scales and conformalises on a separate split; `region(X, alpha, interest=...)` calibrates a
  region for targets of interest; with missing targets in the conformal rows,
  `region(X).contains(y)` is calibrated on the complete conformal rows (guarantee for complete
  test rows) and `contains(y, mask=m)` on the masked score (same missingness mechanism).
  `fit` leaves the caller's torch RNG state untouched. Inputs to `log_prob`, `to_latent`,
  `from_latent`, `hpd_level` (which also takes `[n, S, d]` candidates), `JointConformal.calibrate`
  and `JointRegion.contains` may be NumPy arrays or tensors of any floating dtype and device; every
  predictive declares `dtype` and `device`. `score="auto"` uses `LatentScore` only for Gaussian
  predictives and `HPDScore` for other densities. `JointRegressor.calibrate(X, Y)` replaces the
  conformal rows; `n_train_`, `n_val_`, `n_recal_`, `n_conformal_` report the split and
  `validation_log_score_` is in data units. `viz.plot_joint_diagnostics(seed=...)` is reproducible
  without touching the global RNG, and corner plots of one or two targets keep the legend outside
  the grid. Tests (289 in `tests/joint/`) check: coverage of every score
  within 4 standard errors of 0.9 (4,000 calibration and 8,000 test rows, well-specified and
  misspecified predictives) and of `JointRegressor` regions at two levels, with missing targets
  and for targets of interest; the ladder choosing the simulated rung, with held-out NLL within
  0.01 (constant copula) and 0.03 nats (x-dependent copula) of the truth and the flow rung
  0.22 nats better than the Gaussian copula on non-Gaussian dependence (`d = 3`, 4,000
  training rows); latent recalibration taking L-ECE from above 0.15 to below 0.03 on
  mis-scaled Gaussians. New guide page "Joint Multi-Target Regression" and API page "Joint";
  the multi-target guide no longer claims a joint guarantee for `MultiTargetConformal`, and its
  worked example now runs.
- `torchregress.losses.KnownCovarianceGaussianNLL` and `known_covariance_gaussian_nll`:
  Gaussian NLL of `[B, D]` residuals under a per-row **known** covariance (dense
  `[B, D, D]` / shared `[D, D]`, or diagonal `known_variance`) plus a **model**
  covariance `diag(s^2) + U U^T`, learned by the loss (`scatter="fractional"`:
  `(a * y_pred)^2 + b^2`; `scatter="constant"`: `b^2`; `rank=k` with a fractional
  `U = y_pred * V` or constant `U = V` factor; `a`, `b` on the log scale) and/or passed
  per row (`model_scale`, `model_factor`; they add). Exact batched Cholesky of the
  Jacobi-equilibrated total covariance, masked dimensions marginalised exactly
  (principal submatrix, `NaN` at masked entries ignored), fail-closed validation in
  one host sync, opt-in relative jitter for failing rows only (reported per row).
  The functional returns `KnownCovarianceGaussianResult(nll, chi2, log_det, dof,
  whitened, jitter)` for chi2 / whitened-residual calibration diagnostics;
  `KnownCovarianceGaussianNLL.evaluate` gives the same with the learned terms. New
  guide page "Known + Model Covariance" and `tools/benchmark_known_covariance.py`.
- `torchregress.inference.likelihood`: estimator-agnostic maximum-likelihood estimates and
  profile-likelihood intervals for continuous multivariate parameters in a box, from any score
  `score(theta [M, P], x [M, ...]) -> [M]` equal to `log p(x | theta)` up to a function of `x`.
  `maximize_score` (batched over rows: scrambled Sobol candidates, topographical start selection
  over the `2P` nearest candidates, projected saddle-free Newton ascent with exact autograd
  Hessians and Armijo backtracking, optional `init` start, `at_bound` flags, deterministic given a
  generator); `profile_interval` (continuation scan of the profile to each bound with warm-started
  inner Newton maximization, outermost crossing refined by Illinois regula falsi on the signed root
  `sqrt(2 (s_max - p))`, scalar or per-row thresholds, bound flags);
  `likelihood_ratio_statistic` (per-row hypotheses or banks, clamped at 0); `wilks_threshold`
  (`chi2` quantile / 2); adapters `ratio_classifier_score` (`NeuralRatioLoss` classifiers) and
  `flow_score` (`ContrastiveFlowLoss` / conditional flows). New guide page
  "Likelihood-Ratio Inference" and `tools/benchmark_likelihood_inference.py`.
- `torchregress.inference` Neyman confidence sets with parameter-dependent critical values
  (LF2I; Dalmasso et al., arXiv:2107.03920): `{theta : lambda(theta; x) <= C_alpha(theta)}`
  for any statistic oriented so that large values reject (likelihood ratio, WALDO, ...), with
  coverage targeting every `theta` independently of the calibration population.
  `CriticalValueRegressor(alpha, method="mlp" | "knn")` learns `C_alpha(theta)` from labelled
  calibration pairs `theta [N, P]`, `statistic [N]` for one or several levels: a
  quantile-regression MLP (pinball loss from `utils.quantile`, standardised inputs, head =
  lowest quantile + softplus increments so levels never cross, initialised at the marginal
  quantiles, held-out early stopping with reduce-on-plateau, seeded and deterministic; a
  non-negative statistic is fitted on the log scale, exact by quantile equivariance) or a
  chunked k-nearest-neighbour finite-sample quantile. The k-NN estimator takes
  `statistic_fn` (with `fit(..., x=...)`): the neighbours' observations are re-scored at the
  query parameter, which keeps coverage for count data, where the exact critical value is a
  saw-tooth that a smooth or pooled estimate cannot follow (Poisson with background, 20 000
  pairs: minimum coverage 0.67 / 0.89 at 68.27% / 90% against 0.55 / 0.81 for the MLP); and
  `confidence`, the binomial upper confidence bound for the quantile in place of the
  finite-sample order statistic. `NeymanConfidenceSet` gives
  `contains(statistic, theta)` and candidate-bank masks `region(statistic_fn, theta_bank, x)`;
  `binned_conditional_coverage` (Wilson intervals, Bonferroni over bins) and
  `smooth_conditional_coverage` (ridge-penalised logistic regression with a Scheffé
  simultaneous band) estimate `P(covered | theta)` on held-out data and flag the regions
  significantly below nominal. A single-level `CriticalValueRegressor` is accepted as
  `critical_value_regressor` by `WaldoConformal`, `WaldoPosteriorCalibrator` and
  `WaldoDensityConformal` (their behaviour is otherwise unchanged).
- `torchregress.losses.StudentTMixture`: batched mixture of multivariate Student-t
  distributions (a `torch.distributions.Distribution`; `df = math.inf` components are
  Gaussian), with covariance-Cholesky (`scale_tril`), precision-Cholesky (`precision_tril`)
  or diagonal (`scale_diag`) scale matrices and `df` per row and/or component (fixed or a
  tensor with gradients). The components are folded into the batch of every linear-algebra
  call (no Python loop over components or rows): `log_prob` / `component_log_prob` of full
  or partially observed targets (exact marginals, rows with nothing observed give 0);
  `component_observation_log_prob` for noisy linear observations `z = A_k x + b_k + e` with
  per-component designs and validity masks (closed form `t(A mu, A Sigma A^T + diag(n))`,
  noise treated inside the t, exact for Gaussians; `D x D` Cholesky for `D <= P`, otherwise
  an information form whose quadratic is a sum of squares); `component_censored_log_prob`
  for upper/lower limits with the exact Student-t log-CDF; `mixture_log_prob` to mix summed
  per-component terms; `condition` on a noisy coordinate (`df + 1`, `(df + q)/(df + 1)`
  scale, reweighted components; the conditional Cholesky factor is a closed-form rank-one
  downdate built from tail sums, so a nearly exact measurement keeps full relative
  accuracy, applied in O(P²) per component without forming the P x P downdate factor);
  `marginal_cdf` and `marginal_quantile` (safeguarded Newton with a guaranteed
  Student-t tail-bound bracket and an active set, float64, chunked; no probability
  clipping; levels above 1/2 are solved on the survival function, so upper-tail quantiles
  are as accurate relative to `1 - q` as lower ones are to `q`); `sample`, `mean`, `variance`, `covariance_matrix`. The `df`-dependent
  normaliser uses a Stirling-difference series above `df = 100`, so the Gaussian limit is
  approached as `O(1/df)` with no numerical floor. `tools/benchmark_student_t_mixture.py`
  times it against a per-component loop.
- `MixtureDensityLoss(df=..., learn_df=...)`: Student-t components (fixed `df`, or one
  shared `df = df_init * exp(raw_df)` learned on the log scale: `raw_df` starts at 0, so the
  initial `df` is exact in any dtype, and an optimiser step moves `df` by a fixed fraction,
  reaching the Gaussian regime geometrically instead of stalling near `df ~ 10`), and `MixtureDensityLoss.distribution(y_pred)`
  returning the head's `StudentTMixture`. The Gaussian MDN is the `df = math.inf` case of
  the same code path.
- `torchregress.losses.structural_similarity_1d` and `StructuralSimilarity1dLoss` (`1 - SSIM`):
  structural similarity along the last dimension of `[..., N]` sequences (spectra, light
  curves, profiles), batched over leading dimensions. Masks and per-sample weights (e.g.
  inverse variances) enter every local mean, variance and covariance by normalised
  convolution; a zero weight is a masked sample; windows with less than `min_coverage`
  of their kernel mass valid are excluded; masked samples may hold `NaN`. Gaussian or uniform window, `padding="valid"`
  (default), `"same"` (sequence masked beyond its ends) or `"reflect"` (reproduces
  `torchmetrics` 2-D SSIM on `[B, 1, N, 1]` with a `(k, 1)` kernel to round-off); per-row
  `data_range` (default: the target row's valid range, independent of the batch);
  `return_map`. Documented as a similarity index without a noise model, dependent on
  `data_range`, and insensitive to local gain/offset.
- `torchregress.losses.marginalize_linear_nuisance` and `MarginalizedNuisanceGaussianNLLLoss`:
  exact Gaussian NLL of `[..., N]` rows with known per-sample precision and a linear
  nuisance `U a` (continuum, baseline, calibration polynomial) integrated out (Rybicki &
  Press 1992), via Woodbury and the matrix determinant lemma: one Jacobi-scaled `m x m`
  Cholesky per row, never an `N x N` matrix. Shared `[N, m]` or per-row bases, full prior
  covariance or diagonal prior precision with flat (improper) directions giving the
  restricted likelihood, exact masking, and the posterior nuisance coefficients, their
  covariance, the fitted nuisance and the conditional residual (`LinearNuisanceMarginal`).
  Rows whose flat directions are not constrained by the unmasked data raise instead of
  being regularised. Runs in at least float32 with autocast disabled, so AMP does not
  demote the Gram products and solves. Forward + backward at N=10,000, m=50, float64, 2 threads on a shared
  host: about 1,000 rows/s with a shared basis (`tools/benchmark_linear_nuisance.py`).
- Student-t family with known per-observation precision:
  `torchregress.losses.student_t_nll(residual, precision, nu, *, mask=None, dim=-1)` is
  the exact `t_nu(0, 1/precision)` NLL with all constants, masked and summed per row
  (`nu=math.inf` is the Gaussian; masked entries may be non-finite);
  `effective_precision(precision, model, eta)` is the variance model
  `1/precision + eta^2 model^2` (a tensor `eta` is validated with one host sync per call); `student_t_efficiency(nu, noise="gaussian")` is
  `E[psi']^2/E[psi^2]` of the t location score under Gaussian noise (closed form for nu < 3,
  200-node Gauss-Hermite above; round-off accurate for every nu > 0) or t
  noise (the Fisher factor `(nu+1)/(nu+3)`). `robust_weights` and
  `iteratively_reweighted_fit` accept `weight="student_t"` (`(nu+1)/(nu+u^2)`, the IRLS/MM
  weight psi(u)/u of the exact t NLL; its weighted normal matrix estimates the Gaussian,
  not the t Fisher, information). `StudentTLoss` accepts `nu=math.inf`.
- `torchregress.algorithms.batched_iteratively_reweighted_fit(problem, initial_theta, target,
  precision, mask=None, config=None, *, initial_weights=None)`: IRLS for many independent
  rows (`[B, N]` observations with known precisions and masks; one spectrum or source per
  row) with no per-row Python loop and one host sync per controller iteration (with a damped
  solve, plus one for the decrease test and one per damping attempt; the caller's solve is
  extra). Student-t weights by default (any `robust_weights` family), variance
  `1/precision + eta^2 m^2`, exact per-row NLL plus an optional penalty, per-row
  `IRLSRowStatus` (converged / max_iterations / stalled / failed / empty, mapped onto
  `IRLSTermination` in its docstring) with early exit of finished rows. Convergence is
  certified on the full step in standard-error units (`BatchedIRLSFitConfig.step_tol`); an
  optional Levenberg-Marquardt `damped_solve` is accepted on objective decrease and never
  counts as converged. Failed and empty rows are `NaN`, not zeros. The caller owns the
  weighted solve (`BatchedIRLSProblem`, `BatchedIRLSStep`, `BatchedIRLSFitConfig`,
  `BatchedIRLSFitResult`); a solve may report `ridge_used`, accumulated per row into
  `BatchedIRLSFitResult.ridge_used`. At N=4096, n=8 (float64, CPU, 2 threads, on a shared
  4-CPU host) it fits 260-730 rows/s for B=100..10,000, 4-12x a per-row loop over
  `iteratively_reweighted_fit` in the same run (`tools/benchmark_batched_irls.py`;
  `--max-outlier-fraction` draws per-row outlier fractions so rows converge at different
  iterations and the compaction of finished rows shows in its row-solve count). The
  controller holds about three `[B, N]` working buffers of the running rows (plus two
  transients) on top of the caller's data.
- `torchregress.algorithms.solve_normal_equations(normal, rhs, *, nonnegative=None, start=None,
  ridge=1e-8, kkt_tol=1e-10, rank_tol=0.0)`: many small least-squares problems from their
  normal equations in one call. Jacobi-scaled batched Cholesky (no host sync on an
  accelerator) with a flagged ridge fallback (by default only where the factorisation fails, so identified rows are never
  biased; opt-in `rank_tol > 0` also takes it where the smallest-to-largest eigenvalue ratio
  of the scaled final system is at most `rank_tol`, testing only the final free set of the
  non-negative solve and re-solving flagged rows as the strictly convex ridged problem;
  solution and standard errors are then regularised) and standard
  errors; with a `nonnegative` mask, batched Lawson-Hanson NNLS on
  the scaled normal equations with a warm-startable free set (each active-set step works on
  the rows still pending, about one host sync per step; the standard errors reuse each
  row's last free-block factor). Empty columns are pinned at 0 with
  infinite standard error; singular or non-finite rows return `NaN` and are flagged.
- `torchregress.models.MarginalContrastiveDensity`: Marginal Contrastive Discrimination
  (Meziani, Ndiaye & Riu 2022), `p(y|x) = p(y) r(x, y)` from an unconditional flow and a
  CNRE ratio classifier. Monte-Carlo-normalized `log_prob`, importance-resampled `sample`
  and an `effective_sample_size` diagnostic; works with `model_hpd_level` and
  `DensityEnsemble`.
- `NeuralRatioLoss(criterion="cnre", gamma=...)`: bias-free contrastive neural ratio
  estimation (Miller, Weniger & Forré 2022). An extra "independent" class fixes the
  normalisation, so the logit estimates `log p(x|theta) - log p(x)` exactly at any number
  of negatives; `neural_ratio_loss` gains `gamma`.
- `torchregress.ensemble.DensityEnsemble`: equal-weight mixture of independently trained
  conditional flows (or any head with `log_prob`/`sample`), with
  `entropy_decomposition()` returning total / aleatoric / epistemic (member mutual
  information) entropies.
- `torchregress.inference.WifiRatioEnsemble` and `MixtureFractionEstimate`: wifi
  ensembles (Benevedes & Thaler, PRD 112, 056024, 2025). Frequentist standard errors on
  learned log density ratios (convex weight fit over frozen members plus sandwich
  covariance) and on mixture fractions, with the ratio uncertainty propagated by
  Gong–Samaniego.
- `DensityEnsemble.fit_weights` / `log_prob_std`: maximum-likelihood mixture weights on
  held-out data with a sandwich covariance, giving standard errors on `log p(y|x)`.
- `torchregress.metrics.sample_hpd_level`, `sample_hpd_coverage`, `model_hpd_level`:
  multivariate highest-density-region calibration from predictive draws, testing the
  joint multi-target shape that per-dimension PIT cannot.
- `create_flow_model(flow_type="tarflow")` (`torchregress.losses.tarflow.TransformerFlow`):
  conditional transformer autoregressive flow after TarFlow (Zhai et al., ICML 2025) with
  STARFlow-style deep-shallow blocks (`n_layers=(4, 1, 1)`). A causal Transformer over a
  context token and the preceding targets parameterizes rational-quadratic splines
  (default) or affine maps. On a synthetic skewed copula its KL gap is about half of NSF's
  at 8 targets and a quarter at 16; on multimodal targets and for 2-4 targets NSF/MAF
  remain better and sample much faster (see the flow docs).
- Affine rungs of the dependence ladder: `IndependenceDependence(affine=True)` and
  `GaussianCopula(affine=True)` fit a per-target location and scale of the normal scores,
  `q(z) = N(m, D R D)` (names `affine_independence`, `affine_gaussian_copula`). The
  conditional and flow rungs can move and rescale the score marginals, so with globally
  biased or mis-scaled marginals they gained log score without modelling any dependence; a
  cheap affine rung now absorbs that miscalibration and the richer rungs are kept by
  `select_dependence` only for what they add beyond it. `JointRegressor(method="sklar")` fits
  independence, affine independence, Gaussian copula, affine Gaussian copula, conditional
  Gaussian copula and flow, and passes its batch size to the conditional and flow rungs.
- `JointPredictive.center(n_samples=512)`: a location summary that avoids sampling (the image
  of the latent origin when the predictive has a latent map, otherwise the mean, closed form
  for mixtures; wrappers combine the centers of what they wrap).
  `ScaleRecalibrator(..., about="mean" | "center")` takes its per-target scaling about either.

### Changed

- `JointDistributionalTTA`: `pseudo_label_rounds` defaults to 0, and rounds above 0
  need `augment_fn`. The rounds fitted the head to its own unperturbed predictions, which
  has zero gradient, so they changed nothing; the student now sees `augment_fn(x)` and
  the frozen model on `x` is the teacher. The SSA feature aligner no longer fits on the
  calibration labels, which were then reused for the conformal scores: it uses the
  calibration features alone, or `X_align_src` / `y_align_src` when given.
- `TeacherStudentTrainer.fit`: a loader that runs out is re-iterated (a shuffling
  `DataLoader` reshuffles) instead of `itertools.cycle` replaying the cached first pass.
- `NonExchangeableConformalRegressor.two_sided_coverage_bounds()` is removed, with the
  `weight_tv_gap_` and `max_weight_ratio_` attributes behind it. Its bound,
  `1 - alpha ∓ 2Δ` with Δ the spread of the weights around uniform, depends on the weights
  only and was wrong in both directions: (0.900, 0.910) when target coverage was 0.000
  (unchanged inputs, shifted residuals), and a mean lower bound of 0.135 under covariate
  shift with the true weights, where Tibshirani et al. (2019) guarantee at least 0.90
  (observed 0.912). `weight_diagnostics()` reports the effective sample size, the largest
  weight share and the distance from uniform, as diagnostics with no coverage claim.
  `JointDistributionalTTA` no longer reports `diagnostics["coverage_bounds"]`, and its
  docstring no longer claims Barber et al. (2023, Theorems 2–3) after adaptation. The
  module header and the `MultivariateScoreConformal` docstring now state the weighted
  guarantee that applies (Tibshirani et al. 2019; Lei & Candès 2021 for estimated weights).

- `zuko>=1.6` is a core dependency and the `flows` extra is gone. `torchregress.joint`
  reaches it through its default heads (`JointRegressor()`, `"sklar"`, `"flow"`), so a
  plain install could not fit the default estimator. The guarded imports and the
  "zuko not installed" skips are removed.
- Dependency floors lowered back to `torch>=2.13` and `numpy>=2.5`, as the 0.3.0
  notes state; the `2.14.1`/`2.5.4` floors were a same-day refresh, not an API need.
  Full suite on torch 2.13.0 matches torch 2.15.0 except three tight-tolerance
  numeric tests run with older numpy/scipy (scipy floor unchanged).
- `JointRegressor(method="auto")` mixes a heavy-tailed defensive component into its
  predictive, weight `defensive=0.001`: independent Student-t distributions with 3 degrees
  of freedom per target at the training median, scale 3 normalised MADs (training rows
  only). The log score of a row whose target is far outside what the heads learned is
  then bounded (in the harness, `joint_regression / mt_rf1` split 5 lost 15 nats per row on
  average to a few such rows), and every row costs at most `-log(1 - 0.001)`. On
  heavy-tailed targets (Student-t noise, 2 degrees of freedom, five draws) the mean test
  log score fell by 0.11 nats and the worst row from up to 600 nats to about 36; on
  Gaussian targets it rose by 0.001. `defensive=0` restores the previous predictive; a
  single named head has no defensive component unless asked. Over ten paired splits in the
  harness (`reports/joint_protocol_2026-11-29.md`, section 3.2): `mt_rf1` split 5 from 21.57
  to 6.12 nats, `joint_heavy_tail` -0.028 nats on every split, and +0.001 elsewhere.
- `viz.plot_joint_diagnostics`: the first panel draws the TARP coverage curve (Lemos et al.
  2023; references are other rows' observed targets, distances in units of each target's
  standard deviation) next to the HPD curve, under one DKW band, so predictives without a
  density (draws only, such as the energy head) get a joint coverage check too; the panel
  is titled "Joint coverage".
- `torchregress.joint` trains much faster on accelerators. On CUDA every training step
  of the heads, marginal engines and dependence rungs (loss, backward, clipping and the
  fused Adam/AdamW step) is captured once as a CUDA graph and replayed for each full
  batch; small networks were launch-bound (on an H100 MIG `1g.12gb` slice a Gaussian
  head's step took 5.4 ms, of which the GPU worked 0.4 ms). `JointRegressor(method)` on
  100,000 rows there, one copy, 40 epochs: Gaussian head 81.0 to 2.5 s, mixture head 76.7
  to 5.4 s, flow head 345 to 17 s, with the same validation and test log scores. On
  CUDA and MPS a step no longer waits for the device: each epoch's batch order is moved
  to the device once, and batches with a non-finite loss are skipped through the fused
  optimiser's `found_inf` flag instead of reading the loss on the host (MPS, Gaussian
  head on 200,000 rows: 1.87 to 0.69 ms per step at batch 256, 4.92 to 1.21 at 4,096).
  A step that cannot be captured trains eagerly (the Gaussian head with missing targets,
  whose factorisation retries with jitter). The CPU loop is unchanged. To make the steps
  capturable, `MixtureDensityLoss` builds its triangular indices on the device and
  finds the diagonal by arithmetic, caps component spreads without boolean indexing
  (same values and gradients), and keeps `max_std` on the device; `StudentTMixture`
  fills its degrees of freedom on the device; the quantile engine's levels are made on
  the device.
- The Sklar route of `JointRegressor` (`method="sklar"` and the Sklar member of `"auto"`)
  also offers a one-component marginal engine, `MixtureNetworkEngine(1)` (a
  heteroscedastic Gaussian per target, `marginal_scores_["gaussian"]`), next to the
  quantile and five-component engines; the larger held-out marginal log score still
  wins. At 32 targets the Sklar member chose mixture marginals that cost about 0.1
  nats per target (harness joint report, finding 6). On the harness designs (4,000
  training rows, seed 0, test rows) the one-component engine was 1.3 nats above the
  five-component one at 32 targets and 0.3 at 8, and lost on the skewed (by 0.08) and
  heavy-tailed (by 0.36 to the quantile engine) designs, where validation keeps the
  others. One more engine fit per Sklar fit.
- `JointRegressor(batch_size="auto")` (the default) shrinks the batch on small data: 256 is
  halved while an epoch would have fewer than 8 gradient steps, down to 16 (it already grew
  above 100,000 rows). Early stopping counts epochs, so with 300 training rows and batches of
  256 an epoch was two steps and a patience of 30 epochs was 60 steps: the heads stopped
  before their means were fitted, which showed as predicted centres twice as far off as a
  squared-error network's and as poor energy scores. On the harness's small real sets on
  CANFAR, three seeds (harness report, section 4.7): `mt_enb` (308 training rows, batch 32)
  log score 2.41 to 1.74 and energy score 1.38 to 0.81; `mt_jura` (145 rows, batch 16) 5.85 to
  5.64, second in every seed behind `cv=5`; in `density_parity` -2.81 to -3.16 (`mt_enb`),
  1.33 to 1.21 (`mt_jura`) and -2.75 to -3.10 (`energy_efficiency`), the best of 15 rows in
  every seed on all three. Fits take three to four times as long there (49 s against 19 s on
  `mt_enb`). Fitted models with fewer than about 2,000 training rows change; larger ones do
  not.
- `JointRegressor.predict` and `region` raise a `ValueError` for rows with `NaN` or infinite
  features, as `fit` does, naming how many rows; such a row used to get a `NaN` predictive
  without a word. Before `fit` they raise `RuntimeError("Call fit() first.")` (`predict` used
  to say "X must be [n, None]"). Shape errors print the shapes received, and a single row
  passed as a vector gets the hint to pass `X[None]`. `region(interest=...)` validates the
  indices (a `ValueError`, where an out-of-range index was a bare `IndexError`).
- `MixtureJoint.mean`, `center` and `covariance` (the moments of the stacked predictive of
  `JointRegressor()`) ask a member without closed forms for about `n_samples` times its
  weight draws (at least 32), not for `n_samples` each. With three flow copies and a Sklar
  member in the stack, every moment used to cost four times the draws of one sample of the
  mixture. The estimate from these stratified draws is still more precise than one from
  `n_samples` draws of the mixture (its variance leaves out the spread of the member means),
  and members with closed forms stay exact. Measured on a laptop for the default stack on
  4 targets and 300 rows: 3.5 s to 0.7 s for mean and covariance; error of the mean 0.035
  standard deviations, against 0.044 for 512 draws of the mixture and 0.015 for the previous
  512 draws per member. Seeded results that use these moments change within Monte Carlo
  error.
- Sampling is faster at many targets. The maps and distributions are the same (flow draws
  and mixture quantiles agree with the previous code to floating-point rounding). Monte
  Carlo moments are now drawn once per predictive instead of at every call, so a seeded
  result that uses them (a Mahalanobis or residual score of a predictive without closed-form
  moments, `ScaleRecalibrator` about the mean) can differ from earlier versions within Monte
  Carlo error. Three pieces, found by profiling the harness's `joint_regression`
  suite, where 98% of the evaluation time of `JointRegressor()` at 8 targets was the inverse
  of the autoregressive flow:
  - Flows built by `create_flow_model` (`"nsf"`, `"maf"`, `"bpf"`) invert each autoregressive
    layer with every conditioner unit and every target's univariate transform evaluated once,
    instead of zuko's `d` sweeps that each run the whole conditioner and rebuild all `d`
    transforms. Same map, parameters, masks and state-dict keys (one difference: a `nan` or
    `inf` input coordinate reaches only the coordinates that depend on it, where zuko's
    sweeps return the whole row as `nan`); conditioners that are not a plain masked MLP
    (residual blocks, a custom adjacency) keep zuko's inverse. One spline
    layer on 4,096 rows (context 128, hidden 128-128, CPU): 2.6 times faster at 8 targets,
    4.4 at 16, 6.8 at 32 (Bernstein flows 3.5, 6.5, 10.6; affine MAF 1.4, 1.6, 1.8).
  - `JointPredictive.mean` and `covariance` without a closed form are computed once per
    predictive object and sample size and reused (the same object returns the same moments,
    unless its draws carry gradients);
    asking for the covariance draws once for both. They were redrawn on every call, three
    times for one Mahalanobis score of a mixture. The draws still come from the caller's
    generators, so calibration and test predictives keep independent Monte Carlo noise and
    conformal guarantees are unchanged. Returned tensors are copies; draws that carry
    gradients are never kept; replacing or editing `SampleJoint.samples` drops its kept
    moments. `ScaleRecalibrator` keeps its fixed-seed moments apart from these, so its fit
    and transform do not depend on earlier calls. `ProjectedJoint` takes its moments from
    the predictive it projects.
  - `MixtureMarginals.icdf` / `from_normal_scores` (and `StudentTMixture.marginal_quantile`
    when every `df` is infinite) solve Gaussian mixtures with the range of the components'
    own quantiles as bracket and closed-form Gaussian CDF and density, instead of the
    Student-t bounds and incomplete-beta evaluation: 3.4 times faster on 200 rows x 256 draws
    x 32 targets x 5 components, identical output.

  Measured on a laptop CPU (4 threads) with the harness's evaluation of one row on 100 test
  and 1,000 calibration rows (six scores, volumes, interest regions): `JointRegressor()` at 8
  targets 532 s before, 58 s after; `JointRegressor("sklar")` with mixture marginals at 32
  targets 129 s with the first two changes, 39 s with all three.
- `JointRegressor(method="auto")` trains its flow head up to 32 targets (it stopped at 16,
  because of the cost of sampling, which the change above removes). On the harness design
  `joint_nuisance_d32` (32 targets, 4,000 rows, seed 0) the default goes from 10.6 to 3.3 nats
  from the oracle and from an energy score of 2.701 to 2.578 (oracle 2.561); the stack puts
  0.997 of its weight on the flow copies. It fits in 155 s instead of 51 s. Fitted models
  with 17 to 32 targets change; `method="flow"` never had a limit. Beyond 32 targets the flow
  head is still left out of `"auto"` (not measured).
- `JointRegressor(method="auto")` now trains three independently initialised copies of each
  network head (Gaussian, mixture, flow) and averages them with equal weights before
  stacking across head types: a deep ensemble (`n_members=None`: 3 for `"auto"`, 1 for a
  single named head; set `n_members=1` for the old behaviour). The first full-size harness
  run had the library's own 3-flow `DensityEnsemble` ahead of the stacked default on every
  dataset. Measured on three harness designs with known densities (4,000 rows, one seed):
  test log-score gap to the oracle 0.26, 0.37, 0.41 nats with one copy and 0.21, 0.30, 0.33
  with three (flow head alone 0.38, 0.45, 0.58 against 0.25, 0.34, 0.42; mixture head 0.37,
  0.49, 0.78 against 0.31, 0.41, 0.52), for two to three times the fit time (13 to 19 s
  against 27 to 41 s on a laptop CPU).
- `JointRegressor` holds out less by default: `val_fraction=0.1`, `recal_fraction=0.05`,
  `conformal_fraction=0.1` (were 0.15, 0.10, 0.15), so 75% of the rows train the heads instead
  of 60%. Measured on three harness designs with known densities (4,000 rows, two seeds), the
  test log-score gap to the oracle fell by 0.02 to 0.12 nats for the Gaussian and mixture
  heads on every design, and region coverage was unchanged within its sampling noise. The
  first full-size harness run had shown a hand-written Gaussian MLP trained on 85% of the rows
  ahead of the library's Gaussian head (0.33 against 0.41 nats).
- `JointRegressor(method="sklar")` and the Sklar member of `method="auto"` with
  `marginals=None` now fit both built-in marginal engines (`QuantileNetworkEngine`,
  `MixtureNetworkEngine` with `n_components` components) once on the training rows and keep
  the one with the larger mean held-out sum of marginal log densities on the complete
  validation rows (`marginal_scores_`, `marginal_engine_`); only that engine is cross-fitted
  for the normal scores. Fitted numbers move: on the joint comparison example the mixture
  engine is chosen, the Sklar test NLL gap to the oracle goes from 0.569 to 0.560 nats and the
  stacked default's from 0.146 to 0.143. A user-supplied `marginals=` engine is used as before.
- The diagnostics of `torchregress.joint` (`prerank_histograms`, `nees_consistency`,
  `hpd_calibration`, `coverage_by_mask`, `worst_slab_coverage`, `conditional_coverage_gap`,
  `dependence_error`) accept NumPy arrays and lists as well as tensors, like the rest of the
  joint API.
- `JointRegressor` recalibrates its per-target scale about `center()` instead of the
  Monte Carlo mean, so `predict(X).log_prob(Y)` on a flow or stacked predictive no longer
  draws samples. Measured on one laptop CPU run (4 threads, d = 4, 2,000 test rows, flow
  head): scoring 5.9 s to 0.03 s, `region(...).contains(...)` 17.7 s to 5.9 s, fit of a
  5-epoch flow 5.7 s to 0.9 s.
- `JointRegressor(batch_size="auto", max_holdout=20_000)` (new defaults; attribute
  `batch_size_`): each held-out split is capped at `max_holdout` rows, so with a million
  rows 94% train the heads instead of 60%, and the batch size grows from 256 up to 4096 so
  that an epoch stays under about 400 steps. Behaviour is unchanged below about 100,000
  training rows.
- `plot_corner_plot` draws the 68% and 95% mass contours by default (it drew the 39.3% and
  86.5% "sigma" levels before; pass `level_convention="sigma"` for those). Default colours
  and target names changed; every existing argument keeps its meaning.

- `MixtureDensityLoss` evaluates its log density, moments and samples through
  `StudentTMixture`. The diagonal and full log densities no longer add `eps` to the
  (already `min_std`-floored) scales, so Gaussian NLLs change by `O(eps / min_std)`; the
  private `_log_prob_diagonal`, `_log_prob_full` and `_component_marginal_std` are removed.
  `NoiseAwareDensityLoss` uses its analytic diagonal-MDN shortcuts only for Gaussian
  components.
- `MixtureDensityLoss.forward(mask=...)` with a per-feature mask uses the exact marginal
  NLL of each row's observed features (rows with none are dropped) instead of dropping
  every partially labelled row; masked target entries may be NaN. Per-feature `weights`
  are averaged over each row's observed features.
- `MixtureDensityLoss.predict_interval` returns exact marginal quantiles
  (`StudentTMixture.marginal_quantile`) instead of Monte Carlo estimates from 10,000 draws;
  `n_samples` is accepted and ignored.
- `solve_normal_equations` does less work per call, with bit-identical results (6,144
  randomized cases, both dtypes, all flags): the non-negative solve's standard errors reuse
  each row's last free-block Cholesky factor instead of factorising every final free block
  again; the ridged factorisation runs only for the rows whose plain one failed (on the CPU;
  on an accelerator both are still computed, without a host sync); active-set steps on every
  row skip the gathers, and the empty-column and non-finite-row handling are skipped on the
  CPU when no row needs them. Per call, 2 threads, `n` 6-20 with 4-16 constrained: 0.55-0.70x
  the previous time at `B = 1`, 0.6-0.95x at `B = 8-512`; the unconstrained solve 0.5-0.6x.
  uspm's S1 refine (one object per call) takes 0.88x the time it took with the previous version.
  `tools/benchmark_normal_equations.py` measures it (`--uspm-reference` also times uspm's
  former `nnls_normal`); `scripts/check_uspm_irls_parity.py` now compares against uspm's
  pre-adoption implementation frozen in `scripts/uspm_b461f8f_reference.py`.
- `NormalizingFlowLoss.sample` draws large requests in blocks of at most 8192 draws
  (contexts x samples) and frees each block's inverse-transform garbage before the next.
  Results follow the same distribution; requests up to 8192 draws are unchanged
  bit for bit. 51,200 NSF draws at 16 targets went from 84 s to 33 s.

### Deprecated

- `NonExchangeableConformalRegressor` warns with `DeprecationWarning` and is removed in
  0.5. `calibration.DriftRobustConformal(alpha)` at zero budget gives the same weighted
  thresholds bit for bit (tested).

### Fixed

- Pre-release review of the unreleased code (no released behaviour changes):
  `ReportedMeasurement` with an interim prior narrower than the placeholder width of rows
  without a report no longer sends NaN gradients through the masked rows;
  `label_scores` includes a `rate_net`'s context-dependent failure rate in PIT, CRPS and
  `z`; `ratios_from_class_probs` clips probabilities to `[1e-12, 1]` so exact zeros give
  positive, finite ratios; `TeacherStudentTrainer.fit` accepts loaders without `len()` in
  its default mode again; `JointDistributionalTTA` with `X_align_src` maps the calibration
  features into the same aligned frame as the target (weight ESS 8.6 → 200 of 400 on a
  no-shift check) and checks `y_align_src` rows; `OutlierMixtureMeasurement` refuses a
  half-given uniform range; latent float floors use the dtype's smallest normal number
  (`1e-300` was 0 in float32), and `mixture_moments` returns `nan` skewness and kurtosis
  for zero-variance rows; `source_holdout_scores` broadcasts a per-row predictive over
  `[N, D]` labels; `ReportedDistribution.to(device)` moves its mask.
- Training in `torchregress.joint` raises when the validation loss is not finite in any
  epoch, instead of silently restoring the untrained weights.
- The joint recalibrators (`MarginalRecalibrator`, `LatentRecalibrator`,
  `latent_calibration_error`), the diagnostics, `plot_joint_diagnostics`,
  `RatioPosterior.sample` and conformal region draws run on MPS: their float64 work is
  done on the CPU. Each float64 copy moves first, then casts, because a single
  `.to(device="cpu", dtype=torch.float64)` of a strided MPS view returns wrong values on
  torch 2.14 (zeros for a `diagonal()`); `VIR` and `GroupDRO` had the same copy.
- `MarginalRatioEstimator.posterior` reads `[M, P]` draws in parameter order for a
  marginal over all parameters in another order, such as `(1, 0)`.
- `EstimatingEquationPPI.fit(method="one_step")` reports `converged` from the tolerance
  (a second step would not move) rather than always `True`.
- `LatentRecalibrator.transform` no longer draws a sample (and moves the global RNG) to
  learn the dtype and device.
- `torchregress.joint` copies column-major inputs (a polars frame) to row-major, so a
  frame and the same array give the same fit to the last bit on every BLAS.
- The Sklar route scores its marginal engines in chunks of 65,536 rows: a fold of a
  10^7-row fit ran a 12 GB GPU out of memory in one `normal_scores` call.
- Removed the class-level defaults kept for pickles from before `max_std` and the
  mixture mean range existed.

- `MahalanobisScore` with missing targets scores the observed quadratic form on the
  \(\chi^2_{|O|}\) log survival function, \(-\log(1 - F_{\chi^2_{|O|}})\), instead of the CDF
  itself. The CDF rounded to exactly 1 for distant rows in float32, so an over-confident
  head tied its calibration scores and its masked region was the whole space (harness
  image report, finding 8: the energy head on Galaxy Zoo, threshold exactly 1.0 with 11 to
  23% of calibration scores tied). The new scale orders rows the same way, is computed in
  double precision with an asymptotic tail (relative error below 4e-8 against 400-digit
  arithmetic up to \(q = 10^5\), \(k \le 128\)), and keeps distinct values far out. Thresholds of
  regions calibrated with a mask change scale (no longer in \([0, 1]\)); coverage and regions
  of rows that did not saturate do not change.
- `JointRegressor(max_epochs=..., patience=...)` now also bounds the network dependence rungs
  of the Sklar route (conditional Gaussian copula, mixture and flow dependence), which kept
  their own 200 to 300 epochs whatever the estimator's budget: with `max_epochs=12` on
  200,000 rows they ran 104 and 135 epochs and took three quarters of the fit. Each rung keeps
  its own budget when the estimator's is larger, so default fits do not change.
- `JointConformal` regions calibrated with missing targets (`calibrate(..., mask=)`) by
  `DensityScore` or `MaxResidualScore` were used as they were for complete rows. Those scores
  grow with the number of observed targets (a negative log density gains about 1.4 nats per
  standard-normal target; a maximum over more targets is larger), so the threshold was too
  small: with a correct five-target Gaussian predictive and half the calibration targets
  missing, the 90% region covered 33% (density) and 84% (max residual) of complete test rows,
  and `log_volume`, `sample` and `bounding_box` described that set. Such a region now answers
  `contains(y, mask=...)` only and raises for the complete-row uses
  (`JointRegion.covers_complete_rows` is `False`; scores declare `mask_comparable`).
  `MahalanobisScore` puts every pattern on the chi-square scale and is unchanged (0.913).
  `JointRegressor.region` was not affected: it calibrates complete rows separately.
- `JointRegressor.fit`: a target with fewer than two observed values among the training rows
  was standardised with mean 0 and spread 1e-6, a point mass at 0 in data units wherever
  the data were (validation log score -5e12 in one example). It is now a `ValueError` that
  names the target and its count.
- `JointRegressor` with inputs or a model on an accelerator: `fit` crashed on tensors that
  live on CUDA or MPS (the split indexed them with CPU indices), and a model fitted that way
  could not predict from CPU arrays. The split, the statistics and the kept rows now live on
  the CPU. On MPS, `method="auto"` and `"sklar"` could not fit at all (float64 casts on the
  device; `ndtri` and `log_ndtr` are not implemented there): the casts happen on the CPU and
  the two functions fall back to the CPU for MPS tensors
  (`utils.distributions.normal_icdf`, `normal_log_cdf`). Every method now fits, samples,
  scores and builds regions on MPS, also with `location="mse"` and `cv`.
- `JointRegressor.calibrate` and `fit(cv=...)` kept the caller's `X` array itself; the
  conformal scores are computed at the first `region()` call, so changing the array in
  between changed the calibration. They keep a copy.
- Refitting a `JointRegressor` left the dependence model, marginal engine and their scores
  of the previous fit when the new fit has no Sklar head (`dependence_`, `n_parameters_`).
- `MahalanobisScore` with a mask raised "total covariance must have a positive finite
  diagonal" for a row whose covariance is singular (a target that is constant in the draws,
  fewer draws than targets), where the unmasked path adds jitter. Both paths now use the
  same jittered matrix.
- `MaxResidualScore`: a target with zero predicted spread and zero residual gave 0/0, counted
  as `+inf`, so every calibration score was infinite and the region was the whole space. It
  now contributes 0 (and `+inf` when the residual is not zero).
- `JointConformal.region` accepted a predictive with another number of targets than the
  calibration and returned a region with a meaningless threshold; it raises. An infinite
  test weight gives a `+inf` threshold (the limit of large finite weights) instead of an
  error from the quantile helper.
- `JointRegressor`: absurd draws from mixture components of small weight. The mixture head
  and the mixture marginal engine put no upper limit on a component's spread or on how far
  its mean could sit from the data, and the likelihood hardly penalises a low-weight
  component for either. On the harness job `density_parity / mt_rf1` (8 targets, three seeds)
  the default had the best log score of 16 rows in every seed but an energy score of 6.63 in
  seed 2, against 0.09 in the other two: one stacked mixture copy gave draws 17,000 standard
  deviations out on a test row. Both now bound each component by the range of the training
  targets: no mean further than 1.25 times the largest standardised target (between 5 and 25
  standard deviations, as for the flow's spline domain) and no average variance beyond that
  squared (`MixtureDensityLoss(max_std=...)`); the engine uses each target's own range. On
  that job the energy scores become 0.091, 0.090 and 0.086, the share of rows with a draw
  beyond 1,000 standard deviations goes from 0.1-0.2% to zero, and the log scores from
  -17.75, -17.31, -18.03 to -17.54, -17.51, -17.69 (still the best row in every seed); the
  fits took 330 to 470 s against 290 to 350 s. Fitted mixture heads change wherever a
  component was beyond the bounds, which
  includes ordinary data: the guide's posterior example moves from a KL of 0.069 to 0.067
  (± 0.008), the comparison example's stacked row by 0.0005 nats.
- Seeded blocks inside `torchregress.joint` (`JointRegressor.fit`, `ScaleRecalibrator.fit`
  and `transform`) restore the MPS generator as well as the CPU and CUDA ones. On a Mac with
  MPS they left it reset to the block's seed, so the caller's next MPS draws repeated.
- `JointRegressor` clamps every feature to the range of its training rows before it enters
  the networks (`clip_features=True`, the default; `False` restores the old behaviour). On the
  river-flow set `mt_rf1` one test row has a feature 178 standard deviations out, and its log
  density was -1.4e11 under the Gaussian head, which made the mean log score meaningless for
  every head. With the clamp (seed 0, 1,000 test rows): Gaussian 11.1 nats, mixture 9.7 (was
  30.4), flow 8.9 (13.1), Sklar 7.0 (54.0), against 10.1 for the harness's 3-flow ensemble;
  regions cover 0.91 to 0.93. Rows inside the training range are untouched, and the clamp is
  applied to calibration and test rows alike.
- `GaussianJoint.from_covariance`, `from_low_rank`, `marginal`, `condition` and
  `MahalanobisScore` factorise through the jittered Cholesky of the package, so a covariance
  that is positive definite only up to float32 rounding (condition numbers of 1e7 and beyond
  on `mt_rf1`) no longer raises `linalg.cholesky: not positive-definite`. `JointRegressor()`
  and its Gaussian head failed that way in the full-size harness run.
- `SampleMarginals` no longer uses every draw as a quantile knot: a density built from single
  spacings is too low by `1 - gamma` = 0.42 nats per target on average, whatever the number
  of draws (measured -0.40 to -0.44 for 50, 200 and 1,000 Gaussian draws). The default keeps
  `round(2 sqrt(S))` evenly spaced order statistics (`n_knots="auto"`; measured -0.16, -0.08
  and -0.04); `n_knots="all"` restores the old grid, whose CDF and draws were never affected.
  Found in the harness, where the sample-marginals row sat 1.3 nats above the quantile grid it
  was drawn from on three targets.
- `QuantileMarginals`, `SampleMarginals` and `BinnedMarginals`: the exponential tail scales
  are floored at `tail_floor` (default 0.5) times the scale of a Gaussian tail matched to the
  interquartile range. Outer knots that almost coincide (noisy extreme quantiles, two close
  order statistics, a narrow outermost bin) gave a tail scale near zero, hence log densities
  of -100 and below just outside the grid. Found in the first full-size harness run, where
  the quantile-grid ladder rows had a log-score gap of 1.3 to 1.7 nats with a standard error
  of 0.38 on one design; with the floor the mean marginal log density on that design goes
  from -1.57 +/- 0.09 to -1.40 +/- 0.04 and the worst row from -129 to -16. `tail_floor=0`
  restores the old tails.
- `metrics.energy_score`: the distance to the observation is `torch.linalg.vector_norm`, whose
  gradient is zero where a draw equals the observation; the square root of a sum of squares
  gave a NaN gradient there, which a float32 generator trained by the score hits within a few
  hundred steps. Values are unchanged.
- `maximize_score` / `profile_interval`: the projected-Newton step diagonalised every active
  row-start's Hessian in one `torch.linalg.eigh` call; on CUDA the batched solver's workspace
  grows with the batch (6M row-starts asked for 253 GiB). Batches are now split into chunks of
  8192 matrices (results unchanged).
- `NormalizingFlowLoss` spline-range warning identified spline flows by searching the class
  name for "nsf", which also matched "TransformerFlow"; it now checks for zuko's NSF or a
  `tail_bound` attribute.
- `test_large_df_tends_to_gaussian` failed for about 4% of global RNG states: at
  `df = 1e12` the test's own subtraction of two log densities has an absolute error of
  `df * eps * |log p|` (about 2e-3); its tolerance now includes that bound.
- `test_recommended_tail_bound_is_data_range_with_margin_clipped` used an unseeded
  `torch.randn(500)` and failed for about 1.6% of global RNG states; the input is now seeded.
- Docs: corrected author lists for Miller, Weniger & Forré (CNRE) and Elsharkawy & Kahn;
  added a survey of contrastive/ratio flow methods to `docs/losses/flow_research.md`.

## [0.3.0] - 2026-11-04

Bug fixes, performance of existing code, docs, and harness parity on top of the
0.3.0b1 API cut. Three method families landed after the beta and ship in 0.3.0
(see *Added*).

### Added

- Multi-source regression: `MarginalizedMultiSourceGaussianNLLLoss` and
  `PackedObservations` (joint NLL over all noisy measurements of one shared
  Gaussian latent, linearized observation maps, full measurement covariance,
  masked missing dimensions), `RobustMultiSourceGaussianNLLLoss`, and
  `GaussianLatentForwardObservationNLLLoss` (quadrature through a nonlinear
  forward map). Calibration heads `CommonScaleSplineHead`,
  `RelativeSurveySplineHead`, `ConditionBiasHead` and
  `bspline_basis_with_derivative`. Docs: `docs/losses/multisource.md`.
- `torchregress.models.GaussianCopulaSplineHead`: a conditional joint spline
  flow (full-covariance Gaussian followed by per-coordinate monotone
  rational-quadratic splines) with exact marginalization of missing
  coordinates. Requires the `flows` extra.
- `PoissonGaussianLoss` (registry key `"poisson_gaussian"`): NLL of Poisson shot
  noise convolved with Gaussian read noise, `y = g K + b + eps`, with fixed or
  learnable gain, offset and read-noise variance. Finite support with
  `tail_sigma` and renormalisation, an observation-conditioned window for
  outliers, chunked evaluation and analytic gradients (ported from torchsky).
  Docs: `docs/losses/poisson_gaussian.md`.

### Changed

- Performance: `GaussianCopulaSplineHead.intrinsic_log_prob` and `observed_log_prob`
  no longer loop in Python over distinct missingness patterns. The exact observed-subvector
  Gaussian marginal is computed for the whole batch with one batched Cholesky of
  `diag(m) L Lᵀ diag(m) + diag(1 - m)`; fully observed batches use the predicted Cholesky
  factor `L` directly (no `L Lᵀ` re-factorisation). Input checks are read back in one
  device-to-host copy. Results and gradients match the per-pattern implementation to
  float64 round-off. CPU, batch 2048, forward+backward: D=12 with random missingness
  (≈1090 patterns) 1.43 → 0.07 s/step; D=6 0.09 → 0.04 s/step.

- Performance: `MarginalizedMultiSourceGaussianNLLLoss` and
  `RobustMultiSourceGaussianNLLLoss` now score all objects as one padded batch.
  They use batched Cholesky and triangular solves, so there is no per-object
  Python loop and no per-object host synchronization. Unobserved slots are
  decoupled unit-variance coordinates with zero residual and zero Jacobian, so
  they contribute nothing. The robust mixture scores each inlier/outlier
  assignment for the whole batch and takes a batched `logsumexp`. Values and
  gradients match the previous object-by-object code (float64: values within
  2e-15 relative, gradients within 1e-11 relative). On CPU with float64,
  50k objects, 12 slots and D=3, forward plus backward runs at about 1.6e5
  objects/s, up from 1.0e3 (`auto`). The robust variant runs at 1.7e4
  objects/s, up from 70. Inputs are validated once per batch. If a batch has
  several different errors, the first failing check type is reported. Checks
  are no longer reported per object. `last_diagnostics` is now a read-only
  mapping that is copied to Python lists only when it is read. Timing script:
  `python -m tools.benchmark_multisource`.

- Performance: `SkewTLoss` / `skew_t_nll` no longer synchronise with the host
  on accelerators. The Student-t CDF in the skew-t density evaluated its
  incomplete-beta continued fraction with an early-exit Lentz loop that read a
  convergence flag back to the host every term (on CUDA ~1,500 kernel launches
  and ~17 device-to-host reads per training step, and no CUDA-graph capture).
  Off the CPU the same continued fraction is now evaluated at a fixed depth
  (63 Lentz iterations; the early-exit loop never needs more than ~70 for
  dof ≤ 1e10) as a binary-tree product of its 2×2 recurrence matrices, with no
  value-dependent control flow, so training steps can be captured and
  replayed as CUDA graphs. The CPU keeps the early-exit loop (faster there,
  unchanged numerics). Values and gradients match the early-exit evaluation
  to float64 round-off (≤1e-12 relative for dof ≤ 1e3) and scipy's
  `t.logcdf` to 1e-10 relative over dof 1+1e-6 … 1e3. H100 MIG 1g.12gb, MLP +
  `SkewTLoss` Adam step, batch 4096: 42.8 ms eager → 31.4 ms eager, 2.2 ms
  as a CUDA graph (batch 1024: 34.4 → 28.8 / 1.4 ms). Timing script:
  `python tools/benchmark_skew_t.py --device cuda`.
- Renamed `PoissonGaussianMixtureLoss` to `PoissonGaussianContaminationMixtureLoss`
  (registry key `"poisson_gaussian_contamination_mixture"`) and
  `EnhancedPoissonGaussianMixtureLoss` to
  `EnhancedPoissonGaussianContaminationMixtureLoss`
  (`"enhanced_poisson_gaussian_contamination_mixture"`), with matching config
  dataclasses (`PoissonGaussianContaminationMixtureConfig`,
  `EnhancedPoissonGaussianContaminationMixtureConfig`). They compute
  `w*Pois + (1-w)*N` with a shared rate, not the detector convolution
  (`PoissonGaussianLoss`). Behaviour is unchanged. The example is now
  `examples/poisson_gaussian_contamination_mixture_demo.py`.
  `PoissonGaussianLikelihoodRatioLoss` is unchanged: it is not a mixture.
- Examples: each synthetic / real-data pair is one script with
  `--dataset {synthetic,diabetes}` (causal, censored, EIV, multimodal,
  noisy-label, OOD selective prediction, ordinal, uncertain ground truth); the
  `*_realdata_comparison.py` files are gone. Overlapping demos are one script per
  topic: `loss_comparison.py --suite`, `conformal_regression_example.py --mode`,
  `contrastive_flow_parameter_estimation.py --mode`, `count_regression_demo.py
  --family` (replaces the Poisson and Tweedie demos),
  `test_time_bayesian_linear_head_demo.py --mode`,
  `gaussian_wasserstein_bound_demo.py --mode`. Summary JSON values are unchanged.
- The `external_comparison_*` examples (MAPIE, crepes, torchcp, BoTorch,
  scikit-learn) moved to torchregress-harness suites, and
  `examples/benchmarks/self_agreement_higgs_ood.py` to torchregress-research.
- Density-conformal calibration and prediction stream over rows, so peak memory
  no longer grows with the split size (1M+ rows on CPU or GPU):
  - `ConformalizedDensity` / `ContrastiveFlowConformal` evaluate the density in
    chunks of at most `chunk_size` (new keyword-only argument, default 131072)
    `(context, y)` pairs in `calibrate`, `calibrate_log_prob` and `contains`.
    Scalar `predict_interval` evaluates `chunk_size // grid_size` contexts per
    density call instead of one Python iteration per row (about 8x faster on
    2000 rows with a small NSF on CPU). Results are identical for row-wise
    densities.
  - `WaldoDensityConformal` calls `sample_fn` on row chunks (new keyword-only
    `chunk_size`, default `2**20 // n_samples` rows) and computes moments and
    Wald scores per chunk. A split that fits in one chunk gives bit-identical
    results for a fixed seed; with several chunks a sampler that draws one
    `[S, N, D]` noise block consumes the generator in a different order, so
    thresholds differ by Monte Carlo error only (same score distribution).
  - `WaldoPosteriorCalibrator` computes sample moments and scores per row chunk
    (new keyword-only `chunk_size`), without a second `[N, S, D]` temporary.
    Results are unchanged.
  - `WaldoConformal.predict_interval` is vectorised over rows (shared grid and
    critical values, no per-row Python loop or host sync; about 100x faster on
    20000 rows) and `WaldoConformal.predict_region` processes rows in bounded
    chunks. Outputs are unchanged.
  - The grid level-set search shared by `CTI`, `SLSConformal` and
    `ConformalizedDensity` no longer synchronises with the device.
  - `tools/benchmark_conformal_streaming.py` times these paths at realistic
    sizes (`--device cuda` for GPU).
- Performance: `crps_from_binned_cdf` is computed in closed form for all rows
  and bins at once (target clipped to each bin, float64, row chunks of bounded
  memory) instead of a Python loop over rows and bins, on the device of the
  first tensor argument. Return types are unchanged (float for `mean`/`sum`,
  NumPy array for `none`). Agrees with the loop to 2e-15; 1e5 rows x 64 bins on
  CPU: 119 s -> 0.11 s (1e6 rows: 1.2 s).
- Memory: `neighbour_target_gap`, `target_ordering`, `frozen_readout_metrics`
  and `representation_geometry_report` no longer build N x N (or N_test x
  N_train) distance matrices: k-NN and pair distances are computed in row
  chunks (O(chunk * N) memory) on the input's device, and tensors with
  `requires_grad` are accepted. `target_ordering` keeps its rule (all pairs
  when N(N-1)/2 <= `max_pairs`, else `max_pairs` seeded random pairs) and gives
  bit-identical values. N = 1e5, D = 16 now runs on CPU in about 25 s; before,
  the gap alone needed an 80 GB distance matrix.
- `FTTransformer` (and `AutoregressiveTimeLayer`) build their `norm_first`
  encoders with `enable_nested_tensor=False`, which silences the PyTorch
  warning on every construction. Behaviour is unchanged.

### Fixed

- `VIRRegressor` training is stable again across seeds, platforms and torch
  versions. The `kl_weight` latent regulariser averaged
  `KL(q(z|x) || N(0, I))` over the latent dimensions instead of summing them,
  so it was `latent_dim` times weaker than documented. Without a scale anchor,
  the label-smoothing recolouring let the encoder expand the latent scale every
  epoch (latent and gradient norms grew roughly 100x). Late epochs then became
  chaotic and tail error regressed on some seeds, for example in the pip/torch
  2.15 CI job. The KL is now summed over latent dimensions and averaged over
  the batch; the default weight is unchanged.
- `create_flow_model(flow_type="maf")` and the affine-coupling types
  (`"realnvp"`/`"cinn"`/`"nice"`) no longer produce exploding samples. A far-tail
  base draw could give an out-of-range coordinate; the ReLU conditioner then
  extrapolated to a huge shift and a saturated tiny scale (zuko's affine layer
  allows `|log s| < 6.9`, a 1000x stretch per layer), and the inverse pass
  cascaded geometrically over coordinates and layers. On
  `synthetic_multitarget_big` (density_parity, seed 1, GPU) the MAF had a sound
  NLL (0.957) but finite samples up to 2.4e12 and CRPS 1.3e4; all three seeds
  showed the same tail on larger draws, and so does zuko's MAF used through sbi.
  The affine flows keep zuko's layout and state-dict keys but bound each layer's
  log-scale softly by 3 (`slope=exp(-3)`, overridable with `slope=`) and feed the
  conditioners `x / sqrt(1 + (x / B)^2)` with `B = 10` (standardized units;
  `bound=` sets `B`). Both directions use the same conditioner, so the flows
  remain exact bijections with exact `log_prob`. **Outputs change**: newly
  trained MAF/RealNVP/cINN flows differ, and existing checkpoints load unchanged
  but evaluate under the new layers (pass `slope=1e-3` and a very large `bound`
  to reproduce the old map). `bound` is now accepted for `"maf"` and the
  affine-coupling types as the conditioner clip half-width.
- Sampling a normalizing flow (`NormalizingFlowLoss.sample` and everything built on it:
  `ContrastiveFlowLoss`, `quantile`/`cdf`, WALDO sample functions) and the spline
  inverse of `GaussianCopulaSplineHead.intrinsic_log_prob` / `observed_log_prob` no
  longer strand tensors in reference cycles. torch's `Transform.inv` caches its
  inverse with a strong reference, so every zuko inverse pass left a
  `transform <-> inverse` cycle holding its spline parameters (about 11 KiB per
  6-D NSF draw) until Python's object-count-driven GC ran; on CUDA chunked
  sampling of a few hundred thousand draws ran an 11 GiB device out of memory.
  The young generation is now collected after each call; results are unchanged.
- Medians follow the textbook (NumPy/SciPy) convention, averaging the two
  middle values for even counts, instead of `torch.median`'s lower middle value:
  `neighbour_target_gap`, the `*_NMAD` entries of `frozen_readout_metrics`,
  `calculate_mad` (and so `reweight_fixed_predictions(variance_type="robust")`),
  the masked `scale="mad"` estimate of `iteratively_reweighted_fit`, the
  `VarianceTemperatureScaler` `clip` centre/MAD and variance median,
  `BalancedMSEBMC`'s robust scale and fitted median, `RepresentationShiftInflator`'s
  reference scale, the median-heuristic bandwidths of `random_fourier_features`
  and the test-time Bayesian head, and the MC-sample centre in `conformal.py`.
  Results move slightly for even-sized inputs.
  `neighbour_target_gap`'s docstring now says what it computes: the median over
  points of the mean absolute target difference to the k nearest neighbours.
- MAD-to-sigma consistency constant is `1 / Phi^-1(0.75) = 1.482602218505602`
  instead of the rounded `1.4826` everywhere (`MedianAbsoluteDeviation`,
  `median_absolute_deviation`, `NormalizedMedianAbsoluteDeviation`, representation
  `nmad` and readout NMAD, IRLS robust scales, `BalancedMSEBMC` robust scale,
  `VarianceTemperatureScaler` `clip`).
- `PoissonGaussianMixtureLoss` and `EnhancedPoissonGaussianMixtureLoss` docs
  and docstrings described the shot-plus-read-noise convolution and cited
  Seifert et al. (2023), which uses it. They compute a two-component mixture;
  the docs now say so, report its low-count bias, and point to
  `PoissonGaussianLoss`. Behaviour is unchanged.
- Examples whose real-data track never seeded the global RNG (censored, uncertain
  ground truth) now do, so their Diabetes results are reproducible.
- `WaldoConformal` (and `WaldoPosteriorCalibrator` / `WaldoDensityConformal`,
  which use it) set the Wald threshold with an interpolated `torch.quantile`
  instead of the finite-sample order statistic `ceil((n+1)(1-alpha))`, so
  regions under-covered (0.882 vs 0.90 nominal at n=50 over 2000 repeats; now
  0.9075). Global, per-bin and `WaldoCriticalValueRegressor` thresholds all use
  `finite_sample_quantile`. A bin with too few points for `alpha` has an
  infinite threshold, and the interpolated critical value next to it is `+inf`
  instead of `nan`. Found by the torchregress-harness multivariate rows.
- `probability_integral_transform(return_histogram=True)` raised on CUDA tensors
  (`torch.histogram` has no CUDA kernel); it now bins with bucketize/bincount
  under the same convention.
- `ConformalLoss` no longer swallows unknown keyword arguments (including the
  removed `debias`). Docs and tests that still advertised the no-op are gone.
- Removed the thin `PredictiveBatch.from_density` / `from_samples` constructors
  (use the dataclass fields directly).
- Removed the identity factory `create_mdn_loss` (use `MixtureDensityLoss`).
- `WaldoDensityConformal` and `WaldoPosteriorCalibrator` with
  `covariance_type="diagonal"` raised a shape error for multi-target samples
  (they passed the full sample covariance). They now use the per-target sample
  variances.
- `GaussianLatentForwardObservationNLLLoss` placed its Gauss–Hermite nodes on
  the latent prior, so it was badly wrong when the observation noise is narrow
  relative to the latent spread pushed through the map, even for a linear map
  (harness repro: -0.30, +0.47, -0.10 nats at Q=64, 128, 256; up to hundreds of
  nats on synthetic SNR 7-50 fluxes at Q=32). It now uses adaptive
  Gauss–Hermite quadrature: a fixed number of derivative-free bracketing and
  parabolic passes on `[N,Q]` node grids centre and scale the rule on the
  integrand's peak. The centre and scale are a stop-gradient change of
  variables, there are no host syncs, and it runs under `torch.inference_mode`.
  The rule is exact for linear maps at any order of 3 or more, and the
  synthetic flux grid's maximum error at Q=32 drops to 2e-7 nats. The map is
  now called several times per forward (once per pass without autograd), so it
  must be deterministic and side-effect free. Forward cost at equal order is
  about 2.5-5x on CPU, but Q=16 now beats the old Q=256. The quadrature
  constants are no longer float64 buffers: they are converted to the input
  device and dtype at use, so `.to("mps")` works. They no longer appear in
  `state_dict()`.

## [0.3.0b1] - 2026-10-26

API cut. One public name per behavior.

### Removed

- Compatibility aliases: `MDNLoss` (use `MixtureDensityLoss`), `ExpectileCrossover`, `QuantileCrossover`, `AsymmetricLeastSquaresLoss`, `CORALLoss` (use `CumulativeLinkLoss`; `CORALHead` is unchanged), `JackknifePlus` (use `CVPlus`; leave-one-out is `K = n`), `SelfAgreementTrainer` (use `TeacherStudentTrainer`), `iteratively_reweighted_least_squares` (use `reweight_fixed_predictions` or `iteratively_reweighted_fit`), `RepresentationShiftCalibrator`, `SignificantSubspaceAligner`, `prediction_interval_coverage`, `MeanIntervalWidth`.
- Torchmetrics re-exports and the calibration-metric re-exports from `torchregress.metrics`. Calibration metrics are `torchregress.calibration` only.
- The ignored `debias` argument on `CQR`, `UACQR`, and `ConformalLoss`.
- `utils.quantile.quantile_loss` is `pinball_residual`. `fetch_openml_regression_with_sklearn_fallback` is `fetch_openml_regression`.
- Registry keys `"als"` and `"coral"`.

### Added
- True noise-adaptive Balanced MSE (`BalancedMSEBMC`, `balanced_mse_bmc_loss`;
  Ren et al., CVPR 2022) with fitted label prior and target-noise scale; this is
  distinct from the historical inverse-bin-frequency `BalancedMSELoss`.
- RankSim ranking-similarity regularizer (`RankSimLoss`, `rank_sim_regularizer`;
  Gong et al., ICML 2022) for representation-level imbalanced regression, with
  a blackbox-interpolation gradient and composition with task losses.
- Variational Imbalanced Regression (`VIRLoss`, `VIRRegressor`) for long-tailed
  regression with evidential (Normal-Inverse-Gamma) uncertainty: label-similarity
  latent smoothing, smoothed label-density reweighting, evidential regularisation,
  and `predict(return_std=True)`. Docs: `docs/methods/algorithms/vir.md`.
- Corrected the historical `BalancedMSELoss` documentation: it implements inverse
  bin-frequency weighting, not Ren et al.'s noise-adaptive Balanced MSE (BMC);
  the misleading citation was removed and the distinction is documented.
- Contrastive likelihood-ratio / neural-ratio-estimation tooling (2026-10-17):
  - `losses.NeuralRatioLoss` (+ `build_ratio_classifier`, `neural_ratio_logits`,
    `neural_ratio_loss`): classifier-based neural ratio estimation with balanced binary
    (NRE-A) and multiclass (NRE-B/InfoNCE-style) criteria, paired or mismatched negatives,
    and flow-loss-style shape/ambiguity validation. The logit estimates
    `log p(x|theta) - log p(x)`, so grid-argmax is the MLE and the training prior cancels
    under a prior-sampled reference. Docs: `docs/losses/nre.md`.
  - `inference.posterior_log_weights`, `effective_sample_size`, `grid_log_posterior`,
    `maximum_likelihood_estimate`: finite-bank likelihood-ratio/posterior reweighting,
    Kish ESS diagnostics, and MLE/MAP point estimates with documented prior/proposal
    corrections. Docs: `docs/api/inference.md`, `docs/methods/inference.md`.
  - `metrics.simulation_based_calibration_ranks`, `sbc_rank_histogram`,
    `sbc_uniformity_pvalue`, `tarp_coverage`: simulation-based calibration and TARP
    posterior-coverage diagnostics. Docs: `docs/metrics/calibration.md`,
    `docs/api/metrics.md`.
  - `ContrastiveFlowLoss`: documented `temperature=1, margin=0` likelihood-ratio regime with
    a `likelihood_ratio_mode` property, chunked negative evaluation, and target-shape
    validation; the flow guide now frames it correctly as InfoNCE/multiclass NRE and
    distinguishes it from the Elsharkawy-Kahn contrastive-normalizing-flow method.
  - The contrastive-flow comparison example now also trains classifier NRE and an NPE-style
    posterior flow, and reports SBC/TARP diagnostics next to point accuracy and runtime.
- **Post-freeze method additions (user-requested audit, 2026-10-17; targeted at 0.4.0):**
  - `algorithms.ForwardInversionRegressor` (+ `build_decoder_mlp`): generative `y -> x`
    surrogate (statistical inverse regression / auto-decoder construction) trained with
    known per-observable errors and inverted per object by maximum likelihood (damped
    Gauss–Newton or L-BFGS) with Fisher covariance `(J^T Sigma_x^{-1} J)^{-1}`; removes
    input attenuation and inverse-regression prior bias. Training supports the full
    heteroscedastic Gaussian likelihood (default), a robust Student-t likelihood
    (`likelihood="student_t"`) and fixed-weight heteroskedastic least squares
    (`likelihood="wls"`). `predict(..., return_info=True)` returns per-object stationarity
    and Fisher-condition diagnostics for the local, non-convex test-time inversion, and the
    guide documents when a discriminative model is the better choice. Docs:
    `docs/methods/algorithms/forward_inversion.md`.
  - `losses.SplitMeasurementLoss` / `split_measurement_loss` and
    `losses.CorrectedScoreEIVLoss` / `corrected_score_eiv_loss`: paired-exposure
    cross-product loss (no noise model required) and the Stefanski–Nakamura corrected
    score (subtracts the measurement-error curvature instead of adding a TLS gradient
    penalty). Docs: `docs/losses/split_eiv.md`.
  - `losses.PrimeLoss` and `losses.ConR` (+ `conr_loss`, `uniform_proxy_targets`):
    representation-level imbalanced-regression losses (PRIME proxies with uniformly
    spaced targets; ConR contrastive collapse penalty). Feature Distribution Smoothing
    already existed (`losses.FeatureDistributionSmoother`) and is cross-linked, not
    duplicated. Docs: `docs/losses/prime_conr.md`.
  - `algorithms.ContinuousGroupDRO` and `algorithms.GroupDROTrainer`: exponentiated-gradient
    worst-target-regime training over continuous target bins (equalizes per-regime mean
    loss, unlike CVaR's worst individual samples). Docs: `docs/methods/algorithms/group_dro.md`.
  - `calibration.VarianceRestoringCalibrator`: marginal de-shrinkage by moment matching or
    1-D optimal transport, with `describe()` diagnostics; documented as marginal (not
    conditional) calibration. Docs: `docs/methods/calibration.md`.
  - `method_catalog` metadata, `docs/api/*`, loss-guide indexes and site navigation updated
    for all of the above.
- `MixtureDensityLoss.sample` supports `covariance_type="full"` (draws `mu + L eps` from the selected component's covariance Cholesky factor); previously only diagonal mixtures could be sampled.
- `inference.random_fourier_features` and `inference.median_heuristic_bandwidth`: random Fourier feature nuisance basis for `orthogonal_partially_linear` with a median-heuristic bandwidth (median pairwise distance of the standardised `z` on a seeded subsample), per-covariate polynomial terms (`polynomial_degree`, default 3: across five confounding designs it keeps 95% coverage within 0.90-0.95, where degree 1 drops to 0.78 on cubic confounding) and a seeded draw. `orthogonal_partially_linear(ridge="gcv" | "loo")` picks the nuisance ridge penalty per nuisance and training fold by generalized cross-validation or exact leave-one-out error (closed form from one SVD, unpenalised intercept); a float `ridge` (default `1e-6`) behaves exactly as before. Over 200 replications at n = 500 the old harness recipe (unit-bandwidth RFF, `ridge=1e-2`, no linear part) gave Coverage95 0.785 / bias +0.008 on CCDDHNR-2018 and 0.820 / +0.060 on the cubic design; the new defaults give 0.955 / +0.004 and 0.900 / +0.016, and `polynomial_degree=3` gives 0.945 / -0.002 on the cubic design (plan item B5).
- `losses.create_flow_model(bound=...)` sets the NSF spline tail bound (zuko fixes it at 5), and `losses.recommended_tail_bound(y_standardised)` derives it from the training target (data range with 25% head-room, clipped to [5, 25]). `NormalizingFlowLoss`'s out-of-range warning reports the actual bound. New "Training recipe for NLL and calibration" section in `docs/losses/nflows.md` (validation early stopping, derived bound, 16 bins): test NLL 1.272 -> 1.201 (skewed), 1.935 -> 1.852 (Student-t 3 df), 6.144 -> 5.417 (`load_diabetes`) with equal or better 90% interval scores, versus the fixed 60-epoch recipe of the harness `pzflow_parity` row (plan item B4). Library defaults (`bins=8`, bound 5) are unchanged.
- `test_time.select_high_confidence(scores=...)`: optional per-row ranking score (default: maximum probability).
- `torchregress.models`: `TabularMLP` (periodic numeric embeddings, SiLU blocks, dropout), `TabularPreprocessor` (median/IQR scaling, smooth clipping, NaN imputation with missing indicators), `fit_tabular` / `fit_tabular_ensemble` (AdamW, one-cycle schedule, early stopping with restore-best-weights, target standardisation) and `TabularFit`. Works with any loss, including `GaussianNLLLoss` (`2 * D` outputs) and `MultiQuantileLoss`. Docs: `docs/methods/tabular_mlp.md`, `docs/api/models.md`. `models` is a new lazy top-level submodule (plan item B2).
- `torchregress.estimators` (experimental, may change in 0.4): model-agnostic UQ wrappers. `ConformalRegressor(base, method="split" | "normalized" | "cqr" | "cv+" | "jackknife+", alpha, n_folds, prefit)` with `fit` / `predict` / `predict_interval(X, alpha, test_weights)` puts `SplitConformal`, `CQR` or `CVPlus` intervals on any scikit-learn or LightGBM model, a quantile pair/triple, a torch module with a training callable, or a fitted `TabularFit`; NumPy in gives NumPy out and tensors give tensors. `CalibratedRegressor(base, method="vts" | "isotonic+vts")` fits `VarianceTemperatureScaler` (and `IsotonicMeanCalibrator`) on a held-out split of any Gaussian-output base and offers `predict_dist` / `predict_interval`, optionally with conformal widths. Tests check parity with direct use of the conformal classes and with MAPIE `SplitConformalRegressor` / `ConformalizedQuantileRegressor` (prefit) to 1e-6. Docs: `docs/methods/estimators.md`, `docs/api/estimators.md`. `estimators` is a new lazy top-level submodule (plan item B1).
- `estimators.calibrated_deep_ensemble(X, y, n_members, val_fraction, loss, alpha, conformal, seed, **fit_kwargs)`: Gaussian `TabularMLP` ensemble via `fit_tabular_ensemble` with mixture moments (mean member variance plus variance of member means), a variance temperature fitted on a held-out carve and optional normalized split-conformal intervals; returns a `CalibratedRegressor` (plan item B3). Experimental, may change in 0.4.

- Examples for the 0.3.0 APIs: `tabular_mlp_tutorial.py` (`TabularMLP`, `fit_tabular`, `TabularPreprocessor` with NaNs), `calibrated_regressor_comparison.py` (`CalibratedRegressor`, `calibrated_deep_ensemble`, `ConformalRegressor`), `nsf_tail_bound_comparison.py` (`recommended_tail_bound` vs the fixed NSF bound on Student-t noise) and `orthogonal_inference_rff_demo.py` (random Fourier nuisances, median bandwidth, `ridge="gcv"`), each under 15 s on 2 CPU cores and smoke-tested.

### Changed

- Declared public (added to `__all__`; they were already importable):
  `CQR`, `CTI`, `MultivariateScoreConformal`,
  `NonExchangeableConformalRegressor` and `BaseEIVLoss` in
  `torchregress.losses`, and `SelfAgreementTrainer` (alias of
  `TeacherStudentTrainer`) in `torchregress.semi_supervised`. Listed in
  `docs/api/losses.md`, `docs/api/conformal.md` and
  `docs/api/semi_supervised.md`.
- `MixtureDensityLoss(covariance_type="full")` now reads its lower-triangular
  factor as the Cholesky factor of the **precision** (`full_parameterization="precision"`,
  new default, as in sbi's MDN): the log-density is linear in the factor, with no
  triangular solve. The covariance form (`full_parameterization="covariance"`, the
  previous behaviour) did not fit multi-target data: on the 16-target scm20d
  benchmark, train / test NLL 0.42 / 3.32 vs -3.45 / 0.31 with the precision form
  (sbi's MDN: 0.04). The output layout is unchanged. `predict_mean_std` and
  `predict_interval` now support full covariance (per-dimension marginals).
  The precision form is not better everywhere: in harness run #6
  (`density_parity`, test NLL) it improves mt_scm20d 3.11 → 0.33 and mt_jura
  2.53 → 1.95 but is worse on the 2-target energy_efficiency (-1.32 → -0.76)
  and mt_enb (-1.18 → -0.85). `docs/losses/mdn.md` now explains both
  parameterisations, recommends comparing `full_parameterization="covariance"`
  on validation NLL for low-dimensional targets, and warns that the extracted
  precision factor `T` is not a covariance square root (use `.sample()`).

- `quantiles_to_density_grid` (and `PredictiveBatch.with_density` for quantile
  batches) keeps the tail mass: `tau_0` below the first quantile and
  `1 - tau_K` above the last are spread uniformly over the grid margins
  instead of being dropped and renormalised. The grid CDF now equals `tau_k`
  at every knot; for levels 0.05/0.95 a 90% interval read off the grid covers
  0.900 of Gaussian draws instead of 0.854 (PRD-001; supersedes TR-COR-02).
- `docs/losses/sls.md`: new section measuring the width of SLS bounding-box intervals against `GaussianNLL` / `MultivariateGaussian` on the three harness multivariate designs (plan item B7). The 1.2-1.3x width gap at nominal level shrinks to 1.04-1.11x at equal joint coverage; raw `SLSLoss` thresholds cover only 0.45-0.56 of held-out targets (0.91 in-sample), so the coverage guarantee needs `SLSConformal`. No library default changed: warmup, window, flow size and boundary-sample count do not reduce width at equal coverage on all designs.
- 28 plumbing helpers are no longer re-exported from `torchregress.utils` (and
  dropped from its `__all__`); they remain importable from their submodules, for
  example `from torchregress.utils.tensor_ops import convert_to_tensor`.
  `distributions`: `normal_cdf`. `gaussian_output`: `parse_heteroscedastic_output`,
  `low_rank_output_dim`, `split_low_rank_gaussian_output`. `numpy_stats`:
  `subsample_rows`, `winsorize`. `ordinal`: `labels_to_levels`,
  `normalize_class_probs`, `class_probs_to_levels`. `pytorch_compat`: `get_device`.
  `quantile`: `quantile_loss`, `multi_quantile_loss`. `tensor_ops`: `apply_mask`,
  `convert_to_tensor`, `ensure_batch_dim`, `prepare_cross_covariance`,
  `prepare_model_input_for_gradients`, `compute_model_gradients`,
  `calculate_gaussian_nll`, `calculate_propagated_variance`. `validation`:
  `validate_reduction`, `validate_range`, `validate_quantile`, `validate_weights`,
  `validate_metric_inputs`, `validate_sample_weight`, `check_tensor`. `security`:
  `validate_url`. `parse_heteroscedastic_output`, `low_rank_output_dim` and
  `split_low_rank_gaussian_output` stay public in `torchregress.ensemble` /
  `torchregress.losses`.
- Dependency floors raised to the newest releases resolvable from conda-forge:
  `torch>=2.13`, `numpy>=2.5`, `scipy>=1.18`, `torchmetrics>=1.9`; extras
  `matplotlib>=3.11`, `zuko>=1.6`, `scikit-learn>=1.9`, `pandas>=3.0`,
  `polars>=1.43`, `pyarrow>=25.0`, `pytest>=9.1`. Pre-commit hooks: ruff
  v0.16.10, pre-commit-hooks v6.0.0. Tested on torch 2.14.1 / numpy 2.5.3 /
  scipy 1.18.1 (PyPI) and the pixi lock (conda-forge torch 2.13.0).

### Removed
- The `torchregress.metrics.calibration` shim module. Its 7 names
  (`ExpectedCalibrationError`, `MarginalCalibrationError`, `bias`,
  `calibration_metrics_report`, `calibration_score`,
  `expected_calibration_error`, `marginal_calibration_error`) stay exported
  from both `torchregress.metrics` and `torchregress.calibration`: replace
  `from torchregress.metrics.calibration import X` with
  `from torchregress.metrics import X` or `from torchregress.calibration import X`
  (the implementation lives in `torchregress.calibration.metrics`).

### Fixed
- `InverseGaussianLoss` and `GammaLoss` (and `TweedieLoss` with `p >= 2`) now
  raise `ValueError` ("... requires strictly positive targets") when any
  unmasked target is `<= 0`. Both distributions have support `y > 0` and their
  deviances are undefined at `y = 0`; the `eps` guards silently turned a zero
  target into a large finite penalty (about 5e7 per entry for the Inverse
  Gaussian, about 17 for the Gamma at `mu = 1`) that dominated training.
  Masked-out entries are not checked. Targets are not shifted or clipped.
- `LocalConformal`, `LocalConformalMAD` and `DensityConformal` built dense
  (n_test x n_cal) kernel matrices with several temporaries alive at once, so
  memory grew with the product of the two sizes: at ~2x10^4 x 1.5x10^4 rows the
  harness `conformal/zurich_delays` job was killed by a 32 GB limit. Kernel
  weights and the weighted-quantile search now run in test-row blocks
  (O(n_cal) memory per block); results are identical.
- `CVPlus` / `JackknifePlus` materialised and fully sorted two
  (n_train x n_test) candidate tensors (CV+ uses every training row); the
  order statistics now come from `torch.kthvalue` over test-row blocks, with
  identical endpoints.
- `metrics.ood` kernel density scores and `NeighborhoodCovariancePseudoLabeler`
  (which built an (n_query, n_ref, D) difference tensor) now work in query-row
  blocks; results are identical.
- `algorithms.WarmupMCTrainer` iterated a `DataLoader` over a `TensorDataset`
  (one Python `__getitem__` per row per epoch); it now shuffles and slices on
  the device, as `LatentNN` does.
- `algorithms.LatentNN` scaled quadratically with the number of rows: the per-row
  latent inputs were one dense `nn.Parameter` under `torch.optim.Adam`, so every
  mini-batch step updated all N x D values and moments (O(N^2 D / B) per epoch;
  8x the rows took 36x longer, and the harness `folktables_eiv` job with 1.2M rows
  ran for 2.5 days without finishing). Latents now use a lazy, row-sparse Adam
  (only the batch rows' values and moments move, per-row bias correction), batches
  are drawn on the device instead of through a `DataLoader`, and Monte Carlo
  `predict(sigma_x=...)` runs in row chunks. Training is linear in N; full-batch
  training is unchanged (identical to dense Adam). Mini-batch results change:
  rows outside the batch no longer drift on stale momentum.
- `fit_tabular` / `TabularFit.predict`: `GaussianNLLLoss(log_variance=False)` heads are mapped back to the original scale with a new `"variance"` layout (`var * sigma^2`) instead of being treated as a location output; `standardize_target=False` keeps the Gaussian layout, so `calibrated_deep_ensemble(..., standardize_target=False)` works (audit C2-003, C2-006).
- `ConformalRegressor`, `CalibratedRegressor` and `calibrated_deep_ensemble` raise `ValueError` for NaN or infinite targets instead of returning NaN intervals or a temperature fitted on a subset (audit C2-004).
- `TabularPreprocessor`: the smooth clip no longer overflows for huge values (mapped to 0 above 1e154) or turns infinite inputs into NaN (audit C2-002).
- `inference.median_heuristic_bandwidth` is exact for data far from the origin and rejects non-finite input; `test_time.select_high_confidence(scores=)` ranks NaN scores lowest (audit C2-001, C2-005).
- `test_time.ShiftFactoredPredictiveTransport`: the confident-row selection (`top_fraction`, default 0.5) now ranks rows on the unrenormalised in-grid peak probability (maximum bin probability times the predictive mass inside the support grid) instead of the renormalised maximum. Renormalisation inflated the peak of predictives cut by the grid edge, so on fine grids the selection favoured them and the EM prior mean overshot a label shift by up to 0.32 |shift| at 256 bins (0.14 at 64); it is now below 0.07 |shift| at 16, 64 and 256 bins for shifts of +/-0.8. Selected rows, and therefore `target_prior` and the adapted predictive, change for a given input (plan item B6).
- `test_time.ShiftFactoredPredictiveTransport` with a Gaussian predictive: the prior correction is applied to the native mean / std as a moment change (transported minus untransported binned moments, weighted by the row's in-grid predictive mass) instead of returning the moments of the transported grid. Those added the discretisation and the truncation at the grid edge whenever `transport_applied` was true, so a near-identity prior moved the predictive (up to 3.7 sigma for edge rows) and target predictives beyond the source label range collapsed onto the edge bin: on a 2.5 SD label shift the target NLL went from 0.19 (untransported) to 7-4300 depending on `n_support`, now 0.24-0.26 (0.19-0.24 without uncertainty inflation); on a 0.8 SD shift without inflation 0.029 -> 0.046 before, 0.019 now (16 bins). New metadata `prior_mass_outside_source_range` and a `UserWarning` when the raw EM prior puts more than 0.2 of its mass on the support bins outside the source label range (label-shift support violation or unreliable EM). The docs page now warns that the stabilised prior's shrink weight scales as 1/`n_support` (2% of the EM correction at the default 256 bins on a calibrated Gaussian predictive) and that uncertainty inflation widens the predictive under label shift (harness finding 8 follow-up).
- `inference.orthogonal_partially_linear`: both nuisance regressions (`E[x|z]`, `E[y|z]`) now share one cross-fitting split. Independent splits biased `theta` (-0.026, about 7.7 standard errors, over 200 replications of the DoubleML CCDDHNR-2018 design at n = 500); found by the harness `orthogonal_inference` suite against DoubleML on the same nuisance basis. Point estimates for a given `seed` change.
- **0.3.0 release audit: 61 defects fixed**, each with a regression test in
  `tests/audit/` (full list with severities: `docs/reports/audit_0.3.0.md`).
  Results that change for existing code:
  - *Conformal prediction.* Thresholds are `+inf` (infinite intervals) when
    `ceil((n+1)(1-alpha)) > n`, per Mondrian group, or when the weighted mass
    cannot reach `1-alpha`; they used to fall back to the largest score and
    under-cover at small `n`. Weighted conformal follows Tibshirani et al.
    (2019): only relative weights matter, the test point defaults to the mean
    calibration weight, and a new `test_weights=` argument gives per-point
    thresholds. CV+/Jackknife+ use the lower rank `floor(alpha (n+1))`.
    `DensityConformal` scores use the density at `y_pred` in both phases.
    Negative Mondrian group ids work; R2C, CTI, DCP and `SLSConformal` honour
    `groups=`. `SemiConformalCalibrator` computes in float64.
  - *Losses.* `EvidentialRegressionLoss` uses the NIG predictive
    (`Omega = 2 beta (1 + nu)`, Amini et al. 2020, Eq. 8). Skew-t NLL values
    change (incomplete-beta bug). Skew-normal, censored/AFT, zero-inflated
    Poisson and GEV are exact in the tails instead of saturating.
    `BetaNLLLoss` and `CVaRLoss` handle 1-D `[B]` inputs. Weighted `'mean'`
    is normalised by the sum of weights in the flow, multi-expectile and
    imbalanced losses (FocalR, BalancedMSE, BinReweightedMSE,
    DensityWeighted, LDS, PropensityWeighted), and `BaseLoss` accepts `[B, D]`
    masks with `[B]` weights. `ExpectileCrossoverLoss` raises on
    non-ascending levels. EIV losses propagate gradients through the
    Jacobian; latent-marginalisation and input-noise losses now marginalise;
    `SLSLoss.forward` no longer mutates state (new `evaluate_frontier`).
  - *Metrics.* `distribution_metrics_report["crps"]` is exact (was 3-4% low).
    Quantile PIT randomises out-of-range targets (seedable `generator=`).
    MedAE/MAD/NMAD use the true median and per-output averaging (sklearn);
    trimmed MSE matches `scipy.stats.trim_mean`. `VarioScore.higher_is_better`
    is `True`. Absolute variance floors and covariance jitter became
    `min_variance=` / relative `jitter=` arguments.
  - *Calibration.* `VarianceTemperatureScaler` has no hidden `[0.05, 20]`
    clamp (`temperature_bounds=` restores it) and returns the closed-form MLE
    by default. `IsotonicMeanCalibrator` is true isotonic regression.
  - *Inference and causal.* `ppi_quantile_ci` inverts the rectified CDF
    (Angelopoulos et al. 2023); the old estimator was inconsistent. PPI and
    DR estimators keep float64; the PPI bootstrap no longer allocates an
    `[n_boot, N]` matrix. DR `fold_bootstrap` standard errors are correct
    (were 0.56x at two folds); trimming every unit raises.
  - *Ensembles.* Predicted variances use the `GaussianNLLLoss` training range
    `[1e-6, e^30]` (was `[e^-8, e^6]`); `predict` runs in eval mode and
    restores the previous modes; `base_seed` leaves the global RNG alone.
    `bars_to_density_grid` puts no mass outside the bin edges.
  - *Semi-supervised.* The documented trust-weight options (`tau`,
    `weight_power`, `hard_weight_threshold`, `batch_relative_mode`,
    `batch_trust_top_k`) take effect; `TeacherStudentTrainer(tau=)` defaults
    to 0.2, the value the code always used. Unknown options raise.
- `test_time.ShiftFactoredPredictiveTransport.ppi_target_ci` keeps float64 inputs.
- **Audit batches 4–5** (`algorithms`, `test_time`, `utils`, `prediction`,
  `comparison`, `viz`): 37 more defects fixed (one documented, decision
  pending), tests in `tests/audit/test_audit_batch4.py`
  and `test_audit_batch5.py`.
  - *IRLS* weights are `w(r/sigma)` times the initial precision; they used to
    compound over iterations (`w^n_iter`). `variance_type="robust"` takes the
    MAD over samples (it was zero for `(N, 1)` targets). Concatenated
    `[mean, log_sigma]` outputs work with the default config.
  - *SIMEX* accepts float64, is scale-equivariant (no absolute jitter), and
    `predict` averages independent remeasurements. *Regression calibration*
    honours `posterior(sigma_u=)` and uses relative eigenvalue floors.
  - *Weighted / OT conformal and transport conformal* return infinite
    intervals when the finite-sample guarantee needs them, and the transport
    threshold is the exact order statistic (it was one too high).
  - `DomainClassifierRatioEstimator` corrects for unequal pool sizes;
    `DelayedLabelResidualAdapter` no longer deflates the first batch;
    `IVON.state_dict()` stores the step count; `HeteroscedasticLaplaceRegressor`
    accepts a plain linear head and `n_samples=1`; `BayesianLinearHead`
    honours `generator=`; transport, label-shift and pseudo-label helpers keep
    float64.
  - `comparison.compute_point_metrics` no longer broadcasts `[N, 1]` against
    `[N]` (N×N errors) and averages R² per output (scikit-learn).
  - `masked_mean`/`masked_sum` ignore NaN at masked positions; Box-Cox and
    Yeo-Johnson are accurate for small lambda; `normal_cdf` is accurate in the
    lower tail; validators reject NaN; `quantiles_to_density_grid` sorts
    crossing quantiles (its truncation to `[q_0, q_K]` is now documented);
    numeric-coded nominal OpenML columns load.
  - Viz: residual histogram and QQ plot handle `[N, 1]` predictions, the PIT
    histogram spans [0, 1], the Qini area is finite, RMSCE ignores empty bins,
    `plot_performance_comparison` knows more lower-is-better metrics, and
    plots that create their own figure close it.
- Found by the harness after the audit (tests in
  `tests/audit/test_audit_postharness.py`):
  - `SkewTLoss` / `skew_t_nll`: the gradient with respect to the skewness was
    exactly zero at `alpha = 0`, so heads initialised there never learned
    skew. The Student-t CDF term is now smooth at 0 and log-space in the
    tails; values are unchanged (match scipy).
  - `ShiftFactoredPredictiveTransport`: the source prior is the mean source
    predictive distribution on the support grid (it was an eps-clamped label
    histogram), and support-grid EM stops on a log-likelihood plateau. EM no
    longer collapses onto empty margin bins (prior TV ~1 with no shift) and
    prior transport is applied under label shift. `estimate_target_prior_em`
    gives classes with no source mass a target prior of 0; new
    `LabelShiftEMConfig.loglik_tol` (default off).
  - Docs: EM label-shift estimation needs calibrated source posteriors (BBSE
    does not).
- Metrics return float64 for float64 inputs (18 metrics used to return
  float32), and functional metric wrappers move their internal torchmetrics
  state to the input device. Calibration-error histograms no longer use
  `torch.histogram`, which has no CUDA kernel.
- `import torchregress.test_time` works without scikit-learn (only the default
  classifier of `WeightedConformalRegressionAdapter` needs it).
- Examples: every script runs against the current API; external comparisons
  use MAPIE 1.x, torchcp 1.2 and scikit-learn's `TweedieRegressor`; the
  Tweedie examples no longer apply `exp` twice.
- `CORALLoss` no longer overwrites the `CumulativeLinkLoss` docstring: it is
  now a thin subclass of `CumulativeLinkLoss` with its own docstring (same
  computation, same `"coral"` registry key).
- `torchregress.method_catalog` declares an explicit `__all__` (its 4
  dataclasses, `CapabilityValue` and 5 functions), so `import *` no longer
  re-exports `Any`, `Dict`, `dataclass` and the other typing imports.
- Docs: removed names that do not exist (`PackedEnsembleRegressor`,
  `MCDropoutModel`, `BayesianModelAveraging`, `mse`, `mean_absolute_percentage_error`,
  `conformal_loss`, `create_eiv_loss`, ...) and corrected calls the functions
  do not accept (`mask=`/`weights=` on point metrics, which take `sample_weight`;
  `AsymmetricLeastSquaresLoss(tau=)`, `create_grid_figure(n_cols=)`,
  `plot_pit_histogram(bins=)`, `prediction_interval_coverage(confidence=)`).
  `plot_target_density_error_overlap` is now shown as `(y_true, y_pred)`.
- `highest_posterior_density_coverage`: the docstring and the metrics guide now
  state that `alpha` is the nominal HPD mass, not the miscoverage (no
  behaviour change).

### Packaging and CI
- SPDX licence metadata (`setuptools>=77`), project URLs, typed classifier;
  the sdist ships the test suite and CHANGELOG.
- CI `package` job and release `install-smoke` matrix (Linux/macOS, Python
  3.12–3.14): build, check contents (`scripts/release/check_dist.py`),
  `twine check --strict`, install with core dependencies only and import every
  submodule (`scripts/release/smoke_install.py`).
- `docs.yml` publishes the documentation to GitHub Pages.
- Local CUDA testing: `cuda` marker, CPU-vs-device parity suite for 77 losses
  and 94 metrics (`tests/test_device_parity.py`), `pixi run test-cuda`
  writing `reports/cuda/<date>_<sha>.txt`.

### Tests
- `tests/metrics/test_reference_parity.py` checks all 97 `metrics` exports
  against scoringrules, properscoring, scipy, scikit-learn or closed forms
  (14 have no reference and say why); `tests/metrics/test_scoring_properties.py`
  adds Hypothesis invariants (CRPS non-negativity and equivariance,
  propriety, pinball monotonicity). `scoringrules`, `properscoring` and
  `hypothesis` join the `test` extra.

### Added
- `losses.FaithfulGaussianLoss`: `mean_weight` accepts a per-output vector (length `D`, validated finite and non-negative), and a new `mean_loss="huber"` option (with `huber_delta`) bounds the pull of outlying targets on the mean. Defaults unchanged. `mean_weight` is now a registered buffer.
- `utils.BSplineDensityBasis`: unit-integral (M-spline) B-spline basis for simplex-parameterised 1D densities — exact bin integrals, cumulative moments and `E|U - x|` via piecewise Gauss–Legendre.
- `losses.DiscreteWasserstein1Loss` / `discrete_wasserstein1`: 1-Wasserstein between mass vectors on a shared 1D grid (mass or point targets).
- `losses.RankNContrastLoss` / `rank_n_contrast_loss`: Rank-N-Contrast (Zha et al. 2023) with tie-aware rank denominators, mask/weights support.

## [0.2.0] - 2026-08-27

### Fixed
- `BetaNLLLoss` preserves `[B,D]` elementwise before `_reduce` so partial masks `[[True,False]]` no longer discard whole rows (NEW-HIGH-02)
- `PoissonLikelihoodRatioLoss` clamps `exp(y_pred.clamp(max=30))` to avoid `inf` for `y_pred~100` (NEW-HIGH-04)
- `GEV` `gev_nll_elementwise` masks `1/xi` and `pow(-1/xi)` via `use_gev` so `xi→0` does not overflow before `where` (NEW-HIGH-03)
- `Tweedie p=1` Poisson term uses `ratio.clamp(min=eps)` not `log(+eps)` bias (NEW-MED-03)
- `prediction.quantiles_to_density_grid` forces `float32` levels for int quantiles, `n_support>=2` and `isfinite` guards (NEW-LOW-01/05)
- `losses/families.py` adds `unconstrained_inputs` flag (default `True`) to avoid `softplus(softplus(x))` (NEW-MED-01, pattern shown for SkewNormal/SkewT)
- `losses/conformal.py` unifies `_weighted_conformal_threshold` → `_weighted_quantile` augmented `+w_{n+1}=1` (NEW-HIGH-01) and CV+/Jackknife+ docs correct `>=1-2alpha` (NEW-HIGH-05)
- `ensemble/swag.py` skips BatchNorm `running_*` buffers in posterior (NEW-HIGH-06)
- `algorithms/simex.py` validates `sigma_u` PSD via cholesky, warns if `|w|>5` (NEW-HIGH-07)
- `algorithms/tictac.py` clamps `log_k` to `[-6,6]` and warns if Hessian `>50M` elems (~200MB) (NEW-HIGH-08)
- `algorithms/adaptive_prior_vi.py` `VIDSRegressor` KL and NLL both `mean()` so KL not dominated by `P` (NEW-HIGH-09)
- `losses/__init__.py` adds explicit `__all__` (139 symbols) for `audit_api_coverage.py` soundness (TR-API-01 latent)

### Changed
- `BetaNLLLoss` numerics: previously `sum(dim=-1)` then `mean` over `B`; now `mean` over `B*D` elementwise (breaking for `D>1`, semver MINOR, documented)
- `README` badge `python 3.12 | 3.13 | 3.14 | 3.15` now matches `pyproject.toml:14 requires-python <3.16` (NEW-LOW-09)

### Added
- `CHANGELOG.md` (Keep a Changelog) and release-script `prepare_release.sh` now enforces bump

## [0.1.0] - 2026-08-26

- Initial PyPI release candidate (unreleased). Pre-1.0 blockers TR-COR-01…09 (all fixed in `6ce4b9e`).
- Features: 19 loss families, `PredictiveBatch`, `torchmetrics` metrics, conformal (split/CQR/CTI/weighted/Mondrian/CV+), `SemiConformalCalibrator`, ensembles (DeepEnsemble/BatchEnsemble/SWAG/Laplace/BNN/MC-Dropout), algorithms (IRLS/SIMEX/RC/LatentNN/TICTAC/VIDS), causal `dr_*`, PPI, test-time (BLR/OT/COSA/subspace/transport).

[Unreleased]: https://github.com/astroai/torchregress/compare/v0.7.1...HEAD
[0.7.1]: https://github.com/astroai/torchregress/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/astroai/torchregress/compare/v0.5.0...v0.7.0
[0.5.0]: https://github.com/astroai/torchregress/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/astroai/torchregress/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/astroai/torchregress/compare/v0.3.0b1...v0.3.0
[0.3.0b1]: https://github.com/astroai/torchregress/compare/v0.2.0...v0.3.0b1
[0.2.0]: https://github.com/astroai/torchregress/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/astroai/torchregress/releases/tag/v0.1.0
