---
icon: lucide/arrow-right-left
---

# Coming from other libraries

The [Cookbook](../cookbook.md) has the same tasks in both, side by side. This page lists the names,
and what trips people up.

## scikit-learn

!!! warning "The arguments of a metric are swapped"
    `rmse(y_pred, y_true)` here, `root_mean_squared_error(y_true, y_pred)` there. For `r2` the order
    changes the number, and neither library can notice.

| scikit-learn | torchregress |
|:--|:--|
| `mean_squared_error(y, p)`, `root_mean_squared_error` | [`mse(p, y)`][torchregress.metrics.mse], [`rmse`][torchregress.metrics.rmse] |
| `mean_absolute_error(y, p)`, `r2_score` | [`mae(p, y)`][torchregress.metrics.mae], [`r2`][torchregress.metrics.r2] |
| `mean_pinball_loss(y, q, alpha=a)` | [`pinball(QuantileDistribution(levels, q), y)`][torchregress.metrics.pinball], over several levels |
| `sample_weight=` | `weights=`; also `mask=` for missing targets |
| `MLPRegressor().fit(X, y).predict(X)` | [`JointRegressor().fit(X, y).predict(X)`][torchregress.joint.JointRegressor], a distribution per row |
| `HuberRegressor` | [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss] in your training loop |
| `GradientBoostingRegressor(loss="quantile")`, one model per level | [`MultiQuantileLoss(levels)`][torchregress.losses.MultiQuantileLoss], one network for all |
| `GaussianProcessRegressor.predict(X, return_std=True)` | [`JointRegressor("gp").fit(X, y).predict(X)`][torchregress.joint.JointRegressor], for one target or several |
| `TransformedTargetRegressor` | train on `t.inv(y)`, predict with [`propagate(t, pred)`][torchregress.distributions.propagate] |
| `IsotonicRegression` on held-out rows | [`IsotonicMeanCalibrator`][torchregress.calibration.IsotonicMeanCalibrator] |
| a fitted estimator, plus intervals | [`ConformalRegressor(model)`][torchregress.estimators.ConformalRegressor]: arrays in, intervals out |
| `make_pipeline`, `cross_val_score`, `GridSearchCV` | the same: they take `JointRegressor` and `ConformalRegressor` ([recipe](../cookbook.md#a-table-with-gaps-and-text-in-scikit-learn)) |

Apart from `JointRegressor` there is no trainer: a model is an `nn.Module` and the loop is yours.
Results are tensors; `float(...)` gives the number.

## MAPIE

MAPIE wraps an estimator. The conformal predictors here take predictions, from any model, and return
predictions; `ConformalRegressor` is the wrapper.

| MAPIE 1.x | torchregress |
|:--|:--|
| `confidence_level=0.9` | `alpha=0.1`, the share that may be missed |
| `conformalize(X_cal, y_cal)` | `fit(pred_cal, y_cal)` |
| `predict_interval(X)`, with intervals `[n, 2, k]` | `interval(cp(pred))`, a pair `(low, high)` shaped like the target |
| `SplitConformalRegressor(model)` | [`ConformalRegressor(model)`][torchregress.estimators.ConformalRegressor], or [`SplitConformal()`][torchregress.conformal.SplitConformal] on predictions |
| `conformity_score="residual_normalized"` | `SplitConformal()` on a mean and a spread, such as `Normal(mu, sigma)` |
| `ConformalizedQuantileRegressor([lo, hi, median])` | `ConformalRegressor([lo, hi], CQR())`, or [`CQR()`][torchregress.conformal.CQR] on quantiles |
| `CrossConformalRegressor(model, method="plus")` | `ConformalRegressor(model, cv=5)` ([`CVPlus`][torchregress.conformal.CVPlus]) |
| `TimeSeriesRegressor(model, method="aci")`, `adapt_conformal_inference(X, y, gamma)` | `ConformalRegressor(model)`, `update(X, y)`; or `cp.update(pred, y)` ([a stream](../guide/shift.md#intervals-for-a-stream)) |
| `regression_coverage_score`, `regression_mean_width_score`, `regression_mwi_score` | [`coverage`][torchregress.metrics.coverage], [`interval_width`][torchregress.metrics.interval_width], [`interval_score`][torchregress.metrics.interval_score] |

Both use the same finite-sample quantile ([C1](../math/conformal.md#eq-conformal-quantile)), so equal
scores give equal intervals ([parity](../benchmarks/parity.md)). Groups, weights for shifted inputs,
local intervals and [regions for several targets](../guide/several-targets.md) are only here.

## torchmetrics

The order of the arguments is the same, prediction first. Metrics here are functions without a state:

| torchmetrics | torchregress |
|:--|:--|
| `MeanSquaredError(squared=False)`, `MeanAbsoluteError()`, `R2Score()` | [`rmse`][torchregress.metrics.rmse], [`mae`][torchregress.metrics.mae], [`r2`][torchregress.metrics.r2] |
| `ContinuousRankedProbabilityScore()` on draws `[n, S]` | [`crps(Empirical(draws), y)`][torchregress.metrics.crps] on draws `[S, n]`, or `crps` of any distribution, from its CDF instead of draws |
| `update` and `compute` over batches | `metric(..., reduction="none")` into a `torchmetrics.MeanMetric`, which also syncs across processes |
