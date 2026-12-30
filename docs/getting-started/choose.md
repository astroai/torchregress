---
icon: lucide/compass
---

# Choose a method

Start from the problem. Each row names a first choice that is cheap and hard to get wrong; the page
beside it has the alternatives.

## What do you need?

| You need | Start with | Guide |
|:--|:--|:--|
| A model for a table, with no network of your own | [`JointRegressor`][torchregress.joint.JointRegressor], for one target or several | [Quick start](quickstart.md#or-in-one-call) |
| A good point prediction | [`WeightedMSELoss`][torchregress.losses.WeightedMSELoss] | [In practice](../guide/practice.md) |
| A spread that varies with the input | [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss] | [Distributions](../guide/distributions.md) |
| A skewed, heavy-tailed or two-peaked prediction | [`DistributionNLLLoss`][torchregress.losses.DistributionNLLLoss] with a family, [`MixtureDensityLoss`][torchregress.losses.MixtureDensityLoss] | [Distributions](../guide/distributions.md) |
| Quantiles, with no family assumed | [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss] | [Quantiles](../guide/quantiles.md) |
| Intervals with a guaranteed coverage | [`SplitConformal`][torchregress.conformal.SplitConformal] on any prediction, [`ConformalRegressor`][torchregress.estimators.ConformalRegressor] around any fitted model | [Intervals](../guide/intervals.md) |
| Predicted spreads that match the errors | [`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler], [`PITCalibrator`][torchregress.calibration.PITCalibrator] | [Calibration](../guide/calibration.md) |
| To know where the model is guessing | a [`mixture`][torchregress.distributions.mixture] of five networks | [Ensembles](../guide/ensembles.md) |
| Several targets together | [`JointRegressor`][torchregress.joint.JointRegressor] | [Several targets](../guide/several-targets.md) |
| A mean or a coefficient, from few labels and many predictions | [`ppi_mean`][torchregress.inference.ppi_mean], [`EstimatingEquationPPI`][torchregress.inference.EstimatingEquationPPI] | [Averages and effects](../guide/inference.md) |
| The parameters of a simulator | [`NormalizingFlowLoss`][torchregress.losses.NormalizingFlowLoss] on simulated pairs | [Parameters of a simulator](../guide/likelihood-free.md) |

## What is wrong with the data?

| The data have | Start with | Guide |
|:--|:--|:--|
| Outliers in the target | [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss] | [Outliers](../guide/robust.md) |
| Error bars on the target | [`convolve`][torchregress.distributions.convolve] the prediction with the error | [Noise](../guide/noise.md) |
| Error bars on the inputs | [`simex`][torchregress.algorithms.simex] | [Noise](../guide/noise.md) |
| Limits: "below 0.1", "still alive" | [`censor`][torchregress.distributions.censor] the prediction | [Special targets](../guide/special-targets.md) |
| Counts, amounts that are often zero, ratings | [`DistributionNLLLoss`][torchregress.losses.DistributionNLLLoss], [`TweedieLoss`][torchregress.losses.TweedieLoss], [`CumulativeLinkLoss`][torchregress.losses.CumulativeLinkLoss] | [Special targets](../guide/special-targets.md) |
| Rare targets that matter | [`DensityWeights`][torchregress.losses.DensityWeights] on any loss | [Rare targets](../guide/imbalanced.md) |
| Several of these at once | the operators, one inside the other: `censor(convolve(p, noise), low=limit)` | [Compose](../guide/compose.md) |
| Missing targets | `mask=` on any loss | [In practice](../guide/practice.md) |
| New inputs that differ from the old | [`DensityRatio`][torchregress.test_time.DensityRatio] | [Data that change](../guide/shift.md) |
| A time series, or labels that keep coming | [`update`][torchregress.conformal.SplitConformal.update] of a conformal predictor, [`BayesianLinearHead`][torchregress.test_time.BayesianLinearHead] | [Data that change](../guide/shift.md) |

## Three rules that save time

1. **Score the distribution, not only its mean.** Report the [CRPS](../math/scores.md) or the
   likelihood beside the RMSE: a better RMSE can hide a worse prediction.
2. **Check calibration on rows that the model has not seen.** If the
   [PIT histogram](../examples/pit-diagnostics.md) is not flat, recalibrate or use conformal
   prediction before you trust an interval.
3. **Move to the heavier method when the simple one fails a check you can name,** and keep the
   simple one as the baseline. The [benchmarks](../benchmarks/index.md) show where it pays.
