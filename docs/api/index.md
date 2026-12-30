---
icon: lucide/book-open
---

# API reference

One entry per public name: its signature, what it computes, its arguments and an example that the tests run. The definitions are collected in [Math](../math/index.md).

Two names in the signatures say what you can pass:

- `ArrayLike`: a tensor, a NumPy array, a list, a number, or a pandas or polars column or frame. Results are tensors on the device of the prediction.
- `Distribution`: any [`torch.distributions`](https://pytorch.org/docs/stable/distributions.html) object, such as what `loss.distribution(...)` or an operator returns.

| Package | What it holds | Names |
|:--|:--|--:|
| :lucide-waves: [Losses](losses.md) | Losses to predict a value, quantiles, a distribution, a region or a likelihood ratio. | 37 |
| :lucide-chart-area: [Distributions](distributions.md) | Predictive distributions, and the operators that combine them. | 26 |
| :lucide-ruler: [Metrics](metrics.md) | Scores for regression: point predictions, intervals and predictive distributions. | 38 |
| :lucide-brackets: [Conformal prediction](conformal.md) | Conformal prediction: sets with a guaranteed coverage, for any model. | 6 |
| :lucide-gauge: [Calibration](calibration.md) | Post-hoc calibration of predictive distributions. | 5 |
| :lucide-layers: [Ensembles](ensemble.md) | Posteriors over the weights of a network, layers that hold several members, and mixture weights. | 7 |
| :lucide-chart-scatter: [Several targets](joint.md) | Joint predictions of several targets: dependence, recalibration and conformal regions. | 25 |
| :lucide-sigma: [Inference](inference.md) | Estimates of a parameter with their uncertainty. | 20 |
| :lucide-cog: [Algorithms](algorithms.md) | Algorithms around a fit: robust reweighting, noisy inputs, and many small problems at once. | 12 |
| :lucide-radar: [Shift](test_time.md) | Shifts between training and use: of the labels, of the inputs, and drifts over time. | 3 |
| :lucide-network: [Models](models.md) | Networks for the losses that need more than a linear output layer. | 6 |
| :lucide-box: [Estimators](estimators.md) | Conformal prediction for models with the interface of scikit-learn. | 1 |
| :lucide-chart-line: [Plots](viz.md) | Plots of predictive distributions (needs matplotlib: ``torchregress[viz]``). | 6 |
| :lucide-wrench: [Utilities](utils.md) | Bases for densities and features on an interval. | 2 |
| :lucide-flask-conical: [Experimental](experimental.md) | Research-track methods: useful, tested, but their API and defaults may change. | 10 |

The names of a first model are at the top level too: [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss], [`cdf`][torchregress.distributions.cdf], [`interval`][torchregress.distributions.interval], [`quantile`][torchregress.distributions.quantile], [`mixture`][torchregress.distributions.mixture], [`nll`][torchregress.metrics.nll], [`crps`][torchregress.metrics.crps], [`coverage`][torchregress.metrics.coverage], [`interval_score`][torchregress.metrics.interval_score], [`rmse`][torchregress.metrics.rmse], [`SplitConformal`][torchregress.conformal.SplitConformal], [`CQR`][torchregress.conformal.CQR], [`ConformalRegressor`][torchregress.estimators.ConformalRegressor], [`JointRegressor`][torchregress.joint.JointRegressor].

Before 1.0, a minor release can still rename or remove things. The names in the [quick start](../getting-started/quickstart.md) and the [guides](../guide/index.md) are the ones meant to stay.
