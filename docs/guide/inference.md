---
icon: lucide/sigma
---

# Averages and effects

A model is often a means to one number: a mean, a slope, the effect of a treatment. These functions
return that number as a distribution, so `interval(est, alpha=0.1)` is its 90% confidence interval.

| You want | Function |
| --- | --- |
| A mean, from few labels and many predictions | [`ppi_mean`][torchregress.inference.ppi_mean] |
| A quantile, from the same | [`ppi_quantile`][torchregress.inference.ppi_quantile] |
| A histogram or density of the targets | [`DistributionPPI`][torchregress.inference.DistributionPPI] |
| Any parameter defined by an equation, dependent rows | [`EstimatingEquationPPI`][torchregress.inference.EstimatingEquationPPI] |
| The effect of a dose, other variables held fixed | [`partially_linear_effect`][torchregress.inference.partially_linear_effect] |
| The effect of a treatment, for all or for some | [`doubly_robust_scores`][torchregress.inference.doubly_robust_scores] |

## Few labels, many predictions

Averaging the predictions gives a precise answer that is wrong by the bias of the model. Averaging
the few labels gives a right answer that is not precise. Prediction-powered inference takes the
average of the predictions and corrects it with the labelled rows:

```python
import torch
from torchregress.distributions import interval
from torchregress.inference import ppi_mean, ppi_quantile

torch.manual_seed(0)
truth = 1 + torch.randn(10_200)                              # the mean is 1
pred = 0.8 * truth + 0.5 + 0.3 * torch.randn(10_200)         # a biased model
y, pred_lab, pred_new = truth[:200], pred[:200], pred[200:]  # 200 labels

est = ppi_mean(y, pred_lab, pred_new)
error = est.mean - interval(est, alpha=0.05)[0]
print(f"the predictions alone  {pred_new.mean():.2f}")
print(f"the labels alone       {y.mean():.2f} ± {1.96 * y.std() / 200**0.5:.2f}")
print(f"both                   {est.mean:.2f} ± {error:.2f}")

low, high = interval(ppi_quantile(y, pred_lab, pred_new, q=0.9), alpha=0.05)
print(f"the 90% quantile lies between {low:.2f} and {high:.2f} (in truth 2.28)")
```

```text
the predictions alone  1.29
the labels alone       1.02 ± 0.13
both                   0.98 ± 0.05
the 90% quantile lies between 1.99 and 2.39 (in truth 2.28)
```

The labelled rows must be a random part of the same population, and the model must not have been
trained on them. If they were, predict them out of fold, as scikit-learn's `cross_val_predict` does;
[`block_folds`][torchregress.inference.block_folds] keeps dependent rows in one fold. If they were
chosen differently, weight them by one over their probability to be chosen (`labeled_weights`), or by
[`cross_fit_density_ratio`][torchregress.inference.cross_fit_density_ratio].

[Estimate a mean from few labels](../examples/prediction-powered-mean.md) repeats this on patients:

[![Intervals of the mean for 25 draws of 30 labels, and the standard error against the number of labels](../assets/gallery/prediction-powered-mean.png){ width="861" }](../examples/prediction-powered-mean.md)

A parameter that solves an equation, here the slope of a line, needs that equation. Blocks keep
dependent rows together, such as neighbours on the sky or visits of one patient:

```python
from torchregress.inference import EstimatingEquationPPI

x = torch.randn(10_200)
outcome = 1 + 2 * x + torch.randn(10_200)
guess = 1.5 + 1.8 * x + 0.5 * (outcome - 1 - 2 * x)  # a model with the wrong slope
block = torch.arange(10_200) // 20


def line(theta, rows):  # the residual times [1, x]
    design = torch.stack([torch.ones_like(rows["x"]), rows["x"]], dim=-1)
    return (rows["y"] - design @ theta).unsqueeze(-1) * design


ppi = EstimatingEquationPPI(
    line,
    {"x": x[:400], "y": outcome[:400]},  # labelled rows
    {"x": x[:400], "y": guess[:400]},    # the same rows, predicted
    {"x": x[400:], "y": guess[400:]},    # the others, predicted
    labeled_blocks=block[:400],
    unlabeled_blocks=block[400:],
)
fit = ppi.fit(torch.zeros(2))
for name, value, error in zip(["constant", "slope"], fit.theta, fit.se):
    print(f"{name:8} {value:.2f} ± {error:.2f}")
```

```text
constant 1.03 ± 0.04
slope    1.97 ± 0.04
```

For the histogram of the targets, give the predicted histogram of each row. A smooth density takes a
[`BSplineDensityBasis`][torchregress.utils.BSplineDensityBasis] in place of the bins:

```python
from torch.distributions import Normal
from torchregress.inference import DistributionPPI
from torchregress.utils import HistogramBasis

edges = torch.tensor([-10.0, -1.0, 0.0, 1.0, 2.0, 3.0, 10.0])


def shares(pred):  # of each bin, for each row
    return Normal(pred[:, None], 0.4).cdf(edges).diff()


bins = HistogramBasis(edges)
hist = DistributionPPI(bins, y, shares(pred_lab), shares(pred_new)).fit()
names = ["below -1", "-1 to 0", "0 to 1", "1 to 2", "2 to 3", "above 3"]
for name, share, error in zip(names, hist.theta, hist.se):
    print(f"{name:8} {share:5.1%} ± {error:.1%}")
```

```text
below -1  1.6% ± 0.7%
-1 to 0  14.9% ± 2.1%
0 to 1   33.7% ± 3.0%
1 to 2   36.7% ± 3.0%
2 to 3   10.8% ± 1.8%
above 3   2.4% ± 0.7%
```

An estimated share can fall below zero, and a cumulative one can decrease. `hist.constrained()` gives
the nearest valid histogram.

## Effects

Rows with a large dose differ in other ways too. `partially_linear_effect` removes what the other
variables explain of the dose and of the outcome, and regresses what is left:

```python
from torchregress.inference import partially_linear_effect

z = torch.randn(1000, 3)  # what differs between the rows
dose = z[:, 0] ** 2 + z[:, 1] + 0.5 * torch.randn(1000)
outcome = 1.5 * dose + 2 * z[:, 0] ** 2 + torch.randn(1000)

plain = torch.cov(torch.stack([dose, outcome]))[0, 1] / dose.var()
effect = partially_linear_effect(outcome, dose, z)
low, high = interval(effect, alpha=0.05)
print(f"plain slope {plain:.2f}")
print(f"effect {effect.mean:.2f}, 95% between {low:.2f} and {high:.2f} (in truth 1.50)")
```

```text
plain slope 2.68
effect 1.56, 95% between 1.42 and 1.69 (in truth 1.50)
```

By default that is a sum of smooth curves, one of each column of `z`. If the columns act together, as
in `z1 * z2`, or are many for the number of rows, pass a scikit-learn regressor, such as
`model=RandomForestRegressor(min_samples_leaf=5)`, which is fitted on other folds. What it fails to
explain stays in the effect, so prefer one that predicts well.

Rows that share their noise, such as the patients of a clinic or neighbours on a map, are the
`blocks=` of `partially_linear_effect`. With fewer than about 40 blocks for each effect its error is
too small. `null_outcomes` then makes outcomes without any effect, by giving the noise of whole blocks
random signs. What you do to the outcome you do to them as well, and see what noise alone makes of it:

```python
from sklearn.linear_model import LinearRegression
from torchregress.inference import null_outcomes

clinic = torch.arange(1000) // 50  # 20 clinics
dose = torch.randn(20)[clinic]     # each gives one dose, without effect
outcome = 2 * z[:, 0] + torch.randn(20)[clinic] + torch.randn(1000)

how = {"model": LinearRegression(), "blocks": clinic}
null = null_outcomes(outcome, z, draws=199, **how)
effect = partially_linear_effect(torch.column_stack([outcome, null]), dose, z, **how)
size = (effect.mean / effect.stddev).abs()
chance = (size >= size[0]).double().mean()
print(f"chance of such an effect if there is none: {chance:.2f}")
```

```text
chance of such an effect if there is none: 0.34
```

For the error of an effect that may be there, take its estimate off before you draw:

```python
rest = null_outcomes(outcome - effect.mean[0] * dose, z, draws=199, **how)
noise = partially_linear_effect(rest, dose, z, **how).mean
print(f"error by the formula {effect.stddev[0]:.3f}, by what noise does "
      f"{noise.square().mean().sqrt():.3f}")
```

```text
error by the formula 0.143, by what noise does 0.133
```

For a treatment that is given or not, `doubly_robust_scores` returns one value per row and treatment.
Their differences average to the effect, and can be fitted against `z` to see who benefits:

```python
from sklearn.linear_model import LinearRegression, LogisticRegression
from torchregress.inference import doubly_robust_scores

treated = torch.bernoulli(torch.sigmoid(z[:, 0]))  # more often where z0 is large
gain = 1 + z[:, 1]                                 # the effect depends on z1
outcome = gain * treated + 2 * z[:, 0] + torch.randn(1000)

out = doubly_robust_scores(
    outcome,
    treated,
    z,
    outcome_model=LinearRegression(),
    propensity_model=LogisticRegression(),
)
effect = out["scores"][:, 1] - out["scores"][:, 0]
naive = outcome[treated == 1].mean() - outcome[treated == 0].mean()
print(f"difference of the two groups {naive:.2f}")
print(f"effect {effect.mean():.2f} ± {effect.std() / 1000**0.5:.2f} (in truth 1.00)")
for name, slope in zip(["z0", "z1", "z2"], LinearRegression().fit(z, effect).coef_):
    print(f"the effect grows by {slope:5.2f} per unit of {name}")
```

```text
difference of the two groups 2.45
effect 0.90 ± 0.07 (in truth 1.00)
the effect grows by -0.03 per unit of z0
the effect grows by  0.99 per unit of z1
the effect grows by -0.07 per unit of z2
```

Both need every variable that drives the dose and the outcome to be in `z`, and rows with and
without treatment at every `z`: look at `out["propensity"]`. [Estimate the effect of a treatment](../examples/causal-effect.md) does this where the answer is known.

Definitions: [Prediction-powered inference](../math/inference.md). API:
[inference](../api/inference.md).
