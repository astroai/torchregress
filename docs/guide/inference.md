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
print(est.mean, interval(est, alpha=0.05))
print(pred_new.mean(), y.mean(), 1.96 * y.std() / 200**0.5)  # the two simple answers
print(interval(ppi_quantile(y, pred_lab, pred_new, q=0.9), alpha=0.05))  # truth: 2.28
```

The labelled rows must be a random part of the same population, and the model must not have been
trained on them. If they were, predict them out of fold, as scikit-learn's `cross_val_predict` does;
[`block_folds`][torchregress.inference.block_folds] keeps dependent rows in one fold. If they were
chosen differently,
weight them by one over their probability to be chosen (`labeled_weights`), or by
[`cross_fit_density_ratio`][torchregress.inference.cross_fit_density_ratio].

A parameter that solves an equation, here the slope of a line, needs that equation. Blocks keep
dependent rows together, such as neighbours on the sky or visits of one patient:

```python
from torchregress.inference import EstimatingEquationPPI

x = torch.randn(10_200)
outcome = 1 + 2 * x + torch.randn(10_200)
guess = 1.5 + 1.8 * x + 0.5 * (outcome - 1 - 2 * x)          # a model with the wrong slope
block = torch.arange(10_200) // 20


def line(theta, rows):                                       # the residual times [1, x]
    design = torch.stack([torch.ones_like(rows["x"]), rows["x"]], dim=-1)
    return (rows["y"] - design @ theta).unsqueeze(-1) * design


ppi = EstimatingEquationPPI(
    line,
    {"x": x[:400], "y": outcome[:400]},                      # labelled rows
    {"x": x[:400], "y": guess[:400]},                        # the same rows, predicted
    {"x": x[400:], "y": guess[400:]},                        # the others, predicted
    labeled_blocks=block[:400],
    unlabeled_blocks=block[400:],
)
fit = ppi.fit(torch.zeros(2))
print(fit.theta, fit.se)
```

For the histogram of the targets, give the predicted histogram of each row. A smooth density takes a
[`BSplineDensityBasis`][torchregress.utils.BSplineDensityBasis] in place of the bins:

```python
from torch.distributions import Normal
from torchregress.inference import DistributionPPI
from torchregress.utils import HistogramBasis

edges = torch.tensor([-10.0, -1.0, 0.0, 1.0, 2.0, 3.0, 10.0])


def shares(pred):                                            # of each bin, for each row
    return Normal(pred[:, None], 0.4).cdf(edges).diff()


hist = DistributionPPI(HistogramBasis(edges), y, shares(pred_lab), shares(pred_new)).fit()
print(hist.theta, hist.se)
```

An estimated share can fall below zero, and a cumulative one can decrease. `hist.constrained()` gives
the nearest valid histogram.

## Effects

Rows with a large dose differ in other ways too. `partially_linear_effect` removes what the other
variables explain of the dose and of the outcome, and regresses what is left:

```python
from torchregress.inference import partially_linear_effect

z = torch.randn(1000, 3)                                     # what differs between the rows
dose = z[:, 0] ** 2 + z[:, 1] + 0.5 * torch.randn(1000)
outcome = 1.5 * dose + 2 * z[:, 0] ** 2 + torch.randn(1000)

print(torch.cov(torch.stack([dose, outcome]))[0, 1] / dose.var())  # the plain slope
effect = partially_linear_effect(outcome, dose, z)
print(effect.mean, interval(effect, alpha=0.05))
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

clinic = torch.arange(1000) // 50                            # 20 clinics
dose = torch.randn(20)[clinic]                               # each gives one dose, without effect
outcome = 2 * z[:, 0] + torch.randn(20)[clinic] + torch.randn(1000)

how = {"model": LinearRegression(), "blocks": clinic}
null = null_outcomes(outcome, z, draws=199, **how)
effect = partially_linear_effect(torch.column_stack([outcome, null]), dose, z, **how)
size = (effect.mean / effect.stddev).abs()
print((size >= size[0]).double().mean())                     # chance of such an effect if there is none
```

For the error of an effect that may be there, take its estimate off before you draw:

```python
rest = null_outcomes(outcome - effect.mean[0] * dose, z, draws=199, **how)
noise = partially_linear_effect(rest, dose, z, **how).mean
print(effect.stddev[0], noise.square().mean().sqrt())        # the formula, and what noise does
```

For a treatment that is given or not, `doubly_robust_scores` returns one value per row and treatment.
Their differences average to the effect, and can be fitted against `z` to see who benefits:

```python
from sklearn.linear_model import LinearRegression, LogisticRegression
from torchregress.inference import doubly_robust_scores

treated = torch.bernoulli(torch.sigmoid(z[:, 0]))            # rows with a large z are treated more
gain = 1 + z[:, 1]                                           # the effect depends on z
outcome = gain * treated + 2 * z[:, 0] + torch.randn(1000)

out = doubly_robust_scores(
    outcome,
    treated,
    z,
    outcome_model=LinearRegression(),
    propensity_model=LogisticRegression(),
)
effect = out["scores"][:, 1] - out["scores"][:, 0]
print(outcome[treated == 1].mean() - outcome[treated == 0].mean())  # confounded
print(effect.mean(), effect.std() / 1000**0.5)               # the average effect and its error
print(LinearRegression().fit(z, effect).coef_)               # who benefits: z[:, 1]
```

Both need every variable that drives the dose and the outcome to be in `z`, and rows with and
without treatment at every `z`: look at `out["propensity"]`.

Definitions: [Prediction-powered inference](../math/inference.md). API:
[inference](../api/inference.md).
