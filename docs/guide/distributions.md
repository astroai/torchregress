---
icon: lucide/waves
---

# Predictive distributions

The network outputs the parameters of a distribution, and the loss knows how to read them:
`loss_fn(out, y)` trains, and `loss_fn.distribution(out)` is a
[`torch.distributions`](https://pytorch.org/docs/stable/distributions.html) object that every
metric, interval and post-hoc step takes.

![Densities of a Gaussian, a Student-t, a mixture, a log-normal and a Poisson law](../assets/math/families.png){ width="861" }

## Which one

| Given \(x\), the target | Loss |
|:--|:--|
| has one mode and a spread that varies | [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss] |
| the same, with outliers in the labels | [`GaussianCRPSLoss`][torchregress.losses.GaussianCRPSLoss] |
| the same, but the mean fits worse than with squared error | [`BetaNLLLoss`][torchregress.losses.BetaNLLLoss], [`FaithfulGaussianLoss`][torchregress.losses.FaithfulGaussianLoss] |
| is skewed, heavy-tailed, positive, bounded or a count | [`DistributionNLLLoss`][torchregress.losses.DistributionNLLLoss] with a family |
| has several modes | [`MixtureDensityLoss`][torchregress.losses.MixtureDensityLoss] |
| has any shape, in one dimension | [`BinnedDensityLoss`][torchregress.losses.BinnedDensityLoss] |
| has any shape, in several dimensions | [`NormalizingFlowLoss`][torchregress.losses.NormalizingFlowLoss], [`FlowMatchingLoss`][torchregress.losses.FlowMatchingLoss] |
| is itself a distribution | [Labels that are distributions](noise.md#labels-that-are-distributions) |

Start with a Gaussian. Move on when the PIT histogram ([calibration](calibration.md)) or the
likelihood of held-out rows says so. For a covariance between targets, see
[Several targets](several-targets.md).

## Train and compare

The noise here is skewed, and wider away from zero:

```python
import torch
from torch.distributions import Gumbel

torch.manual_seed(0)
x = 4 * torch.rand(3000, 1) - 2
y = torch.sin(2 * x) + Gumbel(0.0, 0.2 + 0.2 * x.abs()).sample()
x_train, y_train, x_test, y_test = x[:2000], y[:2000], x[2000:], y[2000:]


def fit(loss_fn, n_outputs, steps=400):
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(),
        torch.nn.Linear(64, 64), torch.nn.SiLU(),
        torch.nn.Linear(64, n_outputs),
    )
    opt = torch.optim.Adam([*net.parameters(), *loss_fn.parameters()], lr=5e-3)
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(net(x_train), y_train).backward()
        opt.step()
    with torch.no_grad():
        return loss_fn.distribution(net(x_test))
```

Some losses hold parameters of their own (a flow, a learned scale), so the optimiser gets
`loss_fn.parameters()` too.

```python
from torchregress import losses
from torchregress.distributions import SinhArcsinh, interval, quantile
from torchregress.metrics import report
from torchregress.models import create_flow_model

heads = {
    "Gaussian": (losses.GaussianNLLLoss(), 2),
    "sinh-arcsinh": (losses.DistributionNLLLoss(SinhArcsinh), 4),
    "mixture of 3": (losses.MixtureDensityLoss(3), 9),
    "flow": (losses.NormalizingFlowLoss(create_flow_model(1, 16, n_transforms=1)), 16),
}
preds = {name: fit(loss_fn, n_outputs) for name, (loss_fn, n_outputs) in heads.items()}
for name, pred in preds.items():
    scores = report(pred, y_test)  # also the RMSE, PIT distance, interval score ...
    print(f"{name:13s} NLL {scores['nll']:.3f}  CRPS {scores['crps']:.3f}")

low, high = interval(preds["mixture of 3"], alpha=0.1)  # its central 90% interval
median = quantile(preds["mixture of 3"], 0.5)  # or any others: [0.16, 0.84]
```

```text
Gaussian      NLL 0.672  CRPS 0.270
sinh-arcsinh  NLL 0.595  CRPS 0.269
mixture of 3  NLL 0.614  CRPS 0.270
flow          NLL 0.614  CRPS 0.271
```

The heads that can be skewed win. The CRPS barely sees the difference, since it scores the
bulk of the distribution; the likelihood sees the tails. How sure is such a ranking?
[Resample it](../examples/compare-models.md).

## Families

`DistributionNLLLoss(family)` builds a head for any class with scalar parameters, from
`torch.distributions` or here. `loss_fn.columns` names the outputs in order, and
`functools.partial` fixes a parameter, as in `partial(StudentT, df=4.0)`. The tails of
`StudentT`, `SkewT` and `GEV` are kept light enough for a mean and a variance.

| Shape | Family |
|:--|:--|
| heavy tails | `StudentT` |
| mild skewness, light tails | [`SkewNormal`][torchregress.distributions.SkewNormal] |
| skewness and tail weight, each with its parameter | [`SinhArcsinh`][torchregress.distributions.SinhArcsinh], [`JohnsonSU`][torchregress.distributions.JohnsonSU], [`SkewT`][torchregress.distributions.SkewT] |
| a location that is a quantile | [`AsymmetricLaplace`][torchregress.distributions.AsymmetricLaplace] |
| maxima | [`GEV`][torchregress.distributions.GEV] |
| positive, or between 0 and 1 | `LogNormal`, `Gamma`, `Weibull`; `Beta` |
| counts | `Poisson`, `NegativeBinomial`, [`ZeroInflatedPoisson`][torchregress.distributions.ZeroInflatedPoisson] |

In a loss, a target outside the support raises an error: its density is zero, and no training
step can repair that. The metric [`nll`][torchregress.metrics.nll] is infinite there.

## Predictions you already have

The output of any model becomes a distribution, and then every metric and post-hoc step takes it:

| You have | Use |
|:--|:--|
| a mean and an error bar | `Normal(mean, std)` |
| quantiles | [`QuantileDistribution(levels, values)`][torchregress.distributions.QuantileDistribution] |
| draws, or a posterior chain | [`Empirical(draws)`][torchregress.distributions.Empirical], the draws on the first axis |
| probabilities of bins | [`Histogram(edges, probs)`][torchregress.distributions.Histogram] |
| a flow of [zuko](https://zuko.readthedocs.io) | [`FlowDistribution(flow, context)`][torchregress.distributions.FlowDistribution] |
| a file | [`from_table`][torchregress.distributions.from_table], see [Tables](compose.md#tables) |

[`tree_map`][torchregress.distributions.tree_map] applies a function to every tensor inside a
distribution, to select rows or to move it to another device:

```python
from torchregress.distributions import tree_map

pred = preds["mixture of 3"]
far = x_test[:, 0].abs() > 1
score = report(tree_map(lambda t: t[far], pred), y_test[far])["crps"]
print(f"CRPS of the rows far from zero: {score:.3f}")
```

```text
CRPS of the rows far from zero: 0.355
```

## Notes

- **The mean of a Gaussian head can lag.** The likelihood divides the error of the mean by the
  predicted variance, so a point that looks noisy early on is learned late or never.
  `BetaNLLLoss` evens this out, and `FaithfulGaussianLoss` trains the mean as squared error does.
- **Missing targets.** Every loss takes `mask=` (`True` for observed) and `weights=`. A row of a
  multivariate target with some entries missing is scored by the exact marginal of the others;
  a flow has no closed form for it and drops the row.
- **Flows** need standardised targets. A spline flow learns the centre and the spread of each
  target, has its splines there and heavy tails beyond. In one dimension a family or a histogram
  is cheaper.
- **[`EvidentialRegressionLoss`][torchregress.losses.EvidentialRegressionLoss]** returns an
  uncertainty of the mean from one network. The data do not identify it, so use it to rank
  predictions, not as a variance. An [ensemble](ensembles.md) measures it.

Definitions: [likelihood losses](../math/likelihood.md), [scoring rules](../math/scores.md). API:
[losses](../api/losses.md), [distributions](../api/distributions.md).
