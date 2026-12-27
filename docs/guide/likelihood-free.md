---
icon: lucide/flask-conical
---

# Parameters of a simulator

You can simulate data from parameters, and want the parameters of real data. Draw parameters from a
prior, simulate one data set from each, and learn the way back from the pairs. One training serves
every new data set, without a likelihood and without a sampler.

## A posterior from simulations

Here a data set is ten points on a line; its offset, slope and noise are the parameters.

```python
import torch
from torchregress.joint import JointRegressor
from torchregress.metrics import hpd_coverage, rank_pvalues, sbc_ranks

torch.manual_seed(0)
t = torch.linspace(-1, 1, 10)


def simulate(n):
    log_noise = 0.4 * torch.randn(n) - 0.5  # the prior
    line = log_noise.exp()[:, None] * torch.randn(n, 2)
    data = line @ torch.stack([t**0, t]) + log_noise.exp()[:, None] * torch.randn(n, 10)
    return data, torch.cat([line, log_noise[:, None]], dim=1)


def summary(data):  # what the network sees of a data set
    offset, slope = data.mean(1), data @ t / t.square().sum()
    rest = data - offset[:, None] - slope[:, None] * t
    return torch.stack([offset, slope, rest.std(1).log()], dim=1)


data, theta = simulate(10_000)
model = JointRegressor("mixture", batch_size=512).fit(summary(data), theta)

new_data, new_theta = simulate(2000)
posterior = model.predict(summary(new_data))  # one posterior per data set
```

It is an ordinary distribution: `posterior.sample((1000,))`, `posterior.log_prob(theta)`,
`posterior.marginal([0])`. Fresh simulations check it, since their true parameters are known. The
share of them inside the smallest region of mass 50% or 90% should be 50% and 90%, and the rank of
each parameter among the draws should be uniform:

```python
half, most = hpd_coverage(posterior, new_theta, credibility=(0.5, 0.9))
print(f"50% regions hold {half:.0%}, 90% regions {most:.0%}")

p_values = rank_pvalues(sbc_ranks(posterior, new_theta), 256, n_bins=16)
for name, p in zip(["offset", "slope", "log noise"], p_values):
    print(f"are the ranks of the {name} uniform? p-value {p:.2f}")
```

```text
50% regions hold 49%, 90% regions 91%
are the ranks of the offset uniform? p-value 0.04
are the ranks of the slope uniform? p-value 0.28
are the ranks of the log noise uniform? p-value 0.86
```

One small p-value among several can be chance: look again with other simulations. Here six more
rounds gave the offset 0.38 or more.

```python
from torchregress.viz import plot_corner

fig, axes = plot_corner(
    posterior, row=7, truth=new_theta[7], names=["offset", "slope", "log noise"]
)
```

![Corner plot of the posterior of one data set, with the true parameters](../assets/images/joint/guide/posterior.png){ width="704" }

Good summaries of the data make this much easier than the raw points. For images or time series,
train your own network with a joint loss such as `NormalizingFlowLoss`, see
[Several targets](several-targets.md). For one data set whose likelihood you can write down, a sampler
is still the better tool.

## Few parameters among many

When only some parameters matter, learn their posteriors directly. The simulator varies the others,
and they average out.

```python
from torchregress.inference import MarginalRatioEstimator
from torchregress.metrics import rmse

theta = torch.randn(3000, 20)                  # 20 parameters
x = theta[:, :5] + 0.3 * theta[:, 5:10] + 0.5 * torch.randn(3000, 5)

ratios = MarginalRatioEstimator(20, [(0, 1)], observation_dim=5, n_negatives=16)
ratios.fit(theta, x, max_epochs=15)
posterior = ratios.posterior(x[:1000], theta)  # theta: draws of the prior
exact = x[:1000, :2] / 1.34                    # known here, as all is Gaussian
print(f"spread of the posterior means {exact.std():.2f}, "
      f"error of the learned ones {rmse(posterior.mean, exact):.2f}")
```

```text
spread of the posterior means 0.86, error of the learned ones 0.05
```

It is built on [`NeuralRatioLoss`][torchregress.losses.NeuralRatioLoss], which trains any network
`score(theta, x)`, such as [`RatioClassifier`][torchregress.models.RatioClassifier], to return the log
of `p(x | theta) / p(x)`. With such a network, and with a likelihood that you can compute,
[`maximize_score`][torchregress.inference.maximize_score] finds the best parameters of many data sets
at once, and [`profile_interval`][torchregress.inference.profile_interval] the interval of one of
them:

```python
from torchregress.inference import maximize_score, profile_interval


def score(theta, x):  # a log likelihood, up to a constant
    model = theta[:, :1] + theta[:, 1:] * t
    return -0.5 * ((x - model) / 0.5).square().sum(-1)


lines = torch.randn(1000, 2)
x = lines[:, :1] + lines[:, 1:] * t + 0.5 * torch.randn(1000, 10)
box = [[-5.0, 5.0], [-5.0, 5.0]]
best = maximize_score(score, x, box)
slope = profile_interval(score, x, best.theta, best.score, 1, box, alpha=0.1)
inside = (slope.lower <= lines[:, 1]) & (lines[:, 1] <= slope.upper)
print(f"90% intervals of the slope hold {inside.float().mean():.0%}")
```

```text
90% intervals of the slope hold 92%
```

## Which statement do you need?

| Region | Statement | From |
|:--|:--|:--|
| Credible | holds 90% of the posterior of this data set | `posterior.sample`, `hpd_level` |
| Prediction | holds the parameters of 90% of new simulations | [`JointConformal`][torchregress.joint.JointConformal], `model.region` |
| Confidence | holds the true parameters 90% of the time, whatever they are | [`CriticalValueRegressor`][torchregress.inference.CriticalValueRegressor] |

The first is as good as the prior and the network. The second always holds on average over the prior,
and can fail for rare parameters. The third holds for them too: simulate, compute any test statistic
at the true parameters, and learn its critical value as a function of them.

```python
from torchregress.inference import CriticalValueRegressor

theta = -torch.log(torch.rand(20_000))                 # small values are common
x = theta + (0.2 + 0.3 * theta) * torch.randn(20_000)  # and large ones are noisier
statistic = (x - theta).abs()

cal, test = slice(0, 10_000), slice(10_000, None)
critical = CriticalValueRegressor(alpha=0.1, method="knn")
critical.fit(theta[cal], statistic[cal])
sets = {
    "one threshold": statistic[test] <= statistic[cal].quantile(0.9),
    "per parameter": statistic[test] <= critical(theta[test]),
}
rare = theta[test] > 2
for name, inside in sets.items():
    print(f"{name}: 90% sets hold {inside.float().mean():.0%} of the parameters, "
          f"{inside[rare].float().mean():.0%} of the rare ones")

grid = torch.linspace(0, 8, 161)  # which parameters fit the observation x = 3?
accepted = grid[(3.0 - grid).abs() <= critical(grid)]
print(f"x = 3: from {accepted.min():.2f} to {accepted.max():.2f}")
```

```text
one threshold: 90% sets hold 90% of the parameters, 61% of the rare ones
per parameter: 90% sets hold 90% of the parameters, 86% of the rare ones
x = 3: from 1.80 to 5.00
```

Definitions: [likelihood ratios](../math/inference.md#likelihood-ratios). API:
[joint](../api/joint.md), [inference](../api/inference.md),
[losses](../api/losses.md).
