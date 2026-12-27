---
icon: lucide/blocks
---

# Seven operators in one picture

A prediction is a distribution, and seven functions make new distributions from old ones.

```python
import matplotlib.pyplot as plt
import torch
from torch.distributions import ExpTransform, MultivariateNormal, Normal

from torchregress.distributions import (
    cdf, censor, condition, convolve, interval, marginal, mixture,
    propagate, quantile, truncate,
)

p, q, noise = Normal(0.5, 0.5), Normal(2.5, 0.3), Normal(0.0, 0.8)
both = MultivariateNormal(
    torch.tensor([0.5, 0.9]), torch.tensor([[0.3, 0.07], [0.07, 0.03]])
)
made = {
    "mixture([p, q])": mixture([p, q]),
    "convolve(p, noise)": convolve(p, noise),
    "propagate(ExpTransform(), p)": propagate(ExpTransform(), p),
    "truncate(p, low=0)": truncate(p, low=0.0),
    "censor(p, low=0)": censor(p, low=0.0),
    "marginal(both, 0)": marginal(both, 0),
    "condition(both, 1, 1.2)": marginal(condition(both, 1, 1.2), 0),
}
y = torch.linspace(-1.5, 4, 800)


def draw(ax, title, law, *before):
    """The density as the slope of the CDF; a single likely value is a spike."""
    for old in before:
        ax.fill_between(y[1:], cdf(old, y).diff() / y.diff(), color="0.87", lw=0)
    ax.plot(y[1:], cdf(law, y).diff() / y.diff(), lw=2)
    ax.set_title(title, family="monospace", fontsize=9)


fig, axes = plt.subplots(
    2, 4, figsize=(11, 4.4), sharex=True, sharey=True, layout="constrained"
)
key, panels = axes[0, 3], [*axes[0, :3], *axes[1]]
before = [(p, q), (p,), (p,), (p,), (p,), (), ()]
for ax, (title, law), old in zip(panels, made.items(), before):
    draw(ax, title, law, *old)
for ax in panels[5:]:
    ax.scatter(*both.sample((800,)).T, s=2, c="0.8", zorder=0)
ax.axhline(1.2, c="C2", lw=1)
ax.set_ylim(0, 1.6)
key.axis("off")
key.fill_between([], [], color="0.87", label="what goes in")
key.plot([], [], lw=2, label="what comes out")
key.plot([], [], c="C2", lw=1, label="the known value")
key.legend(loc="center")
```

![Seven panels: the density of each result over the densities that it was made from](../assets/gallery/operators.png){ width="1111" }

| Operator | Use it for |
|:--|:--|
| [`mixture`][torchregress.distributions.mixture] | one of several models, groups or regimes |
| [`convolve`][torchregress.distributions.convolve] | an error added to the target, such as that of an instrument |
| [`propagate`][torchregress.distributions.propagate] | a function of the target: other units, an exponential |
| [`truncate`][torchregress.distributions.truncate] | a range that the target cannot leave |
| [`censor`][torchregress.distributions.censor] | readings that stop at a limit; the spike is their share |
| [`marginal`][torchregress.distributions.marginal] | one of several targets, whatever the others are |
| [`condition`][torchregress.distributions.condition] | the other targets, once some are known |

## In a chain

Each result is a distribution again, so operators nest. Here a network predicts the logarithm of an amount, and an instrument reads that amount with an error and shows nothing below 0.8:

```python
log_amount = Normal(0.0, 0.5)
amount = propagate(ExpTransform(), log_amount)
measured = convolve(amount, Normal(0.0, 0.4))
reported = censor(measured, low=0.8)

steps = {
    "log_amount": log_amount,
    "amount": amount,
    "measured": measured,
    "reported": reported,
}
for name, law in steps.items():
    median, (low, high) = quantile(law, 0.5), interval(law, alpha=0.1)
    above = 1 - cdf(law, 2.0)
    print(f"{name:10}  median {median:.2f}, 90% between {low:5.2f} and {high:.2f}, "
          f"above 2: {above:.0%}")
```

```text
log_amount  median 0.00, 90% between -0.82 and 0.82, above 2: 0%
amount      median 1.00, 90% between  0.44 and 2.28, above 2: 8%
measured    median 1.05, 90% between  0.13 and 2.43, above 2: 11%
reported    median 1.05, 90% between  0.80 and 2.43, above 2: 11%
```

```python
fig, axes = plt.subplots(1, 4, figsize=(11, 2.4), sharey=True, layout="constrained")
laws = list(steps.values())
for i, (ax, (name, law)) in enumerate(zip(axes, steps.items())):
    draw(ax, name, law, *laws[max(i - 1, 0) : i])
ax.set_ylim(0, 1)
```

![Four panels: the density after each step, over that of the step before](../assets/gallery/operators-chain.png){ width="1111" }

- Every step has quantiles, a CDF and draws, and can be the prediction in a loss: `nll(reported, y)` trains the network on what the instrument shows.
- To predict the amount itself, leave the last two steps out. [See through noise and limits](measurement-model.md) does so.

**Used here:** [`cdf`][torchregress.distributions.cdf], [`interval`][torchregress.distributions.interval], [compose predictions](../guide/compose.md).
