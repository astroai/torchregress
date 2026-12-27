---
icon: lucide/milestone
---

# Find the year when a river changed

A change of regime is a mixture of two laws whose weights move with time, and its date is one more parameter to fit.

**Data.** The [flow of the Nile at Aswan](https://www.statsmodels.org/stable/datasets/generated/nile.html), from statsmodels: one value a year from 1871 to 1970, in cubic kilometres.

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
from torch.distributions import Normal

from torchregress.distributions import interval, mixture
from torchregress.metrics import nll

nile = sm.datasets.nile.load_pandas().data
year, flow = torch.tensor(nile.to_numpy()).T
flow = flow / 10  # from 10^8 cubic metres to cubic kilometres


def two_regimes(theta):
    """Two laws, and a gate that opens in the year ``change``."""
    before, after, log_spread, change, log_speed = theta
    gate = log_speed.exp() * (year - 1920 - 50 * change)
    laws = [Normal(100 * m, 10 * log_spread.exp()) for m in (before, after)]
    return mixture(laws, torch.stack([-gate, gate], -1) / 2)


def fit(model, start):
    """Maximum likelihood; return the prediction for each year and the parameters."""
    theta = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nll(model(theta), flow)
        loss.backward()
        return loss

    opt.step(closure)
    return model(theta.detach()), theta.detach()


one, _ = fit(lambda t: Normal(100 * t[0], 10 * t[1].exp()), [1.0, 0.0])
two, theta = fit(two_regimes, [1.0, 1.0, 0.0, 0.0, 0.0])
print(f"nll: one law {nll(one, flow):.2f}, two regimes {nll(two, flow):.2f}")
before, after, change = 100 * theta[0], 100 * theta[1], 1920 + 50 * theta[3]
print(f"from {before:.0f} to {after:.0f} km3 a year in {change:.1f}")
```

```text
nll: one law 4.24, two regimes 3.96
from 110 to 85 km3 a year in 1898.4
```

```python
low, high = interval(two, alpha=0.1)
fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
ax.fill_between(year, low, high, alpha=0.25, lw=0, label="90% of the years")
ax.plot(year, two.mean, lw=2, label="mean of the mixture")
ax.plot(year, flow, "o-", c="k", ms=3, lw=0.6)
ax.set_ylabel("flow of the Nile [km$^3$ / year]")
ax.legend()
```

![The yearly flow of the Nile with the mean and the 90% band of the mixture, which drops after 1898](../assets/gallery/change-point.png){ width="761" }

- The fit finds the drop of 1898 by itself, the year for which these data are known ([Cobb 1978](https://doi.org/10.1093/biomet/65.2.243)). Two regimes explain a year better by 0.28 on average, which is 28 for the hundred years, with three more parameters.
- The speed of the gate is learned too. Here it opens within a year; a slow change would give a slow gate.
- Put a network in place of the two constants and the gate becomes a mixture of experts.

**Used here:** [`mixture`][torchregress.distributions.mixture], [`nll`][torchregress.metrics.nll], [compose predictions](../guide/compose.md).
