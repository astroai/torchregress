---
icon: lucide/layers
---

# Pool models of different kinds

A line, boosted trees and the most similar cases err in different ways; a mixture of their predictions, weighted by a few held-out rows, does better than the best of them.

**Data.** [Births per woman](https://www.statsmodels.org/stable/datasets/generated/fertility.html) in 192 countries and regions from 1960 to 2011, by the World Bank, from statsmodels. The models see the rate now and its change in the last five years, and predict the rate in 15 years. 92 countries train them, 40 set the weights, 60 test.

```python
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
import torch
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.neighbors import NearestNeighbors
from torch.distributions import Normal

from torchregress.distributions import QuantileDistribution, interval, mixture
from torchregress.ensemble import stacking_weights
from torchregress.metrics import coverage, crps, nll

table = sm.datasets.fertility.load_pandas().data.set_index("Country Name")
births = table.loc[:, "1960":"2011"].dropna().sample(frac=1, random_state=0)


def rows(countries):
    """Every third year to 1995: inputs [now, change], and the rate in 15 years."""
    b = births.to_numpy()[countries]
    now, before, later = (b[:, s : s + 32 : 3].ravel() for s in (5, 0, 20))
    return np.stack([now, now - before], -1), later


(X, y), (X_cal, y_cal), (X_test, y_test) = (
    rows(slice(*ends)) for ends in [(0, 92), (92, 132), (132, 192)]
)
levels = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
line = BayesianRidge().fit(X, y)
trees = [
    GradientBoostingRegressor(
        loss="quantile", alpha=level, n_estimators=60, random_state=0
    ).fit(X, y)
    for level in levels
]
cases = NearestNeighbors(n_neighbors=50).fit(X)
```

Each model has its own way to say what it does not know. All become distributions, and one call weights them:

```python
def predict(x):
    mean, std = line.predict(x, return_std=True)
    by_trees = np.stack([tree.predict(x) for tree in trees], -1)
    changes = (y - X[:, 0])[cases.kneighbors(x)[1]]  # what 50 similar cases did next
    by_cases = np.quantile(x[:, :1] + changes, levels, axis=1).T
    return {
        "line": Normal(torch.tensor(mean), torch.tensor(std)),
        "trees": QuantileDistribution(levels, torch.tensor(by_trees)),
        "similar cases": QuantileDistribution(levels, torch.tensor(by_cases)),
    }


weights = stacking_weights(list(predict(X_cal).values()), torch.tensor(y_cal))


def pool(x):
    return mixture(list(predict(x).values()), weights.log())


target = torch.tensor(y_test)
print(f"{'':14} weight   nll  crps  coverage of 90%")
tested = predict(X_test) | {"pool": pool(X_test)}
for (name, p), w in zip(tested.items(), [*weights, 1]):
    inside = coverage(p, target, alpha=0.1)
    scores = f"{nll(p, target):.2f}  {crps(p, target):.2f}  {inside:.2f}"
    print(f"{name:14}   {w:.2f}  {scores}")
```

```text
               weight   nll  crps  coverage of 90%
line             0.19  0.99  0.36  0.94
trees            0.24  0.84  0.29  0.87
similar cases    0.57  0.78  0.30  0.88
pool             1.00  0.71  0.29  0.93
```

```python
starts = {"Ireland": 1975, "Indonesia": 1980, "Saudi Arabia": 1985, "Chad": 1990}
colors = ["C1", "C2", "C3", "C0"]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2), sharey=True, layout="constrained")
for ax, (country, now) in zip(axes, starts.items()):
    path = births.loc[country].rename(int)
    x = np.array([[path[now], path[now] - path[now - 5]]])
    ax.plot(path.loc[:now], "k", lw=2)
    ax.plot(path.loc[now:], "k:", lw=1.5)
    for i, (name, law) in enumerate([*predict(x).items(), ("pool", pool(x))]):
        for alpha, width in [(0.1, 1.5), (0.5, 5)]:  # 90% and 50% intervals
            year = now + 12 + 2 * i
            ax.vlines(year, *interval(law, alpha=alpha), color=colors[i], lw=width)
        ax.plot([], [], c=colors[i], lw=3, label=name)
    ax.set(title=f"{country}, seen from {now}", ylim=(0.5, 9))
axes[0].set_ylabel("births per woman")
axes[0].legend(fontsize=8, loc="upper right")
```

![Births per woman in four countries, with the 50% and 90% intervals that three models and their pool predict for 15 years later](../assets/gallery/pool-models.png){ width="1111" }

- Only predictions meet here, so the models can come from any library. A quantile model joins as a [`QuantileDistribution`][torchregress.distributions.QuantileDistribution], draws as an [`Empirical`][torchregress.distributions.Empirical].
- The weights come from countries that trained no model. Over eight random splits the pool has the best likelihood each time, 0.85 on average against 0.91 for the best model alone.
- Weights can depend on the input too: give `mixture` a row of logits for each row of data.

**Used here:** [`mixture`][torchregress.distributions.mixture], [`stacking_weights`][torchregress.ensemble.stacking_weights], [ensembles](../guide/ensembles.md).
