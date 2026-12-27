---
icon: lucide/route
---

# Forecast a whole year, not twelve months

Twelve good monthly forecasts do not tell how the year will be: a warm June goes with a warm July. A copula ties the months together.

**Data.** The [temperature of the sea off Peru](https://www.statsmodels.org/stable/datasets/generated/elnino.html), where El Niño shows first, for each month from 1950 to 2010, from statsmodels. The past twelve months predict the next twelve; 1950 to 1989 train, 1990 to 2010 test.

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
from sklearn.linear_model import Ridge
from torch.distributions import Independent, Normal

from torchregress.distributions import Empirical, condition, interval, marginal
from torchregress.joint import GaussianCopula, SklarJoint
from torchregress.metrics import coverage, nll

sea = torch.tensor(sm.datasets.elnino.load_pandas().data.iloc[:, 1:].to_numpy())
warmer = (sea - sea[:40].mean(0)).flatten()  # than usual in that month
past, year = warmer.unfold(0, 24, 1).split(12, dim=-1)  # one row per starting month
train, test = slice(0, 457), slice(468, None)

line = Ridge(100.0).fit(past[train], year[train])
spread = (year[train] - torch.tensor(line.predict(past[train]))).std(0)
```

`months` has a law for each month. The copula learns from the past errors which months go wrong together, and the pair is one law for the year:

```python
def months(rows):
    return Normal(torch.tensor(line.predict(past[rows])), spread)


errors = (year[train] - months(train).mean) / spread
copula = GaussianCopula().fit(errors)


def tied(rows):
    return SklarJoint(months(rows), copula.predictive(len(past[rows])))


laws = {
    "each month alone": Independent(months(test), 1),
    "tied by a copula": tied(test),
}
draws = {}
for name, law in laws.items():
    torch.manual_seed(0)
    draws[name] = law.sample((2000,))  # [draw, start, month]
    mean = Empirical(draws[name].mean(-1))  # of the year
    inside = coverage(mean, year[test].mean(-1), alpha=0.1)
    print(f"{name}: nll {nll(law, year[test]):.1f}, "
          f"mean of the year inside its 90%: {inside:.0%}")
```

```text
each month alone: nll 17.1, mean of the year inside its 90%: 56%
tied by a copula: nll 7.9, mean of the year inside its 90%: 92%
```

```python
usual, start = sea[:40].mean(0), 12 * (2002 - 1990)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
for ax, (name, draw), color in zip(axes, draws.items(), ["C2", "C0"]):
    ax.plot(usual[:, None] + draw[:12, start].T, c=color, lw=0.8)
    ax.plot(usual + year[test][start], "k", lw=2)
    ax.set_xticks(range(12), "JFMAMJJASOND")
    ax.set(title=name, ylim=(16.5, 29.5))
    mean = draw[:, start].mean(-1)
    axes[2].hist(mean, bins=40, density=True, color=color, alpha=0.6, label=name)
axes[0].set_ylabel("temperature of the sea [°C]")
axes[2].axvline(year[test][start].mean(), c="k", lw=2, label="2002 as it was")
axes[2].set(title="mean of the year 2002", xlabel="warmer than usual [°C]", yticks=[])
axes[2].legend(fontsize=8)
```

![Twelve draws of the year 2002 with independent months and with tied months, and the mean of the year under both](../assets/gallery/whole-path.png){ width="1111" }

## When the first months are in

In April, January to March are known. `condition` turns the forecast of the year into one of the nine months that are left:

```python
first, rest = [0, 1, 2], list(range(3, 12))
in_january = marginal(tied(test), rest)
in_april = condition(tied(test), first, year[test][:, first])
for name, law in {"in January": in_january, "in April": in_april}.items():
    low, high = interval(law, alpha=0.1)
    print(f"April to December, seen {name}: nll {nll(law, year[test][:, rest]):.1f}, "
          f"90% intervals {(high - low).mean():.1f} °C wide")
```

```text
April to December, seen in January: nll 6.6, 90% intervals 3.2 °C wide
April to December, seen in April: nll 5.8, 90% intervals 2.7 °C wide
```

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True, layout="constrained")
for ax, y in zip(axes, [1997, 2002, 2007]):
    row = 12 * (y - 1990)
    for law, c, name in [(in_january, "0.6", "January"), (in_april, "C0", "April")]:
        low, high = (edge[row] + usual[3:] for edge in interval(law, alpha=0.1))
        ax.fill_between(rest, low, high, color=c, alpha=0.4, lw=0, label=f"in {name}")
    ax.plot(usual + year[test][row], "k", lw=2, label="as it was")
    ax.plot(usual, "k:", lw=1, label="a usual year")
    ax.set_xticks(range(12), "JFMAMJJASOND")
    ax.set_title(y)
axes[0].set_ylabel("temperature of the sea [°C]")
axes[0].legend(fontsize=8)
```

![The forecast of April to December made in January and in April, for the years 1997, 2002 and 2007](../assets/gallery/whole-path-april.png){ width="1111" }

- Alone, warm and cold months cancel, so the mean of the year looks far better known than it is. Tied, a warm forecast error lasts, as it does in the sea.
- The copula leaves the law of each month as it was. The months could come from quantiles, trees or a network.
- Ask the draws anything about the path: its mean, its highest month, the chance of three warm months in a row.

**Used here:** [`SklarJoint`][torchregress.joint.SklarJoint], [`GaussianCopula`][torchregress.joint.GaussianCopula], [`condition`][torchregress.distributions.condition], [several targets](../guide/several-targets.md).
