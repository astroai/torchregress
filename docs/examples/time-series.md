---
icon: lucide/activity
---

# Intervals that follow a time series

Rows that calibrated an interval years ago stop standing for the new ones when the world changes. One line per new label keeps the coverage.

**Data.** The [carbon dioxide in the air of Mauna Loa](https://www.statsmodels.org/stable/datasets/generated/co2.html), from statsmodels: one value a week from 1958 to 2001. The prediction for a week is the value a year earlier, plus the mean rise per year in the first five years.

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch

from torchregress.conformal import SplitConformal
from torchregress.distributions import interval

series = sm.datasets.co2.load_pandas().data["co2"].interpolate()
co2 = torch.tensor(series.to_numpy())
last_year, y, week = co2[:-52], co2[52:], series.index[52:]
pred = last_year + (y - last_year)[:260].mean()

cp = SplitConformal(alpha=0.1).fit(pred[260:520], y[260:520])  # the next five years
pred, y, week = pred[520:], y[520:], week[520:]
fixed = interval(cp(pred))
```

`update` moves the threshold after each week: up when the value was outside, a little down when it was inside.

```python
low, high = torch.empty_like(pred), torch.empty_like(pred)
for t in range(len(y)):
    now = slice(t, t + 1)
    low[now], high[now] = interval(cp(pred[now]))  # predict the week first,
    cp.update(pred[now], y[now])  # then learn from it

inside = {
    "never updated": (fixed[0] <= y) & (y <= fixed[1]),
    "with update": (low <= y) & (y <= high),
}
for name, hit in inside.items():
    print(f"{name}: 90% intervals hold {hit.double().mean():.0%} of all weeks, "
          f"{hit[-520:].double().mean():.0%} in the last ten years")
```

```text
never updated: 90% intervals hold 73% of all weeks, 68% in the last ten years
with update: 90% intervals hold 90% of all weeks, 90% in the last ten years
```

```python
fig, (top, bottom) = plt.subplots(
    2, 1, figsize=(9, 5), sharex=True, height_ratios=[3, 2], layout="constrained"
)
top.plot(week, y - pred, c="0.5", lw=0.8, label="carbon dioxide minus prediction")
bands = [fixed, (low, high)]
for (name, hit), band, color in zip(inside.items(), bands, ["C2", "C0"]):
    for edge in band:
        top.plot(week, edge - pred, c=color, lw=1.2)
    share = hit.double().unfold(0, 156, 1).mean(-1)
    bottom.plot(week[155:], share, c=color, label=name)
top.set_ylabel("[parts per million]")
top.legend(loc="upper left")
bottom.axhline(0.9, c="k", ls=":", lw=1)
bottom.set(ylabel="weeks inside, last 3 years", ylim=(0.2, 1.05))
bottom.legend(loc="lower left")
```

![Errors of the prediction with fixed and updated 90% intervals, and the share of weeks inside](../assets/gallery/time-series.png){ width="911" }

- After the 1960s carbon dioxide rises up to twice as fast, so the prediction is too low.
- The share outside returns to 10% whatever the series does. No model of the change is needed.
- It widens the intervals and leaves the prediction alone. To correct that too, put a [`BayesianLinearHead`](../guide/shift.md#the-relation-drifts) before it.

**Used here:** [`SplitConformal.update`][torchregress.conformal.SplitConformal.update], [`interval`][torchregress.distributions.interval], [the bound that it keeps](../math/conformal.md#streams), [data that change](../guide/shift.md).
