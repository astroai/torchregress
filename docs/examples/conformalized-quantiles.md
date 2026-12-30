---
icon: lucide/chart-no-axes-column
---

# Repair the quantiles of any model

Quantile regression gives intervals whose width follows the data, but they hold too few new rows. Conformalized quantile regression (CQR) moves both ends by one calibrated amount.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. 240 train, 100 calibrate, 102 test.

```python
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor

from torchregress.conformal import CQR
from torchregress.distributions import QuantileDistribution, interval
from torchregress.metrics import coverage

X, y = load_diabetes(return_X_y=True)
train, cal, test = np.split(np.random.default_rng(5).permutation(442), [240, 340])
trees = [
    GradientBoostingRegressor(loss="quantile", alpha=level, random_state=0)
    .fit(X[train], y[train])
    for level in (0.05, 0.95)
]


def predict(rows):
    ends = np.stack([tree.predict(X[rows]) for tree in trees], -1)
    return QuantileDistribution([0.05, 0.95], torch.tensor(ends))


y = torch.tensor(y)
cqr = CQR(alpha=0.1).fit(predict(cal), y[cal])
raw, repaired = interval(predict(test), alpha=0.1), interval(cqr(predict(test)))
for name, pred in {"trees": raw, "after CQR": repaired}.items():
    print(f"{name}: {coverage(pred, y[test]):.0%} inside")
print(f"both ends move by {cqr.threshold_:.0f}")
```

```text
trees: 79% inside
after CQR: 89% inside
both ends move by 14
```

```python
order = (raw[0] + raw[1]).argsort()
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
low, high = (end[order] for end in repaired)
ax.fill_between(range(102), low, high, alpha=0.25, lw=0, label="after CQR")
for end, label in zip(raw, ("5% and 95% quantiles of the trees", None)):
    ax.plot(end[order], c="C1", lw=1, label=label)
ax.scatter(range(102), y[test][order], s=10, c="k")
ax.set_xlabel("test patients, sorted by the middle of the interval")
ax.set_ylabel("disease progression")
ax.legend(loc="upper left")
```

![Quantile intervals of 102 test patients, before and after CQR](../assets/gallery/conformalized-quantiles.png){ width="711" }

- The trees have seen their training patients, so their quantiles lie too close together for new ones. Over eight random splits they hold 80% on average, and 91% after CQR.
- The width still follows the data: every interval changes by the same amount, not by the same factor.
- Only the quantiles matter, so the model may come from LightGBM, from a network trained with [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss], or from a file.

**Used here:** [`CQR`][torchregress.conformal.CQR], [`QuantileDistribution`][torchregress.distributions.QuantileDistribution], [intervals with coverage](../guide/intervals.md), [pinball loss](../math/quantiles.md#eq-pinball).
