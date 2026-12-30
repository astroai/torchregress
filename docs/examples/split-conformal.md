---
icon: lucide/brackets
---

# Intervals with guaranteed coverage

Take any point predictor and 100 rows that it has not seen: split conformal turns them into intervals that hold the share of new rows that you ask for.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. 250 train a random forest.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from torch.distributions import Normal

from torchregress.conformal import SplitConformal
from torchregress.distributions import interval
from torchregress.metrics import coverage, rmse

X, y = load_diabetes(return_X_y=True)
forest = RandomForestRegressor(random_state=0).fit(X[:250], y[:250])
pred, y = torch.tensor(forest.predict(X)), torch.tensor(y)

cp = SplitConformal(alpha=0.1).fit(pred[250:350], y[250:350])
inside = coverage(cp(pred[350:]), y[350:])
print(f"prediction ± {cp.threshold_:.0f} holds {inside:.0%} of the other patients")
```

```text
prediction ± 105 holds 95% of the other patients
```

Is that luck? Below, 200 random splits of the 192 patients that the forest never saw, at ten levels, next to intervals from the error on the training patients:

```python
levels = torch.linspace(0.5, 0.95, 10)
seen = rmse(pred[:250], y[:250])  # on patients that the forest knows
conformal, naive = torch.zeros(200, 10), torch.zeros(200, 10)
torch.manual_seed(0)
for split in range(200):
    cal, test = (250 + torch.randperm(192)).split([100, 92])
    for i, level in enumerate(levels.tolist()):
        cp = SplitConformal(alpha=1 - level).fit(pred[cal], y[cal])
        conformal[split, i] = coverage(cp(pred[test]), y[test])
        naive[split, i] = coverage(Normal(pred[test], seen), y[test], alpha=1 - level)

fig, ax = plt.subplots(figsize=(5.4, 4.2), layout="constrained")
ax.plot([0.5, 0.95], [0.5, 0.95], "k:", lw=1, label="as claimed")
for name, share, color in [
    ("split conformal", conformal, "C0"),
    ("error on the training rows", naive, "C2"),
]:
    low, high = share.quantile(torch.tensor([0.05, 0.95]), 0)
    ax.fill_between(levels, low, high, color=color, alpha=0.2)
    ax.plot(levels, share.mean(0), "o-", c=color, label=name)
ax.set(xlabel="claimed coverage", ylabel="share of the test patients inside")
ax.legend()
```

![Share of patients inside their intervals against the claimed one, over 200 random splits](../assets/gallery/split-conformal.png){ width="551" }

- On average the share is as claimed, at each level and for any model. The bands hold nine splits in ten: 100 calibration rows and 92 test rows leave that much to luck.
- The error on the training patients says little about new ones, because a forest nearly knows its patients by heart.
- All intervals have the same width here. Give the predictor a spread, or start from [quantiles](conformalized-quantiles.md), and the width follows the data.

**Used here:** [`SplitConformal`][torchregress.conformal.SplitConformal], [`coverage`][torchregress.metrics.coverage], [`interval`][torchregress.distributions.interval], [the guarantee](../math/conformal.md#eq-conformal-coverage).
