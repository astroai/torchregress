---
icon: lucide/move-right
---

# Intervals for patients of another kind

When the new patients differ from those used for calibration, conformal intervals lose their coverage. Weights restore it.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. Those who came first train and calibrate the model; patients at high risk, by body-mass index and blood fat, came later more often.

```python
import warnings

import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge

from torchregress.conformal import SplitConformal
from torchregress.metrics import coverage
from torchregress.test_time import DensityRatio

warnings.filterwarnings("ignore", "SplitConformal")  # infinite intervals, see the end
X, y = (torch.tensor(a) for a in load_diabetes(return_X_y=True))
X = X * len(X) ** 0.5  # inputs of unit spread
bmi, fat = X[:, 2], X[:, 8]


def experiment(seed):
    """Draw who came first; return the rows, the predictions and the weights."""
    torch.manual_seed(seed)
    first = torch.rand(442) < torch.sigmoid(-0.6 * (bmi + fat))
    train, cal = first.nonzero()[:, 0].chunk(2)
    new = (~first).nonzero()[:, 0]
    pred = torch.tensor(Ridge(10.0).fit(X[train], y[train]).predict(X))
    weight = DensityRatio().fit(X[first], X[new])(X)  # how much more common now
    return cal, new, pred, weight


def covered(cal, new, pred, weight, alpha):
    """The share of new patients inside their intervals, without and with weights."""
    plain = SplitConformal(alpha).fit(pred[cal], y[cal])
    fair = SplitConformal(alpha).fit(pred[cal], y[cal], weights=weight[cal])
    shares = plain(pred[new]), fair(pred[new], test_weights=weight[new])
    return [coverage(cp, y[new]) for cp in shares]


runs = [experiment(seed) for seed in range(50)]
levels = torch.linspace(0.5, 0.95, 10)
shares = torch.tensor([[covered(*run, 1 - a) for run in runs] for a in levels.tolist()])
for i in (0, 4, 8):
    plain, fair = shares[i].mean(0)
    print(f"{levels[i]:.0%} intervals hold {plain:.0%} of the new patients, "
          f"with weights {fair:.0%}")
```

```text
50% intervals hold 41% of the new patients, with weights 52%
70% intervals hold 63% of the new patients, with weights 72%
90% intervals hold 88% of the new patients, with weights 91%
```

```python
cal, new, _, weight = runs[0]
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
left.scatter(bmi[new], fat[new], s=14, fc="none", ec="C2", label="came later")
left.scatter(bmi[cal], fat[cal], s=20 * weight[cal], c="C0", alpha=0.7, lw=0,
             label="calibration, by weight")
left.set(xlabel="body-mass index (standardized)", ylabel="blood fat (standardized)")
left.legend(loc="lower right")
right.plot([0.5, 0.95], [0.5, 0.95], "k:", lw=1, label="as claimed")
right.plot(levels, shares[..., 0].mean(1), "o-", c="C2", label="split conformal")
right.plot(levels, shares[..., 1].mean(1), "s-", c="C0", label="with weights")
right.set(xlabel="claimed coverage", ylabel="coverage of the new patients")
right.legend()
```

![The calibration patients with their weights among those who came later, and the coverage against the claimed level](../assets/gallery/covariate-shift.png){ width="1011" }

- `DensityRatio` sees only the inputs. It gives a large weight to the few early patients who look like the new ones, and the threshold follows them.
- The curves are means of 50 random draws of who came first.
- At the highest levels, some patients are so unlike the first ones that no finite interval can be promised. Theirs is infinite and counts as covered; the first lines silence the warning about it.

**Used here:** [`DensityRatio`][torchregress.test_time.DensityRatio], [`SplitConformal`][torchregress.conformal.SplitConformal], [data that change](../guide/shift.md).
