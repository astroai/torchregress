---
icon: lucide/gauge
---

# Repair a model that is too sure

Boosted trees know their training rows too well, so the error on these rows is a poor guess of the error on new ones. A hundred held-out rows repair it.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. 200 train, 100 calibrate, 142 test.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor
from torch.distributions import Normal

from torchregress.calibration import PITCalibrator, VarianceTemperatureScaler
from torchregress.metrics import coverage, crps, rmse
from torchregress.viz import plot_calibration

X, y = load_diabetes(return_X_y=True)
torch.manual_seed(0)
train, cal, test = torch.randperm(442).split([200, 100, 142])
trees = GradientBoostingRegressor(random_state=0).fit(X[train], y[train])
point, y = torch.tensor(trees.predict(X)), torch.tensor(y)

raw = Normal(point, rmse(point[train], y[train]))  # one prediction for each patient
pred_cal = Normal(point[cal], raw.stddev[cal])
pred = Normal(point[test], raw.stddev[test])
laws = {
    "error on the training rows": pred,
    "times one factor": VarianceTemperatureScaler().fit(pred_cal, y[cal])(pred),
    "through a map of the PIT": PITCalibrator().fit(pred_cal, y[cal])(pred),
}
for name, law in laws.items():
    inside = coverage(law, y[test], alpha=0.1)
    print(f"{name:27} crps {crps(law, y[test]):.1f}, 90% intervals hold {inside:.0%}")
```

```text
error on the training rows  crps 40.5, 90% intervals hold 36%
times one factor            crps 34.4, 90% intervals hold 93%
through a map of the PIT    crps 34.3, 90% intervals hold 89%
```

```python
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, layout="constrained")
for ax, (name, law), color in zip(axes, laws.items(), ["C2", "C0", "C1"]):
    plot_calibration(law, y[test], color=color, ax=ax)
    ax.set_title(name)
    ax.label_outer()
```

![Share of targets below each predicted quantile, before and after two repairs](../assets/gallery/recalibration.png){ width="979" }

- The curve shows which share of the targets is below each predicted quantile; on the diagonal it is the claimed one. Before the repair, 73% of the patients fall into the lowest or the highest tenth.
- One factor for all spreads is enough here, because the shape was right. A map of the PIT values can also repair a wrong shape or a bias, and needs more rows: a few hundred.
- Both give whole distributions, for any level and any score. For a guarantee on the intervals, add a [conformal step](repair-chain.md).

**Used here:** [`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler], [`PITCalibrator`][torchregress.calibration.PITCalibrator], [`plot_calibration`][torchregress.viz.plot_calibration], [definitions](../math/calibration.md).
