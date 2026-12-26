---
icon: lucide/chart-column
---

# Read a PIT histogram

The PIT value of a target is the predicted probability of a lower one. Over calibrated predictions these values are uniform, so a histogram shows at a glance what is wrong.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. Every patient is predicted by a model that has not seen them.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from sklearn.linear_model import BayesianRidge
from torch.distributions import Normal

from torchregress.metrics import crps
from torchregress.viz import plot_pit

X, y = load_diabetes(return_X_y=True)
mean, spread, target = [], [], torch.tensor(y)
for fold in range(5):  # cross-validation
    held_out = torch.arange(442) % 5 == fold
    model = BayesianRidge().fit(X[~held_out], y[~held_out])
    m, s = model.predict(X, return_std=True)
    mean.append(torch.where(held_out, torch.tensor(m), 0.0))
    spread.append(torch.where(held_out, torch.tensor(s), 0.0))
mean, spread = sum(mean), sum(spread)

cases = {
    "too sure": Normal(mean, 0.5 * spread),
    "as fitted": Normal(mean, spread),
    "not sure enough": Normal(mean, 2 * spread),
    "too high": Normal(mean + 0.7 * spread, spread),
}
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True, layout="constrained")
for ax, (name, law) in zip(axes, cases.items()):
    plot_pit(law, target, bins=10, ax=ax)
    ax.set_title(f"{name}: CRPS {crps(law, target):.1f}", fontsize=10)
    ax.label_outer()
```

![PIT histograms of four predictions: too sure, as fitted, not sure enough, and too high](../assets/gallery/pit-diagnostics.png){ width="1111" }

- Too small a spread puts the targets in the tails, a U; too large a one piles them up in the middle, a hump. A slope means that the predictions are too high or too low.
- The grey band holds 95% of the bars of a calibrated prediction with as many rows: what stays inside may be chance.
- The CRPS, a proper score, is lowest for the prediction as fitted. A flat histogram alone is not enough: it says nothing about how sharp a prediction is.

**Used here:** [`plot_pit`][torchregress.viz.plot_pit], [`pit`][torchregress.metrics.pit], [`crps`][torchregress.metrics.crps], [definitions](../math/scores.md).
