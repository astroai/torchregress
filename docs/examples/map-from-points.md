---
icon: lucide/map
---

# Draw a map from 300 points

The height is measured at 300 places. What is the land between them, and how sure is that? A Gaussian process gives a distribution for every place.

**Data.** The [land around the Jacksboro fault](https://matplotlib.org/stable/gallery/specialty_plots/topographic_hillshading.html) in Tennessee, which ships with Matplotlib: a height every 250 metres or so, of which the model sees 2%.

```python
import matplotlib.pyplot as plt
import torch
from matplotlib.cbook import get_sample_data
from matplotlib.ticker import PercentFormatter

from torchregress import JointRegressor, cdf, coverage, rmse

land = get_sample_data("jacksboro_fault_dem.npz")["elevation"][::3, ::3]
land = torch.tensor(land).float()  # metres
rows, cols = land.shape
place = torch.cartesian_prod(torch.arange(rows), torch.arange(cols)).float()
torch.manual_seed(0)
known = torch.randperm(len(place))[:300]

model = JointRegressor("gp", cv=5)  # five folds: every point trains and calibrates
model.fit(place[known], land.flatten()[known])
pred = model.predict(place)  # one distribution per place
```

How good is it where nobody has measured?

```python
truth = land.flatten()
print(f"typical error of the map: {rmse(pred, truth):.0f} m")
print(f"of the mean height: {truth.std():.0f} m")
hold = coverage(pred, truth, alpha=0.1)
print(f"90% intervals hold {hold:.0%} of {len(truth):,} heights")
```

```text
typical error of the map: 94 m
of the mean height: 162 m
90% intervals hold 90% of 15,525 heights
```

A distribution also answers other questions, such as the chance that a place lies above 600 m.

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
colours = dict(cmap="BrBG_r", vmin=200, vmax=1000)
axes[0].imshow(land, **colours)
heights = axes[1].imshow(pred.mean.reshape(rows, cols), **colours)
axes[1].scatter(place[known, 1], place[known, 0], s=4, c="k", lw=0)
fig.colorbar(heights, ax=axes[1], format="{x:.0f} m")
chance = 1 - cdf(pred, 600).reshape(rows, cols)
odds = axes[2].imshow(chance, cmap="Purples", vmin=0, vmax=1)
axes[2].contour(land, [600], colors="k", linewidths=0.6)
fig.colorbar(odds, ax=axes[2], format=PercentFormatter(1))
titles = "the land", "predicted from 300 points", "chance above 600 m (line: truth)"
for ax, title in zip(axes, titles):
    ax.set_title(title)
    ax.axis("off")
```

![The true land, the map predicted from 300 points, and the chance that a place lies above 600 metres with the true line at that height](../assets/gallery/map-from-points.png){ width="1110" }

- 300 points cannot show the small valleys, and the intervals allow for them.
- A wrong height does not raise a hill: the errors follow a [Student-t](../math/joint.md#a-gaussian-process-for-few-rows), and a point that disagrees with its neighbours weighs little.
- The inputs need not be places. For any table with few rows, `JointRegressor()` weighs such a process against several networks.

**Used here:** [`JointRegressor`][torchregress.joint.JointRegressor], [`cdf`][torchregress.distributions.cdf], [`coverage`][torchregress.metrics.coverage], [a Gaussian process for few rows](../math/joint.md#a-gaussian-process-for-few-rows).
