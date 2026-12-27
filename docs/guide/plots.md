---
icon: lucide/chart-area
---

# Plots

Six functions draw a predictive distribution against the observed values. They need
matplotlib: `pip install "torchregress[viz]"`. Saving, styling and titles stay with matplotlib.

| Function | What it shows |
|:--|:--|
| [`plot_intervals`][torchregress.viz.plot_intervals] | Prediction intervals with the observed values, misses in orange |
| [`plot_pit`][torchregress.viz.plot_pit] | Histogram of the PIT values: flat when calibrated |
| [`plot_calibration`][torchregress.viz.plot_calibration] | Share of targets below each predicted quantile: on the diagonal when calibrated |
| [`plot_uncertainty`][torchregress.viz.plot_uncertainty] | Error against predicted spread, in bins of the spread |
| [`plot_corner`][torchregress.viz.plot_corner] | One joint prediction, target by target and pair by pair |
| [`plot_joint_diagnostics`][torchregress.viz.plot_joint_diagnostics] | Every calibration check of a joint prediction in one figure |

## One target

The four one-panel plots take `(prediction, y_true)`, like the metrics, draw on `ax` and return it.
Here a prediction with half the true spread is checked against the true one.

```python
import matplotlib.pyplot as plt
import torch
from torch.distributions import Normal

from torchregress.viz import (
    plot_calibration,
    plot_intervals,
    plot_pit,
    plot_uncertainty,
)

torch.manual_seed(0)
x = 10 * torch.rand(400)
sd = 0.2 + 0.1 * x  # the noise grows with x
y = torch.sin(x) + sd * torch.randn(400)
exact = Normal(torch.sin(x), sd)
narrow = Normal(torch.sin(x), 0.5 * sd)

fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
plot_intervals(narrow, y, x=x, alpha=0.1, ax=axes[0, 0])
plot_pit(narrow, y, ax=axes[0, 1])
plot_calibration(exact, y, label="Exact", ax=axes[1, 0])
plot_calibration(narrow, y, label="Half the spread", color="C2", ax=axes[1, 0])
plot_uncertainty(exact, y, label="Exact", ax=axes[1, 1])
plot_uncertainty(narrow, y, label="Half the spread", color="C2", ax=axes[1, 1])
```

![The four one-panel plots for a prediction with half the true spread](../assets/images/plots/one-target.png){ width="911" }

- **Intervals:** the 90% intervals cover far less than 90%.
- **PIT:** a U shape means too narrow, a hump too wide, a slope biased. The band holds 95% of the
  bars of a calibrated prediction.
- **Calibration:** the curve crosses the diagonal from above to below: the low quantiles are too
  high and the high ones too low.
- **Uncertainty:** the spread ranks the rows correctly, but the errors are twice as large as
  predicted. A flat curve would mean that the spread does not say which rows are hard.

Anything with an interval can be drawn: `plot_intervals((lower, upper), y)` takes the bounds
themselves. For a risk-coverage curve, plot the arrays of
[`risk_coverage_curve`][torchregress.metrics.risk_coverage_curve].

## Corner plots

[`plot_corner`][torchregress.viz.plot_corner] shows one row of a joint prediction: the marginal of
each target on the diagonal, the pairs below. It takes any distribution over a vector of targets, or
plain draws `[S, d]` from a sampler.

```python
from torch.distributions import MultivariateNormal
from torchregress.joint import JointConformal
from torchregress.viz import plot_corner

cov = torch.tensor([[1.0, 0.8, -0.3], [0.8, 1.5, -0.5], [-0.3, -0.5, 0.6]])
mean = torch.randn(600, 3)
y3 = MultivariateNormal(mean, cov).sample()
cal, test = (MultivariateNormal(m, cov) for m in mean.split(300))
region = JointConformal(alpha=0.1).fit(cal, y3[:300]).region(test)

fig, axes = plot_corner(
    test,
    row=0,
    truth=y3[300],
    region=region,
    others={"Prior": 2 * torch.randn(10_000, 3)},
    names=["$y_1$", "$y_2$ [m]", "$y_3$"],
)
```

![Corner plot of a correlated prediction with its true value, a conformal region and a prior](../assets/images/plots/corner.png){ width="695" }

A contour of mass 68% encloses 68% of the draws. The 1σ and 2σ ellipses of a two-dimensional Gaussian
hold less, 39.3% and 86.5%: for contours in that convention, the default of `corner`, pass
`levels=(0.393, 0.865)`. The legend states the levels.

`region=` outlines a conformal [`JointRegion`][torchregress.joint.JointRegion] of the same row. It is
not a contour: its 90% is the coverage over new rows, while the contours are the model's own
probabilities for this row. They agree only when the model is right.

## Diagnostics of a joint prediction

[`plot_joint_diagnostics`][torchregress.viz.plot_joint_diagnostics] runs every check of a joint
prediction on held-out rows. Orange marks a departure at the 5% level.

```python
from torchregress.viz import plot_joint_diagnostics

features = torch.randn(300, 2)
fig, axes = plot_joint_diagnostics(test, y3[300:], x=features, region=region)
```

![Diagnostics of a calibrated joint prediction](../assets/images/plots/joint-diagnostics.png){ width="1097" }

| Panel | Computed by |
|:------|:------------|
| Joint coverage: highest-density and TARP curves | [`hpd_level`][torchregress.metrics.hpd_level], [`tarp_level`][torchregress.metrics.tarp_level] |
| Predicted and observed correlation | [`dependence_error`][torchregress.metrics.dependence_error] |
| Location, scale, dependence and energy; PIT of each target | [`multivariate_ranks`][torchregress.metrics.multivariate_ranks], [`pit`][torchregress.metrics.pit] |
| Coverage and size of the regions (with `region`) | [`JointRegion`][torchregress.joint.JointRegion] |
| Coverage in slabs of `x` and given `x` (with `x`) | [`worst_slab_coverage`][torchregress.metrics.worst_slab_coverage], [`conditional_coverage_gap`][torchregress.metrics.conditional_coverage_gap] |

These checks average over rows, or over slabs of `x`. None certifies the prediction at one `x`.
[Several targets](several-targets.md) shows the same figure for a model that is wrong.

API: [viz](../api/viz.md).
