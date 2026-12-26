---
icon: lucide/gauge
---

# Calibration

A prediction is calibrated when its probabilities match frequencies: 90% intervals hold 90% of the
targets, at every level. Networks that train for long are usually too sure of themselves.

## Check it

`report` scores predictions of held-out rows, and the PIT value \(F(y \mid x)\) of each target
shows what is wrong: over calibrated predictions these values are uniform.

```python
import torch
from torch.distributions import Exponential
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import report

torch.manual_seed(0)
x = 4 * torch.rand(4000, 1) - 2
y = torch.sin(2 * x) + 0.4 * Exponential(torch.ones_like(x)).sample()  # skewed noise
train, cal, test = slice(0, 150), slice(150, 1000), slice(1000, None)

loss_fn = GaussianNLLLoss()
net = torch.nn.Sequential(
    torch.nn.Linear(1, 128), torch.nn.SiLU(),
    torch.nn.Linear(128, 128), torch.nn.SiLU(),
    torch.nn.Linear(128, 2),
)
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(600):  # 150 rows and no early stopping
    opt.zero_grad()
    loss_fn(net(x[train]), y[train]).backward()
    opt.step()
with torch.no_grad():
    pred_cal, pred = (loss_fn.distribution(net(x[rows])) for rows in (cal, test))
print(report(pred, y[test], alpha=0.1))
```

| PIT histogram | The predictions are |
|:--|:--|
| flat | calibrated on average |
| U-shaped | too narrow |
| a hump in the middle | too wide |
| tilted | biased |

[`plot_pit`][torchregress.viz.plot_pit] and
[`plot_calibration`][torchregress.viz.plot_calibration] draw it; the gallery has
[an example](../examples/pit-diagnostics.md).

## Repair it

A calibrator is fitted on held-out rows, then called on predictions, and returns predictions:

```python
from torchregress.calibration import (
    BinnedPITCalibrator, PITCalibrator, VarianceTemperatureScaler
)

one_number = VarianceTemperatureScaler().fit(pred_cal, y[cal])
one_map = PITCalibrator().fit(pred_cal, y[cal])
map_per_bin = BinnedPITCalibrator(n_bins=4).fit(pred_cal, y[cal], x[cal])

steps = {
    "network": pred,
    "one number": one_number(pred),
    "one map": one_map(pred),
    "one map per bin of x": map_per_bin(pred, x[test]),
}
for name, p in steps.items():
    r = report(p, y[test], alpha=0.1)
    print(f"{name:21s} {r['nll']:.3f} {r['calibration_error']:.3f} {r['coverage']:.3f}")
```

| | NLL | Calibration error | Coverage at 90% |
|:--|--:|--:|--:|
| network | 0.880 | 0.073 | 0.872 |
| one number | 0.709 | 0.085 | 0.923 |
| one map | 0.437 | 0.009 | 0.925 |
| one map per bin of `x` | 0.386 | 0.007 | 0.911 |

The noise is skewed and the head is Gaussian, so a wider Gaussian is not enough here: the map also
changes the shape.

| Held-out rows show | Use | Rows |
|:--|:--|:--|
| intervals too narrow or too wide everywhere | [`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler] | 100 |
| the sharpest predictions worse than the others | the same with `floor=True` or `power=True` | 300 |
| the wrong shape | [`PITCalibrator`][torchregress.calibration.PITCalibrator] | 500 |
| errors that depend on the input, or on the width | [`BinnedPITCalibrator`][torchregress.calibration.BinnedPITCalibrator] | 200 per bin |
| a [`Histogram`][torchregress.distributions.Histogram] with mass in the wrong bins, near or far | [`DirichletCalibrator`][torchregress.calibration.DirichletCalibrator] | 2 K² for K bins, fewer with `penalty=[1, 10, 100]` |
| means in the right order but biased | [`IsotonicMeanCalibrator`][torchregress.calibration.IsotonicMeanCalibrator] | 300 |
| several targets with the wrong dependence | [`LatentRecalibrator`][torchregress.joint.LatentRecalibrator], [`ScaleRecalibrator`][torchregress.joint.ScaleRecalibrator] | 1,000 |

The numbers of rows are rough guides.

## Notes

- **Each step needs its own rows.** The training rows look better than new ones, and so do rows
  that an earlier step was fitted on. A conformal step after a calibrator can share its rows with
  `folds=5` ([Compose predictions](compose.md#post-hoc-steps-in-a-chain)).
- **Calibration is a repair, not a promise.** For a guaranteed coverage, end the chain with a
  [conformal step](intervals.md).
- **Calibrated on average is not calibrated everywhere.** A flat histogram can hide a region where
  the intervals are too wide and one where they are too narrow. Look at the PIT values in bins of
  the inputs, or at [`conditional_coverage_gap`][torchregress.metrics.conditional_coverage_gap].
- **Noisy labels** make good predictions look too narrow. Pass their variances as `target_var=` to
  `VarianceTemperatureScaler`, or compare `convolve(pred, noise)` with the labels
  ([Noisy labels and inputs](noise.md)).
- **Wrong labels** do the same. `VarianceTemperatureScaler` leaves out single ones that would decide
  its factor alone, and warns which rows they are. If 1% of the labels may be wrong, give
  `inlier_prob=0.99`.
- **Counts, limits and draws.** The two PIT calibrators take them too: a value with a probability
  of its own, such as a count, gets a new probability, and draws move to new places
  ([K2](../math/calibration.md#eq-pit-map)). The other calibrators need a continuous prediction.
- **To keep a fitted calibrator**, save its options and numbers with
  `torch.save(cal.state_dict(), path)`. `PITCalibrator().load_state_dict(torch.load(path))` gives
  it back. A saved state does not say which rows were used, so a conformal step fitted later cannot
  refuse them.
- **The distribution of a population** is the average of the predictive distributions,
  `mixture(pred, dim=0)`. A histogram of the predicted means is always too narrow.

Definitions: [recalibration](../math/calibration.md), [scoring rules](../math/scores.md). API:
[calibration](../api/calibration.md), [metrics](../api/metrics.md).
