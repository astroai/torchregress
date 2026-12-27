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
for name, score in report(pred, y[test], alpha=0.1).items():
    print(f"{name:17} {score:.3f}")
```

```text
nll               0.880
crps              0.235
calibration_error 0.073
pit_ks            0.151
rmse              0.437
r2                0.685
bias              0.028
mae               0.323
nmad              0.293
alpha             0.100
coverage          0.872
interval_width    1.175
interval_score    2.222
```

The histogram of the PIT values names the problem:

[![PIT histograms of four predictions: too sure, as fitted, not sure enough, and too high](../assets/gallery/pit-diagnostics.png){ width="1111" }](../examples/pit-diagnostics.md)

[`plot_pit`][torchregress.viz.plot_pit] draws yours, and
[`plot_calibration`][torchregress.viz.plot_calibration] the share of targets below each quantile.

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
    print(f"{name:20}  nll {r['nll']:.2f}  "
          f"calibration error {r['calibration_error']:.3f}  "
          f"90% intervals hold {r['coverage']:.0%}")
```

```text
network               nll 0.88  calibration error 0.073  90% intervals hold 87%
one number            nll 0.71  calibration error 0.085  90% intervals hold 92%
one map               nll 0.44  calibration error 0.009  90% intervals hold 92%
one map per bin of x  nll 0.39  calibration error 0.007  90% intervals hold 91%
```

The noise is skewed and the head is Gaussian, so a wider Gaussian is not enough here: the map also
changes the shape.

| Held-out rows show | Use | Rows |
|:--|:--|:--|
| intervals too narrow or too wide everywhere | [`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler] | 100 |
| the sharpest predictions worse than the others | the same with `floor=True` or `power=True` | 300 |
| the wrong shape | [`PITCalibrator`][torchregress.calibration.PITCalibrator] | 500 |
| errors that depend on the input, or on the width | [`BinnedPITCalibrator`][torchregress.calibration.BinnedPITCalibrator] | 200 per bin |
| a [`Histogram`][torchregress.distributions.Histogram] with mass in the wrong bins, near or far | [`DirichletCalibrator`][torchregress.calibration.DirichletCalibrator] | 200, and K² to move mass between K bins |
| means in the right order but biased | [`IsotonicMeanCalibrator`][torchregress.calibration.IsotonicMeanCalibrator] | 300 |
| several targets with the wrong dependence | [`LatentRecalibrator`][torchregress.joint.LatentRecalibrator], [`ScaleRecalibrator`][torchregress.joint.ScaleRecalibrator] | 1,000 |

The numbers of rows are rough guides.

## Notes

- **Each step needs its own rows.** The training rows look better than new ones, and so do rows
  that an earlier step was fitted on. A conformal step after a calibrator can share its rows with
  `folds=5`, as in [this chain](../examples/repair-chain.md).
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
