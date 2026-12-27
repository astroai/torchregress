---
icon: lucide/ruler
---

# Intervals with coverage

Conformal prediction moves the intervals of a model until they hold the share of new targets that
you ask for. It needs rows that the model was not trained on, and assumes nothing about the model
or the noise.

![Sorted scores with the threshold, the intervals of new rows, and the coverage of one calibration set of 60, 250 and 1000 rows](../assets/math/split.png){ width="861" }

```python
import torch
from torchregress.conformal import SplitConformal
from torchregress.distributions import interval
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import coverage

torch.manual_seed(0)
x = 4 * torch.rand(4000, 1) - 2
y = torch.sin(2 * x) + (0.1 + 0.3 * x.abs()) * torch.randn_like(x)
train, cal, test = slice(0, 1000), slice(1000, 1500), slice(1500, None)

loss_fn = GaussianNLLLoss()
net = torch.nn.Sequential(
    torch.nn.Linear(1, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 2),
)
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for _ in range(500):
    opt.zero_grad()
    loss_fn(net(x[train]), y[train]).backward()
    opt.step()
with torch.no_grad():
    pred_cal, pred = (loss_fn.distribution(net(x[rows])) for rows in (cal, test))

conformal = SplitConformal(alpha=0.1).fit(pred_cal, y[cal])
out = conformal(pred)      # a distribution again, moved onto the conformal interval
low, high = interval(out)  # at the calibrated level
print(f"the network alone covers {coverage(pred, y[test], alpha=0.1):.1%}")
print(f"with the conformal step, {coverage((low, high), y[test]):.1%}")
```

```text
the network alone covers 88.2%
with the conformal step, 91.5%
```

## Which predictor

| The model gives | Predictor | Its interval |
|:--|:--|:--|
| points | [`SplitConformal`][torchregress.conformal.SplitConformal] | the same width everywhere |
| a mean and a spread | `SplitConformal` | the width follows the spread |
| quantiles | [`CQR`][torchregress.conformal.CQR] | both ends move by one amount |
| a full distribution | [`DistributionalConformal`][torchregress.conformal.DistributionalConformal] | the central interval at another level |
| several modes, or bins | [`CTI`][torchregress.conformal.CTI] | the smallest set, in several pieces if need be |
| several targets | [`JointConformal`][torchregress.joint.JointConformal] | a region for the whole vector: [Several targets](several-targets.md) |

All of them keep the promise on average. They differ in width, and in who gets the coverage. Here
the network's output is used in each of these ways, and coverage is split between quiet inputs and
noisy ones (\(|x| > 1.5\)):

```python
from torchregress.conformal import CQR, CTI, DistributionalConformal
from torchregress.distributions import contains
from torchregress.metrics import coverage_by_group, interval_width

points_cal, points = pred_cal.mean, pred.mean
local = SplitConformal(0.1).fit(points_cal, y[cal], x=x[cal])
calibrated = {
    "points": SplitConformal(0.1).fit(points_cal, y[cal])(points),
    "points, local": local(points, x=x[test]),
    "mean and spread": out,
    "CQR": CQR(0.1).fit(pred_cal, y[cal])(pred),
    "DistributionalConformal": DistributionalConformal(0.1).fit(pred_cal, y[cal])(pred),
    "CTI": CTI(0.1).fit(pred_cal, y[cal])(pred),
}
noisy = (x[test, 0].abs() > 1.5).long()
print(f"{'coverage':23}  all    quiet  noisy  width")
for name, c in calibrated.items():
    quiet, loud = coverage_by_group(contains(c, y[test]), noisy)["coverage"]
    every, width = coverage(c, y[test]), interval_width(c)
    print(f"{name:23}  {every:.1%}  {quiet:.1%}  {loud:.1%}  {width:.2f}")
```

```text
coverage                 all    quiet  noisy  width
points                   92.3%  96.3%  79.9%  1.61
points, local            92.2%  92.1%  92.4%  1.50
mean and spread          91.5%  91.3%  92.1%  1.40
CQR                      92.2%  92.6%  90.9%  1.42
DistributionalConformal  91.5%  91.3%  92.1%  1.40
CTI                      92.4%  93.6%  88.5%  1.38
```

With points alone, the noisy inputs pay for the quiet ones. A model of the noise repairs this, and
gives narrower intervals.

## Coverage where you need it

| Coverage should hold | Pass to `fit` and to the call |
|:--|:--|
| in each known group | `groups=`, one integer per row |
| near each input | `x=`, features: the calibration rows near a new row count more |
| for new inputs that are spread differently | `weights=` and `test_weights=` from a [`DensityRatio`][torchregress.test_time.DensityRatio]: [Shifted inputs](shift.md) |
| while the relation of `y` to `x` drifts, up to a stated amount | [`experimental.drift`](experimental.md) |

In a time series or another stream, `cp.update(pred, y)` after each new target keeps the coverage over
time, however the data drift: [Intervals for a stream](shift.md#intervals-for-a-stream).

For several targets, `per_target=True` makes each interval cover its own target. By default, the
intervals of a row together cover its whole vector, each with a width in the units of its target.

For a score that none of these classes has, \(\{y : s(x, y) \le q\}\) covers just as well, with \(q\) the
[`finite_sample_quantile(scores, alpha)`][torchregress.conformal.finite_sample_quantile] of the scores
of the calibration rows.

## Few rows

Rows held out for calibration are lost to training. With `cv=`,
[`ConformalRegressor`][torchregress.estimators.ConformalRegressor] scores each row with a model
trained without it, and no row is held out. It takes any model with `fit` and `predict`:

```python
from sklearn.ensemble import RandomForestRegressor
from torchregress import ConformalRegressor

forest = RandomForestRegressor(min_samples_leaf=10, random_state=0)
model = ConformalRegressor(forest, SplitConformal(alpha=0.1), cv=5)
low, high = model.fit(x[:200], y[:200, 0]).predict_interval(x[test])
print(f"trained and calibrated on 200 rows: {coverage((low, high), y[test]):.0%}")
```

```text
trained and calibrated on 200 rows: 89%
```

[`CVPlus`][torchregress.conformal.CVPlus] does the same for networks that you train yourself. If
only a recalibration step shares its rows with the conformal one, pass `folds=5` to `fit` of the
predictor: it cross-fits that step ([Compose predictions](compose.md#post-hoc-steps-in-a-chain)).

## What is promised

A new row is covered with probability at least \(1 - \alpha\) ([C2](../math/conformal.md#eq-conformal-coverage)).

- **On average over rows**, and over calibration sets. For one calibration set of \(n\) rows the
  coverage scatters by about \(\sqrt{\alpha(1-\alpha)/n}\): 0.013 for 500 rows at 90%.
- **If the rows are exchangeable** with the new ones. Time series, spatial blocks and other
  populations are not; for a time series, `update` keeps an average over time instead
  ([C9](../math/conformal.md#eq-conformal-stream)).
- **If nothing was fitted on the calibration rows.** The steps of torchregress remember their rows,
  and `fit` raises when it meets them again. It cannot know the rows of your own network, nor those
  of a step before a `convolve`, a `mixture` or a table, which drop the record.
- **At the level of the fit.** `interval(out)` takes no other level. `quantile(out, q)` takes any, with
  no promise.
- **In other units too.** An interval follows `propagate(units, out)` and `marginal(out, j)`, and
  `censor(out, low=0.0)` cuts it at zero. The sets of `CTI` and the joint regions do not: change the
  units before you calibrate them.
- **With at least \(1/\alpha - 1\) rows**, per group if there are groups: 9 at 90%, 99 at 99%. With
  fewer, `fit` raises.
- **For counts, limits and exact zeros too.** An interval holds the values at its ends. If many
  targets share a value, it can cover more than \(1 - \alpha\), as one count more or less changes
  the coverage by a step.
- **With `cv=` or `folds=`**, what is proven is weaker, about \(1 - 2\alpha\)
  ([C8](../math/conformal.md#eq-cvplus-bound)); in practice coverage is close to \(1 - \alpha\).

Definitions: [conformal prediction](../math/conformal.md). API:
[conformal](../api/conformal.md), [estimators](../api/estimators.md).
