---
icon: lucide/move-right
---

# Data that change

The new data differ from the training data. What to do depends on what moved:

| What moved | Example | Tool |
| --- | --- | --- |
| The inputs, not the relation | a deeper survey, other customers | [`DensityRatio`][torchregress.test_time.DensityRatio] |
| How often each target occurs | more ill patients, with the same symptoms | [`LabelShift`][torchregress.test_time.LabelShift] |
| The relation, and labels keep coming | an instrument that ages | [`BayesianLinearHead`][torchregress.test_time.BayesianLinearHead] for the prediction, [`update`][torchregress.conformal.SplitConformal.update] for the intervals |

![Old and new rows when the inputs move, when the targets move, and when the relation between them moves](../assets/math/shifts.png){ width="861" }

The first two need no labels in the new data. Nothing without labels can follow a change of the
relation itself; [`experimental.drift`](experimental.md#intervals-for-a-relation-that-drifts) keeps
intervals valid for any change up to an amount that you state.

## The inputs moved

`DensityRatio` learns how much more common each input is in the new data. With these weights, a
calibration set drawn from the old data stands for the new data:

```python
import torch
from torch.distributions import Normal
from torchregress.conformal import SplitConformal
from torchregress.metrics import coverage
from torchregress.test_time import DensityRatio

torch.manual_seed(0)


def sample(n, centre):
    x = centre + torch.randn(n, 1)
    return x, x + (0.3 + 0.4 * x.abs()) * torch.randn(n, 1)  # noisier away from 0


x_cal, y_cal = sample(4000, 0.0)
x_new, y_new = sample(4000, 1.0)
model = lambda x: Normal(x, 0.6)  # knows the line, not the noise

plain = SplitConformal(alpha=0.1).fit(model(x_cal), y_cal)
ratio = DensityRatio().fit(x_cal, x_new)  # inputs only
weighted = SplitConformal(alpha=0.1).fit(model(x_cal), y_cal, weights=ratio(x_cal))

before = plain(model(x_new))
after = weighted(model(x_new), test_weights=ratio(x_new))
for name, cp in {"plain": before, "weighted": after}.items():
    print(f"{name:8} 90% intervals hold {coverage(cp, y_new):.0%}")
```

```text
plain    90% intervals hold 83%
weighted 90% intervals hold 90%
```

The same weights correct a training loss (`weights=`), and any average over the old rows. They cannot
help where the new inputs have no old neighbours: look at the effective number of rows,
`w.sum() ** 2 / w.square().sum()`. The example
[Intervals for patients of another kind](../examples/covariate-shift.md) shows the weights.

## The frequencies moved

Under label shift each target still looks the same, but some targets are more common. `LabelShift`
compares the predictions for old and new rows, and moves every prediction accordingly. Calibrated
predictions are required, so [recalibrate](calibration.md) first.

```python
from torchregress.metrics import nll
from torchregress.test_time import LabelShift

y_old, y_new = torch.randn(2000), 1.5 + 0.5 * torch.randn(2000)
x_old, x_new = y_old + torch.randn(2000), y_new + torch.randn(2000)
model = lambda x: Normal(x / 2, 0.5**0.5)  # exact for the old frequencies

shift = LabelShift().fit(model(x_old), model(x_new))
for name, pred in {"as it is": model(x_new), "shifted": shift(model(x_new))}.items():
    inside = coverage(pred, y_new, alpha=0.1)
    print(f"{name:8}  nll {nll(pred, y_new):.2f}  90% intervals hold {inside:.0%}")
```

```text
as it is  nll 1.43  90% intervals hold 77%
shifted   nll 0.68  90% intervals hold 95%
```

## The relation drifts

When labels keep arriving, let a small Bayesian layer follow them on top of a frozen network. Its
input can be the last hidden layer, or the old prediction itself. `forgetting=0.99` remembers about
the last 100 rows.

```python
from torchregress.metrics import mse
from torchregress.test_time import BayesianLinearHead

old_pred = torch.randn(2000)            # what the frozen model predicts
gain = 1 + torch.arange(2000) / 2000    # the true gain slowly doubles
labels = gain * old_pred + 0.1 * torch.randn(2000)

chunks = list(zip(old_pred[:, None].split(20), labels.split(20)))
head = BayesianLinearHead(forgetting=0.99).fit(*chunks[0])
scores = []
for features, y in chunks[1:]:
    pred = head.distribution(features)  # predict first, then learn
    scores.append([mse(old, y) for old in (features[:, 0], pred.mean)])
    scores[-1].append(coverage(pred, y, alpha=0.1))
    head.update(features, y)

frozen, adapted, inside = torch.tensor(scores).mean(0)
print(f"mean squared error: frozen {frozen:.3f}, adapted {adapted:.3f}")
print(f"90% intervals hold {inside:.0%}")
```

```text
mean squared error: frozen 0.365, adapted 0.013
90% intervals hold 90%
```

## Intervals for a stream

A conformal predictor promises its coverage for rows like those that calibrated it. With `update` it
keeps learning: a new target outside its interval widens the intervals that follow, and one inside
narrows them a little. The share outside then returns to `alpha`, whatever happens to the data
([C9](../math/conformal.md#eq-conformal-stream)), here for the frozen model of the last example:

```python
cp = SplitConformal(alpha=0.1).fit(old_pred[:200], labels[:200])
print(f"as calibrated: {coverage(cp(old_pred[200:]), labels[200:]):.0%} inside")

inside = []
for pred, y in zip(old_pred[200:].split(1), labels[200:].split(1)):
    inside.append(coverage(cp(pred), y))  # predict first, then learn
    cp.update(pred, y)
print(f"with update: {torch.stack(inside).mean():.0%} inside")
```

```text
as calibrated: 32% inside
with update: 85% inside
```

`update` stays a little below 90% here, because it runs behind errors that never stop growing, less
so with a larger `rate=`. These intervals are wide, because `update` leaves the prediction alone. Calibrate and update on `head.distribution(features)` instead, and they
cover 90% with a quarter of the width. Every predictor with one threshold has `update` (not
[`CVPlus`][torchregress.conformal.CVPlus]), and so has
[`ConformalRegressor`][torchregress.estimators.ConformalRegressor]. Example:
[a time series](../examples/time-series.md).

Definitions: [shift](../math/calibration.md#covariate-shift). API:
[test_time](../api/test_time.md), [conformal](../api/conformal.md).
