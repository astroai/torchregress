---
icon: lucide/wrench
---

# In practice

## A first model in five steps

1. **Split four ways:** training, validation (early stopping, choices), calibration (temperature,
   conformal thresholds) and test (the numbers you report). Rows that belong together, such as two
   visits of one patient, go to the same side.
2. **Standardize** the inputs and the targets with the mean and scale of the training rows. A torch
   `Transform` holds the units: `units.inv(y)` for training, and
   [`propagate(units, pred)`][torchregress.distributions.propagate] for the prediction. For dates
   and positions, whose digits single precision does not hold, compute the units and
   `units.inv(y)` in double precision: the prediction then has it too.
3. **Fit a baseline** with squared error, and check that it beats a constant and a linear model.
4. **Predict a distribution**, Gaussian first, and compare [`nll`][torchregress.metrics.nll] and
   [`crps`][torchregress.metrics.crps] with the baseline. The mean should not get worse.
5. **Calibrate** on the calibration rows. Then report on the test rows: the error and a proper score
   of the prediction ([`report`][torchregress.metrics.report] prints them together), and the coverage
   and the width of the calibrated intervals.

```python
import torch
from torch.distributions import AffineTransform
from torchregress.conformal import SplitConformal
from torchregress.distributions import propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import coverage, interval_width, report

torch.manual_seed(0)
x = torch.randn(4000, 3)
curve = 50 + 0.8 * (x[:, :1] + 0.5 * x[:, 1:2] ** 2)
y = curve + 0.2 * x[:, 2:].exp() * torch.randn(4000, 1)
y[::10] = float("nan")  # 10% of the targets are missing
seen = y.isfinite()
fit, cal, test = slice(0, 2500), slice(2500, 3250), slice(3250, None)

known = y[fit][seen[fit]]
units = AffineTransform(known.mean(), known.std())  # from standardized values to y
loss_fn = GaussianNLLLoss()
net = torch.nn.Sequential(
    torch.nn.Linear(3, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2)
)
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
for _ in range(500):
    opt.zero_grad()
    loss_fn(net(x[fit]), units.inv(y[fit]), mask=seen[fit]).backward()
    opt.step()


@torch.no_grad()
def predict(x):  # in the units of y
    return propagate(units, loss_fn.distribution(net(x)))


pred = predict(x[test])
for name, score in report(pred, y[test], mask=seen[test]).items():
    print(f"{name:18} {score:.3f}")

rows = seen[cal][:, 0]
out = SplitConformal(alpha=0.1).fit(predict(x[cal][rows]), y[cal][rows])(pred)
inside = coverage(out, y[test], mask=seen[test])
width = interval_width(out, mask=seen[test])
print(f"calibrated 90% intervals hold {inside:.0%}, mean width {width:.2f}")
```

```text
nll                -0.196
crps               0.179
calibration_error  0.006
pit_ks             0.020
rmse               0.468
r2                 0.806
bias               -0.002
mae                0.256
nmad               0.183
alpha              0.100
coverage           0.899
interval_width     1.112
interval_score     1.332
calibrated 90% intervals hold 89%, mean width 1.06
```

Compare models by the scores of their own predictions, and use the conformal step for the intervals.
Every loss and metric takes `mask` (true where the target was observed; the other values may be NaN)
and `weights`.

Any `torch.nn.Module` can take the place of the small network. For a table,
[`JointRegressor`][torchregress.joint.JointRegressor] takes all five steps in
[one call](../getting-started/quickstart.md#or-in-one-call), which makes it a good baseline too. For
tables with many columns there is a transformer, [`FTTransformer`][torchregress.models.FTTransformer], whose
[`FeatureTokenizer`][torchregress.models.FeatureTokenizer] makes one token per column. Boosted trees
and other fitted models join through
[their predictions](distributions.md#predictions-you-already-have).

## When something looks wrong

| You see | It is often | Try |
|:--|:--|:--|
| `NaN` in the loss | targets with NaN and no mask (a weight of 0 is not enough), or a learning rate that is too high | `mask=y.isfinite()`, a lower rate, `torch.nn.utils.clip_grad_norm_` |
| `Expected parameter …` | a network with NaN outputs, or NaN for rows without a value | a lower rate; `validate_args=False` for rows without a value |
| `… NaN in y` | calibration rows with missing targets | leave them out, as above, or `mask=` where `fit` takes one |
| `… outside the support` | zeros under a `LogNormal`, negative counts | another family, or [`censor`][torchregress.distributions.censor] for limits |
| `target has shape …` | `[N]` against `[N, D]`, which would broadcast in plain PyTorch | give both the same shape; only `[N]` and `[N, 1]` match |
| A mean that is worse than with squared error | the variance head explains large errors away | [`BetaNLLLoss`][torchregress.losses.BetaNLLLoss], or [`FaithfulGaussianLoss`][torchregress.losses.FaithfulGaussianLoss] with a spread head that sends [no gradient](../math/likelihood.md#eq-faithful) into the shared layers |
| A good training score, a bad test score | an over-confident variance | early stopping, weight decay, an [ensemble](ensembles.md), [recalibration](calibration.md) |
| Right coverage on average, wrong in groups | one threshold for all rows | a predicted spread, `groups=`, `x=` in [Intervals](intervals.md#coverage-where-you-need-it) |
| `… too few calibration rows` | fewer than `1 / alpha - 1` of them, in all or in a group | a larger `alpha`, fewer groups, [`ConformalRegressor`][torchregress.estimators.ConformalRegressor] with `cv=` |
| Infinite intervals, with a warning | new rows unlike any calibration row, when weights correct for a [shift](shift.md) | labels for such rows |
| Coverage that drops on new data | the data changed | [Data that change](shift.md) |
| Zero, infinite or NaN scores of very small or large targets | PyTorch squares scales, which leaves the range of single precision beyond about 1e-19 and 1e19 | other units, or double precision |

## Speed

Losses, distribution operators and fitted post-hoc steps run on the GPU and inside
`torch.compile(fullgraph=True)`; a test checks each of them.

```python
@torch.compile
def step(x, y, mask):
    return loss_fn(net(x), units.inv(y), mask=mask)


step(x[:256], y[:256], seen[:256]).backward()
```

- Compile the network and the loss together, as above. Fit post-hoc steps outside of the compiled
  function: a fit runs once.
- On a GPU, move the loss too: `loss_fn.to(device)`. Levels, bin edges and weights per target are
  tensors of the loss, and the GPU waits for a copy of them at every step otherwise.
- [`JointRegressor`][torchregress.joint.JointRegressor] trains on the GPU if there is one, and
  predicts on the device of the rows that you give it: `model.predict(x.cuda())` for many rows.
- Under `torch.compile` and `torch.func.vmap`, and while a CUDA graph is captured, checks on tensor
  values are skipped. Run one batch without them first.
- PyTorch checks the parameters and the values of its distributions, and a GPU waits for each check.
  Once your code runs, `torch.distributions.Distribution.set_default_validate_args(False)` leaves
  them out.
- Not compiled: [`NormalizingFlowLoss`][torchregress.losses.NormalizingFlowLoss].
- Under `torch.autocast` only the network runs in half precision. Losses, metrics and fitted steps
  compute in single precision, also from predictions in half precision.
- Every `fit` works under `torch.no_grad()` and `torch.inference_mode()`, so a whole evaluation can
  stand inside one of them.
- Train an [ensemble](ensembles.md) as one batched network with `torch.func.vmap`, not in a loop:
  see [Compose predictions](compose.md#ensembles). `vmap(grad(loss))` gives the gradient of every row.
  PyTorch's own distributions need `validate_args=False` there.
- For a benchmark of what a distribution costs over squared error, see
  [Benchmarks](../benchmarks/index.md).
