---
icon: lucide/rocket
---

# Quick start

Predict a distribution instead of a number, score it, and make the coverage of its intervals a
guarantee. The blocks run from top to bottom, best in a notebook, after

```bash
pip install "torchregress[viz]" scikit-learn
```

## Train

The data ship with scikit-learn: 442 patients, 10 inputs, and the progression of their disease one
year later.

```python
import torch
import torchregress as tr
from sklearn.datasets import load_diabetes

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X = (X - X.mean(0)) / X.std(0)                # [442, 10]
y = ((y - y.mean()) / y.std()).unsqueeze(-1)  # [442, 1]

torch.manual_seed(0)
train, cal, test = torch.randperm(len(X)).split([240, 100, 102])

net = torch.nn.Sequential(
    torch.nn.Linear(10, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 2),  # a mean and a spread per row
)
loss_fn = tr.GaussianNLLLoss()
opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=3e-2)
for _ in range(200):
    opt.zero_grad()
    loss_fn(net(X[train]), y[train]).backward()
    opt.step()
```

A loss is a PyTorch module, called with the output of the network and the target. This one is the
likelihood of a Gaussian ([definition](../math/likelihood.md#eq-gaussian-nll)), so the network also
learns how far off it is.

## Predict

```python
def predict(rows):
    with torch.no_grad():
        return loss_fn.distribution(net(X[rows]))  # a torch.distributions.Normal


pred = predict(test)
for i in range(3):
    print(f"patient {i}: {pred.mean[i, 0]:5.2f} ± {pred.stddev[i, 0]:.2f}, "
          f"observed {y[test][i, 0]:5.2f}")
print(f"CRPS {tr.crps(pred, y[test]):.3f}, "
      f"90% intervals hold {tr.coverage(pred, y[test], alpha=0.1):.0%} of the patients")
```

```text
patient 0:  0.67 ± 0.81, observed -0.69
patient 1: -0.60 ± 0.51, observed  0.37
patient 2:  1.31 ± 0.50, observed  1.30
CRPS 0.399, 90% intervals hold 84% of the patients
```

A prediction is a [`torch.distributions`](https://pytorch.org/docs/stable/distributions.html)
object: it has a mean, quantiles and draws, and [the scores](../guide/metrics.md) take it as it is.

The intervals should hold 90% of the new patients. A network trained on 240 rows is a little too sure
of itself.

## Guarantee

[`SplitConformal`][torchregress.conformal.SplitConformal] rescales the intervals on patients that the
network has not seen. They then contain at least 90% of new ones on average, however wrong the network
is ([why](../math/conformal.md#eq-conformal-coverage)):

```python
from torchregress.metrics import interval_width

cp = tr.SplitConformal(alpha=0.1).fit(predict(cal), y[cal])
safe = cp(pred)                # the same prediction, with intervals that hold
low, high = tr.interval(safe)  # each [102, 1]
wider = interval_width(safe) / interval_width(pred, alpha=0.1)
print(f"90% intervals now hold {tr.coverage(safe, y[test]):.0%}, "
      f"and are {wider:.2f} times as wide")
```

```text
90% intervals now hold 92%, and are 1.22 times as wide
```

```python
import matplotlib.pyplot as plt
from torchregress.viz import plot_intervals

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
plot_intervals(pred, y[test], ax=axes[0])
plot_intervals(safe, y[test], ax=axes[1])
```

![90% intervals of the test patients, from the network and after conformal prediction](../assets/images/plots/quickstart.png){ width="903" }

They stay widest for the patients that the network was least sure about.

## Or in one call

If you have a table and no network of your own, [`JointRegressor`][torchregress.joint.JointRegressor]
does all of this: it trains a residual network with early stopping, recalibrates it, and keeps rows
aside for the guarantee.

```python
rows = torch.cat([train, cal])
model = tr.JointRegressor("gaussian").fit(X[rows], y[rows])
auto = model.predict(X[test])              # a distribution per patient
region = model.region(X[test], alpha=0.1)  # intervals that hold
print(f"CRPS {tr.crps(auto, y[test]):.3f}, "
      f"90% intervals hold {tr.coverage(region, y[test]):.0%}")
```

```text
CRPS 0.403, 90% intervals hold 90%
```

`"mixture"` allows skewed and two-peaked predictions. `JointRegressor()`, with no argument, trains
several kinds of network, with few rows a Gaussian process too, and weights them by their score on
held-out rows: usually the best choice, in a minute or two instead of a second. All of them take
[several targets](../guide/several-targets.md) at once.

## Next

- [Choose a method](choose.md): from your problem to the loss or method to start with.
- [Cookbook](../cookbook.md): quantiles, outliers, ensembles and several targets, next to the
  scikit-learn, MAPIE or torchmetrics code.
- [Examples](../examples/index.md): figures, most of them on real data, and the code that draws them.
- [Concepts](concepts.md): the ideas and the conventions behind every call.
