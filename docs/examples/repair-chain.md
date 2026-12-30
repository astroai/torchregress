---
icon: lucide/link
---

# From raw networks to intervals you can report

An ensemble, a temperature, a conformal step and a change of units: each takes a prediction and returns one, so the whole repair is a chain of calls.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. 200 patients train five networks, 140 calibrate the chain, 102 test it.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes
from torch.distributions import AffineTransform

from torchregress.calibration import VarianceTemperatureScaler
from torchregress.conformal import CQR
from torchregress.distributions import interval, mixture, propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import coverage

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]
torch.manual_seed(0)
train, cal, test = torch.randperm(442).split([200, 140, 102])
units = AffineTransform(y[train].mean(), y[train].std())
z = units.inv(y)  # the networks predict a target of unit spread


def fit(seed):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(10, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(100):
        opt.zero_grad()
        GaussianNLLLoss()(net(X[train]), z[train]).backward()
        opt.step()
    return lambda x: GaussianNLLLoss().distribution(net(x).detach())


members = [fit(seed) for seed in range(5)]
```

Every step after training is a function from predictions to predictions, fitted on the output of the step before:

```python
def ensemble(x):
    return mixture([member(x) for member in members])


temperature = VarianceTemperatureScaler().fit(ensemble(X[cal]), z[cal])
conformal = CQR(alpha=0.1).fit(temperature(ensemble(X[cal])), z[cal], folds=5)

one = members[0](X[test])
pooled = ensemble(X[test])
scaled = temperature(pooled)
kept = conformal(scaled)
final = propagate(units, kept)  # back to the units of the target

steps = {
    "one network": interval(one, alpha=0.1),
    "ensemble": interval(pooled, alpha=0.1),
    "temperature": interval(scaled, alpha=0.1),
    "conformal": interval(kept),
}
for name, (low, high) in steps.items():
    inside = coverage((low, high), z[test])
    print(f"{name:12} coverage {inside:.2f}  mean width {(high - low).mean():.2f}")
low, high = interval(final)
print(f"first patient: {low[0, 0]:.0f} to {high[0, 0]:.0f}")
```

```text
one network  coverage 0.82  mean width 1.91
ensemble     coverage 0.82  mean width 1.91
temperature  coverage 0.93  mean width 2.44
conformal    coverage 0.89  mean width 2.31
first patient: 73 to 315
```

```python
order = pooled.mean[:, 0].argsort()
fig, axes = plt.subplots(1, 4, figsize=(11, 3), sharey=True, layout="constrained")
for ax, (name, (low, high)) in zip(axes, steps.items()):
    missed = ((z[test] < low) | (z[test] > high))[order, 0]
    colors = ["C2" if out else "C0" for out in missed]
    low, high = low[order, 0], high[order, 0]
    ax.vlines(range(102), low, high, color=colors, lw=1.5, alpha=0.6)
    ax.scatter(range(102), z[test][order], s=4, c="k", zorder=3)
    ax.set(title=f"{name}: {1 - missed.float().mean():.0%} inside", xticks=[])
axes[0].set_ylabel("progression [standard deviations]")
```

![The 90% intervals of 102 patients after each step; the patients outside are in orange](../assets/gallery/repair-chain.png){ width="1111" }

- The networks are too sure of themselves: four patients in five are inside, not nine in ten. The temperature stretches all spreads by one factor; the conformal step then moves both ends of each interval by one amount, and with it comes the guarantee. Over twelve random splits the four steps cover 79%, 79%, 92% and 90%.
- `folds=5` lets both steps learn from the same 140 patients. Without it, the conformal step refuses rows on which the temperature was fitted.
- The change of units comes last and keeps the coverage: a patient is inside the interval in one unit when they are inside it in the other.

**Used here:** [`VarianceTemperatureScaler`][torchregress.calibration.VarianceTemperatureScaler], [`CQR`][torchregress.conformal.CQR], [`propagate`][torchregress.distributions.propagate], [post-hoc steps in a chain](../guide/compose.md#post-hoc-steps-in-a-chain).
