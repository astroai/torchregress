---
icon: lucide/scatter-chart
---

# Predict two blood values together

LDL is a part of the total cholesterol, so the two move together and one can never exceed the other. A joint prediction knows it; two separate intervals do not.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: both values in 442 patients, predicted from age, sex, body-mass index and blood pressure.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.distributions import condition, interval, marginal
from torchregress.joint import JointConformal
from torchregress.losses import MultivariateGaussianLoss
from torchregress.metrics import coverage

table = torch.tensor(load_diabetes(scaled=False).data).float()
X, Y = table[:, :4], table[:, [4, 5]] / 100  # total and LDL cholesterol, g/L
X = (X - X.mean(0)) / X.std(0)
torch.manual_seed(0)
train, cal, test = torch.randperm(442).split([200, 121, 121])

loss_fn = MultivariateGaussianLoss(n_targets=2)
net = torch.nn.Linear(4, loss_fn.n_outputs)  # or any network
opt = torch.optim.Adam(net.parameters(), lr=0.03)
for _ in range(300):
    opt.zero_grad()
    loss_fn(net(X[train]), Y[train]).backward()
    opt.step()
pred_cal, pred = (loss_fn.distribution(net(X[rows]).detach()) for rows in (cal, test))
```

A conformal step turns the prediction into regions that hold both values of 90% of the patients. And once the total is measured, `condition` says what is left to know about the LDL.

```python
Y_test = Y[test]
region = JointConformal(alpha=0.1).fit(pred_cal, Y[cal]).region(pred)
before = marginal(pred, 1)
after = marginal(condition(pred, 0, Y_test[:, 0]), 0)
print(f"both values inside the region: {coverage(region, Y_test):.0%}")
print(f"LDL known to {before.stddev.mean():.2f} g/L")
print(f"once the total is measured, to {after.stddev.mean():.2f} g/L")
```

```text
both values inside the region: 92%
LDL known to 0.29 g/L
once the total is measured, to 0.12 g/L
```

```python
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
angle = torch.linspace(0, 2 * torch.pi, 200)
circle = torch.stack([angle.cos(), angle.sin()])  # the region is an ellipse
ellipse = pred.mean[0, :, None] + region.threshold[0] * pred.scale_tril[0] @ circle
left.fill(*ellipse, color="C0", alpha=0.15)
left.plot(*ellipse, c="C0", lw=2, label="90% region for both")
low, high = (edge[0] for edge in interval(pred, alpha=0.05))
box = plt.Rectangle(low, *(high - low), fill=False, ec="C2", ls="--", lw=1.5)
box.set_label("two 95% intervals")
left.add_patch(box)
left.fill([0.5, 0.5, 2.9], [0.5, 2.9, 2.9], c="0.92", lw=0, zorder=0)
left.text(0.7, 2.1, "impossible: LDL\nabove the total", fontsize=9, c="0.4")
left.scatter(*Y_test.T, s=6, c="0.55", lw=0, zorder=1, label="all test patients")
left.plot(*Y_test[0], "*", c="C0", ms=13, mec="w")
left.set(xlabel="total cholesterol (g/L)", ylabel="LDL cholesterol (g/L)")
left.set(xlim=(0.6, 3.1), ylim=(0.1, 2.4), title="one patient")
left.legend(loc="lower right")

some = range(24)
for law, name, style in [
    (before, "before", dict(color="C2", alpha=0.35)),
    (after, "once the total is known", dict(color="C0", alpha=0.8)),
]:
    low, high = (end[some] for end in interval(law, alpha=0.1))
    right.vlines(some, low, high, lw=5, label=name, **style)
right.scatter(some, Y_test[some, 1], s=14, c="k", zorder=3, label="measured")
right.set(xlabel="patients", ylabel="LDL cholesterol (g/L)", ylim=(0, 2.6), xticks=[])
right.legend(loc="upper left", ncols=3)
```

![The joint region of one patient beside a box of two intervals, and the LDL of 24 patients before and after the total is known](../assets/gallery/joint-targets.png){ width="993" }

- The box of two intervals has room for an LDL above the total, and misses real pairs at its corners.
- Knowing one value narrows the other to less than half. Two separate models cannot do that.
- For more than two targets, or shapes that are not Gaussian, [`JointRegressor`][torchregress.joint.JointRegressor] trains and calibrates such a model in one call.

**Used here:** [`MultivariateGaussianLoss`][torchregress.losses.MultivariateGaussianLoss], [`JointConformal`][torchregress.joint.JointConformal], [`condition`][torchregress.distributions.condition], [`marginal`][torchregress.distributions.marginal], [several targets](../guide/several-targets.md).
