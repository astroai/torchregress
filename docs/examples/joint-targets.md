---
icon: lucide/scatter-chart
---

# Predict several targets together

Two targets that move together need one region, not two intervals; a Gaussian head with a covariance learns the link between them.

**Data.** The [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn: 442 patients, 10 inputs, disease progression one year later. Here the body-mass index and the progression are both predicted, from the other nine inputs.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress.joint import JointConformal
from torchregress.losses import MultivariateGaussianLoss
from torchregress.metrics import coverage

X, y = (torch.tensor(a, dtype=torch.float32) for a in load_diabetes(return_X_y=True))
X, y = X * len(X) ** 0.5, y[:, None]  # inputs of unit spread, one column for the target
Y = torch.cat([X[:, 2:3], (y - y.mean()) / y.std()], 1)  # body-mass index, progression
X = torch.cat([X[:, :2], X[:, 3:]], 1)
torch.manual_seed(0)
train, cal, test = torch.randperm(442).split([240, 100, 102])

loss_fn = MultivariateGaussianLoss(n_targets=2)
net = torch.nn.Sequential(
    torch.nn.Linear(9, 64), torch.nn.SiLU(), torch.nn.Linear(64, loss_fn.n_outputs)
)
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
for _ in range(80):
    opt.zero_grad()
    loss_fn(net(X[train]), Y[train]).backward()
    opt.step()
with torch.no_grad():
    pred_cal, pred = (loss_fn.distribution(net(X[rows])) for rows in (cal, test))

region = JointConformal(alpha=0.1).fit(pred_cal, Y[cal]).region(pred)
covered = coverage(region, Y[test])

angle = torch.linspace(0, 2 * torch.pi, 200)
circle = torch.stack([angle.cos(), angle.sin()])

fig, ax = plt.subplots(figsize=(5.4, 4.6))
for i, color in enumerate(["C0", "C1", "C2", "C3"]):  # each region is an ellipse
    outline = pred.mean[i, :, None] + region.threshold[i] * pred.scale_tril[i] @ circle
    ax.fill(*outline, color=color, alpha=0.12)
    ax.plot(*outline, c=color, lw=1.5)
    ax.plot(*Y[test][i], "*", c=color, ms=11)
ax.set(xlabel="body-mass index (standardized)", ylabel="disease progression (standardized)")
ax.set_title(f"90% regions of four patients (coverage of all 102: {covered:.2f})", fontsize=10)
```

![Tilted 90% regions of four patients with their true values](../assets/gallery/joint-targets.png)

- The regions tilt with the learned correlation: a patient with a high body-mass index tends to have a high progression.
- They hold both targets for 91% of the test patients. One interval per target would not promise that.

**Used here:** [`MultivariateGaussianLoss`][torchregress.losses.MultivariateGaussianLoss], [`JointConformal`][torchregress.joint.JointConformal], [several targets](../guide/several-targets.md).
