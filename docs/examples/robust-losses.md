---
icon: lucide/shield
---

# Some labels are in the wrong unit

A tenth of the labs send their result in mmol/L instead of mg/dL, and nobody notices. A robust loss follows the majority; squared error meets every label halfway.

**Data.** The blood values of the 442 patients in the [diabetes data](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) of scikit-learn. LDL cholesterol is predicted from the total; some of its values are divided by 38.7, as if they were in mmol/L.

```python
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import load_diabetes

from torchregress import losses
from torchregress.metrics import mae

table = torch.tensor(load_diabetes(scaled=False).data)
total, ldl = table[:, 4], table[:, 5]  # mg/dL


def reported(share, seed=0):
    """The LDL values, a share of them in the wrong unit."""
    generator = torch.Generator().manual_seed(seed)
    wrong = torch.rand(442, generator=generator) < share
    return torch.where(wrong, ldl / 38.7, ldl)


def fit(labels, loss_fn):
    """The line with the smallest loss, as a function of the total."""
    line = torch.tensor([115.0, 0.0], dtype=torch.float64, requires_grad=True)
    predict = lambda x: line[0] + line[1] * (x - 190) / 35
    opt = torch.optim.LBFGS([line], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn(predict(total), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return lambda x: predict(x).detach()
```

The scale of a robust loss is in the units of the target: errors much larger than it are taken for mistakes.

```python
loss_fns = {
    "squared error": losses.WeightedMSELoss(),
    "Huber": losses.WeightedHuberLoss(delta=15),
    "Tukey": losses.TukeyBiweightLoss(c=60),
}
shares = [0.0, 0.1, 0.2, 0.3, 0.4]
error = {}
for name, loss_fn in loss_fns.items():
    error[name] = [
        sum(mae(fit(reported(s, seed), loss_fn)(total), ldl) for seed in range(10)) / 10
        for s in shares
    ]
    print(f"{name:14}" + "".join(f"{e:6.1f}" for e in error[name]))
```

```text
squared error   10.0  15.0  24.0  33.6  44.5
Huber            9.9  10.2  10.9  12.7  17.6
Tukey            9.9   9.9   9.9   9.9  10.0
```

```python
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
labels = reported(0.2)
wrong = labels != ldl
left.scatter(total[~wrong], labels[~wrong], s=7, c="0.7", lw=0)
left.scatter(total[wrong], labels[wrong], s=12, c="C4", marker="x", lw=0.9)
left.text(250, 13, "in mmol/L by mistake", c="C4", fontsize=9)
ends = torch.tensor([100.0, 300.0])
for (name, loss_fn), color in zip(loss_fns.items(), ["C2", "C1", "C0"]):
    left.plot(ends, fit(labels, loss_fn)(ends), c=color, lw=2, label=name)
    right.plot([100 * s for s in shares], error[name], "o-", c=color, label=name)
left.set(xlabel="total cholesterol (mg/dL)", ylabel="LDL cholesterol as reported")
left.legend(loc="upper left")
right.set(xlabel="labels in the wrong unit (%)", ylabel="mean error (mg/dL)", ylim=0)
```

![Lines fitted by three losses to labels of which a fifth are wrong, and their errors on the correct values](../assets/gallery/robust-losses.png){ width="1011" }

- With clean labels all three do the same, so little is lost by choosing a robust one.
- Huber lets a wrong label pull with a constant force; Tukey gives it none once it is further off than `c`.
- The losses train any network in the same way. If you need the noise too, a [Student-t head](../guide/noise.md) is robust and predicts a distribution.

**Used here:** [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss], [`TukeyBiweightLoss`][torchregress.losses.TukeyBiweightLoss], [`mae`][torchregress.metrics.mae], [robust estimation](../math/robust.md).
