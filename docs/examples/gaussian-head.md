---
icon: lucide/waves
---

# Predict a mean and a spread

A point prediction says nothing about how far off it may be; a Gaussian head predicts the spread too.

**Data.** [Engel's households](https://www.statsmodels.org/stable/datasets/generated/engel.html), from statsmodels: the income and the food expenditure of 235 working-class families in Belgium in 1857. 160 train, 75 test.

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
from torch.distributions import AffineTransform

from torchregress.distributions import interval, propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import coverage

table = sm.datasets.engel.load_pandas().data.sample(frac=1, random_state=0)
income, food = torch.tensor(table.to_numpy(), dtype=torch.float32).T[..., None]
units = AffineTransform(food[:160].mean(), food[:160].std())

loss_fn = GaussianNLLLoss()
torch.manual_seed(0)
net = torch.nn.Sequential(
    torch.nn.Linear(1, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 2),  # a mean and a spread
)
opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
for _ in range(300):
    opt.zero_grad()
    loss_fn(net(income[:160].log() - 6.8), units.inv(food[:160])).backward()
    opt.step()
```

The loss trains on a target of unit spread. `propagate` turns its prediction back into francs:

```python
def predict(income):
    with torch.no_grad():
        return propagate(units, loss_fn.distribution(net(income.log() - 6.8)))


for x in (500.0, 2000.0):
    pred = predict(torch.tensor([[x]]))
    mean, spread = pred.mean.item(), pred.stddev.item()
    print(f"income {x:4.0f}: {mean:4.0f} ± {spread:3.0f} francs on food")
for alpha in (0.5, 0.1):
    inside = coverage(predict(income[160:]), food[160:], alpha=alpha)
    print(f"{1 - alpha:.0%} intervals hold {inside:.0%} of the 75 test households")
```

```text
income  500:  344 ±  38 francs on food
income 2000: 1132 ± 184 francs on food
50% intervals hold 49% of the 75 test households
90% intervals hold 85% of the 75 test households
```

```python
grid = torch.linspace(380, 2600, 200)[:, None]
pred = predict(grid)

fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
for alpha, shade in [(0.1, 0.2), (0.5, 0.35)]:  # 90% and 50% intervals
    low, high = interval(pred, alpha=alpha)
    ax.fill_between(grid[:, 0], low[:, 0], high[:, 0], color="C0", alpha=shade, lw=0)
ax.plot(grid, pred.mean, c="C1", label="predicted mean, 50% and 90% intervals")
ax.scatter(income[:160], food[:160], s=5, c="0.6", label="training")
ax.scatter(income[160:], food[160:], s=9, c="k", label="test")
ax.set(xlabel="income [francs a year]", ylabel="spent on food [francs a year]")
ax.set(xlim=(350, 2650), ylim=(150, 1800))
ax.legend(loc="upper left")
```

![Food expenditure against income with the predicted mean and the 50% and 90% intervals, which widen with the income](../assets/gallery/gaussian-head.png){ width="711" }

- Rich families differ more in what they eat than poor ones, and the bands show it: the network learned a spread for each income.
- An interval should hold its share of new rows. [Reading a PIT histogram](pit-diagnostics.md) checks all levels at once.

**Used here:** [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [`propagate`][torchregress.distributions.propagate], [`interval`][torchregress.distributions.interval], [Gaussian likelihood](../math/likelihood.md#eq-gaussian-nll).
