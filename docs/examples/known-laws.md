---
icon: lucide/scale
---

# Put in what you know

With few rows, what you know about the answer is worth as much as the data: a range goes in as a transform, a trend as a penalty.

**Data.** [Engel's households](https://www.statsmodels.org/stable/datasets/generated/engel.html), from statsmodels: the income and the food expenditure of 235 Belgian families in 1857. The fit sees 25 of them and is checked on the other 210. Two things are known before: food takes a share of the income between 0 and 1, and that share falls as the income rises (Engel's law).

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
from torch.distributions import Normal, SigmoidTransform

from torchregress.distributions import interval, propagate, quantile
from torchregress.metrics import nll

table = sm.datasets.engel.load_pandas().data.sample(frac=1, random_state=3)
income, food = torch.tensor(table.to_numpy(), dtype=torch.float32).T[..., None]
share = food / income
grid = torch.logspace(2.1, 4, 200)[:, None]  # incomes far beyond the data


def fit(law, penalty=0.0):
    """Fit 25 households; ``law`` turns a Normal into the prediction of the share."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1)
    )
    log_spread = torch.tensor(-1.0, requires_grad=True)

    def predict(income):
        return law(Normal(net(income.log() - 6.8), log_spread.exp()))

    opt = torch.optim.Adam([*net.parameters(), log_spread], lr=1e-2)
    for _ in range(600):
        opt.zero_grad()
        rise = quantile(predict(grid), 0.5).diff(dim=0).relu().sum()
        loss = nll(predict(income[:25]), share[:25]) + penalty * rise
        loss.backward()
        opt.step()
    return predict


def between_0_and_1(p):
    return propagate(SigmoidTransform(), p)


fits = {
    "the data alone": fit(lambda p: p),
    "+ a share is between 0 and 1": fit(between_0_and_1),
    "+ it falls with the income": fit(between_0_and_1, penalty=10.0),
}
for name, predict in fits.items():
    print(f"{name:30}nll of the other 210: {nll(predict(income[25:]), share[25:]):.2f}")
```

```text
the data alone                nll of the other 210: -0.60
+ a share is between 0 and 1  nll of the other 210: -0.63
+ it falls with the income    nll of the other 210: -0.84
```

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, layout="constrained")
for ax, (name, predict) in zip(axes, fits.items()):
    with torch.no_grad():
        pred = predict(grid)
    ax.axhspan(1, 1.3, color="0.92", lw=0)  # impossible shares
    ax.axhspan(-0.2, 0, color="0.92", lw=0)
    for alpha, shade in [(0.1, 0.2), (0.5, 0.35)]:  # 90% and 50% intervals
        low, high = (end[:, 0] for end in interval(pred, alpha=alpha))
        ax.fill_between(grid[:, 0], low, high, color="C0", alpha=shade, lw=0)
    ax.plot(grid, quantile(pred, 0.5), c="C1")
    ax.scatter(income[25:], share[25:], s=3, c="0.6")
    ax.scatter(income[:25], share[:25], s=9, c="k", zorder=3)
    ax.set(title=name, xlabel="income [francs]", xscale="log", ylim=(-0.2, 1.3))
axes[0].set_ylabel("share spent on food")
```

![Three fits of the share spent on food: the data alone, kept between 0 and 1, and also falling with the income](../assets/gallery/known-laws.png){ width="1111" }

- 25 households (black) leave the network free to bend, and beyond them it goes anywhere, even above 1. The sigmoid makes that impossible, the penalty removes the bends.
- The two laws make the prediction better for the households that the fit never saw (grey), not only prettier: in 10 of 12 random draws of the 25 households, both together beat the data alone.
- A hard constraint is a transform and costs nothing; a soft one is a term of the loss, on any quantity that you can compute from the prediction.

**Used here:** [`propagate`][torchregress.distributions.propagate], [`quantile`][torchregress.distributions.quantile], [constraints](../guide/compose.md#constraints).
