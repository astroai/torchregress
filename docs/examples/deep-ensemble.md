---
icon: lucide/dices
---

# Know when the model is guessing

One network is as sure of itself far from its training data as near it. Train five from different starts, and they disagree where they are guessing.

**Data.** [Engel's households](https://www.statsmodels.org/stable/datasets/generated/engel.html), from statsmodels: the income and the food expenditure of 235 Belgian families in 1857. Only families with an income below 900 francs train the networks.

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
from torch.distributions import AffineTransform

from torchregress.distributions import mixture, propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import coverage, uncertainty_decomposition

table = sm.datasets.engel.load_pandas().data
income, food = torch.tensor(table.to_numpy(), dtype=torch.float32).T[..., None]
poor = income[:, 0] < 900
loss_fn = GaussianNLLLoss()
units = AffineTransform(food[poor].mean(), food[poor].std())


def train(seed):
    """Train a network from its own random start; return a function of the income."""
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(200):
        opt.zero_grad()
        loss_fn(net(income[poor] / 200 - 3.5), units.inv(food[poor])).backward()
        opt.step()
    return lambda x: propagate(units, loss_fn.distribution(net(x / 200 - 3.5).detach()))


networks = [train(seed) for seed in range(5)]
```

The ensemble is the `mixture` of their predictions. Its variance has two parts: the noise that every network predicts, and their disagreement:

```python
for x in (600.0, 1500.0, 2500.0):
    members = [network(torch.tensor([[x]])) for network in networks]
    parts = {k: v.sqrt().item() for k, v in uncertainty_decomposition(members).items()}
    print(f"income {x:4.0f}: {mixture(members).mean.item():4.0f} francs on food, "
          f"noise {parts['aleatoric']:3.0f}, disagreement {parts['epistemic']:3.0f}")

members = [network(income[~poor]) for network in networks]
alone = sum(coverage(p, food[~poor], alpha=0.1) for p in members) / 5
together = coverage(mixture(members), food[~poor], alpha=0.1)
print(f"richer families inside: {alone:.0%} for one network, {together:.0%} for five")
```

```text
income  600:  416 francs on food, noise  47, disagreement   1
income 1500:  968 francs on food, noise 120, disagreement  61
income 2500: 1553 francs on food, noise 185, disagreement 164
richer families inside: 79% for one network, 89% for five
```

```python
grid = torch.linspace(350, 2900, 200)[:, None]
members = [network(grid) for network in networks]
x, mean = grid[:, 0], mixture(members).mean[:, 0]
parts = {name: part[:, 0] for name, part in uncertainty_decomposition(members).items()}

fig, (left, right) = plt.subplots(
    1, 2, figsize=(11, 3.8), width_ratios=[3, 2], layout="constrained"
)
spread = 2 * parts["total"].sqrt()
left.fill_between(x, mean - spread, mean + spread, alpha=0.2, lw=0)
for member in members:
    left.plot(x, member.mean, c="C1", lw=1)
left.scatter(income[poor], food[poor], s=6, c="k", label="training families")
left.scatter(income[~poor], food[~poor], s=6, c="0.55", label="families never seen")
left.set(xlabel="income [francs a year]", ylabel="spent on food [francs a year]")
left.set(xlim=(350, 2900), ylim=(0, 2400))
left.legend(loc="upper left")
right.stackplot(
    x, parts["aleatoric"], parts["epistemic"],
    colors=["0.8", "C2"], labels=["noise", "disagreement"],
)
right.axvline(900, c="k", ls=":", lw=1)
right.set(xlabel="income [francs a year]", ylabel="variance", xlim=(350, 2900))
right.legend(loc="upper left")
```

![Five networks that agree on the training families and fan out beyond them, and the two parts of the variance](../assets/gallery/deep-ensemble.png){ width="1111" }

- Where there were training families the networks agree, and the spread is nearly all noise.
- Beyond them they fan out, and the band widens although nothing told it to.
- It is still a guess there. Networks of one kind can all make the same mistake: a small disagreement does not prove that they are right.

**Used here:** [`mixture`][torchregress.distributions.mixture], [`uncertainty_decomposition`][torchregress.metrics.uncertainty_decomposition], [ensembles](../guide/ensembles.md), [the two parts](../math/uncertainty.md#eq-ensemble-decomposition).
