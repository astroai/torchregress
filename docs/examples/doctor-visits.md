---
icon: lucide/stethoscope
---

# Let the score choose a law for counts

In a year, one person in three sees no doctor and a few go forty times. Which law is that? Build the candidates in a line each, and let the held-out score decide.

**Data.** The [RAND health insurance experiment](https://www.statsmodels.org/stable/datasets/generated/randhie.html), from statsmodels: visits to a doctor in 20,190 person-years, with 9 inputs on the insurance and the health of the person. 5,000 rows train, 10,000 test.

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
from torch.distributions import NegativeBinomial, Poisson

from torchregress.distributions import mixture
from torchregress.metrics import coverage, nll

table = sm.datasets.randhie.load_pandas().data.sample(15_000, random_state=0)
visits = torch.tensor(table.pop("mdvis").to_numpy(), dtype=torch.float32)[:, None]
X = torch.tensor(table.to_numpy(), dtype=torch.float32)
X = (X - X.mean(0)) / X.std(0)


def poisson(out):
    return Poisson(out[:, :1].exp())


def two_groups(out):
    """Those who rarely go and those who often do."""
    groups = [Poisson(out[:, :1].exp()), Poisson(out[:, 1:2].exp())]
    return mixture(groups, out[:, 2:])


def negative_binomial(out):
    """A Poisson whose rate differs from person to person."""
    return NegativeBinomial(out[:, 1:2].exp(), logits=out[:, :1])


def fit(law, x, y):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(9, 32), torch.nn.SiLU(), torch.nn.Linear(32, 4)
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(100):
        opt.zero_grad()
        nll(law(net(x)), y).backward()
        opt.step()
    return lambda x_new: law(net(x_new).detach())


laws = {
    "Poisson": poisson,
    "two groups": two_groups,
    "negative binomial": negative_binomial,
}
test, preds = visits[5000:], {}
for name, law in laws.items():
    preds[name] = p = fit(law, X[:5000], visits[:5000])(X[5000:])
    nobody = p.log_prob(torch.zeros(1)).exp().mean()
    print(f"{name:18} nll {nll(p, test):.2f}  no visit {nobody:.0%}")
print(f"{'observed':27}  no visit {(test == 0).float().mean():.0%}")
```

```text
Poisson            nll 3.20  no visit 10%
two groups         nll 2.42  no visit 25%
negative binomial  nll 2.16  no visit 33%
observed                     no visit 31%
```

```python
k = torch.arange(0.0, 16.0)
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
ax.bar(k, (test == k).float().mean(0), color="0.86", width=0.9, label="observed")
for (name, p), color in zip(preds.items(), ["C2", "C3", "C0"]):
    share = p.log_prob(k).exp().mean(0)
    ax.plot(k, share, "o-", ms=4, c=color, label=name)
ax.set(xlabel="visits to a doctor in a year", ylabel="share of the people")
ax.legend()
```

![Observed shares of 0 to 15 visits, with those that three laws predict](../assets/gallery/doctor-visits.png){ width="711" }

- A Poisson has one number for its mean and its spread, so it misses the many who never go. Two groups do better, a rate of one's own for each person does best.
- `mixture` takes counts as it takes densities, and so do `nll`, `crps`, `interval` and the PIT.
- Try your own idea: a mixture of two negative binomials gains another 0.01 here, extra zeros nothing.

**Used here:** [`mixture`][torchregress.distributions.mixture], [`nll`][torchregress.metrics.nll], [counts](../guide/special-targets.md).
