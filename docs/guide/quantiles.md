---
icon: lucide/chart-no-axes-column
---

# Quantiles and expectiles

Quantile regression predicts chosen percentiles of the target and assumes no family. One network
gives all levels at once, one output per level.

```python
import torch
from torchregress.distributions import interval
from torchregress.losses import MultiQuantileLoss
from torchregress.metrics import coverage, crps

torch.manual_seed(0)
x = 4 * torch.rand(3000, 1) - 2
y = torch.sin(2 * x[:, 0]) + (0.1 + 0.3 * x[:, 0].abs()) * torch.randn(3000)
train, test = slice(0, 2000), slice(2000, None)

levels = [0.05, 0.25, 0.5, 0.75, 0.95]
loss_fn = MultiQuantileLoss(levels)
net = torch.nn.Sequential(
    torch.nn.Linear(1, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, len(levels)),
)
opt = torch.optim.Adam(net.parameters(), lr=5e-3)
for _ in range(400):
    opt.zero_grad()
    loss_fn(net(x[train]), y[train]).backward()  # [n, 5] against [n]
    opt.step()

with torch.no_grad():
    pred = loss_fn.distribution(net(x[test]))  # a QuantileDistribution
low, high = interval(pred, alpha=0.1)          # the 5% and 95% quantiles
inside = coverage((low, high), y[test])
print(f"CRPS {crps(pred, y[test]):.3f}, between them {inside:.0%}")
```

```text
CRPS 0.212, between them 91%
```

[`QuantileDistribution`][torchregress.distributions.QuantileDistribution] sorts the quantiles, so
a prediction never crosses, and joins them into a density with exponential tails: every metric
and post-hoc step takes it. For `D` targets the network returns `[n, D, Q]`.

The intervals are only as good as the fit. [`CQR`][torchregress.conformal.CQR] moves them to the
right coverage on held-out rows ([Intervals with coverage](intervals.md)), here for the quantiles of
boosted trees:

[![Quantile intervals of 102 test patients, before and after CQR](../assets/gallery/conformalized-quantiles.png){ width="711" }](../examples/conformalized-quantiles.md)

## Which loss

| You want | Loss |
|:--|:--|
| quantiles | [`MultiQuantileLoss`][torchregress.losses.MultiQuantileLoss]; its `crossing_penalty` discourages crossings in training |
| a conditional mean that weighs one side more | [`MultiExpectileLoss`][torchregress.losses.MultiExpectileLoss]; the 0.5 expectile is the mean |
| the mean loss of the worst rows | [`CVaRLoss`][torchregress.losses.CVaRLoss] around any loss |

A quantile counts how many targets lie beyond it; an expectile also feels how far. Expectiles
are smoother to train and more sensitive to outliers.

Definitions: [quantiles and expectiles](../math/quantiles.md). API:
[losses](../api/losses.md).
