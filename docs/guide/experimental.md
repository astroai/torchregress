---
icon: lucide/flask-round
---

# Experimental methods

Methods with a published idea and a tested implementation, but little evidence yet on real data. They
live in `torchregress.experimental`, one module each, and their names can change in any release.

| Module | For |
|:--|:--|
| [`drift`][torchregress.experimental.drift] | Coverage when the relation itself drifts, by an amount that you declare or measure between groups |
| [`latent`][torchregress.experimental.latent] | Several noisy, biased and incomplete sources of labels for one true label |
| [`semi_supervised`][torchregress.experimental.semi_supervised] | Few labels and many inputs: a teacher, a student, and doubly robust pseudo-labels |
| [`ppi_selection`][torchregress.experimental.ppi_selection] | Prediction-powered inference when the chance to be labelled depends on the label |
| [`imbalanced`][torchregress.experimental.imbalanced] | ConR, a contrastive loss for rare targets |
| [`quantile`][torchregress.experimental.quantile] | A mean from many quantiles, less prone to overfit noisy regions |
| [`sls`][torchregress.experimental.sls] | The region of smallest volume for several targets, learned without a density |
| [`multisource`][torchregress.experimental.multisource] | Smooth offsets between surveys or instruments |
| [`wifi`][torchregress.experimental.wifi] | Error bars of a learned density ratio, from an ensemble |
| [`multiple_testing`][torchregress.experimental.multiple_testing] | Many hypotheses at once: false discovery rates, and e-values from a predicted density |

## Intervals for a relation that drifts

No unlabelled data can show that `p(y | x)` changed. What can be kept is the coverage under a
declared amount of change, measured here between groups of the old data:

```python
import torch
from torchregress.experimental.drift import (
    DriftBudget,
    DriftRobustConformal,
    check_budget,
    worst_subgroup_budget,
)

torch.manual_seed(0)
site = torch.randint(0, 5, (10_000,))                     # five sites, some noisier
noise = 1 + 0.15 * site
scores = (noise * torch.randn(10_000)).abs()              # absolute errors on old rows
new_scores = (1.6 * torch.randn(1000)).abs()              # a sixth site, as bad as the worst

budget = worst_subgroup_budget(scores, site, "kl", alpha=0.1).budget
for name, declared in {"plain": DriftBudget.none(), "drift": budget}.items():
    cp = DriftRobustConformal(alpha=0.1, budget=declared).fit(scores)
    lower, upper = cp.interval(torch.zeros(1000))
    covered = new_scores <= upper
    print(name, upper[0], covered.float().mean(), check_budget(covered[:300], alpha=0.1).rejected)
```

The plain threshold covers 83% of the new site, the other one 91%. `check_budget` tests the claim with
labels from the new site, 300 here, and rejects the plain one. `DriftRobustConformal` also takes weights,
when the inputs move as well.

## Several sources for one label

Each source reports the same true label with its own errors, offset and gaps. One of them is the
anchor, without an offset. The likelihood averages over the true label, and learns the offsets, the
extra scatter and the wrong labels together with the network:

```python
import math
from torch.distributions import Normal, Uniform
from torchregress.experimental.latent import LabelSource, LatentLabelLoss

x = 4 * torch.rand(2000, 1) - 2
y = torch.sin(1.5 * x[:, 0]) + 0.25 * torch.randn(2000)
nan = torch.tensor(math.nan)
precise = torch.where(torch.rand(2000) < 0.2, y + 0.05 * torch.randn(2000), nan)
precise = torch.where(torch.rand(2000) < 0.05, 6 * torch.rand(2000) - 3, precise)  # wrong labels
cheap = y + 0.4 + 0.3 * torch.randn(2000)                 # for every row, with an offset

labels = {"precise": Normal(precise, 0.05), "cheap": Normal(cheap, 0.3)}  # NaN: no label
loss_fn = LatentLabelLoss(
    {"precise": LabelSource(bias=False, outliers=Uniform(-3.0, 3.0)), "cheap": LabelSource()}
)
net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.SiLU(), torch.nn.Linear(32, 2))
opt = torch.optim.Adam([*net.parameters(), *loss_fn.parameters()], lr=1e-2)
for _ in range(200):
    mean, raw = net(x).unbind(-1)
    pred = Normal(mean, torch.nn.functional.softplus(raw) + 1e-3)
    opt.zero_grad()
    loss_fn(pred, labels).backward()
    opt.step()

print((mean - torch.sin(1.5 * x[:, 0])).square().mean().sqrt())  # against the true curve
print(loss_fn.sources["cheap"].bias)                      # the offset was 0.4
denoised = loss_fn.posterior(pred, labels).mean           # the true label given all sources
wrong = loss_fn.outlier_probability(pred, labels)["precise"]
```

A label can be any distribution: a mixture, a `Histogram`, quantiles or posterior draws
(`Empirical`) in place of the `Normal`. A source that labels some values more often than others takes
a model of its choice, `LabelSource(selection=torch.nn.Linear(1, 1))`, and needs the rows without
labels too.

API: [experimental](../api/experimental.md).
