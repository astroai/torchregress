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
site = torch.randint(0, 5, (10_000,))         # five sites, some noisier
noise = 1 + 0.15 * site
scores = (noise * torch.randn(10_000)).abs()  # absolute errors on old rows
new_scores = (1.6 * torch.randn(1000)).abs()  # a sixth site, as bad as the worst

budget = worst_subgroup_budget(scores, site, "kl", alpha=0.1).budget
for name, declared in {"plain": DriftBudget.none(), "drift": budget}.items():
    cp = DriftRobustConformal(alpha=0.1, budget=declared).fit(scores)
    lower, upper = cp.interval(torch.zeros(1000))
    covered = new_scores <= upper
    verdict = check_budget(covered[:300], alpha=0.1)  # 300 labels from the new site
    print(f"{name}: ±{upper[0]:.2f} holds {covered.float().mean():.0%} "
          f"of the new site, {'rejected' if verdict.rejected else 'not rejected'}")
```

```text
plain: ±2.17 holds 83% of the new site, rejected
drift: ±2.67 holds 91% of the new site, not rejected
```

`check_budget` tests the claim of 90% with labels from the new site. `DriftRobustConformal` also takes
weights, when the inputs move as well.

## Several sources for one label

Each source reports the same true label with its own errors, offset and gaps. One of them is the
anchor, without an offset. The likelihood averages over the true label, and learns the offsets, the
extra scatter and the wrong labels together with the network:

```python
import math
from torch.distributions import Normal, Uniform
from torchregress.experimental.latent import LabelSource, LatentLabelLoss

x = 4 * torch.rand(2000, 1) - 2
curve = torch.sin(1.5 * x[:, 0])
y = curve + 0.25 * torch.randn(2000)

some, bad = torch.rand(2000) < 0.2, torch.rand(2000) < 0.05
precise = torch.where(some, y + 0.05 * torch.randn(2000), math.nan)  # NaN: no label
precise = torch.where(bad, 6 * torch.rand(2000) - 3, precise)        # wrong labels
cheap = y + 0.4 + 0.3 * torch.randn(2000)  # for every row, with an offset

labels = {
    "precise": Normal(precise, 0.05, validate_args=False),  # PyTorch refuses NaN
    "cheap": Normal(cheap, 0.3),
}
sources = {
    "precise": LabelSource(bias=False, outliers=Uniform(-3.0, 3.0)),
    "cheap": LabelSource(),
}
loss_fn = LatentLabelLoss(sources)
net = torch.nn.Sequential(
    torch.nn.Linear(1, 32), torch.nn.SiLU(), torch.nn.Linear(32, 2)
)
opt = torch.optim.Adam([*net.parameters(), *loss_fn.parameters()], lr=1e-2)
for _ in range(200):
    mean, raw = net(x).unbind(-1)
    pred = Normal(mean, torch.nn.functional.softplus(raw) + 1e-3)
    opt.zero_grad()
    loss_fn(pred, labels).backward()
    opt.step()

offset = loss_fn.sources["cheap"].bias.item()
print(f"offset of the cheap source {offset:.2f} (in truth 0.40)")
print(f"error of the curve {(mean - curve).square().mean().sqrt():.3f}")

with torch.no_grad():
    denoised = loss_fn.posterior(pred, labels).mean  # the label, given all sources
    wrong = loss_fn.outlier_probability(pred, labels)["precise"]
```

```text
offset of the cheap source 0.39 (in truth 0.40)
error of the curve 0.023
```

A label can be any distribution: a mixture, a `Histogram`, quantiles or posterior draws
(`Empirical`) in place of the `Normal`. A source that labels some values more often than others takes
a model of its choice, `LabelSource(selection=torch.nn.Linear(1, 1))`, and needs the rows without
labels too.

API: [experimental](../api/experimental.md).
