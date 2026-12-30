---
icon: lucide/scale
---

# Rare targets

Most rows have ordinary targets, and the interesting ones are rare. A fit then pulls the rare ones
towards the crowd: when a measurement is ambiguous, the common value is the better bet.

![Many small targets and few large ones, what a plain and a balanced fit answer to a measurement, and their mean error for each target](../assets/math/rare.png){ width="861" }

So first decide what you need. If new data are distributed like the training data, that pull is
right: keep the plain loss. If every target value counts the same however rare it is, weight the
rows or balance the loss:

```python
import torch
from torchregress.losses import BalancedMSELoss, DensityWeights, WeightedMSELoss
from torchregress.metrics import bias

torch.manual_seed(0)
y = -2 * torch.log1p(-0.9933 * torch.rand(5000, 1))  # 0 to 10, rarer towards 10
x = y + torch.randn_like(y)                          # one measurement with error 1
y_test = 10 * torch.rand(20_000, 1)                  # every value equally common
x_test = y_test + torch.randn_like(y_test)

balance = DensityWeights(strength=1.0).fit(y)        # large where targets are rare
losses = {
    "plain": WeightedMSELoss(),
    "DensityWeights": lambda pred, y: WeightedMSELoss()(pred, y, weights=balance(y)),
    "BalancedMSELoss": BalancedMSELoss(),
}
for name, loss_fn in losses.items():
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1)
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(400):
        rows = torch.randint(len(y), (256,))
        opt.zero_grad()
        loss_fn(net(x[rows]), y[rows]).backward()
        opt.step()
    pred, rare = net(x_test).detach(), y_test > 6
    print(f"{name:15}  mean error {bias(pred, y_test, mask=~rare):5.2f} below 6, "
          f"{bias(pred, y_test, mask=rare):5.2f} above")
```

```text
plain            mean error -0.37 below 6, -0.83 above
DensityWeights   mean error  0.10 below 6, -0.40 above
BalancedMSELoss  mean error -0.08 below 6, -0.17 above
```

[`DensityWeights`][torchregress.losses.DensityWeights] gives weights for any loss, a likelihood or
quantiles included. `strength` goes from 0, no correction, to 1, full. Weights only move a network
that cannot fit every row anyway: one that interpolates its training data hardly feels them.

[`BalancedMSELoss`][torchregress.losses.BalancedMSELoss] is for point predictions, and finds their
error by itself in every batch. It corrects as if the targets went on beyond both ends. Where they
stop, take the mean of the distribution cut there:

```python
from torch.distributions import Normal
from torchregress.distributions import truncate

sigma = losses["BalancedMSELoss"].noise(net(x[:1000]), y[:1000]).detach()
balanced = truncate(Normal(pred, sigma), 0.0, 10.0).mean  # the range of the targets
print(f"error of the measurement: found {sigma.item():.2f}, true 1.00")
```

```text
error of the measurement: found 0.94, true 1.00
```

With an error of 2 instead of 1 in this example, that lowers the RMSE from 1.95 to 1.58, the best
possible.

A distribution trained with weights describes the balanced world. For new data with the frequencies
of the training set, [recalibrate it](calibration.md) on rows without weights.

## Better features from the order of the targets

With many inputs, a second loss on the hidden features can help the rare targets borrow from the
common ones: rows with close targets should have close features.

```python
from torchregress.losses import RankNContrastLoss

body = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU())
head = torch.nn.Linear(64, 1)
inputs, targets = torch.randn(128, 16), torch.randn(128, 1)

z = body(inputs)
loss = WeightedMSELoss()(head(z), targets) + 1.0 * RankNContrastLoss()(z, targets)
```

[`RankSimLoss`][torchregress.losses.RankSimLoss] goes in the same place, and compares the ranks of the
similarities with those of the targets. In a review on images it adds a few percent, and
Rank-N-Contrast, used first to train the encoder alone, does best overall
([Puetz et al. 2026](https://doi.org/10.1007/s10462-026-11570-1)). On small tables expect less.

## The worst group

When some group of rows does badly, such as one instrument or one range of the target, train for that
group. `GroupDROLoss` moves the weight to the groups with the largest loss at every step:

```python
from torchregress.losses import GroupDROLoss

group = (torch.rand(5000) < 0.05).long()  # 5% of the rows follow another line
x = torch.randn(5000, 1)
y = torch.where(group[:, None] == 1, -x, x) + 0.1 * torch.randn_like(x)

dro = GroupDROLoss(n_groups=2, step_size=0.05)
aims = {
    "average": WeightedMSELoss(),
    "worst group": lambda pred, y: dro(pred, y, group=group),
}
for name, loss_fn in aims.items():
    line = torch.nn.Linear(1, 1)
    opt = torch.optim.Adam(line.parameters(), lr=1e-2)
    for _ in range(600):
        opt.zero_grad()
        loss_fn(line(x), y).backward()
        opt.step()
    error = (line(x) - y).square().detach()
    print(f"{name:11}  squared error {error[group == 0].mean():.2f} "
          f"in the large group, {error[group == 1].mean():.2f} in the small one")
```

```text
average      squared error 0.02 in the large group, 3.61 in the small one
worst group  squared error 0.95 in the large group, 1.09 in the small one
```

One line cannot fit both groups; the second one splits the error between them. `CVaRLoss(alpha)`
needs no groups: it averages the worst fraction `alpha` of the rows, and therefore also follows
outliers.

Definitions: [Imbalanced targets](../math/special.md#imbalanced-targets). API:
[losses](../api/losses.md).
