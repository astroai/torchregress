---
icon: lucide/trophy
---

# Is one law better, or only luckier?

A proper score such as the log score ranks predictions; resampling whole years tells which differences would last.

**Data.** The [temperature of the sea off Peru](https://www.statsmodels.org/stable/datasets/generated/elnino.html) for each month from 1950 to 2010, from statsmodels. Some years, those of El Niño, are far warmer. 40 years train, 21 test.

```python
import matplotlib.pyplot as plt
import statsmodels.api as sm
import torch
from torch.distributions import AffineTransform, StudentT

from torchregress.distributions import JohnsonSU, SkewNormal, interval, propagate
from torchregress.losses import DistributionNLLLoss, GaussianNLLLoss, MixtureDensityLoss
from torchregress.metrics import block_bootstrap_ci, nll

table = sm.datasets.elnino.load_pandas().data.sample(frac=1, random_state=0)
sea = torch.tensor(table.iloc[:, 1:].to_numpy(), dtype=torch.float32)  # [year, month]
units = AffineTransform(sea[:40].mean(), sea[:40].std())


def season(month):
    """The month as a point on a circle, so that December is next to January."""
    angle = 2 * torch.pi * month / 12
    return torch.stack([angle.cos(), angle.sin()], -1)


def fit(loss_fn, n_outputs):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(2, 32), torch.nn.SiLU(), torch.nn.Linear(32, n_outputs)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    x, y = season(torch.arange(12.0)).repeat(40, 1), units.inv(sea[:40].reshape(-1, 1))
    for _ in range(300):
        opt.zero_grad()
        loss_fn(net(x), y).backward()
        opt.step()
    out = lambda month: net(season(month)).detach()  # noqa: E731
    return lambda month: propagate(units, loss_fn.distribution(out(month)))


laws = {
    "normal": fit(GaussianNLLLoss(), 2),
    "Student's t": fit(DistributionNLLLoss(StudentT), 3),
    "two normals": fit(MixtureDensityLoss(2), 6),
    "skew-normal": fit(DistributionNLLLoss(SkewNormal), 3),
    "Johnson's SU": fit(DistributionNLLLoss(JohnsonSU), 4),
}
```

Every law is scored on the same months, so compare month by month. The twelve months of a year are warm or cold together: they are one observation, not twelve.

```python
month, seen = torch.arange(12.0).repeat(21), sea[40:].flatten()
year = torch.arange(21).repeat_interleave(12)


def score(law):
    p = law(month)
    return nll(p, seen.view(p.batch_shape), reduction="none").flatten()


found, others = {}, list(laws)[1:]
print("              gain  95% by years   95% by months")
for name in others:
    gain = score(laws["normal"]) - score(laws[name])
    for block, ids in {"year": year, "month": torch.arange(252)}.items():
        ci = block_bootstrap_ci(lambda rows, gain=gain: gain[rows].mean(), ids)
        found[name, block] = [ci[key].item() for key in ("value", "lower", "upper")]
    ranges = [f"{a:5.2f} to {b:.2f}" for _, a, b in list(found.values())[-2:]]
    print(f"{name:13} {ci['value']:.2f} ", "  ".join(ranges))
```

```text
              gain  95% by years   95% by months
Student's t   0.09   0.00 to 0.23   0.03 to 0.17
two normals   0.09  -0.00 to 0.23   0.01 to 0.19
skew-normal   0.14   0.02 to 0.29   0.07 to 0.21
Johnson's SU  0.17   0.03 to 0.37   0.09 to 0.26
```

```python
fig, (left, right) = plt.subplots(
    1, 2, figsize=(10, 3.6), width_ratios=[1.4, 1], layout="constrained"
)
grid = torch.linspace(-0.4, 11.4, 200)
left.plot(sea.T, "o", ms=2, c="0.6")
bands = {
    "Johnson's SU": dict(fc="C0", alpha=0.25, lw=0),
    "normal": dict(fc="none", ec="C2", lw=1.5),
}
for name, style in bands.items():
    low, high = (end.flatten() for end in interval(laws[name](grid), alpha=0.1))
    left.fill_between(grid, low, high, label=f"{name}, 90%", **style)
left.set_xticks(range(12), "JFMAMJJASOND")
left.set_ylabel("temperature of the sea [°C]")
left.legend()

for block, at, color, lw in [("year", 0.12, "C0", 4), ("month", -0.12, "C2", 1.5)]:
    value, a, b = torch.tensor([found[name, block] for name in others]).T
    rows = torch.arange(4) + at
    right.hlines(rows, a, b, color=color, lw=lw, label=f"by {block}s")
    right.plot(value, rows, "o", c="k", ms=4)
right.axvline(0, c="k", ls=":", lw=1)
right.set_yticks(range(4), others)
right.set_xlabel("gain in log score over the normal law, 95%")
right.legend(loc="lower right")
```

![The temperature of the sea by month with the 90% bands of two laws, and the gain of four laws over the normal one](../assets/gallery/compare-models.png){ width="1011" }

- The normal law spends probability on cold months that never come and too little on the warm ones of El Niño. A law with one long side does better.
- Twelve warm months of one year are one event. Resampled by months, all four laws look better for sure; resampled by years, two of them may only have been lucky.
- Any score of [`metrics`](../api/metrics.md) with `reduction="none"` can take the place of `nll`, for any two models that predict the same rows.

**Used here:** [`block_bootstrap_ci`][torchregress.metrics.block_bootstrap_ci], [`nll`][torchregress.metrics.nll], [`DistributionNLLLoss`][torchregress.losses.DistributionNLLLoss], [`JohnsonSU`][torchregress.distributions.JohnsonSU], [proper scores](../math/scores.md).
