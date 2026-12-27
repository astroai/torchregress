---
icon: lucide/combine
---

# Learn from two instruments at once

One instrument reads true values, but few of them; the other gives many, on a scale of its own that nobody calibrated. One prediction can explain both.

**Data.** Synthetic, so that the right answer is known. A made 60 precise readings, none of them above 0.5. B made 1,500 everywhere, with more noise, an unknown offset and gain, and an upper limit of 2.4.

```python
import matplotlib.pyplot as plt
import torch
from torch.distributions import AffineTransform, Normal

from torchregress.distributions import censor, convolve, interval, propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import rmse


def curve(x):
    return torch.sin(2 * x) + 0.4 * x


torch.manual_seed(0)
x_a, x_b = 2.5 * torch.rand(60, 1) - 2, 4 * torch.rand(1500, 1) - 2
target_a, target_b = (curve(x) + 0.1 * torch.randn_like(x) for x in (x_a, x_b))
a = target_a + 0.05 * torch.randn_like(x_a)
b = (0.8 + 1.5 * target_b + 0.4 * torch.randn_like(x_b)).clamp(max=2.4)
```

An instrument is a function from the law of the target to the law of its reading. The offset and the gain of B are parameters, learned with the network:

```python
offset, log_gain = (torch.zeros(1, requires_grad=True) for _ in range(2))


def read_a(target):
    return convolve(target, Normal(0.0, 0.05))


def read_b(target):
    scale = AffineTransform(offset, log_gain.exp())
    return censor(convolve(propagate(scale, target), Normal(0.0, 0.4)), high=2.4)


def fit(log_prob):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2)
    )

    def predict(x):
        return GaussianNLLLoss().distribution(net(x))

    opt = torch.optim.Adam([*net.parameters(), offset, log_gain], lr=1e-2)
    for _ in range(800):
        opt.zero_grad()
        (-log_prob(predict).mean()).backward()
        opt.step()
    return predict


x_all, all_as_one = torch.cat([x_a, x_b]), torch.cat([a, b])
fits = {
    "A alone": fit(lambda f: read_a(f(x_a)).log_prob(a)),
    "A and B taken as equal": fit(lambda f: f(x_all).log_prob(all_as_one)),
    "each through its instrument": fit(
        lambda f: torch.cat([read_a(f(x_a)).log_prob(a), read_b(f(x_b)).log_prob(b)])
    ),
}
print(f"offset {offset.item():.2f}, gain {log_gain.exp().item():.2f}")  # 0.8 and 1.5
```

```text
offset 0.86, gain 1.57
```

```python
grid = torch.linspace(-2, 2, 200)[:, None]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, layout="constrained")
for ax, (title, predict) in zip(axes, fits.items()):
    with torch.no_grad():
        pred = predict(grid)
        laws = {"C0": pred}
        if "instrument" in title:
            laws["C2"] = read_b(pred)  # what B would read
    if title != "A alone":
        ax.scatter(x_b, b, s=2, c="0.75", label="B")
    ax.scatter(x_a, a, s=8, c="k", zorder=3, label="A")
    for color, law in laws.items():
        low, high = interval(law, alpha=0.1)
        ax.fill_between(grid[:, 0], low[:, 0], high[:, 0], color=color, alpha=0.3, lw=0)
    ax.plot(grid, pred.mean, lw=2)
    ax.plot(grid, curve(grid), "k:", lw=1.2)
    ax.set_title(f"{title}: off by {rmse(pred.mean, curve(grid)):.2f}", fontsize=10)
axes[1].legend(loc="lower right")
```

![Three fits: A alone, A and B taken as equal, and each reading through its own instrument](../assets/gallery/two-instruments.png){ width="1111" }

- A alone knows nothing about the right half. Taken as equal, the readings of B pull the curve (dotted) to the wrong scale.
- Through its own instrument, each reading says what it can: A fixes the scale, B the shape. The orange band is the prediction of what B reads, up to its limit.
- A third instrument is one more function and one more term in the sum.

**Used here:** [`convolve`][torchregress.distributions.convolve], [`propagate`][torchregress.distributions.propagate], [`censor`][torchregress.distributions.censor], [compose predictions](../guide/compose.md), [noise in the data](../guide/noise.md).
