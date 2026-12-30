---
icon: lucide/telescope
---

# See through noise and limits

The labels of an instrument carry its errors and stop at its detection limit; two operators put both into the likelihood, and the network learns what lies behind.

**Data.** Synthetic, so that the right answer is known: a curve with a scatter of 0.15. Every reading has an error bar and a detection limit of its own, and 18% are only known to be below their limit.

```python
import matplotlib.pyplot as plt
import torch
from torch.distributions import Normal

from torchregress.distributions import censor, convolve, interval
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import nll


def curve(x):
    return torch.tanh(2 * x) + 0.5 * x


torch.manual_seed(0)
x = 4 * torch.rand(2000, 1) - 2
target = curve(x) + 0.15 * torch.randn(2000, 1)  # what we want to predict
error = 0.1 + 0.6 * torch.rand(2000, 1)          # the error bar of each reading
limit = 2 * error - 2.4                          # and its detection limit
reading = torch.maximum(target + error * torch.randn(2000, 1), limit)
```

The network predicts the target; the instrument turns that into the law of a reading, and only this law meets the data:

```python
def fit(instrument):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2)
    )

    def predict(x):
        return GaussianNLLLoss().distribution(net(x))

    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(500):
        opt.zero_grad()
        nll(instrument(predict(x)), reading).backward()
        opt.step()
    return predict


def with_error_and_limit(target):
    return censor(convolve(target, Normal(0.0, error)), low=limit)


as_exact = fit(lambda target: target)
seen_through = fit(with_error_and_limit)
```

The same prediction also tells what another instrument would read. This one is more precise, but stops at 1:

```python
def other_instrument(target):
    return censor(convolve(target, Normal(0.0, 0.1)), high=1.0)


with torch.no_grad():
    grid = torch.linspace(-2, 2, 200)[:, None]
    laws = {
        "readings taken as exact": as_exact(grid),
        "with errors and limits": seen_through(grid),
        "what another instrument reads": other_instrument(seen_through(grid)),
    }
    x_new = 4 * torch.rand(500, 1) - 2
    new = curve(x_new) + 0.15 * torch.randn(500, 1) + 0.1 * torch.randn(500, 1)
print("mean spread, 0.15 in truth:")
for title, law in list(laws.items())[:2]:
    print(f"{title:24} {law.stddev.mean():.2f}")
```

```text
mean spread, 0.15 in truth:
readings taken as exact  0.41
with errors and limits   0.14
```

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout="constrained")
seen = (reading > limit)[:, 0]
for ax, (title, law), color in zip(axes, laws.items(), ["C2", "C0", "C3"]):
    if "another" in title:
        ax.scatter(x_new, new.clamp(max=1.0), s=3, c="0.7")
    else:
        ax.scatter(x[seen], reading[seen], s=3, c="0.7", label="readings")
        ax.scatter(x[~seen], reading[~seen], s=6, c="0.55", marker="v", label="limits")
        for z in (-1.645, 0, 1.645):
            ax.plot(grid, curve(grid) + 0.15 * z, "k:", lw=1)  # the truth
    low, high = interval(law, alpha=0.1)
    ax.fill_between(grid[:, 0], low[:, 0], high[:, 0], color=color, alpha=0.4, lw=0)
    ax.set(title=title, xlabel="x", ylim=(-3.2, 3.2))
axes[0].legend(fontsize=8)
```

![The 90% band of a fit to the readings as they are, of one with errors and limits in the likelihood, and of what another instrument would read; dotted, the truth](../assets/gallery/measurement-model.png){ width="1111" }

- Taken as exact, the readings give a spread nearly three times that of the target, and the limits pull up the left end.
- `convolve` adds the known error to the prediction, and `censor` scores a limit by the probability of anything below it. The network finds the curve and its scatter.
- The instrument is in the likelihood, not in the network: take it away to predict the target, put in another to predict its readings.

**Used here:** [`convolve`][torchregress.distributions.convolve], [`censor`][torchregress.distributions.censor], [`nll`][torchregress.metrics.nll], [compose predictions](../guide/compose.md), [noise in the data](../guide/noise.md).
