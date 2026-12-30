---
icon: lucide/git-fork
---

# When two answers are right

To hit a target, a ball can fly low or high. The mean of the two angles hits nothing; a mixture density network gives both.

**Data.** Simulated throws, so that the right answers are known: 20 m/s at a random angle, without air, and a distance measured to a metre. The networks learn the way back, from the distance to the angle.

```python
import matplotlib.pyplot as plt
import torch
from torch import nn

from torchregress.losses import GaussianNLLLoss, MixtureDensityLoss


def lands_at(angle):
    """Where a ball lands (m) when it is thrown at 20 m/s and an angle in degrees."""
    return 20**2 / 9.81 * torch.sin(2 * torch.deg2rad(angle))


torch.manual_seed(0)
angle = 10 + 70 * torch.rand(3000, 1)
metres = lands_at(angle) + torch.randn(3000, 1)
x, y = metres / 20 - 1, angle / 45 - 1  # of the order of one, for the network


def fit(loss_fn, n_outputs):
    """Train a small network; return the law of the angle for a distance."""
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Linear(1, 64), nn.SiLU(),
        nn.Linear(64, 64), nn.SiLU(),
        nn.Linear(64, n_outputs),
    )
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(600):
        opt.zero_grad()
        loss_fn(net(x), y).backward()
        opt.step()
    return lambda goal: loss_fn.distribution(net(goal / 20 - 1).detach())


loss_fn = MixtureDensityLoss(n_components=3)
mixture = fit(loss_fn, loss_fn.n_outputs)
gaussian = fit(GaussianNLLLoss(), 2)
```

Now throw at what they predict, and see where the ball lands.

```python
goal = torch.linspace(14, 40, 27)[:, None]
mean = 45 * (gaussian(goal).mean + 1)
draws = 45 * (mixture(goal).sample((500,)) + 1)
for name, angles in {"the mean": mean, "a draw from the mixture": draws}.items():
    miss = (lands_at(angles) - goal).abs().mean()
    print(f"a throw at {name} misses by {miss:.1f} m")
```

```text
a throw at the mean misses by 13.8 m
a throw at a draw from the mixture misses by 0.8 m
```

```python
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
grid, angles = torch.linspace(12, 42, 160)[:, None], torch.linspace(5, 85, 240)
values = (angles / 45 - 1)[:, None, None].expand(240, 160, 1)
density = mixture(grid).log_prob(values).exp().reshape(240, 160)
levels = torch.linspace(0.3, density.max().sqrt(), 10)
left.contourf(grid[:, 0], angles, density.sqrt(), levels=levels, cmap="Greens")
left.scatter(metres[:300], angle[:300], s=5, c="0.35", lw=0, label="throws")
left.plot(grid, 45 * (gaussian(grid).mean + 1), c="C2", lw=2, label="mean")
left.set(xlabel="where the ball should land (m)", ylabel="angle (degrees)")
left.set_xlim(12, 42)
left.legend()
for angles, color, name in [(mean, "C2", "at the mean"), (draws, "C0", "at a draw")]:
    miss = (lands_at(angles) - goal).abs().reshape(-1, 27).mean(0)
    right.plot(goal, miss, c=color, lw=2, label=f"a throw {name}")
right.set(xlabel="where the ball should land (m)", ylabel="misses by (m)", ylim=0)
right.legend()
```

![The predicted density of the angle has a low and a high branch; the mean between them misses the target](../assets/gallery/mixture-density.png){ width="1011" }

- The Gaussian network is sure of about 45 degrees, the angle that flies furthest, whatever the distance. The mixture finds both branches and where they meet.
- Any quantity with several causes has this shape: solving for parameters, poses, reaction conditions. Compare such models by their likelihood, not by the error of their mean.
- One component more than there are branches costs little and trains more reliably.

**Used here:** [`MixtureDensityLoss`][torchregress.losses.MixtureDensityLoss], [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [mixture likelihood](../math/likelihood.md).
