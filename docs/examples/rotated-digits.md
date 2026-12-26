---
icon: lucide/image
---

# Read an angle from an image

How far is this digit turned? A convolutional network answers with an angle and a spread, and the spread grows when the image gets noisy.

**Data.** The 1,797 [handwritten digits](https://scikit-learn.org/stable/datasets/toy_dataset.html#digits-dataset) of scikit-learn, 8 by 8 pixels. Each is turned by a random angle and gets a random amount of noise.

```python
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from torch.distributions import AffineTransform

from torchregress.distributions import interval, propagate
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import coverage

digits = torch.tensor(load_digits().images, dtype=torch.float32)[:, None] / 16
torch.manual_seed(0)


def turn(images, angle, noise):
    """Turn each image by its angle [n, 1] in degrees, counterclockwise."""
    c, s = torch.deg2rad(angle).cos(), torch.deg2rad(angle).sin()
    maps = torch.cat([c, -s, 0 * c, s, c, 0 * c], -1).view(-1, 2, 3)
    grid = F.affine_grid(maps, [len(images), 1, 16, 16], align_corners=False)
    turned = F.grid_sample(images, grid, align_corners=False)
    return turned + noise[..., None, None] * torch.randn_like(turned)


loss_fn = GaussianNLLLoss()
units = AffineTransform(0.0, 45.0)
net = torch.nn.Sequential(
    torch.nn.Conv2d(1, 16, 3, padding=1), torch.nn.SiLU(), torch.nn.MaxPool2d(2),
    torch.nn.Conv2d(16, 32, 3, padding=1), torch.nn.SiLU(), torch.nn.MaxPool2d(2),
    torch.nn.Flatten(), torch.nn.Linear(512, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 2),
)
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
for _ in range(600):  # the first 1,300 digits, turned anew in each step
    batch = digits[torch.randint(0, 1300, (128,))]
    angle, noise = 90 * torch.rand(128, 1) - 45, 0.6 * torch.rand(128, 1)
    opt.zero_grad()
    loss_fn(net(turn(batch, angle, noise)), units.inv(angle)).backward()
    opt.step()


def predict(images):
    return propagate(units, loss_fn.distribution(net(images).detach()))


angle = 90 * torch.rand(497, 1) - 45
for noise in (0.0, 0.3, 0.6):
    pred = predict(turn(digits[1300:], angle, torch.full_like(angle, noise)))
    error, inside = (pred.mean - angle).abs().median(), coverage(pred, angle, alpha=0.1)
    print(
        f"noise {noise}: typical error {error:4.1f} degrees, "
        f"predicted spread {pred.stddev.median():4.1f}, inside the 90% {inside:.0%}"
    )
```

```text
noise 0.0: typical error  2.3 degrees, predicted spread  3.6, inside the 90% 92%
noise 0.3: typical error  3.6 degrees, predicted spread  5.2, inside the 90% 90%
noise 0.6: typical error  5.1 degrees, predicted spread  8.4, inside the 90% 89%
```

```python
def fan(low, high):
    """The outline of all directions between two angles, from the centre of an image."""
    a = np.deg2rad(np.linspace(low, high, 20))
    return np.append(7.5 - 7 * np.sin(a), 7.5), np.append(7.5 - 7 * np.cos(a), 7.5)


fig, axes = plt.subplots(3, 9, figsize=(11, 4), layout="constrained")
for row, noise in zip(axes, (0.0, 0.3, 0.6)):
    images = turn(digits[1300:1309], angle[:9], torch.full((9, 1), noise))
    low, high = interval(predict(images), alpha=0.1)
    for ax, image, a, b, truth in zip(row, images[:, 0], low, high, angle):
        ax.imshow(image, cmap="gray_r", vmin=0, vmax=1.6)
        ax.fill(*fan(a.item(), b.item()), color="C0", alpha=0.6, lw=0)
        ax.plot(*fan(truth.item(), truth.item()), c="C2", lw=2)
        ax.set(xticks=[], yticks=[])
    row[0].set_ylabel(f"noise {noise}")
```

![Nine turned digits at three noise levels, each with the true direction and the fan of the 90% interval](../assets/gallery/rotated-digits.png){ width="1111" }

- The fan is the 90% interval and the orange line the truth. The fan opens with the noise, though nobody told the network how noisy an image is.
- Any network can do this: only its last layer, two numbers per image, knows that it predicts a law.
- These angles stay within 45 degrees. For a full circle, read the two outputs as a vector: its direction and its length are the `loc` and the `concentration` of torch's `VonMises`, a law that wraps around, and `nll` trains it.

**Used here:** [`GaussianNLLLoss`][torchregress.losses.GaussianNLLLoss], [`propagate`][torchregress.distributions.propagate], [`interval`][torchregress.distributions.interval], [distributions](../guide/distributions.md).
