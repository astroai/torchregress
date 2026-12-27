---
icon: lucide/puzzle
---

# Your own loss

Write the formula. The base classes add masks, sample weights, reductions, shape checks and mixed
precision.

## For a point prediction

Define `elementwise`, the loss of each target:

```python
import torch
from torchregress.losses import BaseLoss


class RelativeError(BaseLoss):
    """Squared error in units of 1 + y, a common score for redshifts."""

    def elementwise(self, y_pred, target):
        return ((y_pred - target) / (1 + target)).square()


y = torch.tensor([0.5, float("nan"), 2.0])
w = torch.tensor([1.0, 1.0, 3.0])
loss = RelativeError()(torch.ones(3), y, mask=y.isfinite(), weights=w)
```

`y_pred` and `target` arrive with the same shape and dtype, and a masked target is replaced by 1, so
that a NaN never reaches your formula. With \(m_i\) the mask and \(w_i\) the weights, the loss is

$$
\mathcal L = \frac{\sum_i m_i w_i \ell_i}{\sum_i m_i w_i}
$$

for `reduction="mean"`, its numerator for `"sum"` and the terms \(m_i w_i \ell_i\) for `"none"`.

## For a distribution

Define `distribution`, which turns the outputs of the network into a distribution. The loss is its
negative log-likelihood, and `loss_fn.distribution(net(x))` is the prediction that every metric,
calibrator and conformal predictor accepts.

```python
from torch.distributions import Normal
from torchregress.distributions import mixture
from torchregress.losses import DistributionLoss


class WithBackground(DistributionLoss):
    """A Gaussian over a broad background that takes the outliers."""

    n_outputs, proper = 3, True

    def distribution(self, y_pred):
        mean, log_scale, logit = y_pred.unbind(-1)
        signal = Normal(mean, log_scale.exp())
        background = Normal(torch.zeros_like(mean), 10.0)
        return mixture([signal, background], torch.stack([-logit, logit], -1))


loss_fn = WithBackground()
```

You do not need a class for

- a family of `torch.distributions`: [`DistributionNLLLoss(Gumbel)`][torchregress.losses.DistributionNLLLoss]
  builds the head, also for a class of your own (below);
- a likelihood that you use once: `nll(dist, y)` takes any distribution, also one made with the
  [operators](compose.md);
- a sum of losses or a penalty: `loss_a(out, y) + 0.1 * penalty`.

## A distribution of your own

Write its density and its CDF, here for a target whose spread differs on the two sides of its peak:

```python
import math

from torch.distributions import Distribution, constraints


class SplitNormal(Distribution):
    """Two halves of a normal distribution, each with its own width."""

    arg_constraints = {
        "loc": constraints.real,
        "left": constraints.positive,
        "right": constraints.positive,
    }
    support = constraints.real

    def __init__(self, loc, left, right, validate_args=None):
        self.loc, self.left, self.right = torch.broadcast_tensors(loc, left, right)
        super().__init__(self.loc.shape, validate_args=validate_args)

    def _half(self, y):
        scale = torch.where(y < self.loc, self.left, self.right)
        return (y - self.loc) / scale, scale / (self.left + self.right)

    def log_prob(self, y):
        z, _ = self._half(y)
        peak = math.sqrt(2 / math.pi) / (self.left + self.right)
        return peak.log() - z.square() / 2

    def cdf(self, y):
        z, share = self._half(y)
        below = 2 * share * torch.special.ndtr(z)
        return torch.where(z < 0, below, 1 - 2 * share * torch.special.ndtr(-z))
```

It is now a head for a network, and a prediction in every function:

```python
from torchregress.distributions import convolve, interval
from torchregress.losses import DistributionNLLLoss

split_fn = DistributionNLLLoss(SplitNormal)  # 3 outputs per target
p = split_fn.distribution(torch.zeros(4, 3))
low, high = interval(convolve(p, Normal(0.0, 0.2)), alpha=0.1)
```

The mean, the variance, the quantiles, the scores and the draws that a function needs all come from
the CDF. Add `rsample` for faster draws, and for `p.sample()`.

A class derived from one of PyTorch, such as `Normal` or `MixtureSameFamily`, keeps the formulas of its
parent, unless it writes a `log_prob` of its own. Then it needs a `cdf` of its own too, and only the
parameters and the support are still those of the parent. The distributions of GPyTorch and Pyro work
as those of PyTorch do.

The operators take the parameters apart and build the distribution again. For this, the constructor
keeps each argument as an attribute of the same name, and `arg_constraints` lists the tensors among
them. A `Transform` of your own, written by the same two rules, goes into
[`propagate`][torchregress.distributions.propagate].

## Check it

Draw data from a known distribution and fit one row of outputs. A correct loss finds the truth:

```python
torch.manual_seed(0)
truth = [1.0, -0.7, -1.1]  # mean 1, scale 0.5, 10% background
y = loss_fn.distribution(torch.tensor(truth)).sample((50_000,))
raw = torch.zeros(3, requires_grad=True)
opt = torch.optim.LBFGS([raw], max_iter=100, line_search_fn="strong_wolfe")


def closure():
    opt.zero_grad()
    loss = loss_fn(raw.expand(len(y), 3), y)
    loss.backward()
    return loss


opt.step(closure)
print("truth", truth)
print("found", [round(v, 2) for v in raw.tolist()])
```

```text
truth [1.0, -0.7, -1.1]
found [1.0, -0.71, -1.1]
```

The same check shows what a point loss aims at. The relative error does not aim at the mean:

```python
y = torch.distributions.LogNormal(0.0, 1.0).sample((200_000,))
grid = torch.linspace(0.5, 2.5, 401)
best = torch.stack([RelativeError()(g.expand_as(y), y) for g in grid]).argmin()
print(f"mean of the targets {y.mean():.2f}, smallest loss at {grid[best]:.2f}")
```

```text
mean of the targets 1.65, smallest loss at 0.70
```

## Proper losses

A score \(S(P, y)\) is **proper** when no prediction does better on average than the true
distribution \(Q\) of \(y\) ([Gneiting & Raftery 2007](https://doi.org/10.1198/016214506000001437)):

$$
\mathbb E_{y \sim Q}\, S(Q, y) \le \mathbb E_{y \sim Q}\, S(P, y) \quad \text{for every } P .
$$

A loss on a point prediction is **consistent** for a functional \(T\), such as the mean or a
quantile, when \(T(Q)\) minimizes \(\mathbb E_{y \sim Q}\, \ell(\hat y, y)\)
([Gneiting 2011](https://doi.org/10.1198/jasa.2011.r10138)). Set the attribute `proper` of your class
to say which case it is:

| `proper` | Meaning | Examples |
|:--|:--|:--|
| `True` | proper, or consistent for what it predicts | `GaussianNLLLoss`, `MultiQuantileLoss`, `WeightedMSELoss` (mean), `WeightedL1Loss` (median) |
| `False` | its optimum is off that target | `BinnedDensityLoss` with smoothed labels, `FaithfulGaussianLoss` with a Huber term |
| `None` | depends on the case, or no distribution is predicted | `BaseLoss`, robust losses, ranking losses |

A sum of proper losses with positive weights is proper.

API: [losses](../api/losses.md).
