---
icon: lucide/scatter-chart
---

# Several targets

Targets measured on the same object are rarely independent. A joint prediction keeps the link
between them: when one is high, it knows what to expect of the others.

## From arrays

[`JointRegressor`][torchregress.joint.JointRegressor] trains a network, recalibrates it and
calibrates its regions, each on rows of its own. For one target it does
[the same](../getting-started/quickstart.md#or-in-one-call):

```python
import torch
from torchregress import JointRegressor, coverage


def simulate(n, seed):
    """Three targets; the first two share most of their noise."""
    g = torch.Generator().manual_seed(seed)
    x = 4 * torch.rand(n, 2, generator=g) - 2
    e = torch.randn(n, 3, generator=g)
    noise = 0.3 + 0.2 * x[:, 0].abs()
    y1 = torch.sin(x[:, 0]) + noise * e[:, 0]
    y2 = 0.5 * x[:, 1] + noise * (0.9 * e[:, 0] + 0.44 * e[:, 1])
    y3 = x[:, 0] * x[:, 1] + 0.3 * e[:, 2]
    return x, torch.stack([y1, y2, y3], dim=1)


torch.manual_seed(0)
x, y = simulate(8000, seed=0)
x_new, y_new = simulate(2000, seed=1)

model = JointRegressor("gaussian").fit(x, y)  # NaN marks a missing target
pred = model.predict(x_new)                   # one joint distribution per row
region = model.region(x_new, alpha=0.1)       # one 90% region per row
print(f"90% regions hold {coverage(region, y_new):.1%} of the new vectors")
```

```text
90% regions hold 90.2% of the new vectors
```

`"gaussian"` is quick and often enough. `JointRegressor()` also trains a mixture, a normalizing
flow and one model per target with a copula, and weighs them by their likelihood on held-out
rows. Up to 2,000 rows it adds a
[Gaussian process](../math/joint.md#a-gaussian-process-for-few-rows), and trains in five folds,
so that every row also serves to weigh and to calibrate.

A corner plot shows one prediction: each target alone, each pair, the true values and the region.

```python
from torchregress.viz import plot_corner

fig, axes = plot_corner(
    pred, row=0, truth=y_new[0], region=region, names=["$y_1$", "$y_2$", "$y_3$"]
)
```

![Corner plot of one joint prediction, with its 90% region and the true values](../assets/images/joint/guide/example_corner.png){ width="704" }

## Three intervals are not a region

```python
each = torch.stack(
    [model.region(x_new, interest=[j]).contains(y_new[:, [j]]) for j in range(3)], dim=1
)
for j in range(3):
    print(f"90% intervals of y{j + 1} hold {each[:, j].float().mean():.0%}")
print(f"all three together hold {each.all(1).float().mean():.0%}")
```

```text
90% intervals of y1 hold 91%
90% intervals of y2 hold 89%
90% intervals of y3 hold 91%
all three together hold 78%
```

If the claim is about the object, use a region.

## Your own network

| The targets | Loss |
|:--|:--|
| are Gaussian, with a covariance that depends on the input | [`MultivariateGaussianLoss`][torchregress.losses.MultivariateGaussianLoss] |
| are many: a spectrum, a profile | [`LowRankGaussianLoss`][torchregress.losses.LowRankGaussianLoss] |
| have several modes | [`MixtureDensityLoss(n_targets=, covariance_type="full")`][torchregress.losses.MixtureDensityLoss] |
| have outliers | the same with `df=5`: Student-t components, a [`StudentTMixture`][torchregress.distributions.StudentTMixture] |
| are skewed, each in its way | [`GaussianCopulaSplineLoss`][torchregress.losses.GaussianCopulaSplineLoss] |
| have any shape | [`NormalizingFlowLoss`][torchregress.losses.NormalizingFlowLoss], or [`FlowMatchingLoss`][torchregress.losses.FlowMatchingLoss] on a [`FlowMatchingMLP`][torchregress.models.FlowMatchingMLP] |

Their `distribution(net(x))` predicts whole vectors, and
[`JointConformal`][torchregress.joint.JointConformal] gives it regions with a guaranteed coverage:

```python
from torchregress.joint import JointConformal
from torchregress.losses import MultivariateGaussianLoss
from torchregress.metrics import energy_score

loss_fn = MultivariateGaussianLoss(n_targets=3)
net = torch.nn.Sequential(
    torch.nn.Linear(2, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, 64), torch.nn.SiLU(),
    torch.nn.Linear(64, loss_fn.n_outputs),
)
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(1000):
    rows = torch.randint(len(x), (256,))
    opt.zero_grad()
    loss_fn(net(x[rows]), y[rows]).backward()
    opt.step()

x_cal, y_cal = simulate(1000, seed=2)
with torch.no_grad():
    mine_cal, mine = loss_fn.distribution(net(x_cal)), loss_fn.distribution(net(x_new))
conformal = JointConformal(alpha=0.1).fit(mine_cal, y_cal)
out = conformal(mine)  # the predictions, carrying their regions
print(f"90% regions hold {coverage(out, y_new):.1%}, "
      f"energy score {energy_score(mine, y_new):.3f}")
```

```text
90% regions hold 88.7%, energy score 0.480
```

The score decides the shape of the region, and the calibration its size:

| Score | Region | Good for |
|:--|:--|:--|
| [`MahalanobisScore`][torchregress.joint.MahalanobisScore] | an ellipsoid | Gaussian predictions, missing targets (default for both) |
| [`HPDScore`][torchregress.joint.HPDScore] | the densest set, in pieces if need be | mixtures, flows and draws (default) |
| [`MaxResidualScore`][torchregress.joint.MaxResidualScore] | a box | reporting one interval per target that hold together |
| [`LatentScore`][torchregress.joint.LatentScore], [`DensityScore`][torchregress.joint.DensityScore] | a ball in latent space, a density level set | flows, when `HPDScore` is too slow |

`conformal.region(mine)` returns the region itself, with volumes, draws and bounding boxes.

## Check it

```python
from torch.distributions import Independent, Normal
from torchregress.viz import plot_joint_diagnostics

unlinked = Independent(Normal(pred.mean, pred.stddev), 1)  # the same, without the link
fig, axes = plot_joint_diagnostics(unlinked, y_new)
```

![Diagnostics of a model that ignores the link between the targets](../assets/images/joint/guide/example_diagnostics.png){ width="1114" }

Orange marks a departure at the 5% level. Each target alone is right here (the PIT curves are teal),
but the joint checks are not: this model thinks the targets are unrelated. The same numbers come from
[`dependence_error`][torchregress.metrics.dependence_error],
[`hpd_coverage`][torchregress.metrics.hpd_coverage] and
[`tarp_level`][torchregress.metrics.tarp_level]; [`energy_score`][torchregress.metrics.energy_score]
and [`variogram_score`][torchregress.metrics.variogram_score] rank models.

## Missing targets and targets of interest

[`as_joint`][torchregress.joint.as_joint] gives any joint distribution a density for rows with missing
targets: a mask integrates them out. [`marginal`][torchregress.distributions.marginal] keeps the
targets you ask for, and [`condition`][torchregress.distributions.condition] fixes the ones you know.

```python
from torchregress.distributions import condition, marginal
from torchregress.joint import as_joint

seen = torch.rand_like(y_new) < 0.7
score = as_joint(mine).log_prob(y_new, mask=seen)  # of the targets that were seen
pair = marginal(mine, [0, 1])                      # y1 and y2, whatever y3 is
given = condition(mine, 0, y_new[:, 0])            # y2 and y3, once y1 is known
for j, spread in enumerate(given.stddev.mean(0), start=1):
    print(f"spread of y{j + 1}: {mine.stddev[:, j].mean():.2f}, given y1 {spread:.2f}")
```

```text
spread of y2: 0.50, given y1 0.22
spread of y3: 0.30, given y1 0.30
```

`condition` is exact for Gaussians, their mixtures, Student-t mixtures and Gaussian copulas. Any
other density, such as a flow's, is integrated along the last target once the others are known.
[Predict two blood values together](../examples/joint-targets.md) and
[Forecast a whole year, not twelve months](../examples/whole-path.md) use it.

The likelihood losses take the same `mask=`. `JointConformal().fit(pred, y, mask=seen)` calibrates
on rows with holes; [`JointRegressor.region(x, interest=[0, 1])`][torchregress.joint.JointRegressor]
calibrates a region for the targets of interest alone.

## One model per target

Models that you already have, one per target, become a joint distribution with a copula: the link
between their errors, learned from rows that they were not trained on.

```python
from torchregress.joint import GaussianCopula, SklarJoint
from torchregress.metrics import pit


def marginals(p):  # one distribution per row and target
    return Normal(p.mean, p.stddev)


z = torch.special.ndtri(pit(marginals(mine_cal), y_cal))  # normal scores
copula = GaussianCopula().fit(z)
linked = SklarJoint(marginals(mine), copula.predictive(len(x_new)))
apart = Independent(marginals(mine), 1)
print(f"nll without the link {-apart.log_prob(y_new).mean():.2f}, "
      f"with it {-linked.log_prob(y_new).mean():.2f}")
```

```text
nll without the link 1.67, with it 0.86
```

[`ConditionalGaussianCopula`][torchregress.joint.ConditionalGaussianCopula],
[`MixtureDependence`][torchregress.joint.MixtureDependence] and
[`FlowDependence`][torchregress.joint.FlowDependence] let the link change with the input or bend: keep
one if it raises the likelihood of held-out rows. [`SchaakeShuffle`][torchregress.joint.SchaakeShuffle]
reorders draws of the targets into the ranks of past rows, as weather forecasters do.
`JointRegressor("sklar", marginals=engine)` runs all of this for you, with any
[engine][torchregress.joint.MarginalEngine] that predicts one distribution per target.

## Notes

- **Repair before the region.** [`ScaleRecalibrator`][torchregress.joint.ScaleRecalibrator] fixes the
  spread of each target, [`LatentRecalibrator`][torchregress.joint.LatentRecalibrator] the size of the
  whole cloud, and [`PITCalibrator`][torchregress.calibration.PITCalibrator] the shape of each target.
  None of them changes the link.
- **Flows draw slowly** in many dimensions, and have no exact marginals. Up to about ten targets
  they are the most flexible choice.
- **Units.** Standardize the targets before training. With `units = AffineTransform(mean, std)`, one
  entry per target, train on `units.inv(y)` and predict with
  [`propagate(units, pred)`][torchregress.distributions.propagate].

Definitions: [joint prediction](../math/joint.md),
[Gaussians with a covariance](../math/likelihood.md#full-and-low-rank-covariance),
[energy score](../math/scores.md#energy-score). API: [joint](../api/joint.md),
[losses](../api/losses.md).
