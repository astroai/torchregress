---
icon: lucide/shield
---

# Outliers

Squared error lets one bad label pull the whole fit. A robust loss bounds that pull.

[![Lines fitted by three losses to labels of which a fifth are wrong, and their errors on the correct values](../assets/gallery/robust-losses.png){ width="861" }](../examples/robust-losses.md)

```python
import torch
from torchregress import losses
from torchregress.metrics import rmse

torch.manual_seed(0)
x = 4 * torch.rand(1500, 1) - 2
clean = torch.sin(2 * x)
y = clean + 0.1 * torch.randn_like(x)
bad = torch.rand_like(y) < 0.1
y = torch.where(bad, y + 5.0, y)  # 10% of the labels are off by 5


def fit(loss_fn, steps=400):
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, 64), torch.nn.SiLU(), torch.nn.Linear(64, 1)
    )
    opt = torch.optim.Adam([*net.parameters(), *loss_fn.parameters()], lr=1e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(net(x), y).backward()
        opt.step()
    return net


loss_fns = {
    "squared error": losses.WeightedMSELoss(),
    "Huber": losses.WeightedHuberLoss(delta=0.2),
    "Cauchy": losses.RobustLoss(alpha=0.0, scale=0.2),
}
for name, loss_fn in loss_fns.items():
    error = rmse(fit(loss_fn)(x).detach(), clean)
    print(f"{name:14}{error:.3f} from the clean curve")
```

```text
squared error 0.537 from the clean curve
Huber         0.035 from the clean curve
Cauchy        0.029 from the clean curve
```

[Some labels are in the wrong unit](../examples/robust-losses.md) compares them on real data.

## Which loss

| Loss | A far outlier | Use it |
|:--|:--|:--|
| [`WeightedL1Loss`][torchregress.losses.WeightedL1Loss], [`WeightedHuberLoss`][torchregress.losses.WeightedHuberLoss] | pulls with a constant force | first: convex, one scale to set |
| [`RobustLoss`][torchregress.losses.RobustLoss] | pulls less the farther it is, as `alpha` falls from 2 to −2 | when outliers are frequent; `adaptive=True` learns the shape and the scale |
| [`TukeyBiweightLoss`][torchregress.losses.TukeyBiweightLoss] | does not pull at all | to finish a fit that started with Huber: it is not convex |
| [`GaussianCRPSLoss`][torchregress.losses.GaussianCRPSLoss], [`DistributionNLLLoss(StudentT)`][torchregress.losses.DistributionNLLLoss] | is explained by the tails | when you also want a [predictive distribution](distributions.md) |

Set the scale (`delta`, `scale`, `c`) to about one to two times the noise of the good labels. If
the bad labels all lie on one side, as here, every convex loss keeps a small bias.

If each label comes with its own error bar, the problem is another one: see
[Noisy labels and inputs](noise.md).

## Robust refits

[`iteratively_reweighted_fit`][torchregress.algorithms.iteratively_reweighted_fit] makes any
least-squares fit robust: it fits, gives rows with large residuals less weight, and fits again.
The scale comes from the residuals themselves. Any model that takes weights will do:

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from torchregress.algorithms import iteratively_reweighted_fit


def refit(model, w):
    model = make_pipeline(SplineTransformer(8), Ridge(1e-3))
    return model.fit(x.numpy(), y[:, 0].numpy(), ridge__sample_weight=w.numpy())


def residuals(model):
    return y[:, 0] - torch.as_tensor(model.predict(x.numpy()), dtype=y.dtype)


start = refit(None, torch.ones(len(x)))
result = iteratively_reweighted_fit(residuals, refit, start, weight="huber")
result = iteratively_reweighted_fit(residuals, refit, result["state"], weight="tukey")
error = rmse(y[:, 0] - residuals(result["state"]), clean[:, 0])
unused = (result["weights"] == 0).float().mean()
print(f"{error:.3f} from the clean curve, with {unused:.0%} of the labels left out")
```

```text
0.006 from the clean curve, with 11% of the labels left out
```

For many small fits at once, such as one spectrum per row with its own noise,
[`batched_iteratively_reweighted_fit`][torchregress.algorithms.batched_iteratively_reweighted_fit]
runs them as one batch under a Student-t likelihood and reports a status and standard errors per
row. [`BatchedIRLSProblem.gauss_newton`][torchregress.algorithms.BatchedIRLSProblem] builds the
problem from any differentiable model ([an example](noise.md#from-measurements-back-to-labels)). For a
loop of your own, [`robust_weights`][torchregress.algorithms.robust_weights] gives the weights of
standardized residuals, and
[`solve_normal_equations`][torchregress.algorithms.solve_normal_equations] solves the small systems,
with coefficients kept positive if you ask for it.

Definitions: [robust estimation](../math/robust.md). API:
[losses](../api/losses.md), [algorithms](../api/algorithms.md).
