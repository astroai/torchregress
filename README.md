# torchregress

<p align="center">
    <img src="https://raw.githubusercontent.com/astroai/torchregress/main/docs/assets/images/logo.png" alt="torchregress logo" width="200">
</p>

<p align="center">
    <em>Building blocks for uncertainty-aware regression in PyTorch</em>
</p>

<p align="center">
<a href="https://pypi.org/project/torchregress/" aria-label="PyPI package version"><img src="https://img.shields.io/pypi/v/torchregress.svg" alt="PyPI"></a>
<a href="https://opensource.org/licenses/MIT" aria-label="License"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
<a href="https://github.com/astroai/torchregress/actions/workflows/ci.yml" aria-label="CI status"><img src="https://img.shields.io/github/actions/workflow/status/astroai/torchregress/ci.yml?branch=main&label=CI" alt="CI"></a>
<a href="https://pypi.org/project/torchregress/" aria-label="Python versions"><img src="https://img.shields.io/pypi/pyversions/torchregress.svg" alt="Python versions"></a>
<a href="https://astroai.github.io/torchregress/" aria-label="Documentation, stable"><img src="https://img.shields.io/badge/docs-stable-brightgreen" alt="Docs: stable"></a>
<a href="https://astroai.github.io/torchregress/edge/" aria-label="Documentation, edge"><img src="https://img.shields.io/badge/docs-edge-orange" alt="Docs: edge"></a>
</p>

torchregress adds predictive distributions, intervals with guaranteed coverage and robust fits to your own
PyTorch training loop. Losses are modules, metrics are functions, and a prediction is a
`torch.distributions` object that you can score, recalibrate, combine and store.

```bash
pip install torchregress
```

## Example

```python
import torch
import torchregress as tr

torch.manual_seed(0)
x = torch.randn(3000, 4)
y = x[:, :1] + (0.2 + x[:, 1:2].abs()) * torch.randn(3000, 1)  # the noise depends on x
train, cal, test = torch.arange(3000).split([1500, 500, 1000])

# Train a network that predicts a mean and a spread
net = torch.nn.Sequential(
    torch.nn.Linear(4, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2)
)
loss_fn = tr.GaussianNLLLoss()
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for _ in range(200):
    opt.zero_grad()
    loss_fn(net(x[train]), y[train]).backward()
    opt.step()


def predict(rows):
    with torch.no_grad():
        return loss_fn.distribution(net(x[rows]))  # a torch.distributions.Normal


# Score it, and make its 90% intervals hold
pred = predict(test)
print(f"CRPS {tr.crps(pred, y[test]):.3f}")
cp = tr.SplitConformal(alpha=0.1).fit(predict(cal), y[cal])
low, high = tr.interval(cp(pred))
print(f"90% intervals hold {tr.coverage((low, high), y[test]):.0%}")
```

```text
CRPS 0.555
90% intervals hold 92%
```

Predictions compose. Here the labels carry a known error and stop at a detection limit: say so, and the network
learns the target behind them.

```python
from torch.distributions import Normal
from torchregress.distributions import censor, convolve

target = loss_fn.distribution(net(x))
measured = convolve(target, Normal(0.0, 0.3))  # plus the error of its label
reading = censor(measured, low=-2.0)           # on an instrument that stops at -2
loss = tr.nll(reading, y.clamp(min=-2.0))
```

With a table and no network of your own, `JointRegressor` trains one, for one target or for several
together. Several get one region per row for the whole vector:

```python
targets = torch.cat([y, 0.5 * y + 0.2 * torch.randn_like(y)], dim=1)
model = tr.JointRegressor("gaussian").fit(x[:2000], targets[:2000])  # tensors or arrays
joint = model.predict(x[test])             # one joint distribution per row
region = model.region(x[test], alpha=0.1)  # 90% regions
print(f"90% regions hold {tr.coverage(region, targets[test]):.0%}")
```

```text
90% regions hold 93%
```

<p align="center">
<img src="https://astroai.github.io/torchregress/assets/images/joint/guide/example_corner.png" alt="Corner plot of one joint prediction, with its 90% region and the true values" width="480">
</p>

## What is in it

| Module | For |
|:--|:--|
| `losses` | distributions, quantiles, robust fits, limits, counts, ordered classes, noisy inputs, rare targets |
| `distributions` | mixture, convolve, propagate, censor, truncate, marginal, condition; quantiles and intervals; more families; tables for files |
| `metrics` | point, interval, distribution and joint scores; calibration checks |
| `conformal`, `estimators` | intervals with guaranteed coverage for any model, scikit-learn models included |
| `calibration` | recalibration on held-out rows |
| `ensemble` | IVON, SWAG, Laplace, variational layers, stacking weights |
| `joint` | several targets: heads, copulas, regions, recalibration |
| `inference` | prediction-powered and doubly robust estimates, likelihood ratios, confidence sets |
| `algorithms`, `test_time` | regression calibration, SIMEX, IRLS; covariate and label shift |
| `models`, `utils`, `viz` | network parts, bases, plots |
| `experimental` | younger methods; names may change in any release |

Before 1.0, a minor release can still rename or remove things, and the changelog gives the replacement of each.
The names in the quick start and the guides are the ones meant to stay.

The [documentation](https://astroai.github.io/torchregress/) has a
[quick start](https://astroai.github.io/torchregress/getting-started/quickstart/), one short guide per task,
[examples](https://astroai.github.io/torchregress/examples/) with figures, the
[math](https://astroai.github.io/torchregress/math/) and the
[API](https://astroai.github.io/torchregress/api/). Scores are tested against scoringrules, SciPy and
scikit-learn, and [benchmarks](https://astroai.github.io/torchregress/benchmarks/) compare the methods with
other libraries.

torchregress needs Python 3.12 or newer and PyTorch 2.13 or newer. `pip install "torchregress[viz]"` adds
matplotlib for the plots.

## Development

```bash
git clone https://github.com/astroai/torchregress.git
cd torchregress
pixi install
pixi run ci    # lint, types, tests, docs
```

See [CONTRIBUTING.md](https://github.com/astroai/torchregress/blob/main/CONTRIBUTING.md) and the
[changelog](https://github.com/astroai/torchregress/blob/main/CHANGELOG.md). MIT license.

To cite torchregress, use **Cite this repository** on its
[GitHub page](https://github.com/astroai/torchregress). The docs name the paper behind each method.
