# torchregress

<p align="center">
    <em>A PyTorch library for regression, uncertainty quantification, and robust estimation</em>
</p>

<p align="center">
<a href="https://pypi.org/project/torchregress/" aria-label="PyPI package version"><img src="https://img.shields.io/pypi/v/torchregress.svg" alt="PyPI"></a>
<a href="https://opensource.org/licenses/MIT" aria-label="License"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
<a href="https://github.com/astroai/torchregress/actions/workflows/ci.yml" aria-label="CI status"><img src="https://img.shields.io/github/actions/workflow/status/astroai/torchregress/ci.yml?branch=main&label=CI" alt="CI"></a>
<a href="https://pypi.org/project/torchregress/" aria-label="Python versions"><img src="https://img.shields.io/pypi/pyversions/torchregress.svg" alt="Python versions"></a>
<a href="https://astroai.github.io/torchregress/" aria-label="Documentation"><img src="https://img.shields.io/badge/docs-astroai.github.io-blue.svg" alt="Documentation"></a>
</p>

**torchregress** is a PyTorch library of regression losses, metrics, and calibration tools for problems where you need more than a single point prediction — uncertainty, robustness, and messy real-world data included.

It plugs into standard training loops and supports missing data and sample weights out of the box.

---

## Features & Capabilities

torchregress is built for regression problems that are messy. In plain terms, it helps you:

- **Predict distributions** — Train models that output means, spreads, quantiles, or full predictive distributions when a single point estimate is not enough.
- **Measure and separate uncertainty** — Distinguish irreducible data noise from model uncertainty, and evaluate whether predicted ranges are trustworthy.
- **Stay robust on dirty data** — Handle missing values, sample weights, outliers, noisy inputs and labels, censored targets, and imbalanced or rare outcomes without bolting on ad hoc fixes.
- **Calibrate and guarantee coverage** — Turn a trained model into well-calibrated intervals or conformal prediction sets with stated coverage properties.
- **Adapt to distribution shifts** — Lightweight test-time tools when deployment data differs from what you trained on.
- **Evaluate the right metrics** — Metrics for point error, interval quality, distributional accuracy, and calibration — not just average squared error.

Every loss and metric drops into a normal PyTorch training loop. For method names, API details, and worked examples, see the [documentation](https://astroai.github.io/torchregress/).

Metrics are tested against reference implementations (scoringrules, properscoring, scipy, scikit-learn), and before 0.3.0 the whole library went through an [audit](https://github.com/astroai/torchregress/blob/main/docs/reports/audit_0.3.0.md) in which every defect found got a regression test.

## Installation

### From PyPI

```bash
pip install torchregress
```

Optional extras:

```bash
pip install "torchregress[flows]"   # normalizing flows (zuko)
pip install "torchregress[viz]"     # plotting helpers (matplotlib)
```

torchregress needs Python 3.12 or newer (tested on 3.12, 3.13 and 3.14) and PyTorch 2.13 or newer. Install the PyTorch build for your hardware first (see [pytorch.org](https://pytorch.org/get-started/locally/)) if you need CUDA.

### Dev / Source Setup (pixi)

This project uses [pixi](https://pixi.sh) for development.

```bash
git clone https://github.com/astroai/torchregress.git
cd torchregress
pixi install

pixi run test        # pytest + coverage
pixi run lint        # ruff check + format --check
pixi run typecheck   # ty
pixi run docs        # zensical build --strict
pixi run ci          # lint + typecheck + test + docs
```

---

## Onboarding Recipes

### 1. Parametric Aleatoric UQ (Heteroscedastic Gaussian)
Train a network that outputs both a mean $\mu(x)$ and log-variance $\log\sigma^2(x)$ using a proper scoring rule (Gaussian NLL), and evaluate with the Continuous Ranked Probability Score (CRPS).

```python
import torch
import torch.nn as nn
from torchregress.losses import GaussianNLLLoss
from torchregress.metrics import crps_gaussian

# Model outputs [mean, log_variance]
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = GaussianNLLLoss()

# Training loop
for x, y in train_loader:
    optimizer.zero_grad()
    pred = model(x)  # Shape: [Batch, 2]
    loss = loss_fn(pred, y)
    loss.backward()
    optimizer.step()

# Evaluation
model.eval()
with torch.no_grad():
    out = model(x_val)
    mu, logvar = out[:, 0], out[:, 1]
    std = torch.exp(0.5 * logvar)
    val_crps = crps_gaussian(mu, std, y_val)
    print(f"Validation CRPS: {val_crps:.4f}")
```

### 2. Non-Parametric Quantile Regression
Estimate multiple target quantiles simultaneously with crossover penalties to prevent quantile crossing.

```python
import torch
import torch.nn as nn
from torchregress.losses import MultiQuantileLoss, QuantileCrossoverLoss

# Predict 3 quantiles: 10%, 50%, 90%
quantiles = [0.1, 0.5, 0.9]
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

pinball_loss = MultiQuantileLoss(quantiles=quantiles)
crossover_penalty = QuantileCrossoverLoss(quantiles=quantiles)

# Training loop
for x, y in train_loader:
    optimizer.zero_grad()
    pred = model(x)  # Shape: [Batch, 3]
    loss = pinball_loss(pred, y) + 0.1 * crossover_penalty(pred, y)
    loss.backward()
    optimizer.step()
```

### 3. Distribution-Free Conformal Prediction
Wrap a pre-trained regression model to output interval predictions with guaranteed $90\%$ coverage.

```python
import torch
from torchregress.losses import SplitConformal

# Assume base_model is a pre-trained point estimator model(x) -> y_pred
base_model.eval()

# Calibrate conformal thresholds
conformal = SplitConformal(alpha=0.1)
x_cal = torch.randn(200, 10)  # Calibration features
y_cal = torch.randn(200, 1)   # Calibration targets
with torch.no_grad():
    y_cal_pred = base_model(x_cal)
conformal.calibrate(y_cal_pred, y_cal)

# Predict 90% prediction intervals on new test targets
x_test = torch.randn(10, 10)
with torch.no_grad():
    y_test_pred = base_model(x_test)
lower, upper = conformal.predict_interval(y_test_pred)
```

### 4. Joint Multi-Target Prediction
Predict several targets *together*: one joint distribution per row, and a prediction region for the whole vector with a calibrated coverage statement.

```python
from torchregress.joint import JointRegressor

model = JointRegressor().fit(X, Y)        # X [N, p], Y [N, d] (arrays, tensors or pandas/polars frames); NaN marks a missing target
dist = model.predict(X_new)               # one joint distribution per row
draws = dist.sample(1000)                 # [n, 1000, d] plausible target vectors
region = model.region(X_new, alpha=0.1)   # 90% region per row
inside = region.contains(Y_new)           # [n] booleans: is the whole vector inside?
```

<p align="center">
<img src="docs/assets/images/joint/guide/example_corner.png" alt="Corner plot of one joint prediction with its 90% prediction region and the true value" width="520">
</p>

Read the [joint guide](https://astroai.github.io/torchregress/guide/joint-regression/): heads (NSF, MDN, Gaussian, copula spline, ...) model p(y | x), `as_joint` turns any of them into one joint predictive, and regions, recalibration, diagnostics and corner plots work on it; with a worked example, a section for MCMC and simulation-based-inference users, and recipes.

---

## Development & Contribution

We welcome contributions! See [CONTRIBUTING.md](https://github.com/astroai/torchregress/blob/main/CONTRIBUTING.md) for setup, quality checks, tests, and documentation guidelines. Release notes are in the [CHANGELOG](https://github.com/astroai/torchregress/blob/main/CHANGELOG.md).

---

## License

This project is licensed under the MIT License - see the [LICENSE](https://github.com/astroai/torchregress/blob/main/LICENSE) file for details.
