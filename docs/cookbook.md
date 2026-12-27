---
icon: lucide/chef-hat
---

# Cookbook

Common tasks, each as the shortest recipe, next to the scikit-learn, MAPIE or torchmetrics code that
does the same. Run the blocks from top to bottom in one session. The names of the other libraries are
mapped in [Coming from other libraries](getting-started/coming-from.md).

## Sample data

3,000 rows, 5 inputs, and noise that grows with the first input:

```python
import torch
import torchregress as tr

torch.manual_seed(0)
X = torch.randn(3000, 5)
noise = 0.2 + 0.4 * X[:, :1].abs()
y = torch.sin(2 * X[:, :1]) + X[:, 1:2] + noise * torch.randn(3000, 1)
X_train, X_cal, X_test = X.split([2000, 500, 500])
y_train, y_cal, y_test = y.split([2000, 500, 500])
```

## A point model

=== "torchregress"

    ```python
    from torchregress.losses import WeightedMSELoss


    def fit(loss_fn, n_outputs, y=y_train, seed=0):
        """Train a small network; return the function from inputs to its output."""
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(5, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, n_outputs),
        )
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        for _ in range(200):
            opt.zero_grad()
            loss_fn(net(X_train), y).backward()
            opt.step()
        return lambda x: net(x).detach()


    point = fit(WeightedMSELoss(), 1)
    ```

=== "scikit-learn"

    ```python
    from sklearn.neural_network import MLPRegressor

    sk_point = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=300, random_state=0)
    sk_point.fit(X_train, y_train[:, 0])
    ```

The library has the losses, not the loop: any trainer works. Every loss also takes `mask=` for
missing targets and `weights=`.

## A mean and a spread

=== "torchregress"

    ```python
    loss_fn = tr.GaussianNLLLoss()
    gauss = fit(loss_fn, 2)
    pred = loss_fn.distribution(gauss(X_test))  # a Normal per row
    ```

=== "Arrays in, distributions out"

    ```python
    auto = tr.JointRegressor("gaussian")  # trains, stops early, recalibrates
    auto_pred = auto.fit(X_train, y_train).predict(X_test)
    ```

=== "scikit-learn"

    ```python
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel

    gp = GaussianProcessRegressor(RBF() + WhiteKernel(), random_state=0)
    gp.fit(X_train[:500], y_train[:500, 0])  # the cost grows as n^3
    gp_mean, gp_std = gp.predict(X_test, return_std=True)
    ```

The network learns how the noise depends on the inputs ([L2](math/likelihood.md#eq-gaussian-nll)); a
Gaussian process takes it as constant. `tr.JointRegressor("gp")` is one, for several targets too. For
skewed, heavy-tailed or two-peaked targets, only the loss changes:
[Distributions](guide/distributions.md).

## Quantiles

=== "torchregress"

    ```python
    quantile_loss = tr.MultiQuantileLoss([0.05, 0.5, 0.95])
    quantiles = fit(quantile_loss, 3)
    q_pred = quantile_loss.distribution(quantiles(X_test))  # a QuantileDistribution, sorted
    ```

=== "scikit-learn"

    ```python
    from sklearn.ensemble import HistGradientBoostingRegressor

    sk_q = [
        HistGradientBoostingRegressor(loss="quantile", quantile=a, random_state=0)
        .fit(X_train, y_train[:, 0])
        for a in (0.05, 0.95, 0.5)
    ]
    ```

One network predicts all the levels ([Q1](math/quantiles.md#eq-pinball)); scikit-learn fits one model
per level.

## Intervals with guaranteed coverage

=== "torchregress"

    ```python
    cp = tr.SplitConformal(alpha=0.1).fit(point(X_cal), y_cal)
    low, high = tr.interval(cp(point(X_test)))
    ```

=== "MAPIE"

    ```python
    from mapie.regression import SplitConformalRegressor

    mapie = SplitConformalRegressor(sk_point, confidence_level=0.9, prefit=True)
    mapie.conformalize(X_cal.numpy(), y_cal[:, 0].double().numpy())
    _, mapie_intervals = mapie.predict_interval(X_test.numpy())  # [n, 2, 1]
    ```

=== "Any scikit-learn model"

    ```python
    from sklearn.ensemble import RandomForestRegressor

    forest = RandomForestRegressor(min_samples_leaf=5, random_state=0)
    model = tr.ConformalRegressor(forest)  # holds out 25% of the rows
    rf_low, rf_high = model.fit(X_train, y_train[:, 0]).predict_interval(X_test)
    ```

The calibration rows set one width for all inputs ([C1](math/conformal.md#eq-conformal-quantile)). When
the prediction has a spread, as `Normal(mu, sigma)` does, the width follows it.

## Conformalized quantiles

=== "torchregress"

    ```python
    cqr = tr.CQR(alpha=0.1).fit(quantile_loss.distribution(quantiles(X_cal)), y_cal)
    out = cqr(q_pred)
    ```

=== "MAPIE"

    ```python
    from mapie.regression import ConformalizedQuantileRegressor

    mapie_cqr = ConformalizedQuantileRegressor(sk_q, confidence_level=0.9, prefit=True)
    mapie_cqr.conformalize(X_cal.numpy(), y_cal[:, 0].double().numpy())
    _, cqr_intervals = mapie_cqr.predict_interval(X_test.numpy())
    ```

The band keeps its shape, wide where the noise is large, and both ends move by one calibrated amount
([C3](math/conformal.md#eq-cqr)).

## Coverage within groups

```python
def group(x):
    return (x[:, 0] > 0).long()


per_group = tr.SplitConformal(alpha=0.1).fit(point(X_cal), y_cal, groups=group(X_cal))
group_low, group_high = tr.interval(per_group(point(X_test), groups=group(X_test)))
```

Each group gets a threshold of its own, so the coverage holds in each
([group-wise coverage](math/conformal.md#group-wise-coverage)). Groups are integers:
`names, groups = np.unique(labels, return_inverse=True)` numbers a column of names, and
`np.searchsorted(names, new_labels)` the new rows.

## Outliers

=== "torchregress"

    ```python
    from torchregress.losses import WeightedHuberLoss

    y_dirty = y_train.clone()
    y_dirty[:100] += 15.0  # 5% of the labels are wrong
    robust = fit(WeightedHuberLoss(delta=1.0), 1, y=y_dirty)
    ```

=== "scikit-learn"

    ```python
    from sklearn.linear_model import HuberRegressor

    sk_robust = HuberRegressor(epsilon=1.35).fit(X_train, y_dirty[:, 0])
    ```

The same loss, on a network instead of a line. Others go further: [Outliers](guide/robust.md).

## A deep ensemble

```python
from torchregress.metrics import uncertainty_decomposition

members = [loss_fn.distribution(fit(loss_fn, 2, seed=s)(X_test)) for s in range(3)]
ensemble = tr.mixture(members)
parts = uncertainty_decomposition(members)  # variances: aleatoric, epistemic, total
```

The epistemic part is the disagreement of the members
([U2](math/uncertainty.md#eq-ensemble-decomposition)): large where the data say little.

## Scores

=== "torchregress"

    ```python
    from torchregress.metrics import report

    laws = {
        "Gaussian": pred,
        "quantiles": q_pred,
        "ensemble": ensemble,
        "one call": auto_pred,
    }
    for name, p in laws.items():
        inside = tr.coverage(p, y_test, alpha=0.1)
        print(f"{name:9}  CRPS {tr.crps(p, y_test):.3f}, intervals hold {inside:.0%}")

    tr.rmse(point(X_test), y_test)  # of a point prediction
    tr.interval_score(out, y_test)  # of intervals: narrow ones that hold do best
    report(pred, y_test)            # all the scores that apply, by name
    ```

    ```text
    Gaussian   CRPS 0.347, intervals hold 86%
    quantiles  CRPS 0.340, intervals hold 87%
    ensemble   CRPS 0.347, intervals hold 86%
    one call   CRPS 0.335, intervals hold 90%
    ```

=== "torchmetrics"

    ```python
    from torchmetrics.regression import MeanSquaredError

    tm_rmse = MeanSquaredError(squared=False)(point(X_test), y_test)
    ```

=== "scikit-learn"

    ```python
    from sklearn.metrics import mean_pinball_loss, root_mean_squared_error

    sk_rmse = root_mean_squared_error(y_test, point(X_test))  # the truth comes first
    sk_pinball = mean_pinball_loss(y_test[:, 0], sk_q[1].predict(X_test), alpha=0.95)
    ```

The prediction comes first, as in torch and torchmetrics. The CRPS scores a whole distribution, in
the units of \(y\) ([S6](math/scores.md#eq-crps-gaussian)); [Metrics](guide/metrics.md) has the others.

## Several targets

=== "Arrays in, regions out"

    ```python
    Y_train = torch.cat([y_train, 0.8 * y_train + 0.3 * torch.randn_like(y_train)], 1)
    model = tr.JointRegressor("gaussian").fit(X_train, Y_train)
    joint = model.predict(X_test)             # one distribution over both targets, per row
    region = model.region(X_test, alpha=0.1)  # 90% regions for the pair
    ```

=== "Your own network"

    ```python
    from torchregress.losses import LowRankGaussianLoss

    joint_loss = LowRankGaussianLoss(n_targets=2, rank=1)
    head = fit(joint_loss, joint_loss.n_outputs, y=Y_train)
    joint = joint_loss.distribution(head(X_test))
    ```

The prediction keeps the link between the targets ([L6](math/likelihood.md#eq-lowrank)). See
[Several targets](guide/several-targets.md) for other shapes, missing targets and checks.

## A table with gaps and text, in scikit-learn

```python
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

table = pd.DataFrame(X_train.numpy(), columns=list("abcde"))
table["city"] = np.where(table["c"] > 0, "Paris", "Rome")
table.loc[::7, "b"] = np.nan

prepare = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), ["city"]),
    remainder=SimpleImputer(add_indicator=True),  # fills a gap, and says where it was
)
pipe = make_pipeline(prepare, tr.JointRegressor("gaussian"))


def crps(model, X, y):
    return -float(tr.crps(model.predict(X), y))  # scikit-learn wants the largest score


scores = cross_val_score(pipe, table, y_train, cv=3, scoring=crps)
print(f"CRPS on rows left out: {-scores.mean():.3f}")
model = tr.ConformalRegressor(pipe).fit(table, y_train)
table_low, table_high = model.predict_interval(table)
```

```text
CRPS on rows left out: 0.363
```

`JointRegressor` and `ConformalRegressor` are scikit-learn estimators, for its pipelines,
`cross_val_score` and `GridSearchCV`. Without `scoring=`, these compare the R² of the means, which does
not see the spreads. `ConformalRegressor` takes any estimator, a whole pipeline included. A gap in the
targets (NaN) needs no step of its own: `JointRegressor` learns from the others.

## Save a model

```python
torch.save(model, "model.pt")  # any fitted object, or a prediction
model = torch.load("model.pt", weights_only=False)  # only a file that you trust
table_low, table_high = model.predict_interval(table)
```

Load it with the version of torchregress that saved it. `map_location="cpu"` brings a model from a GPU
to a computer without one.
