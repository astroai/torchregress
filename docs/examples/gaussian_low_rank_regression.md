# Low-Rank Gaussian Regression

A network predicts a low-rank-plus-diagonal Gaussian for three targets,
$\Sigma(\mathbf x) = U(\mathbf x) U(\mathbf x)^\top + \operatorname{diag}(\mathbf d(\mathbf x))$,
trained with `LowRankGaussianLoss`. The head keeps the correlations between targets with a number
of outputs that grows linearly in the number of targets. After training, `as_joint` turns it into
a joint predictive; the example checks the learned covariance against the true noise model and
calibrates a 90% ellipsoid that covers all three targets together.

→ API: [`LowRankGaussianLoss`, `low_rank_output_dim`, `split_low_rank_gaussian_output`](../api/losses.md), [`as_joint`, `JointConformal`](../api/joint.md).
Guide: [Multi-target regression](../guide/multi-target-regression.md#23-low-rank-covariance-lowrankgaussianloss).

## When to use it

- Many correlated targets ($K$ from about 10 to 1,000): the head emits $K(R + 2)$ values per row
  and the likelihood costs $\mathcal O(K R^2)$ through the Woodbury identity, against
  $K + K(K+1)/2$ outputs and $\mathcal O(K^3)$ for a [full covariance](gaussian_full_covariance_regression.md).
- The correlations come from a few shared factors (a common systematic, a few latent drivers).

## How it works

- **Output layout.** `low_rank_output_dim(K, R)` values per row: $K$ means, the $K \times R$
  factor $U$ and $K$ diagonal variances. `split_low_rank_gaussian_output(output, K, R)` returns
  the three pieces.
- **Positive variances.** The diagonal goes through a softplus. The loss clamps variances below
  `min_variance`, and a clamped variance gets no gradient, so a raw output that starts negative
  would never recover.
- **Evaluation and joint region.** As in the [full-covariance example](gaussian_full_covariance_regression.md):
  held-out log score against the true noise model, and a conformal ellipsoid calibrated on 500
  held-out rows.

## Code

`examples/gaussian_low_rank_regression.py`, runs in a few seconds on a CPU:

```python
"""
Low-Rank Gaussian Regression Example

A network predicts a low-rank-plus-diagonal Gaussian for three targets,

    cov = cov_factor @ cov_factor.T + diag(cov_diag),

trained with ``LowRankGaussianLoss``. The head has ``low_rank_output_dim(d, r)``
outputs, linear in the number of targets ``d`` for a fixed rank ``r``, so it
scales to many targets while keeping their correlations. After training,
``as_joint`` turns the head into a joint predictive: the example compares its
covariance and held-out log score with the true noise model, and calibrates a
90% ellipsoid that covers all three targets together.

Run: python examples/gaussian_low_rank_regression.py [--epochs 40]
"""

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from torchregress.joint import GaussianJoint, JointConformal, MahalanobisScore, as_joint
from torchregress.losses import (
    LowRankGaussianLoss,
    low_rank_output_dim,
    split_low_rank_gaussian_output,
)


def make_low_rank_data(n_samples=3000, input_dim=4, n_features=3, rank=2):
    """Linear means plus low-rank Gaussian noise; returns ``x``, ``y``, the true mean and noise."""
    torch.manual_seed(42)
    x = torch.randn(n_samples, input_dim)
    weight = torch.randn(input_dim, n_features)
    bias = torch.randn(n_features)

    mean = x @ weight + bias
    cov_factor = torch.randn(n_features, rank) * 0.6
    cov_diag = torch.ones(n_features) * 0.2
    noise_dist = torch.distributions.LowRankMultivariateNormal(
        loc=torch.zeros(n_features), cov_factor=cov_factor, cov_diag=cov_diag
    )
    y = mean + noise_dist.sample((n_samples,))
    return x, y, mean, (cov_factor, cov_diag)


class LowRankGaussianModel(nn.Module):
    def __init__(self, input_dim, n_features, rank):
        super().__init__()
        self.n_features = n_features
        self.rank = rank
        hidden = 32
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        # mean (d) + factor (d * r) + diagonal (d) values per row
        self.head = nn.Linear(hidden, low_rank_output_dim(n_features, rank))

    def forward(self, x):
        mean, cov_factor, raw_diag = split_low_rank_gaussian_output(
            self.head(self.net(x)), self.n_features, self.rank
        )
        # Softplus keeps the variances positive with a gradient everywhere; the
        # loss clamps variances below ``min_variance``, and a clamped value gets none.
        return mean, cov_factor, nn.functional.softplus(raw_diag)


def train(epochs=40):
    n_features, rank = 3, 2
    x, y, true_mean, (true_factor, true_diag) = make_low_rank_data(
        n_samples=3000, input_dim=4, n_features=n_features, rank=rank
    )
    # Train on 1,500 rows, calibrate the joint region on 500, test on 1,000.
    x_train, y_train = x[:1500], y[:1500]
    x_cal, y_cal = x[1500:2000], y[1500:2000]
    x_test, y_test, mean_test = x[2000:], y[2000:], true_mean[2000:]

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)
    model = LowRankGaussianModel(input_dim=4, n_features=n_features, rank=rank)
    loss_fn = LowRankGaussianLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            mean, cov_factor, cov_diag = model(batch_x)
            loss = loss_fn(mean, batch_y, cov_factor=cov_factor, cov_diag=cov_diag)
            loss.backward()
            optimizer.step()
            running += loss.item()

        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch + 1:02d} loss {running / len(loader):.4f}")

    model.eval()

    def predictive(x_rows):
        """The trained head as a joint predictive (a ``GaussianJoint``)."""
        with torch.no_grad():
            return as_joint(loss_fn, model(x_rows))

    test = predictive(x_test)
    n_test = len(x_test)
    oracle = GaussianJoint.from_low_rank(
        mean_test, true_factor.expand(n_test, -1, -1), true_diag.expand(n_test, -1)
    )
    log_score = test.log_prob(y_test).mean().item()
    oracle_log_score = oracle.log_prob(y_test).mean().item()
    print(f"{low_rank_output_dim(n_features, rank)} outputs per row (d = {n_features}, r = {rank})")
    print("predicted covariance, first test row:")
    print(test.covariance()[0])
    print("true noise covariance:")
    print(oracle.covariance()[0])
    print(f"held-out log score {log_score:.3f} (true model {oracle_log_score:.3f})")

    # A 90% ellipsoid for all targets together, calibrated on held-out rows.
    region = JointConformal(MahalanobisScore(), alpha=0.1).calibrate(predictive(x_cal), y_cal)
    coverage = region.region(test).contains(y_test).float().mean().item()
    print(f"90% conformal ellipsoid: joint coverage on test rows {coverage:.3f}")
    return {
        "log_score": log_score,
        "oracle_log_score": oracle_log_score,
        "joint_coverage": coverage,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--epochs", type=int, default=40)
    train(epochs=parser.parse_args().epochs)


if __name__ == "__main__":
    main()
```

## Output

CPU, torch 2.14.1:

```text
epoch 05 loss 5.1790
epoch 10 loss 4.2604
epoch 15 loss 3.1780
epoch 20 loss 2.9807
epoch 25 loss 2.9177
epoch 30 loss 2.8794
epoch 35 loss 2.8651
epoch 40 loss 2.8512
12 outputs per row (d = 3, r = 2)
predicted covariance, first test row:
tensor([[ 0.3203, -0.0454,  0.0626],
        [-0.0454,  0.2851, -0.1531],
        [ 0.0626, -0.1531,  0.8592]])
true noise covariance:
tensor([[ 0.2964, -0.0640,  0.0753],
        [-0.0640,  0.2658, -0.1731],
        [ 0.0753, -0.1731,  0.9078]])
held-out log score -2.926 (true model -2.861)
90% conformal ellipsoid: joint coverage on test rows 0.880
```

The rank-2 head recovers the signs and rough size of the correlations, and its held-out log
score is 0.07 nats below that of the true model. The ellipsoid covers all three targets of 88%
of the test rows; the 90% guarantee is on average over calibration sets, and a single run with
500 calibration and 1,000 test rows moves by about 1.5 points.

## Next steps

- [Multi-target regression guide](../guide/multi-target-regression.md): choosing the rank,
  comparing heads, and evaluating the dependence with the variogram score.
- [Joint multi-target regression](../guide/joint-regression.md): `JointRegressor` fits and
  compares Gaussian, mixture, flow and copula heads for you.
