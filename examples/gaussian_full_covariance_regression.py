"""
Full-Covariance Gaussian Regression Example

A network predicts a mean and a full 2 x 2 covariance per row through a
Cholesky factor, trained with ``MultivariateGaussianLoss``. After training,
``as_joint`` turns the head into a joint predictive: the example compares its
covariance and held-out log score with the true noise model, and calibrates a
90% ellipsoid that covers both targets together.

Run: python examples/gaussian_full_covariance_regression.py [--epochs 25]
"""

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from torchregress.joint import GaussianJoint, JointConformal, MahalanobisScore, as_joint
from torchregress.losses import MultivariateGaussianLoss

TRUE_COV = torch.tensor([[0.4, 0.2], [0.2, 0.6]])  # noise covariance (correlation 0.41)


def make_full_cov_data(n_samples=3000, input_dim=3, n_features=2):
    """Linear means plus correlated Gaussian noise; returns ``x``, ``y`` and the true mean."""
    torch.manual_seed(7)
    x = torch.randn(n_samples, input_dim)
    weight = torch.randn(input_dim, n_features)
    bias = torch.randn(n_features)

    mean = x @ weight + bias
    noise_dist = torch.distributions.MultivariateNormal(
        loc=torch.zeros(n_features), covariance_matrix=TRUE_COV
    )
    y = mean + noise_dist.sample((n_samples,))
    return x, y, mean


def build_covariance_from_tril(tril_params, n_features, min_diag=1e-4):
    """Fill a lower-triangular ``L`` (softplus diagonal) and return ``L @ L.T``."""
    batch_size = tril_params.shape[0]
    tril_indices = torch.tril_indices(n_features, n_features, device=tril_params.device)
    L = torch.zeros(batch_size, n_features, n_features, device=tril_params.device)
    L[:, tril_indices[0], tril_indices[1]] = tril_params
    diag_idx = torch.arange(n_features, device=tril_params.device)
    L[:, diag_idx, diag_idx] = torch.nn.functional.softplus(L[:, diag_idx, diag_idx]) + min_diag
    return L @ L.transpose(-1, -2)


class FullCovGaussianModel(nn.Module):
    def __init__(self, input_dim, n_features):
        super().__init__()
        self.n_features = n_features
        hidden = 32
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden, n_features)
        tril_size = n_features * (n_features + 1) // 2
        self.tril_head = nn.Linear(hidden, tril_size)

    def forward(self, x):
        features = self.net(x)
        return self.mean_head(features), self.tril_head(features)


def train(epochs=25):
    n_features = 2
    x, y, true_mean = make_full_cov_data(n_samples=3000, input_dim=3, n_features=n_features)
    # Train on 1,500 rows, calibrate the joint region on 500, test on 1,000.
    x_train, y_train = x[:1500], y[:1500]
    x_cal, y_cal = x[1500:2000], y[1500:2000]
    x_test, y_test, mean_test = x[2000:], y[2000:], true_mean[2000:]

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=64, shuffle=True)
    model = FullCovGaussianModel(input_dim=3, n_features=n_features)
    loss_fn = MultivariateGaussianLoss(jitter=1e-5)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            mean, tril_params = model(batch_x)
            cov = build_covariance_from_tril(tril_params, n_features)
            loss = loss_fn(mean, batch_y, covariance_matrices=cov)
            loss.backward()
            optimizer.step()
            running += loss.item()

        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch + 1:02d} loss {running / len(loader):.4f}")

    model.eval()

    def predictive(x_rows):
        """The trained head as a joint predictive (a ``GaussianJoint``)."""
        with torch.no_grad():
            mean, tril_params = model(x_rows)
            return as_joint(loss_fn, (mean, build_covariance_from_tril(tril_params, n_features)))

    test = predictive(x_test)
    oracle = GaussianJoint.from_covariance(mean_test, TRUE_COV.expand(len(x_test), 2, 2))
    log_score = test.log_prob(y_test).mean().item()
    oracle_log_score = oracle.log_prob(y_test).mean().item()
    print("predicted covariance, first test row:")
    print(test.covariance()[0])
    print("true noise covariance:")
    print(TRUE_COV)
    print(f"held-out log score {log_score:.3f} (true model {oracle_log_score:.3f})")

    # A 90% ellipsoid for both targets together, calibrated on held-out rows.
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
    parser.add_argument("--epochs", type=int, default=25)
    train(epochs=parser.parse_args().epochs)


if __name__ == "__main__":
    main()
