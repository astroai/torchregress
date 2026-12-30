"""IVON against closed forms: the exact posterior of a linear model, and its update by hand."""

import math

import pytest
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from torchregress.ensemble import IVON, posterior_predictive
from torchregress.losses import GaussianNLLLoss

F64 = torch.float64


def fit(optimizer, loss_fn, steps):
    def closure():
        optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss

    for _ in range(steps):
        loss = optimizer.step(closure)
    return loss


@pytest.mark.parametrize(("n_samples", "steps"), [(1, 3000), (4, 2000)])
def test_posterior_of_a_linear_model(n_samples, steps):
    """At the optimum of the variational objective the mean is the exact posterior mean and each
    precision is the diagonal of the exact posterior precision."""
    torch.manual_seed(0)
    n, d, noise, prior_std = 256, 4, 0.5, 0.6
    x = torch.randn(n, d, dtype=F64) @ (torch.eye(d) + 0.4 * torch.randn(d, d)).to(F64)
    y = x.sum(1) + noise * torch.randn(n, dtype=F64)
    precision = x.T @ x / noise**2 + torch.eye(d, dtype=F64) / prior_std**2
    mean = torch.linalg.solve(precision, x.T @ y / noise**2)
    std = precision.diagonal().rsqrt()

    net = nn.Linear(d, 1, bias=False, dtype=F64)
    optimizer = IVON(
        net.parameters(), n_data=n, n_steps=steps, prior_std=prior_std, n_samples=n_samples
    )
    fit(optimizer, lambda: 0.5 * ((net(x).squeeze(1) - y) / noise).square().mean(), steps)
    q = optimizer.posterior().base_dist
    assert float(((q.mean - mean) / std).abs().max()) < 0.15
    torch.testing.assert_close(q.stddev, std, rtol=0.1, atol=0)
    torch.testing.assert_close(q.mean, parameters_to_vector(net.parameters()))


@pytest.mark.parametrize(("n_steps", "window"), [(3, 1000), (6000, 2000)])
def test_updates_by_hand(n_steps, window):
    """Four steps with two draws each, recomputed from the formulas of the paper: they follow the
    curvature ``h`` per row, with a weight decay ``delta``."""
    lr, n, beta, prior_std, init_std, rho = 0.2, 50, 0.8, 0.8, 0.1, 1 / window
    delta = 1 / (n * prior_std**2)
    h0 = 1 / (n * init_std**2) - delta
    target = torch.tensor([1.0, -2.0, 0.5], dtype=F64)
    p = nn.Parameter(torch.tensor([0.1, 0.2, -0.3], dtype=F64))
    options = {"momentum": beta, "prior_std": prior_std, "init_std": init_std, "n_samples": 2}
    optimizer = IVON([p], lr, n_data=n, n_steps=n_steps, **options)
    m, h, g = p.detach().clone(), torch.full((3,), h0, dtype=F64), torch.zeros(3, dtype=F64)
    for t in range(4):
        seen = []

        def closure():
            optimizer.zero_grad()
            loss = (p.exp() - target).square().sum()  # noqa: B023
            loss.backward()
            seen.append((p.detach().clone(), p.grad.clone(), loss.item()))  # noqa: B023
            return loss

        returned = optimizer.step(closure)
        assert float(returned) == pytest.approx(sum(s[2] for s in seen) / 2)
        variance = 1 / (n * (h + delta))
        g_hat = sum(s[1] for s in seen) / 2
        h_hat = sum(s[1] * (s[0] - m) / variance for s in seen) / 2
        g = beta * g + (1 - beta) * g_hat
        h = h + rho * (h_hat - h) + 0.5 * rho**2 * (h_hat - h) ** 2 / (h + delta)
        rate = lr * math.cos(math.pi * t / (2 * n_steps)) ** 2 if t < n_steps else 0.0
        m = m - rate * (h0 + delta) * (g / (1 - beta ** (t + 1)) + delta * m) / (h + delta)
        torch.testing.assert_close(p.detach(), m)
        q = optimizer.posterior().base_dist
        torch.testing.assert_close(q.mean, m)
        torch.testing.assert_close(q.stddev, (n * (h + delta)).rsqrt())


def test_draws_follow_the_posterior():
    p = nn.Parameter(torch.full((20_000,), 3.0, dtype=F64))
    optimizer = IVON([p], n_data=25, n_steps=1, init_std=0.14)
    draws = []

    def closure():
        draws.append(p.detach().clone())
        return 0.0

    optimizer.step(closure)
    assert float(draws[0].mean()) == pytest.approx(3.0, abs=0.01)
    assert float(draws[0].std()) == pytest.approx(0.14, rel=0.02)


def test_variances_stay_positive_on_a_concave_loss():
    torch.manual_seed(1)
    p = nn.Parameter(torch.randn(500))
    optimizer = IVON([p], lr=1e-9, n_data=10, n_steps=50, momentum=0.0)
    fit(optimizer, lambda: -1e5 * p.square().sum(), 50)
    variance = optimizer.posterior().variance
    assert bool((variance > 0).all()) and bool(variance.isfinite().all())


def test_an_unused_weight_returns_to_its_prior():
    used, unused = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(3))
    optimizer = IVON([used, unused], lr=0.5, n_data=20, n_steps=1200, prior_std=1.0, init_std=1.0)
    fit(optimizer, lambda: used.square().sum(), 1200)
    q = optimizer.posterior().base_dist
    torch.testing.assert_close(q.mean[2:], torch.zeros(3), atol=1e-4, rtol=0)
    torch.testing.assert_close(q.stddev[2:], torch.ones(3))


def test_frozen_weights_and_parameter_groups():
    torch.manual_seed(2)
    net = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2))
    net[0].bias.requires_grad_(False)
    frozen = net[0].bias.clone()
    x, y = torch.randn(30, 3), torch.randn(30, 1)
    loss_fn = GaussianNLLLoss()
    groups = [{"params": net[2].parameters(), "lr": 0.01}, {"params": net[0].parameters()}]
    optimizer = IVON(groups, n_data=30, n_steps=5)
    fit(optimizer, lambda: loss_fn(net(x), y), 5)
    torch.testing.assert_close(net[0].bias, frozen)
    with pytest.raises(ValueError, match="several parameter groups"):
        optimizer.posterior()
    q = optimizer.posterior(net.parameters())
    torch.testing.assert_close(q.mean, parameters_to_vector(net.parameters()))
    assert float(q.stddev[12:16].max()) < 1e-30 < float(q.stddev[:12].min())
    dist = posterior_predictive(net, x, loss_fn.distribution, posterior=q, n_samples=6)
    assert dist.batch_shape == (30, 1)


def test_training_resumes_from_a_checkpoint():
    def train(resume):
        torch.manual_seed(3)
        net = nn.Linear(2, 1)
        x, y = torch.randn(20, 2), torch.randn(20, 1)
        optimizer = IVON(net.parameters(), n_data=20, n_steps=8)
        fit(optimizer, lambda: (net(x) - y).square().mean(), 4)
        if resume:
            weights, state = net.state_dict(), optimizer.state_dict()
            net = nn.Linear(2, 1)
            net.load_state_dict(weights)
            optimizer = IVON(net.parameters(), n_data=99, n_steps=99)
            optimizer.load_state_dict(state)
        torch.manual_seed(4)
        fit(optimizer, lambda: (net(x) - y).square().mean(), 4)
        return optimizer.posterior()

    a, b = train(False), train(True)
    torch.testing.assert_close(a.mean, b.mean, rtol=0, atol=0)
    torch.testing.assert_close(a.stddev, b.stddev, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_data": 0}, "n_data"),
        ({"n_steps": 0}, "n_steps"),
        ({"momentum": 1.0}, "momentum"),
        ({"prior_std": 0.0}, "prior_std"),
        ({"init_std": -1.0}, "init_std"),
        ({"n_samples": 0}, "n_samples"),
    ],
)
def test_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        IVON([nn.Parameter(torch.zeros(1))], **{"n_data": 5, "n_steps": 5, **kwargs})
