"""Posteriors over the weights against closed forms, and the predictions pooled over them."""

import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import (
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    kl_divergence,
)
from torch.func import functional_call, grad_and_value, jacrev, vmap
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from torchregress.distributions import mixture
from torchregress.ensemble import SWAG, laplace, posterior_predictive
from torchregress.ensemble.posterior import _output_information
from torchregress.losses import GaussianNLLLoss, MixtureDensityLoss, MultivariateGaussianLoss

F64 = torch.float64
gaussian = GaussianNLLLoss().distribution


@pytest.fixture(scope="module")
def linear_model():
    """Bayesian linear regression with known noise: data, network at the posterior mean, and
    the exact posterior precision of the weights."""
    g = torch.Generator().manual_seed(0)
    n, d, noise, prior = 300, 4, 0.5, 2.0
    x = torch.randn(n, d, generator=g, dtype=F64) @ (
        torch.eye(d, dtype=F64) + 0.4 * torch.randn(d, d, generator=g, dtype=F64)
    )
    y = x.sum(1) + 0.7 + noise * torch.randn(n, generator=g, dtype=F64)
    design = torch.cat([x, torch.ones(n, 1, dtype=F64)], 1)
    precision = design.T @ design / noise**2 + prior * torch.eye(d + 1, dtype=F64)
    mean = torch.linalg.solve(precision, design.T @ y / noise**2)
    net = nn.Linear(d, 1, dtype=F64)
    vector_to_parameters(mean, net.parameters())
    return {
        "x": x,
        "y": y,
        "design": design,
        "net": net,
        "noise": noise,
        "prior": prior,
        "mean": mean,
        "precision": precision,
        "head": lambda out: Normal(out, noise),
    }


# ------------------------------------------------------------------- posterior_predictive


class Net(nn.Module):
    """Every kind of layer whose behaviour depends on the mode."""

    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(3, 16)
        self.norm = nn.BatchNorm1d(16)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(16, 2)

    def forward(self, x):
        h = self.drop(torch.tanh(self.norm(self.inp(x))))
        return self.out(F.dropout(h, 0.1, training=self.training))


def test_dropout_stays_on_and_the_network_is_left_as_it_was():
    torch.manual_seed(0)
    net, x = Net(), torch.randn(50, 3)
    net(x)  # fills the running statistics
    net.eval()
    net.drop.train()  # an unusual state, to be restored module by module
    state = copy.deepcopy(net.state_dict())
    dist = posterior_predictive(net, x, gaussian, n_samples=8)
    assert isinstance(dist, MixtureSameFamily) and dist.batch_shape == (50, 1)
    assert bool((dist.component_distribution.mean.std(-1) > 0).all())
    assert [m.training for m in (net, net.norm, net.drop)] == [False, False, True]
    for name, value in net.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_mc_dropout_matches_the_moments_of_the_mask():
    """For f(x) = w'(mask * x) / (1 - p), the variance over the masks is p / (1 - p) (w'^2 x^2)."""
    torch.manual_seed(1)
    p, x = 0.3, torch.randn(4, 6)
    net = nn.Sequential(nn.Dropout(p), nn.Linear(6, 1))
    with torch.no_grad():
        dist = posterior_predictive(net, x, lambda out: Normal(out, 0.5), n_samples=20_000)
        want = p / (1 - p) * (x.square() @ net[1].weight.square().T) + 0.25
        torch.testing.assert_close(dist.variance, want, rtol=0.05, atol=0)
        torch.testing.assert_close(dist.mean, net.eval()(x), rtol=0, atol=0.03)


def test_a_deterministic_network_needs_a_posterior():
    x = torch.randn(4, 3)
    with pytest.raises(ValueError, match="pass posterior="):
        posterior_predictive(nn.Linear(3, 2), x, gaussian)
    with pytest.raises(ValueError, match="pass posterior="):
        posterior_predictive(nn.Sequential(nn.Dropout(0.0), nn.Linear(3, 2)), x, gaussian)
    with pytest.raises(ValueError, match="n_samples"):
        posterior_predictive(nn.Dropout(0.5), x, gaussian, n_samples=0)


def test_the_weights_are_those_of_parameters_to_vector():
    torch.manual_seed(2)
    net = nn.Sequential(nn.Linear(3, 5), nn.LayerNorm(5), nn.Tanh(), nn.Linear(5, 2))
    before = parameters_to_vector(net.parameters()).detach().clone()
    other = copy.deepcopy(net)
    for p in other.parameters():
        nn.init.normal_(p)
    weights = parameters_to_vector(other.parameters()).detach()
    point = Independent(Normal(weights, 1e-12), 1)
    x = torch.randn(7, 3)
    dist = posterior_predictive(net, x, gaussian, posterior=point, n_samples=2)
    torch.testing.assert_close(dist.mean, gaussian(other(x)).mean)
    torch.testing.assert_close(parameters_to_vector(net.parameters()), before, rtol=0, atol=0)
    with pytest.raises(ValueError, match="42 parameters"):
        posterior_predictive(net, x, gaussian, posterior=Independent(Normal(weights[1:], 1.0), 1))


def test_networks_with_several_outputs_and_joint_heads():
    torch.manual_seed(3)

    class Pair(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body, self.mean, self.spread = nn.Dropout(0.5), nn.Linear(3, 1), nn.Linear(3, 1)

        def forward(self, x):
            h = self.body(x)
            return self.mean(h), self.spread(h)

    x = torch.randn(6, 3)
    assert posterior_predictive(Pair(), x, gaussian, n_samples=3).batch_shape == (6, 1)
    joint = MultivariateGaussianLoss(2)
    net = nn.Sequential(nn.Dropout(0.5), nn.Linear(3, joint.n_outputs))
    dist = posterior_predictive(net, x, joint.distribution, n_samples=3)
    assert dist.batch_shape == (6,) and dist.event_shape == (2,)


def test_gradients_reach_the_posterior(linear_model):
    """Bayes by backprop on any network: the evidence lower bound is stationary at its known
    optimum (the exact mean, and the diagonal of the exact precision) and nowhere near it."""
    m = linear_model
    torch.manual_seed(4)
    prior = Normal(torch.zeros(5, dtype=F64), m["prior"] ** -0.5)

    def z_scores(factor: float) -> torch.Tensor:
        """Average gradient over 30 estimates of 100 draws, in standard errors."""
        loc = nn.Parameter(m["mean"].clone())
        log_scale = nn.Parameter((factor * m["precision"].diagonal().rsqrt()).log())
        grads = []
        for _ in range(30):
            q = Normal(loc, log_scale.exp())
            dist = posterior_predictive(
                m["net"], m["x"], m["head"], posterior=Independent(q, 1), n_samples=100
            )
            nll = -dist.component_distribution.log_prob(m["y"].view(-1, 1, 1)).sum() / 100
            loss = nll + kl_divergence(q, prior).sum()
            grads.append(torch.cat(torch.autograd.grad(loss, [loc, log_scale])))
        g = torch.stack(grads)
        return g.mean(0) / (g.std(0) / len(g) ** 0.5)

    assert float(z_scores(1.0).abs().max()) < 4.0
    assert float(z_scores(1.2)[5:].min()) > 5.0
    assert float(z_scores(0.8)[5:].max()) < -5.0


# ------------------------------------------------------------------------------- laplace


def test_laplace_is_exact_for_a_linear_gaussian_model(linear_model):
    m = linear_model
    q = laplace(m["net"], m["x"], m["head"], prior_precision=m["prior"])
    assert isinstance(q, MultivariateNormal)
    torch.testing.assert_close(q.mean, m["mean"])
    torch.testing.assert_close(q.precision_matrix, m["precision"])
    x = torch.randn(6, 4, dtype=F64, generator=torch.Generator().manual_seed(1))
    design = torch.cat([x, torch.ones(6, 1, dtype=F64)], 1)
    want = m["noise"] ** 2 + ((design @ torch.linalg.inv(m["precision"])) * design).sum(1)
    torch.manual_seed(0)
    dist = posterior_predictive(m["net"], x, m["head"], posterior=q, n_samples=2000)
    torch.testing.assert_close(dist.variance.squeeze(1), want, rtol=0.01, atol=0)


def test_laplace_picks_the_prior_with_the_largest_evidence(linear_model):
    m = linear_model
    q = laplace(m["net"], m["x"], m["head"])
    likelihood = m["design"].T @ m["design"] / m["noise"] ** 2
    chosen = float((q.precision_matrix - likelihood).diagonal().mean())
    noise = m["noise"] ** 2 * torch.eye(len(m["y"]), dtype=F64)

    def evidence(precision: float) -> float:
        cov = noise + m["design"] @ m["design"].T / precision
        return float(MultivariateNormal(torch.zeros_like(m["y"]), cov).log_prob(m["y"]))

    assert all(evidence(chosen) > evidence(chosen * factor) for factor in (0.8, 0.95, 1.05, 1.25))


def test_laplace_of_a_whole_network_is_the_gauss_newton_matrix():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2)).double()
    x = torch.randn(40, 3, dtype=F64)
    q = laplace(net, x, gaussian, prior_precision=0.5)
    params = dict(net.named_parameters())

    def f(vector):
        parts = vector.split([p.numel() for p in params.values()])
        theta = {name: v.view_as(p) for v, (name, p) in zip(parts, params.items())}
        return functional_call(net, theta, (x,))

    jacobian = jacrev(f)(parameters_to_vector(net.parameters()).detach())  # [N, Q, P]
    std, slope = vmap(grad_and_value(lambda s: F.elu(s / 2) + 1))(net(x)[:, 1].detach())[::-1]
    fisher = torch.diag_embed(torch.stack([std**-2, 2 * (slope / std) ** 2], 1))
    want = torch.einsum("nap,nab,nbq->pq", jacobian, fisher.to(F64), jacobian)
    torch.testing.assert_close(q.precision_matrix, want + 0.5 * torch.eye(32, dtype=F64))
    dist = posterior_predictive(
        net,
        x[:4],
        lambda out: Normal(out[:, :1], 1e-6),
        posterior=q,
        n_samples=3000,
        linearize=True,
    )
    slope = jacobian[:4, 0]  # linear in the weights: the variance is J S J'
    variance = ((slope @ q.covariance_matrix) * slope).sum(1)
    torch.testing.assert_close(dist.variance.squeeze(1), variance, rtol=0.1, atol=0)


def test_sampled_information_agrees_with_the_divergence(monkeypatch):
    torch.manual_seed(0)
    loss = MultivariateGaussianLoss(2)
    out = torch.randn(3, loss.n_outputs, dtype=F64)
    exact = _output_information(loss.distribution, out, 1)
    torch.testing.assert_close(exact, exact.mT)
    monkeypatch.setattr("torchregress.ensemble.posterior.kl_divergence", _unknown)
    sampled = _output_information(loss.distribution, out, 10_000)
    assert float((sampled - exact).abs().max() / exact.abs().max()) < 0.03


def _unknown(p, q):
    raise NotImplementedError


def test_laplace_of_a_mixture_head_and_in_float32():
    torch.manual_seed(0)
    loss = MixtureDensityLoss(n_components=2)
    last, x = nn.Linear(4, loss.n_outputs), torch.randn(60, 4)
    q = laplace(last, x, loss.distribution)
    assert q.mean.dtype == torch.float32 and q.event_shape == (5 * loss.n_outputs,)
    dist = posterior_predictive(last, x, loss.distribution, posterior=q, n_samples=4)
    assert bool(torch.isfinite(dist.log_prob(torch.randn(60, 1))).all())


def test_laplace_errors():
    x = torch.randn(10, 3)
    with pytest.raises(ValueError, match="prior_precision must be positive"):
        laplace(nn.Linear(3, 2), x, gaussian, prior_precision=0.0)
    with pytest.raises(ValueError, match=r"\[N, Q\]"):
        laplace(nn.Sequential(nn.Linear(3, 1), nn.Flatten(0)), x, lambda out: Normal(out, 1.0))
    zero = nn.Linear(3, 1)
    nn.init.zeros_(zero.weight)
    nn.init.zeros_(zero.bias)
    with pytest.raises(ValueError, match="every weight is zero"):
        laplace(zero, x, lambda out: Normal(out, 1.0))


# ---------------------------------------------------------------------------------- SWAG


def walk(net: nn.Module, swag: SWAG, steps: int) -> torch.Tensor:
    path = []
    for _ in range(steps):
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.1 * torch.randn_like(p))
        swag.update_parameters(net)
        path.append(parameters_to_vector(net.parameters()).detach().clone())
    return torch.stack(path)


@pytest.mark.parametrize("steps", [3, 9])
def test_swag_has_the_moments_of_the_path(steps):
    torch.manual_seed(0)
    net = nn.Linear(3, 2).double()
    swag = SWAG(net, rank=4)
    path = walk(net, swag, steps)
    q = swag.posterior()
    assert isinstance(q, LowRankMultivariateNormal)
    running = torch.stack([path[: i + 1].mean(0) for i in range(steps)])
    deviations = (path - running)[-4:]
    k = len(deviations)
    # Maddox et al. 2019, Eq. 1: half of the diagonal plus half of the low-rank covariance
    want = 0.5 * path.var(0, correction=0).diag() + deviations.T @ deviations / (2 * (k - 1))
    torch.testing.assert_close(q.loc, path.mean(0))
    torch.testing.assert_close(q.covariance_matrix, want)


def test_swag_checkpoint_and_frozen_weights():
    torch.manual_seed(0)
    net = nn.Linear(3, 2)
    swag = SWAG(net, rank=3)
    walk(net, swag, 5)
    copied = SWAG(net, rank=3)
    copied.load_state_dict(swag.state_dict())
    torch.testing.assert_close(
        copied.posterior().covariance_matrix, swag.posterior().covariance_matrix
    )
    still = SWAG(net, rank=3)
    for _ in range(4):
        still.update_parameters(net)  # weights that never move
    weights = parameters_to_vector(net.parameters()).detach()
    torch.testing.assert_close(still.posterior().sample(), weights)


def test_swag_errors_and_multiswag():
    torch.manual_seed(0)
    nets = [nn.Linear(3, 2) for _ in range(2)]
    swags = [SWAG(net) for net in nets]
    with pytest.raises(RuntimeError, match="two sets of weights"):
        swags[0].posterior()
    with pytest.raises(ValueError, match="rank"):
        SWAG(nets[0], rank=1)
    for net, swag in zip(nets, swags):
        walk(net, swag, 4)
    x = torch.randn(5, 3)
    dists = [
        posterior_predictive(net, x, gaussian, posterior=swag.posterior(), n_samples=6)
        for net, swag in zip(nets, swags)
    ]
    pooled = mixture(dists)
    y = torch.randn(5, 1)
    want = torch.logsumexp(torch.stack([d.log_prob(y) for d in dists]), 0) - math.log(2)
    torch.testing.assert_close(pooled.log_prob(y), want)
