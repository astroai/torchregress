"""Neural ratio estimation: a classifier that learns log p(x | theta) - log p(x)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch.distributions import Normal

from torchregress.losses import NeuralRatioLoss
from torchregress.losses.nre import _other_rows
from torchregress.models import RatioClassifier

F64 = torch.float64


def _score(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (1.5 * theta - 2.0 * x + 0.25)[:, 0]


def _formula(positive: torch.Tensor, negative: torch.Tensor, criterion: str, gamma: float):
    k = negative.shape[1]
    if criterion == "bce":  # Hermans et al. (2020)
        return F.softplus(-positive) + F.softplus(negative).mean(1)
    if criterion == "multiclass":  # Durkan et al. (2020)
        return -torch.cat([positive[:, None], negative], 1).log_softmax(1)[:, 0]
    # The K + 1 class posterior of Miller, Weniger & Forre (2022).
    among = torch.cat([positive[:, None], negative[:, : k - 1]], 1)
    true = gamma / k * positive.exp() / (1 + gamma / k * among.exp().sum(1))
    null = 1 / (1 + gamma / k * negative.exp().sum(1))
    return -(gamma * true.log() + null.log()) / (1 + gamma)


@pytest.mark.parametrize(
    "criterion, gamma", [("bce", 1.0), ("multiclass", 1.0), ("cnre", 1.0), ("cnre", 4.0)]
)
def test_loss_is_the_published_formula(criterion, gamma) -> None:
    torch.manual_seed(0)
    theta, x = torch.randn(5, 1, dtype=F64), torch.randn(5, 1, dtype=F64)
    negatives = torch.randn(5, 3, 1, dtype=F64)
    negative = torch.stack([_score(negatives[:, k], x) for k in range(3)], 1)
    want = _formula(_score(theta, x), negative, criterion, gamma)
    loss = NeuralRatioLoss(_score, criterion, gamma=gamma, reduction="none")
    torch.testing.assert_close(loss(theta, x, negatives=negatives), want)
    torch.testing.assert_close(loss(theta[:, 0], x[:, 0], negatives=negatives), want)
    shared = loss(theta, x, negatives=negatives[:1])  # one bank for every row
    torch.testing.assert_close(shared, loss(theta, x, negatives=negatives[:1].expand(5, -1, -1)))


def test_loss_is_finite_for_extreme_logits() -> None:
    theta = torch.tensor([[400.0], [-400.0]], requires_grad=True)
    for criterion in ("bce", "multiclass", "cnre"):
        loss = NeuralRatioLoss(_score, criterion)
        value = loss(theta, torch.zeros(2, 1), negatives=torch.tensor([[[500.0], [-500.0]]]))
        value.backward()
        assert value.isfinite() and theta.grad.isfinite().all()


@pytest.mark.parametrize("criterion", ["bce", "cnre", "multiclass"])
def test_classifier_recovers_the_likelihood_ratio(criterion) -> None:
    """theta ~ N(0, 1), x | theta ~ N(theta, 0.5^2): the exact ratio is known.

    The multiclass criterion leaves a function of x undetermined, the other two do not.
    """
    torch.manual_seed(0)
    net = RatioClassifier(1, 1, hidden_dim=32)
    loss = NeuralRatioLoss(net, criterion)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(500):
        theta = torch.randn(1024, 1)
        x = theta + 0.5 * torch.randn(1024, 1)
        optimizer.zero_grad()
        loss(theta, x).backward()
        optimizer.step()
    theta = torch.linspace(-1.5, 1.5, 13).repeat(7, 1)
    x = torch.linspace(-1.2, 1.2, 7)[:, None].expand(7, 13)
    exact = Normal(theta, 0.5).log_prob(x) - Normal(0.0, math.sqrt(1.25)).log_prob(x)
    got = net(theta.reshape(-1, 1), x.reshape(-1, 1)).detach().reshape(7, 13)
    near = exact > exact.max(1, keepdim=True).values - 4
    error = torch.where(near, got - exact, 0.0)
    if criterion == "multiclass":
        error = torch.where(near, error - error.sum(1, True) / near.sum(1, True), 0.0)
    assert error.abs().sum() / near.sum() < 0.15


@pytest.mark.parametrize("n, k", [(2, 1), (7, 6), (65, 32)])
def test_negatives_are_distinct_other_rows(n: int, k: int) -> None:
    torch.manual_seed(n)
    counts = torch.zeros(n, n)
    for _ in range(1000):
        index = _other_rows(n, k, None, torch.device("cpu"))
        assert index.shape == (n, k)
        counts.scatter_add_(1, index, torch.ones(n, k))
    assert not counts.diagonal().any()  # never the row itself
    assert (torch.bincount(index.flatten(), minlength=n) == k).all()  # each serves equally often
    assert all(len(set(row)) == k for row in index.tolist())
    expected = 1000 * k / (n - 1)
    assert (counts[~torch.eye(n, dtype=torch.bool)] - expected).abs().max() < 6 * expected**0.5


def test_validation_uses_the_same_negatives_at_every_call() -> None:
    theta, x = torch.randn(2, 20, 1, dtype=F64)
    loss = NeuralRatioLoss(_score)
    assert loss(theta, x) != loss(theta, x)
    loss.eval()
    assert loss(theta, x) == loss(theta, x)


def test_a_masked_row_is_no_negative() -> None:
    torch.manual_seed(0)
    theta, x = torch.randn(9, 1, dtype=F64), torch.randn(9, 1, dtype=F64)
    keep = torch.arange(9) != 4
    bad_theta, bad_x = (t.masked_fill(~keep[:, None], math.nan) for t in (theta, x))
    loss = NeuralRatioLoss(_score, "multiclass")
    bad_theta.requires_grad_()
    got = loss(bad_theta, bad_x, mask=keep, negatives=7)  # all the others
    torch.testing.assert_close(got.detach(), loss(theta[keep], x[keep], negatives=7))
    got.backward()
    assert bad_theta.grad.isfinite().all() and not bad_theta.grad[4].any()
    for k in (8, 100):  # more than there are
        assert loss(bad_theta, bad_x, mask=keep, negatives=k).isfinite()


def test_shapes_and_criterion_are_checked() -> None:
    with pytest.raises(ValueError, match="criterion must be one of"):
        NeuralRatioLoss(_score, "nce")
    loss, theta = NeuralRatioLoss(_score), torch.zeros(3, 1)
    with pytest.raises(ValueError, match=r"negatives must be \[N, K, 1\]"):
        loss(theta, theta, negatives=theta)
    with pytest.raises(ValueError, match="the same rows"):
        loss(theta, theta[:2])
    with pytest.raises(ValueError, match="cannot take 8 negatives from a batch of 1 rows"):
        loss(theta[:1], theta[:1])
