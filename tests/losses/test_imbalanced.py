"""Losses for rare targets, and losses that order the features by the target."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from scipy.stats import gaussian_kde
from torch.distributions import Normal

from torchregress.distributions import truncate
from torchregress.losses import (
    BalancedMSELoss,
    DensityWeights,
    RankNContrastLoss,
    RankSimLoss,
    WeightedMSELoss,
)
from torchregress.metrics import rmse

F64 = torch.float64


@pytest.mark.parametrize("n_targets", [None, 3])
def test_balanced_mse_is_a_softmax_over_the_targets_of_the_batch(n_targets) -> None:
    torch.manual_seed(0)
    shape = (7,) if n_targets is None else (7, n_targets)
    y_pred, y = torch.randn(shape, dtype=F64), torch.randn(shape, dtype=F64)
    got = BalancedMSELoss(0.8, reduction="none")(y_pred, y)
    a, b = y_pred.reshape(7, -1), y.reshape(7, -1)
    for i in range(7):
        logits = torch.stack([-(a[i] - b[j]).square().sum() / (2 * 0.8**2) for j in range(7)])
        want = -(logits[i] - logits.logsumexp(0)) * 2 * 0.8**2
        assert got[i].item() == pytest.approx(want.item(), rel=1e-6)


@pytest.mark.parametrize("n_targets", [None, 3])
@pytest.mark.parametrize("noise", [0.05, 0.5, 2.0])
def test_balanced_mse_finds_the_noise_of_the_largest_likelihood(n_targets, noise) -> None:
    torch.manual_seed(0)
    shape = (300,) if n_targets is None else (300, n_targets)
    y = 5 * torch.rand(shape, dtype=F64)
    pred = y + noise * torch.randn(shape, dtype=F64)
    loss = BalancedMSELoss()
    sigma = loss.noise(pred, y).item()

    def nll(s: float) -> float:
        return (BalancedMSELoss(s)(pred, y) / (2 * s**2)).item()

    assert nll(sigma) < min(nll(0.99 * sigma), nll(1.01 * sigma))
    assert sigma == pytest.approx(noise, rel=0.15)
    torch.testing.assert_close(loss(pred, y), BalancedMSELoss(sigma)(pred, y))


def test_balanced_mse_stays_finite_where_there_is_nothing_to_fit() -> None:
    y = torch.tensor([0.0, 1.0, 3.0])
    for pred, target in ((y, y), (y[:1], y[:1] + 1), (y, torch.ones(3)), (y + 1e6, y)):
        pred = pred.clone().requires_grad_()
        loss = BalancedMSELoss()(pred, target)
        loss.backward()
        assert loss.isfinite() and pred.grad.isfinite().all()
    limit = 3 * y.std(correction=0)  # where the predictions say nothing
    torch.testing.assert_close(BalancedMSELoss().noise(torch.ones(3), y), limit)


def test_balanced_mse_cut_at_the_range_is_the_best_balanced_prediction() -> None:
    torch.manual_seed(0)
    y = -2 * torch.log1p(-0.9933 * torch.rand(4000, 1))  # from 0 to 10, 150 times rarer at 10
    x = y + 2 * torch.randn_like(y)
    loss = BalancedMSELoss()
    net = torch.nn.Sequential(torch.nn.Linear(1, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    for _ in range(800):
        rows = torch.randint(4000, (256,))
        optimizer.zero_grad()
        loss(net(x[rows]), y[rows]).backward()
        optimizer.step()
    sigma = loss.noise(net(x[:2000]), y[:2000]).detach()
    assert sigma.item() == pytest.approx(2.0, rel=0.1)

    y = 10 * torch.rand(20_000, 1)  # every value equally common
    x = y + 2 * torch.randn_like(y)
    with torch.no_grad():
        raw, exact = net(x), truncate(Normal(x, 2.0), 0.0, 10.0).mean
        cut = truncate(Normal(raw, sigma), 0.0, 10.0).mean
    best = rmse(exact, y).item()
    assert rmse(cut, y).item() < 1.03 * best
    assert rmse(raw, y).item() > 1.15 * best


def test_density_weights_are_the_inverse_kernel_density() -> None:
    torch.manual_seed(0)
    y = torch.cat([torch.randn(900), 5 + 0.5 * torch.randn(100)]).to(F64)
    weights = DensityWeights(0.7, bandwidth=0.3).fit(y)
    density = gaussian_kde(y.numpy(), bw_method=0.3 / y.std().item())(y.numpy())
    want = torch.tensor(density) ** -0.7
    torch.testing.assert_close(weights(y), want / want.mean(), rtol=2e-3, atol=0)
    assert weights(y).mean().item() == pytest.approx(1.0, abs=1e-5)
    assert weights(y[:, None]).shape == (1000, 1)
    # Beyond the training range the weight stays that of the nearest end.
    assert weights(torch.tensor([99.0])) == weights(y.max()[None].float())


@pytest.mark.parametrize(
    "zero, unit, dtype", [(4096.0, 1.0, torch.float32), (2.0**40, 1.0, F64), (0.0, 2.0**80, F64)]
)
def test_density_weights_of_targets_far_from_zero_and_in_any_units(zero, unit, dtype) -> None:
    y = (torch.randn(300, generator=torch.Generator().manual_seed(0)) * 1024).round() / 1024
    near = y.to(dtype)
    want = DensityWeights(0.7).fit(near)(near)
    far = zero + unit * near
    torch.testing.assert_close(DensityWeights(0.7).fit(far)(far), want, rtol=5e-3, atol=0)


def test_density_weights_edge_cases() -> None:
    y = torch.randn(200)
    torch.testing.assert_close(DensityWeights(0.0).fit(y)(y), torch.ones(200))
    missing = torch.cat([y, torch.tensor([float("nan")])])
    assert DensityWeights().fit(missing)(missing)[-1] == 1.0  # left to the mask of the loss
    with pytest.raises(RuntimeError, match="fit"):
        DensityWeights()(y)
    with pytest.raises(ValueError, match="two different finite targets"):
        DensityWeights().fit(torch.ones(5))
    with pytest.raises(ValueError, match="scalar targets"):
        DensityWeights().fit(torch.randn(5, 2))
    fitted = DensityWeights().fit(y)
    assert WeightedMSELoss()(torch.zeros(200), y, weights=fitted(y)).isfinite()


# --- Rank-N-Contrast --------------------------------------------------------------------------


@pytest.mark.parametrize("similarity", ["l2", "cosine"])
@pytest.mark.parametrize("n_targets", [1, 2])
def test_rank_n_contrast_is_the_published_sum(similarity, n_targets) -> None:
    torch.manual_seed(0)
    z = torch.randn(8, 4, dtype=F64)
    y = torch.randn(8, n_targets, dtype=F64)
    y[3], y[5] = y[1], y[2]  # ties
    got = RankNContrastLoss(0.5, similarity, "none")(z, y)
    for i in range(8):
        each = []
        others = [j for j in range(8) if j != i]
        sim = {
            j: (-(z[i] - z[j]).norm() if similarity == "l2" else F.cosine_similarity(z[i], z[j], 0))
            / 0.5
            for j in others
        }
        for j in others:
            d = (y[i] - y[j]).abs().sum()
            negatives = [sim[k] for k in others if (y[i] - y[k]).abs().sum() >= d]
            each.append(torch.stack(negatives).logsumexp(0) - sim[j])
        assert got[i].item() == pytest.approx(torch.stack(each).mean().item(), rel=1e-9)


def test_rank_n_contrast_orders_the_features() -> None:
    torch.manual_seed(0)
    y = torch.rand(64)
    z = torch.randn(64, 2, requires_grad=True)
    optimizer = torch.optim.Adam([z], lr=0.1)
    for _ in range(200):
        optimizer.zero_grad()
        RankNContrastLoss(0.5)(z, y).backward()
        optimizer.step()
    far = torch.cdist(z, z).detach().flatten()
    apart = (y[:, None] - y).abs().flatten()
    assert (
        torch.corrcoef(torch.stack([far.argsort().argsort(), apart.argsort().argsort()]).float())[
            0, 1
        ].item()
        > 0.9
    )


def test_ranking_losses_check_their_inputs() -> None:
    with pytest.raises(ValueError, match="similarity must be"):
        RankNContrastLoss(similarity="dot")
    for loss in (RankNContrastLoss(), RankSimLoss()):
        with pytest.raises(ValueError, match="need features"):
            loss(torch.randn(4), torch.randn(4))
        assert loss(torch.randn(1, 3), torch.randn(1)) == 0


# --- RankSim ----------------------------------------------------------------------------------


def _ranks(a: torch.Tensor) -> torch.Tensor:
    """Eq. (1) of Gong, Mori & Tung (2022): 1 + the number of larger entries, over the length."""
    return torch.tensor([1 + int((a > v).sum()) for v in a], dtype=a.dtype) / len(a)


def _rank_sim(z: torch.Tensor, y: torch.Tensor) -> float:
    """Eq. (4) with the mean of the features that share a label."""
    values = y.unique()
    z = torch.stack([z[y == v].mean(0) for v in values])
    z = z / z.norm(dim=1, keepdim=True)
    each = [
        (_ranks(z @ z[i]) - _ranks(-(values - values[i]).abs())).square().mean()
        for i in range(len(values))
    ]
    return torch.stack(each).mean().item()


@pytest.mark.parametrize("ties", [False, True])
def test_rank_sim_is_the_published_sum(ties) -> None:
    for seed in range(5):
        torch.manual_seed(seed)
        z = torch.randn(9, 4, dtype=F64)
        y = torch.randint(0, 4, (9,)).to(F64) if ties else torch.randn(9, dtype=F64)
        assert RankSimLoss()(z, y).item() == pytest.approx(_rank_sim(z, y), rel=1e-9)


def test_rank_sim_is_zero_when_the_rankings_agree() -> None:
    y = torch.tensor([0.0, 1.0, 2.7, 5.3, 9.1, 16.6], dtype=F64)
    angle = y / y.max() * math.pi / 2
    z = torch.stack([angle.cos(), angle.sin()], 1)
    assert RankSimLoss()(z, y) == pytest.approx(0.0)
    assert RankSimLoss()(z.flip(0)[[0, 1, 3, 2, 4, 5]], y) > 0.01


def test_rank_sim_can_be_trained() -> None:
    torch.manual_seed(0)
    y = torch.arange(16.0)
    z = torch.randn(16, 8, requires_grad=True)
    loss = RankSimLoss()
    start = loss(z, y).item()
    optimizer = torch.optim.Adam([z], lr=0.05)
    for _ in range(300):
        optimizer.zero_grad()
        loss(z, y).backward()
        optimizer.step()
    assert loss(z, y).item() < 0.4 * start
