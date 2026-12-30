"""Mixture density networks: components, degrees of freedom and the bound on their spread."""

from __future__ import annotations

import math

import pytest
import torch
from scipy import stats

from torchregress.losses import MixtureDensityLoss, MultivariateGaussianLoss

F64 = torch.float64


def _covariances(loss: MixtureDensityLoss, out: torch.Tensor) -> torch.Tensor:
    """Scale matrices [N, K, D, D] of the components."""
    dist = loss.distribution(out)
    return dist.scale_tril @ dist.scale_tril.mT


@pytest.mark.parametrize("covariance", ["diagonal", "full"])
@pytest.mark.parametrize("df", [1.5, 6.0, math.inf])
def test_nll_matches_scipy(covariance, df) -> None:
    torch.manual_seed(3)
    loss = MixtureDensityLoss(3, 2, covariance, df=df, reduction="none")
    out, y = torch.randn(5, loss.n_outputs, dtype=F64), torch.randn(5, 2, dtype=F64)
    log_w = out[:, :3].log_softmax(-1)
    means, cov = out[:, 3:9].reshape(5, 3, 2), _covariances(loss, out)
    each = [
        [
            stats.multivariate_t(means[n, k].numpy(), cov[n, k].numpy(), df=df).logpdf(y[n].numpy())
            for k in range(3)
        ]
        for n in range(5)
    ]
    want = -torch.logsumexp(log_w + torch.tensor(each), -1)
    torch.testing.assert_close(loss(out, y), want, rtol=1e-10, atol=1e-10)


def test_a_full_component_is_a_regression_on_the_targets_after() -> None:
    torch.manual_seed(0)
    d, loss = 4, MixtureDensityLoss(2, 4, "full", min_std=0.1)
    raw = torch.randn(5, loss.n_outputs, dtype=F64)
    # With the targets in reverse order, each component is a regression on those before it.
    one = MultivariateGaussianLoss(d, min_std=0.1)
    slopes, column = raw[:, 2 + 2 * d :].reshape(5, 2, -1), torch.tril_indices(d, d)
    table = raw.new_zeros(5, 2, d, d)
    table[..., column[0], column[1]] = slopes
    table = table.flip(-1, -2).mT[..., column[0], column[1]]
    want = one.distribution(torch.cat([raw.new_zeros(5, 2, d), table], -1)).covariance_matrix
    torch.testing.assert_close(_covariances(loss, raw), want.flip(-1, -2))


def test_one_target_may_be_flat_and_a_row_may_be_partly_observed() -> None:
    torch.manual_seed(0)
    one = MixtureDensityLoss(2)
    out, y = torch.randn(6, 6), torch.randn(6)
    torch.testing.assert_close(one(out, y), one(out, y[:, None]))
    two = MixtureDensityLoss(3, 2, "full", reduction="none").double()
    out, y = torch.randn(4, two.n_outputs, dtype=F64), torch.randn(4, 2, dtype=F64)
    mask = torch.tensor([[1, 1], [1, 0], [0, 1], [0, 0]], dtype=torch.bool)
    got = two(out, torch.where(mask, y, torch.nan), mask=mask)
    # The marginal of a mixture of Gaussians, component by component.
    dist, cov = two.distribution(out), _covariances(two, out)
    log_w, means = dist.log_weights, out[:, 3:9].reshape(4, 3, 2)
    for row, target in ((1, 0), (2, 1)):
        normal = torch.distributions.Normal(
            means[row, :, target], cov[row, :, target, target].sqrt()
        )
        want = -torch.logsumexp(log_w[row] + normal.log_prob(y[row, target]), 0)
        torch.testing.assert_close(got[row], want)
    assert got[3] == 0


def test_the_degrees_of_freedom_can_be_learned() -> None:
    torch.manual_seed(0)
    y = torch.distributions.StudentT(3.0).sample((20_000, 1))
    loss = MixtureDensityLoss(1, df=30.0, learn_df=True)
    out = torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.Adam([out, *loss.parameters()], lr=0.05)
    for _ in range(250):
        optimizer.zero_grad()
        loss(out.expand(20_000, 3), y).backward()
        optimizer.step()
    assert loss.df.item() == pytest.approx(3.0, rel=0.15)
    with pytest.raises(ValueError, match="df must be positive"):
        MixtureDensityLoss(2, df=0.0)
    with pytest.raises(ValueError, match="finite starting df"):
        MixtureDensityLoss(2, learn_df=True)


# --- the upper bound on the spread ------------------------------------------------------------


@pytest.mark.parametrize("covariance", ["diagonal", "full"])
def test_no_component_is_wider_than_max_std(covariance) -> None:
    torch.manual_seed(0)
    free = MixtureDensityLoss(4, 3, covariance)
    bounded = MixtureDensityLoss(4, 3, covariance, max_std=4.0)
    out = 6 * torch.randn(64, free.n_outputs, dtype=F64)
    before, after = _covariances(free, out), _covariances(bounded, out)
    mean = after.diagonal(dim1=-2, dim2=-1).mean(-1).sqrt()
    assert before.diagonal(dim1=-2, dim2=-1).mean(-1).sqrt().max() > 8
    assert mean.max() <= 4 * (1 + 1e-9)
    # Within the bound nothing changes; beyond it a full component keeps its shape.
    wide = before.diagonal(dim1=-2, dim2=-1).mean(-1).sqrt() > 4
    if covariance == "full":
        torch.testing.assert_close(after[~wide], before[~wide])
        shape = before / before.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
        torch.testing.assert_close(
            after / after.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None], shape
        )
    out = (5 * torch.randn(16, free.n_outputs)).requires_grad_()
    bounded(out, torch.randn(16, 3)).backward()
    assert out.grad.isfinite().all()


def test_max_std_per_target_and_bad_values() -> None:
    loss = MixtureDensityLoss(2, 3, max_std=torch.tensor([1.0, 2.0, 30.0]))
    std = loss.distribution(torch.full((5, loss.n_outputs), 20.0)).scale_tril
    torch.testing.assert_close(std[0, 0].diagonal(), torch.tensor([1.0, 2.0, 20.001]))
    for bad in (0.0, math.inf):
        with pytest.raises(ValueError, match="max_std"):
            MixtureDensityLoss(2, max_std=bad)
    with pytest.raises(ValueError, match="one max_std"):
        MixtureDensityLoss(2, 3, "full", max_std=torch.ones(3))


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("slope", [10.0, 1e4])
def test_a_covariance_that_overflows_is_still_bounded(dtype, slope) -> None:
    """The spread grows like slope^7 for eight targets."""
    torch.manual_seed(5)
    d, k = 8, 2
    loss = MixtureDensityLoss(k, d, "full", max_std=3.0)
    out = torch.zeros(3, loss.n_outputs, dtype=dtype)
    i, j = torch.tril_indices(d, d)
    out[:, k + k * d : k + k * d + len(i)] = torch.where(i == j, -50.0, slope * d).to(dtype)
    dist = loss.distribution(out)
    draws = dist.sample((2000,))
    assert draws.isfinite().all() and draws.abs().max() < 3 * math.sqrt(d) * 8
    assert dist.log_prob(draws).isfinite().all()
