"""Gaussian losses against closed forms, and what sets each of them apart."""

from __future__ import annotations

import math

import pytest
import torch
from scipy import stats
from torch.distributions import Independent, MultivariateNormal, Normal
from torch.nn.functional import elu

from torchregress.losses import (
    BetaNLLLoss,
    FaithfulGaussianLoss,
    GaussianCopulaSplineLoss,
    GaussianCRPSLoss,
    GaussianNLLLoss,
    LowRankGaussianLoss,
    MixtureDensityLoss,
    MultivariateGaussianLoss,
    WeightedMSELoss,
)

F64 = torch.float64


@pytest.fixture
def data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    mean, raw = torch.randn(2, 6, 3, dtype=F64)
    return mean, raw, torch.randn(6, 3, dtype=F64)


def _spread(raw: torch.Tensor) -> torch.Tensor:
    return elu(0.5 * raw) + 1


def test_nll_and_crps_are_the_closed_forms(data) -> None:
    mean, raw, y = data
    sd = _spread(raw)
    z = (y - mean) / sd
    nll = 0.5 * (math.log(2 * math.pi) + 2 * sd.log() + z.square())
    phi, cdf = torch.tensor(stats.norm.pdf(z)), torch.tensor(stats.norm.cdf(z))
    crps = sd * (z * (2 * cdf - 1) + 2 * phi - 1 / math.sqrt(math.pi))
    packed = torch.cat([mean, raw], -1)
    for loss, want in ((GaussianNLLLoss, nll), (GaussianCRPSLoss, crps)):
        for y_pred in (packed, (mean, raw), Normal(mean, sd)):
            torch.testing.assert_close(loss()(y_pred, y), want.mean())
        torch.testing.assert_close(loss(reduction="none")(packed, y), want)
    joint = GaussianNLLLoss(reduction="none")(Independent(Normal(mean, sd), 1), y)
    torch.testing.assert_close(joint, nll.sum(-1))


def test_the_spread_is_exponential_up_to_one_and_linear_beyond() -> None:
    raw = torch.tensor([-1e3, -8.0, 0.0, 6.0, 1e3], dtype=F64, requires_grad=True)
    std = GaussianNLLLoss(min_variance=1e-4).distribution((raw, raw)).stddev
    want = torch.tensor([0.01, math.exp(-4), 1.0, 4.0, 501.0], dtype=F64)
    torch.testing.assert_close(std, want)
    (slope,) = torch.autograd.grad(std.sum(), raw)  # 1/2 at 0, where a new network starts
    torch.testing.assert_close(slope, torch.tensor([0, math.exp(-4) / 2, 0.5, 0.5, 0.5], dtype=F64))


@pytest.mark.parametrize("loss", [GaussianNLLLoss, GaussianCRPSLoss, BetaNLLLoss])
def test_a_spread_below_its_floor_can_grow_again(loss) -> None:
    raw = torch.tensor([[0.0, -16.0]], dtype=F64, requires_grad=True)  # exp(-8) < 1e-3
    for y, grows in ((0.1, True), (0.0, False)):
        (slope,) = torch.autograd.grad(loss()(raw, torch.tensor([y], dtype=F64)), raw)
        assert slope[0, 1] < 0 if grows else slope[0, 1] > 0


@pytest.mark.parametrize("loss", [GaussianNLLLoss, GaussianCRPSLoss, BetaNLLLoss])
def test_extreme_outputs_have_finite_values_and_gradients(loss) -> None:
    raw = torch.tensor([[0.0, -500.0], [0.0, 500.0], [1e4, 0.0], [-1e4, -40.0]], requires_grad=True)
    value = loss()(raw, torch.zeros(4))
    value.backward()
    assert value.isfinite() and raw.grad.isfinite().all()


def test_crps_gradients_hold_far_in_the_tails() -> None:
    raw = torch.tensor([[0.0, 0.0], [12.0, -1.0], [-40.0, 0.5]], dtype=F64, requires_grad=True)
    y = torch.zeros(3, dtype=F64)
    assert torch.autograd.gradcheck(lambda r: GaussianCRPSLoss()(r, y), raw)


def test_beta_scales_the_gradient_by_a_power_of_the_variance(data) -> None:
    mean, spread, y = data
    raw = torch.cat([mean, spread], -1).requires_grad_()
    (nll_grad,) = torch.autograd.grad(GaussianNLLLoss(reduction="sum")(raw, y), raw)
    (beta_grad,) = torch.autograd.grad(BetaNLLLoss(0.7, reduction="sum")(raw, y), raw)
    scale = _spread(spread) ** 1.4
    torch.testing.assert_close(beta_grad, nll_grad * torch.cat([scale, scale], -1))
    torch.testing.assert_close(BetaNLLLoss(0.0)(raw, y), GaussianNLLLoss()(raw, y))
    with pytest.raises(ValueError, match="beta"):
        BetaNLLLoss(-0.1)


def test_faithful_loss_trains_the_mean_as_squared_error_does(data) -> None:
    mean, raw, y = data
    mean, raw = mean.requires_grad_(), raw.requires_grad_()
    weight = torch.tensor([1.0, 0.0, 2.0])
    loss = FaithfulGaussianLoss(weight, reduction="sum")
    got = torch.autograd.grad(loss((mean, raw), y), (mean, raw))
    (by_mse,) = torch.autograd.grad((weight * (mean - y).square()).sum(), mean)
    nll = GaussianNLLLoss(reduction="sum")((mean.detach(), raw), y)
    (by_nll,) = torch.autograd.grad(nll, raw)
    torch.testing.assert_close(got[0], by_mse)
    torch.testing.assert_close(got[1], by_nll)


def test_faithful_loss_with_huber_is_linear_for_outliers() -> None:
    loss = FaithfulGaussianLoss(huber_delta=1.0, reduction="none")
    spread = -Normal(0.0, 1.0).log_prob(torch.tensor([0.5, 4.0]))
    got = loss((torch.zeros(2), torch.zeros(2)), torch.tensor([0.5, 4.0])) - spread
    torch.testing.assert_close(got, torch.tensor([0.25, 2 * 3.5]))
    assert loss.proper is False and FaithfulGaussianLoss().proper is True
    for bad in (-1.0, float("nan"), torch.ones(2, 2)):
        with pytest.raises(ValueError, match="mean_weight"):
            FaithfulGaussianLoss(bad)


def _dense(raw: torch.Tensor, d: int, min_std: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The documented layout: means, then each regression's slopes times ``d`` and spread.

    The covariance grows target by target: ``y_j`` is its regression plus ``std_j`` times noise.
    """
    cov, k = raw.new_zeros(len(raw), 0, 0), d
    for j in range(d):
        slopes, s = raw[:, None, k : k + j] / d, raw[:, k + j]
        k += j + 1
        cross = slopes @ cov
        own = cross @ slopes.mT + (_spread(s) + min_std).square()[:, None, None]
        cov = torch.cat([torch.cat([cov, cross.mT], 2), torch.cat([cross, own], 2)], 1)
    return raw[:, :d], cov


@pytest.mark.parametrize("kind", ["full", "low rank"])
def test_missing_targets_are_integrated_out(kind) -> None:
    torch.manual_seed(1)
    d, y = 4, torch.randn(8, 4, dtype=F64)
    if kind == "full":
        loss = MultivariateGaussianLoss(d, min_std=0.1, reduction="none")
        raw = torch.randn(8, loss.n_outputs, dtype=F64, requires_grad=True)
        mean, cov = _dense(raw, d, 0.1)
    else:
        loss = LowRankGaussianLoss(d, 2, min_std=0.1, reduction="none")
        raw = torch.randn(8, loss.n_outputs, dtype=F64, requires_grad=True)
        mean, factor = raw[:, :d], raw[:, d : 3 * d].reshape(8, d, 2) / math.sqrt(d)
        cov = factor @ factor.mT + torch.diag_embed((_spread(raw[:, 3 * d :]) + 0.1).square())
    mask = torch.rand(8, d) < 0.6
    mask[0], mask[1] = True, False
    want = torch.stack(
        [
            -MultivariateNormal(mean[i][m], cov[i][m][:, m]).log_prob(y[i][m])
            if m.any()
            else 0 * y[0, 0]
            for i, m in enumerate(mask)
        ]
    )
    bad = torch.where(mask, y, float("nan"))
    got = loss(raw, bad, mask=mask)
    torch.testing.assert_close(got, want)
    (grad,) = torch.autograd.grad(got.sum(), raw, retain_graph=True)
    (want_grad,) = torch.autograd.grad(want.sum(), raw)
    torch.testing.assert_close(grad, want_grad)


def test_a_full_covariance_is_a_regression_on_the_targets_before() -> None:
    torch.manual_seed(0)
    loss, y = MultivariateGaussianLoss(4, min_std=0.1), torch.randn(5, 4, dtype=F64)
    raw = torch.randn(5, loss.n_outputs, dtype=F64)
    dist, (mean, cov) = loss.distribution(raw), _dense(raw, 4, 0.1)
    torch.testing.assert_close(dist.covariance_matrix, cov)
    torch.testing.assert_close(loss(raw, y), -MultivariateNormal(mean, cov).log_prob(y).mean())
    # The covariance of 64 regressions has few correct digits in float32: the loss needs none.
    loss = MultivariateGaussianLoss(64, reduction="none")
    raw, y = torch.randn(4, loss.n_outputs), torch.randn(4, 64)
    for mask, rtol in ((None, 1e-5), (torch.rand(4, 64) < 0.8, 0.01)):
        want = loss(raw.double(), y.double(), mask=mask).float()
        torch.testing.assert_close(loss(raw, y, mask=mask), want, rtol=rtol, atol=0)


def test_an_untrained_network_starts_near_independent_targets() -> None:
    """The outputs of a plain layer are random. Per target, many of them cost no more than few."""
    torch.manual_seed(0)
    for build in (
        MultivariateGaussianLoss,
        lambda d: LowRankGaussianLoss(d, 2),
        lambda d: MixtureDensityLoss(3, d, "full"),
        GaussianCopulaSplineLoss,
    ):
        start = {}
        for d in (2, 8, 64):
            loss, y = build(d), torch.randn(4000, d)
            start[d] = loss(0.5 * torch.randn(4000, loss.n_outputs), y).item() / d
        assert max(start.values()) < 1.1 * min(start.values()), start


def test_nearly_singular_covariance_stays_finite() -> None:
    loss = MultivariateGaussianLoss(3)
    raw = torch.zeros(1, loss.n_outputs).index_fill(1, torch.tensor([3, 5, 8]), -60.0)
    raw = (raw + torch.tensor([0, 0, 0, 0, 1.0, 0, 1.0, 1.0, 0])).requires_grad_()
    value = loss(raw, torch.zeros(1, 3))
    value.backward()
    assert value.isfinite() and raw.grad.isfinite().all()


def test_huge_mean_weight_recovers_squared_error() -> None:
    y_pred, y = torch.randn(9, 2), torch.randn(9)
    big = FaithfulGaussianLoss(1e6)(y_pred, y) / 1e6
    torch.testing.assert_close(big, WeightedMSELoss()(y_pred[:, 0], y), atol=1e-4, rtol=0)
