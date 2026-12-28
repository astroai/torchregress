"""Losses of flexible densities: normalizing flows, flow matching, the Gaussian copula."""

from __future__ import annotations

import gc
import math
import warnings
from typing import Any

import pytest
import torch
import zuko
from scipy import stats
from torch import Tensor, nn
from torch.distributions import Independent, MultivariateNormal, Normal
from torch.nn.functional import softplus

from torchregress._zuko import MonotonicRQSTransform, ZukoRQSTransform
from torchregress.distributions import interval, marginal
from torchregress.distributions.flow import _collect_transform_cycles
from torchregress.losses import (
    FlowMatchingLoss,
    GaussianCopulaSplineLoss,
    MultivariateGaussianLoss,
    NormalizingFlowLoss,
)
from torchregress.models import FlowMatchingMLP, create_flow_model


def _flow_loss(
    n_targets: int, context: int = 4, flow_type: str = "nsf", **options: Any
) -> NormalizingFlowLoss:
    torch.manual_seed(0)
    size: Any = {"n_transforms": 2, "hidden_dims": [16, 16]}
    flow = create_flow_model(n_targets, context, flow_type, **size, **options)
    with torch.no_grad():
        for param in flow.parameters():
            param.add_(0.1 * torch.randn_like(param))
    return NormalizingFlowLoss(flow)


# --- normalizing flows ------------------------------------------------------------------------


@pytest.mark.parametrize("flow_type", ["nsf", "maf"])
def test_flow_loss_is_the_negative_log_density_of_the_flow(flow_type) -> None:
    loss = _flow_loss(3, 4, flow_type)
    c, y = torch.randn(8, 4), torch.randn(8, 3)
    want = -loss.flow(c).log_prob(y)
    each = NormalizingFlowLoss(loss.flow, "none")(c, y)
    torch.testing.assert_close(each, want)
    torch.testing.assert_close(loss(c, y), want.mean())
    mask, w = torch.arange(8) != 2, torch.rand(8)
    y[2] = float("nan")
    got = loss(c, y, mask=mask, weights=w)
    torch.testing.assert_close(got, (w * want)[mask].sum() / w[mask].sum())
    got.backward()
    assert all(p.grad.isfinite().all() for p in loss.parameters())


def test_flow_loss_refuses_a_row_with_only_some_targets_missing() -> None:
    loss, mask = _flow_loss(2), torch.tensor([[True, False], [True, True]])
    with pytest.raises((ValueError, NotImplementedError), match="marginal|mask"):
        loss(torch.randn(2, 4), torch.randn(2, 2), mask=mask)


def test_flow_loss_warns_once_about_targets_beyond_the_splines() -> None:
    c, inside, outside = torch.zeros(2, 4), torch.tensor([[6.9], [0]]), torch.tensor([[8.0], [0]])
    loss = _flow_loss(1, bound=7.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss(c, inside)
        for flow_type in ("nsf", "bpf", "maf"):  # without a bound of the caller
            _flow_loss(1, flow_type=flow_type)(c, 10 * outside)
    with pytest.warns(UserWarning, match="beyond 7, .*without a bound"):
        loss(c, outside)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss(c, outside)
    with pytest.warns(UserWarning, match="beyond 5"):  # zuko's own
        NormalizingFlowLoss(zuko.flows.NSF(1, 4))(c, outside)


def test_one_target_has_an_exact_cdf_and_exact_intervals() -> None:
    dist = _flow_loss(1).distribution(torch.randn(5, 4))
    law = marginal(dist, 0)
    q = torch.tensor([0.01, 0.3, 0.9])[:, None]
    torch.testing.assert_close(law.cdf(law.icdf(q)), q.expand(3, 5), rtol=0, atol=1e-5)
    low, high = interval(dist, alpha=0.2)
    torch.testing.assert_close(low[:, 0], law.icdf(torch.tensor(0.1)))
    grid = torch.linspace(-20, high[0].item(), 40001)
    mass = torch.trapezoid(law.expand((5,)).log_prob(grid[:, None].expand(-1, 5)).exp()[:, 0], grid)
    assert mass.item() == pytest.approx(0.9, abs=1e-3)


@pytest.mark.parametrize("rows, draws", [(10, 5), (40, 10), (3, 150)])
def test_sampling_in_blocks_keeps_the_shape_and_the_law(monkeypatch, rows, draws) -> None:
    dist = _flow_loss(2).distribution(torch.randn(rows, 4))
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", 1000)
    y = dist.sample((draws,))
    assert y.shape == (draws, rows, 2) and bool(y.isfinite().all())
    z = dist.transform(y)  # standard normal, if every draw kept its row
    assert stats.kstest(z.detach().flatten().numpy(), "norm").pvalue > 1e-3


@pytest.mark.parametrize("flow_type", ["nsf", "maf"])
@pytest.mark.parametrize(
    "batch, value",
    [
        ((40,), (40,)),
        ((10,), (2, 3, 10)),
        ((3,), (50, 3)),
        ((), (30,)),
        ((10,), ()),
        ((9,), (4, 1)),
    ],
)
def test_a_flow_in_blocks_gives_what_it_gives_at_once(monkeypatch, batch, value, flow_type) -> None:
    dist = _flow_loss(2, flow_type=flow_type).distribution(torch.randn(*batch, 4))
    y = torch.randn(*value, 2)

    def results() -> list[Tensor]:
        return [dist.log_prob(y), dist._to_base(y), dist._from_base(y)]

    want = results()  # with gradients there are no blocks
    assert all(t.requires_grad for t in want)
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", 100)
    with torch.no_grad():
        for a, b in zip(results(), want, strict=True):
            torch.testing.assert_close(a, b.detach(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("flow_type", ["nsf", "maf", "bpf", "tarflow", "matching"])
@pytest.mark.parametrize(
    "batch, value", [((0,), (0,)), ((0,), (3, 0)), ((), (0,)), ((4,), (0, 4)), ((2, 0), ())]
)
def test_a_flow_without_rows(batch, value, flow_type) -> None:
    matching = flow_type == "matching"
    loss = FlowMatchingLoss(_Straight(), 2) if matching else _flow_loss(2, flow_type=flow_type)
    context = torch.randn(*batch, 4, requires_grad=True)
    dist = loss.distribution(context)
    shape = torch.broadcast_shapes(batch, value)
    y = torch.zeros(*value, 2)
    log_prob = dist.log_prob(y)
    assert log_prob.shape == shape
    log_prob.sum().backward()
    assert not context.grad.any()
    assert dist._to_base(y).shape == dist._from_base(y).shape == (*shape, 2)
    assert dist.sample((3,)).shape == (3, *batch, 2) and dist.sample((0,)).shape == (0, *batch, 2)


@pytest.mark.parametrize("enabled", [True, False])
def test_collecting_the_cycles_restores_the_collector(enabled) -> None:
    was_enabled = gc.isenabled()
    try:
        gc.enable() if enabled else gc.disable()
        with pytest.raises(RuntimeError, match="boom"), _collect_transform_cycles():
            assert not gc.isenabled()
            raise RuntimeError("boom")
        assert gc.isenabled() is enabled
    finally:
        gc.enable() if was_enabled else gc.disable()


# --- flow matching ----------------------------------------------------------------------------


class _Straight(nn.Module):
    """The velocity of straight lines from N(0, I) to N(m, diag(s^2)), for a context ``(m, s)``."""

    def forward(self, y: Tensor, t: Tensor, context: Tensor) -> Tensor:
        mean, std = context.chunk(2, dim=-1)
        t = t.unsqueeze(-1)
        variance = (1 - t).square() + (t * std).square()
        return mean + (t * std.square() - (1 - t)) / variance * (y - t * mean)


def test_flow_matching_solves_the_flow_to_a_normal_law() -> None:
    mean = torch.tensor([[1.5, -2.0], [0.3, 0.0]], dtype=torch.float64)
    std = torch.tensor([[1.0, 0.3], [2.0, 0.05]], dtype=torch.float64)
    want = Independent(Normal(mean, std), 1)
    torch.manual_seed(0)
    y = want.sample((500,))
    errors = []
    for n_steps in (16, 32):
        loss = FlowMatchingLoss(_Straight(), 2, n_steps=n_steps)
        dist = loss.distribution(torch.cat([mean, std], dim=-1))
        z = dist._to_base(y)
        errors.append(
            [
                (dist.log_prob(y) - want.log_prob(y)).abs().max(),
                (z - (y - mean) / std).abs().max(),
                ((dist._from_base(z) - y) / std).abs().max(),
            ]
        )
    first, second = torch.tensor(errors)
    assert (first < torch.tensor([0.03, 0.01, 0.02])).all()
    assert (second < 0.35 * first).all()  # twice the steps, a quarter of the error
    spread = dist.sample((20_000,)).std(0) / std
    torch.testing.assert_close(spread, torch.ones_like(std), rtol=0, atol=0.02)


def test_flow_matching_has_the_cdf_and_the_quantiles_of_one_target() -> None:
    mean, std = torch.tensor([[0.5], [-1.0]]), torch.tensor([[0.2], [1.5]])
    dist = FlowMatchingLoss(_Straight(), 1).distribution(torch.cat([mean, std], dim=-1))
    law, want = marginal(dist, 0), Normal(mean[:, 0], std[:, 0])
    q = torch.tensor([0.01, 0.3, 0.9])[:, None].expand(3, 2)
    torch.testing.assert_close(law.icdf(q), want.icdf(q), rtol=0, atol=2e-3)
    torch.testing.assert_close(law.cdf(want.icdf(q)), q, rtol=0, atol=1e-3)
    low, high = interval(dist, alpha=0.2)
    torch.testing.assert_close((high - low)[:, 0], 2 * 1.2816 * std[:, 0], rtol=2e-3, atol=0)


def test_flow_matching_density_gradients_and_modes() -> None:
    torch.manual_seed(0)
    field = FlowMatchingMLP(2, 3, hidden_dim=8, n_blocks=1).double()
    for p in field.parameters():  # its blocks start as the identity
        torch.nn.init.normal_(p, std=0.3)
    loss = FlowMatchingLoss(field, 2, n_steps=3)
    c = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    y = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda c, y: loss.distribution(c).log_prob(y), (c, y))
    want = loss.distribution(c).log_prob(y)
    want.sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in field.parameters())
    for mode in (torch.no_grad, torch.inference_mode):
        with mode():
            got = loss.distribution(c.detach().clone()).log_prob(y.detach().clone())
        torch.testing.assert_close(got.clone(), want.detach())
    field.requires_grad_(False)  # nothing to differentiate: no graph
    assert not loss.distribution(c.detach()).log_prob(y.detach()).requires_grad


def test_flow_matching_learns_a_conditional_law() -> None:
    torch.manual_seed(0)
    loss = FlowMatchingLoss(FlowMatchingMLP(1, 1), n_targets=1)
    optimizer = torch.optim.Adam(loss.parameters(), lr=5e-3)
    cooling = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 300)
    for _ in range(300):
        c = 2 * torch.rand(256, 1) - 1
        optimizer.zero_grad()
        loss(c, 2 * c[:, 0] + 0.5 * torch.randn(256)).backward()
        optimizer.step()
        cooling.step()
    c = torch.tensor([[-0.5], [0.5]])
    dist, want = loss.distribution(c), Normal(2 * c[:, 0], 0.5)
    y = want.sample((4000,))
    gap = (want.log_prob(y) - dist.log_prob(y.unsqueeze(-1))).mean()  # Kullback-Leibler
    assert abs(gap) < 0.02
    draws = dist.sample((4000,))[..., 0]
    torch.testing.assert_close(draws.mean(0), want.mean, rtol=0, atol=0.05)
    torch.testing.assert_close(draws.std(0), want.stddev, rtol=0, atol=0.05)


def test_flow_matching_masks_shapes_and_validation() -> None:
    loss = FlowMatchingLoss(FlowMatchingMLP(2, 8, time_embedding=3), n_targets=2, n_steps=4)
    c, y = torch.randn(5, 8), torch.randn(5, 2)
    y[1] = float("nan")
    keep = torch.arange(5) != 1
    value = loss(c, y, mask=keep)
    value.backward()
    assert value.isfinite() and all(p.grad.isfinite().all() for p in loss.parameters())
    assert loss(c, y, mask=keep) != loss(c, y, mask=keep)  # new noise at every call
    loss.eval()
    torch.manual_seed(3)
    want = torch.rand(())
    torch.manual_seed(3)
    assert loss(c, y, mask=keep) == loss(c, y, mask=keep)  # validation: the same noise
    assert torch.rand(()) == want  # and the caller's generator is left alone
    assert loss.distribution(c).sample((3,)).shape == (3, 5, 2)
    with pytest.raises(ValueError, match="positive"):
        FlowMatchingLoss(FlowMatchingMLP(2, 8), 2, n_samples=0)


# --- Gaussian copula with splines -------------------------------------------------------------


def _copula(n_targets: int, rows: int, spline: float) -> tuple[GaussianCopulaSplineLoss, Any]:
    torch.manual_seed(3)
    loss = GaussianCopulaSplineLoss(n_targets, bins=5)
    raw = 0.5 * torch.randn(rows, loss.n_outputs, dtype=torch.float64)
    gaussian = n_targets + n_targets * (n_targets + 1) // 2
    raw[:, gaussian:] *= spline  # zero: splines that are the identity
    return loss, raw.requires_grad_()


def test_copula_with_identity_splines_is_a_gaussian_with_exact_missing_targets() -> None:
    loss, raw = _copula(4, 6, spline=0.0)
    base = loss.distribution(raw).base_dist
    y = torch.randn(6, 4, dtype=torch.float64)
    mask = torch.rand(6, 4) < 0.6
    mask[0], mask[1] = True, False
    want = []
    for i in range(6):
        cols = mask[i].nonzero()[:, 0]
        if len(cols):
            cov = base.covariance_matrix[i][cols][:, cols]
            want.append(-MultivariateNormal(base.loc[i, cols], cov).log_prob(y[i, cols]))
    y[~mask] = float("nan")
    got = loss(raw, y, mask=mask)
    torch.testing.assert_close(got, torch.stack(want).mean(), rtol=1e-7, atol=0)
    got.backward()
    assert raw.grad.isfinite().all() and raw.grad[1].count_nonzero() == 0


def test_copula_reads_a_covariance_like_the_gaussian_loss() -> None:
    loss, raw = _copula(4, 6, spline=1.0)
    raw, spreads = raw.detach(), [4, 6, 9, 13]
    raw[:, spreads] -= 2.0  # spreads below 1, which the other loss reads as log variances
    out = raw[:, :14].clone()
    out[:, spreads] = 2 * softplus(raw[:, spreads]).log()
    want = MultivariateGaussianLoss(4, min_std=loss.min_scale).distribution(out)
    got = loss.distribution(raw).base_dist
    torch.testing.assert_close((got.loc, got.scale_tril), (want.loc, want.scale_tril))


def test_copula_keeps_the_spreads_of_an_unusual_row_sane() -> None:
    loss, raw = _copula(8, 200, spline=1.0)
    y = torch.randn(200, 8)
    for size in (1.0, 10.0, 1e3, 1e5):
        outputs = (size * raw.detach().float()).requires_grad_()
        base = loss.distribution(outputs).base_dist
        assert base.stddev.max() < loss.bound * (1 + 8 * math.log1p(size))
        # Only what the targets before it add is cut: a target keeps the spread of its own.
        assert base.scale_tril.diagonal(dim1=-2, dim2=-1).min() > 0.99 * loss.min_scale
        loss(outputs, y).backward()
        assert outputs.grad.isfinite().all()


@pytest.mark.parametrize("size", [1.0, 30.0])
def test_the_inverse_of_a_steep_spline_is_never_nan(size) -> None:
    """In single precision, where zuko's own is NaN for some values near the knots."""
    torch.manual_seed(0)
    parts = [size * torch.randn(40_000, k) for k in (8, 8, 7)]
    spline = MonotonicRQSTransform(*parts)
    y = spline(2.5 * torch.randn(40_000)).requires_grad_()
    x = spline.inv(y)
    slope = spline.log_abs_det_jacobian(x, y)
    slope.sum().backward()
    assert x.isfinite().all() and slope.isfinite().all() and y.grad.isfinite().all()
    double = [part.double() for part in parts]
    ours, zukos = (
        cls(*double).inv(y.double()) for cls in (MonotonicRQSTransform, ZukoRQSTransform)
    )
    torch.testing.assert_close(ours, zukos, rtol=0, atol=1e-6)
    if size == 1.0:
        torch.testing.assert_close(x.double(), ours, rtol=0, atol=1e-2)


def test_copula_integrates_a_missing_target_out() -> None:
    loss, raw = _copula(2, 1, spline=2.0)
    dist = loss.distribution(raw[0].detach())
    y = torch.tensor([0.4, float("nan")], dtype=torch.float64)
    partial = -loss(raw[0].detach(), y, mask=torch.tensor([True, False]))
    grid = torch.linspace(-12, 12, 8001, dtype=torch.float64)
    joint = dist.log_prob(torch.stack([torch.full_like(grid, 0.4), grid], -1)).exp()
    torch.testing.assert_close(partial.exp(), torch.trapezoid(joint, grid), rtol=0, atol=1e-5)


def test_copula_marginals_are_those_of_its_draws() -> None:
    loss, raw = _copula(3, 2, spline=2.0)
    dist = loss.distribution(raw.detach())
    draws = dist.sample((20000,))
    for j in range(3):
        pit = marginal(dist, j).cdf(draws[..., j])
        assert min(stats.kstest(u.numpy(), "uniform").pvalue for u in pit.T) > 1e-3
    low, high = interval(dist, alpha=0.1)
    inside = ((draws >= low) & (draws <= high)).double().mean(0)
    torch.testing.assert_close(inside, torch.full((2, 3), 0.9).double(), rtol=0, atol=0.012)
