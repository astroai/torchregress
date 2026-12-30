"""``create_flow_model``: exact densities, stable affine flows, and the range of the splines.

The affine flows use zuko's layers with two changes: a soft bound on the log-scale
(``|log s| < 3``) and conditioners that see soft-clipped inputs. Without them a far-tail draw can
send the inverse into a geometric cascade (finite samples of 1e11).
"""

from __future__ import annotations

import pytest
import torch
import zuko
from torch import nn

from torchregress.losses import NormalizingFlowLoss
from torchregress.models import create_flow_model
from torchregress.models._flow_layers import (
    StableMAF,
    StableRealNVP,
    _AsinhTransform,
    soft_clip,
)

AFFINE = [(zuko.flows.MAF, StableMAF), (zuko.flows.RealNVP, StableRealNVP)]
FLOWS = ["nsf", "maf", "realnvp", "bpf", "tarflow"]


def _randomized(flow: torch.nn.Module, scale: float = 0.1) -> torch.nn.Module:
    with torch.no_grad():
        for param in flow.parameters():
            param.add_(scale * torch.randn_like(param))
    return flow


@pytest.mark.parametrize("flow_type", FLOWS)
@pytest.mark.parametrize("n_targets", [1, 3])
def test_log_prob_is_the_change_of_variables_and_the_inverse_returns(flow_type, n_targets) -> None:
    torch.manual_seed(1)
    flow = create_flow_model(n_targets, 2, flow_type, n_transforms=3, hidden_dims=[16, 16])
    dist = _randomized(flow).double()(torch.randn(1, 2, dtype=torch.float64))
    y = torch.tensor([[-3.0, 0.7, 2.5]], dtype=torch.float64)[:, :n_targets]
    if flow_type in ("maf", "realnvp"):  # beyond the bound where conditioners see clipped inputs
        y = 12.0 * y
    z = dist.transform(y)
    jacobian = torch.autograd.functional.jacobian(lambda v: dist.transform(v[None])[0], y[0])
    expected = dist.base.log_prob(z) + torch.linalg.slogdet(jacobian).logabsdet
    torch.testing.assert_close(dist.log_prob(y), expected)
    torch.testing.assert_close(dist.transform.inv(z), y, rtol=0, atol=1e-5)


@pytest.mark.parametrize("bound", [None, 12.0])
@pytest.mark.parametrize("flow_type", ["nsf", "bpf", "tarflow"])
def test_density_integrates_to_one(flow_type, bound) -> None:
    torch.manual_seed(0)
    flow = _randomized(create_flow_model(1, 3, flow_type, n_transforms=2, bound=bound))
    grid = torch.linspace(-90.0, 90.0, 90001)
    with torch.no_grad():
        density = flow(torch.randn(3)).log_prob(grid[:, None]).exp()
    assert torch.trapezoid(density, grid).item() == pytest.approx(1.0, abs=2e-3)


def test_soft_clip_is_odd_increasing_bounded_and_the_identity_near_zero() -> None:
    x = torch.linspace(-1e6, 1e6, 20001, dtype=torch.float64)
    y = soft_clip(x, 10.0)
    assert bool((y.abs() < 10.0).all() and (y.diff() > 0).all())
    torch.testing.assert_close(soft_clip(-x, 10.0), -y)
    small = torch.linspace(-0.1, 0.1, 11, dtype=torch.float64)
    torch.testing.assert_close(soft_clip(small, 10.0), small, rtol=0, atol=1e-5)


@pytest.mark.parametrize("theirs, ours", AFFINE)
def test_only_the_two_safeguards_differ_from_zuko(theirs, ours) -> None:
    torch.manual_seed(0)
    knobs = dict(features=4, context=3, transforms=3, hidden_features=[16, 16])
    reference = theirs(**knobs)
    loose = ours(**knobs, slope=1e-3, conditioner_bound=float("inf"))
    assert list(loose.state_dict()) == list(reference.state_dict())
    loose.load_state_dict(reference.state_dict())
    c, y = torch.randn(7, 3), 4.0 * torch.randn(7, 4)
    torch.testing.assert_close(loose(c).log_prob(y), reference(c).log_prob(y))


@pytest.mark.parametrize("theirs, ours", AFFINE)
def test_an_extrapolating_conditioner_does_not_blow_up_the_samples(theirs, ours) -> None:
    """Weights three times larger make the conditioners respond strongly to large inputs, as a
    trained network does outside its data."""
    torch.manual_seed(0)
    knobs = dict(features=6, context=4, transforms=3, hidden_features=[64, 64])
    reference, stable = theirs(**knobs), ours(**knobs)
    stable.load_state_dict(reference.state_dict())
    c, u = torch.zeros(1, 4), torch.randn(200_000, 6, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        for flow in (reference, stable):
            for name, param in flow.named_parameters():
                param.mul_(3.0 if name.endswith("weight") else 1.0)
        assert reference(c).transform.inv(u).abs().max() > 1e8  # the failure is reproduced
        assert stable(c).transform.inv(u).abs().max() < 2e3


def test_log_scale_of_an_affine_layer_is_bounded_by_three() -> None:
    layer = create_flow_model(2, 0, "maf", n_transforms=1).transform.transforms[0]
    t = layer.univariate(torch.zeros(5), torch.tensor([-1e6, -10.0, 0.0, 10.0, 1e6]))
    assert bool((t.log_scale.abs() < 3.0).all()) and t.log_scale[2] == 0.0


def test_a_wider_bound_moves_the_spline_domain() -> None:
    torch.manual_seed(1)
    flow = _randomized(create_flow_model(1, 2, n_transforms=1, bound=14.0))
    transform = flow(torch.zeros(1, 2)).transform
    inside, outside = torch.tensor([[11.0]]), torch.tensor([[40.0]])
    torch.testing.assert_close(transform(outside), outside)
    assert (transform(inside) - inside).abs() > 1e-6


def test_options_and_errors() -> None:
    layers = create_flow_model(3, 4, "maf", n_transforms=2, bound=25.0).transform.transforms
    assert [layer.conditioner_bound for layer in layers] == [25.0, 25.0]
    assert create_flow_model(2, 0)().sample((4,)).shape == (4, 2)
    with pytest.raises(ValueError, match="flow_type must be one of"):
        create_flow_model(1, 4, "glow")
    with pytest.raises(ValueError, match="slope"):
        create_flow_model(1, 4, "maf", slope=1.5)
    with pytest.raises(ValueError, match="at least one width"):
        create_flow_model(1, 4, hidden_dims=[])
    for bound in (0.0, -3.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="bound must be positive"):
            create_flow_model(1, 4, bound=bound)


def test_the_asinh_before_the_splines_has_an_exact_log_slope_that_does_not_overflow() -> None:
    transform = _AsinhTransform()
    x = torch.tensor([-1e30, -40.0, -0.3, 0.0, 2.0, 1e30], dtype=torch.float64, requires_grad=True)
    y = transform(x)
    (slope,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(transform.log_abs_det_jacobian(x, y), slope.log())
    torch.testing.assert_close(transform.inv(y), x)
    far = torch.tensor([3e38, 1e25], requires_grad=True)  # in single precision
    log_slope = transform.log_abs_det_jacobian(far, transform(far))
    log_slope.sum().backward()
    assert bool(log_slope.isfinite().all() and far.grad.isfinite().all())


def _gap_to_the_truth(flow_type: str, bound: float | None) -> float:
    """Mean difference to the log density of Student-t noise 50 times narrower than the range of
    the targets, after a short training."""
    torch.manual_seed(0)
    x = 4 * torch.rand(6000, 1) - 2
    law = torch.distributions.StudentT(3.0, x, 0.02 * (1 + x.abs()))
    y = law.sample()
    net = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 8))
    flow = create_flow_model(1, 8, flow_type, n_transforms=2, hidden_dims=[32], bound=bound)
    loss = NormalizingFlowLoss(flow)
    optimizer = torch.optim.Adam([*net.parameters(), *loss.parameters()], lr=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 200)
    for _ in range(200):
        rows = torch.randint(4000, (256,))
        optimizer.zero_grad()
        loss(net(x[rows]), y[rows]).backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        return float((law.log_prob(y)[4000:] + loss(net(x[4000:]), y[4000:])).mean())


@pytest.mark.parametrize("flow_type, limit", [("nsf", 0.04), ("bpf", 0.12), ("tarflow", 0.06)])
def test_the_range_of_a_flow_follows_the_data(flow_type: str, limit: float) -> None:
    gap = _gap_to_the_truth(flow_type, None)
    assert 0.0 < gap < limit
    if flow_type == "bpf":  # its polynomials spread over the whole range, the others adapt
        assert gap < 0.3 * _gap_to_the_truth(flow_type, 5.0)
