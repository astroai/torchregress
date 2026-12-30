"""``propagate``: transforms are exact, functions are linearized.

An affine transform of every family is checked in ``test_affine.py``.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.distributions as D
from torch.distributions.transforms import (
    AffineTransform,
    ComposeTransform,
    ExpTransform,
    PowerTransform,
    SigmoidTransform,
)

from torchregress.conformal import SplitConformal
from torchregress.distributions import contains, interval, propagate, tree_map
from torchregress.losses import GaussianNLLLoss, MixtureDensityLoss
from torchregress.metrics import crps, nll, report, rmse

F64 = torch.float64


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# ------------------------------------------------------------------ transforms


@pytest.mark.parametrize(
    "dist",
    [
        D.Normal(torch.zeros(6, 3), 1.0),
        D.Independent(D.Normal(torch.zeros(6, 3), 1.0), 1),
        D.MultivariateNormal(torch.zeros(6, 3), torch.eye(3)),
        D.StudentT(5.0, torch.zeros(6, 3), 1.0),
    ],
)
def test_scale_per_target_keeps_the_family_and_the_moments(dist):
    loc, scale = torch.tensor([1.0, 20.0, -3.0]), torch.tensor([0.1, 40.0, 2.0])
    out = propagate(AffineTransform(loc, scale), dist)
    assert type(out) is type(dist)
    torch.testing.assert_close(out.mean, loc + scale * dist.mean)
    torch.testing.assert_close(out.stddev, scale * dist.stddev)


def test_standardized_training_in_the_units_of_the_target():
    x = torch.randn(400, 3)
    y = 500.0 + 80.0 * x[:, :1] + 8.0 * torch.randn(400, 1)
    units = AffineTransform(y.mean(), y.std())
    for loss_fn, n_outputs in ((GaussianNLLLoss(), 2), (MixtureDensityLoss(2), 6)):
        out = torch.randn(400, n_outputs)
        pred = propagate(units, loss_fn.distribution(out))
        expected = nll(loss_fn.distribution(out), units.inv(y)) + y.std().log()
        torch.testing.assert_close(nll(pred, y), expected, rtol=1e-5, atol=0)
        # Every score and post-hoc step reads the moments of the result.
        scaled = y.std() * rmse(loss_fn.distribution(out).mean, units.inv(y))
        torch.testing.assert_close(rmse(pred.mean, y), scaled, rtol=1e-5, atol=0)
        calibrated = SplitConformal(alpha=0.1).fit(pred, y)(pred)
        assert report(calibrated, y)["coverage"] == pytest.approx(0.9, abs=0.01)


def test_exp_of_a_normal_is_a_lognormal_with_moments():
    base = D.Normal(torch.linspace(-1.0, 1.0, 5, dtype=F64), 0.3)
    units = ComposeTransform([AffineTransform(0.5, 2.0), ExpTransform()])  # y = exp(0.5 + 2 z)
    out = propagate(units, base)
    assert type(out) is D.LogNormal
    torch.testing.assert_close(out.mean, torch.exp(0.5 + 2.0 * base.loc + 0.5 * 0.6**2))
    y = out.sample()
    torch.testing.assert_close(out.log_prob(y), D.LogNormal(0.5 + 2 * base.loc, 0.6).log_prob(y))
    vector = propagate(ExpTransform(), D.Independent(D.Normal(torch.zeros(4, 2), 0.3), 1))
    assert vector.event_shape == (2,)
    torch.testing.assert_close(vector.mean, torch.full((4, 2), 0.045).exp())


@pytest.mark.parametrize("shape", [None, (), (1,), (6, 1)])
def test_the_inverse_of_the_units_goes_back_to_the_family(shape):
    base = D.Normal(torch.linspace(-1.0, 1.0, 6)[:, None], 0.3)
    loc, scale = (v if shape is None else torch.full(shape, v) for v in (500.0, 80.0))
    linear = AffineTransform(loc, scale)
    for units in (linear, ComposeTransform([AffineTransform(0.5, 2.0), ExpTransform()])):
        back = propagate(units.inv, propagate(units, base))
        assert type(back) is D.Normal
        torch.testing.assert_close(back.mean, base.mean, rtol=0.0, atol=1e-6)
        torch.testing.assert_close(back.stddev, base.stddev)
    heavy = D.StudentT(4.0, base.loc, 0.3)
    assert type(propagate(linear.inv, propagate(linear, heavy))) is D.StudentT


def test_rows_of_the_inverse_of_a_power():
    base = D.LogNormal(torch.linspace(-1.0, 1.0, 6), 0.3)
    root = propagate(PowerTransform(torch.tensor(2.0)).inv, base)  # one exponent for all rows
    part = tree_map(lambda t: t[2:4], root)
    torch.testing.assert_close(part.cdf(torch.ones(2)), root.cdf(torch.ones(6))[2:4])


def test_other_transforms_give_the_exact_transformed_distribution():
    base = D.Normal(torch.linspace(-1.0, 1.0, 5), 0.3)
    out = propagate(SigmoidTransform(), base)
    low, high = interval(out, alpha=0.1)
    expected = interval(base, alpha=0.1)
    torch.testing.assert_close(low, expected[0].sigmoid())
    torch.testing.assert_close(high, expected[1].sigmoid())
    assert crps(out, torch.full((5,), 0.5)).isfinite()


def test_calibrated_intervals_become_magnitudes():
    """``25 - 2.5 log10(flux)``: the lower bound of a flux is the upper one of its magnitude."""
    x = torch.randn(600, dtype=F64)
    flux = D.LogNormal(x, 0.3)
    y = flux.sample()
    out = SplitConformal(alpha=0.2).fit(flux, y)(flux)
    units = ComposeTransform([ExpTransform().inv, AffineTransform(25.0, -2.5 / math.log(10))])
    magnitude = propagate(units, out)
    low, high = interval(out)
    torch.testing.assert_close(interval(magnitude), (units(high), units(low)))
    assert contains(magnitude, units(y)).equal(contains(out, y))
    torch.testing.assert_close(propagate(units, flux).mean, 25.0 - 2.5 * x / math.log(10))


# ------------------------------------------------------------------- functions


def test_linear_function_of_a_gaussian_is_exact():
    root = torch.randn(7, 3, 3, dtype=F64)
    cov = root @ root.mT + 0.1 * torch.eye(3, dtype=F64)
    mean, matrix = torch.randn(7, 3, dtype=F64), torch.randn(2, 3, dtype=F64)
    out = propagate(lambda x: x @ matrix.mT, D.MultivariateNormal(mean, cov))
    torch.testing.assert_close(out.mean, mean @ matrix.mT)
    expected = matrix @ cov @ matrix.mT
    tol = 2e-6 * expected.abs().max().item()  # the ridge that keeps it invertible
    torch.testing.assert_close(out.covariance_matrix, expected, rtol=0.0, atol=tol)


def test_function_with_one_output_against_draws():
    x = D.Normal(torch.tensor([[0.3, -0.2], [1.0, 0.4]], dtype=F64), 0.01)
    out = propagate(lambda t: torch.sin(t[..., 0]) * t[..., 1].exp(), x)
    assert type(out) is D.Normal
    assert out.batch_shape == (2,)
    draws = x.sample((200_000,))
    values = torch.sin(draws[..., 0]) * draws[..., 1].exp()
    torch.testing.assert_close(out.mean, values.mean(0), rtol=2e-3, atol=2e-4)
    torch.testing.assert_close(out.stddev, values.std(0), rtol=1e-2, atol=0.0)


@pytest.mark.parametrize("outputs", ["[n]", "[n, 1]", "[n, m]"])
def test_shape_of_the_output(outputs):
    fn = {
        "[n]": lambda t: t.sum(-1),
        "[n, 1]": lambda t: t.sum(-1, keepdim=True),
        "[n, m]": lambda t: torch.stack([t.sum(-1), t[..., 0], t[..., 1], t.prod(-1)], -1),
    }[outputs]
    out = propagate(fn, D.Independent(D.Normal(torch.ones(5, 2), 0.1), 1))
    expected = {"[n]": (5,), "[n, 1]": (5, 1), "[n, m]": (5, 4)}[outputs]
    assert out.mean.shape == expected
    assert out.log_prob(out.mean).isfinite().all()  # 4 outputs of 2 inputs: still invertible


@pytest.mark.parametrize("shape", [(), (6,), (6, 1)])
def test_one_number_per_row(shape):
    loc = torch.linspace(-0.5, 1.0, math.prod(shape), dtype=F64).reshape(shape)
    out = propagate(torch.sin, D.Normal(loc, 0.1))
    assert type(out) is D.Normal
    torch.testing.assert_close(out.loc, loc.sin())
    torch.testing.assert_close(out.scale, 0.1 * loc.cos())


def test_gradient_reaches_the_function_and_the_input():
    net = torch.nn.Linear(2, 1)
    noise = torch.tensor(0.2, requires_grad=True)
    out = propagate(net, D.Normal(torch.randn(8, 2), noise))
    nll(out, torch.randn(8, 1)).backward()
    assert net.weight.grad.abs().sum() > 0
    assert noise.grad.abs() > 0


def test_inputs_it_cannot_read():
    with pytest.raises(TypeError, match="covariance of a Dirichlet"):
        propagate(torch.sin, D.Dirichlet(torch.ones(4, 3)))
    with pytest.raises(ValueError, match="must map rows"):
        propagate(lambda t: t.sum(), D.Normal(torch.zeros(4, 3), 1.0))
