"""Orthogonal distance regression: noise on the inputs and on the targets."""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Independent, LowRankMultivariateNormal, MultivariateNormal, Normal

from torchregress.losses import OrthogonalDistanceRegressionLoss

F64 = torch.float64


@pytest.fixture
def line() -> torch.nn.Module:
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 1).double()
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, -1.0]]))
        model.bias.fill_(0.5)
    return model


def test_linear_model_has_the_textbook_distance(line) -> None:
    """(y - f(x))^2 / (sigma_y^2 + sum_j a_j^2 sigma_xj^2)."""
    torch.manual_seed(1)
    x, y = torch.randn(6, 2, dtype=F64), torch.randn(6, dtype=F64)
    s_x, s_y = 0.1 + torch.rand(6, 2, dtype=F64), 0.1 + torch.rand(6, dtype=F64)
    want = (y - line(x)[:, 0]).square() / (
        s_y.square() + 4 * s_x[:, 0].square() + s_x[:, 1].square()
    )
    loss = OrthogonalDistanceRegressionLoss(line, reduction="none")
    torch.testing.assert_close(loss(Normal(x, s_x), Normal(y, s_y)), want.detach())
    torch.testing.assert_close(
        loss(Independent(Normal(x, s_x), 1), Normal(y[:, None], s_y[:, None])), want.detach()
    )


def test_one_input_may_have_an_axis_or_not() -> None:
    torch.manual_seed(1)
    x, y, s_x, s_y = (t.abs() + 0.1 for t in torch.randn(4, 6, dtype=F64))
    loss = OrthogonalDistanceRegressionLoss(lambda t: 2 * t, reduction="none")
    want = (y - 2 * x).square() / (s_y.square() + 4 * s_x.square())
    for noisy in (Normal(x, s_x), Normal(x[:, None], s_x[:, None])):
        torch.testing.assert_close(loss(noisy, Normal(y, s_y)), want)


@pytest.mark.parametrize("kind", ["dense", "low_rank"])
def test_correlated_input_noise(line, kind) -> None:
    torch.manual_seed(1)
    x, y = torch.randn(6, 2, dtype=F64), torch.randn(6, dtype=F64)
    if kind == "dense":
        half = torch.randn(6, 2, 2, dtype=F64)
        noise = MultivariateNormal(x, half @ half.mT + 0.1 * torch.eye(2, dtype=F64))
    else:
        noise = LowRankMultivariateNormal(x, torch.randn(6, 2, 1, dtype=F64), 0.1 + 0 * x)
    a = torch.tensor([2.0, -1.0], dtype=F64)
    var = 0.3**2 + torch.einsum("i,nij,j->n", a, noise.covariance_matrix, a)
    got = OrthogonalDistanceRegressionLoss(line, reduction="none")(noise, Normal(y, 0.3))
    torch.testing.assert_close(got, ((y - line(x)[:, 0]).square() / var).detach())


def test_several_targets_with_a_missing_one() -> None:
    torch.manual_seed(2)
    model = torch.nn.Linear(3, 2).double()
    a = model.weight.detach()
    x, y = torch.randn(4, 3, dtype=F64), torch.randn(4, 2, dtype=F64)
    residual = y - model(x).detach()
    cov = 0.5**2 * torch.eye(2, dtype=F64) + 0.2**2 * a @ a.mT
    loss = OrthogonalDistanceRegressionLoss(model, reduction="none")
    want = torch.einsum("ni,ij,nj->n", residual, cov.inverse(), residual)
    torch.testing.assert_close(loss(Normal(x, 0.2), Normal(y, 0.5)), want)
    y[1, 0] = float("nan")
    got = loss(Normal(x, 0.2), Normal(y, 0.5, validate_args=False), mask=y.isfinite())
    want[1] = residual[1, 1] ** 2 / cov[1, 1]
    torch.testing.assert_close(got, want)
    y[2] = float("nan")
    mean = OrthogonalDistanceRegressionLoss(model)
    got = mean(Normal(x, 0.2), Normal(y, 0.5, validate_args=False), mask=y.isfinite())
    torch.testing.assert_close(got, want[[0, 1, 3]].mean())


@pytest.mark.parametrize("n_targets", [2, 5])
def test_targets_much_more_precise_than_the_inputs(n_targets) -> None:
    """The normal equations of this step are singular in single precision."""
    torch.manual_seed(0)
    a = torch.randn(3, n_targets)
    x, y = torch.randn(50, 3), torch.randn(50, 3) @ a + 1e-4 * torch.randn(50, n_targets)
    loss = OrthogonalDistanceRegressionLoss(lambda xi: xi @ a.to(xi), reduction="none")
    exact = loss(Normal(x.double(), 1.0), Normal(y.double(), 1e-4))
    got = loss(Normal(x, 1.0), Normal(y, 1e-4)).double()
    torch.testing.assert_close(got, exact, rtol=0.02, atol=0)


def test_curved_model_is_solved_to_the_nearest_point() -> None:
    """y = x^2: compare with a dense search over the true input."""
    x, y = torch.tensor([[0.9], [-1.5], [0.2]], dtype=F64), torch.tensor([1.3, 1.9, 0.5], dtype=F64)
    grid = torch.linspace(-4, 4, 400_001, dtype=F64)
    want = [
        (((grid - a) / 0.3).square() + ((grid.square() - b) / 0.1).square()).min()
        for a, b in zip(x[:, 0], y, strict=True)
    ]
    loss = OrthogonalDistanceRegressionLoss(torch.square, n_steps=30, reduction="none")
    torch.testing.assert_close(
        loss(Normal(x, 0.3), Normal(y, 0.1)), torch.stack(want), rtol=1e-6, atol=1e-8
    )


def test_it_removes_the_attenuation_of_the_slope() -> None:
    torch.manual_seed(0)
    truth = 3 * torch.randn(4000, 1, dtype=F64)
    x = truth + 1.5 * torch.randn(4000, 1, dtype=F64)
    y = 2 * truth[:, 0] + 1 + 0.5 * torch.randn(4000, dtype=F64)
    slope = {}
    for name in ("squared error", "orthogonal"):
        model = torch.nn.Linear(1, 1).double()
        loss = OrthogonalDistanceRegressionLoss(model)
        optimizer = torch.optim.LBFGS(
            model.parameters(), max_iter=100, line_search_fn="strong_wolfe"
        )

        def closure(name=name, model=model, loss=loss, optimizer=optimizer) -> torch.Tensor:
            optimizer.zero_grad()
            if name == "orthogonal":
                value = loss(Normal(x, 1.5), Normal(y, 0.5))
            else:
                value = (model(x)[:, 0] - y).square().mean()
            value.backward()
            return value

        optimizer.step(closure)
        slope[name] = model.weight.item()
    assert slope["squared error"] == pytest.approx(2 * 9 / (9 + 1.5**2), rel=0.03)
    assert slope["orthogonal"] == pytest.approx(2.0, rel=0.03)


def test_wrong_inputs_are_explained(line) -> None:
    loss = OrthogonalDistanceRegressionLoss(line)
    with pytest.raises(TypeError, match=r"pass the observed input as Normal\(x, sigma_x\)"):
        loss(torch.zeros(3, 2), Normal(torch.zeros(3), 1.0))
    with pytest.raises(ValueError, match="n_steps"):
        OrthogonalDistanceRegressionLoss(line, n_steps=0)
