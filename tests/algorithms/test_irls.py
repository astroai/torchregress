from __future__ import annotations

import math
from functools import partial
from typing import Any

import pytest
import statsmodels.api as sm
import torch
from torch import Tensor

from torchregress.algorithms import iteratively_reweighted_fit, robust_weights
from torchregress.algorithms.irls import _robust_rho

DTYPE = torch.float64
FAMILIES = {
    "huber": {"delta": 1.2},
    "pseudo_huber": {"delta": 1.2},
    "tukey": {"c": 4.0},
    "cauchy": {"c": 2.0},
    "barron": {"alpha": -1.0, "scale": 1.3},
    "student_t": {"nu": 3.0},
}


def line(n: int = 120, seed: int = 0, outliers: float = 8.0) -> tuple[Tensor, Tensor]:
    """Design ``[N, 2]`` and targets of a line with one-sided outliers in every tenth row."""
    g = torch.Generator().manual_seed(seed)
    X = torch.stack([torch.ones(n, dtype=DTYPE), torch.linspace(-2.0, 2.0, n, dtype=DTYPE)], 1)
    y = X @ torch.tensor([0.5, 1.5], dtype=DTYPE) + torch.randn(n, generator=g, dtype=DTYPE)
    y[::10] += outliers
    return X, y


def least_squares(X: Tensor, y: Tensor):  # type: ignore[no-untyped-def]
    def refit(beta: Tensor, w: Tensor) -> Tensor:
        return torch.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))

    return (lambda beta: y - X @ beta), refit


@pytest.mark.parametrize("name", ["huber", "tukey"])
def test_agrees_with_statsmodels(name: str) -> None:
    X, y = line()
    norm = {"huber": sm.robust.norms.HuberT(1.345), "tukey": sm.robust.norms.TukeyBiweight(4.685)}
    start = torch.linalg.lstsq(X, y).solution
    reference = sm.RLM(y.numpy(), X.numpy(), M=norm[name]).fit(
        start_params=start.numpy(), conv="weights", tol=1e-12, maxiter=300
    )
    fit = iteratively_reweighted_fit(
        *least_squares(X, y), start, weight=name, tol=1e-12, max_iter=300
    )
    assert fit["converged"]
    torch.testing.assert_close(fit["state"], torch.tensor(reference.params), atol=1e-9, rtol=0)
    assert fit["scale"].item() == pytest.approx(reference.scale, rel=1e-9)
    torch.testing.assert_close(fit["weights"], torch.tensor(reference.weights), atol=1e-9, rtol=0)


@pytest.mark.parametrize("name", FAMILIES)
def test_the_fixed_point_minimises_the_robust_loss(name: str) -> None:
    X, y = line(seed=1)
    precision = 0.5 + torch.rand(len(y), generator=torch.Generator().manual_seed(2), dtype=DTYPE)
    options = {"precision": precision, "scale": 1.1, "tol": 1e-13, "max_iter": 500}
    start = iteratively_reweighted_fit(*least_squares(X, y), torch.zeros(2, dtype=DTYPE), **options)
    fit = iteratively_reweighted_fit(
        *least_squares(X, y), start["state"], weight=name, weight_params=FAMILIES[name], **options
    )
    beta = fit["state"].requires_grad_(True)
    u = (y - X @ beta).abs() * precision.sqrt() / 1.1
    (grad,) = torch.autograd.grad(_robust_rho(u, name, FAMILIES[name]).sum(), beta)
    assert fit["converged"] and grad.abs().max() < 1e-9


@pytest.mark.parametrize("name", FAMILIES)
def test_weights_are_the_derivative_of_the_loss_over_u(name: str) -> None:
    u = torch.linspace(0.05, 9.0, 60, dtype=DTYPE, requires_grad=True)
    (psi,) = torch.autograd.grad(_robust_rho(u, name, FAMILIES[name]).sum(), u)
    w = robust_weights(-u.detach(), name, FAMILIES[name])
    torch.testing.assert_close(w, psi / u.detach(), rtol=1e-6, atol=1e-9)
    if name not in ("student_t", "barron"):
        assert robust_weights(torch.zeros(1), name).item() == 1.0


@pytest.mark.parametrize("name", FAMILIES)
def test_the_loss_of_a_small_residual_keeps_its_digits(name: str) -> None:
    u, params = torch.logspace(-8, 1, 40), FAMILIES[name]
    exact = _robust_rho(u.double(), name, params)
    close = partial(torch.testing.assert_close, rtol=5e-6, atol=0.0)
    close(_robust_rho(u, name, params).double(), exact)
    close(exact[0], 0.5 * u[0].double() ** 2 * robust_weights(u[0].double(), name, params))


def test_huber_then_tukey_ignores_gross_outliers() -> None:
    X, y = line(n=400, outliers=500.0)
    clean = torch.arange(400) % 10 != 0
    residuals, refit = least_squares(X, y)
    huber = iteratively_reweighted_fit(residuals, refit, torch.zeros(2, dtype=DTYPE))
    fit = iteratively_reweighted_fit(residuals, refit, huber["state"], weight="tukey")
    assert not fit["weights"][~clean].any()
    oracle = torch.linalg.lstsq(X[clean], y[clean]).solution
    assert (fit["state"] - oracle).abs().max() < 0.03


def test_correlated_targets_use_the_mahalanobis_distance() -> None:
    g = torch.Generator().manual_seed(3)
    n, d = 80, 3
    X = torch.randn(n, 2, generator=g, dtype=DTYPE)
    root = torch.randn(n, d, d, generator=g, dtype=DTYPE).tril() + 2.0 * torch.eye(d, dtype=DTYPE)
    precision = torch.linalg.inv(root @ root.mT)
    noise = (root @ torch.randn(n, d, 1, generator=g, dtype=DTYPE)).squeeze(-1)
    truth = torch.randn(2, d, generator=g, dtype=DTYPE)
    Y = X @ truth + noise

    def refit(B: Tensor, w: Tensor) -> Tensor:
        assert w.shape == (n, d, d)
        normal = torch.einsum("ni,nj,nab->iajb", X, X, w).reshape(2 * d, 2 * d)
        return torch.linalg.solve(normal, torch.einsum("ni,nab,nb->ia", X, w, Y).ravel()).view(2, d)

    seen: list[Tensor] = []

    def constant(u: Tensor) -> Tensor:
        seen.append(u)
        return torch.ones_like(u)

    fit = iteratively_reweighted_fit(
        lambda B: Y - X @ B, refit, torch.zeros(2, d, dtype=DTYPE),
        weight=constant, precision=precision, scale=1.0,
    )  # fmt: skip
    assert fit["iterations"] == 1  # the weights do not change: generalised least squares
    r = Y - X @ fit["state"]
    torch.testing.assert_close(seen[-1].square(), torch.einsum("ni,nij,nj->n", r, precision, r))
    score = torch.einsum("ni,nab,nb->ia", X, precision, r)
    assert score.abs().max() < 1e-10


def test_masked_entries_do_not_matter() -> None:
    X, y = line(seed=4)
    mask = torch.rand(len(y), generator=torch.Generator().manual_seed(5)) > 0.3
    y_missing = torch.where(mask, y, float("nan"))
    start = torch.zeros(2, dtype=DTYPE)

    def refit(beta: Tensor, w: Tensor) -> Tensor:
        return least_squares(X, torch.nan_to_num(y_missing))[1](beta, w)

    fit = iteratively_reweighted_fit(lambda b: y_missing - X @ b, refit, start, mask=mask)
    subset = iteratively_reweighted_fit(*least_squares(X[mask], y[mask]), start)
    torch.testing.assert_close(fit["state"], subset["state"], rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(fit["scale"], subset["scale"], rtol=1e-10, atol=0)
    assert not fit["weights"][~mask].any()

    # Several targets, each with its own missing entries and scale.
    two = torch.stack([y, 3.0 * y.flip(0)], 1)
    seen = torch.stack([mask, ~mask], 1)
    received: list[Tensor] = []

    def refit_two(B: Tensor, w: Tensor) -> Tensor:
        received.append(w)
        return torch.stack([least_squares(X, two[:, j])[1](B[:, j], w[:, j]) for j in (0, 1)], 1)

    fit = iteratively_reweighted_fit(
        lambda B: torch.where(seen, two, math.inf) - X @ B, refit_two,
        torch.zeros(2, 2, dtype=DTYPE), mask=seen,
    )  # fmt: skip
    assert fit["scale"].shape == (2,) and not received[-1][~seen].any()
    r = (two - X @ fit["state"])[:, 1][seen[:, 1]].abs()
    assert fit["scale"][1].item() == pytest.approx(1.4826022 * r.median().item(), rel=0.05)


def test_the_precision_can_depend_on_the_state() -> None:
    g = torch.Generator().manual_seed(6)
    x = torch.linspace(1.0, 5.0, 300, dtype=DTYPE)
    y = 2.0 * x * (1.0 + 0.1 * torch.randn(300, generator=g, dtype=DTYPE))  # 10 % errors
    fit = iteratively_reweighted_fit(
        lambda b: y - b * x,
        lambda b, w: (w * x * y).sum() / (w * x * x).sum(),
        torch.tensor(1.0, dtype=DTYPE),
        precision=lambda b: 1.0 / (0.1 * b * x) ** 2,
        scale=1.0,
        weight="huber",
        tol=1e-12,
    )
    b = fit["state"]
    u = (y - b * x) / (0.1 * b * x)
    w = (1.345 / u.abs().clamp_min(1.345)) / (0.1 * b * x) ** 2
    assert fit["converged"] and abs((w * x * (y - b * x)).sum()) < 1e-6
    assert b.item() == pytest.approx(2.0, abs=0.03)


def test_any_state_and_an_iteration_limit() -> None:
    X, y = line()
    states: list[dict[str, Tensor]] = []

    def refit(state: dict[str, Tensor], w: Tensor) -> dict[str, Tensor]:
        states.append(state)
        return {"beta": least_squares(X, y)[1](state["beta"], w)}

    fit = iteratively_reweighted_fit(
        lambda s: y - X @ s["beta"], refit, {"beta": torch.zeros(2, dtype=DTYPE)}, max_iter=2
    )
    assert (fit["converged"], fit["iterations"], len(states)) == (False, 2, 2)


@pytest.mark.parametrize("weight", ["huber", "cauchy"])
def test_in_single_precision_the_fit_stops_at_the_rounding(weight: Any) -> None:
    """Residuals of targets near 1,000 with a noise of 1 are good to 1e-4: too few digits for
    weights that settle to 1e-6."""
    X, y = line(2000)
    X, y = X.float(), (y + 1000.0).float()
    fits = [
        iteratively_reweighted_fit(
            *least_squares(A, b), torch.zeros(2, dtype=A.dtype), weight=weight
        )
        for A, b in ((X, y), (X.double(), y.double()))
    ]
    assert fits[0]["converged"] and fits[0]["iterations"] <= fits[1]["iterations"] + 10
    torch.testing.assert_close(fits[0]["state"].double(), fits[1]["state"], rtol=1e-6, atol=1e-3)


def test_errors_say_what_to_do() -> None:
    X, y = line()
    residuals, refit = least_squares(X, y)
    start = torch.zeros(2, dtype=DTYPE)
    with pytest.raises(ValueError, match="start closer .* weight='huber'"):
        iteratively_reweighted_fit(residuals, refit, start + 1e6, weight="tukey", scale=1.0)
    with pytest.raises(ValueError, match="observed row are not finite"):
        iteratively_reweighted_fit(lambda b: residuals(b).log(), refit, start)
    with pytest.raises(ValueError, match="precision must be"):
        iteratively_reweighted_fit(residuals, refit, start, precision=torch.ones(3))
    with pytest.raises(ValueError, match="mask must be a boolean"):
        iteratively_reweighted_fit(residuals, refit, start, mask=torch.ones(len(y)))
    with pytest.raises(ValueError, match="scale must be 'mad'"):
        iteratively_reweighted_fit(residuals, refit, start, scale="std")
    with pytest.raises(ValueError, match="unknown robust weight 'hubr'"):
        robust_weights(y, "hubr")
    with pytest.raises(ValueError, match=r"takes \['delta'\], got \['c'\]"):
        robust_weights(y, "huber", {"c": 1.0})
    with pytest.raises(ValueError, match="alpha must be finite and at most 2"):
        robust_weights(y, "barron", {"alpha": 3.0})
    with pytest.raises(ValueError, match="keep shape, dtype and device"):
        robust_weights(y, lambda u: u.sum())
