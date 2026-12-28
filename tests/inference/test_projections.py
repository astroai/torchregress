"""Projections onto the simplex and the monotone CDFs, against SciPy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from torch import Tensor

from torchregress.inference._projections import project_monotone_cdf, project_simplex
from torchregress.utils.quadratic import box_program

F64 = torch.float64


def _problem(k: int, seed: int) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    root = torch.randn(k, k, generator=g, dtype=F64)
    point = 0.5 * torch.randn(k, generator=g, dtype=F64) + 1.0 / k
    return point, torch.linalg.inv(root @ root.T + 0.1 * torch.eye(k, dtype=F64))


def _best(point: Tensor, cov: Tensor, constraints: Sequence[Any]) -> tuple[Any, float]:
    """The objective and its minimum by sequential quadratic programming."""
    x, m = point.numpy(), torch.linalg.inv(cov).numpy()

    def objective(t: np.ndarray) -> float:
        return 0.5 * (t - x) @ m @ (t - x)

    k = len(x)
    options = {"ftol": 1e-15, "maxiter": 1000}
    start = np.full(k, 1.0 / k)
    kwargs: dict[str, Any] = {"bounds": [(0, 1)] * k, "constraints": constraints}
    return objective, minimize(objective, start, method="SLSQP", options=options, **kwargs).fun


@pytest.mark.parametrize("seed", range(8))
def test_simplex_with_a_covariance(seed: int) -> None:
    x, cov = _problem(6, seed)
    p = project_simplex(x, cov)
    objective, best = _best(x, cov, [{"type": "eq", "fun": lambda t: t.sum() - 1.0}])
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-12)
    assert bool((p >= 0.0).all())
    assert objective(p.numpy()) <= best + 1e-10


@pytest.mark.parametrize("seed", range(8))
def test_monotone_cdf_with_a_covariance(seed: int) -> None:
    x, cov = _problem(5, seed)
    p = project_monotone_cdf(x, cov)
    steps = [{"type": "ineq", "fun": lambda t, i=i: t[i + 1] - t[i]} for i in range(4)]
    objective, best = _best(x, cov, steps)
    assert bool((p.diff() >= -1e-12).all()) and p[0] >= -1e-12 and p[-1] <= 1.0 + 1e-12
    assert objective(p.numpy()) <= best + 1e-10


@pytest.mark.parametrize("seed", range(24))
def test_masses_of_very_different_sizes(seed: int) -> None:
    """Shares of 200 rows: only the masses above 0 move, each by the same fraction of its size."""
    g = torch.Generator().manual_seed(seed)
    k = 3 + seed % 8
    p = 10 ** (-9 * torch.rand(k, generator=g, dtype=F64))
    p /= p.sum()
    root = (torch.diag(p.sqrt()) - p[:, None] * p.sqrt()) / 200**0.5
    x = p + 2 * root @ torch.randn(k, generator=g, dtype=F64)
    order = (x / p).argsort(descending=True)
    moves = (1 - x[order].cumsum(0)) / p[order].cumsum(0)
    n = int((x[order] / p[order] + moves > 0).sum())
    want = (x + moves[n - 1] * p).clamp_min(0.0)
    cov, se = root @ root.T, (p * (1 - p) / 200).sqrt()
    got = project_simplex(x, cov, whole=True)
    torch.testing.assert_close(got / se, want / se, rtol=0.0, atol=1e-8)
    total = torch.tril(torch.ones(k, k, dtype=F64))[:-1]
    cdf = project_monotone_cdf(total @ x, total @ cov @ total.T)
    torch.testing.assert_close(cdf, total @ want, rtol=0.0, atol=1e-8)


def test_euclidean_simplex_matches_the_quadratic_program() -> None:
    x = torch.randn(4, 7, generator=torch.Generator().manual_seed(3), dtype=F64)
    got = project_simplex(x)
    want = torch.stack([project_simplex(row, torch.eye(7, dtype=F64)) for row in x])
    torch.testing.assert_close(got, want, rtol=0.0, atol=1e-10)
    assert project_simplex(torch.randn(2, 3, 5)).shape == (2, 3, 5)


def test_valid_points_do_not_move() -> None:
    masses = torch.tensor([0.2, 0.3, 0.5], dtype=F64)
    torch.testing.assert_close(project_simplex(masses), masses)
    torch.testing.assert_close(project_simplex(masses, torch.eye(3, dtype=F64)), masses)
    cdf = torch.tensor([0.1, 0.4, 0.4, 0.9], dtype=F64)
    torch.testing.assert_close(project_monotone_cdf(cdf), cdf, rtol=0.0, atol=1e-12)


def test_wrong_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="cov must be"):
        project_simplex(torch.ones(3), torch.eye(2))
    with pytest.raises(ValueError, match="one point"):
        project_monotone_cdf(torch.ones(2, 3))
    with pytest.raises(ValueError, match="one point"):
        project_simplex(torch.ones(2, 3), torch.eye(3))


def test_box_program_stops_at_the_bounds() -> None:
    zeros, ones = torch.zeros(2, dtype=F64), torch.ones(2, dtype=F64)
    linear = torch.tensor([-4.0, 1.0], dtype=F64)  # free optimum at (2, -0.5)
    x = box_program(2.0 * torch.eye(2, dtype=F64), linear, zeros, ones, zeros)
    torch.testing.assert_close(x, torch.tensor([1.0, 0.0], dtype=F64))
