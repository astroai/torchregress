"""Exact simplex / monotone-CDF projections against SciPy SLSQP."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from torchregress.constraints import (
    active_set_qp,
    project_monotone_cdf,
    project_simplex,
    project_simplex_euclidean,
)

DT = torch.float64


def _spd(k, g):
    a = torch.randn(k, k, generator=g, dtype=DT)
    return a @ a.T + 0.1 * torch.eye(k, dtype=DT)


@pytest.mark.parametrize("seed", range(8))
def test_mahalanobis_simplex_is_optimal(seed):
    g = torch.Generator().manual_seed(seed)
    k = 6
    x = 0.5 * torch.randn(k, generator=g, dtype=DT) + 1 / k
    m = _spd(k, g)
    p = project_simplex(x, m)
    assert float(p.sum()) == pytest.approx(1.0, abs=1e-12)
    assert bool((p >= 0).all())
    mn, xn = m.numpy(), x.numpy()

    def obj(t):
        return 0.5 * (t - xn) @ mn @ (t - xn)

    ref = minimize(
        obj,
        np.full(k, 1 / k),
        bounds=[(0, None)] * k,
        constraints=[{"type": "eq", "fun": lambda t: t.sum() - 1}],
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    assert obj(p.numpy()) <= ref.fun + 1e-10


@pytest.mark.parametrize("seed", range(8))
def test_monotone_cdf_is_feasible_and_optimal(seed):
    g = torch.Generator().manual_seed(seed)
    k = 5
    x = torch.sort(torch.rand(k, generator=g, dtype=DT)).values + 0.3 * torch.randn(
        k, generator=g, dtype=DT
    )
    m = _spd(k, g)
    p = project_monotone_cdf(x, m)
    assert bool((p[1:] >= p[:-1] - 1e-12).all()) and p[0] >= -1e-12 and p[-1] <= 1 + 1e-12
    mn, xn = m.numpy(), x.numpy()

    def obj(t):
        return 0.5 * (t - xn) @ mn @ (t - xn)

    cons = [{"type": "ineq", "fun": lambda t, i=i: t[i + 1] - t[i]} for i in range(k - 1)]
    ref = minimize(
        obj,
        np.linspace(0.1, 0.9, k),
        bounds=[(0, 1)] * k,
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    assert obj(p.numpy()) <= ref.fun + 1e-10


def test_feasible_points_are_fixed():
    x = torch.tensor([0.2, 0.3, 0.5], dtype=DT)
    assert torch.allclose(project_simplex(x, torch.eye(3, dtype=DT)), x)
    c = torch.tensor([0.1, 0.4, 0.4, 0.9], dtype=DT)
    assert torch.allclose(project_monotone_cdf(c), c, atol=1e-12)


def test_euclidean_batch_matches_qp():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(4, 7, generator=g, dtype=DT)
    e = project_simplex_euclidean(x)
    for row, ref in zip(x, e):
        qp = active_set_qp(
            torch.eye(7, dtype=DT),
            -row,
            torch.zeros(7, dtype=DT),
            torch.full((7,), float("inf"), dtype=DT),
            eq_matrix=torch.ones(1, 7, dtype=DT),
            eq_value=torch.ones(1, dtype=DT),
            x0=torch.full((7,), 1 / 7, dtype=DT),
        )
        assert torch.allclose(qp, ref, atol=1e-10)


def test_box_qp_and_infeasible_start():
    h = torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=DT)
    c = torch.tensor([-4.0, 1.0], dtype=DT)  # unconstrained optimum (2, -0.5)
    x = active_set_qp(
        h, c, torch.zeros(2, dtype=DT), torch.ones(2, dtype=DT), x0=torch.zeros(2, dtype=DT)
    )
    assert torch.allclose(x, torch.tensor([1.0, 0.0], dtype=DT))
    with pytest.raises(ValueError):
        active_set_qp(
            h,
            c,
            torch.zeros(2, dtype=DT),
            torch.ones(2, dtype=DT),
            x0=torch.full((2,), 2.0, dtype=DT),
        )
