r"""Exact projections onto the simplex and onto monotone CDFs, in any quadratic metric.

These project an unconstrained estimate (for example a prediction-powered estimate of
histogram masses) onto its feasible set,

.. math::

    \hat\theta_C = \arg\min_{\theta \in C} \tfrac12 (\theta - x)^\mathsf T M (\theta - x),

with :math:`M` the identity (Euclidean) or the inverse covariance of :math:`x`
(Mahalanobis).  :math:`C` is the probability simplex or the set of monotone CDF
values :math:`0 \le \theta_0 \le \dots \le \theta_{K-1} \le 1`.

The monotone set is the image of a :math:`(K+1)`-simplex under the cumulative map
:math:`\theta_k = \sum_{j \le k} d_j`, so both reduce to one convex QP with bounds and
one equality, solved exactly (finite termination) by a primal active-set method.  The
Euclidean simplex case uses the closed-form sort algorithm of Held, Wolfe & Crowder
(1974) / Duchi et al. (2008).

These are point summaries: a confidence region for :math:`\theta` should come from the
unconstrained estimate and its own test (for example
:meth:`torchregress.inference.EstimatingEquationPPI.region`).
"""

from __future__ import annotations

import torch
from torch import Tensor

_DTYPE = torch.float64


def project_simplex_euclidean(x: Tensor) -> Tensor:
    """Euclidean projection of ``x`` ``[..., K]`` onto the probability simplex (batched, exact)."""
    if x.shape[-1] < 1:
        raise ValueError("x must have at least one coordinate")
    u, _ = torch.sort(x, dim=-1, descending=True)
    css = torch.cumsum(u, dim=-1) - 1.0
    k = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    cond = u - css / k > 0
    rho = cond.to(torch.long).cumsum(-1).argmax(-1, keepdim=True)  # last True index
    tau = css.gather(-1, rho) / (rho + 1).to(x.dtype)
    return (x - tau).clamp_min(0.0)


def active_set_qp(
    hessian: Tensor,
    linear: Tensor,
    lower: Tensor,
    upper: Tensor,
    *,
    eq_matrix: Tensor | None = None,
    eq_value: Tensor | None = None,
    x0: Tensor,
    tol: float = 1e-12,
    max_iter: int | None = None,
) -> Tensor:
    r"""Solve :math:`\min \tfrac12 x^\mathsf T H x + c^\mathsf T x` with bounds and equalities.

    Constraints: ``lower <= x <= upper`` and ``E x = e``.

    Primal active-set method from a feasible ``x0``.  ``H`` must be positive definite on
    the null space of ``E`` (the problem is strictly convex there).  Bounds may be
    infinite.  Raises ``RuntimeError`` instead of returning a non-optimal point.
    """
    h = hessian.to(_DTYPE)
    c = linear.to(_DTYPE).reshape(-1)
    n = c.numel()
    lo = lower.to(_DTYPE).reshape(-1)
    hi = upper.to(_DTYPE).reshape(-1)
    x = x0.to(_DTYPE).reshape(-1).clone()
    if h.shape != (n, n) or lo.numel() != n or hi.numel() != n or x.numel() != n:
        raise ValueError("inconsistent QP dimensions")
    e_mat = (
        torch.zeros(0, n, dtype=_DTYPE, device=c.device)
        if eq_matrix is None
        else eq_matrix.to(_DTYPE).reshape(-1, n)
    )
    e_val = (
        torch.zeros(0, dtype=_DTYPE, device=c.device)
        if eq_value is None
        else eq_value.to(_DTYPE).reshape(-1)
    )
    scale = max(1.0, float(h.abs().max()), float(c.abs().max()))
    feas_tol = 1e-9 * max(1.0, float(x.abs().max()))
    if bool((x < lo - feas_tol).any() | (x > hi + feas_tol).any()):
        raise ValueError("x0 violates the bounds")
    if e_mat.shape[0] and float((e_mat @ x - e_val).abs().max()) > feas_tol:
        raise ValueError("x0 violates the equality constraints")
    # Working set: -1 at lower bound, +1 at upper bound, 0 free.
    state = torch.zeros(n, dtype=torch.long, device=c.device)
    state[x <= lo] = -1
    state[(x >= hi) & (state == 0)] = 1
    m = e_mat.shape[0]
    limit = max_iter if max_iter is not None else 50 * (n + m) + 50
    for _ in range(limit):
        free = state == 0
        idx = torch.nonzero(free).reshape(-1)
        g = h @ x + c
        nf = idx.numel()
        kkt = torch.zeros(nf + m, nf + m, dtype=_DTYPE, device=c.device)
        kkt[:nf, :nf] = h[idx[:, None], idx[None, :]]
        kkt[:nf, nf:] = e_mat[:, idx].T
        kkt[nf:, :nf] = e_mat[:, idx]
        rhs = torch.cat([-g[idx], torch.zeros(m, dtype=_DTYPE, device=c.device)])
        sol = torch.linalg.lstsq(kkt, rhs.unsqueeze(-1)).solution.squeeze(-1)
        p = torch.zeros(n, dtype=_DTYPE, device=c.device)
        p[idx] = sol[:nf]
        nu = sol[nf:]
        if (float(p.abs().max()) if n else 0.0) <= tol * max(1.0, float(x.abs().max())):
            grad = g + e_mat.T @ nu
            mult = torch.where(
                state == -1, grad, torch.where(state == 1, -grad, torch.zeros_like(grad))
            )
            worst = int(torch.argmin(mult))
            if float(mult[worst]) >= -tol * scale:
                return x
            state[worst] = 0
            continue
        alpha, block, block_side = 1.0, -1, 0
        for i in idx.tolist():
            pi = float(p[i])
            if pi < 0 and torch.isfinite(lo[i]):
                a = float((lo[i] - x[i]) / pi)
                if a < alpha:
                    alpha, block, block_side = a, i, -1
            elif pi > 0 and torch.isfinite(hi[i]):
                a = float((hi[i] - x[i]) / pi)
                if a < alpha:
                    alpha, block, block_side = a, i, 1
        x = x + max(alpha, 0.0) * p
        if block >= 0:
            x[block] = lo[block] if block_side == -1 else hi[block]
            state[block] = block_side
    raise RuntimeError("active-set QP did not converge")


def _metric(metric: Tensor | None, k: int, device: torch.device) -> Tensor:
    if metric is None:
        return torch.eye(k, dtype=_DTYPE, device=device)
    m = metric.to(device=device, dtype=_DTYPE)
    if m.shape != (k, k):
        raise ValueError(f"metric must be [{k}, {k}], got {tuple(m.shape)}")
    if not bool(torch.isfinite(m).all()):
        raise ValueError("metric must be finite")
    return 0.5 * (m + m.T)


def project_simplex(x: Tensor, metric: Tensor | None = None) -> Tensor:
    """Project ``x`` ``[K]`` onto the probability simplex in the metric ``M`` (default identity).

    ``M`` must be positive definite on ``{v : sum(v) = 0}``; a pseudo-inverse covariance
    of an estimate that already sums to one qualifies.
    """
    x = torch.as_tensor(x)
    if x.dim() != 1:
        raise ValueError("x must be 1-D (use project_simplex_euclidean for batches)")
    if metric is None:
        return project_simplex_euclidean(x)
    k = x.numel()
    m = _metric(metric, k, x.device)
    xd = x.to(_DTYPE)
    ones = torch.ones(1, k, dtype=_DTYPE, device=x.device)
    sol = active_set_qp(
        m,
        -(m @ xd),
        torch.zeros(k, dtype=_DTYPE, device=x.device),
        torch.full((k,), float("inf"), dtype=_DTYPE, device=x.device),
        eq_matrix=ones,
        eq_value=torch.ones(1, dtype=_DTYPE, device=x.device),
        x0=project_simplex_euclidean(xd),
    )
    return sol.to(x.dtype)


def project_monotone_cdf(x: Tensor, metric: Tensor | None = None) -> Tensor:
    """Project ``x`` ``[K]`` onto ``{0 <= theta_0 <= ... <= theta_{K-1} <= 1}`` in the metric ``M``.

    Solved as a simplex QP over the increments ``d`` (``theta = cumsum(d)[:K]``,
    ``d_K = 1 - theta_{K-1}``).  ``M`` must be positive definite.
    """
    x = torch.as_tensor(x)
    if x.dim() != 1:
        raise ValueError("x must be 1-D")
    k = x.numel()
    m = _metric(metric, k, x.device)
    xd = x.to(_DTYPE)
    cum = torch.tril(torch.ones(k, k + 1, dtype=_DTYPE, device=x.device))
    h = cum.T @ m @ cum
    c = -(cum.T @ (m @ xd))
    start = torch.full((k + 1,), 1.0 / (k + 1), dtype=_DTYPE, device=x.device)
    d = active_set_qp(
        h,
        c,
        torch.zeros(k + 1, dtype=_DTYPE, device=x.device),
        torch.full((k + 1,), float("inf"), dtype=_DTYPE, device=x.device),
        eq_matrix=torch.ones(1, k + 1, dtype=_DTYPE, device=x.device),
        eq_value=torch.ones(1, dtype=_DTYPE, device=x.device),
        x0=start,
    )
    return (cum @ d).to(x.dtype)


__all__ = [
    "active_set_qp",
    "project_monotone_cdf",
    "project_simplex",
    "project_simplex_euclidean",
]
