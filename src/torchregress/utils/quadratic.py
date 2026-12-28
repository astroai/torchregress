"""Small convex quadratic programs with bounds, solved exactly by an active-set method."""

from __future__ import annotations

import torch
from torch import Tensor


def simplex_program(hessian: Tensor, linear: Tensor, x0: Tensor, *, tol: float = 1e-12) -> Tensor:
    """``min x' H x / 2 + c' x`` over the probability simplex, from a point ``x0`` in it."""
    ones, inf = torch.ones_like(x0), torch.full_like(x0, torch.inf)
    return box_program(hessian, linear, torch.zeros_like(x0), inf, x0, total=ones, tol=tol)


def box_program(
    hessian: Tensor,
    linear: Tensor,
    lower: Tensor,
    upper: Tensor,
    x0: Tensor,
    *,
    total: Tensor | None = None,
    tol: float = 1e-12,
) -> Tensor:
    r"""``min x' H x / 2 + c' x`` with ``lower <= x <= upper`` and, if ``total`` is given,
    ``total' x`` kept at its value at ``x0``.

    Primal active-set method from a feasible ``x0``, in float64. ``H`` must be positive definite
    where the equality leaves freedom. Raises rather than return a point that is not optimal.
    """
    x, n = x0.clone(), len(x0)
    equality = x0.new_zeros(0, n) if total is None else total.unsqueeze(0)
    m = len(equality)
    # The minimum does not depend on the units of the objective; the tolerance is relative to it.
    size = max(float(hessian.abs().max()), float(linear.abs().max())) or 1.0
    hessian, linear = hessian / size, linear / size
    # -1 at the lower bound, 1 at the upper one, 0 free
    state = torch.where(x <= lower, -1, torch.where(x >= upper, 1, 0))
    last = float("inf")  # length of the last step, if it was a whole one
    for _ in range(50 * (n + m) + 50):
        free = torch.nonzero(state == 0).reshape(-1)
        gradient = hessian @ x + linear
        k = len(free)
        kkt = x0.new_zeros(k + m, k + m)
        kkt[:k, :k] = hessian[free[:, None], free]
        kkt[:k, k:], kkt[k:, :k] = equality[:, free].T, equality[:, free]
        rhs = torch.cat([-gradient[free], x0.new_zeros(m)])
        solution = torch.linalg.lstsq(kkt, rhs.unsqueeze(-1)).solution.squeeze(-1)
        step = torch.zeros_like(x).index_copy_(0, free, solution[:k])
        moved = float(step.abs().max())
        # At the minimum for these free coordinates, whole steps are small or no longer shrink.
        if moved <= tol * max(1.0, float(x.abs().max())) or moved >= 0.5 * last:
            pull = (gradient + equality.T @ solution[k:]) * -state  # < 0: better off the bound
            worst = int(pull.argmin())
            if float(pull[worst]) >= -tol:
                return x
            state[worst], last = 0, float("inf")
            continue
        # Longest step that stays inside, and the coordinate that stops it.
        room = torch.where(step < 0, lower - x, upper - x) / step
        room = torch.where((step != 0) & (state == 0), room, torch.inf)
        first = int(room.argmin())
        length = float(room[first])
        if length < 1.0:
            x = x + max(length, 0.0) * step
            state[first] = -1 if step[first] < 0 else 1
            x[first], last = lower[first] if step[first] < 0 else upper[first], float("inf")
        else:
            x, last = x + step, moved
    raise RuntimeError("the quadratic program did not converge")
