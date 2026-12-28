r"""Projection of an estimate onto the probability simplex or onto the monotone CDFs.

An unconstrained estimate of the masses of a histogram, or of a CDF on a grid, can have negative
masses or decrease. The nearest valid one is

.. math::

    \hat\theta_C = \arg\min_{\theta \in C} \tfrac12 (\theta - x)^\mathsf T M (\theta - x),

with :math:`M` the identity or the inverse covariance of :math:`x` (generalised least squares, the
Mahalanobis distance). The differences of the monotone CDF values
:math:`0 \le \theta_1 \le \dots \le \theta_K \le 1` are a simplex with :math:`K + 1` entries, so
both cases are one quadratic program with bounds and an equality, solved exactly in a finite number
of steps by an active-set method; the simplex with :math:`M = I` has a closed form.

These are point summaries. A confidence region should come from the unconstrained estimate (for
example :meth:`torchregress.inference.EstimatingEquationPPI.region`).
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..utils.numerics import to_f64, to_tensor
from ..utils.quadratic import box_program


def project_simplex(x: Tensor, cov: Tensor | None = None, *, whole: bool = False) -> Tensor:
    r"""Nearest point to ``x`` with entries :math:`\ge 0` that sum to one.

    Args:
        x: Points ``[..., K]``, or one point ``[K]`` when ``cov`` is given.
        cov: Covariance of ``x``, ``[K, K]``, for the Mahalanobis distance. The default is the
            Euclidean one.
        whole: ``x`` always sums to one, so that ``cov`` is singular in that direction.

    Example:
        >>> import torch
        >>> from torchregress.inference._projections import project_simplex
        >>> project_simplex(torch.tensor([[0.6, 0.6, -0.2], [2.0, 0.0, 0.0]]))
        tensor([[0.5000, 0.5000, 0.0000],
                [1.0000, 0.0000, 0.0000]])

    Reference:
        Duchi, Shalev-Shwartz, Singer & Chandra (2008), "Efficient projections onto the
        :math:`\ell_1`-ball for learning in high dimensions", ICML,
        doi:10.1145/1390156.1390191.
    """
    x = to_tensor(x)
    if x.dim() < 1 or x.shape[-1] < 1:
        raise ValueError(f"x needs shape [..., K], got {tuple(x.shape)}")
    if cov is not None:
        point = _single(x)
        c = _checked(cov, point)
        # In standard errors, since those of masses may differ by many powers of ten.
        se = torch.diagonal(c).clamp_min(0.0).sqrt()
        rows = torch.arange(len(se), device=se.device)
        if whole:  # one entry follows from the others: best the widest one
            rows = rows[rows != se.argmax()]
        known = float(se.min()) > 1e-6 * float(se.max())
        if known:
            corr = c[rows[:, None], rows] / se[rows, None] / se[rows]
            values = torch.linalg.eigvalsh(corr)
            known = float(values[0]) > 1e-12 * float(values[-1])
        if not known:
            raise ValueError("the covariance is degenerate; use metric='euclidean'")
        hessian = torch.zeros_like(c)
        hessian[rows[:, None], rows] = torch.linalg.inv(corr)
        linear, zero = -(hessian @ (point / se)), torch.zeros_like(se)
        start = project_simplex(point) / se
        return (se * box_program(hessian, linear, zero, zero + torch.inf, start, total=se)).to(x)
    ordered = x.sort(dim=-1, descending=True).values
    k = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    excess = (ordered.cumsum(-1) - 1.0) / k
    last = (ordered > excess).sum(-1, keepdim=True) - 1
    return (x - excess.gather(-1, last)).clamp_min(0.0)


def project_monotone_cdf(x: Tensor, cov: Tensor | None = None) -> Tensor:
    r"""Nearest point to ``x`` with :math:`0 \le \theta_1 \le \dots \le \theta_K \le 1`.

    Args:
        x: One point ``[K]``, estimates of a CDF at increasing arguments.
        cov: Covariance of ``x``, ``[K, K]``, for the Mahalanobis distance. The default is the
            Euclidean one.

    Example:
        >>> import torch
        >>> from torchregress.inference._projections import project_monotone_cdf
        >>> project_monotone_cdf(torch.tensor([0.2, 0.1, 1.3]))
        tensor([0.1500, 0.1500, 1.0000])
    """
    x = to_tensor(x)
    point = _single(x)
    k = len(point)
    eye = torch.eye(k, dtype=point.dtype, device=point.device)
    c = eye if cov is None else _checked(cov, point)
    # The increments, with the one up to 1 as the last, are masses.
    step = torch.cat([eye, eye[:1] * 0]) - torch.cat([eye[:1] * 0, eye])
    masses = step @ point + (torch.arange(k + 1, device=point.device) == k)
    return project_simplex(masses, step @ c @ step.T, whole=True).cumsum(0)[:-1].to(x)


def _single(x: Tensor) -> Tensor:
    if x.dim() != 1:
        raise ValueError(f"needs one point [K], got {tuple(x.shape)}")
    return to_f64(x)


def _checked(cov: Tensor, point: Tensor) -> Tensor:
    c = to_f64(to_tensor(cov)).to(point.device)
    if c.shape != (len(point), len(point)) or not bool(c.isfinite().all()):
        raise ValueError(f"cov must be a finite [{len(point)}, {len(point)}] matrix")
    return 0.5 * (c + c.T)
