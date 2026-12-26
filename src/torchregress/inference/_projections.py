r"""Projection of an estimate onto the probability simplex or onto the monotone CDFs.

An unconstrained estimate of the masses of a histogram, or of a CDF on a grid, can have negative
masses or decrease. The nearest valid one is

.. math::

    \hat\theta_C = \arg\min_{\theta \in C} \tfrac12 (\theta - x)^\mathsf T M (\theta - x),

with :math:`M` the identity or the inverse covariance of :math:`x` (generalised least squares).
The monotone CDF values :math:`0 \le \theta_1 \le \dots \le \theta_K \le 1` are the cumulative sums
of a simplex with :math:`K + 1` entries, so both cases are one quadratic program with bounds and
an equality, solved exactly in a finite number of steps by an active-set method; the simplex with
:math:`M = I` has a closed form.

These are point summaries. A confidence region should come from the unconstrained estimate (for
example :meth:`torchregress.inference.EstimatingEquationPPI.region`).
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from ..utils.numerics import to_f64, to_tensor
from ..utils.quadratic import simplex_program


def project_simplex(x: Tensor, metric: Optional[Tensor] = None) -> Tensor:
    r"""Nearest point to ``x`` with entries :math:`\ge 0` that sum to one.

    Args:
        x: Points ``[..., K]``, or one point ``[K]`` when ``metric`` is given.
        metric: Matrix :math:`M` ``[K, K]``, positive definite on the vectors that sum to zero:
            the inverse covariance of ``x``, or its pseudo-inverse if ``x`` sums to one. The
            default is the Euclidean distance.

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
    if metric is not None:
        point = _single(x)
        start = project_simplex(point)
        m = _checked_metric(metric, point)
        return simplex_program(m, -(m @ point), start).to(x)
    ordered = x.sort(dim=-1, descending=True).values
    k = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
    excess = (ordered.cumsum(-1) - 1.0) / k
    last = (ordered > excess).sum(-1, keepdim=True) - 1
    return (x - excess.gather(-1, last)).clamp_min(0.0)


def project_monotone_cdf(x: Tensor, metric: Optional[Tensor] = None) -> Tensor:
    r"""Nearest point to ``x`` with :math:`0 \le \theta_1 \le \dots \le \theta_K \le 1`.

    Args:
        x: One point ``[K]``, estimates of a CDF at increasing arguments.
        metric: Positive definite matrix :math:`M` ``[K, K]``, such as the inverse covariance of
            ``x``. The default is the Euclidean distance.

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
    m = eye if metric is None else _checked_metric(metric, point)
    cumulative = torch.tril(point.new_ones(k, k + 1))  # theta = cumulative @ increments
    increments = simplex_program(
        cumulative.T @ m @ cumulative,
        -(cumulative.T @ (m @ point)),
        point.new_full((k + 1,), 1.0 / (k + 1)),
    )
    return (cumulative @ increments).to(x)


def _single(x: Tensor) -> Tensor:
    if x.dim() != 1:
        raise ValueError(f"needs one point [K], got {tuple(x.shape)}")
    return to_f64(x)


def _checked_metric(metric: Tensor, point: Tensor) -> Tensor:
    m = to_f64(to_tensor(metric)).to(point.device)
    if m.shape != (len(point), len(point)) or not bool(m.isfinite().all()):
        raise ValueError(f"metric must be a finite [{len(point)}, {len(point)}] matrix")
    return 0.5 * (m + m.T)
