"""Regression with known errors on the inputs and the targets."""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional, cast

import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MultivariateNormal,
    Normal,
)
from torch.linalg import solve_triangular

from ..distributions._special import _lower_factor
from ..distributions._support import is_a
from ..distributions.operators import _root
from ..distributions.propagation import _jacobian
from ..utils.reduction import effective_weights
from ..utils.validation import match_shape
from .base import BaseLoss

__all__ = ["OrthogonalDistanceRegressionLoss"]

_DENSE = (MultivariateNormal, LowRankMultivariateNormal)


def _columns(values: Tensor, x: Tensor) -> Tensor:
    """``values [N]`` or ``[N, M]`` as ``[N, M]``, for rows ``x [N, D]``."""
    return values.unsqueeze(-1) if values.dim() == x.dim() - 1 else values


def _ridge(design: Tensor, target: Tensor) -> Tensor:
    """The ``s [..., D, 1]`` that minimizes ``|s|^2 + |design s - target|^2``, for ``design
    [..., M, D]``, by a QR of its smaller side: the normal equations would square its condition
    number."""
    m, d = design.shape[-2:]
    rows = design if m <= d else torch.cat([design, target], dim=-1).mT
    eye = torch.eye(rows.shape[-2], dtype=rows.dtype, device=rows.device)
    root = _lower_factor(torch.cat([rows, eye.expand(*rows.shape[:-1], -1)], dim=-1))
    if m > d:
        return solve_triangular(root[..., :d, :d].mT, root[..., d:, :d].mT, upper=True)
    dual = solve_triangular(root.mT, solve_triangular(root, target, upper=False), upper=True)
    return design.mT @ dual


class OrthogonalDistanceRegressionLoss(BaseLoss):
    r"""Distance from each observation to the closest point of the curve :math:`y = f(x)`.

    With both coordinates uncertain, the residual is measured along the direction that the
    errors allow, not along :math:`y` alone:

    .. math::

        \ell = \min_{\xi} \;
            (x - \xi)^\top \Sigma_x^{-1} (x - \xi)
            + \sum_k \frac{\bigl(y_k - f_k(\xi)\bigr)^2}{\sigma_{y,k}^2} .

    ``n_steps`` Gauss-Newton steps find :math:`\xi`, starting from :math:`x`; one is exact
    when :math:`f` is linear. The gradient holds :math:`\xi` fixed, which is exact at the
    minimum. A row that the steps do not improve keeps :math:`\xi = x`.

    This is the likelihood of :math:`f` with every true input fitted along with it: use it for a
    line, or a curve with few parameters. A flexible network can bend to pass near every point
    and end up further from the truth than with the errors ignored; use
    :func:`~torchregress.algorithms.simex` for one.

    Args:
        model: The function :math:`f`, a network from ``[N, D]`` to ``[N]`` or ``[N, M]``.
        n_steps: Gauss-Newton steps, each one Jacobian of ``model``.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is the observed input with its error: ``Normal`` of batch shape ``[N, D]``
        or ``MultivariateNormal`` over ``D`` features. ``target`` is the observed target with
        its error: ``Normal`` of batch shape ``[N]`` or ``[N, M]``. ``mask`` has the shape of
        the target or of the rows, ``weights`` is ``[N]``. The loss is one value per row.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.losses import OrthogonalDistanceRegressionLoss
        >>> loss_fn = OrthogonalDistanceRegressionLoss(lambda x: 2 * x)
        >>> x, y = Normal(torch.zeros(1, 1), 1.0), Normal(torch.tensor([3.0]), 1.0)
        >>> loss_fn(x, y)  # (y - 2 x)^2 / (sigma_y^2 + 2^2 sigma_x^2)
        tensor(1.8000)

    Reference:
        Boggs, Byrd & Schnabel (1987), "A Stable and Efficient Algorithm for Nonlinear
        Orthogonal Distance Regression", SIAM Journal on Scientific and Statistical Computing
        8, 1052-1078.
    """

    def __init__(
        self, model: Callable[[Tensor], Tensor], *, n_steps: int = 3, reduction: str = "mean"
    ) -> None:
        super().__init__(reduction)
        if n_steps < 1:
            raise ValueError(f"n_steps must be at least 1, got {n_steps}")
        self.model = model
        self.n_steps = int(n_steps)

    def forward(  # type: ignore[override]
        self,
        y_pred: Distribution,
        target: Distribution,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        base = y_pred.base_dist if is_a(y_pred, Independent) else y_pred
        if not is_a(base, Normal, *_DENSE) or not is_a(target, Normal):
            raise TypeError(
                "pass the observed input as Normal(x, sigma_x) or MultivariateNormal(x, cov) and "
                "the observed target as Normal(y, sigma_y)"
            )
        if is_a(base, Normal) and len(base.batch_shape) == 1 and not y_pred.event_shape:
            loc, scale = base.loc.unsqueeze(-1), base.scale.unsqueeze(-1)  # one feature
            y_pred = Normal(loc, scale, validate_args=False)
        x, dense = y_pred.mean, isinstance(y_pred, _DENSE)
        root = cast(Tensor, _root(y_pred)) if dense else y_pred.stddev  # of Sigma_x
        y, precision = _columns(target.loc, x), _columns(1.0 / target.scale, x)
        observed = None
        if mask is not None:
            observed = effective_weights(y, mask) > 0
            y, precision = torch.where(observed, y, 0.0), torch.where(observed, precision, 0.0)

        def model(xi: Tensor) -> Tensor:
            return match_shape(_columns(self.model(xi), x), y.shape)

        def input_at(shift: Tensor) -> Tensor:  # shift = Sigma_x^(-1/2) (xi - x)
            return x + ((root @ shift.unsqueeze(-1)).squeeze(-1) if dense else root * shift)

        def distance(shift: Tensor) -> Tensor:
            misfit = precision * (y - model(input_at(shift)))
            return shift.square().sum(-1) + misfit.square().sum(-1)

        with torch.no_grad():
            start = shift = x.new_zeros(*x.shape[:-1], root.shape[-1])
            for _ in range(self.n_steps):
                out, jacobian = _jacobian(model, input_at(shift))
                slope = jacobian @ root if dense else jacobian * root.unsqueeze(-2)
                slope = precision.unsqueeze(-1) * slope
                misfit = (precision * (y - out)).unsqueeze(-1) + slope @ shift.unsqueeze(-1)
                shift = _ridge(slope, misfit).squeeze(-1)
            closer = distance(shift) <= distance(start)
            shift = torch.where(closer.unsqueeze(-1), shift, start)
        return self._reduce(
            distance(shift), None if observed is None else observed.any(-1), weights
        )
