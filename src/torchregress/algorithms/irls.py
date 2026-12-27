"""Iteratively reweighted fits: make any estimator that takes weights robust to outliers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Literal, TypeVar

import torch
from numpy.typing import ArrayLike
from torch import Tensor

from ..losses.robust import barron_rho
from ..losses.student_t import _student_t_rho, _student_t_weight, _validated_nu
from ..utils.numerics import MAD_TO_SIGMA, as_float, as_like, median, to_tensor

__all__ = ["iteratively_reweighted_fit", "robust_weights"]

StateT = TypeVar("StateT")
RobustWeightName = Literal["huber", "pseudo_huber", "tukey", "cauchy", "barron", "student_t"]
WeightFunction = Callable[..., Tensor]

#: Parameters of each family. The first four have 95% efficiency on Gaussian residuals.
_DEFAULTS: dict[str, dict[str, float]] = {
    "huber": {"delta": 1.345},
    "pseudo_huber": {"delta": 1.345},
    "tukey": {"c": 4.685},
    "cauchy": {"c": 2.3849},
    "barron": {"alpha": 0.0, "scale": 1.0},
    "student_t": {"nu": 5.0},
}


def iteratively_reweighted_fit(
    residuals: Callable[[StateT], Tensor],
    refit: Callable[[StateT, Tensor], StateT],
    state: StateT,
    *,
    weight: RobustWeightName | WeightFunction = "huber",
    weight_params: Mapping[str, float] | None = None,
    scale: Literal["mad"] | float | Tensor = "mad",
    precision: Tensor | Callable[[StateT], Tensor] | None = None,
    mask: ArrayLike | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> dict[str, Any]:
    r"""Robust fit by refitting with weights that shrink where the residuals are large.

    With the residuals :math:`r_i` of the current fit, their known precision
    :math:`\Lambda_i` (the inverse variance, or the inverse covariance of several targets) and
    their scale :math:`s`, each iteration computes

    .. math::

        u_i = \frac{1}{s} \sqrt{r_i^\top \Lambda_i r_i}, \qquad
        w_i = \frac{\psi(u_i)}{u_i},

    and refits with precisions :math:`w_i \Lambda_i`. A fixed point minimises
    :math:`\sum_i \rho(u_i)`, :math:`\rho' = \psi`, over the fits that ``refit`` can return.

    A weight that drops to zero (``"tukey"``) needs a start close to the answer: run
    ``"huber"`` first and pass its ``"state"`` on. For many small independent problems, use
    :func:`batched_iteratively_reweighted_fit`.

    Args:
        residuals: Residuals ``[N]``, or ``[N, D]`` for ``D`` targets, of a state: a tensor or
            an array.
        refit: New state from the current one and the precision of the rows, ``w`` times
            ``precision``: ``[N]``, ``[N, D]`` when ``precision`` or ``mask`` is, or
            ``[N, D, D]``.
        state: Start, anything that the two functions understand: coefficients, a fitted
            scikit-learn model, a network.
        weight: A family of :func:`robust_weights`, or your own :math:`\psi(u) / u`.
        weight_params: Parameters of the family.
        scale: ``"mad"``, the median absolute residual times 1.4826: one scale for all targets
            with a ``precision``, one for each without. A number or a tensor ``[D]`` fixes it;
            take 1 when the precisions are right.
        precision: ``[N]``, ``[N, D]`` or ``[N, D, D]``, or a function of the state.
        mask: ``True`` for observed residuals, ``[N]`` or ``[N, D]``.
        max_iter: Largest number of refits.
        tol: Stop once the weights change by less than this, relative to their norm. If the
            numbers do not hold enough digits for that, the fit stops when only rounding moves
            the weights.

    Returns:
        A dict: the fitted ``"state"``, the ``"weights"`` ``[N]`` and ``"scale"`` of the last
        refit, whether it has ``"converged"``, and the number of ``"iterations"``.

    Example:
        >>> import torch
        >>> from torchregress.algorithms import iteratively_reweighted_fit
        >>> _ = torch.manual_seed(0)
        >>> X = torch.randn(100, 2)
        >>> y = X @ torch.tensor([1.0, -2.0]) + 0.1 * torch.randn(100)
        >>> y[:5] += 20.0  # outliers
        >>> def least_squares(beta, w):
        ...     return torch.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
        ...
        >>> fit = iteratively_reweighted_fit(
        ...     lambda beta: y - X @ beta, least_squares, torch.zeros(2)
        ... )
        >>> fit["state"].round(decimals=1)
        tensor([ 1., -2.])

    Reference:
        Holland & Welsch (1977), "Robust regression using iteratively reweighted
        least-squares", Communications in Statistics - Theory and Methods 6, 813-827,
        doi:10.1080/03610927708827533.
    """
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter}")
    mask = None if mask is None else to_tensor(mask)
    weights: Tensor | None = None
    n_refits, converged, change = 0, False, math.inf
    while True:
        r = as_float(residuals(state)).detach()
        if r.dim() not in (1, 2):
            raise ValueError(f"residuals must be [N] or [N, D], got {tuple(r.shape)}")
        known = precision(state) if callable(precision) else precision
        known = None if known is None else as_like(known, r).detach()
        z, seen = _standardize(r, known, mask)
        if not isinstance(scale, str):
            s = as_like(scale, z)
        elif scale != "mad":
            raise ValueError(f"scale must be 'mad', a number or a tensor, got {scale!r}")
        elif known is None:
            s = MAD_TO_SIGMA * median(z.abs(), 0, mask=seen)
        else:
            s = MAD_TO_SIGMA * median(z.abs()[seen])
        u = z / s.clamp_min(torch.finfo(z.dtype).tiny)
        distance = u.abs() if u.dim() == 1 else torch.linalg.vector_norm(u, dim=1)
        rows = seen if seen.dim() == 1 else seen.any(1)
        new = torch.where(rows, robust_weights(distance, weight, weight_params), 0.0)
        if not torch.isfinite(new).all():
            raise ValueError("the residuals of an observed row are not finite")
        if weights is not None:
            last, norm = change, torch.linalg.vector_norm
            change = float(norm(new - weights) / norm(weights))
            # A change this small shrinks by a constant factor in each step, until it is rounding.
            rounding = last <= change <= torch.finfo(r.dtype).eps ** 0.5
            converged = change <= tol or rounding
        if converged or n_refits == max_iter:
            break
        if not (new > 0).any():
            raise ValueError(
                "no row has a positive weight: start closer to the answer, for example from "
                "the state of a fit with weight='huber'"
            )
        weights = new
        state = refit(state, _row_precision(weights, known, None if mask is None else seen))
        n_refits += 1
    return {
        "state": state,
        "weights": weights,
        "scale": s,
        "converged": converged,
        "iterations": n_refits,
    }


def _standardize(r: Tensor, precision: Tensor | None, mask: Tensor | None) -> tuple[Tensor, Tensor]:
    """Residuals in units of their noise, zero where masked, and which are observed."""
    seen = torch.ones_like(r, dtype=torch.bool)
    if mask is not None:
        if mask.dtype != torch.bool or mask.shape not in (r.shape, r.shape[:1]):
            raise ValueError(
                f"mask must be a boolean {tuple(r.shape[:1])} or {tuple(r.shape)}, got "
                f"{mask.dtype} {tuple(mask.shape)}"
            )
        seen = (mask if mask.shape == r.shape else mask.unsqueeze(1)).to(r.device).expand_as(r)
    r = torch.where(seen, r, 0.0)
    if precision is None:
        return r, seen
    if precision.shape == r.shape:
        return r * precision.sqrt(), seen
    if precision.shape == r.shape[:1]:
        return r * precision.sqrt().unsqueeze(1), seen
    if r.dim() == 2 and precision.shape == r.shape + r.shape[1:]:
        if (seen.any(1) != seen.all(1)).any():
            raise ValueError("a precision [N, D, D] needs rows that are observed as a whole")
        return torch.einsum("nij,ni->nj", torch.linalg.cholesky(precision), r), seen
    raise ValueError(
        f"precision must be [N], [N, D] or [N, D, D] for residuals {tuple(r.shape)}, got "
        f"{tuple(precision.shape)}"
    )


def _row_precision(w: Tensor, precision: Tensor | None, seen: Tensor | None) -> Tensor:
    """Robust weights ``[N]`` times the precision, zero where masked."""
    out = w if precision is None else w.reshape(-1, *[1] * (precision.dim() - 1)) * precision
    if seen is None or seen.dim() == 1 or out.dim() == 3:
        return out  # a masked row has w = 0
    return torch.where(seen, out if out.dim() == 2 else out.unsqueeze(1), 0.0)


def robust_weights(
    standardized_residuals: ArrayLike,
    weight: RobustWeightName | WeightFunction = "huber",
    weight_params: Mapping[str, float] | None = None,
) -> Tensor:
    r"""Weights :math:`w = \psi(u) / u` of robust regression for standardised residuals ``u``.

    | ``weight`` | :math:`\psi(u) / u` | Parameters |
    |---|---|---|
    | ``"huber"`` | :math:`\min(1, \delta / |u|)` | ``delta=1.345`` |
    | ``"pseudo_huber"`` | :math:`(1 + u^2 / \delta^2)^{-1/2}` | ``delta=1.345`` |
    | ``"tukey"`` | :math:`(1 - u^2 / c^2)^2` for :math:`|u| \le c`, else 0 | ``c=4.685`` |
    | ``"cauchy"`` | :math:`(1 + u^2 / c^2)^{-1}` | ``c=2.3849`` |
    | ``"barron"`` | :math:`(1 + u^2 / (s^2 (2 - \alpha)))^{\alpha/2 - 1}` | ``alpha=0, scale=1`` |
    | ``"student_t"`` | :math:`(\nu + 1) / (\nu + u^2)` | ``nu=5`` |

    The ``"student_t"`` weights are those of the exact Student-t likelihood. They average to 1
    over :math:`t_\nu` noise, so the inverse of a normal matrix weighted with them is smaller
    than the covariance of the estimate, by a factor :math:`(\nu + 1) / (\nu + 3)`.

    Args:
        standardized_residuals: Residuals divided by their scale, of any shape.
        weight: Name of a row of the table, or a function of ``|u|``.
        weight_params: Parameters of the weight, by name; the others keep their defaults.

    Example:
        >>> import torch
        >>> from torchregress.algorithms import robust_weights
        >>> robust_weights(torch.tensor([0.5, 1.0, 3.0]), "huber", {"delta": 1.0})
        tensor([1.0000, 1.0000, 0.3333])
    """
    u = as_float(standardized_residuals).abs()
    params = _parameters(weight, weight_params)
    if callable(weight):
        w = weight(u, **params)
        if w.shape != u.shape or w.dtype != u.dtype or w.device != u.device:
            raise ValueError(
                f"the weight function must keep shape, dtype and device: {tuple(u.shape)} "
                f"{u.dtype} became {tuple(w.shape)} {w.dtype}"
            )
        return w
    if weight == "huber":
        return params["delta"] / u.clamp_min(params["delta"])
    if weight == "pseudo_huber":
        return torch.rsqrt(1.0 + (u / params["delta"]).square())
    if weight == "tukey":
        return (1.0 - (u / params["c"]).square()).clamp_min(0.0).square()
    if weight == "cauchy":
        return 1.0 / (1.0 + (u / params["c"]).square())
    if weight == "barron":
        alpha, width = params["alpha"], params["scale"]
        if alpha == 2.0:
            return torch.ones_like(u)
        return (1.0 + (u / width).square() / (2.0 - alpha)).pow(alpha / 2.0 - 1.0)
    return _student_t_weight(u.square(), params["nu"])


def _robust_rho(
    u: Tensor,
    weight: RobustWeightName | WeightFunction,
    weight_params: Mapping[str, float] | None,
) -> Tensor:
    """The loss whose derivative is the weight times ``u``; ``w u^2 / 2`` for a function."""
    params = _parameters(weight, weight_params)
    if callable(weight):
        return 0.5 * u.square() * robust_weights(u, weight, params)
    if weight == "huber":
        delta = params["delta"]
        return torch.where(u <= delta, 0.5 * u.square(), delta * (u - 0.5 * delta))
    if weight == "pseudo_huber":
        t = (u / params["delta"]).square()
        return params["delta"] ** 2 * t / (1.0 + (1.0 + t).sqrt())
    if weight == "tukey":
        t = (u / params["c"]).square().clamp_max(1.0)
        return params["c"] ** 2 / 6.0 * t * (3.0 - t * (3.0 - t))
    if weight == "cauchy":
        return 0.5 * params["c"] ** 2 * torch.log1p((u / params["c"]).square())
    if weight == "barron":
        return params["scale"] ** 2 * barron_rho(u, params["alpha"], params["scale"])
    return _student_t_rho(u.square(), params["nu"])


def _parameters(
    weight: RobustWeightName | WeightFunction, given: Mapping[str, float] | None
) -> dict[str, float]:
    """The parameters of a family, checked, with its defaults for those not given."""
    given = dict(given or {})
    if callable(weight):
        return given
    if weight not in _DEFAULTS:
        raise ValueError(f"unknown robust weight {weight!r}: one of {sorted(_DEFAULTS)}")
    unknown = set(given) - set(_DEFAULTS[weight])
    if unknown:
        raise ValueError(
            f"weight={weight!r} takes {sorted(_DEFAULTS[weight])}, got {sorted(unknown)}"
        )
    params = {name: float(value) for name, value in {**_DEFAULTS[weight], **given}.items()}
    for name, value in params.items():
        if name == "nu":
            _validated_nu(value)
        elif name == "alpha":
            if not (math.isfinite(value) and value <= 2.0):
                raise ValueError(f"alpha must be finite and at most 2, got {value}")
        elif not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{name} must be finite and positive, got {value}")
    return params
