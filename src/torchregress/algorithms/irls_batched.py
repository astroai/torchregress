"""Robust fits of many independent small problems at once."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from types import MappingProxyType

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Distribution

from ..distributions.operators import _covariance
from ..losses.student_t import effective_precision, student_t_nll
from ..utils.numerics import as_float, full_precision, read, row_blocks
from .irls import RobustWeightName, WeightFunction, _parameters, _robust_rho, robust_weights
from .normal_equations import solve_normal_equations

__all__ = [
    "BatchedIRLSFitConfig",
    "BatchedIRLSFitResult",
    "BatchedIRLSProblem",
    "BatchedIRLSStep",
    "IRLSRowStatus",
    "batched_iteratively_reweighted_fit",
]

_RUNNING = -1


class IRLSRowStatus(IntEnum):
    """Outcome of a row in :func:`batched_iteratively_reweighted_fit` (``int8`` codes).

    Example:
        >>> from torchregress.algorithms import IRLSRowStatus
        >>> IRLSRowStatus(0).name
        'CONVERGED'
    """

    CONVERGED = 0
    """The full step at the current weights moved every parameter by < ``step_tol`` σ."""
    MAX_ITERATIONS = 1
    """``max_iter`` reached before convergence."""
    STALLED = 2
    """No damping lowered the weighted objective."""
    FAILED = 3
    """Non-finite data, step, weights or objective, a singular solve, or too few
    observations. The outputs of the row are ``NaN``."""
    EMPTY = 4
    """No observation with positive precision. The outputs of the row are ``NaN``."""


@dataclass(frozen=True)
class BatchedIRLSStep:
    """What ``BatchedIRLSProblem.solve`` returns for the ``b`` rows that it was given.

    Attributes:
        theta: ``[b, n]`` parameters after the full (undamped) step.
        standard_errors: ``[b, n]`` errors of the weighted least-squares solve; the convergence
            test divides the step by them. ``inf`` marks a parameter without information.
        failed: Optional ``[b]`` mask of the rows that could not be solved.
        predicted_objective: Optional ``[b]`` value at ``theta`` that the local (Gauss-Newton)
            model predicts for the weighted objective. It lets a row at the float resolution of
            its objective count as converged instead of stalled.
        ridge_used: Optional ``[b]`` mask of the rows whose solve was regularised, reported in
            the result.

    Example:
        >>> import torch
        >>> from torchregress.algorithms import BatchedIRLSStep, solve_normal_equations
        >>> def solve(theta, w, target, rows):  # a constant per row
        ...     sol = solve_normal_equations(w.sum(1)[:, None, None], (w * target).sum(1, True))
        ...     return BatchedIRLSStep(sol.solution, sol.standard_errors)
        ...
        >>> solve(None, torch.ones(3, 4), torch.ones(3, 4), None).theta.shape
        torch.Size([3, 1])
    """

    theta: Tensor
    standard_errors: Tensor
    failed: Tensor | None = None
    predicted_objective: Tensor | None = None
    ridge_used: Tensor | None = None


@dataclass(frozen=True)
class BatchedIRLSProblem:
    """Model and weighted solve of a batch of independent rows.

    :meth:`gauss_newton` builds one from any differentiable model. Write your own ``solve`` for
    linear models, bounds, or a Jacobian that you know in closed form.

    Every function receives ``rows``: ``None`` for the whole batch in order, else the ``int64``
    indices of the rows that it gets, since finished rows drop out. ``weights`` and ``target``
    are working buffers: do not keep or change them. All calls of one iteration share the same
    ``rows`` object, until rows finish, so what you gather per row can be cached on
    ``rows is last_rows``. Any object with these attributes will do.

    Attributes:
        predict: ``predict(theta, rows) -> model`` ``[b, N]``.
        solve: ``solve(theta, weights, target, rows) -> BatchedIRLSStep``: the full step for
            ``min_θ Σ_i w_i (y_i − m_i(θ))² + 2·penalty(θ)``. Entries out of the likelihood have
            zero weight and zero target.
        damped_solve: Optional ``damped_solve(theta, weights, target, rows, damping) -> theta``:
            the step with damping ``[b]``, such as ``N + λ diag N``. A full step then has to
            lower the weighted objective; otherwise ``λ`` grows by factors of 10 until a damped
            step does.
        penalty: Optional ``penalty(theta, rows) -> [b]`` in units of negative log-likelihood,
            such as the ``½ Σ θ²/σ²`` of a Gaussian prior. Its curvature belongs in ``solve``.
        exact_solve: ``solve`` returns the exact minimiser at the given weights. With weights
            that do not depend on the residuals, its first result is final.

    Example:
        >>> import torch
        >>> from torchregress.algorithms import BatchedIRLSProblem
        >>> t = torch.linspace(0, 1, 40)
        >>> decay = BatchedIRLSProblem.gauss_newton(
        ...     lambda theta, rows: theta[:, :1] * torch.exp(-theta[:, 1:] * t)
        ... )
        >>> decay.predict(torch.ones(3, 2), None).shape
        torch.Size([3, 40])
    """

    predict: Callable[[Tensor, Tensor | None], Tensor]
    solve: Callable[[Tensor, Tensor, Tensor, Tensor | None], BatchedIRLSStep]
    damped_solve: Callable[[Tensor, Tensor, Tensor, Tensor | None, Tensor], Tensor] | None = None
    penalty: Callable[[Tensor, Tensor | None], Tensor] | None = None
    exact_solve: bool = False

    @classmethod
    def gauss_newton(
        cls,
        predict: Callable[[Tensor, Tensor | None], Tensor],
        prior: Distribution | None = None,
    ) -> BatchedIRLSProblem:
        r"""Problem of a differentiable model: Gauss-Newton steps with its Jacobian.

        With the Jacobian :math:`J` of the model at :math:`\theta`, the residuals :math:`r`, the
        weights :math:`W` and a prior :math:`\mathcal N(\mu, P^{-1})`, the step solves

        .. math::

            (J^\top W J + P)\, \delta = J^\top W r + P (\mu - \theta),

        and the damped step adds :math:`\lambda` times the diagonal to the matrix on the left
        (Levenberg-Marquardt). The Jacobian takes one forward-mode pass per parameter.

        This inverts a network that maps labels to what is measured: train ``decoder(labels)``
        on the measurements with any loss, then fit the labels of new, noisy rows. Unlike a
        network from the measurements to the labels, the fit uses the noise of each row, and
        is not pulled towards the mean of the training labels.

        Args:
            predict: ``predict(theta, rows)`` ``[b, N]`` from the parameters ``[b, n]``; each
                row may depend on its own parameters only.
            prior: Gaussian prior of the parameters, over an event ``[n]``, common to all rows
                or one for each.

        Example:
            >>> import torch
            >>> from torchregress.algorithms import (
            ...     BatchedIRLSProblem,
            ...     batched_iteratively_reweighted_fit,
            ... )
            >>> _ = torch.manual_seed(0)
            >>> t = torch.linspace(0, 1, 40, dtype=torch.float64)
            >>> def decay(theta, rows):
            ...     return theta[:, :1] * torch.exp(-theta[:, 1:] * t)
            ...
            >>> truth = torch.tensor([[1.0, 2.0], [3.0, 0.5]], dtype=torch.float64)
            >>> y = decay(truth, None) + 0.01 * torch.randn(2, 40, dtype=torch.float64)
            >>> fit = batched_iteratively_reweighted_fit(
            ...     BatchedIRLSProblem.gauss_newton(decay),
            ...     torch.ones_like(truth),
            ...     y,
            ...     torch.full_like(y, 1e4),
            ... )
            >>> fit.theta.round(decimals=1)
            tensor([[1.0000, 2.0000],
                    [3.0000, 0.5000]], dtype=torch.float64)

        Reference:
            Osborne (1991), "Statistical Calibration: A Review", International Statistical
            Review 59, 309-336, doi:10.2307/1403690.
        """
        centre, precision = None, None
        if prior is not None:
            covariance = _covariance(prior) if len(prior.event_shape) == 1 else None
            if covariance is None:
                raise TypeError(
                    "prior must be a Gaussian over the parameters, such as "
                    f"MultivariateNormal(mean, covariance), got {type(prior).__name__}"
                )
            centre, precision = prior.mean, torch.linalg.inv(covariance)

        def offset(theta: Tensor, rows: Tensor | None) -> tuple[Tensor, Tensor]:
            assert centre is not None and precision is not None
            mu, p = centre, precision
            if mu.dim() == 2:
                mu, p = _take(mu, rows), _take(p, rows)
            shift = mu.to(theta) - theta
            return p.to(theta), shift

        def penalty(theta: Tensor, rows: Tensor | None) -> Tensor:
            p, shift = offset(theta, rows)
            return 0.5 * (shift * (p @ shift.unsqueeze(-1)).squeeze(-1)).sum(-1)

        def frozen(theta: Tensor, rows: Tensor | None) -> Tensor:
            with torch.no_grad():
                return predict(theta, rows)

        def system(
            theta: Tensor, weights: Tensor, target: Tensor, rows: Tensor | None
        ) -> tuple[Tensor, Tensor, Tensor]:
            """Normal matrix, right-hand side of the step, and the objective at ``theta``."""

            def along(direction: Tensor) -> tuple[Tensor, Tensor]:
                tangent = direction.expand_as(theta)
                return torch.func.jvp(lambda t: predict(t, rows), (theta,), (tangent,))

            with torch.no_grad():
                model, slopes = torch.func.vmap(along)(torch.eye(theta.shape[1]).to(theta))
            root = weights.sqrt()
            seen = root > 0.0
            r = root * torch.where(seen, target - model[0], 0.0)
            jac = (root * torch.where(seen, slopes, 0.0)).movedim(0, -1)  # [b, N, n]
            normal, rhs = jac.mT @ jac, (jac.mT @ r.unsqueeze(-1)).squeeze(-1)
            objective = r.square().sum(-1)
            if prior is not None:
                p, shift = offset(theta, rows)
                normal = normal + p
                rhs = rhs + (p @ shift.unsqueeze(-1)).squeeze(-1)
                objective = objective + 2.0 * penalty(theta, rows)
            return normal, rhs, objective

        def solve(
            theta: Tensor, weights: Tensor, target: Tensor, rows: Tensor | None
        ) -> BatchedIRLSStep:
            normal, rhs, objective = system(theta, weights, target, rows)
            sol = solve_normal_equations(normal, rhs)
            step = sol.solution
            change = (step * ((normal @ step.unsqueeze(-1)).squeeze(-1) - 2.0 * rhs)).sum(-1)
            return BatchedIRLSStep(
                theta=theta + step,
                standard_errors=sol.standard_errors,
                failed=sol.singular,
                predicted_objective=objective + change,
                ridge_used=sol.ridge_used,
            )

        def damped_solve(
            theta: Tensor, weights: Tensor, target: Tensor, rows: Tensor | None, damping: Tensor
        ) -> Tensor:
            normal, rhs, _ = system(theta, weights, target, rows)
            extra = damping.unsqueeze(-1) * normal.diagonal(dim1=-2, dim2=-1)
            return theta + solve_normal_equations(normal + extra.diag_embed(), rhs).solution

        return cls(frozen, solve, damped_solve, None if prior is None else penalty)


@dataclass(frozen=True)
class BatchedIRLSFitConfig:
    """Settings of :func:`batched_iteratively_reweighted_fit`.

    Attributes:
        weight: Family of :func:`robust_weights`, or a function of the standardised residual.
        weight_params: Its parameters; ``{"nu": math.inf}`` gives the Gaussian likelihood.
        eta: Fractional error ``η`` of the model, added to the variance as ``η² m²`` with the
            model ``m`` of the previous iteration (:func:`effective_precision`).
        max_iter: Largest number of iterations.
        step_tol: A row has converged when its full step changes no parameter by more than this
            many standard errors.
        min_iter: Iterations before a row may converge, when the weights depend on the residuals.
        min_observations: Observations with positive precision that a row needs; ``None`` for
            one more than the number of parameters.
        max_damping: Damped solves per iteration before a row stalls.
        damping_start: First damping ``λ``; divided by 10 after every accepted step.
        damping_min: Smallest ``λ``.

    Example:
        >>> from torchregress.algorithms import BatchedIRLSFitConfig
        >>> BatchedIRLSFitConfig(weight="student_t", weight_params={"nu": 3.0}).max_iter
        50
    """

    weight: RobustWeightName | WeightFunction = "student_t"
    weight_params: Mapping[str, float] = field(default_factory=dict)
    eta: float = 0.0
    max_iter: int = 50
    step_tol: float = 1.0e-3
    min_iter: int = 2
    min_observations: int | None = None
    max_damping: int = 16
    damping_start: float = 1.0e-3
    damping_min: float = 1.0e-12

    def __post_init__(self) -> None:
        if self.max_iter < 1 or self.min_iter < 1 or self.max_damping < 0:
            raise ValueError("max_iter >= 1, min_iter >= 1 and max_damping >= 0 are required")
        if not (math.isfinite(self.step_tol) and self.step_tol > 0.0):
            raise ValueError("step_tol must be finite and positive")
        if not (math.isfinite(self.eta) and self.eta >= 0.0):
            raise ValueError("eta must be finite and >= 0")
        if not (0.0 < self.damping_min <= self.damping_start < math.inf):
            raise ValueError("0 < damping_min <= damping_start < inf is required")
        if self.min_observations is not None and self.min_observations < 1:
            raise ValueError("min_observations must be >= 1 or None")
        object.__setattr__(self, "weight_params", MappingProxyType(dict(self.weight_params)))
        # Validate the family and its parameters once, eagerly.
        robust_weights(torch.zeros(1, dtype=torch.float64), self.weight, self.weight_params)


@dataclass(frozen=True)
class BatchedIRLSFitResult:
    """Result of :func:`batched_iteratively_reweighted_fit`, one row per problem.

    Rows that are ``FAILED`` or ``EMPTY`` hold ``NaN`` in every floating output.

    Attributes:
        theta: ``[B, n]`` parameters.
        standard_errors: ``[B, n]`` errors from the curvature of the objective at ``theta``:
            those of ``problem.solve`` with the weights ``c λ_eff``, where ``c`` is the mean of
            ``ψ'(u)`` over the observations of the row. They hold when the precisions are right.
        model: ``[B, N]`` model at ``theta``.
        weights: ``[B, N]`` weights ``λ_eff ψ(u)/u``, zero for entries out of the likelihood.
        effective_precision: ``[B, N]`` precision ``λ_eff = 1/(1/λ + η² m²)``.
        objective: ``[B]`` Student-t negative log-likelihood, constants included, plus the
            penalty; ``Σ ρ(u)`` plus the penalty for other families.
        penalty: ``[B]`` penalty at ``theta``.
        status: ``[B]`` :class:`IRLSRowStatus` codes, also as the masks ``converged``,
            ``failed`` and ``stalled``.
        iterations: ``[B]`` weighted solves of the row.
        n_observations: ``[B]`` observations with positive precision.
        ridge_used: ``[B]`` rows for which a solve was regularised: some of their parameters
            may not be identified.

    Example:
        >>> import torch
        >>> from torchregress.algorithms import (
        ...     BatchedIRLSProblem,
        ...     batched_iteratively_reweighted_fit,
        ... )
        >>> t = torch.linspace(0, 1, 40, dtype=torch.float64)
        >>> line = BatchedIRLSProblem.gauss_newton(lambda theta, rows: theta * t)
        >>> y = torch.tensor([[1.0], [2.0]], dtype=torch.float64) * t
        >>> fit = batched_iteratively_reweighted_fit(
        ...     line, torch.zeros(2, 1, dtype=torch.float64), y, torch.ones_like(y)
        ... )
        >>> fit.converged, fit.theta.squeeze(1)
        (tensor([True, True]), tensor([1., 2.], dtype=torch.float64))
    """

    theta: Tensor
    standard_errors: Tensor
    model: Tensor
    weights: Tensor
    effective_precision: Tensor
    objective: Tensor
    penalty: Tensor
    status: Tensor
    iterations: Tensor
    n_observations: Tensor
    ridge_used: Tensor

    @property
    def converged(self) -> Tensor:
        return self.status == IRLSRowStatus.CONVERGED

    @property
    def failed(self) -> Tensor:
        return self.status == IRLSRowStatus.FAILED

    @property
    def stalled(self) -> Tensor:
        return self.status == IRLSRowStatus.STALLED


@dataclass(frozen=True)
class _Family:
    weight: RobustWeightName | WeightFunction
    params: Mapping[str, float]
    eta: float
    nu: float | None  # Student-t degrees of freedom, None for other families

    def weights_at(
        self, residual: Tensor, prec_eff: Tensor, unused: Tensor, out: Tensor | None = None
    ) -> Tensor:
        """``λ_eff ψ(u)/u`` given ``λ_eff``, zero where ``unused``.

        Overwrites ``residual`` (a temporary) with ``z² = r² λ_eff``; written into
        ``out`` when given (it must not alias ``residual`` or ``prec_eff``).
        """
        z2 = residual.square_().mul_(prec_eff)
        if self.nu is None:
            weights = robust_weights(z2.sqrt_(), self.weight, self.params).mul_(prec_eff)
            if out is not None:
                weights = out.copy_(weights)
        elif math.isinf(self.nu):
            weights = prec_eff.clone() if out is None else out.copy_(prec_eff)
        else:
            # (λ_eff (ν+1)) / (ν + z²): the operation order of the reference implementation.
            weights = torch.mul(prec_eff, self.nu + 1.0, out=out).div_(z2.add_(self.nu))
        return weights.masked_fill_(unused, 0.0)

    def curvature(self, residual: Tensor, prec_eff: Tensor, use: Tensor) -> Tensor:
        """Mean of ``ψ'(u)`` over the observations of each row, at least 0.1."""
        u, h = (residual.square() * prec_eff).sqrt(), 1e-3
        above, below = (
            (v * robust_weights(v, self.weight, self.params)).masked_fill_(~use, 0.0).sum(-1)
            for v in (u + h, u - h)
        )
        return ((above - below) / (2.0 * h * use.sum(-1).clamp_min(1))).clamp_min(0.1)

    def objective(self, residual: Tensor, prec_eff: Tensor, use: Tensor) -> Tensor:
        if self.nu is not None:
            return student_t_nll(residual, prec_eff, self.nu, mask=use)
        z = (residual.square() * prec_eff).sqrt()
        rho = _robust_rho(z, self.weight, self.params)
        return torch.where(use, rho, torch.zeros_like(rho)).sum(-1)


@full_precision
def batched_iteratively_reweighted_fit(
    problem: BatchedIRLSProblem,
    initial_theta: ArrayLike,
    target: ArrayLike,
    precision: ArrayLike,
    mask: ArrayLike | None = None,
    config: BatchedIRLSFitConfig | None = None,
    *,
    initial_weights: ArrayLike | None = None,
) -> BatchedIRLSFitResult:
    r"""Fit many independent rows under a Student-t or another robust likelihood.

    Row :math:`b` has observations :math:`y_{bi}` with known precisions :math:`\lambda_{bi}`
    and a model :math:`m_b(\theta_b)`. With
    :math:`\lambda^{\mathrm{eff}} = 1 / (1/\lambda + \eta^2 m^2)` and
    :math:`u = (y - m) \sqrt{\lambda^{\mathrm{eff}}}`, each iteration solves

    .. math::

        \theta \leftarrow \arg\min_\theta \sum_i w_i\, (y_i - m_i(\theta))^2
        + 2\, \mathrm{penalty}(\theta), \qquad
        w_i = \lambda^{\mathrm{eff}}_i\, \frac{\psi(u_i)}{u_i},

    through ``problem.solve``, and refreshes the weights. For ``weight="student_t"`` the factor
    is :math:`(\nu + 1) / (\nu + u^2)`, and at :math:`\eta = 0` every accepted step lowers the
    exact Student-t likelihood. Finished rows leave the batch.

    A row has converged when a full step moves no parameter by more than ``step_tol`` standard
    errors; a damped step never counts. Rows with non-finite data or solves, or with too few
    observations, are marked ``FAILED`` and return ``NaN``, never zeros that look like a fit.

    Args:
        problem: Model and weighted solve, from :meth:`BatchedIRLSProblem.gauss_newton` or
            your own.
        initial_theta: ``[B, n]`` starting parameters.
        target: ``[B, N]`` observations.
        precision: ``[B, N]`` known inverse variances; zero takes an entry out of the
            likelihood.
        mask: Optional ``[B, N]``, ``True`` for observed entries. The others may hold anything.
        config: :class:`BatchedIRLSFitConfig`.
        initial_weights: Optional ``[B, N]`` weights to start from, such as those of a similar
            fit. A row whose weights are not usable starts from ``precision``.

    Example:
        >>> import torch
        >>> from torchregress.algorithms import (
        ...     BatchedIRLSProblem,
        ...     BatchedIRLSStep,
        ...     batched_iteratively_reweighted_fit,
        ...     solve_normal_equations,
        ... )
        >>> _ = torch.manual_seed(0)
        >>> t = torch.linspace(0, 1, 40, dtype=torch.float64)
        >>> A = torch.stack([torch.ones_like(t), t], -1)  # three straight lines
        >>> truth = torch.tensor([1.0, 2.0], dtype=torch.float64)
        >>> y = (A @ truth) + 0.05 * torch.randn(3, 40, dtype=torch.float64)
        >>> y[:, 0] += 5.0  # one outlier in each
        >>> def solve(theta, w, target, rows):  # weighted least squares per row
        ...     normal = torch.einsum("bi,ij,ik->bjk", w, A, A)
        ...     sol = solve_normal_equations(normal, (w * target) @ A)
        ...     return BatchedIRLSStep(sol.solution, sol.standard_errors)
        ...
        >>> problem = BatchedIRLSProblem(lambda theta, rows: theta @ A.T, solve)
        >>> start = torch.zeros(3, 2, dtype=torch.float64)
        >>> fit = batched_iteratively_reweighted_fit(
        ...     problem, start, y, torch.full_like(y, 400.0)
        ... )
        >>> fit.theta.round(decimals=1)
        tensor([[1.0000, 2.0000],
                [1.0000, 2.1000],
                [1.0000, 2.0000]], dtype=torch.float64)
    """
    cfg = config or BatchedIRLSFitConfig()
    initial_theta, target, precision = map(as_float, (initial_theta, target, precision))
    mask, initial_weights = read(mask), read(initial_weights)
    _validate(initial_theta, target, precision, mask, initial_weights)
    dtype, device = target.dtype, target.device
    batch, n_par = initial_theta.shape
    family = _family(cfg)
    fixed_weights = family.nu is not None and math.isinf(family.nu) and cfg.eta == 0.0
    one_solve = fixed_weights and problem.exact_solve

    # --- data on the likelihood ------------------------------------------------
    # The controller keeps working copies of the rows still running only (target,
    # precision, unused entries and weights): about 3.1 [b, N] buffers, plus up
    # to 2 temporaries in the weight refresh. The result is re-derived from the
    # caller's tensors in blocks of rows.
    theta = initial_theta.detach().clone()
    use, bad = _likelihood(target, precision, mask)
    invalid = bad.any(-1) | ~torch.isfinite(theta).all(-1)
    del bad
    y_w = torch.where(use, target, 0.0).detach()
    prec_w = torch.where(use, precision, 0.0).detach()
    n_obs = use.sum(-1)
    min_obs = n_par + 1 if cfg.min_observations is None else cfg.min_observations
    status = torch.full((batch,), _RUNNING, dtype=torch.int8, device=device)
    status = torch.where(n_obs == 0, int(IRLSRowStatus.EMPTY), status)
    status = torch.where(
        invalid | ((n_obs > 0) & (n_obs < min_obs)), int(IRLSRowStatus.FAILED), status
    ).to(torch.int8)
    theta = torch.where(torch.isfinite(theta), theta, torch.zeros_like(theta))

    if fixed_weights:
        w_w = prec_w  # never refreshed
    elif initial_weights is not None:
        warm = torch.where(use, initial_weights.to(dtype).detach(), 0.0)
        valid = (torch.isfinite(warm) & (warm >= 0.0) & ((warm > 0.0) == (prec_w > 0.0))).all(-1)
        w_w = torch.where(valid[:, None], warm, prec_w)
        del warm
    else:
        w_w = prec_w.clone()
    unused_w = ~use
    del use

    standard_errors = torch.full((batch, n_par), math.nan, dtype=dtype, device=device)
    iterations = torch.zeros(batch, dtype=torch.int64, device=device)
    ridge_used = torch.zeros(batch, dtype=torch.bool, device=device)
    damping = torch.full((batch,), cfg.damping_start, dtype=dtype, device=device)
    # With a damped solve the decrease test needs q(θ⁰) at the current weights.
    # The weight refresh evaluates the model at the same θ, so it stores q there
    # for the next iteration instead of predicting it again.
    cache_q = problem.damped_solve is not None and not one_solve and not fixed_weights
    q_w: Tensor | None = None
    tiny = torch.finfo(dtype).tiny
    eps = torch.finfo(dtype).eps

    # ``act``: global indices of the working rows (``None``: every row, in order).
    # It changes only when rows finish, so callbacks see the same object across
    # iterations until then.
    act: Tensor | None = None
    for iteration in range(1, cfg.max_iter + 1):
        running = _take(status, act) == _RUNNING
        keep = running.nonzero().squeeze(-1)  # the one host sync
        if keep.numel() == 0:
            break
        if keep.numel() != y_w.shape[0]:
            # Rows finished: shrink the working buffers once (each old buffer is
            # released as soon as its compacted copy exists).
            act = keep if act is None else act[keep]
            y_w = y_w.index_select(0, keep)
            prec_w = prec_w.index_select(0, keep)
            unused_w = unused_w.index_select(0, keep)
            w_w = prec_w if fixed_weights else w_w.index_select(0, keep)
            if q_w is not None:
                q_w = q_w.index_select(0, keep)
        rows = act
        th0 = _take(theta, rows)
        step = problem.solve(th0, w_w, y_w, rows)
        full, se, ok = _checked_step(step, th0)
        if step.ridge_used is not None:
            _put(ridge_used, rows, _take(ridge_used, rows) | step.ridge_used)
        full = torch.where(ok[:, None], full, th0)
        ratio = ((full - th0).abs() / se.clamp_min(tiny)).amax(-1)
        sub_tol = ok & (ratio < cfg.step_tol)
        new = full
        stuck = torch.zeros_like(ok)
        # One exact solve at fixed weights is the minimiser itself: it is taken
        # unconditionally (the start may be infeasible, or lower than any
        # feasible point), never damped.
        if problem.damped_solve is not None and not one_solve:
            new, stuck, sub_tol, lam = _accept_or_damp(
                problem,
                cfg,
                th0,
                full,
                w_w,
                y_w,
                rows,
                ok,
                sub_tol,
                step,
                _take(damping, rows),
                _take(n_obs, rows),
                tiny,
                eps,
                q_w if cache_q and iteration > 1 else None,
            )
            _put(damping, rows, lam)
        if one_solve:
            done = ok & ~stuck
        elif fixed_weights or iteration >= cfg.min_iter:
            done = sub_tol
        else:
            done = torch.zeros_like(ok)
        row_status = torch.full_like(ok, _RUNNING, dtype=torch.int8)
        row_status = torch.where(stuck, int(IRLSRowStatus.STALLED), row_status)
        row_status = torch.where(done, int(IRLSRowStatus.CONVERGED), row_status)
        row_status = torch.where(~ok, int(IRLSRowStatus.FAILED), row_status).to(torch.int8)
        update = ok & ~done & ~stuck
        if not fixed_weights:
            # Rows that finish here never use their weights again (the result
            # recomputes them at the final parameters), so every working row is
            # refreshed in place: no select pass over [b, N].
            model = problem.predict(new, rows)
            _check_model(model, y_w)
            residual = y_w - model
            prec_eff = effective_precision(prec_w, model, family.eta)
            del model
            r2 = residual.square() if cache_q else None
            family.weights_at(residual, prec_eff, unused_w, out=w_w)
            del residual, prec_eff
            # One reduction instead of an isfinite pass: a non-finite weight makes the sum so.
            fresh_ok = torch.isfinite(w_w.sum(-1))
            row_status = torch.where(update & ~fresh_ok, int(IRLSRowStatus.FAILED), row_status).to(
                torch.int8
            )
            if r2 is not None:
                # Bit-identical to _weighted_objective(new) at the fresh weights.
                misfit = r2.mul_(w_w).masked_fill_(~(w_w > 0.0), 0.0)
                q_w = misfit.sum(-1) + 2.0 * _penalty(problem, new, rows)
                del r2, misfit
        _put(theta, rows, new)
        _put(standard_errors, rows, torch.where(ok[:, None], se, _take(standard_errors, rows)))
        _put(iterations, rows, torch.full_like(_take(iterations, rows), iteration))
        _put(status, rows, row_status)

    del y_w, prec_w, unused_w, w_w, q_w
    status = torch.where(status == _RUNNING, int(IRLSRowStatus.MAX_ITERATIONS), status)
    return _result(
        problem,
        family,
        theta,
        standard_errors,
        status.to(torch.int8),
        iterations,
        target,
        precision,
        mask,
        n_obs,
        ridge_used,
    )


def _likelihood(target: Tensor, precision: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor]:
    """Entries on the likelihood, and observed entries with invalid data.

    On the likelihood: observed, finite target and precision, precision > 0.
    Invalid: observed with a non-finite target or precision, or a negative one.
    """
    usable = torch.isfinite(target) & torch.isfinite(precision) & (precision >= 0.0)
    bad = ~usable
    use = usable.logical_and_(precision > 0.0)
    if mask is not None:
        bad.logical_and_(mask)
        use.logical_and_(mask)
    return use, bad


def _family(cfg: BatchedIRLSFitConfig) -> _Family:
    nu = _parameters("student_t", cfg.weight_params)["nu"] if cfg.weight == "student_t" else None
    return _Family(cfg.weight, cfg.weight_params, cfg.eta, nu)


def _take(tensor: Tensor, rows: Tensor | None) -> Tensor:
    return tensor if rows is None else tensor[rows]


def _put(tensor: Tensor, rows: Tensor | None, values: Tensor) -> None:
    if rows is None:
        tensor.copy_(values)
    else:
        tensor[rows] = values


def _validate(
    theta: Tensor,
    target: Tensor,
    precision: Tensor,
    mask: Tensor | None,
    initial_weights: Tensor | None,
) -> None:
    if target.ndim != 2:
        raise ValueError("target must have shape [B, N]")
    if theta.ndim != 2 or theta.shape[0] != target.shape[0] or theta.shape[1] < 1:
        raise ValueError("initial_theta must have shape [B, n] with n >= 1")
    for name, tensor in (("precision", precision), ("initial_weights", initial_weights)):
        if tensor is not None and tensor.shape != target.shape:
            raise ValueError(f"{name} shape {tuple(tensor.shape)} must be {tuple(target.shape)}")
    for name, tensor in (("initial_theta", theta), ("precision", precision)):
        if tensor.dtype != target.dtype or tensor.device != target.device:
            raise ValueError(f"{name} must share dtype and device with target")
    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError("mask must have dtype torch.bool")
        if mask.shape != target.shape or mask.device != target.device:
            raise ValueError("mask must have the shape and device of target")


def _checked_step(step: BatchedIRLSStep, theta0: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    if not isinstance(step, BatchedIRLSStep):
        raise TypeError("problem.solve must return a BatchedIRLSStep")
    if step.theta.shape != theta0.shape or step.standard_errors.shape != theta0.shape:
        raise ValueError(
            f"solve returned theta {tuple(step.theta.shape)} and standard errors "
            f"{tuple(step.standard_errors.shape)}; expected {tuple(theta0.shape)}"
        )
    full = step.theta.detach().to(theta0)
    se = step.standard_errors.detach().to(theta0)
    ok = torch.isfinite(full).all(-1) & (se >= 0.0).all(-1)
    if step.failed is not None:
        if step.failed.shape != theta0.shape[:1] or step.failed.dtype != torch.bool:
            raise ValueError("BatchedIRLSStep.failed must be a boolean [b] tensor")
        ok = ok & ~step.failed
    if step.predicted_objective is not None and step.predicted_objective.shape != theta0.shape[:1]:
        raise ValueError("BatchedIRLSStep.predicted_objective must have shape [b]")
    if step.ridge_used is not None and (
        step.ridge_used.shape != theta0.shape[:1] or step.ridge_used.dtype != torch.bool
    ):
        raise ValueError("BatchedIRLSStep.ridge_used must be a boolean [b] tensor")
    return full, se, ok


def _check_model(model: Tensor, target: Tensor) -> None:
    if model.shape != target.shape:
        raise ValueError(f"predict returned {tuple(model.shape)}; expected {tuple(target.shape)}")


def _penalty(problem: BatchedIRLSProblem, theta: Tensor, rows: Tensor | None) -> Tensor:
    if problem.penalty is None:
        return torch.zeros(theta.shape[0], dtype=theta.dtype, device=theta.device)
    value = problem.penalty(theta, rows)
    if value.shape != theta.shape[:1]:
        raise ValueError(f"penalty returned {tuple(value.shape)}; expected {theta.shape[0]}")
    return value.detach().to(theta)


def _weighted_objective(
    problem: BatchedIRLSProblem, theta: Tensor, weights: Tensor, target: Tensor, rows: Tensor | None
) -> Tensor:
    """``q(θ) = Σ w (y − m(θ))² + 2·penalty(θ)`` at frozen weights."""
    model = problem.predict(theta, rows)
    _check_model(model, target)
    misfit = weights * (target - model).square()
    misfit = torch.where(weights > 0.0, misfit, torch.zeros_like(misfit))
    return misfit.sum(-1) + 2.0 * _penalty(problem, theta, rows)


def _accept_or_damp(
    problem: BatchedIRLSProblem,
    cfg: BatchedIRLSFitConfig,
    th0: Tensor,
    full: Tensor,
    w: Tensor,
    y_a: Tensor,
    rows: Tensor | None,
    ok: Tensor,
    sub_tol: Tensor,
    step: BatchedIRLSStep,
    lam: Tensor,
    n_obs: Tensor,
    tiny: float,
    eps: float,
    q0: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Accept the full step on decrease, else Levenberg--Marquardt damping.

    ``q0`` is the weighted objective at ``th0`` when the caller already has it.
    Returns the new parameters, the stuck rows (no decrease at any damping),
    the convergence flags (full step below ``step_tol``, or stuck at round-off) and
    the updated damping.
    """
    assert problem.damped_solve is not None
    # A full step below the tolerance is taken as it is: it changes the
    # objective at round-off level, where the comparison means nothing.
    accepted = sub_tol.clone()
    pending = ok & ~sub_tol
    if q0 is None:
        q0 = _weighted_objective(problem, th0, w, y_a, rows)
    # q at the full step, on the rows whose step is still to be tested only
    # (q1 is read on stuck rows, a subset of them).
    local = pending.nonzero().squeeze(-1)
    if local.numel() == th0.shape[0]:
        q1 = _weighted_objective(problem, full, w, y_a, rows)
    else:
        q1 = q0.clone()
        if local.numel() > 0:
            sub_rows = local if rows is None else rows[local]
            q1[local] = _weighted_objective(problem, full[local], w[local], y_a[local], sub_rows)
    good = pending & (q1 < q0)
    accepted |= good
    pending &= ~good
    lam = torch.where(good, (lam / 10.0).clamp_min(cfg.damping_min), lam)
    trial_lam = lam.clone()
    new = torch.where(accepted[:, None], full, th0)
    for _ in range(cfg.max_damping):
        local = pending.nonzero().squeeze(-1)
        if local.numel() == 0:
            break
        sub_rows = local if rows is None else rows[local]
        if rows is None and local.numel() == th0.shape[0]:
            sub_rows_arg: Tensor | None = None
        else:
            sub_rows_arg = sub_rows
        trial = problem.damped_solve(
            th0[local], w[local], y_a[local], sub_rows_arg, trial_lam[local]
        )
        if trial.shape != (local.numel(), th0.shape[1]):
            raise ValueError("damped_solve must return [b, n] parameters")
        trial = trial.detach().to(th0)
        finite = torch.isfinite(trial).all(-1)
        safe = torch.where(finite[:, None], trial, th0[local])
        q = _weighted_objective(problem, safe, w[local], y_a[local], sub_rows_arg)
        hit = finite & (q < q0[local])
        new[local] = torch.where(hit[:, None], trial, new[local])
        accepted[local] = hit
        pending[local] = ~hit
        lam[local] = torch.where(
            hit, (trial_lam[local] / 10.0).clamp_min(cfg.damping_min), lam[local]
        )
        trial_lam[local] = torch.where(hit, trial_lam[local], trial_lam[local] * 10.0)
    stuck = ok & ~accepted
    if step.predicted_objective is not None:
        # Along the full step d, φ(t) = q(θ⁰ + t d) has φ'(0) = −2Δ with Δ the
        # decrease the local model predicts; the quadratic through φ(0), φ'(0)
        # and φ(1) allows at most Δ²/(φ(1) − φ(0) + 2Δ). Below the float
        # resolution of q (a sum of n terms: n·ε·|q⁰|) the row is at its optimum
        # to machine precision. A model that predicts an increase (Δ below
        # −floor) or no curvature certifies nothing; at a true optimum Δ is
        # ±round-off, hence the tolerance on its sign. NaN fails both tests.
        predicted = q0 - step.predicted_objective.detach().to(q0)
        curvature = q1 - q0 + 2.0 * predicted
        reachable = torch.where(
            torch.isfinite(curvature) & (curvature > 0.0),
            predicted.square() / curvature.clamp_min(tiny),
            predicted.abs(),
        )
        floor = n_obs.to(q0.dtype) * eps * q0.abs()
        sub_tol = sub_tol | (stuck & (predicted >= -floor) & (reachable <= floor))
    return new, stuck, sub_tol, lam


def _result(
    problem: BatchedIRLSProblem,
    family: _Family,
    theta: Tensor,
    standard_errors: Tensor,
    status: Tensor,
    iterations: Tensor,
    target: Tensor,
    precision: Tensor,
    mask: Tensor | None,
    n_obs: Tensor,
    ridge_used: Tensor,
) -> BatchedIRLSFitResult:
    """Evaluate every row at its final parameters, in blocks of rows."""
    batch = theta.shape[0]
    dtype, device = target.dtype, target.device
    fitted = (status != IRLSRowStatus.FAILED) & (status != IRLSRowStatus.EMPTY)
    theta_safe = torch.where(fitted[:, None], theta, torch.zeros_like(theta))
    model = torch.empty(target.shape, dtype=dtype, device=device)
    weights = torch.empty_like(model)
    prec_out = torch.empty_like(model)
    objective = torch.empty(batch, dtype=dtype, device=device)
    penalty = torch.empty_like(objective)
    model_ok = torch.empty(batch, dtype=torch.bool, device=device)
    blocks = row_blocks(batch, target.shape[1])
    for b in blocks:
        rows = None if len(blocks) == 1 else torch.arange(b.start, b.stop, device=device)
        target_c, precision_c = target[b], precision[b]
        use_c, _ = _likelihood(target_c, precision_c, None if mask is None else mask[b])
        unused_c = ~use_c
        y_c = torch.where(use_c, target_c, 0.0).detach()
        prec_c = torch.where(use_c, precision_c, 0.0).detach()
        model_c = problem.predict(theta_safe[b], rows).detach()
        _check_model(model_c, y_c)
        model[b] = model_c
        # Only the model on the likelihood is checked: values off it (masked or
        # zero-precision entries) are never used, so they may be non-finite.
        model_ok[b] = torch.isfinite(model_c.masked_fill(unused_c, 0.0).sum(-1))
        residual = y_c - model_c
        prec_eff = effective_precision(prec_c, model_c, family.eta)
        if prec_eff is not prec_c:  # η > 0
            prec_eff.masked_fill_(unused_c, 0.0)
        prec_out[b] = prec_eff
        pen = _penalty(problem, theta_safe[b], rows)
        penalty[b] = pen
        objective[b] = family.objective(residual, prec_eff, use_c) + pen
        curvature = None if family.nu == math.inf else family.curvature(residual, prec_eff, use_c)
        family.weights_at(residual, prec_eff, unused_c, out=weights[b])
        del model_c, residual, prec_c, use_c, unused_c
        if curvature is not None and (some := fitted[b].nonzero().squeeze(-1)).numel() > 0:
            # The weights ψ(u)/u of the last solve overstate what the data say: the information
            # of a robust likelihood has ψ'(u) in their place.
            whole = some.numel() == b.stop - b.start
            here, at = (None, rows) if whole else (some, some + b.start)
            prec_eff = _take(prec_eff.mul_(curvature[:, None]), here)
            start = _take(theta_safe[b], here)
            _, se, ok = _checked_step(problem.solve(start, prec_eff, _take(y_c, here), at), start)
            last = _take(standard_errors[b], here)
            _put(standard_errors[b], here, torch.where(ok[:, None], se, last))
        del prec_eff, y_c
    finite = (
        torch.isfinite(objective)
        & model_ok
        & torch.isfinite(weights.sum(-1))
        & torch.isfinite(theta).all(-1)
    )
    status = torch.where(fitted & ~finite, int(IRLSRowStatus.FAILED), status).to(torch.int8)
    drop = ~(fitted & finite)
    nan = math.nan
    return BatchedIRLSFitResult(
        theta=theta.masked_fill_(drop[:, None], nan),
        standard_errors=standard_errors.masked_fill_(drop[:, None], nan),
        model=model.masked_fill_(drop[:, None], nan),
        weights=weights.masked_fill_(drop[:, None], nan),
        effective_precision=prec_out.masked_fill_(drop[:, None], nan),
        objective=objective.masked_fill_(drop, nan),
        penalty=penalty.masked_fill_(drop, nan),
        status=status,
        iterations=iterations,
        n_observations=n_obs,
        ridge_used=ridge_used,
    )
