r"""Student-t likelihood of residuals with known precisions.

Used by the ``"student_t"`` weights of :func:`torchregress.algorithms.robust_weights` and by
:func:`torchregress.algorithms.batched_iteratively_reweighted_fit`. To train a network on a
Student-t likelihood, score the distribution: ``nll(StudentT(df, y_pred, scale), y)``.

References:
    Lange, Little, & Taylor (1989): "Robust statistical modeling using the
    t distribution." JASA 84(408): 881-896.
    Huber (1964): "Robust estimation of a location parameter." Ann. Math.
    Statist. 35(1): 73-101.
"""

import math

import torch
from torch import Tensor

from ..utils.numerics import full_precision, traced

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _validated_nu(nu: float) -> float:
    value = float(nu)
    if math.isnan(value) or value <= 0.0:
        raise ValueError(f"nu must be > 0 (math.inf for the Gaussian), got {nu}")
    return value


#: Above this ``ν`` the log normaliser uses its asymptotic series: the difference
#: of two ``lgamma`` values cancels catastrophically (``3e-14`` absolute at
#: ``ν = 100``, ``1e-6`` at ``1e9``, ``O(1)`` at ``1e15``), while the series is
#: within ``2e-15`` of mpmath from ``ν = 100`` up.
_LOG_NORM_SERIES_NU = 100.0


def _student_t_log_norm(nu: float) -> float:
    """``log Γ(ν/2) − log Γ((ν+1)/2) + ½ log(νπ)`` for finite ``ν``.

    For large ``ν`` this is ``½ log 2π + 1/(4ν) − 1/(24ν³) + 1/(20ν⁵) + O(ν⁻⁷)``,
    which tends to the Gaussian constant of the ``ν = ∞`` branch.
    """
    if nu >= _LOG_NORM_SERIES_NU:
        inv = 1.0 / nu  # Horner form: no overflow of ν⁵ for huge ν
        return _HALF_LOG_2PI + inv * (0.25 + inv * inv * (-1.0 / 24.0 + inv * inv / 20.0))
    return math.lgamma(0.5 * nu) - math.lgamma(0.5 * (nu + 1.0)) + 0.5 * math.log(nu * math.pi)


def _student_t_terms(residual: Tensor, precision: Tensor, nu: float) -> Tensor:
    """Elementwise ``t_ν(0, 1/precision)`` NLL (unmasked; ``ν = ∞`` is Gaussian)."""
    z2 = residual.square() * precision
    if math.isinf(nu):
        return 0.5 * z2 - 0.5 * torch.log(precision) + _HALF_LOG_2PI
    return _student_t_log_norm(nu) - 0.5 * torch.log(precision) + _student_t_rho(z2, nu)


def _student_t_weight(z2: Tensor, nu: float) -> Tensor:
    """IRLS multiplier ``ψ(z)/z = (ν+1)/(ν+z²)`` of the ``t_ν`` NLL; 1 at ``ν = ∞``."""
    if math.isinf(nu):
        return torch.ones_like(z2)
    return (nu + 1.0) / (nu + z2)


def _student_t_rho(z2: Tensor, nu: float) -> Tensor:
    """Data part ``ρ(z) = ½(ν+1) log(1 + z²/ν)`` of the ``t_ν`` NLL; ``½z²`` at ``ν = ∞``."""
    if math.isinf(nu):
        return 0.5 * z2
    return 0.5 * (nu + 1.0) * torch.log1p(z2 / nu)


@full_precision
def student_t_nll(
    residual: Tensor,
    precision: Tensor,
    nu: float,
    *,
    mask: Tensor | None = None,
    dim: int | tuple[int, ...] | None = -1,
) -> Tensor:
    r"""Negative log-likelihood of a Student-t, with a known precision for each value.

    Each element is scored under ``t_ν(0, σ²)`` with scale ``σ = precision^{-1/2}``:

    .. math::

        -\log p(r \mid \nu, \lambda) = \log\Gamma(\tfrac{\nu}{2})
        - \log\Gamma(\tfrac{\nu+1}{2}) + \tfrac12\log(\nu\pi)
        - \tfrac12\log\lambda + \tfrac{\nu+1}{2}\log\!\left(1 + \frac{\lambda r^2}{\nu}\right),

    and ``nu = math.inf`` gives the Gaussian ``½λr² − ½log λ + ½log 2π``. The
    scale is ``σ`` itself (not ``σ√((ν−2)/ν)``), so the IRLS weight of this NLL is
    ``λ(ν+1)/(ν + λr²)`` and any ``ν > 0`` is valid.

    Args:
        residual: Residuals ``r`` (any shape).
        precision: Precisions ``λ = 1/σ²``, broadcastable to ``residual``.
            ``λ = 0`` on an unmasked element gives ``+inf``; non-finite inputs
            propagate (fail closed). Use ``mask`` to drop observations.
        nu: Degrees of freedom ``ν > 0``, or ``math.inf``.
        mask: Optional boolean mask (``True`` = observed), broadcastable to
            ``residual``. Masked elements contribute exactly zero, whatever
            their residual or precision (``NaN`` included).
        dim: Dimension(s) summed over (default ``-1``: one NLL per row of a
            ``[B, N]`` batch). ``None`` returns the elementwise NLL.

    Returns:
        The NLL summed over ``dim`` (or elementwise for ``dim=None``).

    Examples:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> from torchregress.losses import student_t_nll
        >>> student_t_nll(
        ...     torch.zeros(4, 2), torch.ones(4, 2), nu=5.0
        ... ).shape  # one value per row
        torch.Size([4])
    """
    nu = _validated_nu(nu)
    residual, precision = torch.broadcast_tensors(residual, precision)
    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError("mask must have dtype torch.bool")
        mask = torch.broadcast_to(mask.to(residual.device), residual.shape)
        residual = torch.where(mask, residual, torch.zeros_like(residual))
        precision = torch.where(mask, precision, torch.ones_like(precision))
    terms = _student_t_terms(residual, precision, nu)
    if mask is not None:
        terms = torch.where(mask, terms, torch.zeros_like(terms))
    return terms if dim is None else terms.sum(dim=dim)


def effective_precision(precision: Tensor, model: Tensor, eta: float | Tensor) -> Tensor:
    r"""Precision of data with a known error and one proportional to the model.

    .. math::

        \lambda_{\mathrm{eff}} = \frac{1}{1/\lambda + \eta^2 m^2}
        = \frac{\lambda}{1 + \eta^2 m^2 \lambda},

    The error proportional to the model ``m`` is a fraction ``η`` of it, for an imperfect
    template or calibration. Zero precision (no
    information) stays zero for a finite model; non-finite model values
    propagate (fail closed). For ``eta == 0`` (a Python number) ``precision``
    itself is returned, not a copy.

    A float ``eta`` is checked on the host at no cost. A tensor ``eta`` is
    checked with one reduction read back to the host: a device
    synchronisation on every call when it lives on an accelerator, so a loop
    that passes a per-row tensor pays it at each iteration. A float ``eta``
    (one value for every row) avoids it.

    Args:
        precision: Known precisions ``λ ≥ 0``.
        model: Model values ``m`` (broadcastable to ``precision``), usually frozen
            at the previous iterate of an IRLS fit.
        eta: Fractional model error ``η ≥ 0``: a float, or a tensor broadcastable
            to ``precision`` (e.g. one value per row, ``[B, 1]``) whose entries
            are all finite and non-negative.

    Raises:
        ValueError: ``eta`` is negative or non-finite, or a tensor ``eta`` does
            not broadcast to the shape of ``precision``.

    Examples:
        >>> import torch
        >>> _ = torch.manual_seed(0)
        >>> from torchregress.losses import effective_precision
        >>> effective_precision(torch.tensor([4.0]), torch.tensor([1.0]), eta=0.5)
        tensor([2.])
    """
    if isinstance(eta, Tensor):
        eta = eta.to(dtype=precision.dtype, device=precision.device)
        try:
            fits = torch.broadcast_shapes(eta.shape, precision.shape) == precision.shape
        except RuntimeError:
            fits = False
        if not fits:
            raise ValueError(
                f"eta shape {tuple(eta.shape)} must broadcast to precision shape "
                f"{tuple(precision.shape)}"
            )
        if not traced() and not bool((torch.isfinite(eta) & (eta >= 0.0)).all()):
            raise ValueError("eta must be finite and >= 0")
        eta2 = eta.square()
    else:
        value = float(eta)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"eta must be finite and >= 0, got {eta!r}")
        if value == 0.0:
            return precision
        eta2 = value * value
    m2 = model.to(precision.dtype).square()
    return precision / (1.0 + eta2 * m2 * precision)
