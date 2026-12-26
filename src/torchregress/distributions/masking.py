"""Log density of the observed part of a target (exact marginals under masks)."""

from __future__ import annotations

import math
from typing import Any, Optional, cast

import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Transform,
    TransformedDistribution,
)

from ..utils.numerics import as_like, traced
from ..utils.validation import match_shape
from ._special import _low_rank_terms, _observed_terms
from ._support import (
    Density,
    _back,
    _endless,
    _masses,
    atoms,
    density,
    elementwise,
    invert,
    is_a,
    pooled,
    stacked,
    support_point,
    within,
)
from .empirical import Empirical
from .operators import Mixture
from .pytree import _reference_tensor

__all__ = ["match_target", "observed_log_prob"]

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def match_target(dist: Distribution, target: Any) -> Tensor:
    """``target`` in the dtype, on the device and in the shape that ``dist`` scores.

    The shape is ``dist.batch_shape + dist.event_shape``. A trailing singleton axis is added
    or dropped when that is the only difference (see
    :func:`~torchregress.utils.validation.match_shape`), and a single parameter set (batch of
    one) scores targets of any batch shape.
    """
    ref = dist.samples if isinstance(dist, Empirical) else _reference_tensor(dist)
    target = as_like(target, ref)
    try:
        return match_shape(target, dist.batch_shape + dist.event_shape)
    except ValueError:
        event = target.shape[target.dim() - len(dist.event_shape) :]
        if math.prod(dist.batch_shape) == 1 and event == dist.event_shape:
            return target  # one parameter set scored on many targets (log_prob broadcasts)
        raise


def fill_masked(dist: Distribution, target: Tensor, mask: Tensor) -> Tensor:
    """``target`` with its masked entries replaced by a point of the support.

    Masked entries may hold NaN placeholders. Zeroing their score is not enough: the
    gradient of a NaN score is NaN even when it is multiplied by 0.
    """
    fill = support_point(dist, target)
    if fill.dim():
        fill = fill.reshape(fill.shape + (1,) * (target.dim() - fill.dim()))
    return torch.where(mask, target, fill)


def decoupled(factor: Tensor, diag: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """``W`` and ``d`` of a covariance ``W W^T + diag(d)`` in which each missing target is
    independent of the others, with variance 1: without a residual it adds nothing."""
    return factor * mask.unsqueeze(-1), torch.where(mask, diag, 1.0)


def _observed_gaussian(
    dist: MultivariateNormal | LowRankMultivariateNormal, target: Tensor, mask: Tensor
) -> Tensor:
    """Log density of the exact marginal of the observed dimensions of a Gaussian."""
    resid = torch.where(mask, target - dist.loc, 0.0)
    if isinstance(dist, LowRankMultivariateNormal):
        factor, diag = decoupled(dist.cov_factor, dist.cov_diag, mask)
        quad, half_log_det = _low_rank_terms(factor, diag, resid)
    else:
        quad, half_log_det = _observed_terms(dist.scale_tril, resid, mask)
    return (-mask.sum(-1)).to(quad.dtype) * _HALF_LOG_2PI - 0.5 * quad - half_log_det


def observed_log_prob(
    dist: Distribution, target: Tensor, mask: Optional[Tensor] = None, *, strict: bool = True
) -> tuple[Tensor, Optional[Tensor]]:
    """Log density of the observed entries of ``target``.

    Args:
        dist: Predictive distribution; ``target`` matches its
            ``batch_shape + event_shape`` (see :func:`match_target`).
        target: Observations.
        mask: Optional boolean mask of the shape of ``target`` (``True`` =
            observed), or of ``dist.batch_shape``.
        strict: Raise ``ValueError`` for a target outside the support, as a loss must;
            otherwise its log density is minus infinity.

    Returns:
        ``(log_prob, mask)``: ``log_prob`` has shape ``dist.batch_shape``. For a
        scalar event the mask is returned unchanged and masked entries are left
        for the reduction to zero-fill. For a vector event, a partially observed
        row is scored by its exact marginal (independent dimensions, Gaussians,
        mixtures of those, :class:`StudentTMixture`, joint predictives with
        ``exact_marginals``, and any of these after transforms of one target at a
        time) and the returned mask marks rows with at least one observed entry.
        Other vector-event types raise ``ValueError`` on a partially observed row.
    """
    target = match_target(dist, target)
    if mask is None:
        return _checked(dist, density(dist, target), strict), None
    mask = mask.to(dtype=torch.bool, device=target.device)
    n_event = len(dist.event_shape)
    if n_event == 0:
        mask = match_shape(mask, target.shape) if mask.dim() >= target.dim() else mask
    if n_event == 0 or mask.dim() == len(dist.batch_shape):
        entries = mask.reshape(mask.shape + (1,) * (target.dim() - mask.dim()))
        return _checked(dist, density(dist, fill_masked(dist, target, entries)), strict), mask
    if mask.shape != target.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match target {tuple(target.shape)} "
            f"or the batch shape {tuple(dist.batch_shape)}"
        )
    if n_event != 1:
        raise ValueError("partial masks are supported for vector events only")
    row = mask.any(-1)
    target = fill_masked(dist, target, mask)
    if not traced() and bool((row == mask.all(-1)).all()):  # only whole rows are missing
        return _checked(dist, density(dist, target), strict), row
    return _checked(dist, _observed(dist, target, mask), strict), row


def _checked(dist: Distribution, found: Density, strict: bool) -> Tensor:
    """The log density, with every target in the support if ``strict``."""
    lp, inside = found
    if inside is None:
        return lp
    if strict and not traced() and not bool(inside.all()):
        while is_a(dist, Independent):
            dist = dist.base_dist
        raise ValueError(
            f"{int((~inside).sum())} of {inside.numel()} rows have a target outside the support "
            f"of {type(dist).__name__}, where its density is zero"
        )
    return within(lp, inside)


def exact_marginals(dist: Distribution) -> bool:
    """Whether :func:`observed_log_prob` can integrate out some targets of a row."""
    if getattr(dist, "exact_marginals", False):  # it takes mask= itself
        return True
    if is_a(dist, Independent):
        return dist.reinterpreted_batch_ndims == 1
    if is_a(dist, MultivariateNormal, LowRankMultivariateNormal):
        return True
    if is_a(dist, MixtureSameFamily):
        return exact_marginals(dist.component_distribution)
    if isinstance(dist, Mixture):
        return all(exact_marginals(c) for c in dist.components)
    if is_a(dist, TransformedDistribution):
        return elementwise(dist) is not None and exact_marginals(dist.base_dist)
    return False


def _observed(dist: Any, target: Tensor, mask: Tensor) -> Density:
    """:func:`~._support.density` of the observed entries of ``target [*S, *batch, D]``, whose
    masked entries hold any point of the support. ``mask`` is ``[*batch, D]``."""
    if not exact_marginals(dist):
        raise ValueError(
            f"{type(dist).__name__} has no exact marginal for partially observed rows; "
            "mask whole rows or use a type with one (Independent, MultivariateNormal, "
            "LowRankMultivariateNormal, StudentTMixture, mixtures of those)"
        )
    if getattr(dist, "exact_marginals", False):
        if hasattr(dist, "_density"):
            return dist._density(target, mask)
        return dist.log_prob(target, mask=mask), None
    if is_a(dist, Independent):
        lp, inside = density(dist.base_dist, target)
        inside = None if inside is None else (inside | ~mask).all(-1)
        return torch.where(mask, lp, 0.0).sum(-1), inside
    if is_a(dist, MultivariateNormal, LowRankMultivariateNormal):
        return _observed_gaussian(dist, target, mask), None
    if is_a(dist, MixtureSameFamily):
        lp, inside = _observed(
            dist.component_distribution, target.unsqueeze(-2), mask.unsqueeze(-2)
        )
        log_w = torch.log_softmax(cast(Tensor, dist.mixture_distribution.logits), dim=-1)
        return pooled(log_w + lp, inside, -1)
    if isinstance(dist, Mixture):
        lp, inside = stacked([_observed(c, target, mask) for c in dist.components])
        return pooled(dist.logits + lp, inside, -1)
    maps = cast(list[Transform], elementwise(dist))
    log_jacobian, ok = torch.zeros_like(target), torch.ones_like(mask)
    mass, same = target, torch.zeros_like(mask)
    if atoms(dist):
        start = _endless(*_back(maps, target))
        mass, on, same = _masses(dist, target, start)
        mass = torch.where(on, mass, start)
    for t in reversed(maps):
        target, before, side = invert(t, target)
        ok = ok if side is None else ok & (side == 0)
        log_jacobian = log_jacobian + t.log_abs_det_jacobian(before, target)
        target = before
    lp, inside = _observed(dist.base_dist, torch.where(same, mass, target), mask)
    ok = (ok | same | ~mask).all(-1)
    lp = lp - torch.where(mask & ~same, log_jacobian, 0.0).sum(-1)
    return lp, ok if inside is None else ok & inside
