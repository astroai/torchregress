"""The one reduction of losses and metrics: masks, weights and mean / sum / none."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .numerics import as_like, to_tensor


def _check_rows(t: Tensor, values: Tensor, name: str) -> None:
    """Refuse ``t`` if its leading axes are not those of ``values``. An axis of size one stands
    for all rows only where ``t`` has no more axes than ``values``: ``[1, N]`` is no ``[N]``."""
    one = 1 if t.dim() <= values.dim() else None
    if any(m not in (n, one) for m, n in zip(t.shape, values.shape)):
        raise ValueError(
            f"{name} shape {tuple(t.shape)} does not fit values of shape {tuple(values.shape)}"
        )


def align(t: Any, values: Tensor, name: str) -> Tensor:
    """``t`` as a tensor of the shape of ``values``, aligned on the leading axes.

    ``[N]`` applies to every column of ``[N, D]``. Trailing axes that ``values`` does not
    have are collapsed: a mask holds where all its entries do, weights are averaged.
    """
    t = to_tensor(t, device=values.device)
    _check_rows(t, values, name)
    if t.dim() > values.dim():
        t = t.flatten(values.dim())
        t = t.all(-1) if t.dtype == torch.bool else t.mean(-1)
    return t.reshape(t.shape + (1,) * (values.dim() - t.dim())).expand(values.shape)


def effective_weights(values: Tensor, mask: Any = None, weights: Any = None) -> Tensor:
    """Weight of each entry of ``values``: ``weights`` (default 1), or 0 where ``mask`` is false."""
    eff = torch.ones_like(values)
    if weights is not None:
        eff = align(as_like(weights, values), values, "weights")
    if mask is not None:
        eff = torch.where(align(to_tensor(mask, torch.bool), values, "mask"), eff, 0.0)
    return eff


def by_row(rows: Tensor, mask: Any, weights: Any) -> tuple[Tensor | None, Tensor | None]:
    """``mask`` and ``weights`` for ``rows``, one value per row of targets: a row counts if one of
    its targets is observed, and its weight is the mean of those of its observed targets."""
    axes = rows.dim()
    mask = None if mask is None else to_tensor(mask, torch.bool, rows.device)
    weights = None if weights is None else as_like(weights, rows)
    if weights is not None and weights.dim() > axes:
        _check_rows(weights, rows, "weights")
        if mask is not None and mask.dim() == weights.dim() and weights.shape[axes:].numel() == 1:
            weights = weights.expand(weights.shape[:axes] + mask.shape[axes:])  # one per row
        total, count = (effective_weights(weights, mask, w) for w in (weights, None))
        weights = total.flatten(axes).sum(-1) / count.flatten(axes).sum(-1).clamp_min(1.0)
    if mask is not None and mask.dim() > axes:
        _check_rows(mask, rows, "mask")
        mask = mask.flatten(axes).any(-1)
    return mask, weights


def reduce_values(
    values: Tensor,
    mask: Any = None,
    weights: Any = None,
    reduction: str = "mean",
    nothing: float = 0.0,
) -> Tensor:
    r"""Reduce per-entry values :math:`\ell_i` with weights :math:`w_i` (0 where masked).

    ``"none"`` returns :math:`w_i \ell_i`, ``"sum"`` returns :math:`\sum_i w_i \ell_i` and
    ``"mean"`` returns :math:`\sum_i w_i \ell_i / \sum_i w_i`, or ``nothing`` if no entry counts.
    Entries of zero weight never contribute, whatever their value.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")
    if mask is None and weights is None:
        if reduction == "none":
            return values
        if reduction == "mean" and values.numel():
            return values.mean()
        return values.sum() + (nothing if reduction == "mean" else 0.0)
    eff = effective_weights(values, mask, weights)
    weighted = torch.where(eff != 0, values, 0.0) * eff
    if reduction == "none":
        return weighted
    if reduction == "sum":
        return weighted.sum()
    total = eff.sum()
    return torch.where(total > 0, weighted.sum() / torch.where(total > 0, total, 1.0), nothing)
