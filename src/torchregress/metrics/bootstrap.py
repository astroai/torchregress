"""Bootstrap intervals of any statistic of grouped rows."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor

__all__ = ["block_bootstrap_ci"]


def block_bootstrap_ci(
    statistic: Callable[[Tensor], Any],
    blocks: ArrayLike,
    /,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Tensor]:
    r"""Confidence interval of any statistic of the rows, from the block bootstrap.

    Each draw takes :math:`B` of the :math:`B` blocks with replacement, and all rows of each. Rows
    of one block (a subject, a field, a day) stay together, so the interval accounts for their
    dependence. With one row per block it is the plain bootstrap.

    Args:
        statistic: ``statistic(rows)`` returns the statistic on these rows, a number or a vector.
            ``rows`` are integer positions, which index tensors and NumPy arrays.
        blocks: ``[N]`` labels, numbers or strings.
        n_boot: Number of draws.
        alpha: The interval holds the central ``1 - alpha`` of the draws.
        seed: The same seed gives the same draws, for a paired comparison.

    Returns:
        ``value`` on all rows, ``lower``, ``upper`` and the standard error ``se``, each in the
        shape of the statistic, ``n_finite``, the number of draws behind them (those where the
        statistic is a number: a subset may be empty), and ``n_blocks``.

    Example:
        >>> import torch
        >>> from torchregress.metrics import block_bootstrap_ci
        >>> _ = torch.manual_seed(0)
        >>> subject = torch.arange(20).repeat_interleave(10)  # 10 rows for each
        >>> x = torch.randn(20)[subject]
        >>> out = block_bootstrap_ci(lambda rows: x[rows].mean(), subject)
        >>> alone = block_bootstrap_ci(lambda rows: x[rows].mean(), range(200))
        >>> bool(out["se"] > 2 * alone["se"])  # they are 20 values, not 200
        True
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if n_boot < 2:
        raise ValueError(f"n_boot must be at least 2, got {n_boot}")
    labels = blocks.cpu().numpy() if isinstance(blocks, Tensor) else np.asarray(blocks)
    if not labels.size:
        raise ValueError("blocks must not be empty")
    _, ids, sizes = np.unique(labels.reshape(-1), return_inverse=True, return_counts=True)
    order, size = torch.as_tensor(np.argsort(ids, kind="stable")), torch.as_tensor(sizes)
    start = size.cumsum(0) - size

    def of(rows: Tensor) -> Tensor:
        return torch.as_tensor(statistic(rows)).detach().to("cpu", torch.float64)

    def draw(picked: Tensor) -> Tensor:
        """The rows of these blocks, one block after the other."""
        n = size[picked]
        offset = (start[picked] - (n.cumsum(0) - n)).repeat_interleave(n)
        return order[offset + torch.arange(len(offset))]

    value = of(torch.arange(len(order)))
    generator = torch.Generator().manual_seed(seed)
    picks = torch.randint(len(size), (n_boot, len(size)), generator=generator)
    draws = torch.stack([of(draw(picked)) for picked in picks])
    if draws.shape[1:] != value.shape:
        raise ValueError("statistic must return the same shape on every draw")
    draws = torch.where(draws.isfinite(), draws, torch.nan)
    kept = draws.isfinite().sum(0)
    levels = draws.new_tensor([0.5 * alpha, 1.0 - 0.5 * alpha])
    lower, upper = draws.nanquantile(levels, dim=0)
    return {
        "value": value,
        "lower": lower,
        "upper": upper,
        "se": ((draws - draws.nanmean(0)).square().nansum(0) / (kept - 1)).sqrt(),
        "n_finite": kept,
        "n_blocks": torch.tensor(len(size)),
    }
