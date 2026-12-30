"""Palette and conversions shared by the plots."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes

# Neighbours stay apart for colour-blind readers, and each has a contrast of 3 on white.
PALETTE = ("#0f9d8f", "#e07a2e", "#14345c", "#7c5cbf", "#c2410c")
MAIN, ALERT = PALETTE[0], PALETTE[1]  # ALERT: misses and departures
GREY = "#8a8a8a"  # reference lines
BAND = "#dddddd"  # bands expected under calibration


def as_numpy(x: Any) -> np.ndarray:
    """Tensor (any device or dtype) or array-like to a float64 array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def panel(ax: Axes | None) -> Axes:
    """``ax`` or the axes of a new figure, without the top and right spines."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 3.6), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    return ax
