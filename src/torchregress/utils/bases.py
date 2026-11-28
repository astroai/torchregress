r"""Feature maps for population distribution functionals of a scalar label.

A population functional :math:`\theta = \mathbb E[h(Y)]` with a vector feature map
:math:`h` covers histogram masses (bin indicators), CDF values (threshold
indicators), linear-spline coefficients (hat functions), means (:math:`h(y) = y`) and
any kernel-weighted integral :math:`\int K(y)\,n(y)\,dy`.  These bases supply
:math:`h`; :func:`torchregress.inference.grid_expectation` turns a gridded predictive
distribution into :math:`\mathbb E_q[h(Y) \mid x]` for prediction-powered inference.

Labels outside the support get a zero feature row rather than being moved into an
edge bin, so a partition-of-unity check (``partition_of_unity=True``) fails closed
instead of silently biasing the edge bins.  The smooth unit-integral B-spline density
basis is :class:`torchregress.utils.BSplineDensityBasis`.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _sorted_1d(values: Tensor, name: str, min_len: int) -> Tensor:
    v = torch.as_tensor(values)
    if v.dim() != 1 or v.numel() < min_len:
        raise ValueError(f"{name} must be a 1-D tensor with at least {min_len} entries")
    if not v.is_floating_point():
        v = v.to(torch.float64)
    if not bool(torch.isfinite(v).all()):
        raise ValueError(f"{name} must be finite")
    if not bool((v[1:] > v[:-1]).all()):
        raise ValueError(f"{name} must be strictly increasing")
    return v


class HistogramBasis:
    """Bin indicators on ``edges`` ``[K + 1]``: bins ``[e_k, e_{k+1})``, the last one closed.

    ``E[h(Y)]`` is the vector of bin masses; the features sum to one on the support.
    """

    partition_of_unity = True

    def __init__(self, edges: Tensor) -> None:
        self.edges = _sorted_1d(edges, "edges", 2)

    @property
    def n_features(self) -> int:
        return self.edges.numel() - 1

    def evaluate(self, y: Tensor) -> Tensor:
        """Indicators ``[..., K]`` (all zero outside ``[e_0, e_K]``)."""
        e = self.edges.to(
            device=y.device, dtype=y.dtype if y.is_floating_point() else self.edges.dtype
        )
        y = y.to(e.dtype)
        idx = torch.bucketize(y, e, right=True) - 1
        idx = torch.where(y == e[-1], torch.full_like(idx, self.n_features - 1), idx)
        inside = (idx >= 0) & (idx < self.n_features)
        one_hot = torch.nn.functional.one_hot(idx.clamp(0, self.n_features - 1), self.n_features)
        return one_hot.to(e.dtype) * inside.unsqueeze(-1).to(e.dtype)


class CDFBasis:
    """Threshold indicators ``1{y <= t_k}`` on ``thresholds`` ``[K]``: ``E[h(Y)]`` is the CDF."""

    partition_of_unity = False

    def __init__(self, thresholds: Tensor) -> None:
        self.thresholds = _sorted_1d(thresholds, "thresholds", 1)

    @property
    def n_features(self) -> int:
        return self.thresholds.numel()

    def evaluate(self, y: Tensor) -> Tensor:
        t = self.thresholds.to(device=y.device)
        dtype = y.dtype if y.is_floating_point() else t.dtype
        return (y.to(t.dtype).unsqueeze(-1) <= t).to(dtype)


class LinearSplineBasis:
    """Piecewise-linear hat functions on ``knots`` ``[K]`` (a partition of unity on their range)."""

    partition_of_unity = True

    def __init__(self, knots: Tensor) -> None:
        self.knots = _sorted_1d(knots, "knots", 2)

    @property
    def n_features(self) -> int:
        return self.knots.numel()

    def evaluate(self, y: Tensor) -> Tensor:
        """Hat values ``[..., K]`` (all zero outside ``[t_0, t_{K-1}]``)."""
        t = self.knots.to(device=y.device)
        dtype = y.dtype if y.is_floating_point() else t.dtype
        yt = y.to(t.dtype)
        k = self.n_features
        inside = (yt >= t[0]) & (yt <= t[-1])
        j = (torch.bucketize(yt, t, right=True) - 1).clamp(0, k - 2)
        w = ((yt - t[j]) / (t[j + 1] - t[j])).clamp(0.0, 1.0)
        out = torch.zeros(*yt.shape, k, dtype=t.dtype, device=t.device)
        out.scatter_(-1, j.unsqueeze(-1), (1.0 - w).unsqueeze(-1))
        out.scatter_add_(-1, (j + 1).unsqueeze(-1), w.unsqueeze(-1))
        return (out * inside.unsqueeze(-1).to(t.dtype)).to(dtype)


__all__ = ["CDFBasis", "HistogramBasis", "LinearSplineBasis"]
