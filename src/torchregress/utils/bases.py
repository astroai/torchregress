r"""Feature maps for population distribution functionals of a scalar label.

A population functional :math:`\theta = \mathbb E[h(Y)]` with a vector feature map
:math:`h` covers histogram masses (bin indicators), CDF values (threshold
indicators), linear-spline coefficients (hat functions), means (:math:`h(y) = y`) and
any kernel-weighted integral :math:`\int K(y)\,n(y)\,dy`.  These bases supply
:math:`h`; for a predictive distribution with masses ``mass [N, G]`` on a grid,
``mass @ basis.evaluate(grid)`` is :math:`\mathbb E_q[h(Y) \mid x]`, what
:class:`~torchregress.inference.DistributionPPI` takes as predictions.

Labels outside the support get a zero feature row rather than being moved into an
edge bin, so a partition-of-unity check (``partition_of_unity=True``) fails closed
instead of silently biasing the edge bins.  The smooth unit-integral B-spline density
basis is :class:`torchregress.utils.BSplineDensityBasis`.
"""

from __future__ import annotations

import torch
from numpy.typing import ArrayLike
from torch import Tensor

from .._parameters import Shown
from .numerics import to_f64, to_tensor


def _sorted_1d(values: ArrayLike, name: str, min_len: int) -> Tensor:
    v = to_tensor(values)
    if v.dim() != 1 or v.numel() < min_len:
        raise ValueError(f"{name} must be a 1-D tensor with at least {min_len} entries")
    if not v.is_floating_point():
        v = to_f64(v)
    if not bool(torch.isfinite(v).all()):
        raise ValueError(f"{name} must be finite")
    if not bool((v[1:] > v[:-1]).all()):
        raise ValueError(f"{name} must be strictly increasing")
    return v


class HistogramBasis(Shown):
    """Bin indicators on ``edges`` ``[K + 1]``: bins ``[e_k, e_{k+1})``, the last one closed.

    ``E[h(Y)]`` is the vector of bin masses; the features sum to one on the support.

    Args:
        edges: Edges of the :math:`K` bins, increasing, ``[K + 1]``.

    Examples:
        >>> import torch
        >>> from torchregress.utils import HistogramBasis
        >>> HistogramBasis(torch.tensor([0.0, 1.0, 2.0])).evaluate(torch.tensor([0.5, 1.5, 2.0]))
        tensor([[1., 0.],
                [0., 1.],
                [0., 1.]])
    """

    partition_of_unity = True

    def __init__(self, edges: ArrayLike) -> None:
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
        idx = torch.bucketize(y.contiguous(), e, right=True) - 1
        idx = torch.where(y == e[-1], torch.full_like(idx, self.n_features - 1), idx)
        inside = (idx >= 0) & (idx < self.n_features)
        one_hot = torch.nn.functional.one_hot(idx.clamp(0, self.n_features - 1), self.n_features)
        return one_hot.to(e.dtype) * inside.unsqueeze(-1).to(e.dtype)


__all__ = ["HistogramBasis"]
