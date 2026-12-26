"""Classification over target bins as a density: one target, or a few targets jointly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from ..distributions.empirical import Histogram
from ..utils.numerics import normal_cdf
from ..utils.reduction import align
from ..utils.validation import validate_positive
from .base import BaseLoss

__all__ = ["BinnedDensityLoss"]

Edges = Union[Tensor, Sequence[float]]


def _checked_edges(edges: Edges) -> Tensor:
    edges = torch.as_tensor(edges)
    if not edges.is_floating_point():
        edges = edges.to(torch.get_default_dtype())
    if edges.dim() != 1 or edges.numel() < 2:
        raise ValueError(f"bin edges must be [K + 1] with K >= 1, got {tuple(edges.shape)}")
    if not bool(edges.isfinite().all() and (edges.diff() > 0).all()):
        raise ValueError("bin edges must be finite and strictly increasing")
    return edges


def _checked_smoothing(value: float) -> float:
    if not 0.0 <= value < 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {value}")
    return float(value)


def _bin_masses(target: Tensor, edges: Tensor, sigma: Optional[Tensor]) -> Tensor:
    """Mass of ``N(target, sigma^2)`` in each bin, ``[..., K]``; one-hot without ``sigma``.

    The end bins hold everything beyond the edges. A NaN target has NaN masses.
    """
    index = torch.searchsorted(edges, target.contiguous(), right=True).clamp(1, len(edges) - 1)
    one_hot = (index[..., None] == torch.arange(1, len(edges), device=edges.device)).to(target)
    one_hot = one_hot.masked_fill(target.isnan().unsqueeze(-1), torch.nan)
    if sigma is None:
        return one_hot
    noisy = sigma > 0
    scale = torch.where(noisy, sigma, 1.0).unsqueeze(-1)
    upto = normal_cdf((edges[1:-1] - target.unsqueeze(-1)) / scale)
    upto = F.pad(F.pad(upto, (1, 0)), (0, 1), value=1.0)
    return torch.where(noisy.unsqueeze(-1), upto.diff(dim=-1), one_hot)


class BinnedDensityLoss(BaseLoss):
    r"""Cross-entropy over target bins: a histogram as predictive density.

    The network outputs one logit :math:`z_k` per bin :math:`[e_k, e_{k+1})`. The target is
    the bin that holds :math:`y`, or, with ``sigma``, the mass of
    :math:`\mathcal N(y, \sigma^2)` in each bin:

    .. math::

        \ell = -\sum_{k=1}^{K} t_k(y) \log \operatorname{softmax}(z)_k, \qquad
        t_k(y) = \Phi\!\left(\frac{e_{k+1} - y}{\sigma}\right)
            - \Phi\!\left(\frac{e_k - y}{\sigma}\right),

    where the end bins also hold the mass beyond the edges.
    Without ``sigma`` this is the negative log likelihood of the histogram, up to the log
    bin width. A fixed ``sigma`` of about 0.75 bin widths is the HL-Gauss loss, a strong
    replacement for squared error in point regression: predict
    ``loss_fn.distribution(logits).mean``. It smooths the predicted density, so it is not
    a correction for noisy labels; for that, convolve the prediction with the noise
    (:func:`torchregress.distributions.convolve`).

    Args:
        bin_edges: Increasing edges :math:`e_1 < \dots < e_{K+1}`. Targets beyond them count
            in the end bins.
        sigma: Width of the Gaussian target, in target units.
        label_smoothing: Share of the target mass spread evenly over all bins.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., K]`` and ``target`` ``[...]``. ``sigma`` can also be given per
        call, one value per row.

    Example:
        >>> import torch
        >>> from torchregress.losses import BinnedDensityLoss
        >>> edges = torch.linspace(-3.0, 3.0, 13)  # 12 bins of width 0.5
        >>> loss_fn = BinnedDensityLoss(edges, sigma=0.75 * 0.5)
        >>> logits = torch.zeros(8, 12)
        >>> loss_fn(logits, torch.randn(8))  # log 12 for a uniform prediction
        tensor(2.4849)
        >>> loss_fn.distribution(logits).stddev[0]
        tensor(1.7321)

    Reference:
        Imani & White (2018), "Improving Regression Performance with Distributional
        Losses", ICML, arXiv:1806.04613. Farebrother et al. (2024), "Stop Regressing:
        Training Value Functions via Classification for Scalable Deep RL", ICML,
        arXiv:2403.03950 (the 0.75 rule).
    """

    _parameter_axes = 1
    bin_edges: Tensor

    def __init__(
        self,
        bin_edges: Edges,
        *,
        sigma: Optional[float] = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        self.register_buffer("bin_edges", _checked_edges(bin_edges))
        self.n_outputs = self.bin_edges.numel() - 1
        self.sigma = None if sigma is None else float(validate_positive(sigma, "sigma", True))
        self.label_smoothing = _checked_smoothing(label_smoothing)
        self.proper = not self.sigma and not self.label_smoothing

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        *,
        sigma: Union[Tensor, float, None] = None,
    ) -> Tensor:
        y_pred = self._outputs(y_pred)
        target = self._observed_target(y_pred, target, mask)
        sigma = self.sigma if sigma is None else sigma
        width = None if sigma is None else align(sigma, target, "sigma").to(target)
        masses = _bin_masses(target, self.bin_edges.to(target), width)
        loss = -(masses * F.log_softmax(y_pred, dim=-1)).sum(-1)
        if self.label_smoothing:
            uniform = -F.log_softmax(y_pred, dim=-1).mean(-1)
            loss = torch.lerp(loss, uniform, self.label_smoothing)
        return self._reduce(loss, mask, weights)

    def distribution(self, y_pred: Tensor) -> Histogram:
        """The predictive histogram, uniform within each bin."""
        y_pred = self._outputs(y_pred)
        edges = self.bin_edges.to(y_pred)
        return Histogram(edges, F.softmax(y_pred, dim=-1), validate_args=False)

    def extra_repr(self) -> str:
        return f"n_outputs={self.n_outputs}, sigma={self.sigma}, {super().extra_repr()}"
