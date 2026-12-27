"""Earth mover's distance between binned distributions."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from ..utils.reduction import effective_weights
from ..utils.validation import match_shape
from .base import BaseLoss
from .binned_density import _bin_masses, _checked_edges

__all__ = ["DiscreteWasserstein1Loss"]


class DiscreteWasserstein1Loss(BaseLoss):
    r"""Earth mover's distance between two distributions over the same bins.

    With each mass at the centre :math:`c_k` of its bin, and the cumulative masses :math:`F`
    of the prediction and :math:`G` of the target,

    .. math::

        \ell = \sum_{k=1}^{K-1} \lvert F_k - G_k \rvert\, (c_{k+1} - c_k) .

    It grows with how far the predicted mass lies from the target, which a cross-entropy
    ignores. Against a single value it is :math:`\mathbb E \lvert X - y \rvert`, which a point
    mass at the median minimises: use it with target distributions, or next to
    :class:`BinnedDensityLoss`.

    Args:
        bin_edges: The ``K + 1`` increasing edges; ``None`` for bins of width 1.
        from_logits: Whether ``y_pred`` holds logits. Otherwise it holds masses, which are
            normalised.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., K]``. ``target`` is ``[..., K]``, the masses of the target
        distribution, or ``[...]``, values that count in the bin that holds them. ``mask``
        and ``weights`` are ``[...]``.

    Example:
        >>> import torch
        >>> from torchregress.losses import DiscreteWasserstein1Loss
        >>> loss_fn = DiscreteWasserstein1Loss(bin_edges=[0.0, 1.0, 2.0, 3.0])
        >>> p, q = torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.5, 0.5]])
        >>> loss_fn(p, q), loss_fn(p, torch.tensor([2.5]))
        (tensor(1.5000), tensor(2.))
    """

    proper = False  # against a value it is E|X - y|, minimised by a point mass

    def __init__(
        self,
        bin_edges: Tensor | Sequence[float] | None = None,
        from_logits: bool = False,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        self.from_logits = bool(from_logits)
        self.bin_edges: Tensor | None
        self.register_buffer("bin_edges", None if bin_edges is None else _checked_edges(bin_edges))
        self.n_outputs = None if self.bin_edges is None else len(self.bin_edges) - 1

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        y_pred = self._outputs(y_pred)
        if self.bin_edges is None:
            edges = torch.arange(y_pred.shape[-1] + 1, device=y_pred.device).to(y_pred) - 0.5
        else:
            edges = self.bin_edges.to(y_pred)
        given = target.shape == y_pred.shape  # masses, not values
        shape = y_pred.shape if given else y_pred.shape[:-1]
        target = match_shape(target, shape).to(y_pred)
        if mask is not None:
            target = torch.where(effective_weights(target, mask) > 0, target, 1.0)
        p = y_pred.softmax(-1) if self.from_logits else _normalised(y_pred)
        q = _normalised(target) if given else _bin_masses(target, edges, None)
        gaps = (edges[2:] - edges[:-2]) / 2  # between the centres of neighbouring bins
        loss = ((p - q).cumsum(-1)[..., :-1].abs() * gaps).sum(-1)
        return self._reduce(loss, mask, weights)

    def extra_repr(self) -> str:
        return f"n_outputs={self.n_outputs}, from_logits={self.from_logits}, {super().extra_repr()}"


def _normalised(mass: Tensor) -> Tensor:
    return mass / mass.sum(-1, keepdim=True).clamp_min(torch.finfo(mass.dtype).tiny)
