"""Conditional normalizing flows over a vector of targets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torch import nn

from ._flow_layers import (
    BernsteinFlow,
    SplineFlow,
    StableMAF,
    StableRealNVP,
    centre,
    use_grouped_inverse,
)
from ._tarflow import TransformerFlow

__all__ = ["create_flow_model"]

_FLOWS: dict[str, Any] = {
    "nsf": SplineFlow,
    "maf": StableMAF,
    "realnvp": StableRealNVP,
    "bpf": BernsteinFlow,
    "tarflow": TransformerFlow,
}


def create_flow_model(
    n_targets: int,
    context_dim: int = 0,
    flow_type: str = "nsf",
    *,
    n_transforms: int = 5,
    hidden_dims: Sequence[int] = (64, 64),
    bound: float | None = None,
    **kwargs: Any,
) -> nn.Module:
    r"""A flow over ``n_targets`` targets given a context, such as the output of a network.

    Train it with :class:`~torchregress.losses.NormalizingFlowLoss`, on standardized targets.

    Args:
        n_targets: Number of targets ``D``.
        context_dim: Size ``C`` of the context; 0 for an unconditional flow.
        flow_type: ``"nsf"``: neural spline flow, the most flexible per parameter.
            ``"maf"``: masked affine autoregressive flow, not limited to a range.
            ``"realnvp"``: affine coupling flow, which samples in one pass.
            ``"bpf"``: Bernstein polynomial flow. ``"tarflow"``: autoregressive flow with a
            causal Transformer as conditioner.
        n_transforms: Number of layers. Three are often enough below 10,000 rows, where more
            can overfit.
        hidden_dims: Widths of the hidden layers of each conditioner. Two layers of 32
            gave over-confident densities in our benchmarks. For ``"tarflow"``, the width of
            the Transformer (the largest entry) and its layers per block (their number).
        bound: The splines of ``"nsf"`` and ``"tarflow"`` and the polynomials of ``"bpf"`` act
            on a bounded range. By default a learned location and scale of each target, given
            the context and the targets before it, and ``2 asinh(y / 2)`` come first: the
            range then follows the data and reaches 12 local spreads to each side, and the
            density has heavy tails beyond. A number leaves these two out. The flow is then
            the identity outside ``[-bound, bound]`` and cannot fit what lies there.
            For ``"maf"`` and ``"realnvp"``, the size beyond which the conditioners see clipped
            values (default 10).
        **kwargs: Options of the flow. ``"nsf"``: ``bins`` (8), ``slope``. ``"maf"``:
            ``slope``, ``randperm``. ``"realnvp"``: ``slope``, ``randmask``. ``"bpf"``:
            ``degree`` (16). ``"tarflow"``: ``univariate`` (``"spline"`` or ``"affine"``),
            ``bins``, ``n_heads``, ``dropout``, ``n_layers`` (an integer, or one per block).

    The affine flows bound the log-scale of a layer by 3 and clip what the conditioners see.
    Without this, one far-tail draw makes a conditioner extrapolate and the inverse blows up
    from layer to layer, although the likelihood looks sound.

    Example:
        >>> import torch
        >>> from torchregress.models import create_flow_model
        >>> flow = create_flow_model(n_targets=2, context_dim=3)
        >>> flow(torch.randn(5, 3)).log_prob(torch.randn(5, 2)).shape
        torch.Size([5])

    Reference:
        Papamakarios, Pavlakou & Murray (2017), "Masked Autoregressive Flow for Density
        Estimation", NeurIPS, arXiv:1705.07057.
        Dinh, Sohl-Dickstein & Bengio (2017), "Density Estimation Using Real NVP", ICLR,
        arXiv:1605.08803.
        Durkan et al. (2019), "Neural Spline Flows", NeurIPS, arXiv:1906.04032.
        Sick, Hothorn & Dürr (2021), "Deep Transformation Models: Tackling Complex Regression
        Problems with Neural Network Based Transformation Models", ICPR, arXiv:2004.00464.
        Zhai et al. (2025), "Normalizing Flows are Capable Generative Models", ICML,
        arXiv:2412.06329.
        Hickling & Prangle (2025), "Flexible Tails for Normalizing Flows", ICML,
        arXiv:2406.16971.
    """
    if flow_type not in _FLOWS:
        raise ValueError(f"flow_type must be one of {list(_FLOWS)}, got {flow_type!r}")
    widths = [int(w) for w in hidden_dims]
    if not widths:
        raise ValueError("hidden_dims needs at least one width")
    bounded = flow_type in ("nsf", "bpf") or (
        flow_type == "tarflow" and kwargs.get("univariate", "spline") == "spline"
    )
    if bound is not None:
        if not 0.0 < float(bound) < float("inf"):
            raise ValueError("bound must be positive and finite")
        kwargs["bound" if bounded else "conditioner_bound"] = float(bound)
    if flow_type == "tarflow":
        kwargs.setdefault("n_layers", len(widths))
        kwargs["hidden"] = max(widths)
    else:
        kwargs["hidden_features"] = widths
    flow = _FLOWS[flow_type](
        features=n_targets, context=context_dim, transforms=n_transforms, **kwargs
    )
    if bounded and bound is None:
        centre(flow, n_targets, context_dim, widths)
    use_grouped_inverse(flow)
    # Read by FlowDistribution and NormalizingFlowLoss.
    flow.context, flow.tail_bound = context_dim, float(bound) if bounded and bound else None
    return flow
