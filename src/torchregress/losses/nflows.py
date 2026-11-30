"""
Normalizing Flow loss functions for regression tasks.

This module provides loss functions for regression models that use
normalizing flows to model complex output distributions.
Uses the zuko package for efficient implementation of various flows.
"""

import math
from collections.abc import Sequence
from functools import partial
from typing import Any, Callable, Optional, cast

import torch
from torch import Tensor
from torch.nn import Module
from zuko.distributions import DiagNormal  # type: ignore[import-untyped]
from zuko.flows import (  # type: ignore[import-untyped]
    BPF,
    MAF,
    NSF,
    Flow,
    GeneralCouplingTransform,
    MaskedAutoregressiveTransform,
    RealNVP,
    UnconditionalDistribution,
)
from zuko.nn import MaskedLinear  # type: ignore[import-untyped]
from zuko.transforms import (  # type: ignore[import-untyped]
    AutoregressiveTransform,
    BoundedBernsteinTransform,
    MonotonicAffineTransform,
    MonotonicRQSTransform,
    MonotonicTransform,
)
from zuko.utils import broadcast, unpack  # type: ignore[import-untyped]

from ..utils.pytorch_compat import _collect_transform_cycles
from .base import DistributionLoss
from .loss_registry import register_regression_loss
from .tarflow import TransformerFlow

#: Largest number of draws (contexts x samples) that ``NormalizingFlowLoss.sample``
#: inverts in one block.  Inverting an autoregressive flow rebuilds every layer's
#: univariate parameters once per target per layer, and that garbage is only freed
#: when a block ends, so larger requests are split into blocks of this size.
_SAMPLE_CHUNK_ROWS = 8192

#: Domain half-width of zuko's rational-quadratic spline (identity outside).
DEFAULT_TAIL_BOUND = 5.0

# Affine flows (``"maf"``, ``"realnvp"``/``"nice"``/``"cinn"``): soft bound on each
# layer's log-scale, ``|log s| < 3`` (zuko's ``MonotonicAffineTransform`` default
# ``slope=1e-3`` allows ``|log s| < 6.9``, i.e. a 1000x stretch per layer when sampling).
_AFFINE_LOG_SCALE_BOUND = 3.0
# Affine flows: half-width (standardized target units) beyond which the conditioner
# inputs are softly clipped; see ``_soft_clip``.
_AFFINE_CONDITIONER_BOUND = 10.0


def recommended_tail_bound(
    standardized_targets: Any,
    *,
    margin: float = 1.25,
    minimum: float = DEFAULT_TAIL_BOUND,
    maximum: float = 25.0,
) -> float:
    """Spline tail bound that covers a standardized training target.

    A rational-quadratic spline flow is the identity outside ``[-B, B]``
    (zuko's default is ``B = 5``), so it cannot move probability mass beyond
    that range: rows with ``|y| > B`` contribute a constant, gradient-free
    penalty and the density collapses toward the edge.  For targets that were
    standardized to zero mean and unit variance this is harmless for light
    tails but not for skewed or heavy-tailed ones (Student-t with 3 degrees of
    freedom routinely reaches ``|y| > 10`` at a few thousand rows).

    The bound returned is ``margin * max|y|`` clipped to ``[minimum, maximum]``;
    pass it to :func:`create_flow_model` as ``bound``.  The upper clip keeps a
    single extreme outlier from stretching the spline over a range that would
    leave the bulk of the data in a couple of bins.

    Parameters
    ----------
    standardized_targets : array-like
        Training targets after centring and scaling (any shape).
    margin : float, default 1.25
        Multiplicative head-room over the largest training magnitude, so that
        test targets slightly beyond the training range stay inside the bound.
    minimum : float, default 5.0
        Lower clip (zuko's default bound; never narrower than the default).
    maximum : float, default 25.0
        Upper clip.

    Returns
    -------
    float
        The tail bound ``B``.
    """
    if margin < 1.0:
        raise ValueError("margin must be at least 1")
    if not 0.0 < minimum <= maximum:
        raise ValueError("require 0 < minimum <= maximum")
    values = torch.as_tensor(standardized_targets).detach().to(torch.float64)
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return float(minimum)
    return float(min(max(margin * float(values.abs().max()), minimum), maximum))


def _soft_clip(x: Tensor, bound: float) -> Tensor:
    """Odd, smooth, strictly increasing squash of ``x`` into ``(-bound, bound)``.

    ``x / sqrt(1 + (x / bound)^2)`` is the identity to second order near zero
    (``x - x^3 / (2 bound^2)``) and saturates at ``+-bound`` far out.
    """
    return x * torch.rsqrt(1.0 + (x / bound).square())


_MAFBase: Any = MAF
_AutoregressiveBase: Any = AutoregressiveTransform
_MaskedLinearBase: Any = MaskedLinear
_broadcast: Any = broadcast
_unpack: Any = unpack
_RealNVPBase: Any = RealNVP
_FlowBase: Any = Flow
_ARTransformBase: Any = MaskedAutoregressiveTransform
_CouplingTransformBase: Any = GeneralCouplingTransform
_RQSTransform: Any = MonotonicRQSTransform
_AffineTransform: Any = MonotonicAffineTransform
_DiagNormal: Any = DiagNormal
_UnconditionalDistribution: Any = UnconditionalDistribution
_BPFBase: Any = BPF
_BernsteinBase: Any = BoundedBernsteinTransform
_MonotonicBase: Any = MonotonicTransform


class _IdentityTailBernsteinTransform(_BernsteinBase):
    """Bounded Bernstein polynomial with continuous, exact identity tails.

    The upstream bounded transform anchors at the true endpoints but its
    inherited extrapolation subtracts an inverse-solver epsilon. That shifts
    the tails and creates jumps. Solver tolerance must not change the map.
    """

    def f(self, x: Tensor) -> Tensor:
        unit = (x + self.bound) / (2 * self.bound)
        interior = (unit > 0) & (unit < 1)
        # Beta basis evaluation is undefined at endpoints. Unused branches
        # receive an interior value so their gradients remain finite.
        safe_unit = torch.where(interior, unit, torch.full_like(unit, 0.5))
        # de Casteljau evaluation avoids the near-endpoint cancellation of
        # a Beta-density/log-probability representation of the same basis.
        polynomial = self.theta
        weight = safe_unit.unsqueeze(-1)
        for _ in range(self.order):
            polynomial = torch.lerp(polynomial[..., :-1], polynomial[..., 1:], weight)
        return cast(Tensor, torch.where(interior, polynomial.squeeze(-1), x))

    def _inverse(self, y: Tensor) -> Tensor:
        interior_inverse = _MonotonicBase._inverse(self, y)
        return cast(
            Tensor,
            torch.where((y <= -self.bound) | (y >= self.bound), y, interior_inverse),
        )


class _IdentityTailBPF(_BPFBase):
    """State-compatible BPF using the corrected local bounded transform."""

    def __init__(self, features: int, context: int = 0, degree: int = 16, **kwargs: Any) -> None:
        if degree < 1:
            raise ValueError("BPF degree must be at least 1")
        _MAFBase.__init__(
            self,
            features=features,
            context=context,
            univariate=_IdentityTailBernsteinTransform,
            shapes=[(degree + 1,)],
            **kwargs,
        )


#: Activations applied unit by unit, so a subset of a layer can be evaluated alone.
_ELEMENTWISE_ACTIVATIONS: tuple[type, ...] = (
    torch.nn.ReLU,
    torch.nn.ELU,
    torch.nn.SiLU,
    torch.nn.GELU,
    torch.nn.Tanh,
    torch.nn.LeakyReLU,
    torch.nn.Softplus,
    torch.nn.Sigmoid,
)


def _conditioner_plan(layer: Any, device: torch.device) -> Optional[dict[str, Any]]:
    """Evaluation order of a MADE conditioner's units, or ``None`` if not a plain MADE.

    ``rank`` of a unit is the number of autoregressive sweeps after which all the
    coordinates it depends on are known: 0 for a unit that sees the context only,
    ``1 + max(order of its inputs)`` otherwise, propagated through the masks.  The
    parameters of a coordinate of order ``k`` depend on units of rank at most
    ``k`` only.  Returns the per-layer unit indices by rank and the output rows by
    order.  The plan is kept on the layer and rebuilt when the device, the order or
    a mask differs from the ones it was built from (``load_state_dict`` can replace
    them).  It is built outside inference mode, so that an inverse first called
    under ``torch.inference_mode()`` leaves index tensors a later differentiable
    inverse can use.
    """
    modules = list(layer.hyper)
    masks = [m.mask for m in modules if isinstance(m, _MaskedLinearBase)]
    cached = getattr(layer, "_grouped_plan", None)
    if (
        cached is not None
        and cached["device"] == device
        and (layer.order is None) == (cached["order"] is None)
        and (layer.order is None or torch.equal(layer.order, cached["order"]))
        and len(masks) == len(cached["masks"])
        and all(torch.equal(a, b) for a, b in zip(masks, cached["masks"], strict=True))
    ):
        return cast(Optional[dict[str, Any]], cached["plan"])
    with torch.inference_mode(False):
        plan = _build_conditioner_plan(layer, modules, device)
        layer._grouped_plan = {
            "device": device,
            "order": None if layer.order is None else layer.order.clone(),
            "masks": [mask.clone() for mask in masks],
            "plan": plan,
        }
    return plan


def _build_conditioner_plan(
    layer: Any, modules: list[Any], device: torch.device
) -> Optional[dict[str, Any]]:
    """The plan of :func:`_conditioner_plan` for the layer as it is now."""
    plan: Optional[dict[str, Any]] = None
    plain = (
        layer.order is not None
        and len(modules) % 2 == 1
        and all(isinstance(m, _MaskedLinearBase) for m in modules[0::2])
        and all(isinstance(m, _ELEMENTWISE_ACTIVATIONS) for m in modules[1::2])
    )
    if plain:
        order = layer.order.to(device)
        features, total = int(order.numel()), int(layer.total)
        linears, activations = modules[0::2], modules[1::2]
        rank = torch.zeros(linears[0].mask.shape[1], dtype=torch.long, device=device)
        rank[:features] = order + 1
        units = []
        for linear in linears:
            mask = linear.mask.to(device)
            rank = (mask * rank).amax(dim=-1)  # [units of this layer]
            units.append([(rank == k).nonzero().squeeze(-1) for k in range(layer.passes)])
        out_rank = rank.reshape(features, total)
        if bool((out_rank <= order.unsqueeze(-1)).all()):
            offsets = torch.arange(total, device=device)
            groups = [(order == k).nonzero().squeeze(-1) for k in range(layer.passes)]
            plan = {
                "linears": linears,
                "activations": activations,
                "hidden_units": units[:-1],
                "groups": groups,
                "rows": [(g.unsqueeze(-1) * total + offsets).reshape(-1) for g in groups],
            }
    return plan


class _GroupedAutoregressiveTransform(_AutoregressiveBase):
    r"""Autoregressive transform whose inverse evaluates every unit and spline once.

    zuko inverts ``y_i = f(x_i | x_{<i})`` with ``passes`` sweeps of
    ``x <- meta(x).inv(y)``: every sweep runs the whole conditioner and rebuilds
    and inverts the univariate transform of all ``d`` coordinates, although
    sweep ``k`` only fixes the coordinates of autoregressive order ``k``.  For a
    plain MADE conditioner (masked linear layers and element-wise activations)
    this inverse does each piece of that work once:

    - a hidden unit is evaluated in the sweep in which the coordinates it
      depends on become known (its rank, see :func:`_conditioner_plan`) and
      kept afterwards, so the ``passes`` sweeps together cost about one
      conditioner pass;
    - the output layer and the univariate transform are evaluated for the
      coordinates of order ``k`` only.

    The map is the same: the masks make the parameters of order ``k``
    independent of everything not known at sweep ``k``.  Coordinates and units
    not solved yet are held at zero instead of the intermediate values of
    zuko's sweeps; the one visible difference is for a non-finite input, where
    zuko's last sweep spreads a ``nan`` or ``inf`` coordinate to the whole row
    (``0 * nan`` in the masked product) and this inverse only to the coordinates
    that depend on it.  A conditioner of another shape (residual blocks, a
    custom adjacency) uses zuko's inverse.
    """

    def __init__(self, layer: Any, c: Optional[Tensor]) -> None:
        super().__init__(partial(layer.meta, c), layer.passes)
        self._layer = layer
        self._context = c

    def _inverse(self, y: Tensor) -> Tensor:
        layer, c = self._layer, self._context
        plan = _conditioner_plan(layer, y.device)
        if plan is None:
            return cast(Tensor, super()._inverse(y))
        linears, activations = plan["linears"], plan["activations"]
        last = linears[-1]
        last_weight = last.mask * last.weight
        weights = [linear.mask * linear.weight for linear in linears[:-1]]
        if c is not None:
            # zuko broadcasts the context against ``y``; so does this inverse.
            batch = torch.broadcast_shapes(y.shape[:-1], c.shape[:-1])
            y = y.expand(*batch, y.shape[-1])
        x = torch.zeros_like(y)
        hidden: list[Optional[Tensor]] = [None] * len(weights)
        for k in range(layer.passes):
            group = plan["groups"][k]
            below = layer._conditioner_input(x)
            if c is not None:
                below = torch.cat(_broadcast(below, c, ignore=1), dim=-1)
            for index, weight in enumerate(weights):
                units = plan["hidden_units"][index][k]
                state = hidden[index]
                if state is None:
                    state = below.new_zeros(*below.shape[:-1], weight.shape[0])
                if units.numel() > 0:
                    value = torch.nn.functional.linear(
                        below, weight[units], linears[index].bias[units]
                    )
                    state = state.index_copy(-1, units, activations[index](value))
                hidden[index] = below = state
            if group.numel() == 0:  # units of this rank are evaluated all the same
                continue
            rows = plan["rows"][k]
            phi = torch.nn.functional.linear(below, last_weight[rows], last.bias[rows])
            phi = _unpack(phi.unflatten(-1, (-1, int(layer.total))), layer.shapes)
            solved = layer.univariate(*phi)._inverse(y[..., group])
            x = x.index_copy(-1, group, solved)
        return x


class _GroupedInverseAutoregressiveTransform(_ARTransformBase):
    """zuko's MADE transform with the inverse of :class:`_GroupedAutoregressiveTransform`.

    Same parameters, masks, state-dict keys, forward map and log-determinant;
    only the inverse (sampling) is computed differently.
    """

    def _conditioner_input(self, x: Tensor) -> Tensor:
        """What the conditioner sees of the autoregressive inputs (``meta`` must agree)."""
        return x

    def forward(self, c: Optional[Tensor] = None) -> Any:
        return _GroupedAutoregressiveTransform(self, c)


def _use_grouped_inverse(flow: Any) -> Any:
    """Give every plain zuko MADE layer of ``flow`` the grouped inverse, in place.

    Layers of another class (coupling, element-wise, transformer, or a subclass
    with its own ``meta``) are left as they are.
    """
    layers = getattr(getattr(flow, "transform", None), "transforms", None)
    if layers is None:
        return flow
    for layer in layers:
        if type(layer) is _ARTransformBase:
            layer.__class__ = _GroupedInverseAutoregressiveTransform
    return flow


class _SoftClippedAutoregressiveTransform(_GroupedInverseAutoregressiveTransform):
    """MADE transform whose conditioner sees soft-clipped autoregressive inputs.

    The univariate parameters of ``x_i`` are a function of
    ``_soft_clip(x_<i)`` (and the context) instead of ``x_<i``.  This is
    still an exact autoregressive bijection with the same triangular
    Jacobian; only the conditioner's view of extreme preceding coordinates
    is bounded.  Without it, sampling (the inverse pass) is unstable: a
    far-tail base draw gives an out-of-range ``x_j``, the ReLU conditioner
    extrapolates linearly to a huge shift and a saturated small scale, so
    ``x_{j+1} = (z - shift) / scale`` is larger still, and the error compounds
    geometrically over the coordinates and layers (finite samples of
    ``1e11`` and beyond from a flow with a sound test NLL).
    """

    def __init__(self, *args: Any, conditioner_bound: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.conditioner_bound = float(conditioner_bound)

    def _conditioner_input(self, x: Tensor) -> Tensor:
        return _soft_clip(x, self.conditioner_bound)

    def meta(self, c: Optional[Tensor], x: Tensor) -> Any:
        return super().meta(c, self._conditioner_input(x))


class _SoftClippedCouplingTransform(_CouplingTransformBase):
    """Coupling transform whose conditioner sees soft-clipped conditioning inputs.

    Same rationale as :class:`_SoftClippedAutoregressiveTransform`: the
    coupling remains an exact bijection, and an extreme coordinate produced
    by one layer cannot drive the next layer's conditioner into linear
    extrapolation.
    """

    def __init__(self, *args: Any, conditioner_bound: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.conditioner_bound = float(conditioner_bound)

    def meta(self, c: Optional[Tensor], x: Tensor) -> Any:
        return super().meta(c, _soft_clip(x, self.conditioner_bound))


def _affine_univariate(slope: float, kwargs: dict[str, Any]) -> Any:
    if "univariate" in kwargs:
        return kwargs.pop("univariate")
    if not 0.0 < float(slope) < 1.0:
        raise ValueError("slope must lie in (0, 1)")
    return partial(_AffineTransform, slope=float(slope))


def _standard_normal_base(features: int) -> Any:
    return _UnconditionalDistribution(
        _DiagNormal,
        loc=torch.zeros(features),
        scale=torch.ones(features),
        buffer=True,
    )


class _StableMAF(_MAFBase):
    """Masked autoregressive flow with numerically safe affine layers.

    Layout, masks and state-dict keys are those of :class:`zuko.flows.MAF`
    (alternating ascending/descending orders, standard normal base); two
    changes make sampling stable: each layer's log-scale is softly bounded
    by ``-log(slope)`` (default 3) and the conditioner sees
    ``_soft_clip(x_<i, conditioner_bound)``.
    """

    def __init__(
        self,
        features: int,
        context: int = 0,
        transforms: int = 3,
        randperm: bool = False,
        slope: float = math.exp(-_AFFINE_LOG_SCALE_BOUND),
        conditioner_bound: float = _AFFINE_CONDITIONER_BOUND,
        **kwargs: Any,
    ) -> None:
        univariate = _affine_univariate(slope, kwargs)
        orders = [torch.arange(features), torch.flipud(torch.arange(features))]
        # One feature: zuko builds a context-only element-wise transform with
        # no autoregressive inputs, so there is nothing to clip.
        clip = {"conditioner_bound": conditioner_bound} if features > 1 else {}
        layer_cls = _SoftClippedAutoregressiveTransform if features > 1 else _ARTransformBase
        layers = [
            layer_cls(
                features=features,
                context=context,
                order=torch.randperm(features) if randperm else orders[i % 2],
                univariate=univariate,
                **clip,
                **kwargs,
            )
            for i in range(transforms)
        ]
        _FlowBase.__init__(self, layers, _standard_normal_base(features))


class _StableRealNVP(_RealNVPBase):
    """Affine coupling flow (RealNVP / cINN) with numerically safe layers.

    Masks and state-dict keys are those of :class:`zuko.flows.RealNVP`;
    log-scale bound and conditioner soft clipping as in :class:`_StableMAF`.
    """

    def __init__(
        self,
        features: int,
        context: int = 0,
        transforms: int = 3,
        randmask: bool = False,
        slope: float = math.exp(-_AFFINE_LOG_SCALE_BOUND),
        conditioner_bound: float = _AFFINE_CONDITIONER_BOUND,
        **kwargs: Any,
    ) -> None:
        univariate = _affine_univariate(slope, kwargs)
        clip = {"conditioner_bound": conditioner_bound} if features > 1 else {}
        layer_cls = _SoftClippedCouplingTransform if features > 1 else _CouplingTransformBase
        layers = []
        for i in range(transforms):
            if randmask:
                mask = torch.randperm(features) % 2 == i % 2
            else:
                mask = torch.arange(features) % 2 == i % 2
            layers.append(
                layer_cls(
                    features=features,
                    context=context,
                    mask=mask,
                    univariate=univariate,
                    **clip,
                    **kwargs,
                )
            )
        _FlowBase.__init__(self, layers, _standard_normal_base(features))


class BoundedNSF(_MAFBase):
    """Neural spline flow with a configurable spline tail bound.

    Identical to :class:`zuko.flows.NSF` except that the spline domain is
    ``[-bound, bound]`` instead of the fixed ``[-5, 5]``.
    """

    def __init__(
        self,
        features: int,
        context: int = 0,
        bins: int = 8,
        slope: float = 1e-3,
        bound: float = DEFAULT_TAIL_BOUND,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            features=features,
            context=context,
            univariate=partial(_RQSTransform, slope=slope, bound=bound),
            shapes=[(bins,), (bins,), (bins - 1,)],
            **kwargs,
        )
        self.tail_bound = float(bound)


def create_flow_model(
    n_features: int,
    context_dim: int = 0,
    flow_type: str = "nsf",
    n_transforms: int = 5,
    hidden_features: Optional[int | Sequence[int]] = None,
    n_hidden_layers: int | None = None,
    bound: float | None = None,
    **kwargs: Any,
) -> Module:
    """
    Create a zuko flow model with a torchregress-friendly interface.

    This helper exists primarily for examples/docs and keeps naming consistent with
    the rest of the library (``n_features``, ``context_dim``, ``n_transforms``).

    Parameters
    ----------
    n_features : int
        Target dimensionality (number of output dimensions).
    context_dim : int, default=0
        Context / conditioning dimension from the backbone model.
    flow_type : str, default="nsf"
        Flow architecture: ``"nsf"``/``"ncsf"`` (Neural Spline Flow),
        ``"maf"`` (Masked Autoregressive Flow), ``"realnvp"``/``"nice"``/
        ``"cinn"`` (affine coupling; cINN-style), or ``"bpf"`` (Bernstein
        polynomial flow with exact identity tails), or ``"tarflow"``
        (transformer autoregressive flow, see
        :class:`~torchregress.losses.tarflow.TransformerFlow`; ``univariate=``
        ``"spline"`` (default) or ``"affine"``, ``n_heads=``, ``dropout=``,
        ``n_layers=`` per block, e.g. ``(4, 1, 1)`` for a deep-shallow stack).
        BPF honors ``n_transforms`` and ``hidden_features``; its ``degree``
        keyword must be at least 1.  For ``"tarflow"``, ``hidden_features``
        sets the Transformer width (its largest entry) and, unless
        ``n_layers=`` is given, the layers per block (its length).
        NSF provides the best expressivity-per-parameter
        for scalar regression and is the recommended default.
    n_transforms : int, default=5
        Number of coupling/autoregressive transforms in the flow.

        The zuko default is 5; the torchregress-harness benchmarks found that
        3 transforms is the sweet spot for small/medium tabular datasets
        (< 10k samples) — more transforms can overfit and produce overconfident
        densities.  5 is the safe library default for general use across
        dataset sizes and dimensionalities.
    hidden_features : int or sequence of int, optional
        Hidden layer widths for the coupling networks.  If ``None`` (default),
        resolves to ``[64, 64]`` — two hidden layers of 64 units each.

        **Recommended minimum: [64, 64].**  Reducing to [32, 32] under-expresses
        the coupling networks, producing overconfident (too-peaked) densities
        that cause severe under-coverage.  On diabetes at 60 epochs, [32, 32]
        achieves coverage 0.59 vs 0.66 for [64, 64] (+12% relative improvement).
    n_hidden_layers : int, optional
        Number of hidden layers when ``hidden_features`` is a single integer.
        Ignored when ``hidden_features`` is a sequence.  Default: 2.
    bound : float, optional
        Half-width ``B`` of the spline domain ``[-B, B]`` for ``flow_type="nsf"``
        (zuko's fixed default is 5, used when ``None``).  Targets outside the
        domain are untransformed, so standardized skewed or heavy-tailed
        targets with ``|y| > 5`` need a wider bound; see
        :func:`recommended_tail_bound`.  Larger bounds spread the ``bins``
        spline knots over a wider range, so raise ``bins=`` (an NSF keyword,
        forwarded to zuko, default 8) with it.

        For the affine flows (``"maf"``, ``"realnvp"``/``"nice"``/``"cinn"``)
        ``bound`` is the half-width beyond which the conditioner inputs are
        softly clipped, ``x / sqrt(1 + (x / bound)^2)`` (default 10, in
        standardized target units); see Notes.  Not supported for ``"bpf"``.
    **kwargs : Any
        Additional keyword arguments forwarded to the zuko flow constructor
        (for NSF: ``bins``, ``slope``; for the affine flows: ``slope``,
        default ``exp(-3)``, which bounds each layer's log-scale by
        ``-log(slope)``, plus ``randperm`` (MAF) / ``randmask`` (coupling)).

    Returns
    -------
    torch.nn.Module
        A zuko normalizing flow instance with a ``context`` attribute set
        to ``context_dim`` (used by :class:`NormalizingFlowLoss`).

    Notes
    -----
    The ``context`` attribute is injected on the flow instance after
    construction so that :class:`NormalizingFlowLoss` can discover the
    context dimension.  This is a torchregress convention, not a zuko API.

    The affine flows keep zuko's layout and parameter names but differ from
    :class:`zuko.flows.MAF` / :class:`zuko.flows.RealNVP` in two ways that
    make sampling numerically safe: the log-scale of every layer is softly
    bounded by 3 (zuko: 6.9) and the conditioners see soft-clipped inputs.
    Without them, a far-tail base draw makes the ReLU conditioner extrapolate
    to a large shift and a saturated small scale, and the inverse pass
    cascades geometrically over coordinates and layers (finite samples of
    ``1e12`` from a flow whose NLL looks sound).  Both directions use the
    same conditioner, so ``log_prob`` stays exact.
    """
    flow_type_key = flow_type.lower()
    # "cinn" is a conditional RealNVP coupling flow with learned permutations:
    # the same affine-coupling family used by cINN (Ardizzone et al. 2019), not
    # a separate dependency.  "bpf" is zuko's Bernstein-polynomial flow.
    if flow_type_key == "cinn":
        flow_type_key = "realnvp"
    flow_cls_map = {
        "nsf": NSF,
        "ncsf": NSF,
        "maf": _StableMAF,
        "realnvp": _StableRealNVP,
        "nice": _StableRealNVP,
        "bpf": _IdentityTailBPF,
        "tarflow": TransformerFlow,
    }
    if flow_type_key not in flow_cls_map:
        raise ValueError(
            f"Unsupported flow_type {flow_type!r}. Expected one of "
            f"{sorted(flow_cls_map)} (plus aliases 'cinn'/'ncsf')."
        )

    hidden = _resolve_hidden_features(
        hidden_features=hidden_features,
        n_hidden_layers=n_hidden_layers,
    )
    flow_cls = flow_cls_map[flow_type_key]
    assert flow_cls is not None
    if bound is not None:
        if flow_type_key not in ("nsf", "maf", "realnvp", "nice", "tarflow"):
            raise ValueError(
                "bound is only supported for flow_type 'nsf', 'maf', 'realnvp' and 'tarflow'"
            )
        if not (float(bound) > 0.0 and float(bound) < float("inf")):
            raise ValueError("bound must be positive and finite")
        if flow_type_key == "tarflow":
            if kwargs.get("univariate", "spline") == "spline":
                kwargs["bound"] = float(bound)
            else:
                kwargs["conditioner_bound"] = float(bound)
        elif flow_type_key != "nsf":
            kwargs["conditioner_bound"] = float(bound)
        elif float(bound) != DEFAULT_TAIL_BOUND:
            flow_cls = BoundedNSF
            kwargs["bound"] = float(bound)
    if flow_type_key == "tarflow":
        kwargs.setdefault("n_layers", len(hidden))
        flow = flow_cls(
            features=n_features,
            context=context_dim,
            transforms=n_transforms,
            hidden=max(hidden),
            **kwargs,
        )
    else:
        flow = flow_cls(
            features=n_features,
            context=context_dim,
            transforms=n_transforms,
            hidden_features=hidden,
            **kwargs,
        )
    # Sampling: each coordinate's univariate transform is solved once per layer.
    _use_grouped_inverse(flow)
    # Store context dim in a stable attribute used by NormalizingFlowLoss.
    setattr(flow, "context", context_dim)
    return cast(Module, flow)


def _resolve_hidden_features(
    *,
    hidden_features: Optional[int | Sequence[int]],
    n_hidden_layers: int | None,
) -> list[int]:
    if hidden_features is None:
        width = 64
        depth = 2 if n_hidden_layers is None else int(n_hidden_layers)
        return [width] * max(depth, 1)

    if isinstance(hidden_features, Sequence) and not isinstance(hidden_features, (str, bytes)):
        resolved = [int(w) for w in cast(Sequence[int], hidden_features)]
        if not resolved:
            raise ValueError("hidden_features sequence must contain at least one layer width")
        return resolved

    width = int(hidden_features)
    depth = 1 if n_hidden_layers is None else int(n_hidden_layers)
    return [width] * max(depth, 1)


def create_flow_loss(*, reduction: str = "mean", **flow_kwargs: Any) -> "NormalizingFlowLoss":
    """Create a normalizing-flow loss from flow constructor arguments."""
    flow = create_flow_model(**flow_kwargs)
    return NormalizingFlowLoss(flow=flow, reduction=reduction)


def create_contrastive_flow_loss(
    *,
    reduction: str = "mean",
    temperature: float = 1.0,
    margin: float = 0.0,
    **flow_kwargs: Any,
) -> "ContrastiveFlowLoss":
    """Create a contrastive normalizing-flow loss from flow constructor arguments."""
    flow = create_flow_model(**flow_kwargs)
    return ContrastiveFlowLoss(
        flow=flow,
        reduction=reduction,
        temperature=temperature,
        margin=margin,
    )


@register_regression_loss("nflow")
class NormalizingFlowLoss(DistributionLoss):
    """
    Negative Log-Likelihood loss for conditional normalizing flow models using zuko.

    Joint API: ``torchregress.joint.as_joint(loss, context)`` gives its
    :class:`~torchregress.joint.FlowJoint`.

    This loss allows modeling complex multi-dimensional target distributions
    for regression tasks using various normalizing flow architectures. The flow
    is conditioned on the model's output, allowing it to learn target distributions
    that depend on the input.

    Parameters
    ----------
    flow : torch.nn.Module
        A zuko Flow instance (RealNVP, MAF, NSF, etc.).  The flow must be
        created with a context dimension matching the model output.  Use
        :func:`create_flow_model` for a torchregress-friendly constructor
        with sensible defaults.
    reduction : str, default="mean"
        Reduction to apply to the per-sample losses:
        ``"mean"``, ``"sum"``, or ``"none"``.

    Architecture Guidance
    ---------------------
    The flow architecture is created externally and passed to the loss.
    Use :func:`create_flow_model` to construct flows with sensible
    defaults; see its docstring for detailed sweep evidence.

    Recommended minimums (summarised):

    | Parameter | Minimum | Notes |
    |---|---|---|
    | ``hidden_features`` | ``[64, 64]`` | 32-unit layers → overconfident densities |
    | | | under-coverage (0.59→0.66 on diabetes) |
    | ``n_transforms`` | 3 (tabular) | zuko default is 5; 3 is the sweet spot |
    | | | for datasets < 10k samples |
    | ``flow_type`` | ``"nsf"`` | Neural Spline Flow — best per-parameter |

    Scalar vs. multivariate tradeoff
        The [64, 64] / 3-transform configuration improves scalar
        calibration, but the more expressive flow learns tighter joint
        distributions on multivariate data, which can reduce
        JointCoverage.  For joint multivariate intervals, consider
        :class:`GaussianNLLLoss <torchregress.losses.GaussianNLLLoss>`
        if joint calibration is the priority.

    Mathematical Formulation
    ------------------------
    Normalizing flows transform a simple base distribution into a complex target
    distribution through a series of invertible transformations. For conditional
    flows, the transformation depends on context c (model output):

    .. math::

        \\text{NLL} = -\\log p_X(x|c) = -\\log p_Z(f(x|c)) - \\log|\\det(df/dx)|

    where p_Z is the density of the base distribution, f is the invertible
    transformation conditioned on c, and |det(df/dx)| is the absolute determinant
    of the Jacobian.

    Notes
    -----
    - The flow must be a trainable ``nn.Module`` — its parameters are
      trained alongside the model via backpropagation.
    - The model should output context vectors that condition the flow.
    - Different flow types (RealNVP, MAF, NSF) have different modeling
      capacities and computational characteristics.
    - Use :func:`create_flow_model` to construct flows with
      torchregress-friendly naming and validated defaults.
    - :func:`create_flow_loss` is a convenience that creates both the
      flow and the loss in one call.
    - NSF range limit: the rational-quadratic spline is the identity
      outside ``[-5, 5]`` by default, so NSF cannot represent density mass
      beyond that range. Targets wider than the bound trigger a one-time
      ``UserWarning`` - standardize them, widen the bound
      (``create_flow_model(..., bound=recommended_tail_bound(y))``), or use
      ``flow_type="maf"`` (unbounded affine couplings).

    Examples
    --------
    >>> import torch
    >>> from torch import nn
    >>> from torchregress.losses.nflows import NormalizingFlowLoss, create_flow_model
    >>>
    >>> # Create a conditional flow with recommended defaults
    >>> flow = create_flow_model(
    ...     n_features=2,
    ...     context_dim=10,
    ...     n_transforms=3,
    ...     hidden_features=[64, 64],
    ... )
    >>> loss_fn = NormalizingFlowLoss(flow=flow)
    >>>
    >>> # Model outputs context vectors
    >>> class MyModel(nn.Module):
    ...     def __init__(self):
    ...         super().__init__()
    ...         self.net = nn.Linear(5, 10)
    ...     def forward(self, x):
    ...         return self.net(x)
    >>>
    >>> model = MyModel()
    >>> x = torch.randn(32, 5)
    >>> context = model(x)  # [32, 10]
    >>> target = torch.randn(32, 2)  # [32, 2]
    >>> loss = loss_fn(context, target)
    >>> loss.backward()
    """

    def __init__(
        self,
        flow: Module,
        reduction: str = "mean",
    ):
        super().__init__(reduction=reduction)

        if not isinstance(flow, Module):
            raise TypeError(f"flow must be a torch.nn.Module (zuko Flow), got {type(flow)}")

        self.flow = flow
        # One-time range guard state (see forward): spline flows cannot
        # represent mass outside their tail bound, so out-of-range targets
        # silently train toward a collapsed density.
        self._range_warned = False

        # Extract flow configuration for validation
        # Zuko flows store dimensions in the base distribution
        try:
            base_fn = cast(Callable[[], Any], getattr(flow, "base"))
            base_dist = base_fn()
            self.n_features = base_dist.event_shape[0] if len(base_dist.event_shape) > 0 else 1
        except Exception as e:
            raise ValueError(f"Could not extract feature dimension from flow: {e}")

        # Try to get context dimension - check if it was added by create_flow_model
        self.context_dim = getattr(flow, "context", None)  # May be None if not set

    def _warn_once_for_spline_range(self, target: Tensor) -> None:
        """Warn once when NSF targets exceed the spline tail bound.

        zuko's rational-quadratic spline is the identity outside
        ``[-B, B]`` (``B = 5`` unless ``create_flow_model(bound=...)``), so a spline
        flow cannot place density mass there: training on wider-range targets silently
        collapses toward the bound edge (observed: sbibm gaussian_mixture
        posterior at -9.3 → C2ST 1.0 at matched budget where unbounded MAF
        reaches 0.95). Standardize targets, or use ``flow_type="maf"`` for
        wide-range densities.
        """
        if self._range_warned:
            return
        # Spline flows: zuko's NSF (fixed bound) and the flows that record
        # ``tail_bound`` (BoundedNSF, spline TransformerFlow).
        is_zuko_nsf = NSF is not None and isinstance(self.flow, NSF)
        if not is_zuko_nsf and not hasattr(self.flow, "tail_bound"):
            return
        tail_bound = float(getattr(self.flow, "tail_bound", DEFAULT_TAIL_BOUND))
        try:
            out_of_range = bool((target.detach().abs() > tail_bound).any())
        except Exception:
            return
        if out_of_range:
            import warnings

            warnings.warn(
                f"NormalizingFlowLoss: |target| exceeds {tail_bound:g} but the NSF "
                f"spline tail bound is [-{tail_bound:g}, {tail_bound:g}] (identity "
                "outside). Density mass outside the bound is unrepresentable - "
                "standardize targets, widen the bound with "
                "create_flow_model(bound=recommended_tail_bound(y)), or use "
                "flow_type='maf'.",
                UserWarning,
                stacklevel=3,
            )
            self._range_warned = True

    def _extract_distribution_parameters(self, y_pred: Tensor) -> Tensor:
        """
        Extract context from model predictions.

        Args:
            y_pred: Model predictions serving as context for the flow
                    Shape: [batch_size, context_dim]

        Returns:
            Context tensor for conditioning the flow
        """
        return y_pred

    def distribution(self, y_pred: Tensor) -> Any:
        """Return the conditional distribution induced by ``y_pred`` context."""
        context = self._extract_distribution_parameters(y_pred)
        if self.context_dim is None and context.numel() > 0:
            self.context_dim = context.shape[-1] if context.dim() > 0 else 0
        if self.context_dim is not None and self.context_dim > 0:
            return cast(Any, self.flow(context))
        return cast(Any, self.flow())

    def log_prob(self, y_pred: Tensor, target: Tensor) -> Tensor:
        """Return per-sample log probability for ``target`` under the flow."""
        if target.dim() == 1:
            target = target.unsqueeze(-1)
        if target.shape[-1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features in target, got {target.shape[-1]}"
            )
        dist = self.distribution(y_pred)
        return cast(Tensor, dist.log_prob(target))

    def _sample_tensor(self, y_pred: Tensor, n_samples: int) -> Tensor:
        samples = self.sample(y_pred, n_samples=n_samples)
        if samples.dim() == 2:
            return samples.unsqueeze(1)
        return samples

    def quantile(
        self,
        y_pred: Tensor,
        levels: Tensor | list[float] | tuple[float, ...],
        *,
        n_samples: int = 512,
    ) -> Tensor:
        """Approximate scalar predictive quantiles using flow samples."""
        if self.n_features != 1:
            raise ValueError("quantile currently only supports scalar normalizing-flow targets")
        level_tensor = torch.as_tensor(levels, dtype=y_pred.dtype, device=y_pred.device).reshape(-1)
        level_tensor = level_tensor.clamp(0.0, 1.0)
        samples = self._sample_tensor(y_pred, n_samples=n_samples)[..., 0]
        sorted_samples = torch.sort(samples, dim=1).values
        n_draws = sorted_samples.shape[1]
        if n_draws <= 1:
            return sorted_samples.expand(-1, level_tensor.numel())
        positions = level_tensor * float(n_draws - 1)
        lower_idx = torch.floor(positions).long().clamp(0, n_draws - 1)
        upper_idx = torch.ceil(positions).long().clamp(0, n_draws - 1)
        weight = (positions - lower_idx.to(positions.dtype)).view(1, -1)
        lower = sorted_samples.index_select(1, lower_idx)
        upper = sorted_samples.index_select(1, upper_idx)
        return lower + (upper - lower) * weight

    def cdf(
        self,
        y_pred: Tensor,
        values: Tensor,
        *,
        n_samples: int = 512,
    ) -> Tensor:
        """Approximate scalar predictive CDF values using flow samples."""
        if self.n_features != 1:
            raise ValueError("cdf currently only supports scalar normalizing-flow targets")
        value_tensor = values
        squeeze_last = False
        if value_tensor.dim() == 1:
            value_tensor = value_tensor.unsqueeze(-1)
            squeeze_last = True
        elif value_tensor.dim() == 2 and value_tensor.shape[-1] == 1:
            squeeze_last = True
        samples = self._sample_tensor(y_pred, n_samples=n_samples)[..., 0]
        cdf = (samples.unsqueeze(-1) <= value_tensor.unsqueeze(1)).to(samples.dtype).mean(dim=1)
        return cdf.squeeze(-1) if squeeze_last else cdf

    def _calculate_nll(
        self,
        target: Tensor,
        context: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Calculate negative log-likelihood for the conditional flow model.

        Args:
            target: Target values [batch_size, n_features]
            context: Context vectors from model [batch_size, context_dim]
            mask: Optional mask [batch_size, n_features]

        Returns:
            Negative log-likelihood [batch_size]
        """
        del mask
        return cast(Tensor, -self.log_prob(context, target))

    @staticmethod
    def _sample_mask(mask: Optional[Tensor], target: Tensor) -> Optional[Tensor]:
        """Collapse masks to the sample dimension and reject partial feature masking."""
        if mask is None:
            return None
        if mask.shape[0] != target.shape[0]:
            raise ValueError("mask batch dimension must match target batch dimension")
        mask_bool = mask.bool()
        if mask_bool.dim() == 1:
            return mask_bool
        flattened = mask_bool.reshape(mask_bool.shape[0], -1)
        row_all = flattened.all(dim=1)
        row_any = flattened.any(dim=1)
        if not torch.equal(row_all, row_any):
            raise ValueError(
                "NormalizingFlowLoss only supports sample-level masks; "
                "feature-wise masking is not valid for joint flow densities"
            )
        return row_all

    @staticmethod
    def _mask_invalid_samples(target: Tensor, sample_mask: Optional[Tensor]) -> Tensor:
        """Replace fully masked samples with zeros to avoid NaNs during ignored evaluations."""
        if sample_mask is None:
            return target
        expand_shape = (sample_mask.shape[0],) + (1,) * max(target.dim() - 1, 0)
        expanded = sample_mask.reshape(expand_shape)
        return torch.where(expanded, target, torch.zeros_like(target))

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        """
        Calculate normalizing flow negative log-likelihood loss.

        Args:
            y_pred: Context from model [batch_size, context_dim]
            target: Ground truth values [batch_size, n_features]
            mask: Optional boolean mask [batch_size, n_features]
            weights: Optional sample weights [batch_size]

        Returns:
            Negative log-likelihood loss

        Raises:
            ValueError: If shapes don't match expected dimensions
        """
        # Validate target shape
        target_feature_dim = 1 if target.dim() == 1 else target.shape[-1]
        if target_feature_dim != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features in target, got {target_feature_dim}"
            )

        # Infer and store context_dim on first forward pass
        if self.context_dim is None and y_pred.numel() > 0:
            self.context_dim = y_pred.shape[-1] if y_pred.dim() > 0 else 0

        self._warn_once_for_spline_range(target)

        sample_mask = self._sample_mask(mask, target)
        target_eval = self._mask_invalid_samples(target, sample_mask)

        # Extract context
        context = self._extract_distribution_parameters(y_pred)

        # Calculate negative log-likelihood
        nll = self._calculate_nll(target_eval, context, sample_mask)

        # Unified BaseLoss policy (A9): masked samples are zero-filled under
        # 'none', the weighted mean is normalised by the sum of the weights,
        # and per-feature [B, D] weights are averaged to one weight per sample.
        return self._reduce(nll, sample_mask, weights)

    def sample(self, y_pred: Tensor, n_samples: int = 1) -> Tensor:
        """
        Generate samples from the conditional flow distribution.

        Args:
            y_pred: Context from model [batch_size, context_dim]
            n_samples: Number of samples to generate per input
                Default: 1

        Returns:
            Samples [batch_size, n_samples, n_features] or [batch_size, n_features] if n_samples=1
        """
        batch_size = y_pred.shape[0]
        if self.context_dim is None and y_pred.numel() > 0:
            # Same inference as ``distribution``.
            self.context_dim = y_pred.shape[-1] if y_pred.dim() > 0 else 0
        conditional = self.context_dim is not None and self.context_dim > 0
        rows = batch_size * n_samples
        if rows <= _SAMPLE_CHUNK_ROWS:
            samples = self._sample_block(y_pred, n_samples, conditional)
        elif conditional:
            # Bounded blocks of contexts x draws: each block's inverse-transform
            # garbage is collected before the next starts, so peak memory does
            # not grow with the request.
            per_block = max(1, _SAMPLE_CHUNK_ROWS // n_samples)
            draw_block = min(n_samples, _SAMPLE_CHUNK_ROWS)
            parts = []
            for context_chunk in y_pred.split(per_block):
                draws = [
                    self._sample_block(context_chunk, min(draw_block, n_samples - k), True)
                    for k in range(0, n_samples, draw_block)
                ]
                draws = [d.unsqueeze(1) if d.dim() == 2 else d for d in draws]
                parts.append(torch.cat(draws, dim=1))
            samples = torch.cat(parts, dim=0)
            if n_samples == 1:
                samples = samples.squeeze(1)
        else:
            per_block = max(1, _SAMPLE_CHUNK_ROWS // n_samples)
            parts = [
                self._sample_block(
                    y_pred[:0], n_samples, False, n_rows=min(per_block, batch_size - k)
                )
                for k in range(0, batch_size, per_block)
            ]
            samples = torch.cat(parts, dim=0)
        return cast(Tensor, samples)

    def _sample_block(
        self,
        y_pred: Tensor,
        n_samples: int,
        conditional: bool,
        n_rows: Optional[int] = None,
    ) -> Tensor:
        """One sampling call; ``n_rows`` replaces the batch size when unconditional."""
        batch_size = y_pred.shape[0] if n_rows is None else n_rows
        # Sampling inverts the flow; the inverse transforms zuko builds per call
        # (and per autoregressive pass) form reference cycles that would keep
        # their spline parameters - about 11 KiB per 6-D NSF draw - on the
        # device until Python's cyclic GC happens to run.
        with _collect_transform_cycles():
            dist = self.distribution(y_pred)
            if conditional:
                if n_samples == 1:
                    samples = cast(Tensor, dist.sample((1,))).transpose(0, 1).squeeze(1)
                else:
                    samples = cast(Tensor, dist.sample((n_samples,))).transpose(0, 1)
            else:
                if n_samples == 1:
                    samples = cast(Tensor, dist.sample((batch_size,)))
                else:
                    samples = cast(Tensor, dist.sample((batch_size, n_samples)))
            del dist
        return cast(Tensor, samples)


@register_regression_loss("contrastive_nflow")
class ContrastiveFlowLoss(NormalizingFlowLoss):
    """
    Contrastive likelihood-ratio loss for parameter-conditioned normalizing flows.

    This loss extends :class:`NormalizingFlowLoss` from plain conditional density
    estimation to ranking-style training. Each observed target is scored under:

    - a ``positive`` context corresponding to the generating parameter setting, and
    - one or more ``negative`` contexts corresponding to alternative hypotheses.

    The loss is a multiclass InfoNCE-style objective over flow log-likelihoods:

    .. math::

        \\mathcal{L}(x, c^+, \\{c^-_k\\}) =
        -\\log \\frac{\\exp((\\log p(x \\mid c^+) - m)/T)}
        {\\exp((\\log p(x \\mid c^+) - m)/T) + \\sum_k \\exp(\\log p(x \\mid c^-_k)/T)}

    where ``T`` is the temperature and ``m`` is an optional positive-class margin.

    **Interpretation.**  This is a contrastive likelihood-ratio/ranking
    objective: for ``T = 1`` and ``m = 0`` it is the binary (one negative) or
    multiclass (several negatives) neural-ratio-estimation (NRE) loss written
    with normalizing-flow log-densities, and the score difference
    ``log p(x|c+) - log p(x|c-)`` estimates the log likelihood ratio between the
    two hypotheses (up to a constant offset in ``x``).  For ``T != 1`` the
    objective is a tempered contrastive ranking score, not a calibrated
    likelihood ratio; ``m != 0`` acts like a log prior-odds offset only in the
    ``T = 1`` case.  Use :attr:`likelihood_ratio_mode` to check whether the
    instance is in the likelihood-ratio regime; see ``docs/losses/nflows.md``
    and ``docs/losses/nre.md`` for the statistical caveats.  For a dedicated
    classifier-based NRE loss (cheaper, no flow Jacobians) see
    :class:`torchregress.losses.nre.NeuralRatioLoss`.

    This is useful when the downstream task is parameter estimation or robust
    hypothesis ranking under nuisance/domain-shift conditions rather than generic
    density modeling alone.  It is *not* the contrastive density-shaping
    objective of Elsharkawy & Kahn (2025); see the guide for the distinction.
    """

    def __init__(
        self,
        flow: Module,
        reduction: str = "mean",
        *,
        temperature: float = 1.0,
        margin: float = 0.0,
        chunk_size: int | None = None,
    ) -> None:
        super().__init__(flow=flow, reduction=reduction)
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if margin < 0:
            raise ValueError(f"margin must be >= 0, got {margin}")
        if chunk_size is not None and (
            isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1
        ):
            raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size!r}")
        self.temperature = float(temperature)
        self.margin = float(margin)
        self.chunk_size = chunk_size

    @property
    def likelihood_ratio_mode(self) -> bool:
        """Whether scores are a (tempered) likelihood-ratio estimate.

        ``True`` only for ``temperature == 1`` and ``margin == 0``.  Outside
        that regime the objective is a contrastive ranking score: ``margin``
        shifts the positive class and ``temperature`` re-scales the log-ratios,
        so :meth:`log_likelihood_ratio` should not be interpreted as a
        calibrated likelihood ratio.
        """
        return self.temperature == 1.0 and self.margin == 0.0

    def _prepare_negative_context(
        self,
        negative_context: Tensor,
        batch_size: int,
        *,
        shared_negative_context: bool | None = None,
    ) -> Tensor:
        """Normalize negative-context inputs to shape ``[batch, n_negatives, context_dim]``."""
        context_dim = 0 if self.context_dim is None else int(self.context_dim)
        if negative_context.dim() == 2:
            if negative_context.shape[0] == 0:
                raise ValueError("negative_context must include at least one negative hypothesis")
            if negative_context.shape[-1] != context_dim:
                raise ValueError(
                    "negative_context last dimension must match the positive context dimension"
                )
            if shared_negative_context is None and negative_context.shape[0] == batch_size:
                raise ValueError(
                    "negative_context with shape [N, context_dim] is ambiguous when N matches "
                    "the batch size. Pass [batch, 1, context_dim] for per-sample negatives, "
                    "[1, n_negatives, context_dim] for a shared bank, or set "
                    "shared_negative_context explicitly."
                )
            if shared_negative_context is False:
                if negative_context.shape[0] != batch_size:
                    raise ValueError(
                        "Per-sample negative_context must have batch dimension matching y_pred"
                    )
                return negative_context.unsqueeze(1)
            return negative_context.unsqueeze(0).expand(batch_size, -1, -1)
        if negative_context.dim() == 3:
            if negative_context.shape[1] == 0:
                raise ValueError("negative_context must include at least one negative hypothesis")
            if negative_context.shape[-1] != context_dim:
                raise ValueError(
                    "negative_context last dimension must match the positive context dimension"
                )
            if negative_context.shape[0] == batch_size:
                return negative_context
            if negative_context.shape[0] == 1:
                return negative_context.expand(batch_size, -1, -1)
            raise ValueError(
                "3D negative_context must have shape [batch, n_negatives, context_dim] "
                "or [1, n_negatives, context_dim]"
            )
        raise ValueError(
            "negative_context must have shape [batch, context_dim], "
            "[n_negatives, context_dim], [1, n_negatives, context_dim], "
            "or [batch, n_negatives, context_dim]"
        )

    def negative_log_likelihoods(
        self,
        y_pred: Tensor,
        target: Tensor,
        negative_context: Tensor,
        *,
        shared_negative_context: bool | None = None,
    ) -> Tensor:
        """Return per-sample log-likelihoods under negative contexts."""
        if self.context_dim is None and y_pred.numel() > 0:
            self.context_dim = y_pred.shape[-1] if y_pred.dim() > 0 else 0

        normalized_neg = self._prepare_negative_context(
            negative_context,
            batch_size=y_pred.shape[0],
            shared_negative_context=shared_negative_context,
        )
        batch_size, n_negatives, _ = normalized_neg.shape
        target_matrix = target if target.dim() > 1 else target.unsqueeze(-1)
        if target_matrix.shape[-1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features in target, got {target_matrix.shape[-1]}"
            )
        flat_context = normalized_neg.reshape(batch_size * n_negatives, -1)
        flat_target = (
            target_matrix.unsqueeze(1)
            .expand(-1, n_negatives, -1)
            .reshape(batch_size * n_negatives, -1)
        )
        if self.chunk_size is None or self.chunk_size >= flat_context.shape[0]:
            negative = self.log_prob(flat_context, flat_target)
        else:
            negative = torch.cat(
                [
                    self.log_prob(
                        flat_context[start : start + self.chunk_size],
                        flat_target[start : start + self.chunk_size],
                    )
                    for start in range(0, flat_context.shape[0], self.chunk_size)
                ],
                dim=0,
            )
        return negative.reshape(batch_size, n_negatives)

    def log_likelihood_ratio(
        self,
        y_pred: Tensor,
        target: Tensor,
        negative_context: Tensor,
        *,
        shared_negative_context: bool | None = None,
    ) -> Tensor:
        """Return ``log p(target|positive) - log p(target|negative)`` for each negative context."""
        positive = self.log_prob(y_pred, target).unsqueeze(1)
        negative = self.negative_log_likelihoods(
            y_pred,
            target,
            negative_context,
            shared_negative_context=shared_negative_context,
        )
        return positive - negative

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        """
        Calculate a contrastive flow loss using positive and negative contexts.

        Keyword Args:
            negative_context: Alternative contexts/hypotheses with shape
                ``[batch, context_dim]``, ``[n_negatives, context_dim]``, or
                ``[batch, n_negatives, context_dim]``. Prefer
                ``[batch, n_negatives, context_dim]`` or
                ``[1, n_negatives, context_dim]`` to avoid ambiguity.
            negative_y_pred: Alias for ``negative_context``.
            shared_negative_context: Set to ``True`` to interpret a 2-D
                ``negative_context`` as a shared bank.
        """
        negative_context = cast(
            Optional[Tensor],
            kwargs.pop("negative_context", kwargs.pop("negative_y_pred", None)),
        )
        shared_negative_context = cast(
            Optional[bool],
            kwargs.pop("shared_negative_context", None),
        )
        if negative_context is None:
            raise ValueError("ContrastiveFlowLoss requires negative_context in forward()")

        target_feature_dim = 1 if target.dim() == 1 else target.shape[-1]
        if target_feature_dim != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features in target, got {target_feature_dim}"
            )

        if self.context_dim is None and y_pred.numel() > 0:
            self.context_dim = y_pred.shape[-1] if y_pred.dim() > 0 else 0

        sample_mask = self._sample_mask(mask, target)
        target_eval = self._mask_invalid_samples(target, sample_mask)
        positive_log_prob = self.log_prob(y_pred, target_eval)
        negative_log_prob = self.negative_log_likelihoods(
            y_pred,
            target_eval,
            negative_context,
            shared_negative_context=shared_negative_context,
        )

        pos_score = (positive_log_prob - self.margin) / self.temperature
        neg_score = negative_log_prob / self.temperature
        logits = torch.cat([pos_score.unsqueeze(1), neg_score], dim=1)
        loss = -pos_score + torch.logsumexp(logits, dim=1)

        return self._reduce(loss, sample_mask, weights)
