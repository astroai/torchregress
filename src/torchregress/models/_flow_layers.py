"""Flow layers of zuko, made stable to sample and faster to invert (private).

Parameters, masks and state-dict keys are zuko's. The changes:

- an autoregressive layer reads the context once per row, whatever the number of draws, and
  its inverse evaluates each hidden unit and each spline once
  (:class:`_GroupedAutoregressiveTransform`);
- the knots of a spline do not need a softmax (:class:`_SplineTransform`);
- the affine flows bound the log-scale of a layer and what its conditioner sees, so a
  far-tail draw does not blow up through the layers (:class:`StableMAF`,
  :class:`StableRealNVP`);
- the domain of the splines and polynomials is a parameter (:class:`SplineFlow`,
  :class:`BernsteinFlow`), and :func:`centre` puts the targets in it;
- the Bernstein polynomial flow is exactly the identity outside its domain.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.distributions import Transform, constraints
from zuko.distributions import DiagNormal  # type: ignore[import-untyped]
from zuko.flows import (  # type: ignore[import-untyped]
    BPF,
    MAF,
    Flow,
    GeneralCouplingTransform,
    MaskedAutoregressiveTransform,
    RealNVP,
    UnconditionalDistribution,
)
from zuko.lazy import UnconditionalTransform  # type: ignore[import-untyped]
from zuko.nn import MaskedLinear  # type: ignore[import-untyped]
from zuko.transforms import (  # type: ignore[import-untyped]
    AutoregressiveTransform,
    BoundedBernsteinTransform,
    DependentTransform,
    MonotonicAffineTransform,
    MonotonicRQSTransform,
    MonotonicTransform,
)
from zuko.utils import unpack  # type: ignore[import-untyped]

# Affine layers: soft bound on the log-scale (zuko's default allows a 1000x stretch per
# layer), and half-width beyond which their conditioners see clipped inputs.
_LOG_SCALE_BOUND = 3.0
_CONDITIONER_BOUND = 10.0


def soft_clip(x: Tensor, bound: float) -> Tensor:
    """``x / sqrt(1 + (x / bound)^2)``: the identity near 0, within ``(-bound, bound)``."""
    return x * torch.rsqrt(1.0 + (x / bound).square())


def standard_normal(features: int) -> Any:
    """A standard normal base whose parameters are buffers."""
    return UnconditionalDistribution(
        DiagNormal, loc=torch.zeros(features), scale=torch.ones(features), buffer=True
    )


# ---------------------------------------------------------------------------
# Autoregressive layers with a grouped inverse
# ---------------------------------------------------------------------------

# Activations applied unit by unit, so a subset of a layer can be evaluated alone.
_ELEMENTWISE = (
    nn.ReLU,
    nn.ELU,
    nn.SiLU,
    nn.GELU,
    nn.Tanh,
    nn.LeakyReLU,
    nn.Softplus,
    nn.Sigmoid,
)


def _conditioner_plan(layer: Any, device: torch.device) -> dict[str, Any] | None:
    """Evaluation order of the units of a MADE conditioner, ``None`` if it is not a plain one.

    The rank of a unit is the number of sweeps after which all the coordinates it depends on
    are known: 0 for a unit that sees the context only, ``1 + max(order of its inputs)``
    otherwise. The plan is kept on the layer and rebuilt when the device, the order or a mask
    changes (``load_state_dict`` can replace them). It is built outside inference mode, so
    that a later differentiable inverse can use its index tensors.
    """
    modules = list(layer.hyper)
    masks = [m.mask for m in modules if isinstance(m, MaskedLinear)]
    cached = getattr(layer, "_grouped_plan", None)
    if (
        cached is not None
        and cached["device"] == device
        and (layer.order is None) == (cached["order"] is None)
        and (layer.order is None or torch.equal(layer.order, cached["order"]))
        and len(masks) == len(cached["masks"])
        and all(torch.equal(a, b) for a, b in zip(masks, cached["masks"], strict=True))
    ):
        return cast(dict[str, Any] | None, cached["plan"])
    with torch.inference_mode(False):
        plan = _build_plan(layer, modules, device)
        layer._grouped_plan = {
            "device": device,
            "order": None if layer.order is None else layer.order.clone(),
            "masks": [mask.clone() for mask in masks],
            "plan": plan,
        }
    return plan


def _build_plan(layer: Any, modules: list[Any], device: torch.device) -> dict[str, Any] | None:
    plain = (
        layer.order is not None
        and len(modules) % 2 == 1
        and all(isinstance(m, MaskedLinear) for m in modules[0::2])
        and all(isinstance(m, _ELEMENTWISE) for m in modules[1::2])
    )
    if not plain:
        return None
    order = layer.order.to(device)
    features, total = int(order.numel()), int(layer.total)
    linears, activations = modules[0::2], modules[1::2]
    rank = torch.zeros(linears[0].mask.shape[1], dtype=torch.long, device=device)
    rank[:features] = order + 1
    units = []
    for linear in linears:
        rank = (linear.mask.to(device) * rank).amax(dim=-1)  # [units of this layer]
        units.append([(rank == k).nonzero().squeeze(-1) for k in range(layer.passes)])
    if not bool((rank.reshape(features, total) <= order.unsqueeze(-1)).all()):
        return None
    offsets = torch.arange(total, device=device)
    groups = [(order == k).nonzero().squeeze(-1) for k in range(layer.passes)]
    return {
        "linears": linears,
        "activations": activations,
        "hidden_units": units[:-1],
        "groups": groups,
        "rows": [(g.unsqueeze(-1) * total + offsets).reshape(-1) for g in groups],
        "place": torch.cat(groups).argsort(),
    }


class _GroupedAutoregressiveTransform(AutoregressiveTransform):  # type: ignore[misc]
    r"""Autoregressive transform whose inverse evaluates every unit and spline once.

    zuko inverts :math:`y_i = f(x_i \mid x_{<i})` with one sweep per target, and every sweep
    runs the whole conditioner and inverts the transform of every coordinate, although sweep
    ``k`` only fixes the coordinates of order ``k``. For a plain MADE conditioner, this
    inverse evaluates a hidden unit in the sweep where its inputs become known and keeps it,
    and the output layer and the univariate transform for the coordinates of order ``k``
    only. The map is the same, because the masks make the parameters of order ``k``
    independent of everything not known yet. Any other conditioner uses zuko's inverse.
    """

    def __init__(self, layer: Any, c: Tensor | None) -> None:
        super().__init__(partial(layer.meta, c), layer.passes)
        self._layer = layer
        self._context = c

    def _inverse(self, y: Tensor) -> Tensor:
        layer, c = self._layer, self._context
        plan = _conditioner_plan(layer, y.device)
        if plan is None:
            return cast(Tensor, super()._inverse(y))
        weights = [linear.mask * linear.weight for linear in plan["linears"]]
        biases = [linear.bias for linear in plan["linears"]]
        given = None
        if c is not None:  # zuko broadcasts the context against ``y``; so does this inverse
            batch = torch.broadcast_shapes(y.shape[:-1], c.shape[:-1])
            y = y.expand(*batch, y.shape[-1])
            given = nn.functional.linear(c, weights[0][:, y.shape[-1] :])

        def units(depth: int, rows: Tensor, known: Tensor, below: Tensor) -> Tensor:
            """The ``rows`` of a layer, from the ``known`` units of the one below."""
            value = nn.functional.linear(below, weights[depth][rows][:, known], biases[depth][rows])
            return value if depth or given is None else value + given[..., rows]

        # The solved coordinates, then the units of each hidden layer, sweep by sweep.
        found: list[list[Tensor]] = [[y[..., :0]] for _ in weights]
        names: list[list[Tensor]] = [[plan["place"][:0]] for _ in weights]
        for k in range(layer.passes):
            below, known = layer._conditioner_input(torch.cat(found[0], -1)), torch.cat(names[0])
            for depth, activation in enumerate(plan["activations"]):
                rows = plan["hidden_units"][depth][k]
                found[depth + 1].append(activation(units(depth, rows, known, below)))
                names[depth + 1].append(rows)
                below, known = torch.cat(found[depth + 1], -1), torch.cat(names[depth + 1])
            phi = units(len(weights) - 1, plan["rows"][k], known, below)
            phi = unpack(phi.unflatten(-1, (-1, int(layer.total))), layer.shapes)
            group = plan["groups"][k]
            found[0].append(layer.univariate(*phi)._inverse(y[..., group]))
            names[0].append(group)
        return torch.cat(found[0], -1)[..., plan["place"]]


class _GroupedInverseAutoregressiveTransform(MaskedAutoregressiveTransform):  # type: ignore[misc]
    """zuko's MADE layer with the inverse of :class:`_GroupedAutoregressiveTransform`."""

    def _conditioner_input(self, x: Tensor) -> Tensor:
        """What the conditioner sees of the autoregressive inputs."""
        return x

    def meta(self, c: Tensor | None, x: Tensor) -> Any:
        first, *others = self.hyper
        weight = first.mask * first.weight
        hidden = self._conditioner_input(x)
        hidden = nn.functional.linear(hidden, weight[:, : x.shape[-1]], first.bias)
        if c is not None:  # once per row, whatever the number of draws
            hidden = hidden + nn.functional.linear(c, weight[:, x.shape[-1] :])
        for module in others:
            hidden = module(hidden)
        phi = unpack(hidden.unflatten(-1, (-1, self.total)), self.shapes)
        return DependentTransform(self.univariate(*phi), 1)

    def forward(self, c: Tensor | None = None) -> Any:
        return _GroupedAutoregressiveTransform(self, c)


def use_grouped_inverse(flow: nn.Module) -> None:
    """Give every plain zuko MADE layer of ``flow`` the grouped inverse, in place."""
    for layer in getattr(getattr(flow, "transform", None), "transforms", ()):
        if type(layer) is MaskedAutoregressiveTransform:
            layer.__class__ = _GroupedInverseAutoregressiveTransform


# ---------------------------------------------------------------------------
# Affine flows
# ---------------------------------------------------------------------------


class _SoftClippedAutoregressiveTransform(_GroupedInverseAutoregressiveTransform):
    """MADE layer whose conditioner sees ``soft_clip(x_<i)`` instead of ``x_<i``.

    It is still an exact autoregressive bijection. Without the clip, sampling is unstable: a
    far-tail draw makes the ReLU conditioner extrapolate to a large shift and a small scale,
    the next coordinate is larger still, and the error compounds over coordinates and layers
    (samples of 1e11 and beyond from a flow with a sound test likelihood).
    """

    def __init__(self, *args: Any, conditioner_bound: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.conditioner_bound = float(conditioner_bound)

    def _conditioner_input(self, x: Tensor) -> Tensor:
        return soft_clip(x, self.conditioner_bound)


class _SoftClippedCouplingTransform(GeneralCouplingTransform):  # type: ignore[misc]
    """Coupling layer whose conditioner sees soft-clipped inputs, for the same reason."""

    def __init__(self, *args: Any, conditioner_bound: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.conditioner_bound = float(conditioner_bound)

    def meta(self, c: Tensor | None, x: Tensor) -> Any:
        return super().meta(c, soft_clip(x, self.conditioner_bound))


class AffineTransform(MonotonicAffineTransform):  # type: ignore[misc]
    """zuko's affine map, which also takes values with fewer batch axes than its parameters."""

    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        return cast(Tensor, self.log_scale.expand(y.shape))


def _affine(slope: float, kwargs: dict[str, Any]) -> Any:
    if "univariate" in kwargs:
        return kwargs.pop("univariate")
    if not 0.0 < float(slope) < 1.0:
        raise ValueError("slope must lie in (0, 1)")
    return partial(AffineTransform, slope=float(slope))


class StableMAF(MAF):  # type: ignore[misc]
    """Masked autoregressive flow with a bounded log-scale (``-log(slope)``) per layer and a
    clipped conditioner input."""

    def __init__(
        self,
        features: int,
        context: int = 0,
        transforms: int = 3,
        randperm: bool = False,
        slope: float = math.exp(-_LOG_SCALE_BOUND),
        conditioner_bound: float = _CONDITIONER_BOUND,
        **kwargs: Any,
    ) -> None:
        univariate = _affine(slope, kwargs)
        orders = [torch.arange(features), torch.flipud(torch.arange(features))]
        # With one feature zuko builds a context-only layer, which has nothing to clip.
        clip = {"conditioner_bound": conditioner_bound} if features > 1 else {}
        layer: Any = (
            _SoftClippedAutoregressiveTransform if features > 1 else MaskedAutoregressiveTransform
        )
        layers = [
            layer(
                features=features,
                context=context,
                order=torch.randperm(features) if randperm else orders[i % 2],
                univariate=univariate,
                **clip,
                **kwargs,
            )
            for i in range(transforms)
        ]
        Flow.__init__(self, layers, standard_normal(features))


class StableRealNVP(RealNVP):  # type: ignore[misc]
    """Affine coupling flow with the bounds of :class:`StableMAF`."""

    def __init__(
        self,
        features: int,
        context: int = 0,
        transforms: int = 3,
        randmask: bool = False,
        slope: float = math.exp(-_LOG_SCALE_BOUND),
        conditioner_bound: float = _CONDITIONER_BOUND,
        **kwargs: Any,
    ) -> None:
        univariate = _affine(slope, kwargs)
        clip = {"conditioner_bound": conditioner_bound} if features > 1 else {}
        layer: Any = _SoftClippedCouplingTransform if features > 1 else GeneralCouplingTransform
        order = torch.randperm if randmask else torch.arange
        layers = [
            layer(
                features=features,
                context=context,
                mask=order(features) % 2 == i % 2,
                univariate=univariate,
                **clip,
                **kwargs,
            )
            for i in range(transforms)
        ]
        Flow.__init__(self, layers, standard_normal(features))


# ---------------------------------------------------------------------------
# Spline and polynomial flows
# ---------------------------------------------------------------------------


class _AsinhTransform(Transform):
    """``2 asinh(y / 2)``: the identity near 0, a logarithm far from it.

    A bounded range then holds 12 times the values, and what lies beyond has the tails of a
    log-normal, not of a normal.
    """

    domain = codomain = constraints.real
    bijective = True
    sign = 1

    def _call(self, x: Tensor) -> Tensor:
        return 2 * (x / 2).asinh()

    def _inverse(self, y: Tensor) -> Tensor:
        return 2 * (y / 2).sinh()

    def log_abs_det_jacobian(self, x: Tensor, y: Tensor) -> Tensor:
        half = y.abs() / 2  # -log cosh(y / 2), without a square that overflows
        return math.log(2.0) - half - nn.functional.softplus(-2 * half)


def centre(flow: Flow, features: int, context: int, hidden_features: list[int]) -> None:
    """Put two layers before the bounded ones of ``flow``: a location and a scale of each
    target, given the context and the targets before it, and :class:`_AsinhTransform`."""
    affine = StableMAF(features, context, 1, hidden_features=hidden_features)
    layers = flow.transform.transforms
    layers.insert(0, UnconditionalTransform(_AsinhTransform))
    layers.insert(0, affine.transform.transforms[0])


class _SplineTransform(MonotonicRQSTransform):  # type: ignore[misc]
    """zuko's spline. Its knots are the running sum of the exponentials divided by the last one:
    a softmax over a few bins is slow, and not needed for the bounded logits."""

    def __init__(
        self, widths: Tensor, heights: Tensor, derivatives: Tensor, bound: float, slope: float
    ) -> None:
        Transform.__init__(self)
        limit = abs(math.log(slope))
        logits = torch.stack([widths, heights])
        edges = (logits / (1.0 + (2.0 / limit) * logits.abs())).exp().cumsum(-1)
        edges = nn.functional.pad(edges, (1, 0))
        self.horizontal, self.vertical = bound * (2.0 * edges / edges[..., -1:] - 1.0)
        derivatives = derivatives / (1.0 + derivatives.abs() / limit)
        self.derivatives = nn.functional.pad(derivatives, (1, 1)).exp()


class SplineFlow(MAF):  # type: ignore[misc]
    """Neural spline flow on ``[-bound, bound]``, the identity outside (zuko fixes 5)."""

    def __init__(
        self,
        features: int,
        context: int = 0,
        bins: int = 8,
        slope: float = 1e-3,
        bound: float = 5.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            features=features,
            context=context,
            univariate=partial(_SplineTransform, slope=slope, bound=bound),
            shapes=[(bins,), (bins,), (bins - 1,)],
            **kwargs,
        )


class _IdentityTailBernsteinTransform(BoundedBernsteinTransform):  # type: ignore[misc]
    """Bounded Bernstein polynomial with continuous, exact identity tails.

    zuko's transform anchors at the true endpoints, but its extrapolation subtracts the
    tolerance of the inverse solver, which shifts the tails and makes jumps.
    """

    def f(self, x: Tensor) -> Tensor:
        unit = (x + self.bound) / (2 * self.bound)
        interior = (unit > 0) & (unit < 1)
        # The branch that is not used still needs an interior value: its gradient must be finite.
        weight = torch.where(interior, unit, torch.full_like(unit, 0.5)).unsqueeze(-1)
        # de Casteljau evaluation avoids the cancellation of a Beta density near the endpoints.
        polynomial = self.theta
        for _ in range(self.order):
            polynomial = torch.lerp(polynomial[..., :-1], polynomial[..., 1:], weight)
        return cast(Tensor, torch.where(interior, polynomial.squeeze(-1), x))

    def _inverse(self, y: Tensor) -> Tensor:
        outside = (y <= -self.bound) | (y >= self.bound)
        return cast(Tensor, torch.where(outside, y, MonotonicTransform._inverse(self, y)))


class BernsteinFlow(BPF):  # type: ignore[misc]
    """Bernstein polynomial flow on ``[-bound, bound]``, exactly the identity outside."""

    def __init__(
        self,
        features: int,
        context: int = 0,
        degree: int = 16,
        bound: float = 5.0,
        **kwargs: Any,
    ) -> None:
        if degree < 1:
            raise ValueError("degree must be at least 1")
        MAF.__init__(
            self,
            features=features,
            context=context,
            univariate=partial(_IdentityTailBernsteinTransform, bound=bound),
            shapes=[(degree + 1,)],
            **kwargs,
        )
