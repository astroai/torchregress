"""Affine maps of a distribution's outcome (private).

``shift(dist, delta)`` is the law of ``Y + delta`` and ``scale_about(dist, center, k)``
the law of ``center + k * (Y - center)``, for ``Y ~ dist`` and ``k > 0``; ``delta``,
``center`` and ``k`` broadcast against a value of ``Y`` (batch then event axes), like
``dist.mean``; ``onto(dist, source, target)`` is the increasing affine map that sends
the points ``source`` to ``target``. Location-scale families stay
in their family (``loc`` and ``scale`` move, shape parameters stay), wrappers apply the
map to what they wrap, and any other distribution becomes an affine
:class:`~torch.distributions.TransformedDistribution` that keeps ``mean`` and
``variance``. The post-hoc calibrators and the conformal predictors build their outputs
with these. A map with negative factors (:func:`~torchregress.distributions.propagate`) keeps the
families that are symmetric or have a shape for their skew.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Union, cast

import torch
import torch.distributions as D
from torch import Tensor
from torch.distributions import Distribution
from torch.distributions.transforms import AffineTransform
from torch.types import _size

from ..utils.numerics import as_like
from ._recalibrated import Recalibrated, RecalibratedJoint, Rescored, Reweighted
from ._support import Transformed, counts, with_moments
from .empirical import Empirical, Histogram, QuantileDistribution
from .families import GEV, AsymmetricLaplace, JohnsonSU, SinhArcsinh, SkewNormal, SkewT
from .operators import (
    Censored,
    Mixture,
    Truncated,
    _covariance,
    _given_transformed,
    _marginal_transformed,
    _register_condition,
    _register_marginal,
)
from .pytree import _expand_transform, _register
from .student_t_mixture import StudentTMixture

__all__ = ["onto", "scale_about", "shift"]

_Num = Union[Tensor, float]


@dataclass(frozen=True)
class _Map:
    """``y -> center + k * (y - center) + delta`` for locations, ``s -> |k| * s`` for scales."""

    center: _Num = 0.0
    k: _Num = 1.0
    delta: _Num = 0.0
    flips: bool = False  # whether some k may be negative

    def loc(self, t: Tensor) -> Tensor:
        return self.center + self.k * (t - self.center) + self.delta

    def scale(self, t: Tensor) -> Tensor:
        return (abs(self.k) if self.flips else self.k) * t

    def rows(self, t: Tensor) -> Tensor:
        """For the rows (targets) of a triangular factor, whose diagonal stays positive."""
        k = self.k
        if not isinstance(k, Tensor) or not k.dim():
            return self.scale(t)
        out = k.unsqueeze(-1) * t
        return out * k.sign().unsqueeze(-2) if self.flips else out

    def insert_axis(self, event_ndims: int) -> _Map:
        """The same map for values with one more axis just before the ``event_ndims``
        event axes (the component axis of a mixture, the level axis of quantiles)."""

        def pad(v: _Num) -> _Num:
            if isinstance(v, Tensor) and v.dim() > event_ndims:
                return v.unsqueeze(-(event_ndims + 1))
            return v

        return _Map(pad(self.center), pad(self.k), pad(self.delta), self.flips)


_Rule = Callable[[Any, _Map], Distribution]
_RULES: dict[type, _Rule] = {}
# The shape of a skewed family that changes its sign in a mirror; ``kappa`` becomes its inverse.
_TURNS: dict[type, str] = {
    SkewNormal: "alpha",
    SkewT: "alpha",
    JohnsonSU: "gamma",
    SinhArcsinh: "skewness",
    AsymmetricLaplace: "kappa",
}
# The classes whose rule holds for k < 0 as well: symmetric ones, those above, and wrappers that
# apply the map to what they wrap.
_FLIPS = {
    D.Normal,
    D.Laplace,
    D.Cauchy,
    D.StudentT,
    D.Uniform,
    D.Independent,
    D.MultivariateNormal,
    D.LowRankMultivariateNormal,
    D.MixtureSameFamily,
    Mixture,
    StudentTMixture,
    Empirical,
    Transformed,
    *_TURNS,
}

# Location-scale families, with their constructor arguments in order.
_LOC_SCALE: dict[type, Sequence[str]] = {
    D.Normal: ("loc", "scale"),
    D.Laplace: ("loc", "scale"),
    D.Cauchy: ("loc", "scale"),
    D.Gumbel: ("loc", "scale"),
    D.StudentT: ("df", "loc", "scale"),
    **{
        cls: tuple(cls.arg_constraints)
        for cls in (SkewNormal, SkewT, JohnsonSU, SinhArcsinh, GEV, AsymmetricLaplace)
    },
}


def _loc_scale(d: Any, f: _Map) -> Distribution:
    values = {name: getattr(d, name) for name in _LOC_SCALE[type(d)]}
    values |= {"loc": f.loc(values["loc"]), "scale": f.scale(values["scale"])}
    turns = _TURNS.get(type(d)) if f.flips else None
    if turns is not None:
        shape = values[turns]
        mirrored = 1.0 / shape if turns == "kappa" else -shape
        values[turns] = torch.where(as_like(f.k, shape) < 0.0, mirrored, shape)
    return type(d)(**values, validate_args=False)


for _cls in _LOC_SCALE:
    _RULES[_cls] = _loc_scale


def _rule(*classes: type) -> Callable[[_Rule], _Rule]:
    def decorate(fn: _Rule) -> _Rule:
        for cls in classes:
            _RULES[cls] = fn
        return fn

    return decorate


@_rule(D.Uniform)
def _uniform(d: D.Uniform, f: _Map) -> Distribution:
    low, high = f.loc(d.low), f.loc(d.high)
    if f.flips:
        low, high = torch.minimum(low, high), torch.maximum(low, high)
    return D.Uniform(low, high, validate_args=False)


@_rule(D.Independent)
def _independent(d: D.Independent, f: _Map) -> Distribution:
    ndims = d.reinterpreted_batch_ndims
    return D.Independent(_apply(d.base_dist, f), ndims, validate_args=False)


@_rule(D.MultivariateNormal)
def _mvn(d: D.MultivariateNormal, f: _Map) -> Distribution:
    return D.MultivariateNormal(f.loc(d.loc), scale_tril=f.rows(d.scale_tril), validate_args=False)


@_rule(D.LowRankMultivariateNormal)
def _low_rank(d: D.LowRankMultivariateNormal, f: _Map) -> Distribution:
    factor, diag = _Map(k=f.k).rows(d.cov_factor), f.k * f.k * d.cov_diag
    return D.LowRankMultivariateNormal(f.loc(d.loc), factor, diag, validate_args=False)


@_rule(StudentTMixture)
def _student_t_mixture(d: StudentTMixture, f: _Map) -> Distribution:
    f = f.insert_axis(1)
    if d._form == "diag":
        factor = f.scale(d._factor)
    elif d._form == "precision_tril":  # T with the scale matrix T^-T T^-1
        factor = _Map(k=1.0 / f.k, flips=f.flips).rows(d._factor)
    else:
        factor = f.rows(d._factor)
    form: Any = {{"diag": "scale_diag"}.get(d._form, d._form): factor}
    return StudentTMixture(d.log_weights, f.loc(d.loc), df=d.df, validate_args=False, **form)


@_rule(D.MixtureSameFamily)
def _mixture_same_family(d: D.MixtureSameFamily, f: _Map) -> Distribution:
    components = _apply(d.component_distribution, f.insert_axis(len(d.event_shape)))
    return D.MixtureSameFamily(d.mixture_distribution, components, validate_args=False)


@_rule(Mixture)
def _mixture(d: Mixture, f: _Map) -> Distribution:
    return Mixture([_apply(c, f) for c in d.components], d.logits, validate_args=False)


@_rule(Empirical)
def _empirical(d: Empirical, f: _Map) -> Distribution:
    samples = f.loc(d.samples)
    return Empirical(samples, 0, d.event_dims, validate_args=False)


@_rule(QuantileDistribution)
def _quantiles(d: QuantileDistribution, f: _Map) -> Distribution:
    values = f.insert_axis(0).loc(d.values)
    return QuantileDistribution(d.levels, values, validate_args=False)


@_rule(Histogram)
def _histogram(d: Histogram, f: _Map) -> Distribution:
    edges = f.insert_axis(0).loc(d.edges.expand(d.batch_shape + d.edges.shape[-1:]))
    return Histogram(edges, d.probs, validate_args=False)


@_rule(Censored, Truncated)
def _bounded(d: Any, f: _Map) -> Distribution:
    def bound(b: Any) -> Any:
        return None if b is None else f.loc(b)

    return type(d)(_apply(d.base, f), bound(d.low), bound(d.high))


@_rule(Recalibrated)
def _recalibrated(d: Recalibrated, f: _Map) -> Distribution:
    # G(F(T^-1(y))) is G applied to the CDF of T(base): map the base, keep the knots.
    return Recalibrated(_apply(d.base, f), d.maps, d.cell)


@_rule(Reweighted)
def _reweighted(d: Reweighted, f: _Map) -> Distribution:
    return Reweighted(_apply(d.base, f), d.old, d.new, d.log_factor)


@_rule(Rescored)
def _rescored(d: Rescored, f: _Map) -> Distribution:
    return Rescored(_apply(d.base, f), d.scores)


@_rule(RecalibratedJoint)
def _recalibrated_joint(d: RecalibratedJoint, f: _Map) -> Distribution:
    return RecalibratedJoint(_apply(d.base, f), cast(Recalibrated, _recalibrated(d.marginals, f)))


class AffineTransformed(Transformed):
    """``loc + scale * Y`` for ``Y ~ base_dist``, with ``mean`` and ``variance``.

    torch's :class:`~torch.distributions.TransformedDistribution` has neither, which
    chained calibrators need.
    """

    def __init__(
        self,
        base_dist: Distribution,
        transform: AffineTransform,
        validate_args: Any = None,
    ):
        super().__init__(base_dist, [transform], validate_args=validate_args)

    def expand(self, batch_shape: _size, _instance: Any = None) -> AffineTransformed:
        new = self._get_checked_instance(AffineTransformed, _instance)
        return cast(AffineTransformed, super().expand(batch_shape, _instance=new))

    @property
    def _affine(self) -> AffineTransform:
        return cast(AffineTransform, self.transforms[0])

    @property
    def _base(self) -> Any:
        return with_moments(self.base_dist)

    @property
    def _by_quadrature(self) -> bool:
        return bool(getattr(self._base, "_by_quadrature", False))

    def _moments(self) -> tuple[Tensor, Tensor]:
        t, (mean, variance) = self._affine, self._base._moments()
        return t.loc + t.scale * mean, t.scale * t.scale * variance

    @property
    def mean(self) -> Tensor:
        t = self._affine
        return t.loc + t.scale * self._base.mean

    @property
    def variance(self) -> Tensor:
        return self._affine.scale * self._affine.scale * self._base.variance

    @property
    def covariance_matrix(self) -> Tensor:
        cov = _covariance(self.base_dist)
        if cov is None:
            raise NotImplementedError("the base distribution has no closed-form covariance")
        k = as_like(self._affine.scale, cov)
        k = k.expand(self.batch_shape + self.event_shape)
        return cov * k.unsqueeze(-1) * k.unsqueeze(-2)


_FLIPS.add(AffineTransformed)


@_rule(Transformed, AffineTransformed)
def _transformed(d: Any, f: _Map) -> Distribution:
    if type(d) is AffineTransformed:
        t = d._affine
        return _apply(d.base_dist, _Map(k=f.k * t.scale, delta=f.loc(t.loc), flips=True))
    return Transformed(d.base_dist, [*d.transforms, _transform(d, f)], validate_args=False)


@_register_marginal(AffineTransformed)
def _marginal_affine(d: AffineTransformed, idx: list[int], squeeze: bool) -> Distribution:
    part = cast(D.TransformedDistribution, _marginal_transformed(d, idx, squeeze))
    t = cast(AffineTransform, part.transforms[0])
    return _apply(part.base_dist, _Map(k=t.scale, delta=t.loc, flips=True))


_register_condition(AffineTransformed)(_given_transformed)


def _transform(d: Distribution, f: _Map) -> AffineTransform:
    loc = f.center + f.delta - f.k * f.center  # y -> loc + k * y
    return AffineTransform(loc, f.k, event_dim=len(d.event_shape))


def _apply(d: Distribution, f: _Map) -> Distribution:
    rule = _RULES.get(type(d))
    whole = counts(d) and type(d) is not D.Independent  # counts stay whole numbers
    if rule is None or whole or (f.flips and type(d) not in _FLIPS):
        return AffineTransformed(d, _transform(d, f), validate_args=False)
    return rule(d, f)


def shift(dist: Distribution, delta: _Num) -> Distribution:
    """The law of ``Y + delta`` for ``Y ~ dist``."""
    return _apply(dist, _Map(delta=delta))


def scale_about(dist: Distribution, center: _Num, k: _Num) -> Distribution:
    """The law of ``center + k * (Y - center)`` for ``Y ~ dist``, with ``k > 0``."""
    return _apply(dist, _Map(center=center, k=k))


def onto(
    dist: Distribution, source: tuple[Tensor, Tensor], target: tuple[Tensor, Tensor]
) -> Distribution:
    """The law of ``T(Y)`` for ``Y ~ dist``, where ``T`` is the increasing affine map
    with ``T(source[0]) = target[0]`` and ``T(source[1]) = target[1]``.

    Neither interval may have a negative width; all four bounds broadcast against a value of
    ``Y``. Where the source is a point, no map stretches it: ``T`` then shifts it to the
    middle of the target.
    """
    (s0, s1), (t0, t1) = source, target
    point = s1 == s0
    k = torch.where(point, 1.0, (t1 - t0) / torch.where(point, 1.0, s1 - s0))
    start = torch.where(point, 0.5 * (t0 + t1), t0)
    return _apply(dist, _Map(center=s0, k=k, delta=start - s0))


def _register_affine() -> None:
    def parts(d: AffineTransformed) -> tuple[Sequence[str], list[Any], Any]:
        base = d.base_dist
        transform, _ = _expand_transform(d._affine, base.batch_shape + base.event_shape)
        return ("base_dist", "transforms[0]"), [base, transform], None

    def build(children: list[Any], context: Any) -> Any:
        return AffineTransformed(children[0], children[1], validate_args=False)

    _register(AffineTransformed, parts, build)


_register_affine()
