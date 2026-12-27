r"""Operators on predictive distributions.

:func:`mixture`, :func:`convolve`, :func:`censor`, :func:`truncate`, :func:`marginal` and
:func:`condition`, like :func:`~torchregress.distributions.propagate`, take and return a
:class:`torch.distributions.Distribution`.
Where a closed form exists the result is an ordinary torch family; otherwise it
is a small wrapper (:class:`Mixture`, :class:`Convolved`, :class:`Censored`,
:class:`Truncated`) that every loss, metric and the CRPS registry accepts.

Training with known label noise and upper limits then reads::

    nll(censor(convolve(model(x), Normal(0.0, sigma)), low=limit), y)

where ``y = limit`` on rows that only have an upper limit and ``limit = -inf``
elsewhere. With Gaussian families this is the extreme-deconvolution likelihood
(Bovy, Hogg & Roweis 2011): the network learns the noise-free distribution.

References:
- Bovy, Hogg & Roweis (2011), Ann. Appl. Stat. 5, 1657-1677 (extreme deconvolution).
- Jordan, Krueger & Lerch (2019), J. Stat. Softw. 90(12) (censored and truncated
  CRPS, as in ``scoringRules``).
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any, NamedTuple, TypeVar, cast

import numpy as np
import torch
import torch.utils._pytree as _pytree
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import (
    Bernoulli,
    Binomial,
    Categorical,
    Cauchy,
    Distribution,
    Geometric,
    Independent,
    Laplace,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    NegativeBinomial,
    Normal,
    Poisson,
    StudentT,
    TransformedDistribution,
    Uniform,
    constraints,
)
from torch.distributions.transforms import AffineTransform
from torch.types import _size

from ..utils.numerics import (
    as_like,
    clip,
    full_precision,
    row_blocks,
    seeded,
    solve_root,
    traced,
    work_dtype,
)
from ..utils.validation import as_dist
from . import _elementary
from ._draws import drawn_moments, kept_draws
from ._quadrature import UNKNOWN_BEYOND, _limited, along, crps_by_quadrature
from ._special import _log1mexp, _lower_factor, _sum_factor
from ._support import (
    Density,
    Integrated,
    Transformed,
    _all,
    _bounds,
    _constraint,
    _endless,
    _is_transformed,
    _pull,
    _push,
    _sum,
    atoms,
    beyond,
    closest,
    density,
    elementwise,
    gives,
    is_a,
    is_discrete,
    jumps,
    law_of,
    limits,
    log_density,
    log_sum,
    massive,
    nearest,
    off_the_ends,
    origin,
    plain,
    pooled,
    shown,
    stacked,
    student_t,
    with_moments,
    within,
)
from ._univariate import (
    _by_sign,
    _cdf,
    _cdf_ends,
    _log_cdf,
    _log_tail,
    _quantile,
    _quantile_exp,
    _solve,
    has_quantiles,
    landmarks,
    some_of,
)
from .crps import beside, closed_form, half_difference
from .empirical import Empirical, Histogram, _LinearCDF
from .families import AsymmetricLaplace, SkewNormal, SkewT, ZeroInflatedPoisson
from .pytree import (
    _apart,
    _carry_bounds,
    _draw,
    _expand_transform,
    _expanded,
    _lean,
    _map_params,
    _reference_tensor,
    _register,
)
from .student_t_mixture import StudentTMixture

__all__ = [
    "Censored",
    "Convolved",
    "Mixture",
    "Truncated",
    "censor",
    "condition",
    "convolve",
    "marginal",
    "mixture",
    "truncate",
]

_Bound = ArrayLike | None
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


_ref = _reference_tensor


def _together(dists: Sequence[Distribution]) -> list[Distribution]:
    """``dists`` in one dtype, and those of plain numbers on the device of the others.

    ``Normal(0.0, 0.5)`` holds two scalars, in single precision and on the CPU. Next to a tensor,
    torch gives a scalar the dtype and the device of the tensor; so do the operators, which stack
    and expand the parameters of several distributions."""
    leaves = [t for d in dists for t in _pytree.tree_leaves(d) if isinstance(t, Tensor)]
    leaves = [t for t in leaves if t.is_floating_point()]
    if len({(t.dtype, t.device) for t in leaves}) < 2:
        return list(dists)
    sized = [t for t in leaves if t.dim()] or leaves
    device = next((t for t in sized if t.device.type != "cpu"), sized[0]).device
    dtype = functools.reduce(torch.promote_types, (t.dtype for t in sized))

    def move(t: Any) -> Any:
        if not isinstance(t, Tensor):  # a distribution that is not a pytree
            return t
        return t.to(t.device if t.dim() else device, dtype if t.is_floating_point() else t.dtype)

    return [_map_params(move, d) for d in dists]


def _possible(d: Distribution, y: Tensor) -> Tensor:
    """Whether ``y``, a value of ``d`` with a probability if ``d`` reaches it, has one."""
    try:
        return log_density(d, y) > -math.inf
    except NotImplementedError:  # draws
        below, upto = _cdf_ends(d, y)
        return below < upto


def _event_axis(d: Distribution) -> int:
    """Axis of a component stack inside ``[*batch, K, *event]`` values."""
    return -1 - len(d.event_shape)


# ---------------------------------------------------------------------------
# predictions of one target
# ---------------------------------------------------------------------------
# A loss predicts one target over N rows with batch shape [N], with batch shape [N, 1] or with
# event shape [1], whichever suits its outputs. The operators take the three as the same
# prediction, as the losses and metrics do: [N] broadcast against [N, 1] would pair every row
# with every other one.


def _per_row(value: Tensor, shape: _size, after: int = 0) -> Tensor:
    """``value`` with a target axis of size one added or dropped where that is its only
    difference from ``shape``. Its last ``after`` axes are not compared."""
    axis = value.dim() - after
    rows, shape = value.shape[:axis], torch.Size(shape)
    if rows and rows + (1,) == shape:
        return value.unsqueeze(axis)
    if shape and rows == shape + (1,):
        return value.squeeze(axis - 1)
    return value


def _in_layout(dist: Distribution, like: Distribution) -> Distribution:
    """``dist`` in the layout of ``like``, a prediction of the same target."""
    batch, event, rows = dist.batch_shape, dist.event_shape, like.batch_shape
    column = batch == rows + (1,)
    if like.event_shape == (1,) and not event and (column or len(batch) <= len(rows)):
        if not column:
            dist = _map_params(lambda t: t.unsqueeze(len(batch)), dist)
        if isinstance(dist, Empirical):
            return Empirical(dist.samples, 0, 1, validate_args=False)
        return Independent(dist, 1, validate_args=False)
    if event == (1,) and not like.event_shape:
        dist = marginal(dist, 0)
    elif event != like.event_shape:
        raise ValueError(
            f"the distributions need the same event shape, got {tuple(event)} and "
            f"{tuple(like.event_shape)}; Independent(dist, 1) turns one distribution per target "
            "into one over the vector of targets"
        )
    if batch and batch + (1,) == rows:
        return _map_params(lambda t: t.unsqueeze(len(batch)), dist)
    if rows and column:
        return _map_params(lambda t: t.squeeze(len(rows)), dist)
    return dist


def _alike(dists: Sequence[Distribution]) -> list[Distribution]:
    """``dists`` with one event shape and one batch shape. Predictions of one target get an event
    axis if any of them has it, else the layout with the most batch axes."""
    if not dists:
        return []
    dists = _together(dists)
    # The first of the largest; torch 2.13 does not compile max(key=).
    like = sorted(dists, key=lambda d: (len(d.event_shape), len(d.batch_shape)), reverse=True)[0]
    dists = [_in_layout(d, like) for d in dists]
    batch = torch.broadcast_shapes(*(d.batch_shape for d in dists))
    return [d if d.batch_shape == batch else _expanded(d, batch) for d in dists]


# ---------------------------------------------------------------------------
# mixture
# ---------------------------------------------------------------------------

_Mixer = Callable[[list[Distribution], ArrayLike | None], Distribution]
# Mixtures of types defined elsewhere (joint predictives), registered by their modules.
_MIXTURES: dict[type, _Mixer] = {}


def _register_mixture(cls: type) -> Callable[[_Mixer], _Mixer]:
    """Mix a list of ``cls`` instances (subclasses included) with the decorated function."""

    def decorator(fn: _Mixer) -> _Mixer:
        _MIXTURES[cls] = fn
        return fn

    return decorator


def mixture(
    components: Distribution | Sequence[Distribution],
    logits: ArrayLike | None = None,
    *,
    dim: int | None = None,
) -> Distribution:
    r"""Mixture of predictive distributions.

    .. math::
        F(y) = \sum_{k=1}^K w_k F_k(y), \qquad w = \operatorname{softmax}(\text{logits})

    Args:
        components: Distributions with the same event shape (batch shapes
            broadcast), or one distribution whose batch axis ``dim`` indexes the
            components, such as the output of a ``vmap`` ensemble. Predictions of one
            target mix in any layout: batch shape ``[N]`` or ``[N, 1]``, or event shape
            ``[1]``.
        logits: Mixture weights as logits, shape ``[K]`` or ``[*batch, K]``.
            Default: equal weights.
        dim: The component axis when ``components`` is one distribution.

    Returns:
        A :class:`~torch.distributions.MixtureSameFamily` when every component has
        the same family and parameter layout, otherwise a ``Mixture``. Draws with equal
        weights are pooled in one :class:`Empirical`, and a list of
        :class:`~torchregress.joint.JointPredictive` gives another one.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal, StudentT
        >>> from torchregress.distributions import mixture
        >>> members = Normal(torch.randn(5, 3), torch.ones(5, 3))  # 5 members, 3 rows
        >>> mixture(members, dim=0).batch_shape
        torch.Size([3])
        >>> type(mixture([Normal(0.0, 1.0), StudentT(3.0)])).__name__
        'Mixture'
    """
    if isinstance(components, Distribution):
        components = as_dist(components, "mixture(components, dim=)")
        if any(isinstance(components, cls) for cls in _MIXTURES):
            raise ValueError(f"pass a list of {type(components).__name__} components")
        if dim is None:
            raise ValueError("pass a list of distributions, or dim= to mix along an axis of one")
        nb = len(components.batch_shape)
        if not -nb <= dim < nb:
            raise ValueError(
                f"dim={dim} is not a batch axis of batch shape {components.batch_shape}"
            )
        axis = dim % nb
        return _same_family(_map_params(lambda t: t.movedim(axis, nb - 1), components), logits)
    if dim is not None:
        raise ValueError("dim= is for one distribution with a component axis")
    comps = [as_dist(c, "mixture(components)") for c in components]
    if not comps:
        raise ValueError("mixture needs at least one component")
    for cls, mix in _MIXTURES.items():
        if all(isinstance(c, cls) for c in comps):
            return mix(comps, logits)
    comps = _alike(comps)
    batch, first = comps[0].batch_shape, _pytree.tree_structure(comps[0])
    # Where the limits of two components differ, torch's class adds a probability to a density.
    alike = atoms(comps[0]) != 1 and _apart(comps[0])
    if alike and all(_pytree.tree_structure(c) == first for c in comps[1:]):
        try:
            stacked = _map_params(lambda *t: torch.stack(t, dim=len(batch)), *comps)
        except RuntimeError:  # same layout, different parameter sizes
            pass
        else:
            return _same_family(stacked, logits)
    return Mixture(comps, logits)


def _mixture_reference(components: Sequence[Distribution], logits: ArrayLike | None) -> Tensor:
    """A tensor with the mixture's dtype and device: from a component, else the logits,
    else one draw (a flow from another library declares neither its dtype nor a mean)."""
    for c in components:
        try:
            return _ref(c)
        except NotImplementedError:
            continue
    if isinstance(logits, Tensor) and logits.is_floating_point():
        return logits
    with torch.no_grad():
        return components[0].sample()


def _weights(logits: ArrayLike | None, batch: tuple[int, ...], k: int, ref: Tensor) -> Tensor:
    if logits is None:
        return torch.zeros(batch + (k,), dtype=ref.dtype, device=ref.device)
    logits = as_like(logits, ref)
    if logits.dim() == 0 or logits.shape[-1] != k:
        raise ValueError(f"logits needs {k} entries on its last axis, got {tuple(logits.shape)}")
    logits = _per_row(logits, batch, after=1)
    shape = torch.broadcast_shapes(batch, logits.shape[:-1])
    return logits.expand(shape + (k,))


def _same_family(components: Distribution, logits: ArrayLike | None) -> Distribution:
    batch, k = components.batch_shape[:-1], components.batch_shape[-1]
    if logits is None and isinstance(components, Empirical):  # the draws of all, together
        draws = components.samples.movedim(1 + len(batch), 1).flatten(0, 1)
        return Empirical(draws, event_dims=components.event_dims, validate_args=False)
    weights = _weights(logits, batch, k, _ref(components))
    if weights.shape[:-1] != batch:
        components = _expanded(components, weights.shape[:-1] + (k,))
    mix = Categorical(logits=weights, validate_args=False)
    return MixtureSameFamily(mix, components, validate_args=False)


class Mixture(Distribution):
    """Finite mixture of distributions of different families.

    Built by :func:`mixture` when the components cannot be stacked into one
    :class:`~torch.distributions.MixtureSameFamily`. ``icdf`` is by a search on ``cdf``.

    Args:
        components: Distributions with equal batch and event shapes.
        logits: Mixture weights as logits, ``[K]`` or ``[*batch, K]``.
    """

    arg_constraints: dict = {}
    __repr__ = shown

    def __init__(
        self,
        components: Sequence[Distribution],
        logits: ArrayLike | None = None,
        validate_args: bool | None = None,
    ) -> None:
        self.components = list(components)
        if not self.components:
            raise ValueError("Mixture needs at least one component")
        batch, event = self.components[0].batch_shape, self.components[0].event_shape
        if any(c.batch_shape != batch or c.event_shape != event for c in self.components):
            raise ValueError("Mixture components need equal batch and event shapes")
        k = len(self.components)
        weights = _weights(logits, batch, k, _mixture_reference(self.components, logits))
        if weights.shape[:-1] != batch:
            raise ValueError("logits must broadcast to the components' batch shape")
        self.logits = weights - weights.logsumexp(-1, keepdim=True)
        super().__init__(batch, event, validate_args=False)

    def expand(self, batch_shape: _size, _instance: Any = None) -> Mixture:
        logits = self.logits.expand(torch.Size(batch_shape) + self.logits.shape[-1:])
        return Mixture([_expanded(c, batch_shape) for c in self.components], logits)

    @property
    def has_rsample(self) -> bool:  # type: ignore[override]
        return False

    @property
    def support(self) -> constraints.Constraint:  # type: ignore[override]
        """The whole numbers when all components are discrete, else the real line."""
        whole = all(is_discrete(c) for c in self.components)
        return constraints.nonnegative_integer if whole else constraints.real

    @property
    def probs(self) -> Tensor:
        return self.logits.exp()

    def _stack(self, values: Sequence[Tensor]) -> Tensor:
        return torch.stack(list(values), dim=_event_axis(self))

    def _weighted(self, values: Tensor) -> Tensor:
        w = self.probs.reshape(self.probs.shape + (1,) * len(self.event_shape))
        return (w * values).sum(_event_axis(self))

    @property
    def _atoms(self) -> int:
        kinds = [atoms(c) for c in self.components]
        return 2 if min(kinds) > 1 else min(1, max(kinds))

    @property
    def _jumps(self) -> bool:
        return any(jumps(c) for c in self.components)

    def _nearest(self, x: Tensor, masses: int) -> Tensor:
        near = [nearest(c, x, masses) for c in self.components]
        if masses and self._atoms == 1:  # none of them where a component is cut
            near = [
                torch.where(_possible(_per_target(c), v), v, math.nan) if atoms(c) else v
                for c, v in zip(self.components, near, strict=True)
            ]
        return closest(self._stack(near), x, _event_axis(self))

    @property
    def mean(self) -> Tensor:
        return self._weighted(self._stack([with_moments(c).mean for c in self.components]))

    @property
    def variance(self) -> Tensor:
        parts = [with_moments(c) for c in self.components]
        means = self._stack([c.mean for c in parts])
        apart = means - self._weighted(means).unsqueeze(_event_axis(self))
        within = self._stack([c.variance for c in parts])
        return self._weighted(within + apart.square())

    def _density(self, value: Tensor) -> Density:
        shape = self.batch_shape + self.event_shape
        value = value.expand(torch.broadcast_shapes(value.shape, shape))
        lp, inside = stacked([density(c, value) for c in self.components])
        if self._atoms != 1:
            return pooled(self.logits + lp, inside, -1)
        sure, past = (
            torch.stack([_sum(among(c, value), len(self.event_shape)) for c in self.components], -1)
            for among in (massive, beyond)
        )
        return pooled(self.logits + lp, inside, -1, sure, past)

    def log_prob(self, value: Tensor) -> Tensor:
        return log_density(self, value)

    def _cdf_ends(self, value: Tensor, wide: bool) -> tuple[Tensor, Tensor]:
        """``P(Y < y)`` and ``P(Y <= y)``."""
        below, upto = zip(*(_cdf_ends(c, value, wide) for c in self.components), strict=True)
        return self._weighted(self._stack(below)), self._weighted(self._stack(upto))

    def cdf(self, value: Tensor) -> Tensor:
        if self.event_shape:
            raise NotImplementedError("cdf is defined for a scalar event only")
        cdfs = torch.stack([_cdf(c, value) for c in self.components], -1)
        return (self.probs * cdfs).sum(-1)

    def _log_tail(self, x: Tensor, upper: bool, before: bool = False) -> Tensor:
        each = [_log_tail(c, x, upper, before) for c in self.components]
        return log_sum(self.logits + self._stack(each), -1)

    def _tail_quantile(self, q: Tensor, upper: Tensor | None = None) -> Tensor:
        return _solve(self, q, upper)

    def _landmarks(self, like: Tensor) -> Tensor:
        return some_of(torch.cat([landmarks(c, like) for c in self.components]))

    def icdf(self, value: Tensor) -> Tensor:
        ref = self.logits
        q = as_like(value, ref)
        return self._tail_quantile(q.expand(torch.broadcast_shapes(q.shape, self.batch_shape)))

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        # Every row picks a component for each of its draws, and a component is asked only for
        # as many draws as the row that takes most from it.
        shape = self._extended_shape(torch.Size(sample_shape))
        m, event = torch.Size(sample_shape).numel(), (1,) * len(self.event_shape)
        if not shape.numel():
            return self.logits.new_empty(shape)
        with torch.no_grad():
            pick = Categorical(logits=self.logits, validate_args=False).sample((m,))
            out = None
            for k, component in enumerate(self.components):
                taken = pick == k  # [m, *batch]
                need = m if traced() else int(taken.sum(0).max())
                if not need:
                    continue
                draws = _draw(component, need)
                place = (taken.cumsum(0) - 1).clamp(0, need - 1)  # among the draws of its row
                place = place.reshape(place.shape + event).expand((m, *draws.shape[1:]))
                draws = draws.gather(0, place)
                taken = taken.reshape(taken.shape + event)
                out = draws if out is None else torch.where(taken, draws, out)
            assert out is not None
            return out.reshape(shape)


# ---------------------------------------------------------------------------
# convolve
# ---------------------------------------------------------------------------

_Conv = Callable[[Any, Any], Distribution | None]
_CONVOLUTIONS: dict[tuple[type, type], _Conv] = {}


def _register_convolution(type_d: type, type_e: type) -> Callable[[_Conv], _Conv]:
    def decorator(fn: _Conv) -> _Conv:
        _CONVOLUTIONS[(type_d, type_e)] = fn
        _CONVOLUTIONS.setdefault((type_e, type_d), lambda d, e: fn(e, d))
        return fn

    return decorator


def _closed_convolution(d: Distribution, e: Distribution) -> Distribution | None:
    from ._affine import shift

    for draws, noise in ((d, e), (e, d)):
        if isinstance(draws, Truncated) and (found := _draws_left(draws)) is not None:
            x, left = found
            noise = noise.expand(x.shape) if isinstance(noise, Empirical) else noise
            log_w = torch.where(left, 0.0, -math.inf).movedim(0, -1)
            return mixture(shift(noise, x), log_w, dim=0)
    if isinstance(e, Empirical):
        d, e = e, d
    if isinstance(d, Empirical):
        return _conv_draws(d, e)
    fn = _CONVOLUTIONS.get((law_of(type(d)), law_of(type(e))))
    return None if fn is None else fn(d, e)


def _diag_normal(d: Distribution) -> Normal | None:
    """The Normal base of ``Independent(Normal, 1)``."""
    if is_a(d, Independent) and d.reinterpreted_batch_ndims == 1:
        base = d.base_dist
        if is_a(base, Normal):
            return base
    return None


def _root(d: Distribution) -> Tensor | None:
    """``R [*batch, D, K]`` with the covariance ``R R^T`` of a Gaussian over ``D`` targets, or
    ``None`` for another family."""
    if is_a(d, MultivariateNormal):
        return cast(Tensor, d.scale_tril)
    if is_a(d, LowRankMultivariateNormal):
        return torch.cat([d.cov_factor, torch.diag_embed(d.cov_diag.sqrt())], dim=-1)
    base = _diag_normal(d)
    return None if base is None else torch.diag_embed(base.scale)


@_register_convolution(Normal, Normal)
def _conv_normal(d: Normal, e: Normal) -> Normal:
    scale = torch.sqrt(d.scale.square() + e.scale.square())
    return Normal(d.loc + e.loc, scale, validate_args=False)


@_register_convolution(SkewNormal, Normal)
def _conv_skew_normal(d: SkewNormal, e: Normal) -> SkewNormal:
    """A skew-normal is a half-normal and a normal, which the noise widens."""
    scale = torch.sqrt(d.scale.square() + e.scale.square())
    normal = torch.sqrt(d.scale.square() + e.scale.square() * (1.0 + d.alpha.square()))
    alpha = d.alpha * d.scale / normal
    return SkewNormal(d.loc + e.loc, scale, alpha, validate_args=False)


@_register_convolution(Cauchy, Cauchy)
def _conv_cauchy(d: Cauchy, e: Cauchy) -> Cauchy:
    return Cauchy(d.loc + e.loc, d.scale + e.scale, validate_args=False)


@_register_convolution(Poisson, Poisson)
def _conv_poisson(d: Poisson, e: Poisson) -> Poisson:
    return Poisson(d.rate + e.rate, validate_args=False)


@_register_convolution(MultivariateNormal, MultivariateNormal)
@_register_convolution(MultivariateNormal, LowRankMultivariateNormal)
@_register_convolution(MultivariateNormal, Independent)
def _conv_mvn(d: MultivariateNormal, e: Distribution) -> Distribution | None:
    noise = _root(e)
    if noise is None:
        return None
    tril = _sum_factor(cast(Tensor, d.scale_tril), noise)
    return MultivariateNormal(d.loc + e.mean, scale_tril=tril, validate_args=False)


@_register_convolution(LowRankMultivariateNormal, LowRankMultivariateNormal)
@_register_convolution(LowRankMultivariateNormal, Independent)
def _conv_low_rank(d: LowRankMultivariateNormal, e: Distribution) -> Distribution | None:
    loc, factor = d.loc + e.mean, d.cov_factor
    if isinstance(e, LowRankMultivariateNormal):
        factors = [f.expand(loc.shape + f.shape[-1:]) for f in (factor, e.cov_factor)]
        factor, extra = torch.cat(factors, dim=-1), e.cov_diag
    elif (base := _diag_normal(e)) is not None:
        extra = base.scale.square()
    else:
        return None
    return LowRankMultivariateNormal(loc, factor, d.cov_diag + extra, validate_args=False)


@_register_convolution(Independent, Independent)
def _conv_independent(d: Independent, e: Independent) -> Distribution | None:
    if d.reinterpreted_batch_ndims != e.reinterpreted_batch_ndims:
        return None
    inner = convolve(d.base_dist, e.base_dist)
    return Independent(inner, d.reinterpreted_batch_ndims, validate_args=False)


def _conv_mixture(d: MixtureSameFamily, e: Distribution) -> Distribution | None:
    """Mixture + noise: every component convolved with the same noise."""
    nb = len(e.batch_shape)
    noise = _map_params(lambda t: t.unsqueeze(nb), e)  # a component axis of size 1
    comp = _closed_convolution(d.component_distribution, noise)
    if comp is None:
        if d.event_shape:
            return None
        comp = convolve(d.component_distribution, noise)
    return MixtureSameFamily(d.mixture_distribution, comp, validate_args=False)


def _conv_t_mixture(d: StudentTMixture, e: Distribution) -> Distribution | None:
    """A Gaussian-component :class:`StudentTMixture` (an MDN head) + Gaussian noise.

    Every component's scale matrix gains the noise covariance; Student-t
    components have no closed form and return ``None``.
    """
    # The family depends on the values of df: take the general path where these cannot be read.
    if traced() or not bool(torch.isinf(d.df).all()):
        return None
    diag, noise = _diag_normal(e), _root(e)
    if noise is None:
        return None
    loc = d.loc + e.mean.unsqueeze(-2)  # the noise is the same for every component
    if d._form == "diag" and diag is not None:
        scale = torch.sqrt(d._factor.square() + diag.scale.square().unsqueeze(-2))
        return StudentTMixture(d.log_weights, loc, scale_diag=scale, validate_args=False)
    tril = _sum_factor(d._sqrt_matrix(), noise.unsqueeze(-3))
    return StudentTMixture(d.log_weights, loc, scale_tril=tril, validate_args=False)


for _noise_type in (MultivariateNormal, LowRankMultivariateNormal, Independent):
    _CONVOLUTIONS[(StudentTMixture, _noise_type)] = _conv_t_mixture
    _CONVOLUTIONS[(_noise_type, StudentTMixture)] = lambda d, e: _conv_t_mixture(e, d)


def _gauss_legendre(k: int) -> tuple[list[float], list[float], list[list[float]]]:
    """Nodes ``x`` and weights of Gauss-Legendre quadrature on ``[0, 1]``, and the weights for
    the integrals from 0 to each ``x``, from the Legendre series of the integrand."""
    x, w = np.polynomial.legendre.leggauss(k)
    p, order = np.polynomial.legendre.legvander(x, k), 2 * np.arange(k) + 1
    integrals = np.column_stack([x + 1.0, (p[:, 2:] - p[:, :-2]) / order[1:]])
    upto = integrals @ (0.5 * order * p[:, :k]).T * w
    return (0.5 * x + 0.5).tolist(), (0.5 * w).tolist(), (0.5 * upto).tolist()


# The density of the sum of two univariate laws is an integral over the noise. Between two
# neighbouring marks of either law, both densities are smooth enough for four Gauss-Legendre
# nodes; so the nodes follow the narrower law, whichever it is, and wherever the value lies.
_NODES, _WEIGHTS, _UPTO = (np.array(a) for a in _gauss_legendre(4))  # from 0 to 1
_LEVELS = (0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999)
_SHARES = (0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999)
_CLOSER = (1e-4, 1e-9, 1e-18)
_LADDER = (0.0, 0.15, 0.7, 1.5, 3.0, 6.0, 12.0, 30.0)
_STEPS = {  # marks at loc +- step * scale, for the families whose quantiles take a solver
    Normal: (0.0, 1.5, 3.0, 5.0, 8.0),
    StudentT: _LADDER,
    SkewNormal: _LADDER,
    SkewT: _LADDER,
}


# Counts whose probabilities are a smooth function of the count.
_COUNTS = (Poisson, Binomial, NegativeBinomial, Geometric)

_Powers = tuple[Tensor, Tensor]


class _Marks(NamedTuple):
    """Points of a univariate law between which its density is smooth (see :func:`_marks`)."""

    at: Tensor  # [J, *batch], in ascending order
    jumps: Tensor | None  # [K, *batch]: those where the density jumps, if it does
    bounds: list[tuple[Tensor, _Powers]]  # those where it is infinite, each with `_powers`
    middle: Tensor  # [*batch]
    off: Tensor | float = 0.0  # the size of numbers taken off the values, which left their rounding


class _Parts(NamedTuple):
    """Two laws whose sum is wanted, the first one being the base (see :meth:`Convolved._parts`)."""

    laws: list[Any]
    moved: list[Tensor]  # what was taken off them
    marks: list[_Marks]


def _marks(d: Any) -> _Marks:
    """The marks of ``d``: some that follow its width and its tails, and those where its density
    jumps. Only the latter carry a gradient, since the sum of the integrals between them depends
    on their places."""
    with torch.no_grad():
        if type(d) in _COUNTS:  # 0 is on its own
            x = _around(d.mean, d.variance)
            marks = [torch.full_like(x[:1], -0.5), torch.full_like(x[:1], 0.5), x]
            if type(d) in (NegativeBinomial, Geometric):  # a power of the count below its scale
                powers = 0.5 ** torch.arange(1.0, 17.0).to(x).reshape((-1,) + (1,) * d.mean.dim())
                marks.append((d.variance / d.mean * powers).floor() + 0.5)
            return _Marks(torch.cat(marks), marks[0], [], d.mean)
        if type(d) in _STEPS:
            half = _STEPS[type(d)]
            steps = d.loc.new_tensor([*(-k for k in half[:0:-1]), *half])
            at = d.loc + d.scale * steps.reshape((-1,) + (1,) * d.loc.dim())
            return _Marks(at, None, [], d.loc)
        steps = (-1,) + (1,) * len(d.batch_shape)
        levels = _ref(d).new_tensor(_LEVELS).reshape(steps)
        q = _quantile(d, levels.expand((-1, *d.batch_shape)))
        middle, ends = q[len(_LEVELS) // 2], q[[0, -1]]
        marks = [q, *(middle + k * (ends - middle) for k in (1.7, 3.5))]
        if (kinks := _carried(d, _kinks_of)) is not None:
            if hasattr(d, "_kinks") and len(kinks) >= len(q):  # knots, which lie at all levels
                marks[0] = ends
            marks.append(kinks)
    knots, flat = _carried(d, _jumps_of), _is_flat(d)
    if knots is not None:  # with no other mark next to one, or where all is flat
        first, last = knots[0], knots[-1]
        slack = 8.0 * torch.finfo(first.dtype).eps * (last - first).detach()
        if flat:
            near = [(m > first - slack) & (m < last + slack) for m in marks]
        else:
            near = [((m.unsqueeze(1) - knots).abs() <= slack).any(1) for m in marks]
        marks = [torch.where(n, first, m) for n, m in zip(near, marks, strict=True)]
    out, steep = torch.cat(marks), []
    low, high = limits(d, out)
    for bound, inside, near in ((low, torch.gt, q[:3]), (high, torch.lt, q[[-1, -2, -3]])):
        if bound is not None:
            if not flat:
                with torch.no_grad():  # the probability beyond a point follows a power below 1
                    gap = (near - bound).abs()  # with probabilities 0.001, 0.01 and 0.05 beyond
                    at = (gap[1] > 10.8 * gap[0]) | (gap[2] > 5.3 * gap[1])
                    there = gap[1] <= 8.0 * torch.finfo(gap.dtype).eps * bound.abs()
                    at |= there & bound.isfinite()
                if traced() or bool(at.any()):
                    steep.append((bound, at, bound is high))
                    with torch.no_grad():  # some more, since that power may change
                        gap = (out - bound).abs()
                        gap = torch.where(gap > 0.0, gap, math.inf).amin(0)
                        gap = gap * gap.new_tensor(_CLOSER).reshape(steps)
                        gap = torch.where(gap > torch.finfo(gap.dtype).tiny, gap, 0.0)
                        more = torch.where(at, bound + (middle - bound).sign() * gap, middle)
                    out = torch.cat([out, more])
                # Marks near it move with it: their distance to it may be tiny.
                place = torch.where(bound.isinf(), 0.0, bound)
                out = torch.where(inside(middle, out), _moves_with(place, out), out)
            out = torch.where(inside(out, bound), out, bound)
            knots = None if knots is None else torch.where(inside(knots, bound), knots, bound)
    jumps = [end.expand_as(out[:1]) for end in (low, high) if end is not None]
    if knots is not None:
        out, jumps = torch.cat([out, knots]), [*jumps, knots]
    out = out.sort(0).values
    bounds = [(b, _powers(d, out.detach(), b, at, up)) for b, at, up in steep]
    return _Marks(out, torch.cat(jumps) if jumps else None, bounds, middle)


@torch.no_grad()
def _powers(d: Any, marks: Tensor, bound: Tensor, steep: Tensor, upper: bool) -> _Powers:
    """The distances ``[J, ...]`` of the ascending ``marks`` to a ``bound``, in ascending order, and
    the powers ``[J - 1, ...]`` of the distance that the probability between it and a point follows
    from each of them to the next: 1 at most, and everywhere where the bound is not ``steep``."""
    r, log_p = (marks - bound).abs(), _log_tail(d, marks, upper)
    if upper:
        r, log_p = r.flip(0), log_p.flip(0)
    k = log_p.diff(dim=0) / r.log().diff(dim=0)
    known = k.isfinite() & (r[:-1] > 0.0)
    first = torch.arange(len(k), device=k.device).reshape((-1,) + (1,) * (k.dim() - 1))
    k = k.gather(0, first.maximum((~known).cumprod(0).sum(0)).clamp_max(len(k) - 1))
    return r, torch.where(steep & k.isfinite(), k.clamp(0.02, 1.0), 1.0)


def _carried(d: Any, places: Callable[[Any], Tensor | None]) -> Tensor | None:
    """``places [J, *batch]`` of the density of ``d`` in ascending order, also between limits, after
    a recalibration, and for the image of a law that has some."""
    own, inner = places(d), None
    if isinstance(d, Truncated):
        inner = _carried(d.base, places)
        inner = None if inner is None else d._clamp(inner)
    elif hasattr(d, "_kinks"):
        inner = _carried(d.base, places)
    elif _is_transformed(d):
        inner = _carried(d.base_dist, places)
        inner = None if inner is None else _push(d, inner)
    at = [t for t in (None if own is None else own.movedim(-1, 0), inner) if t is not None]
    return torch.cat(at).sort(0).values if at else None


def _jumps_of(d: Any) -> Tensor | None:
    """The ends of the bins of a histogram, of a law given by its quantiles, or of a law with a
    factor for each bin."""
    if isinstance(d, _LinearCDF):
        return d._x.expand(*d.batch_shape, d._x.shape[-1])
    return d._edges() if hasattr(d, "_edges") else None


def _is_flat(d: Any) -> bool:
    """Whether the density of ``d`` is constant between its jumps, as that of a histogram."""
    from ._affine import AffineTransformed

    if isinstance(d, Truncated) or hasattr(d, "_edges"):
        return _is_flat(d.base)
    return _is_flat(d.base_dist) if isinstance(d, AffineTransformed) else isinstance(d, _LinearCDF)


def _kinks_of(d: Any) -> Tensor | None:
    """The peak of a Laplace, or of an asymmetric one, which may lie away from the median, and the
    knots of a recalibrated law."""
    if type(d) in (Laplace, AsymmetricLaplace):
        return d.loc.unsqueeze(-1)
    return d._kinks() if hasattr(d, "_kinks") else None


def _with_few_knots(d: Any, most: int) -> Any:
    """``d`` with ``most`` knots at most in the map of a recalibrated law, also between limits and
    in the image of one: a map through all ranks has thousands."""
    from ._affine import AffineTransformed

    if hasattr(d, "through"):
        return d.through(most)
    cut = isinstance(d, Truncated)
    if not (cut or _is_transformed(d)):
        return d
    base = d.base if cut else d.base_dist
    few = _with_few_knots(base, most)
    if few is base:
        return d
    if cut:
        return Truncated(few, d.low, d.high)
    if isinstance(d, AffineTransformed):
        return AffineTransformed(few, d._affine, validate_args=False)
    return Transformed(few, d.transforms, validate_args=False)


def _at_zero(d: Any) -> tuple[Any, Tensor | None]:
    """``d`` with its location or its limit at 0, where the values near it keep all their digits,
    and what was taken off; also after a recalibration."""
    from ._affine import _LOC_SCALE, AffineTransformed, _apply, _Map, shift

    if type(d) in _LOC_SCALE:
        values = {name: getattr(d, name) for name in _LOC_SCALE[type(d)]}
        values |= {"loc": torch.zeros_like(d.loc)}
        return type(d)(**values, validate_args=False), d.loc
    if type(d) is Uniform:
        return Uniform(torch.zeros_like(d.low), d.high - d.low, validate_args=False), d.low
    if isinstance(d, Histogram):
        loc = d.edges[..., :1]
        edges = torch.cat([torch.zeros_like(loc), d.edges[..., 1:] - loc], -1)
        moved = Histogram(edges, d.probs, validate_args=False)
        return moved, loc.squeeze(-1).expand(d.batch_shape)
    if isinstance(d, AffineTransformed):
        base, t = d.base_dist, d._affine
        loc = as_like(t.loc, _ref(d)).expand(d.batch_shape)
        if _is_image(base):  # of the same law under both maps
            maps = [*base.transforms, AffineTransform(0.0, t.scale)]
            return Transformed(base.base_dist, maps, validate_args=False), loc
        return _apply(base, _Map(k=t.scale, flips=True)), loc
    if isinstance(d, Truncated) and (d.low is not None or limits(d.base, _ref(d))[0] is None):
        end = cast(Tensor, d.high if d.low is None else d.low)
        loc = torch.where(end.isinf(), 0.0, end)
        zero = torch.where(end.isinf(), end, 0.0).detach()
        if end is d.high:
            return Truncated(shift(d.base, -loc), None, zero), loc
        high = None if d.high is None else d.high - loc
        return Truncated(shift(d.base, -loc), zero, high), loc
    if not (isinstance(d, Truncated) or hasattr(d, "_kinks")):
        return d, None
    base, loc = _at_zero(d.base)
    if loc is None:
        return d, None
    if isinstance(d, Truncated):
        return Truncated(base, None, d.high - loc), loc
    return d.on(base), loc


def _is_image(d: Any) -> bool:
    """Whether ``d`` is the image of another law under a map that is not affine."""
    from ._affine import AffineTransformed

    return _is_transformed(d) and not isinstance(d, AffineTransformed)


def _finite_slope(d: Any, x: Tensor, spare: Tensor) -> Tensor:
    """The image of ``x``; where it is so large that its derivative may have no number, a large
    constant, since the product of an infinite slope with a density of 0 is NaN. ``spare`` is any
    value without this problem."""
    out, most = _push(d, x), torch.finfo(x.dtype).max ** 0.5
    far = ~(out.detach().abs() < most)
    if traced() or bool(far.any()):
        bound = out.detach().clamp(-most, most)
        out = torch.where(far, bound, _push(d, torch.where(far, spare.detach(), x)))
    return out


def _has_pole(d: Any) -> bool:
    """Whether ``d`` is the image of a law that has an end, and infinite there, as 1 / X at 0."""
    if not _is_transformed(d):
        return False
    ends = [end for end in limits(d.base_dist, _ref(d)) if end is not None]
    pole = any(bool((_push(d, end).isinf() & ~end.isinf()).any()) for end in ends)
    return pole or _has_pole(d.base_dist)


def _marks_before(d: Any) -> _Marks:
    """:func:`_marks`, and for an image ``g(X)`` those of ``X``, with some where ``g`` takes even
    steps between its outer values: it may level off, or change where ``X`` has no mark."""
    if not _is_image(d):
        return _marks(d)
    marks = _marks(d.base_dist)
    with torch.no_grad():
        values = _push(d, marks.at)
        fine = values.abs() < 0.25 * torch.finfo(values.dtype).max  # not at a pole of ``g``
        low = torch.where(fine, values, math.inf).amin(0)
        high = torch.where(fine, values, -math.inf).amax(0)
        shares = low.new_tensor(_SHARES).reshape((-1,) + (1,) * low.dim())
        more = origin(d, low + shares * (high - low)).maximum(marks.at[1]).minimum(marks.at[-2])
    return marks._replace(at=_merged(_placed(more, marks.at), marks.at))


@torch.no_grad()
def _marks_by_share(d: Any, marks: Tensor) -> Tensor:
    """For an image ``d = g(X)`` and ascending ``marks`` of ``X``, some more, between which there
    are even shares of the integral of ``F (1 - F)`` over the values of ``d``: these may lie far out
    in the tail of ``X``, as for a log-normal law."""
    parts = as_like([0.0, 0.25, 0.5, 0.75], marks).reshape((-1,) + (1,) * (marks.dim() - 1))
    t = marks[:-1, None] + marks.diff(dim=0)[:, None] * parts
    t = torch.cat([t.flatten(0, 1), marks[-1:]])
    most = 0.25 * torch.finfo(t.dtype).max
    rise = (_log_tail(d.base_dist, t, False) + _log_tail(d.base_dist, t, True)).exp()
    rise = (rise[1:] + rise[:-1]) * _push(d, t).clamp(-most, most).diff(dim=0).abs()
    share = rise.cumsum(0) / rise.sum(0).clamp_min(torch.finfo(t.dtype).tiny)
    wanted = as_like(_SHARES, t).reshape((-1,) + (1,) * (t.dim() - 1))
    k = (share.unsqueeze(1) < wanted).sum(0).clamp_max(len(share) - 1)
    end, start = share.gather(0, k), torch.cat([torch.zeros_like(share[:1]), share]).gather(0, k)
    part = ((wanted - start) / (end - start).clamp_min(torch.finfo(t.dtype).tiny)).clamp(0.0, 1.0)
    return t.gather(0, k) + part * t.diff(dim=0).gather(0, k)


def _beside(x: Tensor, marks: Tensor, size: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """The values ``x [K, ...]`` with the derivative of the nearest of the ascending ``marks
    [J, ...]``; whether they meet it but for the rounding of numbers of this ``size``, where they
    become it; and the distance between the two marks around each."""
    with torch.no_grad():
        above = (marks.unsqueeze(1) < x).sum(0)
        k = above.clamp(1, len(marks) - 1)
        low, high = (marks.gather(0, i) for i in (k - 1, k))
        gap = torch.where((above == 0) | (above == len(marks)), math.inf, high - low)
        k = k - (x - low < high - x).to(k)
    near = marks.gather(0, k)
    met = (x - near).detach().abs() <= 8.0 * torch.finfo(x.dtype).eps * size
    return torch.where(met, near, _moves_with(near, x)), met, gap


def _placed(more: Tensor, marks: Tensor, jumps: Tensor | None = None) -> Tensor:
    """``more``, with the outer ``marks`` for those at infinity: each moves with the nearest of the
    marks, but for those of the ``jumps`` that do not meet one."""
    more = torch.where(more.isinf(), torch.where(more < 0.0, marks[0], marks[-1]), more)
    near, met, _ = _beside(more, marks, more.detach().abs())
    return near if jumps is None else torch.where(jumps & ~met, more, near)


def _merged(more: Tensor, marks: Tensor) -> Tensor:
    """Both in ascending order."""
    out = torch.cat([more, marks])
    return out.gather(0, out.argsort(dim=0, stable=True))


def _around(mean: Tensor, variance: Tensor) -> Tensor:
    """Ascending marks ``[J, *mean.shape]`` half-way between whole numbers, for probabilities of
    counts with this mean and variance: even on the scale of the square root, where the spread
    of counts is the same for every mean."""
    limits = torch.finfo(mean.dtype)
    mean = mean.clamp_min(limits.tiny)
    variance = variance.maximum((limits.eps * mean).square()).clamp_min(limits.tiny)
    scale, half = variance / mean, _STEPS[Normal]
    steps = mean.new_tensor([*(-k for k in half[:0:-1]), *half])
    steps = steps.reshape((-1,) + (1,) * mean.dim())
    root = ((mean / scale).sqrt() + 0.5 * steps).clamp_min(0.0)
    return (scale * root.square()).floor() + torch.where(steps > 0.0, 0.5, -0.5)


def _likely_counts(rate: Tensor, sigma: Tensor, y: Tensor) -> Tensor:
    """Marks around the Poisson counts ``k`` that a reading ``y`` of ``k`` with normal noise can
    come from. The most likely one solves ``w + log w = log(rate a) + a (y + 1/2)`` for
    ``w = a (k + 1/2)`` and ``a = sigma^-2``."""
    with torch.no_grad():
        rate, sigma, y = (t.to(work_dtype(t.device)) for t in (rate, sigma, y))
        a = sigma.pow(-2)
        z = (rate * a).log() + a * (y + 0.5)
        log_w = torch.where(z > 1.0, z.clamp_min(1.0).log(), z)
        for _ in range(3):  # Newton's method
            w = log_w.exp()
            log_w = log_w - (w + log_w - z) / (w + 1.0)
        w = log_w.exp()
        return _around(w / a, w / a / (1.0 + w))


def _sum_between(marks: Tensor, y: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Nodes ``k``, ``y - k`` and the logarithms of the weights, for a sum over the whole numbers
    between the ascending ``marks``: four between each two by Gauss's rule for sums. It is exact
    for a polynomial of degree 7 (the nodes are the roots of a Chebyshev polynomial for sums),
    and for every function between marks up to 4 apart, where the nodes are the whole numbers
    themselves. ``k`` is in float64: large counts have no digits left for fractions in float32."""
    marks = marks.detach().to(work_dtype(marks.device))
    m = marks.diff(dim=0)
    r = m.clamp_min(1.0).pow(-2)
    middle = (3.0 - 13.0 * r) / 28.0
    half = (middle.square() - 3.0 / 560.0 * (1.0 - r) * (1.0 - 9.0 * r)).sqrt()
    inner = middle - half
    t = torch.stack([middle + half, inner]).clamp_min(0.0).sqrt()
    w = ((1.0 - r) / 12.0 - inner) / (4.0 * half)
    w = torch.stack([w, 0.5 - w]).clamp_min(0.0)
    k = 0.5 * (marks[1:] + marks[:-1]) + m * torch.cat([-t, t.flip(0)])
    k = torch.where(m > 4.0, k, k.round()).flatten(0, 1)
    log_w = (m * torch.cat([w, w.flip(0)])).log().flatten(0, 1)
    return k, (y.to(k) - k).to(y), log_w.to(y)


def convolve(
    dist: Distribution, noise: Distribution, *, n_samples: int | None = None
) -> Distribution:
    r"""Distribution of ``y = f + e`` for independent ``f ~ dist`` and ``e ~ noise``.

    .. math::
        p(y) = \int p_{\text{dist}}(y - e)\, p_{\text{noise}}(e)\, \mathrm d e

    With ``noise`` the known measurement error of each label, training on the
    result fits ``dist`` to the noise-free target.

    Exact (an ordinary family) for two Gaussians, of one target or of several with diagonal,
    low-rank or full covariances, for a :class:`SkewNormal` and a Gaussian, and for two Cauchy
    or two Poisson distributions. The sum with a mixture, on either side, is the mixture of the
    sums: a Gaussian prediction with rare gross errors,
    ``mixture([Normal(0.0, s), Normal(0.0, 10 * s)], logits)``, is exact too. So is the sum of
    draws (``Empirical``) and any noise, the mixture of the noise around each draw.
    For any other two distributions of one target, or of independent ones, a
    :class:`Convolved` integrates numerically, with nodes that follow both: it is accurate for
    noise much narrower or much wider than ``dist``, for densities that jump or are infinite at
    a bound, and for outlying values. For counts, also in other units, it sums over the whole
    numbers. Only the dependent targets of other families need ``n_samples`` draws of the noise.
    Three or more terms, ``convolve(convolve(source, sky), read_noise)``, may come in any order.

    Args:
        dist: Predictive distribution of the noise-free target.
        noise: Noise distribution; its batch shape broadcasts against ``dist``'s. For one
            target, ``Normal(0.0, sigma)`` with one ``sigma`` per row fits any ``dist``.
        n_samples: Monte Carlo draws, for several targets without a closed form.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import convolve
        >>> convolve(Normal(0.0, 3.0), Normal(0.0, 4.0)).scale
        tensor(5.)
    """
    dist, noise = _together([plain(as_dist(d, "convolve(dist, noise)")) for d in (dist, noise)])
    noise = _in_layout(noise, dist)
    for rule in (_closed_convolution, _conv_by_component):
        exact = rule(dist, noise)
        if exact is not None:
            return exact
    if n_samples is None:  # as many draws as a sum inside takes
        sums = [d for d in map(_unmapped, (dist, noise)) if isinstance(d, Convolved)]
        n_samples = max([0, *(d.n_samples or 0 for d in sums)]) or None

    def add(d: Distribution, e: Distribution) -> Distribution:
        return _sum_of_two(d, e, n_samples)

    # A sum over counts, or over draws of the noise, goes around the integrals; these are inside
    # each other in the base, whose density takes less work than the tails of the noise.
    many = math.prod(dist.event_shape) != 1
    outer, inner = [], []
    for d in _merged_terms([*_terms(dist), *_terms(noise)]):
        (outer if many or atoms(d) else inner).append(d)
    out = functools.reduce(add, inner or [outer.pop()])
    return functools.reduce(lambda e, d: add(d, e), reversed(outer), out)


def _unmapped(d: Any) -> Any:
    from ._affine import AffineTransformed

    return d.base_dist if isinstance(d, AffineTransformed) else d


def _terms(d: Any) -> list[Distribution]:
    """The independent laws whose sum is ``d``: more than one for a :class:`Convolved` or its
    affine image."""
    from ._affine import _apply, _Map

    if isinstance(d, Convolved):
        return [*_terms(d.base), *_terms(d.noise)]
    if not isinstance(_unmapped(d), Convolved):
        return [d]
    t, (first, *more) = d._affine, _terms(d.base_dist)
    first = _apply(first, _Map(k=t.scale, delta=t.loc, flips=True))
    return [first, *(_apply(x, _Map(k=t.scale, flips=True)) for x in more)]


def _merged_terms(terms: list[Distribution]) -> list[Distribution]:
    """``terms`` with one law for any two that have a closed form for their sum: two normals, or
    the counts of a source and of its background, take one integral less."""
    for i, j in itertools.combinations(range(len(terms)), 2):
        both = _closed_convolution(terms[i], terms[j])
        if both is not None:
            return _merged_terms([*terms[:i], both, *terms[i + 1 : j], *terms[j + 1 :]])
    return terms


def _sum_of_two(d: Distribution, e: Distribution, n_samples: int | None) -> Distribution:
    for rule in (_conv_by_component, _noisy_counts):
        exact = rule(d, e)
        if exact is not None:
            return exact
    return Convolved(d, e, n_samples=n_samples)


def _components(d: Any) -> tuple[Sequence[Distribution], Tensor] | None:
    """The components and the log weights of a mixture, of the part of one between limits, or of
    the image of one. Each component has one peak, where a quadrature knows its marks."""
    from ._affine import AffineTransformed

    if isinstance(d, Mixture):
        return list(d.components), d.logits
    if is_a(d, MixtureSameFamily):
        parts, axis = d.component_distribution, len(d.batch_shape)
        each = range(parts.batch_shape[-1])
        logits = cast(Tensor, d.mixture_distribution.logits)
        return [_map_params(lambda t, k=k: t.select(axis, k), parts) for k in each], logits
    limits, image = isinstance(d, Truncated), _is_transformed(d)
    found = _components(d.base if limits else d.base_dist) if limits or image else None
    if found is None:
        return None
    parts, logits = found
    if limits:
        cut = [Truncated(c, d.low, d.high) for c in parts]
        return cut, logits + torch.stack([c.log_mass for c in cut], -1)
    if isinstance(d, AffineTransformed):
        return [AffineTransformed(c, d._affine, validate_args=False) for c in parts], logits
    return [Transformed(c, d.transforms, validate_args=False) for c in parts], logits


def _conv_by_component(d: Distribution, e: Distribution) -> Distribution | None:
    """Of mixtures, on either side: the mixture of the sums of their components."""
    one, two = _components(d), _components(e)
    if one is None and two is None:
        return None
    if is_a(d, MixtureSameFamily) and two is None:  # all components at once
        return _conv_mixture(d, e)
    if is_a(e, MixtureSameFamily) and one is None:
        return _conv_mixture(e, d)
    zero = _ref(d).new_zeros(1)
    (parts, w), (others, v) = one or ([d], zero), two or ([e], zero)
    many = math.prod(d.event_shape) != 1
    sums = [(_closed_convolution if many else convolve)(a, b) for a in parts for b in others]
    if any(c is None for c in sums):
        return None
    logits = w.unsqueeze(-1) + v.unsqueeze(-2)
    return mixture(cast(list[Distribution], sums), logits.flatten(-2))


def _noisy_counts(d: Any, e: Distribution) -> Distribution | None:
    """``d + e`` for a ``d`` with point masses that has other units, or a few values."""
    from ._affine import AffineTransformed, _apply, _Map, shift

    if not atoms(d):
        return None
    if isinstance(d, AffineTransformed):  # in the units of the counts
        t = d._affine
        inner = _sum_of_two(d.base_dist, _apply(e, _Map(k=1.0 / t.scale, flips=True)), None)
        return _apply(inner, _Map(k=t.scale, delta=t.loc, flips=True))
    if type(d) is ZeroInflatedPoisson:
        parts = [e, convolve(Poisson(d.rate, validate_args=False), e)]
        return mixture(parts, torch.stack([d.gate_logits, torch.zeros_like(d.gate_logits)], -1))
    if type(d) in (Bernoulli, Categorical):
        logits = d.logits
        if type(d) is Bernoulli:
            logits = torch.stack([torch.zeros_like(logits), logits], -1)
        shape = torch.broadcast_shapes(logits.shape[:-1], e.batch_shape)
        each = _map_params(lambda t: t.unsqueeze(len(shape)), e.expand(shape))
        k = torch.arange(logits.shape[-1]).to(logits)
        return mixture(shift(each, k), logits.expand(*shape, -1), dim=-1)
    return None


def _gauss_rule(y: Tensor) -> tuple[Tensor, Tensor]:
    """The nodes and the weights on ``[0, 1]`` as ``[4, 1, ...]``, for panels of values like
    ``y``."""
    u, w = (as_like(a, y) for a in (_NODES, _WEIGHTS))
    shape = (-1, 1) + (1,) * y.dim()
    return u.reshape(shape), w.reshape(shape)


def _graded(
    one: Tensor, two: Tensor, powers: _Powers, u: Tensor, w: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """For panels with ends at the distances ``one`` and ``two`` from a bound: whether an end is
    much closer to it than the other, and for these the distances of nodes at even steps of the
    distance to a power (see :func:`_powers`), with the logarithms of their weights."""
    swap = one.abs() > two.abs()
    near, far = torch.where(swap, two, one), torch.where(swap, one, two)
    wide = 2.0 * near.abs() < far.abs()
    near, far = torch.where(wide, near, 0.0), torch.where(wide, far, 1.0)
    r, k = (
        p.reshape(p.shape[:1] + (1,) * (far.dim() - p.dim()) + p.shape[1:]).expand(
            -1, *far.shape[1:]
        )
        for p in powers
    )
    k = k.gather(0, ((r.unsqueeze(1) < far.abs()).sum(0) - 1).clamp(0, len(k) - 1))
    least = torch.finfo(far.dtype).tiny
    gap = 1.0 - (near / far).clamp_min(least).pow(k)
    v = 1.0 - gap * u
    new = far * v.pow(1.0 / k)
    new = torch.where(new.abs() < least, least * far.sign(), new)
    return wide, new, far.abs().log() + (gap / k * w).log() + (1.0 / k - 1.0) * v.log()


def _between(
    t: Tensor, bounds: Sequence[Any], y: Tensor, spare: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """The nodes ``[4 (J - 1), ...]`` between the ascending marks ``t [J, ...]``, for values like
    ``y``, with the logarithms of their weights: at even steps of a power of the distance to one of
    the ``bounds`` where the density is infinite. Those between equal marks may be ``spare``: a
    map may have no slope at an end."""
    width, (u, w) = t.diff(dim=0), _gauss_rule(y)
    x = t[:-1] + width * u
    log_w = width.clamp_min(torch.finfo(t.dtype).tiny).log() + w.log()
    for bound, powers in bounds:
        wide, new, log_new = _graded(t[1:] - bound, t[:-1] - bound, powers, u, w)
        x, log_w = torch.where(wide, bound + new, x), torch.where(wide, log_new, log_w)
    if spare is not None:
        x = torch.where(width > 0.0, x, spare.detach())
    return x.flatten(0, 1), log_w.flatten(0, 1)


def _for_values(marks: Tensor, y: Tensor) -> Tensor:
    """``marks [J, *batch]`` for each of the values ``y [*S, *batch]``."""
    marks = marks.reshape(marks.shape[:1] + (1,) * (y.dim() + 1 - marks.dim()) + marks.shape[1:])
    return marks.expand(-1, *y.shape)


def _moves_with(moving: Tensor, value: Tensor) -> Tensor:
    """``value`` with the derivative of ``moving``."""
    return value.detach() + (moving - moving.detach())


class Convolved(Distribution):
    """``f + e`` for independent ``f ~ base`` and ``e ~ noise``, without a closed form.

    Built by :func:`convolve`. For one target, by Gauss-Legendre quadrature between the marks
    of both; for several, the average over ``n_samples`` draws of the noise.
    """

    arg_constraints: dict = {}
    __repr__ = shown
    support = constraints.real

    def __init__(
        self,
        base: Distribution,
        noise: Distribution,
        n_samples: int | None = None,
        validate_args: bool | None = None,
    ) -> None:
        batch = torch.broadcast_shapes(base.batch_shape, noise.batch_shape)
        self.base = base if base.batch_shape == batch else _expanded(base, batch)
        self.noise = noise if noise.batch_shape == batch else _expanded(noise, batch)
        self.n_samples = None if n_samples is None else int(n_samples)
        names = f"{type(base).__name__} + {type(noise).__name__}"
        if self._one_target:
            if atoms(noise) or (atoms(base) and type(base) not in _COUNTS):
                raise ValueError(
                    f"{names}: these point masses have no density to convolve. Censor after the "
                    "convolution; for other values k, mix the noise around each: "
                    "w = dist.log_prob(k[:, None]).T; "
                    "mixture(Normal(k, sigma).expand(w.shape), w, dim=-1)"
                )
        elif self.n_samples is None:
            raise ValueError(
                f"no closed form for {names}; pass n_samples= to estimate the density from that "
                "many noise draws"
            )
        super().__init__(batch, base.event_shape, validate_args=False)

    def expand(self, batch_shape: _size, _instance: Any = None) -> Convolved:
        return Convolved(_expanded(self.base, batch_shape), self.noise, self.n_samples)

    @property
    def _one_target(self) -> bool:
        return math.prod(self.base.event_shape) == 1

    @property
    def has_rsample(self) -> bool:  # type: ignore[override]
        return _lean(self.base).has_rsample and _lean(self.noise).has_rsample

    @property
    def mean(self) -> Tensor:
        return with_moments(self.base).mean + with_moments(self.noise).mean

    @property
    def variance(self) -> Tensor:
        return with_moments(self.base).variance + with_moments(self.noise).variance

    def _parts(self, y: Tensor | None = None, knots: int = 128) -> _Parts:
        """The base and the noise with their marks, and what was taken off both: a law with a
        location is moved to 0, where the values near it keep all their digits. If one of them is
        an image under a map, it is the base. A recalibrated law keeps ``knots`` of its knots.
        Single precision becomes double where it has too few digits: next to a limit with an
        infinite density, or for an image at values ``y`` far larger than the noise is wide."""
        parts: list[Any] = [self.base, self.noise]
        if self.event_shape:
            parts = [marginal(d, 0) for d in parts]
        parts = [_with_few_knots(d, knots) for d in parts]
        if _is_image(parts[1]) and not (_is_image(parts[0]) or type(parts[0]) in _COUNTS):
            parts.reverse()
        moved = []
        for i, d in enumerate(parts):
            d, loc = _at_zero(d)
            if loc is not None:
                moved.append(loc)
            if type(d) is Poisson:  # with its derivative at a rate of 0
                d = Poisson(d.rate + torch.finfo(d.rate.dtype).tiny, validate_args=False)
            parts[i] = d
        marks = [_marks_before(parts[0]), _marks(parts[1])]
        marks[0] = marks[0]._replace(off=sum((loc.detach().abs() for loc in moved), 0.0))
        dtype, work = marks[0].at.dtype, work_dtype(marks[0].at.device)
        if dtype != work and not traced():
            few = any(m.bounds for m in marks)
            if not few and y is not None and _is_image(parts[0]):
                width = marks[1].at[-1] - marks[1].at[0]
                y = y.squeeze(-1) if self.event_shape else y
                few = bool((width < 2.0**14 * torch.finfo(dtype).eps * y.abs()).any())
            if few:
                wide = _map_params(lambda t: t.to(work) if t.is_floating_point() else t, self)
                return cast(Convolved, wide)._parts(knots=knots)
        return _Parts(parts, moved, marks)

    @classmethod
    def _rule(cls, base: Any, marks: list[_Marks], y: Tensor) -> tuple[Any, ...]:
        """The density of the base at the nodes (see :func:`density`), :meth:`_nodes`, and the sign
        of the map if the base is an image, whose nodes are values before the map."""
        if not _is_image(base):
            x, *more = cls._nodes(base, marks, y)
            return cls._base_density(base, x), x, *more, 1.0
        x, *more = cls._nodes_before(base, marks, y)
        return density(base.base_dist, x), x, *more

    @staticmethod
    def _nodes_before(base: Any, marks: list[_Marks], y: Tensor) -> tuple[Tensor, ...]:
        """:meth:`_nodes` for the image ``g(X)`` of another law, with values of ``X`` in place of
        those of the base: there the integrand has no slope of ``g``, which may be without bounds
        or, where ``g`` levels off, too small for the digits of its values. The marks stay in the
        base as ``y`` moves, unless the density of the noise jumps at some of them. Last comes the
        sign of ``g``."""
        of_x, of_e = marks
        t, e = (_for_values(m.at, y) for m in marks)
        at, jumps = (y.detach() if of_e.jumps is None else y) - e, None
        if of_e.jumps is not None:
            jumps = _for_values((of_e.at.unsqueeze(1) == of_e.jumps).any(1), y)
            slack = 8.0 * torch.finfo(y.dtype).eps * (y.abs() + e.abs() + of_x.off).detach()
            for end in limits(base, y):  # which some values miss by their rounding
                at = at if end is None else torch.where((at - end).abs() <= slack, end, at)
        before, sign, outside = _pull(base, at)
        before = _endless(before, sign, outside)
        more = _placed(before, t, jumps)
        last = torch.where(before.isinf(), before.detach(), more)[[0, -1]]
        t = _merged(more, t)
        ends = [(origin(base, y - b), (r[:1], k[:1])) for b, (r, k) in of_e.bounds]
        x, log_w = _between(t, [*of_x.bounds, *ends], y, of_x.middle)
        return x, y - _finite_slope(base, x, of_x.middle), log_w, last, sign

    @staticmethod
    def _nodes(base: Distribution, marks: list[_Marks], y: Tensor) -> tuple[Tensor, ...]:
        """For ``y [*S, *batch]``: the values ``x`` of the base and ``e`` of the noise at the nodes
        ``[J, *S, *batch]``, their log weights, and the values of the base between which the
        noise lies, the upper one first.

        A small ``x`` has lost its digits in ``y - x``, and a small ``e`` in ``y - e``: so both are
        kept for each mark, and each width is the difference of the smaller ones. As ``y`` moves, a
        mark where a density jumps keeps its place in that law, and each other one its distance to
        the nearest mark of the law with more marks around it: the steep slopes of that law would
        cancel in the sum, but only to so many digits."""
        x, e = (_for_values(m.at, y) for m in marks)
        if type(base) in _COUNTS:
            last = _bounds(_constraint(base))[1]
            near, away = (y - e).detach().floor() + 0.5, torch.arange(len(e)).to(y) - len(e) // 2
            # Steps of 1, 1, 2, 4, ... counts around y at least, for noise narrower than a count.
            least = away.sign() * (2.0 if marks[1].jumps is None else 1.0) ** (away.abs() - 1.0)
            least = near[len(e) // 2] - least.reshape((-1,) + (1,) * y.dim())
            above = away.reshape(least.shape[:1] + (1,) * y.dim()) < 0.0
            near = torch.where(above, near.maximum(least), near.minimum(least))
            x = torch.cat([x, near]).clamp_min(-0.5)
            x = x if last is None else x.minimum(last + 0.5)
            return *_sum_between(x.sort(0).values, y), x[[-len(e), -1]]
        placed = []
        for i, (own, other) in enumerate(((x, e), (e, x))):
            size = y.abs() + own.abs() + marks[0].off
            at, met, gap = _beside(y.detach() - own.detach(), other, size)
            near = own.detach().diff(dim=0)
            near = 0.5 * (torch.cat([near[:1], near]) + torch.cat([near, near[-1:]]))
            # Where two laws jump, the tails of the noise go with the base.
            both = marks[1 - i].jumps is not None and (i or marks[0].jumps is None)
            moves = met if both else torch.zeros_like(met)
            moves = moves if marks[i].jumps is not None else moves | (gap < near)
            pair = torch.where(moves, y - at, own), torch.where(moves, at, y - own)
            placed.append((*(pair[::-1] if i else pair), moves if i else ~moves))
        ends = placed[1][0][[0, -1]]
        x, e, fixed = (torch.cat(p) for p in zip(*placed, strict=True))
        order = x.argsort(dim=0, descending=True, stable=True)
        x, e, fixed = (m.gather(0, order) for m in (x, e, fixed))
        order = e.argsort(dim=0, stable=True)  # where values of e round to the same, x decides
        x, e, fixed = (m.gather(0, order) for m in (x, e, fixed))
        by_x, by_e = -x.diff(dim=0), e.diff(dim=0)
        width = torch.where((x[1:] + x[:-1]).abs() < (e[1:] + e[:-1]).abs(), by_x, by_e)
        width = width.clamp_min(torch.finfo(y.dtype).tiny)
        width = _moves_with(torch.where(fixed[1:] & fixed[:-1], by_x, by_e), width)
        u, w = _gauss_rule(y)
        nodes, log_w = [x[:-1] - by_x * u, e[:-1] + by_e * u], width.log() + w.log()
        for i, of_one in enumerate(marks):
            for bound, powers in of_one.bounds:
                one, two = (z - bound for z in ((x[1:], x[:-1]), (e[1:], e[:-1]))[i])
                wide, new, log_new = _graded(one, two, powers, u, w)
                new = bound + new
                nodes[i] = torch.where(wide, new, nodes[i])
                nodes[1 - i] = torch.where(wide, y - new, nodes[1 - i])
                log_w = torch.where(wide, log_new, log_w)
        return *(n.flatten(0, 1) for n in nodes), log_w.flatten(0, 1), ends

    def _value(self, value: Tensor, parts: _Parts) -> Tensor:
        y = as_like(value, _ref(parts.laws[1]))
        y = y.squeeze(-1) if self.event_shape else y
        for loc in parts.moved:
            y = y - loc
        return y.expand(torch.broadcast_shapes(y.shape, self.batch_shape))

    def _blocks(self, value: Tensor) -> list[slice]:
        """Slices of many values for each row: every value takes a few hundred nodes."""
        if value.dim() <= len(self.batch_shape + self.event_shape) or traced():
            return [slice(None)]
        size = max(value[:1].numel(), self.batch_shape.numel())
        return row_blocks(len(value), 512 * size)

    def _density(self, value: Tensor) -> Density:
        if len(blocks := self._blocks(value)) > 1:
            lp, inside = zip(*(self._density(value[b]) for b in blocks), strict=True)
            return torch.cat(lp), None if inside[0] is None else torch.cat(inside)
        if not self._one_target:
            assert self.n_samples is not None
            e = _lean(self.noise).sample(torch.Size([self.n_samples]))
            extra = (1,) * (value.dim() - e.dim() + 1)
            lp, inside = density(self.base, value - e.reshape(e.shape[:1] + extra + e.shape[1:]))
            return pooled(lp - math.log(self.n_samples), inside, 0)
        parts = self._parts(value)
        (base, noise), y = parts.laws, self._value(value, parts)
        if type(base) is Poisson and type(noise) is Normal:
            x, e, log_w = _sum_between(_likely_counts(base.rate, noise.scale, y), y)
            lp, inside = self._base_density(base, x)
        else:
            (lp, inside), _, e, log_w, *_ = self._rule(base, parts.marks, y)
        lq, too = density(noise, e)
        lp, inside = pooled(lp + lq + log_w, _all(inside, too, 0), 0)
        return lp.to(_ref(self.noise)), inside

    @staticmethod
    def _base_density(base: Distribution, x: Tensor) -> Density:
        if type(base) in _COUNTS:  # between the whole numbers too, where the rule has some nodes
            return cast(Tensor, _elementary.log_density(base, x)).to(_ref(base)), None
        return density(base, x)

    def log_prob(self, value: Tensor) -> Tensor:
        return log_density(self, value)

    def _log_tail(self, value: Tensor, upper: bool, parts: _Parts | None = None) -> Tensor:
        return self._log_tails(value, parts)[upper]

    def _log_tails(self, value: Tensor, parts: _Parts | None = None) -> tuple[Tensor, Tensor]:
        """``log F(value)`` and ``log(1 - F(value))``."""
        if self.event_shape:
            raise NotImplementedError("cdf is defined for a scalar event only")
        parts = parts or self._parts(value)
        if len(blocks := self._blocks(value)) > 1:
            below, above = zip(*(self._log_tails(value[b], parts) for b in blocks), strict=True)
            return torch.cat(below), torch.cat(above)
        (base, noise), y = parts.laws, self._value(value, parts)
        far = y.isinf()
        y_here = torch.where(far, 0.0, y)
        at_x, x, e, log_w, ends, sign = self._rule(base, parts.marks, y_here)
        law = base.base_dist if _is_image(base) else base
        mass = within(*at_x) + log_w
        below, above = (mass + _log_tail(noise, e, up) for up in (False, True))
        below_low, below_high, above_low, above_high = _tails(law, ends[1], ends[0], (False, False))

        def tail(up: bool, own: Tensor, other: Tensor) -> Tensor:
            """The noise hardly moves the base beyond ``end`` to the other side of the value: all
            of it counts, less the little that is moved."""
            end, stay, move = (ends[0], above, below) if up else (ends[1], below, above)
            near = (x < end) == ((sign > 0) == up)
            rest = _by_sign(sign, lambda: own, lambda: other)
            stay = [torch.where(near, stay, -math.inf), rest.unsqueeze(0)]
            whole = log_sum(torch.cat(stay), 0)
            moved = move - whole.clamp_min(torch.finfo(whole.dtype).min)
            moved = torch.where(near, -math.inf, moved).exp().sum(0)
            every = moved >= 1.0  # where the map reaches no value as far as that end
            kept = torch.log1p(-torch.where(every, 0.0, moved))
            return torch.where(every, -math.inf, whole + kept)

        low, high = tail(False, below_low, above_low), tail(True, above_high, below_high)
        total = torch.logaddexp(low, high)
        below = torch.where(far, torch.where(y > 0.0, 0.0, -math.inf), low - total)
        above = torch.where(far, torch.where(y < 0.0, 0.0, -math.inf), high - total)
        return below.to(_ref(self.noise)), above.to(_ref(self.noise))

    def cdf(self, value: Tensor) -> Tensor:
        return self._log_tail(value, upper=False).exp()

    def _tail_quantile(self, q: Tensor, upper: Tensor | None = None) -> Tensor:
        parts = self._parts()  # once for every step of the search
        return _solve(self, q, upper, lambda x, up: self._log_tail(x, up, parts))

    def icdf(self, value: Tensor) -> Tensor:
        ref = _ref(self.base)
        q = as_like(value, ref)
        return self._tail_quantile(q.expand(torch.broadcast_shapes(q.shape, self.batch_shape)))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        return _lean(self.base).rsample(sample_shape) + _lean(self.noise).rsample(sample_shape)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return _lean(self.base).sample(sample_shape) + _lean(self.noise).sample(sample_shape)


# The CRPS of ``X + e`` with normal noise ``e``, or of a mixture of such sums, is
# ``E|X + e - y| - E|X - X' + e - e'| / 2``: the noise is averaged exactly, and X is a few dozen
# nodes, one set for each row instead of one for each value of a CDF.

_GAP = np.abs(_NODES[:, None] - _NODES)  # between the nodes of a panel of length 1
_MEAN_GAP = float(_WEIGHTS @ _GAP @ _WEIGHTS)


def _mean_distance(x: Tensor, sigma: Tensor | float) -> Tensor:
    """``E|x + sigma Z|`` for a standard normal ``Z``."""
    unit = math.sqrt(2.0) * sigma
    z = x / unit
    return x * torch.erf(z) + unit * _INV_SQRT_PI * torch.exp(-z.square())


def _missed(x: Tensor, m: Tensor, step: Tensor) -> Tensor:
    """What the double sum of ``|x - x'|`` over the nodes ``x [4, J, ...]`` of each panel, with
    masses ``m`` and weights ``step``, misses of its integral: the kernel has a corner where
    ``x = x'``. The integral is that of ``2 F (1 - F)``."""
    upto = torch.einsum("ia,a...->i...", as_like(_UPTO / _WEIGHTS, m), m)
    whole = 2.0 * (step * upto * (m.sum(0) - upto)).sum(0)
    return whole - torch.einsum("a...,b...,ab...->...", m, m, (x.unsqueeze(1) - x).abs())


def _corner(h: Tensor, sigma: Tensor) -> Tensor:
    """The share of :func:`_missed` that is left for a panel of length ``h`` where noise with
    standard deviation ``sigma`` rounds the corner, from that of a constant density."""
    eta = (0.5 * h / sigma).clamp(0.7, 1e4)
    weights = as_like(np.outer(_WEIGHTS, _WEIGHTS), h)
    gaps = as_like(_GAP, h).reshape((4, 4) + (1,) * h.dim())
    double = torch.einsum("ab,ab...->...", weights, _mean_distance(gaps * eta, math.sqrt(0.5)))
    square, curve = eta.square(), torch.exp(-eta.square())
    integral = (square + 1.5) * eta * torch.erf(eta)
    integral = integral + ((square + 1.0) * curve - 1.0) * _INV_SQRT_PI
    share = (integral / (3.0 * square) - double) / (eta * (1.0 / 3.0 - _MEAN_GAP))
    return torch.where(0.5 * h > 0.7 * sigma, share, 0.0)


def _noisy_nodes(d: Any, y: Tensor) -> tuple[Tensor, ...]:
    """For ``X + e`` with batch shape ``[N, K]`` and ``y [N, 1]``: ``E|X + e - y|``; nodes
    ``[I, N, K]`` of ``X`` less a location, their masses, the location and the scale of ``e``;
    what the double sum over the nodes misses; the square root of the integral of the squared
    probability beyond the last nodes ``[2, N, K]``, whose mass is counted there; a bound of the
    error that this makes; and 1 where the nodes do not resolve ``X``."""
    if type(d) is Normal:
        zero = torch.zeros_like(d.loc)
        x, ends = zero.unsqueeze(0), zero.expand(2, *zero.shape)
        first = _mean_distance(y - d.loc, d.scale)
        return first, x, torch.ones_like(x), d.loc, d.scale, zero, ends, zero, zero
    parts = d._parts(y, knots=32)  # the score hardly needs the others
    (base, noise), (marks, of_noise) = parts.laws, parts.marks
    if type(noise) is not Normal:
        base, noise, marks, of_noise = noise, base, of_noise, marks
    counted, image = type(base) in _COUNTS, _is_image(base)
    law = base.base_dist if image else base  # an image has nodes t of the law before the map
    marks, sigma = _marks(law) if image else marks, noise.scale
    centre = marks.middle.expand(d.batch_shape)
    t = _for_values(marks.at.sort(0).values, centre)
    at, centre = (_push(base, v) if image else v for v in (t, centre))
    with torch.no_grad():  # for a tail that is a power of the distance
        reach = (at[[0, -1]] - centre).abs()
        last, inner = _log_tail(law, t[:2], False), _log_tail(law, t[[-1, -2]], True)
        last, inner = torch.stack([last, inner], 1)
        power = (inner - last) / (reach / (at[[1, -2]] - centre).abs()).log()
        power = torch.where(last > -math.inf, power, math.inf)
        length = torch.where(power >= 0.8, reach / (2.0 * power - 1.0), 0.0)
        near = [(at - at[i]).abs() < 1e-5 * reach[i].minimum(sigma) for i in (0, -1)]
    if image:
        t = _merged(_placed(_marks_by_share(base, t), t), t)
        at = _push(base, t)
        near = [(at - at[i]).abs() < 1e-5 * reach[i].minimum(sigma) for i in (0, -1)]
    if bool((near[0][1] | near[1][-2]).any()):
        # The density may be infinite at an end: what lies this close to it is as good as there.
        t = torch.where(near[0], torch.where(near[0], t, t[0]).amax(0), t)
        t = torch.where(near[1], torch.where(near[1], t, t[-1]).amin(0), t)
        at = _push(base, t) if image else t
    ends = at[[0, -1]]
    tail = torch.stack([_log_tail(law, t[0], False), _log_tail(law, t[-1], True)]).exp()

    def masses(at_x: Density, log_w: Tensor) -> tuple[Tensor, Tensor]:
        m = (within(*at_x) + log_w).exp()
        total = m.sum(0) + tail.sum(0)
        return torch.cat([tail, m]) / total, (total - 1.0).abs()

    z = d._value(y, parts)
    at_x, x, e, log_w, *_ = d._rule(base, [marks._replace(at=t), of_noise], z)
    m, error = masses(at_x, torch.where((x > t[0]) & (x < t[-1]), log_w, -math.inf))
    first = (m * _mean_distance(torch.cat([z - ends, e]), sigma)).sum(0)
    if counted:
        x, _, log_w = _sum_between(t, centre)
    else:
        x, log_w = _between(t, marks.bounds, centre, marks.middle if image else None)
    at_x, step = d._base_density(law, x), log_w.exp()
    for f in base.transforms if image else ():
        before, x = x, f(x)
        step = step * f.log_abs_det_jacobian(before, x).exp()
    m, too = masses(at_x, log_w)
    panel, nodes, step = (v.unflatten(0, (4, -1)) for v in (m[2:], x, step))
    (u, w), h = _gauss_rule(centre), at.diff(dim=0).abs()
    share = _corner(h, sigma)
    if counted:  # nothing for four counts, which have all pairs, and for many as for an integral
        few = h.clamp_min(4.0).pow(-2)
        share = share * (1.0 - 16.0 * few) * (1.0 - 2.6 * few)
        panel = panel * torch.where(h > 4.0, h * w / step, 0.0)
        nodes, step = h * u, h * w
    missed = (_missed(nodes, panel, step) * share).sum(0)
    with torch.no_grad():
        lost = (error > 2e-4) | (too > 2e-4) | (counted & (sigma < 0.5))
        lost = lost | ~(power >= 0.8).all(0)
        far = ((z - centre).abs() + 4.0 * sigma - reach).clamp_min(0.0)
        error = (last.exp() * far).sum(0)
    x = torch.cat([ends, x.to(t)])
    loc = torch.stack(torch.broadcast_tensors(z, *parts.moved)[1:]).sum(0)
    return first, x, m, loc, sigma, missed, tail * length.sqrt(), error, lost.to(t)


def _noisy_score(laws: list[Any], weights: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """The CRPS of a mixture of ``laws``, each with batch shape ``[N, K]``, at ``y [N]``, and the
    rows where the nodes are not enough for it."""
    first = second = beyond = error = lost = y.new_zeros(())
    nodes, origin = [], None
    for d, w in zip(laws, weights.split([d.batch_shape[1] for d in laws], 1), strict=True):
        near, x, m, loc, sigma, missed, end, bound, bad = _noisy_nodes(d, y.unsqueeze(1))
        origin = loc[:, :1] if origin is None else origin
        first, beyond = first + (w * near).sum(1), beyond + (w * end).sum(2)
        second = second + (w.square() * missed).sum(1)
        error, lost = error + (w * bound).sum(1), lost + (w * bad).sum(1)
        each = torch.broadcast_tensors(x + (loc - origin), w * m, sigma)
        nodes.append([v.transpose(1, 2).flatten(0, 1) for v in each])
    x, m, sigma = (torch.cat(v) for v in zip(*nodes, strict=True))
    for i in range(len(x)):  # each node with itself and with those after it
        distance = _mean_distance(x[i:] - x[i], torch.hypot(sigma[i:], sigma[i]))
        pairs = m[i:] * m[i] * distance
        second = second + 2.0 * pairs.sum(0) - pairs[0]
    score = first - 0.5 * second + beyond.square().sum(0)
    # Where the score is a small rest of two large means, it has lost too many digits as well.
    lost = (error > 5e-3 * score) | (score < 2e-3 * first) | (lost > 1e-4)
    return score.to(y), lost


@closed_form(Convolved)
def _crps_with_noise(d: Any, y: Tensor) -> Tensor | None:
    """Of a sum with normal noise, or of a mixture of such sums; ``None`` for all others, and for
    the image of a law under a map with a pole at one of its ends, which would be a node. Rows
    that the nodes do not resolve go to the integral of the CDF."""
    batch, shape = d.batch_shape, torch.broadcast_shapes(d.batch_shape, y.shape)
    stacked, mixed = is_a(d, MixtureSameFamily), isinstance(d, Mixture)
    laws = [d.component_distribution] if stacked else d.components if mixed else [d]
    noisy = [type(c) is Convolved and Normal in (type(c.base), type(c.noise)) for c in laws]
    known = [a or type(c) is Normal for a, c in zip(noisy, laws, strict=True)]
    if traced() or d.event_shape or not (any(noisy) and all(known) and _apart(d)):
        return None
    if any(_has_pole(part) for c in laws if type(c) is Convolved for part in (c.base, c.noise)):
        return None
    if stacked:
        weights = cast(Tensor, d.mixture_distribution.probs)
    else:
        weights = d.probs if mixed else torch.ones_like(y[..., None])
        laws = [_map_params(lambda t: t.unsqueeze(len(batch)), c) for c in laws]

    def rows(t: Tensor) -> Tensor:
        return t.reshape(shape.numel(), *t.shape[len(shape) :])

    laws = [_map_params(rows, c.expand(shape + c.batch_shape[-1:])) for c in laws]
    weights, y = rows(weights.expand(shape + weights.shape[-1:])), rows(y.expand(shape))
    done = [
        _noisy_score([_map_params(lambda t, b=b: t[b], c) for c in laws], weights[b], y[b])
        for b in row_blocks(len(y), 1024 * weights.shape[-1])
    ]
    score, lost = (torch.cat(v) for v in zip(*done, strict=True))
    if bool(lost.any()):
        left = _map_params(lambda t: rows(t)[lost], d.expand(shape))
        score = score.masked_scatter(lost, crps_by_quadrature(left, y[lost]))
    return score.reshape(shape)


def _conv_draws(d: Empirical, e: Distribution) -> Distribution:
    """Draws + noise: the mixture of the noise around each draw. Draws + draws: the sums of all
    pairs, or of at least 1,000 random ones that use every draw about equally often."""
    from ._affine import shift

    batch = torch.broadcast_shapes(d.batch_shape, e.batch_shape)
    if not isinstance(e, Empirical):
        return mixture(shift(e, d.expand(batch).samples), dim=0)
    many, few = sorted((d.expand(batch).samples, e.expand(batch).samples), key=len, reverse=True)
    n, m = len(many), len(few)
    with nullcontext() if traced() else seeded(0):
        order = torch.randperm(m, device=few.device)
    k = torch.arange(n * min(m, math.ceil(1000 / n)), device=few.device)
    pairs = many[k % n] + few[order[(k + k // math.lcm(n, m)) % m]]  # no pair twice
    return Empirical(pairs, 0, d.event_dims, validate_args=False)


for _noise_type in (Normal, MultivariateNormal, LowRankMultivariateNormal, Independent):
    _CONVOLUTIONS[(MixtureSameFamily, _noise_type)] = _conv_mixture


# ---------------------------------------------------------------------------
# censor and truncate
# ---------------------------------------------------------------------------


def _bound(value: _Bound, base: Distribution) -> Tensor | None:
    """A limit in the layout, the dtype and on the device of the values of ``base``."""
    if value is None:
        return None
    ref, shape = _ref(base), base.batch_shape + base.event_shape
    return _per_row(as_like(value, ref), shape)


class _Bounded(Distribution):
    """Shared plumbing: a univariate base and optional per-row bounds."""

    arg_constraints: dict = {}
    __repr__ = shown
    support = constraints.real

    def __init__(self, base: Distribution, low: _Bound, high: _Bound) -> None:
        if base.event_shape:
            raise ValueError(
                f"{type(self).__name__} needs a scalar event; for vector targets apply it to "
                "the base of an Independent distribution"
            )
        if low is None and high is None:
            raise ValueError("give low=, high= or both")
        lo, hi = _bound(low, base), _bound(high, base)
        shapes = [base.batch_shape] + [b.shape for b in (lo, hi) if b is not None]
        batch = torch.broadcast_shapes(*shapes)
        self.base = base if base.batch_shape == batch else _expanded(base, batch)
        self.low = None if lo is None else lo.expand(batch)
        self.high = None if hi is None else hi.expand(batch)
        super().__init__(batch, validate_args=False)

    def expand(self, batch_shape: _size, _instance: Any = None) -> _Bounded:
        return type(self)(_expanded(self.base, batch_shape), self.low, self.high)

    def _value(self, value: Tensor) -> Tensor:
        ref = self.low if self.low is not None else self.high
        assert ref is not None
        return as_like(value, ref)

    def _clamp(self, x: Tensor) -> Tensor:
        """``x`` between the limits."""
        return clip(x, self.low, self.high)

    @property
    def _atoms(self) -> int:
        return atoms(self.base)

    @property
    def _jumps(self) -> bool:
        return jumps(self.base)

    def _nearest(self, x: Tensor, masses: int) -> Tensor:
        return nearest(self.base, x, masses)

    def _between(self, x: Tensor, log_tail: Tensor, upper: bool, before: bool) -> Tensor:
        """``log_tail``, that of :func:`_log_tail`, for ``x`` between the limits; beyond them the
        probability is 0 or 1."""
        masses = jumps(self)
        if self.low is not None:
            none = x < self.low if masses and not before else x <= self.low
            log_tail = torch.where(none, 0.0 if upper else -math.inf, log_tail)
        if self.high is not None:
            every = x > self.high if masses and before else x >= self.high
            log_tail = torch.where(every, -math.inf if upper else 0.0, log_tail)
        return log_tail


def _bounded(cls: type, dist: Distribution, low: _Bound, high: _Bound) -> Distribution:
    """``cls(dist, low, high)``, target by target for an ``Independent`` distribution and for
    any distribution over a single target."""
    dist = as_dist(dist, "censor(dist, low, high) or truncate(dist, low, high)")
    if isinstance(low, (int, float)) and isinstance(high, (int, float)) and low > high:
        raise ValueError(f"low={low} is above high={high}")
    if dist.event_shape == (1,) and not is_a(dist, Independent):
        dist = Independent(_per_target(dist), 1, validate_args=False)
    if is_a(dist, Independent):
        inner = _bounded(cls, dist.base_dist, low, high)
        return Independent(inner, dist.reinterpreted_batch_ndims, validate_args=False)
    if _is_transformed(dist) and atoms(dist):
        return _bounded_image(cls, dist, low, high)
    if isinstance(dist, _Bounded) and type(dist) is cls:  # limits set twice are one pair
        low, high = (_bound(limit, dist) for limit in (low, high))
        low, high = _tighter(dist.low, low, torch.maximum), _tighter(dist.high, high, torch.minimum)
        dist = dist.base
    return cast(Distribution, cls(dist, low, high))


def _tighter(
    one: Tensor | None, two: Any, pick: Callable[[Tensor, Tensor], Tensor]
) -> Tensor | None:
    """The one of two limits, each of which may be missing, that lies inside the other."""
    if one is None or two is None:
        return two if one is None else one
    return pick(one, as_like(two, one))


def _bounded_image(cls: type, dist: Any, low: _Bound, high: _Bound) -> Distribution:
    """The image of the base with the limits, where its point masses can be compared with them."""
    from ._affine import AffineTransformed

    sign = math.prod(t.sign for t in dist.transforms)
    by_row = isinstance(sign, Tensor)  # it may differ from row to row: both limits are needed
    if by_row:
        low, high = -math.inf if low is None else low, math.inf if high is None else high

    def back(end: Tensor) -> Tensor:  # an infinite limit does not move: its slope would be NaN
        with torch.no_grad():
            far = origin(dist, end)
        none = end.isinf()
        return torch.where(none, far, origin(dist, torch.where(none, 0.0, end)))

    ends = [_bound(limit, dist) for limit in (low, high)]
    a, b = (None if end is None else back(end) for end in ends)
    if by_row and a is not None and b is not None:
        a, b = torch.where(sign > 0, a, b), torch.where(sign > 0, b, a)
    elif not by_row and sign < 0:
        a, b = b, a
    inner = _bounded(cls, dist.base_dist, a, b)
    if isinstance(dist, AffineTransformed):
        return AffineTransformed(inner, dist._affine, validate_args=False)
    return Transformed(inner, dist.transforms, validate_args=False)


def censor(dist: Distribution, low: _Bound = None, high: _Bound = None) -> Distribution:
    r"""What an instrument with limits reports: values below ``low`` read ``low``, values above
    ``high`` read ``high``.

    .. math::
        p(y) = \begin{cases}
            P(Y \le \text{low}) & y = \text{low} \\
            f(y) & \text{low} < y < \text{high} \\
            P(Y \ge \text{high}) & y = \text{high}
        \end{cases}

    The limits carry point masses, and ``log_prob`` is the censored log-likelihood: the log
    density between the limits, the log mass at them. A row that says no more than
    ``y <= limit`` has ``low=limit`` and the target ``limit``; a saturated value has
    ``high=level`` and the target ``level``. Counts work in the same way.

    Censor last, in the units of the targets, as in ``censor(propagate(units, dist), low)``: a
    limit that goes through a change of units may miss its targets by a rounding error. The
    calibrated intervals of a conformal output are cut at the limits and keep their coverage:
    ``interval(censor(out, low=0.0))`` for a target that cannot be negative.

    Args:
        dist: Distribution of the value that an instrument without limits would report.
            ``Independent`` distributions are censored target by target.
        low: Lower limit, a number or one per row (``[N]`` and ``[N, 1]`` are the same for one
            target); ``-inf`` or ``None`` for none.
        high: Upper limit, likewise; ``inf`` or ``None`` for none.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import censor
        >>> d = censor(Normal(torch.zeros(2), torch.ones(2)), low=torch.tensor([0.0, -torch.inf]))
        >>> d.log_prob(torch.tensor([0.0, 0.0]))  # log 0.5, then the log density at 0
        tensor([-0.6931, -0.9189])
    """
    dist = as_dist(dist, "censor(dist, low, high)")
    least, most = (_bound(limit, dist) for limit in (low, high))

    def cut(end: Tensor) -> Tensor:
        end = end if least is None else torch.maximum(end, least.to(end))
        return end if most is None else torch.minimum(end, most.to(end))

    return _carry_bounds(dist, _bounded(Censored, dist, low, high), cut)


class Censored(_Bounded):
    """A univariate ``base`` censored to ``[low, high]`` (built by :func:`censor`)."""

    def __init__(
        self,
        base: Distribution,
        low: _Bound = None,
        high: _Bound = None,
        validate_args: bool | None = None,
    ) -> None:
        super().__init__(base, low, high)

    @property
    def mean(self) -> Tensor:
        raise NotImplementedError(UNKNOWN_BEYOND)

    @property
    def variance(self) -> Tensor:
        raise NotImplementedError(UNKNOWN_BEYOND)

    @property
    def _atoms(self) -> int:
        return max(1, atoms(self.base))

    def _nearest(self, x: Tensor, masses: int) -> Tensor:
        ends = [torch.where(b.isinf(), math.nan, b) for b in (self.low, self.high) if b is not None]
        near = torch.broadcast_tensors(self._clamp(nearest(self.base, x, masses)), *ends)
        return closest(torch.stack(near, -1), x, -1)

    def _beyond(self, x: Tensor) -> Tensor:
        return (self._clamp(x) != x) & ~x.isnan()

    @property
    def has_rsample(self) -> bool:  # type: ignore[override]
        return _lean(self.base).has_rsample

    def _density(self, value: Tensor) -> Density:
        value = self._value(value)
        lp, inside = density(self.base, self._clamp(value))
        if self.low is not None:
            at = value <= self.low
            lp = torch.where(at, _log_cdf(self.base, torch.where(at, self.low, value)), lp)
            inside = None if inside is None else inside | at
        if self.high is not None:
            at = value >= self.high
            rest = _log_tail(self.base, torch.where(at, self.high, value), True, before=True)
            lp = torch.where(at, rest, lp)
            inside = None if inside is None else inside | at
        return lp, inside

    def log_prob(self, value: Tensor) -> Tensor:
        return log_density(self, value)

    def _log_tail(self, x: Tensor, upper: bool, before: bool = False) -> Tensor:
        x = self._value(x)
        inside = _log_tail(self.base, self._clamp(x), upper, before)
        return self._between(x, inside, upper, before)

    def cdf(self, value: Tensor) -> Tensor:
        value = self._value(value)
        c = _cdf(self.base, self._clamp(value))
        if self.low is not None:
            c = torch.where(value < self.low, torch.zeros_like(c), c)
        if self.high is not None:
            c = torch.where(value >= self.high, torch.ones_like(c), c)
        return c

    def _cdf_ends(self, value: Tensor, wide: bool) -> tuple[Tensor, Tensor]:
        """``P(Y < y)`` and ``P(Y <= y)``."""
        value = self._value(value)
        below, upto = _cdf_ends(self.base, self._clamp(value), wide)
        if self.low is not None:
            below = torch.where(value <= self.low, 0.0, below)
            upto = torch.where(value < self.low, 0.0, upto)
        if self.high is not None:
            below = torch.where(value > self.high, 1.0, below)
            upto = torch.where(value >= self.high, 1.0, upto)
        return below, upto

    def icdf(self, value: Tensor) -> Tensor:
        q = self._value(value)
        q = q.expand(torch.broadcast_shapes(q.shape, self.batch_shape))
        return self._clamp(_quantile(self.base, q))

    def _tail_quantile(self, q: Tensor, upper: Tensor) -> Tensor:
        """The value with mass ``q`` below it, or above it where ``upper``."""
        return self._clamp(_quantile(self.base, q, upper))

    def _landmarks(self, like: Tensor) -> Tensor:
        return self._clamp(landmarks(self.base, like))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        return self._clamp(_lean(self.base).rsample(sample_shape))

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self._clamp(_lean(self.base).sample(sample_shape))


def truncate(dist: Distribution, low: _Bound = None, high: _Bound = None) -> Distribution:
    r"""``dist`` given that the value lies in ``[low, high]``: cut there and renormalised.

    .. math::
        p(y) = \frac{f(y)\, \mathbf 1\{\text{low} \le y \le \text{high}\}}
                    {F(\text{high}) - F(\text{low})}

    Use it when rows outside the bounds never enter the table, such as events too weak to
    trigger a detector; :func:`censor` is for rows that are listed at the limit. Draws carry
    gradients if ``dist`` has an ``icdf``; otherwise they come from a search on ``cdf``, without
    gradients.

    Args:
        dist: Distribution before the selection. ``Independent`` distributions are truncated
            target by target.
        low: Lower bound, a number or one per row, as in :func:`censor`.
        high: Upper bound, likewise.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import truncate
        >>> d = truncate(Normal(0.0, 1.0), low=0.0)  # half-normal
        >>> d.log_prob(torch.tensor(0.5)), d.mean
        (tensor(-0.3508), tensor(0.7979))
    """
    return _bounded(Truncated, dist, low, high)


def _draws_left(d: Any) -> tuple[Tensor, Tensor] | None:
    """The draws ``[S, *batch]`` of an :class:`Empirical` between limits, from the smallest to the
    largest, and which of them a truncation leaves; ``None`` for any other distribution."""
    if type(d) is Empirical:
        x = d._ordered().movedim(-1, 0)
        return x, torch.ones_like(x, dtype=torch.bool)
    if not isinstance(d, _Bounded) or (found := _draws_left(d.base)) is None:
        return None
    x, left = found
    inside = d._clamp(x)
    return (inside, left) if isinstance(d, Censored) else (x, left & (x == inside))


def _log_tails(d: Distribution, x: Tensor, before: bool) -> tuple[Tensor, Tensor]:
    """``log F(x)`` and ``log(1 - F(x))`` (see :func:`_log_tail`), which a sum finds together."""
    if type(d) is Convolved:
        return d._log_tails(x)
    return _log_tail(d, x, False, before), _log_tail(d, x, True, before)


def _tails(
    d: Distribution,
    low: Tensor | None,
    high: Tensor | None,
    before: tuple[bool, bool] = (True, False),
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``log F`` at ``low`` and ``high``, then ``log(1 - F)``, where a point mass at each of the two
    lies above it if ``before``. For an infinite bound, or a missing one, ``F`` is taken at a finite
    value, so that no gradient passes through ``F(inf)``."""
    ref = low if low is not None else high
    assert ref is not None
    low = torch.full_like(ref, -math.inf) if low is None else low
    high = torch.full_like(ref, math.inf) if high is None else high
    lo = torch.where(low.isinf(), torch.where(high.isinf(), 0.0, high - 1.0), low)
    hi = torch.where(high.isinf(), lo + 1.0, high)

    def tails(end: Tensor, at: Tensor, before: bool) -> list[Tensor]:
        beyond = (torch.where((end > 0) == upper, -math.inf, 0.0) for upper in (False, True))
        within = _log_tails(d, at, before)
        return [torch.where(end.isinf(), *t) for t in zip(beyond, within, strict=True)]

    below_low, above_low = tails(low, lo, before[0])
    below_high, above_high = tails(high, hi, before[1])
    return below_low, below_high, above_low, above_high


def _log_interval_mass(
    d: Distribution,
    low: Tensor | None,
    high: Tensor | None,
    before: tuple[bool, bool] = (True, False),
) -> Tensor:
    """``log P(low <= Y <= high)`` from whichever tail keeps the precision; the interval starts and
    ends just before these values where ``before`` is true, and just after them elsewhere."""
    below_lo, below_hi, above_lo, above_hi = _tails(d, low, high, before)

    def difference(log_a: Tensor, log_b: Tensor) -> Tensor:  # log(a - b)
        log_ratio = torch.where(log_a == -math.inf, -1.0, log_b - log_a)
        return log_a + _log1mexp(log_ratio.clamp(max=-torch.finfo(log_a.dtype).eps))

    lower = below_hi < above_lo
    out = torch.where(lower, difference(below_hi, below_lo), difference(above_lo, above_hi))
    if traced() or low is None or high is None or jumps(d):
        return out
    # The difference of two almost equal values has no digits left: the density times the width.
    ratio = torch.where(lower, below_lo - below_hi, above_hi - above_lo)
    short = (ratio > -(torch.finfo(out.dtype).eps ** 0.5)) & (high > low)
    if not bool(short.any()):
        return out
    width = torch.where(short, high - low, 1.0)
    log_p = within(*density(d, torch.where(short, low, 0.0) + 0.5 * width))
    return torch.where(short, log_p + width.log(), out)


class Truncated(Integrated, _Bounded):
    """A univariate ``base`` truncated to ``[low, high]`` (built by :func:`truncate`)."""

    def __init__(
        self,
        base: Distribution,
        low: _Bound = None,
        high: _Bound = None,
        validate_args: bool | None = None,
    ) -> None:
        super().__init__(base, low, high)

    @property
    def has_rsample(self) -> bool:  # type: ignore[override]
        return not is_discrete(self.base)

    @property
    def support(self) -> constraints.Constraint:  # type: ignore[override]
        """That of a base that counts, else the real line."""
        return cast(Any, self.base.support if is_discrete(self.base) else constraints.real)

    def _limits(self, like: Tensor) -> list[Tensor | None]:
        low, high = limits(self.base, like)
        return [_tighter(self.low, low, torch.maximum), _tighter(self.high, high, torch.minimum)]

    @property
    def log_mass(self) -> Tensor:
        """``log P(low <= Y <= high)`` under the base."""
        return _log_interval_mass(self.base, self.low, self.high)

    def _density(self, value: Tensor) -> Density:
        value = self._value(value)
        between = self._clamp(value)
        lp, inside = density(self.base, between)
        within = (value == between) | value.isnan()
        return lp - self.log_mass, within if inside is None else within & inside

    def log_prob(self, value: Tensor) -> Tensor:
        return log_density(self, value)

    def _log_tail(self, x: Tensor, upper: bool, before: bool = False) -> Tensor:
        x = self._value(x)
        x = x.floor() if is_discrete(self.base) else x
        inside = self._clamp(x)
        if upper:
            out = _log_interval_mass(self.base, inside, self.high, (before, False))
        else:
            out = _log_interval_mass(self.base, self.low, inside, (True, before))
        return self._between(x, (out - self.log_mass).clamp_max(0.0), upper, before)

    def cdf(self, value: Tensor) -> Tensor:
        return self._log_tail(value, upper=False).exp()

    def _tail_quantile(self, q: Tensor, upper: Tensor) -> Tensor:
        """The value with mass ``q`` below it, or above it where ``upper``. Solved in the tail of
        the base on that side, or in the other one where that has less mass beyond the value."""
        if type(self.base) is Empirical:
            return self._ranked(lambda n: torch.where(upper, 1.0 - q, q) * (n + 1.0) - 1.0)
        below_low, _, _, above_high = _tails(self.base, self.low, self.high)
        mass = self.log_mass
        level = torch.logaddexp(torch.where(upper, above_high, below_low), q.log() + mass)
        other = torch.logaddexp(torch.where(upper, below_low, above_high), (-q).log1p() + mass)
        far = other < level
        return self._clamp(_quantile_exp(self.base, torch.where(far, other, level), upper ^ far))

    def _ranked(self, rank: Callable[[Tensor], Tensor]) -> Tensor:
        """Of the ``n`` draws left, that with ``rank(n)`` below it; for a fraction, between two."""
        x, left = cast(tuple[Tensor, Tensor], _draws_left(self))
        n = left.sum(0)
        k = left.int().argmax(0) + rank(n).clamp_min(0.0).minimum(n - 1.0)
        return cast(Empirical, self.base)._at(k).masked_fill(n == 0, math.nan)

    def icdf(self, value: Tensor) -> Tensor:
        q = self._value(value)
        return self._tail_quantile(q, torch.zeros_like(q, dtype=torch.bool))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        ref = self.low if self.low is not None else self.high
        assert ref is not None
        u = torch.rand(shape, dtype=ref.dtype, device=ref.device)
        if type(self.base) is Empirical:
            return self._ranked(lambda n: (u * n).floor())
        return off_the_ends(self.base, self.icdf(u.clamp_min(torch.finfo(ref.dtype).tiny)))

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        """Draws of the base where its quantiles take a search: each is repeated until it lies
        between the limits, or found by that search after 50 of them."""
        with torch.no_grad():
            base = _lean(self.base)
            if type(base) is Empirical or has_quantiles(base) or traced() or not _apart(self):
                return self.rsample(sample_shape)
            axes, rows = len(self.batch_shape), self.batch_shape.numel()
            x = base.sample(sample_shape).reshape(math.prod(sample_shape), rows)
            law = _map_params(lambda t: t.reshape((rows,) + t.shape[axes:]), self)
            i, j = (law._clamp(x) != x).nonzero(as_tuple=True)
            law = _map_params(lambda t: t[j], law)  # one for each value beyond the limits
            for _ in range(50):
                if not len(i):
                    break
                x[i, j] = new = _lean(law.base).sample()
                again = law._clamp(new) != new
                i, j, law = _map_params(lambda t: t[again], (i, j, law))
            for b in row_blocks(len(i), 512) if len(i) else []:
                x[i[b], j[b]] = _map_params(lambda t: t[b], law).rsample()
            return x.reshape(self._extended_shape(torch.Size(sample_shape)))

    def _core(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """For a Normal base, where the mass is: ``sign, mode, t0, t1`` with density proportional
        to ``exp(-mode t - t^2 / 2)`` in ``t0 < t < t1``, for the standardized
        ``z = sign (mode + t)``."""
        loc, scale = self.base.loc, self.base.scale

        def standard(bound: Tensor | None, missing: float) -> Tensor:
            if bound is None:
                return torch.full_like(loc, missing)
            none = torch.isinf(bound)
            return torch.where(none, bound, (torch.where(none, 0.0, bound) - loc) / scale)

        a, b = standard(self.low, -math.inf), standard(self.high, math.inf)
        flip = a + b < 0  # onto the right of 0, as far as possible
        a, b = torch.where(flip, -b, a), torch.where(flip, -a, b)
        mode = a.clamp_min(0.0)
        reach = 2.0 * _DROP / ((mode.square() + 2.0 * _DROP).sqrt() + mode)
        start = torch.maximum(a - mode, -torch.full_like(a, 2.0 * _DROP).sqrt())
        return torch.where(flip, -1.0, 1.0), mode, start, torch.minimum(b - mode, reach)

    @property
    def _by_quadrature(self) -> bool:
        return type(self.base) not in (Normal, Empirical)

    def _moments(self) -> tuple[Tensor, Tensor]:
        """Mean and variance by quadrature: the closed form of a Normal cancels in the tails."""
        if self._by_quadrature:
            return super()._moments()
        if type(self.base) is Empirical:
            x, left = cast(tuple[Tensor, Tensor], _draws_left(self))
            n = left.sum(0)
            mean = torch.where(left, x, 0.0).sum(0) / n
            squares = torch.where(left, (x - mean).square(), 0.0 * mean).sum(0)
            return mean, squares / (n - 1).clamp_min(1)
        sign, mode, start, end = self._core()
        mass = first = second = torch.zeros_like(mode)
        for node, weight in zip(*_RULE[:2]):
            t = start + (end - start) * node
            w = weight * (-t * (mode + 0.5 * t)).exp()
            mass, first, second = mass + w, first + w * t, second + w * t.square()
        t = first / mass
        mean = self.base.loc + self.base.scale * sign * (mode + t)
        return self._clamp(mean), self.base.scale.square() * (second / mass - t.square())


_RULE = _gauss_legendre(32)
# How far below its peak a log density still counts.
_DROP = 32.0


def _ndtr_k(t: Tensor) -> Tensor:
    r"""``K(t) = \int_{-\infty}^t \Phi(s)^2 ds = t\Phi^2 + 2\Phi\phi - \Phi(\sqrt2 t)/\sqrt\pi``,
    with ``K(-inf) = 0`` (``t = +inf`` is never needed)."""
    finite = torch.where(torch.isinf(t), torch.zeros_like(t), t)
    cdf = torch.special.ndtr(finite)
    pdf = torch.exp(-0.5 * finite.square()) * _INV_SQRT_2PI
    k = (
        finite * cdf.square()
        + 2.0 * cdf * pdf
        - torch.special.ndtr(math.sqrt(2.0) * finite) * _INV_SQRT_PI
    )
    return torch.where(torch.isinf(t), torch.zeros_like(k), k)


@closed_form(Mixture)
def _crps_mixture(d: Any, y: Tensor) -> Tensor:
    score = _crps_with_noise(d, y)
    return _crps_with_draws(d.components, d.logits, y) if score is None else score


def _crps_with_draws(parts: Sequence[Distribution], logits: Tensor, y: Tensor) -> Tensor:
    """Of a mixture by quadrature, for draws among its ``parts`` without their bias, as for draws
    alone: the square of a CDF from ``S`` of them is too large by ``F (1 - F) / S`` on average. Each
    draw has its exact slope, where the quadrature may see several as one."""
    fixed = [
        Empirical(c.samples.detach(), validate_args=False) if isinstance(c, Empirical) else c
        for c in parts
    ]
    d = Mixture(fixed, logits)
    score, w = crps_by_quadrature(d, y), d.probs
    for k, c in enumerate(parts):
        if isinstance(c, Empirical):
            score = score - w[..., k].square() * half_difference(c) / c.n_samples
            if c.samples.requires_grad:
                x = beside(c.samples, y).detach()
                slope = (2.0 * (x > y) - sum(_cdf_ends(d, x))) * w[..., k] / c.n_samples
                score = score + ((beside(c.samples, y) - x) * slope).sum(0)
    return score


def _crps_left(x: Tensor, left: Tensor, y: Tensor) -> Tensor:
    """The fair CRPS (:func:`ensemble_crps`) of those of the sorted draws ``x`` that are left."""
    n, rank = left.sum(0), left.cumsum(0) - 1
    pairs = torch.where(left, (2 * rank - n + 1) * x, 0.0).sum(0) / (n * (n - 1)).clamp_min(1)
    return torch.where(beside(left, y), (beside(x, y) - y).abs(), 0.0).sum(0) / n - pairs


@closed_form(Censored)
def _crps_censored(d: Any, y: Tensor) -> Tensor | None:
    r"""Between the bounds the CDF is that of the base; for a Normal
    :math:`\int_a^b (\Phi(t) - 1\{t \ge z\})^2 dt + |z - z_c|`."""
    if (found := _draws_left(d)) is not None:
        return _crps_left(*found, y)
    if type(d.base) is not Normal:
        return None
    loc, scale = d.base.loc, d.base.scale
    z = (y - loc) / scale
    a = torch.full_like(z, -math.inf) if d.low is None else ((d.low - loc) / scale).expand_as(z)
    b = torch.full_like(z, math.inf) if d.high is None else ((d.high - loc) / scale).expand_as(z)
    # At a bound, a point mass, the slope is the mean of both sides, as these give it.
    after, before = torch.maximum(z, a), torch.minimum(z, b)
    zc = torch.minimum(after, b)
    std = _ndtr_k(zc) - _ndtr_k(a) + _ndtr_k(-zc) - _ndtr_k(-b) + (after - before)
    return scale * std


@closed_form(Truncated)
def _crps_truncated(d: Any, y: Tensor) -> Tensor | None:
    r"""Truncated Normal: :math:`\int_{-\infty}^y F^2 + \int_y^\infty (1 - F)^2`, by quadrature
    over the parts where the integrands are neither 0 nor 1."""
    if (found := _draws_left(d)) is not None:
        return _crps_left(*found, y)
    if type(d.base) is not Normal:
        return None
    sign, mode, start, end = d._core()
    t = sign * (y - d.base.loc) / d.base.scale - mode
    at = clip(t, start, end)
    nodes, weights, cumulative = (as_like(v, t) for v in _RULE)

    def part(outer: Tensor, side: float) -> tuple[Tensor, Tensor]:
        """The mass between ``outer`` and ``at``, and the integral of the squared mass so far."""
        t = outer.unsqueeze(-1) + (at - outer).unsqueeze(-1) * nodes
        density = (-t * (mode.unsqueeze(-1) + 0.5 * t)).exp()
        width = side * (at - outer)  # not its size, which has no slope at 0
        squares = (density @ cumulative.T).square() @ weights
        return width * (density @ weights), width**3 * squares

    (mass_below, below), (mass_above, above) = part(start, 1.0), part(end, -1.0)
    inner = (below + above) / (mass_below + mass_above).square()
    return d.base.scale * ((t - at).abs() + inner)


# ---------------------------------------------------------------------------
# marginal
# ---------------------------------------------------------------------------

# A rule returns None for what has no closed form.
_Marg = Callable[[Any, list[int], bool], Distribution | None]
_MARGINALS: dict[type, _Marg] = {}
# Rules matched with isinstance when the exact type has none: a base class whose
# subclasses share one rule (JointPredictive, registered by torchregress.joint).
_MARGINAL_BASES: dict[type, _Marg] = {}


def _register_marginal(cls: type, *, subclasses: bool = False) -> Callable[[_Marg], _Marg]:
    def decorator(fn: _Marg) -> _Marg:
        (_MARGINAL_BASES if subclasses else _MARGINALS)[cls] = fn
        return fn

    return decorator


def _closed_marginal(dist: Distribution, idx: list[int], squeeze: bool) -> Distribution | None:
    fn = _MARGINALS.get(law_of(type(dist)))
    if fn is None:
        fn = next((f for base, f in _MARGINAL_BASES.items() if isinstance(dist, base)), None)
    return None if fn is None else fn(dist, idx, squeeze)


def _targets(dist: Distribution, dims: int | Sequence[int], name: str) -> list[int]:
    """The event components ``dims`` of ``dist``, counted from zero."""
    if not dist.event_shape:
        raise ValueError(f"{type(dist).__name__} has one target, {name} needs several")
    if len(dist.event_shape) != 1:
        raise NotImplementedError(f"{name} supports one event axis")
    idx = [int(dims)] if isinstance(dims, int) else [int(i) for i in dims]
    size = dist.event_shape[0]
    if not idx or any(not -size <= i < size for i in idx):
        raise ValueError(f"dims {dims} out of range for event size {size}")
    return [i % size for i in idx]


def marginal(dist: Distribution, dims: int | Sequence[int]) -> Distribution:
    r"""Distribution of some of the targets, with the others integrated out.

    Exact for multivariate Normals (full and low-rank), ``Independent``
    distributions, mixtures of these, :class:`StudentTMixture`, draws
    (:class:`Empirical`), the results of :func:`convolve` and :func:`mixture`, and any of
    these after transforms that act on one target at a time. Any other distribution, such as a
    flow over several targets, gives the marginal of 1,000 of its draws, without gradients, which
    it keeps for the next call: 4 kB per row and target in single precision, so predict a million
    rows in parts.
    For a sequence, a :class:`~torchregress.joint.JointPredictive` returns its own
    ``marginal(dims)``.

    Args:
        dist: Distribution over several targets, ``event_shape == (D,)``.
        dims: The targets to keep. An integer keeps one and drops the event axis; a sequence
            keeps the axis, also with one target.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.distributions import marginal
        >>> d = MultivariateNormal(torch.zeros(3), torch.diag(torch.tensor([1.0, 4.0, 9.0])))
        >>> marginal(d, 2).scale, marginal(d, [0, 2]).event_shape
        (tensor(3.), torch.Size([2]))
    """
    dist = as_dist(dist, "marginal(dist, dims)")
    squeeze, idx = isinstance(dims, int), _targets(dist, dims, "marginal")
    at = idx[0] if squeeze else idx
    found = _closed_marginal(dist, idx, squeeze)
    if found is None:
        found = Empirical(kept_draws(dist)[..., at], event_dims=int(not squeeze))
    return _carry_bounds(dist, found, lambda bound: bound[..., at])


@_register_marginal(MultivariateNormal)
def _marginal_mvn(d: MultivariateNormal, idx: list[int], squeeze: bool) -> Distribution:
    if squeeze:
        return Normal(d.loc[..., idx[0]], d.stddev[..., idx[0]], validate_args=False)
    i = torch.as_tensor(idx, device=d.loc.device)
    tril = _lower_factor(d.scale_tril.index_select(-2, i))
    return MultivariateNormal(d.loc.index_select(-1, i), scale_tril=tril, validate_args=False)


@_register_marginal(LowRankMultivariateNormal)
def _marginal_lowrank(d: LowRankMultivariateNormal, idx: list[int], squeeze: bool) -> Distribution:
    i = torch.as_tensor(idx, device=d.loc.device)
    loc, w, diag = (
        d.loc.index_select(-1, i),
        d.cov_factor.index_select(-2, i),
        d.cov_diag.index_select(-1, i),
    )
    if squeeze:
        return Normal(
            loc[..., 0], (diag[..., 0] + w[..., 0, :].square().sum(-1)).sqrt(), validate_args=False
        )
    out = LowRankMultivariateNormal(loc, w, diag, validate_args=False)
    if len(idx) > w.shape[-1]:
        return out
    tril = _lower_factor(cast(Tensor, _root(out)))  # no more targets than factors
    return MultivariateNormal(loc, scale_tril=tril, validate_args=False)


@_register_marginal(Independent)
def _marginal_independent(d: Independent, idx: list[int], squeeze: bool) -> Distribution:
    if d.reinterpreted_batch_ndims != 1:
        raise NotImplementedError("marginal of Independent needs reinterpreted_batch_ndims=1")
    base = d.base_dist
    axis = len(base.batch_shape) - 1  # the event axis, a batch axis of the base
    if squeeze:
        return _map_params(lambda t: t.select(axis, idx[0]), base)
    i = torch.as_tensor(idx, device=_ref(base).device)
    return Independent(_map_params(lambda t: t.index_select(axis, i), base), 1, validate_args=False)


@_register_marginal(MixtureSameFamily)
def _marginal_mixture_same_family(
    d: MixtureSameFamily, idx: list[int], squeeze: bool
) -> Distribution:
    comp = marginal(d.component_distribution, idx[0] if squeeze else idx)
    return MixtureSameFamily(d.mixture_distribution, comp, validate_args=False)


@_register_marginal(Mixture)
def _marginal_mixture(d: Mixture, idx: list[int], squeeze: bool) -> Distribution:
    dims: int | list[int] = idx[0] if squeeze else idx
    return Mixture([marginal(c, dims) for c in d.components], d.logits)


@_register_marginal(Convolved)
def _marginal_convolved(d: Convolved, idx: list[int], squeeze: bool) -> Distribution:
    dims: int | list[int] = idx[0] if squeeze else idx
    return convolve(marginal(d.base, dims), marginal(d.noise, dims), n_samples=d.n_samples)


@_register_marginal(Empirical)
def _marginal_empirical(d: Empirical, idx: list[int], squeeze: bool) -> Distribution:
    i = torch.as_tensor(idx, device=d.samples.device)
    draws = d.samples.index_select(-1, i)
    if squeeze:
        return Empirical(draws[..., 0], validate_args=False)
    return Empirical(draws, event_dims=1, validate_args=False)


@_register_marginal(Transformed)
@_register_marginal(TransformedDistribution)
def _marginal_transformed(
    d: TransformedDistribution, idx: list[int], squeeze: bool
) -> Distribution | None:
    maps = elementwise(d)
    if maps is None or not d.base_dist.event_shape:
        return None  # a transform that mixes the targets, as in a flow
    if any(not isinstance(p, Tensor) for p in _pytree.tree_leaves(maps)):
        return None  # a transform whose parameters are not known
    axis = len(d.batch_shape)
    i = torch.as_tensor(idx, device=_ref(d.base_dist).device)

    def pick(p: Tensor) -> Tensor:
        return p.select(axis, idx[0]) if squeeze else p.index_select(axis, i)

    shape, transforms = d.batch_shape + d.event_shape, []
    for t in maps:
        t, shape = _expand_transform(t, shape)
        transforms.append(_map_params(pick, t))
    base = marginal(d.base_dist, idx[0] if squeeze else idx)
    return Transformed(base, transforms, validate_args=False)


def _t_mixture(log_w: Tensor, df: Tensor, loc: Tensor, scale: Tensor) -> Distribution:
    """A mixture of Student-t components on the last batch axis, Normal where ``df`` is infinite."""

    def part(parts: Distribution, log_w: Tensor) -> Distribution:
        weights = Categorical(logits=log_w.expand(parts.batch_shape), validate_args=False)
        return MixtureSameFamily(weights, parts, validate_args=False)

    normal = torch.isinf(df)
    if bool(normal.all()):
        return part(Normal(loc, scale, validate_args=False), log_w)
    if not bool(normal.any()):
        return part(student_t(df, loc, scale), log_w)
    # Both: a mixture of the two mixtures. One without a component in a row has no weight there.
    parts, totals = [], []
    for keep, d in (
        (~normal, student_t(torch.where(normal, 5.0, df), loc, scale)),
        (normal, Normal(loc, scale, validate_args=False)),
    ):
        own = torch.where(keep, log_w, -math.inf).expand(loc.shape)
        totals.append(own.logsumexp(-1))
        parts.append(part(d, torch.where(totals[-1].isinf().unsqueeze(-1), 0.0, own)))
    return mixture(parts, torch.stack(torch.broadcast_tensors(*totals), dim=-1))


@_register_marginal(StudentTMixture)
def _marginal_student_t_mixture(d: StudentTMixture, idx: list[int], squeeze: bool) -> Distribution:
    if squeeze:
        return _t_mixture(d.log_weights, d.df, d.loc[..., idx[0]], d.component_scale[..., idx[0]])
    i = torch.as_tensor(idx, device=d.loc.device)
    loc = d.loc.index_select(-1, i)
    if d._form == "diag":
        scale = d._factor.index_select(-1, i)
        return StudentTMixture(d.log_weights, loc, scale_diag=scale, df=d.df, validate_args=False)
    tril = _lower_factor(d._sqrt_matrix().index_select(-2, i))
    return StudentTMixture(d.log_weights, loc, scale_tril=tril, df=d.df, validate_args=False)


# ---------------------------------------------------------------------------
# condition
# ---------------------------------------------------------------------------

# From a law, its known targets, the others, and the values ``[*batch, k]`` of the known ones.
# A rule returns None for what has no closed form.
_Given = Callable[[Any, list[int], list[int], Tensor], Distribution | None]
_CONDITIONS: dict[type, _Given] = {}
_G = TypeVar("_G", bound=_Given)


def _register_condition(cls: type) -> Callable[[_G], _G]:
    def decorator(fn: _G) -> _G:
        _CONDITIONS[cls] = fn
        return fn

    return decorator


def _times(a: Tensor, x: Tensor) -> Tensor:
    """``a x`` for ``a [..., D, K]`` and ``x [..., K]``."""
    return (a @ x.unsqueeze(-1)).squeeze(-1)


def _has_density(dist: Any) -> bool:
    """``False`` for draws, also transformed or as the components of a mixture."""
    if is_a(dist, MixtureSameFamily):
        return _has_density(dist.component_distribution)
    if is_a(dist, TransformedDistribution, Independent):
        return _has_density(dist.base_dist)
    if isinstance(dist, Mixture) and not hasattr(dist, "has_density"):
        return all(_has_density(c) for c in dist.components)
    return not isinstance(dist, Empirical) and getattr(dist, "has_density", True)


def _closed_condition(
    dist: Any, known: list[int], rest: list[int], y: Tensor
) -> Distribution | None:
    if hasattr(dist, "_condition"):  # a joint predictive
        return cast(Distribution | None, dist._condition(known, rest, y))
    fn = _CONDITIONS.get(law_of(type(dist)))
    return None if fn is None else fn(dist, known, rest, y)


@full_precision
def condition(dist: Distribution, dims: int | Sequence[int], values: ArrayLike) -> Distribution:
    r"""Distribution of the other targets, once the targets ``dims`` are known.

    .. math::
        p(y_{\mathrm{rest}} \mid y_{\mathrm{dims}}) =
            \frac{p(y_{\mathrm{dims}}, y_{\mathrm{rest}})}{p(y_{\mathrm{dims}})}

    Exact for multivariate Normals (full and low-rank), ``Independent`` distributions, mixtures
    of these, :class:`StudentTMixture`, Gaussian copulas (:class:`~torchregress.joint.SklarJoint`),
    and any of these after transforms that act on one target at a time.

    Any other density, such as that of a flow, is integrated along the last target once all the
    others are known. The result is a :class:`Histogram` of 639 bins without gradients, whose CDF
    is good to about ``1e-4``; it takes 1,152 values of the density for each row. With more targets
    left, and for draws, a ``NotImplementedError`` is raised.

    Args:
        dist: Distribution over several targets.
        dims: The known targets: an integer or a sequence.
        values: Their values: ``[*batch]`` for an integer, ``[*batch, len(dims)]`` for a sequence,
            or fewer axes for values that all rows share.

    Returns:
        The distribution of the remaining targets, in their order. It keeps the event axis, also
        for a single one: ``marginal(result, 0)`` drops it.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.distributions import condition
        >>> d = MultivariateNormal(torch.zeros(2), torch.tensor([[1.0, 0.8], [0.8, 1.0]]))
        >>> given = condition(d, 0, 2.0)  # the second target, once the first is 2
        >>> given.mean, given.stddev
        (tensor([1.6000]), tensor([0.6000]))
    """
    dist = as_dist(dist, "condition(dist, dims, values)")
    known = _targets(dist, dims, "condition")
    rest = [i for i in range(dist.event_shape[0]) if i not in known]
    if len(set(known)) != len(known):
        raise ValueError(f"dims {dims} name a target twice")
    if not rest:
        raise ValueError("every target is known: nothing is left to predict")
    y = as_like(values, _ref(dist))
    y = y.unsqueeze(-1) if isinstance(dims, int) else y
    if y.dim() and y.shape[-1] != len(known):
        raise ValueError(f"values must be [..., {len(known)}] for dims {dims}, got {list(y.shape)}")
    y = y.expand(*dist.batch_shape, len(known))
    found = _closed_condition(dist, known, rest, y)
    if found is not None:
        return found
    name = type(dist).__name__
    if not _has_density(dist):
        raise NotImplementedError(f"{name} holds draws or counts, without a density to condition")
    if len(rest) > 1:
        raise NotImplementedError(
            f"the conditional distribution of {name} has no closed form for {len(rest)} targets: "
            "a multivariate Normal, a mixture of them or a Gaussian copula has one, and any "
            "density can be conditioned on all targets but one"
        )
    law = along(dist, known, rest[0], y)
    each = Histogram(law.edges.unsqueeze(-2), law.probs.unsqueeze(-2), validate_args=False)
    return Independent(each, 1, validate_args=False)


@_register_condition(MultivariateNormal)
def _given_mvn(
    d: MultivariateNormal, known: list[int], rest: list[int], y: Tensor
) -> MultivariateNormal:
    # The factor of the targets in the order (known, rest) is [[A, 0], [B, C]], with
    # Sigma_rk Sigma_kk^-1 = B A^-1 and the conditional covariance C C^T.
    k, tril = len(known), _lower_factor(d.scale_tril[..., known + rest, :])
    z = solve_root(tril[..., :k, :k], y - d.loc[..., known])
    loc = d.loc[..., rest] + _times(tril[..., k:, :k], z)
    return MultivariateNormal(loc, scale_tril=tril[..., k:, k:], validate_args=False)


@_register_condition(LowRankMultivariateNormal)
def _given_low_rank(
    d: LowRankMultivariateNormal, known: list[int], rest: list[int], y: Tensor
) -> Distribution:
    # y = loc + W f + noise: what the known targets say of the factors f ~ N(0, I) is a normal
    # law with precision I + M M^T, where M^T is W over the noise.
    sd, w = d.cov_diag.sqrt(), d.cov_factor
    m = (w[..., known, :] / sd[..., known].unsqueeze(-1)).mT
    e = (y - d.loc[..., known]) / sd[..., known]
    eye = torch.eye(m.shape[-2], dtype=m.dtype, device=m.device).expand(*m.shape[:-1], m.shape[-2])
    root = _lower_factor(torch.cat([eye, m], dim=-1))
    f = torch.zeros_like(root[..., 0])
    for _ in range(2):  # the second round removes the rounding of the first
        step = _times(m, e - _times(m.mT, f)) - f
        f = f + solve_root(root.mT, solve_root(root, step), upper=True)
    left = w[..., rest, :]
    factor = torch.linalg.solve_triangular(root, left.mT, upper=False).mT
    return LowRankMultivariateNormal(
        d.loc[..., rest] + _times(left, f), factor, d.cov_diag[..., rest], validate_args=False
    )


@_register_condition(Independent)
def _given_independent(
    d: Independent, known: list[int], rest: list[int], y: Tensor
) -> Distribution:
    return marginal(d, rest)


@_register_condition(MixtureSameFamily)
def _given_mixture_same_family(
    d: MixtureSameFamily, known: list[int], rest: list[int], y: Tensor
) -> Distribution | None:
    parts, y = d.component_distribution, y.unsqueeze(-2)
    y = y.expand(*parts.batch_shape, len(known))
    given = _closed_condition(parts, known, rest, y)
    if given is None:
        return None
    logits = d.mixture_distribution.logits + log_density(marginal(parts, known), y)
    return MixtureSameFamily(
        Categorical(logits=logits, validate_args=False), given, validate_args=False
    )


@_register_condition(Mixture)
def _given_mixture(d: Mixture, known: list[int], rest: list[int], y: Tensor) -> Distribution | None:
    given = [_closed_condition(c, known, rest, y) for c in d.components]
    if any(g is None for g in given):
        return None
    seen = [log_density(marginal(c, known), y) for c in d.components]
    return mixture(cast(list[Distribution], given), d.logits + torch.stack(seen, dim=-1))


@_register_condition(StudentTMixture)
def _given_student_t_mixture(
    d: StudentTMixture, known: list[int], rest: list[int], y: Tensor
) -> StudentTMixture:
    k, seen = len(known), cast(StudentTMixture, marginal(d, known))
    log_w = d.log_weights + seen.component_log_prob(y)
    resid, loc = y.unsqueeze(-2) - d.loc[..., known], d.loc[..., rest]
    if d._form == "diag":
        z, form = resid / d._factor[..., known], "scale_diag"
        scale = d._factor[..., rest]
    else:
        tril, form = _lower_factor(d._sqrt_matrix()[..., known + rest, :]), "scale_tril"
        z, scale = solve_root(tril[..., :k, :k], resid), tril[..., k:, k:]
        loc = loc + _times(tril[..., k:, :k], z)
    # A Student-t that has seen k values has k more degrees of freedom, and a spread that grows
    # with how unlikely these were.
    normal = torch.isinf(d.df)
    df = torch.where(normal, 1.0, d.df)
    grown = torch.where(normal, 1.0, (df + z.square().sum(-1)) / (df + k)).sqrt()
    grown = grown[(...,) + (None,) * (scale.dim() - grown.dim())]
    return StudentTMixture(log_w, loc, **{form: scale * grown}, df=d.df + k, validate_args=False)


@_register_condition(Transformed)
@_register_condition(TransformedDistribution)
def _given_transformed(
    d: TransformedDistribution, known: list[int], rest: list[int], y: Tensor
) -> Distribution | None:
    seen, left = (_marginal_transformed(d, idx, False) for idx in (known, rest))
    if seen is None or left is None:
        return None
    for t in reversed(cast(TransformedDistribution, seen).transforms):
        y = t.inv(y)
    given = _closed_condition(d.base_dist, known, rest, y)
    if given is None:
        return None
    return Transformed(given, cast(TransformedDistribution, left).transforms, validate_args=False)


def _per_target(dist: Distribution) -> Distribution:
    """The marginals of a distribution over ``D`` targets, as one univariate distribution with
    batch shape ``[*batch, D]``: those of its draws where they have no closed form. A univariate
    distribution is returned as it is."""
    if hasattr(dist, "_per_target"):  # a joint predictive
        return dist._per_target()
    while is_a(dist, Independent):
        dist = dist.base_dist
    if not dist.event_shape:
        return dist
    if is_a(dist, MultivariateNormal, LowRankMultivariateNormal):
        return Normal(dist.loc, dist.stddev, validate_args=False)
    if isinstance(dist, Empirical):
        return Empirical(dist.samples, validate_args=False)
    if isinstance(dist, StudentTMixture):
        log_w, df = dist.log_weights.unsqueeze(-2), dist.df.unsqueeze(-2)
        return _t_mixture(log_w, df, dist.loc.mT, dist.component_scale.mT)
    size = dist.event_shape[0] if len(dist.event_shape) == 1 else 0
    marginals = [_closed_marginal(dist, [j], True) for j in range(size)]
    if not marginals or marginals[0] is None:
        return Empirical(kept_draws(dist), validate_args=False)
    axis = len(dist.batch_shape)
    return _map_params(lambda *t: torch.stack(t, dim=axis), *marginals)


def _closed_marginals(dist: Any) -> Distribution | None:
    """The marginals of a distribution over ``D`` targets, as in :func:`_per_target`, if they have
    closed forms."""
    if hasattr(dist, "_closed_marginals"):  # a joint predictive
        return cast(Distribution | None, dist._closed_marginals())
    return None if _closed_marginal(dist, [0], True) is None else _per_target(dist)


def several_moments(
    dist: Distribution, covariance: bool = False
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Mean and variance ``[*batch, D]`` and, if asked, covariance ``[*batch, D, D]`` of a
    distribution over ``D`` targets that has no formula for them.

    The means and the variances are those of the marginals where these have closed forms. The
    correlations, and the moments of the others, are those of 512 draws.
    """
    if len(dist.event_shape) != 1:
        raise NotImplementedError("the moments of this distribution have no formula")
    if _limited(dist):
        raise NotImplementedError(UNKNOWN_BEYOND)
    closed: Any = _closed_marginals(dist)
    if closed is None:
        mean, variance, cov = drawn_moments(dist, covariance)
        return mean.clone(), variance.clone(), None if cov is None else cov.clone()
    closed = cast(Any, with_moments(closed))
    integrated = getattr(closed, "_by_quadrature", False)
    mean, variance = closed._moments() if integrated else (closed.mean, closed.variance)
    if not covariance:
        return mean, variance, None
    _, drawn, cov = drawn_moments(dist, covariance)
    scale = (variance / torch.where(drawn > 0, drawn, 1.0)).sqrt()
    return mean, variance, cast(Tensor, cov) * scale.unsqueeze(-1) * scale.unsqueeze(-2)


def _covariance(dist: Distribution) -> Tensor | None:
    """Covariance ``[*batch, D, D]`` of a distribution over ``D`` targets, or ``None`` where it
    has no closed form."""
    try:
        if is_a(dist, Independent):
            return torch.diag_embed(with_moments(dist).variance)
        if not is_a(dist, MixtureSameFamily, Mixture):
            own = gives(dist, "covariance_matrix")
            return getattr(dist, "covariance_matrix", None) if own else None
        if isinstance(dist, Mixture):
            covs = [_covariance(c) for c in dist.components]
            if any(c is None for c in covs):
                return None
            cov: Tensor | None = torch.stack(cast(list[Tensor], covs), dim=-3)
            means = dist._stack([with_moments(c).mean for c in dist.components])
            weights = dist.probs
        else:
            parts = dist.component_distribution
            weights = cast(Tensor, dist.mixture_distribution.probs)
            means = with_moments(parts).mean
            cov = _covariance(parts)
    except NotImplementedError:
        return None
    if cov is None:
        return None
    weights = weights.unsqueeze(-1)
    centred = means - (weights * means).sum(-2, keepdim=True)
    spread = centred.unsqueeze(-1) * centred.unsqueeze(-2)
    return (weights.unsqueeze(-1) * (cov + spread)).sum(-3)


# ---------------------------------------------------------------------------
# pytree registration of the wrappers
# ---------------------------------------------------------------------------


def _register_wrappers() -> None:
    def mixture_parts(d: Mixture) -> tuple[Sequence[str], list[Any], Any]:
        names = ("logits", *(f"components[{i}]" for i in range(len(d.components))))
        return names, [d.logits, *d.components], None

    _register(Mixture, mixture_parts, lambda c, ctx: Mixture(c[1:], c[0], validate_args=False))

    _register(
        Convolved,
        lambda d: (("base", "noise"), [d.base, d.noise], d.n_samples),
        lambda c, n_samples: Convolved(c[0], c[1], n_samples),
    )

    for cls in (Censored, Truncated):

        def parts(d: Any) -> tuple[Sequence[str], list[Any], Any]:
            names = ("base", *(n for n in ("low", "high") if getattr(d, n) is not None))
            return names, [getattr(d, n) for n in names], names[1:]

        def build(children: list[Any], names: Any, cls: type = cls) -> Any:
            bounds = dict(zip(names, children[1:], strict=True))
            return cls(children[0], bounds.get("low"), bounds.get("high"))

        _register(cls, parts, build)


_register_wrappers()
