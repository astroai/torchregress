"""Values outside the support of a distribution (private).

torch refuses such a value when it validates its arguments, and returns anything (NaN, or a
positive density) when it does not. Here its density is 0, and a CDF is 0 below the support and
1 above it, so distributions with different supports can be mixed, convolved, truncated and
censored.
"""

from __future__ import annotations

import contextlib
import functools
import math
import threading
from collections.abc import Sequence
from typing import Any, TypeGuard, TypeVar, cast

import torch
import torch.utils._pytree as _pytree
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Beta,
    Chi2,
    ComposeTransform,
    Distribution,
    Gamma,
    Independent,
    IndependentTransform,
    Kumaraswamy,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    StudentT,
    Transform,
    TransformedDistribution,
    Weibull,
    constraints,
)
from torch.distributions.utils import broadcast_all
from torch.types import _size

from ..utils.numerics import as_like, not_half, traced
from . import _elementary

_T = TypeVar("_T")


class _ChecksOff(contextlib.AbstractContextManager[None]):
    """torch has one switch for the whole process: the first thread turns it, the last one back."""

    def __init__(self) -> None:
        self.lock, self.inside, self.before = threading.Lock(), 0, True

    def __enter__(self) -> None:
        with self.lock:
            if not self.inside:
                self.before = Distribution._validate_args
                Distribution.set_default_validate_args(False)
            self.inside += 1

    def __exit__(self, *_: object) -> None:
        with self.lock:
            self.inside -= 1
            if not self.inside:
                Distribution.set_default_validate_args(self.before)


_CHECKS_OFF = _ChecksOff()


def unchecked() -> contextlib.AbstractContextManager[None]:
    """Without torch's checks of parameters and values, unless ``validate_args=True`` asked for
    them. They refuse a missing value and a batch without rows, a GPU waits for them, and they
    branch on values, which neither ``vmap`` nor the capture of a CUDA graph allows.
    ``torch.compile`` leaves them out itself, and cannot trace the switch."""
    return contextlib.nullcontext() if torch.compiler.is_compiling() else _CHECKS_OFF


def student_t(df: Any, loc: Any = 0.0, scale: Any = 1.0) -> StudentT:
    """``StudentT(df, loc, scale, validate_args=False)``, for which a GPU does not wait: torch
    checks the chi-square law that it builds inside all the same, and copies a number for it."""
    if torch.compiler.is_compiling():
        return StudentT(df, loc, scale, validate_args=False)
    law = object.__new__(StudentT)
    law.df, law.loc, law.scale = broadcast_all(df, loc, scale)
    law._chi2 = object.__new__(Chi2)
    Gamma.__init__(law._chi2, 0.5 * law.df, torch.full_like(law.df, 0.5), validate_args=False)
    Distribution.__init__(law, law.df.shape, validate_args=False)
    return law


def shown(dist: Distribution) -> str:
    """The ``repr`` of a distribution made of others, or of a table: that of torch's families,
    with the parts in place of parameters."""
    keyed, _ = _pytree.tree_flatten_with_path(dist, is_leaf=lambda part: part is not dist)
    parts = []
    for (key,), part in keyed:
        part = getattr(dist, key.name, part)
        if isinstance(part, Tensor) and part.numel() != 1:
            part = part.size()
        parts.append(f"{key.name}: {part}")
    return f"{type(dist).__name__}({', '.join(parts)})"


class Integrated(Distribution):
    """Moments without formulas: for one target integrals of the CDF, and for several targets as in
    :func:`.operators.several_moments`. The mean and the variance come together."""

    @property
    def _by_quadrature(self) -> bool:
        return True

    def _moments(self) -> tuple[Tensor, Tensor]:
        from ._quadrature import moments
        from .operators import several_moments

        return several_moments(self)[:2] if self.event_shape else moments(self)

    @property
    def mean(self) -> Tensor:
        return self._moments()[0]

    @property
    def variance(self) -> Tensor:
        return self._moments()[1]

    @property
    def covariance_matrix(self) -> Tensor:
        from .operators import several_moments

        return cast(Tensor, several_moments(self, covariance=True)[2])


class Transformed(Integrated, TransformedDistribution):
    """torch's class with the density of this module, 0 outside the range of the transforms, and
    the CDF and quantiles of :mod:`._univariate`. A count or a limit keeps its probability, which
    a map does not change."""

    __repr__ = shown

    def _moments(self) -> tuple[Tensor, Tensor]:
        rest, last = self.transforms[:-1], self.transforms[-1:]
        if self.event_shape or not rest or type(last := last[0]) is not AffineTransform:
            return super()._moments()
        inner = Transformed(self.base_dist, rest, validate_args=False)
        mean, variance = inner._moments()  # the units, whose gradient the nodes would miss
        return last.loc + last.scale * mean, last.scale * last.scale * variance

    def log_prob(self, value: Tensor) -> Tensor:
        return log_density(self, value)

    def cdf(self, value: Tensor) -> Tensor:
        from ._univariate import _cdf

        return _cdf(self, value) if _is_transformed(self) else super().cdf(value)

    def icdf(self, value: Tensor) -> Tensor:
        from ._univariate import _quantile

        return _quantile(self, value) if _is_transformed(self) else super().icdf(value)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        from .pytree import _lean

        return super(Transformed, cast(Transformed, _lean(self))).sample(sample_shape)

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        from .pytree import _lean

        return super(Transformed, cast(Transformed, _lean(self))).rsample(sample_shape)


#: The families of torch and of this library that tensors alone make (:mod:`.pytree` adds them).
PARAMETRIC: set[type] = set()


def ours(cls: type) -> bool:
    """Whether ``cls`` is of torch or of this library, and not of a user."""
    return cls.__module__.partition(".")[0] in ("torch", "torchregress")


def law_of(cls: type) -> Any:
    """The class of torch or of this library whose formulas hold for ``cls``: itself, or the one
    that it is derived from. It is ``cls`` where a user gave it a density of its own in place of
    that of a class of torch, or other axes; GPyTorch and Pyro compute the same one in another way.
    """
    if ours(cls):
        return cls
    base = next((base for base in cls.__mro__ if ours(base)), cls)
    if base in PARAMETRIC or base in (Independent, MixtureSameFamily, TransformedDistribution):
        for mine in cls.__mro__[: cls.__mro__.index(base)]:
            same = mine.__module__.partition(".")[0] in ("gpytorch", "pyro")
            if "event_shape" in vars(mine) or ("log_prob" in vars(mine) and not same):
                return cls
    return base


def node_of(cls: Any) -> Any:
    """How to take apart the class of torch or of this library that ``cls`` has the law of, or
    ``None``."""
    law = law_of(cls)
    same = ours(law) and issubclass(cls, Distribution) and cls.log_prob is law.log_prob
    return _pytree.SUPPORTED_NODES.get(law) if same or law in PARAMETRIC else None


def plain(dist: Any) -> Any:
    """``dist`` as torch's own object, if a class that a user derived from one of its families has
    the law of the family; so are the distributions that it is made of."""
    cls = type(dist)
    if ours(cls) or (node := node_of(cls)) is None:
        return dist
    parts, context = node.flatten_fn(dist)
    return node.unflatten_fn(
        [plain(p) if isinstance(p, Distribution) else p for p in parts], context
    )


def is_a(dist: Any, *families: type[_T]) -> TypeGuard[_T]:
    """Whether the formulas of one of ``families`` hold for ``dist``."""
    law = law_of(type(dist))
    return ours(law) and issubclass(law, families)


def gives(dist: Any, name: str) -> bool:
    """Whether ``dist`` has the method, the property or the attribute ``name`` for its own law:
    those that a class with a law of its own inherits from a family are not (:func:`law_of`)."""
    for base in type(dist).__mro__:
        if name in vars(base):
            inherited = ours(base) and not ours(law_of(type(dist)))
            return base is not Distribution and not inherited
    return hasattr(dist, name)


def has_moments(dist: Distribution) -> bool:
    """Whether the class of ``dist`` has a mean and a variance."""
    return gives(dist, "mean") and gives(dist, "variance")


def with_moments(dist: Distribution) -> Distribution:
    """``dist``, or where its class has no mean or no variance, as torch's own
    ``TransformedDistribution`` and many a class of a user, a :class:`Transformed` equal to it."""
    if is_a(dist, Independent):
        inner, dims = with_moments(dist.base_dist), dist.reinterpreted_batch_ndims
        return dist if inner is dist.base_dist else Independent(inner, dims, validate_args=False)
    if is_a(dist, MixtureSameFamily):
        parts, each = dist.component_distribution, with_moments(dist.component_distribution)
        if each is parts:
            return dist
        return MixtureSameFamily(dist.mixture_distribution, each, validate_args=False)
    if has_moments(dist):
        return dist
    if type(dist) is TransformedDistribution:
        return Transformed(dist.base_dist, dist.transforms, validate_args=False)
    from .pytree import _adopt

    _adopt(dist)
    return Transformed(dist, [], validate_args=False)


class _OpenInterval(constraints.interval):
    def check(self, value: Tensor) -> Tensor:
        return (self.lower_bound < value) & (value < self.upper_bound)


def _constraint(dist: Distribution) -> Any:
    """The support of ``dist``, or ``None`` for a distribution that does not declare it.

    A Gamma density is 0 or infinite at 0, and a Beta one at 0 and 1: these ends are left out.
    """
    if is_a(dist, Gamma):
        return constraints.positive
    if is_a(dist, Beta, Kumaraswamy):
        return _OpenInterval(0.0, 1.0)
    try:
        return dist.support
    except NotImplementedError:
        return None


def is_discrete(dist: Distribution) -> bool:
    return bool(getattr(_constraint(dist), "is_discrete", False))


def atoms(dist: Any) -> int:
    """Where ``dist`` has point masses: nowhere (0), at some of its values (1), at all of them (2),
    or at all of them, which are whole numbers and maybe two limits (3)."""
    if is_discrete(dist):
        return 3
    if hasattr(dist, "_atoms"):
        return int(dist._atoms)
    if is_a(dist, Independent):
        return atoms(dist.base_dist)
    if is_a(dist, MixtureSameFamily):
        return min(2, atoms(dist.component_distribution))
    return min(2, atoms(dist.base_dist)) if is_a(dist, TransformedDistribution) else 0


def counts(dist: Any) -> bool:
    return atoms(dist) == 3


def jumps(dist: Any) -> bool:
    """Whether the CDF of ``dist`` may jump: at its point masses, or at a value that several
    quantiles of a prediction share, which has a density all the same."""
    if atoms(dist):
        return True
    if is_a(dist, MixtureSameFamily):
        return jumps(dist.component_distribution)
    if is_a(dist, Independent, TransformedDistribution):
        return jumps(dist.base_dist)
    return bool(getattr(dist, "_jumps", False))


def nearest(dist: Any, x: Tensor, masses: int = 0) -> Tensor:
    """``x`` on the closest value that ``dist`` can take: a whole number for counts, their image
    under a map, and the limit for what is censored beyond it. With ``masses`` of 1, the closest
    value that has a probability; NaN if there is none. With 2, the closest value where the CDF
    jumps (see :func:`jumps`)."""
    if hasattr(dist, "_nearest"):
        return dist._nearest(x, masses)
    if is_a(dist, Independent):
        return nearest(dist.base_dist, x, masses)
    if is_a(dist, MixtureSameFamily):
        axis = -1 - len(dist.event_shape)
        return closest(nearest(dist.component_distribution, x.unsqueeze(axis), masses), x, axis)
    if is_discrete(dist):
        x = x.round()
        low, high = _bounds(_constraint(dist))
        x = x if low is None else x.clamp(min=low)
        x = x if high is None else x.clamp(max=high)
        if masses:  # Poisson(0) is a mass at zero, and at no other count
            near = with_moments(dist).mean.round()
            x = torch.where(log_density(dist, x) > -math.inf, x, near)
        return x
    if is_a(dist, TransformedDistribution) and (atoms(dist) or masses == 2 and jumps(dist)):
        start = origin(dist, x)
        near = nearest(dist.base_dist, start, masses)
        image = _push(dist, near)
        if masses == 2 or atoms(dist) > 1:
            return image
        return torch.where(near == start, x + (image - image.detach()), image)
    return torch.full_like(x, math.nan) if masses else x


def massive(dist: Any, y: Tensor) -> Tensor:
    """Whether ``dist`` gives ``y`` a probability and not a density: a point mass, up to rounding,
    or a value beyond a limit."""
    return _at_mass(dist, y) | beyond(dist, y)


def _at_mass(dist: Any, y: Tensor) -> Tensor:
    if not atoms(dist):
        return torch.zeros_like(y, dtype=torch.bool)
    if is_a(dist, MixtureSameFamily):
        axis = -1 - len(dist.event_shape)
        return _at_mass(dist.component_distribution, y.unsqueeze(axis)).any(axis)
    if hasattr(dist, "components"):
        return functools.reduce(torch.logical_or, (_at_mass(c, y) for c in dist.components))
    if is_a(dist, TransformedDistribution):
        x = _endless(*_back(dist.transforms, y))
        return _masses(dist, y, x)[1] | _at_mass(dist.base_dist, x)
    at = nearest(dist, y, masses=1) == y
    return at | _at_mass(dist.base, y) if hasattr(dist, "base") else at


def beyond(dist: Any, y: Tensor) -> Tensor:
    """Whether ``y`` lies beyond a limit of ``dist``, which gives it the probability of the
    limit."""
    if hasattr(dist, "_beyond"):
        return dist._beyond(y)
    if not atoms(dist) or is_discrete(dist):
        return torch.zeros_like(y, dtype=torch.bool)
    if is_a(dist, MixtureSameFamily):
        axis = -1 - len(dist.event_shape)
        return beyond(dist.component_distribution, y.unsqueeze(axis)).all(axis)
    if hasattr(dist, "components"):
        return functools.reduce(torch.logical_and, (beyond(c, y) for c in dist.components))
    if is_a(dist, TransformedDistribution):
        return beyond(dist.base_dist, _endless(*_back(dist.transforms, y)))
    return beyond(dist.base_dist if is_a(dist, Independent) else dist.base, y)


def closest(near: Tensor, x: Tensor, axis: int) -> Tensor:
    """The entries of ``near`` along ``axis`` that are closest to ``x``, which lacks that axis."""
    x = x.unsqueeze(axis)
    gap = torch.where(x.isinf(), -x.sign() * near, (near - x).abs()).nan_to_num(math.inf)
    return near.gather(axis, gap.argmin(axis, keepdim=True)).squeeze(axis)


def _bounds(constraint: Any) -> tuple[Any, Any]:
    if constraint is constraints.boolean:
        return 0, 1
    low, high = (getattr(constraint, name, None) for name in ("lower_bound", "upper_bound"))
    return low, high


def limits(d: Any, like: Tensor) -> list[Tensor | None]:
    """The bounds of the values of ``d``, in the dtype of ``like``, and ``None`` without one: those
    of a truncation and of its base together, and of the image of a base."""
    if hasattr(d, "_limits"):
        return d._limits(like)
    if _is_transformed(d):
        low, high = limits(d.base_dist, like)
        maps = steps(d.transforms)
        if (low, high) != (None, None) or any(_bounds(t.codomain) != (None, None) for t in maps):
            ends = (-math.inf if low is None else low, math.inf if high is None else high)
            ends = [as_like(end, like) for end in ends]
            for t in maps:  # the image of an infinite one takes no gradient, which would be NaN
                ends = [
                    torch.where(end.isinf(), t(end).detach(), t(end.nan_to_num(1.0, 1.0, 1.0)))
                    for end in ends
                ]
            return list(torch.stack(torch.broadcast_tensors(*ends)).sort(0).values)
    return [None if end is None else as_like(end, like) for end in _bounds(_constraint(d))]


def _between(low: Any, high: Any, discrete: bool) -> Any:
    """A point between two bounds, one of which may be missing or infinite."""
    if low is None:
        return high - 1
    if high is None:
        return low + 1
    if discrete:
        return low
    if not isinstance(low, Tensor) and not isinstance(high, Tensor):
        return low + 1 if math.isinf(high) else 0.5 * (low + high)
    low, high = torch.as_tensor(low), torch.as_tensor(high)
    return torch.where(torch.isinf(high), low + 1, 0.5 * (low + high))


def into_support(
    constraint: Any, y: Tensor, ends: bool = True, out: Tensor | None = None
) -> tuple[Tensor, Tensor | None]:
    """``y`` with the values outside the bounds of ``constraint`` moved to a point between them,
    and where each was: -1 below, 1 above, 0 inside. ``None`` if there are no bounds, which
    themselves count as outside unless ``ends``; so do the values that ``out`` marks, and an
    infinite one."""
    low, high = _bounds(constraint)
    if low is None and high is None:
        return y, None
    point = as_like(_between(low, high, constraint.is_discrete), y)
    inside = constraint.check(y) & ~y.isinf() | y.isnan()  # NaN stays NaN
    for end in () if ends else (low, high):
        inside = inside if end is None else inside & (y != end)
    inside = inside if out is None else inside & ~out
    side = torch.where(inside, 0, torch.where(y < point, -1, 1))
    return torch.where(inside, y, point), side


def off_the_ends(dist: Distribution, x: Tensor) -> Tensor:
    """Draws ``x`` of ``dist``, those that rounding has put on an end of its support next to it:
    the density may be infinite there."""
    if atoms(dist):
        return x
    for end, way in zip(_bounds(_constraint(dist)), (1.0, -1.0), strict=True):
        if end is not None:
            end = as_like(end, x).detach()
            near = end + way * torch.finfo(x.dtype).tiny  # not 0, nor a number that may become 0
            near = torch.where(near == end, torch.nextafter(end, end + way), near)
            x = torch.where(x == end, near, x)
    return x


def _is_transformed(d: Distribution) -> bool:
    """Whether ``d`` is a one-to-one image of another distribution of one target."""
    return (
        is_a(d, TransformedDistribution)
        and law_of(type(d)) not in _elementary.FAMILIES
        and not (hasattr(d, "_to_normal") or d.event_shape or d.base_dist.event_shape)
        and all(t.bijective for t in d.transforms)
    )


def _push(d: Any, x: Tensor) -> Tensor:
    for t in d.transforms:
        x = t(x)
    return x


def steps(transforms: Sequence[Transform]) -> list[Transform]:
    """The transforms one by one: the range of a composed one is only that of its last part."""
    out: list[Transform] = []
    for t in transforms:
        out += steps(t.parts) if isinstance(t, ComposeTransform) else [t]
    return out


def _parts(t: Any) -> list[Transform]:
    """``t`` and the transforms that it is made of."""
    inner = (
        getattr(t, "base_transform", None),
        *getattr(t, "parts", ()),
        *getattr(t, "transforms", ()),
    )
    return [t, *(part for each in inner if isinstance(each, Transform) for part in _parts(each))]


def undo(t: Transform, y: Tensor) -> Tensor:
    """``t.inv(y)``, which leaves no inverse behind. PyTorch's transforms keep theirs, and it refers
    back to them: that cycle would hold the tensors of a training step, and their memory on a GPU,
    until Python's garbage collector runs."""
    fresh = [part for part in _parts(t) if getattr(part, "_inv", t) is None]
    x = t.inv(y)
    for part in fresh:
        part._inv = None
    return cast(Tensor, x)


def invert(t: Transform, y: Tensor, ends: bool = True) -> tuple[Tensor, Tensor, Tensor | None]:
    """``y`` moved into the range of ``t``, where it comes from, and where it was (see
    :func:`into_support`). An end of the range that only an infinite value reaches, as for a tanh,
    counts as outside."""
    inside, side = into_support(t.codomain, y, ends)
    x = undo(t, inside)
    if side is not None and (traced() or bool(x.isinf().any())):
        inside, side = into_support(t.codomain, y, ends, x.isinf())
        x = undo(t, inside)
    return inside, x, side


def _back(
    transforms: Sequence[Transform], y: Tensor, ends: bool = True
) -> tuple[Tensor, Any, Tensor | None]:
    """Where ``y`` comes from, the sign of the map there, and where ``y`` lies outside its range
    (see :func:`invert`)."""
    sign, outside = 1, None
    for t in reversed(steps(transforms)):
        _, y, side = invert(t, y, ends)
        if side is not None:
            side = sign * side
            outside = side if outside is None else torch.where(outside == 0, side, outside)
        sign = sign * t.sign
    return y, sign, outside


def _endless(x: Tensor, sign: Any, outside: Tensor | None) -> Tensor:
    """``x`` of :func:`_back`, infinite where ``y`` lies beyond the range of the map."""
    return x if outside is None else torch.where(outside == 0, x, sign * outside * math.inf)


def _masses(d: Any, y: Tensor, x: Tensor, masses: int = 1) -> tuple[Tensor, Tensor, Tensor]:
    """For ``y`` that comes from ``x`` in the base of a transformed ``d``: the closest value of the
    base with a probability (see :func:`nearest`), whether ``y`` is its image, up to rounding, and
    whether ``y`` has a probability: there, and also beyond a limit."""
    base = d.base_dist.base_dist if is_a(d.base_dist, Independent) else d.base_dist
    mass, eps = nearest(base, x, masses), 8.0 * torch.finfo(y.dtype).eps
    image = _push(d, mass)
    slack = eps * y.abs() + (_push(d, mass * (1.0 + eps)) - image).abs().nan_to_num(0.0)
    if counts(base):  # images of counts that were once rounded to single precision
        step = (_push(d, mass + 1.0) - image).abs()
        slack = slack + torch.minimum(1e-6 * y.abs(), 1e-3 * step)
    same = mass.isfinite() & ((image == y) | ((image - y).abs() < slack))
    return mass, same, same | massive(base, x)


def _pull(d: Any, y: Tensor) -> tuple[Tensor, Any, Tensor | None]:
    """:func:`_back` for a transformed ``d``, onto the values where its CDF jumps. The ends of the
    range have probabilities of 0 and 1 below them, also where the inverse is finite there, as
    torch's logit is."""
    x, sign, outside = _back(d.transforms, y, ends=False)
    if jumps(d.base_dist):
        mass, same, _ = _masses(d, y, _endless(x, sign, outside), masses=2)
        x = torch.where(same, mass.detach(), x)
        outside = None if outside is None else torch.where(same, 0, outside)
    return x, sign, outside


def origin(d: Any, y: Tensor) -> Tensor:
    """Where ``y`` comes from in the base of a transformed ``d``: infinite beyond the range of the
    map, on the side where ``y`` lies."""
    return _endless(*_pull(d, y))


def elementwise(dist: TransformedDistribution) -> list[Transform] | None:
    """The transforms of ``dist`` as maps of single targets, or ``None`` if one mixes targets."""
    out = []
    for t in steps(dist.transforms):
        t = t.base_transform if isinstance(t, IndependentTransform) else t
        if type(t) is AffineTransform and t.event_dim:  # one target at a time all the same
            t = AffineTransform(t.loc, t.scale)
        if t.domain.event_dim or t.codomain.event_dim:
            return None
        out.append(t)
    return out


def support_point(dist: Distribution, like: Tensor) -> Tensor:
    """A value inside the support of ``dist``, one for all rows or one for each, with the dtype
    and the device of ``like``."""
    if is_a(dist, MixtureSameFamily):  # of its first component, if they differ
        point = support_point(dist.component_distribution, like)
        k = -1 - len(dist.event_shape)
        return point.select(k, 0) if point.dim() >= -k else point
    support = _constraint(dist)
    while hasattr(support, "base_constraint"):
        support = support.base_constraint
    low, high = _bounds(support)
    value: Any = 1
    if support is constraints.simplex:
        value = 1.0 / dist.event_shape[-1]
    elif low is not None or high is not None:
        value = _between(low, high, support.is_discrete)
    elif is_a(dist, TransformedDistribution) and (maps := elementwise(dist)) is not None:
        value = support_point(dist.base_dist, like)
        for t in maps:
            value = t(value)
    return as_like(value, like)


def _sum(t: Tensor, n: int) -> Tensor:
    """Sum over the last ``n`` axes."""
    return t.flatten(-n).sum(-1) if n else t


def _all(inside: Tensor | None, more: Tensor | None, n: int) -> Tensor | None:
    """``inside``, and ``more`` on all of its last ``n`` axes."""
    if more is None:
        return inside
    more = more.flatten(-n).all(-1) if n else more
    return more if inside is None else inside & more


Density = tuple[Tensor, Tensor | None]


def density(dist: Distribution, y: Tensor) -> Density:
    """``log p(y) [*S, *batch]``, and whether each ``y [*S, *batch, *event]`` lies in the support.

    Outside it, the first is the log density of a point inside, which keeps its gradient finite.
    The second is ``None`` for a support without bounds. A distribution whose support depends on
    its parts answers by a method ``_density(y)``.
    """
    if not ours(next(base for base in type(dist).__mro__ if "log_prob" in vars(base))):
        support, n = _constraint(dist), 0  # a user wrote it
        while isinstance(support, constraints.independent):  # the same bounds for every target
            support, n = support.base_constraint, n + support.reinterpreted_batch_ndims
        at, side = into_support(support, y)
        with unchecked():
            lp = dist.log_prob(at)
        if side is not None and not support.is_discrete:
            odd = ~lp.isfinite()
            if traced() or bool(odd.any()):  # an end where it is 0 or infinite, as for a Gamma
                odd = odd.reshape(odd.shape + (1,) * len(dist.event_shape))
                odd = odd & (into_support(support, y, ends=False)[1] != 0)
                at, side = into_support(support, y, out=odd)
                with unchecked():
                    lp = dist.log_prob(at)
        return lp, None if side is None else _all(None, side == 0, n)
    dist = plain(dist)
    if hasattr(dist, "_density"):
        return dist._density(y)
    if is_a(dist, Independent):
        lp, inside = density(dist.base_dist, y)
        n = dist.reinterpreted_batch_ndims
        return _sum(lp, n), _all(None, inside, n)
    if is_a(dist, MixtureSameFamily):
        parts, event = dist.component_distribution, len(dist.event_shape)
        lp, inside = density(parts, y := y.unsqueeze(-1 - event))
        log_w = torch.log_softmax(dist.mixture_distribution.logits, dim=-1)
        if atoms(dist) != 1:
            return pooled(log_w + lp, inside, -1)
        sure = _sum(massive(parts, y), event), _sum(beyond(parts, y), event)
        return pooled(log_w + lp, inside, -1, *sure)
    if (
        is_a(dist, TransformedDistribution)
        and type(dist).log_prob in (TransformedDistribution.log_prob, Transformed.log_prob)
        and type(dist) not in (Weibull, Kumaraswamy)
    ):
        event, log_det, ok = len(dist.event_shape), torch.zeros((), device=y.device), None
        maps = elementwise(dist) if atoms(dist) else None
        if maps is not None:  # a probability takes no slope
            start = _endless(*_back(maps, y))
            mass, same, flat = _masses(dist, y, start)
        for t in reversed(maps or steps(dist.transforms)):
            y, x, side = invert(t, y)
            if side is not None:
                ok = _all(ok, side == 0 if maps is None else (side == 0) | flat, event)
            event += t.domain.event_dim - t.codomain.event_dim
            slope = t.log_abs_det_jacobian(x, y)
            slope = slope if maps is None else torch.where(flat, 0.0, slope)
            log_det = log_det + _sum(slope, event - t.domain.event_dim)
            y = x
        event -= len(dist.base_dist.event_shape)
        if maps is not None:
            y = torch.where(same, mass, torch.where(flat, start, y))
        lp, inside = density(dist.base_dist, y)
        return _sum(lp, event) - log_det, _all(ok, inside, event)
    y, side = into_support(_constraint(dist), y)
    lp = _elementary.log_density(dist, y)
    if lp is None and not y.numel() and is_a(dist, MultivariateNormal, LowRankMultivariateNormal):
        lp = (y - dist.loc).sum(-1)  # torch divides by the number of rows
    if lp is None:
        with unchecked():
            lp = not_half(dist.log_prob(y))
    return lp, None if side is None else side == 0


def stacked(parts: Sequence[Density]) -> Density:
    """The densities of several components, on a new last axis."""
    lp = torch.stack([p for p, _ in parts], dim=-1)
    if all(inside is None for _, inside in parts):
        return lp, None
    yes = torch.ones((), dtype=torch.bool, device=lp.device)
    shape = lp.shape[:-1]
    return lp, torch.stack([(yes if i is None else i).expand(shape) for _, i in parts], dim=-1)


def log_sum(parts: Tensor, dim: int) -> Tensor:
    """``logsumexp`` whose gradient is 0, and not NaN, where every part is ``-inf``."""
    least = torch.finfo(parts.dtype).min
    total = torch.logsumexp(parts.clamp_min(least), dim=dim)
    return torch.where(total < 0.5 * least, -math.inf, total)


def pooled(
    parts: Tensor,
    inside: Tensor | None,
    dim: int,
    sure: Tensor | None = None,
    past: Any = 0,
) -> Density:
    """The density of a mixture from the weighted ones of its components on axis ``dim``, of
    which only those whose support holds the value count. Where some of them give a probability
    to the value (to ``sure`` many of its numbers), densities do not count. A component for which
    the value lies beyond a limit (``past`` many of its numbers) counts if no other gives it."""
    if sure is not None:
        likely, past = within(parts, inside) > -math.inf, torch.as_tensor(past > 0)
        past = past & (likely & ~past).any(dim, keepdim=True)
        sure = torch.where(likely & ~past, sure, 0)
        parts = torch.where((sure == sure.amax(dim, keepdim=True)) & ~past, parts, -math.inf)
    if inside is None:
        return log_sum(parts, dim), None
    some = inside.any(dim, keepdim=True)
    return log_sum(torch.where(inside | ~some, parts, -math.inf), dim), some.squeeze(dim)


def within(lp: Tensor, inside: Tensor | None) -> Tensor:
    """``lp`` inside the support, and ``-inf`` outside."""
    return lp if inside is None else torch.where(inside, lp, -math.inf)


def log_density(dist: Distribution, y: Tensor) -> Tensor:
    """``dist.log_prob(y)``, and ``-inf`` outside the support."""
    return within(*density(dist, y))
