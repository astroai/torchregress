r"""Joint predictive distributions: what regions, recalibration and diagnostics ask of one.

A joint predictive is a batch of ``n`` distributions :math:`p(y \mid x_i)` over ``d``
targets: any :class:`torch.distributions.Distribution` with batch shape ``[n]`` and event
shape ``[d]``. The functions of :mod:`torchregress.joint` take one as it is, whether it comes
from ``loss_fn.distribution(output)``, from ``Empirical(draws, event_dims=1)`` or from torch.

:class:`JointPredictive` adds to a distribution the operations those functions need, and
:func:`as_joint` gives them to any distribution:

* ``log_prob(y, mask=...)`` integrates out the missing targets of each row;
* ``marginal(dims)`` is the joint predictive of a subset of the targets, the operation that
  removes *nuisance* targets;
* ``mean``, ``variance``, ``covariance_matrix`` and ``center`` always exist: in closed form
  where the family has one, from draws otherwise;
* ``to_latent(y)`` maps targets to a space where the predictive is standard normal, and
  ``from_latent(z)`` maps back.

Not every family can do everything, and the flags say so: ``has_density``, ``has_latent``,
``has_rsample`` and ``exact_marginals`` (whether masks and ``marginal`` keep a density or fall
back to draws).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Optional, Union, cast

import torch
from torch import Tensor, nn
from torch.distributions import (
    AffineTransform,
    Categorical,
    ComposeTransform,
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    TransformedDistribution,
    constraints,
)
from torch.types import _size
from zuko.distributions import NormalizingFlow  # type: ignore[import-untyped]

from ..distributions._affine import _apply, _Map
from ..distributions._draws import MARGINALS, MOMENTS, kept_draws
from ..distributions._recalibrated import RecalibratedJoint
from ..distributions._special import _lower_factor
from ..distributions._support import (
    Density,
    atoms,
    density,
    is_a,
    pooled,
    stacked,
    undo,
    with_moments,
    within,
)
from ..distributions._univariate import _from_normal_scores, _normal_scores
from ..distributions.empirical import Empirical
from ..distributions.flow import FlowDistribution
from ..distributions.masking import (
    _observed,
    _observed_gaussian,
    exact_marginals,
    fill_masked,
)
from ..distributions.operators import (
    Mixture,
    _closed_condition,
    _closed_marginal,
    _closed_marginals,
    _covariance,
    _diag_normal,
    _given_mvn,
    _per_target,
    _register_marginal,
    _register_mixture,
    _root,
    marginal,
    mixture,
    several_moments,
)
from ..distributions.pytree import (
    _PROVENANCE,
    _draw,
    _lean,
    _map_params,
    _Normal,
    _reference_tensor,
    _register,
    _widest,
)
from ..utils.numerics import matvec, row_blocks, solve_root, to_tensor, traced
from ..utils.validation import carrier
from ._common import (
    flat_draws,
    sample_shape_of,
    target_index,
)

__all__ = ["JointPredictive", "as_joint"]

_MIN_MEMBER_DRAWS = 32  # fewest draws asked of a member for a moment of a mixture


class JointPredictive(Distribution):
    r"""A batch of ``n`` joint predictive distributions over ``d`` targets.

    A :class:`torch.distributions.Distribution` with batch shape ``[n]`` and event shape
    ``[d]``, and what regions, recalibration and diagnostics need: ``log_prob(y, mask=...)``
    integrates out the missing targets of a row, ``marginal(dims)`` keeps some of the targets,
    the moments and ``center`` always exist (from draws where the family has no closed form),
    and ``to_latent`` and ``from_latent`` map targets to a space where the prediction is
    standard normal, and back.

    :func:`as_joint` makes one of any distribution, so subclass it only for a predictive that
    torch cannot express, such as a simulator or a generative network. A subclass defines
    ``sample`` (or ``rsample``, for draws that carry gradients). A density, a latent map and
    closed-form moments are optional, and the flags ``has_density``, ``has_latent``,
    ``has_rsample`` and ``exact_marginals`` say which it has.

    Draws have torch's layout ``[*sample_shape, n, d]``. ``dtype`` and ``device`` are those of
    the first floating tensor, module or distribution among its attributes; targets are moved
    to them.

    Example:
        >>> import torch
        >>> from torchregress.joint import JointPredictive
        >>> class Simulator(JointPredictive):  # draws only
        ...     def __init__(self, loc):
        ...         self.loc = loc  # [n, d]
        ...         super().__init__(loc.shape[:1], loc.shape[1:])
        ...     def sample(self, sample_shape=torch.Size()):
        ...         return self.loc + torch.randn(self._extended_shape(sample_shape))
        ...
        >>> dist = Simulator(torch.zeros(3, 2))
        >>> dist.sample((100,)).shape, dist.has_density
        (torch.Size([100, 3, 2]), False)
        >>> bool(dist.mean.abs().max() < 0.25)  # Monte Carlo, from 512 draws
        True
    """

    arg_constraints: dict[str, constraints.Constraint] = {}
    support = constraints.real_vector
    _validate_args = False

    #: ``log_prob`` is available.
    has_density: bool = False
    #: ``to_latent`` and ``from_latent`` are available.
    has_latent: bool = False
    #: ``log_prob`` takes a mask of missing targets, and ``marginal`` keeps a density.
    exact_marginals: bool = False

    @property
    def batch_size(self) -> int:
        """Number of rows ``n``."""
        return self._batch_shape[0]

    @property
    def event_dim(self) -> int:
        """Number of targets ``d``."""
        return self._event_shape[0]

    def _reference(self) -> Tensor:
        """A floating tensor that this predictive holds, of its highest precision."""
        held: list[Any] = []
        for value in vars(self).values():
            if isinstance(value, nn.Module):
                held += value.parameters()
            else:
                held.append(_reference_tensor(value) if isinstance(value, Distribution) else value)
        found = _widest(held)
        if found is None:
            raise NotImplementedError(f"define dtype and device of {type(self).__name__}")
        return found

    @property
    def dtype(self) -> torch.dtype:
        """Floating dtype of the predictive: inputs are cast to it, outputs come in it."""
        return self._reference().dtype

    @property
    def device(self) -> torch.device:
        """Device of the predictive: inputs are moved to it, outputs stay on it."""
        return self._reference().device

    def _extended_shape(self, sample_shape: _size = torch.Size()) -> torch.Size:
        return sample_shape_of(sample_shape) + self._batch_shape + self._event_shape

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        """Draws ``[*sample_shape, n, d]``, without gradients."""
        with torch.no_grad():
            return self.rsample(sample_shape).detach()

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        """Draws ``[*sample_shape, n, d]`` that carry gradients, where ``has_rsample``."""
        if type(self).sample is JointPredictive.sample:
            raise NotImplementedError(f"{type(self).__name__} defines neither sample nor rsample")
        raise NotImplementedError(f"{type(self).__name__} has no reparameterized draws; use sample")

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Log density at ``value [n, d] -> [n]``, or at candidates ``[*S, n, d] -> [*S, n]``.

        Args:
            value: Targets, with optional leading axes of candidate points.
            mask: Boolean ``[n, d]`` (``True`` = observed), shared by the leading axes.
                Masked targets are integrated out: the result is the log density of the
                observed targets, zero for a row with none. Needs ``exact_marginals``.
        """
        raise NotImplementedError(f"{type(self).__name__} has no density")

    def to_latent(self, y: Tensor) -> Tensor:
        """Map ``y`` (``[n, d]`` or ``[*S, n, d]``) to the standard-normal latent space."""
        raise NotImplementedError(f"{type(self).__name__} has no latent map")

    def from_latent(self, z: Tensor) -> Tensor:
        """Map latent points (``[n, d]`` or ``[*S, n, d]``) to targets."""
        raise NotImplementedError(f"{type(self).__name__} has no latent map")

    def marginal(self, dims: Union[int, Sequence[int]]) -> JointPredictive:
        """Joint predictive of the targets ``dims``, the others integrated out.

        It has a density where the predictive has ``exact_marginals``, and draws otherwise.
        """
        return _MarginalJoint(self, target_index(dims, self.event_dim))

    def _condition(self, known: list[int], rest: list[int], y: Tensor) -> Optional[Distribution]:
        """The law of the targets ``rest`` given ``y [n, k]`` of ``known``, if it has a closed form
        (see :func:`~torchregress.distributions.condition`)."""
        return None

    def _closed_marginals(self) -> Optional[Distribution]:
        """The marginals as one univariate distribution of batch shape ``[n, d]``, if they have
        closed forms."""
        return None

    def _per_target(self) -> Distribution:
        """The marginals as one univariate distribution of batch shape ``[n, d]``."""
        closed = self._closed_marginals()
        return Empirical(kept_draws(self), validate_args=False) if closed is None else closed

    @property
    def mean(self) -> Tensor:
        """Predictive mean ``[n, d]``: in closed form, or from 512 draws."""
        return several_moments(self)[0]

    @property
    def variance(self) -> Tensor:
        """Predictive variance ``[n, d]``: in closed form, or from 512 draws."""
        return several_moments(self)[1]

    @property
    def covariance_matrix(self) -> Tensor:
        """Predictive covariance ``[n, d, d]``: in closed form, or from 512 draws, whose
        correlations are kept where the variances have closed forms."""
        return cast(Tensor, several_moments(self, covariance=True)[2])

    @property
    def center(self) -> Tensor:
        r"""A deterministic point ``[n, d]`` of each row, without draws where it can.

        The image of the latent origin, :math:`T(0; x)`, for a predictive with a latent map
        (the mean of a Gaussian; for a flow, the image of the mode of its base), otherwise the
        predictive mean.
        """
        if self.has_latent:
            origin = torch.zeros(self._extended_shape(), dtype=self.dtype, device=self.device)
            return self.from_latent(origin)
        return self.mean

    def _as_input(self, y: Any) -> Tensor:
        """``y`` (tensor, array, nested list, or a pandas or polars frame) as a tensor in this
        predictive's dtype and on its device."""
        return to_tensor(y, self.dtype, self.device)

    def _check(self, y: Any) -> Tensor:
        y, shape = self._as_input(y), self._batch_shape + self._event_shape
        if shape[1:] == (1,) and y.shape[-2:] != shape and y.shape[-1:] == shape[:1]:
            y = y.unsqueeze(-1)  # [n] for one target
        if y.dim() < 2 or y.shape[-2:] != shape:
            raise ValueError(
                f"y must be [n, d] or [*S, n, d] with n = {self.batch_size} and "
                f"d = {self.event_dim}, got {tuple(y.shape)}"
            )
        return y

    def _check_mask(self, y: Tensor, mask: Any, *, density: bool = True) -> Tensor:
        """A boolean ``[n, d]`` mask on the device of ``y``, for ``log_prob`` if ``density``."""
        if density and not self.exact_marginals:
            raise NotImplementedError(f"{type(self).__name__} cannot integrate out missing targets")
        mask = to_tensor(mask)
        if mask.dtype != torch.bool or mask.shape != self._batch_shape + self._event_shape:
            raise ValueError(
                f"mask must be boolean [n, d] = [{self.batch_size}, {self.event_dim}], "
                f"got {mask.dtype} {tuple(mask.shape)}"
            )
        return mask.to(y.device)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n={self.batch_size}, d={self.event_dim})"


# ═══════════════════════════════════════════════════════════════════════════════
# Any distribution as a joint predictive
# ═══════════════════════════════════════════════════════════════════════════════


def as_joint(dist: Distribution) -> JointPredictive:
    r"""The operations of a :class:`JointPredictive` on any distribution over ``d`` targets.

    Regions, recalibrators and diagnostics call it on what they are given, so call it yourself
    only for the operations: masks of missing targets, marginals, moments, the latent map. The
    result is a distribution too.

    ==========================================  =======  ======  ===============  ===========
    Distribution                                density  latent  exact marginals  moments
    ==========================================  =======  ======  ===============  ===========
    ``MultivariateNormal`` (also low-rank)      yes      yes     yes              closed form
    ``Independent(dist, 1)``                    yes      yes     yes              closed form
    ``StudentTMixture``, mixtures of Gaussians  yes      no      yes              closed form
    A Gaussian after transforms of one target   yes      yes     yes              draws
    at a time (``GaussianCopulaSplineLoss``)
    A normalizing flow                          yes      yes     no               draws
    ``Empirical(draws, event_dims=1)``          no       no      no               of the draws
    ==========================================  =======  ======  ===============  ===========

    An increasing ``AffineTransform`` (a change of units) and
    :class:`~torchregress.calibration.PITCalibrator` keep all of that but the closed-form
    covariance, which the second loses. A mixture of several has what all of them have, except
    a latent map. ``sample`` needs ``d`` times less memory than that of a ``MultivariateNormal``
    of torch, which copies the covariance factor for each draw.

    Args:
        dist: Distribution with batch shape ``[n]`` and event shape ``[d]``.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import as_joint
        >>> cov = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
        >>> dist = as_joint(MultivariateNormal(torch.zeros(3, 2), cov))
        >>> seen = torch.tensor([[True, True], [True, False], [False, False]])
        >>> dist.log_prob(torch.zeros(3, 2), mask=seen)  # two targets, one, none
        tensor([-1.3271, -0.9189,  0.0000])
        >>> dist.marginal([1]).covariance_matrix[0]
        tensor([[1.]])
    """
    dist = carrier(dist)
    if isinstance(dist, JointPredictive):
        return dist
    if not isinstance(dist, Distribution):
        raise TypeError(
            f"expected a distribution over the targets, got {type(dist).__name__}: pass "
            "loss_fn.distribution(output), or Empirical(draws, event_dims=1) for draws [S, n, d]"
        )
    batch, event = tuple(dist.batch_shape), tuple(dist.event_shape)
    if len(batch) != 1 or len(event) != 1:
        advice = ""
        if len(batch) == 2 and not event:
            advice = (
                ": for independent targets pass Independent(dist, 1), and to join them by a "
                "copula SklarJoint(dist, copula.predictive(n, x))"
            )
        raise ValueError(
            "a joint predictive needs batch shape [n] and event shape [d], got "
            f"{batch} and {event}{advice}"
        )
    joint = _view(dist)
    provenance = getattr(dist, _PROVENANCE, None)
    if provenance is not None:  # the rows its post-hoc steps were fitted on
        setattr(joint, _PROVENANCE, provenance)
    return joint


def _view(dist: Distribution) -> JointPredictive:
    root = _root(dist)
    if root is not None:
        tril = _lower_factor(root) if isinstance(dist, LowRankMultivariateNormal) else root
        return GaussianJoint(dist.mean, scale_tril=tril, validate_args=False)
    if isinstance(dist, Empirical):
        return SampleJoint(dist.samples)
    if type(dist) is Mixture:
        return MixtureJoint([as_joint(c) for c in dist.components], dist.logits)
    if is_a(dist, TransformedDistribution) and not atoms(dist):
        units = _affine_map(dist)
        if units is not None:
            return rescale(as_joint(dist.base_dist), *units)
    return DistributionJoint(dist)


def _affine_map(dist: TransformedDistribution) -> Optional[tuple[Tensor, Tensor]]:
    """``loc`` and ``scale`` (``[n, d]``) if the transforms are an increasing affine map."""
    like = _reference_tensor(dist)
    loc, scale = like.new_zeros(()), like.new_ones(())
    for t in dist.transforms:
        if type(t) is not AffineTransform or traced():
            return None
        if not bool((torch.as_tensor(t.scale) > 0).all()):
            return None
        loc, scale = t.loc + t.scale * loc, t.scale * scale
    shape = dist.batch_shape + dist.event_shape
    return loc.expand(shape), scale.expand(shape)


class GaussianJoint(_Normal, JointPredictive):
    r"""Multivariate normal predictive :math:`\mathcal N(\mu_i, L_i L_i^\top)`.

    Marginals, conditionals, missing targets and the latent map
    :math:`z = L^{-1}(y - \mu)` are all in closed form.
    """

    has_density = has_latent = exact_marginals = True

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        y = self._check(value)
        if mask is None:
            return super().log_prob(y)
        return _observed_gaussian(self, y, self._check_mask(y, mask))

    def to_latent(self, y: Tensor) -> Tensor:
        return solve_root(self.scale_tril, self._check(y) - self.loc)

    def from_latent(self, z: Tensor) -> Tensor:
        return self.loc + matvec(self.scale_tril, self._check(z))

    def marginal(self, dims: Union[int, Sequence[int]]) -> GaussianJoint:
        idx = target_index(dims, self.event_dim)
        tril = _lower_factor(self.scale_tril[:, idx])
        return GaussianJoint(self.loc[:, idx], scale_tril=tril, validate_args=False)

    def _condition(self, known: list[int], rest: list[int], y: Tensor) -> GaussianJoint:
        given = _given_mvn(self, known, rest, y)
        return GaussianJoint(given.loc, scale_tril=given.scale_tril, validate_args=False)

    def _per_target(self) -> Distribution:
        return Normal(self.loc, self.stddev, validate_args=False)


class SampleJoint(Empirical, JointPredictive):
    """A predictive known only through draws ``[S, n, d]`` (implicit generators, forests)."""

    def __init__(self, samples: Tensor) -> None:
        super().__init__(samples, event_dims=1, validate_args=False)

    def marginal(self, dims: Union[int, Sequence[int]]) -> SampleJoint:
        return SampleJoint(self.samples[..., target_index(dims, self.event_dim)])

    def _per_target(self) -> Distribution:
        return Empirical(self.samples, validate_args=False)


_Maps = tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]


def _latent_maps(dist: Distribution) -> Optional[_Maps]:
    """Maps between the outcome of ``dist`` and a standard-normal space, if it has them."""
    if isinstance(dist, JointPredictive):
        return (dist.to_latent, dist.from_latent) if dist.has_latent else None
    normal = _diag_normal(dist)
    if normal is not None:
        loc, scale = normal.loc, normal.scale
        return (lambda y: (y - loc) / scale), (lambda z: loc + scale * z)
    if is_a(dist, MultivariateNormal, LowRankMultivariateNormal):
        return _latent_maps(_view(dist))
    forward: Callable[[Tensor], Tensor]
    if isinstance(dist, FlowDistribution):
        forward, inverse, base = dist._to_base, dist._from_base, dist.base
    elif isinstance(dist, NormalizingFlow):
        forward, inverse, base = dist.transform, partial(undo, dist.transform), dist.base
    elif is_a(dist, TransformedDistribution):
        inverse, base = ComposeTransform(dist.transforms), dist.base_dist
        forward = partial(undo, inverse)
    elif isinstance(dist, RecalibratedJoint):
        marginals, dtype, base = dist.marginals, _reference_tensor(dist).dtype, dist.base
        forward, inverse = (lambda y: marginals.pull(y)[0].to(dtype)), marginals.push
    elif is_a(dist, Independent) and dist.reinterpreted_batch_ndims == 1:
        each = dist.base_dist
        if isinstance(each, Empirical) or atoms(each):
            return None
        return (lambda y: _normal_scores(each, y)), (lambda z: _from_normal_scores(each, z))
    else:
        return None
    inner = _latent_maps(base)
    if inner is None:
        return None
    to, back = inner
    return (lambda y: to(forward(y))), (lambda z: inverse(back(z)))


def _has_density(dist: Distribution) -> bool:
    """``False`` for draws, also transformed or as the components of a mixture."""
    if is_a(dist, MixtureSameFamily):
        return _has_density(dist.component_distribution)
    if is_a(dist, TransformedDistribution):
        return _has_density(dist.base_dist)
    return not isinstance(dist, Empirical) and getattr(dist, "has_density", True)


class DistributionJoint(JointPredictive):
    """Any other ``torch.distributions.Distribution``, kept as ``distribution``."""

    def __init__(self, distribution: Distribution) -> None:
        self.distribution = distribution
        super().__init__(distribution.batch_shape, distribution.event_shape)
        self.has_density = _has_density(distribution)
        self.has_rsample = _lean(distribution).has_rsample
        self.exact_marginals = exact_marginals(distribution)
        self.has_latent = _latent_maps(distribution) is not None

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = sample_shape_of(sample_shape)
        with torch.no_grad():
            return _draw(self.distribution, shape.numel()).reshape(self._extended_shape(shape))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        if not self.has_rsample:
            return super().rsample(sample_shape)
        return _lean(self.distribution).rsample(sample_shape_of(sample_shape))

    def _density(self, value: Tensor, mask: Optional[Tensor] = None) -> Density:
        y = self._check(value)
        if mask is None:
            return density(self.distribution, y)
        mask = self._check_mask(y, mask)
        filler = fill_masked(self.distribution, y.new_zeros(mask.shape), mask)
        return _observed(self.distribution, torch.where(mask, y, filler), mask)

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        return within(*self._density(value, mask))

    def to_latent(self, y: Tensor) -> Tensor:
        maps = _latent_maps(self.distribution)
        if maps is None:
            return super().to_latent(y)
        return maps[0](self._check(y))

    def from_latent(self, z: Tensor) -> Tensor:
        maps = _latent_maps(self.distribution)
        if maps is None:
            return super().from_latent(z)
        return maps[1](self._check(z))

    def marginal(self, dims: Union[int, Sequence[int]]) -> JointPredictive:
        idx = target_index(dims, self.event_dim)
        exact = _closed_marginal(self.distribution, idx, False)
        return super().marginal(idx) if exact is None else as_joint(exact)

    def _condition(self, known: list[int], rest: list[int], y: Tensor) -> Optional[Distribution]:
        given = _closed_condition(self.distribution, known, rest, y)
        return None if given is None else as_joint(given)

    def _closed_marginals(self) -> Optional[Distribution]:
        return _closed_marginals(self.distribution)

    def _known(self, name: str) -> Optional[Tensor]:
        """A moment by the formula of the distribution, if it has one."""
        if with_moments(self.distribution) is self.distribution:
            with contextlib.suppress(NotImplementedError):
                return cast(Tensor, getattr(self.distribution, name))
        return None

    @property
    def mean(self) -> Tensor:
        known = self._known("mean")
        return super().mean if known is None else known

    @property
    def covariance_matrix(self) -> Tensor:
        cov = _covariance(self.distribution)
        return super().covariance_matrix if cov is None else cov

    @property
    def variance(self) -> Tensor:
        known = self._known("variance")
        return super().variance if known is None else known


# ═══════════════════════════════════════════════════════════════════════════════
# Predictives made of others
# ═══════════════════════════════════════════════════════════════════════════════


class _MarginalJoint(JointPredictive):
    """The targets ``dims`` of ``base``: draws restricted to them and, where the base
    integrates out missing targets, its density with the others masked."""

    def __init__(self, base: JointPredictive, dims: Sequence[int]) -> None:
        self.base, self.dims = base, list(dims)
        super().__init__(base.batch_shape, torch.Size((len(self.dims),)))
        self.has_rsample = base.has_rsample
        self.has_density = self.exact_marginals = base.has_density and base.exact_marginals

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        return self.base.sample(sample_shape)[..., self.dims]

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        return self.base.rsample(sample_shape)[..., self.dims]

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        if not self.has_density:
            return super().log_prob(value)
        y = self._check(value)
        full = y.new_zeros(*y.shape[:-1], self.base.event_dim)
        seen = torch.zeros(full.shape[-2:], dtype=torch.bool, device=y.device)
        if mask is None:
            full[..., self.dims], seen[:, self.dims] = y, True
        else:
            mask = self._check_mask(y, mask)
            full[..., self.dims], seen[:, self.dims] = torch.where(mask, y, 0.0), mask
        return self.base.log_prob(full, seen)

    def marginal(self, dims: Union[int, Sequence[int]]) -> JointPredictive:
        return self.base.marginal([self.dims[i] for i in target_index(dims, self.event_dim)])

    def _condition(self, known: list[int], rest: list[int], y: Tensor) -> Optional[Distribution]:
        seen = [self.dims[i] for i in known]
        others = [i for i in range(self.base.event_dim) if i not in seen]
        given = self.base._condition(seen, others, y)
        return (
            None if given is None else marginal(given, [others.index(self.dims[i]) for i in rest])
        )

    def _per_target(self) -> Distribution:
        return _map_params(lambda t: t[:, self.dims], _per_target(self.base))

    @property
    def mean(self) -> Tensor:
        return self.base.mean[:, self.dims]

    @property
    def variance(self) -> Tensor:
        return self.base.variance[:, self.dims]

    @property
    def center(self) -> Tensor:
        return self.base.center[:, self.dims]

    @property
    def covariance_matrix(self) -> Tensor:
        return self.base.covariance_matrix[:, self.dims][:, :, self.dims]


class AffineJoint(JointPredictive):
    r"""A change of units per target, :math:`y = \mathrm{loc} + \mathrm{scale} \odot u`.

    Args:
        base: Predictive of ``u``.
        loc: ``[d]`` or ``[n, d]``.
        scale: Positive ``[d]`` or ``[n, d]``.
    """

    def __init__(self, base: JointPredictive, loc: Tensor, scale: Tensor) -> None:
        shape = base.batch_shape + base.event_shape
        self.base = base
        dtype = torch.promote_types(base.dtype, torch.promote_types(loc.dtype, scale.dtype))
        self.loc = loc.to(base.device, dtype).expand(shape)
        self.scale = scale.to(base.device, dtype).expand(shape)
        if not traced() and not bool((self.scale > 0).all()):
            raise ValueError("scale must be positive")
        super().__init__(base.batch_shape, base.event_shape)
        self.has_density = base.has_density
        self.has_latent = base.has_latent
        self.has_rsample = base.has_rsample
        self.exact_marginals = base.exact_marginals

    def _standardise(self, y: Tensor) -> Tensor:
        return (y - self.loc) / self.scale

    def _unstandardise(self, u: Tensor) -> Tensor:
        return self.loc + self.scale * u

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self._unstandardise(self.base.sample(sample_shape))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        return self._unstandardise(self.base.rsample(sample_shape))

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        y, log_scale = self._check(value), self.scale.log()
        if mask is not None:
            mask = self._check_mask(y, mask)
            y, log_scale = torch.where(mask, y, self.loc), torch.where(mask, log_scale, 0.0)
        return self.base.log_prob(self._standardise(y), mask) - log_scale.sum(-1)

    def to_latent(self, y: Tensor) -> Tensor:
        return self.base.to_latent(self._standardise(self._check(y)))

    def from_latent(self, z: Tensor) -> Tensor:
        return self._unstandardise(self.base.from_latent(self._check(z)))

    def marginal(self, dims: Union[int, Sequence[int]]) -> JointPredictive:
        idx = target_index(dims, self.event_dim)
        return AffineJoint(self.base.marginal(idx), self.loc[:, idx], self.scale[:, idx])

    def _condition(self, known: list[int], rest: list[int], y: Tensor) -> Optional[Distribution]:
        u = (y - self.loc[:, known]) / self.scale[:, known]
        given = self.base._condition(known, rest, u)
        if given is None:
            return None
        return rescale(as_joint(given), self.loc[:, rest], self.scale[:, rest])

    def _per_target(self) -> Distribution:
        return _apply(_per_target(self.base), _Map(0.0, self.scale, self.loc))

    @property
    def mean(self) -> Tensor:
        return self._unstandardise(self.base.mean)

    @property
    def center(self) -> Tensor:
        return self._unstandardise(self.base.center)

    @property
    def covariance_matrix(self) -> Tensor:
        return self.base.covariance_matrix * self.scale.unsqueeze(-1) * self.scale.unsqueeze(-2)

    @property
    def variance(self) -> Tensor:
        return self.base.variance * self.scale.square()


def rescale(base: JointPredictive, loc: Tensor, scale: Tensor) -> JointPredictive:
    """Predictive of ``loc + scale * u`` for ``u`` from ``base``, without nested changes of
    units: a Gaussian stays Gaussian."""
    if isinstance(base, GaussianJoint):
        tril = base.scale_tril * scale.unsqueeze(-1)
        return GaussianJoint(loc + scale * base.loc, scale_tril=tril, validate_args=False)
    if isinstance(base, AffineJoint):
        return AffineJoint(base.base, loc + scale * base.loc, scale * base.scale)
    return AffineJoint(base, loc, scale)


class KernelJoint(JointPredictive):
    r"""Normal laws of unit spread around ``K`` points, :math:`\frac1K \sum_k N(y; c_k, I)`.

    Args:
        centres: ``[n, K, d]``.
    """

    has_density = exact_marginals = True

    def __init__(self, centres: Tensor) -> None:
        self.centres = centres
        super().__init__(centres.shape[:1], centres.shape[2:])

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(sample_shape)
        n, k, d = self.centres.shape
        pick = torch.randint(k, (n, shape[:-2].numel(), 1), device=self.device)
        centres = self.centres.gather(1, pick.expand(-1, -1, d)).movedim(1, 0)
        return (centres + torch.randn_like(centres)).reshape(shape)

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        y = self._check(value)
        seen: Union[int, Tensor] = self.event_dim
        centres = self.centres
        if mask is not None:  # a missing target adds no distance
            mask = self._check_mask(y, mask)
            y, seen = y.masked_fill(~mask, 0.0), mask.sum(-1).to(y)
            centres = centres.masked_fill(~mask.unsqueeze(1), 0.0)
        rows = flat_draws(y).movedim(0, 1)  # [n, S, d]
        k = centres.shape[1]
        half = 0.5 * centres.square().sum(-1).unsqueeze(1)
        parts = []
        for b in row_blocks(rows.shape[1], centres.shape[:2].numel()):
            each = torch.baddbmm(-half, rows[:, b], centres.mT)  # [n, S, K]
            top = each.amax(-1, keepdim=True)
            # A kernel e^-80 times as high as the highest adds nothing, but a slow subnormal number.
            total = (each - top).clamp_min(-80.0).exp().sum(-1)
            parts.append(total.log() + top.squeeze(-1))
        lp = torch.cat(parts, dim=1) - 0.5 * rows.square().sum(-1)
        constant = 0.5 * math.log(2 * math.pi) * seen + math.log(k)
        return lp.mT.reshape(y.shape[:-1]) - constant

    def marginal(self, dims: Union[int, Sequence[int]]) -> KernelJoint:
        return KernelJoint(self.centres[..., target_index(dims, self.event_dim)])

    def _condition(self, known: list[int], rest: list[int], y: Tensor) -> JointPredictive:
        near = -0.5 * (y.unsqueeze(1) - self.centres[..., known]).square().sum(-1)
        kernels = Independent(Normal(self.centres[..., rest], 1.0, validate_args=False), 1)
        weights = Categorical(logits=near, validate_args=False)
        return as_joint(MixtureSameFamily(weights, kernels, validate_args=False))

    @property
    def mean(self) -> Tensor:
        return self.centres.mean(1)

    @property
    def variance(self) -> Tensor:
        return self.centres.var(1, correction=0) + 1.0

    @property
    def covariance_matrix(self) -> Tensor:
        off = self.centres - self.mean.unsqueeze(1)
        eye = torch.eye(self.event_dim, dtype=off.dtype, device=off.device)
        return off.mT @ off / off.shape[1] + eye


def smoothed(law: JointPredictive, n_draws: int = 256, width: float = 1.0) -> JointPredictive:
    r"""A density for the draws of ``law``: a normal kernel around each of ``n_draws``.

    The kernel is a product over the targets. Its standard deviations are those of the draws
    times :math:`(4 / ((d + 2) K))^{1 / (d + 4)}`, the best width for a normal law (Scott 1992,
    doi 10.1002/9780470316849), and times ``width``. It ignores the correlations on purpose: the
    draws of a network can lie close to a surface on which the targets do not.
    """
    few = isinstance(law, SampleJoint) and len(law.samples) <= n_draws
    draws = (law.samples if few else law.sample((n_draws,))).movedim(0, 1)  # [n, K, d]
    k, d = draws.shape[1:]
    loc, std = draws.mean(1), draws.std(1, correction=int(k > 1))
    # Draws that coincide leave a spread of the size of their rounding.
    info = torch.finfo(std.dtype)
    std = torch.maximum(std, info.eps * loc.abs()).clamp_min(info.tiny**0.5)
    scale = std * (width * (4 / ((d + 2) * k)) ** (1 / (d + 4)))
    centres = (draws - loc.unsqueeze(1)) / scale.unsqueeze(1)
    return rescale(KernelJoint(centres.contiguous()), loc, scale)


def kernel_centres(law: JointPredictive) -> Optional[Tensor]:
    """The draws ``[K, n, d]`` that :func:`smoothed` puts a kernel around."""
    if isinstance(law, AffineJoint) and isinstance(law.base, KernelJoint):
        return law._unstandardise(law.base.centres.movedim(1, 0))
    return None


class MixtureJoint(Mixture, JointPredictive):
    r"""Mixture of joint predictives, :math:`p = \sum_k w_k\, p_k` (a stacked ensemble).

    ``mean``, ``center`` and ``covariance_matrix`` combine the moments of the components (law
    of total covariance). A component without closed forms is asked for about 512 times its
    weight draws, not 512: see ``_component_draws``.
    """

    has_rsample = False

    def __init__(
        self, components: Sequence[JointPredictive], logits: Optional[Tensor] = None
    ) -> None:
        super().__init__(components, logits)
        self.has_density = all(c.has_density for c in components)
        self.exact_marginals = self.has_density and all(c.exact_marginals for c in components)

    def _density(self, value: Tensor, mask: Optional[Tensor] = None) -> Density:
        y = self._check(value)
        if mask is None:
            return super()._density(y)
        mask = self._check_mask(y, mask)
        lp, inside = stacked([_observed(c, y, mask) for c in self.components])
        return pooled(self.logits + lp, inside, -1)

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        return within(*self._density(value, mask))

    @property
    def _joints(self) -> list[JointPredictive]:
        return cast(list[JointPredictive], self.components)

    def _component_draws(self, n_samples: int) -> list[int]:
        r"""Draws asked of each component for a moment from ``n_samples`` draws of the mixture.

        Proportional to its weight (the largest over the rows), at least
        ``_MIN_MEMBER_DRAWS``. With :math:`n_k \ge S w_k` draws of component :math:`k`, the
        stratified mean :math:`\sum_k w_k \bar Y_k` has variance
        :math:`\sum_k w_k^2 \Sigma_k / n_k \le \sum_k w_k \Sigma_k / S`, at most that of the
        mean of :math:`S` draws of the mixture, for about as many draws in all.
        """
        top = self.probs.detach().amax(0).tolist()
        return [min(n_samples, max(_MIN_MEMBER_DRAWS, math.ceil(n_samples * w))) for w in top]

    def _moments_of(self, name: str) -> Tensor:
        """The components' ``name``, ``[n, K, ...]``, each from its share of the draws."""
        out = []
        for i, k in enumerate(self._component_draws(MOMENTS.get()[0])):
            with MOMENTS.of(k, i):
                out.append(getattr(self.components[i], name))
        return torch.stack(out, dim=1)

    def _means(self) -> Tensor:
        """The components' means ``[n, K, d]`` around that of the mixture."""
        means = self._moments_of("mean")
        return means - (self.probs.unsqueeze(-1) * means).sum(1, keepdim=True)

    @property
    def mean(self) -> Tensor:
        return (self.probs.unsqueeze(-1) * self._moments_of("mean")).sum(1)

    @property
    def center(self) -> Tensor:
        return (self.probs.unsqueeze(-1) * self._moments_of("center")).sum(1)

    @property
    def variance(self) -> Tensor:
        within_each = self._moments_of("variance")
        return (self.probs.unsqueeze(-1) * (within_each + self._means().square())).sum(1)

    @property
    def covariance_matrix(self) -> Tensor:
        # Covariances first: a component without closed forms then draws once for both.
        covs, off = self._moments_of("covariance_matrix"), self._means()
        spread = off.unsqueeze(-1) * off.unsqueeze(-2)
        return (self.probs[..., None, None] * (covs + spread)).sum(1)

    def marginal(self, dims: Union[int, Sequence[int]]) -> MixtureJoint:
        idx = target_index(dims, self.event_dim)
        return MixtureJoint([c.marginal(idx) for c in self._joints], self.logits)

    def _condition(self, known: list[int], rest: list[int], y: Tensor) -> Optional[Distribution]:
        given = [c._condition(known, rest, y) for c in self._joints]
        if any(g is None for g in given):
            return None
        seen = torch.stack([c.marginal(known).log_prob(y) for c in self._joints], dim=-1)
        return MixtureJoint([as_joint(cast(Distribution, g)) for g in given], self.logits + seen)

    def _per_target(self) -> Distribution:
        parts = []
        for i, k in enumerate(self._component_draws(MARGINALS.get()[0])):
            with MARGINALS.of(k, i):
                parts.append(_per_target(self.components[i]))
        return mixture(parts, self.logits.unsqueeze(-2))


# ═══════════════════════════════════════════════════════════════════════════════
# Operators and pytrees
# ═══════════════════════════════════════════════════════════════════════════════


@_register_mixture(JointPredictive)
def _mixture_joint(members: list[Distribution], logits: Optional[Tensor]) -> MixtureJoint:
    return MixtureJoint(cast(list[JointPredictive], members), logits)


@_register_marginal(JointPredictive, subclasses=True)
def _marginal_joint(dist: JointPredictive, idx: list[int], squeeze: bool) -> Distribution:
    if squeeze:
        return _map_params(lambda t: t.select(1, idx[0]), dist._per_target())
    return dist.marginal(idx)


_register(
    GaussianJoint,
    lambda d: (("loc", "scale_tril"), [d.loc, d.scale_tril], None),
    lambda c, _: GaussianJoint(c[0], scale_tril=c[1], validate_args=False),
)
_register(
    SampleJoint,
    lambda d: (("samples",), [d.samples.movedim(0, 1)], None),
    lambda c, _: SampleJoint(c[0].movedim(1, 0)),
)
_register(
    DistributionJoint,
    lambda d: (("distribution",), [d.distribution], None),
    lambda c, _: DistributionJoint(c[0]),
)
_register(
    _MarginalJoint,
    lambda d: (("base",), [d.base], tuple(d.dims)),
    lambda c, dims: _MarginalJoint(c[0], dims),
)
_register(
    AffineJoint,
    lambda d: (("base", "loc", "scale"), [d.base, d.loc, d.scale], None),
    lambda c, _: AffineJoint(*c),
)
_register(
    KernelJoint,
    lambda d: (("centres",), [d.centres], None),
    lambda c, _: KernelJoint(c[0]),
)
_register(
    MixtureJoint,
    lambda d: (
        ("logits", *(f"components[{i}]" for i in range(len(d.components)))),
        [d.logits, *d.components],
        None,
    ),
    lambda c, _: MixtureJoint(c[1:], c[0]),
)
