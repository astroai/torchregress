"""The distribution of a function of an uncertain quantity."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Union, cast

import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    LogNormal,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    TransformedDistribution,
)
from torch.distributions.transforms import (
    AffineTransform,
    ComposeTransform,
    ExpTransform,
    IndependentTransform,
    Transform,
)

from ..utils.numerics import row_blocks, traced
from ..utils.validation import as_dist
from ._affine import AffineTransformed, _apply, _Map
from ._special import _lower_factor
from ._support import Transformed, atoms, counts, is_a, with_moments
from .empirical import Empirical
from .operators import Mixture, _per_row, _root
from .pytree import (
    _SET,
    BoundsSet,
    _adopt,
    _carry_bounds,
    _Inverse,
    _map_params,
    _reference_tensor,
    _widest,
    tree_map,
)

__all__ = ["propagate"]


def _jacobian(fn: Callable[[Tensor], Tensor], x: Tensor) -> tuple[Tensor, Tensor]:
    """``fn(x)`` and its Jacobian ``[..., M, D]`` at ``x [..., D]``, one row at a time."""
    out, pull = cast(tuple[Tensor, Callable[[Tensor], tuple[Tensor]]], torch.func.vjp(fn, x))
    lead = x.shape[:-1]
    if out.shape != lead and out.shape[:-1] != lead:
        raise ValueError(
            f"fn must map rows {tuple(x.shape)} to {tuple(lead)} or {(*lead, 'M')}, "
            f"got {tuple(out.shape)}"
        )
    if out.shape == lead or out.shape[-1] == 1:
        return out, pull(torch.ones_like(out))[0].unsqueeze(-2)
    m = out.shape[-1]
    seeds = torch.eye(m, dtype=out.dtype, device=out.device).reshape(m, *(1,) * len(lead), m)
    return out, torch.vmap(pull)(seeds.expand(m, *out.shape))[0].movedim(0, -2)


def _in_units(dist: Distribution, loc: Any, scale: Any, flips: bool) -> Distribution:
    """The distribution of ``loc + scale * Y``, in the precision of the units if theirs is higher:
    a network works in single precision, which has not enough digits for a date or a position."""
    shape = dist.batch_shape + dist.event_shape
    loc, scale = (_per_row(v, shape) if isinstance(v, Tensor) else v for v in (loc, scale))
    finest = _widest((loc, scale))
    if finest is not None and finest.dtype.itemsize > _reference_tensor(dist).dtype.itemsize:
        dtype = finest.dtype
        dist = tree_map(
            lambda t: t.to(dtype) if isinstance(t, Tensor) and t.is_floating_point() else t, dist
        )
        # A flow keeps the precision of its weights, and torch that of the values where the
        # units have no dimension.
        loc, scale = (
            v.expand(shape) if isinstance(v, Tensor) and not v.dim() else v for v in (loc, scale)
        )
    out = _apply(dist, _Map(k=scale, delta=loc, flips=flips))
    return _carry_bounds(dist, out, lambda bound: loc + scale * bound)


def _through(transform: Transform, dist: Distribution) -> Distribution:
    """The exact distribution of ``transform(Y)``, in a family that has moments if there is one,
    with the image of the calibrated interval if ``dist`` has one."""
    if isinstance(transform, IndependentTransform):
        if transform.domain.event_dim <= len(dist.event_shape):
            transform = transform.base_transform
    if isinstance(transform, ComposeTransform):
        for part in transform.parts:
            dist = _through(part, dist)
        return dist
    if type(transform) is _Inverse and type(transform.inv) is AffineTransform:
        units = transform.inv
        transform = AffineTransform(-units.loc / units.scale, 1.0 / units.scale, units.event_dim)
    if type(transform) is AffineTransform:
        scale = torch.as_tensor(transform.scale)
        if not traced() and not bool((scale.abs() > 0).all()):
            raise ValueError("propagate: the scale of an AffineTransform cannot be zero or NaN")
        flips = traced() or bool((scale < 0).any())
        return _in_units(dist, transform.loc, transform.scale, flips)
    return _carry_bounds(dist, _transformed(transform, dist), transform)


def _transformed(transform: Transform, dist: Any) -> Distribution:
    if (
        is_a(dist, TransformedDistribution)
        and not traced()
        and transform.inv == dist.transforms[-1]
    ):
        rest = dist.transforms[:-1]  # it is undone
        return Transformed(dist.base_dist, rest, validate_args=False) if rest else dist.base_dist
    if type(dist) in (TransformedDistribution, Transformed, AffineTransformed):
        return Transformed(dist.base_dist, [*dist.transforms, transform], validate_args=False)
    if type(dist) is Empirical:
        event = max(dist.event_dims, transform.domain.event_dim) - transform.domain.event_dim
        event += transform.codomain.event_dim
        return Empirical(transform(dist.samples), 0, event, validate_args=False)
    if not (transform.domain.event_dim or transform.codomain.event_dim):  # a map of single values
        if is_a(dist, Independent):
            base = _through(transform, dist.base_dist)
            return Independent(base, dist.reinterpreted_batch_ndims, validate_args=False)
        if is_a(dist, Normal) and type(transform) is ExpTransform:
            return LogNormal(dist.loc, dist.scale, validate_args=False)
        parts = getattr(dist, "components", [getattr(dist, "component_distribution", None)])
        # The slope counts in the parts without a point mass, and draws stay draws.
        if (atoms(dist) and not counts(dist)) or any(type(c) is Empirical for c in parts):
            if isinstance(dist, Mixture):
                return Mixture([_through(transform, c) for c in dist.components], dist.logits)
            if is_a(dist, MixtureSameFamily):
                event = len(dist.event_shape)

                def spread(t: Tensor) -> Tensor:  # over the components
                    return t.unsqueeze(-1 - event) if t.dim() > event else t

                parts = _through(_map_params(spread, transform), dist.component_distribution)
                return MixtureSameFamily(dist.mixture_distribution, parts, validate_args=False)
    return Transformed(dist, transform, validate_args=False)


def _follows(carried: Any, transform: Transform) -> bool:
    """Whether the calibrated set of a prediction, if any, has an image under ``transform``: an
    interval has, under an affine or an increasing function of each value."""
    if carried is None:
        return True
    parts = transform.parts if isinstance(transform, ComposeTransform) else [transform]
    return isinstance(carried, BoundsSet) and all(
        type(part) is AffineTransform or _increasing(part) for part in parts
    )


def _increasing(transform: Transform) -> bool:
    try:
        return bool((torch.as_tensor(transform.sign) > 0).all())
    except NotImplementedError:  # not a function of one value, or its author did not say
        return False


def propagate(fn: Union[Transform, Callable[[Tensor], Tensor]], dist: Distribution) -> Distribution:
    r"""Distribution of ``fn(Y)`` for ``Y ~ dist``.

    **A torch** :class:`~torch.distributions.transforms.Transform` acts on the values of ``Y``
    and gives the exact distribution. This is how a prediction for standardized targets returns to
    their units: with ``units = AffineTransform(mean, std)``, train on ``units.inv(y)`` and predict
    with ``propagate(units, dist)``. Units in double precision give a prediction in double
    precision: the single precision of a network has not the digits of a date. An affine transform
    keeps the family of ``dist``, whichever it is (with a negative scale, if the family is
    symmetric), and ``ExpTransform`` turns a ``Normal`` into a ``LogNormal``; ``units.inv`` goes
    back. Any other, one of your own included, gives a
    :class:`~torch.distributions.transformed_distribution.TransformedDistribution`, for one target
    with its CDF, quantiles, mean and variance. The values of a count and the bounds of
    :func:`censor` keep their probabilities.

    **A function of a row**, such as a network, is linearized around the mean :math:`\mu` of the
    row, with :math:`\Sigma` its covariance:

    .. math::

        f(x) \sim \mathcal N\bigl(f(\mu),\; J \Sigma J^\top\bigr) ,
        \qquad J = \left. \frac{\partial f}{\partial x} \right|_{x = \mu} .

    This is the propagation of errors: exact for a linear ``fn`` of a Gaussian input, and
    accurate while ``fn`` is close to linear over the width of ``dist``. Beyond that, take draws of
    the input: ``fn`` maps the draws of an :class:`Empirical`, ``Empirical(dist.sample((1000,)))``,
    one by one. For a network that predicts a distribution, mix its predictions for them:
    ``mixture(loss_fn.distribution(net(dist.rsample((64,)))), dim=0)``.

    To learn a relation from inputs with errors, ``dist`` has to be the distribution of the true
    input given the observed one, ``RegressionCalibration().fit(x_obs)(x_obs)``: around the
    observed value itself, ``Normal(x_obs, sigma_x)``, the slope stays as attenuated as with the
    errors ignored. See :func:`~torchregress.algorithms.simex` for curved functions.

    Args:
        fn: A ``Transform``, or a function of one row at a time, such as a network without batch
            normalization, from ``[..., D]`` to ``[...]``, ``[..., 1]`` or ``[..., M]``.
        dist: For a ``Transform``, any distribution. For a function, the distribution of its
            input: a scalar family such as ``Normal`` with batch shape ``[..., D]`` for independent
            features, an ``Independent`` of one, or a ``MultivariateNormal`` or
            ``LowRankMultivariateNormal``. A scalar family with batch shape ``[N]`` is one number
            per row, and ``fn`` gets the ``[N]``.

    Returns:
        For a ``Transform``, the distribution of the transformed value. For a function, ``Normal``
        in the shape of the output for one output, ``MultivariateNormal`` over the ``M`` outputs
        for several; of draws, an :class:`Empirical`.

    Example:
        >>> import torch
        >>> from torch.distributions import AffineTransform, Normal
        >>> from torchregress.distributions import propagate
        >>> propagate(AffineTransform(500.0, 80.0), Normal(torch.tensor([0.0, 1.0]), 0.1))
        Normal(loc: torch.Size([2]), scale: torch.Size([2]))
        >>> x = torch.tensor([[1.0], [2.0]])
        >>> with torch.no_grad():
        ...     propagate(torch.square, Normal(x, 0.1)).scale.squeeze(-1)  # |2 x| sigma_x
        tensor([0.2000, 0.4000])
    """
    dist = as_dist(dist, "propagate(fn, dist)")
    if isinstance(fn, Transform):
        _adopt(fn)
        if not _follows(getattr(dist, _SET, None), fn):
            raise TypeError(
                "propagate: the calibrated set that this prediction carries does not follow this "
                "transform; transform the predictions first, then calibrate them"
            )
        return _through(fn, dist)
    if isinstance(dist, Empirical):
        x = dist.samples
        each = torch.vmap(fn, randomness="different")
        out = torch.cat([each(x[rows]) for rows in row_blocks(len(x), x[0].numel())])
        lead = x.shape if x.dim() < 3 and not dist.event_shape else x.shape[:-1]
        return Empirical(out, 0, int(out.shape not in (lead, (*lead, 1))), validate_args=False)
    gaussian = is_a(dist, MultivariateNormal, LowRankMultivariateNormal)
    if not gaussian and dist.event_shape and not is_a(dist, Independent):
        raise TypeError(
            f"propagate cannot read the covariance of a {type(dist).__name__}; pass "
            "MultivariateNormal(mean, covariance_matrix)"
        )
    dist = with_moments(dist)
    x, of_rows = dist.mean, fn
    if x.dim() < 2 and not dist.event_shape:  # one number per row
        x, of_rows = x.unsqueeze(-1), lambda rows: fn(rows.squeeze(-1))
    out, jacobian = _jacobian(of_rows, x)
    if gaussian:
        root = jacobian @ cast(Tensor, _root(dist))
    else:
        root = jacobian * dist.stddev.reshape(x.shape).unsqueeze(-2)
    floor = torch.finfo(out.dtype).tiny
    variance = root.square().sum(-1)
    if variance.shape[-1] == 1:
        scale = variance.clamp_min(floor).sqrt()
        return Normal(out, scale.reshape(out.shape), validate_args=False)
    # Fewer inputs than outputs, or a flat direction of fn, leave no variance in some
    # combination of the outputs: 1e-6 of the mean variance keeps the covariance invertible.
    ridge = (1e-6 * variance.detach().mean(-1)).clamp_min(floor).sqrt()
    ridge = torch.diag_embed(ridge.unsqueeze(-1).expand(variance.shape))
    factor = _lower_factor(torch.cat([root, ridge], dim=-1))
    return MultivariateNormal(out, scale_tril=factor, validate_args=False)
