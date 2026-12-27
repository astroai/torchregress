"""Flexible-shape predictive families missing from :mod:`torch.distributions`.

Each class is a :class:`torch.distributions.Distribution` with constrained parameters. A
network head builds one through :class:`~torchregress.losses.DistributionNLLLoss`, which
trains it, and every metric and post-hoc method takes it.

References:
- Azzalini (1985), Scand. J. Statist. 12, 171-178 (skew-normal).
- Azzalini & Capitanio (2003), JRSS-B 65, 367-389 (skew-t).
- Johnson (1949), Biometrika 36, 149-176 (Johnson SU).
- Jones & Pewsey (2009), Biometrika 96, 761-780 (sinh-arcsinh).
- Coles (2001), An Introduction to Statistical Modeling of Extreme Values (GEV).
- Kotz, Kozubowski & Podgorski (2001), The Laplace Distribution and
  Generalizations (asymmetric Laplace; ``kappa`` here is the inverse of theirs).
- Lambert (1992), Technometrics 34, 1-14 (zero-inflated Poisson).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Distribution, Poisson, constraints
from torch.distributions.utils import broadcast_all
from torch.types import _size

from ..utils.numerics import as_like, clip, normal_cdf, normal_icdf, normal_log_cdf, work_dtype
from ._elementary import log_density
from ._special import (
    _both_tails,
    _box_cox,
    _entrywise,
    _exp,
    _gumbel_log_tail,
    _lgamma_ratio,
    _log1mexp,
    _nodes_at_once,
    _reg_inc_gamma,
    _student_t_log_cdf_vec,
    _t_log_density,
)

__all__ = [
    "AsymmetricLaplace",
    "GEV",
    "JohnsonSU",
    "SinhArcsinh",
    "SkewNormal",
    "SkewT",
    "ZeroInflatedPoisson",
]

_SQRT2 = math.sqrt(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
#: The first terms in the shape of the mean and of the variance of a GEV.
_GEV_NEAR_0 = {
    1: (0.5772156649015329, 0.989055995327973, 0.907479076080886),
    2: (1.6449340668482264, 4.30307722854915, 11.7183391772189),
}

_Param = Tensor | float


@lru_cache
def _gauss_legendre(m: int) -> tuple[list[float], list[float]]:
    """Nodes and weights on ``[0, 1]``."""
    x, w = np.polynomial.legendre.leggauss(m)
    return (0.5 * x + 0.5).tolist(), (0.5 * w).tolist()


class _Family(Distribution):
    """Shared plumbing: broadcast parameters, batch shape, ``expand``."""

    has_rsample = True

    def __init__(self, *params: _Param, validate_args: bool | None = None) -> None:
        values = broadcast_all(*params)
        for name, value in zip(self.arg_constraints, values, strict=True):
            setattr(self, name, value)
        super().__init__(batch_shape=values[0].shape, validate_args=validate_args)

    def expand(self, batch_shape: _size, _instance: Distribution | None = None) -> _Family:
        new = self._get_checked_instance(type(self), _instance)
        batch_shape = torch.Size(batch_shape)
        for name in self.arg_constraints:
            setattr(new, name, getattr(self, name).expand(batch_shape))
        Distribution.__init__(new, batch_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new

    def _uniform(self, sample_shape: torch.Size) -> Tensor:
        ref = getattr(self, next(iter(self.arg_constraints)))
        shape = self._extended_shape(sample_shape)
        tiny = torch.finfo(ref.dtype).tiny
        return torch.rand(shape, dtype=ref.dtype, device=ref.device).clamp(tiny, 1.0 - 1e-7)

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        return self.icdf(self._uniform(torch.Size(sample_shape)))


class _Skewed(_Family):
    r"""A Normal or Student-t made skew by ``alpha``: one coordinate of a round distribution in
    the plane, given that the point lies in a half-plane.

    In polar coordinates, with :math:`\sinh t` the tangent of the angle and :math:`S` the
    survival function of the radius,

    .. math::

        F(z) = \frac1\pi \int_{\operatorname{arsinh}\alpha}^{\infty}
        \frac{S(|z| \cosh t)}{\cosh t}\,\mathrm d t \quad (z \le 0),
        \qquad F(z; \alpha) = 1 - F(-z; -\alpha).

    Nothing cancels, and the integrand is as smooth for a large ``alpha`` or a small ``z`` as for
    any other, so the logarithm of a tail keeps its digits however small the tail is.
    """

    loc: Tensor
    scale: Tensor
    alpha: Tensor

    @staticmethod
    def _log_drop(more: Tensor, r2: Tensor, *df: Tensor) -> Tensor:
        """``log S`` at the squared radius ``r2 + more``, less that at ``r2``."""
        raise NotImplementedError

    @staticmethod
    def _fall(r2: Tensor, *df: Tensor) -> tuple[Tensor, ...]:
        """The slope of ``-2 log S`` along the squared radius, and of ``log S`` along ``df``."""
        raise NotImplementedError

    @staticmethod
    def _reach(z2: Tensor, start2: Tensor, drop: float, *df: Tensor) -> Tensor:
        """By how much ``cosh(t)^2`` exceeds ``start2`` where the integrand is ``exp(-drop)`` of
        its first value, or less."""
        raise NotImplementedError

    @classmethod
    def _log_below(
        cls, z: Tensor, alpha: Tensor, *df: Tensor, slopes: bool = False
    ) -> tuple[Tensor, ...]:
        """``log F(z)`` for a standardized ``z <= 0``, by Gauss-Legendre rules, and its slopes
        along ``z``, ``alpha`` and ``df``."""
        m, drop = (64, 36.0) if z.dtype == torch.float64 else (24, 18.0)
        x, w = (as_like(v, z) for v in _gauss_legendre(m))
        x, w = (v.reshape((-1,) + (1,) * (z.dim() + 1)) for v in (x, w))
        # sinh and cosh of the lower limit; from a negative one, 0 to the end and 0 to its modulus
        sinh0 = torch.where(alpha > 0, alpha, 0.0)
        cosh0 = (1.0 + sinh0.square()).sqrt()
        tiny = (torch.finfo(z.dtype).eps / cosh0).detach()
        z = torch.where(z > -tiny, z - z.detach() - tiny, z)  # with the slope that 0 has
        z2 = z.square()
        r2 = z2 * cosh0.square()
        with torch.no_grad():
            more = cls._reach(z2, cosh0.square(), drop, *df)
            ends = (sinh0.square() + more).sqrt() * cosh0 + (cosh0.square() + more).sqrt() * sinh0
            end = torch.asinh(more / ends)
        back = torch.minimum(torch.asinh(torch.where(alpha > 0, 0.0, -alpha)), end)
        length = torch.stack([end, back])
        total = by_z = by_df = torch.zeros_like(z)
        size = _nodes_at_once(length)
        for nodes, weights in zip(x.split(size), w.split(size), strict=True):
            grown = torch.expm1(nodes * length)
            back = 1.0 / (1.0 + grown)
            sinh, cosh = 0.5 * grown * (1.0 + back), 0.5 * (1.0 + grown + back)
            more = sinh * ((1.0 + 2.0 * sinh0.square()) * sinh + 2.0 * sinh0 * cosh0 * cosh)
            cosh = cosh0 * cosh + sinh0 * sinh
            each = weights * length * cls._log_drop(z2 * more, r2, *df).exp() / cosh
            total = total + each.sum((0, 1))
            if slopes:
                fall = cls._fall(r2 + z2 * more, *df)
                by_z = by_z + (each * cosh.square() * fall[0]).sum((0, 1))
                by_df = by_df + sum((each * f).sum((0, 1)) for f in fall[1:])
        zero = torch.zeros_like(r2)
        first = cls._log_drop(r2, zero, *df)
        out = first + (total / math.pi).log()
        if not slopes:
            return (out,)
        one = 1.0 + alpha.square()
        by_alpha = -(cls._log_drop(z2 * one, zero, *df) - out).exp() / (math.pi * one)
        return out, -z * by_z / total, by_alpha, *(by_df / total for _ in df)

    def _log_tail(self, value: Tensor, upper: bool) -> Tensor:
        z, alpha = torch.broadcast_tensors((value - self.loc) / self.scale, self.alpha)
        z, alpha = (-z, -alpha) if upper else (z, alpha)
        flip, far = z > 0, z.isinf()
        z = torch.where(far, -1.0, torch.where(flip, -z, z))
        df = [self.df.expand(z.shape)] if isinstance(self, SkewT) else []
        out = _entrywise(self._log_below, z, torch.where(flip, -alpha, alpha), *df)
        out = torch.where(far, -math.inf, out)
        return torch.where(flip, _log1mexp(out), out)

    def cdf(self, value: Tensor) -> Tensor:
        return self._log_tail(value, upper=False).exp()


class SkewNormal(_Skewed):
    r"""Skew-normal (Azzalini): a normal that leans to one side.

    :math:`f(y) = \tfrac{2}{\omega}\,\phi(z)\,\Phi(\alpha z)` with :math:`z = (y - \xi)/\omega`.

    Args:
        loc: Location :math:`\xi`; the mean only at ``alpha = 0``.
        scale: Scale :math:`\omega > 0`.
        alpha: Skewness, positive for a longer tail on the right; 0 gives the normal.

    Example:
        >>> import torch
        >>> from torchregress.distributions import SkewNormal
        >>> d = SkewNormal(torch.zeros(3), torch.ones(3), torch.tensor([0.0, 2.0, -2.0]))
        >>> d.log_prob(torch.zeros(3))
        tensor([-0.9189, -0.9189, -0.9189])
    """

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "alpha": constraints.real,
    }
    support = constraints.real

    def __init__(
        self, loc: _Param, scale: _Param, alpha: _Param, validate_args: bool | None = None
    ) -> None:
        super().__init__(loc, scale, alpha, validate_args=validate_args)

    @property
    def _delta(self) -> Tensor:
        return self.alpha / torch.sqrt(1.0 + self.alpha * self.alpha)

    @property
    def mean(self) -> Tensor:
        return self.loc + self.scale * self._delta * math.sqrt(2.0 / math.pi)

    @property
    def variance(self) -> Tensor:
        return self.scale.square() * (1.0 - 2.0 * self._delta.square() / math.pi)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        z = (value - self.loc) / self.scale
        return (
            math.log(2.0)
            - _HALF_LOG_2PI
            - torch.log(self.scale)
            - 0.5 * z * z
            + normal_log_cdf(self.alpha * z)
        )

    @staticmethod
    def _log_drop(more: Tensor, r2: Tensor, *df: Tensor) -> Tensor:
        return -0.5 * more

    @staticmethod
    def _fall(r2: Tensor, *df: Tensor) -> tuple[Tensor, ...]:
        return (torch.ones_like(r2),)

    @staticmethod
    def _reach(z2: Tensor, start2: Tensor, drop: float, *df: Tensor) -> Tensor:
        return 2.0 * drop / z2

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        u0 = torch.randn(shape, dtype=self.loc.dtype, device=self.loc.device)
        u1 = torch.randn(shape, dtype=self.loc.dtype, device=self.loc.device)
        delta = self._delta
        z = delta * u0.abs() + torch.sqrt(1.0 - delta.square()) * u1
        return self.loc + self.scale * z


class SkewT(_Skewed):
    r"""Skew-t (Azzalini and Capitanio): a skew-normal with the heavy tails of a Student-t.

    .. math::

        f(y) = \tfrac{2}{\omega}\, t_\nu(z)\,
        T_{\nu+1}\!\Big(\alpha z\sqrt{\tfrac{\nu+1}{\nu+z^2}}\Big),
        \qquad z = \frac{y - \xi}{\omega}

    Args:
        loc: Location :math:`\xi`.
        scale: Scale :math:`\omega > 0`.
        alpha: Skewness, positive for a longer tail on the right; 0 gives the Student-t.
        df: Degrees of freedom :math:`\nu > 0`, fewer for heavier tails. The mean needs more
            than 1 and the variance more than 2.

    Examples:
        >>> import torch
        >>> from torchregress.distributions import SkewT
        >>> d = SkewT(
        ...     torch.tensor(0.0),
        ...     torch.tensor(1.0),
        ...     alpha=torch.tensor(3.0),
        ...     df=torch.tensor(5.0),
        ... )
        >>> _ = torch.manual_seed(0)
        >>> bool(d.rsample((2000,)).mean() > 0)  # positive alpha skews to the right
        True
    """

    df: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "alpha": constraints.real,
        "df": constraints.positive,
    }
    support = constraints.real

    def __init__(
        self,
        loc: _Param,
        scale: _Param,
        alpha: _Param,
        df: _Param,
        validate_args: bool | None = None,
    ) -> None:
        super().__init__(loc, scale, alpha, df, validate_args=validate_args)

    @property
    def _standard_mean(self) -> Tensor:
        x = 0.5 * (self.df.clamp_min(1.0 + 1e-6) - 1.0)
        delta = self.alpha / torch.sqrt(1.0 + self.alpha.square())
        ratio = _lgamma_ratio(x, 0.5)  # of Gamma(df / 2) to Gamma(x)
        return delta * ((2.0 * x + 1.0) / (math.pi * x)).sqrt() * torch.exp(-ratio)

    @property
    def mean(self) -> Tensor:
        """NaN for ``df <= 1``, where it does not exist."""
        return torch.where(self.df > 1.0, self.loc + self.scale * self._standard_mean, math.nan)

    @property
    def variance(self) -> Tensor:
        """Infinite for ``1 < df <= 2``, and NaN for ``df <= 1``, as for a ``StudentT``."""
        square = self.df / (self.df - 2.0).clamp_min(1e-6) - self._standard_mean.square()
        heavy = torch.where(self.df > 1.0, math.inf, math.nan)
        return torch.where(self.df > 2.0, self.scale.square() * square, heavy)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        nu = self.df
        z = (value - self.loc) / self.scale
        log_t_pdf = _t_log_density(z.square(), self.scale.log(), nu, torch.ones_like(nu))
        w = self.alpha * z * torch.sqrt((nu + 1.0) / (nu + z * z))
        return math.log(2.0) + log_t_pdf + _student_t_log_cdf_vec(w, nu + 1.0)

    @staticmethod
    def _log_drop(more: Tensor, r2: Tensor, *df: Tensor) -> Tensor:
        return -0.5 * df[0] * torch.log1p(more / (df[0] + r2))

    @staticmethod
    def _fall(r2: Tensor, *df: Tensor) -> tuple[Tensor, ...]:
        q = r2 / df[0]
        return 1.0 / (1.0 + q), 0.5 * (q / (1.0 + q) - torch.log1p(q))

    @staticmethod
    def _reach(z2: Tensor, start2: Tensor, drop: float, *df: Tensor) -> Tensor:
        return (df[0] / z2 + start2) * torch.expm1(2.0 * drop / (df[0] + 1.0))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        sn = SkewNormal(torch.zeros_like(self.loc), torch.ones_like(self.scale), self.alpha)
        z = sn.rsample(torch.Size(sample_shape))
        gamma = torch.distributions.Gamma(self.df / 2.0, self.df / 2.0, validate_args=False)
        w = gamma.rsample(torch.Size(sample_shape)).expand(shape)
        return self.loc + self.scale * z / torch.sqrt(w)


class _NormalMap(_Family):
    """An increasing map of a standard normal, given by the map and its inverse."""

    def _to_normal(self, value: Tensor) -> Tensor:
        raise NotImplementedError

    def _from_normal(self, z: Tensor) -> Tensor:
        raise NotImplementedError

    def cdf(self, value: Tensor) -> Tensor:
        return normal_cdf(self._to_normal(value))

    def icdf(self, value: Tensor) -> Tensor:
        return self._from_normal(normal_icdf(value))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        ref = getattr(self, next(iter(self.arg_constraints)))
        shape = self._extended_shape(torch.Size(sample_shape))
        return self._from_normal(torch.randn(shape, dtype=ref.dtype, device=ref.device))


class JohnsonSU(_NormalMap):
    r"""Johnson's SU: a normal stretched by a sinh, for skewness and heavy tails.

    :math:`\gamma + \delta\,\mathrm{asinh}\big((y-\xi)/\lambda\big) \sim N(0, 1)`.

    Args:
        loc: Location :math:`\xi`.
        scale: Scale :math:`\lambda > 0`.
        gamma: Skewness, negative for a longer tail on the right; 0 is symmetric.
        delta: Weight of the tails, positive; the smaller, the heavier they are.

    Examples:
        >>> import torch
        >>> from torchregress.distributions import JohnsonSU
        >>> d = JohnsonSU(
        ...     torch.tensor(0.0),
        ...     torch.tensor(1.0),
        ...     gamma=torch.tensor(0.5),
        ...     delta=torch.tensor(2.0),
        ... )
        >>> round(float(d.cdf(d.icdf(torch.tensor(0.25)))), 4)
        0.25
    """

    loc: Tensor
    scale: Tensor
    gamma: Tensor
    delta: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "gamma": constraints.real,
        "delta": constraints.positive,
    }
    support = constraints.real

    def __init__(
        self,
        loc: _Param,
        scale: _Param,
        gamma: _Param,
        delta: _Param,
        validate_args: bool | None = None,
    ) -> None:
        super().__init__(loc, scale, gamma, delta, validate_args=validate_args)

    @property
    def mean(self) -> Tensor:
        return self.loc - self.scale * torch.exp(0.5 / self.delta.square()) * torch.sinh(
            self.gamma / self.delta
        )

    @property
    def variance(self) -> Tensor:
        w = torch.exp(1.0 / self.delta.square())
        return (
            0.5
            * self.scale.square()
            * (w - 1.0)
            * (w * torch.cosh(2.0 * self.gamma / self.delta) + 1.0)
        )

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        u = (value - self.loc) / self.scale
        z = self._to_normal(value)
        return -(
            _HALF_LOG_2PI
            - torch.log(self.delta)
            + torch.log(self.scale)
            + 0.5 * torch.log1p(u * u)
            + 0.5 * z * z
        )

    def _to_normal(self, value: Tensor) -> Tensor:
        return self.gamma + self.delta * torch.asinh((value - self.loc) / self.scale)

    def _from_normal(self, z: Tensor) -> Tensor:
        return self.loc + self.scale * torch.sinh((z - self.gamma) / self.delta)


@lru_cache
def _asinh_rule() -> tuple[list[float], list[float]]:
    """Nodes ``a`` and the logarithms of the weights for the mean of an even function of
    ``asinh(Z)``, with ``Z`` a standard normal: a sum over equal steps, exact in double precision
    because the density of ``a`` falls like ``exp(-exp(2 a) / 8)``."""
    a = 0.1 * np.arange(41)
    weight = np.where(a > 0, 0.2, 0.1) * np.cosh(a) / math.sqrt(2.0 * math.pi)
    return a.tolist(), (np.log(weight) - 0.5 * np.sinh(a) ** 2).tolist()


class SinhArcsinh(_NormalMap):
    r"""Sinh-arcsinh (Jones and Pewsey): a normal with adjustable skewness and tails.

    :math:`y = \mu + \sigma\sinh(\delta\,\mathrm{asinh}(Z) + \epsilon)` with a standard normal
    :math:`Z`.

    Args:
        loc: Location :math:`\mu`.
        scale: Scale :math:`\sigma > 0`.
        skewness: :math:`\epsilon`, positive for a longer tail on the right; 0 is symmetric.
        tailweight: :math:`\delta > 0`: above 1 for heavier tails than a normal, below for
            lighter ones.

    Examples:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import SinhArcsinh
        >>> d = SinhArcsinh(
        ...     torch.tensor(0.0),
        ...     torch.tensor(1.0),
        ...     skewness=torch.tensor(0.0),
        ...     tailweight=torch.tensor(1.0),
        ... )
        >>> y = torch.tensor([-1.0, 0.5])
        >>> torch.allclose(
        ...     d.log_prob(y), Normal(0.0, 1.0).log_prob(y)
        ... )  # the normal special case
        True
    """

    loc: Tensor
    scale: Tensor
    skewness: Tensor
    tailweight: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "skewness": constraints.real,
        "tailweight": constraints.positive,
    }
    support = constraints.real

    def __init__(
        self,
        loc: _Param,
        scale: _Param,
        skewness: _Param,
        tailweight: _Param,
        validate_args: bool | None = None,
    ) -> None:
        super().__init__(loc, scale, skewness, tailweight, validate_args=validate_args)

    def _moments(self) -> tuple[Tensor, Tensor]:
        r"""The mean and the variance for ``loc = 0`` and ``scale = 1``. With ``A = tailweight *
        asinh(Z)``, the value is ``sinh(A) cosh(skewness) + cosh(A) sinh(skewness)``, and the two
        terms are not correlated."""
        ref = self.tailweight
        nodes, log_weights = (as_like(v, ref) for v in _asinh_rule())
        a = ref.unsqueeze(-1) * nodes
        once, twice = (a + log_weights).exp(), (2.0 * a + log_weights).exp()
        near = 0.5 * torch.expm1(-a).square()  # exp(-a) (cosh(a) - 1)
        above = (once * near).sum(-1)
        cosh_variance = (twice * near.square()).sum(-1) - above.square()
        sinh_variance = (twice * (0.5 * torch.expm1(-2.0 * a)).square()).sum(-1)
        s, c = self.skewness.sinh(), self.skewness.cosh()
        return s * (1.0 + above), c.square() * sinh_variance + s.square() * cosh_variance

    @property
    def mean(self) -> Tensor:
        return self.loc + self.scale * self._moments()[0]

    @property
    def variance(self) -> Tensor:
        return self.scale.square() * self._moments()[1]

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        z, s = (value - self.loc) / self.scale, self._to_normal(value)
        return -(
            _HALF_LOG_2PI
            + torch.log(self.scale)
            + torch.log(self.tailweight)
            + 0.5 * torch.log1p(z * z)
            - 0.5 * torch.log1p(s * s)
            + 0.5 * s * s
        )

    def _to_normal(self, value: Tensor) -> Tensor:
        z = (value - self.loc) / self.scale
        return torch.sinh((torch.asinh(z) - self.skewness) / self.tailweight)

    def _from_normal(self, z: Tensor) -> Tensor:
        return self.loc + self.scale * torch.sinh(self.tailweight * torch.asinh(z) + self.skewness)


class GEV(_Family):
    r"""Generalized extreme value distribution, for the largest of many values.

    :math:`F(y) = \exp(-t^{-1/\xi})` with :math:`t = 1 + \xi (y - \mu)/\sigma`. Values outside
    the support :math:`t > 0` have zero density (``log_prob`` is ``-inf``).

    Args:
        loc: Location :math:`\mu`.
        scale: Scale :math:`\sigma > 0`.
        shape: Tail :math:`\xi`: positive for a heavy tail (Fréchet), negative for an upper limit
            (Weibull), 0 for the Gumbel distribution. The sign is that of Coles, the opposite of
            ``scipy.stats.genextreme``.

    Examples:
        >>> import torch
        >>> from torchregress.distributions import GEV
        >>> d = GEV(loc=torch.tensor(0.0), scale=torch.tensor(1.0), shape=torch.tensor(0.1))
        >>> round(float(d.cdf(d.icdf(torch.tensor(0.9)))), 4)
        0.9
    """

    loc: Tensor
    scale: Tensor
    shape: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "shape": constraints.real,
    }
    support = constraints.real

    def __init__(
        self, loc: _Param, scale: _Param, shape: _Param, validate_args: bool | None = None
    ) -> None:
        super().__init__(loc, scale, shape, validate_args=validate_args)

    def _moment(self, order: int) -> Tensor:
        """The mean (1) or the variance (2) for ``loc = 0`` and ``scale = 1``."""
        xi = self.shape.to(work_dtype(self.shape.device))
        small = xi.abs() < torch.finfo(xi.dtype).eps ** 0.25
        far = torch.where(small | (order * xi >= 1.0), 0.25, xi)
        log_first = torch.lgamma(1.0 - far)
        if order == 1:
            out = log_first.expm1() / far
        else:
            spread = torch.lgamma(1.0 - 2.0 * far) - 2.0 * log_first
            out = (2.0 * log_first).exp() * spread.expm1() / far.square()
        a, b, c = _GEV_NEAR_0[order]
        out = torch.where(small, a + xi * (b + xi * c), out)
        return torch.where(order * xi < 1.0, out, math.inf).to(self.loc.dtype)

    @property
    def mean(self) -> Tensor:
        return self.loc + self.scale * self._moment(1)

    @property
    def variance(self) -> Tensor:
        return self.scale.square() * self._moment(2)

    def _score(self, value: Tensor) -> tuple[Tensor, Tensor]:
        """``w`` with ``F(y) = exp(-exp(-w))``, and whether ``y`` is in the support."""
        z = (value - self.loc) / self.scale
        inside = ~(self.shape * z <= -1.0)
        return _box_cox(torch.where(inside, z, 0.0), self.shape, inverse=True), inside

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        w, inside = self._score(value)
        out = -torch.log(self.scale) - (1.0 + self.shape) * w - _exp(-w)
        return torch.where(inside, out, -math.inf)

    def _log_tail(self, value: Tensor, upper: bool) -> Tensor:
        w, inside = self._score(value)
        none = (self.shape < 0) == upper  # of the mass is in that tail beyond the end
        return torch.where(inside, _gumbel_log_tail(w, upper), torch.where(none, -math.inf, 0.0))

    def cdf(self, value: Tensor) -> Tensor:
        return self._log_tail(value, upper=False).exp()

    def _tail_quantile(self, q: Tensor, upper: Tensor) -> Tensor:
        gumbel = -(-_both_tails(q, upper)[0]).log()
        return self.loc + self.scale * _box_cox(gumbel, self.shape)

    def icdf(self, value: Tensor) -> Tensor:
        return self._tail_quantile(value, torch.zeros_like(value, dtype=torch.bool))


class AsymmetricLaplace(_Family):
    r"""Asymmetric Laplace: exponential tails, a longer one on one side.

    .. math::

        f(y) = \frac{\sqrt2\kappa}{\sigma(1+\kappa^2)}\exp\!\Big(
            -\frac{\sqrt2}{\sigma\kappa}(y-\mu)^+ - \frac{\sqrt2\kappa}{\sigma}(\mu-y)^+\Big)

    Args:
        loc: Peak :math:`\mu`, the quantile at level ``1 / (1 + kappa**2)``.
        scale: Scale :math:`\sigma > 0`, the standard deviation at ``kappa = 1``.
        kappa: Asymmetry, positive: above 1 for a longer tail on the right. It is the inverse of
            the one in ``scipy.stats.laplace_asymmetric``.

    Examples:
        >>> import torch
        >>> from torchregress.distributions import AsymmetricLaplace
        >>> d = AsymmetricLaplace(torch.tensor(0.0), torch.tensor(1.0), kappa=torch.tensor(2.0))
        >>> round(float(d.cdf(torch.tensor(0.0))), 2)  # loc is the 1 / (1 + kappa**2) quantile
        0.2
    """

    loc: Tensor
    scale: Tensor
    kappa: Tensor

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "kappa": constraints.positive,
    }
    support = constraints.real

    def __init__(
        self, loc: _Param, scale: _Param, kappa: _Param, validate_args: bool | None = None
    ) -> None:
        super().__init__(loc, scale, kappa, validate_args=validate_args)

    @property
    def mean(self) -> Tensor:
        return self.loc + self.scale * (self.kappa - 1.0 / self.kappa) / _SQRT2

    @property
    def variance(self) -> Tensor:
        k2 = self.kappa.square()
        return self.scale.square() * (1.0 + k2.square()) / (2.0 * k2)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        kappa, sigma = self.kappa, self.scale
        u = value - self.loc
        rate = torch.where(u >= 0.0, 1.0 / kappa, kappa) * (_SQRT2 / sigma)
        log_norm = (
            math.log(_SQRT2) + torch.log(kappa) - torch.log(sigma) - torch.log1p(kappa * kappa)
        )
        return log_norm - rate * torch.abs(u)

    def _log_tail(self, value: Tensor, upper: bool) -> Tensor:
        # P(Y < loc) = 1 / (1 + kappa^2); rates sqrt2 kappa / sigma below the location
        # and sqrt2 / (sigma kappa) above it.
        u, rate, k2 = value - self.loc, _SQRT2 / self.scale, self.kappa.square()
        below = rate * self.kappa * clip(u, high=0.0) - torch.log1p(k2)
        above = -rate / self.kappa * clip(u, low=0.0) - torch.log1p(1.0 / k2)
        if upper:
            return torch.where(u < 0.0, _log1mexp(below), above)
        return torch.where(u < 0.0, below, _log1mexp(above))

    def cdf(self, value: Tensor) -> Tensor:
        return self._log_tail(value, upper=False).exp()

    def _tail_quantile(self, q: Tensor, upper: Tensor) -> Tensor:
        log_f, log_sf = _both_tails(q, upper)
        k2 = self.kappa.square()
        low = (log_f + torch.log1p(k2)) / self.kappa
        high = -(log_sf + torch.log1p(1.0 / k2)) * self.kappa
        return self.loc + self.scale / _SQRT2 * torch.where(log_f < -torch.log1p(k2), low, high)

    def icdf(self, value: Tensor) -> Tensor:
        return self._tail_quantile(value, torch.zeros_like(value, dtype=torch.bool))


class ZeroInflatedPoisson(_Family):
    r"""Zero-inflated Poisson: a Poisson count, or else an extra zero.

    .. math::
        \Pr(y) = \pi\, \mathbf 1\{y = 0\} + (1 - \pi)\, \frac{\lambda^y e^{-\lambda}}{y!},
        \qquad \pi = \operatorname{sigmoid}(\text{gate\_logits})

    Args:
        rate: Mean :math:`\lambda` of the Poisson part, positive.
        gate_logits: Logit of the probability :math:`\pi` of an extra zero.

    Examples:
        >>> import torch
        >>> from torchregress.distributions import ZeroInflatedPoisson
        >>> d = ZeroInflatedPoisson(rate=torch.tensor(3.0), gate_logits=torch.tensor(0.0))
        >>> round(
        ...     float(d.log_prob(torch.tensor(0.0)).exp()), 3
        ... )  # 0.5 structural + 0.5 * exp(-3)
        0.525
    """

    rate: Tensor
    gate_logits: Tensor

    arg_constraints = {"rate": constraints.nonnegative, "gate_logits": constraints.real}
    support = constraints.nonnegative_integer
    has_rsample = False

    def __init__(
        self, rate: _Param, gate_logits: _Param, validate_args: bool | None = None
    ) -> None:
        super().__init__(rate, gate_logits, validate_args=validate_args)

    @property
    def gate(self) -> Tensor:
        return torch.sigmoid(self.gate_logits)

    @property
    def mean(self) -> Tensor:
        return (1.0 - self.gate) * self.rate

    @property
    def variance(self) -> Tensor:
        return (1.0 - self.gate) * self.rate * (1.0 + self.gate * self.rate)

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        log_pi, log_1m_pi = F.logsigmoid(self.gate_logits), F.logsigmoid(-self.gate_logits)
        zero = torch.logaddexp(log_pi, log_1m_pi - self.rate)
        rate = torch.where(value > 0, self.rate, 1.0)
        count = log_density(Poisson(rate, validate_args=False), value)
        return torch.where(value == 0, zero, log_1m_pi + cast(Tensor, count))

    def _log_tail(self, value: Tensor, upper: bool) -> Tensor:
        k = value.floor()
        log_pi, log_1m_pi = F.logsigmoid(self.gate_logits), F.logsigmoid(-self.gate_logits)
        count = _reg_inc_gamma(k.clamp_min(0.0) + 1.0, self.rate, upper=not upper, log=True)
        if upper:
            return torch.where(k < 0, 0.0, log_1m_pi + count)
        return torch.where(k < 0, -math.inf, torch.logaddexp(log_pi, log_1m_pi + count))

    def cdf(self, value: Tensor) -> Tensor:
        return self._log_tail(value, upper=False).exp()

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(torch.Size(sample_shape))
        with torch.no_grad():
            counts = torch.poisson(self.rate.expand(shape))
            keep = torch.rand(shape, dtype=self.rate.dtype, device=self.rate.device) >= self.gate
            return counts * keep

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        raise NotImplementedError("ZeroInflatedPoisson is discrete and has no rsample")
