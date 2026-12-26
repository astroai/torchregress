"""Log densities, tails and quantiles of PyTorch's families that have a formula (private).

PyTorch computes some of them from powers of the value, from ``1 - F``, or from a uniform variable
that rounds to 1. In single precision a small target then has an infinite loss under a Weibull,
and a level of 1e-8 an infinite quantile under a Laplace. Here they come from the logarithm of the
nearer tail, and keep their digits at any distance. Each function takes values inside the support,
and returns ``None`` for a family that it does not know.
"""

from __future__ import annotations

import math
from typing import Any, cast

import torch
import torch.utils._pytree as _pytree
from torch import Tensor
from torch.distributions import (
    Beta,
    Binomial,
    Cauchy,
    Chi2,
    Exponential,
    FisherSnedecor,
    Gamma,
    GeneralizedPareto,
    Geometric,
    Gumbel,
    HalfCauchy,
    HalfNormal,
    Kumaraswamy,
    Laplace,
    LowRankMultivariateNormal,
    NegativeBinomial,
    Normal,
    Poisson,
    StudentT,
    Weibull,
)

from ..utils.numerics import normal_icdf, normal_log_cdf, work_dtype
from ._special import (
    _both_tails,
    _box_cox,
    _exp,
    _gumbel_log_tail,
    _log1mexp,
    _low_rank_terms,
    _student_t_log_cdf_vec,
    _t_log_density,
)

_LOG_2 = math.log(2.0)

# The families whose tails and quantiles are both known.
FAMILIES = (
    Normal,
    Laplace,
    Cauchy,
    Exponential,
    Gumbel,
    Weibull,
    Kumaraswamy,
    HalfNormal,
    HalfCauchy,
    GeneralizedPareto,
)

# The families in whose log density terms as large as a count or a shape cancel.
_LARGE_TERMS = (Poisson, Binomial, NegativeBinomial, Gamma, Chi2, Beta, FisherSnedecor)


def log_density(d: Any, y: Tensor) -> Tensor | None:
    """``d.log_prob(y)``."""
    if type(d) in _LARGE_TERMS:  # in single precision, 0.2 nats are lost at 100,000 counts
        work = work_dtype(y.device)
        wide, k = _pytree.tree_map(lambda t: t.to(work), d), y.to(work)
        lp = _poisson(wide.rate, k) if type(d) is Poisson else wide.log_prob(k)
        return lp.to(torch.promote_types(y.dtype, _pytree.tree_leaves(d)[0].dtype))
    if type(d) is StudentT:  # torch loses digits as df grows: 2e-2 at 1e5 in single precision
        z = (y - d.loc) / d.scale
        return _t_log_density(z.square(), d.scale.log(), d.df, torch.ones_like(d.df))
    if type(d) is LowRankMultivariateNormal:  # torch: 10 nats off where the diagonal is 1e-6
        factor, diag = d._unbroadcasted_cov_factor, d._unbroadcasted_cov_diag
        quad, half_log_det = _low_rank_terms(factor, diag, y - d.loc)
        return -0.5 * (quad + y.shape[-1] * math.log(2.0 * math.pi)) - half_log_det
    if type(d) is Gumbel:
        t = (d.loc - y) / d.scale
        return t - _exp(t) - d.scale.log()
    if type(d) is Weibull:
        log_y, k = y.log(), d.concentration
        t = k * (log_y - d.scale.log())
        return t - _exp(t) + k.log() - log_y
    if type(d) is Kumaraswamy:
        log_y, a, b = y.log(), d.concentration1, d.concentration0
        return a.log() + b.log() + (a - 1.0) * log_y + (b - 1.0) * _log1mexp(a * log_y)
    if type(d) is Geometric:
        return torch.where(y == 0.0, 0.0, y * _log_failure(d)) + d.probs.log()
    if type(d) is GeneralizedPareto:  # torch's own takes no parameters in double precision
        lp = (1.0 + d.concentration) * cast(Tensor, log_tail(d, y, upper=True))
        return torch.where(d.concentration == -1.0, 0.0, lp) - d.scale.log()
    return None


def _poisson(rate: Tensor, k: Tensor) -> Tensor:
    """Log probabilities, with a slope also at a rate of 0, where only the count 0 has one."""
    zero = rate == 0.0
    lp = k * torch.where(zero, 1.0, rate).log() - rate - torch.lgamma(k + 1.0)
    return torch.where(zero & (k > 0.0), -math.inf, lp)


def _log_failure(d: Geometric) -> Tensor:
    """``log(1 - probs)``, without a slope where it is infinite."""
    probs = cast(Tensor, d.probs)
    sure = probs == 1.0
    return torch.log1p(-torch.where(sure, 0.0, probs)).masked_fill(sure, -math.inf)


def _symmetric_log_cdf(d: Any, z: Tensor) -> Tensor:
    """``log F`` of a Normal, Student-t, Cauchy or Laplace at the standardized ``z``."""
    if type(d) is Normal:
        return normal_log_cdf(z)
    if type(d) is StudentT:
        return _student_t_log_cdf_vec(z, d.df).to(z.dtype)
    if type(d) is Cauchy:
        return (torch.atan2(torch.ones_like(z), -z) / math.pi).log()
    right = torch.log1p(-0.5 * torch.exp(-z.clamp(min=0.0)))
    return torch.where(z < 0.0, z.clamp(max=0.0) - _LOG_2, right)


def log_tail(d: Any, x: Tensor, upper: bool) -> Tensor | None:
    """``log F(x)``, or ``log(1 - F(x))`` if ``upper``."""
    if type(d) in (Normal, StudentT, Laplace, Cauchy):
        return _symmetric_log_cdf(d, (d.loc - x if upper else x - d.loc) / d.scale)
    if type(d) is Gumbel:
        return _gumbel_log_tail((x - d.loc) / d.scale, upper)
    if type(d) is Weibull:  # minus its logarithm is a Gumbel
        return _gumbel_log_tail(d.concentration * (d.scale.log() - x.log()), not upper)
    tiny = torch.finfo(x.dtype).tiny
    if type(d) in (HalfNormal, HalfCauchy):
        z = x / d.scale
        if upper:
            return _LOG_2 + _symmetric_log_cdf(d.base_dist, -z)
        z = z.clamp_min(tiny)
        if type(d) is HalfNormal:  # in single precision ARM processors have no digits near 0
            return torch.erf(z.to(work_dtype(z.device)) / math.sqrt(2.0)).log().to(z)
        return (z.atan() * (2.0 / math.pi)).log()
    if type(d) is Exponential:
        log_sf = -d.rate * x
    elif type(d) is Geometric:
        log_sf = (x + 1.0) * _log_failure(d)
    elif type(d) is Kumaraswamy:
        log_sf = d.concentration0 * _log1mexp(d.concentration1 * x.log())
        log_sf = log_sf.clamp(max=-tiny)  # where the power of x underflows
    elif type(d) is GeneralizedPareto:
        log_sf = -_box_cox((x - d.loc) / d.scale, d.concentration, inverse=True)
    else:
        return None
    return log_sf if upper else _log1mexp(log_sf)


def quantile(d: Any, q: Tensor, upper: Tensor) -> Tensor | None:
    """``F^{-1}(q)``, and ``F^{-1}(1 - q)`` where ``upper``."""
    if type(d) is Normal:
        z = normal_icdf(q)
        return d.loc + d.scale * torch.where(upper, -z, z)
    if type(d) in (Cauchy, HalfCauchy):
        t = torch.tan((math.pi if type(d) is Cauchy else 0.5 * math.pi) * q)
        if type(d) is Cauchy:
            return d.loc - d.scale * torch.where(upper, -1.0 / t, 1.0 / t)
        return d.scale * torch.where(upper, 1.0 / t, t)
    if type(d) is HalfNormal:
        return d.scale * torch.where(upper, -normal_icdf(0.5 * q), math.sqrt(2.0) * q.erfinv())
    log_f, log_sf = _both_tails(q, upper)
    if type(d) is Laplace:
        return d.loc + d.scale * torch.where(log_f < log_sf, _LOG_2 + log_f, -_LOG_2 - log_sf)
    if type(d) is Exponential:
        return -log_sf / d.rate
    if type(d) is Gumbel:
        return d.loc - d.scale * (-log_f).log()
    if type(d) is Weibull:
        return d.scale * (-log_sf).pow(1.0 / d.concentration)
    if type(d) is Kumaraswamy:
        return (-torch.expm1(log_sf / d.concentration0)).pow(1.0 / d.concentration1)
    if type(d) is GeneralizedPareto:
        return d.loc + d.scale * _box_cox(-log_sf, d.concentration)
    return None
