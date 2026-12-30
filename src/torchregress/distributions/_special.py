"""Special functions shared by the distributions and losses (private).

The incomplete beta function by quadrature, and the Student-t log density and log CDF with
tensor-valued degrees of freedom, all evaluated in float64; ``log1mexp``; the lower factor of a
covariance given by a square root, and the terms of a normal density over the observed targets.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.linalg import solve_triangular

from ..utils.numerics import matvec, project_out, solve_root, to_f64, traced, work_dtype


def _log1mexp(x: Tensor) -> Tensor:
    """``log(1 - exp(x))`` for ``x <= 0`` (Maechler 2012, "Accurately computing
    log(1 - exp(-|a|))"). Each formula sees its own values only, so the gradient is finite."""
    near, none = x > -math.log(2.0), x >= 0
    small, large = torch.where(near & ~none, x, -1.0), torch.where(near, -1.0, x)
    out = torch.where(near, torch.log(-torch.expm1(small)), torch.log1p(-torch.exp(large)))
    return torch.where(none, -math.inf, out)


def _exp(t: Tensor) -> Tensor:
    """``e^t``, along its tangent from where its square would overflow: an infinite slope turns
    the gradient of a term that weighs nothing into NaN, and an optimizer squares gradients."""
    top = 0.5 * math.log(torch.finfo(t.dtype).max)
    return t.clamp(max=top).exp() * (1.0 + (t - top).clamp(min=0.0))


def _gumbel_log_tail(z: Tensor, upper: bool) -> Tensor:
    """``log F(z) = -e^{-z}`` of a standard Gumbel, or ``log(1 - F(z))`` if ``upper``."""
    r = _exp(-z)
    if not upper:
        return -r
    small = r.clamp(torch.finfo(z.dtype).tiny, 1.0)
    return torch.where(z > 0, torch.log(-torch.expm1(-small) / small) - z, _log1mexp(-r))


def _both_tails(q: Tensor, upper: Tensor) -> tuple[Tensor, Tensor]:
    """``log F`` and ``log(1 - F)`` where the mass ``q`` lies below, or above if ``upper``."""
    near, far = q.log(), torch.log1p(-q)
    return torch.where(upper, far, near), torch.where(upper, near, far)


def _box_cox(x: Tensor, k: Tensor, inverse: bool = False) -> Tensor:
    r"""``(e^{kx} - 1) / k``, or its inverse ``log(1 + kx) / k``. Both are ``x`` at ``k = 0``, near
    which these formulas lose their digits and their slopes: there from a series."""
    u = k * x
    near = u.abs() < 0.1
    s = torch.where(near, u, 0.0)
    s = s if inverse else torch.expm1(s)
    square, ratio = (s / (2.0 + s)).square(), 1.0 / 11.0
    for n in (9, 7, 5, 3, 1):
        ratio = 1.0 / n + square * ratio
    ratio = 2.0 * ratio / (2.0 + s)  # log(1 + s) / s
    near = near | (k == 0.0)
    u, k = torch.where(near, 1.0, u), torch.where(near, 1.0, k)
    far = (torch.log1p(u) if inverse else torch.expm1(u)) / k
    return torch.where(near, x * ratio if inverse else x / ratio, far)


class _LowerFactor(torch.autograd.Function):
    """:func:`_lower_factor` with the derivatives of an LQ decomposition (Seeger et al. 2017,
    arXiv:1710.08717). Those of ``torch.linalg.qr`` take ``Q``, one matrix at a time on CUDA;
    these solve with ``L``, in one batch."""

    generate_vmap_rule = True

    @staticmethod
    def forward(root: Tensor) -> Tensor:  # type: ignore[override]
        r = torch.linalg.qr(root.mT, mode="r").R
        sign = torch.where(r.diagonal(dim1=-2, dim2=-1) < 0, -1.0, 1.0).to(r.dtype)
        return (r * sign.unsqueeze(-1)).mT

    @staticmethod
    def setup_context(ctx: Any, inputs: Any, output: Any) -> None:
        ctx.save_for_backward(*inputs, output)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> Tensor:  # type: ignore[override]
        root, lower = ctx.saved_tensors
        m = (lower.mT @ grad.tril()).tril()
        q = solve_triangular(lower, root, upper=False)
        return solve_triangular(lower.mT, (m + m.tril(-1).mT) @ q, upper=True)


def _lower_factor(root: Tensor) -> Tensor:
    """Lower-triangular ``L [..., D, D]`` with ``L L^T = root root^T``, for ``root [..., D, K]``.

    By QR, which never forms ``root root^T`` and so keeps its precision when that is close to
    singular. The diagonal is positive.
    """
    return cast(Tensor, _LowerFactor.apply(root))


def _sum_factor(a: Tensor, b: Tensor) -> Tensor:
    """:func:`_lower_factor` of ``a a^T + b b^T`` for roots ``[*A, D, J]`` and ``[*B, D, K]``."""
    lead = torch.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    return _lower_factor(torch.cat([t.expand(*lead, t.shape[-1]) for t in (a, b)], dim=-1))


def _observed_terms(
    factor: Tensor, resid: Tensor, mask: Tensor, *, precision: bool = False
) -> tuple[Tensor, Tensor]:
    r"""``r_O^T Sigma_OO^{-1} r_O`` and ``log det(Sigma_OO) / 2`` over the observed entries ``O``.

    ``factor [*B, D, D]`` is a ``B`` with ``Sigma = B B^T`` or, with ``precision``, a ``T`` with
    ``Sigma^{-1} = T T^T``. ``mask`` is ``[*B, D]`` (``True`` = observed), ``resid``
    ``[*S, *B, D]``. Both ways take a QR of rows of ``factor``: a Cholesky of ``Sigma_OO`` would
    square its condition number.
    """
    shape = torch.broadcast_shapes(factor.shape, (*mask.shape, 1))
    if precision:
        # The missing residuals that minimize |T^T r|^2 integrate them out. With the missing
        # targets first, the triangle of a QR of T^T ends with a factor of Sigma_OO^{-1}.
        order = mask.long().argsort(dim=-1, stable=True)
        seen, order = mask.gather(-1, order), order.expand(shape[:-1])
        rows = factor.expand(shape).gather(-2, order.unsqueeze(-1).expand(shape))
        root = _lower_factor(rows).mT
        resid = resid.expand(torch.broadcast_shapes(resid.shape, shape[:-1]))
        resid = torch.where(seen, resid.gather(-1, order.expand(resid.shape)), 0.0)
        width = torch.where(seen, root.diagonal(dim1=-2, dim2=-1), 1.0)
        return torch.where(seen, matvec(root, resid), 0.0).square().sum(-1), -width.log().sum(-1)
    # A missing target becomes an independent one of variance 1 without a residual.
    held = mask.to(factor.dtype)
    root = _sum_factor(factor * held.unsqueeze(-1), torch.diag_embed(1.0 - held))
    quad = solve_root(root, torch.where(mask, resid, 0.0)).square().sum(-1)
    return quad, root.diagonal(dim1=-2, dim2=-1).log().sum(-1)


def _low_rank_terms(factor: Tensor, diag: Tensor, resid: Tensor) -> tuple[Tensor, Tensor]:
    r"""``r^T Sigma^{-1} r`` and ``log det(Sigma) / 2`` for ``Sigma = W W^T + diag(d)``.

    ``factor`` is ``W [*B, D, K]``, ``diag`` ``[*B, D]`` and ``resid`` ``[*S, *B, D]``. The first
    is the least squares ``min_z |z|^2 + |d^{-1/2} (r - W z)|^2``, by a QR of ``[I; d^{-1/2} W]``.
    The Woodbury identity subtracts two large numbers instead.
    """
    std = diag.sqrt()
    rows, resid = factor / std.unsqueeze(-1), resid / std
    single = resid.dim() < rows.dim()  # one r for each W: a last column of the design
    if single:
        rows = torch.cat([rows, resid.unsqueeze(-1).expand(*rows.shape[:-1], 1)], dim=-1)
    k = rows.shape[-1]
    eye = torch.eye(k, dtype=rows.dtype, device=rows.device).expand(*rows.shape[:-2], k, k)
    rows = torch.cat([eye, rows.mT], dim=-1)
    root = _lower_factor(rows)
    width = root.diagonal(dim1=-2, dim2=-1)
    if single:  # the distance of that column from the others, which its own 1 keeps above 0
        quad, width = width[..., -1].square() - 1.0, width[..., :-1]
    else:  # twice, as q is orthogonal to a few digits only
        q = solve_triangular(root, rows, upper=False).mT
        quad = project_out(q, project_out(q, F.pad(resid, (k, 0)))).square().sum(-1)
    return quad, width.log().sum(-1) + std.log().sum(-1)


_LOG_2PI = math.log(2.0 * math.pi)


def _stirling_error(x: Tensor) -> Tensor:
    r"""``log Γ(x) − (x − 1/2) log x + x − log(2π)/2`` for ``x > 0``: about ``1 / (12 x)``."""
    large = x > 15.0
    s, inv = torch.where(large, 1.0, x), 1.0 / torch.where(large, x, 15.0)
    z = inv * inv
    series = inv * (1 / 12 - z * (1 / 360 - z * (1 / 1260 - z * (1 / 1680 - z / 1188))))
    direct = torch.lgamma(s) - (s - 0.5) * s.log() + s - 0.5 * _LOG_2PI
    return torch.where(large, series, direct)


def _lgamma_ratio(x: Tensor, a: Tensor | float) -> Tensor:
    r"""``log Γ(x + a) − log Γ(x) − a log x`` for finite ``x > 0``, ``a ≥ 0``.

    It tends to 0 as ``x → ∞``. The difference of the two ``lgamma`` has an error of
    ``eps * x log x``; here nothing larger than ``a`` cancels.
    """
    errors = _stirling_error(x + a) - _stirling_error(x)
    return (x + a - 0.5) * torch.log1p(a / x) - a + errors


def _compact(t: Tensor) -> Tensor:
    """View of ``t`` with every broadcast (stride-0) dimension reduced to size 1.

    Functions of ``df`` alone (the ``lgamma`` normaliser) are then evaluated once
    per distinct value instead of once per row and component; the result
    broadcasts back (and autograd sums its gradient over the broadcast, exactly
    as through the original ``expand``).
    """
    for i, (stride, size) in enumerate(zip(t.stride(), t.shape, strict=True)):
        if stride == 0 and size > 1:
            t = t.narrow(i, 0, 1)
    return t


def _t_log_density(quad: Tensor, half_log_det: Tensor, df: Tensor, dim: Tensor) -> Tensor:
    r"""Log density of a ``dim``-variate ``t_df`` from its Mahalanobis term.

    .. math::

        \log t_\nu = \log\Gamma(\tfrac{\nu+d}{2}) - \log\Gamma(\tfrac\nu2)
        - \tfrac d2\log(\nu\pi) - \tfrac12\log|\Sigma|
        - \tfrac{\nu+d}{2}\log\!\left(1 + \frac{q}{\nu}\right),

    evaluated in float64 (it is ``O(rows x K)``) and returned in ``quad``'s dtype;
    ``df = inf`` gives the Gaussian exactly, and the infinite branch never
    receives a NaN gradient. ``dim = 0`` gives 0 (no observation).
    """
    out_dtype = torch.promote_types(quad.dtype, half_log_det.dtype)
    work = work_dtype(quad.device)
    q = quad.to(work)
    # The normaliser depends on (df, dim) only: evaluate it on their compact views.
    nu_c = _compact(df).to(work)
    d_c = _compact(dim).to(work)
    inf_c = torch.isinf(nu_c)
    norm = _lgamma_ratio(0.5 * torch.where(inf_c, torch.ones_like(nu_c), nu_c), 0.5 * d_c)
    nu = df.to(work)
    d = dim.to(work)
    inf = torch.isinf(nu)
    nu_s = torch.where(inf, torch.ones_like(nu), nu)
    half_d = 0.5 * d
    finite = norm - 0.5 * (nu_s + d) * torch.log1p(q / nu_s)
    gauss = -0.5 * q
    core = torch.where(inf, gauss, finite) - half_d * _LOG_2PI
    return core.to(out_dtype) - half_log_det.to(out_dtype)


def _nodes_at_once(t: Tensor) -> int:
    """How many nodes of a quadrature to take in one call, for values of the size of ``t``: what
    fits in the cache of a CPU, or a small part of the memory of an accelerator."""
    return max(1, (1 << (14 if t.device.type == "cpu" else 23)) // max(1, t.numel()))


class _WithSlopes(torch.autograd.Function):
    """:func:`_entrywise`."""

    @staticmethod
    def forward(ctx: Any, fn: Callable[..., tuple[Tensor, ...]], *args: Tensor) -> Tensor:  # type: ignore[override]
        value, *slopes = fn(*args)
        ctx.fn = fn
        ctx.save_for_backward(*args, *slopes)
        return value

    @staticmethod
    def backward(ctx: Any, *grads: Any) -> Any:
        both, needed = ctx.saved_tensors, ctx.needs_input_grad[1:]
        args, slopes = both[: len(needed)], both[len(needed) :]
        if torch.is_grad_enabled():  # the slopes with a graph, for a second derivative
            slopes = ctx.fn(*args)[1:]
        pairs = zip(slopes, needed, strict=True)
        return None, *(grads[0] * slope if need else None for slope, need in pairs)


def _entrywise(fn: Callable[..., tuple[Tensor, ...]], *args: Tensor) -> Tensor:
    """The first result of ``fn(*args)``, for tensors of one shape and entry by entry. With
    ``slopes=True`` the others are its slopes along ``args``, which a graph keeps in place of all
    that ``fn`` computes at the nodes of an integral: hundreds of numbers for each entry."""
    transformed = traced() or torch._C._functorch.get_interpreter_stack()
    if transformed or not (torch.is_grad_enabled() and any(t.requires_grad for t in args)):
        return fn(*args)[0]
    return cast(Tensor, _WithSlopes.apply(partial(fn, slopes=True), *args))


def _beta_series(
    a: Tensor, b: Tensor, x: Tensor, y: Tensor, *, dtype: torch.dtype, slopes: bool = False
) -> tuple[Tensor, ...]:
    r"""``I_x(a, b)`` over ``x^a y^b / (a B(a, b))``, where ``y = 1 - x`` and
    ``x <= (a + 1) / (a + b + 2)``, for a result in ``dtype``.

    One step of the recurrence in ``a`` (DLMF 8.17.20), then an integral over the distance
    :math:`v` to ``x`` in log odds:

    .. math::

        1 + (a + b)\, x \int_0^\infty e^{-(a + 1) v}
        \left(1 - x + x e^{-v}\right)^{-(a + b + 1)} \mathrm d v .

    The integrand decreases, and its logarithm is concave. Cut where it is ``exp(-36)`` and
    spaced as by Takahasi and Mori (1974, https://doi.org/10.2977/prims/1195192451), 64 nodes
    leave a relative error of 1e-13; rounding adds about 1e-15 ``sqrt(a + b)`` when both are
    large. For single precision, 24 nodes and a cut at ``exp(-19)`` leave 3e-8. No value decides
    what is computed next, so an accelerator never waits, and ``vmap`` and ``torch.compile`` can
    trace it. With ``slopes``, also the derivatives along ``a``, ``b``, ``x`` and ``y``, from the
    same nodes.
    """
    m, first, last, drop = 24, -2.8, 0.45, 19.0
    if dtype == torch.float64:
        m, first, last, drop = 64, -3.4, 0.57, 36.0
    n = a + b + 1.0
    # With w = v or -v, one integrand in two forms: the one with the smaller exponent c.
    swap = a + 1.0 > b
    c, p, q = torch.where(swap, b, a + 1.0), torch.where(swap, y, x), torch.where(swap, x, y)

    def log_integrand(w: Tensor) -> Tensor:
        return c * w - n * torch.log1p(p * torch.expm1(w))

    with torch.no_grad():
        end = torch.where(swap, 1.0, -1.0) * (drop - n * y.log()) / (a + 1.0)  # beyond the cut
        for _ in range(4):  # Newton's method for log(-log_integrand) as a function of log(w)
            value = log_integrand(end)
            slope = c - n * p / (p + q * (-end).exp())
            end = end * (-drop / value) ** (value / (end * slope))
        s = torch.linspace(first, last, m, device=x.device, dtype=x.dtype)
        nodes = (s - (-s).exp()).exp().reshape((-1,) + (1,) * x.dim())  # between 0 and 1
        weights = (s[1] - s[0]) * (1.0 + (-s).exp()).reshape(nodes.shape) * nodes
    size = _nodes_at_once(x)
    total = by_c = by_n = by_p = torch.zeros_like(x)
    for v, h in zip(nodes.split(size), weights.split(size), strict=True):
        w = v * end
        grown = torch.expm1(w)
        log = torch.log1p(p * grown)
        each = h * (c * w - n * log).exp()
        total = total + each.sum(0)
        if slopes:
            by_c = by_c + (each * w).sum(0)
            by_n = by_n - (each * log).sum(0)
            by_p = by_p - (each * n * grown / (1.0 + p * grown)).sum(0)
    end, both = end.abs(), a + b
    value = 1.0 + both * x * end * total
    if not slopes:
        return (value,)
    common = total + both * by_n
    along_a, along_x = torch.where(swap, 0.0, by_c), torch.where(swap, 0.0, by_p)
    return (
        value,
        x * end * (common + both * along_a),
        x * end * (common + both * (by_c - along_a)),
        both * end * (total + x * along_x),
        both * end * x * (by_p - along_x),
    )


def _student_t_log_cdf_vec(x: Tensor, df: Tensor) -> Tensor:
    """Log CDF of Student-t with elementwise dof ``df`` (tensor-valued).

    Two branches of the regularised incomplete beta, each on its convergent side, computed in
    float64 and returned in the dtype of ``x``. With ``h = df / 2`` and ``u = x^2 / (df + x^2)``:

    * centre: ``T(x) = 1/2 + 1/2 sign(x) I_u(1/2, h)``. The prefactor
      ``sign(x) u^{1/2} = x / sqrt(df + x^2)`` is written without ``|x|`` or
      ``log u``, so the value and its gradient are smooth through ``x = 0``
      (``dT/dx = t_df(0)`` there).
    * tails: ``T(x) = 1/2 I_{1-u}(h, 1/2)`` for ``x < 0`` (and
      ``1 -`` that for ``x > 0``), evaluated in log space.

    The tail form alone would have a zero gradient at ``x = 0``, where
    ``d/dx [df/(df+x^2)] = 0``, and a skew-t could not learn its ``alpha`` from 0.
    """
    dtype, work = x.dtype, work_dtype(x.device)
    big = 0.01 * torch.finfo(work).max ** 0.5  # finite squares, also at infinity
    z, nu = x.to(work).clamp(-big, big), df.to(work)
    h, z2 = 0.5 * nu, z * z
    total = nu + z2
    u, one_minus_u = z2 / total, nu / total
    central = u < 1.5 / (h + 2.5)
    a, b = torch.where(central, 0.5, h), torch.where(central, h, 0.5)
    lower, upper = torch.where(central, u, one_minus_u), torch.where(central, one_minus_u, u)
    series = _entrywise(partial(_beta_series, dtype=dtype), a, b, lower, upper)
    # log((1 - u)^h / (a B(1/2, h))), where B(1/2, h) = Gamma(h) sqrt(pi) / Gamma(h + 1/2)
    log_beta = 0.5 * (math.log(math.pi) - h.log()) - _lgamma_ratio(h, 0.5)
    log_factor = -h * torch.log1p(z2 / nu) - a.log() - log_beta

    # Values of the other branch are replaced, so that no inf or NaN reaches the backward pass.
    centre = torch.where(central, z / total.sqrt() * log_factor.exp() * series, 0.0)
    log_central = torch.log1p(centre) - math.log(2.0)
    log_u = torch.where(central, 1.0, u).log()
    half_log = log_factor + 0.5 * log_u + series.log() - math.log(2.0)
    above = torch.log1p(-torch.where(z > 0.0, half_log, -1.0).exp())
    log_tail = torch.where(z > 0.0, above, half_log)
    out = torch.where(central, log_central, log_tail).to(dtype)
    return torch.where(x.isinf(), (x > 0.0).to(dtype).log(), out)


def _reg_inc_beta(
    a: Tensor, b: Tensor, x: Tensor, y: Tensor, upper: bool = False, log: bool = False
) -> Tensor:
    """Regularized incomplete beta ``I_x(a, b)``, elementwise, with ``y = 1 - x``; by
    ``I_x(a, b) = 1 - I_y(b, a)`` for large ``x``. ``1 - I_x(a, b)`` if ``upper``, without a
    rounding error in either tail; ``log`` for its logarithm.

    Computed in float64: in single precision the gradients overflow for ``x`` close to 1.
    """
    a, b, x, y = torch.broadcast_tensors(a, b, x, y)
    dtype, work = x.dtype, work_dtype(x.device)
    a, b, x, y = (t.to(work) for t in (a, b, x, y))
    far = y < (b + 1.0) / (a + b + 2.0)  # x > (a + 1) / (a + b + 2), which rounds to 1 for large a
    a, b = torch.where(far, b, a), torch.where(far, a, b)
    x, y = torch.where(far, y, x), torch.where(far, x, y)
    empty, x = x <= 0.0, x.clamp_min(torch.finfo(work).tiny)
    # log(x^a y^b / (a B(a, b))) from the distance of x to a / (a + b): with Stirling's formula
    # for B, nothing large is left to cancel.
    gap = b * x - a * y
    log_x = torch.where(  # log(x (a + b) / a)
        gap > -0.5 * a, (gap / a).clamp_min(-0.5).log1p(), (x * (a + b) / a).log()
    )
    log_near = (
        a * log_x
        + b * torch.log1p(-gap / b)
        + 0.5 * ((b / (a * (a + b))).log() - _LOG_2PI)
        + (_stirling_error(a + b) - _stirling_error(a) - _stirling_error(b))
        + _entrywise(partial(_beta_series, dtype=dtype), a, b, x, y).log()
    ).masked_fill(empty, -math.inf)
    near = log_near.exp()
    if log:
        return torch.where(far == upper, log_near, torch.log1p(-near)).to(dtype)
    return torch.where(far == upper, near, 1.0 - near).to(dtype)


def _reg_inc_gamma(
    a: Tensor, x: Tensor, upper: bool = False, log: bool = False, *, shape_gradient: bool = False
) -> Tensor:
    r"""Regularized incomplete gamma ``P(a, x)``, or ``1 - P(a, x)`` if ``upper``, or its logarithm.

    torch has no derivative in ``a``. With ``shape_gradient`` it is the one of a gamma draw at a
    fixed level, :math:`\partial_a P = -p(x)\, \partial_a x`, to first order.
    """
    dtype, device = torch.promote_types(a.dtype, x.dtype), x.device
    a, x = to_f64(a), to_f64(x) + torch.finfo(torch.float64).tiny  # its slope at 0 is NaN
    p = (torch.special.gammaincc if upper else torch.special.gammainc)(a.detach(), x)
    if shape_gradient:
        with torch.no_grad():
            at, y = torch.broadcast_tensors(a, x)
            slope = torch._standard_gamma_grad(at, y)
            slope = slope * ((at - 1.0) * y.log() - y - torch.lgamma(at)).exp()
        p = p + (slope if upper else -slope) * (a - a.detach())
    return _tail(p, log, dtype).to(device)


def _tail(p: Tensor, log: bool, dtype: torch.dtype) -> Tensor:
    p = p + (p.clamp(0.0, 1.0) - p).detach()  # rounding: the slope stays
    # The logarithm has no slope where p is 0.
    return (p.clamp_min(2.0 * torch.finfo(p.dtype).tiny).log() if log else p).to(dtype)
