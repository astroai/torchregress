"""Numerical helpers shared by the whole library (private)."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import partial
from typing import Any, TypeVar, cast

import numpy as np
import torch
import torch.utils._pytree as _pytree
from torch import Tensor

_F = TypeVar("_F", bound=Callable[..., Any])
_T = TypeVar("_T")

#: ``MAD_TO_SIGMA * MAD`` estimates the standard deviation of a normal sample: 1 / Phi^-1(3/4).
MAD_TO_SIGMA = 1.482602218505602

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def traced() -> bool:
    """Whether ``torch.func.vmap``, ``torch.compile``, ``torch.export`` or the capture of a CUDA
    graph runs the code: none can branch on the value of a tensor. Checks on values are skipped
    then; those on shapes and options always run."""
    if torch.compiler.is_compiling():
        return True
    if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
        return True
    transforms = torch._C._functorch.get_interpreter_stack() or ()
    return any(t.key() == torch._C._functorch.TransformType.Vmap for t in transforms)


# ---------------------------------------------------------------------------
# Precision
# ---------------------------------------------------------------------------


_HALF = (torch.float16, torch.bfloat16)


def _tensors(value: Any) -> list[Tensor]:
    return [t for t in _pytree.tree_leaves(value) if isinstance(t, Tensor)]


def not_half(value: _T) -> _T:
    """``value``, a tensor, a distribution or any nesting of them, with the tensors of half
    precision in float32: a sum over many rows overflows or stalls in half precision."""
    if not any(t.dtype in _HALF for t in _tensors(value)):
        return value
    from ..distributions.pytree import tree_map  # the package imports this module

    return tree_map(lambda t: t.float() if isinstance(t, Tensor) and t.dtype in _HALF else t, value)


def full_precision(fn: _F) -> _F:
    """``fn`` with its arguments of half precision in float32, and outside of autocast.

    In half precision a matrix product loses digits, and the square of 1e-4 is 0.
    """

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        args, kwargs = not_half((args, kwargs))
        tensors = _tensors((args, kwargs))
        kind = tensors[0].device.type if tensors else "meta"
        if kind == "meta" or not torch.is_autocast_enabled(kind):
            return fn(*args, **kwargs)
        with torch.autocast(kind, enabled=False):
            return fn(*args, **kwargs)

    return cast(_F, run)


def own_gradients(fn: _F) -> _F:
    """Decorate a function that computes gradients of its own. It does so under ``torch.no_grad``
    and ``torch.inference_mode`` too, and does not see those behind its data: a model with the
    features of a network would keep the graph of that network."""

    def own(value: Any) -> Any:
        if not isinstance(value, Tensor):
            return value
        return value.clone() if value.is_inference() else value.detach()

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        with torch.inference_mode(False), torch.enable_grad():
            args, kwargs = _pytree.tree_map(own, (args, kwargs))
            return fn(*args, **kwargs)

    return cast(_F, run)


def learns(fit: _F) -> _F:
    """Decorate a ``fit``, with :func:`own_gradients` and in :func:`full_precision`."""
    return own_gradients(full_precision(fit))


def work_dtype(device: torch.device) -> torch.dtype:
    """float64, or float32 on MPS, which has no float64."""
    return torch.float32 if device.type == "mps" else torch.float64


def _numbers(data: Any) -> np.ndarray:
    """``data`` as an array that torch reads as it is meant.

    Missing values become NaN: those under the mask of a masked array, ``None`` and ``pandas.NA``.
    Columns of numbers beside columns of booleans, which are objects to NumPy, become numbers in
    double precision, and the byte order of a FITS table that of the machine. A read-only array is
    copied, so the tensor never aliases memory torch may not write to, and a column-major one
    (what a polars frame gives) is copied to row-major, so the same numbers give the same fit to
    the last bit whatever container they came in.
    """
    if isinstance(data, np.ma.MaskedArray) and np.ma.is_masked(data):
        data = (data if data.dtype.kind == "f" else data.astype(np.float64)).filled(np.nan)
    array = np.asarray(data)
    if array.dtype.kind == "O" and type(data).__module__.startswith("pandas"):
        array = data.to_numpy(object, na_value=np.nan)  # NumPy has no number for pandas.NA
    if array.dtype.kind == "O" or array.dtype == np.longdouble:
        array = array.astype(np.float64)
    if array.dtype.kind not in "biufc":
        text = array.dtype.kind in "SU"
        hint = " (np.unique(labels, return_inverse=True) numbers them)" if text else ""
        raise TypeError(
            f"expected numbers, got an array of {'strings' if text else array.dtype}{hint}"
        )
    if not array.dtype.isnative:
        array = array.astype(array.dtype.newbyteorder("="))
    if array.flags.writeable and array.flags.c_contiguous:
        return array
    return np.array(array, order="C")


def to_tensor(
    data: Any, dtype: torch.dtype | None = None, device: torch.device | None = None
) -> Tensor:
    """``data`` as a tensor, of ``dtype`` and on ``device`` if given: a tensor, or anything that
    NumPy reads, with Python's floats in double precision as there.

    An object that converts to an array (a pandas or polars frame or series, an xarray array) goes
    through :func:`_numbers`, and so does an array. A list of tensors or of arrays is stacked, as
    NumPy does.
    """
    if isinstance(data, (list, tuple)):
        if data and hasattr(data[0], "__array__") and not isinstance(data[0], np.generic):
            data = torch.stack([to_tensor(t) for t in data])
    elif isinstance(data, np.ndarray):
        data = data if torch.compiler.is_compiling() else _numbers(data)  # it knows no flags
    elif not isinstance(data, (Tensor, int, float)) and hasattr(data, "__array__"):
        data = _numbers(data)
    try:
        out = torch.as_tensor(data, dtype=dtype)
    except (TypeError, ValueError, RuntimeError):
        if not isinstance(data, (list, tuple)):
            raise
        out = torch.as_tensor(data := _numbers(data), dtype=dtype)  # with None, or of strings
    if dtype is None and out.is_floating_point() and isinstance(data, (list, tuple, float)):
        out = torch.as_tensor(data, dtype=torch.float64)
    if device is None or out.device == device:
        return out
    single = dtype is None and out.dtype == torch.float64
    return out.to(device, work_dtype(device) if single else None)


def as_float(x: Any) -> Tensor:
    """``x`` as a floating tensor: integers in double precision, half precision in single."""
    t = to_tensor(x)
    return not_half(t) if t.is_floating_point() else t.to(work_dtype(t.device))


def read(value: Any) -> Any:
    """``value`` as a tensor if it is an array, a frame, a series or a list; anything else (a
    distribution, a number, ``None``) as it is."""
    if isinstance(value, Tensor) or not (
        isinstance(value, (list, tuple)) or (hasattr(value, "__array__") and value.shape != ())
    ):
        return value
    return to_tensor(value)


def as_like(value: Any, like: Tensor) -> Tensor:
    """``value`` in the dtype and on the device of ``like``. A number is written there: a copy from
    the host waits until a GPU has done all its work, and cannot be captured as a CUDA graph."""
    if isinstance(value, (int, float)):
        return torch.full((), value, dtype=like.dtype, device=like.device)
    return to_tensor(value, like.dtype, like.device)


def to_f64(x: Any) -> Tensor:
    """``x``, a tensor or an array-like, in float64: on its device, or on the CPU for MPS.

    Moved first, then cast: a single ``.to(device="cpu", dtype=torch.float64)`` of a
    strided MPS view returns wrong values (zeros for ``diagonal()``) on torch 2.14.
    """
    if not isinstance(x, Tensor):
        return to_tensor(x, torch.float64)
    return (x.cpu() if x.device.type == "mps" else x).to(torch.float64)


def units_of(
    x: Tensor, observed: Tensor | None = None, *, still: float = 1.0
) -> tuple[Tensor, Tensor]:
    """Mean and standard deviation of each column of ``x [n, ...]``, of its ``observed`` entries.

    A column that varies by no more than rounding has ``still`` times its size as its unit (of 1
    if it is zero). There is no other floor: a flux of 1e-17 varies as much as a mass of 1e11.
    """
    if observed is None:
        loc, correction = x.mean(0), min(1, len(x) - 1)
        spread = x.std(0, correction=correction)
    else:  # a missing entry at the mean adds nothing
        count = observed.sum(0).to(x)
        loc = torch.where(observed, x, 0.0).sum(0) / count
        x = torch.where(observed, x, loc)
        spread = x.std(0) * ((len(x) - 1) / (count - 1)).sqrt()
    size = x.abs().amax(0)
    varies = spread > torch.finfo(x.dtype).eps * size
    return loc, torch.where(varies, spread, still * torch.where(size > 0, size, 1.0))


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

_BLOCK = 1 << 22


def row_blocks(n: int, size: int) -> list[slice]:
    """Slices of ``n`` rows, for work that holds ``size`` numbers for each row: about four million
    in one block, and one empty block for no rows."""
    step = max(1, _BLOCK // max(1, size))
    return [slice(i, min(i + step, n)) for i in range(0, max(n, 1), step)]


def draws_first(t: Tensor, batch: tuple[int, ...]) -> Tensor:
    """``t [*S, *batch]`` with one axis of draws, ``[M, *batch]``. ``reshape`` cannot tell ``M`` for
    a batch without rows."""
    return t.reshape(t.shape[: t.dim() - len(batch)].numel(), *batch)


@full_precision
def _by_row(fn: Callable[[Tensor, Tensor], Tensor], a: Tensor, x: Tensor) -> Tensor:
    """``fn(a, x)`` for ``a [*B, D, K]`` and ``x [*S, *B, D]``, the draws ``S`` of a row as the
    columns of one matrix. Draw by draw, ``a @ x.unsqueeze(-1)`` copies ``a`` for each of them."""
    shape = torch.broadcast_shapes(a.shape[:-1], x.shape)
    split = len(shape) - a.dim() + 1
    rows = shape[split:]  # [*B, D]
    columns = x.expand(shape).reshape(math.prod(shape[:split]), *rows).movedim(0, -1)
    return fn(a.expand(*rows, a.shape[-1]), columns).movedim(-1, 0).reshape(shape)


def matvec(a: Tensor, x: Tensor) -> Tensor:
    """``a x`` for matrices ``a [*B, D, D]`` and draws ``x [*S, *B, D]``."""
    return _by_row(torch.matmul, a, x)


def solve_root(root: Tensor, x: Tensor, *, upper: bool = False) -> Tensor:
    """``root^-1 x`` for triangles ``root [*B, D, D]`` and draws ``x [*S, *B, D]``."""
    return _by_row(partial(torch.linalg.solve_triangular, upper=upper), root, x)


def project_out(q: Tensor, x: Tensor) -> Tensor:
    """``x - q q^T x`` for orthonormal columns ``q [*B, D, K]`` and draws ``x [*S, *B, D]``."""
    return _by_row(lambda q, x: x - q @ (q.mT @ x), q, x)


def nearest_rows(x: Tensor, among: Tensor, k: int, *, skip_self: bool = False) -> Tensor:
    """Indices ``[n, k]`` of the ``k`` rows of ``among`` nearest to each row of ``x``. With
    ``skip_self``, ``x`` is ``among``, and no row is its own neighbour."""
    parts = []
    for rows in row_blocks(len(x), len(among)):
        distance = torch.cdist(x[rows], among)
        if skip_self:
            distance.diagonal(rows.start).fill_(torch.inf)
        parts.append(distance.topk(k, dim=1, largest=False).indices)
    return torch.cat(parts)


# ---------------------------------------------------------------------------
# Random numbers
# ---------------------------------------------------------------------------


@contextmanager
def seeded(seed: int | None) -> Generator[None]:
    """Run a block with the generators of every device seeded by ``seed`` (``None``: as they are),
    and give the caller's random state back after.

    ``torch.compile`` cannot save that state: there the block draws from the caller's generators.
    """
    if torch.compiler.is_compiling():
        yield
        return
    with torch.random.fork_rng(range(torch.accelerator.device_count())):
        if seed is not None:
            torch.manual_seed(seed)
        yield


# ---------------------------------------------------------------------------
# Standard normal
# ---------------------------------------------------------------------------


def normal_cdf(z: Tensor) -> Tensor:
    """Standard normal CDF ``Phi(z) = 0.5 * erfc(-z / sqrt(2))``.

    The ``erfc`` form keeps full relative precision in the lower tail (``0.5 * (1 +
    erf(z / sqrt(2)))`` cancels to 0 for ``z < -8`` in float64).
    """
    return 0.5 * torch.erfc(-z * _INV_SQRT2)


def _on_cpu_for_mps(fn: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    """``fn(x)`` for an operator that torch lacks on Apple GPUs. Gradients pass the moves."""
    return fn(x.cpu()).to(x.device) if x.device.type == "mps" else fn(x)


def normal_icdf(u: Tensor) -> Tensor:
    """Standard normal quantile ``Phi^{-1}(u)``, on every device."""
    return _on_cpu_for_mps(torch.special.ndtri, u)


def normal_log_cdf(z: Tensor) -> Tensor:
    r""":math:`\log \Phi(z)`, on every device, with a slope that is exact in the lower tail.

    That of ``torch.special.log_ndtr`` cancels there: in single precision it is wrong by 4 % at
    ``z = -1000``, by a factor of 6 at ``-10_000``, and 0 beyond. Here both formulas see their
    own values only, and an infinite score has no slope.
    """
    below, none = z < 0, z == -math.inf
    low, high = torch.where(below & ~none, z, -1.0), torch.where(below, 1.0, z)
    left = torch.log(0.5 * torch.special.erfcx(-low * _INV_SQRT2)) - 0.5 * low.square()
    right = torch.log1p(-0.5 * torch.erfc(high * _INV_SQRT2))
    return torch.where(none, -math.inf, torch.where(below, left, right))


def mills_ratio(z: Tensor) -> Tensor:
    r"""``Phi(z) / phi(z)`` as :math:`\sqrt{\pi/2}\, \mathrm{erfcx}(-z / \sqrt 2)`, which
    neither underflows nor cancels for ``z < 0``."""
    return math.sqrt(math.pi / 2.0) * torch.special.erfcx(-z * _INV_SQRT2)


# ---------------------------------------------------------------------------
# Scalars and samples
# ---------------------------------------------------------------------------


def lbfgs(loss: Callable[[Tensor], Tensor], start: Tensor, **options: Any) -> Tensor:
    """The minimum of ``loss`` that :class:`torch.optim.LBFGS` reaches from ``start``.

    A point where the loss or its slope is not finite counts as very high, so that the line
    search turns back there. By itself it only makes such a step longer, until it overflows.
    """
    theta = start.detach().clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([theta], line_search_fn="strong_wolfe", **options)
    high = []

    def closure() -> Tensor:
        value = loss(theta)
        (slope,) = torch.autograd.grad(value, [theta])
        value = value.detach()
        if not high:
            high.append(1e6 * (1.0 + value.abs()))
        fine = value.isfinite() & slope.isfinite().all()
        theta.grad = torch.where(fine, slope, 0.0)
        return torch.where(fine, value, high[0])

    with torch.enable_grad():
        optimizer.step(closure)  # type: ignore[no-untyped-call]
    return theta.detach()


def inverse_softplus(x: Tensor) -> Tensor:
    """Inverse of ``softplus`` for ``x > 0``: ``log(expm1(x)) = x + log(-expm1(-x))``.

    The second form never overflows (``expm1(x)`` is ``inf`` for ``x > ~88`` in
    float32).
    """
    return x + torch.log(-torch.expm1(-x))


def pinball(y_pred: Tensor, target: Tensor, level: float | Tensor) -> Tensor:
    r"""Pinball loss :math:`\max\{\tau r, (\tau - 1) r\}` with :math:`r = y - q`.

    The arguments broadcast, so quantiles ``[..., Q]`` take targets ``[..., 1]`` and
    levels ``[Q]``.
    """
    tau = as_like(level, y_pred)
    residual = target - y_pred
    return torch.maximum(tau * residual, (tau - 1.0) * residual)


def clip(
    x: Tensor, low: float | Tensor | None = None, high: float | Tensor | None = None
) -> Tensor:
    """``x`` between ``low`` and ``high``. At a limit the slope is that of ``x`` alone; that of
    ``x.clamp`` is 1, 1/2 or 0 there, depending on the version of PyTorch."""
    if low is not None:
        x = torch.where(x < low, low, x)
    return x if high is None else torch.where(x > high, high, x)


def between(a: Tensor, b: Tensor, share: Tensor) -> Tensor:
    """``a + share * (b - a)``; from an infinite ``a`` on the values are infinite up to ``b``."""
    far = a.isinf()
    step = torch.where(far | (share == 0.0), 0.0, b - a)
    return torch.where(far & (share == 1.0), b, a + share * step)


def interp(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    """``numpy.interp``: the piecewise linear function through the points ``(xp, fp)`` at ``x``,
    constant beyond both ends. ``xp`` is sorted (values may repeat) and either ``[K]``, for ``x``
    of any shape, or ``[n, K]`` for ``x [n, M]``."""
    right = torch.searchsorted(xp.contiguous(), x.detach().contiguous())
    right = right.clamp(1, xp.shape[-1] - 1)

    def take(values: Tensor, index: Tensor) -> Tensor:
        return values[index] if values.dim() == 1 else values.gather(-1, index)

    x0, x1, y0, y1 = (take(v, i) for v in (xp, fp) for i in (right - 1, right))
    share = (x - x0) / (x1 - x0).clamp_min(torch.finfo(xp.dtype).tiny)
    return between(y0, y1, clip(torch.where(x <= x0, 0.0, share), high=1.0))


def median(
    values: Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    mask: Tensor | None = None,
) -> Tensor:
    """Median that averages the two middle values of an even count, as NumPy does
    (``torch.median`` returns the lower one). NaN for no values; ``dim=None`` takes them all.
    ``mask`` is ``True`` for the values to use."""
    if values.ndim == 0:
        return values.clone()
    if dim is None:
        values, dim, keepdim = values.reshape(-1), 0, False
        mask = None if mask is None else mask.reshape(-1)
    n = values.shape[dim]
    if n == 0:
        return values.sum(dim, keepdim=keepdim) + math.nan
    if mask is not None:  # the masked values sort last
        ordered = torch.where(mask, values, math.nan).sort(dim=dim).values
        count = mask.sum(dim, keepdim=True)
        low, high = ((count - 1) // 2).clamp_min(0), (count // 2).clamp_max(n - 1)
        middle = 0.5 * (ordered.gather(dim, low) + ordered.gather(dim, high))
    else:
        ordered = torch.sort(values, dim=dim).values
        middle = 0.5 * (ordered.narrow(dim, (n - 1) // 2, 1) + ordered.narrow(dim, n // 2, 1))
    return middle if keepdim else middle.squeeze(dim)


# ---------------------------------------------------------------------------
# Covariance matrices
# ---------------------------------------------------------------------------


def safe_cholesky(cov: Tensor, max_rel_jitter: float = 1e-2) -> Tensor:
    """Cholesky factor of ``cov [..., d, d]``, adding diagonal jitter to rows that fail.

    Rows that factorise are untouched.  For the others, a jitter of
    ``16 eps``, then ten times more at each retry (relative to the row's mean
    diagonal), is added until they factorise; past ``max_rel_jitter`` a
    ``ValueError`` is raised.  Differentiable (the jitter is a constant).
    """
    if traced():  # cannot retry by value: a failure raises there
        return torch.linalg.cholesky(cov)
    chol, info = torch.linalg.cholesky_ex(cov)
    failed = info != 0
    if not bool(failed.any()):
        return chol
    d = cov.shape[-1]
    eye = torch.eye(d, dtype=cov.dtype, device=cov.device)
    scale = cov.detach().diagonal(dim1=-2, dim2=-1).abs().mean(-1)
    scale = scale.clamp_min(torch.finfo(cov.dtype).tiny)
    rel = 16.0 * torch.finfo(cov.dtype).eps
    while bool(failed.any()):
        if rel > max_rel_jitter:
            raise ValueError("covariance is not positive definite even with diagonal jitter")
        jitter = (rel * scale * failed.to(cov.dtype))[..., None, None] * eye
        chol, info = torch.linalg.cholesky_ex(cov + jitter)
        failed = info != 0
        rel *= 10.0
    return chol
