"""Calibration-row fingerprints for post-hoc objects (private).

Every post-hoc object (calibrator, conformal predictor) keeps the keys of the rows it was
fitted on, and the predictions it returns carry the keys of every object upstream of them.
A conformal fit refuses rows that an upstream object was fitted on, because reusing them voids
its finite-sample guarantee.

A row's key mixes a hash of the row's base prediction (the prediction that entered the
first post-hoc object of the chain) with a hash of its target, so the same rows give the
same keys at every step of a chain. Explicit ``rows=`` ids, when both fits were given some,
are compared instead: rows with equal predictions and targets (a tree and counts, say) may
well be different ones. Keys are 64-bit; two different rows collide with probability about
``2**-63``. Values are compared in single precision, so a step that passes the same targets
as float64 and another as float32 sees the same rows.

What carries the keys is an attribute of the returned prediction.
:func:`torchregress.distributions.tree_map` carries it, mapping the base prediction and
the per-row call arguments as it maps the prediction (rows selected, moved or cast).
Other functions that build a new distribution from it (torch's pytree functions, the
operators, ``to_table``) drop it, and the check then sees no upstream fit.

The prediction also carries the chain of steps that made it from its base: each fitted
object, how it was fitted (:class:`FitRecord`, kept by :func:`records_fit`) and the
per-row arguments of the call. A conformal fit with ``folds=`` refits copies of those steps
on folds of its rows (``torchregress.conformal._crossfit``).
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar, cast

import torch
import torch.utils._pytree as _pytree
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Distribution

from .utils.numerics import full_precision, read, seeded, to_tensor

__all__ = [
    "FitRecord",
    "Provenance",
    "Step",
    "carry_provenance",
    "check_fresh",
    "forget_fit",
    "mark",
    "not_fitted",
    "provenance",
    "records_fit",
    "row_keys",
]

Prediction = Distribution | Tensor
_Out = TypeVar("_Out", Distribution, Tensor)
_F = TypeVar("_F", bound=Callable[..., Any])

_MAX_COLUMNS = 256  # values of one tensor of a prediction that enter the key of a row
_ATTR = "_torchregress_provenance"
_FIT = "_torchregress_fit"
_MASK64 = (1 << 64) - 1


class _Shared:
    """Immutable records are shared, never copied, by ``copy.deepcopy`` (a refitted
    copy of a post-hoc object must not duplicate the calibration data it points to)."""

    def __deepcopy__(self, memo: dict) -> Any:
        return self


def _no_record() -> None:
    return None


@dataclass(frozen=True, eq=False)
class FitRecord(_Shared):
    """How a post-hoc object was fitted: enough to refit a copy on fewer rows.

    It refers to the arguments of the fit (no copy), without the graph of the network that made
    them, which would keep the activations of that network in memory. It is not pickled, so that
    a saved object does not carry its calibration data; a loaded object keeps no record.
    """

    pred: Any  # the prediction passed to fit; it carries its own provenance
    y: Any  # the targets passed to fit
    args: Mapping[str, Any]  # the other arguments of fit, by name
    keys: Tensor | None  # keys of the rows it was fitted on
    ids: Tensor | None  # their explicit ids, if any

    def __reduce__(self) -> tuple[Callable[[], None], tuple[()]]:
        return (_no_record, ())


@dataclass(frozen=True, eq=False)
class Step(_Shared):
    """A fitted post-hoc object applied to a prediction."""

    obj: Any
    fit: FitRecord | None  # the object's fit when it made the prediction
    call: Mapping[str, Any]  # the other arguments of the call (per-row ones included)


@dataclass(frozen=True, eq=False)
class Provenance(_Shared):
    """What a returned prediction carries: its base prediction and the upstream fits."""

    base: Prediction  # rows correspond one to one with the carrying prediction's rows
    fitted: tuple[tuple[Tensor | None, Tensor | None], ...] = ()  # keys and ids per fit
    steps: tuple[Step, ...] = ()  # the objects that made the prediction from base


def _signed(u: int) -> int:
    return u - (1 << 64) if u >= 1 << 63 else u


def _constants(n: int, seed: int) -> list[int]:
    """``n`` odd 64-bit multipliers from splitmix64: the same in every session and version."""
    out, state = [], seed
    for _ in range(n):
        state = (state + 0x9E3779B97F4A7C15) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        out.append(_signed((z ^ (z >> 31)) | 1))
    return out


def _mix(h: Tensor) -> Tensor:
    """Finaliser that spreads every input bit over the key (int64 arithmetic wraps)."""
    h = h ^ (h >> 31)
    h = h * _signed(0xBF58476D1CE4E5B9)
    h = h ^ (h >> 27)
    h = h * _signed(0x94D049BB133111EB)
    return h ^ (h >> 31)


def _hash_rows(columns: Tensor, seed: int) -> Tensor:
    """One int64 per row of ``columns [n, k]``, from the bits of its values.

    Values are read as float32, so a step that passes the same values in another
    precision or as integers gets the same keys; ``+ 0.0`` makes -0.0 equal 0.0.
    """
    bits = (columns.to(torch.float32) + 0.0).view(torch.int32).to(torch.long)
    consts = torch.tensor(_constants(bits.shape[1], seed), dtype=torch.long, device=bits.device)
    return _mix((bits * consts).sum(1))


def _n_rows(pred: Prediction) -> int:
    if isinstance(pred, Distribution):
        return int(torch.Size(pred.batch_shape).numel())
    return int(pred.shape[0]) if pred.dim() > 0 else 1


def _row_values(t: Tensor, batch: torch.Size, n: int) -> Tensor:
    """The values of ``t [*batch, ...]`` as ``[n, k]``, or ``_MAX_COLUMNS`` evenly spaced ones
    of each row (of its draws, say) when it holds more."""
    rest = t.shape[len(batch) :]
    k = rest.numel()
    if k > _MAX_COLUMNS:
        at = torch.arange(_MAX_COLUMNS, device=t.device) * (k - 1) // (_MAX_COLUMNS - 1)
        t = t[(..., *torch.unravel_index(at, rest))]
    return t.expand(batch + t.shape[len(batch) :]).reshape(n, -1).to(torch.float32)


def _base_columns(pred: Prediction, n: int) -> Tensor | None:
    """The values that identify each row of a prediction, as ``[n, k]``."""
    if isinstance(pred, Tensor):
        return _row_values(pred, pred.shape[:1], n)
    batch = torch.Size(pred.batch_shape)
    leaves = [leaf for leaf in _pytree.tree_leaves(pred) if isinstance(leaf, Tensor)]
    try:
        if not leaves:  # a class that is not a pytree node
            leaves = _summaries(pred)
        return torch.cat([_row_values(leaf, batch, n) for leaf in leaves], 1)
    except (RuntimeError, NotImplementedError, AttributeError):
        return None


def _summaries(pred: Distribution) -> list[Tensor]:
    """The ``center`` of a joint predictive, else the mean and variance. Any Monte
    Carlo draws they cost come from a fixed seed (the caller's RNG state is restored),
    so that two predictions of the same rows get the same keys."""
    with seeded(0):
        if hasattr(type(pred), "center"):
            return [cast(Any, pred).center]
        out = [pred.mean]
        try:
            out.append(pred.variance)
        except (NotImplementedError, AttributeError):
            pass
        return out


def provenance(pred: Prediction) -> Provenance:
    """The provenance ``pred`` carries, or a fresh one with ``pred`` as its own base."""
    carried = getattr(pred, _ATTR, None)
    return carried if isinstance(carried, Provenance) else Provenance(base=pred)


@torch.no_grad()
def row_keys(
    pred: Prediction, y: Tensor, rows: ArrayLike | None = None
) -> tuple[Tensor | None, Tensor | None]:
    """Keys of the calibration rows ``(pred, y)`` and their explicit ids, if any.

    ``y`` holds one target (or target vector) per row of ``pred``. The keys are ``None``
    when the base prediction cannot be read row by row.
    """
    n = _n_rows(pred)
    ids = None
    if rows is not None:
        ids = to_tensor(rows).reshape(-1).to(torch.long)
        if ids.numel() != n:
            raise ValueError(f"rows= has {ids.numel()} ids for {n} calibration rows")
    base = provenance(pred).base
    columns = _base_columns(base, n) if _n_rows(base) == n else None
    if columns is None:
        return None, ids
    target = y.detach().reshape(n, -1).to(columns.device)
    keys = _mix(_hash_rows(columns, seed=1) * _signed(0x2545F4914F6CDD1D) + _hash_rows(target, 2))
    return keys, ids


def check_fresh(
    pred: Prediction,
    keys: Tensor | None,
    ids: Tensor | None,
    what: str,
    cross_fits: bool = True,
) -> None:
    """Raise when calibration rows were already used by an object upstream of ``pred``: rows with
    the same id where both fits were given ids, else with the same key.

    ``cross_fits``: whether the caller takes ``folds=``, which the error then suggests.
    """
    n = _n_rows(pred)
    used = torch.zeros(n, dtype=torch.bool)
    for their_keys, their_ids in provenance(pred).fitted:
        by_id = ids is not None and their_ids is not None
        ours, theirs = (ids, their_ids) if by_id else (keys, their_keys)
        if ours is not None and theirs is not None:
            used |= torch.isin(ours, theirs.to(ours.device)).cpu()
    reused = int(used.sum())
    if reused:
        fix = (
            "Fit each post-hoc step on its own rows, or cross-fit them with folds=."
            if cross_fits
            else "Fit each post-hoc step on its own rows."
        )
        raise ValueError(
            f"{what}: {reused} of {n} calibration rows were already used to fit an object "
            f"upstream of this prediction, which voids the coverage guarantee. {fix}"
        )


def not_fitted(obj: Any, call: str = "fit(pred, y)") -> RuntimeError:
    """The error of a post-hoc object that is used before its ``fit``."""
    return RuntimeError(f"{type(obj).__name__} must be fitted before use: call {call} first")


def mark(out: _Out, source: Prediction, obj: Any, **call: Any) -> _Out:
    """Attach to ``out`` the provenance of ``source`` plus the step ``obj``: its fitted
    rows (``obj._rows``), its fit (:func:`records_fit`) and the arguments ``call`` of
    the call that made ``out`` (``None`` values are left out).

    ``out`` keeps the rows of ``source``.
    """
    upstream = provenance(source)
    fitted = upstream.fitted + (getattr(obj, "_rows", (None, None)),)
    call = {name: read(value) for name, value in call.items() if value is not None}
    step = Step(obj, getattr(obj, _FIT, None), call)
    try:
        setattr(out, _ATTR, Provenance(upstream.base, fitted, upstream.steps + (step,)))
    except AttributeError:  # an object that takes no attributes keeps no provenance
        pass
    return out


def _keep_dtype(out: Any, ref: Any) -> Any:
    """Integer and boolean tensors keep their dtype through a map (group labels, masks)."""
    if (
        isinstance(out, Tensor)
        and isinstance(ref, Tensor)
        and not (ref.is_floating_point() or ref.is_complex())
        and out.dtype != ref.dtype
    ):
        return out.to(ref.dtype)
    return out


def carry_provenance(fn: Callable[..., Any], src: Prediction) -> Provenance | None:
    """The provenance of ``src`` for ``tree_map(fn, src)``: ``fn`` maps the base
    prediction and the per-row arguments of each call (those whose leading axis has
    one entry per row) as it maps ``src``. ``None`` when ``src`` carries none, or when
    its base cannot follow (the check then sees no upstream fit, as before)."""
    prov = getattr(src, _ATTR, None)
    if not isinstance(prov, Provenance):
        return None
    from torchregress.distributions.pytree import tree_map  # the package imports this one

    n = _n_rows(prov.base)

    def per_row(value: Any) -> Any:
        if isinstance(value, Tensor) and value.dim() and value.shape[0] == n:
            return _keep_dtype(fn(value), value)
        if isinstance(value, Distribution) and value.batch_shape and value.batch_shape[0] == n:
            return tree_map(fn, value)
        return value

    try:
        base = _keep_dtype(tree_map(fn, prov.base), prov.base)
        steps = tuple(
            Step(s.obj, s.fit, {k: per_row(v) for k, v in s.call.items()}) for s in prov.steps
        )
    except (TypeError, ValueError, IndexError, RuntimeError, AttributeError):
        return None
    return Provenance(base, prov.fitted, steps)


def _without_graph(value: Any) -> Any:
    """``value`` without the graph of the network that made it."""
    if not isinstance(value, (Tensor, Distribution)):
        return value
    from torchregress.distributions.pytree import tree_map

    return tree_map(lambda t: t.detach() if isinstance(t, Tensor) else t, value)


def records_fit(fit: _F) -> _F:
    """Decorate the ``fit(pred, y, ...)`` of a post-hoc object so that it takes arrays, lists and
    frames as tensors, and keeps a :class:`FitRecord` of its arguments, which ``folds=`` needs to
    refit copies of it.

    The record is taken after a successful fit (whose rows are then in ``obj._rows``).
    """
    signature, precise = inspect.signature(fit), full_precision(fit)
    names = list(signature.parameters)
    var_kw = [p.name for p in signature.parameters.values() if p.kind is p.VAR_KEYWORD]

    @functools.wraps(fit)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        args = tuple(read(value) for value in args)
        kwargs = {name: read(value) for name, value in kwargs.items()}
        with torch.inference_mode(False):  # some compute gradients
            out = precise(self, *args, **kwargs)
        if not torch.compiler.is_compiling():
            named = dict(signature.bind(self, *args, **kwargs).arguments)
            named.pop(names[0])
            pred, y = named.pop(names[1]), named.pop(names[2], None)
            for name in var_kw:
                named.update(named.pop(name, {}))
            keys, ids = getattr(self, "_rows", (None, None))
            pred, y = _without_graph(pred), _without_graph(y)
            named = {name: _without_graph(value) for name, value in named.items()}
            try:
                setattr(self, _FIT, FitRecord(pred, y, named, keys, ids))
            except AttributeError:
                pass
        return out

    return cast(_F, wrapper)


def forget_fit(obj: Any) -> None:
    """Drop the record of a fit that no longer says how to make ``obj`` again."""
    setattr(obj, _FIT, None)
