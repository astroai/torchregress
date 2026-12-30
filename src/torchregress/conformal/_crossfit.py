"""Cross-fitted conformal prediction (CV+) over post-hoc steps (private).

A conformal fit with ``folds=K`` splits its rows into ``K`` folds. Every post-hoc step
upstream of its prediction that was fitted on these rows (a calibrator, another
conformal step) is refitted ``K`` times, each time without one fold, and the fold's
scores come from the copies that never saw it. A new prediction goes through each of
the ``K`` chains of copies, and the sets are combined by the CV+ rule (Barber et al.
2021) for any nested family of sets (Gupta, Kuchibhotla and Ramdas 2022).

Steps are found through the provenance of the prediction (``torchregress._rows``):
each step records the object, how it was fitted and the arguments of its call. A step
whose rows contain all of the conformal rows is refitted without each fold (rows it
saw beyond them stay in every refit, as fixed extra data); a step that saw none of them
stays as it is, unless its own input came from a step that is refitted; a step that saw
only some of them is an error, because no refit of it treats the conformal rows alike.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.distributions import Distribution

from .._rows import _FIT, Prediction, Provenance, Step, provenance
from ..distributions.pytree import tree_map
from ..utils.numerics import row_blocks, to_tensor
from ._thresholds import rank


def n_rows(pred: Any) -> int:
    if isinstance(pred, Distribution):
        shape = tuple(pred.batch_shape)
        return int(shape[0]) if shape else 1
    return int(pred.shape[0]) if pred.dim() else 1


def fold_ids(folds: Any, n: int, who: str) -> Tensor:
    """Fold of each of ``n`` rows, ``0 .. K-1``.

    ``folds`` is a number of folds ``K`` (rows are dealt to the folds in a fixed random
    order, the same in every session) or the fold of each row (spatial blocks, say).
    """
    if isinstance(folds, bool):
        raise TypeError(f"{who}: folds= takes a number of folds or the fold of each row")
    if isinstance(folds, int):
        if not 2 <= folds <= n:
            raise ValueError(f"{who}: folds={folds} must be from 2 to the number of rows, {n}")
        return torch.randperm(n, generator=torch.Generator().manual_seed(0)) % folds
    folds = to_tensor(folds)
    if folds.dim() != 1 or folds.shape[0] != n:
        raise ValueError(f"{who}: folds= must be [{n}], got {tuple(folds.shape)}")
    if folds.is_floating_point() or folds.dtype == torch.bool:
        raise TypeError(f"{who}: folds= must be integers, got {folds.dtype}")
    _, index = torch.unique(folds.cpu(), return_inverse=True)
    if int(index.max()) < 1:
        raise ValueError(f"{who}: folds= names a single fold; cross-fitting needs two or more")
    return index


def take_rows(pred: Any, idx: Tensor) -> Any:
    """Rows ``idx`` of a prediction: a tensor or a registered distribution."""
    if isinstance(pred, Tensor):
        return pred[idx.to(pred.device)]
    if not isinstance(pred, Distribution):
        raise TypeError(f"cannot take rows of a {type(pred).__name__}")
    try:
        out = tree_map(lambda t: t[idx.to(t.device)], pred)
    except (AttributeError, TypeError, IndexError, RuntimeError, ValueError) as err:
        raise TypeError(
            f"cannot take rows of a {type(pred).__name__} (it is not a registered "
            "distribution), so its steps cannot be cross-fitted"
        ) from err
    if out is pred or n_rows(out) != idx.numel():
        raise TypeError(f"cannot take rows of a {type(pred).__name__}")
    return out


def take_arg(value: Any, idx: Tensor | None, n: int) -> Any:
    """Rows ``idx`` of a per-row argument (a tensor with ``n`` rows); other arguments as they
    are."""
    if idx is not None and isinstance(value, Tensor) and value.dim() and value.shape[0] == n:
        return value[idx.to(value.device)]
    return value


def _match(fitted: Tensor, ours: Tensor) -> tuple[Tensor | None, int]:
    """Where each of ``ours`` sits among ``fitted`` (equal values matched in order, so
    repeated rows pair one to one), and how many of ``ours`` are there.

    Returns ``(positions, count)``: positions when all of ours are among the fitted
    rows, else ``None``.
    """
    fitted = fitted.reshape(-1).cpu()
    ours = ours.reshape(-1).cpu()
    f_sorted, f_perm = torch.sort(fitted, stable=True)
    o_sorted, o_perm = torch.sort(ours, stable=True)
    rank = torch.arange(o_sorted.numel()) - torch.searchsorted(o_sorted, o_sorted)
    lo = torch.searchsorted(f_sorted, o_sorted)
    hi = torch.searchsorted(f_sorted, o_sorted, right=True)
    slot = lo + rank
    found = slot < hi
    count = int(found.sum())
    if count < ours.numel():
        return None, count
    positions = torch.empty_like(o_perm)
    positions[o_perm] = f_perm[slot]
    return positions, count


def _key(step: Step) -> tuple[int, int]:
    """A step's fitted object and fit record: the same pair is the same fitted step,
    wherever it was applied."""
    return (id(step.obj), id(step.fit))


def _through(prov: Provenance, chain: Sequence[Any], idx: Tensor | None) -> Any:
    """Rows ``idx`` (all when ``None``) of the base of ``prov`` through ``chain``, with
    the call arguments of the steps of ``prov``."""
    out = prov.base if idx is None else take_rows(prov.base, idx)
    n = n_rows(prov.base)
    for step, obj in zip(prov.steps, chain):
        call = {name: take_arg(v, idx, n) for name, v in step.call.items()}
        out = obj(out, **call)
    return out


class CrossFit:
    """The ``K`` chains of refitted steps behind a cross-fitted conformal fit."""

    def __init__(
        self,
        pred: Prediction,
        keys: Tensor | None,
        ids: Tensor | None,
        folds: Tensor,
        who: str,
    ) -> None:
        prov = provenance(pred)
        self.prov: Provenance | None = prov  # the calibration rows, until freeze()
        self.steps: tuple[Step, ...] = prov.steps
        self.folds = folds
        self.k = int(folds.max()) + 1
        self.who = who
        self._keys, self._ids = keys, ids
        # Caches of the fit, keyed by the identity of a step's object and fit record
        # (kept alive by ``steps``); ``freeze`` replaces them by the fold chains.
        self._positions: dict[tuple[int, int], Tensor | None] = {}
        self._needs: dict[tuple[int, int], bool] = {}
        self._versions: list[dict[tuple[int, int], Any]] = [{} for _ in range(self.k)]
        self._chains: list[list[Any]] | None = None
        self.active = any(self._needs_refit(s) for s in self.steps)

    def __deepcopy__(self, memo: dict) -> CrossFit:
        return self  # shared like the records it holds

    # -- which steps are refitted --------------------------------------------

    def _position(self, step: Step) -> Tensor | None:
        """Positions of the conformal rows among the rows ``step`` was fitted on, or
        ``None`` when it saw none of them."""
        key = _key(step)
        if key in self._positions:
            return self._positions[key]
        rec = step.fit
        name = type(step.obj).__name__
        their_keys, their_ids = (
            (rec.keys, rec.ids) if rec is not None else getattr(step.obj, "_rows", (None, None))
        )
        if self._ids is not None and their_ids is not None:
            mine, theirs = self._ids, their_ids
        elif self._keys is not None and their_keys is not None:
            mine, theirs = self._keys, their_keys
        elif their_keys is None and their_ids is None:
            mine = theirs = None  # nothing known of its rows (as for check_fresh)
        else:
            raise ValueError(
                f"{self.who}: cannot match these rows with the rows {name} was fitted "
                "on; pass rows= ids to both fits"
            )
        pos: Tensor | None = None
        if mine is not None and theirs is not None:
            pos, count = _match(theirs, mine)
            if count and rec is None:
                raise ValueError(
                    f"{self.who}: {name} was fitted on {count} of these rows and keeps no "
                    "record of its fit, so folds= cannot refit it"
                )
            if pos is None and count:
                raise ValueError(
                    f"{self.who}: {name} was fitted on {count} of these {mine.numel()} "
                    "rows. folds= refits an upstream step without each fold, so the step "
                    "must have been fitted on all of these rows or on none of them"
                )
        self._positions[key] = pos
        return pos

    def _needs_refit(self, step: Step) -> bool:
        key = _key(step)
        if key not in self._needs:
            self._needs[key] = False  # a step cannot depend on itself
            rec = step.fit
            upstream = provenance(rec.pred).steps if rec is not None else ()
            self._needs[key] = self._position(step) is not None or any(
                self._needs_refit(s) for s in upstream
            )
        return self._needs[key]

    # -- the fold chains -----------------------------------------------------

    def version(self, step: Step, k: int) -> Any:
        """The copy of ``step`` that never saw fold ``k`` (the object itself when no
        refit is needed)."""
        if not self._needs_refit(step):
            return step.obj
        versions = self._versions[k]
        key = _key(step)
        if key not in versions:
            rec = step.fit
            assert rec is not None
            n = n_rows(rec.pred)
            keep = torch.ones(n, dtype=torch.bool)
            pos = self._position(step)
            if pos is not None:
                keep[pos[self.folds == k]] = False
            idx = keep.nonzero().squeeze(1)
            pred = self.apply(provenance(rec.pred), k, idx)
            memo = {id(r): r for r in (rec, getattr(step.obj, _FIT, None)) if r is not None}
            fresh = copy.deepcopy(step.obj, memo)
            args = {name: take_arg(v, idx, n) for name, v in rec.args.items()}
            try:
                fresh.fit(pred, take_arg(rec.y, idx, n), **args)
            except (ValueError, RuntimeError) as err:
                raise type(err)(
                    f"{self.who}: refitting {type(step.obj).__name__} without fold {k} "
                    f"({idx.numel()} of its {n} rows) failed: {err}"
                ) from err
            try:  # nothing refits a copy again: let its fold's rows go
                setattr(fresh, _FIT, None)
            except AttributeError:
                pass
            versions[key] = fresh
        return versions[key]

    def apply(self, prov: Provenance, k: int, idx: Tensor | None = None) -> Any:
        """Rows ``idx`` (all when ``None``) of the base of ``prov`` through the fold-``k``
        versions of its steps (refitting them as needed, during the fit)."""
        chain = [self.version(step, k) for step in prov.steps]
        return _through(prov, chain, idx)

    def freeze(self) -> None:
        """Keep the fold-``k`` versions of the top-level steps, the only ones a call
        uses, and drop what only the fit needed (the calibration rows among it, which a
        pickled predictor would otherwise carry)."""
        self._chains = [[self.version(step, k) for step in self.steps] for k in range(self.k)]
        self._positions, self._needs = {}, {}
        self._versions = [{} for _ in range(self.k)]
        self.steps = tuple(Step(step.obj, step.fit, {}) for step in self.steps)
        self.prov = None

    def predict(self, prov: Provenance, k: int, idx: Tensor | None = None) -> Any:
        """Rows ``idx`` of a new prediction through the fold-``k`` chain (after
        :meth:`check_chain`): each step's call arguments come from ``prov``."""
        assert self._chains is not None, "freeze() the fit first"
        return _through(prov, self._chains[k], idx)

    def check_chain(self, prov: Provenance) -> None:
        """Raise unless ``prov`` went through the steps this fit was cross-fitted over. A copy of a
        step shares the record of its fit."""
        same = len(prov.steps) == len(self.steps) and all(
            a.fit is b.fit and (a.fit is not None or a.obj is b.obj)
            for a, b in zip(prov.steps, self.steps)
        )
        if not same:
            ours = " -> ".join(type(s.obj).__name__ for s in self.steps) or "none"
            theirs = " -> ".join(type(s.obj).__name__ for s in prov.steps) or "none"
            raise ValueError(
                f"{self.who} was cross-fitted (folds=) over the steps {ours}, so it takes "
                f"predictions made by those fitted steps; this one went through {theirs}. "
                "Call it on the output of the same objects (fit it again after refitting "
                "any of them)."
            )


def cv_plus(
    fold_pred: Callable[[int, Tensor | None], Any],
    shape: Sequence[int],
    by_fold: Sequence[Tensor],
    alpha: float,
    bounds: Callable[[Any, Tensor], tuple[Tensor, Tensor]],
    splittable: bool = True,
) -> tuple[Tensor, Tensor]:
    """CV+ bounds of new rows, in the value shape ``shape`` (rows first).

    ``fold_pred(k, idx)`` is the prediction of rows ``idx`` (all when ``None``) by the
    model that never saw fold ``k``, and ``by_fold[k]`` the scores ``[n_k, K]`` of the
    calibration rows of fold ``k``. ``bounds(pred, q)`` gives the bounds of the nested sets of
    the rows of ``pred`` at thresholds ``q [n_k, rows, K]``. The lower bound is the
    ``floor(alpha (n+1))``-th smallest of the candidates of the ``n`` calibration rows (each with
    the model of its fold and its own score), the upper bound the ``ceil((1-alpha)(n+1))``-th
    smallest (Barber et al. 2021, eq. 6).
    """
    folds = [k for k, q in enumerate(by_fold) if len(q)]
    n, m = sum(len(q) for q in by_fold), int(shape[0])
    tail = n + 1 - rank(n, alpha)
    steps = _search_steps(tail, len(folds))
    search = 2 * len(folds) * len(steps) < n  # fewer bounds than there are candidates
    ordered = [by_fold[k].sort(0, descending=True).values if search else by_fold[k] for k in folds]
    size = (64 * len(folds) if search else n) * math.prod(shape[1:])
    blocks = row_blocks(m, size) if splittable else [slice(0, m)]

    def of_block(rows: slice) -> tuple[Tensor, Tensor]:
        idx = None if len(blocks) == 1 else torch.arange(rows.start, rows.stop)
        preds, here = [fold_pred(k, idx) for k in folds], rows.stop - rows.start
        if search:
            return _search(preds, ordered, steps, bounds, (here, *shape[1:]))
        parts = [
            bounds(pred, q.unsqueeze(1).expand(-1, here, -1)) for pred, q in zip(preds, ordered)
        ]
        below, above = (torch.cat(side) for side in zip(*parts))
        return (
            below.topk(tail, dim=0, largest=False, sorted=False).values.amax(0),
            above.topk(tail, dim=0, sorted=False).values.amin(0),
        )

    lowers, uppers = zip(*(of_block(rows) for rows in blocks))
    return torch.cat(lowers), torch.cat(uppers)


def _search_steps(tail: int, k: int) -> list[int]:
    """How many candidates each step of :func:`_search` passes; the last one is the bound."""
    steps = []
    while tail > 1:
        steps.append(max(1, tail // k))
        tail -= steps[-1]
    return [*steps, 1]


def _search(
    preds: Sequence[Any],
    scores: Sequence[Tensor],
    steps: Sequence[int],
    bounds: Callable[[Any, Tensor], tuple[Tensor, Tensor]],
    shape: Sequence[int],
) -> tuple[Tensor, Tensor]:
    """The ``sum(steps)``-th outermost candidates on both sides, in few looks at the scores.

    The sets are nested, so the candidates of a fold lie in the order of its ``scores``, here from
    the largest on. When ``K`` folds each show their next ``s`` candidates and ``r >= K s`` are to
    be passed, those of the fold whose ``s``-th one lies furthest out are all among the ``r``.
    """
    m, width = shape[0], math.prod(shape[1:])
    passed = scores[0].new_zeros(len(scores), 2, m, width, dtype=torch.long)
    for step in steps:
        ends = []
        for pred, q, done in zip(preds, scores, passed):
            at = done + step - 1
            near = q.expand(-1, width).gather(0, at.clamp(max=len(q) - 1).reshape(-1, width))
            lower, upper = bounds(pred, near.reshape(at.shape))
            end = torch.stack([lower[0], -upper[1]]).reshape(at.shape)
            ends.append(torch.where(at < len(q), end, math.inf))
        end, fold = torch.stack(ends).min(0)
        passed = passed.scatter_add(0, fold[None], torch.full_like(fold, step)[None])
    return end[0].reshape(shape), -end[1].reshape(shape)


def splits_by_rows(pred: Any) -> bool:
    """Whether :func:`take_rows` works on ``pred``."""
    try:
        take_rows(pred, torch.arange(min(1, n_rows(pred))))
    except TypeError:
        return False
    return True
