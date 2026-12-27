"""Losses, operators, metrics and post-hoc steps under ``torch.func.vmap(grad)``, against a loop.

``vmap`` cannot branch on the value of a tensor: the library skips its checks on values, as under
``torch.compile``, and the checks of ``torch.distributions`` are off here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.utils._pytree as pytree
from torch import Tensor
from torch.func import grad_and_value, vmap

from tests.cases import CALIBRATION, LOC, LOSSES, METRICS, NEW, OPERATORS, STEPS, Y, loss_call

# Strict xfails, so that what starts to work leaves the table.
NO_VMAP = {
    "GroupDROLoss": "updates the weights of its groups in place",
    "RankSimLoss": "averages the rows of equal targets, whose number depends on the batch",
    "BinnedPITCalibrator": "takes the rows of each bin, whose number depends on the batch",
    "concordance_index": "takes the rows whose event was seen",
    "stacking_weights": "stops when the weights have converged",
    "stacking_weights[crps]": "stops when the weights have converged",
    "report": "returns numbers",
}


pytestmark = pytest.mark.usefixtures("no_checks")


def _names(table: dict[str, Any]) -> Any:
    marks = {n: pytest.mark.xfail(reason=NO_VMAP[n], strict=True) for n in table if n in NO_VMAP}
    return pytest.mark.parametrize(
        "name", [pytest.param(n, marks=marks[n]) if n in marks else n for n in table]
    )


def _assert_maps(fn: Callable[..., Any], *args: Any) -> None:
    """Three versions of the arguments at once give the values and gradients of each."""

    def total(*args: Any) -> tuple[Tensor, list[Tensor]]:
        out = [t for t in pytree.tree_leaves(fn(*args)) if isinstance(t, Tensor)]
        return sum(t.sum() for t in out if t.is_floating_point()) + 0.0 * args[0].sum(), out

    def version(t: Any, k: int) -> Any:
        return t * (1.0 + 0.1 * k) if isinstance(t, Tensor) and t.is_floating_point() else t

    versions = [pytree.tree_map(lambda t: version(t, k), args) for k in range(-1, 2)]  # noqa: B023
    each = grad_and_value(total, has_aux=True)
    want = []
    for one in versions:
        torch.manual_seed(0)
        want.append(pytree.tree_leaves(each(*one)))
    torch.manual_seed(0)
    many = pytree.tree_map(
        lambda *t: torch.stack(t) if isinstance(t[0], Tensor) else t[0], *versions
    )
    axes = pytree.tree_map(lambda t: 0 if isinstance(t, Tensor) else None, args)
    got = pytree.tree_leaves(vmap(each, in_dims=axes, randomness="same")(*many))
    for a, *b in zip(got, *want, strict=True):  # some searches take a fixed number of steps here
        torch.testing.assert_close(a, torch.stack(b), rtol=1e-5, atol=1e-5, equal_nan=True)


@_names(LOSSES)
def test_losses(name: str) -> None:
    loss, (y_pred, target), kwargs = loss_call(name)
    _assert_maps(lambda p, y, kw: loss(p, y, **kw), y_pred, target, kwargs)


@_names(OPERATORS)
def test_operators(name: str) -> None:
    _assert_maps(OPERATORS[name], LOC, Y)


@_names(METRICS)
def test_metrics(name: str) -> None:
    _assert_maps(METRICS[name], LOC, Y)


@_names(STEPS)
def test_post_hoc_steps(name: str) -> None:
    step = STEPS[name]
    fitted = step.fit(*CALIBRATION)
    _assert_maps(lambda x, y: step.call(fitted, x, y), *NEW)
