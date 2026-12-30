"""Losses, operators and post-hoc steps under ``torch.compile(fullgraph=True)``.

A graph break fails the test. The ``aot_eager`` backend traces the forward and backward graphs
as the default one does but skips code generation, and must give the eager values and gradients.
Checks on tensor values are skipped while ``torch.compile`` traces (``torch.distributions``
skips its argument checks there too), so the inputs here are valid ones. A post-hoc step is
fitted eagerly, once, and called inside the compiled function.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.utils._pytree as pytree
from torch import Tensor

from tests.cases import CALIBRATION, LOC, LOSSES, NEW, OPERATORS, STEPS, Y, loss_call

pytestmark = pytest.mark.usefixtures("no_checks")  # as torch.compile has it


@pytest.fixture(autouse=True)
def _nothing_compiled_before():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _run(fn: Callable[..., Any], args: tuple[Tensor, ...], kwargs: dict[str, Any], compiled: bool):
    """The tensors that ``fn`` returns, and the gradient of their sum in the first argument."""
    fn, first = copy.deepcopy(fn), args[0].clone().requires_grad_()
    if compiled:
        fn = torch.compile(fn, fullgraph=True, backend="aot_eager")
    torch.manual_seed(0)
    out = fn(first, *args[1:], **kwargs)
    values = [t for t in pytree.tree_leaves(out) if isinstance(t, Tensor)]
    scored = [v.sum() for v in values if v.requires_grad]
    grads = torch.autograd.grad(sum(scored), first) if scored else ()
    return [*values, *grads]


def _assert_compiles(fn: Callable[..., Any], *args: Tensor, **kwargs: Any) -> None:
    want, got = (_run(fn, args, kwargs, compiled) for compiled in (False, True))
    assert len(got) == len(want) > 0
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, equal_nan=True)


# Strict xfails, so that a loss that starts to compile leaves the table.
NO_FULLGRAPH = {
    "NormalizingFlowLoss": "torch.compile does not trace the transforms of zuko",
}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.xfail(reason=NO_FULLGRAPH[name], strict=True))
        if name in NO_FULLGRAPH
        else name
        for name in LOSSES
    ],
)
def test_losses_compile(name: str) -> None:
    loss, args, kwargs = loss_call(name)
    _assert_compiles(loss, *args, **kwargs)


@pytest.mark.parametrize("name", OPERATORS)
def test_operators_compile(name: str) -> None:
    _assert_compiles(OPERATORS[name], LOC, Y)


@pytest.mark.parametrize("name", STEPS)
def test_post_hoc_steps_compile(name: str) -> None:
    step = STEPS[name]
    fitted = step.fit(*CALIBRATION)
    _assert_compiles(lambda x, y: step.call(fitted, x, y), *NEW)
