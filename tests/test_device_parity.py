"""The library gives the same numbers, in the dtype of its inputs, on ``DEVICE`` as on the CPU in
double precision."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from tests.accelerator import DEVICE, captured
from tests.cases import (
    CALIBRATION,
    LOC,
    LOSSES,
    METRICS,
    NEW,
    OPERATORS,
    STEPS,
    Y,
    loss_call,
)
from torchregress import distributions
from torchregress.losses import DistributionNLLLoss

RANDOM = {"FlowMatchingLoss", "LabelShift", "LabelShift[limits]"}  # they draw on the device
# The host waits for the distinct targets of RankSim, and sends constants to the others.
EAGER = {"PoissonGaussianLoss", "RankSimLoss", "SLSLoss"}
F64 = torch.float64
DTYPES = {"f32": torch.float32} | ({"f64": F64} if DEVICE != "mps" else {})  # MPS has no float64
every_dtype = pytest.mark.parametrize("dtype", DTYPES.values(), ids=DTYPES)


def _tensors(obj: Any) -> list[Tensor]:
    if isinstance(obj, Tensor):
        return [obj]
    if isinstance(obj, dict):
        obj = list(obj.values())
    return [t for v in obj for t in _tensors(v)] if isinstance(obj, tuple | list) else []


def _moved(obj: Any, device: str, dtype: torch.dtype) -> Any:
    if isinstance(obj, nn.Module):
        return copy.deepcopy(obj).to(device, dtype)
    if isinstance(obj, Tensor):
        return obj.to(device, dtype if obj.is_floating_point() else obj.dtype)
    if isinstance(obj, dict):
        return {k: _moved(v, device, dtype) for k, v in obj.items()}
    return type(obj)(_moved(v, device, dtype) for v in obj) if isinstance(obj, tuple) else obj


def _run(build: Callable[..., Any], device: str, dtype: torch.dtype, grad: bool) -> list[Tensor]:
    """The outputs of a case on ``device``, and with ``grad`` their gradient in the first
    argument."""
    fn, args, kwargs = build(lambda obj: _moved(obj, device, dtype))
    first = args[0].clone().requires_grad_(grad)
    out = _tensors(fn(first, *args[1:], **kwargs))
    scored = [v.sum() for v in out if v.requires_grad]
    grads = torch.autograd.grad(sum(scored), first) if scored else ()
    for t in (*out, *grads):
        assert t.device.type == torch.device(device).type
        assert t.dtype == dtype or not t.is_floating_point()
    return [t.detach().cpu() for t in (*out, *grads)]


def _assert_parity(build: Callable[..., Any], dtype: torch.dtype, grad: bool = True) -> None:
    want, got = _run(build, "cpu", F64, grad), _run(build, DEVICE, dtype, grad)
    assert len(got) == len(want)
    tolerance = {"rtol": 1e-7, "atol": 1e-9} if dtype == F64 else {"rtol": 1e-3, "atol": 1e-3}
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a.to(b.dtype), b, equal_nan=True, **tolerance)


@every_dtype
@pytest.mark.parametrize("name", [name for name in LOSSES if name not in RANDOM])
def test_losses(name: str, dtype: torch.dtype) -> None:
    _assert_parity(lambda move: tuple(move(v) for v in loss_call(name)), dtype)


def _step_in_a_capture(loss: Callable[..., Tensor], *args: Tensor, **kwargs: Any) -> None:
    """A copy from the host or a read back lets a GPU wait at every step, and a step with one
    cannot be captured as a CUDA graph, which trains a small network several times faster."""
    first = args[0].clone().requires_grad_()

    def step() -> Tensor:
        return torch.autograd.grad(loss(first, *args[1:], **kwargs).sum(), first)[0]

    step()  # on a GPU the first one sets up its libraries
    with captured():
        step()


@pytest.mark.skipif(DEVICE == "mps", reason="CUDA graphs")
@pytest.mark.parametrize("name", [name for name in LOSSES if name not in EAGER])
def test_a_step_of_a_loss_can_be_captured(name: str) -> None:
    loss, args, kwargs = (_moved(v, DEVICE, torch.float32) for v in loss_call(name))
    _step_in_a_capture(loss, *args, **kwargs)


@pytest.mark.skipif(DEVICE == "mps", reason="CUDA graphs")
@pytest.mark.parametrize(
    "family", ["SkewNormal", "SkewT", "JohnsonSU", "SinhArcsinh", "GEV", "AsymmetricLaplace"]
)
def test_a_step_of_a_family_can_be_captured(family: str) -> None:
    loss = DistributionNLLLoss(getattr(distributions, family))
    outputs = 0.1 * torch.ones(8, loss.n_outputs or 0, device=DEVICE)
    _step_in_a_capture(loss, outputs, torch.ones(8, device=DEVICE))


@every_dtype
@pytest.mark.parametrize("name", OPERATORS)
def test_operators(name: str, dtype: torch.dtype) -> None:
    _assert_parity(lambda move: (OPERATORS[name], move((LOC, Y)), {}), dtype)


@every_dtype
@pytest.mark.parametrize("name", METRICS)
def test_metrics(name: str, dtype: torch.dtype) -> None:
    _assert_parity(lambda move: (METRICS[name], move((LOC, Y)), {}), dtype, grad=False)


@every_dtype
@pytest.mark.parametrize("name", [name for name in STEPS if name not in RANDOM])
def test_post_hoc_steps(name: str, dtype: torch.dtype) -> None:
    def build(move: Callable[[Any], Any]) -> tuple:
        fitted = STEPS[name].fit(*move(CALIBRATION))
        return lambda x, y: STEPS[name].call(fitted, x, y), move(NEW), {}

    _assert_parity(build, dtype)
