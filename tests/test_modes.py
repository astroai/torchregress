"""What stands around a call changes no number: ``torch.no_grad``, ``torch.inference_mode`` and
``torch.autocast``, half precision, and data that carry the graph of a network."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch.distributions import MultivariateNormal
from torch.utils._pytree import tree_leaves

from tests import test_save
from tests.cases import CALIBRATION, LOC, METRICS, NEW, OPERATORS, STEPS, Step, Y
from tests.test_save import FITTED
from torchregress import metrics
from torchregress.ensemble import laplace
from torchregress.inference import maximize_score, profile_interval
from torchregress.losses import GaussianNLLLoss

Call = Callable[..., Any]
#: They hold a network of the user: made in inference mode it cannot learn, and autocast is for it.
MODULES = {"MarginalRatioEstimator", "RatioPosterior", "FlowDistribution", "FlowDependence"}
LAYER = nn.Linear(3, 2)
BOX = [[-5.0, 5.0]] * 3
#: PyTorch's own Gaussian gives the last answer, with products in half precision under autocast.
GAUSSIANS = {"GaussianCopula", "ConditionalGaussianCopula", "IndependenceDependence"}


def _fit(fit: Call, ask: Call) -> Call:
    return lambda: ask(fit(test_save.Y))


def _step(step: Step, dtype: torch.dtype = torch.float32) -> Call:
    x, y, new, at = (t.to(dtype) for t in (*CALIBRATION, *NEW))
    return lambda: step.call(step.fit(x, y), new, at)


def _score(theta: Tensor, x: Tensor) -> Tensor:
    return -(x - theta).square().sum(-1)


LEARNT = {name: _fit(*pair) for name, pair in FITTED.items()}
LEARNT |= {name: _step(step) for name, step in STEPS.items()}
LEARNT |= {
    "laplace": lambda: laplace(LAYER, test_save.X, GaussianNLLLoss().distribution).scale_tril,
    "maximize_score": lambda: maximize_score(_score, test_save.X, BOX)[:2],
    "profile_interval": lambda: profile_interval(
        _score, test_save.X, test_save.X, torch.zeros(80), 0, BOX
    )[:2],
}
SCORES = METRICS | OPERATORS


def _answers(call: Call) -> list[Tensor]:
    torch.manual_seed(0)
    leaves = [t for t in tree_leaves(call()) if isinstance(t, (Tensor, float))]
    assert leaves
    return [torch.as_tensor(t).detach().clone() for t in leaves]


def _same(got: list[Tensor], want: list[Tensor], tol: float) -> None:
    torch.testing.assert_close(got, want, rtol=tol, atol=tol, equal_nan=True)


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("name", LEARNT)
def test_a_fit_learns_where_gradients_are_off(name: str, mode: Any) -> None:
    if mode is torch.inference_mode and name in MODULES:
        pytest.skip("PyTorch refuses to train a module that was made in inference mode")
    with mode():
        inside = _answers(LEARNT[name])
    _same(inside, _answers(LEARNT[name]), 1e-5)


@pytest.mark.parametrize("name", [*LEARNT, *SCORES])
def test_autocast_changes_no_number(name: str) -> None:
    if name in MODULES | {"laplace"}:
        pytest.skip("its network runs in half precision under autocast")
    x, y = LOC.float(), Y.float()
    call = LEARNT[name] if name in LEARNT else lambda: SCORES[name](x, y)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        inside = _answers(call)
    _same(inside, _answers(call), 0.02 if name in GAUSSIANS else 1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("name", [name for name in [*STEPS, *SCORES] if name != "tree_map"])
def test_half_precision_is_answered_in_single(name: str, dtype: torch.dtype) -> None:
    def call(dtype: torch.dtype) -> Call:
        x, y = LOC.to(dtype), Y.to(dtype)
        return _step(STEPS[name], dtype) if name in STEPS else lambda: SCORES[name](x, y)

    try:
        got = _answers(call(dtype))
    except NotImplementedError as error:
        assert "cholesky" in str(error)
        pytest.skip("PyTorch has no Gaussian with a covariance in half precision")
    _same(got, _answers(call(torch.float32)), 0.07)  # some cases compute their data in half


@pytest.mark.parametrize("name", ["mae", "mse", "r2", "bias", "nmad", "concordance_index"])
def test_many_rows_of_half_precision(name: str) -> None:
    g = torch.Generator().manual_seed(0)
    pred, y, w = (torch.rand(70_000, generator=g).half() for _ in range(3))
    score = getattr(metrics, name)
    extra = {} if name == "nmad" else {"weights": w}
    wide = {key: value.float() for key, value in extra.items()}
    got = score(pred, pred + y, **extra)  # sums beyond 65,504, the largest number of float16
    assert torch.equal(got, score(pred.float(), (pred + y).float(), **wide))


@pytest.mark.parametrize("name", [*FITTED, *STEPS])
def test_a_fit_keeps_no_graph_of_its_data(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if name in MODULES | {"ConformalRegressor", "JointRegion"}:
        pytest.skip("it holds what the user gave")
    x, y = (t.clone().requires_grad_() * 1.0 for t in (test_save.X, test_save.Y))
    monkeypatch.setattr(test_save, "X", x)
    monkeypatch.setattr(test_save, "PLANE", MultivariateNormal(x[:, :2], 0.3 * torch.eye(2)))
    if name in STEPS:
        fitted = STEPS[name].fit(*(t.clone().requires_grad_() * 1.0 for t in CALIBRATION))
    else:
        fitted = FITTED[name][0](y)
    copy.deepcopy(fitted)  # PyTorch refuses to copy a tensor with a graph
