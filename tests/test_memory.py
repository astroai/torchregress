"""No operator, metric or post-hoc step needs memory that grows faster than the rows, and the draws
of joint distributions need none that grows faster than the targets. None of them, and no loss,
leaves tensors to Python's garbage collector."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.distributions import (
    Beta,
    Categorical,
    Distribution,
    MixtureSameFamily,
    MultivariateNormal,
    StudentT,
)
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from tests.cases import LOSSES, METRICS, OPERATORS, STEPS, UNITS, loss_call, rows
from torchregress.distributions import (
    FlowDistribution,
    QuantileDistribution,
    SkewNormal,
    SkewT,
    StudentTMixture,
    mixture,
    propagate,
    truncate,
)
from torchregress.joint import HPDScore, JointConformal, SklarJoint, as_joint
from torchregress.losses import FlowMatchingLoss
from torchregress.metrics import crps, energy_score, hpd_level
from torchregress.models import FlowMatchingMLP, create_flow_model

BLOCK = 1 << 16  # numbers


class _Peak(TorchDispatchMode):
    """The most bytes that the tensors made in the block held at once."""

    def __init__(self) -> None:
        super().__init__()
        self.held: dict[int, int] = {}
        self.bytes = 0

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if isinstance(t, Tensor) and t.untyped_storage()._cdata not in self.held:
                storage = t.untyped_storage()
                self.held[storage._cdata] = storage.nbytes()
                weakref.finalize(storage, self.held.pop, storage._cdata, None)
                self.bytes = max(self.bytes, sum(self.held.values()))
        return out


@pytest.fixture(autouse=True)
def _small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", BLOCK)


def _peak(call: Callable[..., Any], *args: Any) -> int:
    with _Peak() as peak:
        call(*args)
    return peak.bytes


def _left(call: Callable[..., Any], *args: Any) -> int:
    """Bytes of the tensors that ``call(*args)`` leaves in reference cycles. They stay until the
    garbage collector of Python runs. It counts objects, not bytes: on a GPU they can fill the
    memory first."""
    call(*args)  # the first call imports modules
    gc.freeze()  # look only at what the next one makes
    gc.disable()
    try:
        result = call(*args)
        gc.set_debug(gc.DEBUG_SAVEALL)
        gc.collect()
        del result
        return sum(t.untyped_storage().nbytes() for t in gc.garbage if isinstance(t, Tensor))
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.enable()
        gc.unfreeze()


@pytest.mark.parametrize("name", LOSSES)
def test_losses(name: str) -> None:
    """A cycle would hold the graph of a whole training step."""
    loss, args, kwargs = loss_call(name)
    first = args[0].clone().requires_grad_()
    assert _left(lambda: loss(first, *args[1:], **kwargs).sum().backward()) == 0


INTEGRALS = {
    "skew normal": (lambda a: SkewNormal(a, 1.0, a), 5_000),
    "skew t": (lambda a: SkewT(a, 1.0, a, 4.0), 5_000),
    "skew t between limits": (lambda a: truncate(SkewT(a, 1.0, a, 4.0), low=-1.0), 30_000),
    "beta between limits": (lambda a: truncate(Beta(2.0 + a, 3.0), high=0.8), 100_000),
    "student between limits": (lambda a: truncate(StudentT(4.0 + a, a), low=-1.0), 100_000),
}


@pytest.mark.parametrize("name", INTEGRALS)
def test_what_the_graph_of_a_score_keeps(name: str) -> None:
    """The CDF of these laws is an integral, and their CRPS takes hundreds of values of it. The
    graph holds a few numbers for each value, not all that the integral needs."""
    law, most = INTEGRALS[name]
    a, kept = torch.linspace(-0.5, 0.9, 50).requires_grad_(), {}

    def keep(t: Tensor) -> Tensor:
        kept[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes() // 4
        return t

    with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
        score = crps(law(a), torch.full((50,), 0.4), reduction="none")
    assert sum(kept.values()) < most * 50
    assert torch.autograd.grad(score.sum(), a)[0].isfinite().all()


@pytest.mark.parametrize("name", [*OPERATORS, *METRICS])
def test_calls(name: str) -> None:
    call = (OPERATORS | METRICS)[name]
    few, many = (
        (torch.linspace(-0.5, 1.0, n), torch.linspace(-1.47, 2.03, n)) for n in (1000, 4000)
    )
    assert _peak(call, *many) < 5 * _peak(call, *few)
    assert _left(call, *few) == 0


@pytest.mark.parametrize("name", STEPS)
def test_post_hoc_steps(name: str) -> None:
    fit, call = STEPS[name].fit, STEPS[name].call
    few, many = rows(1000, 1), rows(4000, 1)
    fitted = fit(*few)
    assert _peak(fit, *many) < 5 * _peak(fit, *few)
    assert _peak(call, fit(*many), *many) < 5 * _peak(call, fitted, *few)
    assert _left(fit, *few) == _left(call, fitted, *few) == 0


@pytest.mark.parametrize("flow_type", ["nsf", "maf"])
def test_draws_of_a_flow(flow_type: str) -> None:
    """The transforms that a flow makes for each draw keep their inverses."""
    size: Any = {"n_transforms": 2, "hidden_dims": [16, 16]}
    dist = FlowDistribution(create_flow_model(6, 16, flow_type, **size), torch.randn(32, 16))
    assert _left(dist.sample, (64,)) == 0


D = 32


def _normal(*k: int) -> MultivariateNormal:
    return MultivariateNormal(torch.zeros(8, *k, D), scale_tril=torch.eye(D).repeat(8, *k, 1, 1))


def _bumps(form: str) -> StudentTMixture:
    factor = {form: torch.eye(D).repeat(8, 3, 1, 1)}
    return StudentTMixture(torch.zeros(8, 3), torch.zeros(8, 3, D), df=5.0, **factor)


def _copula() -> SklarJoint:
    levels = torch.linspace(0.05, 0.95, 19)
    return SklarJoint(QuantileDistribution(levels, levels.logit().expand(8, D, -1)), _normal())


# Eight rows of ``D`` targets, with a matrix ``[D, D]`` for each row.
JOINT_LAWS: dict[str, Callable[[], Distribution]] = {
    "normal": _normal,
    "normal in other units": lambda: propagate(UNITS, _normal()),
    "mixture of torch": lambda: MixtureSameFamily(Categorical(torch.ones(8, 3)), _normal(3)),
    "mixture of two families": lambda: mixture([_normal(), _bumps("scale_tril")]),
    "mixture, scale": lambda: _bumps("scale_tril"),
    "mixture, precision": lambda: _bumps("precision_tril"),
    "copula": _copula,
}


@pytest.mark.parametrize("name", JOINT_LAWS)
def test_draws_of_many_targets(name: str) -> None:
    """They stay within a few blocks: a matrix for each of the 64 draws would fill eight."""
    law = JOINT_LAWS[name]()
    y = as_joint(law).sample()
    region = JointConformal(0.5, HPDScore(64)).fit(law, y).region(law)
    calls = [
        lambda: as_joint(law).sample((64,)),
        lambda: energy_score(law, y, n_samples=64),
        lambda: hpd_level(law, y, n_samples=64),
        lambda: region.log_volume(64),
        lambda: region.sample((32,)),
    ]
    assert max(_peak(call) for call in calls) < 3 * BLOCK * 4  # bytes


def test_flow_matching() -> None:
    """Its network holds hundreds of numbers for each draw: at once, these rows would fill ten
    blocks."""
    dist = FlowMatchingLoss(FlowMatchingMLP(2, 4), 2, n_steps=2).distribution(torch.zeros(1000, 4))
    y = dist.sample()
    with torch.no_grad():
        assert _peak(dist.sample) < 3 * BLOCK * 4  # bytes
        assert _peak(dist.log_prob, y) < 3 * BLOCK * 4
