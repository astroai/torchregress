"""Predictive distribution of a conditional normalizing flow."""

from __future__ import annotations

import gc
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any, cast

import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn
from torch.distributions import Distribution, Independent, constraints
from torch.nn.functional import pad

from .._zuko import NormalizingFlow
from ..utils.numerics import normal_cdf, normal_icdf, row_blocks, to_tensor
from ._support import Integrated, is_a, unchecked
from ._univariate import _from_normal_scores, _normal_scores
from .operators import _register_marginal
from .pytree import _register, _widest

__all__ = ["FlowDistribution"]

# Sets the size of a block: a spline flow holds dozens of numbers for each that goes through it.
# Much of what its inverse builds is garbage that is only freed when a block ends, and on a CPU
# larger blocks are slower too. A flow may have a number of its own, ``held``.
_HELD = 16


@contextmanager
def _collect_transform_cycles() -> Generator[None]:
    """Free the reference cycles that inverting freshly built transforms leaves behind.

    ``Transform.inv`` of torch caches the inverse, which refers back to the transform, so each
    of the transforms that zuko builds per call and per autoregressive pass keeps its parameter
    tensors (about 11 KiB per 6-D draw) until Python's cyclic collector runs. That one counts
    objects, not bytes, so on a GPU the garbage can fill the memory first. Automatic collection
    is paused inside the block, whose objects then all stay in the youngest generation, and only
    that generation is collected at its end.
    """
    if torch.compiler.is_compiling():  # a compiled graph builds no Python objects per call
        yield
        return
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()
        gc.collect(0)


class FlowDistribution(Integrated, NormalizingFlow):  # type: ignore[misc]
    r"""The distribution over ``D`` targets that a flow gives for each row of its context.

    .. math::

        \log p(y \mid c) = \log p_Z\bigl(f_c(y)\bigr)
            + \log \left| \det \frac{\partial f_c(y)}{\partial y} \right|

    ``sample``, and ``log_prob`` under ``torch.no_grad()``, work in blocks, so their memory does
    not grow with the number of draws or rows. With one target the CDF, the quantiles and the
    moments are exact. With several, the ``mean`` and the ``covariance_matrix`` are those of 512
    draws, and the marginals those of 1,000 (:func:`~torchregress.distributions.marginal`).

    Args:
        flow: A conditional flow such as
            :func:`~torchregress.models.create_flow_model` returns, or any
            :class:`zuko.flows.Flow` over a vector of targets.
        context: Context of each row, ``[*batch, C]``. The rows of an unconditional flow
            share one distribution, and ``C`` may be 0.

    Example:
        >>> import torch
        >>> from torchregress.distributions import FlowDistribution, interval
        >>> from torchregress.models import create_flow_model
        >>> flow = create_flow_model(n_targets=1, context_dim=3)
        >>> dist = FlowDistribution(flow, torch.randn(5, 3))
        >>> dist.sample((100,)).shape, dist.log_prob(torch.zeros(5, 1)).shape
        (torch.Size([100, 5, 1]), torch.Size([5]))
        >>> low, high = interval(dist, alpha=0.1)
        >>> low.shape
        torch.Size([5, 1])
    """

    support = constraints.real_vector

    def __init__(self, flow: nn.Module, context: ArrayLike) -> None:
        weight, context = _widest(flow.parameters()), to_tensor(context)
        self._dtype = context.dtype if weight is None else weight.dtype
        self.flow, self.context = flow, context.to(self._dtype)
        # create_flow_model records the size of the context; an unconditional flow reads none.
        given = self.context[..., :0] if getattr(flow, "context", None) == 0 else self.context
        with unchecked():
            law = cast(Any, flow)(given)
        super().__init__(law.transform, law.base)

    def expand(self, batch_shape: Any, _instance: Any = None) -> FlowDistribution:
        shape = torch.Size(batch_shape)
        return FlowDistribution(self.flow, self.context.expand(shape + self.context.shape[-1:]))

    @property
    def _held(self) -> int:
        """About how many numbers the flow holds for each vector of targets."""
        return int(getattr(self.flow, "held", _HELD * self.event_shape.numel()))

    def _in_blocks(self, n: int, fn: Callable[[FlowDistribution, slice, slice], Tensor]) -> Tensor:
        """``fn(law, draws, rows)`` for blocks of ``n`` draws and of rows, put together."""
        context, parts = self.context[None].flatten(0, -2), []
        for rows in row_blocks(len(context), n * self._held):
            out = []
            for draws in row_blocks(n, self._held):
                with _collect_transform_cycles():
                    law = FlowDistribution(self.flow, context[rows])
                    out.append(fn(law, draws, rows))
                    del law
            parts.append(torch.cat(out))
        return torch.cat(parts, dim=1)

    def _through(self, fn: Callable[[NormalizingFlow, Tensor], Tensor], value: Tensor) -> Tensor:
        """``fn(self, value)``, in blocks if no gradient is recorded."""
        value = value.to(self._dtype)
        shape = torch.broadcast_shapes(value.shape[:-1], self.batch_shape)
        with unchecked():
            if not shape.numel():  # torch cannot add up a determinant without rows: take one row
                context = pad(self.context[None].flatten(0, -2), (0, 0, 0, 1))[-1:]
                one = fn(FlowDistribution(self.flow, context), value.new_zeros(1, value.shape[-1]))
                return one[:0].reshape(shape + one.shape[1:])
            blocks = row_blocks(shape.numel(), self._held)
            if torch.is_grad_enabled() or len(blocks) < 2:
                return fn(self, value)
            value = value.expand(*shape, -1).reshape(-1, self.batch_shape.numel(), value.shape[-1])
            out = self._in_blocks(len(value), lambda law, draws, rows: fn(law, value[draws, rows]))
        return out.reshape(shape + out.shape[2:])

    def log_prob(self, value: Tensor) -> Tensor:
        return self._through(NormalizingFlow.log_prob, value)

    def _to_base(self, value: Tensor) -> Tensor:
        return self._through(lambda law, y: law.transform(y), value)

    def _from_base(self, value: Tensor) -> Tensor:
        return self._through(lambda law, u: law.transform.inv(u), value)

    @torch.no_grad()
    def sample(self, sample_shape: Any = torch.Size()) -> Tensor:
        shape = torch.Size(sample_shape)
        out = self._in_blocks(
            shape.numel(), lambda law, draws, rows: law.rsample((draws.stop - draws.start,))
        )
        return out.reshape(shape + self.batch_shape + self.event_shape)


_register(
    FlowDistribution,
    lambda d: (("context",), [d.context], d.flow),
    lambda children, flow: FlowDistribution(flow, children[0]),
)


class _FlowMarginal(Integrated):
    """The one target of a flow, with its exact CDF and quantiles (private)."""

    arg_constraints: dict[str, constraints.Constraint] = {}
    has_rsample = True

    def __init__(self, joint: FlowDistribution) -> None:
        self.joint = joint
        base = joint.base
        while is_a(base, Independent):
            base = base.base_dist
        self._base = base
        super().__init__(joint.batch_shape, torch.Size(), validate_args=False)

    @constraints.dependent_property
    def support(self) -> constraints.Constraint:
        return constraints.real

    def expand(self, batch_shape: Any, _instance: Any = None) -> _FlowMarginal:
        return _FlowMarginal(self.joint.expand(batch_shape))

    def log_prob(self, value: Tensor) -> Tensor:
        return self.joint.log_prob(value.unsqueeze(-1))

    def _to_normal(self, y: Tensor) -> Tensor:
        u = self.joint._to_base(y.unsqueeze(-1))  # every layer increases in its target
        return _normal_scores(self._base, u).squeeze(-1)

    def _from_normal(self, z: Tensor) -> Tensor:
        u = _from_normal_scores(self._base, z.unsqueeze(-1))
        return self.joint._from_base(u).squeeze(-1)

    def cdf(self, value: Tensor) -> Tensor:
        return normal_cdf(self._to_normal(value))

    def icdf(self, value: Tensor) -> Tensor:
        return self._from_normal(normal_icdf(value))

    def rsample(self, sample_shape: Any = torch.Size()) -> Tensor:
        return cast(Tensor, self.joint.rsample(sample_shape)).squeeze(-1)

    def sample(self, sample_shape: Any = torch.Size()) -> Tensor:
        return self.joint.sample(sample_shape).squeeze(-1)


_register(
    _FlowMarginal,
    lambda d: (("joint",), [d.joint], None),
    lambda children, context: _FlowMarginal(children[0]),
)


@_register_marginal(FlowDistribution)
def _marginal_flow(d: FlowDistribution, idx: list[int], squeeze: bool) -> Distribution | None:
    if d.event_shape != (1,):
        return None
    return _FlowMarginal(d) if squeeze else d
