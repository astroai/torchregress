"""Private helpers shared by the modules of :mod:`torchregress.joint`."""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import torch
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode

T = TypeVar("T")


def target_index(dims: int | Sequence[int], event_dim: int) -> list[int]:
    """Validate a target index (an int or distinct ints in ``[0, event_dim)``)."""
    out = [int(dims)] if isinstance(dims, int) else [int(i) for i in dims]
    if not out:
        raise ValueError("dims must name at least one target")
    if len(set(out)) != len(out):
        raise ValueError(f"dims must be distinct, got {out}")
    for i in out:
        if not 0 <= i < event_dim:
            raise ValueError(f"target index {i} is outside [0, {event_dim})")
    return out


def sample_shape_of(sample_shape: Any) -> torch.Size:
    """``sample_shape`` as a ``torch.Size``."""
    if isinstance(sample_shape, int):
        raise TypeError(f"sample_shape must be a tuple such as ({sample_shape},)")
    return torch.Size(sample_shape)


class _CopiesGoTo(TorchFunctionMode):
    """While it is active, ``copy.deepcopy`` puts the tensors that it copies on ``device``."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device

    def __torch_function__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: Any = None
    ) -> Any:
        copying = func is Tensor.__deepcopy__
        out = args[0].detach() if copying else func(*args, **(kwargs or {}))
        return out.to(self.device) if isinstance(out, Tensor) else out


def copied_to(held: T, device: torch.device) -> T:
    """A copy of any object with its tensors on ``device``, also those in the networks of a flow,
    which are no leaves of its pytree."""
    with _CopiesGoTo(device):
        return copy.deepcopy(held)


def flat_draws(y: Tensor) -> Tensor:
    """``[*S, n, d] -> [S, n, d]`` with ``S`` the product of the leading axes (1 for ``[n, d]``)."""
    return y.reshape(-1, *y.shape[-2:])


@dataclass
class TrainResult:
    """Outcome of :func:`train`."""

    best_epoch: int
    best: float
    initial: float
    history: list[float] = field(default_factory=list)
    n_steps: int = 0
    n_skipped: int = 0
    graphed: bool = False  # full batches ran as a CUDA graph replay


#: On CUDA, capture the training step as a CUDA graph and replay it for every full batch.
#: Small networks are launch-bound there: on an H100 MIG slice a Gaussian head's step took
#: 5.4 ms eagerly, of which the GPU worked 0.4 ms, and 0.41 ms as a graph replay.
_CUDA_GRAPHS = True
_GRAPH_WARMUP = 3  # real steps on a side stream before the capture
_GRAPH_MIN_BATCHES = 8  # full batches per epoch below which the step is not captured
#: The trained model is an average of the weights over about the last ``1 / _RECENT`` of the steps.
_RECENT = 8


def _capture_step(step: Callable[[Tensor], None], idx: Tensor) -> Any | None:
    """Capture ``step`` on a static copy of ``idx``; ``None`` when the step cannot be captured.

    The capture runs nothing, so the caller replays the graph once for this batch.
    """
    static_idx = idx.clone()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            step(static_idx)
    except Exception:  # a host read or an unsupported op in the step: train eagerly
        torch.cuda.synchronize()
        return None
    return graph, static_idx


def train(
    module: nn.Module,
    batch_loss: Callable[[Tensor], Tensor],
    n_train: int,
    val_loss: Callable[[], Tensor],
    *,
    max_epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    generator: torch.Generator,
    weight_decay: float = 0.0,
    clip_norm: float | None = None,
    skip_nonfinite: bool = False,
    include_initial: bool = False,
    name: str = "model",
) -> TrainResult:
    """Mini-batch training by AdamW with early stopping on a validation loss.

    ``batch_loss`` takes positions ``[0, n_train)`` of a batch (a random
    permutation drawn from ``generator`` each epoch) and returns a scalar loss.
    What is validated, and returned at its best, is an average of the weights:
    at a constant rate the last weights are noisy.  Step ``t`` enters it with
    weight ``k / (t + k - 1)`` (Shamir and Zhang 2013, arXiv:1212.1824), so that it
    spans about the last ``1 / k`` of the steps, however long the training.  The
    module is left in eval mode.  ``include_initial`` makes the weights before the
    first step a candidate (so the result is never worse than the initial model on the
    validation rows).  ``skip_nonfinite`` skips batches whose loss is not
    finite; a warning reports skipped batches, and an error is raised when
    every batch was skipped.

    A step does not wait for the device: each epoch's permutation is moved to the device
    once (the batch closures index device tensors), and with ``skip_nonfinite`` a
    non-finite loss sets the fused optimizer's ``found_inf`` flag on the device, which
    skips that step without reading the loss on the host.  On CUDA, after three real steps
    on a side stream, the whole step (loss, backward, clipping, optimizer) is captured as a
    CUDA graph and replayed for every full batch; the last, smaller batch of an
    epoch runs eagerly.  A step that cannot be captured (a host read inside
    ``batch_loss``, say) is trained eagerly.
    """
    module.eval()
    best_epoch, best, initial = -1, math.inf, math.nan
    if include_initial:
        with torch.no_grad():
            best = initial = float(val_loss())
    best_state = copy.deepcopy(module.state_dict())
    result = TrainResult(best_epoch=best_epoch, best=best, initial=initial)
    if max_epochs <= 0:
        module.load_state_dict(best_state)
        module.eval()
        return result
    params = list(module.parameters())
    device = params[0].device
    use_graph = (
        device.type == "cuda" and _CUDA_GRAPHS and n_train // batch_size >= _GRAPH_MIN_BATCHES
    )
    opt = torch.optim.AdamW(
        params, lr=lr, weight_decay=weight_decay, fused=True, capturable=use_graph
    )
    flag = skipped = None
    if skip_nonfinite:
        flag, skipped = torch.zeros(2, device=device)
        setattr(opt, "found_inf", flag)  # the fused step skips itself while the flag is set

    def device_step(idx: Tensor) -> None:
        """One step without a host read (``opt.zero_grad`` is the caller's)."""
        loss = batch_loss(idx)
        if flag is not None and skipped is not None:
            bad = (~torch.isfinite(loss.detach())).to(flag.dtype)
            flag.copy_(bad)
            skipped.add_(bad)
        loss.backward()
        if clip_norm is not None:
            nn.utils.clip_grad_norm_(params, clip_norm)
        opt.step()

    graph: Any | None = None
    static_idx: Tensor | None = None
    n_warm, stream = 0, None

    def step(idx: Tensor) -> None:
        """One step on the batch ``idx``: replayed, captured or eager."""
        nonlocal graph, static_idx, use_graph, n_warm, stream
        full = int(idx.numel()) == batch_size
        if graph is not None and static_idx is not None and full:
            static_idx.copy_(idx)
            graph.replay()
            result.n_steps += 1
            return
        if use_graph and graph is None and full:
            if n_warm < _GRAPH_WARMUP:  # real steps, on a side stream as capture needs
                stream = stream or torch.cuda.Stream(device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    opt.zero_grad(set_to_none=True)
                    device_step(idx)
                torch.cuda.current_stream(device).wait_stream(stream)
                n_warm += 1
                result.n_steps += 1
                return
            opt.zero_grad(set_to_none=True)
            captured = _capture_step(device_step, idx)
            if captured is not None:
                graph, static_idx = captured
                graph.replay()  # this batch: the capture ran nothing
                result.graphed = True
                result.n_steps += 1
                return
            use_graph = False  # not capturable: eager from here on
        opt.zero_grad(set_to_none=True)
        device_step(idx)
        result.n_steps += 1

    # The parameters, and buffers such as the statistics of a batch normalization.
    state = [t for t in module.state_dict(keep_vars=True).values() if t.is_floating_point()]
    average = [t.detach().clone() for t in state]
    current_state = [t.detach().clone() for t in state]
    n_seen = wait = 0
    for epoch in range(max_epochs):
        module.train()
        order = torch.randperm(n_train, generator=generator).to(device)
        for start in range(0, n_train, batch_size):
            step(order[start : start + batch_size])
            n_seen += 1
            with torch.no_grad():
                torch._foreach_lerp_(average, state, _RECENT / (n_seen + _RECENT - 1))
        module.eval()
        with torch.no_grad():
            torch._foreach_copy_(current_state, state)
            torch._foreach_copy_(state, average)
            current = float(val_loss())
            better = current < best - 1e-6
            if better:
                best, best_epoch = current, epoch
                best_state = copy.deepcopy(module.state_dict())
            torch._foreach_copy_(state, current_state)
        result.history.append(current)
        wait = 0 if better else wait + 1
        if wait >= patience:
            break
    if skipped is not None:
        result.n_skipped = int(skipped.item())
        result.n_steps -= result.n_skipped
    if result.n_skipped:
        if result.n_steps == 0:
            raise RuntimeError(
                f"training {name}: the loss was not finite on any of the "
                f"{result.n_skipped} batches, so no step was taken"
            )
        warnings.warn(
            f"training {name}: skipped {result.n_skipped} of "
            f"{result.n_skipped + result.n_steps} batches with a non-finite loss",
            RuntimeWarning,
            stacklevel=3,
        )
    if not math.isfinite(best):  # no epoch (nor the initial state) had a finite one
        raise RuntimeError(
            f"training {name}: the validation loss was not finite in any of the "
            f"{len(result.history)} epochs"
        )
    module.load_state_dict(best_state)
    module.eval()
    result.best_epoch, result.best = best_epoch, best
    return result
