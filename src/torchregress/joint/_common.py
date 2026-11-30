"""Private helpers shared by the modules of :mod:`torchregress.joint`."""

from __future__ import annotations

import copy
import math
import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

import numpy as np
import torch
from torch import Tensor, nn

from ..losses.known_covariance import known_covariance_gaussian_nll


def f64_device(device: Union[str, torch.device]) -> torch.device:
    """Device for float64 work on ``device``: the CPU for MPS, which has no float64."""
    device = torch.device(device)
    return torch.device("cpu") if device.type == "mps" else device


def to_f64(t: Tensor) -> Tensor:
    """Float64 copy of ``t`` on :func:`f64_device` of its device.

    Moved first, then cast: a single ``.to(device="cpu", dtype=torch.float64)`` of a
    strided MPS view returns wrong values (zeros for ``diagonal()``) on torch 2.14.
    """
    return t.to(f64_device(t.device)).to(torch.float64)


def target_index(dims: Union[int, Sequence[int]], event_dim: int) -> list[int]:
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


def mlp(
    in_dim: int, hidden: Sequence[int], out_dim: int, *, zero_last: bool = False
) -> nn.Sequential:
    """SiLU multilayer perceptron; ``zero_last`` zeroes the output layer's weight and bias."""
    layers: list[nn.Module] = []
    width = in_dim
    for h in hidden:
        layers += [nn.Linear(width, int(h)), nn.SiLU()]
        width = int(h)
    last = nn.Linear(width, out_dim)
    if zero_last:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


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


#: Devices on which :func:`train` takes a step without a host sync.
_DEFERRED_DEVICES: tuple[str, ...] = ("cuda", "mps")
#: On CUDA, capture the training step as a CUDA graph and replay it for every full batch.
#: Small networks are launch-bound there: on an H100 MIG slice a Gaussian head's step took
#: 5.4 ms eagerly, of which the GPU worked 0.4 ms, and 0.41 ms as a graph replay.
_CUDA_GRAPHS = True
_GRAPH_WARMUP = 3  # real steps on a side stream before the capture
_GRAPH_MIN_BATCHES = 8  # full batches per epoch below which the step is not captured


def _capture_step(step: Callable[[Tensor], None], idx: Tensor) -> Optional[Any]:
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
    optimizer: Literal["adam", "adamw"] = "adamw",
    weight_decay: float = 0.0,
    clip_norm: Optional[float] = None,
    skip_nonfinite: bool = False,
    include_initial: bool = False,
    name: str = "model",
) -> TrainResult:
    """Mini-batch training with early stopping on a validation loss.

    ``batch_loss`` takes positions ``[0, n_train)`` of a batch (a random
    permutation drawn from ``generator`` each epoch) and returns a scalar loss.
    The best validation checkpoint is restored and the module is left in eval
    mode.  ``include_initial`` makes the weights before the first step a
    candidate (so the result is never worse than the initial model on the
    validation rows).  ``skip_nonfinite`` skips batches whose loss is not
    finite; a warning reports skipped batches, and an error is raised when
    every batch was skipped.

    On CUDA and MPS a step does not wait for the device: each epoch's
    permutation is moved to the device once (the batch closures index device
    tensors), and with ``skip_nonfinite`` a non-finite loss sets the fused
    optimizer's ``found_inf`` flag on the device, which skips that step without
    reading the loss on the host.  On CUDA, after three real steps on a side
    stream, the whole step (loss, backward, clipping, optimizer) is captured as a
    CUDA graph and replayed for every full batch; the last, smaller batch of an
    epoch runs eagerly.  A step that cannot be captured (a host read inside
    ``batch_loss``, say) is trained eagerly.  On the CPU the loop is unchanged.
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
    device = params[0].device if params else torch.device("cpu")
    # Accelerators: no host sync per step (fused optimiser, device-side flag and order).
    deferred = device.type in _DEFERRED_DEVICES
    use_graph = (
        deferred
        and device.type == "cuda"
        and _CUDA_GRAPHS
        and n_train // batch_size >= _GRAPH_MIN_BATCHES
    )
    opt_cls = torch.optim.AdamW if optimizer == "adamw" else torch.optim.Adam
    opt: torch.optim.Optimizer
    if deferred:
        opt = opt_cls(params, lr=lr, weight_decay=weight_decay, fused=True, capturable=use_graph)
    else:
        opt = opt_cls(params, lr=lr, weight_decay=weight_decay)
    skipped = torch.zeros((), device=device) if deferred and skip_nonfinite else None
    flag = torch.zeros((), device=device) if skipped is not None else None
    if flag is not None:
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

    graph: Optional[Any] = None
    static_idx: Optional[Tensor] = None
    n_warm, stream = 0, None
    wait = 0
    for epoch in range(max_epochs):
        module.train()
        order = torch.randperm(n_train, generator=generator)
        if deferred:
            order = order.to(device)
        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            full = int(idx.numel()) == batch_size
            if graph is not None and static_idx is not None and full:
                static_idx.copy_(idx)
                graph.replay()
                result.n_steps += 1
                continue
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
                    continue
                opt.zero_grad(set_to_none=True)
                captured = _capture_step(device_step, idx)
                if captured is not None:
                    graph, static_idx = captured
                    graph.replay()  # this batch: the capture ran nothing
                    result.graphed = True
                    result.n_steps += 1
                    continue
                use_graph = False  # not capturable: eager from here on
            if deferred:
                opt.zero_grad(set_to_none=True)
                device_step(idx)
                result.n_steps += 1
                continue
            loss = batch_loss(idx)
            if skip_nonfinite and not bool(torch.isfinite(loss)):
                result.n_skipped += 1
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip_norm is not None:
                nn.utils.clip_grad_norm_(params, clip_norm)
            opt.step()
            result.n_steps += 1
        module.eval()
        with torch.no_grad():
            current = float(val_loss())
        result.history.append(current)
        if current < best - 1e-6:
            best, best_epoch, wait = current, epoch, 0
            best_state = copy.deepcopy(module.state_dict())
        else:
            wait += 1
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


def masked_gaussian_quadratic(
    resid: Tensor, covariance: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Quadratic form, log-determinant and dof of the observed sub-vector.

    For each row, with observed set :math:`O`,
    :math:`r_O^\top \Sigma_{OO}^{-1} r_O`, :math:`\log\lvert\Sigma_{OO}\rvert`
    and :math:`|O|`, from
    :func:`~torchregress.losses.known_covariance_gaussian_nll` (exact
    marginalisation of the masked targets).  ``resid`` is ``[n, d]`` or
    ``[n, S, d]`` (the ``S`` candidates of a row share its covariance and mask);
    ``covariance`` is ``[n, d, d]``; ``mask`` ``[n, d]`` (``True`` = observed).
    Outputs have the shape of ``resid`` without its last axis.

    The covariance is symmetrised first: a matrix that is symmetric only up to the
    rounding of its own dtype (``float32`` products, a covariance rescaled per target)
    would otherwise fail the symmetry check once it is upcast.
    """
    covariance = 0.5 * (covariance + covariance.mT)
    if resid.dim() == 2:
        out = known_covariance_gaussian_nll(resid, covariance, mask=mask)
        return out.chi2, out.log_det, out.dof
    n, s, d = resid.shape
    cov = covariance.unsqueeze(1).expand(n, s, d, d).reshape(n * s, d, d)
    rows = mask.unsqueeze(1).expand(n, s, d).reshape(n * s, d)
    out = known_covariance_gaussian_nll(resid.reshape(n * s, d), cov, mask=rows)
    return out.chi2.reshape(n, s), out.log_det.reshape(n, s), out.dof.reshape(n, s)


def safe_cholesky(cov: Tensor, max_rel_jitter: float = 1e-2) -> Tensor:
    """Cholesky factor of ``cov [..., d, d]``, adding diagonal jitter to rows that fail.

    Rows that factorise are untouched.  For the others, a jitter of
    ``16 eps``, then ten times more at each retry (relative to the row's mean
    diagonal), is added until they factorise; past ``max_rel_jitter`` a
    ``ValueError`` is raised.  Differentiable (the jitter is a constant).
    """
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


@contextmanager
def seeded(seed: int) -> Generator[None]:
    """Run a block with the torch RNGs seeded by ``seed``, restoring the caller's state after.

    ``torch.manual_seed`` seeds the CPU, CUDA and MPS generators; ``fork_rng`` saves and
    restores the first two, the MPS state is saved and restored here.
    """
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    mps_state = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            yield
    finally:
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)


#: Seed of Monte Carlo predictive moments inside :func:`fixed_moment_seed`; ``None`` (the
#: default) draws them from the caller's generators.
MOMENT_SEED: ContextVar[Optional[int]] = ContextVar("torchregress_joint_moment_seed", default=None)


@contextmanager
def fixed_moment_seed(seed: int) -> Generator[None]:
    """Within the block, Monte Carlo ``mean`` / ``covariance`` of predictives use ``seed``.

    They are then a function of the predictive alone (kept apart from the moments drawn
    from the caller's generators), which is what a fitted transform needs to give the
    same output for the same predictive.
    """
    token = MOMENT_SEED.set(seed)
    try:
        yield
    finally:
        MOMENT_SEED.reset(token)


def to_tensor(data: Any) -> Tensor:
    """``data`` as a tensor: a tensor (returned as it is) or anything NumPy reads.

    NumPy arrays, nested lists and numbers go through :func:`torch.as_tensor`.  Any
    other object that converts to an array (a pandas or polars frame or series, an
    xarray array) is converted by NumPy first; torch alone rejects a frame and reads
    a series element by element.  A read-only array is copied, so the tensor never
    aliases memory torch may not write to, and a column-major one (what a polars
    frame gives) is copied to row-major, so the same numbers give the same fit to the
    last bit whatever container they came in.
    """
    if isinstance(data, Tensor):
        return data
    if not isinstance(data, (np.ndarray, list, tuple, int, float, bool)) and hasattr(
        data, "__array__"
    ):
        data = np.asarray(data)
    if isinstance(data, np.ndarray) and not (data.flags.writeable and data.flags.c_contiguous):
        data = np.array(data, order="C")  # a writable, row-major copy
    return torch.as_tensor(data)
