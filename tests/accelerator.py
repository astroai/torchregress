"""The device that the tests compare with the CPU: a GPU, or without one an emulated device.

A tensor on ``emulated:0`` keeps its numbers in a CPU tensor. An operation that mixes it with
tensors of the CPU fails, as on a GPU, so every machine finds a tensor that the library left behind.
``TORCHREGRESS_TEST_DEVICE`` names another device: ``mps`` for ``tests/test_device_parity.py`` on
the GPU of a Mac, or ``emulated`` on a machine with a GPU.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten
from torch.utils.backend_registration import _setup_privateuseone_for_python_backend

DEVICE = os.environ.get("TORCHREGRESS_TEST_DEVICE") or (
    "cuda" if torch.cuda.is_available() else "emulated"
)
# On a GPU too, these take tensors of both devices.
_COPIES = ("copy_", "_copy_from", "_to_copy")
_INDEXED = ("index", "index_put_", "_index_put_impl_")
_MIXED = (*_COPIES, *_INDEXED)
# The host waits for their result, or for its shape.
_READS = ("_local_scalar_dense", "equal", "nonzero", "masked_select", "_unique2")
_capturing = False


@contextmanager
def captured() -> Iterator[None]:
    """Capture a CUDA graph. The emulated device refuses then what a GPU does: to copy from the
    host, and to let the host read or wait for a value."""
    global _capturing
    if DEVICE == "cuda":
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            yield
        return
    yes = dict.fromkeys(("is_initialized", "is_current_stream_capturing"), lambda: True)
    with patch.multiple(torch.cuda, **yes):
        _capturing = True
        try:
            yield
        finally:
            _capturing = False


def _touches_the_host(name: str, leaves: list[Any], tensors: list[Tensor]) -> bool:
    devices = [v.device if isinstance(v, Tensor) else v for v in leaves]
    places = {v.type for v in devices if isinstance(v, torch.device)}
    chosen = name in _INDEXED and any(t.dtype == torch.bool for t in tensors[1:])
    return name in _READS or chosen or (name in _COPIES and len(places) > 1)


class _Emulated(Tensor):
    @staticmethod
    def __new__(cls, on_cpu: Tensor) -> _Emulated:
        out = Tensor._make_wrapper_subclass(
            cls,
            on_cpu.shape,
            strides=on_cpu.stride(),
            storage_offset=on_cpu.storage_offset(),
            dtype=on_cpu.dtype,
            device=torch.device("emulated", 0),
        )
        out.on_cpu = on_cpu
        return out

    __torch_function__ = torch._C._disabled_torch_function_impl

    @classmethod
    def __torch_dispatch__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        return _run(func, *args, **(kwargs or {}))

    def __repr__(self) -> str:
        return f"{self.on_cpu!r} on emulated:0"

    def tolist(self) -> Any:
        return self.on_cpu.tolist()


def _run(func: Any, *args: Any, **kwargs: Any) -> Any:
    """``func`` on the CPU tensors behind its arguments."""
    leaves, tree = tree_flatten((args, kwargs))
    tensors = [t for t in leaves if isinstance(t, Tensor)]
    name = func._schema.name.removeprefix("aten::")
    if _capturing and _touches_the_host(name, leaves, tensors):
        raise RuntimeError(f"{name} cannot be captured: the host waits for the device")
    if name not in _MIXED and any(isinstance(t, _Emulated) for t in tensors):
        if any(t.dim() and not isinstance(t, _Emulated) for t in tensors):
            raise RuntimeError(f"{name} got tensors on emulated:0 and on the CPU")

    def on_cpu(v: Any) -> Any:
        if isinstance(v, _Emulated):
            return v.on_cpu
        return torch.device("cpu") if isinstance(v, torch.device) else v

    inner = [on_cpu(v) for v in leaves]
    args, kwargs = tree_unflatten(inner, tree)
    out = func(*args, **kwargs)
    if any(v == torch.device("cpu") for v in leaves if isinstance(v, torch.device)):
        return out
    given = {id(i): v for i, v in zip(inner, leaves, strict=True) if isinstance(v, _Emulated)}

    def back(t: Any) -> Any:
        if not isinstance(t, Tensor):
            return t
        same = given.get(id(t))
        if same is None:
            return _Emulated(t)
        if same.shape != t.shape:  # resized in place
            same.data = _Emulated(t)
        return same

    return tree_map(back, out)


if DEVICE == "emulated":
    _setup_privateuseone_for_python_backend("emulated")
    _module = torch.get_device_module("emulated")  # it draws with the generator of the CPU
    _module.get_rng_state = lambda device: None
    _module.set_rng_state = lambda state, device: None
    _any = torch.library.Library("_", "IMPL")
    _any.fallback(_run, "PrivateUse1")
    _aten = torch.library.Library("aten", "IMPL")  # torch.tensor() calls this one directly
    _aten.impl("copy_", partial(_run, torch.ops.aten.copy_.default), "PrivateUse1")
