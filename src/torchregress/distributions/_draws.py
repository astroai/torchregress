"""Draws in place of formulas, for the marginals and the moments that have none (private).

They come from a random stream of their own: equal predictions get equal draws, and the caller's
generators stay where they are.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, cast

import torch
from torch import Tensor
from torch.distributions import Distribution

from ..utils.numerics import seeded, traced
from .pytree import _draw, _draw_blocks, _lean


class _Stream:
    """A number of draws, and the random stream that they come from."""

    def __init__(self, name: str, n_samples: int, seed: int) -> None:
        self._now = ContextVar(name, default=(n_samples, seed))

    def get(self) -> tuple[int, int]:
        return self._now.get()

    @contextmanager
    def of(self, n_samples: int, part: int = 0) -> Generator[None]:
        """Within the block ``n_samples`` draws, independent for each ``part`` of a mixture."""
        if torch.compiler.is_compiling():  # it cannot set a context variable
            yield
            return
        token = self._now.set((n_samples, 97 * self.get()[1] + part))
        try:
            yield
        finally:
            self._now.reset(token)


MARGINALS = _Stream("torchregress_marginal_draws", 1000, 0x5DEECE66)
MOMENTS = _Stream("torchregress_moment_draws", 512, 0x2545F491)


def kept_draws(dist: Distribution) -> Tensor:
    """Draws ``[S, *batch, *event]`` for the marginals of ``dist``. It keeps them, so that every
    function sees the same ones and a flow is sampled once."""
    kept, (n_samples, seed) = vars(dist).get("_draws"), MARGINALS.get()
    if kept is None or len(kept) < n_samples:
        with torch.no_grad(), nullcontext() if traced() else seeded(seed % 2**63):
            kept = _draw(dist, n_samples)
        if not traced():
            vars(dist)["_draws"] = kept
    return cast(Tensor, kept)


def drawn_moments(
    dist: Distribution, covariance: bool = False
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Mean and variance ``[*batch, D]`` and, if asked, covariance ``[*batch, D, D]`` of draws of a
    distribution over ``D`` targets, which come in blocks. It keeps moments without gradients."""
    n_samples, seed = MOMENTS.get()
    kept: dict[Any, Any] = vars(dist).setdefault("_drawn", {})
    key = (n_samples, seed, torch.is_grad_enabled())
    if key in kept and not (covariance and kept[key][2] is None):
        return cast(tuple[Tensor, Tensor, Tensor | None], kept[key])
    lean = _lean(dist)
    draw = lean.rsample if lean.has_rsample and torch.is_grad_enabled() else lean.sample
    near = total = squares = products = torch.zeros(())
    with nullcontext() if traced() else seeded(seed % 2**63):
        for block in _draw_blocks(dist, n_samples):
            draws = draw(torch.Size((block.stop - block.start,)))
            if block.start == 0:
                near = draws.detach().mean(0)
                total = squares = products = near.new_zeros(())
            centred = (draws - near).movedim(0, -2)  # [*batch, S, D]
            total = total + centred.sum(-2)
            squares = squares + centred.square().sum(-2)
            if covariance:
                products = products + centred.mT @ centred
    off, k = total / n_samples, max(n_samples - 1, 1)
    variance = ((squares - total * off) / k).clamp_min(0.0)
    cov = (products - total.unsqueeze(-1) * off.unsqueeze(-2)) / k if covariance else None
    out = near + off, variance, cov
    if not (out[0].requires_grad or traced()):
        kept[key] = out
    return out
