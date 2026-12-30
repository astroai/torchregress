"""Two ways to write one law: limits set in turn or at once, a map and its inverse, noise added
before or after a map. Each pair gives the same scores, quantiles and moments."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.distributions import AffineTransform, Distribution, ExpTransform, Normal

import torchregress.metrics as metrics
from tests.test_units import LAWS, LEVELS, LOC, SCALE, TARGETS, N, Y, Z
from torchregress.distributions import (
    Empirical,
    cdf,
    censor,
    convolve,
    mixture,
    propagate,
    quantile,
    tree_map,
    truncate,
)

ZERO = torch.zeros((), dtype=torch.float64)
MIRROR, UNITS = AffineTransform(ZERO, ZERO - 1), AffineTransform(ZERO + 2, ZERO - 3)
OFFSET, EXP = AffineTransform(ZERO - 3, ZERO + 0.5), ExpTransform()


def _normal(scale: float) -> Normal:
    return Normal(ZERO, ZERO + scale)


# Name -> two laws that must be one, from any law, and where its targets go.
PAIRS: dict[str, tuple[Callable[[Any], Any], Callable[[Any], Any], Callable[[Tensor], Tensor]]] = {
    "truncate in turn": (
        lambda d: truncate(truncate(d, low=-1.0), high=1.2),
        lambda d: truncate(d, low=-1.0, high=1.2),
        lambda y: y.clamp(-0.99, 1.19),
    ),
    "censor in turn": (
        lambda d: censor(censor(d, high=1.2), low=-1.0),
        lambda d: censor(d, low=-1.0, high=1.2),
        lambda y: y.clamp(-1.0, 1.2),
    ),
    "truncate a mirror": (
        lambda d: truncate(propagate(MIRROR, d), low=-0.8, high=0.9),
        lambda d: propagate(MIRROR, truncate(d, low=-0.9, high=0.8)),
        lambda y: y.clamp(-0.79, 0.89),
    ),
    "censor other units": (
        lambda d: censor(propagate(UNITS, d), low=-4.0, high=5.0),
        lambda d: propagate(UNITS, censor(d, low=-1.0, high=2.0)),
        lambda y: (2.0 - 3.0 * y).clamp(-4.0, 5.0),
    ),
    "a map and its inverse": (
        lambda d: propagate(EXP.inv, propagate(EXP, d)),
        lambda d: d,
        lambda y: y,
    ),
    "units and back": (
        lambda d: propagate(UNITS.inv, propagate(UNITS, d)),
        lambda d: d,
        lambda y: y,
    ),
    "units in turn": (
        lambda d: propagate(OFFSET, propagate(UNITS, d)),
        lambda d: propagate(AffineTransform(ZERO - 2.0, ZERO - 1.5), d),
        lambda y: -2.0 - 1.5 * y,
    ),
    "a mixture with one part": (
        lambda d: mixture([d, Normal(LOC[:8] + 3, SCALE[:8])], torch.tensor([0.0, -math.inf])),
        lambda d: d,
        lambda y: y,
    ),
    "noise in turn": (
        lambda d: convolve(convolve(d, _normal(0.3)), _normal(0.4)),
        lambda d: convolve(d, _normal(0.5)),
        lambda y: y,
    ),
    "noise in other units": (
        lambda d: convolve(propagate(UNITS, d), _normal(0.9)),
        lambda d: propagate(UNITS, convolve(d, _normal(0.3))),
        lambda y: 2.0 - 3.0 * y,
    ),
}
RESULTS: dict[str, Callable[[Distribution, Tensor], Tensor]] = {
    "nll": lambda d, y: metrics.nll(d, y, reduction="none"),
    "crps": lambda d, y: metrics.crps(d, y, reduction="none"),
    "cdf": cdf,
    "quantiles": lambda d, y: quantile(d, torch.tensor([0.01, 0.5, 0.99], dtype=y.dtype)),
    "mean": lambda d, y: d.mean,
    "stddev": lambda d, y: d.stddev,
}


def _first(law: Distribution, n: int) -> Distribution:
    if isinstance(law, Empirical):
        return Empirical(law.samples[:, :n])
    return tree_map(lambda t: t[:n] if t.dim() and len(t) == N else t, law)


def _result(name: str, d: Distribution, y: Tensor) -> Tensor | None:
    try:
        return RESULTS[name](d, y)
    except NotImplementedError:  # no density, or no mean
        return None


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("name", PAIRS)
def test_two_ways_to_write_one_law(name: str, law: str) -> None:
    if law == "limited" and "noise" in name:
        pytest.skip("a limited prediction takes no noise")
    if law == "weighted draws" and name == "a mixture with one part":
        pytest.skip("the quantiles lie between two draws only if every part is made of draws")
    base = _first(LAWS[law](torch.ones((), dtype=torch.float64), LOC, SCALE, Z, LEVELS), 8)
    one, two, at = PAIRS[name]
    y = at(TARGETS.get(law, torch.clone)(Y[:8]))
    a, b = one(base), two(base)
    for f in RESULTS:
        got, want = (_result(f, d, y) for d in (a, b))
        assert (got is None) == (want is None), f
        if got is not None and want is not None:
            got, want = (torch.where(t.isfinite(), t, math.nan) for t in (got, want))
            torch.testing.assert_close(got, want, rtol=3e-4, atol=1e-4, equal_nan=True, msg=f)
