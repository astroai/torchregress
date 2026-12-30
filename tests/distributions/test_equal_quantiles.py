"""Predictions with several equal quantiles, as boosted trees give them for an amount that is often
zero: their value is a point mass in every function, under a map, in a mixture and between limits,
although the prediction has a density there."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import pytest
import torch
from torch import Tensor
from torch.distributions import Distribution
from torch.distributions.transforms import (
    AffineTransform,
    ComposeTransform,
    ExpTransform,
    PowerTransform,
    SigmoidTransform,
    Transform,
)

from torchregress.calibration import PITCalibrator
from torchregress.conformal import CTI, DistributionalConformal
from torchregress.distributions import (
    QuantileDistribution,
    cdf,
    censor,
    contains,
    interval,
    mixture,
    propagate,
    quantile,
    tree_map,
    truncate,
)
from torchregress.distributions._support import atoms, log_density
from torchregress.distributions._univariate import _cdf_ends, _normal_scores, _quantile
from torchregress.metrics import crps, nll

F64 = torch.float64
LEVELS = [0.02, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98]
ROWS = [
    [-2.0, -1.2, -0.5, -0.1, 0.3, 0.6, 0.8, 1.1, 1.8, 2.6, 4.0],  # all apart
    [-2.0, -1.2, -0.5, 0.3, 0.3, 0.3, 0.3, 1.1, 1.8, 2.6, 4.0],
    [-1.0, -0.5, -0.5, -0.5, 0.1, 0.4, 0.9, 0.9, 0.9, 1.7, 3.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 1.1, 2.0, 4.0],  # equal up to an end
    [-3.0, -2.0, -1.4, -0.9, -0.3, 0.2, 0.6, 1.5, 1.5, 1.5, 1.5],
    [0.0, 0.0, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 1.0, 1.0],
]
MAPS: dict[str, Transform] = {
    "1/2 + 3 Y": AffineTransform(0.5, 3.0),
    "1/2 - 2 Y": AffineTransform(0.5, -2.0),
    "exp Y - 1": ComposeTransform([ExpTransform(), AffineTransform(-1.0, 1.0)]),
    "1 / exp Y": ComposeTransform([ExpTransform(), PowerTransform(torch.tensor(-1.0))]),
    "sigmoid Y": SigmoidTransform(),
}
#: How a prediction with the numbers ``x`` at even probabilities is composed, and those numbers of
#: the result, of which some are NaN if they are cut off.
STEPS: dict[
    str, tuple[Callable[[Distribution, Transform], Distribution], Callable[[Tensor], Tensor]]
] = {
    "map": (lambda d, t: propagate(t, d), lambda x: x),
    "mixture, map": (
        lambda d, t: propagate(t, mixture([d, tree_map(lambda v: v.flip(0), d)])),
        lambda x: torch.cat([x, x.flip(1)]),
    ),
    "map, mixture": (
        lambda d, t: mixture([propagate(t, d), propagate(t, tree_map(lambda v: v.flip(0), d))]),
        lambda x: torch.cat([x, x.flip(1)]),
    ),
    "limits, map": (
        lambda d, t: propagate(t, censor(d, low=0.0, high=0.9)),
        lambda x: x.clamp(0.0, 0.9),
    ),
    "range, map": (
        lambda d, t: propagate(t, truncate(d, low=0.0, high=0.9)),
        lambda x: torch.where((x >= 0.0) & (x <= 0.9), x, math.nan),
    ),
}


def _prediction(
    dtype: torch.dtype = F64, rows: Sequence[Sequence[float]] = ROWS
) -> QuantileDistribution:
    levels = torch.tensor(LEVELS, dtype=dtype).expand(len(rows), -1)
    return QuantileDistribution(levels, torch.tensor(rows, dtype=dtype))


def _even_numbers(d: QuantileDistribution) -> Tensor:
    """The quantiles at 20,001 even probabilities, ``[20_001, rows]``."""
    even = (torch.arange(20_001, dtype=F64) + 0.5) / 20_001
    return d.icdf(even[:, None].expand((-1,) + d.batch_shape))


def _places(d: QuantileDistribution) -> Tensor:
    """Every number among the quantiles, and one below, between and above them, for each row."""
    more = torch.tensor([-0.7, 1.3, 5.0], dtype=d.values.dtype)
    return torch.cat([d.values.unique(), more])[:, None].expand(-1, len(ROWS))


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("units", MAPS)
@pytest.mark.parametrize("name", STEPS)
def test_probabilities_and_quantiles_of_compositions(
    name: str, units: str, dtype: torch.dtype
) -> None:
    t, (compose, numbers), d = MAPS[units], STEPS[name], _prediction(dtype)
    law, at, x = compose(d, t), _places(d), numbers(_even_numbers(_prediction()))
    n, x = x.isfinite().sum(0), x.nan_to_num(math.inf).T.contiguous().sort().values
    # Up to the rounding of the places in single precision.
    less, more = (
        torch.searchsorted(x, at.T.double().contiguous() + e).T / n.double() for e in (-1e-6, 1e-6)
    )
    below, upto = _cdf_ends(law, t(at))
    want = (less, more) if t.sign > 0 else (1.0 - more, 1.0 - less)
    torch.testing.assert_close(below.double(), want[0], rtol=0.0, atol=3e-4)
    torch.testing.assert_close(upto.double(), want[1], rtol=0.0, atol=3e-4)
    slack = 1e-12 if dtype == F64 else 1e-5
    torch.testing.assert_close(cdf(law, t(at)), upto, rtol=0.0, atol=slack)

    # A value is the quantile of every probability of its step, exactly.
    wide = upto - below > 1e-3
    assert int(wide.any(0).sum()) >= 4  # all rows but the first, and one whose value is cut off
    for share in (0.01, 0.5, 0.99):
        assert torch.equal(_quantile(law, torch.lerp(below, upto, share))[wide], t(at)[wide])
    q = torch.linspace(0.01, 0.99, 99, dtype=dtype)
    below, upto = _cdf_ends(law, quantile(law, q))
    q = q[:, None]
    assert bool(((below <= q + 10 * slack) & (q <= upto + 10 * slack)).all())


@pytest.mark.parametrize("name", STEPS)
def test_the_crps_of_compositions(name: str) -> None:
    """Against that of the even numbers: E|X - y| - E|X - X'| / 2."""
    d, (compose, numbers) = _prediction(rows=[*ROWS, [0.0] * 11]), STEPS[name]
    for t in MAPS.values():
        x = t(numbers(_even_numbers(d)))
        for at in (0.0, 0.3, 0.6):
            y = t(torch.full(d.batch_shape, at, dtype=F64))
            want = []
            for row, one in zip(x.T, y, strict=True):
                row = row[row.isfinite()].sort().values
                order = 2.0 * torch.arange(len(row)) + 1.0 - len(row)
                want.append((row - one).abs().mean() - (order * row).mean() / len(row))
            got = crps(compose(d, t), y, reduction="none")
            torch.testing.assert_close(got, torch.stack(want), rtol=2e-3, atol=1e-5)


@pytest.mark.parametrize("name", ["map", "mixture, map", "map, mixture"])
def test_the_score_of_a_step_is_that_of_its_middle(name: str) -> None:
    """Copulas need one normal score for each target."""
    d = _prediction()
    for t in MAPS.values():
        law, y = STEPS[name][0](d, t), t(_places(d))
        assert atoms(law) == 0
        middle = 0.5 * sum(_cdf_ends(law, y))
        torch.testing.assert_close(torch.special.ndtr(_normal_scores(law, y)), middle)


def test_a_limit_at_the_value_of_several_quantiles() -> None:
    d, zero = _prediction(), torch.zeros(len(ROWS), dtype=F64)
    below, upto = _cdf_ends(d, zero)
    torch.testing.assert_close(log_density(censor(d, low=0.0), zero), upto.log())
    torch.testing.assert_close(log_density(censor(d, high=0.0), zero), (1.0 - below).log())
    kept = truncate(d, low=0.0)  # P(Y >= 0) has all of the zeros
    torch.testing.assert_close(cdf(kept, zero), (upto - below) / (1.0 - below))


@pytest.mark.parametrize("name", STEPS)
def test_gradients_are_finite(name: str) -> None:
    d = _prediction()
    values, q = d.values.clone().requires_grad_(), torch.tensor([0.05, 0.35, 0.55, 0.9], dtype=F64)
    # The image of the upper end of a range may be outside of it, by the rounding of the map.
    top = 0.89 if name == "range, map" else 0.9
    for t in MAPS.values():
        law = STEPS[name][0](QuantileDistribution(d.levels, values), t)
        y = t(_places(d).clamp(0.0, top))
        scores = [f(law, row) for f in (crps, nll) for row in y.unique(dim=0)]
        for out in (cdf(law, y), quantile(law, q), *scores):
            (slope,) = torch.autograd.grad(out.sum(), values, retain_graph=True)
            assert bool(slope.isfinite().all()) and bool((slope != 0.0).any())


# ── what is fitted on them ───────────────────────────────────────────


def _two_halves(kind: str, dtype: torch.dtype) -> list[tuple[QuantileDistribution, Tensor]]:
    """Predictions and targets, to fit and to test: a third of them at zero, or at one."""
    g = torch.Generator().manual_seed(0)
    mean = 0.8 * torch.randn(600, 1, generator=g, dtype=F64)
    levels = torch.arange(1, 50, dtype=F64) / 50
    values, y = mean + torch.special.ndtri(levels), mean[:, 0] + torch.randn(600, generator=g)
    ends = (0.3, math.inf) if kind == "zeros" else (-math.inf, 0.3)
    values, y = values.clamp(*ends) - 0.3, y.clamp(*ends) - 0.3
    pred = QuantileDistribution(levels.to(dtype), values.to(dtype))
    return [(tree_map(lambda v: v[i::2], pred), y[i::2].to(dtype)) for i in (0, 1)]


SAME: dict[str, Callable[[Distribution, Transform], Distribution]] = {
    "map": lambda d, t: propagate(t, d),
    "mixture, map": lambda d, t: propagate(t, mixture([d, d])),
    "map, mixture": lambda d, t: mixture([propagate(t, d), propagate(t, d)]),
}


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("kind", ["zeros", "a cap"])
@pytest.mark.parametrize("name", SAME)
def test_conformal_sets_of_an_image_are_the_images_of_the_sets(
    name: str, kind: str, dtype: torch.dtype
) -> None:
    (old, y_old), (new, y) = _two_halves(kind, dtype)
    for alpha in (0.1, 0.5):
        plain = DistributionalConformal(alpha).fit(old, y_old)(new)
        ends, inside = interval(plain), contains(plain, y)
        assert float(inside.double().mean()) >= 1.0 - alpha - 0.1
        for t in MAPS.values():
            fitted = DistributionalConformal(alpha).fit(SAME[name](old, t), t(y_old))
            out = fitted(SAME[name](new, t))
            want = [t(end) for end in ends][:: 1 if t.sign > 0 else -1]
            for one, other in zip(interval(out), want, strict=True):
                torch.testing.assert_close(one, other, rtol=2e-4, atol=2e-4)
            assert torch.equal(contains(out, t(y)), inside)


@pytest.mark.parametrize("kind", ["zeros", "a cap"])
@pytest.mark.parametrize(
    "name, units",
    [*(("map", u) for u in MAPS), ("mixture, map", "1/2 - 2 Y"), ("map, mixture", "exp Y - 1")],
)
def test_the_ends_of_a_level_set_hold_its_point_masses(name: str, units: str, kind: str) -> None:
    (old, y_old), (new, y) = _two_halves(kind, F64)
    below, upto = _cdf_ends(new, zero := torch.zeros_like(y))
    t = MAPS[units]
    out = CTI(0.5).fit(SAME[name](old, t), t(y_old))(SAME[name](new, t))
    (low, high), at = interval(out), t(zero)
    inside = contains(out, at) & (below < upto)
    assert int(inside.sum()) > 100
    assert bool(((low <= at) & (at <= high))[inside].all())


@pytest.mark.parametrize("kind", ["zeros", "a cap"])
@pytest.mark.parametrize("name", SAME)
def test_recalibration_of_an_image_is_the_image_of_the_recalibration(name: str, kind: str) -> None:
    (old, y_old), (new, y) = _two_halves(kind, F64)
    plain = PITCalibrator().fit(old, y_old)(new)
    for t in MAPS.values():
        out = PITCalibrator().fit(SAME[name](old, t), t(y_old))(SAME[name](new, t))
        for at in (y, torch.zeros_like(y)):
            below, upto = _cdf_ends(plain, at)
            want = (below, upto) if t.sign > 0 else (1.0 - upto, 1.0 - below)
            slack = 1e-9 if t.sign > 0 else 0.04  # a map fitted to ranges depends on their order
            for one, other in zip(_cdf_ends(out, t(at)), want, strict=True):
                torch.testing.assert_close(one, other, rtol=0.0, atol=slack)
