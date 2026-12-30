"""Rows stand for themselves. Their order does not matter, a masked one counts as if it were not
there, one of weight 2 as two rows, and a missing target gives NaN, as no rows do; a fit refuses
both. One prediction, such as the training targets as draws, scores the targets of any number of
rows."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.distributions import Distribution, MultivariateNormal
from torch.utils._pytree import tree_leaves

import torchregress.metrics as metrics
from tests.cases import CALIBRATION, STEPS, rows
from tests.test_save import FITTED
from tests.test_save import Y as PAIRS
from tests.test_units import LAWS, LEVELS, LOC, SCALE, TARGETS, N, Y, Z
from torchregress.distributions import Empirical, mixture, tree_map
from torchregress.distributions._support import unchecked

SCORES: dict[str, Callable[..., Tensor]] = {
    "nll": metrics.nll,
    "crps": metrics.crps,
    "pinball": metrics.pinball,
    "dawid_sebastiani": metrics.dawid_sebastiani,
    "coverage": lambda *args, **kw: metrics.coverage(*args, alpha=0.2, **kw),
    "interval_score": lambda *args, **kw: metrics.interval_score(*args, alpha=0.2, **kw),
    "calibration_error": metrics.calibration_error,
    "hpd_coverage": metrics.hpd_coverage,
}
BY_ROW = set(SCORES) - {"calibration_error", "hpd_coverage"}
HEAVY = ("SkewT", "mixture of heavy tails", "known noise, heavy tails", "limited")
# Draws have no density, and Dawid and Sebastiani's score needs a finite variance.
NOT_DEFINED = {
    (name, law) for name in ("nll", "hpd_coverage") for law in ("draws", "weighted draws")
} | {("dawid_sebastiani", law) for law in HEAVY}
MASSES = ("counts", "limited", "often zero")
# Random numbers by row: the PIT of a value with a probability, or among draws, and draws where the
# level of a density has no closed form.
RANDOM = {("calibration_error", law) for law in (*MASSES, "weighted draws")} | {
    ("hpd_coverage", law) for law in LAWS if law not in ("Normal", "histogram")
}


def _law(name: str) -> tuple[Distribution, Tensor]:
    one = torch.ones((), dtype=torch.float64)
    return LAWS[name](one, LOC, SCALE, Z, LEVELS), TARGETS.get(name, torch.clone)(Y)


def _rows(law: Distribution, index: Tensor | int) -> Distribution:
    if isinstance(law, Empirical):
        return Empirical(law.samples[:, index])
    return tree_map(lambda t: t[index] if t.dim() and len(t) == N else t, law)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("name", SCORES)
def test_a_missing_target_gives_nan_unless_it_is_masked(name: str, law: str) -> None:
    if (name, law) in NOT_DEFINED:
        pytest.skip("not defined")
    (d, y), score = _law(law), SCORES[name]
    seen = torch.arange(N) != 7
    holes = torch.where(seen, y, math.nan)
    assert bool(score(d, holes).isnan().all())
    assert bool(score(d, holes, mask=seen).isfinite().all())
    if name in BY_ROW:
        each, want = (score(d, t, reduction="none") for t in (holes, y))
        assert bool(each[7].isnan())
        torch.testing.assert_close(each[seen], want[seen], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("law", LAWS)
def test_no_rows_are_no_score(law: str) -> None:
    """Not 0, which would be a perfect one, whether they are masked or the batch is empty."""
    d, y = _law(law)
    none, empty = {"mask": torch.zeros(N, dtype=torch.bool)}, (_rows(d, slice(0)), y[:0])
    for name, score in SCORES.items():
        if (name, law) not in NOT_DEFINED:
            assert bool(score(d, y, **none).isnan().all()), name
            assert bool(score(*empty).isnan().all()), name
    for found in (metrics.report(d, y, **none), metrics.report(*empty)):
        assert all(math.isnan(v) for k, v in found.items() if k != "alpha")
    assert empty[0].sample((3,)).shape == (3, 0)


@pytest.mark.parametrize("name", STEPS)
def test_a_fit_needs_rows(name: str) -> None:
    with pytest.raises(ValueError, match="rows|at least one"):
        STEPS[name].fit(*rows(0, 0))


# The two learn from the other targets; a flow and the steps for new inputs see none.
GAPS = {"DensityWeights", "JointRegressor"}
NO_TARGETS = {"FlowDistribution", *(name for name in STEPS if name.startswith("LabelShift"))}


@pytest.mark.parametrize("name", sorted({*STEPS, *FITTED} - GAPS - NO_TARGETS))
def test_a_fit_refuses_a_missing_target(name: str) -> None:
    with pytest.raises(ValueError, match="(?i)nan|finite|missing"):
        if name in STEPS:
            x, y = CALIBRATION
            STEPS[name].fit(x, torch.where(torch.arange(len(y)) == 3, math.nan, y))
        else:
            (fit, ask), holes = FITTED[name], PAIRS.clone()
            holes[3, 0] = math.nan
            ask(fit(holes))


@pytest.mark.parametrize("name", sorted(set(STEPS) - {"JointConformal"}))
def test_a_fit_refuses_a_prediction_that_is_nan(name: str) -> None:
    """As one of a network that diverged on some input. (Such a row is the most unusual one for the
    regions of several targets.)"""
    x, y = CALIBRATION
    with unchecked(), pytest.raises(ValueError, match="NaN|finite"):
        STEPS[name].fit(torch.where(torch.arange(len(y)) == 3, math.nan, x), y)


@pytest.mark.parametrize("name", sorted(set(STEPS) - {"ScaleRecalibrator"}))
def test_a_fitted_step_takes_a_batch_without_rows(name: str) -> None:
    """As a filter may leave one. (The density of the last step is torch's, which needs a row.)"""
    step = STEPS[name]
    fitted, (x, y) = step.fit(*rows(200, 0)), rows(5, 1)
    some, none = (tree_leaves(step.call(fitted, x[:n], y[:n])) for n in (5, 0))
    assert len(some) == len(none) and not any(t.numel() for t in none)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("name", SCORES)
def test_masks_and_weights_count_rows_and_their_order_does_not_matter(name: str, law: str) -> None:
    if (name, law) in NOT_DEFINED | RANDOM:
        pytest.skip("not defined, or with random numbers for each row")
    (d, y), score = _law(law), SCORES[name]
    gen = torch.Generator().manual_seed(1)
    seen, order = torch.rand(N, generator=gen) > 0.3, torch.randperm(N, generator=gen)
    count = torch.randint(0, 4, (N,), generator=gen)
    repeated = torch.arange(N).repeat_interleave(count)

    def same(a: Tensor, b: Tensor) -> None:
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)

    same(score(_rows(d, order), y[order]), score(d, y))
    same(score(d, y, mask=seen), score(_rows(d, seen), y[seen]))
    same(score(d, y, weights=count.double()), score(_rows(d, repeated), y[repeated]))


def test_a_row_with_a_missing_target_leaves_the_scores_of_whole_rows() -> None:
    root = torch.eye(2, dtype=torch.float64)
    m = torch.stack([LOC, -LOC], -1)
    law = MultivariateNormal(m, scale_tril=root)
    laws = law, mixture([law, MultivariateNormal(m + 1, scale_tril=root)])
    y = torch.stack([Y, 0.1 - Y], -1)
    seen = torch.ones(N, 2, dtype=torch.bool)
    seen[3, 1] = False
    holes = torch.where(seen, y, math.nan)
    for d in laws:
        level = metrics.hpd_level(d, holes)
        assert level.isnan().tolist() == (~seen).any(-1).tolist()
        assert bool(metrics.hpd_coverage(d, holes).isnan().all())
        assert bool(metrics.hpd_coverage(d, holes, mask=seen).isfinite().all())
        assert bool(metrics.calibration_error(d, holes).isnan())
        assert 0.0 <= metrics.report(d, holes, mask=seen)["hpd_ks"] <= 1.0
        with pytest.raises(ValueError, match="y_true contains NaN .* mask="):
            metrics.report(d, holes)
    draws = Empirical(law.sample((64,)), event_dims=1)
    assert metrics.tarp_level(draws, holes, m).isnan().sum() == 1


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("name", SCORES)
def test_one_prediction_for_every_row(name: str, law: str) -> None:
    if (name, law) in NOT_DEFINED or (name == "hpd_coverage" and (name, law) in RANDOM):
        pytest.skip("not defined, or with draws of its own for each row")
    (d, y), score = _law(law), SCORES[name]
    want = score(_rows(d, torch.full((N,), 3)), y)
    for row in (3, torch.tensor([3])):  # without an axis of rows, or with one of size one
        torch.testing.assert_close(score(_rows(d, row), y), want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("n", [N, 64])  # as many draws as rows are not one draw for each row
def test_draws_of_one_prediction_for_every_row(n: int) -> None:
    y = torch.stack([Y, 0.1 - Y, Y.square()], -1)
    draws = torch.randn(n, 3, generator=torch.Generator().manual_seed(1), dtype=Y.dtype)
    each, center = {"reduction": "none"}, torch.zeros(3, dtype=Y.dtype)
    scores: dict[str, Callable[[Distribution], Any]] = {
        "crps": lambda d: metrics.crps(d, y, **each),
        "energy": lambda d: metrics.energy_score(d, y, **each),
        "energy, beta 0.5": lambda d: metrics.energy_score(d, y, beta=0.5, **each),
        "variogram": lambda d: metrics.variogram_score(d, y, **each),
        "dawid_sebastiani": lambda d: metrics.dawid_sebastiani(d, y, **each),
        "tarp_level": lambda d: metrics.tarp_level(d, y, center),
        "sbc_ranks": lambda d: metrics.sbc_ranks(d, y),
        "multivariate_ranks": lambda d: metrics.multivariate_ranks(d, y),
        "dependence_error": lambda d: metrics.dependence_error(d, y),
        "pit": lambda d: metrics.pit(d, y),
        "coverage": lambda d: metrics.coverage(d, y, alpha=0.2, **each),
        "report": lambda d: metrics.report(d, y),
    }
    many = Empirical(draws.unsqueeze(1).expand(n, N, 3), event_dims=1)
    for name, score in scores.items():
        want = score(many)
        for one in (draws, draws.unsqueeze(1)):
            got = score(Empirical(one, event_dims=1))
            torch.testing.assert_close(got, want, msg=lambda m, name=name: f"{name}: {m}")


def test_one_point_for_every_row() -> None:
    names = "bias concordance_index mae mse nmad r2 rmse".split()
    y = torch.stack([Y, 2.0 * Y], -1)
    for name in names:
        score = getattr(metrics, name)
        want = score(Y.mean().expand(N), Y)
        for one in (Y.mean(), Y.mean().unsqueeze(0), float(Y.mean())):
            torch.testing.assert_close(score(one, Y), want, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(score(y.mean(0), y), score(y.mean(0).expand(N, 2), y))
    with pytest.raises(ValueError, match="target has shape"):
        metrics.rmse(Y[:60], Y)
    with pytest.raises(ValueError, match="target has shape"):
        metrics.rmse(y[:, :1], y)
