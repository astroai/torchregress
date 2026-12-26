"""Coverage by group, along ``x``, and in the worst slab of feature space."""

from __future__ import annotations

import math

import pytest
import torch
from statsmodels.stats.proportion import proportion_confint
from torch import Tensor

from torchregress.metrics import (
    conditional_coverage,
    conditional_coverage_gap,
    coverage_by_group,
    worst_slab_coverage,
)

F64 = torch.float64


def _coverage(uneven: bool, seed: int = 0, n: int = 4000) -> tuple[Tensor, Tensor]:
    """Rows covered with probability 0.9 everywhere, or 0.98 and 0.82 by the sign of ``x0``."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, generator=gen, dtype=F64)
    p = torch.where(x[:, 0] > 0, 0.98, 0.82) if uneven else torch.full((n,), 0.9)
    return torch.rand(n, generator=gen) < p, x


def test_groups_have_simultaneous_wilson_intervals() -> None:
    covered, x = _coverage(True)
    out = coverage_by_group(covered, x[:, 0] > 0, confidence=0.9)
    assert out["group"].tolist() == [False, True] and int(out["count"].sum()) == 4000
    for i, group in enumerate((False, True)):
        hits = covered[(x[:, 0] > 0) == group]
        assert float(out["coverage"][i]) == pytest.approx(float(hits.double().mean()), abs=1e-6)
        low, high = proportion_confint(int(hits.sum()), len(hits), alpha=0.05, method="wilson")
        assert float(out["lower"][i]) == pytest.approx(low, abs=1e-6)
        assert float(out["upper"][i]) == pytest.approx(high, abs=1e-6)
    assert float(out["upper"][0]) < 0.9 < float(out["lower"][1])


def test_patterns_of_missing_targets_are_groups() -> None:
    mask = torch.tensor([[1, 1], [1, 0], [1, 1], [1, 0], [1, 0]], dtype=torch.bool)
    covered = torch.tensor([1, 0, 1, 1, 1], dtype=torch.bool)
    out = coverage_by_group(covered.numpy(), mask.numpy())
    assert out["group"].tolist() == [[True, False], [True, True]]
    assert out["count"].tolist() == [3, 2]
    torch.testing.assert_close(out["coverage"], torch.tensor([2 / 3, 1.0]))
    assert float(out["upper"][1]) == 1.0 and 0 < float(out["lower"][1]) < 1


def test_the_coverage_curve_follows_the_truth_inside_its_band() -> None:
    gen = torch.Generator().manual_seed(1)
    x = 2 * torch.rand(6000, generator=gen) - 1
    truth = lambda t: torch.sigmoid(2.5 + 1.2 * t - 1.0 * t**2)  # noqa: E731
    covered = torch.rand(6000, generator=gen) < truth(x)
    at = torch.linspace(-0.95, 0.95, 21)
    curve = conditional_coverage(covered, x, at)
    assert float((curve["coverage"] - truth(at)).abs().max()) < 0.05
    assert bool(((curve["lower"] < truth(at)) & (truth(at) < curve["upper"])).all())
    # Without ``at`` it is evaluated at the rows, and columns are features.
    rows = conditional_coverage(covered, x.unsqueeze(1))["coverage"]
    assert rows.shape == (6000,)
    again = conditional_coverage(covered, x, x[:5])["coverage"]
    torch.testing.assert_close(rows[:5], again)


def test_a_classifier_beats_the_nominal_coverage_only_when_it_varies() -> None:
    for uneven in (False, True):
        out = conditional_coverage_gap(*_coverage(uneven), alpha=0.1)
        assert (float(out["p_value"]) < 1e-4) == uneven
        assert (float(out["gap"]) > 4 * float(out["standard_error"])) == uneven
        assert out["coverage"].shape == (4000,)
    covered, x = _coverage(True)
    hits = covered.double()
    out = conditional_coverage_gap(covered, x, alpha=0.1)
    excess = (0.9 - hits).square() - (out["coverage"].double() - hits).square()
    assert float(out["gap"]) == pytest.approx(float(excess.mean()), abs=1e-6)
    # Off on average is found too, and the seed fixes the folds.
    assert float(conditional_coverage_gap(covered, x, alpha=0.3)["p_value"]) < 1e-4
    again = conditional_coverage_gap(covered.numpy(), x.numpy(), alpha=0.1)
    assert torch.equal(again["coverage"], out["coverage"])


def test_the_worst_slab_is_measured_on_rows_that_did_not_choose_it() -> None:
    covered, x = _coverage(True)
    slab = worst_slab_coverage(covered, x, n_directions=300)
    assert float(slab["marginal"] - slab["coverage"]) > 3 * float(slab["standard_error"])
    assert abs(float(slab["direction"][0])) > 0.8 and float(slab["mass"]) > 0.15
    torch.testing.assert_close(slab["direction"].norm(), torch.tensor(1.0))
    # An even coverage: the slab was chosen for its low coverage, and is not low elsewhere.
    slabs = [worst_slab_coverage(*_coverage(False, seed), n_directions=100) for seed in range(20)]
    gaps = torch.stack([s["coverage"] - 0.9 for s in slabs])
    assert abs(float(gaps.mean())) < 4 * float(gaps.std()) / math.sqrt(20)


def test_the_worst_slab_does_not_depend_on_the_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _coverage(True, n=300)
    whole = worst_slab_coverage(*data, n_directions=40)
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", 7 * 150)  # 7 directions at a time
    blocks = worst_slab_coverage(*data, n_directions=40)
    torch.testing.assert_close(blocks, whole, rtol=0.0, atol=0.0)


def test_errors() -> None:
    covered, x = _coverage(False, n=50)
    for call in (conditional_coverage, worst_slab_coverage):
        with pytest.raises(ValueError, match=r"covered must be \[N\] and x \[N, P\] or \[N\]"):
            call(covered, x[:40])
    with pytest.raises(ValueError, match=r"group \[N\] or \[N, K\]"):
        coverage_by_group(covered, x[:40, 0])
    with pytest.raises(ValueError, match="confidence"):
        coverage_by_group(covered, x[:, 0] > 0, confidence=95)
    with pytest.raises(ValueError, match=r"at must be \[M, 3\]"):
        conditional_coverage(covered, x, x[:, :2])
    with pytest.raises(ValueError, match="n_splits"):
        conditional_coverage_gap(covered, x, alpha=0.1, n_splits=1)
    with pytest.raises(ValueError, match="delta"):
        worst_slab_coverage(covered, x, delta=0.0)
