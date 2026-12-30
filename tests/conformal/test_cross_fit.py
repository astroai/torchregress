"""Cross-fitted conformal prediction: ``fit(..., folds=K)``.

``folds=K`` refits the post-hoc steps upstream of a prediction that were fitted on the
calibration rows, once per fold, and combines the ``K`` chains by the CV+ rule. These
tests check the bounds against a brute-force CV+, the reduction to split conformal,
coverage on held-out rows, chains of steps, and the errors.
"""

from __future__ import annotations

import copy
import math
import pickle

import pytest
import torch
from torch.distributions import MultivariateNormal, Normal

from torchregress._rows import _FIT
from torchregress.calibration import (
    BinnedPITCalibrator,
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceTemperatureScaler,
)
from torchregress.conformal import CQR, CTI, DistributionalConformal, SplitConformal
from torchregress.conformal._crossfit import cv_plus, fold_ids
from torchregress.conformal._thresholds import rank
from torchregress.distributions import interval, tree_map
from torchregress.joint import JointConformal, ScaleRecalibrator

ALPHA = 0.1
CROSS_FITTED = [SplitConformal, CQR, DistributionalConformal]


def _rows(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = 3 * torch.rand(n, generator=g)
    y = x + (0.2 + 0.5 * x) * torch.randn(n, generator=g)
    return x, y


def _model(x: torch.Tensor) -> Normal:
    """Too narrow, and with the wrong shape of spread."""
    return Normal(x, 0.3 + 0.1 * x)


def _coverage(dist, y: torch.Tensor) -> float:
    lower, upper = interval(dist)
    return float(((y >= lower) & (y <= upper)).float().mean())


@pytest.mark.parametrize("cls", CROSS_FITTED)
def test_folds_without_a_step_to_refit_raise(cls):
    """They would look like a cure for a model that was trained on these rows."""
    x, y = _rows(500, 0)
    with pytest.raises(ValueError, match="folds= has nothing to refit.*use CVPlus"):
        cls(alpha=ALPHA).fit(_model(x[:300]), y[:300], folds=5)


def test_the_bounds_are_order_statistics_of_the_candidates():
    """Where fewer bounds are needed for it, by a search in the scores of the folds."""
    g = torch.Generator().manual_seed(0)

    def some(top: int) -> int:
        return int(torch.randint(1, top, (), generator=g))

    def bounds(pred, q):
        return pred[0] - q * pred[1], pred[0] + q * pred[1]

    m = 9
    for trial in range(100):
        k, d = some(7) + 1, some(4)
        by_fold = [torch.randn(some(40), d, generator=g).abs() for _ in range(k)]
        if trial % 2:  # ties
            by_fold = [(4 * q).round() / 4 for q in by_fold]
        preds = [(torch.randn(m, d, generator=g), torch.rand(m, d, generator=g)) for _ in range(k)]
        n = sum(len(q) for q in by_fold)
        alpha = 1.5 / (n + 1) + 0.5 * float(torch.rand((), generator=g))
        got = cv_plus(lambda j, _: preds[j], (m, d), by_fold, alpha, bounds, splittable=False)  # noqa: B023
        every = [bounds(pred, q.unsqueeze(1)) for pred, q in zip(preds, by_fold)]
        below, above = (torch.cat(side).sort(0).values for side in zip(*every))
        tail = n + 1 - rank(n, alpha)
        torch.testing.assert_close(got, (below[tail - 1], above[-tail]), rtol=0, atol=0)


def test_matches_a_brute_force_cv_plus():
    n, m = 120, 40
    x, y = _rows(n + m, 1)
    vts = VarianceTemperatureScaler().fit(_model(x[:n]), y[:n])
    cp = SplitConformal(alpha=ALPHA).fit(vts(_model(x[:n])), y[:n], folds=4)
    lower, upper = interval(cp(vts(_model(x[n:]))))

    folds = fold_ids(4, n, "test")
    scores = torch.empty(n)
    copies = []
    for k in range(4):
        out = folds != k
        copy = VarianceTemperatureScaler().fit(_model(x[:n][out]), y[:n][out])
        held = copy(_model(x[:n][folds == k]))
        scores[folds == k] = (y[:n][folds == k] - held.mean).abs() / held.stddev
        copies.append(copy)
    test = [copy(_model(x[n:])) for copy in copies]
    cand_lo = torch.stack(
        [test[int(f)].mean - s * test[int(f)].stddev for f, s in zip(folds, scores)]
    )
    cand_hi = torch.stack(
        [test[int(f)].mean + s * test[int(f)].stddev for f, s in zip(folds, scores)]
    )
    k_lo, k_hi = math.floor(ALPHA * (n + 1)), math.ceil((1 - ALPHA) * (n + 1))
    torch.testing.assert_close(lower, cand_lo.sort(0).values[k_lo - 1])
    torch.testing.assert_close(upper, cand_hi.sort(0).values[k_hi - 1])


@pytest.mark.parametrize("cls", CROSS_FITTED)
def test_coverage_with_a_calibrator_fitted_on_the_same_rows(cls):
    hits = []
    for seed in range(30):
        x, y = _rows(700, 100 + seed)
        pit = PITCalibrator().fit(_model(x[:200]), y[:200])
        with pytest.raises(ValueError, match="folds="):
            cls(alpha=ALPHA).fit(pit(_model(x[:200])), y[:200])
        cp = cls(alpha=ALPHA).fit(pit(_model(x[:200])), y[:200], folds=5)
        hits.append(_coverage(cp(pit(_model(x[200:]))), y[200:]))
    mean = sum(hits) / len(hits)
    # CV+ guarantees about 1 - 2 alpha; in practice it is close to 1 - alpha
    assert 0.88 < mean < 0.93


def test_chains_of_steps_are_refitted_in_order():
    x, y = _rows(500, 2)
    vts = VarianceTemperatureScaler().fit(_model(x[:300]), y[:300])
    pit = PITCalibrator().fit(vts(_model(x[:300])), y[:300])
    cp = CQR(alpha=ALPHA).fit(pit(vts(_model(x[:300]))), y[:300], folds=5)
    copies = cp._cv[0]._chains[0]  # type: ignore[index]
    assert copies[0] is not vts and copies[1] is not pit
    assert abs(float(copies[0].temperature_) - float(vts.temperature_)) > 0
    assert 0.8 < _coverage(cp(pit(vts(_model(x[300:])))), y[300:]) < 0.97


def test_extra_rows_and_steps_fitted_elsewhere():
    x, y = _rows(800, 3)
    cal, extra, test = slice(0, 300), slice(300, 500), slice(500, None)
    # fitted on these rows and more: the extra rows stay in every refit
    both = torch.cat([x[extra], x[cal]]), torch.cat([y[extra], y[cal]])
    wide = VarianceTemperatureScaler().fit(_model(both[0]), both[1])
    cp = SplitConformal(alpha=ALPHA).fit(wide(_model(x[cal])), y[cal], folds=5)
    assert cp._cv is not None
    # fitted on other rows only: nothing to refit
    other = VarianceTemperatureScaler().fit(_model(x[extra]), y[extra])
    with pytest.raises(ValueError, match="nothing to refit"):
        SplitConformal(alpha=ALPHA).fit(other(_model(x[cal])), y[cal], folds=5)
    assert SplitConformal(alpha=ALPHA).fit(other(_model(x[cal])), y[cal])._cv is None
    # fitted on other rows, but on the output of a step fitted on these rows
    vts = VarianceTemperatureScaler().fit(_model(x[cal]), y[cal])
    pit = PITCalibrator().fit(vts(_model(x[extra])), y[extra])
    cp = CQR(alpha=ALPHA).fit(pit(vts(_model(x[cal]))), y[cal], folds=5)
    assert cp._cv[0]._chains[0][1] is not pit  # type: ignore[index]
    assert 0.8 < _coverage(cp(pit(vts(_model(x[test])))), y[test]) < 0.97


def test_partial_overlap_and_other_chains_raise():
    x, y = _rows(500, 4)
    half = VarianceTemperatureScaler().fit(_model(x[:150]), y[:150])
    with pytest.raises(ValueError, match="150 of these 300 rows"):
        SplitConformal(alpha=ALPHA).fit(half(_model(x[:300])), y[:300], folds=5)
    vts = VarianceTemperatureScaler().fit(_model(x[:300]), y[:300])
    cp = SplitConformal(alpha=ALPHA).fit(vts(_model(x[:300])), y[:300], folds=5)
    with pytest.raises(ValueError, match="cross-fitted"):
        cp(_model(x[300:]))  # not through the fitted steps
    vts.fit(_model(x[:200]), y[:200])  # refitted since
    with pytest.raises(ValueError, match="cross-fitted"):
        cp(vts(_model(x[300:])))


def test_a_call_refits_nothing_and_a_copied_or_pickled_pair_still_works(monkeypatch):
    x, y = _rows(500, 10)
    vts = VarianceTemperatureScaler().fit(_model(x[:300]), y[:300])
    cp = SplitConformal(alpha=ALPHA).fit(vts(_model(x[:300])), y[:300], folds=5)
    fits = []
    fit = VarianceTemperatureScaler.fit
    monkeypatch.setattr(
        VarianceTemperatureScaler, "fit", lambda self, *a, **k: fits.append(1) or fit(self, *a, **k)
    )
    out = cp(vts(_model(x[300:])))
    cp(vts(_model(x[300:])))
    assert not fits
    monkeypatch.undo()
    copied_vts, copied_cp = copy.deepcopy((vts, cp))
    torch.testing.assert_close(interval(copied_cp(copied_vts(_model(x[300:])))), interval(out))
    loaded_vts, loaded_cp = pickle.loads(pickle.dumps((vts, cp)))
    assert getattr(loaded_vts, _FIT) is None  # the calibration data is not saved
    torch.testing.assert_close(interval(loaded_cp(loaded_vts(_model(x[300:])))), interval(out))
    with pytest.raises(ValueError, match="keeps no record"):
        SplitConformal(alpha=ALPHA).fit(loaded_vts(_model(x[:300])), y[:300], folds=5)


def test_per_row_call_arguments_follow_the_rows():
    x, y = _rows(800, 5)
    binned = BinnedPITCalibrator(n_bins=2, min_count=60).fit(
        _model(x[:400]), y[:400], x[:400, None]
    )
    cp = CQR(alpha=ALPHA).fit(binned(_model(x[:400]), x[:400, None]), y[:400], folds=4)
    out = cp(binned(_model(x[400:]), x[400:, None]))
    assert 0.85 < _coverage(out, y[400:]) < 0.95
    # a refit that fails says which fold
    strict = BinnedPITCalibrator(n_bins=2, min_count=190).fit(
        _model(x[:400]), y[:400], x[:400, None]
    )
    with pytest.raises(ValueError, match="without fold"):
        CQR(alpha=ALPHA).fit(strict(_model(x[:400]), x[:400, None]), y[:400], folds=4)


def test_rows_selected_with_tree_map_keep_their_chain():
    x, y = _rows(800, 12)
    binned = BinnedPITCalibrator(n_bins=2, min_count=60).fit(
        _model(x[:400]), y[:400], x[:400, None]
    )
    cp = CQR(alpha=ALPHA).fit(binned(_model(x[:400]), x[:400, None]), y[:400], folds=4)
    full = binned(_model(x[400:]), x[400:, None])
    idx = torch.arange(0, 400, 7)
    for a, b in zip(interval(cp(tree_map(lambda t: t[idx], full))), interval(cp(full))):
        torch.testing.assert_close(a, b[idx])


def test_point_predictions_and_fold_labels():
    x, y = _rows(600, 6)
    iso = IsotonicMeanCalibrator().fit(x[:300], y[:300])
    blocks = (2 * x[:300]).long()  # six blocks, as spatial blocks would be
    cp = SplitConformal(alpha=ALPHA).fit(iso(x[:300]), y[:300], folds=blocks)
    assert cp._cv[0].k == 6  # type: ignore[index]
    assert 0.85 < _coverage(cp(iso(x[300:])), y[300:]) < 0.96
    with pytest.raises(ValueError, match="folds=1 must be from 2 to the number of rows, 300"):
        SplitConformal(alpha=ALPHA).fit(iso(x[:300]), y[:300], folds=1)
    with pytest.raises(ValueError, match="single fold"):
        SplitConformal(alpha=ALPHA).fit(
            iso(x[:300]), y[:300], folds=torch.zeros(300, dtype=torch.long)
        )
    with pytest.raises(TypeError, match="integers"):
        SplitConformal(alpha=ALPHA).fit(iso(x[:300]), y[:300], folds=torch.rand(300))


def test_classes_and_options_without_cross_fitting_raise():
    x, y = _rows(400, 7)
    vts = VarianceTemperatureScaler().fit(_model(x[:300]), y[:300])
    with pytest.raises(TypeError, match="takes no folds="):
        CTI(alpha=ALPHA).fit(vts(_model(x[:300])), y[:300], folds=5)
    groups = (x[:300] > 1.5).long()
    with pytest.raises(ValueError, match="does not combine with groups="):
        SplitConformal(alpha=ALPHA).fit(vts(_model(x[:300])), y[:300], folds=5, groups=groups)
    cp = SplitConformal(alpha=ALPHA).fit(vts(_model(x[:300])), y[:300], folds=5)
    with pytest.raises(ValueError, match="test_weights"):
        cp(vts(_model(x[300:])), test_weights=torch.ones(100))
    with pytest.raises(ValueError, match="too few"):
        SplitConformal(alpha=0.01).fit(vts(_model(x[:50])), y[:50], folds=5)


def test_a_joint_region_refuses_the_rows_of_a_recalibrator():
    g = torch.Generator().manual_seed(8)
    mu = torch.randn(300, 2, generator=g)
    y = mu + 1.5 * torch.randn(300, 2, generator=g)
    pred = MultivariateNormal(mu, torch.eye(2))
    for step in (ScaleRecalibrator(), PITCalibrator()):
        step.fit(pred, y)
        with pytest.raises(ValueError, match="already used"):
            JointConformal(ALPHA).fit(step(pred), y)
        JointConformal(ALPHA).fit(step(pred), y + 0.01)  # other rows pass
