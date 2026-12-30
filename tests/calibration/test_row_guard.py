"""Calibration-row fingerprints carried by the outputs of post-hoc objects."""

from __future__ import annotations

import pytest
import torch
import torch.utils._pytree as pytree
from torch.distributions import Normal

from torchregress._rows import _FIT, check_fresh, provenance, row_keys
from torchregress.calibration import (
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceTemperatureScaler,
)
from torchregress.conformal import CQR, SplitConformal
from torchregress.distributions import tree_map


def _rows(n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(n, generator=g, dtype=torch.float64)
    y = mu + 2.0 * torch.randn(n, generator=g, dtype=torch.float64)
    return Normal(mu, torch.ones_like(mu)), y


def test_keys_depend_on_prediction_and_target_only():
    pred, y = _rows(50, 0)
    keys, ids = row_keys(pred, y)
    assert keys is not None and ids is None and keys.shape == (50,)
    assert keys.unique().numel() == 50
    again, _ = row_keys(Normal(pred.loc.clone(), pred.scale.clone()), y.clone())
    torch.testing.assert_close(again, keys, rtol=0, atol=0)
    other, _ = row_keys(pred, y + 1.0)
    assert not torch.isin(other, keys).any()
    # -0.0 and 0.0 are the same target
    zero, _ = row_keys(Normal(torch.zeros(3), 1.0), torch.tensor([0.0, -0.0, 1.0]))
    assert zero[0] == zero[1] and zero[0] != zero[2]


def test_outputs_carry_their_base_and_upstream_rows():
    pred, y = _rows(400, 1)
    vts = VarianceTemperatureScaler().fit(pred, y)
    out = vts(pred)
    carried = provenance(out)
    assert carried.base is pred
    keys, _ = row_keys(pred, y)
    ((fitted, ids),) = carried.fitted
    assert fitted.equal(keys) and ids is None
    # the same rows seen through the calibrated prediction give the same keys
    through, _ = row_keys(out, y)
    torch.testing.assert_close(through, keys, rtol=0, atol=0)
    with pytest.raises(ValueError, match="already used"):
        check_fresh(out, through, None, "SplitConformal.fit")
    # fresh rows pass
    fresh_pred, fresh_y = _rows(400, 2)
    fresh = vts(fresh_pred)
    check_fresh(fresh, row_keys(fresh, fresh_y)[0], None, "SplitConformal.fit")


def test_chains_accumulate_upstream_rows():
    pred_a, y_a = _rows(300, 3)
    pred_b, y_b = _rows(300, 4)
    vts = VarianceTemperatureScaler().fit(pred_a, y_a)
    pit = PITCalibrator().fit(vts(pred_b), y_b)
    out = pit(vts(pred_b))
    (first, _), (second, _) = provenance(out).fitted
    assert first.equal(row_keys(pred_a, y_a)[0]) and second.equal(row_keys(pred_b, y_b)[0])
    with pytest.raises(ValueError, match="300 of 300"):
        check_fresh(out, row_keys(out, y_b)[0], None, "cp")


def test_explicit_row_ids_are_checked_too():
    pred, y = _rows(100, 5)
    vts = VarianceTemperatureScaler().fit(pred, y, rows=torch.arange(100))
    out = vts(pred)
    # new predictions of the same rows (a re-run model) are caught through their ids
    rerun = Normal(pred.loc + 1e-3, pred.scale)
    keys, ids = row_keys(vts(rerun), y, rows=torch.arange(50, 150))
    check_fresh(rerun, keys, ids, "cp")  # nothing upstream of the raw prediction
    with pytest.raises(ValueError, match="50 of 100"):
        check_fresh(vts(rerun), keys, ids, "cp")
    with pytest.raises(ValueError, match="rows= has 3 ids"):
        row_keys(out, y, rows=torch.arange(3))


def test_ids_tell_rows_apart_that_look_the_same():
    """Trees give many rows the same prediction, and counts the same target."""
    g = torch.Generator().manual_seed(1)
    leaf = torch.randint(3, (400,), generator=g).double()
    y = torch.randint(5, (400,), generator=g).double()
    first, second = torch.arange(200), torch.arange(200, 400)
    vts = VarianceTemperatureScaler().fit(Normal(leaf[first], 1.0), y[first], rows=first)
    out = vts(Normal(leaf[second], 1.0))
    with pytest.raises(ValueError, match="of 200 calibration rows were already used"):
        SplitConformal(alpha=0.1).fit(out, y[second])
    SplitConformal(alpha=0.1).fit(out, y[second], rows=second)
    with pytest.raises(ValueError, match="200 of 200"):
        SplitConformal(alpha=0.1).fit(vts(Normal(leaf[first], 1.0)), y[first], rows=first)


def test_a_fitted_object_keeps_no_graph():
    """The activations of the network would stay in memory with it."""
    net, x, y = torch.nn.Linear(2, 2), torch.randn(400, 2), torch.randn(400)

    def pred(rows):
        out = net(x[rows])
        return Normal(out[:, 0], out[:, 1].exp())

    vts = VarianceTemperatureScaler().fit(pred(slice(200)), y[:200])
    held = vts(pred(slice(200, None)))
    assert held.mean.requires_grad  # the prediction itself still trains the network
    cp = SplitConformal(alpha=0.1).fit(held, y[200:])
    for record in (getattr(vts, _FIT), getattr(cp, _FIT), provenance(cp(held)).steps[0].fit):
        kept = [record.pred, provenance(record.pred).base, record.y]
        assert not any(t.requires_grad for t in pytree.tree_leaves(kept))
    # and the record still refits the calibrator
    CQR(alpha=0.1).fit(vts(pred(slice(200))), y[:200], folds=4)


def test_point_predictions_carry_rows():
    g = torch.Generator().manual_seed(6)
    x = torch.rand(200, generator=g)
    y = x**2 + 0.05 * torch.randn(200, generator=g)
    iso = IsotonicMeanCalibrator().fit(x, y)
    out = iso(x)
    with pytest.raises(ValueError, match="already used"):
        check_fresh(out, row_keys(out, y)[0], None, "cp")


def test_tree_map_carries_the_rows_used_upstream():
    pred, y = _rows(400, 7)
    vts = VarianceTemperatureScaler().fit(pred, y)
    out = vts(pred)
    idx = torch.arange(0, 400, 3)
    for fn in (lambda t: t[idx], lambda t: t[idx].float()):
        rows = tree_map(fn, out)
        assert provenance(rows).base.loc.equal(fn(pred.loc))  # the base follows the rows
        with pytest.raises(ValueError, match=f"{len(idx)} of {len(idx)} calibration rows"):
            SplitConformal(alpha=0.2).fit(rows, fn(y))
    # torch's own pytree functions drop the record: the check then sees no upstream fit
    assert provenance(pytree.tree_map(lambda t: t[idx], out)).steps == ()
    fresh_pred, fresh_y = _rows(400, 8)
    SplitConformal(alpha=0.2).fit(tree_map(lambda t: t[idx], vts(fresh_pred)), fresh_y[idx])


def test_tree_map_keeps_the_dtype_of_integer_call_arguments():
    pred, y = _rows(600, 9)
    groups = (pred.loc > 0).long()
    cp = SplitConformal(alpha=0.2).fit(
        Normal(pred.loc[:300], pred.scale[:300]), y[:300], groups=groups[:300]
    )
    out = cp(Normal(pred.loc[300:], pred.scale[300:]), groups=groups[300:])
    rows = tree_map(lambda t: t[:50].float(), out)
    carried = provenance(rows).steps[-1].call["groups"]
    assert carried.dtype == torch.long and carried.equal(groups[300:350])
