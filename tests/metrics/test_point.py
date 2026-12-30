"""Point metrics against scikit-learn, SciPy and NumPy."""

import math
from functools import partial

import numpy as np
import pytest
import scipy.stats as st
import sklearn.metrics as skm
import torch
from torch.distributions import Cauchy, Independent, LogNormal

import torchregress.metrics as M

from ._reference import t


def _data(shape=(101,), seed=17):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=shape) * 2 + 1
    return y + rng.standard_t(3, size=shape), y


def _rmse(y, p, sample_weight=None):
    # RMSE pools the targets; scikit-learn's averages the RMSE of each target.
    return math.sqrt(skm.mean_squared_error(y, p, sample_weight=sample_weight))


def _bias(y, p, sample_weight=None):
    return np.average(p - y, axis=0, weights=sample_weight).mean()


@pytest.mark.parametrize("shape", [(101,), (60, 3)])
@pytest.mark.parametrize(
    "metric, reference",
    [
        (M.mse, skm.mean_squared_error),
        (M.mae, skm.mean_absolute_error),
        (M.rmse, _rmse),
        (M.r2, skm.r2_score),
        (M.bias, _bias),
    ],
)
def test_matches_sklearn_with_row_weights_and_masks(metric, reference, shape):
    p, y = _data(shape)
    w = np.random.default_rng(1).uniform(0.1, 2.0, shape[0])
    keep = np.random.default_rng(2).random(shape[0]) > 0.3
    assert float(metric(t(p), t(y))) == pytest.approx(reference(y, p), rel=1e-12)
    got = metric(t(p), t(y), weights=t(w))
    assert float(got) == pytest.approx(reference(y, p, sample_weight=w), rel=1e-12)
    p[~keep] = np.nan  # a masked row may hold anything
    got = metric(t(p), t(y), weights=t(w), mask=torch.as_tensor(keep))
    want = reference(y[keep], p[keep], sample_weight=w[keep])
    assert float(got) == pytest.approx(want, rel=1e-12)


def test_row_shapes_match_only_up_to_one_trailing_axis():
    """[N, 1] predictions against [N] targets score row by row, not every pair. A single
    prediction for all rows is in tests/test_rows.py."""
    p, y = (t(v) for v in _data())
    for metric in (M.mse, M.rmse, M.mae, M.r2, M.bias, M.nmad):
        want = metric(p, y)
        assert torch.equal(metric(p[:, None], y), want), metric.__name__
        assert torch.equal(metric(p, y[:, None]), want), metric.__name__
        with pytest.raises(ValueError, match="shape"):
            metric(p[:2], y)
        with pytest.raises(ValueError, match="shape"):
            metric(p[None], y[:, None])


def test_no_rows_are_no_score():
    """Not 0, which would be perfect. A target without rows does not count among several."""
    p, y = (t(v) for v in _data((20, 2)))
    none = torch.zeros(20, dtype=torch.bool)
    for metric in (M.mse, M.rmse, M.mae, M.r2, M.bias, M.nmad):
        assert bool(metric(p, y, mask=none).isnan()), metric.__name__
        assert bool(metric(p[:0], y[:0]).isnan()), metric.__name__
    seen = torch.tensor([True, False]).expand(20, 2)
    assert float(M.r2(p, y, mask=seen)) == pytest.approx(float(M.r2(p[:, 0], y[:, 0])))
    flat = torch.full((10,), 0.1)  # whose mean is off by rounding
    assert (float(M.r2(flat, flat)), float(M.r2(2 * flat, flat))) == (1.0, 0.0)


def test_reductions():
    p, y = _data((20, 2))
    w = np.linspace(0.0, 1.0, 20)
    each = M.mse(t(p), t(y), weights=t(w), reduction="none")
    assert each.numpy() == pytest.approx((p - y) ** 2 * w[:, None])
    assert float(M.mse(t(p), t(y), weights=t(w), reduction="sum")) == pytest.approx(
        float(each.sum())
    )
    with pytest.raises(ValueError, match="reduction"):
        M.mse(t(p), t(y), reduction="median")


@pytest.mark.parametrize("metric", [M.mse, M.mae, M.rmse, M.r2, M.nmad])
def test_rejects_non_finite_values(metric):
    p, y = (t(v) for v in _data())
    with pytest.raises(ValueError, match="NaN"):
        metric(p, torch.where(y > 1, float("nan"), y))
    if metric is not M.nmad:
        with pytest.raises(ValueError, match="non-negative"):
            metric(p, y, weights=-torch.ones_like(y))


def test_a_distribution_is_scored_at_its_mean_or_its_median():
    mu, y = (t(v) for v in _data())
    skewed = LogNormal(mu, 0.8)
    mean, median = (mu + 0.32).exp(), mu.exp()
    for metric in (M.mse, M.rmse, M.r2, M.bias):
        torch.testing.assert_close(metric(skewed, y), metric(mean, y))
    for metric in (M.mae, M.nmad, partial(M.outlier_fraction, threshold=0.5), M.concordance_index):
        torch.testing.assert_close(metric(skewed, y), metric(median, y))
    pair = Independent(LogNormal(torch.stack([mu, -mu], -1), 0.8), 1)
    middle, both = torch.stack([median, 1 / median], -1), torch.stack([y, y], -1)
    torch.testing.assert_close(M.mae(pair, both), M.mae(middle, both))
    torch.testing.assert_close(M.mae(Cauchy(mu, 1.0), y), M.mae(mu, y))
    with pytest.raises(ValueError, match="NaN"):  # it has no mean
        M.rmse(Cauchy(mu, 1.0), y)


def test_keeps_the_precision_and_gradient_of_the_inputs():
    p, y = (t(v) for v in _data())
    assert M.mse(p, y).dtype == torch.float64
    assert M.mse(p.float(), y.float()).dtype == torch.float32
    assert M.mse(p.float(), y).dtype == torch.float64
    assert float(M.mae([1, 2], [1, 4])) == 1.0  # plain numbers
    p.requires_grad_()
    M.rmse(p, y).backward()
    assert torch.isfinite(p.grad).all()


def test_r2_of_a_constant_target():
    y = torch.ones(4)
    assert float(M.r2(y, y)) == 1.0
    assert float(M.r2(y + torch.arange(4.0), y)) == 0.0


@pytest.mark.parametrize("n", [100, 101])
def test_nmad_is_the_scaled_median_absolute_deviation(n):
    p, y = _data((n,))
    y = np.abs(y)  # keeps 1 + y away from 0
    scale = st.norm.ppf(0.75)
    want = st.median_abs_deviation(p - y) / scale
    assert float(M.nmad(t(p), t(y))) == pytest.approx(want, rel=1e-12)
    e = (p - y) / (1 + y)
    want = st.median_abs_deviation(e) / scale
    assert float(M.nmad(t(p), t(y), relative=True)) == pytest.approx(want, rel=1e-12)
    keep = np.arange(n) % 3 > 0
    want = st.median_abs_deviation(e[keep]) / scale
    got = M.nmad(t(p), t(y), relative=True, mask=torch.as_tensor(keep))
    assert float(got) == pytest.approx(want, rel=1e-12)


def test_outlier_fraction_absolute_and_relative():
    p, y = _data()
    y = np.abs(y)
    assert float(M.outlier_fraction(t(p), t(y), threshold=1.0)) == pytest.approx(
        np.mean(np.abs(p - y) > 1.0)
    )
    got = M.outlier_fraction(t(p), t(y), threshold=0.15, relative=True)
    assert float(got) == pytest.approx(np.mean(np.abs(p - y) / (1 + y) > 0.15))


@pytest.mark.parametrize("tail", ["upper", "lower", "both"])
def test_tail_mask_selects_the_tail(tail):
    p, y = _data((203,))
    gap = np.abs(y - np.median(y))
    want = {
        "upper": y >= np.quantile(y, 0.9),
        "lower": y <= np.quantile(y, 0.1),
        "both": gap >= np.quantile(gap, 0.9),
    }[tail]
    mask = M.tail_mask(t(y), tail=tail)
    assert np.array_equal(mask.numpy(), want)
    got = M.mae(t(p), t(y), mask=mask)
    assert float(got) == pytest.approx(np.abs(p - y)[want].mean(), rel=1e-12)


def test_tail_mask_takes_each_target_in_its_own_tail():
    y = torch.stack([torch.arange(10.0), 100 * torch.arange(10.0)], 1)
    assert M.tail_mask(y, quantile=0.8).sum(0).tolist() == [2, 2]
    with pytest.raises(ValueError, match="quantile"):
        M.tail_mask(y, quantile=1.0)
    with pytest.raises(ValueError, match="tail"):
        M.tail_mask(y, tail="middle")


def test_concordance_index_is_a_kendall_tau_without_ties():
    rng = np.random.default_rng(19)
    y = rng.permutation(80).astype(float)
    p = y + rng.normal(size=80) * 20
    tau = st.kendalltau(p, y).statistic
    assert float(M.concordance_index(t(p), t(y))) == pytest.approx((tau + 1) / 2, rel=1e-12)
    nothing = M.concordance_index(t([1.0, 5.0]), t([10.0, 13.0]), censoring=[1, 0])
    assert torch.isnan(nothing)  # no comparable pair


def test_concordance_index_against_all_pairs():
    """With ties, limits on both sides, weights and a mask. Mirrored data have the same index."""
    g = torch.Generator().manual_seed(19)
    for _ in range(60):
        n = int(torch.randint(1, 40, (), generator=g))
        p, y = (torch.randint(0, 12, (n,), generator=g).double() for _ in range(2))
        code, w = torch.randint(-1, 2, (n,), generator=g), torch.rand(n, generator=g).double()
        seen = torch.rand(n, generator=g) > 0.2
        before = (y[:, None] < y) | ((y[:, None] == y) & (code[:, None] != code))
        pairs = (w * seen)[:, None] * (w * seen) * (before & (code[:, None] <= 0) & (code >= 0))
        right = pairs * ((p[:, None] < p) + 0.5 * (p[:, None] == p))
        for s in (1, -1):
            got = M.concordance_index(s * p, s * y, censoring=s * code, mask=seen, weights=w)
            torch.testing.assert_close(
                got, right.sum() / pairs.sum(), rtol=1e-10, atol=1e-12, equal_nan=True
            )
