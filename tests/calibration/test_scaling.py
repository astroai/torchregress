"""VarianceTemperatureScaler: closed form, known parameters, noisy and wrong labels."""

import math
import warnings

import pytest
import torch
from torch.distributions import (
    AffineTransform,
    Exponential,
    Gamma,
    HalfCauchy,
    Independent,
    Laplace,
    Normal,
    StudentT,
)

from torchregress.calibration import VarianceTemperatureScaler
from torchregress.distributions import (
    GEV,
    Empirical,
    QuantileDistribution,
    contains,
    mixture,
    propagate,
)
from torchregress.metrics import crps, nll

DT = torch.float64


def _rows(n, seed=0, t=1.0, floor=0.0, power=0.0, df=None, unit=1.0):
    """Predictions with log-normal variances of median ``unit``, and errors of the stated law."""
    torch.manual_seed(seed)
    mean, v = torch.randn(n, dtype=DT), (0.8 * torch.randn(n, dtype=DT)).exp()
    true = t * v ** (1 + power) + floor
    z = (
        torch.randn(n, dtype=DT)
        if df is None
        else StudentT(torch.tensor(df, dtype=DT)).sample((n,))
    )
    s = math.sqrt(unit)
    return Normal(s * mean, s * v.sqrt()), s * (mean + true.sqrt() * z)


def test_temperature_is_the_mean_squared_standardized_error():
    pred, y = _rows(300, t=3.0)
    cal = VarianceTemperatureScaler().fit(pred, y)
    expected = ((y - pred.mean) ** 2 / pred.variance).mean()
    assert cal.temperature_ == pytest.approx(float(expected), rel=1e-12)
    out = cal(pred)
    assert isinstance(out, Normal)
    torch.testing.assert_close(out.variance, expected * pred.variance)
    torch.testing.assert_close(out.mean, pred.mean)
    assert (cal.floor_, cal.power_, cal.df_) == (0.0, 0.0, math.inf)


@pytest.mark.parametrize("unit", [1.0, 1e-12, 1e12])
def test_recovers_the_error_model_in_any_unit(unit):
    pred, y = _rows(40_000, t=1.5, floor=0.6, power=-0.3, unit=unit)
    cal = VarianceTemperatureScaler(floor=True, power=True).fit(pred, y)
    assert cal.temperature_ == pytest.approx(1.5, rel=0.1)
    assert cal.floor_ == pytest.approx(0.6 * unit, rel=0.15)
    assert cal.power_ == pytest.approx(-0.3, abs=0.06)
    v = pred.variance  # the attributes are the whole fit
    formula = cal.temperature_ * v * (v / cal.unit_) ** cal.power_ + cal.floor_
    torch.testing.assert_close(cal(pred).variance, formula)
    # A temperature alone leaves the sharpest predictions too narrow.
    sharp = pred.variance < pred.variance.quantile(0.1)
    plain = VarianceTemperatureScaler().fit(pred, y)
    inside, before = (contains(p, y, alpha=0.1)[sharp] for p in (cal(pred), plain(pred)))
    assert float(inside.double().mean()) == pytest.approx(0.9, abs=0.02)
    assert float(before.double().mean()) < 0.8


def test_fit_is_a_maximum_of_the_likelihood():
    pred, y = _rows(2000, t=1.5, floor=0.3, df=6.0)
    cal = VarianceTemperatureScaler(floor=True, power=True, student_t=True).fit(pred, y)
    best = float(nll(cal(pred), y))
    for name in ("temperature_", "floor_", "power_", "df_"):
        value = getattr(cal, name)
        for factor in (0.95, 1.05):
            setattr(cal, name, value * factor)
            assert float(nll(cal(pred), y)) > best
        setattr(cal, name, value)


def test_student_t_covers_at_two_levels():
    pred, y = _rows(20_000, t=2.0, df=4.0)
    cal = VarianceTemperatureScaler(student_t=True).fit(pred, y)
    assert cal.df_ == pytest.approx(4.0, abs=0.4) and isinstance(cal(pred), StudentT)
    for alpha in (0.32, 0.01):
        assert float(contains(cal(pred), y, alpha=alpha).double().mean()) == pytest.approx(
            1 - alpha, abs=0.012
        )
    gaussian = _rows(5000, seed=1)
    assert VarianceTemperatureScaler(student_t=True).fit(*gaussian).df_ > 30


def test_label_noise_is_not_attributed_to_the_model():
    pred, y = _rows(20_000, t=1.5)
    noise = 3.0 * torch.rand(20_000, dtype=DT)
    noisy = y + noise.sqrt() * torch.randn(20_000, dtype=DT)
    cal = VarianceTemperatureScaler().fit(pred, noisy, target_var=noise)
    assert cal.temperature_ == pytest.approx(1.5, rel=0.08)
    assert VarianceTemperatureScaler().fit(pred, noisy).temperature_ > 2.5


def test_wrong_labels_do_not_widen_the_predictions():
    pred, y = _rows(10_000, t=1.5)
    wrong = torch.rand(10_000) < 0.05
    y = torch.where(wrong, 100 * torch.rand(10_000, dtype=DT) - 50, y)
    assert VarianceTemperatureScaler().fit(pred, y).temperature_ > 20
    one = VarianceTemperatureScaler().fit(pred, y, inlier_prob=0.95)
    each = VarianceTemperatureScaler().fit(pred, y, inlier_prob=torch.where(wrong, 0.1, 0.99))
    assert one.temperature_ == pytest.approx(1.5, rel=0.08)
    assert each.temperature_ == pytest.approx(1.5, rel=0.08)
    sure = VarianceTemperatureScaler().fit(pred, y, inlier_prob=1.0)
    assert sure.temperature_ == pytest.approx(
        VarianceTemperatureScaler().fit(pred, y).temperature_, rel=1e-6
    )


@pytest.mark.parametrize("parts", [1, 2])
def test_one_wrong_label_does_not_decide_a_likelihood(parts):
    pred, y = _rows(2000, t=1.5)
    if parts == 2:
        pred = mixture([Normal(pred.mean, s * pred.stddev) for s in (0.7, 1.2)])
    right = torch.ones(2000, dtype=torch.bool).index_fill(0, torch.tensor([3, 70]), False)
    clean = VarianceTemperatureScaler().fit(pred, y, right).temperature_
    y[3], y[70] = 1e6, -9999.0
    with pytest.warns(UserWarning, match=r"leaves out 2 of 2000 targets, at \[3, 70\]") as caught:
        cal = VarianceTemperatureScaler().fit(pred, y)
    assert cal.temperature_ == clean and caught[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert VarianceTemperatureScaler().fit(pred, y, inlier_prob=1.0).temperature_ > 1e6
        # Heavy tails give no row much weight.
        heavy = VarianceTemperatureScaler(student_t=True).fit(pred, y)(pred)
        assert float(contains(heavy, y, alpha=0.1).double().mean()) == pytest.approx(0.9, abs=0.04)
        # Fewer than a hundred rows cannot tell, nor can rows with no error at all.
        assert VarianceTemperatureScaler().fit(pred, y, torch.arange(2000) < 50).temperature_ > 1e6
        y = pred.mean.clone().index_fill(0, torch.tensor(5), 50.0)
        assert VarianceTemperatureScaler().fit(pred, y).temperature_ > 0.1


def test_at_most_one_label_in_a_hundred_is_left_out():
    pred = Normal(torch.zeros(300, dtype=DT), 1.0)
    y = 2.0 ** torch.arange(300, dtype=DT)  # each outweighs all smaller ones
    with pytest.warns(UserWarning, match=r"leaves out 3 of 300 targets, at \[299, 298, 297\]:"):
        cal = VarianceTemperatureScaler().fit(pred, y)
    assert cal.temperature_ == pytest.approx(float(y[:-3].square().mean()), rel=1e-12)


def test_wrong_labels_are_named_by_row_and_target():
    torch.manual_seed(0)
    pred = Independent(Normal(torch.zeros(300, 2, dtype=DT), 1.0), 1)
    y = pred.sample()
    y[7, 1] = 1e3
    with pytest.warns(UserWarning, match=r"1 of 600 targets, at \[\[7, 1\]\]"):
        cal = VarianceTemperatureScaler().fit(pred, y)
    assert cal.temperature_ == pytest.approx(1.0, abs=0.1)


def test_other_families_are_stretched_about_their_mean():
    base = Laplace(torch.randn(200, 2, dtype=DT), 1.0)
    y = base.mean + 3 * (base.sample() - base.mean)
    cal = VarianceTemperatureScaler().fit(Independent(base, 1), y)
    out = cal(Independent(base, 1))
    assert isinstance(out, Independent) and isinstance(out.base_dist, Laplace)
    torch.testing.assert_close(out.variance, cal.temperature_ * base.variance)
    skewed = Exponential(torch.ones(50))
    wide = VarianceTemperatureScaler().fit(Normal(torch.zeros(50), 1.0), 2 * torch.randn(50))(
        skewed
    )
    torch.testing.assert_close(wide.mean, skewed.mean)
    vector = Independent(Normal(torch.zeros(5, 2), 1.0), 1)
    t = VarianceTemperatureScaler(student_t=True).fit(vector, torch.randn(5, 2))(vector)
    assert t.batch_shape == (5,) and t.event_shape == (2,)


def _is_best(score, pred, y, cal):
    best = float(score(cal(pred), y))
    for factor in (0.96, 1.04):
        other = VarianceTemperatureScaler()
        other.temperature_ = cal.temperature_ * factor
        assert float(score(other(pred), y)) > best


def test_a_shape_with_a_smooth_density_is_scaled_by_its_own_likelihood():
    torch.manual_seed(0)
    mean, scale = torch.randn(10_000, dtype=DT), torch.rand(10_000, dtype=DT) + 0.2
    heavy = StudentT(torch.tensor(3.0, dtype=DT), mean, scale)
    y = mean + 2 * (heavy.sample() - mean)
    cal = VarianceTemperatureScaler().fit(heavy, y)
    assert cal.temperature_ == pytest.approx(4.0, rel=0.1)
    _is_best(nll, heavy, y, cal)
    # An ensemble of equal members is one Normal.
    normal = Normal(mean, scale)
    members = mixture(Normal(mean.expand(3, -1), scale.expand(3, -1)), dim=0)
    one, many = (VarianceTemperatureScaler().fit(p, y).temperature_ for p in (normal, members))
    assert many == pytest.approx(one, rel=1e-4)


@pytest.mark.parametrize("unit", [1.0, 1e-9, 1e9])
def test_draws_and_quantiles_are_scaled_by_their_crps(unit):
    # The outermost quantiles of a prediction, and a few of its draws, are far too wide. They
    # make its variance, and say nothing about the intervals inside them.
    torch.manual_seed(0)
    mean = torch.randn(2000, dtype=DT)
    middle = torch.linspace(0.05, 0.95, 19).tolist()
    levels = torch.tensor([0.001, 0.01, *middle, 0.99, 0.999], dtype=DT)
    z = Normal(0.0, 1.0).icdf(levels)
    z[0], z[-1] = -60.0, 60.0
    y = unit * (mean + 1.5 * torch.randn(2000, dtype=DT))
    quantiles = QuantileDistribution(levels, unit * (mean[:, None] + z))
    draws = unit * (mean + torch.randn(400, 2000, dtype=DT))
    draws[0], draws[1] = unit * (mean - 60.0), unit * (mean + 60.0)
    for pred in (quantiles, Empirical(draws)):
        assert float(((y - pred.mean) ** 2 / pred.variance).mean()) < 0.5
        cal = VarianceTemperatureScaler().fit(pred, y)
        assert cal.temperature_**0.5 == pytest.approx(1.5, rel=0.06)
        assert float(contains(cal(pred), y, alpha=0.2).double().mean()) == pytest.approx(
            0.8, abs=0.03
        )
        _is_best(crps, pred, y, cal)
        both = VarianceTemperatureScaler(floor=True, power=True).fit(pred, y)
        assert float(crps(both(pred), y)) <= float(crps(cal(pred), y)) * (1 + 1e-6)


def test_a_value_that_most_targets_share_stays_in_place():
    # As boosted quantiles predict an amount that is often zero. A stretch by any factor but one
    # moves that value off its targets.
    torch.manual_seed(0)
    levels = torch.linspace(0.05, 0.95, 19, dtype=DT)
    amount = (0.5 + torch.rand(1000, 1, dtype=DT)) * (levels - 0.8).clamp_min(0.0)
    pred = QuantileDistribution(levels, 0.1 + amount)
    y = 0.1 + 1.2 * (pred.icdf(torch.rand(1000, dtype=DT)) - 0.1)
    for law in (pred, Empirical(pred.sample((200,)))):
        for options in ({}, {"floor": True, "power": True}):
            cal = VarianceTemperatureScaler(**options).fit(law, y)
            assert (cal.temperature_, cal.floor_, cal.power_) == (1.0, 0.0, 0.0)
            assert torch.equal(crps(cal(law), y, reduction="none"), crps(law, y, reduction="none"))
            assert float(contains(cal(law), y, alpha=0.1).double().mean()) > 0.85


def test_the_weights_of_doubtful_labels_in_a_crps():
    torch.manual_seed(0)
    pred = Empirical(torch.randn(50, 500, dtype=DT))
    y, wrong = 2 * torch.randn(500, dtype=DT), torch.rand(500) < 0.1
    left_out = VarianceTemperatureScaler().fit(pred, y, ~wrong).temperature_
    y = torch.where(wrong, 1e3, y)
    weighted = VarianceTemperatureScaler().fit(pred, y, inlier_prob=(~wrong).double())
    assert weighted.temperature_ == pytest.approx(left_out, rel=1e-4)


def test_a_bound_does_not_decide_the_factor():
    torch.manual_seed(0)
    for law in (Exponential(torch.ones(2000, dtype=DT)), GEV(0.0, torch.ones(2000, dtype=DT), 0.3)):
        y = law.mean + 0.5 * (law.sample() - law.mean)
        y[0] = -5.0  # outside: a likelihood would be zero
        assert VarianceTemperatureScaler().fit(law, y).temperature_ == pytest.approx(0.25, rel=0.1)


def test_a_bound_is_found_wherever_it_lies():
    torch.manual_seed(1)
    law = Gamma(torch.full((2000,), 3.0, dtype=DT), 1.0)
    y = (law.mean + 1.3 * (law.sample() - law.mean)).clamp_min(1e-3)
    expected = VarianceTemperatureScaler().fit(law, y).temperature_
    for zero, sign in ((5.0, 1.0), (0.0, -1.0)):
        moved = propagate(AffineTransform(zero, sign), law)
        found = VarianceTemperatureScaler().fit(moved, zero + sign * y).temperature_
        assert found == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("inside", [False, True])
def test_predictions_made_in_inference_mode(inside):
    torch.manual_seed(0)
    mean, y = torch.randn(200), 2 * torch.randn(200)
    expected = VarianceTemperatureScaler().fit(StudentT(5.0, mean, 1.0), y).temperature_
    with torch.inference_mode():
        pred = StudentT(5.0, mean * 1, torch.ones(200))
    with torch.inference_mode(inside):
        cal = VarianceTemperatureScaler().fit(pred, y)
        assert cal.temperature_ == expected and cal(pred).mean.shape == (200,)


def test_mask_leaves_out_missing_targets(no_checks):
    pred, y = _rows(400)
    keep = torch.rand(400) < 0.7
    masked = VarianceTemperatureScaler().fit(pred, y.masked_fill(~keep, math.nan), keep)
    kept = VarianceTemperatureScaler().fit(Normal(pred.loc[keep], pred.scale[keep]), y[keep])
    assert masked.temperature_ == pytest.approx(kept.temperature_, rel=1e-12)
    # The parameters of a missing row may be anything.
    df = torch.where(keep, 5.0, math.nan).to(DT)
    heavy = StudentT(df, pred.loc, pred.scale)
    masked = VarianceTemperatureScaler().fit(heavy, y.masked_fill(~keep, math.nan), keep)
    kept = VarianceTemperatureScaler().fit(
        StudentT(df[keep], pred.loc[keep], pred.scale[keep]), y[keep]
    )
    assert masked.temperature_ == pytest.approx(kept.temperature_, rel=1e-6)


def test_refusals():
    pred, y = _rows(20)
    with pytest.raises(RuntimeError, match="fit"):
        VarianceTemperatureScaler()(pred)
    with pytest.raises(ValueError, match="finite"):
        VarianceTemperatureScaler().fit(pred, y * math.nan)
    with pytest.raises(ValueError, match="variance"):
        VarianceTemperatureScaler().fit(Normal(y, torch.full((20,), math.inf)), y)
    with pytest.raises(ValueError, match="variance"):  # and an infinite mean
        VarianceTemperatureScaler().fit(HalfCauchy(torch.ones(20)), y.abs())
    with pytest.raises(ValueError, match="inlier_prob"):
        VarianceTemperatureScaler().fit(pred, y, inlier_prob=1.5)
    with pytest.raises(ValueError, match="target_var"):
        VarianceTemperatureScaler().fit(pred, y, target_var=-y.abs())
    with pytest.raises(ValueError, match="shape"):
        VarianceTemperatureScaler().fit(pred, y[:5])
    with pytest.raises(TypeError, match="Distribution"):
        VarianceTemperatureScaler().fit(y, y)
