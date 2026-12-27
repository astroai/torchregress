"""PIT calibration of one target, of several, and by covariate cells."""

from __future__ import annotations

import pytest
import torch
from torch.distributions import (
    Bernoulli,
    Distribution,
    Independent,
    Laplace,
    MultivariateNormal,
    Normal,
    StudentT,
    Uniform,
)

from torchregress.calibration import BinnedPITCalibrator, PITCalibrator
from torchregress.distributions import (
    Empirical,
    Histogram,
    StudentTMixture,
    cdf,
    censor,
    interval,
    marginal,
    mixture,
    tree_map,
    truncate,
)
from torchregress.distributions._recalibrated import Reweighted, _Spline
from torchregress.metrics import coverage, crps
from torchregress.models import create_flow_model

F64 = torch.float64


def _overconfident(n: int, seed: int, scale: float = 2.0) -> tuple[Normal, torch.Tensor]:
    """Model N(mu, 1) for targets N(mu, scale**2)."""
    g = torch.Generator().manual_seed(seed)
    mu = torch.randn(n, generator=g, dtype=F64)
    y = mu + scale * torch.randn(n, generator=g, dtype=F64)
    return Normal(mu, torch.ones_like(mu)), y


def _correlated(n: int, seed: int) -> tuple[MultivariateNormal, torch.Tensor]:
    """Three targets with the right correlations and marginals 0.5, 1 and 2 times as wide as
    the truth; the third is also skewed."""
    g = torch.Generator().manual_seed(seed)
    corr = torch.tensor([[1.0, 0.8, 0.3], [0.8, 1.0, 0.5], [0.3, 0.5, 1.0]], dtype=F64)
    mean = torch.randn(n, 3, generator=g, dtype=F64)
    z = torch.randn(n, 3, generator=g, dtype=F64) @ torch.linalg.cholesky(corr).mT
    r = torch.stack([2.0 * z[:, 0], z[:, 1], 0.5 * (torch.exp(0.5 * z[:, 2]) - 1.0)], 1)
    return MultivariateNormal(mean, corr.expand(n, 3, 3)), mean + r


def _assert_same_maps(got: tuple[_Spline, ...], want: tuple[_Spline, ...]) -> None:
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close((a.x, a.y), (b.x, b.y))


# ── one target ───────────────────────────────────────────────────────


def test_recalibrated_pit_is_uniform_on_held_out_rows() -> None:
    model, y = _overconfident(4000, 0)
    test, yt = _overconfident(20_000, 1)
    out = PITCalibrator().fit(model, y)(test)
    assert out.batch_shape == test.batch_shape
    u = out.cdf(yt)
    for level in (0.1, 0.25, 0.5, 0.75, 0.9):
        assert float((u <= level).double().mean()) == pytest.approx(level, abs=0.015)
    lo, hi = interval(out, alpha=0.1)
    assert float(((yt >= lo) & (yt <= hi)).double().mean()) == pytest.approx(0.9, abs=0.01)
    torch.testing.assert_close(out.mean, test.mean, atol=0.1, rtol=0)
    assert float(out.variance.mean()) == pytest.approx(4.0, rel=0.08)


@pytest.mark.parametrize("m", [300, 1000])
@pytest.mark.parametrize("df", [3.0, 1e6])
def test_the_ends_of_wide_intervals_are_calibrated(df: float, m: int) -> None:
    """The average of the exact coverage over 60 calibration samples. Knots at even ranks leave
    one interval of the spline for all levels below 0.07: 95% intervals then cover 97.7%."""
    torch.manual_seed(0)
    truth = StudentT(torch.full((60,), df, dtype=F64), 0.3, 1.5)
    y = truth.sample((m,))
    flat = Normal(torch.zeros(m, 60, dtype=F64), 1.0)
    pred = Normal(torch.zeros(1, 60, dtype=F64), 1.0)
    out = PITCalibrator().fit(Independent(flat, 1), y)(Independent(pred, 1))
    for alpha in (0.1, 0.05):
        low, high = interval(out, alpha=alpha)
        cover = (cdf(truth, high) - cdf(truth, low)).mean()
        assert float(cover) == pytest.approx(1.0 - alpha, abs=0.006)


def test_stored_pit_values_are_targets_of_the_uniform_law() -> None:
    model, y = _overconfident(500, 0)
    u = model.cdf(y)
    flat = Uniform(torch.zeros_like(u), torch.ones_like(u))
    calibrated = PITCalibrator().fit(flat, u)(flat).cdf(u)
    torch.testing.assert_close(calibrated, PITCalibrator().fit(model, y)(model).cdf(y))


def test_a_knot_at_every_rank_gives_the_finite_sample_property() -> None:
    m, repeats = 19, 4000
    pits = []
    for k in range(repeats):
        model, y = _overconfident(m + 1, k)
        rows = [Normal(model.loc[i], 1.0) for i in (slice(m), slice(m, None))]
        cal = PITCalibrator(n_knots="all").fit(rows[0], y[:m])
        pits.append(cal(rows[1]).cdf(y[m:]))
    u = torch.cat(pits)
    for k in (1, 5, 10, 19):  # P(U <= k / (m + 1)) = k / (m + 1) at every knot
        level = k / (m + 1)
        error = 4.0 * (level * (1.0 - level) / repeats) ** 0.5
        assert float((u <= level + 1e-9).double().mean()) == pytest.approx(level, abs=error)


def test_the_default_map_costs_little_on_calibrated_predictions() -> None:
    model, y = _overconfident(2000, 0, scale=1.0)
    test, yt = _overconfident(20_000, 1, scale=1.0)

    def cost(cal: PITCalibrator) -> float:
        return float((test.log_prob(yt) - cal.fit(model, y)(test).log_prob(yt)).mean())

    assert cost(PITCalibrator()) < 0.02 < 0.2 < cost(PITCalibrator(n_knots="all"))


def test_density_integrates_to_one() -> None:
    model, y = _overconfident(3000, 2)
    out = PITCalibrator().fit(model, y)(Normal(torch.zeros(3, dtype=F64), 1.0))
    grid = torch.linspace(-25.0, 25.0, 50_001, dtype=F64)[:, None].expand(-1, 3)
    mass = torch.trapezoid(out.log_prob(grid).exp(), grid, dim=0)
    torch.testing.assert_close(mass, torch.ones(3, dtype=F64), atol=1e-4, rtol=0)
    draws = out.sample((5000,))
    assert draws.shape == (5000, 3) and float(draws.std()) == pytest.approx(2.0, rel=0.1)


@pytest.mark.parametrize("family", ["student", "histogram", "mixture"])
def test_other_families(family: str) -> None:
    def predict(loc: torch.Tensor) -> Distribution:
        if family == "student":
            return StudentT(5.0, loc, 0.5)
        if family == "histogram":
            edges = torch.linspace(-12.0, 12.0, 121, dtype=F64)
            return Histogram(edges, Laplace(loc[:, None], 0.5).cdf(edges).diff())
        logits, loc = torch.zeros(len(loc), 2, dtype=F64), torch.stack([loc - 0.2, loc + 0.2], -1)
        scale = torch.full_like(loc, 0.4)
        t = StudentTMixture(logits, loc[..., None], scale_diag=scale[..., None], df=5.0)
        return marginal(t, 0)

    (cal_mu, y), (mu, yt) = ((d.loc, y) for d, y in (_overconfident(4000, s, 1.0) for s in (0, 1)))
    out = PITCalibrator().fit(predict(cal_mu), y)(predict(mu))
    u = out.cdf(yt)
    assert abs(float((u <= 0.25).double().mean()) - 0.25) < 0.03
    assert abs(float((u <= 0.9).double().mean()) - 0.9) < 0.03
    assert float(out.log_prob(yt).mean()) > float(predict(mu).log_prob(yt).mean())


def test_targets_beyond_the_support_count_as_the_most_extreme() -> None:
    edges = torch.linspace(0.0, 1.0, 11, dtype=F64)
    pred = Histogram(edges, torch.ones(500, 10, dtype=F64))
    y = torch.rand(500, dtype=F64)
    y[:5] = 7.0
    cal = PITCalibrator().fit(pred, y)
    out = cal(Histogram(edges, torch.ones(1, 10, dtype=F64)))
    assert torch.isfinite(out.log_prob(torch.tensor([0.5], dtype=F64))).all()
    q = out.icdf(torch.tensor([0.5], dtype=F64))
    assert float(q) == pytest.approx(0.5, abs=0.08)
    with pytest.raises(ValueError, match="density"):
        PITCalibrator().fit(pred, y + 20.0)


@pytest.mark.parametrize("family", ["uniform", "mixture", "histogram", "truncated"])
def test_the_cdf_is_0_and_1_at_the_ends_of_the_support(family: str) -> None:
    """Also with targets that pile up there, and those exactly at an end move no knot."""
    n = 2000
    zero, two = torch.zeros(n, dtype=F64), torch.full((n,), 2.0, dtype=F64)
    pred = {
        "uniform": Uniform(zero, two),
        "mixture": mixture([Uniform(zero, two), Uniform(zero, 0.5 * two)]),
        "histogram": Histogram(torch.linspace(0.0, 2.0, 6, dtype=F64), torch.ones(n, 5)),
        "truncated": truncate(Normal(zero, 1.0), 0.0, 2.0),
    }[family]
    g = torch.Generator().manual_seed(0)
    y = 2.0 * torch.special.ndtr(3.0 * torch.randn(n, dtype=F64, generator=g))
    extreme = y.clone()
    extreme[y.argmin()], extreme[y.argmax()] = 0.0, 2.0
    new, moved = (PITCalibrator().fit(pred, t)(pred) for t in (y, extreme))
    for out in (new, moved):
        assert (out.cdf(zero) == 0.0).all() and (out.cdf(two) == 1.0).all()
        assert not out.log_prob(torch.stack([zero, two])).isnan().any()
    torch.testing.assert_close(moved.cdf(y), new.cdf(y), atol=2.0 / n, rtol=0)


def test_rows_survive_tree_map() -> None:
    model, y = _overconfident(1000, 4)
    out = PITCalibrator().fit(model, y)(model)
    part = tree_map(lambda t: t[:10], out)
    torch.testing.assert_close(part.cdf(y[:10]), out.cdf(y)[:10])
    assert part.maps == out.maps


def test_missing_targets_are_left_out() -> None:
    model, y = _overconfident(1000, 5)
    mask = torch.rand(1000, generator=torch.Generator().manual_seed(0)) < 0.7
    some = PITCalibrator().fit(Normal(model.loc[mask], 1.0), y[mask])
    masked = PITCalibrator().fit(model, torch.where(mask, y, torch.nan), mask=mask)
    _assert_same_maps(masked.maps_, some.maps_)


def test_calibrators_chain() -> None:
    model, y = _overconfident(4000, 6)
    a, b = (tree_map(lambda t: t[i::2], model) for i in (0, 1))
    first = PITCalibrator().fit(a, y[::2])
    both = PITCalibrator().fit(first(b), y[1::2])
    test, yt = _overconfident(10_000, 7)
    out = both(first(test))
    lo, hi = interval(out, alpha=0.2)
    assert float(((yt >= lo) & (yt <= hi)).double().mean()) == pytest.approx(0.8, abs=0.03)


# ── several targets ──────────────────────────────────────────────────


def test_each_target_gets_its_own_map_and_the_copula_stays() -> None:
    model, y = _correlated(4000, 0)
    test, yt = _correlated(10_000, 1)
    cal = PITCalibrator().fit(model, y)
    assert len(cal.maps_) == 3
    out = cal(test)
    lo, hi = interval(out, alpha=0.2)
    inside = ((yt >= lo) & (yt <= hi)).double().mean(0)
    torch.testing.assert_close(inside, torch.full((3,), 0.8, dtype=F64), rtol=0, atol=0.03)
    gain = out.log_prob(yt).mean() - test.log_prob(yt).mean()
    # the truth: the same copula with marginals 2, 1 and exp-normal
    assert float(gain) > 1.5
    draws = tree_map(lambda t: t[:1], out).sample((20_000,))[:, 0]
    ranks = draws.argsort(0).argsort(0).double()
    spearman = torch.corrcoef(ranks.T)
    want = 6.0 / torch.pi * torch.asin(test.covariance_matrix[0] / 2.0)
    torch.testing.assert_close(spearman, want, rtol=0, atol=0.03)


def test_independent_targets_stay_independent() -> None:
    model, y = _correlated(2000, 2)
    each = Independent(Normal(model.loc, 1.0), 1)
    out = PITCalibrator().fit(each, y)(each)
    assert type(out) is Independent and out.event_shape == (3,)
    want = PITCalibrator().fit(Normal(model.loc[:, 0], 1.0), y[:, 0])
    torch.testing.assert_close(
        out.base_dist.cdf(y)[:, 0], want(Normal(model.loc[:, 0], 1.0)).cdf(y[:, 0])
    )


def test_targets_missing_at_random() -> None:
    model, y = _correlated(3000, 3)
    mask = torch.rand(y.shape, generator=torch.Generator().manual_seed(1)) < 0.6
    cal = PITCalibrator().fit(model, torch.where(mask, y, torch.nan), mask)
    for j in range(3):
        seen = mask[:, j]
        one = PITCalibrator().fit(Normal(model.loc[seen, j], 1.0), y[seen, j])
        _assert_same_maps(cal.maps_[j : j + 1], one.maps_)


@pytest.mark.parametrize("kind", ["flow", "draws"])
def test_predictions_without_closed_form_marginals_go_through_draws(kind: str) -> None:
    torch.manual_seed(0)
    flow = create_flow_model(2, 1, n_transforms=1, hidden_dims=(8,)).double()

    def predict(x: torch.Tensor) -> Distribution:
        with torch.no_grad():
            dist = flow(x)
            return dist if kind == "flow" else Empirical(dist.sample((400,)), event_dims=1)

    x, xt = torch.randn(1500, 1, dtype=F64), torch.randn(1500, 1, dtype=F64)
    y, yt = (3.0 * flow(t).sample() for t in (x, xt))
    out = PITCalibrator(n_samples=400).fit(predict(x), y)(predict(xt))
    assert isinstance(out, Empirical) and out.event_shape == (2,)
    lo, hi = interval(out, alpha=0.2)
    inside = ((yt >= lo) & (yt <= hi)).double().mean(0)
    torch.testing.assert_close(inside, torch.full((2,), 0.8, dtype=F64), rtol=0, atol=0.05)


def test_moved_draws_keep_their_ranks() -> None:
    g = torch.Generator().manual_seed(0)
    draws = torch.randn(300, 50, 2, generator=g, dtype=F64)
    pred = Empirical(draws, event_dims=1)
    cal = PITCalibrator().fit(pred, 2.0 * torch.randn(50, 2, generator=g, dtype=F64))
    out = cal(pred)
    assert isinstance(out, Empirical)
    torch.testing.assert_close(out.samples.argsort(0), draws.argsort(0))


def test_draws_with_weights_count_as_those_they_stand_for() -> None:
    """Two halves in a mixture are the draws themselves, and those beyond a limit do not count."""
    g = torch.Generator().manual_seed(0)
    x, y = (k * torch.randn(n, 300, generator=g, dtype=F64) for k, n in ((1.0, 40), (1.5, 1)))
    want = PITCalibrator().fit(Empirical(x), y[0])(Empirical(x)).samples.sort(0).values
    halves = mixture([Empirical(x[:20]), Empirical(x[20:])], torch.zeros(2))
    for pred in (halves, truncate(Empirical(torch.cat([x[:7] - 100.0, x])), low=-50.0)):
        out = PITCalibrator(n_samples=40).fit(pred, y[0])(pred)
        assert isinstance(out, Empirical) and out.n_samples == 40
        torch.testing.assert_close(out.samples, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ["mixture", "shifted", "truncated"])
def test_draws_with_weights_are_calibrated_on_new_rows(kind: str) -> None:
    g = torch.Generator().manual_seed(1)

    def rows() -> tuple[Distribution, torch.Tensor]:
        mean, y = torch.randn(2, 6000, generator=g, dtype=F64)
        x = mean + 0.5 * torch.randn(40, 6000, generator=g, dtype=F64)
        if kind == "mixture":
            parts = [Empirical(x[:25]), Empirical(mean + 1.3 * (x[25:] - mean))]
            return mixture(parts, x.new_tensor([0.3, 0.7]).log()), mean + y
        if kind == "truncated":  # the targets know no such limit
            return truncate(Empirical(x), low=mean - 0.8), mean + y
        edges, ratio = x.new_tensor([-1.0, 0.0, 1.0]), x.new_tensor([0.5, 0.0, -0.5, 1.0])
        return Reweighted.by_bin(Empirical(x), edges, ratio), mean + y

    cal = PITCalibrator().fit(*rows())
    new, y = rows()
    out = cal(new)
    assert isinstance(out, Empirical)
    for alpha in (0.1, 0.2, 0.5):
        assert float(coverage(out, y, alpha=alpha)) == pytest.approx(1.0 - alpha, abs=0.02)
    assert float(crps(out, y)) < float(crps(new, y))
    assert float(out.samples.abs().max()) < 30.0


def test_whole_numbers_zeros_and_a_row_without_draws() -> None:
    g = torch.Generator().manual_seed(2)
    few, many = (torch.poisson(torch.full((25, 2000), m), g) for m in (2.0, 4.0))
    counts = mixture([Empirical(few), Empirical(many)], torch.zeros(2))
    y = torch.poisson(torch.full((2000,), 3.5), g)
    out = PITCalibrator().fit(counts, y)(counts).samples
    assert torch.equal(out, out.round()) and float(out.mean()) == pytest.approx(3.5, abs=0.1)
    x = torch.randn(50, 2000, generator=g)
    x[:, 7] = 5.0  # beyond the limit
    pred = censor(truncate(Empirical(x), high=3.0), low=0.8)
    y = torch.randn(2000, generator=g).clamp_min(0.8)
    with pytest.raises(ValueError, match="NaN in pred; leave out rows with missing values, or"):
        PITCalibrator().fit(pred, y)
    out = PITCalibrator().fit(pred, y, mask=torch.arange(2000) != 7)(pred).samples
    assert out[:, 7].isnan().all() and not out[:, 8:].isnan().any()
    assert float((out[:, 8:] == 0.8).float().mean()) == pytest.approx(0.788, abs=0.03)


def test_targets_just_below_draws_that_end_in_zeros() -> None:
    """How far below is not known in units of a tail without a width: draws went to -900."""
    g = torch.Generator().manual_seed(1)
    middle = torch.randn(4000, generator=g)
    x = (middle + 0.7 * torch.randn(10, 4000, generator=g)).clamp_min(0.0)
    y = (middle + torch.randn(4000, generator=g)).clamp_min(0.0)
    y += 0.001 * torch.randn(4000, generator=g)
    old, new = Empirical(x[:, :2000]), Empirical(x[:, 2000:])
    out = PITCalibrator().fit(old, y[:2000])(new)
    assert float(out.samples.min()) > -3.0
    assert float(crps(out, y[2000:])) < 0.96 * float(crps(new, y[2000:]))


def test_errors() -> None:
    cal = PITCalibrator()
    with pytest.raises(RuntimeError, match="fitted before use"):
        cal(Normal(0.0, 1.0))
    with pytest.raises(NotImplementedError, match="Bernoulli has no cdf"):
        cal.fit(Bernoulli(torch.full((10,), 0.5)), torch.ones(10))
    with pytest.raises(ValueError, match="y has shape"):
        cal.fit(Normal(torch.zeros(10), 1.0), torch.zeros(9))
    with pytest.raises(TypeError, match="Distribution"):
        cal.fit(torch.rand(10), torch.rand(10))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_knots"):
        PITCalibrator(n_knots=1)
    with pytest.raises(ValueError, match="NaN"):
        cal.fit(Normal(torch.zeros(10), 1.0), torch.full((10,), torch.nan))
    model, y = _correlated(100, 0)
    with pytest.raises(ValueError, match="3 targets"):
        cal.fit(model, y)(marginal(model, [0, 1]))


# ── by covariate cells ───────────────────────────────────────────────


def _heteroscedastic(n: int, seed: int) -> tuple[Normal, torch.Tensor, torch.Tensor]:
    """Truth N(0, 1); predictive sd 0.6 + 1.2 c: too narrow at small c, too wide at large c."""
    g = torch.Generator().manual_seed(seed)
    c = torch.rand(n, generator=g, dtype=F64)
    y = torch.randn(n, generator=g, dtype=F64)
    return Normal(torch.zeros_like(y), 0.6 + 1.2 * c), y, c


def _cov68(u: torch.Tensor) -> float:
    return float(((u >= 0.16) & (u <= 0.84)).double().mean())


def test_binned_map_restores_coverage_where_a_global_map_cannot() -> None:
    model_cal, y_cal, c_cal = _heteroscedastic(20_000, 0)
    model, y, c = _heteroscedastic(20_000, 1)
    glob = PITCalibrator().fit(model_cal, y_cal)(model).cdf(y)
    binned = BinnedPITCalibrator(n_bins=8).fit(model_cal, y_cal, c_cal)(model, c).cdf(y)
    low, high = c < 0.25, c > 0.75
    assert _cov68(glob) == pytest.approx(0.68, abs=0.02)  # marginally fine ...
    assert _cov68(glob[low]) < 0.6 and _cov68(glob[high]) > 0.75  # ... not by c
    for m in (low, high):
        assert _cov68(binned[m]) == pytest.approx(0.68, abs=0.03)
    assert binned.dtype == y.dtype and binned.shape == y.shape


def test_each_cell_has_the_map_of_its_rows() -> None:
    model, y, c = _heteroscedastic(2000, 2)
    cal = BinnedPITCalibrator(n_bins=(2,), min_count=50).fit(model, y, c[:, None])
    cell = cal.cells(c)
    assert torch.bincount(cell).tolist() == [1000, 1000]
    out = cal(model, c)
    for k in (0, 1):
        rows = tree_map(lambda t: t[cell == k], model)
        alone = PITCalibrator().fit(rows, y[cell == k])
        _assert_same_maps(alone.maps_, cal.maps_[k : k + 1])
        torch.testing.assert_close(alone(rows).cdf(y[cell == k]), out.cdf(y)[cell == k])


def test_nested_cells_hold_equal_counts_for_correlated_covariates() -> None:
    model_cal, y_cal, c_cal = _heteroscedastic(8000, 4)
    g = torch.Generator().manual_seed(5)
    # the second covariate tracks the first: a product grid leaves off-diagonal cells empty
    c2 = c_cal + 0.02 * torch.randn(c_cal.shape, generator=g, dtype=F64)
    cov = torch.stack([c_cal, c2], 1)
    with pytest.raises(ValueError, match="min_count"):
        BinnedPITCalibrator(n_bins=(4, 4), min_count=200).fit(model_cal, y_cal, cov)
    cal = BinnedPITCalibrator(n_bins=(4, 4), min_count=200, nested=True).fit(model_cal, y_cal, cov)
    counts = torch.bincount(cal.cells(cov), minlength=16)
    assert int(counts.min()) >= 490 and int(counts.max()) <= 510
    model, y, c = _heteroscedastic(20_000, 6)
    c2t = c + 0.02 * torch.randn(c.shape, generator=g, dtype=F64)
    u = cal(model, torch.stack([c, c2t], 1)).cdf(y)
    for m in (c < 0.25, c > 0.75):
        assert _cov68(u[m]) == pytest.approx(0.68, abs=0.03)
    one = BinnedPITCalibrator(n_bins=(3, 1), min_count=50, nested=True).fit(model_cal, y_cal, cov)
    assert int(one.cells(cov).max()) == 2


def test_binned_calibrator_fails_closed() -> None:
    model, y, c = _heteroscedastic(300, 3)
    with pytest.raises(ValueError, match="min_count"):
        BinnedPITCalibrator(n_bins=10, min_count=100).fit(model, y, c)
    with pytest.raises(RuntimeError, match="fitted"):
        BinnedPITCalibrator()(model, c)
    cal = BinnedPITCalibrator(n_bins=2, min_count=10).fit(model, y, c)
    with pytest.raises(ValueError, match="columns of x"):
        cal(model, torch.stack([c, c], 1))
    with pytest.raises(ValueError, match="finite"):
        cal(model, torch.full_like(c, float("nan")))
    with pytest.raises(ValueError, match="rows of x"):
        cal(model, c[:10])
    with pytest.raises(ValueError, match="n_bins"):
        BinnedPITCalibrator(n_bins=(2, 2)).fit(model, y, c)
    with pytest.raises(TypeError, match="scalar-event"):
        cal(Independent(Normal(torch.zeros(150, 2), 1.0), 1), c[:150])
