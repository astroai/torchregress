"""Distributions recalibrated through their CDF, and the maps that do it."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
import torch.distributions as D

from torchregress.distributions import (
    GEV,
    Empirical,
    SkewNormal,
    _recalibrated,
    cdf,
    convolve,
    from_table,
    interval,
    marginal,
    mixture,
    propagate,
    quantile,
    to_table,
    tree_map,
    truncate,
)
from torchregress.distributions._affine import scale_about
from torchregress.distributions._recalibrated import (
    Recalibrated,
    RecalibratedJoint,
    Rescored,
    Reweighted,
    _Spline,
    score_map,
)
from torchregress.distributions._univariate import _cdf_ends, _from_normal_scores
from torchregress.metrics import crps

F64 = torch.float64


def _g(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=_g(seed), dtype=F64)


# ── the map ──────────────────────────────────────────────────────────


def test_spline_interpolates_increases_and_inverts() -> None:
    x = torch.tensor([-2.0, -0.5, 0.0, 0.7, 3.0], dtype=F64)
    y = torch.tensor([-3.0, -2.9, 0.5, 0.6, 1.0], dtype=F64)
    spline = _Spline(x, y)
    torch.testing.assert_close(spline(x)[0], y)
    v = torch.linspace(-6.0, 6.001, 4001, dtype=F64)
    out, log_slope = spline(v)
    assert bool((out.diff() > 0).all())
    back, same_slope = spline(out, inverse=True)
    torch.testing.assert_close(back, v, rtol=0, atol=1e-9)
    torch.testing.assert_close(same_slope, log_slope, rtol=0, atol=1e-6)
    slope = torch.func.grad(lambda t: spline(t)[0].sum())(v)
    torch.testing.assert_close(log_slope.exp(), slope)
    at_knot = spline(torch.stack([x - 1e-9, x + 1e-9]))[1]  # no jump: it is C1
    torch.testing.assert_close(at_knot[0], at_knot[1], rtol=0, atol=1e-6)
    # linear beyond the knots, and exact where the knots lie on a line
    torch.testing.assert_close(
        spline(torch.tensor([-12.0]).double())[0], torch.tensor([-11 / 3]).double()
    )
    line, zero = _Spline(x, 2.0 * x + 1.0)(v)
    torch.testing.assert_close(line, 2.0 * v + 1.0)
    torch.testing.assert_close(zero, torch.full_like(v, math.log(2.0)))


def test_spline_rejects_bad_knots() -> None:
    with pytest.raises(ValueError, match="same length"):
        _Spline([0.0], [0.0])
    with pytest.raises(ValueError, match="increasing"):
        _Spline([0.0, 1.0, 1.0], [0.0, 1.0, 2.0])


@pytest.mark.parametrize(("m", "expected"), [(5, 5), (300, 10), (2000, 22), (100_000, 98)])
def test_score_map_picks_its_number_of_knots(m: int, expected: int) -> None:
    assert len(score_map(_randn(m)).x) == expected


def test_score_map_puts_ranks_on_normal_scores() -> None:
    w = _randn(99)
    spline = score_map(w, "all")
    levels = torch.special.ndtr(spline(w.sort().values)[0])
    torch.testing.assert_close(levels, torch.arange(1, 100, dtype=F64) / 100)
    # ties share one knot at their mean rank, one distinct value is a shift
    tied = score_map(torch.tensor([0.0, 0.0, 1.0]), "all")
    torch.testing.assert_close(torch.special.ndtr(tied.y), torch.tensor([1.5, 3.0]).double() / 4)
    out, log_slope = score_map(torch.zeros(3))(torch.tensor([0.0, 2.0], dtype=F64))
    torch.testing.assert_close(out, torch.tensor([0.0, 2.0], dtype=F64))
    torch.testing.assert_close(log_slope, torch.zeros(2, dtype=F64))
    with pytest.raises(ValueError, match="at least one"):
        score_map(torch.zeros(0))


@pytest.mark.parametrize("m", [300, 2000, 20_000])
def test_the_knots_have_evenly_spaced_normal_scores(m: int) -> None:
    """From the smallest score to the largest, up to the rounding of the first and last ranks."""
    w = _randn(m)
    spline = score_map(w)
    assert spline.x[0] == w.min() and spline.x[-1] == w.max()
    gap = spline.y.diff()
    assert gap[2:-2].max() < 1.2 * gap[2:-2].min() and gap.max() < 1.8 * gap.min()


@pytest.mark.parametrize("n_knots", [None, "all", 2, 6])
def test_symmetric_scores_give_an_odd_map(n_knots: object) -> None:
    r = _randn(200).abs()
    spline = score_map(torch.cat([r, -r]), n_knots)  # type: ignore[arg-type]
    torch.testing.assert_close(spline.x, -spline.x.flip(0))
    torch.testing.assert_close(spline.y, -spline.y.flip(0), rtol=0, atol=1e-12)


# ── one target ───────────────────────────────────────────────────────

_IDENTITY = _Spline([-1.0, 0.0, 2.0], [-1.0, 0.0, 2.0])


def _bases() -> dict[str, D.Distribution]:
    loc = _randn(4)
    parts = [D.Normal(loc, 0.6), D.StudentT(torch.full((4,), 4.0, dtype=F64), loc + 1.0, 1.2)]
    return {
        "normal": D.Normal(loc, torch.tensor(1.5, dtype=F64)),
        "student": parts[1],
        "mixture": mixture(parts),
        "log-normal": D.LogNormal(loc, torch.tensor(0.5, dtype=F64)),
        "gamma": D.Gamma(loc.exp() + 1.0, torch.tensor(2.0, dtype=F64)),
    }


@pytest.mark.parametrize("name", list(_bases()))
def test_identity_map_returns_the_base_law(name: str) -> None:
    base = _bases()[name]
    out = Recalibrated(base, (_IDENTITY,))
    y = base.sample((3,)) if name != "mixture" else _randn(3, 4)
    torch.testing.assert_close(out.log_prob(y), base.log_prob(y))
    q = torch.rand(3, 4, generator=_g(2), dtype=F64)
    torch.testing.assert_close(out.cdf(out.icdf(q)), q)
    assert out.support is base.support or str(out.support) == str(base.support)
    if name != "student":  # tails too heavy for a quadrature over scores within 8
        torch.testing.assert_close(out.mean, base.mean, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("name", list(_bases()))
def test_density_is_the_derivative_of_the_cdf(name: str) -> None:
    out = Recalibrated(_bases()[name], (score_map(1.5 * _randn(400) - 0.3),))
    y = out.icdf(torch.tensor([1e-3, 0.2, 0.5, 0.9, 0.9999], dtype=F64)[:, None].expand(5, 4))
    h = 1e-5 * y.abs()
    slope = (out.cdf(y + h) - out.cdf(y - h)) / (2 * h)
    torch.testing.assert_close(out.log_prob(y).exp(), slope, rtol=1e-4, atol=1e-7)


def test_moments_match_draws_and_cells_pick_their_maps() -> None:
    # the first cell was fitted where the model is twice too wide, the second where it is twice
    # too narrow
    maps = (score_map(0.5 * _randn(4000)), score_map(2.0 * _randn(4000, seed=1)))
    out = Recalibrated(D.Normal(torch.zeros(2, dtype=F64), 1.0), maps, torch.tensor([0, 1]))
    torch.testing.assert_close(out.stddev, torch.tensor([0.5, 2.0], dtype=F64), rtol=0.05, atol=0)
    torch.manual_seed(0)
    draws = out.sample((40_000,))
    torch.testing.assert_close(out.mean, draws.mean(0), rtol=0.0, atol=0.03)
    torch.testing.assert_close(out.variance, draws.var(0), rtol=0.05, atol=0.0)
    lo, hi = interval(out, alpha=0.1)
    torch.testing.assert_close(out.cdf(hi) - out.cdf(lo), torch.full((2,), 0.9, dtype=F64))
    one = Recalibrated(D.Normal(torch.zeros(1, dtype=F64), 1.0), maps[1:])
    y = _randn(7, 1)
    torch.testing.assert_close(out.log_prob(y.expand(7, 2))[:, 1:], one.log_prob(y))


def test_far_tails_stay_finite_in_float32() -> None:
    base = D.Normal(torch.zeros(4), torch.full((4,), 0.05))
    out = Recalibrated(base, (score_map(_randn(400) / 0.05),))  # scores of about 20
    far = torch.tensor([-8.0, 8.0, -3.0, 3.0])
    assert out.mean.dtype == out.log_prob(far).dtype == torch.float32
    assert bool(torch.isfinite(out.log_prob(far)).all())
    torch.testing.assert_close(out.stddev, torch.ones(4), rtol=0.1, atol=0)
    assert out.icdf(torch.zeros(4)).eq(-torch.inf).all()
    assert out.icdf(torch.ones(4)).eq(torch.inf).all()


def _gaps(m: torch.Tensor, s: torch.Tensor) -> D.Distribution:
    """Two narrow peaks far apart, and nothing between them."""
    loc = torch.stack([m, m + 9.0 * s], -1)
    return D.MixtureSameFamily(D.Categorical(logits=loc), D.Normal(loc, 0.1 * s[..., None]))


# Name -> a prediction with a location and a scale for each row.
_MOMENTS: dict[str, Callable[[torch.Tensor, torch.Tensor], D.Distribution]] = {
    "normal": D.Normal,
    "student": lambda m, s: D.StudentT(3.0 + s, m, s),
    "gev": lambda m, s: GEV(m, s, 0.1 * m),
    "skew-normal": lambda m, s: SkewNormal(m, s, 2.0 * m),
    "log-normal": D.LogNormal,
    "gamma": lambda m, s: D.Gamma(s, m.exp()),
    "gaps": _gaps,
    "two families": lambda m, s: mixture([D.Normal(m, s), D.LogNormal(m, 0.5 * s)]),
    "often zero": lambda m, s: mixture([D.Poisson(0.0 * m), D.LogNormal(m, 0.5 * s)]),
    "counts and noise": lambda m, s: mixture([D.Poisson(m.exp()), D.Normal(m, s)]),
}


def _rows(name: str, n: int = 6) -> tuple[torch.Tensor, torch.Tensor, Recalibrated]:
    """Locations, scales and predictions, each with one of two skewed maps."""
    m, s = _randn(n, seed=5), 0.5 + _randn(n, seed=6).sigmoid()
    maps = tuple(score_map(torch.where(r > 0, 0.7 * r, r)) for r in _randn(2, 800, seed=7))
    return m, s, Recalibrated(_MOMENTS[name](m, s), maps, torch.arange(n) % 2)


@pytest.mark.parametrize("name", _MOMENTS)
def test_moments_are_those_of_a_dense_sum(name: str) -> None:
    _, _, out = _rows(name)
    low, high = out._from_normal(torch.tensor([-8.0, 8.0], dtype=F64)[:, None].expand(-1, 6))
    v = torch.linspace(-1.0, 1.0, 20_001, dtype=F64)[:, None]  # denser near 0
    x = torch.where(v < 0, low * v.abs() ** 3, high * v**3)
    counts = torch.arange(100.0, dtype=F64)[:, None]
    x = torch.cat([x, counts.expand(-1, 6).clamp(low, high)]).sort(0).values
    before, upto = _cdf_ends(out, x)
    cdf, width, middle = 0.5 * (upto[:-1] + before[1:]), x.diff(dim=0), 0.5 * (x[1:] + x[:-1])
    mean = x[-1] - (cdf * width).sum(0)
    square = (x[-1] - mean).square() - (2.0 * (middle - mean) * cdf * width).sum(0)
    assert float(((out.mean - mean) / square.sqrt()).abs().max()) < 3e-4
    torch.testing.assert_close(out.stddev, square.sqrt(), rtol=5e-4, atol=0.0)


@pytest.mark.parametrize("name", _MOMENTS)
def test_moments_of_rows_alone_and_in_single_precision(name: str) -> None:
    _, _, out = _rows(name)
    std = out.stddev
    for i in range(0, 6, 2):  # without a batch axis, and with panels of its own
        row = tree_map(lambda t: t[i], out)
        assert row.mean.shape == () and float((row.mean - out.mean[i]).abs() / std[i]) < 3e-4
        torch.testing.assert_close(row.stddev, std[i], rtol=5e-4, atol=0.0)
    single = tree_map(lambda t: t.float() if t.is_floating_point() else t, out)
    assert single.mean.dtype == torch.float32
    assert float(((single.mean - out.mean) / std).abs().max()) < 3e-4
    torch.testing.assert_close(single.stddev.double(), std, rtol=5e-4, atol=0.0)


def test_rows_of_one_shape_share_their_integral(monkeypatch: pytest.MonkeyPatch) -> None:
    seen, integral = [], _recalibrated.moments

    def counted(d: D.Distribution) -> tuple[torch.Tensor, torch.Tensor]:
        seen.append(d.batch_shape)
        return integral(d)

    monkeypatch.setattr(_recalibrated, "moments", counted)
    maps = (score_map(0.6 * _randn(300)), score_map(0.7 * _randn(300, seed=1)))
    loc, df = _randn(600, seed=2), 5.0 + torch.arange(600, dtype=F64) % 2
    for base, size in (
        (D.Normal(loc, 2.0), 2),
        (D.StudentT(df, loc, 2.0), 4),
        (SkewNormal(loc, 2.0, 1.5), 2),
    ):
        out = Recalibrated(base, maps, torch.arange(600) // 300)
        mean = out.mean
        assert seen.pop() == (size,)
        two = tree_map(lambda t: t[299:301], out)  # with one map each
        torch.testing.assert_close(mean[299:301], two.mean, rtol=0.0, atol=1e-3)
        seen.clear()


@pytest.mark.parametrize("name", ["normal", "student", "gamma", "gaps", "often zero"])
def test_gradients_of_the_moments(name: str) -> None:
    m, s, out = _rows(name)
    make, step = _MOMENTS[name], 1e-4 * _randn(2, 6, seed=8)

    def total(m: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        d = Recalibrated(make(m, s), out.maps, out.cell)
        return d.mean.sum() + d.stddev.sum()

    m, s = m.requires_grad_(), s.requires_grad_()
    grads = torch.autograd.grad(total(m, s), (m, s))
    slope = sum((g * h).sum() for g, h in zip(grads, step, strict=True)) / 1e-4
    with torch.no_grad():
        change = total(m + step[0], s + step[1]) - total(m - step[0], s - step[1])
    torch.testing.assert_close(slope, change / 2e-4, rtol=3e-3, atol=1e-3)


def test_moments_of_a_reweighted_prediction_are_those_of_its_bins() -> None:
    base = D.Normal(_randn(4), torch.tensor(1.5, dtype=F64))
    out = Reweighted.by_bin(base, _EDGES, _LOG_RATIO)
    x = torch.linspace(-12.0, 12.0, 240_001, dtype=F64)[:, None].expand(-1, 4)
    p = out.log_prob(x).exp()
    mean = torch.trapezoid(p * x, x, dim=0)
    torch.testing.assert_close(out.mean, mean, rtol=0.0, atol=5e-4)
    variance = torch.trapezoid(p * (x - mean).square(), x, dim=0)
    torch.testing.assert_close(out.variance, variance, rtol=1e-3, atol=0.0)


_EDGES = torch.tensor([-1.5, -0.4, 0.3, 0.9, 2.5], dtype=F64)
_LOG_RATIO = torch.tensor([1.0, -0.5, 0.3, 0.0, -2.0, 0.7], dtype=F64)


@pytest.mark.parametrize("name", list(_bases()))
def test_reweighting_is_a_mixture_of_the_truncated_bins(name: str) -> None:
    base = _bases()[name]
    out = Reweighted.by_bin(base, _EDGES, _LOG_RATIO)
    # The last two have no mass in the bins below 0.
    ends = [None, *_EDGES[_EDGES > 0 if name in ("log-normal", "gamma") else slice(None)], None]
    bins = [truncate(base, low, high) for low, high in zip(ends[:-1], ends[1:], strict=True)]
    log_mass = torch.stack([part.log_mass for part in bins], -1)
    same = mixture(bins, log_mass + _LOG_RATIO[-len(bins) :])
    q = torch.tensor([1e-12, 1e-3, 0.2, 0.5, 0.9, 0.9999], dtype=F64)[:, None].expand(6, 4)
    y = out.icdf(q)
    torch.testing.assert_close(out.cdf(y), q, rtol=1e-9, atol=0)
    torch.testing.assert_close(same.cdf(y), q, rtol=1e-9, atol=0)
    torch.testing.assert_close(out.log_prob(y), same.log_prob(y), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "make",
    [
        lambda t: D.Exponential(t.exp()),
        lambda t: D.Uniform(t - 1.0, t + 1.0),
        lambda t: truncate(D.Normal(t, 1.0), low=-1.0, high=1.0),
        lambda t: D.Normal(t, 0.02),
    ],
    ids=["exponential", "uniform", "truncated normal", "narrow normal"],
)
def test_slopes_of_a_reweighted_prediction_with_empty_bins(make: Callable) -> None:
    t = torch.tensor([0.1, 0.35], dtype=F64, requires_grad=True)
    base, ratio = make(t), _LOG_RATIO.exp()
    out = Reweighted.by_bin(base, _EDGES, _LOG_RATIO)
    y = out.icdf(torch.full((2,), 0.3, dtype=F64)).detach()
    k = torch.searchsorted(_EDGES, y)
    upto = torch.nn.functional.pad(cdf(base, _EDGES[:, None].expand(-1, 2)).T, (1, 0))
    mass = torch.cat([upto, torch.ones(2, 1, dtype=F64)], 1).diff(dim=1) * ratio
    total = mass.sum(1)
    low = (mass.cumsum(1) - mass)[torch.arange(2), k]
    below = low + ratio[k] * (cdf(base, y) - upto[torch.arange(2), k])
    for got, want in (
        (out.log_prob(y), base.log_prob(y) + _LOG_RATIO[k] - total.log()),
        (out.cdf(y), below / total),
    ):
        torch.testing.assert_close(got, want)
        slopes = (torch.autograd.grad(v.sum(), t, retain_graph=True)[0] for v in (got, want))
        torch.testing.assert_close(*slopes)


_SUMS: dict[str, Callable[[D.Distribution], D.Distribution]] = {
    "recalibrated": lambda base: Recalibrated(base, [score_map(_skewed(800))]),
    "knot at every rank": lambda base: Recalibrated(base, [score_map(_skewed(400), "all")]),
    "reweighted": lambda base: Reweighted.by_bin(base, _EDGES, _LOG_RATIO),
}
_SUMS |= {
    "between limits": lambda base: truncate(_SUMS["recalibrated"](base), low=-1.0),
    "every rank between limits": lambda base: truncate(_SUMS["knot at every rank"](base), high=2.0),
    "every rank turned round": lambda base: propagate(
        D.AffineTransform(0.0, -1.0), _SUMS["knot at every rank"](base)
    ),
    "exponential": lambda base: propagate(D.ExpTransform(), _SUMS["recalibrated"](base)),
    "exponential, reweighted": lambda base: propagate(D.ExpTransform(), _SUMS["reweighted"](base)),
}


def _skewed(m: int) -> torch.Tensor:
    r = _randn(m, seed=7)
    return torch.where(r > 0, 0.7 * r, r)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("name", _SUMS)
def test_a_sum_of_a_calibrated_prediction_and_noise(name: str, dtype: torch.dtype) -> None:
    """Its density bends at the knots of the map and jumps at the edges of the bins."""
    loc, scale = torch.tensor([[0.3, -0.5], [0.8, 0.5]], dtype=dtype)
    law, sigma = _SUMS[name](D.Normal(loc, scale)), torch.tensor([0.5, 0.3], dtype=dtype)
    total = convolve(law, D.Normal(0.0, sigma))
    y = quantile(law, torch.linspace(0.02, 0.98, 9, dtype=dtype)) + 0.1
    z = torch.linspace(-8.0, 8.0, 3202, dtype=F64)
    z = 0.5 * (z[1:] + z[:-1])
    w = torch.softmax(-0.5 * z.square(), 0)  # the rule of the middle, over the normal scores
    x = _from_normal_scores(law, z[:, None].expand(-1, 2)).double()
    noise = D.Normal(x, sigma.double())
    tol = {"rtol": 0.0, "atol": 6e-3 if "every" in name else 2e-4}
    density, below = total.log_prob(y).exp(), cdf(total, y)
    assert density.dtype == below.dtype == dtype
    want = (w[:, None, None] * noise.log_prob(y[:, None].double()).exp().movedim(1, 0)).sum(0)
    torch.testing.assert_close(density.double(), want, **tol)
    want = (w[:, None, None] * noise.cdf(y[:, None].double()).movedim(1, 0)).sum(0)
    torch.testing.assert_close(below.double(), want, **tol)

    def size(gap: torch.Tensor, s: torch.Tensor) -> torch.Tensor:  # E|gap + s Z|
        u = gap / s
        density = torch.exp(-0.5 * u.square()) / (2.0 * math.pi) ** 0.5
        return gap * (2.0 * torch.special.ndtr(u) - 1.0) + 2.0 * s * density

    s = sigma.double()
    near = (w[:, None, None] * size(x[:, None] - y.double(), s)).sum(0)
    pairs = sum(wi * (w[:, None] * size(x - xi, 2**0.5 * s)).sum(0) for wi, xi in zip(w, x))
    score = crps(total, y, reduction="none")
    assert score.dtype == dtype
    torch.testing.assert_close(score.double(), near - 0.5 * pairs, rtol=tol["atol"], atol=0.0)


@pytest.mark.parametrize("name", _SUMS)
def test_a_calibrated_prediction_keeps_its_precision(name: str) -> None:
    law = _SUMS[name](D.Normal(torch.tensor([0.3, -0.5]), torch.tensor([0.8, 0.5])))
    y = quantile(law, 0.4)
    low, _ = interval(law, alpha=0.1)
    for value in (y, low, cdf(law, y), law.log_prob(y), law.mean, law.stddev):
        assert value.dtype == torch.float32


def test_reweighting_keeps_the_far_tails_and_the_layout() -> None:
    base = D.Normal(torch.tensor([[0.0], [1.0]]), 0.02)  # most edges are over 38 deviations away
    out = Reweighted.by_bin(base, _EDGES, _LOG_RATIO)
    y = torch.tensor([-8.0, -0.01, 0.02, 1.01, 8.0]).expand(3, 2, 5)  # wider than the batch [2, 1]
    change = out.log_prob(y) - base.log_prob(y)  # the log ratio of the bin of y, up to a constant
    ratio = _LOG_RATIO[torch.bucketize(y.double(), _EDGES)].float()
    constant = (ratio - change)[..., 1:2]
    torch.testing.assert_close(change, ratio - constant, atol=0.02, rtol=0)  # log_prob is -80,000
    second = tree_map(lambda t: t[1:], out)
    near = torch.tensor([0.97, 1.01, 1.05])
    torch.testing.assert_close(out.cdf(near.expand(2, 3))[1:], second.cdf(near))
    torch.testing.assert_close(second.icdf(second.cdf(near)), near.expand(1, 3), atol=1e-5, rtol=0)


def test_table_round_trip_and_row_selection() -> None:
    maps = (score_map(_randn(200)), score_map(_randn(200, seed=1)))
    base = D.Normal(_randn(5), torch.ones((), dtype=F64))
    y = _randn(5, seed=3).abs()
    for d in (
        Recalibrated(base, maps, torch.tensor([0, 1, 1, 0, 1])),
        Recalibrated(D.StudentT(4.0, base.loc, 1.0), maps[:1]),
        Reweighted.by_bin(base, _EDGES, _LOG_RATIO),
        Rescored(D.Gamma(2.0, base.scale), D.Normal(0.2 * _randn(5, seed=4), 0.9)),
        scale_about(Reweighted.by_bin(base, _EDGES, _LOG_RATIO), 0.5, base.scale + 1.0),
        scale_about(Rescored(base, D.Normal(0.2, 0.9 * base.scale)), 0.5, base.scale + 1.0),
        scale_about(Recalibrated(base, maps[:1]), 0.5, torch.full((5,), 2.0, dtype=F64)),
        scale_about(D.Gamma(torch.ones(5, dtype=F64), 2.0), 0.5, torch.full((5,), 2.0, dtype=F64)),
    ):
        columns, meta = to_table(d)
        back = from_table(columns, meta)
        assert type(back) is type(d)
        torch.testing.assert_close(back.cdf(y + 0.5), d.cdf(y + 0.5))
        rows = tree_map(lambda t: t[1:3], d)
        torch.testing.assert_close(rows.cdf(y[1:3]), d.cdf(y)[1:3])


def test_needs_a_scalar_event() -> None:
    with pytest.raises(ValueError, match="scalar-event"):
        Recalibrated(D.Independent(D.Normal(torch.zeros(3, 2), 1.0), 1), (_IDENTITY,))


# ── several targets ──────────────────────────────────────────────────


def _joint(n: int = 3) -> RecalibratedJoint:
    root = torch.tril(_randn(n, 3, 3)) + 1.5 * torch.eye(3, dtype=F64)
    base = D.MultivariateNormal(_randn(n, 3), scale_tril=root.abs())
    skewed = [r.where(r > 0, 0.5 * r) * (1.0 + j) for j, r in enumerate(_randn(3, 500))]
    maps = tuple(score_map(r) for r in skewed)
    marginals = Recalibrated(D.Normal(base.loc, base.stddev), maps, torch.arange(3))
    return RecalibratedJoint(base, marginals)


def test_joint_density_is_that_of_the_copula_and_the_new_marginals() -> None:
    dist = _joint()
    y = dist.sample((6,))
    normal = dist.marginals.base
    z = torch.special.ndtri(dist.marginals.cdf(y))
    corr = dist.base.covariance_matrix / (normal.stddev[..., None] * normal.stddev[:, None])
    copula = D.MultivariateNormal(torch.zeros(3, 3, dtype=F64), corr).log_prob(z)
    copula = copula - D.Normal(0.0, 1.0).log_prob(z).sum(-1)
    want = copula + dist.marginals.log_prob(y).sum(-1)
    torch.testing.assert_close(dist.log_prob(y), want, rtol=1e-6, atol=1e-6)


def test_masks_give_the_density_of_the_observed_targets() -> None:
    dist = _joint()
    y = dist.sample((4,))
    for dims in ([0], [0, 2], [1, 2]):
        mask = torch.zeros(3, 3, dtype=torch.bool)
        mask[:, dims] = True
        part = marginal(dist, dims)
        torch.testing.assert_close(dist.log_prob(y, mask=mask), part.log_prob(y[..., dims]))
        torch.testing.assert_close(part.mean, dist.mean[:, dims])
    none = torch.zeros(3, 3, dtype=torch.bool)
    assert dist.log_prob(y, mask=none).eq(0.0).all()
    one = marginal(dist, 1)
    assert type(one) is Recalibrated
    torch.testing.assert_close(one.log_prob(y[..., 1]), marginal(dist, [1]).log_prob(y[..., 1:2]))


def test_joint_draws_keep_the_ranks_of_the_base() -> None:
    dist = _joint()
    torch.manual_seed(3)
    base = dist.base.sample((2000,))
    torch.manual_seed(3)
    new = dist.sample((2000,))
    torch.testing.assert_close(new.argsort(0), base.argsort(0))
    error = (new.mean(0) - dist.mean).abs() / (new.std(0) / 2000**0.5)
    assert float(error.max()) < 4.0
    lo, hi = interval(dist, alpha=0.2)
    inside = ((new >= lo) & (new <= hi)).double().mean(0)
    torch.testing.assert_close(inside, torch.full_like(inside, 0.8), rtol=0, atol=0.04)


def test_joint_survives_tables_row_selection_and_a_change_of_units() -> None:
    dist = _joint()
    y = dist.sample()
    back = from_table(*to_table(dist))
    torch.testing.assert_close(back.log_prob(y), dist.log_prob(y))
    rows = tree_map(lambda t: t[1:], dist)
    torch.testing.assert_close(rows.log_prob(y[1:]), dist.log_prob(y)[1:])
    k = torch.tensor([2.0, 0.5, 10.0], dtype=F64)
    scaled = scale_about(dist, 0.0, k)
    assert type(scaled) is RecalibratedJoint
    torch.testing.assert_close(scaled.log_prob(k * y), dist.log_prob(y) - k.log().sum())


def test_draws_have_a_recalibrated_law_too() -> None:
    draws = Empirical(_randn(200, 4, seed=2))
    out = Recalibrated(draws, (_IDENTITY,))
    q = torch.rand(5, 4, generator=_g(1), dtype=F64)
    assert out.icdf(q).shape == (5, 4) and out.mean.shape == (4,)
