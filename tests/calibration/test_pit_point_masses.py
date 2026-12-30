"""Recalibration of predictions that give single values a probability: counts, detection limits,
amounts that are often zero, and draws or quantiles that are equal.

The PIT of such a value is only known up to a range, and the value itself must stay.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor
from torch.distributions import (
    Distribution,
    Geometric,
    Independent,
    LogNormal,
    NegativeBinomial,
    Normal,
    Poisson,
)
from torch.distributions.transforms import AffineTransform, ComposeTransform, ExpTransform

from torchregress.calibration import BinnedPITCalibrator, PITCalibrator
from torchregress.distributions import (
    Empirical,
    QuantileDistribution,
    censor,
    mixture,
    propagate,
    tree_map,
    truncate,
)
from torchregress.distributions._recalibrated import range_map, score_map
from torchregress.distributions._support import nearest
from torchregress.distributions._univariate import _cdf_ends
from torchregress.metrics import coverage, crps, nll, pit

F64 = torch.float64
LOG1P = ComposeTransform([AffineTransform(1.0, 1.0), ExpTransform().inv])
HALF = AffineTransform(1.0, 0.5)

COUNTS: dict[str, Callable[[Tensor], Distribution]] = {
    "Poisson": Poisson,
    "NegativeBinomial": lambda r: NegativeBinomial(r, torch.full_like(r, 0.4)),
    "truncated": lambda r: truncate(Poisson(r), low=0.5),
    "saturated": lambda r: censor(Poisson(r), high=6.0),
    "mixture": lambda r: mixture([Poisson(r), Geometric(1.0 / (1.0 + r))]),
    "1 + k / 2": lambda r: propagate(HALF, Poisson(r)),
    "log(1 + k)": lambda r: propagate(LOG1P, Poisson(r)),
}
IMAGES = {"1 + k / 2": HALF, "log(1 + k)": LOG1P}


def _rates(n: int, seed: int) -> Tensor:
    """Expected counts between about 0.5 and 10."""
    g = torch.Generator().manual_seed(seed)
    return 2.0 * torch.exp(0.7 * torch.randn(n, generator=g, dtype=F64))


def _ks(pred: Distribution, y: Tensor) -> float:
    """The largest distance of the CDF of the PIT values from that of the uniform."""
    u = pit(pred, y).sort().values
    return float((u - (torch.arange(len(u)) + 0.5) / len(u)).abs().max())


def _half(d: Distribution, i: int) -> Distribution:
    return tree_map(lambda t: t[i::2], d)


# ── counts ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", COUNTS)
def test_counts_keep_their_values(name: str) -> None:
    """A right model stays as good as it was, and stays a distribution over the same values."""
    torch.manual_seed(0)
    model = COUNTS[name](_rates(6000, 0))
    y = model.sample()
    new = _half(model, 1)
    out = PITCalibrator().fit(_half(model, 0), y[::2])(new)
    assert float(nll(out, y[1::2]) - nll(new, y[1::2])) < 0.01
    assert float(crps(out, y[1::2]) / crps(new, y[1::2])) < 1.003

    new, out = (tree_map(lambda t: t[:300], d) for d in (new, out))
    last = 800.0 if name == "mixture" else 150.0  # a geometric tail
    k = torch.arange(0.0, last, dtype=F64)[:, None].expand(-1, 300)
    values = IMAGES[name](k) if name in IMAGES else k[:7] if name == "saturated" else k
    p = out.log_prob(values).exp()
    torch.testing.assert_close(p.sum(0), torch.ones(300, dtype=F64))
    below, upto = _cdf_ends(out, values)
    torch.testing.assert_close(p, upto - below, rtol=0.0, atol=1e-9)
    torch.testing.assert_close(out.cdf(values), upto)
    draws = out.sample((5,))
    assert torch.equal(draws, nearest(new, draws))
    if name != "saturated":
        torch.testing.assert_close(out.mean, (p * values).sum(0), rtol=1e-5, atol=1e-9)
        second = (p * (values - out.mean).square()).sum(0)
        torch.testing.assert_close(out.variance, second, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("name", ["Poisson", "1 + k / 2", "log(1 + k)"])
def test_counts_that_spread_more_than_the_model_says(name: str) -> None:
    rate = _rates(12_000, 1)
    torch.manual_seed(1)
    k = NegativeBinomial(2.0 + 0.0 * rate, logits=(rate / 2.0).log()).sample()  # mean rate
    y, model = IMAGES[name](k) if name in IMAGES else k, COUNTS[name](rate)
    new, yt = _half(model, 1), y[1::2]
    out = PITCalibrator().fit(_half(model, 0), y[::2])(new)
    assert _ks(new, yt) > 0.09 and _ks(out, yt) < 0.02
    assert float(nll(out, yt) - nll(new, yt)) < -0.18
    assert float(crps(out, yt) / crps(new, yt)) < 0.98
    if name == "Poisson":
        return
    base = Poisson(rate)
    same = PITCalibrator().fit(_half(base, 0), k[::2])(_half(base, 1))
    torch.testing.assert_close(out.log_prob(yt), same.log_prob(k[1::2]), rtol=1e-5, atol=1e-7)


def test_several_counts_and_cells() -> None:
    rate = torch.stack([_rates(4000, 2), 3.0 * _rates(4000, 3)], -1)
    torch.manual_seed(2)
    y = Poisson(torch.stack([rate[:, 0], 2.0 * rate[:, 1]], -1)).sample()  # the second is off
    each = Independent(Poisson(rate), 1)
    out: Any = PITCalibrator().fit(each, y)(each)
    alone = PITCalibrator().fit(Poisson(rate[:, 1]), y[:, 1])(Poisson(rate[:, 1]))
    torch.testing.assert_close(out.base_dist.log_prob(y)[:, 1], alone.log_prob(y[:, 1]))
    torch.testing.assert_close(out.log_prob(y), out.base_dist.log_prob(y).sum(-1))

    cell = torch.arange(4000) % 2
    seen, model = y[torch.arange(4000), cell], Poisson(rate[torch.arange(4000), cell])
    out = BinnedPITCalibrator(n_bins=2).fit(model, seen, cell)(model, cell)
    for c in range(2):
        assert _ks(tree_map(lambda t, c=c: t[c::2], out), seen[c::2]) < 0.03
    torch.testing.assert_close(out.log_prob(seen)[1::2], _alone(model, seen))


def _alone(model: Distribution, y: Tensor) -> Tensor:
    odd = tree_map(lambda t: t[1::2], model)
    return PITCalibrator().fit(odd, y[1::2])(odd).log_prob(y[1::2])


# ── limits ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0])
def test_targets_below_a_detection_limit(scale: float) -> None:
    """The map of a censored prediction is that of the prediction without a limit."""
    g = torch.Generator().manual_seed(4)
    mu = torch.randn(8000, generator=g, dtype=F64)
    full = mu + torch.randn(8000, generator=g, dtype=F64)
    y = full.clamp_min(0.0)  # half of them are at the limit
    model = Normal(mu, torch.full_like(mu, scale))
    limited = censor(model, low=0.0)
    cal = PITCalibrator().fit(_half(limited, 0), y[::2])
    new, yt = _half(limited, 1), y[1::2]
    out = cal(new)
    zero = torch.zeros_like(yt)
    torch.testing.assert_close(out.log_prob(zero).exp(), out.cdf(zero))
    torch.testing.assert_close(out.log_prob(zero - 1.0), out.log_prob(zero))
    truth = censor(Normal(mu[1::2], torch.ones_like(yt)), low=0.0)
    torch.testing.assert_close(out.cdf(zero), truth.cdf(zero), rtol=0.0, atol=0.05)
    assert float(nll(out, yt) - nll(truth, yt)) < 0.02
    assert float(crps(out, yt) / crps(truth, yt)) < 1.004
    assert _ks(out, yt) < 0.025
    if scale != 1.0:
        assert _ks(new, yt) > 0.1
    # Without the limit: of the values below it, only their number was seen.
    wide = cal(_half(model, 1))
    for level in (0.7, 0.9, 0.95):
        share = float((full[1::2] <= wide.icdf(zero + level)).double().mean())
        assert share == pytest.approx(level, abs=0.02)
    with pytest.raises(NotImplementedError, match="beyond a limit"):
        _ = out.mean
    assert wide.mean.isfinite().all()


def test_the_share_at_a_limit_does_not_depend_on_the_spread_of_the_model() -> None:
    """The values below the limit are spread as the new map says, not as the model does."""
    g = torch.Generator().manual_seed(4)
    mu = torch.randn(4000, generator=g, dtype=F64)
    y = (mu + torch.randn(4000, generator=g, dtype=F64)).clamp_min(0.0)
    share = []
    for scale in (0.5, 1.0, 2.0):
        model = censor(Normal(mu, torch.full_like(mu, scale)), low=0.0)
        share.append(PITCalibrator().fit(model, y)(model).cdf(torch.zeros_like(mu)))
    truth = Normal(mu, 1.0).cdf(torch.zeros_like(mu))
    for wrong in (share[0], share[2]):
        torch.testing.assert_close(wrong, share[1], rtol=0.0, atol=0.012)
        assert float((wrong - truth).mean()) == pytest.approx(0.0, abs=0.01)


def test_limits_without_effect() -> None:
    model = Normal(torch.zeros(500, dtype=F64), 0.5)
    y = torch.randn(500, generator=torch.Generator().manual_seed(5), dtype=F64)
    want = PITCalibrator().fit(model, y)
    for ends in ({"low": -torch.inf, "high": torch.inf}, {"low": -60.0}):
        limited = censor(model, **ends)
        torch.testing.assert_close(want(limited).log_prob(y), want(model).log_prob(y))
        fitted = PITCalibrator().fit(limited, y)(model)
        torch.testing.assert_close(fitted.log_prob(y), want(model).log_prob(y))


# ── amounts that are often zero ──────────────────────────────────────


def _amounts(n: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """The probability of a zero, the location of the log amounts, and the amounts."""
    g = torch.Generator().manual_seed(seed)
    p0 = torch.sigmoid(torch.randn(n, generator=g, dtype=F64))
    mu = 0.5 * torch.randn(n, generator=g, dtype=F64)
    size = torch.exp(mu + 0.5 * torch.randn(n, generator=g, dtype=F64))
    return p0, mu, torch.where(torch.rand(n, generator=g, dtype=F64) < p0, 0.0, size)


@pytest.mark.parametrize("unit", [1.0, 1e-17])
def test_zeros_stay_zero(unit: float) -> None:
    p0, mu, y = _amounts(8000, 6)
    zero = Poisson(torch.zeros_like(mu))
    weights = torch.stack([p0.log(), torch.log1p(-p0)], -1)
    model = mixture([zero, LogNormal(mu, torch.full_like(mu, 0.5))], weights)
    model, y = propagate(AffineTransform(0.0, unit), model), y * unit
    new, yt = _half(model, 1), y[1::2]
    out = PITCalibrator().fit(_half(model, 0), y[::2])(new)
    assert abs(float(nll(out, yt) - nll(new, yt))) < 0.01
    assert float(crps(out, yt) / crps(new, yt)) < 1.003
    torch.testing.assert_close(out.log_prob(0.0 * yt).exp(), p0[1::2], rtol=0.0, atol=0.03)
    share = (out.sample((50,)) == 0.0).double().mean()
    assert float(share) == pytest.approx(float(p0[1::2].mean()), abs=0.01)
    torch.testing.assert_close(out.mean, new.mean, rtol=0.15, atol=0.0)
    assert float(out.mean.mean() / new.mean.mean()) == pytest.approx(1.0, abs=0.02)


# ── draws and quantiles ──────────────────────────────────────────────


@pytest.mark.parametrize("size", [10, 50])
def test_draws_of_a_right_model_stay_right(size: int) -> None:
    """The target is one more draw, before and after: the intervals cover and the spread stays."""
    g = torch.Generator().manual_seed(13)
    mu = torch.randn(16_000, generator=g, dtype=F64)
    model = Empirical(mu + torch.randn(size, 16_000, generator=g, dtype=F64))
    y = mu + torch.randn(16_000, generator=g, dtype=F64)
    before, y_new = _half(model, 1), y[1::2]
    out = PITCalibrator().fit(_half(model, 0), y[::2])(before)
    for law in (before, out):
        assert float(coverage(law, y_new, alpha=0.2)) == pytest.approx(0.8, abs=0.015)
        assert _ks(law, y_new) < 0.02
    spread = float((out.samples - mu[1::2]).square().mean().sqrt())
    assert spread == pytest.approx(1.0, abs=0.03)
    assert float(crps(out, y_new) / crps(before, y_new)) < 1.003


@pytest.mark.parametrize("rate", [0.3, 3.0])
def test_draws_of_counts_stay_counts(rate: float) -> None:
    g = torch.Generator().manual_seed(7)
    rates = rate * torch.exp(0.3 * torch.randn(4000, generator=g, dtype=F64))
    y = torch.poisson(rates, generator=g)
    draws = torch.poisson(rates.expand(100, -1), generator=g)
    model = Empirical(draws)
    out = PITCalibrator().fit(_half(model, 0), y[::2])(_half(model, 1))
    assert torch.equal(out.samples, out.samples.round())
    assert float(out.mean.mean()) == pytest.approx(float(rates[1::2].mean()), rel=0.05)
    assert float(out.samples.max()) <= float(draws.max()) + 5.0
    assert float(crps(out, y[1::2]) / crps(_half(model, 1), y[1::2])) < 1.003


def test_draws_and_quantiles_of_amounts_keep_their_zeros() -> None:
    p0, mu, y = _amounts(4000, 8)
    g = torch.Generator().manual_seed(9)
    size = torch.exp(mu + 0.5 * torch.randn(100, 4000, generator=g, dtype=F64))
    draws = torch.where(torch.rand(100, 4000, generator=g, dtype=F64) < p0, 0.0, size)
    levels = torch.arange(1, 100, dtype=F64) / 100
    rest = ((levels - p0[:, None]) / (1.0 - p0[:, None])).clamp_min(1e-9)
    quantiles = LogNormal(mu[:, None], 0.5 + 0.0 * mu[:, None]).icdf(rest)
    quantiles = torch.where(levels <= p0[:, None], 0.0, quantiles)
    zero = float(p0[1::2].mean())
    for model in (Empirical(draws), QuantileDistribution(levels, quantiles)):
        new = _half(model, 1)
        out = PITCalibrator().fit(_half(model, 0), y[::2])(new)
        share = float((out.sample((50,)) == 0.0).double().mean())
        assert share == pytest.approx(zero, abs=0.03)
        assert float(crps(out, y[1::2]) / crps(new, y[1::2])) < 1.005
        assert float(out.mean.mean() / new.mean.mean()) == pytest.approx(1.0, abs=0.1)
        assert _ks(out, y[1::2]) < 0.05


# ── the map ──────────────────────────────────────────────────────────


def test_a_range_without_width_is_a_value() -> None:
    z = torch.randn(400, generator=torch.Generator().manual_seed(10), dtype=F64)
    want = score_map(z)
    assert range_map(z, z) == want
    assert range_map(z - 1e-15, z) == want  # rounding


def test_ranges_of_a_right_model_give_the_identity() -> None:
    """Whatever the ranges: as fine as one hundredth, or all of the line for some targets."""
    g = torch.Generator().manual_seed(11)
    u = torch.rand(20_000, generator=g, dtype=F64)
    grid = torch.linspace(-2.5, 2.5, 21, dtype=F64)
    for cells in (2, 10, 100):
        low, high = (torch.special.ndtri((u * cells).floor().add(k) / cells) for k in (0.0, 1.0))
        half = torch.arange(20_000) % 2 == 0  # the others are known
        z = torch.special.ndtri(u)
        spline = range_map(torch.where(half, low, z), torch.where(half, high, z))
        got = spline(grid)[0]
        assert float((got - grid).abs().max()) < 0.15
        assert float((got - grid)[4:-4].abs().max()) < 0.05


def test_state_and_rows() -> None:
    model = Poisson(_rates(500, 12))
    y = model.sample()
    cal = PITCalibrator().fit(model, y)
    again = PITCalibrator()
    again.load_state_dict(cal.state_dict())
    out = cal(model)
    torch.testing.assert_close(again(model).log_prob(y), out.log_prob(y))
    part = tree_map(lambda t: t[:7], out)
    torch.testing.assert_close(part.log_prob(y[:7]), out.log_prob(y)[:7])
