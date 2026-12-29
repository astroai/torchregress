"""Conformal sets of counts, of targets with a detection limit and of amounts that are often zero,
whose predictions give single values a probability."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
from scipy import stats
from torch import Tensor
from torch.distributions import Distribution, LogNormal, NegativeBinomial, Normal, Poisson

from torchregress.conformal import CQR, CTI, DistributionalConformal, SplitConformal
from torchregress.distributions import (
    QuantileDistribution,
    censor,
    contains,
    interval,
    mixture,
    quantile,
    tree_map,
)

F64 = torch.float64
N = 3000  # rows to fit, and as many to cover: a standard error of 0.008 on the coverage
PROMISED = math.ceil((N + 1) * 0.9)  # of its own rows a predictor holds as many, exactly
KINDS = ["counts", "limited", "often zero"]
METHODS: dict[str, Any] = {"cqr": CQR, "distributional": DistributionalConformal, "cti": CTI}


def _law(kind: str, m: Tensor, spread: float) -> Distribution:
    """Its values spread as much as those of the targets where ``spread`` is 1."""
    if kind == "counts":
        logits = m + math.log(spread)
        return NegativeBinomial(torch.full_like(m, 3.0 / spread), logits=logits)
    if kind == "limited":
        return censor(Normal(m, spread), low=0.0)
    logits = torch.stack([-0.3 * m, 0.6 + 0.0 * m], -1)
    return mixture([Poisson(torch.zeros_like(m)), LogNormal(m, 0.7 * spread)], logits)


def _problem(kind: str, spread: float) -> tuple[Distribution, Tensor, Distribution, Tensor]:
    torch.manual_seed(0)
    m = 0.8 * torch.randn(2 * N, dtype=F64)
    y, pred = _law(kind, m, 1.0).sample(), _law(kind, m, spread)
    old, new = (tree_map(lambda t: t[rows], pred) for rows in (slice(N), slice(N, None)))
    return old, y[:N], new, y[N:]


@pytest.mark.parametrize("spread", [1.0, 0.4])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("name", METHODS)
def test_sets_cover_new_rows_and_the_prediction_stays(name: str, kind: str, spread: float) -> None:
    old, y_old, new, y = _problem(kind, spread)
    cp = METHODS[name](alpha=0.1).fit(old, y_old)
    assert int(contains(cp(old), y_old).sum()) >= PROMISED
    out = cp(new)
    inside = contains(out, y)
    low, high = interval(out)
    # A central interval that ends at a probable value cannot leave out all that it could.
    assert 0.88 <= float(inside.double().mean()) <= (0.97 if name == "cqr" else 0.92)
    assert ((low <= y) & (y <= high))[inside].all()
    zero = torch.zeros_like(y)
    assert ((low <= 0.0) & (high >= 0.0))[contains(out, zero)].all()
    torch.testing.assert_close(out.log_prob(y), new.log_prob(y), rtol=0, atol=0)
    if kind == "counts":  # up to the rounding that keeps a target at the end inside
        assert max(float((end - end.round()).abs().max()) for end in (low, high)) < 1e-12
    if name != "cqr":  # which moves the ends of an interval, also beyond the values there are
        assert (low > -1e-12).all()


@pytest.mark.parametrize("kind", KINDS)
def test_distributional_sets_are_those_of_their_score(kind: str) -> None:
    r"""The values with :math:`P(Y < y) \le \Phi(q)` and :math:`P(Y \le y) \ge \Phi(-q)`."""
    torch.manual_seed(1)
    m = torch.randn(200, dtype=F64)
    y, pred = _law(kind, m, 1.0).sample(), _law(kind, m, 0.5)
    cp = DistributionalConformal(alpha=0.2).fit(pred, y)

    def ends(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at = m.numpy()
        if kind == "counts":
            exact = stats.nbinom(6.0, 1.0 / (1.0 + 0.5 * np.exp(at)))
            return exact.cdf(v - 1.0), exact.cdf(v)
        if kind == "limited":
            upto = stats.norm.cdf((v - at) / 0.5)
            return np.where(v > 0.0, upto, 0.0), upto
        zero = 1.0 / (1.0 + np.exp(0.6 + 0.3 * at))
        part = stats.norm.cdf((np.log(np.maximum(v, 1e-300)) - at) / 0.35)
        return np.where(v > 0.0, zero + (1.0 - zero) * part, 0.0), zero + (1.0 - zero) * part

    below, upto = (stats.norm.ppf(p) for p in ends(y.numpy()))
    score = np.sort(np.maximum(np.maximum(below, -upto), 0.0))
    q = score[math.ceil(201 * 0.8) - 1]
    assert float(cp.threshold_) == pytest.approx(q, abs=1e-9)
    steps = (
        np.arange(400.0) if kind == "counts" else np.append(0.0, np.geomspace(1e-4, 1e3, 40_000))
    )
    below, upto = (stats.norm.ppf(p) for p in ends(steps[:, None]))
    inside = (below <= q) & (upto >= -q)
    first, last = steps[inside.argmax(0)], steps[len(steps) - 1 - inside[::-1].argmax(0)]
    low, high = (end.numpy() for end in interval(cp(pred)))
    gap = 1e-9 if kind == "counts" else 5e-4  # the spacing of the steps
    assert (np.abs(low - first) <= gap * np.maximum(first, 1e-3)).all()
    assert (np.abs(high - last) <= gap * np.maximum(last, 1e-3)).all()


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("kind", ["often zero", "between limits"])
def test_equal_quantiles_have_the_sets_of_the_distribution(kind: str, dtype: torch.dtype) -> None:
    if kind == "often zero":
        old, y_old, new, y = _problem(kind, 0.5)
        old, y_old, new, y = (tree_map(lambda t: t[:1000], part) for part in (old, y_old, new, y))
    else:
        torch.manual_seed(0)
        m = 0.8 * torch.randn(2, 1000, dtype=F64)
        y_old, y = censor(Normal(m, 1.0), low=-0.5, high=0.5).sample()
        old, new = (censor(Normal(part, 0.5), low=-0.5, high=0.5) for part in m)
    levels = torch.arange(1, 200, dtype=F64) / 200

    def seen(law: Distribution) -> Distribution:  # as a quantile regression gives it
        values = quantile(law, levels).movedim(0, -1)
        return QuantileDistribution(levels.to(dtype), values.to(dtype))

    old_seen, new_seen = seen(old), seen(new)
    for alpha in (0.2, 0.6):
        want = interval(DistributionalConformal(alpha).fit(old, y_old)(new))
        out = DistributionalConformal(alpha).fit(old_seen, y_old.to(dtype))(new_seen)
        for end, exact in zip(interval(out), want, strict=True):
            near = (end.double() - exact).abs() <= 0.02 * (1.0 + exact.abs())
            assert float(near.double().mean()) > 0.9  # but where a step ends between two levels
        cover = ((want[0] <= y) & (y <= want[1])).double().mean()
        inside = contains(out, y.to(dtype)).double().mean()
        assert float(inside) == pytest.approx(float(cover), abs=0.01)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("misses", [0.05, 0.15, 0.3])
def test_quantiles_that_are_all_zero_may_be_wrong(misses: float, dtype: torch.dtype) -> None:
    """Most rows predict that the amount is always 0, and some of them are wrong."""
    torch.manual_seed(0)
    always = torch.rand(N) < 0.6
    amount = torch.randn(N, dtype=F64).exp()
    y = torch.where(torch.rand(N) < torch.where(always, misses, 0.5), amount, 0.0).to(dtype)
    values = torch.where(always[:, None], 0.0, torch.tensor([0.0, 0.0, 2.32], dtype=F64))
    pred = QuantileDistribution([0.1, 0.5, 0.9], values.to(dtype))
    cp = DistributionalConformal(alpha=0.1).fit(pred, y)
    if 0.6 * misses < 0.1:
        out = cp(pred)
        low, high = interval(out)
        assert (high - low)[always].max() < 1e-3
        assert bool(low.isfinite().all() and high.isfinite().all())
    else:  # one threshold cannot widen a point and leave the other intervals finite
        with pytest.warns(UserWarning, match="unbounded.*use CQR"):
            out = cp(pred)
    assert int(contains(out, y).sum()) >= PROMISED


def test_counts_far_beyond_their_rates() -> None:
    """Their tail is too thin for a number there, so that all larger counts score the same."""
    torch.manual_seed(0)
    rate = 1.0 + 4.0 * torch.rand(N, dtype=F64)
    y = torch.poisson(rate)
    y[: N // 5] = 400.0
    cp = DistributionalConformal(alpha=0.1).fit(Poisson(rate), y)
    with pytest.warns(UserWarning, match="unbounded.*use CQR"):
        assert contains(cp(Poisson(rate)), y).all()
    # a rate of 0 excludes every count but 0
    low, high = interval(cp(Poisson(torch.zeros(3, dtype=F64))))
    assert low.eq(0.0).all() and high.eq(0.0).all()
    with pytest.raises(ValueError, match="too few.*outside the support"):
        DistributionalConformal(alpha=0.1).fit(Poisson(0.0 * rate), y)


def test_an_interval_of_the_width_minus_zero() -> None:
    pred = QuantileDistribution([0.01, 0.5, 0.99], torch.tensor([0.0, -0.0, -0.0]).expand(20, 3))
    low, high = interval(pred, alpha=0.1)  # quantiles from `round` have such zeros
    assert torch.signbit(high - low).all()
    y = (torch.arange(20) < 5).float()
    with pytest.raises(ValueError, match="too few.*5 targets lie outside the support"):
        CQR(alpha=0.1, normalize=True).fit(pred, y)


def test_a_symmetric_interval_needs_a_mean() -> None:
    old, y_old, new, y = _problem("limited", 1.0)
    with pytest.raises(TypeError, match="needs the mean and variance of Censored"):
        SplitConformal(alpha=0.1).fit(old, y_old)
    old, y_old, new, y = _problem("often zero", 1.0)
    out = SplitConformal(alpha=0.1).fit(old, y_old)(new)
    assert 0.88 <= float(contains(out, y).double().mean()) <= 0.92
