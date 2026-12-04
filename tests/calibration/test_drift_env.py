"""Thresholds calibrated across environments (``torchregress.calibration.drift_env``)."""

from __future__ import annotations

import math

import pytest
import torch

from torchregress.calibration import (
    EnvironmentThreshold,
    environment_threshold,
    ratios_from_class_probs,
)


def _order_stat(values, alpha):
    v = sorted(values)
    k = math.ceil((1 - alpha) * (len(v) + 1) - 1e-9)
    return v[k - 1] if k <= len(v) else math.inf


def _envs(seed, k=20, n=200, shift=0.0):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(k, 2, generator=g, dtype=torch.float64) * 0.5
    offs = torch.randn(k + 1, generator=g, dtype=torch.float64) * 0.4
    m_t = torch.randn(2, generator=g, dtype=torch.float64) * 0.5
    m_t[0] += shift

    def draw(mean, off, size):
        x = torch.randn(size, 2, generator=g, dtype=torch.float64) + mean
        y = off + torch.exp(0.6 * x[:, 0].clamp(-3, 3)) * torch.randn(
            size, generator=g, dtype=torch.float64
        )
        return x, y.abs()

    cal = [draw(means[e], offs[e], n) for e in range(k)]
    x_u, _ = draw(m_t, offs[k], 400)
    _, s_t = draw(m_t, offs[k], 20000)

    def ratio(x):  # p_T / p_e for N(mean, I)
        lt = -0.5 * ((x - m_t) ** 2).sum(1, keepdim=True)
        le = -0.5 * ((x[:, None, :] - means[None]) ** 2).sum(2)
        return torch.exp(lt - le)

    return cal, x_u, s_t, ratio


def test_unweighted_is_duchi_quantile_of_quantiles():
    g = torch.Generator().manual_seed(0)
    scores = [
        torch.rand(30 + 5 * j, generator=g, dtype=torch.float64) * (1 + j / 10) for j in range(19)
    ]
    res = environment_threshold(scores, 0.1, 0.1)
    per = [_order_stat(s.tolist(), 0.1) for s in scores]
    assert res.threshold == _order_stat(per, 0.1)
    assert not res.weighted and res.n_envs == 19
    assert "exchangeable with the target" in str(res)


def test_unit_ratios_reduce_to_unweighted_with_equal_sizes():
    g = torch.Generator().manual_seed(1)
    k, n = 20, 150
    scores = [torch.rand(n, generator=g, dtype=torch.float64) + 0.1 * j for j in range(k)]
    ones = [torch.ones(n, k, dtype=torch.float64) for _ in range(k)]
    res = environment_threshold(
        scores, 0.1, 0.1, ratios=ones, target_ratios=torch.ones(50, k, dtype=torch.float64)
    )
    assert res.weighted and res.tau == 0.0 and res.rows_per_env == n and res.n_envs == k
    assert res.threshold == environment_threshold(scores, 0.1, 0.1).threshold


def test_too_few_environments_give_an_infinite_threshold():
    scores = [torch.rand(100, dtype=torch.float64) for _ in range(5)]
    res = environment_threshold(scores, 0.1, 0.1)
    assert math.isinf(res.threshold)
    assert str(res).startswith("No finite threshold")


@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_weighted_alpha_delta_guarantee_holds(shift):
    """(alpha, delta) check over 100 replicates: the target's population coverage."""
    alpha = delta = 0.1
    fails, finite, reps = 0, 0, 100
    for rep in range(reps):
        cal, x_u, s_t, ratio = _envs(rep, n=400, shift=shift)
        res = environment_threshold(
            [s for _, s in cal],
            alpha,
            delta,
            ratios=[ratio(x) for x, _ in cal],
            target_ratios=ratio(x_u),
            generator=torch.Generator().manual_seed(rep),
        )
        finite += math.isfinite(res.threshold)
        fails += float((s_t <= res.threshold).double().mean()) < 1 - alpha
    assert finite >= 80
    assert fails / reps <= delta + 3 * math.sqrt(delta * (1 - delta) / reps)


def test_weighted_beats_unweighted_when_the_target_moves():
    """Target inputs moved into the high-noise region: weights keep coverage, no weights lose it."""
    alpha = delta = 0.1
    cov_w, cov_u = [], []
    for rep in range(30):
        cal, x_u, s_t, ratio = _envs(100 + rep, n=600, shift=1.0)
        w = environment_threshold(
            [s for _, s in cal],
            alpha,
            delta,
            ratios=[ratio(x) for x, _ in cal],
            target_ratios=ratio(x_u),
        )
        u = environment_threshold([s for _, s in cal], alpha, delta)
        if math.isfinite(w.threshold):
            cov_w.append(float((s_t <= w.threshold).double().mean()))
        cov_u.append(float((s_t <= u.threshold).double().mean()))
    assert len(cov_w) >= 15
    assert sum(c < 0.9 for c in cov_w) / len(cov_w) <= 0.2
    assert sum(c < 0.9 for c in cov_u) / len(cov_u) >= 0.4


def test_ratios_from_class_probs():
    probs = torch.tensor([[0.2, 0.3, 0.5], [0.5, 0.25, 0.25]], dtype=torch.float64)
    r = ratios_from_class_probs(probs, [100, 200, 50])
    expected = torch.tensor(
        [[0.5 / 0.2 * 2, 0.5 / 0.3 * 4], [0.25 / 0.5 * 2, 0.25 / 0.25 * 4]], dtype=torch.float64
    )
    torch.testing.assert_close(r, expected)


def test_validation():
    s = [torch.rand(10) for _ in range(3)]
    with pytest.raises(ValueError):
        environment_threshold(s, 1.5)
    with pytest.raises(ValueError):
        environment_threshold(s, 0.1, ratios=[torch.ones(10, 3)] * 3)
    with pytest.raises(ValueError):
        environment_threshold(s, 0.1, ratios=[torch.ones(9, 3)] * 3, target_ratios=torch.ones(4, 3))
    with pytest.raises(ValueError):
        environment_threshold([torch.tensor([float("nan")])], 0.1)
    assert isinstance(environment_threshold(s, 0.5, 0.5), EnvironmentThreshold)


def _all_or_nothing(j, k=20, n=300, rho=0.3, floor=1e-6, seed=5):
    """Sources 0..j-1 cover R = [0, 1]; the rest live on A = [-1, 0)."""
    g = torch.Generator().manual_seed(seed)

    def ratio(x):
        on_r = x >= 0
        p_t = torch.where(on_r, rho, 1 - rho)
        cover = torch.full_like(x, 0.5)
        other = torch.where(on_r, floor, 1 - floor)
        p_e = torch.stack([cover if e < j else other for e in range(k)], 1)
        return p_t[:, None] / p_e

    xs, scores = [], []
    for e in range(k):
        u = torch.rand(n, generator=g, dtype=torch.float64)
        x = 2 * u - 1 if e < j else -u
        xs.append(x)
        scores.append(torch.rand(n, generator=g, dtype=torch.float64))
    on_r = torch.rand(400, generator=g, dtype=torch.float64) < rho
    x_u = torch.where(
        on_r,
        torch.rand(400, generator=g, dtype=torch.float64),
        -torch.rand(400, generator=g, dtype=torch.float64),
    )
    return scores, [ratio(x) for x in xs], ratio(x_u)


def test_keeps_exactly_the_environments_that_overlap_the_target():
    scores, ratios, r_u = _all_or_nothing(12)
    res = environment_threshold(scores, 0.1, 0.1, ratios=ratios, target_ratios=r_u)
    assert math.isfinite(res.threshold) and res.n_envs == 12 and res.tau <= 0.03
    # Fewer than 1 / delta - 1 = 9 overlapping environments: nothing can be certified.
    scores, ratios, r_u = _all_or_nothing(6)
    res = environment_threshold(scores, 0.1, 0.1, ratios=ratios, target_ratios=r_u)
    assert math.isinf(res.threshold)


def test_subset_and_cap_do_not_depend_on_the_rejection_draws():
    cal, x_u, _, ratio = _envs(7, shift=1.0)
    scores = [s for _, s in cal]
    ratios = [ratio(x) for x, _ in cal]
    runs = [
        environment_threshold(
            scores,
            0.1,
            0.1,
            ratios=ratios,
            target_ratios=ratio(x_u),
            generator=torch.Generator().manual_seed(seed),
        )
        for seed in (0, 1, 2)
    ]
    assert len({(r.n_envs, r.cap, r.tau) for r in runs}) == 1
