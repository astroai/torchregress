"""Multiple testing: BH, BY, e-BH, higher criticism and rank p-values."""

from __future__ import annotations

import doctest
import math
import subprocess
import sys

import numpy as np
import pytest
import torch
from scipy import stats

from torchregress.distributions import mixture
from torchregress.experimental import multiple_testing
from torchregress.experimental.multiple_testing import (
    benjamini_hochberg,
    calibrate_log_e_values,
    combine_log_e_values,
    e_benjamini_hochberg,
    empirical_p_values,
    higher_criticism,
    shift_log_e_value,
)


def _bh_reference(p: np.ndarray, q: float, by: bool = False) -> np.ndarray:
    adjusted = stats.false_discovery_control(p, method="by" if by else "bh")
    return adjusted <= q


def test_bh_and_by_match_scipy() -> None:
    gen = np.random.default_rng(0)
    for _ in range(50):
        m = int(gen.integers(1, 200))
        p = np.concatenate([gen.uniform(size=m), gen.uniform(0, 1e-3, size=m // 4)])
        got = benjamini_hochberg(torch.from_numpy(p), 0.1).numpy()
        np.testing.assert_array_equal(got, _bh_reference(p, 0.1))
        got = benjamini_hochberg(torch.from_numpy(p), 0.1, dependence="arbitrary").numpy()
        np.testing.assert_array_equal(got, _bh_reference(p, 0.1, by=True))


def test_bh_rows_are_separate_families() -> None:
    p = torch.tensor([[0.001, 0.02, 0.03, 0.5], [0.5, 0.6, 0.7, 0.8]])
    out = benjamini_hochberg(p, 0.1)
    assert out.tolist() == [[True, True, True, False], [False] * 4]
    assert benjamini_hochberg(torch.zeros(3, 0), 0.1).shape == (3, 0)


def test_bh_controls_the_false_discovery_rate() -> None:
    gen = torch.Generator().manual_seed(1)
    m, m1, trials, q = 200, 20, 2000, 0.1
    z = torch.randn(trials, m, generator=gen, dtype=torch.float64)
    z[:, :m1] += 3.0
    p = torch.special.erfc(z / math.sqrt(2.0)) / 2.0  # one-sided
    rejected = benjamini_hochberg(p, q)
    false = rejected[:, m1:].sum(-1)
    fdp = false / rejected.sum(-1).clamp_min(1)
    # E[FDP] = q m0/m = 0.09 under independence; the bound holds within MC error.
    assert float(fdp.mean()) < q * (m - m1) / m + 3.0 * float(fdp.std()) / math.sqrt(trials)
    assert float(rejected[:, :m1].float().mean()) > 0.3


def test_e_bh_is_the_step_up_rule_on_e_values() -> None:
    gen = np.random.default_rng(2)
    for _ in range(50):
        m = int(gen.integers(1, 100))
        e = gen.exponential(size=m) * gen.choice([1.0, 100.0], size=m, p=[0.8, 0.2])
        q = 0.2
        ordered = np.sort(e)[::-1]
        ks = [k for k in range(1, m + 1) if k * ordered[k - 1] / m >= 1.0 / q]
        expected = e >= ordered[max(ks) - 1] if ks else np.zeros(m, dtype=bool)
        got = e_benjamini_hochberg(torch.from_numpy(e), q).numpy()
        np.testing.assert_array_equal(got, expected)


def test_e_bh_controls_the_false_discovery_rate_under_dependence() -> None:
    # Likelihood-ratio e-values of N(3, 1) against N(0, 1), equicorrelated nulls.
    gen = torch.Generator().manual_seed(3)
    m, m1, trials, q, mu = 100, 10, 2000, 0.1, 3.0
    shared = torch.randn(trials, 1, generator=gen, dtype=torch.float64)
    z = math.sqrt(0.5) * shared + math.sqrt(0.5) * torch.randn(
        trials, m, generator=gen, dtype=torch.float64
    )
    z[:, :m1] += mu
    e = torch.exp(mu * z - 0.5 * mu * mu)
    rejected = e_benjamini_hochberg(e, q)
    fdp = rejected[:, m1:].sum(-1) / rejected.sum(-1).clamp_min(1)
    assert float(fdp.mean()) <= q


def _hc_reference(p: np.ndarray, alpha0: float, plus: bool) -> float:
    p = np.sort(p[~np.isnan(p)])
    n = p.size
    best = -math.inf
    for i in range(1, int(math.floor(alpha0 * n)) + 1):
        pi = p[i - 1]
        if pi >= 1.0 or (plus and pi <= 1.0 / n):
            continue
        if pi <= 0.0:
            return math.inf
        best = max(best, math.sqrt(n) * (i / n - pi) / math.sqrt(pi * (1.0 - pi)))
    return best


def test_higher_criticism_matches_its_definition() -> None:
    gen = np.random.default_rng(4)
    for plus in (False, True):
        for alpha0 in (0.1, 0.5, 1.0):
            p = gen.uniform(size=(20, 60))
            p[:, :3] *= 1e-4
            got = higher_criticism(torch.from_numpy(p), alpha0=alpha0, plus=plus).numpy()
            expected = [_hc_reference(row, alpha0, plus) for row in p]
            np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_higher_criticism_ignores_missing_tests() -> None:
    gen = np.random.default_rng(5)
    p = gen.uniform(size=(4, 30))
    p[0, 10:] = np.nan
    p[2, ::3] = np.nan
    got = higher_criticism(torch.from_numpy(p)).numpy()
    expected = [_hc_reference(row, 0.5, False) for row in p]
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert higher_criticism(torch.full((5,), torch.nan)).item() == -math.inf
    assert higher_criticism(torch.tensor([0.0, 0.5, 0.7])).item() == math.inf


def test_higher_criticism_beats_the_sum_on_a_sparse_signal() -> None:
    # 2% of 500 tests carry z = 4: the sum of z is diluted, HC is not.
    gen = torch.Generator().manual_seed(6)
    trials, n = 400, 500
    null = torch.randn(trials, n, generator=gen, dtype=torch.float64)
    alt = torch.randn(trials, n, generator=gen, dtype=torch.float64)
    alt[:, :10] += 4.0

    def one_sided(z: torch.Tensor) -> torch.Tensor:
        return torch.special.erfc(z / math.sqrt(2.0)) / 2.0

    hc_null = higher_criticism(one_sided(null), plus=True)
    hc_alt = higher_criticism(one_sided(alt), plus=True)
    sum_null, sum_alt = null.sum(-1), alt.sum(-1)
    hc_power = float((hc_alt > torch.quantile(hc_null, 0.95)).float().mean())
    sum_power = float((sum_alt > torch.quantile(sum_null, 0.95)).float().mean())
    assert hc_power > 0.8
    assert hc_power > sum_power + 0.2


def test_empirical_p_values_are_ranks_among_the_null() -> None:
    null = torch.tensor([-1.0, 0.5, 1.0, 2.0], dtype=torch.float64)
    p = empirical_p_values(torch.tensor([3.0, 2.0, 0.0, -5.0], dtype=torch.float64), null)
    assert p.tolist() == [0.2, 0.4, 0.8, 1.0]


def test_empirical_p_values_are_valid_under_exchangeability() -> None:
    gen = torch.Generator().manual_seed(7)
    trials, n0 = 4000, 99
    draws = torch.randn(trials, n0 + 1, generator=gen, dtype=torch.float64)
    p = torch.stack([empirical_p_values(row[:1], row[1:])[0] for row in draws])
    for alpha in (0.01, 0.05, 0.2):
        rate = float((p <= alpha).float().mean())
        assert rate <= alpha + 3.0 * math.sqrt(alpha * (1 - alpha) / trials)


@pytest.mark.parametrize(
    "call",
    [
        lambda: benjamini_hochberg(torch.tensor([0.1, 1.5]), 0.1),
        lambda: benjamini_hochberg(torch.tensor([0.1, torch.nan]), 0.1),
        lambda: benjamini_hochberg(torch.tensor([0.1]), 1.0),
        lambda: e_benjamini_hochberg(torch.tensor([-1.0, 2.0]), 0.1),
        lambda: higher_criticism(torch.tensor([0.1, 2.0])),
        lambda: higher_criticism(torch.tensor([0.1]), alpha0=0.0),
        lambda: empirical_p_values(torch.tensor([torch.nan]), torch.tensor([1.0])),
        lambda: shift_log_e_value(
            torch.distributions.Normal(0.0, 1.0), torch.tensor([torch.nan]), 1.0
        ),
        lambda: combine_log_e_values(torch.tensor([0.0, 1.0]), method="bad"),  # type: ignore[arg-type]
        lambda: combine_log_e_values(
            torch.tensor([0.0, 1.0]), method="product", weights=torch.tensor([0.5, 0.5])
        ),
        lambda: combine_log_e_values(torch.tensor([0.0, 1.0]), weights=torch.tensor([-0.5, 1.5])),
        lambda: combine_log_e_values(torch.tensor([0.0, 1.0]), method="average", drop_largest=1),
        lambda: combine_log_e_values(torch.tensor([0.0, 1.0]), method="product", drop_largest=-1),
        lambda: combine_log_e_values(
            torch.tensor([0.0, 1.0]),
            method="product",
            drop_largest=True,  # type: ignore[arg-type]
        ),
        lambda: calibrate_log_e_values(torch.tensor([0.0]), torch.empty(0)),
        lambda: calibrate_log_e_values(torch.tensor([0.0, 0.0]), torch.empty(0, 2), null_dim=0),
        lambda: calibrate_log_e_values(torch.tensor([0.0]), torch.tensor(0.0), null_dim=0),
    ],
)
def test_invalid_inputs_are_refused(call) -> None:
    with pytest.raises(ValueError):
        call()


def test_shift_log_e_value_has_unit_null_mean_on_heavy_tailed_mixture() -> None:
    gen = torch.Generator().manual_seed(11)
    n = 20_000
    # Unimodal Gaussian + Laplace contaminated-normal null (matching robust detection heads)
    g0 = torch.distributions.Normal(torch.zeros(n, dtype=torch.float64), 1.0)
    g1 = torch.distributions.Normal(torch.zeros(n, dtype=torch.float64), 2.5)
    lap = torch.distributions.Laplace(torch.zeros(n, dtype=torch.float64), 6.0)
    logits = torch.log(torch.tensor([0.85, 0.14, 0.01], dtype=torch.float64)).expand(n, 3)
    null_dist = mixture([g0, g1, lap], logits=logits)

    # Sample from the exact mixture under H0
    u = torch.rand(n, generator=gen, dtype=torch.float64)
    z0 = torch.randn(n, generator=gen, dtype=torch.float64)
    z1 = 2.5 * torch.randn(n, generator=gen, dtype=torch.float64)
    u_lap = torch.rand(n, generator=gen, dtype=torch.float64) - 0.5
    z2 = -6.0 * torch.sign(u_lap) * torch.log1p(-2.0 * u_lap.abs())
    y = torch.where(u < 0.85, z0, torch.where(u < 0.99, z1, z2))

    # Grid of shifts evaluated simultaneously (shape [3, n])
    shifts = torch.tensor([[1.0], [2.0], [3.5]], dtype=torch.float64)
    log_e = shift_log_e_value(null_dist, y[None, :], shifts)
    assert log_e.shape == (3, n)
    means = log_e.exp().mean(dim=-1)
    assert torch.allclose(means, torch.ones(3, dtype=torch.float64), atol=0.05)

    # Method-of-mixtures composite e-value across shifts also has unit mean
    mixed = combine_log_e_values(log_e, dim=0, method="average")
    assert abs(float(mixed.exp().mean()) - 1.0) < 0.05


def test_combine_and_calibrate_log_e_values_restore_fdr_control() -> None:
    gen = torch.Generator().manual_seed(17)
    # True null is N(0, 1.25^2), but the model assumes N(0, 1.0^2) -> raw e-values are inflated!
    m, m1, k_obs, trials = 80, 8, 6, 400
    true_sigma = 1.25
    model_null = torch.distributions.Normal(
        torch.tensor(0.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
    )
    delta = 1.8

    # Held-out per-observation null draws for calibration (calibrate per step before multiplying)
    null_y = true_sigma * torch.randn(20_000, generator=gen, dtype=torch.float64)
    null_step = shift_log_e_value(model_null, null_y, delta)
    assert float(null_step.exp().mean()) > 1.5  # miscalibrated before calibration

    # Observed test family with m1 true signals across k_obs independent observations
    y = true_sigma * torch.randn(trials, m, k_obs, generator=gen, dtype=torch.float64)
    y[:, :m1, :] += delta
    raw_step = shift_log_e_value(model_null, y, delta)
    cal_step = calibrate_log_e_values(raw_step, null_step, finite_sample=True)
    cal_log_e = combine_log_e_values(cal_step, dim=-1, method="product")
    # Calibrated e-BH controls FDR at q=0.1 while keeping strong power on the m1 signals
    assert float(cal_step[:, m1:, :].exp().mean()) < 1.15
    rejected = e_benjamini_hochberg(cal_log_e.exp(), q=0.1)
    fdp = rejected[:, m1:].sum(-1) / rejected.sum(-1).clamp_min(1)
    assert float(fdp.mean()) <= 0.12
    assert float(rejected[:, :m1].float().mean()) > 0.3


@pytest.mark.parametrize("n_null", [1, 5, 40])
def test_calibrated_e_values_have_a_null_mean_of_one_for_any_number_of_draws(n_null: int) -> None:
    gen = torch.Generator().manual_seed(3)
    # e-values of a wrong density, whose mean under the null is 5, in 40,000 repeated tests
    log_e = (
        math.log(5.0) - 0.5 + torch.randn(40_000, n_null + 1, generator=gen, dtype=torch.float64)
    )
    one, null = log_e[:, :1], log_e[:, 1:]
    exact = torch.stack([calibrate_log_e_values(o, n) for o, n in zip(one, null)]).exp()
    assert float(exact.mean()) == pytest.approx(1.0, abs=0.025)
    assert float(exact.max()) <= n_null + 1


def test_calibrated_e_values_at_zero_and_infinity() -> None:
    inf = math.inf
    null = torch.tensor([1.0, 3.0]).log()
    e = calibrate_log_e_values(torch.tensor([-inf, inf]), null).exp()
    assert e.tolist() == pytest.approx([0.0, 3.0])
    nothing = calibrate_log_e_values(torch.tensor([-inf, 0.0]), torch.tensor([-inf, -inf])).exp()
    assert nothing.tolist() == pytest.approx([1.0, 3.0])
    plain = calibrate_log_e_values(torch.tensor([4.0]).log(), null, finite_sample=False).exp()
    assert plain.tolist() == pytest.approx([2.0])


def test_shift_of_a_law_with_bounds_is_impossible_or_certain_outside_them() -> None:
    null = torch.distributions.Exponential(torch.ones(3))
    log_e = shift_log_e_value(null, torch.tensor([0.5, 2.0, -1.0]), torch.tensor([1.0, 1.0, -3.0]))
    assert log_e.tolist() == pytest.approx([-math.inf, 1.0, math.inf])
    y = torch.distributions.Exponential(1.0).sample((200_000,))
    e = shift_log_e_value(torch.distributions.Exponential(torch.ones(())), y, 0.7).exp()
    assert float(e.mean()) <= 1.0 + 0.01


def test_combined_e_values_over_any_axis_and_with_weights() -> None:
    e = torch.tensor([[1.0, 4.0, 0.0], [2.0, 6.0, 5.0]], dtype=torch.float64)
    assert torch.allclose(combine_log_e_values(e.log(), dim=0).exp(), e.mean(0))
    assert torch.allclose(combine_log_e_values(e.log(), method="product").exp(), e.prod(-1))
    w = torch.tensor([1.0, 3.0, 0.0])
    assert torch.allclose(
        combine_log_e_values(e.log(), weights=w).exp(), (e @ w.double()) / w.sum()
    )
    # an infinite e-value of weight 0 does not count
    some = torch.tensor([0.0, math.inf])
    assert combine_log_e_values(some, weights=torch.tensor([1.0, 0.0])).item() == 0.0


def test_log_e_value_helpers_are_differentiable() -> None:
    mu = torch.tensor([0.2, -0.3], dtype=torch.float64, requires_grad=True)
    dist = torch.distributions.Normal(mu, torch.ones_like(mu))
    y = torch.tensor([1.1, 0.7], dtype=torch.float64)
    le = shift_log_e_value(dist, y, torch.tensor([0.5, 1.5], dtype=torch.float64))
    combined = combine_log_e_values(le, dim=0, method="average", weights=torch.tensor([0.3, 0.7]))
    combined.backward()
    assert mu.grad is not None and bool(torch.isfinite(mu.grad).all())


def test_batched_calibrate_log_e_values_matches_loop_and_preserves_null_mean() -> None:
    gen = torch.Generator().manual_seed(29)
    n_null, n_obs, m_grid = 200, 50, 7
    # Different miscalibration biases across the M flux-grid points
    biases = torch.linspace(0.2, 2.0, m_grid, dtype=torch.float64)
    null_grid = (
        biases[None, :] - 0.5 + torch.randn(n_null, m_grid, generator=gen, dtype=torch.float64)
    )
    obs_grid = (
        biases[None, :] - 0.5 + torch.randn(n_obs, m_grid, generator=gen, dtype=torch.float64)
    )

    for fs in (True, False):
        got = calibrate_log_e_values(obs_grid, null_grid, null_dim=0, finite_sample=fs)
        ref = torch.stack(
            [
                calibrate_log_e_values(obs_grid[:, m], null_grid[:, m], finite_sample=fs)
                for m in range(m_grid)
            ],
            dim=-1,
        )
        assert torch.allclose(got, ref, atol=1e-13, rtol=1e-13)

    # Same with null_dim=-1 on transposed null_grid (m_grid, n_null)
    got_t = calibrate_log_e_values(obs_grid, null_grid.T, null_dim=-1, finite_sample=True)
    assert torch.allclose(
        got_t, calibrate_log_e_values(obs_grid, null_grid, null_dim=0), atol=1e-13
    )

    # Exact finite-sample null expectation <= 1 simultaneously across every grid point
    trials = 10_000
    n_draws = 15
    draws = (
        biases[None, None, :]
        - 0.5
        + torch.randn(trials, n_draws + 1, m_grid, generator=gen, dtype=torch.float64)
    )
    cal = calibrate_log_e_values(draws[:, 0, :], draws[:, 1:, :], null_dim=1, finite_sample=True)
    assert torch.allclose(cal.exp().mean(dim=0), torch.ones(m_grid, dtype=torch.float64), atol=0.04)


def test_combine_product_drop_largest_coherence_and_validity() -> None:
    # Single-exposure glint (+50 nats in 1 step, negative elsewhere) collapses; multi-step survives
    x = torch.tensor(
        [
            [50.0, -0.4, -0.3, -0.2],
            [3.0, 2.5, 2.0, 1.5],
            [-1.0, -2.0, -3.0, -4.0],
            [math.inf, 2.0, -0.5, 1.0],
        ],
        dtype=torch.float64,
    )
    got1 = combine_log_e_values(x, method="product", drop_largest=1)
    assert got1.tolist() == pytest.approx([-0.9, 6.0, -10.0, 2.5])
    got2 = combine_log_e_values(x, method="product", drop_largest=2)
    assert got2.tolist() == pytest.approx([-0.9, 3.5, -10.0, 0.5])
    assert combine_log_e_values(x[:3], method="product", drop_largest=0).tolist() == pytest.approx(
        x[:3].sum(-1).tolist()
    )

    # Mask excludes invalid entries (even if +100 or -inf) from both sum and top-k drop
    xm = torch.tensor([[100.0, 4.0, 2.0, -math.inf]], dtype=torch.float64)
    mask = torch.tensor([[False, True, True, False]])
    assert combine_log_e_values(xm, method="product", drop_largest=1, mask=mask).item() == (
        pytest.approx(2.0)
    )

    # Pointwise <= full product => E_H0[exp(combined)] <= 1 under exact null
    gen = torch.Generator().manual_seed(31)
    z = torch.randn(20_000, 6, generator=gen, dtype=torch.float64)
    delta = 1.2
    step_le = delta * z - 0.5 * delta * delta
    drop1 = combine_log_e_values(step_le, method="product", drop_largest=1, dim=-1)
    assert bool((drop1 <= step_le.sum(-1) + 1e-12).all())
    assert float(drop1.exp().mean()) <= 1.0 + 0.02

    # Differentiable
    v = torch.tensor([4.0, 2.0, 1.0], dtype=torch.float64, requires_grad=True)
    loss = combine_log_e_values(v, method="product", drop_largest=1)
    loss.backward()
    assert v.grad is not None and v.grad.tolist() == pytest.approx([0.0, 1.0, 1.0])


def test_the_module_loads_without_zuko() -> None:
    code = "import sys, torchregress.experimental.multiple_testing; print('zuko' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"


def test_combine_log_e_values_takes_arrays_and_missing_steps() -> None:
    rows = [[4.0, 2.0, math.nan, -1.0], [math.nan, 3.0, 1.0, 0.5]]
    seen = [[True, True, False, True], [False, True, True, True]]
    for form in (list, np.array, torch.tensor):
        got = combine_log_e_values(form(rows), method="product", drop_largest=1, mask=form(seen))
        assert got.tolist() == pytest.approx([1.0, 1.5])
        turned = combine_log_e_values(
            torch.tensor(rows).T, dim=0, method="product", drop_largest=1, mask=torch.tensor(seen).T
        )
        assert turned.tolist() == pytest.approx([1.0, 1.5])
    # Average with mask (unweighted and weighted) excludes missing entries, including NaNs
    e_avg = torch.tensor([[1.0, 3.0, math.nan], [math.nan, 2.0, 6.0]], dtype=torch.float64).log()
    m_avg = torch.tensor([[True, True, False], [False, True, True]])
    assert combine_log_e_values(e_avg, method="average", mask=m_avg).exp().tolist() == (
        pytest.approx([2.0, 4.0])
    )
    w = torch.tensor([1.0, 3.0, 1.0], dtype=torch.float64)
    assert combine_log_e_values(e_avg, method="average", weights=w, mask=m_avg).exp().tolist() == (
        pytest.approx([(1.0 + 9.0) / 4.0, (6.0 + 6.0) / 4.0])
    )
    # Nothing observed is no evidence (log E = 0); a missing value without a mask is refused
    assert (
        combine_log_e_values(
            [math.nan, math.nan], method="product", drop_largest=1, mask=[False, False]
        ).item()
        == 0.0
    )
    assert (
        combine_log_e_values([math.nan, math.nan], method="average", mask=[False, False]).item()
        == 0.0
    )
    with pytest.raises(ValueError, match="NaN"):
        combine_log_e_values(torch.tensor(rows), method="product", drop_largest=1)


def test_docstring_examples_run() -> None:
    result = doctest.testmod(multiple_testing, optionflags=doctest.ELLIPSIS, verbose=False)
    assert result.attempted > 0
    assert result.failed == 0
