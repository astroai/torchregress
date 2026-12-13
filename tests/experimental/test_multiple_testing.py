"""Multiple testing: BH, BY, e-BH, higher criticism and rank p-values."""

from __future__ import annotations

import doctest
import math

import numpy as np
import pytest
import torch
from scipy import stats

from torchregress.experimental import multiple_testing
from torchregress.experimental.multiple_testing import (
    benjamini_hochberg,
    e_benjamini_hochberg,
    empirical_p_values,
    higher_criticism,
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
    ],
)
def test_invalid_inputs_are_refused(call) -> None:
    with pytest.raises(ValueError):
        call()


def test_docstring_examples_run() -> None:
    result = doctest.testmod(multiple_testing, optionflags=doctest.ELLIPSIS, verbose=False)
    assert result.attempted > 0
    assert result.failed == 0
