"""Drift-budgeted conformal thresholds (``torchregress.calibration.drift``).

Covers: exact reduction to today's helpers at zero budget; ``g`` and
``g^{-1}`` against an independent Bernoulli solver; monotonicity in the
budget; coverage under synthetic drift inside each declared class (and visible
failure outside it); breakdown budgets at the finite/infinite boundary; the
weight-box envelope against brute force over the box vertices; CDF bands
consistent with the thresholds; the calibration-conditional option; dtypes
and devices.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from scipy.optimize import brentq
from scipy.stats import norm

from torchregress.calibration import (
    DriftBudget,
    DriftRobustConformal,
    DriftStatement,
    selection_weight_box,
)
from torchregress.losses.conformal import (
    _weighted_conformal_threshold,
    _weighted_conformal_thresholds,
    finite_sample_quantile,
)

ALPHA = 0.1
C = 1.0 - ALPHA

ZERO_BUDGETS = [
    DriftBudget.none(),
    DriftBudget.kl(0.0),
    DriftBudget.chi2(0.0),
    DriftBudget.tv(0.0),
    DriftBudget.odds_tilt(1.0),
    DriftBudget.levy_prokhorov(local=0.0, mass=0.0),
]
BUDGETS = [
    DriftBudget.kl(0.05),
    DriftBudget.chi2(0.1),
    DriftBudget.tv(0.03),
    DriftBudget.odds_tilt(2.0),
    DriftBudget.levy_prokhorov(local=0.05, mass=0.02),
]
FAMILY_IDS = [b.family for b in BUDGETS]


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _phi(x: torch.Tensor) -> torch.Tensor:
    return torch.special.ndtr(x)


# ---------------------------------------------------------------------------
# Exact reduction at zero budget
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("budget", ZERO_BUDGETS, ids=[b.family for b in ZERO_BUDGETS])
def test_zero_budget_is_bitwise_split_conformal(budget: DriftBudget, dtype: torch.dtype) -> None:
    for n, alpha in [(7, 0.2), (250, 0.1), (999, 0.05), (19, 0.04)]:
        scores = torch.randn(n, generator=_gen(n), dtype=torch.float64).abs().to(dtype)
        cp = DriftRobustConformal(alpha, budget).calibrate(scores)
        expected = finite_sample_quantile(scores, alpha)
        assert cp.threshold_ is not None
        assert cp.threshold_.dtype == dtype
        assert torch.equal(cp.threshold_, expected)
        assert budget.effective_alpha(alpha) == alpha


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("budget", ZERO_BUDGETS, ids=[b.family for b in ZERO_BUDGETS])
def test_zero_budget_is_bitwise_weighted_conformal(budget: DriftBudget, dtype: torch.dtype) -> None:
    g = _gen(3)
    scores = torch.rand(300, generator=g, dtype=torch.float64).to(dtype)
    weights = torch.exp(torch.randn(300, generator=g, dtype=torch.float64)).to(dtype)
    test_w = torch.exp(torch.randn(40, generator=g, dtype=torch.float64)).to(dtype)
    cp = DriftRobustConformal(ALPHA, budget).calibrate(scores, weights)
    assert torch.equal(cp.threshold_, _weighted_conformal_threshold(scores, weights, ALPHA))
    assert torch.equal(
        cp.thresholds(test_w), _weighted_conformal_threshold(scores, weights, ALPHA, test_w)
    )
    # Unit calibration weights with explicit test weights, as the existing helper.
    cp_unit = DriftRobustConformal(ALPHA, budget).calibrate(scores)
    assert torch.equal(
        cp_unit.thresholds(test_w), _weighted_conformal_threshold(scores, None, ALPHA, test_w)
    )


def test_exact_weights_match_degenerate_box() -> None:
    g = _gen(11)
    scores = torch.rand(400, generator=g, dtype=torch.float64)
    weights = torch.exp(torch.randn(400, generator=g, dtype=torch.float64))
    test_w = torch.exp(torch.randn(25, generator=g, dtype=torch.float64))
    for budget in [DriftBudget.none(), *BUDGETS]:
        exact = DriftRobustConformal(ALPHA, budget).calibrate(scores, weights)
        boxed = DriftRobustConformal(ALPHA, budget).calibrate(scores, weight_box=(weights, weights))
        torch.testing.assert_close(boxed.thresholds(test_w), exact.thresholds(test_w))


# ---------------------------------------------------------------------------
# g and g^{-1} against an independent solver
# ---------------------------------------------------------------------------


def _f_divergence_bernoulli(f, z: float, beta: float) -> float:
    total = 0.0
    if beta > 0:
        total += beta * f(z / beta)
    if beta < 1:
        total += (1 - beta) * f((1 - z) / (1 - beta))
    return total


_F = {
    "kl": lambda t: t * math.log(t) if t > 0 else 0.0,
    "chi2": lambda t: (t - 1.0) ** 2,
    "tv": lambda t: 0.5 * abs(t - 1.0),
}


def _brute_force_g(family: str, value: float, beta: float) -> float:
    """Smallest z with D_f(Bern z || Bern beta) <= value, by Brent's method on the generic f."""
    if family == "odds_tilt":
        # Ratio r on the event and r * t off it, t in [1/lam, lam]: Q(A) is smallest at t = lam.
        ts = torch.linspace(1.0 / value, value, 20001, dtype=torch.float64)
        return float((beta / (beta + (1 - beta) * ts)).min())
    if family == "levy_prokhorov":
        return max(beta - value, 0.0)
    f = _F[family]

    def h(z: float) -> float:
        return _f_divergence_bernoulli(f, z, beta) - value

    if h(0.0) <= 0:
        return 0.0
    return brentq(h, 0.0, beta, xtol=1e-16, rtol=1e-15, maxiter=500)


@pytest.mark.parametrize(
    "family,values",
    [
        ("kl", [0.001, 0.05, 0.3, 2.0]),
        ("chi2", [0.001, 0.1, 1.0, 10.0]),
        ("tv", [0.001, 0.03, 0.2]),
        ("odds_tilt", [1.05, 2.0, 10.0]),
        ("levy_prokhorov", [0.001, 0.05]),
    ],
)
def test_worst_case_coverage_matches_brute_force(family: str, values: list) -> None:
    betas = [0.01, 0.3, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999]
    for value in values:
        budget = DriftBudget(family, value)
        got = budget.worst_case_coverage(torch.tensor(betas, dtype=torch.float64))
        for beta, g_val in zip(betas, got.tolist()):
            want = _brute_force_g(family, value, beta)
            tol = 1e-8 if family == "odds_tilt" else 1e-10
            assert abs(g_val - want) <= tol, (family, value, beta, g_val, want)


@pytest.mark.parametrize("budget", BUDGETS, ids=FAMILY_IDS)
def test_required_level_inverts_worst_case(budget: DriftBudget) -> None:
    for alpha in [0.01, 0.05, 0.1, 0.3]:
        c = 1 - alpha
        a_eff = budget.effective_alpha(alpha)
        if a_eff <= 0:
            continue
        assert a_eff < alpha
        beta = 1 - a_eff
        assert abs(float(budget.worst_case_coverage(beta)) - c) < 1e-10
        # Conservative side: the level never certifies less than c by more than round-off.
        assert float(budget.worst_case_coverage(beta)) >= c - 1e-12
        # budget_for_level inverts required_level in the budget.
        assert budget.budget_for_level(beta, c) == pytest.approx(budget.value, rel=1e-8)


def test_closed_forms() -> None:
    alpha, c = 0.1, 0.9
    assert DriftBudget.tv(0.04).effective_alpha(alpha) == pytest.approx(0.06)
    assert DriftBudget.tv(0.1).effective_alpha(alpha) == 0.0
    assert DriftBudget.tv(0.2).effective_alpha(alpha) == 0.0
    lam = 3.0
    assert DriftBudget.odds_tilt(lam).effective_alpha(alpha) == pytest.approx(
        alpha / (alpha + (1 - alpha) * lam)
    )
    rho = 0.2
    beta = (2 * c + rho + math.sqrt(rho**2 + 4 * rho * c * (1 - c))) / (2 * (1 + rho))
    assert DriftBudget.chi2(rho).required_level(c) == pytest.approx(beta, rel=1e-14)
    # KL: tiny levels keep full relative precision.
    a = DriftBudget.kl(5.0).effective_alpha(0.1)
    assert 0 < a < 1e-20
    kl = c * math.log(c / (1 - a)) + alpha * math.log(alpha / a)
    assert kl == pytest.approx(5.0, rel=1e-10)
    assert DriftBudget.kl(float("inf")).effective_alpha(alpha) == 0.0


def test_budget_validation() -> None:
    with pytest.raises(ValueError):
        DriftBudget.kl(-0.1)
    with pytest.raises(ValueError):
        DriftBudget.odds_tilt(0.5)
    with pytest.raises(ValueError):
        DriftBudget.tv(1.5)
    with pytest.raises(ValueError):
        DriftBudget("kl", 0.1, local=0.2)
    with pytest.raises(ValueError):
        DriftBudget("wasserstein", 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DriftBudget.levy_prokhorov(local=-1.0, mass=0.0)
    with pytest.raises(ValueError):
        DriftBudget.none().with_value(0.1)
    assert DriftBudget.odds_tilt(1.0).is_zero
    assert not DriftBudget.levy_prokhorov(local=0.1, mass=0.0).is_zero
    assert DriftBudget.levy_prokhorov(local=0.1, mass=0.0).threshold_shift == 0.1
    assert "KL" in DriftBudget.kl(0.05).describe()


# ---------------------------------------------------------------------------
# Monotonicity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", BUDGETS, ids=FAMILY_IDS)
def test_thresholds_monotone_in_budget(budget: DriftBudget) -> None:
    g = _gen(5)
    scores = torch.randn(500, generator=g, dtype=torch.float64).abs()
    weights = torch.exp(0.5 * torch.randn(500, generator=g, dtype=torch.float64))
    test_w = torch.exp(0.5 * torch.randn(7, generator=g, dtype=torch.float64))
    null = 1.0 if budget.family == "odds_tilt" else 0.0
    grid = [null + (budget.value - null) * k / 4 for k in range(9)]
    for w in (None, weights):
        cp = DriftRobustConformal(ALPHA, budget).calibrate(scores, w)
        curve = cp.budget_curve(grid, test_weights=test_w)
        assert curve.shape == (len(grid), 7)
        assert bool((curve[1:] >= curve[:-1]).all())


# ---------------------------------------------------------------------------
# Coverage under drift inside (and outside) the declared class
# ---------------------------------------------------------------------------


def _mean_and_tol(cov: torch.Tensor) -> tuple[float, float]:
    sd = float(cov.std()) / math.sqrt(cov.numel())
    return float(cov.mean()), 3.0 * sd + 1e-4


def _unweighted_location_shift_coverage(
    budget: DriftBudget, shift: float, outlier_mass: float = 0.0, seeds: int = 300, n: int = 400
) -> torch.Tensor:
    """Exact target coverage given the threshold; score |y - x| with y - x ~ N(0, 1) at source.

    Target: y - x ~ N(shift, 1), and with probability ``outlier_mass`` an outlier
    that no finite threshold covers.
    """
    covs = []
    for seed in range(seeds):
        z = torch.randn(n, generator=_gen(1000 + seed), dtype=torch.float64)
        thr = DriftRobustConformal(ALPHA, budget).calibrate(z.abs()).threshold_
        assert thr is not None
        if torch.isinf(thr):
            covs.append(1.0)
            continue
        inner = float(_phi(thr - shift) - _phi(-thr - shift))
        covs.append((1.0 - outlier_mass) * inner)
    return torch.tensor(covs, dtype=torch.float64)


@pytest.mark.parametrize(
    "budget,shift,outliers",
    [
        (DriftBudget.kl(0.6**2 / 2), 0.6, 0.0),  # KL(N(0.6, 1) || N(0, 1)) = 0.18
        (DriftBudget.chi2(math.exp(0.6**2) - 1), 0.6, 0.0),  # chi2 = e^{0.36} - 1
        (DriftBudget.tv(0.04), 0.0, 0.04),
        (DriftBudget.levy_prokhorov(local=0.6, mass=0.03), 0.6, 0.03),
    ],
    ids=["kl", "chi2", "tv", "levy_prokhorov"],
)
def test_coverage_under_drift_inside_the_class(
    budget: DriftBudget, shift: float, outliers: float
) -> None:
    cov = _unweighted_location_shift_coverage(budget, shift, outliers)
    mean, tol = _mean_and_tol(cov)
    assert mean >= C - tol, (budget, mean)
    # The same drift breaks plain split conformal visibly.
    plain = _unweighted_location_shift_coverage(DriftBudget.none(), shift, outliers)
    assert float(plain.mean()) < C - 0.02


def test_odds_tilt_coverage_on_tail_selection() -> None:
    """Target up-weights the source 10% tail of |z| by lam: the worst case for a tilt."""
    lam, n, seeds = 5.0, 400, 300
    t0 = float(norm.ppf(0.95))  # P(|Z| > t0) = 0.1

    def target_coverage(t: float) -> float:
        if math.isinf(t):
            return 1.0
        body = 2 * norm.cdf(min(t, t0)) - 1
        tail = max(2 * norm.cdf(t) - 1 - 0.9, 0.0)
        return (body + lam * tail) / (0.9 + lam * 0.1)

    robust, plain = [], []
    for seed in range(seeds):
        s = torch.randn(n, generator=_gen(2000 + seed), dtype=torch.float64).abs()
        robust.append(
            target_coverage(
                float(
                    DriftRobustConformal(ALPHA, DriftBudget.odds_tilt(lam)).calibrate(s).threshold_
                )
            )
        )
        plain.append(target_coverage(float(DriftRobustConformal(ALPHA).calibrate(s).threshold_)))
    mean, tol = _mean_and_tol(torch.tensor(robust))
    assert mean >= C - tol
    assert float(torch.tensor(plain).mean()) < 0.7


def test_weighted_coverage_with_covariate_shift_and_conditional_drift() -> None:
    """Oracle weights for p(x), plus a KL budget for a location drift of p(y | x)."""
    n, m, seeds, delta = 400, 200, 250, 0.5
    budget = DriftBudget.kl(delta**2 / 2)

    def sigma(x: torch.Tensor) -> torch.Tensor:
        return 0.5 + 0.5 * x.abs()

    robust, weights_only = [], []
    for seed in range(seeds):
        g = _gen(3000 + seed)
        x_cal = torch.randn(n, generator=g, dtype=torch.float64)
        y_cal = x_cal + sigma(x_cal) * torch.randn(n, generator=g, dtype=torch.float64)
        x_test = 1.0 + torch.randn(m, generator=g, dtype=torch.float64)  # target inputs N(1, 1)
        w_cal = torch.exp(x_cal - 0.5)  # dN(1,1)/dN(0,1)
        w_test = torch.exp(x_test - 0.5)
        scores = (y_cal - x_cal).abs()
        for bud, sink in ((budget, robust), (DriftBudget.none(), weights_only)):
            thr = DriftRobustConformal(ALPHA, bud).calibrate(scores, w_cal).thresholds(w_test)
            u = thr / sigma(x_test)
            cov = torch.where(
                torch.isinf(thr), torch.ones_like(u), _phi(u - delta) - _phi(-u - delta)
            )
            sink.append(float(cov.mean()))
    mean, tol = _mean_and_tol(torch.tensor(robust))
    assert mean >= C - tol
    assert float(torch.tensor(weights_only).mean()) < C - 0.02


def _selection_world(gamma0: float):
    """Labelling depends on y: tail residuals are labelled with odds divided by gamma0."""
    t0 = float(norm.ppf(0.9))  # tail: |z| > t0, mass 0.2
    p_tail = 0.2

    def logits(x: torch.Tensor) -> torch.Tensor:
        return 0.3 + 0.8 * x

    def e_parts(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        base = logits(x)
        return torch.sigmoid(base + math.log(gamma0)), torch.sigmoid(base - math.log(gamma0))

    def e_nominal(x: torch.Tensor) -> torch.Tensor:
        body, tail = e_parts(x)
        return (1 - p_tail) * body + p_tail * tail

    def unlabeled_coverage(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        body_e, tail_e = e_parts(x)
        tt = t.clamp_max(1e6)
        p_body = 2 * _phi(torch.minimum(tt, torch.full_like(tt, t0))) - 1
        p_tail_cov = (2 * _phi(tt) - 1 - (1 - p_tail)).clamp_min(0.0)
        num = (1 - body_e) * p_body + (1 - tail_e) * p_tail_cov
        den = (1 - body_e) * (1 - p_tail) + (1 - tail_e) * p_tail
        cov = num / den
        return torch.where(torch.isinf(t), torch.ones_like(cov), cov)

    return t0, e_parts, e_nominal, unlabeled_coverage


def test_selection_box_covers_unlabeled_rows() -> None:
    gamma0 = 2.0
    gamma = gamma0**2  # odds of e(x, y) are within gamma0^2 of the nominal e(x) odds
    t0, e_parts, e_nominal, unlabeled_coverage = _selection_world(gamma0)
    xs = torch.linspace(-4, 4, 2001, dtype=torch.float64)
    body, tail = e_parts(xs)
    nominal = e_nominal(xs)

    def odds(p: torch.Tensor) -> torch.Tensor:
        return p / (1 - p)

    ratios = torch.cat([odds(body) / odds(nominal), odds(nominal) / odds(tail)])
    assert float(ratios.max()) <= gamma + 1e-12

    n_pop, seeds = 1500, 200
    robust, nominal_cov = [], []
    for seed in range(seeds):
        g = _gen(4000 + seed)
        x = torch.randn(n_pop, generator=g, dtype=torch.float64)
        z = torch.randn(n_pop, generator=g, dtype=torch.float64)
        b, t = e_parts(x)
        e_xy = torch.where(z.abs() > t0, t, b)
        labelled = torch.rand(n_pop, generator=g, dtype=torch.float64) < e_xy
        x_cal, s_cal = x[labelled], z[labelled].abs()
        x_test = x[~labelled]
        box_cal = selection_weight_box(e_nominal(x_cal), gamma)
        box_test = selection_weight_box(e_nominal(x_test), gamma)
        cp = DriftRobustConformal(ALPHA).calibrate(s_cal, weight_box=box_cal)
        robust.append(
            float(unlabeled_coverage(x_test, cp.thresholds(test_weight_box=box_test)).mean())
        )
        w_cal = 1 / e_nominal(x_cal) - 1
        w_test = 1 / e_nominal(x_test) - 1
        plain = DriftRobustConformal(ALPHA).calibrate(s_cal, w_cal).thresholds(w_test)
        nominal_cov.append(float(unlabeled_coverage(x_test, plain).mean()))
    mean, tol = _mean_and_tol(torch.tensor(robust))
    assert mean >= C - tol
    assert float(torch.tensor(nominal_cov).mean()) < C - 0.01


def test_selection_weight_box_formulas() -> None:
    e = torch.tensor([0.2, 0.5, 1.0], dtype=torch.float64)
    lo, hi = selection_weight_box(e, 2.0)
    torch.testing.assert_close(lo, torch.tensor([2.0, 0.5, 0.0], dtype=torch.float64))
    torch.testing.assert_close(hi, torch.tensor([8.0, 2.0, 0.0], dtype=torch.float64))
    lo, hi = selection_weight_box(e, 2.0, target="population")
    torch.testing.assert_close(lo, torch.tensor([3.0, 1.5, 1.0], dtype=torch.float64))
    torch.testing.assert_close(hi, torch.tensor([9.0, 3.0, 1.0], dtype=torch.float64))
    lo, hi = selection_weight_box(e, 1.0)
    torch.testing.assert_close(lo, hi)
    with pytest.raises(ValueError):
        selection_weight_box(e, 0.5)
    with pytest.raises(ValueError):
        selection_weight_box(torch.tensor([0.0, 0.5]), 2.0)
    with pytest.raises(ValueError):
        selection_weight_box(e, 2.0, target="labelled")  # type: ignore[arg-type]


def test_box_failure_probability_shifts_the_level() -> None:
    g = _gen(21)
    scores = torch.rand(300, generator=g, dtype=torch.float64)
    w = torch.exp(torch.randn(300, generator=g, dtype=torch.float64))
    box = (0.8 * w, 1.25 * w)
    budget = DriftBudget.kl(0.02)
    delta = 0.03
    cp = DriftRobustConformal(ALPHA, budget).calibrate(
        scores, weight_box=box, box_failure_prob=delta
    )
    ref = DriftRobustConformal(ALPHA, budget).calibrate(scores, weight_box=box)
    assert cp.effective_alpha_ == pytest.approx(ref.effective_alpha_ - delta)
    assert bool((cp.thresholds() >= ref.thresholds()).all())


def test_box_valid_with_probability_keeps_coverage_minus_delta() -> None:
    """A box that fails on a fraction delta of calibration draws costs at most delta."""
    n, m, seeds, delta = 300, 200, 300, 0.2
    covs = []
    for seed in range(seeds):
        g = _gen(5000 + seed)
        x_cal = torch.randn(n, generator=g, dtype=torch.float64)
        y_cal = x_cal + (0.5 + 0.5 * x_cal.abs()) * torch.randn(n, generator=g, dtype=torch.float64)
        x_test = 1.0 + torch.randn(m, generator=g, dtype=torch.float64)
        w_cal, w_test = torch.exp(x_cal - 0.5), torch.exp(x_test - 0.5)
        noise = torch.exp(0.3 * (2 * torch.rand(n, generator=g, dtype=torch.float64) - 1))
        w_hat = w_cal * noise
        box = (w_hat * math.exp(-0.3), w_hat * math.exp(0.3))  # contains w_cal
        if float(torch.rand(1, generator=g)) < delta:
            box = (box[0] * 0.01, box[1] * 0.01)  # the box misses the true weights
        thr = (
            DriftRobustConformal(ALPHA)
            .calibrate((y_cal - x_cal).abs(), weight_box=box)
            .thresholds(test_weight_box=(w_test, w_test))
        )
        u = thr / (0.5 + 0.5 * x_test.abs())
        cov = torch.where(torch.isinf(thr), torch.ones_like(u), 2 * _phi(u) - 1)
        covs.append(float(cov.mean()))
    mean, tol = _mean_and_tol(torch.tensor(covs))
    assert mean >= C - delta - tol


# ---------------------------------------------------------------------------
# Weight box against brute force over the vertices
# ---------------------------------------------------------------------------


def _vertex_envelopes(scores, lo, hi, ut_lo, ut_hi, alpha, points):
    n = scores.numel()
    best_thr = -math.inf
    low_env = torch.full_like(points, math.inf)
    up_env = torch.full_like(points, -math.inf)
    for choice in itertools.product((0, 1), repeat=n + 1):
        w = torch.where(torch.tensor(choice[:n], dtype=torch.bool), hi, lo)
        wt = ut_hi if choice[n] else ut_lo
        thr = float(_weighted_conformal_thresholds(scores, 1 - alpha, w, wt.reshape(1))[0])
        best_thr = max(best_thr, thr)
        total = w.sum() + wt
        le = (scores.reshape(1, -1) <= points.reshape(-1, 1)).to(w.dtype)
        low_env = torch.minimum(low_env, (le * w).sum(1) / total)
        up_env = torch.maximum(up_env, ((le * w).sum(1) + wt) / total)
    return best_thr, low_env, up_env


@pytest.mark.parametrize("seed", range(6))
def test_box_matches_brute_force_over_vertices(seed: int) -> None:
    g = _gen(100 + seed)
    n = 7
    scores = torch.rand(n, generator=g, dtype=torch.float64)
    lo = torch.rand(n, generator=g, dtype=torch.float64) + 0.05
    hi = lo * (1 + 3 * torch.rand(n, generator=g, dtype=torch.float64))
    ut_lo = torch.tensor(0.2, dtype=torch.float64)
    ut_hi = torch.tensor(0.6, dtype=torch.float64)
    points = torch.cat([scores, scores + 1e-3, torch.tensor([-1.0, 2.0], dtype=torch.float64)])
    for alpha in (0.25, 0.4, 0.6):
        thr_bf, low_bf, up_bf = _vertex_envelopes(scores, lo, hi, ut_lo, ut_hi, alpha, points)
        cp = DriftRobustConformal(alpha).calibrate(scores, weight_box=(lo, hi))
        tbox = (ut_lo.reshape(1), ut_hi.reshape(1))
        thr = float(cp.thresholds(test_weight_box=tbox)[0])
        assert thr == thr_bf
        low, up = cp.cdf_band(points, test_weight_box=tbox)
        torch.testing.assert_close(low[0], low_bf, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(up[0], up_bf, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# Breakdown budgets
# ---------------------------------------------------------------------------


def _configs():
    g = _gen(7)
    scores = torch.randn(300, generator=g, dtype=torch.float64).abs()
    w = torch.exp(0.7 * torch.randn(300, generator=g, dtype=torch.float64))
    test_w = torch.exp(0.7 * torch.randn(5, generator=g, dtype=torch.float64))
    return [
        ("unweighted", scores, {}, {}),
        ("weighted", scores, {"weights": w}, {"test_weights": test_w}),
        (
            "box",
            scores,
            {"weight_box": (0.7 * w, 1.4 * w)},
            {"test_weight_box": (0.7 * test_w, 1.4 * test_w)},
        ),
    ]


def _nudge(budget: DriftBudget, value: float, up: bool) -> DriftBudget:
    factor = 1 + 1e-6 if up else 1 - 1e-6
    if budget.family == "odds_tilt":
        return budget.with_value(1.0 + (value - 1.0) * factor)
    return budget.with_value(value * factor)


@pytest.mark.parametrize("budget", BUDGETS, ids=FAMILY_IDS)
@pytest.mark.parametrize(
    "name,scores,cal_kw,test_kw", _configs(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_breakdown_separates_finite_from_infinite(budget, name, scores, cal_kw, test_kw) -> None:
    cp = DriftRobustConformal(ALPHA, budget).calibrate(scores, **cal_kw)
    bd = cp.breakdown_budget(**test_kw)
    for i, value in enumerate(bd.tolist()):
        assert math.isfinite(value) and value > (1.0 if budget.family == "odds_tilt" else 0.0)
        below = DriftRobustConformal(ALPHA, _nudge(budget, value, up=False)).calibrate(
            scores, **cal_kw
        )
        above = DriftRobustConformal(ALPHA, _nudge(budget, value, up=True)).calibrate(
            scores, **cal_kw
        )
        sel = {
            k: (v[i : i + 1] if isinstance(v, torch.Tensor) else (v[0][i : i + 1], v[1][i : i + 1]))
            for k, v in test_kw.items()
        }
        assert math.isfinite(float(below.thresholds(**sel)[0])), (name, value)
        assert math.isinf(float(above.thresholds(**sel)[0])), (name, value)


@pytest.mark.parametrize("budget", BUDGETS, ids=FAMILY_IDS)
@pytest.mark.parametrize(
    "name,scores,cal_kw,test_kw", _configs(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_decision_breakdown_is_where_the_set_reaches_the_score(
    budget, name, scores, cal_kw, test_kw
) -> None:
    base = DriftRobustConformal(
        ALPHA, budget.with_value(0.0 if budget.family != "odds_tilt" else 1.0)
    )
    base.calibrate(scores, **cal_kw)
    t = float(base.thresholds(**{k: v for k, v in test_kw.items()}).max()) + 0.4
    cp = DriftRobustConformal(ALPHA, budget).calibrate(scores, **cal_kw)
    bd = cp.breakdown_budget(score=t, **test_kw)
    for i, value in enumerate(bd.tolist()):
        assert math.isfinite(value)
        sel = {
            k: (v[i : i + 1] if isinstance(v, torch.Tensor) else (v[0][i : i + 1], v[1][i : i + 1]))
            for k, v in test_kw.items()
        }
        below = DriftRobustConformal(ALPHA, _nudge(budget, value, up=False)).calibrate(
            scores, **cal_kw
        )
        above = DriftRobustConformal(ALPHA, _nudge(budget, value, up=True)).calibrate(
            scores, **cal_kw
        )
        assert float(below.thresholds(**sel)[0]) < t
        assert float(above.thresholds(**sel)[0]) >= t
    # A score already inside the zero-budget set has no breakdown.
    inside = cp.breakdown_budget(score=0.0, **test_kw)
    assert bool(torch.isnan(inside).all())


def test_breakdown_matches_known_values_unweighted() -> None:
    n = 2000
    scores = torch.randn(n, generator=_gen(0), dtype=torch.float64).abs()
    beta_max = n / (n + 1)
    tv = DriftRobustConformal(ALPHA, DriftBudget.tv(0.01)).calibrate(scores).breakdown_budget()
    assert float(tv[0]) == pytest.approx(beta_max - C)
    odds = (
        DriftRobustConformal(ALPHA, DriftBudget.odds_tilt(2.0)).calibrate(scores).breakdown_budget()
    )
    assert float(odds[0]) == pytest.approx(beta_max * ALPHA / (C * (1 - beta_max)))
    with pytest.raises(ValueError):
        DriftRobustConformal(ALPHA).calibrate(scores).breakdown_budget()


def test_breakdown_calibration_conditional() -> None:
    n, delta = 400, 0.05
    scores = torch.rand(n, generator=_gen(1), dtype=torch.float64)
    budget = DriftBudget.kl(0.01)
    cp = DriftRobustConformal(ALPHA, budget, calibration_conditional=delta).calibrate(scores)
    bd = float(cp.breakdown_budget()[0])
    assert bd == pytest.approx(budget.budget_for_level(delta ** (1 / n), C))
    lo = DriftRobustConformal(
        ALPHA, budget.with_value(bd * (1 - 1e-6)), calibration_conditional=delta
    )
    hi = DriftRobustConformal(
        ALPHA, budget.with_value(bd * (1 + 1e-6)), calibration_conditional=delta
    )
    assert math.isfinite(float(lo.calibrate(scores).threshold_))
    assert math.isinf(float(hi.calibrate(scores).threshold_))
    t = 0.99
    bd_t = float(cp.breakdown_budget(score=t)[0])
    lo = DriftRobustConformal(
        ALPHA, budget.with_value(bd_t * (1 - 1e-6)), calibration_conditional=delta
    )
    hi = DriftRobustConformal(
        ALPHA, budget.with_value(bd_t * (1 + 1e-6)), calibration_conditional=delta
    )
    assert float(lo.calibrate(scores).threshold_) < t <= float(hi.calibrate(scores).threshold_)


# ---------------------------------------------------------------------------
# CDF bands
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [DriftBudget.none(), *BUDGETS], ids=["none", *FAMILY_IDS])
@pytest.mark.parametrize(
    "name,scores,cal_kw,test_kw", _configs(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_cdf_band_inverts_to_the_threshold(budget, name, scores, cal_kw, test_kw) -> None:
    cp = DriftRobustConformal(ALPHA, budget).calibrate(scores, **cal_kw)
    thr = cp.thresholds(**test_kw)
    points = torch.sort(scores).values + budget.threshold_shift
    low, up = cp.cdf_band(points, **test_kw)
    low = low.reshape(-1, points.numel())
    up = up.reshape(-1, points.numel())
    assert bool((low <= up).all())
    assert bool((low[:, 1:] >= low[:, :-1]).all()) and bool((up[:, 1:] >= up[:, :-1]).all())
    for i in range(low.shape[0]):
        reached = torch.nonzero(low[i] >= C)
        expected = float(thr[i])
        if reached.numel() == 0:
            assert math.isinf(expected)
        else:
            assert float(points[reached[0, 0]]) == pytest.approx(expected, abs=1e-12)


def test_cdf_band_shapes_and_plain_envelopes() -> None:
    scores = torch.tensor([0.1, 0.4, 0.4, 0.9], dtype=torch.float64)
    cp = DriftRobustConformal(0.2).calibrate(scores)
    low, up = cp.cdf_band(torch.tensor([0.0, 0.4, 1.0], dtype=torch.float64))
    torch.testing.assert_close(low, torch.tensor([0.0, 3 / 5, 4 / 5], dtype=torch.float64))
    torch.testing.assert_close(up, torch.tensor([1 / 5, 4 / 5, 1.0], dtype=torch.float64))
    low, up = cp.cdf_band(torch.zeros(3, 2), test_weights=torch.ones(3))
    assert low.shape == (3, 2) and up.shape == (3, 2)
    with pytest.raises(ValueError):
        cp.cdf_band(torch.zeros(2, 2), test_weights=torch.ones(3))
    with pytest.raises(ValueError):
        cp.cdf_band(torch.zeros(1, 2, 2))


# ---------------------------------------------------------------------------
# Calibration-conditional option
# ---------------------------------------------------------------------------


def test_calibration_conditional_holds_with_probability() -> None:
    """Uniform scores: the coverage given the calibration set is the threshold itself."""
    n, delta, seeds = 200, 0.1, 1000
    budget = DriftBudget.none()
    good = 0
    marginal_good = 0
    for seed in range(seeds):
        s = torch.rand(n, generator=_gen(7000 + seed), dtype=torch.float64)
        thr = (
            DriftRobustConformal(ALPHA, budget, calibration_conditional=delta)
            .calibrate(s)
            .threshold_
        )
        good += int(float(thr) >= C)
        marginal_good += int(float(finite_sample_quantile(s, ALPHA)) >= C)
    frac = good / seeds
    sd = math.sqrt(delta * (1 - delta) / seeds)
    assert frac >= 1 - delta - 3 * sd
    assert marginal_good / seeds < frac


def test_calibration_conditional_rejects_weights() -> None:
    s = torch.rand(50, dtype=torch.float64)
    cp = DriftRobustConformal(ALPHA, calibration_conditional=0.1)
    with pytest.raises(ValueError):
        cp.calibrate(s, torch.ones(50))
    cp.calibrate(s)
    with pytest.raises(ValueError):
        cp.thresholds(torch.ones(3))


# ---------------------------------------------------------------------------
# Statement, intervals, diagnostics, inputs
# ---------------------------------------------------------------------------


def test_statement_records_assumptions_and_status() -> None:
    g = _gen(2)
    s = torch.rand(100, generator=g, dtype=torch.float64)
    w = torch.exp(torch.randn(100, generator=g, dtype=torch.float64))
    st = DriftRobustConformal(ALPHA, DriftBudget.kl(0.05)).calibrate(s).statement()
    assert isinstance(st, DriftStatement)
    assert st.weights == "none" and st.modulus_kind == "kl" and st.shift_budget == 0.05
    assert st.status == "valid if the assumptions hold" and st.guarantee == "marginal"
    assert st.source_level == pytest.approx(DriftBudget.kl(0.05).required_level(C))
    assert "Cauchois" in str(st)
    st = DriftRobustConformal(ALPHA).calibrate(s, w).statement()
    assert st.weights == "estimated" and any("Lei and Cand" in a for a in st.assumptions)
    st = DriftRobustConformal(ALPHA).calibrate(s, w, weights_known=True).statement()
    assert st.weights == "known"
    st = DriftRobustConformal(ALPHA).calibrate(s, weight_box=(w, 2 * w)).statement()
    assert st.weights == "bounded"
    st = DriftRobustConformal(ALPHA, DriftBudget.tv(0.2)).calibrate(s).statement()
    assert st.status == "vacuous" and math.isinf(st.threshold)
    st = DriftRobustConformal(ALPHA, calibration_conditional=0.05).calibrate(s).statement()
    assert st.guarantee == "calibration-conditional" and "probability" in str(st)


def test_interval_shapes_scale_and_infinite_thresholds() -> None:
    s = torch.rand(100, generator=_gen(3), dtype=torch.float64)
    cp = DriftRobustConformal(ALPHA, DriftBudget.kl(0.05)).calibrate(s)
    y = torch.zeros(4, 2, dtype=torch.float32)
    lo, hi = cp.interval(y, scale=torch.full((4, 2), 2.0))
    assert lo.dtype == torch.float32 and lo.shape == (4, 2)
    torch.testing.assert_close(
        hi, torch.full((4, 2), 2 * float(cp.threshold_), dtype=torch.float32)
    )
    lo, hi = cp.interval(torch.zeros(3), test_weights=torch.tensor([1.0, 2.0, 1e9]))
    assert math.isinf(float(hi[2])) and math.isfinite(float(hi[0]))
    vac = DriftRobustConformal(ALPHA, DriftBudget.tv(0.5)).calibrate(s)
    lo, hi = vac.interval(torch.zeros(2), scale=torch.zeros(2))
    assert bool(torch.isinf(hi).all()) and bool(torch.isinf(lo).all())
    with pytest.raises(ValueError):
        cp.interval(torch.zeros(2), test_weights=torch.ones(3))


def test_weight_diagnostics_and_input_validation() -> None:
    s = torch.rand(10, dtype=torch.float64)
    cp = DriftRobustConformal(ALPHA)
    with pytest.raises(RuntimeError):
        cp.thresholds()
    with pytest.raises(RuntimeError):
        cp.weight_diagnostics()
    assert cp.calibrate(s).weight_diagnostics()["effective_sample_size"] == 10.0
    d = cp.calibrate(s, weight_box=(torch.ones(10), 3 * torch.ones(10))).weight_diagnostics()
    assert d["max_bound_ratio"] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        cp.calibrate(s, torch.ones(10), weight_box=(torch.ones(10), torch.ones(10)))
    with pytest.raises(ValueError):
        cp.calibrate(s, weight_box=(2 * torch.ones(10), torch.ones(10)))
    with pytest.raises(ValueError):
        cp.calibrate(s, torch.ones(9))
    with pytest.raises(ValueError):
        cp.calibrate(s, -torch.ones(10))
    with pytest.raises(ValueError):
        cp.calibrate(s, box_failure_prob=0.1)
    with pytest.raises(ValueError):
        cp.calibrate(torch.empty(0))
    with pytest.raises(ValueError):
        cp.calibrate(torch.tensor([0.1, float("nan")]))
    cp.calibrate(s)
    with pytest.raises(ValueError):
        cp.thresholds(torch.ones(2), test_weight_box=(torch.ones(2), torch.ones(2)))
    with pytest.raises(ValueError):
        DriftRobustConformal(1.5)
    with pytest.raises(ValueError):
        DriftRobustConformal(ALPHA, calibration_conditional=1.0)


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["f32", "f64"])
def test_device_and_dtype_agree_with_cpu_float64(device: str, dtype: torch.dtype) -> None:
    g = _gen(9)
    s64 = torch.rand(200, generator=g, dtype=torch.float64)
    w64 = torch.exp(torch.randn(200, generator=g, dtype=torch.float64))
    tw64 = torch.exp(torch.randn(6, generator=g, dtype=torch.float64))
    for budget in BUDGETS:
        for kw, tkw in (
            ({}, {}),
            ({"weights": w64}, {"test_weights": tw64}),
            ({"weight_box": (0.8 * w64, 1.2 * w64)}, {"test_weight_box": (0.8 * tw64, 1.2 * tw64)}),
        ):
            ref = DriftRobustConformal(ALPHA, budget).calibrate(s64, **kw).thresholds(**tkw)

            def move(v):
                if isinstance(v, tuple):
                    return tuple(t.to(device=device, dtype=dtype) for t in v)
                return v.to(device=device, dtype=dtype)

            cp = DriftRobustConformal(ALPHA, budget).calibrate(
                s64.to(device=device, dtype=dtype), **{k: move(v) for k, v in kw.items()}
            )
            out = cp.thresholds(**{k: move(v) for k, v in tkw.items()})
            assert out.device.type == device and out.dtype == dtype
            tol = 1e-12 if dtype == torch.float64 else 1e-6
            torch.testing.assert_close(out.cpu().to(torch.float64), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("budget", [DriftBudget.none(), *BUDGETS], ids=["none", *FAMILY_IDS])
def test_calibration_conditional_band_inverts_to_the_threshold(budget: DriftBudget) -> None:
    scores = torch.randn(300, generator=_gen(12), dtype=torch.float64).abs()
    cp = DriftRobustConformal(ALPHA, budget, calibration_conditional=0.05).calibrate(scores)
    points = torch.sort(scores).values + budget.threshold_shift
    low, up = cp.cdf_band(points)
    assert bool((low <= up).all())
    reached = torch.nonzero(low >= C)
    if reached.numel() == 0:
        assert math.isinf(float(cp.threshold_))
    else:
        assert float(points[reached[0, 0]]) == pytest.approx(float(cp.threshold_), abs=1e-12)
