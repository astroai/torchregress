"""Prediction-powered population distributions: GREG, transport (AIPW) and diagonal PPI++."""

from __future__ import annotations

import math

import pytest
import torch

from torchregress.inference import (
    DistributionPPI,
    EstimatingEquationPPI,
    cross_fit_density_ratio,
)
from torchregress.utils import HistogramBasis

DT = torch.float64
EDGES = torch.linspace(-4.0, 6.0, 11, dtype=DT)
GRID = torch.linspace(-4.0, 6.0, 401, dtype=DT)


def _population(n, g, shift=0.0):
    x = torch.randn(n, generator=g, dtype=DT) + shift
    y = 1.0 + 0.8 * x + 0.4 * torch.randn(n, generator=g, dtype=DT)
    return x, y.clamp(-3.99, 5.99)


def _pred_masses(x, bias=0.0, sd=0.5):
    """Gaussian predictive masses on GRID (cell masses by CDF differences)."""
    mid = torch.cat([GRID[:1] - 1e9, 0.5 * (GRID[1:] + GRID[:-1]), GRID[-1:] + 1e9])
    mu = (1.0 + 0.8 * x + bias)[:, None]
    cdf = 0.5 * (1 + torch.erf((mid[None, :] - mu) / (sd * math.sqrt(2))))
    return cdf[:, 1:] - cdf[:, :-1]


def _truth(basis, g):
    _, y = _population(400_000, g)
    return basis.evaluate(y).mean(0)


def test_histogram_basis():
    h = HistogramBasis(torch.tensor([0.0, 1.0, 2.0], dtype=DT))
    out = h.evaluate(torch.tensor([-0.1, 0.0, 0.99, 1.0, 2.0, 2.1], dtype=DT))
    assert out.tolist() == [[0, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 0]]
    with pytest.raises(ValueError):
        HistogramBasis(torch.tensor([0.0, 0.0, 1.0]))


def test_lam_one_is_classical_ppi_formula():
    g = torch.Generator().manual_seed(0)
    basis = HistogramBasis(EDGES)
    xg, yg = _population(300, g)
    xu, _ = _population(5_000, g)
    mg = _pred_masses(xg, bias=0.3) @ basis.evaluate(GRID)
    mu = _pred_masses(xu, bias=0.3) @ basis.evaluate(GRID)
    est = DistributionPPI(basis, yg, mg, mu, lam=1.0).fit()
    manual = mu.mean(0) + (basis.evaluate(yg) - mg).mean(0)
    assert torch.allclose(est.theta, manual, atol=1e-10)
    assert float(est.theta.sum()) == pytest.approx(1.0, abs=1e-12)
    assert est.cov.shape == (10, 10)
    assert float(est.cov.sum()) == pytest.approx(0.0, abs=1e-12)


def test_auto_diag_picks_per_component_weights():
    g = torch.Generator().manual_seed(1)
    n, big_n = 400, 20_000
    y = torch.randn(n, 2, generator=g, dtype=DT)
    f = torch.stack(
        [
            y[:, 0] + 0.1 * torch.randn(n, generator=g, dtype=DT),
            torch.randn(n, generator=g, dtype=DT),
        ],
        1,
    )  # coord 1: useless prediction
    fu = torch.randn(big_n, 2, generator=g, dtype=DT)
    ee = EstimatingEquationPPI(lambda th, z: z - th, y, f, fu, lam="auto_diag")
    est = ee.fit(torch.zeros(2))
    assert isinstance(est.lam, torch.Tensor) and est.lam.shape == (2,)
    assert float(est.lam[0]) > 0.9 and float(est.lam[1]) < 0.2
    scalar = EstimatingEquationPPI(lambda th, z: z - th, y, f, fu, lam="auto").fit(torch.zeros(2))
    assert float(est.cov.trace()) <= float(scalar.cov.trace()) + 1e-12
    # fixed vector lam reproduces the coordinate-wise formula
    lam = torch.tensor([0.7, 0.2], dtype=DT)
    fixed = EstimatingEquationPPI(lambda th, z: z - th, y, f, fu, lam=lam).fit(torch.zeros(2))
    assert torch.allclose(fixed.theta, lam * fu.mean(0) + (y - lam * f).mean(0), atol=1e-10)
    reg = ee.region(
        est, torch.tensor([[0.0]], dtype=DT), interest=[0], critical="block_bootstrap", n_boot=99
    )
    assert reg.statistic.shape == (1,)


@pytest.mark.parametrize("lam", ["auto_diag", "auto", 0.5, 0.7, 1.0])
def test_a_bin_without_a_label_leaves_the_others_their_predictions(lam):
    """The gold rows give it a mass of 0 without a variance: no reason to use no prediction."""
    g = torch.Generator().manual_seed(3)
    basis = HistogramBasis(torch.linspace(0.0, 1.5, 7, dtype=DT))

    def predicted(y):  # 5% of the rows go to the fifth bin, and the sixth stays empty
        near = (y + 0.05 * torch.randn(len(y), generator=g, dtype=DT)).clamp(0.0, 0.99)
        wrong = torch.rand(len(y), generator=g, dtype=DT) < 0.05
        return basis.evaluate(torch.where(wrong, 1.1, near))

    y, unlabeled = (torch.rand(n, generator=g, dtype=DT) for n in (200, 20_000))
    pred, pred_u = predicted(y), predicted(unlabeled)
    est = DistributionPPI(basis, y, pred, pred_u, lam=lam).fit()
    labels = basis.evaluate(y)[:, :4]
    others = DistributionPPI(None, labels, pred[:, :4], pred_u[:, :4], lam=lam).fit()
    if lam == "auto_diag":  # one of the four takes what the powers of the others leave
        assert bool(((est.theta[:4] - others.theta).abs() < 0.3 * others.se).all())
    else:
        torch.testing.assert_close(est.theta[:4], others.theta)
        torch.testing.assert_close(est.se[:4], others.se)
        torch.testing.assert_close(est.variance_ratio[:4], others.variance_ratio)
    assert bool((est.variance_ratio[:4] < 0.6).all())
    # The predictions say how well the mass of that bin is known, which the labels cannot.
    assert abs(est.theta[4].item()) < 2 * est.se[4].item() and est.se[4].item() > 0.005
    assert est.variance_ratio[4].item() == math.inf
    if lam != "auto_diag":  # with one power for all, the masses add to one without the empty bin
        assert est.se[5].item() == 0.0 and est.variance_ratio[5].item() == 1.0


def test_a_histogram_takes_a_power_for_each_bin():
    """One bin is what the others leave: the one with the most labels, or with NaN for a power."""
    g = torch.Generator().manual_seed(4)
    shares = torch.tensor([0.2, 0.5, 0.3], dtype=DT)
    y, pred, pred_u = (
        torch.eye(3, dtype=DT)[torch.multinomial(shares, n, replacement=True, generator=g)]
        for n in (100, 100, 1000)
    )

    def fit(lam, weights=None):
        ppi = DistributionPPI(
            None, y, pred, pred_u, labeled_weights=weights, lam=lam, sum_to_one=True
        )
        return ppi, ppi.fit()

    powers = [0.9, 0.4, 0.1]
    ppi, est = fit(powers)
    lam = torch.tensor(powers, dtype=DT)
    want = lam * pred_u.mean(0) + (y - lam * pred).mean(0)
    want[1] = 1 - want[0] - want[2]
    torch.testing.assert_close(est.theta, want)
    lam[1] = math.nan
    torch.testing.assert_close(est.ppi.lam, lam, equal_nan=True)
    region = ppi.region(est, est.theta[:1], interest=[0], n_boot=19)
    assert bool(region.contains) and region.lam.isnan().tolist() == [False, True, False]
    # So the powers of one fit are those of another, where another bin is the largest.
    weights = 1 + 9 * y[:, 2]
    assert fit("auto", weights)[0].left_out == 2
    assert fit(est.ppi.lam, weights)[0].left_out == 1
    with pytest.raises(ValueError, match="one per feature"):
        fit([0.9, 0.1])


@pytest.mark.parametrize("lam", ["auto_diag", "auto"])
def test_a_rare_bin_may_be_the_last(lam):
    """The bins add up to one, so that one of them takes what the others leave. If a rare one did,
    it would have five times the squared error of the labels alone here."""
    shares = torch.tensor([0.5, 0.3, 0.15, 0.04, 0.01], dtype=DT)
    errors = torch.zeros(2, dtype=DT)
    for seed in range(12):
        g = torch.Generator().manual_seed(seed)

        def rows(n, g=g):
            label = torch.multinomial(shares, n, replacement=True, generator=g)
            wrong = torch.rand(n, generator=g) < 0.5
            guess = torch.where(wrong, torch.randint(0, 5, (n,), generator=g), label)
            return torch.eye(5, dtype=DT)[label], torch.eye(5, dtype=DT)[guess]

        (y, pred), (_, pred_u) = rows(200), rows(5000)
        est, flipped = (
            DistributionPPI(
                None,
                *(t.flip(1) if flip else t for t in (y, pred, pred_u)),
                lam=lam,
                sum_to_one=True,
            ).fit()
            for flip in (False, True)
        )
        torch.testing.assert_close(est.theta, flipped.theta.flip(0), rtol=0.0, atol=1e-9)
        torch.testing.assert_close(est.se, flipped.se.flip(0), rtol=1e-6, atol=0.0)
        errors += torch.stack([est.theta - shares, y.mean(0) - shares])[:, -1].square()
    assert float(errors[0] / errors[1]) < 1.5


def test_design_based_greg_is_unbiased_under_informative_sampling():
    g = torch.Generator().manual_seed(2)
    basis = HistogramBasis(EDGES)
    truth = _truth(basis, g)
    errs_w, errs_naive = [], []
    for _ in range(20):
        x, y = _population(20_000, g)
        pi = torch.sigmoid(1.5 * x - 3.0)  # bright (large x) objects over-targeted
        take = torch.rand(x.numel(), generator=g, dtype=DT) < pi
        m = _pred_masses(x, bias=0.4) @ basis.evaluate(GRID)  # biased model
        w = DistributionPPI(basis, y[take], m[take], m, labeled_weights=1 / pi[take]).fit()
        naive = basis.evaluate(y[take]).mean(0)
        errs_w.append(w.theta - truth)
        errs_naive.append(naive - truth)
    bias_w = torch.stack(errs_w).mean(0).abs().max()
    bias_naive = torch.stack(errs_naive).mean(0).abs().max()
    assert float(bias_w) < 0.01 < float(bias_naive)


def test_transport_aipw_with_cross_fit_density_ratio():
    g = torch.Generator().manual_seed(3)
    basis = HistogramBasis(EDGES)
    truth = _truth(basis, g)
    xt, _ = _population(30_000, g)
    xg, yg = _population(1_500, g, shift=0.8)  # gold is covariate-shifted
    folds_g = torch.arange(xg.numel()) % 5
    folds_t = torch.arange(xt.numel()) % 5
    r = cross_fit_density_ratio(xg, xt, folds_g, folds_t)
    true_r = torch.exp(-0.5 * xg**2 + 0.5 * (xg - 0.8) ** 2)
    assert float(torch.corrcoef(torch.stack([r.log(), true_r.log()]))[0, 1]) > 0.99
    m_t = _pred_masses(xt, bias=0.4) @ basis.evaluate(GRID)
    m_g = _pred_masses(xg, bias=0.4) @ basis.evaluate(GRID)
    est = DistributionPPI(basis, yg, m_g, m_t, labeled_weights=r).fit()
    stack_err = (m_t.mean(0) - truth).abs().max()
    err = (est.theta - truth).abs().max()
    assert float(err) < 0.5 * float(stack_err)
    keep = est.gold_support >= 10
    assert not bool(keep.all())  # the shifted gold misses the low tail
    z = ((est.theta - truth)[keep] / est.se[keep]).abs()
    assert float(z.max()) < 4.5
    gold = DistributionPPI(basis, yg, m_g, m_t, labeled_weights=r, lam=0.0).fit()
    with pytest.raises(ValueError, match="degenerate"):
        gold.constrained("simplex")  # nothing says how well the masses of the empty bins are known
    euclidean = gold.constrained("simplex", metric="euclidean")
    for simplex in (est.constrained("simplex"), euclidean):
        assert float(simplex.sum()) == pytest.approx(1.0, abs=1e-10) and bool((simplex >= 0).all())


def test_only_the_whole_prediction_repairs_a_wrong_ratio():
    g = torch.Generator().manual_seed(6)
    xt, _ = _population(5_000, g)
    xg, yg = _population(5_000, g, shift=0.8)  # shifted gold rows, all with weight 1
    m_t, m_g = 1.0 + 0.8 * xt, 1.0 + 0.8 * xg  # and the right prediction
    whole = DistributionPPI(lambda y: y, yg, m_g, m_t, lam=1.0).fit()
    tuned = DistributionPPI(lambda y: y, yg, m_g, m_t).fit()
    assert float(whole.theta) == pytest.approx(1.0, abs=0.05)
    assert float(tuned.theta) > 1.2
    left = (1 - tuned.ppi.lam) * (m_g.mean() - m_t.mean())
    assert torch.allclose(tuned.theta - whole.theta, left)


def test_region_and_mean_functional():
    g = torch.Generator().manual_seed(4)
    xg, yg = _population(500, g)
    xu, _ = _population(10_000, g)
    mean_pred_g = (1.0 + 0.8 * xg + 0.2).unsqueeze(-1)
    mean_pred_u = (1.0 + 0.8 * xu + 0.2).unsqueeze(-1)
    ppi = DistributionPPI(lambda y: y, yg, mean_pred_g, mean_pred_u, lam="auto")
    est = ppi.fit()
    reg = ppi.region(est, torch.tensor([[1.0], [3.0]], dtype=DT), interest=[0], critical="chi2")
    assert bool(reg.contains[0]) and not bool(reg.contains[1])


def test_cdf_features_give_a_monotone_summary():
    g = torch.Generator().manual_seed(5)
    knots = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0], dtype=DT)

    def basis(y):  # any callable works as features: here the CDF at the knots
        return (y[:, None] <= knots).to(DT)

    xg, yg = _population(200, g)
    xu, _ = _population(5_000, g)
    ppi = DistributionPPI(
        basis,
        yg,
        _pred_masses(xg) @ basis(GRID),
        _pred_masses(xu) @ basis(GRID),
    )
    est = ppi.fit()
    mono = est.constrained("monotone")
    assert bool((mono[1:] >= mono[:-1] - 1e-12).all())


def test_fail_closed():
    basis = HistogramBasis(torch.tensor([0.0, 1.0, 2.0], dtype=DT))
    pred = torch.full((4, 2), 0.5, dtype=DT)
    with pytest.raises(ValueError, match="sum to one"):
        DistributionPPI(basis, torch.tensor([0.5, 1.5, 0.2, 3.0], dtype=DT), pred, pred)
    with pytest.raises(ValueError, match="2 unlabeled rows"):
        DistributionPPI(basis, torch.tensor([0.5, 1.5, 0.2, 1.0], dtype=DT), pred, pred[:0])
    xg = torch.tensor([0.0, 0.1, 0.2, 0.3], dtype=DT)
    xt = torch.tensor([5.0, 5.1, 5.2, 5.3], dtype=DT)  # separable
    folds = torch.tensor([0, 1, 0, 1])
    with pytest.raises(RuntimeError, match="separated"):
        cross_fit_density_ratio(xg, xt, folds, folds, l2=0.0)
