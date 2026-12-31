"""PPI with gold labels selected on the label: weights, sharp bounds, bootstrap band."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from torchregress.experimental.ppi_selection import (
    SelectionSensitivity,
    gold_weight_box,
    hajek_bounds,
    ppi_selection_bounds,
    selection_gold_weights,
)
from torchregress.inference import DistributionPPI
from torchregress.utils import HistogramBasis

DT = torch.float64
EDGES = torch.linspace(-3.0, 5.0, 9, dtype=DT)


def _population(n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(n, generator=g, dtype=DT)
    y = 1.0 + 0.8 * x + 0.5 * torch.randn(n, generator=g, dtype=DT)
    return x, y.clamp(-2.99, 4.99)


def _pred(basis: HistogramBasis, x: torch.Tensor, shift: float = 0.0) -> torch.Tensor:
    return basis.evaluate((1.0 + 0.8 * x + shift).clamp(-2.99, 4.99)).to(DT)


def _select(
    x: torch.Tensor, y: torch.Tensor, slope_y: float, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Labelling probability that falls with y (MNAR), and the realised gold mask."""
    pi = torch.sigmoid(-1.0 + 0.3 * x + slope_y * (y - 1.0))
    return pi, torch.rand(x.shape, generator=g, dtype=DT) < pi


def _brute(r: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> tuple[float, float]:
    best_lo, best_hi = math.inf, -math.inf
    for pick in itertools.product((0, 1), repeat=r.numel()):
        w = torch.where(torch.tensor(pick, dtype=torch.bool), hi, lo)
        if float(w.sum()) <= 0:
            continue
        v = float((w * r).sum() / w.sum())
        best_lo, best_hi = min(best_lo, v), max(best_hi, v)
    return best_lo, best_hi


def test_hajek_bounds_match_brute_force():
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        n = 7
        r = torch.randn(n, 3, generator=g, dtype=DT)
        lo = torch.rand(n, generator=g, dtype=DT)
        hi = lo + 3 * torch.rand(n, generator=g, dtype=DT)
        low, up = hajek_bounds(r, lo, hi)
        for c in range(3):
            b_lo, b_hi = _brute(r[:, c], lo, hi)
            assert float(low[c]) == pytest.approx(b_lo, abs=1e-12)
            assert float(up[c]) == pytest.approx(b_hi, abs=1e-12)
    # zero lower weights are allowed (a row may drop out entirely)
    r = torch.tensor([3.0, -1.0, 0.5], dtype=DT)
    low, up = hajek_bounds(r, torch.zeros(3, dtype=DT), torch.ones(3, dtype=DT))
    assert float(up) == pytest.approx(3.0) and float(low) == pytest.approx(-1.0)


def test_inverse_selection_weights_remove_mnar_bias():
    """Gold rows chosen with probability falling in y: unweighted PPI is biased, 1/pi is not."""
    g = torch.Generator().manual_seed(0)
    basis = HistogramBasis(EDGES)
    _, y_big = _population(400_000, g)
    truth = basis.evaluate(y_big).mean(0)
    naive_err, weighted_err = [], []
    reps = 20
    for _ in range(reps):
        x, y = _population(20_000, g)
        pi, gold = _select(x, y, -1.2, g)
        # a deliberately biased predictor: the rectifier must do the work
        pred = _pred(basis, x, 0.3)
        h_gold = basis.evaluate(y[gold])
        naive = DistributionPPI(None, h_gold, pred[gold], pred, sum_to_one=True).fit()
        w = selection_gold_weights(pi[gold])
        weighted = DistributionPPI(
            None, h_gold, pred[gold], pred, labeled_weights=w, sum_to_one=True
        ).fit()
        naive_err.append(naive.theta - truth)
        weighted_err.append(weighted.theta - truth)
    naive, weighted = torch.stack(naive_err), torch.stack(weighted_err)
    mcse = (weighted.std(0) / reps**0.5).clamp_min(1e-4)
    assert float(naive.mean(0).abs().max()) > 0.05
    assert float((weighted.mean(0).abs() / mcse).max()) < 4.0


def test_gamma_one_recovers_the_nominal_estimate():
    g = torch.Generator().manual_seed(2)
    basis = HistogramBasis(EDGES)
    x, y = _population(8_000, g)
    pi, gold = _select(x, y, -0.8, g)
    pred = _pred(basis, x)
    w = selection_gold_weights(pi[gold])
    ppi = DistributionPPI(basis, y[gold], pred[gold], pred, labeled_weights=w)
    est = ppi.fit()
    box = gold_weight_box(pi[gold], 1.0)
    assert torch.allclose(box[0], w) and torch.allclose(box[1], w)
    sens = ppi_selection_bounds(ppi, est, box, n_boot=0)
    assert torch.allclose(sens.estimate, est.theta, atol=1e-10)
    assert torch.allclose(sens.lower, est.theta, atol=1e-10)
    assert torch.allclose(sens.upper, est.theta, atol=1e-10)
    assert sens.n_degenerate == 0 and sens.n_boot == 0


def test_bounds_contain_the_oracle_and_the_band_covers_truth():
    """Nominal pi ignores y; the true pi tilts the odds by at most gamma."""
    g = torch.Generator().manual_seed(3)
    basis = HistogramBasis(EDGES)
    _, y_big = _population(400_000, g)
    truth = basis.evaluate(y_big).mean(0)
    x, y = _population(20_000, g)
    gamma = 2.0
    tilt = math.log(gamma) * torch.tanh(y - 1.0)  # |log odds ratio| < log gamma
    pi0 = torch.sigmoid(-1.0 + 0.3 * x)
    pi_true = torch.sigmoid(-1.0 + 0.3 * x - tilt)
    gold = torch.rand(x.shape, generator=g, dtype=DT) < pi_true
    pred = _pred(basis, x)
    blocks = torch.arange(x.numel()) % 200
    ppi = DistributionPPI(
        basis,
        y[gold],
        pred[gold],
        pred,
        labeled_weights=selection_gold_weights(pi0[gold]),
        labeled_blocks=blocks[gold],
        unlabeled_blocks=blocks,
    )
    est = ppi.fit()
    sens = ppi_selection_bounds(ppi, est, gold_weight_box(pi0[gold], gamma), n_boot=199)
    assert isinstance(sens, SelectionSensitivity)
    oracle = DistributionPPI(
        basis,
        y[gold],
        pred[gold],
        pred,
        labeled_weights=selection_gold_weights(pi_true[gold]),
        lam=est.ppi.lam,
    ).fit()
    # the oracle weights lie in the box, so its estimate (same lambda) lies in the range
    assert bool((oracle.theta >= sens.lower - 1e-10).all())
    assert bool((oracle.theta <= sens.upper + 1e-10).all())
    assert bool((sens.ci_lower <= sens.lower).all() and (sens.upper <= sens.ci_upper).all())
    assert bool(((truth >= sens.ci_lower) & (truth <= sens.ci_upper)).all())
    # ignoring the tilt leaves a bias that the nominal interval does not cover somewhere
    z = (est.theta - truth).abs() / est.se.clamp_min(1e-12)
    assert float(z.max()) > 2.0
    assert 0 < sens.effective_gold_size <= int(gold.sum())


def test_scalar_mean_and_implied_coordinate_consistency():
    g = torch.Generator().manual_seed(4)
    x, y = _population(5_000, g)
    pi, gold = _select(x, y, -0.5, g)
    pred = 1.0 + 0.8 * x
    w = selection_gold_weights(pi[gold])
    ppi = DistributionPPI(lambda t: t, y[gold], pred[gold], pred, labeled_weights=w, lam="auto")
    est = ppi.fit()
    sens = ppi_selection_bounds(ppi, est, gold_weight_box(pi[gold], 1.5), n_boot=99, seed=1)
    assert sens.estimate.shape == (1,)
    assert float(sens.lower[0]) < float(est.theta[0]) < float(sens.upper[0])
    # histogram: the implied mass is bounded too, and masses stay consistent at gamma 1
    basis = HistogramBasis(EDGES)
    hpred = _pred(basis, x)
    hp = DistributionPPI(basis, y[gold], hpred[gold], hpred, labeled_weights=w)
    he = hp.fit()
    s1 = ppi_selection_bounds(hp, he, gold_weight_box(pi[gold], 1.0), n_boot=0)
    assert torch.allclose(s1.estimate, he.theta, atol=1e-10)
    assert float(s1.estimate.sum()) == pytest.approx(1.0)
    assert s1.lam.isnan().nonzero().item() == hp.left_out


def test_validation():
    with pytest.raises(ValueError, match="selection_probability"):
        selection_gold_weights(torch.tensor([0.5, 0.0]))
    with pytest.raises(ValueError, match="selection_probability"):
        selection_gold_weights(torch.tensor([1.2]))
    w = selection_gold_weights(torch.tensor([0.01, 0.5]), min_probability=0.1)
    assert w.tolist() == pytest.approx([10.0, 2.0])
    with pytest.raises(ValueError, match="analysis_weights"):
        selection_gold_weights(torch.tensor([0.5]), torch.tensor([1.0, 2.0]))
    with pytest.raises(ValueError, match="gamma"):
        gold_weight_box(torch.tensor([0.5]), 0.5)
    with pytest.raises(ValueError, match="lower <= upper"):
        hajek_bounds(torch.zeros(2), torch.tensor([1.0, 2.0]), torch.tensor([0.5, 3.0]))
    g = torch.Generator().manual_seed(5)
    x, y = _population(500, g)
    ppi = DistributionPPI(lambda t: t, y[:50], x[:50], x)
    est = ppi.fit()
    with pytest.raises(ValueError, match="alpha"):
        ppi_selection_bounds(ppi, est, (torch.ones(50), torch.ones(50)), alpha=1.0)
    with pytest.raises(ValueError, match="50 entries"):
        ppi_selection_bounds(ppi, est, (torch.ones(49), torch.ones(49)))
