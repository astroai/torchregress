"""Ranks and correlations of joint predictions: quiet when right, loud on the error they target."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor
from torch.distributions import MultivariateNormal

from torchregress.distributions import Empirical
from torchregress.metrics import (
    dependence_error,
    multivariate_ranks,
    rank_pvalues,
    reduced_chi2,
)

F64 = torch.float64
D, N, S = 4, 600, 59
COV = torch.full((D, D), 0.5, dtype=F64) + 0.5 * torch.eye(D, dtype=F64)
KEYS = ("location", "scale", "dependence", "energy", "average_rank", "band_depth")


def _problem() -> tuple[Tensor, dict[str, MultivariateNormal]]:
    """Targets from ``N(mu_i, COV)``, the right prediction and three wrong ones."""
    torch.manual_seed(0)
    mu = torch.randn(N, D, dtype=F64)
    right = MultivariateNormal(mu, COV)
    return right.sample(), {
        "right": right,
        "location": MultivariateNormal(mu + 0.3, COV),
        "scale": MultivariateNormal(mu, 0.64 * COV),
        "dependence": MultivariateNormal(mu, torch.eye(D, dtype=F64)),
    }


def test_ranks_by_hand() -> None:
    # One row, two targets, three draws: the pooled members are standardised together.
    y = torch.tensor([[0.0, 3.0]], dtype=F64)
    draws = torch.tensor([[[1.0, 1.0]], [[2.0, 0.0]], [[5.0, 2.0]]], dtype=F64)
    pool = torch.cat([y.unsqueeze(0), draws])[:, 0]
    z = (pool - pool.mean(0)) / pool.std(0)
    ranks = multivariate_ranks(Empirical(draws, event_dims=1), y)
    assert tuple(ranks) == KEYS and all(r.shape == (1,) for r in ranks.values())
    expected = {
        "location": z.mean(1),
        "scale": z.var(1, correction=0),
        "dependence": z[:, 0] * z[:, 1],
        "energy": torch.cdist(z, z).sum(1),
    }
    for key, prerank in expected.items():
        assert int(ranks[key]) == int((prerank[1:] < prerank[0]).sum()), key


def test_each_rank_finds_its_error() -> None:
    y, preds = _problem()
    p = {}
    for name, pred in preds.items():
        ranks = multivariate_ranks(pred, y, n_samples=S)
        assert all(int(r.min()) >= 0 and int(r.max()) <= S for r in ranks.values())
        p[name] = {key: float(rank_pvalues(r, S)) for key, r in ranks.items()}
    assert min(p["right"].values()) > 0.01 / len(KEYS), p["right"]
    for name in ("location", "scale", "dependence"):
        assert p[name][name] < 1e-6, p[name]
    # A shift common to all the targets leaves the spread of a member as it is.
    assert p["location"]["scale"] > 1e-3
    assert min(p["scale"], key=p["scale"].get) == "scale"


def test_the_correlation_of_the_residuals_shows_a_wrong_dependence() -> None:
    y, preds = _problem()
    noise = 4 * math.sqrt(D * (D - 1)) * 0.75 / math.sqrt(N)  # of the empirical correlations
    for name, pred in preds.items():
        frobenius = float(dependence_error(pred, y)["frobenius"])
        assert (frobenius < noise) == (name != "dependence"), (name, frobenius)
    found = dependence_error(preds["dependence"], y)
    torch.testing.assert_close(found["predicted"], torch.eye(D, dtype=F64))
    torch.testing.assert_close(found["empirical"], COV, atol=0.15, rtol=0)
    # From draws: the covariance of the draws.
    drawn = dependence_error(Empirical(preds["right"].sample((400,)), event_dims=1), y)
    torch.testing.assert_close(drawn["predicted"], COV, atol=0.01, rtol=0)


def test_arrays_and_errors() -> None:
    y, preds = _problem()
    draws = Empirical(preds["right"].sample((S,)), event_dims=1)
    for key, ranks in multivariate_ranks(draws, y.numpy()).items():
        assert torch.equal(ranks, multivariate_ranks(draws, y)[key])
    one = Empirical(torch.randn(10, 5, 1), event_dims=1)
    with pytest.raises(ValueError, match="use sbc_ranks for one"):
        multivariate_ranks(one, torch.randn(5, 1))
    with pytest.raises(ValueError, match="vector event"):
        dependence_error(Empirical(torch.randn(10, 5)), torch.randn(5))


def test_reduced_chi2_counts_the_observed_targets() -> None:
    """The mean of the squared errors in units of the covariance of what a row has, for weights
    of the rows in any of their shapes."""
    y, preds = _problem()
    y, pred = y[:40], MultivariateNormal(preds["right"].mean[:40], COV)
    seen, w = torch.rand(40, D, dtype=F64) > 0.4, 0.1 + torch.rand(40, dtype=F64)
    chi2 = torch.zeros(40, dtype=F64)
    for i, s in enumerate(seen):
        if s.any():
            r = (y - pred.mean)[i, s]
            chi2[i] = r @ torch.linalg.solve(COV[s][:, s], r)
    want = (w * chi2).sum() / (w * seen.sum(1)).sum()
    gaps = torch.where(seen, y, torch.nan)
    for weights in (w, w[:, None], w[:, None].expand(40, D)):
        got = reduced_chi2(pred, gaps, mask=seen, weights=weights)
        assert torch.isclose(got, want, rtol=1e-12)
    total = reduced_chi2(pred, gaps, mask=seen, reduction="sum")
    assert torch.isclose(total, chi2.sum(), rtol=1e-12)
