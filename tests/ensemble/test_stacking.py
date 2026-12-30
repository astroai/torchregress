"""``stacking_weights``: linear-pool weights from a held-out log score or CRPS."""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

import torchregress.metrics as M
from torchregress.distributions import mixture
from torchregress.ensemble import stacking_weights
from torchregress.ensemble.stacking import _crps_terms_draws, _crps_terms_normal

F64 = torch.float64


def _pool_sample(n: int = 4000, share: float = 0.3, seed: int = 0) -> torch.Tensor:
    """``n`` draws of ``(1 - share) N(0, 1) + share N(3, 1)``."""
    g = torch.Generator().manual_seed(seed)
    second = torch.rand(n, generator=g, dtype=F64) < share
    return torch.randn(n, generator=g, dtype=F64) + 3.0 * second


def _two_normals() -> D.Normal:
    return D.Normal(torch.tensor([[0.0], [3.0]], dtype=F64), torch.ones(2, 1, dtype=F64))


@pytest.mark.parametrize("score", ["log", "crps"])
def test_recovers_the_mixture_weights(score: str) -> None:
    y = _pool_sample()
    stacked = stacking_weights(_two_normals(), y, dim=0, score=score)
    listed = stacking_weights([D.Normal(0.0, 1.0), D.Normal(3.0, 1.0)], y.float(), score=score)
    assert stacked.dtype == F64 and listed.dtype == torch.float32
    torch.testing.assert_close(stacked.sum(), torch.tensor(1.0, dtype=F64))
    torch.testing.assert_close(stacked, torch.tensor([0.7, 0.3], dtype=F64), atol=0.03, rtol=0)
    torch.testing.assert_close(listed.double(), stacked, atol=1e-4, rtol=0)


def test_crps_weights_minimise_the_pooled_crps() -> None:
    y = _pool_sample(n=600, seed=3)
    members = D.Normal(
        torch.tensor([[-0.5], [1.0], [3.2]], dtype=F64),
        torch.tensor([[1.0], [2.0], [0.8]], dtype=F64),
    )
    w = stacking_weights(members, y, dim=0, score="crps")

    def pooled_crps(weights: torch.Tensor) -> float:
        return float(M.crps(mixture(members, logits=weights.log(), dim=0), y))

    torch.manual_seed(0)
    others = torch.distributions.Dirichlet(torch.ones(3, dtype=F64)).sample((50,))
    others = torch.cat([others, torch.eye(3, dtype=F64)])
    assert pooled_crps(w) <= min(pooled_crps(o) for o in others) + 1e-12


def test_pooled_crps_quadratic_matches_the_metric() -> None:
    y = _pool_sample(n=300, seed=4)
    loc = torch.tensor([[-0.5], [1.0], [3.2]], dtype=F64).expand(3, 300)
    scale = torch.tensor([[1.0], [2.0], [0.8]], dtype=F64).expand(3, 300)
    a, b = _crps_terms_normal(loc, scale, y)
    for w in (torch.tensor([0.2, 0.5, 0.3], dtype=F64), torch.tensor([1.0, 0.0, 0.0], dtype=F64)):
        pool = mixture(D.Normal(loc, scale), logits=w.log(), dim=0)
        torch.testing.assert_close(w @ a - 0.5 * w @ b @ w, M.crps(pool, y))


def test_draw_terms_are_the_empirical_pool_and_match_closed_forms() -> None:
    g = torch.Generator().manual_seed(1)
    x = torch.randn(5, 3, 7, generator=g, dtype=F64)
    y = torch.randn(5, generator=g, dtype=F64)
    a, b = _crps_terms_draws(x, y)
    brute = (x.unsqueeze(2).unsqueeze(-1) - x.unsqueeze(1).unsqueeze(-2)).abs().mean(dim=(0, 3, 4))
    torch.testing.assert_close(b, brute)
    torch.testing.assert_close(a, (x - y[:, None, None]).abs().mean(dim=(0, 2)))

    loc = torch.tensor([0.0, 1.0, 3.0], dtype=F64)[:, None].expand(3, 400)
    scale = torch.tensor([1.0, 0.5, 2.0], dtype=F64)[:, None].expand(3, 400)
    y = torch.randn(400, generator=g, dtype=F64)
    draws = D.Normal(loc, scale).sample((2000,)).permute(2, 1, 0)  # [N, K, S]
    a_mc, b_mc = _crps_terms_draws(draws, y)
    a_cf, b_cf = _crps_terms_normal(loc, scale, y)
    torch.testing.assert_close(a_mc, a_cf, rtol=0.01, atol=0.0)
    torch.testing.assert_close(b_mc, b_cf, rtol=0.01, atol=0.0)


@pytest.mark.parametrize("score", ["log", "crps"])
def test_a_useless_member_gets_no_weight(score: str) -> None:
    y = _pool_sample(n=3000, seed=5)
    members = [
        D.Normal(torch.tensor(loc, dtype=F64), torch.tensor(scale, dtype=F64))
        for loc, scale in ((0.0, 1.0), (3.0, 1.0), (-8.0, 0.5))
    ]
    w = stacking_weights(members, y, score=score)
    assert float(w[2]) < 1e-3
    torch.testing.assert_close(w[:2].sum(), torch.tensor(1.0, dtype=F64), atol=1e-3, rtol=0)


@pytest.mark.parametrize("score", ["log", "crps"])
def test_duplicated_members_split_their_weight(score: str) -> None:
    y = _pool_sample(n=3000, seed=6)
    members = [
        D.Normal(torch.tensor(loc, dtype=F64), torch.tensor(1.0, dtype=F64))
        for loc in (0.0, 0.0, 3.0)
    ]
    w = stacking_weights(members, y, score=score)
    torch.testing.assert_close(w[0], w[1], atol=1e-6, rtol=0)
    torch.testing.assert_close(w[0] + w[1], torch.tensor(0.7, dtype=F64), atol=0.03, rtol=0)


def test_draws_for_other_families_and_member_axis_placement() -> None:
    y = _pool_sample(n=1500, seed=7)
    torch.manual_seed(0)
    mixed = [
        D.Laplace(torch.tensor(0.0, dtype=F64), 0.8),
        D.StudentT(5.0, torch.tensor(3.0, dtype=F64), 1.0),
    ]
    w = stacking_weights(mixed, y, score="crps", n_samples=500)
    torch.testing.assert_close(w, torch.tensor([0.7, 0.3], dtype=F64), atol=0.05, rtol=0)

    # Members on axis 1 of a [rows, K] batch give the same weights as on axis 0.
    rows_first = D.Normal(
        torch.tensor([0.0, 3.0], dtype=F64).expand(1500, 2), torch.ones(1500, 2, dtype=F64)
    )
    torch.testing.assert_close(
        stacking_weights(rows_first, y, dim=1), stacking_weights(_two_normals(), y, dim=0)
    )
    # A member batch of [K] alone broadcasts over every row.
    per_member = D.Normal(torch.tensor([0.0, 3.0], dtype=F64), torch.ones(2, dtype=F64))
    torch.testing.assert_close(
        stacking_weights(per_member, y, dim=0, score="crps"),
        stacking_weights(_two_normals(), y, dim=0, score="crps"),
    )


@pytest.mark.parametrize("score", ["log", "crps"])
def test_members_and_targets_of_one_target_in_any_layout(score: str) -> None:
    y = _pool_sample(n=500, seed=9)
    loc, one = torch.zeros(500, dtype=F64), torch.ones(500, dtype=F64)
    a, b = D.Normal(loc, one), D.Normal(loc + 3.0, one)
    column = D.Normal(b.loc.unsqueeze(1), 1.0)
    expected = stacking_weights([a, b], y, score=score)
    for members in ([a, column], [column, a], [a, D.Independent(column, 1)]):
        for target in (y, y.unsqueeze(1)):
            w = stacking_weights(members, target, score=score)
            torch.testing.assert_close(w if members[0] is a else w.flip(0), expected)


def test_vector_events_sum_the_component_crps() -> None:
    y = _pool_sample(n=1000, seed=8)
    targets = torch.stack([y, 2.0 * y], -1)  # [N, 2]
    loc = torch.tensor([[[0.0, 0.0]], [[3.0, 6.0]]], dtype=F64)  # [K, 1, 2]
    scale = torch.tensor([[[1.0, 2.0]], [[1.0, 2.0]]], dtype=F64)
    joint = D.Independent(D.Normal(loc, scale), 1)
    w = stacking_weights(joint, targets, dim=0, score="crps")
    torch.testing.assert_close(w, torch.tensor([0.7, 0.3], dtype=F64), atol=0.03, rtol=0)
    mvn = D.MultivariateNormal(loc, scale_tril=torch.diag_embed(scale).to(dtype=F64))
    torch.manual_seed(0)
    w_draws = stacking_weights(mvn, targets, dim=0, score="crps", n_samples=400)
    torch.testing.assert_close(w_draws, w, atol=0.03, rtol=0)
    assert stacking_weights(mvn, targets, dim=0).shape == (2,)


def test_one_member_and_errors() -> None:
    y = _pool_sample(n=50)
    assert stacking_weights([D.Normal(0.0, 1.0)], y.float()).tolist() == [1.0]
    with pytest.raises(ValueError, match="score"):
        stacking_weights(_two_normals(), y, dim=0, score="energy")
    with pytest.raises(ValueError, match="dim="):
        stacking_weights(_two_normals(), y)
    with pytest.raises(ValueError, match="dim="):
        stacking_weights([D.Normal(0.0, 1.0)], y, dim=0)
    with pytest.raises(ValueError, match="event shape"):
        stacking_weights(
            [
                D.Normal(0.0, 1.0),
                D.MultivariateNormal(torch.zeros(2), torch.eye(2, dtype=torch.float32)),
            ],
            y,
        )
    with pytest.raises(ValueError, match="rows of y"):
        stacking_weights(D.Normal(torch.zeros(2, 7), torch.ones(2, 7)), y, dim=0)
    with pytest.raises(ValueError, match="rows of y"):
        stacking_weights(D.Normal(torch.zeros(2, 50, 3), 1.0), y, dim=0)
    with pytest.raises(ValueError, match="event shape"):
        stacking_weights([D.MultivariateNormal(torch.zeros(50, 3), torch.eye(3))], y)
    with pytest.raises(ValueError, match="zero density"):
        stacking_weights([D.Uniform(-1.0, 1.0), D.Uniform(5.0, 6.0)], torch.tensor([0.0, 3.0]))
    with pytest.raises(ValueError, match="n_samples"):
        stacking_weights([D.Laplace(0.0, 1.0)], y, score="crps", n_samples=0)
