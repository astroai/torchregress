"""``cdf(dist, x)``, ``quantile(dist, q)`` and ``interval(dist, alpha=)`` of any distribution.

Closed-form quantiles against scipy, solved ones against scipy or the CDF they invert,
gradients of solved quantiles against finite differences, per-target intervals of
vector events from their marginals, and the calibrated sets of conformal outputs, which
have one level.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest
import torch
import torch.distributions as D
from scipy import stats

import torchregress.metrics as M
from torchregress.distributions import (
    Empirical,
    SkewNormal,
    SkewT,
    _univariate,
    cdf,
    censor,
    contains,
    convolve,
    interval,
    marginal,
    mixture,
    quantile,
    truncate,
)
from torchregress.distributions._univariate import _quantile
from torchregress.distributions.pytree import _SET
from torchregress.losses import MixtureDensityLoss

F64 = torch.float64


def _r(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=F64)


def _of_draws(draws: torch.Tensor, level: float) -> torch.Tensor:
    return torch.from_numpy(np.quantile(draws.numpy(), level, axis=0, method="weibull"))


def _mixture(loc: torch.Tensor, log_scale: torch.Tensor, logits: torch.Tensor) -> D.Distribution:
    return D.MixtureSameFamily(D.Categorical(logits=logits), D.Normal(loc, log_scale.exp()))


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.32])
def test_normal_matches_scipy(alpha: float) -> None:
    loc, scale = _r(4), _r(4, seed=1).exp()
    lo, hi = interval(D.Normal(loc, scale), alpha=alpha)
    torch.testing.assert_close(lo, torch.as_tensor(stats.norm.ppf(alpha / 2, loc, scale)))
    torch.testing.assert_close(hi, torch.as_tensor(stats.norm.ppf(1 - alpha / 2, loc, scale)))


@pytest.mark.parametrize(
    "pred",
    [
        lambda p: D.Gamma(p, 1.0, validate_args=False),
        lambda p: D.Poisson(p, validate_args=False),
        lambda p: D.NegativeBinomial(p, 0.5, validate_args=False),
        lambda p: D.InverseGamma(p, torch.ones(2), validate_args=False),
        lambda p: SkewT(p, 1.0, 2.0, 5.0, validate_args=False),
        lambda p: convolve(D.Gamma(p, 1.0, validate_args=False), D.Normal(0.0, 1.0)),
        lambda p: convolve(D.Poisson(p, validate_args=False), D.Normal(0.0, 1.0)),
        lambda p: Empirical(p + torch.arange(1.0, 20.0)[:, None]),
    ],
)
def test_a_parameter_that_is_nan_gives_no_interval(pred) -> None:
    """A network that has diverged must not look like a sharp prediction."""
    d, y = pred(torch.tensor([math.nan, 2.0])), torch.ones(2)
    for out in (*interval(d, alpha=0.2), M.pit(d, y), M.crps(d, y, reduction="none")):
        assert out[0].isnan() and out[1].isfinite()


def test_student_t_matches_scipy() -> None:
    df = torch.tensor([2.5, 4.0, 30.0], dtype=F64)
    loc, scale = _r(3), _r(3, seed=1).exp()
    lo, hi = interval(D.StudentT(df, loc, scale), alpha=0.1)
    ref = stats.t(df.numpy(), loc.numpy(), scale.numpy())
    torch.testing.assert_close(lo, torch.as_tensor(ref.ppf(0.05)), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(hi, torch.as_tensor(ref.ppf(0.95)), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("family", ["gamma", "beta", "inverse gamma"])
def test_quantiles_without_a_formula_match_scipy(family: str, dtype: torch.dtype) -> None:
    a = torch.tensor([0.1, 0.5, 3.0, 4e4], dtype=dtype)
    b = torch.tensor([0.3, 0.4, 7.0, 40.0], dtype=dtype)
    dist, ref = {
        "gamma": (D.Gamma(a, b), stats.gamma(a, 0, 1 / b.double())),
        "beta": (D.Beta(a, b), stats.beta(a, b.double())),
        "inverse gamma": (D.InverseGamma(a, b), stats.invgamma(a, 0, b.double())),
    }[family]
    level = torch.tensor([1e-3, 0.05, 0.5, 0.95, 0.999], dtype=dtype)[:, None].expand(-1, 4)
    want = torch.as_tensor(ref.ppf(level.double()))
    rtol = 2e-5 if dtype == torch.float32 else 1e-9
    torch.testing.assert_close(_quantile(dist, level).double(), want, rtol=rtol, atol=0)


def test_quantiles_of_two_kinds_of_counts() -> None:
    rate, n = torch.tensor(2.0, dtype=F64), torch.tensor(5.0, dtype=F64)
    dist = mixture([D.Poisson(rate), D.NegativeBinomial(n, probs=0 * n + 0.5)])
    k = torch.arange(60.0, dtype=F64)
    cdf = 0.5 * torch.as_tensor(stats.poisson.cdf(k, 2.0) + stats.nbinom.cdf(k, 5, 0.5))
    torch.testing.assert_close(dist.cdf(k), cdf)
    # The smallest count whose CDF reaches the level, also where it does so exactly.
    assert torch.equal(_quantile(dist, dist.cdf(k[:12])), k[:12])
    level = torch.tensor([0.0, 1e-9, 0.05, 0.3, 0.5, 0.95, 1 - 1e-9], dtype=F64)
    want = (dist.cdf(k)[:, None] < level).sum(0).double()
    assert torch.equal(_quantile(dist, level), want)
    low, high = interval(dist, alpha=0.1)
    assert low == 0 and contains(dist, 0 * n, alpha=0.1) and dist.cdf(high) >= 0.95


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("upper", [False, True])
def test_far_tails_of_mixtures_and_noisy_targets(upper: bool, dtype: torch.dtype) -> None:
    loc, scale = torch.tensor([-1.0, 0.5], dtype=dtype), torch.tensor([0.7, 2.0], dtype=dtype)
    level = torch.full((2,), 1e-7, dtype=dtype)

    def standardized(dist: D.Distribution) -> torch.Tensor:
        return (_quantile(dist, level, torch.full((2,), upper)).double() - loc) / scale.double()

    z = standardized(mixture([D.Normal(loc, scale), D.Gumbel(loc, scale)]))
    tail = [getattr(ref, "sf" if upper else "cdf")(z) for ref in (stats.norm, stats.gumbel_r)]
    torch.testing.assert_close(torch.as_tensor(sum(tail) / 2), level.double(), rtol=1e-5, atol=0)
    # Normal noise multiplies the exponential tail of a Laplace by its moment generating function.
    z = standardized(convolve(D.Laplace(loc, scale), D.Normal(0 * loc, 0.3 * scale)))
    tail = 0.5 * torch.exp(0.5 * 0.3**2 - z.abs())
    torch.testing.assert_close(tail, level.double(), rtol=1e-5, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_far_quantiles_of_a_censored_law_are_those_of_the_law(dtype: torch.dtype) -> None:
    """In single precision ``1 - F`` has no digits left there."""
    law = D.Laplace(torch.zeros(2, dtype=dtype), 1.0)
    low, high = interval(censor(law, low=-1.0), alpha=1e-12)
    assert (low == -1.0).all()
    torch.testing.assert_close(high, interval(law, alpha=1e-12)[1])


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_an_interval_holds_the_point_masses_at_its_ends(dtype: torch.dtype) -> None:
    share = torch.linspace(0.06, 0.6, 500, dtype=dtype)
    at = _r(500).to(dtype)
    rest = D.Gamma(1.0 + share, 1.0)
    logits = torch.stack([share, 1.0 - share], -1).log()
    dist = mixture([Empirical(at[None]), rest], logits)
    low, high = interval(dist, alpha=0.1)
    assert contains(dist, at, alpha=0.1).all() and (low < high).all()
    assert (dist.cdf(low.nextafter(at - 1.0)) <= 0.05 + 1e-6).all()
    # Draws that are all the same, in members with different weights.
    same = Empirical(torch.zeros(20, 4, 3, dtype=dtype))
    mixed = mixture(same, torch.tensor([0.2, 0.3, 0.5], dtype=dtype), dim=-1)
    low, high = interval(mixed, alpha=0.1)
    assert (low <= 0).all() and (high >= 0).all() and (high - low < 1e-6).all()


def test_draws_with_equal_weights_are_pooled() -> None:
    draws = _r(3, 50, 4)
    pooled = mixture([Empirical(x) for x in draws])
    assert isinstance(pooled, Empirical) and pooled.batch_shape == (4,)
    torch.testing.assert_close(pooled.icdf(torch.tensor(0.3)), _of_draws(draws.flatten(0, 1), 0.3))
    stacked = Empirical(draws.movedim(0, -1))  # the members along the last axis
    assert torch.equal(mixture(stacked, dim=-1).samples.sort(0)[0], pooled.samples.sort(0)[0])
    joint = mixture([Empirical(x, event_dims=1) for x in draws])
    assert joint.event_shape == (4,) and joint.n_samples == 150
    weighted = mixture([Empirical(x) for x in draws], torch.zeros(3, dtype=F64))
    y = _r(4, seed=1)
    torch.testing.assert_close(weighted.cdf(y), pooled.cdf(y))


def test_mixture_bounds_invert_its_cdf() -> None:
    dist = _mixture(_r(5, 3) * 3, _r(5, 3, seed=1) * 0.3, _r(5, 3, seed=2))
    lo, hi = interval(dist, alpha=0.2)
    torch.testing.assert_close(dist.cdf(lo), torch.full((5,), 0.1, dtype=F64))
    torch.testing.assert_close(dist.cdf(hi), torch.full((5,), 0.9, dtype=F64))


def test_mixed_family_mixture_and_wrappers() -> None:
    mixed = mixture([D.Normal(_r(3), 1.0), D.Laplace(_r(3, seed=1), 0.5)])
    lo, hi = interval(mixed, alpha=0.1)
    torch.testing.assert_close(mixed.cdf(hi) - mixed.cdf(lo), torch.full((3,), 0.9, dtype=F64))

    base = D.Normal(torch.zeros(2, dtype=F64), torch.ones(2, dtype=F64))
    lo, hi = interval(truncate(base, low=0.0), alpha=0.1)
    ref = stats.truncnorm(0.0, float("inf"))
    torch.testing.assert_close(lo, torch.full((2,), ref.ppf(0.05), dtype=F64))
    torch.testing.assert_close(hi, torch.full((2,), ref.ppf(0.95), dtype=F64))

    # Censoring piles the tail below -1 (mass 0.159) at the bound, so the 10% quantile
    # is the bound itself.
    lo, hi = interval(censor(base, low=-1.0), alpha=0.2)
    torch.testing.assert_close(lo, torch.full((2,), -1.0, dtype=F64))
    torch.testing.assert_close(hi, torch.full((2,), stats.norm.ppf(0.9), dtype=F64))


def test_independent_gives_per_component_intervals() -> None:
    loc, scale = _r(4, 3), _r(4, 3, seed=1).exp()
    lo, hi = interval(D.Independent(D.Normal(loc, scale), 1), alpha=0.1)
    ref_lo, ref_hi = interval(D.Normal(loc, scale), alpha=0.1)
    assert lo.shape == (4, 3)
    torch.testing.assert_close(lo, ref_lo)
    torch.testing.assert_close(hi, ref_hi)


def test_vector_events_give_marginal_intervals() -> None:
    """One axis of targets: each target's interval from its marginal, not a joint region."""
    cov = torch.tensor([[1.0, 0.6, 0.0], [0.6, 4.0, 0.3], [0.0, 0.3, 0.25]], dtype=F64)
    loc = _r(2, 3)
    lo, hi = interval(D.MultivariateNormal(loc, cov), alpha=0.1)
    assert lo.shape == (2, 3)
    ref_lo, ref_hi = interval(D.Normal(loc, cov.diagonal().sqrt()), alpha=0.1)
    torch.testing.assert_close(lo, ref_lo)
    torch.testing.assert_close(hi, ref_hi)

    draws = _r(400, 4, 2, seed=3)  # Empirical draws of two targets: sample quantiles
    for d in (Empirical(draws, event_dims=1), Empirical(draws[:, None], event_dims=2)):
        lo, hi = interval(d, alpha=0.2)
        torch.testing.assert_close(lo.reshape(4, 2), _of_draws(draws, 0.1))
        torch.testing.assert_close(hi.reshape(4, 2), _of_draws(draws, 0.9))


def test_student_t_mixture_marginals_are_exact_and_differentiable() -> None:
    loss = MixtureDensityLoss(3, 2, df=4.0)
    out = _r(4, loss.n_outputs)

    def objective(o: torch.Tensor) -> torch.Tensor:
        lo, hi = interval(loss.distribution(o), alpha=0.1)
        return hi.sum() + 2.0 * lo.sum()

    mix = loss.distribution(out)
    lo, hi = interval(mix, alpha=0.1)
    for bound, level in ((lo, 0.05), (hi, 0.95)):
        torch.testing.assert_close(
            cdf(mix, bound), torch.full_like(bound, level), atol=1e-10, rtol=0
        )

    leaf = out.clone().requires_grad_()
    objective(leaf).backward()
    assert leaf.grad is not None
    eps, numeric = 1e-6, torch.zeros_like(out)
    for i in range(out.numel()):
        plus, minus = out.clone(), out.clone()
        plus.view(-1)[i] += eps
        minus.view(-1)[i] -= eps
        with torch.no_grad():
            numeric.view(-1)[i] = (objective(plus) - objective(minus)) / (2 * eps)
    torch.testing.assert_close(leaf.grad, numeric, rtol=1e-5, atol=1e-6)


def test_gaussian_mixture_head_marginals_use_normal_components() -> None:
    loss = MixtureDensityLoss(2, 2)  # df = inf
    mix = loss.distribution(_r(4, loss.n_outputs))
    part = marginal(mix, 1)
    assert isinstance(part, D.MixtureSameFamily)
    assert isinstance(part.component_distribution, D.Normal)
    lo, hi = interval(mix, alpha=0.1)
    torch.testing.assert_close(part.cdf(lo[:, 1]), torch.full((4,), 0.05, dtype=F64))
    torch.testing.assert_close(part.cdf(hi[:, 1]), torch.full((4,), 0.95, dtype=F64))


def test_a_mixture_of_student_t_matches_scipy() -> None:
    """Univariate Student-t components have no cdf in torch; the mixture still has one."""
    w = torch.tensor([0.3, 0.7], dtype=F64)
    df, loc = torch.tensor([3.0, 8.0], dtype=F64), torch.tensor([-1.0, 2.0], dtype=F64)
    scale = torch.tensor([0.5, 1.5], dtype=F64)
    lo, hi = interval(
        D.MixtureSameFamily(D.Categorical(probs=w), D.StudentT(df, loc, scale)), alpha=0.1
    )

    def cdf(x: float) -> float:
        return sum(
            w[k].item() * stats.t.cdf(x, df[k].item(), loc[k].item(), scale[k].item())
            for k in range(2)
        )

    assert abs(cdf(lo.item()) - 0.05) < 1e-9
    assert abs(cdf(hi.item()) - 0.95) < 1e-9


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_alpha_outside_the_unit_interval_raises(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        interval(D.Normal(0.0, 1.0), alpha=alpha)


def test_a_distribution_without_a_cdf_raises() -> None:
    with pytest.raises(NotImplementedError, match="VonMises has no cdf"):
        interval(D.VonMises(torch.zeros(2), torch.ones(2)), alpha=0.1)


def test_solved_bounds_carry_the_implicit_gradient() -> None:
    params = [
        torch.tensor([[-1.0, 2.0], [0.5, 0.7]], dtype=F64),
        torch.tensor([[0.1, -0.3], [0.0, 0.2]], dtype=F64),
        torch.tensor([[0.3, -0.2], [1.0, 0.0]], dtype=F64),
    ]

    def objective(*p: torch.Tensor) -> torch.Tensor:
        lo, hi = interval(_mixture(*p), alpha=0.1)
        return hi.sum() + 2.0 * lo.sum()

    leaves = [p.clone().requires_grad_() for p in params]
    objective(*leaves).backward()
    eps = 1e-6
    for k, leaf in enumerate(leaves):
        assert leaf.grad is not None
        numeric = torch.zeros_like(leaf)
        for i in range(leaf.numel()):
            plus = [p.clone() for p in params]
            minus = [p.clone() for p in params]
            plus[k].view(-1)[i] += eps
            minus[k].view(-1)[i] -= eps
            with torch.no_grad():
                numeric.view(-1)[i] = (objective(*plus) - objective(*minus)) / (2 * eps)
        torch.testing.assert_close(leaf.grad, numeric, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "family",
    [
        lambda loc, scale, k: D.StudentT(k, loc, scale),
        SkewNormal,
        lambda loc, scale, k: SkewT(loc, scale, 0.5 * k, k),
        lambda loc, scale, k: D.Gamma(k, scale),
    ],
    ids=["StudentT", "SkewNormal", "SkewT", "Gamma"],
)
def test_rows_that_share_a_shape_share_one_solved_quantile(family, monkeypatch) -> None:
    solved, run = [], _univariate._solved_quantile

    def solve(d, q, *args):
        solved.append(q.numel())
        return run(d, q, *args)

    monkeypatch.setattr(_univariate, "_solved_quantile", solve)
    params = [_r(30), _r(30, seed=1).exp(), torch.tensor([3.0, 5.0], dtype=F64).repeat(15)]
    dist = family(*params)
    lo, hi = interval(dist, alpha=0.2)
    assert sum(solved) == 4  # two shapes, two bounds
    for bound, level in ((lo, 0.1), (hi, 0.9)):
        torch.testing.assert_close(_univariate._cdf(dist, bound), torch.full_like(bound, level))

    # Each row keeps its own gradient, also for a shape that it shares. That of torch for the
    # shape of a gamma is right to 1e-4.
    leaves = [p.clone().requires_grad_() for p in params]
    interval(family(*leaves), alpha=0.2)[1].sum().backward()
    for k, leaf in enumerate(leaves):
        up, down = (
            interval(family(*(p + eps * (i == k) for i, p in enumerate(params))), alpha=0.2)[1]
            for eps in (1e-6, -1e-6)
        )
        grad = torch.zeros_like(leaf) if leaf.grad is None else leaf.grad
        torch.testing.assert_close(grad, (up - down) / 2e-6, rtol=1e-3, atol=1e-6)


def test_implicit_gradient_leaves_values_unchanged() -> None:
    df = torch.tensor([3.0, 10.0], dtype=F64, requires_grad=True)
    dist = D.StudentT(df, torch.zeros(2, dtype=F64), torch.tensor([1.0, 2.0], dtype=F64))
    lo, hi = interval(dist, alpha=0.05)
    with torch.no_grad():
        lo0, hi0 = interval(dist, alpha=0.05)
    assert torch.equal(lo.detach(), lo0)
    assert torch.equal(hi.detach(), hi0)
    hi.sum().backward()
    assert df.grad is not None and bool((df.grad < 0).all())  # heavier tails, wider


def test_censored_bound_gets_no_gradient() -> None:
    df = torch.tensor([4.0], dtype=F64, requires_grad=True)
    dist = censor(D.StudentT(df, torch.zeros(1, dtype=F64), torch.ones(1, dtype=F64)), low=-1.0)
    lo, _ = interval(dist, alpha=0.2)
    lo.sum().backward()
    assert df.grad is not None
    assert float(df.grad.abs().max()) == 0.0


class _Band:
    """A stand-in for the set of a level-set conformal output: ``|y| <= alpha``."""

    alphas = (0.1, 0.25)

    def interval(self, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.full((2,), -alpha), torch.full((2,), alpha)

    def contains(self, y: torch.Tensor, alpha: float) -> torch.Tensor:
        return y.abs() <= alpha


def test_cdf_of_any_distribution() -> None:
    loc, scale, x = _r(4), _r(4, seed=1).exp(), _r(4, seed=2)
    a, b = scale + 0.5, scale + 2.0
    k = torch.tensor([0.0, 2.0, 2.5, 7.0], dtype=F64)
    for law, at, want in (
        (D.StudentT(3.0, loc, scale), x, stats.t.cdf(x, 3.0, loc, scale)),
        (D.Beta(a, b), x.sigmoid(), stats.beta.cdf(x.sigmoid(), a, b)),
        (D.Poisson(b), k, stats.poisson.cdf(k, b)),
        (D.NegativeBinomial(b, probs=x.sigmoid()), k, stats.nbinom.cdf(k, b, (-x).sigmoid())),
        (Empirical(_r(50, 4)), x, (_r(50, 4) <= x).double().mean(0)),
    ):
        np.testing.assert_allclose(cdf(law, at).numpy(), want, rtol=1e-10, atol=1e-14)
        # one number for every row, and [K, 1] values that the rows share
        grid = torch.tensor([[0.5], [1.0]], dtype=F64)
        assert cdf(law, 0.5).shape == (4,) and cdf(law, grid).shape == (2, 4)
        torch.testing.assert_close(cdf(law, grid)[0], cdf(law, 0.5))
    # several targets: the CDF of each marginal
    joint = D.MultivariateNormal(_r(5, 2), torch.tensor([[1.0, 0.8], [0.8, 4.0]], dtype=F64))
    for j in range(2):
        torch.testing.assert_close(cdf(joint, 0.3)[..., j], cdf(marginal(joint, j), 0.3))


def test_quantile_is_the_inverse_of_the_cdf() -> None:
    t = D.StudentT(torch.full((4,), 3.0, dtype=F64), _r(4), _r(4, seed=1).exp())
    q = torch.tensor([1e-9, 0.05, 0.5, 0.95, 1 - 1e-9], dtype=F64)
    want = stats.t.ppf(q.numpy()[:, None], 3.0, t.loc.numpy(), t.scale.numpy())
    np.testing.assert_allclose(quantile(t, q).numpy(), want, rtol=1e-6)
    assert quantile(t, 0.3).shape == (4,) and quantile(t, [0.3]).shape == (1, 4)
    assert quantile(t, torch.full((2, 3), 0.3)).shape == (2, 3, 4)
    # the bounds of an interval are quantiles, for counts and noisy counts too
    for law in (t, D.Poisson(t.scale + 1), convolve(D.Poisson(t.scale + 1), D.Normal(0.0, 0.3))):
        torch.testing.assert_close(tuple(quantile(law, [0.05, 0.95])), interval(law, alpha=0.1))
    n = quantile(D.Poisson(torch.tensor(3.0, dtype=F64)), [0.2, 0.7])
    assert n.tolist() == stats.poisson.ppf([0.2, 0.7], 3.0).tolist()
    for bad in (0.0, 1.0, [0.5, math.nan]):
        with pytest.raises(ValueError, match=r"q must lie in \(0, 1\)"):
            quantile(t, bad)


def test_quantiles_of_several_targets_are_those_of_each_marginal() -> None:
    joint = D.MultivariateNormal(_r(5, 2), torch.tensor([[1.0, 0.8], [0.8, 4.0]], dtype=F64))
    got = quantile(joint, [0.1, 0.9])
    assert got.shape == (2, 5, 2)
    for j in range(2):
        torch.testing.assert_close(got[..., j], quantile(marginal(joint, j), [0.1, 0.9]))


def test_a_level_is_needed() -> None:
    dist = D.Normal(torch.zeros(3), 1.0)
    for call in (lambda: interval(dist), lambda: contains(dist, torch.zeros(3))):
        with pytest.raises(ValueError, match="needs a level, such as alpha=0.1"):
            call()


def test_a_carried_set_takes_precedence() -> None:
    dist = D.Normal(torch.zeros(2), torch.ones(2))
    setattr(dist, _SET, _Band())
    lo, hi = interval(dist, alpha=0.25)
    torch.testing.assert_close(hi, torch.full((2,), 0.25))
    torch.testing.assert_close(lo, torch.full((2,), -0.25))
    assert contains(dist, torch.tensor([0.2, 0.3]), alpha=0.25).tolist() == [True, False]
    with pytest.raises(ValueError, match="several levels"):
        interval(dist)
    # Another level has no set; the quantiles of the distribution have every level.
    with pytest.raises(ValueError, match=r"calibrated at alpha=0.1, 0.25, not at 0.5.*quantile"):
        interval(dist, alpha=0.5)
    torch.testing.assert_close(quantile(dist, 0.75), torch.full((2,), 0.6745), atol=1e-4, rtol=0)
    # Plain Normals are untouched.
    _, hi = interval(D.Normal(torch.zeros(2), torch.ones(2)), alpha=0.25)
    assert float(hi[0]) > 1.0


def test_contains_is_membership_in_the_closed_central_interval() -> None:
    dist = D.Normal(torch.zeros(3), torch.ones(3))
    lo, hi = interval(dist, alpha=0.1)
    inside = partial(contains, dist, alpha=0.1)
    assert inside(lo).all() and inside(hi).all()
    y = torch.tensor([[0.0, 1.0, 2.0], [-2.0, 0.0, 1.7]])  # [S, n]
    assert inside(y).tolist() == [[True, True, False], [False, True, False]]
    assert inside(y[0].unsqueeze(-1)).tolist() == [True, True, False]  # [n, 1]
    with pytest.raises(ValueError, match="target has shape"):
        inside(torch.zeros(4))


def test_interval_metrics_use_it() -> None:
    dist = D.StudentT(torch.full((50,), 3.0, dtype=F64), _r(50), _r(50, seed=1).exp())
    y = _r(50, seed=2) * 2
    lo, hi = interval(dist, alpha=0.1)
    torch.testing.assert_close(
        M.interval_score(dist, y, alpha=0.1), M.interval_score((lo, hi), y, alpha=0.1)
    )
    torch.testing.assert_close(M.coverage(dist, y, alpha=0.1), M.coverage((lo, hi), y, alpha=0.1))
