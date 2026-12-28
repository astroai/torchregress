"""Normal scores ``Phi^-1(F(y))`` and quantiles of mixtures, up to the far tails."""

from __future__ import annotations

import pytest
import torch
from scipy.special import erfcx, ndtri_exp
from scipy.stats import kstest
from torch.distributions import Categorical, MixtureSameFamily, Normal

from torchregress.distributions import QuantileDistribution, _univariate
from torchregress.distributions._univariate import (
    _from_normal_scores,
    _log_cdf,
    _log_sf,
    _ndtri_exp,
    _normal_scores,
    _quantile,
)

F64 = torch.float64


def _mixture(dtype: torch.dtype = F64, *, separated: bool = False) -> MixtureSameFamily:
    """Three components for 4 rows and 2 targets."""
    g = torch.Generator().manual_seed(0)
    shape = (4, 2, 3)
    logits = torch.randn(shape, generator=g, dtype=F64)
    if separated:
        loc = torch.tensor([-8.0, 0.0, 7.0], dtype=F64).expand(shape)
        scale = 0.05 + 0.1 * torch.rand(shape, generator=g, dtype=F64)
    else:
        loc = 1.5 * torch.randn(shape, generator=g, dtype=F64)
        scale = 0.3 + torch.rand(shape, generator=g, dtype=F64)
    return MixtureSameFamily(
        Categorical(logits=logits.to(dtype)), Normal(loc.to(dtype), scale.to(dtype))
    )


def _levels(*u: float, dtype: torch.dtype = F64) -> torch.Tensor:
    return torch.tensor(u, dtype=dtype).view(-1, 1, 1).expand(-1, 4, 2).contiguous()


@pytest.mark.parametrize("separated", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_round_trips_to_the_clipping_levels(dtype: torch.dtype, separated: bool) -> None:
    """The copulas clip the PIT at 1e-6 and 1 - 1e-6."""
    dist = _mixture(dtype, separated=separated)
    u = _levels(1e-6, 1e-5, 1e-3, 0.3, 0.5, 0.7, 1 - 1e-3, 1 - 1e-5, 1 - 1e-6)
    z = torch.special.ndtri(u).to(dtype)
    y = _from_normal_scores(dist, z)
    assert y.dtype == dtype and (y.diff(dim=0) > 0).all()
    atol = 1e-9 if dtype == F64 else 1e-4  # float32: the rounding of y times the density
    torch.testing.assert_close(_normal_scores(dist, y), z, rtol=0, atol=atol)
    lower, upper = _log_cdf(dist, y).exp().double(), _log_sf(dist, y).exp().double()
    error = torch.minimum((lower - u).abs() / u, (upper - (1 - u)).abs() / (1 - u))
    assert error.max() < atol, error


def test_upper_scores_in_float32_come_from_the_survival_function() -> None:
    """``1 - F`` near 1e-6 is a multiple of 6e-8 in float32, which moves the score by 1e-3."""
    exact, single = _mixture(), _mixture(torch.float32)
    u = _levels(*(1 - torch.logspace(-6, -3, 31, dtype=F64)).tolist())
    y = _quantile(exact, u).float()
    want = _normal_scores(exact, y.double())
    assert (_normal_scores(single, y).double() - want).abs().max() < 1e-5
    through_cdf = torch.special.ndtri(single.cdf(y).double())
    assert (through_cdf - want).abs().max() > 1e-4


def test_only_levels_that_underflow_are_solved(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Newton steps would take most of the time of a recalibrated CDF."""
    monkeypatch.setattr(_univariate, "mills_ratio", None)
    log_p = torch.linspace(-700.0, -0.7, 50, dtype=F64)
    torch.testing.assert_close(_ndtri_exp(log_p), torch.special.ndtri(log_p.exp()))


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_scores_of_levels_that_underflow(dtype: torch.dtype) -> None:
    """Values, slopes and the slopes of these, for levels as small as exp(-1e30)."""
    log_p = -torch.logspace(0, 30, 61, dtype=dtype)
    z = _ndtri_exp(log_p.requires_grad_())
    (slope,) = torch.autograd.grad(z.sum(), log_p, create_graph=True)
    tol = 1e-6 if dtype == torch.float32 else 1e-11
    want = torch.as_tensor(ndtri_exp(log_p.detach().numpy().astype(float)))
    torch.testing.assert_close(z.detach().double(), want, rtol=tol, atol=0)
    ratio = (torch.pi / 2) ** 0.5 * torch.as_tensor(erfcx(-want.numpy() / 2**0.5))
    torch.testing.assert_close(slope.detach().double(), ratio, rtol=100 * tol, atol=0)
    if dtype == F64:
        few = -torch.tensor([2.0, 100.0, 3000.0], dtype=dtype)
        assert torch.autograd.gradgradcheck(_ndtri_exp, (few.requires_grad_(),), eps=1e-4)


def test_scores_of_targets_far_in_an_exponential_tail() -> None:
    law = QuantileDistribution(torch.tensor([0.1, 0.5, 0.9]), torch.tensor([-1.0, 0.0, 1.0]))
    y = torch.tensor([-1e20, -1e9, -1e5, 1e5, 1e9, 1e20])
    z = _normal_scores(law, y)
    torch.testing.assert_close(z, -z.flip(0))
    torch.testing.assert_close(z[-2:], (-2 * law.log_prob(y[-2:])).sqrt(), rtol=1e-4, atol=0)


def test_scores_beyond_the_range_of_the_cdf() -> None:
    """At a score of 40 the tail probability underflows and its logarithm does not."""
    dist = _mixture()
    z = _levels(-40.0, -12.0, 12.0, 40.0)
    y = torch.where(z > 0, 1.0, -1.0) * (50.0 + z.abs())
    score = _normal_scores(dist, y)
    assert score.isfinite().all() and (score.diff(dim=0) > 0).all()
    assert score[-1].min() > 38.0  # exp(-40^2 / 2) is zero in float64


def test_quantiles_across_the_gaps_between_components() -> None:
    """In a gap the CDF is flat to round-off and any root is a quantile; where the density is
    resolved, the root is the point itself."""
    dist = _mixture(separated=True)
    y = torch.linspace(-9.0, 8.0, 341, dtype=F64).view(-1, 1, 1).expand(-1, 4, 2)
    u = dist.cdf(y).clamp(1e-12, 1 - 1e-12)
    back = _quantile(dist, u)
    torch.testing.assert_close(dist.cdf(back), u, rtol=1e-9, atol=1e-12)
    resolved = dist.log_prob(y).exp() > 1e-3
    assert resolved.double().mean() > 0.1
    torch.testing.assert_close(back[resolved], y[resolved], rtol=1e-7, atol=1e-7)


def test_scores_of_exact_draws_are_standard_normal() -> None:
    dist = _mixture()
    torch.manual_seed(3)
    z = _normal_scores(dist, dist.sample((5000,)))
    p_values = [kstest(z[:, i, j].numpy(), "norm").pvalue for i in range(4) for j in range(2)]
    assert min(p_values) > 1e-3 / len(p_values), p_values


def test_clipping_keeps_the_scores_in_range() -> None:
    dist = _mixture()
    z = _normal_scores(dist, _levels(-1e3, 0.0, 1e3), 1e-6)
    limit = -torch.special.ndtri(torch.tensor(1e-6, dtype=F64))
    torch.testing.assert_close(z[-1], limit.expand(4, 2))
    torch.testing.assert_close(z[0], -limit.expand(4, 2))
    # A Normal maps affinely, so nothing is clipped.
    assert _normal_scores(Normal(0.0, 1.0), torch.tensor(9.0), 1e-6) == 9.0
