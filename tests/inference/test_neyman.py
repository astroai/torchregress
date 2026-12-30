"""Critical values learned from simulated pairs, checked by their exact coverage."""

from __future__ import annotations

import math

import pytest
import torch
from scipy.stats import binom, chi2
from torch import Tensor
from torch.distributions import Normal

from torchregress.conformal import finite_sample_quantile
from torchregress.inference import CriticalValueRegressor

F64 = torch.float64


def _gaussian(n: int, p: int, seed: int) -> tuple[Tensor, Tensor]:
    """``x ~ N(theta, I)``: the statistic is half a chi-square with ``p`` degrees of freedom."""
    g = torch.Generator().manual_seed(seed)
    theta = 4.0 * torch.rand(n, p, generator=g, dtype=F64) - 2.0
    return theta, 0.5 * torch.randn(n, p, generator=g, dtype=F64).square().sum(-1)


def _growing_noise(n: int, p: int, seed: int) -> tuple[Tensor, Tensor]:
    """A statistic whose scale grows with ``theta``, which is rarely large."""
    g = torch.Generator().manual_seed(seed)
    theta = 3.0 * (1.0 - (1.0 - torch.rand(n, p, generator=g, dtype=F64)) ** 0.25)
    noise = _noise(theta).unsqueeze(-1) * torch.randn(n, p, generator=g, dtype=F64)
    return theta, noise.square().sum(-1)


def _noise(theta: Tensor) -> Tensor:
    return 0.3 + 0.5 * theta.sum(-1) / math.sqrt(theta.shape[-1])


# --------------------------------------------------------------------- coverage


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("method", ["mlp", "knn"])
def test_regular_model_gives_the_chi_square_quantile(p: int, method: str) -> None:
    alphas = [0.32, 0.1]
    critical = CriticalValueRegressor(alphas, method=method).fit(*_gaussian(6000, p, seed=p))
    grid = 3.2 * torch.rand(500, p, generator=torch.Generator().manual_seed(9), dtype=F64) - 1.6
    coverage = torch.from_numpy(chi2.cdf(2.0 * critical(grid).numpy(), p))
    error = coverage - torch.tensor([0.68, 0.9], dtype=F64)
    assert float(error.mean(0).abs().max()) < 0.02  # 0.007 from the finite calibration set
    assert float(error.abs().max()) < (0.05 if method == "mlp" else 0.12)


@pytest.mark.parametrize("method", ["mlp", "knn"])
def test_boundary_of_the_parameter_space(method: str) -> None:
    """``x ~ N(theta, 1)`` with ``theta >= 0``: the maximum is ``max(x, 0)``, and no constant
    threshold covers 90% both at the boundary and away from it."""
    g = torch.Generator().manual_seed(3)
    theta = 4.0 * torch.rand(6000, generator=g, dtype=F64)
    x = theta + torch.randn(6000, generator=g, dtype=F64)
    statistic = (x - theta).square() - x.clamp_max(0.0).square()
    grid = torch.linspace(0.05, 3.8, 40, dtype=F64)

    def coverage(c: Tensor) -> Tensor:
        normal, root = Normal(grid, 1.0), c.sqrt()
        inside = normal.cdf(grid + root) - normal.cdf((grid - root).clamp_min(0.0))
        below = ((grid.square() - c) / (2.0 * grid)).clamp_max(0.0)
        return inside + normal.cdf(torch.zeros_like(grid)) - normal.cdf(below)

    learned = coverage(CriticalValueRegressor(0.1, method=method).fit(theta, statistic)(grid))
    assert float((learned - 0.9).abs().max()) < (0.035 if method == "mlp" else 0.045)
    constant = coverage(finite_sample_quantile(statistic, 0.1).expand(40))
    assert float(constant[0]) > 0.94 and float(constant[-1]) < 0.9


@pytest.mark.parametrize(("p", "method"), [(1, "knn"), (1, "mlp"), (2, "mlp")])
def test_coverage_where_the_parameter_is_rare(p: int, method: str) -> None:
    theta, statistic = _growing_noise(10_000, p, seed=20 + p)
    grid = torch.linspace(0.05, 1.5 if p == 1 else 1.0, 30, dtype=F64).unsqueeze(-1).expand(-1, p)

    def coverage(c: Tensor) -> Tensor:
        return torch.from_numpy(chi2.cdf((c / _noise(grid).square()).numpy(), p))

    learned = coverage(CriticalValueRegressor(0.32, method=method).fit(theta, statistic)(grid))
    assert float((learned - 0.68).abs().max()) < 0.07
    constant = coverage(finite_sample_quantile(statistic, 0.32).expand(30))
    assert float(constant[0]) > 0.85 and float(constant[-1]) < 0.55


# ------------------------------------------------------------ a discrete statistic

_BACKGROUND = 3.0


def _poisson_statistic(theta: Tensor, x: Tensor) -> Tensor:
    """Likelihood-ratio statistic of counts ``x [n, 1]`` with rate ``theta [n, K, 1] + 3``."""
    rate = theta.squeeze(-1) + _BACKGROUND
    best = x.clamp_min(_BACKGROUND)
    return (2.0 * (rate - best + torch.xlogy(x, best / rate))).clamp_min(0.0)


def _counts(n: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    mu = 16.0 * torch.rand(n, 1, generator=g, dtype=F64)
    x = torch.poisson(mu + _BACKGROUND, generator=g)
    return mu, _poisson_statistic(mu.unsqueeze(1), x).squeeze(-1), x


def test_counts_need_the_neighbours_scored_at_the_parameter() -> None:
    mu, statistic, x = _counts(20_000, seed=0)
    grid = torch.linspace(0.0, 15.0, 301, dtype=F64).unsqueeze(-1)
    counts = torch.arange(121, dtype=F64).unsqueeze(-1)
    rate = grid + _BACKGROUND
    pmf = (counts.T * rate.log() - rate - torch.lgamma(counts.T + 1.0)).exp()  # [grid, counts]
    values = _poisson_statistic(grid.expand(121, -1, -1), counts).T
    alphas = [0.3173, 0.1]
    nominal = 1.0 - torch.tensor(alphas, dtype=F64)

    def shortfall(critical: CriticalValueRegressor) -> float:
        inside = values.unsqueeze(-1) <= critical(grid).unsqueeze(1)
        return float((nominal - (pmf.unsqueeze(-1) * inside).sum(1)).max())

    pooled = CriticalValueRegressor(alphas, method="knn").fit(mu, statistic)
    assert shortfall(pooled) > 0.04
    scored = CriticalValueRegressor(alphas, method="knn", statistic_fn=_poisson_statistic)
    assert shortfall(scored.fit(mu, statistic, x)) < 0.02
    bound = CriticalValueRegressor(
        alphas, method="knn", statistic_fn=_poisson_statistic, confidence=0.95
    )
    assert shortfall(bound.fit(mu, statistic, x)) < 0.005
    assert bool((bound(grid) >= scored(grid)).all())


# ---------------------------------------------------------------- nearest neighbours


def test_neighbours_give_their_finite_sample_quantile() -> None:
    theta, statistic = _growing_noise(400, 2, seed=6)
    critical = CriticalValueRegressor([0.1, 0.32], method="knn", n_neighbors=37)
    got = critical.fit(theta, statistic)(theta[:5] + 0.01)
    scaled = theta / theta.std(0)
    near = torch.cdist(scaled[:5] + 0.01 / theta.std(0), scaled).topk(37, largest=False).indices
    for row, index in zip(got, near):
        want = [finite_sample_quantile(statistic[index], a) for a in (0.1, 0.32)]
        torch.testing.assert_close(row, torch.stack(want))
    tiny = CriticalValueRegressor(0.01, method="knn", n_neighbors=20).fit(theta, statistic)
    assert bool(tiny(theta[:5]).isinf().all())  # 20 neighbours carry no 99% quantile


def test_neighbours_can_give_an_upper_confidence_bound() -> None:
    theta = torch.zeros(345, 1, dtype=F64)  # one parameter: every row is a neighbour
    statistic = torch.arange(345, dtype=F64)
    for confidence in (0.5, 0.95):
        for alpha in (0.3173, 0.05):
            critical = CriticalValueRegressor(
                alpha, method="knn", n_neighbors=345, confidence=confidence
            ).fit(theta, statistic)
            want = binom.ppf(confidence, 345, 1.0 - alpha)
            assert float(critical(theta[0])) == want


# ------------------------------------------------------------------------- contracts


@pytest.mark.parametrize("method", ["mlp", "knn"])
def test_levels_never_cross_and_keep_their_order(method: str) -> None:
    theta, statistic = _growing_noise(1500, 2, seed=5)
    alphas = [0.05, 0.32, 0.1, 0.5]
    critical = CriticalValueRegressor(alphas, method=method, max_epochs=40).fit(theta, statistic)
    grid = 6.0 * torch.rand(3, 100, 2, generator=torch.Generator().manual_seed(0)) - 1.5
    out = critical(grid)  # also outside the calibration range
    assert out.shape == (3, 100, 4) and out.dtype == torch.float32
    assert bool((out[..., [3, 1, 2, 0]].diff(dim=-1) >= 0.0).all())


@pytest.mark.parametrize("method", ["mlp", "knn"])
def test_shapes_units_and_dtypes(method: str) -> None:
    theta, statistic = _growing_noise(1200, 1, seed=8)
    critical = CriticalValueRegressor(0.1, method=method, max_epochs=20)
    one = critical.fit(theta, statistic)(theta[:20])
    assert one.shape == (20,) and one.dtype == F64
    assert critical(theta[:20, 0]).shape == (20,) and critical(theta[0]).shape == ()
    # A constant column carries no information and does no harm.
    padded = torch.cat([theta, torch.ones_like(theta)], 1)
    assert bool(critical.fit(padded, statistic)(padded[:5]).isfinite().all())
    single = critical.fit(theta.float(), statistic.float())(theta[:20].float())
    torch.testing.assert_close(single.double(), one, rtol=0.05, atol=0.02)
    scaled = critical.fit(1e6 * theta, 1e-9 * statistic)(1e6 * theta[:20])
    torch.testing.assert_close(1e9 * scaled, one, rtol=0.05, atol=0.02)


def test_statistic_with_negative_values() -> None:
    theta, statistic = _growing_noise(4000, 1, seed=19)
    grid = torch.linspace(0.05, 1.0, 20, dtype=F64).unsqueeze(-1)
    out = CriticalValueRegressor(0.1).fit(theta, statistic - 1.0)(grid) + 1.0
    coverage = torch.from_numpy(chi2.cdf((out / _noise(grid).square()).numpy(), 1))
    assert float((coverage - 0.9).abs().max()) < 0.05


def test_the_seed_fixes_the_network() -> None:
    theta, statistic = _growing_noise(500, 2, seed=7)

    def fit(seed: int) -> Tensor:
        torch.manual_seed(int(torch.randint(1000, ())))
        return CriticalValueRegressor(0.1, max_epochs=5, seed=seed).fit(theta, statistic)(theta)

    assert torch.equal(fit(3), fit(3)) and not torch.equal(fit(3), fit(4))


def test_wrong_inputs_are_refused() -> None:
    theta, statistic, x = _counts(50, seed=5)
    knn = {"method": "knn", "statistic_fn": _poisson_statistic}
    for kwargs, message in (
        ({"alpha": 1.2}, "alpha"),
        ({"alpha": [0.1, 0.1]}, "distinct"),
        ({"method": "trees"}, "method"),
        ({"val_fraction": 1.0}, "val_fraction"),
        ({"confidence": 0.9}, "knn"),
        ({"method": "knn", "confidence": 1.0}, "confidence"),
        ({"method": "knn", "n_neighbors": 0}, "n_neighbors"),
    ):
        with pytest.raises(ValueError, match=message):
            CriticalValueRegressor(**kwargs)
    with pytest.raises(RuntimeError, match="fit"):
        CriticalValueRegressor()(theta)
    with pytest.raises(ValueError, match="shape"):
        CriticalValueRegressor().fit(theta, statistic[:-1])
    with pytest.raises(ValueError, match="finite"):
        CriticalValueRegressor().fit(theta, statistic * math.nan)
    with pytest.raises(ValueError, match="statistic_fn"):
        CriticalValueRegressor(**knn).fit(theta, statistic)
    with pytest.raises(ValueError, match="statistic_fn"):
        CriticalValueRegressor(method="knn").fit(theta, statistic, x)
    fitted = CriticalValueRegressor(method="knn").fit(torch.cat([theta, theta], 1), statistic)
    with pytest.raises(ValueError, match="2 parameters"):
        fitted(theta)
