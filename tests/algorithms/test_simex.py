from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor
from torch.distributions import MultivariateNormal, Normal

from torchregress.algorithms import simex

DTYPE = torch.float64


def ols(x: Tensor, y: Tensor) -> Tensor:
    x = x.reshape(len(y), -1)
    x = x - x.mean(0)
    return torch.linalg.solve(x.T @ x, x.T @ (y - y.mean()))


def replicated(n: int, repeats: int, share: float) -> tuple[Tensor, Normal]:
    """Clean inputs ``[repeats, n]`` and their noisy versions, with a share of noise."""
    clean = torch.randn(repeats, n, dtype=DTYPE)
    sigma = math.sqrt(share / (1.0 - share))
    return clean, Normal(clean + sigma * torch.randn_like(clean), sigma)


@pytest.mark.parametrize("share", [0.1, 0.25, 0.5])
def test_the_slope_is_unbiased(share: float) -> None:
    torch.manual_seed(0)
    clean, observed = replicated(1000, 60, share)
    y = 2.0 * clean + 0.1 * torch.randn_like(clean)
    naive = torch.stack([ols(w, t) for w, t in zip(observed.mean, y)])
    slopes = torch.stack(
        [
            simex(lambda x, t=t: ols(x, t), Normal(w, observed.stddev[0, 0]))["estimate"]
            for w, t in zip(observed.mean, y)
        ]
    )
    assert naive.mean().item() == pytest.approx(2.0 * (1.0 - share), abs=0.02)
    standard_error = slopes.std().item() / math.sqrt(60)
    assert abs(slopes.mean().item() - 2.0) < 4.0 * standard_error < 0.08


def test_exact_inputs_next_to_a_noisy_one() -> None:
    torch.manual_seed(1)
    root = torch.linalg.cholesky(0.5 * torch.eye(3, dtype=DTYPE) + 0.5)
    clean = torch.randn(4000, 3, dtype=DTYPE) @ root.T
    y = clean @ torch.tensor([1.0, -1.0, 0.5], dtype=DTYPE) + 0.1 * torch.randn(4000, dtype=DTYPE)
    sigma = torch.tensor([0.8, 0.0, 0.0], dtype=DTYPE)
    x = Normal(clean + sigma * torch.randn_like(clean), sigma, validate_args=False)
    corrected = simex(lambda z: ols(z, y), x, n_replicates=100)["estimate"]
    # The moment estimator, which knows that the model is linear.
    w = x.mean - x.mean.mean(0)
    moments = torch.linalg.solve(w.T @ w - 4000 * sigma.square().diag(), w.T @ (y - y.mean()))
    assert (ols(x.mean, y) - moments).abs().max() > 0.3
    assert (corrected - moments).abs().max() < 0.03


def test_quadratic_extrapolation_is_exact_for_a_fourth_moment() -> None:
    # E[(w + sqrt(L) e)^4] = 3 (1 + (1 + L) s^2)^2 is a parabola in L.
    torch.manual_seed(2)
    clean = torch.randn(200_000, dtype=DTYPE)
    x = Normal(clean + 0.7 * torch.randn_like(clean), 0.7)
    fit = simex(lambda z: (z**4).mean(), x, levels=(0.0, 1.0, 2.0), extrapolant="quadratic")
    expected = 3.0 * (1.0 + (1.0 + fit["levels"]) * 0.49) ** 2
    torch.testing.assert_close(fit["curve"], expected, rtol=0.03, atol=0)
    assert fit["estimate"].item() == pytest.approx(3.0, abs=0.1)
    # The curve goes through three points, so the estimate is that of Lagrange at -1.
    lagrange = 3.0 * fit["curve"][0] - 3.0 * fit["curve"][1] + fit["curve"][2]
    assert fit["estimate"].item() == pytest.approx(lagrange.item(), rel=1e-10)


def test_noise_of_every_row_is_used() -> None:
    torch.manual_seed(3)
    seen: list[Tensor] = []

    def record(x: Tensor) -> Tensor:
        seen.append(x)
        return x.sum()

    w = 10.0 * torch.randn(4, 2, dtype=DTYPE)
    root = torch.randn(4, 2, 2, dtype=DTYPE)
    noise = root @ root.mT + 0.1 * torch.eye(2, dtype=DTYPE)
    simex(record, MultivariateNormal(w, noise), levels=(0.0, 2.0), n_replicates=20_000)
    added = torch.stack([x for x in seen if not torch.equal(x, w)]) - w
    scatter = torch.einsum("sni,snj->nij", added, added) / len(added)
    torch.testing.assert_close(scatter, 2.0 * noise, rtol=0.05, atol=0.05)
    torch.testing.assert_close(added.mean(0), torch.zeros_like(w), atol=1e-12, rtol=0)  # pairs


def test_an_estimator_that_seeds_itself() -> None:
    torch.manual_seed(4)
    x = Normal(torch.randn(50, dtype=DTYPE), 0.3)
    draws: list[Tensor] = []

    def seeded(z: Tensor) -> Tensor:
        torch.manual_seed(0)
        draws.append(z)
        return torch.rand(()) + z.mean()

    simex(seeded, x, n_replicates=4)
    noisiest = [z for z in draws if (z - x.mean).abs().max() > 0]
    assert len({round(float(z[0]), 9) for z in noisiest}) == len(noisiest)
    before = torch.random.get_rng_state()
    simex(lambda z: torch.rand(()) + z.mean(), Normal(x.mean, 0.0, validate_args=False))
    after = torch.random.get_rng_state()
    assert not torch.equal(before, after)  # the noise comes from the global generator


def test_the_structure_of_the_estimate_is_kept() -> None:
    torch.manual_seed(5)
    x = Normal(torch.randn(100), 0.2)
    fit = simex(lambda z: {"moments": [z.mean(), z.var()], "cube": z[:3] ** 3}, x)
    assert fit["estimate"]["moments"][1].shape == () and fit["estimate"]["cube"].shape == (3,)
    assert fit["curve"]["cube"].shape == (5, 3) and fit["curve"]["cube"].dtype == torch.float32
    # The mean does not depend on the noise, so there is nothing to correct.
    torch.testing.assert_close(fit["estimate"]["moments"][0], x.mean.mean())


def test_an_estimator_may_return_numbers_and_arrays() -> None:
    torch.manual_seed(5)
    x = Normal(torch.randn(100, dtype=DTYPE), 0.2)
    want = simex(lambda z: (z.var(), z[:3] ** 3), x)
    torch.manual_seed(5)
    x = Normal(torch.randn(100, dtype=DTYPE), 0.2)
    got = simex(lambda z: (float(z.var()), z.numpy()[:3] ** 3), x)
    torch.testing.assert_close(got["estimate"], want["estimate"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got["curve"], want["curve"], rtol=1e-12, atol=1e-12)


def test_a_network_predicts_at_clean_inputs() -> None:
    torch.manual_seed(6)
    clean = 4.0 * torch.rand(2000, dtype=DTYPE) - 2.0
    y = clean.square() + 0.1 * torch.randn_like(clean)
    x = Normal(clean + 0.5 * torch.randn_like(clean), 0.5)
    grid = torch.linspace(-1.5, 1.5, 31, dtype=DTYPE)

    def curve(z: Tensor) -> Tensor:
        """Least squares on powers, then predictions at the clean grid."""
        powers = torch.arange(5)
        design = z.unsqueeze(-1) ** powers
        return grid.unsqueeze(-1) ** powers @ torch.linalg.lstsq(design, y).solution

    error = (curve(x.mean) - grid.square()).square().mean().sqrt()
    for extrapolant in ("reliability", "quadratic"):
        corrected = simex(curve, x, extrapolant=extrapolant)["estimate"]
        assert (corrected - grid.square()).square().mean().sqrt() < 0.6 * error


def test_errors() -> None:
    x = Normal(torch.randn(20), 0.1)
    with pytest.raises(TypeError, match=r"such as Normal\(w, sigma\), got Tensor"):
        simex(torch.mean, x.mean)
    with pytest.raises(ValueError, match="even number"):
        simex(torch.mean, x, n_replicates=3)
    with pytest.raises(ValueError, match="distinct numbers from 0 up"):
        simex(torch.mean, x, levels=(0.0, -0.5))
    with pytest.raises(ValueError, match="needs at least 3 levels"):
        simex(torch.mean, x, levels=(0.0, 1.0), extrapolant="quadratic")
    with pytest.raises(ValueError, match="'reliability' or 'quadratic', got 'linear'"):
        simex(torch.mean, x, extrapolant="linear")
    with pytest.raises(ValueError, match="no signal is left"):
        simex(torch.mean, Normal(x.mean, 5.0))
    with pytest.raises(ValueError, match="at least 2 rows, got 1"):
        simex(torch.mean, Normal(torch.zeros(1), 0.1))
