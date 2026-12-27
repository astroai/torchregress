"""Sums with noise, by relations that hold for every law.

Where ``loc`` moves all of a law and ``scale`` stretches it, the sum with noise of scale ``sigma``
has ``dF/dloc = -p`` and ``scale dF/dscale + sigma dF/dsigma + (y - loc) p = 0``. This is hard for a
rule with nodes if the density is infinite at an end that moves, or for the image of another law.
"""

from collections.abc import Callable

import pytest
import torch
import torch.distributions as D
from torch import Tensor
from torch.distributions import AffineTransform, Distribution, ExpTransform, PowerTransform
from torch.testing import assert_close

from torchregress.calibration import PITCalibrator
from torchregress.distributions import Histogram, cdf, convolve, operators, propagate, truncate
from torchregress.distributions._quadrature import crps_by_quadrature
from torchregress.metrics import crps

F64 = torch.float64
_ZERO = torch.zeros(400, dtype=F64)
_DRAWS = torch.randn(400, dtype=F64, generator=torch.Generator().manual_seed(1))
# Makes predictions 1.9 times as wide: the density is infinite at the ends of a law that has some.
WIDER = PITCalibrator().fit(D.Normal(_ZERO, 1.0), 1.9 * _DRAWS)

Law = Callable[[Tensor, Tensor], Distribution]


def _of(law: Callable[[Tensor], Distribution], sign: float = 1.0) -> Law:
    """``loc + scale X`` for the ``X`` that ``law`` makes from a tensor of ones."""
    return lambda loc, scale: propagate(
        AffineTransform(loc, sign * scale), law(torch.ones_like(loc.detach()))
    )


def _bins(loc: Tensor, scale: Tensor) -> Distribution:
    edges = loc[:, None] + scale[:, None] * loc.new_tensor([0.0, 0.5, 1.0, 2.0])
    return Histogram(edges, loc.new_tensor([0.2, 0.5, 0.3]).expand(len(loc), 3))


STEEP: dict[str, Law] = {
    "gamma(0.1)": _of(lambda one: D.Gamma(0.1 * one, 1.0)),
    "gamma(0.3)": _of(lambda one: D.Gamma(0.3 * one, 1.0)),
    "minus gamma(0.3)": _of(lambda one: D.Gamma(0.3 * one, 1.0), -1.0),
    "beta(0.3, 0.5)": _of(lambda one: D.Beta(0.3 * one, 0.5)),
    "beta(2, 0.3)": _of(lambda one: D.Beta(2.0 * one, 0.3)),
    "calibrated uniform": lambda loc, scale: WIDER(D.Uniform(loc, loc + scale)),
    "calibrated truncation": lambda loc, scale: WIDER(truncate(D.Normal(loc, scale), low=loc)),
    "calibrated histogram": lambda loc, scale: WIDER(_bins(loc, scale)),
}
IMAGES: dict[str, Law] = {
    "log-normal": _of(lambda one: D.LogNormal(0.0 * one, 1.0)),
    "exp(Student-t)": _of(lambda one: propagate(ExpTransform(), D.StudentT(5.0 * one, 0.0, 0.3))),
    "tanh(normal)": _of(lambda one: propagate(D.TanhTransform(), D.Normal(0.0 * one, 1.0))),
    "1 / gamma(0.5)": _of(lambda one: propagate(PowerTransform(-one[:1]), D.Gamma(0.5 * one, 1.0))),
    "inverse gamma(3)": _of(lambda one: D.InverseGamma(3.0 * one, one)),
    "truncation squared": _of(
        lambda one: propagate(PowerTransform(2.0 * one[:1]), truncate(D.Normal(one, 0.5), low=0.0))
    ),
}
LAWS = STEEP | IMAGES
NOISES: dict[str, Callable[[Tensor], Distribution]] = {
    "normal": lambda s: D.Normal(torch.zeros_like(s), s),
    "Laplace": lambda s: D.Laplace(torch.zeros_like(s), s),
    "gamma(2)": lambda s: D.Gamma(torch.full_like(s, 2.0), 1.0 / s),
}


def _rows(dtype: torch.dtype) -> list[Tensor]:
    """``loc``, ``scale``, ``sigma`` and ``y``: targets exactly at the ends that most of the laws
    have, and near them, for laws much narrower and much wider than the noise."""
    grid = [[0.0, 3.02], [0.01, 1.0, 100.0], [0.0, 1.0], [0.0, -1.0, 0.5, 3.0]]
    axes = torch.meshgrid(*(torch.tensor(v, dtype=F64) for v in grid), indexing="ij")
    loc, scale, at, e = (t.flatten() for t in axes)
    rows = (loc, scale, torch.ones_like(loc), loc + scale * at + e)
    return [t.to(dtype).requires_grad_() for t in rows]


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("name", LAWS)
def test_slopes_of_the_density_and_the_cdf(name: str, noise: str, dtype: torch.dtype) -> None:
    loc, scale, sigma, y = rows = _rows(dtype)
    law = convolve(LAWS[name](loc, scale), NOISES[noise](sigma))
    log_p = law.log_prob(y)
    some, p, z = log_p > -30.0, log_p.detach().exp(), y - loc
    slopes = torch.autograd.grad(log_p[some].sum(), rows, retain_graph=True)
    by_loc, by_scale, by_sigma, by_y = slopes
    size = 1.0 + by_y.abs()
    wrong = [(by_loc + by_y) / size, (scale * by_scale + sigma * by_sigma + z * by_y + 1.0) / size]
    slopes = torch.autograd.grad(cdf(law, y)[some].sum(), rows)
    by_loc, by_scale, by_sigma, by_y = (t / p for t in slopes)
    wrong += [by_loc + 1.0, by_y - 1.0, (scale * by_scale + sigma * by_sigma + z) / (1.0 + z.abs())]
    for error in wrong:
        assert error[some].abs().max() < 5e-3


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("name", [name for name in LAWS if name != "1 / gamma(0.5)"])  # no mean
def test_crps_with_normal_noise(name: str, dtype: torch.dtype, monkeypatch) -> None:
    """By its slopes, and against the integral of the CDF, which takes about fifty times as long:
    no row goes there on its own."""
    monkeypatch.setattr(operators, "crps_by_quadrature", None)
    loc, scale, sigma, y = rows = _rows(dtype)
    law = convolve(LAWS[name](loc, scale), D.Normal(torch.zeros_like(sigma), sigma))
    score, below = crps(law, y, reduction="none"), cdf(law, y).detach()
    by_loc, by_scale, by_sigma, by_y = torch.autograd.grad(score.sum(), rows)
    assert_close(by_loc, 1.0 - 2.0 * below, rtol=0, atol=2e-4)
    assert_close(by_y, 2.0 * below - 1.0, rtol=0, atol=2e-4)
    stretch = scale * by_scale + sigma * by_sigma + (y - loc) * by_y
    assert_close(stretch, score, rtol=4e-3, atol=0)
    loc, scale, sigma, y, score = (t[::4].detach() for t in (loc, scale, sigma, y, score))
    law = convolve(LAWS[name](loc, scale), D.Normal(torch.zeros_like(sigma), sigma))
    assert_close(score, crps_by_quadrature(law, y), rtol=5e-4, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize(
    ("law", "sigma", "y"),
    [
        (D.LogNormal(0.0, 1.0), 0.3, 1e4),  # an outlier
        (D.LogNormal(0.0, 0.3), 0.05, 100.0),
        (D.LogNormal(9.0, 1.0), 1e-4, 8e3),  # noise near the rounding of the target
    ],
)
def test_noise_that_changes_nothing(
    law: Distribution, sigma: float, y: float, dtype: torch.dtype
) -> None:
    at = torch.tensor([y], dtype=dtype, requires_grad=True)
    law = D.LogNormal(law.loc.to(dtype), law.scale.to(dtype))
    noisy = convolve(law, D.Normal(torch.zeros(1, dtype=dtype), sigma))
    found, want = noisy.log_prob(at), law.log_prob(at)
    assert_close(found, want, rtol=1e-5, atol=0)
    slopes = (torch.autograd.grad(log_p, at)[0] for log_p in (found, want))
    assert_close(*slopes, rtol=1e-2, atol=1e-4)


def test_a_histogram_with_the_same_probabilities_for_all_rows() -> None:
    edges = torch.arange(4.0) * torch.tensor([[1.0], [2.0], [30.0]])
    probs, y = torch.tensor([0.2, 0.5, 0.3]), torch.tensor([0.0, 1.0, 40.0])
    noise = D.Normal(torch.zeros(3), 0.6)
    shared, own = (convolve(Histogram(edges, p), noise) for p in (probs, probs.expand(3, 3)))
    assert_close(crps(shared, y, reduction="none"), crps(own, y, reduction="none"))
