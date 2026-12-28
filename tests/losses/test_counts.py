"""Losses for counts and amounts: Tweedie deviances, and counts read out with noise."""

from __future__ import annotations

import math

import mpmath
import pytest
import torch
from scipy.stats import poisson
from sklearn.metrics import mean_tweedie_deviance

from torchregress.distributions import Empirical
from torchregress.losses import PoissonGaussianLoss, TweedieLoss
from torchregress.metrics import crps

F64 = torch.float64


# --- Tweedie ----------------------------------------------------------------------------------


@pytest.mark.parametrize("p", [0, 1, 1.5, 2, 3])
def test_tweedie_is_the_deviance_of_scikit_learn(p) -> None:
    torch.manual_seed(0)
    y, mu = torch.rand(20, dtype=F64) + 0.1, torch.rand(20, dtype=F64) + 0.1
    if p < 2:
        y[:5] = 0.0
    want = mean_tweedie_deviance(y.numpy(), mu.numpy(), power=p)
    assert TweedieLoss(p, log_input=False)(mu, y).item() == pytest.approx(want, rel=1e-12)
    assert TweedieLoss(p)(mu.log(), y).item() == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("p", [0, 1, 1.5, 2, 3])
def test_tweedie_is_lowest_at_the_mean(p) -> None:
    torch.manual_seed(0)
    y = torch.rand(50, dtype=F64) + 0.01
    eta = y.mean().log().requires_grad_()
    TweedieLoss(p)(eta.expand(50), y).backward()
    assert eta.grad.abs().item() < 1e-12


def test_tweedie_refuses_targets_and_powers_without_a_distribution() -> None:
    with pytest.raises(ValueError, match="no Tweedie distribution"):
        TweedieLoss(0.5)
    with pytest.raises(ValueError, match="needs positive targets"):
        TweedieLoss(2)(torch.zeros(2), torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="needs nonnegative targets"):
        TweedieLoss(1.5)(torch.zeros(2), torch.tensor([-1.0, 1.0]))
    y = torch.tensor([1.0, -5.0])
    assert TweedieLoss(1.5)(torch.zeros(2), y, mask=y > 0).isfinite()


# --- Poisson counts with Gaussian read noise ---------------------------------------------------


def _nll(y, rate, read_noise_variance=1.0, gain=1.0, offset=0.0) -> torch.Tensor:
    detector = {"gain": gain, "offset": offset, "read_noise_variance": read_noise_variance}
    detector = {k: torch.as_tensor(v, dtype=y.dtype) for k, v in detector.items()}
    return PoissonGaussianLoss(reduction="none")(rate, y, **detector)


def _oracle_nll(y: float, rate: float, var: float, gain: float, offset: float) -> float:
    """Untruncated convolution NLL in 50-digit arithmetic.

    The sum runs over every count whose term exceeds 1e-60 of the largest one,
    walking outward from the joint mode, so nothing material is cut.
    """
    mpmath.mp.dps = 50
    y, lam, s, g, b = (mpmath.mpf(x) for x in (y, rate, var, gain, offset))

    def term(k: int) -> mpmath.mpf:
        log_p = k * mpmath.log(lam) - lam - mpmath.loggamma(k + 1) if lam > 0 else 0
        if lam == 0 and k > 0:
            return mpmath.mpf(0)
        return mpmath.exp(log_p - (y - g * k - b) ** 2 / (2 * s)) / mpmath.sqrt(2 * mpmath.pi * s)

    centre = max(0, int(float((y - b) / g)))
    start = max(0, int(min(float(lam), centre)))
    stop = int(max(float(lam), centre)) + 1
    peak = max(term(k) for k in range(start, stop + 1, max(1, (stop - start) // 200)))
    total = sum(term(k) for k in range(start, stop))
    k = stop
    while True:
        t = term(k)
        total += t
        if t < peak * mpmath.mpf("1e-60") and k > lam:
            break
        k += 1
    k = start - 1
    while k >= 0:
        t = term(k)
        total += t
        if t < peak * mpmath.mpf("1e-60") and k < lam:
            break
        k -= 1
    return float(-mpmath.log(total))


ORACLE_CASES = [
    # (y, rate, read_var, gain, offset)
    (0.0, 0.0, 1.0, 1.0, 0.0),
    (1.3, 0.0, 4.0, 1.0, 0.0),
    (0.4, 0.05, 1.0, 1.0, 0.0),
    (2.5, 2.0, 9.0, 1.0, 0.0),
    (-4.0, 2.0, 9.0, 1.0, 0.0),
    (7.0, 5.0, 0.01, 1.0, 0.0),
    (104.5, 3.0, 9.0, 2.0, 100.0),
    (181.0, 40.0, 9.0, 2.0, 100.0),
    (1050.0, 1000.0, 25.0, 1.0, 0.0),
    (3.0e4, 2.5e4, 100.0, 1.2, 50.0),
    # Far outliers: posterior window disjoint from the prior window.
    (500.0, 2.0, 1.0, 1.0, 0.0),
    (-300.0, 50.0, 4.0, 1.0, 0.0),
    (2000.0, 10.0, 100.0, 0.5, -20.0),
]


@pytest.mark.parametrize(("y", "rate", "var", "gain", "offset"), ORACLE_CASES)
def test_matches_high_precision_oracle(y, rate, var, gain, offset) -> None:
    want = _oracle_nll(y, rate, var, gain, offset)
    for dtype, rel in ((F64, 1e-6), (torch.float32, 3e-6)):
        y_, rate_ = torch.tensor([y], dtype=dtype), torch.tensor([rate], dtype=dtype)
        assert _nll(y_, rate_, var, gain, offset).item() == pytest.approx(want, rel=rel)


def test_float32_tracks_float64_at_large_rates() -> None:
    y = torch.tensor([1.0e4, 1.02e4, 9.8e3, 1.0e6 + 3.0])
    rate = torch.tensor([1.0e4, 1.0e4, 1.0e4, 1.0e6])
    got, ref = _nll(y, rate, 16.0), _nll(y.double(), rate.double(), 16.0)
    torch.testing.assert_close(got.double(), ref, rtol=1e-6, atol=1e-6)


def _gaussian_gap(rate: float, gain: float, offset: float, var: float) -> tuple[float, float]:
    """Max |NLL - Gaussian NLL| and the max after the first Edgeworth term, |z| <= 2.5."""
    sd = math.sqrt(gain**2 * rate + var)
    z = torch.linspace(-2.5, 2.5, 21, dtype=F64)
    y = gain * rate + offset + sd * z
    got = _nll(y, torch.full_like(y, rate), var, gain, offset)
    gauss = -torch.distributions.Normal(gain * rate + offset, sd).log_prob(y)
    skew = gain**3 * rate / sd**3
    edgeworth = gauss - torch.log1p(skew / 6 * (z**3 - 3 * z))
    return (got - gauss).abs().max().item(), (got - edgeworth).abs().max().item()


def test_gaussian_limit_at_high_counts() -> None:
    # N(g rate + b, g^2 rate + var) is the high-count limit; the gap is the
    # skewness term skew/6 He3(z) with skew ~ 1/sqrt(rate).
    gap_hi, edge_hi = _gaussian_gap(2.0e4, 1.5, 30.0, 25.0)
    gap_lo, _ = _gaussian_gap(50.0, 1.5, 30.0, 25.0)
    assert gap_hi < 1.1e-2
    assert edge_hi < 2e-4
    assert gap_lo > 10 * gap_hi


@pytest.mark.parametrize("rate", [0.3, 2.0, 7.5, 60.0])
def test_poisson_limit_on_integer_data(rate: float) -> None:
    var = 1e-6
    k = torch.arange(0, int(rate + 6 * math.sqrt(rate)) + 3, dtype=F64)
    lam = torch.full_like(k, rate, requires_grad=True)
    nll = _nll(k, lam, var)
    # sigma -> 0: N(k; k, var) contributes 1 / sqrt(2 pi var); other counts vanish.
    want = -torch.from_numpy(poisson.logpmf(k.numpy(), rate)) + 0.5 * math.log(2 * math.pi * var)
    torch.testing.assert_close(nll.detach(), want, rtol=1e-10, atol=1e-9)
    nll.sum().backward()
    torch.testing.assert_close(lam.grad, 1.0 - k / rate, rtol=1e-8, atol=1e-8)


def _grad_inputs() -> tuple[torch.Tensor, ...]:
    y = torch.tensor([2.5, -1.0, 40.0, 104.0, 500.0, -80.0, 0.3], dtype=F64)
    rate = torch.tensor([2.0, 0.7, 35.0, 3.0, 2.0, 30.0, 0.02], dtype=F64)
    var = torch.tensor([4.0, 1.0, 9.0, 9.0, 1.0, 4.0, 1.0], dtype=F64)
    gain = torch.tensor([1.0, 1.0, 1.2, 2.0, 1.0, 0.8, 1.0], dtype=F64)
    offset = torch.tensor([0.0, 0.5, -3.0, 100.0, 0.0, 0.0, 0.0], dtype=F64)
    return tuple(t.requires_grad_() for t in (y, rate, var, gain, offset))


def test_first_and_second_derivatives_also_for_outliers() -> None:
    inputs = _grad_inputs()  # the reading of 500 at a rate of 2 is 280 sigma out
    assert torch.autograd.gradcheck(_nll, inputs)
    assert torch.autograd.gradgradcheck(_nll, inputs, atol=1e-4)


def test_zero_rate_right_derivative() -> None:
    y = torch.tensor([0.0, 1.5, -2.0], dtype=F64)
    rate = torch.zeros(3, dtype=F64, requires_grad=True)
    detector = (2.0, 1.3, 0.1)
    _nll(y, rate, *detector).sum().backward()
    h = 1e-7
    fd = (_nll(y, torch.full_like(y, h), *detector) - _nll(y, rate.detach(), *detector)) / h
    torch.testing.assert_close(rate.grad, fd, rtol=1e-5, atol=1e-6)


def test_detector_values_of_the_module() -> None:
    rate = torch.tensor([[3.0, 40.0], [0.5, 8.0]], dtype=F64)
    y = torch.tensor([[104.5, 181.0], [99.0, 117.0]], dtype=F64)
    detector = {"gain": 2.0, "offset": 100.0, "read_noise_variance": 9.0, "reduction": "none"}
    want = _nll(y, rate, 9.0, 2.0, 100.0)
    torch.testing.assert_close(PoissonGaussianLoss(**detector)(rate, y), want)
    log_input = PoissonGaussianLoss(**detector, log_input=True)
    torch.testing.assert_close(log_input(rate.log(), y), want)


def test_detector_values_can_be_given_per_pixel() -> None:
    rate, y = torch.tensor([[2.0, 5.0]], dtype=F64), torch.tensor([[11.0, 18.0]], dtype=F64)
    var = torch.tensor([[1.0, 9.0]], dtype=F64)
    got = PoissonGaussianLoss(reduction="none")(
        rate,
        y,
        gain=torch.tensor(1.5, dtype=F64),
        offset=torch.tensor(8.0),
        read_noise_variance=var,
    )
    torch.testing.assert_close(got, _nll(y, rate, var, 1.5, 8.0))


def test_the_distribution_of_a_reading() -> None:
    torch.manual_seed(0)
    rate = torch.tensor([0.4, 6.0, 250.0], dtype=F64)
    d = PoissonGaussianLoss(gain=2.0, offset=10.0, read_noise_variance=4.0).distribution(rate)
    torch.testing.assert_close(d.mean, 10.0 + 2.0 * rate)
    torch.testing.assert_close(d.variance, 4.0 * rate + 4.0)
    draws = d.sample((20_000,))
    level = d.cdf(d.mean)
    torch.testing.assert_close((draws <= d.mean).double().mean(0), level, atol=0.015, rtol=0)
    torch.testing.assert_close(d.cdf(d.icdf(torch.tensor(0.975, dtype=F64))), 0.975 + 0 * rate)
    score = crps(d, draws[0], reduction="none")
    want = crps(Empirical(draws), draws[0], reduction="none")
    torch.testing.assert_close(score, want, rtol=0.03, atol=0.02)


def test_the_same_cost_for_every_rate() -> None:
    """32 terms per pixel: a rate of 1e6 with a wide read noise takes no more memory."""
    sizes = []
    for rate in (0.5, 1e6):
        y = torch.full((100,), rate, dtype=F64, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: sizes[-1].append(t.numel()) or t, lambda t: t
        ):
            sizes.append([])
            _nll(y, torch.full_like(y, rate), 1e4)
    assert max(sizes[0]) == max(sizes[1]) == 3200


def test_masked_rate_may_be_anything() -> None:
    rate = torch.tensor([2.0, math.nan, 5.0, -3.0], dtype=F64, requires_grad=True)
    y = torch.tensor([1.0, math.nan, 6.0, 1.0], dtype=F64)
    keep = torch.tensor([True, False, True, False])
    loss = PoissonGaussianLoss()(rate, y, mask=keep)
    want = _nll(y[keep], rate.detach()[keep]).mean()
    torch.testing.assert_close(loss.detach(), want)
    loss.backward()
    assert rate.grad.isfinite().all() and (rate.grad[~keep] == 0).all()


def test_maximum_likelihood_recovers_the_rate_and_the_read_noise() -> None:
    gen = torch.Generator().manual_seed(1)
    counts = torch.poisson(torch.full((4000,), 3.0, dtype=F64), generator=gen)
    y = 2.0 * counts + 10.0 + math.sqrt(6.0) * torch.randn(4000, generator=gen, dtype=F64)
    log_rate = torch.zeros((), dtype=F64, requires_grad=True)
    loss = PoissonGaussianLoss(2.0, 10.0, learn_read_noise=True, log_input=True).double()
    assert [name for name, _ in loss.named_parameters()] == ["log_read_noise_variance"]
    optimizer = torch.optim.LBFGS([log_rate, *loss.parameters()], max_iter=100)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        value = loss(log_rate.expand_as(y), y)
        value.backward()
        return value

    optimizer.step(closure)
    assert log_rate.exp().item() == pytest.approx(3.0, rel=0.05)
    assert loss.log_read_noise_variance.exp().item() == pytest.approx(6.0, rel=0.15)


def test_gain_and_offset_can_be_learned() -> None:
    loss = PoissonGaussianLoss(1.5, 2.0, 4.0, learn_gain=True, learn_offset=True)
    assert {name for name, _ in loss.named_parameters()} == {"log_gain", "offset"}
    loss(torch.tensor([3.0, 9.0]), torch.tensor([5.0, 17.0])).backward()
    assert all(p.grad is not None and p.grad.isfinite() for p in loss.parameters())


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"gain": 0.0}, "gain"),
        ({"read_noise_variance": -1.0}, "read_noise_variance"),
    ],
)
def test_invalid_settings_raise(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        PoissonGaussianLoss(**kwargs)
    one = torch.ones(1)
    with pytest.raises(ValueError, match=message):
        PoissonGaussianLoss()(one, one, **{k: torch.tensor(v) for k, v in kwargs.items()})


def test_a_negative_rate_raises() -> None:
    with pytest.raises(ValueError, match="y_pred must be non-negative"):
        PoissonGaussianLoss()(torch.tensor([-1.0]), torch.tensor([0.0]))
