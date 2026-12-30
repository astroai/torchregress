"""Values outside the support: density 0, a CDF of 0 below it and 1 above it.

torch refuses such a value when it validates its arguments and returns anything (NaN, or a
positive density) when it does not, so every test runs both ways.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.distributions as D
from scipy import integrate, stats
from torch import Tensor

import torchregress.metrics as M
from torchregress.calibration import PITCalibrator
from torchregress.distributions import censor, contains, convolve, interval, mixture, truncate
from torchregress.distributions._support import log_density, unchecked
from torchregress.distributions._univariate import _cdf, _log_cdf, _log_sf
from torchregress.losses import DistributionNLLLoss

F64 = torch.float64
_TEN_TIMES = D.AffineTransform(0.0, 10.0)


def _p(*values: float) -> list[Tensor]:
    return [torch.tensor([v], dtype=F64) for v in values]


FAMILIES = {
    "lognormal": (D.LogNormal(*_p(0.2, 0.5)), stats.lognorm(0.5, scale=math.exp(0.2))),
    "gamma": (D.Gamma(*_p(2.0, 1.5)), stats.gamma(2.0, scale=1 / 1.5)),
    "exponential": (D.Exponential(*_p(1.2)), stats.expon(scale=1 / 1.2)),
    "beta": (D.Beta(*_p(2.0, 3.0)), stats.beta(2.0, 3.0)),
    "uniform": (D.Uniform(*_p(0.5, 2.0)), stats.uniform(0.5, 1.5)),
    "half_normal": (D.HalfNormal(*_p(1.0)), stats.halfnorm()),
    "half_cauchy": (D.HalfCauchy(*_p(1.0)), stats.halfcauchy()),
    "weibull": (D.Weibull(*_p(1.5, 1.5)), stats.weibull_min(1.5, scale=1.5)),
    "inverse_gamma": (D.InverseGamma(*_p(3.0, 2.0)), stats.invgamma(3.0, scale=2.0)),
    "pareto": (D.Pareto(*_p(1.0, 3.0)), stats.pareto(3.0)),
    "chi2": (D.Chi2(*_p(3.0)), stats.chi2(3.0)),
    "logit_normal": (
        D.TransformedDistribution(D.Normal(*_p(0.0, 1.0)), [D.SigmoidTransform()]),
        None,
    ),
}
X = np.array([-1.0, 0.3, 0.7, 1.4, 5.0])
XT = torch.as_tensor(X).unsqueeze(-1)  # [5, 1]


def _reference(name: str):
    """``(pdf, cdf)`` of the family, as functions of numpy arrays."""
    ref = FAMILIES[name][1]
    if ref is not None:
        return ref.pdf, ref.cdf

    def pdf(x):
        x = np.asarray(x, dtype=float)
        ok = (x > 0) & (x < 1)
        z = np.where(ok, x, 0.5)
        return np.where(ok, stats.norm.pdf(np.log(z / (1 - z))) / (z * (1 - z)), 0.0)

    def cdf(x):
        z = np.clip(np.asarray(x, dtype=float), 1e-300, 1 - 1e-16)
        return stats.norm.cdf(np.log(z / (1 - z)))

    return pdf, cdf


@pytest.fixture(params=[False, True], ids=["unchecked", "validated"])
def _validation(request):
    D.Distribution.set_default_validate_args(request.param)


def _close(got: Tensor, want, atol: float = 1e-9) -> None:
    np.testing.assert_allclose(got.squeeze(-1).numpy(), want, atol=atol, rtol=1e-7)


@pytest.mark.usefixtures("_validation")
@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_operators_outside_the_support(name: str) -> None:
    dist, (pdf, cdf) = FAMILIES[name][0], _reference(name)
    _close(log_density(dist, XT).exp(), pdf(X))
    _close(_cdf(dist, XT), cdf(X))
    _close(_log_cdf(dist, XT).exp(), cdf(X))
    _close(_log_sf(dist, XT).exp(), 1 - cdf(X))

    other = D.Normal(*_p(0.5, 2.0))
    mix = mixture([dist, other])
    _close(mix.log_prob(XT).exp(), 0.5 * (pdf(X) + stats.norm.pdf(X, 0.5, 2.0)))
    _close(mix.cdf(XT), 0.5 * (cdf(X) + stats.norm.cdf(X, 0.5, 2.0)))

    cut, mass = truncate(dist, -1.0, 3.0), cdf(3.0)
    _close(cut.log_prob(XT).exp(), np.where(X <= 3.0, pdf(X), 0.0) / mass)
    _close(cut.cdf(XT), np.minimum(cdf(X) / mass, 1.0))

    low = torch.tensor([0.6], dtype=F64)
    _close(censor(dist, low=low).log_prob(low).exp()[None], cdf(np.array([0.6])))
    _close(censor(dist, low=-1.0).log_prob(XT[1:]).exp(), pdf(X[1:]))


@pytest.mark.usefixtures("_validation")
@pytest.mark.parametrize("name", ["lognormal", "gamma", "beta", "half_normal", "uniform"])
def test_noise_moves_mass_over_the_edge(name: str) -> None:
    """``y + noise`` can be observed below the support of ``y``."""
    dist, (pdf, cdf) = FAMILIES[name][0], _reference(name)
    x, s = np.array([-0.2, -0.05, 0.05, 0.3, 1.02]), 0.1
    noisy = convolve(dist, D.Normal(*_p(0.0, s)))

    def smooth(f, v):
        nodes = np.unique(np.clip([v - 1, v - 0.5, 0.0, 0.5, 1.0, 2.0, v + 0.5], v - 1, v + 1))
        return sum(
            integrate.quad(lambda u: f(u) * stats.norm.pdf(v - u, 0, s), a, b, epsabs=1e-10)[0]
            for a, b in zip(nodes[:-1], nodes[1:], strict=True)
        )

    at = torch.as_tensor(x).unsqueeze(-1)
    _close(noisy.log_prob(at).exp(), [smooth(pdf, v) for v in x], atol=2e-2)
    _close(noisy.cdf(at), [smooth(cdf, v) for v in x], atol=2e-3)


def _rows() -> tuple[Tensor, Tensor, dict[str, D.Distribution]]:
    torch.manual_seed(0)
    mu = torch.randn(6, dtype=F64, requires_grad=True)
    s = torch.full((6,), 0.4, dtype=F64, requires_grad=True)
    ln = D.LogNormal(mu, s)
    shifted = [D.ExpTransform(), D.AffineTransform(-0.7, 2.0)]
    return (
        mu,
        s,
        {
            "lognormal": ln,
            "mixture": mixture([ln, D.Normal(mu, 1.0)]),
            "positive_mixture": mixture([ln, D.Gamma(s.exp(), 1.0)]),
            "convolution": convolve(ln, D.Normal(torch.zeros(6, dtype=F64), 0.1)),
            "truncation": truncate(ln, 0.1, 5.0),
            "censoring": censor(ln, low=torch.full((6,), 0.6, dtype=F64)),
            "shifted_exp": D.TransformedDistribution(D.Normal(mu, s), shifted),
        },
    )


@pytest.mark.parametrize("name", sorted(_rows()[2]))
def test_gradients_stay_finite_beside_rows_outside_the_support(name: str) -> None:
    mu, s, dists = _rows()
    y = torch.tensor([-1.0, 0.5, 2.0, 0.0, 1.0, 9.0], dtype=F64)
    lp = log_density(dists[name], y)
    assert not bool(lp.isnan().any())
    assert bool(log_density(dists[name], torch.full_like(y, math.nan)).isnan().all())
    ok = torch.isfinite(lp)
    for grad in torch.autograd.grad(lp[ok].sum(), [mu, s]):
        assert bool(torch.isfinite(grad).all())


def test_the_checks_of_torch_stay_off_until_the_last_thread_is_done() -> None:
    """torch has one switch for all threads, and a check refuses a value that is missing."""
    D.Distribution.set_default_validate_args(True)
    first, second = unchecked(), unchecked()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert not D.Distribution._validate_args
    second.__exit__(None, None, None)
    assert D.Distribution._validate_args


def test_a_loss_names_the_rows_it_cannot_score_and_the_metric_is_infinite() -> None:
    y = torch.tensor([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=F64)
    _, _, dists = _rows()
    loss = DistributionNLLLoss(D.LogNormal)
    for name in ("lognormal", "positive_mixture", "truncation"):
        with pytest.raises(ValueError, match="1 of 6 rows have a target outside the support"):
            loss(dists[name], y)
        assert torch.isinf(M.nll(dists[name], y, reduction="none")).tolist() == [True] + [False] * 5
        assert M.nll(dists[name], y).item() == math.inf
        assert math.isfinite(M.nll(dists[name], y, mask=y > 0).item())
        assert math.isfinite(M.nll(dists[name], y, weights=(y > 0).double()).item())
    assert bool(torch.isfinite(loss(dists["mixture"], y)))  # the Normal covers every value
    # under torch.compile, which cannot stop on a value, such a row costs infinity
    fn = torch.compile(lambda d, y: loss(d, y), fullgraph=True, backend="eager")
    pred = D.LogNormal(torch.zeros(6), 1.0, validate_args=False)
    assert float(fn(pred, y.float())) == math.inf


@pytest.mark.parametrize("a", [0.5, 2.0])
def test_a_gamma_or_beta_target_at_the_end_of_the_support_is_refused(a: float) -> None:
    """The density there is infinite (a < 1) or zero, so the loss would be infinite."""
    for pred, end in ((D.Gamma(a, 1.0), 0.0), (D.Beta(a, a), 0.0), (D.Beta(a, a), 1.0)):
        y = torch.tensor([0.5, end, 0.5])
        with pytest.raises(ValueError, match="outside the support"):
            DistributionNLLLoss(type(pred))(pred.expand([3]), y)
        assert float(M.nll(pred.expand([3]), y)) == math.inf
        assert float(_cdf(pred.expand([1]), torch.tensor([end]))) == end


def test_masked_entries_may_lie_anywhere() -> None:
    pred = D.Independent(D.LogNormal(torch.zeros(3, 2, dtype=F64), 1.0), 1)
    y = torch.tensor([[1.0, -1.0], [1.0, 1.0], [float("nan"), 1.0]], dtype=F64)
    mask = torch.tensor([[True, False], [True, True], [False, True]])
    one = -float(stats.lognorm(1.0).logpdf(1.0))
    assert float(M.nll(pred, y, mask=mask)) == pytest.approx((one + 2 * one + one) / 3)
    mask = torch.tensor([[True, True], [True, True], [False, True]])
    with pytest.raises(ValueError, match="1 of 3 rows"):
        DistributionNLLLoss(D.LogNormal)(pred, y, mask=mask)
    assert torch.isinf(M.nll(pred, y, mask=mask, reduction="none")).tolist() == [True, False, False]


@pytest.mark.parametrize("squash", [D.SigmoidTransform(), D.SoftplusTransform()])
def test_a_masked_row_of_a_transformed_prediction(squash: D.Transform) -> None:
    pred = D.TransformedDistribution(D.Normal(torch.zeros(3), 1.0), [squash, _TEN_TIMES])
    y, mask = torch.tensor([2.0, float("nan"), 7.0]), torch.tensor([True, False, True])
    want = -pred.log_prob(y.nan_to_num(1.0))[mask].mean()
    torch.testing.assert_close(M.nll(pred, y, mask=mask), want)


def test_a_recalibrated_positive_prediction_stays_positive() -> None:
    torch.manual_seed(0)
    y = D.Gamma(3.0, 2.0).sample((4000,)).double()
    new = PITCalibrator().fit(D.LogNormal(torch.zeros(4000, dtype=F64), 0.8), y)(
        D.LogNormal(torch.zeros(1, dtype=F64), 0.8)
    )
    assert float(new.log_prob(torch.tensor([-1.0]))) == -math.inf
    assert float(new.cdf(torch.tensor([-1.0]))) == 0.0
    x = torch.linspace(1e-4, 40, 400_001, dtype=F64)
    assert float(torch.trapezoid(new.log_prob(x).exp(), x)) == pytest.approx(1.0, abs=1e-3)


def test_beta_predictions_have_intervals() -> None:
    a, b = torch.tensor([2.0, 0.7], dtype=F64), torch.tensor([3.0, 4.0], dtype=F64)
    pred = D.Beta(a, b)
    lower, upper = interval(pred, alpha=0.1)
    np.testing.assert_allclose(lower, stats.beta.ppf(0.05, a, b), rtol=1e-6)
    np.testing.assert_allclose(upper, stats.beta.ppf(0.95, a, b), rtol=1e-6)
    assert contains(pred, torch.tensor([0.4, 1.5]), alpha=0.1).tolist() == [True, False]
