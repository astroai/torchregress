"""Recalibrators of several targets: one scale per target, and the latent norm."""

from __future__ import annotations

import math

import pytest
import torch
from scipy.stats import chi, kstest
from torch import Tensor
from torch.distributions import Distribution, Independent, MultivariateNormal, StudentT

from torchregress.distributions import Empirical, QuantileDistribution, mixture, tree_map
from torchregress.joint import (
    LatentRecalibrator,
    ScaleRecalibrator,
    as_joint,
)
from torchregress.joint._heads import EnergyHead
from torchregress.metrics import hpd_level, nll
from torchregress.models import create_flow_model

F64 = torch.float64
D = 3
_A = torch.randn(D, D, generator=torch.Generator().manual_seed(99), dtype=F64)
CHOL = torch.linalg.cholesky(_A @ _A.mT / D + torch.eye(D, dtype=F64))


def _data(n: int, seed: int, stretch: Tensor | float = 1.0) -> tuple[MultivariateNormal, Tensor]:
    """Targets ``N(mu_i, L L^T)`` and predictions whose residuals are ``stretch`` times as wide."""
    gen = torch.Generator().manual_seed(seed)
    mean = torch.randn(n, D, generator=gen, dtype=F64)
    y = mean + torch.randn(n, D, generator=gen, dtype=F64) @ CHOL.mT
    stretch = torch.as_tensor(stretch, dtype=F64)
    return MultivariateNormal(mean, scale_tril=stretch.reshape(-1, 1) * CHOL), y


def _nll(pred: Distribution, y: Tensor) -> float:
    return float(nll(pred, y))


def _latent_error(pred: Distribution, y: Tensor) -> float:
    """Largest distance of the latent norms from the chi distribution."""
    return float(kstest(as_joint(pred).to_latent(y).norm(dim=-1), "chi", args=(y.shape[-1],))[0])


# -- one scale per target ------------------------------------------------------

STRETCH = torch.tensor([0.5, 1.0, 2.0])


def test_variance_scales_are_the_standardized_residuals():
    (cal, y), (test, y_test) = _data(4000, 1, STRETCH), _data(4000, 2, STRETCH)
    recal = ScaleRecalibrator().fit(cal, y)
    expected = ((y - cal.mean) / cal.stddev).square().mean(0).sqrt()
    torch.testing.assert_close(recal.scale_, expected)
    out = as_joint(recal(test))
    assert out.has_density and out.has_latent and out.exact_marginals
    cov = expected.unsqueeze(-1) * test.covariance_matrix * expected
    reference = MultivariateNormal(test.mean, cov)
    torch.testing.assert_close(out.mean, test.mean)
    torch.testing.assert_close(out.covariance_matrix, cov)
    torch.testing.assert_close(out.log_prob(y_test), reference.log_prob(y_test))
    assert _nll(out, y_test) < _nll(test, y_test) - 0.1


def test_nll_scales_maximize_the_likelihood():
    cal, y = _data(4000, 1, STRETCH)
    recal = ScaleRecalibrator("nll").fit(cal, y)
    log_s = recal.scale_.log().requires_grad_()
    s = log_s.exp()
    scaled = MultivariateNormal(cal.mean, scale_tril=s.unsqueeze(-1) * cal.scale_tril)
    (grad,) = torch.autograd.grad(-scaled.log_prob(y).mean(), log_s)
    assert float(grad.abs().max()) < 1e-3
    by_variance = ScaleRecalibrator().fit(cal, y)
    assert float((recal.scale_ / by_variance.scale_ - 1).abs().max()) < 0.05
    assert _nll(recal(cal), y) <= _nll(by_variance(cal), y) + 1e-9


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("value, target", [(0.0, 0.0), (0.0, 0.3), (0.1, 0.1), (0.1, 0.4)])
def test_a_prediction_without_spread_does_not_decide(value, target, dtype):
    """One row whose draws are all equal, but for rounding errors of their mean and variance."""
    gen = torch.Generator().manual_seed(3)
    draws = torch.randn(50, 300, 2, generator=gen, dtype=dtype)
    y = 2.0 * torch.randn(300, 2, generator=gen, dtype=dtype)
    others = ScaleRecalibrator().fit(Empirical(draws[:, 1:], event_dims=1), y[1:])
    draws[:, 0, 1], y[0, 1] = value, target
    recal = ScaleRecalibrator().fit(Empirical(draws, event_dims=1), y)
    assert recal.scale_[1].item() == pytest.approx(others.scale_[1].item())
    assert recal.scale_[0].item() == pytest.approx(others.scale_[0].item(), rel=0.02)


def test_a_prediction_without_a_finite_variance():
    """Its scales come from the likelihood; those from the variance would all be 0."""
    _, y = _data(2000, 1)
    heavy = Independent(StudentT(torch.full((2000, D), 1.5, dtype=F64), 0.0, 0.5), 1)
    with pytest.raises(ValueError, match="no finite variance; use objective='nll'"):
        ScaleRecalibrator().fit(heavy, y)
    assert float(ScaleRecalibrator("nll").fit(heavy, y).scale_.amin()) > 1.0


@pytest.mark.parametrize("objective", ["variance", "nll"])
def test_a_calibrated_prediction_keeps_its_scale(objective):
    recal = ScaleRecalibrator(objective).fit(*_data(4000, 3))
    assert float((recal.scale_ - 1).abs().max()) < 4 * math.sqrt(1 / 8000)


@pytest.mark.parametrize("objective", ["variance", "nll"])
def test_missing_targets(objective):
    cal, y = _data(4000, 1, STRETCH)
    mask = torch.rand(4000, D, generator=torch.Generator().manual_seed(5)) > 0.3
    recal = ScaleRecalibrator(objective).fit(cal, torch.where(mask, y, math.nan), mask)
    full = ScaleRecalibrator(objective).fit(cal, y)
    assert float((recal.scale_ / full.scale_ - 1).abs().max()) < 0.1
    seen = torch.tensor([True, False, True]).expand(4000, D)
    out = as_joint(recal(cal))
    sub = out.marginal([0, 2]).log_prob(y[:, [0, 2]])
    torch.testing.assert_close(out.log_prob(y, seen), sub)
    with pytest.raises(ValueError, match="at least one observed calibration value"):
        ScaleRecalibrator(objective).fit(cal, y, seen)


def test_densities_that_are_constant_between_quantiles():
    """A gradient sees no slope inside a bin: the search by values finds the factor."""
    grid = torch.special.ndtri(torch.arange(1, 32, dtype=F64) / 32)

    def predict(n: int, spread: float) -> Independent:
        quantiles = QuantileDistribution(torch.arange(1, 32) / 32, spread * grid.expand(n, D, 31))
        return Independent(quantiles, 1)

    y = torch.randn(1500, D, generator=torch.Generator().manual_seed(0), dtype=F64)
    for spread in (0.1, 0.6, 8.0):
        recal = ScaleRecalibrator("nll").fit(predict(1500, spread), y)
        assert float((recal.scale_ * spread - 1).abs().max()) < 0.1
    for spread in (0.7, 1.0, 1.5):
        pred = predict(1500, spread)
        out = ScaleRecalibrator("nll").fit(pred, y)(pred)
        assert _nll(out, y) <= _nll(pred, y) + 1e-9


def test_draws_and_constant_targets():
    gen = torch.Generator().manual_seed(4)
    draws = torch.randn(400, 300, 2, generator=gen, dtype=F64)
    y = 2 * torch.randn(300, 2, generator=gen, dtype=F64)
    draws[..., 1] = y[:, 1] = 1.0  # no spread and no residual
    pred = Empirical(draws, event_dims=1)
    recal = ScaleRecalibrator().fit(pred, y)
    assert abs(float(recal.scale_[0]) - 2) < 0.3 and float(recal.scale_[1]) == 1.0
    out = as_joint(recal(pred))
    torch.testing.assert_close(out.mean, pred.mean)
    torch.testing.assert_close(out.variance, pred.variance * recal.scale_.square())
    with pytest.raises(ValueError, match="needs a prediction with a density"):
        ScaleRecalibrator("nll").fit(pred, y)


def test_a_mean_from_draws_is_reproducible_and_leaves_the_generator_alone():
    torch.manual_seed(0)
    head = EnergyHead(in_dim=3, d=2, hidden_dim=8, n_blocks=1, noise_dim=2, n_draws=2)
    x, y = torch.randn(200, 3), torch.randn(200, 2)
    recal = ScaleRecalibrator().fit(head.predictive(x), y)
    torch.manual_seed(5)
    out = [as_joint(recal(head.predictive(x))).loc for _ in range(2)]
    after = torch.rand(3)
    torch.manual_seed(5)
    assert torch.equal(after, torch.rand(3)) and torch.equal(*out)


@pytest.mark.parametrize("objective", ["variance", "nll"])
def test_a_flow_is_scaled_about_the_image_of_the_latent_origin(objective, monkeypatch):
    torch.manual_seed(0)
    flow = create_flow_model(2, 3, "maf", n_transforms=2).requires_grad_(False)
    pred = flow(torch.randn(500, 3))
    origin = as_joint(pred).from_latent(torch.zeros(500, 2))
    draws = pred.sample((4000,)) - origin
    torch.manual_seed(1)
    y = origin + torch.tensor([3.0, 0.5]) * (pred.sample() - origin)
    recal = ScaleRecalibrator(objective).fit(pred, y)
    torch.testing.assert_close(recal.scale_, torch.tensor([3.0, 0.5]), rtol=0.15, atol=0)
    if objective == "variance":
        ratio = (y - origin).square() / draws.square().mean(0)
        torch.testing.assert_close(recal.scale_, ratio.mean(0).sqrt(), rtol=0.03, atol=0)
    monkeypatch.setattr(type(as_joint(pred)), "sample", None)  # no draws from here on
    out = as_joint(recal(pred))
    torch.testing.assert_close(out.center, origin)
    assert _nll(out, y) < _nll(pred, y) - 0.1


# -- the latent norm -----------------------------------------------------------


@pytest.mark.parametrize("stretch", [0.6, 1.6], ids=["too narrow", "too wide"])
def test_the_latent_norm_of_gaussians_is_corrected(stretch):
    (cal, y), (test, y_test) = _data(2000, 10, stretch), _data(2000, 11, stretch)
    out = LatentRecalibrator().fit(cal, y)(test)
    assert _latent_error(test, y_test) > 0.2
    assert _latent_error(out, y_test) < 0.06  # about 0.03 on average
    assert _nll(out, y_test) < _nll(test, y_test) - 0.2
    torch.manual_seed(0)
    levels = [hpd_level(d, y_test, n_samples=512).numpy() for d in (test, out)]
    p_values = [kstest(level, "uniform").pvalue for level in levels]
    assert p_values[0] < 1e-6 and p_values[1] > 0.01


def test_large_regions_of_a_heavy_tailed_target_cover_what_they_should():
    """The average over 40 calibration samples of 500 rows, in the latent norm."""
    torch.manual_seed(0)
    pred, _ = _data(500, 0)
    tail = StudentT(4.0)
    radius = torch.tensor(chi.ppf([0.9, 0.95], D), dtype=F64)
    inside = torch.zeros(2, dtype=F64)
    for _ in range(40):
        z, test = (tail.sample((500, D)).to(F64) @ CHOL.mT for _ in range(2))
        out = as_joint(LatentRecalibrator().fit(pred, pred.mean + z)(pred))
        norm = out.to_latent(pred.mean + test).norm(dim=-1)
        inside += (norm.unsqueeze(-1) <= radius).double().mean(0) / 40
    torch.testing.assert_close(inside, inside.new_tensor([0.9, 0.95]), atol=0.008, rtol=0)


def test_a_calibrated_prediction_keeps_its_density():
    (cal, y), (test, y_test) = _data(2000, 10), _data(2000, 11)
    out = LatentRecalibrator().fit(cal, y)(test)
    assert float((out.log_prob(y_test) - test.log_prob(y_test)).abs().mean()) < 0.1
    assert abs(_nll(out, y_test) - _nll(test, y_test)) < 0.02


def test_density_and_latent_map_after_the_correction():
    cal, y = _data(2000, 10, 1.6)
    rows = tree_map(lambda t: t[:3], cal)
    out = LatentRecalibrator(n_knots=8).fit(cal, y)(rows)
    assert out.has_density and out.has_latent and not out.exact_marginals
    z = torch.randn(3, D, generator=torch.Generator().manual_seed(4), dtype=F64)
    z = z * torch.tensor([[3.0], [0.05], [1.0]])  # in the tail, near the origin, inside
    torch.testing.assert_close(out.to_latent(out.from_latent(z)), z)
    jacobian = torch.autograd.functional.jacobian(lambda v: out.from_latent(v).sum(0), z)
    log_det = torch.linalg.slogdet(jacobian.movedim(1, 0)).logabsdet
    expected = -0.5 * z.square().sum(-1) - 0.5 * D * math.log(2 * math.pi) - log_det
    torch.testing.assert_close(out.log_prob(out.from_latent(z)), expected)
    assert out.log_prob(out.sample((4,))).shape == (4, 3)
    with pytest.raises(NotImplementedError, match="cannot integrate out missing targets"):
        out.log_prob(z, torch.ones(3, D, dtype=torch.bool))
    torch.manual_seed(1)
    proposal = MultivariateNormal(rows.loc, scale_tril=2 * rows.scale_tril)
    points = proposal.sample((100_000,))
    w = (out.log_prob(points) - proposal.log_prob(points)).exp()
    assert bool(((w.mean(0) - 1).abs() < 4 * w.std(0) / math.sqrt(len(w))).all())


def test_a_flow():
    torch.manual_seed(0)
    flow = create_flow_model(2, 3, "maf", n_transforms=2)  # untrained
    x, x_test = torch.randn(2, 1000, 3)
    y, y_test = 1 + 3 * torch.randn(2, 1000, 2)
    with torch.no_grad():
        test = flow(x_test)
        out = LatentRecalibrator().fit(flow(x), y)(test)
        assert _latent_error(test, y_test) > 0.2
        assert _latent_error(out, y_test) < 0.08
        assert out.log_prob(y_test).dtype == torch.float32
        assert _nll(out, y_test) < _nll(test, y_test)
    assert out.sample((3,)).shape == (3, 1000, 2)


def test_errors():
    pred, y = _data(50, 13)
    with pytest.raises(ValueError, match="objective"):
        ScaleRecalibrator("crps")
    with pytest.raises(ValueError, match="n_knots"):
        LatentRecalibrator(n_knots=1)
    for recal in (ScaleRecalibrator(), LatentRecalibrator()):
        with pytest.raises(RuntimeError, match="must be fitted before use"):
            recal(pred)
        with pytest.raises(ValueError, match="y must be"):
            recal.fit(pred, y[:, :2])
    with pytest.raises(ValueError, match="dist has 2 targets, the fitted one had 3"):
        two = MultivariateNormal(torch.zeros(4, 2), torch.eye(2))
        ScaleRecalibrator().fit(pred, y)(two)
    with pytest.raises(ValueError, match="no map to a standard-normal latent space"):
        LatentRecalibrator().fit(mixture([pred, pred]), y)
