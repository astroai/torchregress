"""BayesianLinearHead against brute-force marginal likelihoods, scikit-learn and simulation."""

import math

import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar
from torch.distributions import Normal, StudentT

from torchregress.distributions import contains
from torchregress.test_time import BayesianLinearHead

DT = torch.float64


@pytest.fixture
def rows():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(12, 3, generator=g, dtype=DT) * torch.tensor([1.0, 3.0, 0.3], dtype=DT)
    x = x + torch.tensor([10.0, -4.0, 2.0], dtype=DT)
    y = (
        5
        + x @ torch.tensor([1.0, -0.5, 2.0], dtype=DT)
        + 0.5 * torch.randn(12, generator=g, dtype=DT)
    )
    return x, y, 2 * torch.randn(4, 3, generator=g, dtype=DT) + 1


def _log_evidence(x, y, tau):
    """Marginal likelihood of ``y`` under flat priors on the intercept and on log sigma."""
    n, one = len(y), torch.ones(len(y), dtype=DT)
    cov = torch.eye(n, dtype=DT) + x @ x.T / tau
    inverse = torch.linalg.inv(cov)
    s = one @ inverse @ one
    rss = y @ inverse @ y - (one @ inverse @ y) ** 2 / s
    constant = math.lgamma((n - 1) / 2) - (n - 1) / 2 * math.log(math.pi)
    return float(-0.5 * (torch.logdet(cov) + s.log() + (n - 1) * rss.log())) + constant


def test_prediction_is_a_ratio_of_marginal_likelihoods(rows):
    x, y, new = rows
    dist = BayesianLinearHead(prior_precision=0.7).fit(x, y).distribution(new)
    assert isinstance(dist, StudentT) and float(dist.df[0]) == 11
    value = dist.mean + 0.8
    for i in range(len(new)):
        joint = _log_evidence(torch.cat([x, new[i : i + 1]]), torch.cat([y, value[i : i + 1]]), 0.7)
        expected = joint - _log_evidence(x, y, 0.7)
        assert float(dist.log_prob(value)[i]) == pytest.approx(expected, abs=1e-10)


def test_default_prior_maximizes_the_evidence(rows):
    x, y, new = rows
    x = x / torch.tensor([1.0, 3.0, 0.3], dtype=DT)  # with equal spreads one prior is enough
    new = new / torch.tensor([1.0, 3.0, 0.3], dtype=DT)
    best = minimize_scalar(
        lambda t: -_log_evidence(x, y, math.exp(t)), bounds=(-15, 15), method="bounded"
    )
    auto = BayesianLinearHead().fit(x, y).distribution(new)
    fixed = BayesianLinearHead(prior_precision=math.exp(best.x)).fit(x, y).distribution(new)
    torch.testing.assert_close(auto.mean, fixed.mean, rtol=1e-4, atol=0)
    torch.testing.assert_close(auto.scale, fixed.scale, rtol=1e-4, atol=0)


@pytest.mark.parametrize("forgetting", [1.0, 0.9])
def test_updates_do_not_depend_on_how_the_stream_is_cut(rows, forgetting):
    x, y, new = rows
    batch = BayesianLinearHead(forgetting=forgetting).fit(x, y).distribution(new)
    online = BayesianLinearHead(forgetting=forgetting)
    for cut in (slice(0, 1), slice(1, 6), slice(6, 7), slice(7, 12)):
        online.update(x[cut], y[cut])
    stream = online.distribution(new)
    for name in ("df", "loc", "scale"):
        torch.testing.assert_close(getattr(stream, name), getattr(batch, name))


def test_forgetting_is_a_row_weight(rows):
    x, y, new = rows
    weights = 0.8 ** torch.arange(11, -1, -1, dtype=DT)
    a = BayesianLinearHead(forgetting=0.8).fit(x, y).distribution(new)
    b = BayesianLinearHead().fit(x, y, weights=weights).distribution(new)
    torch.testing.assert_close(a.scale, b.scale)
    # Integer weights are repeated rows.
    twice = torch.tensor([2.0] + [1.0] * 11, dtype=DT)
    c = BayesianLinearHead().fit(x, y, weights=twice).distribution(new)
    d = BayesianLinearHead().fit(torch.cat([x[:1], x]), torch.cat([y[:1], y])).distribution(new)
    torch.testing.assert_close(c.log_prob(c.mean + 1), d.log_prob(d.mean + 1))


def test_matches_scikit_learn(rows):
    from sklearn.linear_model import BayesianRidge

    x, y, new = rows
    flat = {"alpha_1": 0, "alpha_2": 0, "lambda_1": 0, "lambda_2": 0}
    sk = BayesianRidge(max_iter=2000, tol=1e-12, **flat).fit(x.numpy(), y.numpy())
    mean, std = sk.predict(new.numpy(), return_std=True)
    head = BayesianLinearHead(prior_precision=sk.lambda_ / sk.alpha_, noise_std=sk.alpha_**-0.5)
    dist = head.fit(x, y).distribution(new)
    assert isinstance(dist, Normal)
    np.testing.assert_allclose(dist.mean, mean, rtol=1e-10)
    # scikit-learn leaves out the variance of the intercept.
    np.testing.assert_allclose(dist.stddev, np.sqrt(std**2 + 1 / sk.alpha_ / len(y)), rtol=1e-10)


@pytest.mark.parametrize("precision", [None, 0.5])
def test_targets_are_independent_and_dtype_is_kept(rows, precision):
    x, y, new = rows
    noise = torch.randn(12, generator=torch.Generator().manual_seed(1), dtype=DT)
    several = torch.stack([y, 1e-6 * (x[:, 0] + noise), 1e6 * noise], 1)  # in different units
    joint = BayesianLinearHead(prior_precision=precision).fit(x, several).distribution(new.float())
    assert joint.batch_shape == (4, 3) and joint.mean.dtype == torch.float32
    for j in range(3):
        alone = BayesianLinearHead(prior_precision=precision).fit(x, several[:, j])
        torch.testing.assert_close(joint.mean[:, j], alone.distribution(new.float()).mean)
        torch.testing.assert_close(joint.scale[:, j], alone.distribution(new.float()).scale)


def test_features_in_any_units():
    g = torch.Generator().manual_seed(0)
    x, new = torch.randn(200, 5, generator=g, dtype=DT), torch.randn(50, 5, generator=g, dtype=DT)
    y = x.sum(1) + 0.5 * torch.randn(200, generator=g, dtype=DT)
    units = torch.tensor([1e-17, 1e-3, 1.0, 1e4, 1e11], dtype=DT)
    want = BayesianLinearHead().fit(x, y).distribution(new)
    got = BayesianLinearHead().fit(x * units, y).distribution(new * units)
    torch.testing.assert_close(got.mean, want.mean, atol=0.01, rtol=0)
    torch.testing.assert_close(got.scale, want.scale, atol=0.0, rtol=0.01)


def test_rare_features_keep_small_effects():
    """A feature that is almost always zero, as after a ReLU, says little about its effect."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(40, 30, generator=g, dtype=DT).relu()
    x[:, 20:] *= 1e-3 * (torch.rand(40, 10, generator=g) < 0.05)
    y = x[:, :3].sum(1) + 0.5 * torch.randn(40, generator=g, dtype=DT)
    dist = BayesianLinearHead().fit(x, y).distribution(torch.ones(1, 30, dtype=DT))
    assert abs(float(dist.mean) - 3.0) < 3.0 and float(dist.scale) < 3.0


def test_intervals_cover_with_few_rows():
    torch.manual_seed(0)
    hits = []
    for _ in range(400):
        x, beta = torch.randn(10, 3), torch.randn(3)
        new = torch.randn(20, 3)
        y = 3 + x @ beta + 0.5 * torch.randn(10)
        label = 3 + new @ beta + 0.5 * torch.randn(20)
        dist = BayesianLinearHead().fit(x, y).distribution(new)
        hits.append(contains(dist, label, alpha=0.1).double().mean())
    # The prior precision is a plug-in estimate, so the level is nearly exact, not exact.
    assert 0.85 < float(torch.stack(hits).mean()) < 0.92


def test_constant_features_and_noise_free_targets():
    x = torch.ones(5, 2)
    dist = BayesianLinearHead().fit(x, torch.arange(5.0)).distribution(x[:1])
    assert float(dist.mean) == pytest.approx(2.0)
    line = torch.linspace(0, 1, 20)[:, None]
    exact = BayesianLinearHead().fit(line, 2 * line[:, 0] + 1).distribution(line)
    torch.testing.assert_close(exact.mean, 2 * line[:, 0] + 1, atol=1e-4, rtol=0)
    assert bool(torch.isfinite(exact.scale).all() and (exact.scale < 1e-3).all())


@pytest.mark.parametrize("noise", [1e-1, 1e-3, 1e-5])
def test_the_noise_of_precise_targets(noise):
    """The prior must go down to 1e-10 of the scatter, or its shrinkage counts as noise."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 3, generator=g, dtype=DT)
    y = x.sum(1) + noise * torch.randn(400, generator=g, dtype=DT)
    scale = BayesianLinearHead().fit(x, y).distribution(x).scale
    assert float(scale.mean()) == pytest.approx(noise, rel=0.15)


def test_a_stream_may_move_far_from_its_start():
    """As with the time as a feature: the first rows are forgotten, their place counts no more."""
    g = torch.Generator().manual_seed(0)
    t = 1e8 + torch.arange(500, dtype=DT)
    x, y = t[:, None], 2 * t + 0.1 * torch.randn(500, generator=g, dtype=DT)
    alone = BayesianLinearHead(forgetting=0.9).fit(x, y).distribution(x[-5:])
    stream = BayesianLinearHead(forgetting=0.9).fit(x[:9] - 1e8, y[:9] - 2e8)
    after = stream.update(x, y).distribution(x[-5:])
    torch.testing.assert_close(after.mean - y[-5:], alone.mean - y[-5:], atol=1e-4, rtol=0)
    torch.testing.assert_close(after.scale, alone.scale, atol=0, rtol=1e-3)
    assert 0.05 < float(after.scale[0]) < 0.2


def test_rows_without_weight_may_hold_anything(rows):
    x, y, new = rows
    filled = torch.cat([torch.full((3, 3), 1e20, dtype=DT), x])
    weights = torch.cat([torch.zeros(3), torch.ones(12)])
    got = BayesianLinearHead().fit(filled, torch.cat([y[:3], y]), weights=weights)
    want = BayesianLinearHead().fit(x, y).distribution(new)
    torch.testing.assert_close(got.distribution(new).scale, want.scale)
    torch.testing.assert_close(got.distribution(new).mean, want.mean)


def test_refusals():
    x, y = torch.randn(4, 2), torch.randn(4)
    with pytest.raises(RuntimeError, match="fit"):
        BayesianLinearHead().distribution(x)
    with pytest.raises(RuntimeError, match="noise_std"):
        BayesianLinearHead().fit(x[:1], y[:1]).distribution(x)
    head = BayesianLinearHead(noise_std=1.0).fit(x[:1], y[:1])
    assert float(head.distribution(x[:1]).mean) == pytest.approx(float(y[0]))
    with pytest.raises(RuntimeError, match="total weight above 0, got 0; add rows$"):
        BayesianLinearHead(noise_std=1.0).fit(x, y, weights=torch.zeros(4)).distribution(x)
    assert head.distribution(x[:0]).mean.shape == (0,)
    with pytest.raises(ValueError, match="at least one row"):
        BayesianLinearHead().fit(x[:0], y[:0])
    with pytest.raises(ValueError, match="seen so far"):
        head.update(x[:, :1], y)
    with pytest.raises(ValueError, match="weights"):
        head.update(x, y, weights=-torch.ones(4))
    for bad in ({"prior_precision": 0.0}, {"noise_std": -1.0}, {"forgetting": 0.0}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            BayesianLinearHead(**bad)
