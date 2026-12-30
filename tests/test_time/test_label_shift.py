"""LabelShift: known priors for classes and for a continuous target, and the corrected density."""

import pytest
import torch
from torch.distributions import Categorical, LogNormal, Normal, Poisson

from torchregress.conformal import SplitConformal
from torchregress.distributions import censor, contains, interval, mixture, tree_map
from torchregress.metrics import nll
from torchregress.test_time import LabelShift
from torchregress.test_time.label_shift import _smooth_ratio

DT = torch.float64


def _classes(n, prior, centers):
    y = torch.multinomial(prior, n, replacement=True)
    return centers[y] + torch.randn(n, centers.shape[1], dtype=DT), y


def _posterior(x, prior, centers):
    return Categorical(logits=prior.log() - 0.5 * torch.cdist(x, centers) ** 2)


def _line(n, mean):
    """y ~ N(mean, 1) and x = y + N(0, 1): the source posterior is N(x / 2, 1 / 2)."""
    y = mean + torch.randn(n, dtype=DT)
    return y + torch.randn(n, dtype=DT), y


def _model(x):
    return Normal(x / 2, 0.5**0.5)


def test_recovers_class_priors():
    torch.manual_seed(0)
    centers = 1.5 * torch.eye(4, dtype=DT)
    source = torch.full((4,), 0.25, dtype=DT)
    target = torch.tensor([0.05, 0.15, 0.2, 0.6], dtype=DT)
    x_s, y_s = _classes(20_000, source, centers)
    x_t, y_t = _classes(20_000, target, centers)
    shift = LabelShift().fit(_posterior(x_s, source, centers), _posterior(x_t, source, centers))
    torch.testing.assert_close(shift.target_prior_, target, atol=0.02, rtol=0)
    assert shift.edges_ is None and float(shift.weights(y_s).mean()) == pytest.approx(1, abs=0.02)
    # With the priors, the correction is Bayes' rule.
    before = _posterior(x_t, source, centers)
    after, exact = shift(before), _posterior(x_t, target, centers)
    assert isinstance(after, Categorical)
    assert float(nll(after, y_t)) == pytest.approx(float(nll(exact, y_t)), abs=2e-3)
    assert float(nll(after, y_t)) < float(nll(before, y_t)) - 0.05


def test_class_ratio_maximizes_the_likelihood():
    torch.manual_seed(1)
    source, target = (torch.rand(n, 3, dtype=DT).softmax(1) ** 3 for n in (200, 300))
    source, target = source / source.sum(1, keepdim=True), target / target.sum(1, keepdim=True)
    shift = LabelShift().fit(Categorical(source), Categorical(target))
    q = shift.target_prior_
    torch.testing.assert_close(shift.source_prior_, source.mean(0))
    ratio = target / shift.source_prior_
    gradient = (ratio / (ratio @ q)[:, None]).mean(0)  # 1 for a class with mass, below 1 without
    assert bool((gradient <= 1 + 1e-4).all())
    torch.testing.assert_close((q * gradient).sum(), torch.ones((), dtype=DT))


def test_smooth_ratio_is_the_penalized_maximum():
    torch.manual_seed(2)
    (x_s, _), (x_t, _) = _line(300, 0.0), _line(400, 1.0)
    shift = LabelShift(n_bins=20)
    shift.edges_, kernel = shift._bins(torch.randn(1000, dtype=DT))
    source, target = (shift._log_mass(_model(x)) for x in (x_s, x_t))
    log_ratio, log_prior = _smooth_ratio(source, target, kernel)
    # Each prior adds up to one, and that of the source sample weighs the rows of both.
    for log_mass in (log_prior, log_prior + log_ratio):
        assert float(log_mass.exp().sum()) == pytest.approx(1)
    joint = torch.cat([source, target]) + log_ratio
    ratio = joint.exp().sum(1)  # p_t(x) / p_s(x)
    mass = torch.cat([source, target]).exp() / (300 + 400 * ratio)[:, None]
    torch.testing.assert_close(log_prior.exp(), mass.sum(0))
    # Stationary: up to its level, the log ratio f is K d/df (log likelihood).
    is_target = (torch.arange(700) >= 300).to(DT)
    slope = (is_target - 400 * ratio / (300 + 400 * ratio)) @ joint.softmax(1)
    level = log_ratio - kernel @ slope
    torch.testing.assert_close(level, level.mean().expand(20), atol=1e-4, rtol=0)


@pytest.mark.parametrize("n", [500, 5000])
def test_continuous_target(n):
    torch.manual_seed(2)
    before, after, exact, idle = [], [], [], []
    for _ in range(5):
        (x_s, _), (x_t, y_t), (x_0, y_0) = _line(n, 0.0), _line(n, 0.8), _line(n, 0.0)
        shift = LabelShift().fit(_model(x_s), _model(x_t))
        before.append(nll(_model(x_t), y_t))
        after.append(nll(shift(_model(x_t)), y_t))
        exact.append(nll(Normal((x_t + 0.8) / 2, 0.5**0.5), y_t))
        none = LabelShift().fit(_model(x_s), _model(x_0))
        idle.append(nll(none(_model(x_0)), y_0) - nll(_model(x_0), y_0))
    before, after, exact, idle = (
        float(torch.stack(v).mean()) for v in (before, after, exact, idle)
    )
    # It gets back most of what the shift costs (0.16), and little is lost without one.
    assert after - exact < (0.04 if n == 500 else 0.012) < 0.3 * (before - exact)
    assert idle < (0.01 if n == 500 else 0.002)


def test_few_source_rows():
    """The noise of a small source sample is not taken for a shift."""
    torch.manual_seed(5)
    idle = []
    for _ in range(10):
        (x_s, _), (x_t, y_t) = _line(40, 0.0), _line(4000, 0.0)
        shift = LabelShift().fit(_model(x_s), _model(x_t))
        idle.append(nll(shift(_model(x_t)), y_t) - nll(_model(x_t), y_t))
    assert float(torch.stack(idle).mean()) < 0.02  # 0.1 if the source sample had no noise


def test_the_corrected_density_is_normalized():
    torch.manual_seed(3)
    (x_s, _), (x_t, _) = _line(1000, 0.0), _line(1000, 1.0)
    shift = LabelShift(n_bins=5).fit(_model(x_s[:, None]), _model(x_t[:, None]))
    assert len(shift.edges_) == 4 and shift.source_prior_.sum() == pytest.approx(1)
    dist = shift(_model(x_t[:3, None]))
    assert dist.batch_shape == (3, 1)
    grid = torch.linspace(-8, 8, 40_001, dtype=DT)
    density = dist.log_prob(grid[:, None, None]).exp().squeeze(-1)
    torch.testing.assert_close(
        torch.trapezoid(density, grid, dim=0), torch.ones(3, dtype=DT), atol=1e-3, rtol=0
    )
    mean = torch.trapezoid(density * grid[:, None], grid, dim=0)
    torch.testing.assert_close(dist.mean[:, 0], mean, atol=2e-3, rtol=0)
    low, high = interval(dist, alpha=0.2)
    torch.testing.assert_close(dist.cdf(low), torch.full((3, 1), 0.1, dtype=DT), atol=1e-4, rtol=0)
    torch.testing.assert_close(dist.cdf(high), torch.full((3, 1), 0.9, dtype=DT), atol=1e-4, rtol=0)
    # The density ratio of the correction is the weight of the label, up to a constant.
    y = torch.tensor([-0.3, 0.2, 1.1], dtype=DT)[:, None]
    pred = _model(x_t[:1, None].expand(3, 1))
    change = shift(pred).log_prob(y) - pred.log_prob(y)
    difference = change - shift.weights(y).log()
    torch.testing.assert_close(difference, difference[:1].expand(3, 1), atol=1e-6, rtol=0)


@pytest.mark.parametrize("kind", ["counts", "limited", "often zero"])
def test_a_target_with_probable_values(kind):
    """Counts, a detection limit and exact zeros, where the target domain has more large values."""
    torch.manual_seed(3)
    x, top = 0.7 * torch.randn(12_000, dtype=DT), 3.0
    if kind == "counts":
        pred, top = Poisson((x + 1.6).exp()), 12.0
    elif kind == "limited":
        pred = censor(Normal(x, 0.8), low=0.0)
    else:
        logits = torch.stack([-x, x], -1)
        pred = mixture([Poisson(torch.zeros_like(x)), LogNormal(x, 0.5)], logits)

    def ratio(y):  # of the priors, up to a factor
        return (1.8 * y.clamp(max=top) / top - 1.8).exp()

    y = pred.sample()
    kept = torch.rand(12_000, dtype=DT) < ratio(y)  # the target domain
    kept[:4000] = False
    before, y_t = tree_map(lambda t: t[kept], pred), y[kept]
    shift = LabelShift().fit(tree_map(lambda t: t[:4000], pred), before)
    after = shift(before)
    draws = before.sample((2000,))
    exact = float(
        (nll(before, y_t, reduction="none") - ratio(y_t).log() + ratio(draws).mean(0).log()).mean()
    )
    assert float(nll(after, y_t)) == pytest.approx(exact, abs=0.01)
    assert float(nll(after, y_t)) < float(nll(before, y_t)) - 0.04
    if kind == "counts":
        some = shift(tree_map(lambda t: t[:50], before))
        total = some.log_prob(torch.arange(200.0, dtype=DT)[:, None]).exp().sum(0)
        torch.testing.assert_close(total, torch.ones_like(total), rtol=0, atol=1e-9)
    zero = after.log_prob(torch.zeros_like(y_t)).exp()
    share = (after.sample((20,)) == 0.0).double().mean()  # of 40,000 or more draws
    assert float(zero.mean()) == pytest.approx(float(share), abs=0.01)
    assert float(zero.mean()) == pytest.approx(float((y_t == 0.0).double().mean()), abs=0.02)


def test_sharp_predictions_in_single_precision():
    """Most bins lie far in the tails of a sharp prediction, and a smooth ratio hardly moves it."""
    torch.manual_seed(4)
    source, target = (
        Normal(m + torch.randn(500) + 0.05 * torch.randn(500), 0.05) for m in (0.0, 1.0)
    )
    dist = LabelShift().fit(source, target)(target)
    torch.testing.assert_close(dist.mean, target.mean, atol=0.02, rtol=0)
    assert 0.04 < float(dist.stddev.min()) and float(dist.stddev.max()) < 0.06


def test_weights_restore_conformal_coverage():
    torch.manual_seed(4)
    plain, weighted = [], []
    for _ in range(60):
        (x, y), (unlabelled, _), (new, label) = _line(500, 0.0), _line(3000, 1.0), _line(300, 1.0)
        shift = LabelShift().fit(_model(x), _model(unlabelled))
        plain.append(contains(SplitConformal().fit(_model(x), y)(_model(new)), label))
        weights = shift.weights(y)  # that of a new row depends on its label: the largest is safe
        cp = SplitConformal().fit(_model(x), y, weights=weights)
        weighted.append(contains(cp(_model(new), test_weights=weights.max()), label))
    assert float(torch.stack(plain).double().mean()) < 0.83
    assert 0.87 < float(torch.stack(weighted).double().mean()) < 0.92


def test_refusals():
    pred = Normal(torch.zeros(10), 1.0)
    classes = Categorical(torch.ones(10, 3))
    with pytest.raises(RuntimeError, match="fit"):
        LabelShift()(pred)
    with pytest.raises(TypeError, match="Categorical"):
        LabelShift().fit(pred, classes)
    with pytest.raises(ValueError, match="classes"):
        LabelShift().fit(classes, Categorical(torch.ones(10, 4)))
    with pytest.raises(ValueError, match="n_bins"):
        LabelShift(n_bins=2)
    with pytest.raises(ValueError, match="length_scale"):
        LabelShift(length_scale=0.0)
    joint = torch.distributions.Independent(Normal(torch.zeros(10, 2), 1.0), 1)
    with pytest.raises((TypeError, ValueError)):
        LabelShift().fit(joint, joint)
