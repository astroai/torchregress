"""The likelihood of several sources of labels, against closed forms and fine sums, and the
simulator with an orthogonal residual."""

from __future__ import annotations

import copy
import math
from functools import partial

import pytest
import torch
import torch.distributions as D
from torch import nn
from torch.distributions import Independent, LowRankMultivariateNormal, StudentT, Uniform

from tests.accelerator import DEVICE
from torchregress.distributions import (
    Empirical,
    Histogram,
    QuantileDistribution,
    StudentTMixture,
    mixture,
    tree_map,
)
from torchregress.experimental.latent import (
    LabelSource,
    LatentLabelLoss,
    OrthogonalResidualForward,
    jacobian_rows,
)

NAN = math.nan  # a label that is missing, which torch's checks refuse
Normal = partial(D.Normal, validate_args=False)
MultivariateNormal = partial(D.MultivariateNormal, validate_args=False)
GRID = torch.linspace(-12.0, 12.0, 24_001, dtype=torch.float64)


@pytest.fixture(autouse=True)
def _double():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


def exact(**kwargs) -> LabelSource:
    """A source without an offset or a scatter of its own."""
    return LabelSource(bias=False, scatter=None, **kwargs)


def fine_sum(prior, *factors):
    """``-log`` of the integral of the product of a prior and of factors, all functions of ``y``
    that give logarithms ``[N, Y]``; and the mean and the deviation of ``y`` under it."""
    log = sum(f(GRID) for f in factors) + prior(GRID)
    top = log.amax(1, keepdim=True)
    p = (log - top).exp()
    total = torch.trapezoid(p, GRID)
    mean = torch.trapezoid(p * GRID, GRID) / total
    var = torch.trapezoid(p * (GRID - mean[:, None]).square(), GRID) / total
    return -(total.log() + top[:, 0]), mean, var.sqrt()


def of(law):
    """The log density of each row of ``law`` as a function of ``y``."""
    return lambda y: law.log_prob(y[:, None]).mT


# ---------------------------------------------------------------------------
# The likelihood
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sigma", [0.3, 1e-2, 1e-5, 0.0])
def test_one_source_has_a_closed_form(sigma):
    torch.manual_seed(0)
    mean, std, label = torch.randn(3, 16)
    std = std.abs() + 0.3
    source = LabelSource(slope=True, scatter=0.2 if sigma else None)
    with torch.no_grad():
        source.bias.fill_(0.4)
        source.log_slope.fill_(math.log(1.3))
    loss_fn = LatentLabelLoss({"a": source}, require_anchor=False, reduction="none")
    seen = Normal(1.3 * mean + 0.4, (1.69 * std**2 + sigma**2 + source.scatter**2).sqrt())
    labels = {"a": Normal(label, sigma) if sigma else label}
    torch.testing.assert_close(loss_fn(Normal(mean, std), labels), -seen.log_prob(label))


def reports(kind, centre):
    """A label of each kind around ``centre [N]``, and its density as a function of ``y``."""
    n = len(centre)
    if kind == "narrow peaks":
        loc = centre[:, None] + torch.tensor([0.0, 1.0, 2.2])
        law = mixture(Normal(loc, 0.01), torch.tensor([0.5, 0.3, 0.2]).log(), dim=1)
    elif kind == "student":
        law = StudentT(5.0, centre, 0.2)
    elif kind == "bins":
        edges = torch.linspace(-6.0, 6.0, 601)
        middle = 0.5 * (edges[1:] + edges[:-1])
        p = Normal(centre, 0.1).log_prob(middle[:, None]).exp().mT
        q = Normal(centre + 1.0, 0.1).log_prob(middle[:, None]).exp().mT
        law = Histogram(edges, 0.8 * p + 0.2 * q)
    elif kind == "quantiles":
        levels = torch.linspace(0.02, 0.98, 49)
        law = QuantileDistribution(levels, Normal(centre[:, None], 0.2).icdf(levels.expand(n, -1)))
    else:
        assert kind == "draws"
        law = Empirical(centre + 0.2 * torch.randn(50, n))
        noise = 0.1  # the scatter of the source around each draw
        return law, lambda y: mixture(Normal(law.samples, noise), dim=0).log_prob(y[:, None]).mT
    return law, of(law)


@pytest.mark.parametrize(
    "kind, error",
    [
        ("narrow peaks", 1e-9),
        ("student", 2e-3),
        ("bins", 5e-3),
        ("quantiles", 2e-3),
        ("draws", 1e-9),
    ],
)
def test_a_label_can_be_any_law(kind, error):
    torch.manual_seed(0)
    mean = torch.randn(12)
    label, density = reports(kind, mean + 0.3 * torch.randn(12))
    source = LabelSource(bias=False, scatter=0.1) if kind == "draws" else exact()
    loss_fn = LatentLabelLoss({"a": source}, reduction="none")
    pred = Normal(mean, 0.4)
    value, _, _ = fine_sum(of(pred), density)
    torch.testing.assert_close(loss_fn(pred, {"a": label}).detach(), value, rtol=0, atol=error)


def test_two_sources_and_missing_labels():
    torch.manual_seed(0)
    a, b = torch.randn(2, 8)
    b[::2] = NAN
    loss_fn = LatentLabelLoss({"a": exact(), "b": LabelSource(scatter=None)}, reduction="none")
    labels = {"a": Normal(a, 0.5), "b": Normal(b, 0.8)}
    got = loss_fn(Normal(torch.zeros(8), 1.0), labels).detach()
    both = MultivariateNormal(torch.zeros(2), torch.tensor([[1.25, 1.0], [1.0, 1.64]]))
    want = torch.where(
        b.isnan(),
        -Normal(0.0, 1.25**0.5).log_prob(a),
        -both.log_prob(torch.stack([a, b.nan_to_num()], -1)),
    )
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("sigma", [0.5, 0.1, 1e-3, 1e-5])
@pytest.mark.parametrize("other", [0.5005, 1.0, -1.5])
def test_two_precise_sources_that_disagree(sigma, other):
    """Either of them, or both, may be wrong."""
    sources = {n: exact(outliers=Uniform(-10.0, 10.0), outlier_rate=0.1) for n in "ab"}
    loss_fn = LatentLabelLoss(sources)
    pred = Normal(torch.zeros(1), 1.0)
    labels = {"a": Normal(torch.tensor([0.5]), sigma), "b": Normal(torch.tensor([other]), sigma)}

    def density(value, loc, var):
        return math.exp(-0.5 * (value - loc) ** 2 / var) / math.sqrt(2 * math.pi * var)

    v, wrong = sigma**2, 0.1 / 20
    good_a, good_b = 0.9 * density(0.5, 0, 1 + v), 0.9 * density(other, 0, 1 + v)
    both = 0.9 * good_a * density(other, 0.5 / (1 + v), v / (1 + v) + v)
    total = both + (good_a + good_b) * wrong + wrong**2
    assert loss_fn(pred, labels).item() == pytest.approx(-math.log(total), rel=1e-9)
    found = loss_fn.outlier_probability(pred, labels)
    assert found["a"].item() == pytest.approx((good_b * wrong + wrong**2) / total, rel=1e-9)
    assert found["b"].item() == pytest.approx((good_a * wrong + wrong**2) / total, rel=1e-9)


def test_everything_at_once_matches_a_fine_sum():
    """A mixture as prediction, an outlier model, labels given as draws and as peaks, an offset,
    a scatter, and a source that prefers low values."""
    torch.manual_seed(0)
    n = 6
    pred = mixture(Normal(torch.randn(n, 2), torch.rand(n, 2) + 0.3), torch.randn(n, 2), dim=1)
    first, second = pred.mean + 0.2 * torch.randn(n), pred.mean + torch.randn(n)
    first[1::3] = NAN
    peaks = mixture(Normal(second[:, None] + torch.tensor([0.0, 0.7]), 0.2), dim=1)
    chance = nn.Linear(1, 1)
    sources = {
        "a": exact(outliers=Normal(0.0, 4.0), outlier_rate=0.2, selection=chance),
        "b": LabelSource(scatter=0.3),
    }
    with torch.no_grad():
        chance.weight.fill_(-1.5)
        chance.bias.fill_(0.5)
        sources["b"].bias.fill_(0.25)
    loss_fn = LatentLabelLoss(sources, reduction="none", order=40)
    labels = {"a": Normal(first, 0.1), "b": peaks}

    def factor_a(y):
        good = Normal(y, 0.1).log_prob(first[:, None].nan_to_num())
        wrong = Normal(0.0, 4.0).log_prob(first[:, None].nan_to_num())
        both = torch.logaddexp(good + math.log(0.8), wrong + math.log(0.2))
        logit = 0.5 - 1.5 * y
        has, lacks = both + nn.functional.logsigmoid(logit), nn.functional.logsigmoid(-logit)
        return torch.where(first[:, None].isnan(), lacks, has)

    def factor_b(y):
        width = math.hypot(0.2, 0.3)
        loc = second[:, None, None] + torch.tensor([0.0, 0.7]) - 0.25
        return mixture(Normal(loc, width), dim=2).log_prob(y.expand(n, -1))

    value, mean, std = fine_sum(of(pred), factor_a, factor_b)
    torch.testing.assert_close(loss_fn(pred, labels).detach(), value, rtol=0, atol=1e-6)
    after = loss_fn.posterior(pred, labels)
    assert after.batch_shape == (n,) and after.event_shape == ()
    torch.testing.assert_close(after.mean, mean, rtol=0, atol=1e-5)
    torch.testing.assert_close(after.stddev, std, rtol=0, atol=1e-5)


def two_targets(kind, loc, tril):
    """The same normal errors of two targets in each form that holds them."""
    if kind == "mvn":
        return MultivariateNormal(loc, scale_tril=tril)
    if kind == "mixture":
        return mixture([MultivariateNormal(loc, scale_tril=tril)] * 2)
    assert kind == "student mixture"
    return StudentTMixture(torch.zeros(len(loc), 1), loc[:, None], scale_tril=tril[:, None])


@pytest.mark.parametrize("kind", ["mvn", "mixture", "student mixture"])
def test_correlated_errors_of_several_targets(kind):
    """Labels of targets 2 and 0 with correlated errors; some rows lack one of them, or both."""
    torch.manual_seed(0)
    n = 9
    root = torch.randn(n, 3, 3).tril() + 1.5 * torch.eye(3)
    pred = MultivariateNormal(torch.randn(n, 3), scale_tril=root)
    tril = 0.3 * torch.randn(n, 2, 2).tril()
    tril.diagonal(dim1=-2, dim2=-1).abs_().add_(0.2)
    label = torch.randn(n, 2)
    label[::3, 0] = NAN
    label[2::3] = NAN
    source = LabelSource(targets=(2, 0), slope=True, scatter=0.15)
    with torch.no_grad():
        source.bias.copy_(torch.tensor([0.3, -0.2]))
        source.log_slope.copy_(torch.tensor([0.1, -0.3]))
    loss_fn = LatentLabelLoss({"a": source}, require_anchor=False, reduction="none")
    got = loss_fn(pred, {"a": two_targets(kind, label, tril)}).detach()

    pick = torch.zeros(2, 3)
    pick[0, 2], pick[1, 0] = source.slope.tolist()
    loc = pred.loc @ pick.mT + source.bias.detach()
    cov = pick @ pred.covariance_matrix @ pick.mT + tril @ tril.mT + 0.15**2 * torch.eye(2)
    for i in range(n):
        seen = ~label[i].isnan()
        want = torch.zeros(())
        if seen.any():
            want = -MultivariateNormal(loc[i, seen], cov[i][seen][:, seen]).log_prob(label[i, seen])
        assert got[i].item() == pytest.approx(want.item(), rel=1e-10, abs=1e-12)
    after = loss_fn.posterior(pred, {"a": two_targets(kind, label, tril)})
    gain = pred.covariance_matrix @ pick.mT @ torch.linalg.inv(cov)
    whole = 1  # a row with both labels
    want = pred.loc[whole] + gain[whole] @ (label[whole] - loc[whole])
    torch.testing.assert_close(after.mean[whole], want)
    want = pred.covariance_matrix[whole] - gain[whole] @ pick @ pred.covariance_matrix[whole]
    torch.testing.assert_close(after.covariance_matrix[whole], want)


def test_a_source_gives_the_law_of_its_reports():
    """The density of a report is the likelihood of a source alone."""
    torch.manual_seed(0)
    n, sigma, label = 7, torch.rand(7) * 0.5, torch.randn(7, 2)
    net = nn.Linear(3, 1)
    source = LabelSource(slope=True, bias=net, outliers=StudentT(3.0), outlier_rate=nn.Linear(3, 1))
    loss_fn = LatentLabelLoss({"a": source}, require_anchor=False, reduction="none")
    context = torch.randn(n, 3)
    peaks = Normal(torch.randn(n, 3), torch.rand(n, 3) + 0.1)
    for pred in (Normal(torch.zeros(n), 0.5), mixture(peaks, dim=1), Empirical(torch.randn(9, n))):
        law = source(pred, noise_std=sigma, context=context)
        got = loss_fn(pred, {"a": Normal(label[:, 0], sigma)}, context=context)
        torch.testing.assert_close(-law.log_prob(label[:, 0]), got)

    source = LabelSource(targets=[1, 2], slope=True, outliers=Normal(0.0, torch.tensor([1.0, 2.0])))
    loss_fn = LatentLabelLoss({"a": source}, require_anchor=False, reduction="none")
    pred = MultivariateNormal(torch.randn(n, 3), torch.eye(3) + 0.5)
    noise = torch.rand(n, 2)
    got = loss_fn(pred, {"a": Normal(label, noise)})
    torch.testing.assert_close(-source(pred, noise_std=noise).log_prob(label), got)


def test_the_interim_prior_is_divided_out():
    torch.manual_seed(0)
    prior = Normal(0.2, 0.8)
    source = exact(interim_prior=prior)
    loss_fn = LatentLabelLoss({"a": source}, reduction="none")
    pred = Normal(torch.randn(6), 0.6)
    peaks = mixture(Normal(torch.randn(6, 3), 0.1 + 0.3 * torch.rand(6, 3)), dim=1)

    def ratio(y):
        return of(peaks)(y) - prior.log_prob(y)

    joint, _, _ = fine_sum(of(pred), ratio)
    alone, _, _ = fine_sum(lambda y: 0.0 * y, ratio)
    torch.testing.assert_close(loss_fn(pred, {"a": peaks}).detach(), joint - alone)
    with pytest.raises(ValueError, match="interim prior"):
        loss_fn(pred, {"a": Normal(torch.zeros(6), 0.8)})


def test_a_source_that_chooses_its_rows():
    """An unlabelled row counts by the chance that it is left out, and not at all outside of the
    parent sample; a choice that does not depend on the label says nothing about it."""
    pred = Normal(torch.tensor([0.3, 0.3], requires_grad=True), 0.7)
    none = {"a": torch.full((2,), NAN)}

    def loss_fn(chance):
        return LatentLabelLoss({"a": exact(selection=chance)}, reduction="none", order=40)

    def lacks(y):
        return nn.functional.logsigmoid(2.0 * y - 0.5).expand(2, -1)

    got = loss_fn(lambda y: 0.5 - 2.0 * y)(pred, none)
    torch.testing.assert_close(got.detach(), fine_sum(of(pred), lacks)[0].detach())
    inside = {"a": torch.tensor([True, False])}
    constant = loss_fn(lambda y: torch.zeros_like(y) + math.log(3 / 7))
    got = constant(pred, none, in_parent=inside)
    torch.testing.assert_close(got.detach(), torch.tensor([-math.log(0.7), 0.0]))
    (slope,) = torch.autograd.grad(got.sum(), pred.loc)
    assert slope.abs().max() < 1e-12
    seen = {}

    def chance(y):
        seen["shape"] = tuple(y.shape)
        return y[..., :1]

    context = torch.randn(2, 4)
    loss_fn(chance)(pred, none, context=context)
    assert seen["shape"] == (2, 1, 40, 5)  # rows, components, nodes, the label and its context


def everything(dtype=torch.float64, n=5):
    """A loss with every option, and its arguments."""
    torch.manual_seed(0)
    sources = {
        "a": LabelSource(
            targets=(0, 1), bias=False, outliers=Normal(0.0, 3.0), outlier_rate=nn.Linear(2, 1)
        ),
        "b": LabelSource(targets=1, slope=True, bias=nn.Linear(2, 1), selection=nn.Linear(4, 1)),
        "c": LabelSource(targets=0, interim_prior=Normal(0.0, 2.0)),
    }
    loss_fn = LatentLabelLoss(sources, order=5).to(dtype)
    loc, scale = torch.randn(n, 2, 2, dtype=dtype), torch.rand(n, 2, 2, dtype=dtype) + 0.3
    first, second = torch.randn(n, 2, dtype=dtype), torch.randn(n, dtype=dtype)
    first[0, 1], first[1], second[2] = NAN, NAN, NAN
    tril = torch.tensor([[0.3, 0.0], [0.2, 0.4]], dtype=dtype)
    peaks = Normal(second[:, None] + torch.tensor([0.0, 0.8], dtype=dtype), 0.3)
    labels = {
        "a": MultivariateNormal(first, scale_tril=tril),
        "b": Normal(second, 0.2),
        "c": mixture(peaks, dim=1),
    }
    more = {"context": torch.randn(n, 2, dtype=dtype), "in_parent": {"b": torch.arange(n) > -1}}

    def pred(loc, scale):
        return mixture(Independent(Normal(loc, scale), 1), dim=1)

    return loss_fn, pred, loc, scale, labels, more


def test_gradients():
    loss_fn, pred, loc, scale, labels, more = everything()
    names, values = zip(*loss_fn.named_parameters(), strict=True)

    def value(loc, scale, *values):
        args = (pred(loc, scale), labels)
        return torch.func.functional_call(
            loss_fn, dict(zip(names, values, strict=True)), args, more
        )

    inputs = [t.detach().clone().requires_grad_(True) for t in (loc, scale, *values)]
    assert torch.autograd.gradcheck(value, inputs)


def test_single_precision_on_every_device_and_compile():
    loss_fn, pred, *tensors, labels, more = everything()

    def run(device, dtype):
        torch.set_default_dtype(dtype)
        loc, scale, given, extra = tree_map(
            lambda t: t.to(device, dtype if t.is_floating_point() else t.dtype),
            (*tensors, labels, more),
        )
        moved = copy.deepcopy(loss_fn).to(device, dtype)
        law = pred(loc.requires_grad_(), scale)
        value = moved(law, given, **extra)
        out = [
            value.detach(),
            *torch.autograd.grad(value, loc),
            moved.posterior(law, given, **extra).mean,
            moved.outlier_probability(law, given, **extra)["a"],
            moved.sources["a"](law, noise_std=0.1, context=extra["context"]).mean.detach(),
        ]
        assert all(t.device.type == device and t.dtype == dtype for t in out)
        return [t.cpu().double() for t in out]

    want = run("cpu", torch.float64)
    for device in {"cpu", DEVICE}:
        for a, b in zip(run(device, torch.float32), want, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5, equal_nan=True)

    torch.set_default_dtype(torch.float64)
    compiled = torch.compile(
        lambda loc, scale: loss_fn(pred(loc, scale), labels, **more),
        backend="eager",
        fullgraph=True,
    )
    assert compiled(*tensors).item() == pytest.approx(want[0].item(), rel=1e-12)


@pytest.mark.parametrize("sigma", [1e-3, 1e-5])
def test_precise_labels_keep_their_digits_in_single_precision(sigma):
    label = torch.tensor([0.37, 1.9], dtype=torch.float32)
    loc = torch.tensor([0.0, 1.0], dtype=torch.float32, requires_grad=True)
    loss_fn = LatentLabelLoss({n: exact() for n in "ab"}, reduction="none")
    labels = {"a": Normal(label, sigma), "b": Normal(label + sigma, sigma)}
    got = loss_fn(Normal(loc, 0.5), labels)
    gap = (labels["b"].loc.double() - labels["a"].loc.double()).detach()
    spread, middle = math.sqrt(0.25 + sigma**2 / 2), 0.5 * (labels["a"].loc + labels["b"].loc)
    want = -Normal(loc.double(), spread).log_prob(middle.double())
    want = want - Normal(0.0, math.sqrt(2) * sigma).log_prob(gap)
    torch.testing.assert_close(got.double(), want, rtol=0, atol=1e-3)
    (slope,) = torch.autograd.grad(got.sum(), loc)
    torch.testing.assert_close(slope, (loc - middle).detach() / spread**2, rtol=1e-3, atol=0)


def test_layouts_masks_and_weights():
    torch.manual_seed(0)
    loc, label, w = torch.randn(3, 6)
    loss_fn = LatentLabelLoss({"a": exact(outliers=Uniform(-5.0, 5.0))})
    labels = {"a": Normal(label, 0.1)}
    flat = Normal(loc, 0.5)
    column, event = Normal(loc[:, None], 0.5), Independent(Normal(loc[:, None], 0.5), 1)
    want = loss_fn(flat, labels)
    for pred, shape in ((flat, (6,)), (column, (6, 1)), (event, (6, 1))):
        assert loss_fn(pred, labels).item() == want.item()
        assert loss_fn(pred, {"a": Normal(label[:, None], 0.1)}).item() == want.item()
        after = loss_fn.posterior(pred, labels)
        assert (after.batch_shape, after.event_shape) == (pred.batch_shape, pred.event_shape)
        assert after.mean.shape == shape
        report = loss_fn.sources["a"](pred, noise_std=0.1)
        assert (report.batch_shape, report.event_shape) == (pred.batch_shape, pred.event_shape)
    rows = -loss_fn.sources["a"](flat, noise_std=0.1).log_prob(label)
    mask, w = label > 0, w.abs()
    got = loss_fn(flat, labels, mask=mask, weights=w)
    torch.testing.assert_close(got, (rows * w)[mask].sum() / w[mask].sum())
    part = tree_map(lambda t: t[mask], labels)
    torch.testing.assert_close(loss_fn(Normal(loc[mask], 0.5), part), rows[mask].mean())


def test_labels_as_arrays_and_no_rows():
    torch.manual_seed(0)
    loc, label = torch.randn(2, 6)
    loss_fn = LatentLabelLoss({"a": exact(), "b": LabelSource(selection=nn.Linear(1, 1))})
    pred, inside = Normal(loc, 0.5), torch.arange(6) != 2

    def call(a, b, seen):
        return loss_fn(pred, {"a": a, "b": b}, in_parent={"b": seen})

    part = torch.where(inside, label, NAN)
    want = call(label, part[:, None], inside)
    assert call(label.numpy(), part.tolist(), inside.numpy()).item() == want.item()
    none = {name: Normal(label[:0], 0.1) for name in loss_fn.sources}
    empty = Normal(loc[:0].requires_grad_(), 0.5)
    loss = loss_fn(empty, none)
    loss.backward()
    assert loss.item() == 0.0 and not any(p.grad.any() for p in loss_fn.parameters())
    assert loss_fn.posterior(empty, none).mean.shape == (0,)


def test_a_prediction_of_low_rank_with_a_source_that_chooses_its_rows():
    torch.manual_seed(0)
    loc, factor, diag = torch.randn(4, 2), torch.randn(4, 2, 1), 0.5 + torch.rand(4, 2)
    low = LowRankMultivariateNormal(loc, factor, diag)
    full = MultivariateNormal(loc, low.covariance_matrix)
    loss_fn = LatentLabelLoss({"a": exact(targets=(0, 1), selection=nn.Linear(2, 1))})
    labels = {"a": MultivariateNormal(loc + 0.2, 0.1 * torch.eye(2))}
    torch.testing.assert_close(loss_fn(low, labels), loss_fn(full, labels))


def test_draws_as_prediction_and_as_labels():
    """Every pair of a draw of the prediction and a draw of the label counts."""
    torch.manual_seed(0)
    pred, label = Empirical(torch.randn(300, 4)), Empirical(0.5 + 0.2 * torch.randn(200, 4))
    loss_fn = LatentLabelLoss({"a": LabelSource(bias=False, scatter=0.3)}, reduction="none")
    pairs = Normal(0.0, 0.3).log_prob(pred.samples[:, None] - label.samples)
    want = math.log(300 * 200) - pairs.flatten(0, 1).logsumexp(0)
    torch.testing.assert_close(loss_fn(pred, {"a": label}), want)
    after = loss_fn.posterior(pred, {"a": label})
    w = pairs.logsumexp(1).softmax(0)
    torch.testing.assert_close(after.mean, (w * pred.samples).sum(0))
    assert after.log_prob(after.mean).isfinite().all()  # draws have no width of their own


def test_missing_errors_do_no_harm_and_others_raise():
    loss_fn = LatentLabelLoss({"a": LabelSource(targets=(0, 1), bias=False)})
    loc = torch.zeros(2, 2, requires_grad=True)
    label = torch.tensor([[0.5, NAN], [NAN, NAN]])
    value = loss_fn(Normal(loc, 1.0), {"a": Normal(label, torch.where(label.isnan(), NAN, 0.1))})
    value.backward()
    assert value.isfinite() and loc.grad.isfinite().all()

    pred, label = Normal(torch.zeros(2), 1.0), torch.tensor([0.1, 0.2])
    loss_fn = LatentLabelLoss({"a": exact(outliers=Uniform(-1.0, 1.0), selection=nn.Linear(1, 1))})
    with pytest.raises(ValueError, match="not finite"):
        loss_fn(pred, {"a": Normal(label, torch.tensor([0.1, NAN]))})
    with pytest.raises(ValueError, match="outside the support of the outliers"):
        loss_fn(pred, {"a": Normal(label + 3.0, 0.1)})
    with pytest.raises(ValueError, match="unknown sources"):
        loss_fn(pred, {"b": label})
    with pytest.raises(ValueError, match="pass its labels"):
        loss_fn(pred, {})
    with pytest.raises(ValueError, match="outside of its parent sample"):
        loss_fn(pred, {"a": label}, in_parent={"a": torch.tensor([True, False])})
    with pytest.raises(ValueError, match="needs 2 rows of 1 targets"):
        loss_fn(pred, {"a": label[:1]})
    with pytest.raises(TypeError, match="StudentT as the distribution of the true label"):
        loss_fn(StudentT(3.0, torch.zeros(2)), {"a": label})
    with pytest.raises(ValueError, match="context="):
        LatentLabelLoss({"a": LabelSource(bias=nn.Linear(2, 1))}, require_anchor=False)(
            pred, {"a": label}
        )


def test_one_source_of_each_target_must_be_fixed():
    free, fixed = LabelSource(targets=(0, 1)), exact()
    with pytest.raises(ValueError, match="every source of target 1"):
        LatentLabelLoss({"a": free, "b": fixed})
    LatentLabelLoss({"a": free, "b": fixed}, require_anchor=False)
    LatentLabelLoss({"a": free, "b": fixed, "c": exact(targets=1)})
    with pytest.raises(ValueError, match="at least one"):
        LatentLabelLoss({})
    for wrong in ({"scatter": 0.0}, {"outlier_rate": 1.0}, {"interim_prior": Uniform(0.0, 1.0)}):
        with pytest.raises(ValueError):
            LabelSource(**wrong)


def _train(net, loss_fn, parameters, n, epochs=40):
    optimizer = torch.optim.Adam(parameters, lr=3e-3)
    for _ in range(epochs):
        for rows in torch.randperm(n).split(256):
            optimizer.zero_grad()
            loss_fn(net(rows), rows).backward()
            optimizer.step()


def test_a_fit_finds_the_curve_the_offset_the_choice_and_the_wrong_labels():
    """``anchor`` labels low values more often and is wrong in 5% of its rows; ``cheap`` is off by
    0.4."""
    torch.manual_seed(0)
    n = 2000
    x = torch.rand(n, 1) * 4 - 2
    curve = torch.sin(1.5 * x[:, 0]) + 0.5 * x[:, 0]
    y = curve + 0.25 * torch.randn(n)
    wrong = torch.rand(n) < 0.05
    anchor = torch.where(wrong, 8 * torch.rand(n) - 4, y + 0.05 * torch.randn(n))
    anchor[torch.rand(n) > torch.sigmoid(1 - 2.5 * y)] = NAN
    cheap = y + 0.4 + 0.3 * torch.randn(n)
    cheap[torch.rand(n) > 0.6] = NAN
    labels = {"anchor": Normal(anchor, 0.05), "cheap": Normal(cheap, 0.3)}

    def fit(objective, extra=()):
        torch.manual_seed(0)
        net = nn.Sequential(
            nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2)
        )

        def predict(rows):
            loc, raw = net(x[rows]).unbind(-1)
            return Normal(loc, nn.functional.softplus(raw) + 1e-3)

        _train(predict, objective, [*net.parameters(), *extra], n)
        with torch.no_grad():
            pred = predict(torch.arange(n))
        return (pred.mean - curve).square().mean().sqrt().item(), pred

    def pooled(pred, rows):
        loss = [-pred.log_prob(t[rows].nan_to_num())[t[rows].isfinite()] for t in (anchor, cheap)]
        return torch.cat(loss).mean()

    chance = nn.Linear(1, 1)
    loss_fn = LatentLabelLoss(
        {
            "anchor": LabelSource(
                bias=False, scatter=0.01, outliers=Uniform(-4.0, 4.0), selection=chance
            ),
            "cheap": LabelSource(),
        }
    )
    error, pred = fit(
        lambda pred, rows: loss_fn(pred, tree_map(lambda t: t[rows], labels)), loss_fn.parameters()
    )
    assert error < 0.05 < 0.15 < fit(pooled)[0]
    assert loss_fn.sources["cheap"].bias.item() == pytest.approx(0.4, abs=0.04)
    assert loss_fn.sources["anchor"].outlier_rate.item() == pytest.approx(0.05, abs=0.02)
    assert chance.weight.item() < -1.5
    found = loss_fn.outlier_probability(pred, labels)["anchor"]
    clear = wrong & anchor.isfinite() & ((anchor - y).abs() > 1.0)
    assert found[clear].mean() > 0.95 and found[anchor.isfinite() & ~wrong].mean() < 0.05
    denoised = loss_fn.posterior(pred, labels).mean
    assert (denoised - y).square().mean() < 0.5 * (pred.mean - y).square().mean()


def test_an_offset_and_errors_that_are_too_small_are_found():
    torch.manual_seed(0)
    n = 3000
    y = torch.randn(n)
    claimed = Normal(y + 0.3 + 0.2 * torch.randn(n), 0.1)  # with errors of 0.2 in fact
    anchor = torch.where(torch.rand(n) < 0.3, y + 0.01 * torch.randn(n), NAN)
    loss_fn = LatentLabelLoss({"anchor": exact(), "biased": LabelSource()})
    labels = {"anchor": Normal(anchor, 0.01), "biased": claimed}
    pred = Normal(torch.zeros(n), 1.0)
    optimizer = torch.optim.Adam(loss_fn.parameters(), lr=0.03)
    for _ in range(200):
        optimizer.zero_grad()
        loss_fn(pred, labels).backward()
        optimizer.step()
    source = loss_fn.sources["biased"]
    assert source.bias.item() == pytest.approx(0.3, abs=0.02)
    assert source.scatter.item() == pytest.approx(math.sqrt(0.2**2 - 0.1**2), abs=0.02)


# ---------------------------------------------------------------------------
# A simulator and a residual
# ---------------------------------------------------------------------------

WAVE = torch.linspace(-3, 3, 40, dtype=torch.float64)


def line_profile(theta, context=None):
    """An absorption line of depth ``theta[:, 0]`` and width ``theta[:, 1]``."""
    depth, width = theta[:, :1], theta[:, 1:2]
    return 1 - depth * torch.exp(-0.5 * WAVE.square() / width.square())


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, len(WAVE)))

    def forward(self, theta, context=None):
        return self.net(theta)


def _theta(n=5):
    torch.manual_seed(1)
    return torch.stack([torch.rand(n) * 0.5 + 0.2, torch.rand(n) * 0.5 + 0.5], -1)


def test_jacobian_rows_match_autograd():
    theta = _theta()
    jac = jacobian_rows(line_profile, theta)
    for i in range(theta.shape[0]):
        ref = torch.autograd.functional.jacobian(lambda t: line_profile(t[None])[0], theta[i])
        torch.testing.assert_close(jac[i], ref)


@pytest.mark.parametrize("weighted", [False, True])
def test_the_residual_is_orthogonal_to_the_jacobian_in_the_metric_of_the_noise(weighted):
    theta = _theta()
    model = OrthogonalResidualForward(line_profile, Residual(), ridge=0.0)
    noise = torch.rand(5, len(WAVE)) * 0.05 + 0.01 if weighted else None
    comp = model.components(theta, noise_std=noise)
    w = 1.0 if noise is None else noise.square().reciprocal()
    score = (comp.jacobian * (w * comp.residual).unsqueeze(-1)).sum(1)  # J^T W r_perp
    scale = (comp.jacobian.abs() * (w * comp.residual.abs()).unsqueeze(-1)).sum(1)
    assert (score.abs() / scale).max() < 1e-8
    torch.testing.assert_close(comp.prediction, comp.physics + comp.residual)


def test_a_parallel_discrepancy_is_removed_and_its_share_reported():
    theta = _theta()
    jac = jacobian_rows(line_profile, theta)
    parallel = (jac @ torch.tensor([0.05, -0.1])).detach()
    model = OrthogonalResidualForward(line_profile, lambda t, c: parallel, ridge=0.0)
    torch.testing.assert_close(model(theta), line_profile(theta), atol=1e-9, rtol=0)
    share = model.parallel_fraction(theta, parallel)
    torch.testing.assert_close(share, torch.ones(5), atol=1e-7, rtol=0)
    other = OrthogonalResidualForward(line_profile, Residual(), ridge=0.0)
    share = model.parallel_fraction(theta, other.components(theta).residual.detach())
    torch.testing.assert_close(share, torch.zeros(5), atol=1e-8, rtol=0)


def test_gradients_reach_theta_and_the_residual():
    theta = _theta().requires_grad_(True)
    residual = Residual()
    OrthogonalResidualForward(line_profile, residual)(theta).square().sum().backward()
    assert theta.grad is not None and theta.grad.isfinite().all()
    assert all(p.grad is not None for p in residual.parameters())


def test_a_parallel_discrepancy_biases_theta_as_documented():
    """Without anchors the parallel part of the missing physics becomes a label offset."""
    torch.manual_seed(0)
    a = torch.randn(30, 2)

    def linear(theta, context=None):
        return theta @ a.T

    truth, shift = torch.tensor([[0.3, -0.7]]), torch.tensor([0.2, 0.1])
    rest = torch.randn(1, 30)
    rest = rest - (a @ torch.linalg.lstsq(a, rest.T).solution).T
    seen = linear(truth) + (a @ shift)[None] + rest
    # A residual that has learned the whole discrepancy.
    model = OrthogonalResidualForward(linear, lambda t, c: (a @ shift)[None] + rest, ridge=0.0)
    theta = torch.zeros(1, 2, requires_grad=True)
    optimizer = torch.optim.LBFGS([theta], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = (seen - model(theta)).square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    torch.testing.assert_close(theta.detach(), truth + shift, atol=1e-5, rtol=0)
