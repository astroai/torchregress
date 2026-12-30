"""CTI: a call returns the predictions, unchanged, carrying their density level sets.

``contains(out, y)`` is membership in the set and ``interval(out)`` its smallest enclosing
interval.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Bernoulli,
    Categorical,
    Cauchy,
    ComposeTransform,
    Distribution,
    ExpTransform,
    FisherSnedecor,
    Gamma,
    Independent,
    LogNormal,
    MixtureSameFamily,
    NegativeBinomial,
    Normal,
    Poisson,
    StudentT,
)

import torchregress.metrics as M
from torchregress.conformal import CTI, SplitConformal
from torchregress.distributions import (
    Histogram,
    censor,
    contains,
    interval,
    mixture,
    propagate,
    tree_map,
)
from torchregress.losses import NormalizingFlowLoss
from torchregress.models import create_flow_model

ALPHA = 0.1
F64 = torch.float64
LOG1P = ComposeTransform([AffineTransform(1.0, 1.0), ExpTransform().inv])


def _problem(n: int, seed: int) -> tuple[Tensor, Normal]:
    """Noise that grows with ``x``, and predictions that are too narrow."""
    g = torch.Generator().manual_seed(seed)
    x = 3 * torch.rand(n, generator=g, dtype=F64)
    sigma = 0.2 + 0.5 * x
    return x + sigma * torch.randn(n, generator=g, dtype=F64), Normal(x, 0.8 * sigma)


def _rows(pred: Distribution, idx: slice) -> Distribution:
    return tree_map(lambda t: t[idx], pred)


def _normal_level_set(dist: Normal, threshold: Tensor) -> tuple[Tensor, Tensor]:
    """``{y : -log N(y | m, s) <= t}``, which is ``m -+ s sqrt(2 (t - log(s sqrt(2 pi))))``."""
    half = dist.scale * (2 * (threshold - torch.log(dist.scale * math.sqrt(2 * math.pi)))).sqrt()
    return dist.loc - half, dist.loc + half


def test_the_sets_are_density_level_sets() -> None:
    y, pred = _problem(3000, 0)
    cal, new = slice(0, 1000), slice(1000, None)
    cp = CTI(alpha=ALPHA).fit(_rows(pred, cal), y[cal])
    scores = -_rows(pred, cal).log_prob(y[cal])
    assert cp.threshold_ == scores.sort().values[math.ceil(1001 * 0.9) - 1]
    given = _rows(pred, new)
    out = cp(given)
    assert type(out) is Normal and out.loc.equal(pred.loc[new])  # the prediction, unchanged
    assert not hasattr(given, "_torchregress_set")  # and the input left alone
    assert contains(out, y[new]).equal(-out.log_prob(y[new]) <= cp.threshold_)
    lower, upper = interval(out)
    want = _normal_level_set(out, cp.threshold_)
    torch.testing.assert_close((lower, upper), want, rtol=0, atol=1e-9)
    # several values per row lead with a sample axis
    far = out.loc + 2 * (upper - out.loc)
    assert contains(out, torch.stack([out.loc, far])).float().mean(1).tolist() == [1.0, 0.0]
    # the metrics score these sets
    share = contains(out, y[new]).double().mean()
    torch.testing.assert_close(M.coverage(out, y[new]), share)
    torch.testing.assert_close(M.interval_width(out), (upper - lower).mean())


def test_level_sets_are_smaller_than_intervals_of_one_width() -> None:
    """The right model: the smallest average size of all sets with the same coverage."""
    torch.manual_seed(0)
    scale = torch.exp(torch.randn(6000, dtype=F64))
    pred = Normal(torch.zeros(6000, dtype=F64), scale)
    y = pred.sample()
    cal, new = slice(0, 3000), slice(3000, None)
    sizes = {
        cls.__name__: float(
            M.interval_width(cls(alpha=ALPHA).fit(_rows(pred, cal), y[cal])(_rows(pred, new)))
        )
        for cls in (CTI, SplitConformal)
    }
    assert sizes["CTI"] < 0.8 * sizes["SplitConformal"]


def test_weighted_sets_that_hold_every_value() -> None:
    y, pred = _problem(1500, 3)
    weights = torch.linspace(0.5, 1.5, 1000, dtype=F64)
    cp = CTI(alpha=ALPHA).fit(_rows(pred, slice(0, 1000)), y[:1000], weights=weights)
    heavy = torch.ones(500, dtype=F64)
    heavy[:2] = 1e6  # no calibration weight is left
    with pytest.warns(UserWarning, match="2 of 500 prediction sets are unbounded"):
        out = cp(_rows(pred, slice(1000, None)), test_weights=heavy)
    lower, upper = interval(out)
    assert lower[:2].eq(-math.inf).all() and upper[:2].eq(math.inf).all()
    assert torch.isfinite(lower[2:]).all() and torch.isfinite(upper[2:]).all()
    far = torch.full((500,), 1e6, dtype=F64)
    assert contains(out, far).tolist() == [True, True] + [False] * 498


def _bimodal(n: int) -> MixtureSameFamily:
    loc = torch.tensor([-2.0, 2.0], dtype=F64).expand(n, 2)
    return MixtureSameFamily(Categorical(torch.ones(n, 2, dtype=F64)), Normal(loc, 0.5))


HEAVY = {
    "StudentT": lambda m: StudentT(torch.full_like(m, 1.5), m, 1.0),
    "Cauchy": lambda m: Cauchy(m, 0.5),
    "log-normal": lambda m: LogNormal(m, 2.0),
    "narrow and broad": lambda m: mixture([Normal(m, 1e-3), Normal(m + 0.3, 1.0)]),
    "without a CDF": lambda m: FisherSnedecor(torch.full_like(m, 4.0), m.exp()),
}


@pytest.mark.parametrize("dtype", [torch.float32, F64])
@pytest.mark.parametrize("name", HEAVY)
def test_the_interval_of_a_set_holds_it_whatever_the_tails(name: str, dtype: torch.dtype) -> None:
    """The mode may be a thousandth as wide as the spread, which may be infinite."""
    torch.manual_seed(0)
    pred = HEAVY[name](torch.randn(4000, dtype=dtype))
    y = pred.sample()
    half = [tree_map(lambda t: t[k::2] if t.dim() else t, pred) for k in (0, 1)]  # noqa: B023
    for alpha in (0.1, 0.5):
        out = CTI(alpha).fit(half[0], y[::2])(half[1])
        held, (lower, upper) = contains(out, y[1::2]), interval(out)
        assert abs(held.double().mean() - (1 - alpha)) < 0.05
        within = (lower <= y[1::2]) & (y[1::2] <= upper)
        assert (held & ~within).double().mean() < 2e-3


def test_the_gap_between_two_modes_is_out() -> None:
    torch.manual_seed(1)
    out = CTI(alpha=ALPHA).fit(_bimodal(1000), _bimodal(1000).sample())(_bimodal(300))
    values = torch.tensor([-2.0, 0.0, 2.0], dtype=F64)[:, None].expand(3, 300)
    assert contains(out, values).float().mean(1).tolist() == [1.0, 0.0, 1.0]
    lower, upper = interval(out)  # the hull of both modes, tight at both ends
    assert (lower < -2.5).all() and (upper > 2.5).all()
    assert contains(out, lower + 1e-6).all() and not contains(out, lower - 1e-6).any()
    assert contains(out, upper - 1e-6).all() and not contains(out, upper + 1e-6).any()


def test_values_outside_the_support_are_out() -> None:
    torch.manual_seed(2)
    rate = 0.5 + torch.rand(1500, dtype=F64)
    pred = Gamma(torch.full_like(rate, 2.0), rate)
    y = pred.sample()
    out = CTI(alpha=ALPHA).fit(_rows(pred, slice(0, 1000)), y[:1000])(
        _rows(pred, slice(1000, None))
    )
    assert not contains(out, torch.full((500,), -1.0, dtype=F64)).any()
    assert contains(out, 1.0 / rate[1000:]).all()  # the mode
    lower, upper = interval(out)
    assert (lower > 0).all() and (upper > 1.0 / rate[1000:]).all()


POINT_MASSES = {
    "Poisson": lambda r: Poisson(r),
    "NegativeBinomial": lambda r: NegativeBinomial(r, torch.full_like(r, 0.7)),
    "Bernoulli": lambda r: Bernoulli(r / 20.0),
    "Poisson[3k + 2]": lambda r: propagate(AffineTransform(2.0, 3.0), Poisson(r)),
    "Poisson[log]": lambda r: propagate(LOG1P, Poisson(r)),
    "Poisson[saturated]": lambda r: censor(Poisson(r), high=9.0),
    "mixture": lambda r: mixture([Poisson(r), Poisson(4.0 * r)]),
    "Normal[limit]": lambda r: censor(Normal(r - 5.0, 1.0), low=0.0),
    "Normal[limit, exp]": lambda r: propagate(
        ExpTransform(), censor(Normal(r - 5.0, 1.0), low=0.0, high=2.0)
    ),
}


@pytest.mark.parametrize("name", POINT_MASSES)
def test_the_interval_of_a_set_of_counts_ends_at_counts(name: str) -> None:
    """A grid passes between whole numbers: 5% of Poisson targets were in the interval."""
    torch.manual_seed(3)
    pred = POINT_MASSES[name](1.0 + 9.0 * torch.rand(900, dtype=F64))
    y = pred.sample()
    out = CTI(alpha=ALPHA).fit(_rows(pred, slice(0, 600)), y[:600])(_rows(pred, slice(600, None)))
    lower, upper = interval(out)
    inside = contains(out, y[600:])
    assert 0.84 < inside.double().mean() <= 1.0
    assert not (inside & ((y[600:] < lower) | (y[600:] > upper))).any()
    assert lower.isfinite().all() and upper.isfinite().all()
    if not name.startswith("Normal"):
        assert contains(out, lower).all() and contains(out, upper).all()


class _NoCdf(Distribution):
    """A density over events of one element without mean, CDF or quantiles."""

    arg_constraints: dict = {}

    def __init__(self, loc: Tensor, scale: Tensor) -> None:
        self.inner = Normal(loc.unsqueeze(-1), scale.unsqueeze(-1))
        super().__init__(loc.shape, torch.Size([1]), validate_args=False)

    def log_prob(self, value: Tensor) -> Tensor:
        return self.inner.log_prob(value).squeeze(-1)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        return self.inner.sample(sample_shape)


def test_a_density_without_a_cdf_matches_the_closed_form(monkeypatch) -> None:
    y, pred = _problem(1000, 5)
    cal, new = _rows(pred, slice(0, 800)), _rows(pred, slice(800, None))
    cp = CTI(alpha=ALPHA).fit(_NoCdf(cal.loc, cal.scale), y[:800, None])
    assert cp.threshold_ == CTI(alpha=ALPHA).fit(cal, y[:800]).threshold_
    lower, upper = interval(cp(_NoCdf(new.loc, new.scale)))
    assert lower.shape == (200, 1)
    want = tuple(t[:, None] for t in _normal_level_set(new, cp.threshold_))
    torch.testing.assert_close((lower, upper), want, atol=1e-6, rtol=0)
    monkeypatch.setattr("torchregress.utils.numerics._BLOCK", 50_000)
    in_blocks = interval(cp(_NoCdf(new.loc, new.scale)))
    torch.testing.assert_close(in_blocks, want, atol=1e-6, rtol=0)


def test_a_flow_with_groups() -> None:
    torch.manual_seed(0)
    context = torch.randn(900, 1)
    y = context + 0.5 * torch.randn(900, 1)
    head = NormalizingFlowLoss(create_flow_model(1, 1, n_transforms=2))
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    for _ in range(100):
        opt.zero_grad()
        head(context[:400], y[:400]).backward()
        opt.step()
    groups = (context[:, 0] > 0).long()
    cal, new = slice(400, 700), slice(700, None)
    with torch.no_grad():
        cp = CTI(alpha=ALPHA).fit(head.distribution(context[cal]), y[cal], groups=groups[cal])
        out = cp(head.distribution(context[new]), groups=groups[new])
        lower, upper = interval(out)
        inside = contains(out, y[new])
    assert lower.shape == upper.shape == (200, 1) and bool((lower < upper).all())
    assert 0.8 < float(inside.double().mean()) < 0.98
    assert bool((inside <= ((lower <= y[new]) & (y[new] <= upper)).squeeze(-1)).all())


def test_a_column_of_targets_is_one_target_per_row() -> None:
    """``GaussianNLLLoss().distribution(net(x))`` has the batch shape ``[n, 1]``."""
    y, pred = _problem(900, 6)
    cal, new = slice(0, 500), slice(500, None)
    flat = CTI(alpha=ALPHA).fit(_rows(pred, cal), y[cal])
    column = CTI(alpha=ALPHA).fit(Normal(pred.loc[cal, None], pred.scale[cal, None]), y[cal])
    assert flat.threshold_ == column.threshold_
    want, out = flat(_rows(pred, new)), column(Normal(pred.loc[new, None], pred.scale[new, None]))
    assert contains(out, y[new, None]).squeeze(-1).equal(contains(want, y[new]))
    bounds = torch.stack(interval(out))
    assert bounds.shape == (2, 400, 1)
    torch.testing.assert_close(bounds.squeeze(-1), torch.stack(interval(want)))
    first = tree_map(lambda t: t[:7], out)  # the sets follow the rows
    torch.testing.assert_close(interval(first)[1], bounds[1, :7])
    share = contains(out, y[new, None]).double().mean()
    torch.testing.assert_close(M.coverage(out, y[new]), share)


def test_an_empty_set_has_the_mode_for_an_interval() -> None:
    """A row whose whole density stays below the level."""
    y, pred = _problem(600, 7)
    cp = CTI(alpha=ALPHA, grid_size=401).fit(_rows(pred, slice(0, 500)), y[:500])
    wide = Normal(torch.tensor([0.0, 3.0], dtype=F64), 1e3)
    out = cp(wide)
    assert not bool(contains(out, wide.mean).any())
    lower, upper = interval(out)
    assert torch.equal(lower, upper)
    assert bool(((lower - wide.mean).abs() < 2e3 * 2 * 4.8 / 400).all())  # one grid step


def test_a_vector_target_has_a_joint_set() -> None:
    torch.manual_seed(3)
    mean = torch.randn(1200, 2, dtype=F64)
    pred, y = Independent(Normal(mean, 1.0), 1), mean + 1.5 * torch.randn(1200, 2, dtype=F64)
    out = CTI(alpha=ALPHA).fit(_rows(pred, slice(0, 400)), y[:400])(_rows(pred, slice(400, None)))
    assert float(contains(out, y[400:]).double().mean()) == pytest.approx(0.9, abs=0.04)
    with pytest.raises(TypeError, match="has no interval"):
        interval(out)
    with pytest.raises(ValueError, match="Independent"):
        CTI(alpha=ALPHA).fit(Normal(mean, 1.0), y)


# ── histograms: regression as classification ──────────────────────────────────


def _histograms(n: int, seed: int) -> tuple[Tensor, Histogram]:
    g = torch.Generator().manual_seed(seed)
    edges = torch.cat([torch.linspace(-4.0, 1.0, 11), torch.linspace(1.1, 4.0, 20)]).to(F64)
    mu = torch.randn(n, generator=g, dtype=F64)
    y = (mu + 0.9 * torch.randn(n, generator=g, dtype=F64)).clamp(-3.99, 3.99)
    probs = Normal(mu.unsqueeze(-1), 0.6).cdf(edges).diff(dim=-1)
    return y, Histogram(edges, probs / probs.sum(-1, keepdim=True))


def test_the_set_of_a_histogram_is_its_densest_bins() -> None:
    y, pred = _histograms(3000, 0)
    cp = CTI(alpha=ALPHA).fit(_rows(pred, slice(0, 1000)), y[:1000])
    out = cp(_rows(pred, slice(1000, None)))
    edges = pred.edges[0] if pred.edges.dim() > 1 else pred.edges
    middle = 0.5 * (edges[1:] + edges[:-1])
    inside = contains(out, middle[:, None].expand(-1, 2000))  # [bins, n]
    assert inside.T.equal(out.density >= torch.exp(-cp.threshold_))
    lower, upper = interval(out)  # from the first bin of the set to the last
    k = torch.arange(len(middle))[:, None]
    first = torch.where(inside, k, 99).amin(0)
    last = torch.where(inside, k, -1).amax(0)
    assert lower.equal(edges[first]) and upper.equal(edges[last + 1])
    assert not contains(out, torch.full((2000,), 4.5, dtype=F64)).any()  # beyond the edges
    share = [
        contains(cp.fit(_rows(p, slice(0, 1000)), t[:1000])(_rows(p, slice(1000, None))), t[1000:])
        for t, p in (_histograms(5000, seed) for seed in range(20, 25))
    ]
    assert 0.88 < float(torch.cat(share).double().mean()) < 0.94  # equal scores in a bin
