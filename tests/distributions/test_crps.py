"""The CRPS by closed forms and by quadrature, against a far finer rule and exact sums."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.distributions as D
from scipy import stats
from scipy.integrate import quad

from torchregress.distributions import (
    FlowDistribution,
    QuantileDistribution,
    ZeroInflatedPoisson,
    censor,
    convolve,
    marginal,
    mixture,
    propagate,
    tree_map,
    truncate,
)
from torchregress.distributions._quadrature import crps_by_quadrature
from torchregress.distributions._univariate import _cdf, _quantile
from torchregress.distributions.crps import exact_crps
from torchregress.distributions.pytree import _reference_tensor
from torchregress.metrics import crps
from torchregress.models import create_flow_model

from ._cases import CASES

F64 = torch.float64
LEVELS = (1e-4, 0.1, 0.5, 0.9, 1 - 1e-4)


def _t(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=F64)


def _targets(d: D.Distribution, levels: tuple[float, ...] = LEVELS) -> torch.Tensor:
    """Quantiles of a ``d`` with batch shape ``[N]`` as targets ``[levels, N]``."""
    q = _t(*levels)[:, None].expand(-1, *d.batch_shape)
    return _quantile(d, q).detach().to(_reference_tensor(d))


def _integral(
    d: D.Distribution, y: torch.Tensor, low: float = -math.inf, high: float = math.inf
) -> torch.Tensor:
    """The integral of ``(F(t) - 1{t >= y})^2`` from ``low`` to ``high``, for ``y [M, N]``: eight
    Gauss-Legendre nodes between each two of 800 quantiles."""
    levels = torch.special.ndtr(torch.linspace(-8, 8, 801, dtype=F64)).clamp(1e-15, 1 - 1e-15)
    knots = _quantile(d, levels[:, None].expand(-1, *d.batch_shape)).unsqueeze(1)
    t = torch.cat([knots.expand(-1, *y.shape), y[None]]).double().clamp(low, high)
    t = t.sort(0).values
    x, w = (torch.from_numpy(v)[:, None, None, None] for v in np.polynomial.legendre.leggauss(8))
    width = t[1:] - t[:-1]
    f = _cdf(d, (t[:-1] + 0.5 * width * (1.0 + x)).to(y)).double()
    f = torch.where(t[:-1] >= y, 1.0 - f, f)
    return (0.5 * w * width * f.square()).sum((0, 1))


@pytest.mark.parametrize(
    "name",
    [
        "Cauchy",
        "Gumbel",
        "LogNormal",
        "StudentT",
        "Gamma",
        "InverseGamma",
        "Beta",
        "Kumaraswamy",
        "Chi2",
        "Exponential",
        "Uniform",
        "HalfNormal",
        "HalfCauchy",
        "Pareto",
        "Weibull",
        "GeneralizedPareto",
        "ContinuousBernoulli",
        "Transformed_affine_float",
        "SkewNormal",
        "SkewT",
        "JohnsonSU",
        "SinhArcsinh",
        "GEV",
        "AsymmetricLaplace",
        "QuantileDistribution",
        "Histogram",
    ],
)
def test_crps_of_every_family_matches_a_fine_integral(name: str) -> None:
    d = CASES[name]()
    y = _targets(d)
    got = crps(d.expand(y.shape), y, reduction="none")
    torch.testing.assert_close(got.double(), _integral(d, y), rtol=2e-4, atol=0)
    single = tree_map(torch.Tensor.float, d).expand(y.shape)
    torch.testing.assert_close(
        crps(single, y.float(), reduction="none"), got.float(), rtol=5e-6, atol=0
    )


_ONE = _t(1.0)
HARD = {
    "two scales": lambda: mixture([D.StudentT(4.0, 0 * _ONE, 1e-4), D.StudentT(4.0, _ONE, 1.0)]),
    "far apart": lambda: mixture([D.Gumbel(-1e3 * _ONE, 1.0), D.Gumbel(1e3 * _ONE, 0.01)]),
    "no variance": lambda: D.Pareto(_ONE, 1.5 * _ONE),
    "very skewed": lambda: D.LogNormal(0 * _ONE, 3.0),
    "a sharp edge": lambda: D.Weibull(_ONE, 0.3 * _ONE),
    "far from zero": lambda: D.Gumbel(1e6 * _ONE, 0.01),
    "truncated": lambda: truncate(D.StudentT(3.0, 0 * _ONE, 1.0), low=1.0, high=30.0),
    "convolved": lambda: convolve(D.Exponential(_ONE), D.Normal(0 * _ONE, 0.05)),
}


@pytest.mark.parametrize("name", HARD)
def test_crps_of_awkward_shapes(name: str) -> None:
    d = HARD[name]()
    y = _targets(d)
    got = torch.stack([crps(d, v, reduction="none") for v in y])
    torch.testing.assert_close(got, _integral(d, y), rtol=2e-3, atol=0)


JUMPS = {
    "limits": lambda: censor(D.Gumbel(0 * _ONE, 1.0), low=0.3, high=2.0),
    "limits on another scale": lambda: propagate(
        D.ExpTransform(), censor(D.Normal(0 * _ONE, 1.0), low=-1.0, high=2.0)
    ),
    "one of two with a limit": lambda: mixture(
        [censor(D.Normal(0 * _ONE, 1.0), low=0.0), D.StudentT(4.0, _ONE, 0.5)]
    ),
    "a density that jumps": lambda: mixture(
        [truncate(D.Normal(0 * _ONE, 1.0), low=0.3), D.Laplace(_ONE, 1.0)]
    ),
}


@pytest.mark.parametrize("name", JUMPS)
def test_crps_beside_a_jump(name: str) -> None:
    d = JUMPS[name]()
    y = _t(-1.0, 0.0, 0.3, 0.367, math.exp(-1.0), 2.0, 7.0)
    y = torch.cat([y - 1e-3, y, y + 1e-3])[:, None]
    got = crps(d.expand(y.shape), y, reduction="none")
    torch.testing.assert_close(got, _integral(d, y), rtol=1e-4, atol=0)


def test_crps_in_other_units() -> None:
    """The score of ``a + b Y`` is that of ``Y`` times ``|b|``, by its formula if it has one."""
    a, b, y = _t(0.5), _t(2.0, -0.4, 3.0), _t(1.7, -2.0, 8.0)
    for d in (
        D.Gamma(_t(0.3), _t(1.5)),
        D.Poisson(_t(3.0)),
        D.StudentT(3.0, _t(0.2)),
        D.Gumbel(_t(0.2), 1.0),
    ):
        units = D.TransformedDistribution(d.expand((3,)), D.AffineTransform(a, b))
        want = b.abs() * crps(d.expand((3,)), (y - a) / b, reduction="none")
        torch.testing.assert_close(crps(units, y, reduction="none"), want, rtol=1e-12, atol=0)
        twice = D.TransformedDistribution(units, [D.AffineTransform(1.0, 2.0)])
        got = crps(twice, 1.0 + 2.0 * y, reduction="none")
        torch.testing.assert_close(got, 2.0 * want, rtol=1e-12, atol=0)
    log_y = D.TransformedDistribution(
        D.Normal(_t(0.2), 0.7), [D.ExpTransform(), D.AffineTransform(a, 2.0)]
    )
    want = 2.0 * crps(D.LogNormal(_t(0.2), 0.7), _t(0.6), reduction="none")
    torch.testing.assert_close(crps(log_y, _t(1.7), reduction="none"), want, rtol=1e-4, atol=0)


def test_crps_of_a_flow_with_one_target() -> None:
    torch.manual_seed(0)
    flow = create_flow_model(1, 2).double()
    for p in flow.parameters():
        p.data += 0.2 * torch.randn_like(p)
    d = FlowDistribution(flow, torch.randn(6, 2, dtype=F64))
    y = d.sample()
    with torch.no_grad():
        got = crps(d, y, reduction="none")
        want = _integral(marginal(d, 0), y.mT)
    torch.testing.assert_close(got.mT, want, rtol=2e-4, atol=0)


@pytest.mark.parametrize("df", [0.6, 0.75, 1.0, 1.0 + 1e-9, 1.5])
def test_crps_of_a_student_t_is_finite_above_half_a_degree_of_freedom(df: float) -> None:
    # The variance is infinite, and below 1 so is the mean.
    y = _t(0.0, 0.4, -3.0, 50.0)
    want = [
        quad(lambda z: stats.t.cdf(z, df) ** 2, -np.inf, v, limit=500)[0]
        + quad(lambda z: stats.t.sf(z, df) ** 2, v, np.inf, limit=500)[0]
        for v in y.tolist()
    ]
    got = crps(D.StudentT(df, 2.0 + 0 * y, 3.0), 2.0 + 3.0 * y, reduction="none")
    torch.testing.assert_close(got, 3.0 * _t(*want), rtol=1e-6, atol=0)
    if df == 1.0:
        torch.testing.assert_close(
            crps(D.Cauchy(2.0 + 0 * y, 3.0), 2 + 3 * y, reduction="none"), got
        )
        assert got[0].item() == pytest.approx(6 * math.log(2) / math.pi, rel=1e-12)


def test_crps_is_infinite_where_its_integral_is() -> None:
    assert crps(D.StudentT(0.5, _t(0.0)), _t(1.0)) == math.inf
    y = _t(math.inf, -math.inf, 0.3)
    for d in (D.Normal, D.Gumbel, D.Cauchy):
        got = crps(d(torch.zeros_like(y), 1.0), y, reduction="none")
        assert got.isinf().tolist() == [True, True, False]
    y = _t(math.nan, 0.3)
    got = crps(D.Gumbel(torch.zeros_like(y), 1.0), y, reduction="none")
    assert got.isnan().tolist() == [True, False]


COUNTS = {
    "Poisson": lambda: D.Poisson(_t(0.3, 3.7, 5e4)),
    "NegativeBinomial": lambda: D.NegativeBinomial(_t(0.4, 2.5, 300.0), probs=_t(0.9, 0.6, 0.8)),
    "Binomial": lambda: D.Binomial(_t(1.0, 12.0, 4e3), probs=_t(0.4, 0.3, 0.6)),
    "Geometric": lambda: D.Geometric(_t(0.8, 0.2, 0.01)),
    "ZeroInflatedPoisson": lambda: ZeroInflatedPoisson(_t(0.3, 8.0, 900.0), _t(-1.0, 0.5, 0.0)),
    "two kinds": lambda: mixture(
        [
            D.Poisson(_t(2.0, 30.0, 800.0)),
            D.NegativeBinomial(_t(5.0, 2.0, 9.0), probs=_t(0.5, 0.9, 0.3)),
        ]
    ),
}


@pytest.mark.parametrize("name", COUNTS)
def test_crps_of_counts_is_a_sum_over_the_counts(name: str) -> None:
    d = COUNTS[name]()
    y = _targets(d)
    y = torch.cat([y, y + 0.3, -1.5 + 0 * y[:1]])  # also between two counts, and below all
    k = torch.arange(-2.0, 60_000.0, dtype=F64)[:, None]
    f = _cdf(d, k)
    want = []
    for v in y:
        share = (v - k).clamp(0.0, 1.0)  # of the step from k to k + 1 that lies below v
        want.append((share * f.square() + (1.0 - share) * (1.0 - f).square()).sum(0))
    got = torch.stack([crps(d, v, reduction="none") for v in y])
    torch.testing.assert_close(got, torch.stack(want), rtol=2e-4, atol=0)


CENSORED = {
    "gumbel": lambda: D.Gumbel(_t(0.5, 0.0), 1.0),
    "student": lambda: D.StudentT(3.0, _t(0.5, 0.0), 1.0),
    "mixture": lambda: mixture([D.Normal(_t(0.5, 0.0), 0.1), D.Laplace(_t(2.0, -9.0), 1.0)]),
}


@pytest.mark.parametrize("name", CENSORED)
def test_crps_of_censored_values_is_that_between_the_bounds(name: str) -> None:
    base = CENSORED[name]()
    y = _t(-1.0, 0.0, 0.7, 2.0, 3.5)[:, None].expand(-1, 2)
    got = torch.stack([crps(censor(base, low=0.0, high=2.0), v, reduction="none") for v in y])
    inside = y.clamp(0.0, 2.0)
    want = _integral(base, inside, 0.0, 2.0) + (y - inside).abs()
    torch.testing.assert_close(got, want, rtol=2e-4, atol=0)


@pytest.mark.parametrize("bounds", [(None, 4.0), (2.0, None), (0.5, 4.75), (2.25, 2.5)])
def test_crps_of_censored_counts(bounds: tuple[float | None, float | None]) -> None:
    d = censor(D.Poisson(_t(1.5, 4.0)), *bounds)
    t = torch.arange(-1.0, 40.0, 0.125, dtype=F64)[:, None]  # the CDF only jumps on this grid
    for y in (0.0, 0.5, 2.25, 3.0, 4.75, 7.0):
        want = 0.125 * (d.cdf(t) - (t >= y).double()).square().sum(0)
        got = crps(d, _t(y, y), reduction="none")
        torch.testing.assert_close(got, want, rtol=3e-5, atol=0)


def test_crps_of_many_normals_is_that_of_every_pair() -> None:
    def mean_abs(n: D.Normal) -> torch.Tensor:
        zero = torch.zeros_like(n.loc)
        return 2.0 * n.variance * n.log_prob(zero).exp() + n.loc * (1.0 - 2.0 * n.cdf(zero))

    torch.manual_seed(0)
    loc, scale = torch.randn(3, 60, dtype=F64), 0.05 + torch.rand(3, 60, dtype=F64)
    y = _t(-2.0, 0.1, 1.0)
    pairs = D.Normal(loc[:, :, None] - loc[:, None], torch.hypot(scale[:, :, None], scale[:, None]))
    want = mean_abs(D.Normal(y[:, None] - loc, scale)).mean(1) - 0.5 * mean_abs(pairs).mean((1, 2))
    got = crps(mixture(D.Normal(loc, scale), dim=1), y, reduction="none")
    torch.testing.assert_close(got, want, rtol=1e-4, atol=0)


def test_crps_by_quadrature_trains_a_distribution() -> None:
    loc, y = torch.zeros(5, dtype=F64, requires_grad=True), _t(-1.5, 0.0, 0.4, 2.0, 9.0)
    y.requires_grad_()
    d = D.Gumbel(loc, 2.0)
    by_y, by_loc = torch.autograd.grad(crps(d, y, reduction="sum"), (y, loc))
    torch.testing.assert_close(by_y, 2.0 * d.cdf(y) - 1.0, rtol=0, atol=2e-5)
    torch.testing.assert_close(by_loc, -by_y, rtol=0, atol=2e-5)


def test_crps_by_quadrature_in_every_layout_and_transform(monkeypatch) -> None:
    loc = torch.linspace(-1.0, 1.0, 6, dtype=F64)

    def score(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return crps(D.Gumbel(m, 1.5, validate_args=False), v, reduction="none")

    want = score(loc, -loc)
    assert score(loc[:0], loc[:0]).shape == (0,)
    torch.testing.assert_close(score(loc[1], -loc[1]), want[1], rtol=1e-6, atol=0)
    grid = score(loc.reshape(2, 3), -loc.reshape(2, 3))
    torch.testing.assert_close(grid.flatten(), want, rtol=1e-6, atol=0)
    event = crps(D.Independent(D.Gumbel(loc[None], 1.5), 1), -loc[None], reduction="none")
    torch.testing.assert_close(event[0], want, rtol=1e-6, atol=0)
    torch.testing.assert_close(torch.vmap(score)(loc, -loc), want, rtol=1e-4, atol=0)
    monkeypatch.setattr(D.Distribution, "_validate_args", False)
    compiled = torch.compile(score, fullgraph=True, backend="aot_eager")
    torch.testing.assert_close(compiled(loc, -loc), want, rtol=1e-4, atol=0)


def _noisy_laws(n: int, dtype: torch.dtype = F64) -> dict[str, D.Distribution]:
    g = torch.Generator().manual_seed(4)
    a, s = (torch.randn(n, generator=g, dtype=dtype), 0.3 + torch.rand(n, generator=g, dtype=dtype))
    loc, scale = 4.0 * torch.randn(n, 3, generator=g, dtype=dtype), 0.2 + 2.0 * s[:, None]
    levels = torch.linspace(0.05, 0.95, 19, dtype=dtype)
    weights = D.Categorical(logits=torch.randn(n, 3, generator=g, dtype=dtype))
    return {
        "student": D.StudentT(3.0 * torch.ones_like(a), a, s),
        "cauchy": D.StudentT(torch.ones_like(a), a, s),
        "gamma": D.Gamma(1.0 + s, s),
        "infinite at 0": D.Gamma(0.5 * torch.ones_like(s), s),
        "uniform": D.Uniform(a, a + s),
        "quantiles": QuantileDistribution(levels, a[:, None] + s[:, None] * levels.logit()),
        "truncated": truncate(D.Normal(a, s), low=torch.zeros_like(a)),
        "poisson": D.Poisson(8.0 * s),
        "students": D.MixtureSameFamily(weights, D.StudentT(4.0, loc, scale)),
        "cut peaks": truncate(D.MixtureSameFamily(weights, D.Normal(loc, scale)), low=-1.0),
        "two families": mixture([D.Normal(a, s), D.StudentT(4.0 * torch.ones_like(a), a + 3, s)]),
        "wrapped peaks": convolve(D.Uniform(a, a + 1), D.Laplace(a, s)),
    }


@pytest.mark.parametrize("sigma", [0.03, 0.6, 20.0])
@pytest.mark.parametrize("name", list(_noisy_laws(1)))
def test_crps_with_normal_noise(name: str, sigma: float) -> None:
    """The nodes for the noise-free part against the integral of the CDF, in both precisions."""
    law = _noisy_laws(6)[name]
    law = convolve(law, D.Normal(torch.zeros(6, dtype=F64), sigma))
    y = law.sample(torch.Size([3]))
    y[0] = law.sample() + 5.0 * sigma + 5.0
    score = exact_crps(law, y)
    exact = crps_by_quadrature(law, y)
    torch.testing.assert_close(score, exact, rtol=2e-3 if name == "cauchy" else 5e-4, atol=0)
    single = tree_map(lambda t: t.float() if t.is_floating_point() else t, law)
    found = exact_crps(single, y.float()).to(F64)
    torch.testing.assert_close(found, score, rtol=1e-4, atol=0)


@pytest.mark.parametrize("name", ["student", "gamma", "uniform", "quantiles", "students"])
def test_crps_with_normal_noise_trains(name: str) -> None:
    law = convolve(_noisy_laws(3)[name], D.Normal(torch.zeros(3, dtype=F64), 0.4))
    y, grads = law.sample(), []
    for score in (lambda d: crps(d, y, reduction="sum"), lambda d: crps_by_quadrature(d, y).sum()):
        leaves: list[torch.Tensor] = []

        def leaf(t: torch.Tensor) -> torch.Tensor:
            leaves.append(t.detach().clone().requires_grad_())
            return leaves[-1]

        score(tree_map(leaf, law)).backward()
        grads.append([torch.zeros_like(t) if t.grad is None else t.grad for t in leaves])
    for one, two in zip(*grads, strict=True):
        torch.testing.assert_close(one, two, atol=2e-3, rtol=0)


def test_crps_with_normal_noise_of_a_map_with_a_pole() -> None:
    """The reciprocal of a gamma is infinite at the end 0 of the gamma's support."""
    y = torch.tensor([0.4, 2.5], dtype=F64)
    a = torch.tensor([3.0, 6.0], dtype=F64, requires_grad=True)

    def law(a: torch.Tensor) -> D.Distribution:
        return convolve(D.InverseGamma(a, 2.0), D.Normal(0.0 * y, 0.4))

    def score(a: torch.Tensor) -> torch.Tensor:
        return crps(law(a), y, reduction="none")

    x = law(a).sample((1_000_000,))
    drawn = (x - y).abs().mean(0) - 0.5 * (x[::2] - x[1::2]).abs().mean(0)
    torch.testing.assert_close(score(a), drawn, atol=4e-3, rtol=0)
    (slope,) = torch.autograd.grad(score(a).sum(), a)
    step = 1e-4
    change = (score(a + step) - score(a - step)) / (2.0 * step)
    torch.testing.assert_close(slope, change, rtol=1e-3, atol=1e-6)


def test_crps_with_normal_noise_of_one_law() -> None:
    """Without a batch axis, and with the noise first."""
    one = convolve(D.Normal(0.0, 0.5), D.StudentT(3.0, 1.0, 2.0))
    many = convolve(D.StudentT(torch.full((4,), 3.0), 1.0, 2.0), D.Normal(0.0, 0.5))
    y = torch.linspace(-3.0, 5.0, 4)
    torch.testing.assert_close(
        crps(one, y[1], reduction="none"), crps(many, y, reduction="none")[1]
    )
