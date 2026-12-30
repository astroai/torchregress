"""Affine maps of a distribution's outcome, which the post-hoc calibrators return.

``scale_about(d, c, k)`` is the law of ``c + k (Y - c)`` and ``shift(d, delta)`` that of
``Y + delta``; ``propagate(AffineTransform(loc, k), d)`` is that of ``loc + k Y``. Every case is
checked through draws of ``d`` mapped forward: the CDF and the density of the result there against
those of ``d``, and the moments where ``d`` has them.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from torchregress.distributions import (
    Empirical,
    StudentTMixture,
    cdf,
    convolve,
    interval,
    mixture,
    propagate,
    quantile,
    tree_map,
    truncate,
)
from torchregress.distributions._affine import AffineTransformed, scale_about, shift
from torchregress.distributions._recalibrated import Reweighted
from torchregress.distributions.operators import Censored, Mixture, Truncated, _cdf
from torchregress.metrics import crps

from ._cases import CASES, N, P, _pos, _r, _tril

F64 = torch.float64

EXTRA = {
    "Mixture": lambda: Mixture(
        [D.Normal(torch.zeros(N, dtype=F64), 1.0), D.Laplace(torch.ones(N, dtype=F64), 2.0)]
    ),
    "Censored": lambda: Censored(
        D.Normal(torch.zeros(N, dtype=F64), 1.0), torch.full((N,), -0.5, dtype=F64), None
    ),
    "Truncated": lambda: Truncated(
        D.Normal(torch.zeros(N, dtype=F64), 1.0), None, torch.full((N,), 1.0, dtype=F64)
    ),
}
ALL = {**CASES, **EXTRA}

# The same family after the map: loc and scale move, shape parameters stay.
SAME_FAMILY = {
    "Normal",
    "Normal_float_scale",
    "Laplace",
    "Cauchy",
    "Gumbel",
    "StudentT",
    "Uniform",
    "Independent",
    "MixtureSameFamily",
    "MixtureSameFamily_shared_weights",
    "SkewNormal",
    "SkewT",
    "JohnsonSU",
    "SinhArcsinh",
    "GEV",
    "AsymmetricLaplace",
    "Empirical",
    "QuantileDistribution",
    "Histogram",
    *EXTRA,
}


def _scalar_continuous(d: D.Distribution) -> bool:
    base = d.base_dist if isinstance(d, D.Independent) else d
    try:
        discrete = base.support.is_discrete
    except NotImplementedError:
        discrete = False
    return not discrete and not base.event_shape


CONTINUOUS = sorted(name for name, make in ALL.items() if _scalar_continuous(make()))


def _map(
    d: D.Distribution, how: str
) -> tuple[D.Distribution, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The mapped distribution, and ``center``, ``k`` and ``delta`` of the outcome map
    ``y = center + k (x - center) + delta``."""
    shape = d.batch_shape + d.event_shape
    g = torch.Generator().manual_seed(1)
    zero, one = torch.zeros(shape, dtype=F64), torch.ones(shape, dtype=F64)
    if how == "shift":
        delta = torch.randn(shape, generator=g, dtype=F64)
        return shift(d, delta), zero, one, delta
    center = torch.randn(shape, generator=g, dtype=F64)
    k = 0.5 + torch.rand(shape, generator=g, dtype=F64) * 2.0
    if how == "propagate":
        return propagate(D.AffineTransform(center, k), d), zero, k, center
    return scale_about(d, center, k), center, k, zero


def _forward(x: torch.Tensor, center: torch.Tensor, k: torch.Tensor, delta: torch.Tensor):
    # The expression the maps evaluate, so that atoms land on the same floats.
    return center + k * (x.to(k.dtype) - center) + delta


@pytest.mark.parametrize("how", ["shift", "scale_about", "propagate"])
@pytest.mark.parametrize("name", CONTINUOUS)
def test_mapped_law_matches_the_change_of_variables(name: str, how: str) -> None:
    d = ALL[name]()
    out, center, slope, delta = _map(d, how)
    assert out.batch_shape == d.batch_shape and out.event_shape == d.event_shape
    if name in SAME_FAMILY:
        assert type(out) is type(d)
    else:
        assert isinstance(out, AffineTransformed)

    torch.manual_seed(0)
    try:
        x = d.sample((7,))
    except RuntimeError:  # torch cannot draw from a mixture with broadcast weights
        x = torch.randn((7,) + d.batch_shape + d.event_shape, dtype=F64)
    y = _forward(x, center, slope, delta)
    tol = {"rtol": 1e-7, "atol": 1e-7} if x.dtype == F64 else {"rtol": 1e-5, "atol": 1e-5}
    try:
        expected = _cdf(d, x)
    except NotImplementedError:
        expected = None
    if expected is not None and not isinstance(d, D.Independent):
        torch.testing.assert_close(_cdf(out, y), expected.to(y.dtype), **tol)
    try:
        log_p = d.log_prob(x)
    except NotImplementedError:
        return
    jacobian = slope.log()
    if isinstance(d, D.Independent):
        jacobian = jacobian.sum(-1)
    finite = torch.isfinite(log_p)
    if isinstance(d, Censored):  # the atom at the bound carries a mass, not a density
        finite &= x != d.low
    torch.testing.assert_close(
        out.log_prob(y)[finite].double(), (log_p - jacobian.to(log_p.dtype))[finite].double(), **tol
    )


@pytest.mark.parametrize("name", CONTINUOUS)
def test_moments_move_with_the_map(name: str) -> None:
    d = ALL[name]()
    try:
        mean, var = d.mean, d.variance
    except NotImplementedError:
        pytest.skip(f"{name} has no moments")
    if not (torch.isfinite(mean).all() and torch.isfinite(var).all()):
        pytest.skip(f"{name} has infinite moments")
    out, center, slope, delta = _map(d, "scale_about")
    torch.testing.assert_close(out.mean, _forward(mean, center, slope, delta), rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(out.variance, slope.square() * var, rtol=1e-7, atol=1e-7)


SYMMETRIC = {
    "Normal",
    "Normal_float_scale",
    "Laplace",
    "Cauchy",
    "StudentT",
    "Independent",
    "MixtureSameFamily",
    "MixtureSameFamily_shared_weights",
    "Empirical",
    "Mixture",
}
TURNED = {"Uniform", "SkewNormal", "SkewT", "JohnsonSU", "SinhArcsinh", "AsymmetricLaplace"}
JOINT = {
    **{
        name: CASES[name]
        for name in ("MultivariateNormal", "LowRankMultivariateNormal", "MixtureSameFamily_mvn")
    },
    "StudentTMixture": CASES["StudentTMixture"],
    "StudentTMixture_diag": CASES["StudentTMixture_diag"],
    "StudentTMixture_precision": lambda: StudentTMixture(
        _r(N, 2), _r(N, 2, P), precision_tril=_tril(N, 2), df=5.0
    ),
}


@pytest.mark.parametrize("name", [*CONTINUOUS, *JOINT])
def test_negative_factors_mirror_the_law(name: str) -> None:
    """Magnitudes from logarithms of fluxes: ``25 - 2.5 x``, here for every other row."""
    d = {**ALL, **JOINT}[name]()
    shape, n = d.batch_shape + d.event_shape, len(d.event_shape)
    down = torch.arange(shape.numel()).reshape(shape) % 2 == 0
    units = D.AffineTransform(25.0 + _r(*shape), torch.where(down, -2.5, 1.0) * _pos(*shape))
    out = propagate(units, d)
    if name in SYMMETRIC | TURNED | set(JOINT):
        assert type(out) is type(d)
    else:
        assert isinstance(out, AffineTransformed)
    torch.manual_seed(0)
    x = _r(7, *shape) if "shared" in name else d.sample((7,))
    y = units.loc + units.scale * x.to(F64)
    tol = {"rtol": 1e-6, "atol": 1e-6} if x.dtype == F64 else {"rtol": 1e-4, "atol": 1e-4}
    if name != "Empirical":
        slope = units.scale.abs().log()
        want = d.log_prob(x).double() - (slope.sum(-1) if n else slope)
        seen = x != d.low if name == "Censored" else want.isfinite()  # a limit keeps its mass
        torch.testing.assert_close(out.log_prob(y).double()[seen], want[seen], **tol)
    if name not in {"FisherSnedecor", "VonMises"} | set(JOINT):  # those two have no CDF
        low, high = (units(end) for end in interval(d, alpha=0.2))
        want = torch.minimum(low, high), torch.maximum(low, high)
        torch.testing.assert_close(interval(out, alpha=0.2), want, **tol, check_dtype=False)
    if name in SYMMETRIC - {"Cauchy"} | set(JOINT):
        torch.testing.assert_close(out.mean, units(d.mean), **tol)
        torch.testing.assert_close(out.variance, units.scale.square() * d.variance, **tol)


EDGES = torch.tensor([-1.0, 0.5], dtype=F64), torch.tensor([0.3, -0.5, 1.0], dtype=F64)
COMPOSED = {
    "truncated draws": lambda: truncate(Empirical(_r(50, N)), low=-1.0),
    "shifted draws": lambda: Reweighted.by_bin(Empirical(_r(50, N)), *EDGES),
    "mixture of draws": lambda: mixture([Empirical(_r(50, N)), Empirical(_pos(50, N))], _r(N, 2)),
    "unequal draws": lambda: mixture([Empirical(_r(50, N)), Empirical(_pos(20, N))], _r(N, 2)),
    "label shift": lambda: Reweighted.by_bin(D.Normal(_r(N), 1.0), *EDGES),
    "sum": lambda: convolve(D.Laplace(_r(N), 1.0), D.Normal(torch.zeros(N, dtype=F64), 0.5)),
    "exp": lambda: propagate(D.ExpTransform(), D.Laplace(_r(N), 0.3)),
}


NO_CDF = {"FisherSnedecor", "VonMises"}


@pytest.mark.parametrize("name", [*sorted({*CONTINUOUS} - NO_CDF), *COMPOSED])
def test_a_map_with_more_batch_axes_than_the_law(name: str) -> None:
    """One shift and one scale for each of three rows, against one after the other."""
    d = {**ALL, **COMPOSED}[name]()
    if d.event_shape:
        pytest.skip("one row of targets has one map")
    move, k = _r(3, N), (0.3 * _r(3, N)).exp()
    maps = {
        "shift": lambda t: shift(d, move[t]),
        "scale": lambda t: scale_about(d, 0.3, k[t]),
        "mirror": lambda t: propagate(D.AffineTransform(move[t], -k[t]), d),
    }
    for how, make in maps.items():
        wide, each = make(slice(None)), [make(t) for t in range(3)]
        assert wide.batch_shape == (3, N), how
        y = torch.stack([quantile(e, 0.6) for e in each]) + 0.1 * move
        for f in (cdf, lambda e, v: quantile(e, 0.3), lambda e, v: crps(e, v, reduction="none")):
            alone = torch.stack([f(e, v) for e, v in zip(each, y, strict=True)])
            torch.testing.assert_close(f(wide, y), alone, rtol=1e-4, atol=1e-4)


def test_a_factor_of_zero_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot be zero"):
        propagate(D.AffineTransform(0.0, torch.tensor([1.0, 0.0])), D.Normal(torch.zeros(2), 1.0))


def test_scalar_maps_and_gradients() -> None:
    loc = torch.zeros(3, dtype=F64, requires_grad=True)
    d = D.Normal(loc, 2.0)
    out = scale_about(shift(d, 1.0), 1.0, 0.5)
    assert isinstance(out, D.Normal)
    torch.testing.assert_close(out.scale, torch.full((3,), 1.0, dtype=F64))
    out.log_prob(torch.ones(3, dtype=F64)).sum().backward()
    assert loc.grad is not None and torch.isfinite(loc.grad).all()


def test_fallback_is_a_pytree_node() -> None:
    d = D.Gamma(torch.rand(5, dtype=F64) + 1.0, torch.rand(5, dtype=F64) + 1.0)
    out = scale_about(d, d.mean, torch.full((5,), 2.0, dtype=F64))
    rows = tree_map(lambda t: t[1:3], out)
    assert isinstance(rows, AffineTransformed) and rows.batch_shape == (2,)
    torch.testing.assert_close(rows.mean, out.mean[1:3])
    torch.testing.assert_close(rows.variance, out.variance[1:3])
