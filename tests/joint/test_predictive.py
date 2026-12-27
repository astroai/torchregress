"""``as_joint``: every family has the same layouts, densities, masks, latent map and moments."""

from __future__ import annotations

import copy
import math
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import pytest
import torch
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Categorical,
    Distribution,
    ExpTransform,
    Gamma,
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    StudentT,
    TransformedDistribution,
    Uniform,
)

from torchregress.calibration import PITCalibrator
from torchregress.conformal import SplitConformal
from torchregress.distributions import (
    Empirical,
    QuantileDistribution,
    condition,
    from_table,
    interval,
    marginal,
    mixture,
    to_table,
    tree_map,
    truncate,
)
from torchregress.distributions._draws import MOMENTS
from torchregress.joint import (
    GaussianCopula,
    JointPredictive,
    LatentRecalibrator,
    SklarJoint,
    as_joint,
)
from torchregress.joint.predictive import GaussianJoint, rescale
from torchregress.losses import (
    EvidentialRegressionLoss,
    FlowMatchingLoss,
    GaussianCopulaSplineLoss,
    MixtureDensityLoss,
    NormalizingFlowLoss,
)
from torchregress.metrics import (
    coverage,
    crps,
    energy_score,
    hpd_level,
    interval_score,
    nll,
    pinball,
    pit,
    pit_ks,
)
from torchregress.models import FlowMatchingMLP, create_flow_model

F64 = torch.float64
N, D = 6, 3


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(*shape: int, seed: int = 0) -> Tensor:
    return torch.randn(shape, generator=_gen(seed), dtype=F64)


def _factor(*batch: int, seed: int = 1) -> Tensor:
    """Lower-triangular factors with a diagonal between 0.5 and 1.5."""
    raw = 0.6 * _randn(*batch, D, D, seed=seed)
    diag = 0.5 + torch.rand(*batch, D, generator=_gen(seed + 100), dtype=F64)
    return raw.tril(-1) + torch.diag_embed(diag)


def _mvn(seed: int = 0) -> MultivariateNormal:
    return MultivariateNormal(_randn(N, D, seed=seed), scale_tril=_factor(N, seed=seed + 1))


def _flow() -> Distribution:
    torch.manual_seed(0)
    loss = NormalizingFlowLoss(create_flow_model(D, 4, "maf", n_transforms=2)).double()
    with torch.no_grad():
        for p in loss.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return loss.distribution(_randn(N, 4))


def _copula_spline() -> Distribution:
    loss = GaussianCopulaSplineLoss(D, bins=4)
    return loss.distribution(0.3 * _randn(N, loss.n_outputs))


def _mixture_density(df: float) -> Distribution:
    loss = MixtureDensityLoss(2, D, covariance_type="full", df=df)
    return loss.distribution(0.5 * _randn(N, loss.n_outputs))


def _binned() -> Distribution:
    """A histogram over the cells of a grid."""
    low = torch.cartesian_prod(*[torch.linspace(-3, 1.5, 4, dtype=F64)] * D).expand(N, -1, -1)
    # Without the checks of torch, which want a value to lie in every cell.
    cells = Independent(Uniform(low, low + 1.5, validate_args=False), 1)
    weights = Categorical(logits=_randn(N, low.shape[1]))
    return MixtureSameFamily(weights, cells, validate_args=False)


def _copula() -> Distribution:
    scores = _randn(400, D, seed=5) @ torch.tensor(
        [[1.0, 0.5, 0.3], [0.0, 0.8, 0.0], [0.0, 0.0, 0.6]], dtype=F64
    )
    return GaussianCopula().fit(scores).predictive(N)


def _sklar(scores: Callable[[], Distribution] = _copula) -> Distribution:
    levels = torch.linspace(0.02, 0.98, 25, dtype=F64)
    quantiles = _randn(N, D, 1) + 1.3 * Normal(0.0, 1.0).icdf(levels)
    return SklarJoint(QuantileDistribution(levels, quantiles), scores())


def _drifted(seed: int = 0) -> Distribution:
    """Scores that are not standard normal, as those of a fitted model can be."""
    return MultivariateNormal(0.3 * _randn(N, D, seed=seed), scale_tril=0.8 * _factor(N))


def _recalibrated(calibrator: type) -> Distribution:
    base = _mvn()
    rows = MultivariateNormal(torch.zeros(300, D, dtype=F64), scale_tril=_factor(1)[0])
    y = 1.4 * rows.sample() + 0.2
    return calibrator().fit(rows, y)(base)


def _flow_matching() -> Distribution:
    torch.manual_seed(1)
    loss = FlowMatchingLoss(FlowMatchingMLP(D, 4, hidden_dim=16, n_blocks=1), D, n_steps=8).double()
    return loss.distribution(_randn(N, 4))


@dataclass(frozen=True)
class Family:
    make: Callable[[], Distribution]
    density: bool = True
    latent: bool = False
    marginals: bool = True  # exact marginals
    closed: bool = True  # closed-form mean and covariance
    round_trip: float = 1e-6  # error of the latent map and back


FAMILIES = {
    "gaussian": Family(_mvn, latent=True),
    "gaussian_low_rank": Family(
        lambda: LowRankMultivariateNormal(
            _randn(N, D), 0.7 * _randn(N, D, 1, seed=3), 0.3 + _randn(N, D, seed=4).abs()
        ),
        latent=True,
    ),
    "independent_normal": Family(
        lambda: Independent(Normal(_randn(N, D), 0.5 + _randn(N, D, seed=2).abs()), 1), latent=True
    ),
    "independent_student": Family(
        lambda: Independent(StudentT(6.0, _randn(N, D), 0.5 + _randn(N, D, seed=2).abs()), 1),
        latent=True,
    ),
    "independent_gamma": Family(
        lambda: Independent(Gamma(2.0 + _randn(N, D).abs(), 1.5), 1), latent=True
    ),
    "evidential": Family(
        lambda: Independent(EvidentialRegressionLoss().distribution(_randn(N, 4 * D) + 1.0), 1),
        latent=True,
    ),
    "gaussian_mixture_head": Family(lambda: _mixture_density(math.inf)),
    "student_mixture_head": Family(lambda: _mixture_density(8.0)),
    "torch_mixture": Family(
        lambda: MixtureSameFamily(
            Categorical(logits=_randn(N, 2)),
            MultivariateNormal(2 * _randn(N, 2, D, seed=3), scale_tril=_factor(N, 2)),
        )
    ),
    "mixture": Family(
        lambda: mixture([_mvn(0), _mvn(7)], logits=torch.tensor([0.3, 0.7], dtype=F64).log())
    ),
    "mixture_of_joints": Family(
        lambda: mixture([as_joint(_mvn()), as_joint(_mixture_density(8.0))])
    ),
    "sklar": Family(_sklar, latent=True, closed=False),
    "sklar_drifted": Family(lambda: _sklar(_drifted), latent=True, closed=False),
    "sklar_drifted_mixture": Family(
        lambda: _sklar(lambda: mixture([_drifted(), _drifted(6)])), closed=False
    ),
    "copula_spline": Family(_copula_spline, latent=True, closed=False),
    "flow": Family(_flow, latent=True, marginals=False, closed=False),
    "binned": Family(_binned),
    "pit_recalibrated": Family(lambda: _recalibrated(PITCalibrator), latent=True, closed=False),
    "latent_recalibrated": Family(
        lambda: _recalibrated(LatentRecalibrator), latent=True, marginals=False, closed=False
    ),
    "change_of_units": Family(
        lambda: TransformedDistribution(
            _mvn(),
            AffineTransform(
                torch.tensor([10.0, 0.0, -3.0], dtype=F64), torch.tensor([2.0, 0.1, 5.0])
            ),
        ),
        latent=True,
    ),
    "log_normal": Family(
        lambda: TransformedDistribution(_mvn(), [AffineTransform(0.0, 0.3), ExpTransform()]),
        latent=True,
        closed=False,
    ),
    "flow_matching": Family(
        _flow_matching, latent=True, marginals=False, closed=False, round_trip=2e-3
    ),
    "draws": Family(
        lambda: Empirical(_mvn().sample((400,)), event_dims=1), density=False, marginals=False
    ),
}


@pytest.fixture(params=list(FAMILIES))
def case(request: pytest.FixtureRequest) -> tuple[Family, Distribution, JointPredictive]:
    torch.manual_seed(0)
    family = FAMILIES[request.param]
    dist = family.make()
    return family, dist, as_joint(dist)


Case = tuple[Family, Distribution, JointPredictive]


def test_layouts_and_flags(case: Case) -> None:
    family, _, joint = case
    assert isinstance(joint, Distribution)
    assert joint.batch_shape == (N,) and joint.event_shape == (D,)
    assert (joint.batch_size, joint.event_dim, joint.dtype) == (N, D, F64)
    assert (joint.has_density, joint.has_latent) == (family.density, family.latent)
    assert joint.exact_marginals == (family.density and family.marginals)
    assert joint.sample().shape == (N, D)
    assert joint.sample((2, 5)).shape == (2, 5, N, D) and not joint.sample().requires_grad
    if joint.has_rsample:
        assert joint.rsample((4,)).shape == (4, N, D)
    with pytest.raises(TypeError):
        joint.sample(7)  # type: ignore[arg-type]
    assert as_joint(joint) is joint


def test_density_masks_and_marginals(case: Case) -> None:
    family, dist, joint = case
    y = joint.sample((4,))
    if not family.density:
        with pytest.raises(NotImplementedError, match="density"):
            joint.log_prob(y)
        return
    full = joint.log_prob(y)
    assert full.shape == (4, N) and bool(torch.isfinite(full).all())
    torch.testing.assert_close(full[1], dist.log_prob(y[1]))
    torch.testing.assert_close(joint.log_prob(y.reshape(2, 2, N, D)), full.reshape(2, 2, N))
    seen = torch.tensor([[True, False, True]] * N)
    seen[0], seen[1] = False, True
    if not family.marginals:
        with pytest.raises(NotImplementedError, match="missing targets"):
            joint.log_prob(y, seen)
        return
    masked = joint.log_prob(torch.where(seen, y, math.nan), seen)
    assert float(masked[:, 0].abs().max()) < 1e-12  # nothing observed
    torch.testing.assert_close(masked[:, 1], full[:, 1])
    sub = joint.marginal([0, 2])
    assert sub.has_density and sub.batch_shape == (N,) and sub.event_shape == (2,)
    torch.testing.assert_close(masked[:, 2:], sub.log_prob(y[..., [0, 2]])[:, 2:])
    torch.testing.assert_close(  # the same marginal with its targets in another order
        joint.marginal([2, 0]).log_prob(y[..., [2, 0]]), sub.log_prob(y[..., [0, 2]])
    )
    torch.testing.assert_close(  # and that of one target as a univariate distribution
        marginal(joint, 1).log_prob(y[..., 1]), joint.marginal([1]).log_prob(y[..., [1]])
    )
    loss = nll(joint, torch.where(seen, y[0], math.nan), mask=seen, reduction="none")
    torch.testing.assert_close(loss.squeeze(-1), -masked[0])  # the metrics take the mask as well


def test_the_density_of_a_marginal_integrates_to_one(case: Case) -> None:
    family, _, joint = case
    if not (family.density and family.marginals):
        assert joint.marginal(1).sample((3,)).shape == (3, N, 1)
        return
    centre, spread = joint.mean[:, 1], joint.variance[:, 1].sqrt()
    u = torch.linspace(-12.0, 12.0, 4001, dtype=F64)
    grid = (centre + spread * u.unsqueeze(-1)).unsqueeze(-1)  # [G, N, 1]
    density = torch.nan_to_num(joint.marginal(1).log_prob(grid), neginf=-1e3, nan=-1e3).exp()
    mass = torch.trapezoid(density, dx=24.0 / 4000, dim=0) * spread
    torch.testing.assert_close(mass, torch.ones(N, dtype=F64), atol=0.01, rtol=0)


def test_latent_map(case: Case) -> None:
    family, _, joint = case
    y = joint.sample((3,))
    if not family.latent:
        with pytest.raises(NotImplementedError, match="latent"):
            joint.to_latent(y)
        return
    z = joint.to_latent(y)
    torch.testing.assert_close(joint.from_latent(z), y, atol=family.round_trip, rtol=1e-6)
    torch.testing.assert_close(joint.to_latent(y[2]), z[2])
    # Standard normal: every coordinate, and the norm of the vector.
    torch.manual_seed(1)
    z = joint.to_latent(joint.sample((2000,))).reshape(-1, D)
    torch.testing.assert_close(z.mean(0), torch.zeros(D, dtype=F64), atol=0.05, rtol=0)
    torch.testing.assert_close(torch.cov(z.T), torch.eye(D, dtype=F64), atol=0.06, rtol=0)
    origin = torch.zeros(N, D, dtype=F64)
    torch.testing.assert_close(joint.center, joint.from_latent(origin))


def test_moments(case: Case) -> None:
    family, dist, joint = case
    torch.manual_seed(2)
    with torch.no_grad(), MOMENTS.of(20_000):  # the graph of a flow would take 3 GB
        mean, cov = joint.mean, joint.covariance_matrix
        diagonal = cov.diagonal(dim1=-2, dim2=-1)
        torch.testing.assert_close(
            joint.variance / diagonal, torch.ones_like(mean), atol=0.05, rtol=0
        )
        torch.testing.assert_close(joint.marginal([2]).mean, mean[:, [2]], atol=0.1, rtol=0.05)
    draws = dist.sample((40_000,))
    sd = draws.std(0)
    torch.testing.assert_close(mean / sd, draws.mean(0) / sd, atol=0.05, rtol=0)
    empirical = torch.stack([torch.cov(draws[:, i].T) for i in range(N)])
    unit = sd.unsqueeze(-1) * sd.unsqueeze(-2)
    torch.testing.assert_close(cov / unit, empirical / unit, atol=0.12, rtol=0)
    if family.closed:  # no draws behind them
        torch.testing.assert_close(as_joint(dist).covariance_matrix, cov, rtol=1e-12, atol=0)


def test_per_target_marginals(case: Case) -> None:
    family, _, joint = case
    lower, upper = interval(joint, alpha=0.2)
    torch.manual_seed(3)
    draws = joint.sample((8000,) if family.density else (400,))
    inside = ((draws >= lower) & (draws <= upper)).double().mean(0)
    # The interval of a flow over several targets is that of 1,000 draws.
    atol = 0.03 if family.marginals or not family.density else 0.06
    torch.testing.assert_close(inside, torch.full((N, D), 0.8, dtype=F64), atol=atol, rtol=0)


def test_rows_devices_and_pickles(case: Case) -> None:
    """Pytrees with the rows first: rows can be selected, and nothing is lost on the way."""
    family, _, joint = case
    idx = torch.tensor([4, 1])
    part = tree_map(lambda t: t[idx], joint)
    assert type(part) is type(joint) and part.batch_shape == (2,)
    y = joint.sample()
    clones = [tree_map(lambda t: t, joint), copy.deepcopy(joint), pickle.loads(pickle.dumps(joint))]
    if family.density:
        torch.testing.assert_close(part.log_prob(y[idx]), joint.log_prob(y)[idx])
        for clone in clones:
            torch.testing.assert_close(clone.log_prob(y), joint.log_prob(y))
    else:
        for clone in clones:
            torch.manual_seed(5)
            expected = joint.sample((3,))
            torch.manual_seed(5)
            torch.testing.assert_close(clone.sample((3,)), expected)


# ═══════════════════════════════════════════════════════════════════════════════
# Gaussians and draws
# ═══════════════════════════════════════════════════════════════════════════════


def test_gaussians_have_every_operation_in_closed_form() -> None:
    dist = _mvn()
    joint = as_joint(dist)
    assert isinstance(joint, GaussianJoint) and isinstance(joint, MultivariateNormal)
    y = joint.sample((5,))
    z = joint.to_latent(y)
    torch.testing.assert_close(dist.loc + torch.einsum("nij,snj->sni", dist.scale_tril, z), y)
    mean = _randn(N, D).requires_grad_(True)
    draws = as_joint(MultivariateNormal(mean, scale_tril=dist.scale_tril)).rsample((3,))
    torch.testing.assert_close(
        torch.autograd.grad(draws.sum(), mean)[0], torch.full_like(mean, 3.0)
    )
    sub = joint.marginal([2, 0])
    cov = dist.covariance_matrix[:, [2, 0]][:, :, [2, 0]]
    torch.testing.assert_close(sub.covariance_matrix, cov)
    # p(y) = p(y_1) p(y_0, y_2 | y_1)
    given = condition(joint, [1], y[0][:, [1]])
    assert isinstance(given, GaussianJoint)
    total = joint.marginal([1]).log_prob(y[0][:, [1]]) + given.log_prob(y[0][:, [0, 2]])
    torch.testing.assert_close(total, joint.log_prob(y[0]))


def test_mask_gradients_are_those_of_the_observed_targets() -> None:
    loc = _randn(N, D).requires_grad_(True)
    factor = _factor(N).requires_grad_(True)
    y = _randn(N, D, seed=9)
    seen = torch.tensor([[True, False, True]] * N)
    joint = as_joint(MultivariateNormal(loc, scale_tril=factor))
    got = torch.autograd.grad(
        joint.log_prob(torch.where(seen, y, math.nan), seen).sum(), (loc, factor)
    )
    cov = (factor @ factor.mT)[:, [0, 2]][:, :, [0, 2]]
    sub = MultivariateNormal(loc[:, [0, 2]], covariance_matrix=cov)
    want = torch.autograd.grad(sub.log_prob(y[:, [0, 2]]).sum(), (loc, factor))
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)


def test_draws_are_subsets_of_the_stored_ones() -> None:
    draws = torch.randn(10, 3, 4)
    joint = as_joint(Empirical(draws, event_dims=1))
    some = joint.sample((4,))
    hits = (some.unsqueeze(1) == draws.unsqueeze(0)).all(-1)  # [4, 10, 3]
    assert bool(hits.any(1).all()) and bool((hits.sum(0) <= 1).all())  # no draw twice
    everything = joint.sample((10,))
    torch.testing.assert_close(everything.sort(0).values, draws.sort(0).values)
    assert bool((joint.sample((25,)).unsqueeze(1) == draws.unsqueeze(0)).all(-1).any(1).all())
    torch.testing.assert_close(joint.marginal([3, 1]).mean, draws.mean(0)[:, [3, 1]])


def test_changes_of_units_do_not_nest() -> None:
    loc, scale = _randn(D), 0.5 + _randn(D, seed=2).abs()
    gaussian = rescale(rescale(as_joint(_mvn()), loc, scale), -loc, 2 * scale)
    assert isinstance(gaussian, GaussianJoint)
    flow = as_joint(_flow())
    moved = rescale(rescale(flow, loc, scale), -loc, 2 * scale)
    y = moved.sample((3,))
    u = ((y + loc) / (2 * scale) - loc) / scale
    torch.testing.assert_close(
        moved.log_prob(y), flow.log_prob(u) - (2 * scale.square()).log().sum()
    )
    assert moved.base is flow  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="positive"):
        rescale(flow, loc, -scale)


# ═══════════════════════════════════════════════════════════════════════════════
# mixtures
# ═══════════════════════════════════════════════════════════════════════════════


def test_mixtures_draw_their_component_row_by_row() -> None:
    """Rows must not share one random count per component: Monte Carlo scores rely on it."""
    torch.manual_seed(0)
    near = MultivariateNormal(torch.zeros(400, 2), torch.eye(2))
    far = MultivariateNormal(torch.full((400, 2), 100.0), torch.eye(2))
    joint = as_joint(mixture([near, far], logits=torch.tensor([0.7, 0.3]).log()))
    draws = joint.sample((64,))
    from_far = (draws[..., 0] > 50).sum(0).double()
    # Binomial(64, 0.3): mean 19.2, standard deviation 3.67 across rows.
    assert abs(float(from_far.mean()) - 19.2) < 4 * 3.67 / 20 and 2.9 < float(from_far.std()) < 4.5
    first_half = (draws[:32, :, 0] > 50).sum(0).double().mean()  # interleaved within a row
    assert abs(float(first_half) - 9.6) < 4 * 2.6 / 20


class _Draws(JointPredictive):
    """Only draws, and how many each call asked for."""

    def __init__(self, base: Distribution) -> None:
        self.base = base
        self.sizes: list[int] = []
        super().__init__(base.batch_shape, base.event_shape)

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        self.sizes.append(torch.Size(sample_shape).numel())
        return self.base.sample(sample_shape)


def test_components_without_closed_forms_get_their_share_of_the_draws() -> None:
    first, exact, last = _Draws(_mvn(0)), _mvn(1), _Draws(_mvn(2))
    logits = torch.tensor([0.6, 0.37, 0.03], dtype=F64).log()
    joint = as_joint(mixture([first, as_joint(exact), last], logits=logits))
    assert not joint.has_density and not joint.exact_marginals
    with MOMENTS.of(1000):
        cov, mean = joint.covariance_matrix, joint.mean
    # Once for both moments, a share rounded up, and at least 32.
    assert first.sizes in ([600], [601]) and last.sizes == [32]
    assert mean.shape == (N, D) and float(torch.linalg.eigvalsh(cov).min()) > 0


def test_stratified_moments_beat_as_many_draws_of_the_mixture() -> None:
    components = [_mvn(0), _mvn(1), _mvn(2)]
    logits = torch.tensor([0.6, 0.3, 0.1], dtype=F64).log()
    exact = as_joint(mixture([as_joint(c) for c in components], logits=logits))
    sd = exact.variance.sqrt()
    stratified, plain = [], []
    for seed in range(40):
        torch.manual_seed(seed)
        joint = as_joint(mixture([_Draws(c) for c in components], logits=logits))
        with MOMENTS.of(256, seed):
            stratified.append(((joint.mean - exact.mean) / sd).square().mean())
        plain.append(((exact.sample((256,)).mean(0) - exact.mean) / sd).square().mean())
    assert float(torch.stack(stratified).mean() / torch.stack(plain).mean()) < 0.8


# ═══════════════════════════════════════════════════════════════════════════════
# Monte Carlo moments and subclasses
# ═══════════════════════════════════════════════════════════════════════════════


def test_moments_from_draws_are_kept_on_the_object() -> None:
    joint = _Draws(_mvn())
    torch.manual_seed(0)
    mean = joint.mean
    assert joint.sizes == [512]
    cov = joint.covariance_matrix  # draws once more; the mean returned before stays the mean
    assert joint.sizes == [512, 512]
    cov.zero_()  # a copy
    assert torch.equal(joint.mean, mean) and float(joint.covariance_matrix.abs().sum()) > 0
    assert joint.sizes == [512, 512]
    with MOMENTS.of(64):
        assert not torch.equal(joint.mean, mean)
    assert joint.sizes == [512, 512, 64]
    assert torch.equal(_Draws(_mvn()).mean, mean)  # equal predictions have equal moments


def test_moments_that_carry_gradients_are_not_kept() -> None:
    store = _randn(50, 4, 3).requires_grad_(True)

    class Learned(JointPredictive):
        has_rsample = True

        def __init__(self) -> None:
            self.store = store
            super().__init__(store.shape[1:2], store.shape[2:])

        def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
            return self.store.reshape(self._extended_shape(sample_shape))

    joint = Learned()
    with MOMENTS.of(50):
        with torch.no_grad():
            assert not joint.mean.requires_grad
        (grad,) = torch.autograd.grad(joint.mean.sum(), store)
        torch.testing.assert_close(grad, torch.full_like(store, 1 / 50))
        assert joint.covariance_matrix.requires_grad


def test_a_subclass_only_needs_draws() -> None:
    joint = _Draws(_mvn())
    assert repr(joint) == f"_Draws(n={N}, d={D})"
    for call in (joint.log_prob, joint.to_latent, joint.from_latent):
        with pytest.raises(NotImplementedError):
            call(torch.zeros(N, D, dtype=F64))
    with pytest.raises(NotImplementedError, match="no reparameterized draws"):
        joint.rsample((4,))
    torch.testing.assert_close(joint.center, joint.mean)
    y = joint.sample()
    torch.manual_seed(0)
    direct = energy_score(joint, y, n_samples=200, reduction="none")
    torch.manual_seed(0)
    draws = Empirical(joint.sample((200,)), event_dims=1)
    torch.testing.assert_close(direct, energy_score(draws, y, reduction="none"))


def test_operators_return_joints_for_joints() -> None:
    joint = as_joint(_mvn())
    assert isinstance(marginal(joint, [2, 0]), GaussianJoint)
    assert marginal(joint, 1).batch_shape == (N,) and marginal(joint, 1).event_shape == ()
    both = mixture([joint, as_joint(_mvn(3))])
    assert isinstance(both, JointPredictive) and both.sample((5,)).shape == (5, N, D)


def test_hpd_levels_of_a_calibrated_prediction_are_uniform() -> None:
    torch.manual_seed(1)
    mean = torch.randn(600, 3)
    dist = MultivariateNormal(mean, scale_tril=_factor(600).float())
    joint, y = as_joint(tree_map(lambda t: t, dist)), dist.sample()
    assert float(pit_ks(hpd_level(joint, y, n_samples=400))) < 0.07
    narrow = MultivariateNormal(mean, scale_tril=0.5 * dist.scale_tril)
    assert float(hpd_level(narrow, y, n_samples=400).mean()) > 0.65


def test_draws_have_no_density_inside_a_mixture_or_a_transform() -> None:
    draws = Empirical(torch.randn(20, 4, 2), event_dims=1)
    gaussian = MultivariateNormal(torch.zeros(4, 2), torch.eye(2))
    assert not as_joint(mixture([draws, draws])).has_density
    assert not as_joint(mixture([draws, gaussian])).has_density
    assert not as_joint(TransformedDistribution(draws, [ExpTransform()])).has_density
    assert as_joint(TransformedDistribution(gaussian, [ExpTransform()])).has_density


def test_every_function_takes_a_mixture_with_a_flow_in_it() -> None:
    """The marginals of a flow over several targets have no closed form, and its mixture with
    another prediction, such as the default of ``JointRegressor``, has them all the same."""
    torch.manual_seed(0)
    n = 400
    rows = MultivariateNormal(torch.zeros(n, D, dtype=F64), scale_tril=_factor(1)[0])
    flow = rescale(
        as_joint(
            NormalizingFlowLoss(create_flow_model(D, 1, "maf", n_transforms=1))
            .double()
            .distribution(torch.zeros(n, 1, dtype=F64))
        ),
        torch.zeros(D, dtype=F64),
        rows.stddev[0],
    )
    pred, y = mixture([as_joint(rows), flow], logits=torch.tensor([0.7, 0.3]).log()), rows.sample()
    draws = pred.sample((20_000,))
    lower, upper = interval(pred, alpha=0.1)
    inside = ((draws >= lower) & (draws <= upper)).double().mean(0)
    assert float((inside - 0.9).abs().max()) < 0.04
    assert torch.equal(interval(pred, alpha=0.1)[0], lower)  # from the same draws of the flow
    each = Empirical(draws)
    for score in (crps, pinball, partial(interval_score, alpha=0.1)):
        torch.testing.assert_close(score(pred, y), score(each, y), rtol=0.02, atol=0)
    torch.testing.assert_close(pit(pred, y), pit(each, y), rtol=0, atol=0.04)
    table = from_table(*to_table(pred, "quantiles", levels=[0.05, 0.5, 0.95]))
    torch.testing.assert_close(table.icdf(torch.tensor(0.05, dtype=F64)), lower)
    assert abs(float(coverage(PITCalibrator().fit(pred, y)(pred), y, alpha=0.1)) - 0.9) < 0.02
    lower, upper = interval(SplitConformal().fit(pred, y)(pred))  # a box for all targets
    assert abs(float(((y >= lower) & (y <= upper)).all(-1).double().mean()) - 0.9) < 0.03


def test_independent_draws_have_no_latent_map() -> None:
    """Their CDFs have steps, whether the draws have equal weights or not."""
    draws = Empirical(torch.randn(20, 5, 2))
    halves = mixture([Empirical(draws.samples[:9]), Empirical(draws.samples[9:])])
    for each in (draws, truncate(draws, low=-1.0), halves, mixture([draws, Normal(0.0, 1.0)])):
        joint = as_joint(Independent(each, 1))
        assert not (joint.has_density or joint.has_latent)


def test_errors_name_the_layout() -> None:
    dist = _mvn()
    joint = as_joint(dist)
    with pytest.raises(TypeError, match="loss_fn.distribution"):
        as_joint(torch.zeros(3, 2))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"batch shape \[n\]"):
        as_joint(MultivariateNormal(dist.loc[0], scale_tril=dist.scale_tril[0]))
    with pytest.raises(ValueError, match="Independent.*copula"):
        as_joint(Normal(dist.loc, 1.0))
    with pytest.raises(ValueError, match="y must be"):
        joint.log_prob(torch.zeros(N, D + 1))
    with pytest.raises(ValueError, match="y must be"):
        joint.log_prob(torch.zeros(N, 5, D))  # candidates come first
    with pytest.raises(ValueError, match="mask must be boolean"):
        joint.log_prob(dist.loc, torch.ones(N, D))
    with pytest.raises(ValueError, match="distinct"):
        joint.marginal([0, 0])
    with pytest.raises(ValueError, match="outside"):
        joint.marginal(D)


def test_a_gaussian_moves_to_another_precision() -> None:
    single = tree_map(lambda t: t.float(), as_joint(_mvn()))
    assert single.dtype == torch.float32 and single.sample().dtype == torch.float32
    assert single.log_prob(torch.zeros(N, D, dtype=F64)).dtype == torch.float32
