"""``condition(dist, dims, values)``: the other targets once some are known.

Every closed form is checked by the identity ``p(y) = p(y_known) p(y_rest | y_known)``.
"""

import math
from collections.abc import Callable

import pytest
import torch
from torch.distributions import (
    AffineTransform,
    Categorical,
    Distribution,
    ExpTransform,
    Gamma,
    Independent,
    Laplace,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    Poisson,
    StudentT,
)

from torchregress.distributions import (
    Empirical,
    FlowDistribution,
    StudentTMixture,
    condition,
    marginal,
    mixture,
    propagate,
    quantile,
)
from torchregress.joint import SklarJoint, as_joint
from torchregress.joint.predictive import KernelJoint, _MarginalJoint, rescale
from torchregress.models import create_flow_model

F64 = torch.float64
N, K, D = 5, 3, 4  # rows, components, targets


def _randn(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, dtype=F64, generator=torch.Generator().manual_seed(seed))


def _tril(*batch: int, seed: int = 1) -> torch.Tensor:
    a = _randn(*batch, D, D, seed=seed)
    return torch.linalg.cholesky(a @ a.mT + 0.1 * torch.eye(D, dtype=F64))


LOC, TRIL = _randn(N, D), _tril(N)
LOCS, TRILS, LOGITS = _randn(N, K, D, seed=2), _tril(N, K, seed=3), _randn(N, K, seed=4)
SPREAD = _randn(N, D, seed=5).exp()
GAUSSIAN = MultivariateNormal(LOC, scale_tril=TRIL)
CORRELATED = MultivariateNormal(
    torch.zeros(N, D, dtype=F64), scale_tril=torch.nn.functional.normalize(TRIL, dim=-1)
)
UNITS = AffineTransform(torch.arange(4, dtype=F64), torch.tensor([1.0, 10.0, 0.1, -2.0], dtype=F64))
LAWS: dict[str, Callable[[], Distribution]] = {
    "Gaussian": lambda: GAUSSIAN,
    "low rank": lambda: LowRankMultivariateNormal(LOC, _randn(N, D, 2, seed=6), SPREAD),
    "more factors than targets": lambda: LowRankMultivariateNormal(
        LOC, _randn(N, D, 6, seed=7), SPREAD
    ),
    "independent": lambda: Independent(Laplace(LOC, SPREAD), 1),
    "MixtureSameFamily": lambda: MixtureSameFamily(
        Categorical(logits=LOGITS), MultivariateNormal(LOCS, scale_tril=TRILS)
    ),
    "independent parts": lambda: MixtureSameFamily(
        Categorical(logits=LOGITS), Independent(Normal(LOCS, 0.5), 1)
    ),
    "Student-t mixture": lambda: StudentTMixture(LOGITS, LOCS, scale_tril=TRILS, df=4.0),
    "precision factors": lambda: StudentTMixture(
        LOGITS, LOCS, precision_tril=TRILS, df=torch.tensor([3.0, math.inf, 7.0], dtype=F64)
    ),
    "diagonal spreads": lambda: StudentTMixture(LOGITS, LOCS, scale_diag=LOCS.exp(), df=3.0),
    "Mixture": lambda: mixture([GAUSSIAN, Independent(StudentT(4.0, -LOC, 1.0), 1)], LOGITS[:, :2]),
    "log-normal": lambda: propagate(ExpTransform(), GAUSSIAN),
    "other units": lambda: propagate(
        UNITS, StudentTMixture(LOGITS, LOCS, scale_tril=TRILS, df=4.0)
    ),
    "as_joint": lambda: as_joint(StudentTMixture(LOGITS, LOCS, scale_tril=TRILS, df=4.0)),
    "Gaussian copula": lambda: SklarJoint(Gamma(1 + SPREAD, SPREAD), CORRELATED),
    "drifted copula": lambda: SklarJoint(
        StudentT(5.0, LOC, SPREAD), StudentTMixture(LOGITS, 0.3 * LOCS, scale_tril=0.5 * TRILS)
    ),
    "copula, other units": lambda: rescale(
        SklarJoint(StudentT(5.0, LOC, 1.5), CORRELATED), LOC, SPREAD
    ),
    "mixture of joints": lambda: mixture(
        [as_joint(GAUSSIAN), SklarJoint(Normal(LOC, 1.0), CORRELATED)]
    ),
    "kernels": lambda: KernelJoint(_randn(N, 20, D, seed=8)),
    "some targets of a joint": lambda: _MarginalJoint(
        as_joint(MultivariateNormal(_randn(N, D + 1), torch.eye(D + 1, dtype=F64) + 0.5)),
        [4, 0, 2, 1],
    ),
}


@pytest.mark.parametrize("dims", [1, [2], [3, 0], [0, 1, 2], [-1]], ids=str)
@pytest.mark.parametrize("law", LAWS)
def test_known_times_rest_is_the_joint(law: str, dims: int | list[int]) -> None:
    dist = LAWS[law]()
    y = LOC.exp() + 0.3
    known = [dims] if isinstance(dims, int) else [i % D for i in dims]
    rest = [i for i in range(D) if i not in known]
    given = condition(dist, dims, y[:, dims])
    assert given.batch_shape == (N,) and given.event_shape == (len(rest),)
    seen = marginal(dist, known).log_prob(y[:, known])
    torch.testing.assert_close(
        seen + given.log_prob(y[:, rest]), dist.log_prob(y), rtol=1e-9, atol=1e-9
    )


def test_a_gaussian_against_the_textbook() -> None:
    cov = GAUSSIAN.covariance_matrix
    k, r, y = [0, 2], [1, 3], torch.tensor([1.0, -2.0], dtype=F64)  # one pair for all rows
    given = condition(GAUSSIAN, k, y)
    slope = cov[:, r][:, :, k] @ cov[:, k][:, :, k].inverse()
    mean = LOC[:, r] + (slope @ (y - LOC[:, k]).unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(given.mean, mean)
    left = cov[:, r][:, :, r] - slope @ cov[:, k][:, :, r]
    torch.testing.assert_close(given.covariance_matrix, left)


def test_one_value_for_all_rows_and_batches_of_any_shape() -> None:
    dist = MultivariateNormal(LOCS, scale_tril=TRILS)  # batch [N, K]
    given = condition(dist, 3, 0.5)
    assert given.batch_shape == (N, K) and given.event_shape == (D - 1,)
    torch.testing.assert_close(
        given.mean, condition(dist, [3], torch.full((N, K, 1), 0.5, dtype=F64)).mean
    )
    alone = condition(MultivariateNormal(torch.zeros(2), torch.eye(2)), 0, 3.0)
    assert alone.batch_shape == () and alone.mean.shape == (1,)


def test_a_noiseless_spectrum_in_single_precision() -> None:
    # 60 targets, 5 factors, and a noise a thousand times smaller: forming the precision of the
    # factors would lose all digits.
    w, noise, loc = _randn(3, 60, 5), torch.full((3, 60), 1e-6, dtype=F64), _randn(3, 60, seed=9)
    exact = LowRankMultivariateNormal(loc, w, noise)
    torch.manual_seed(0)
    y, known = exact.sample(), list(range(40))
    single = LowRankMultivariateNormal(loc.float(), w.float(), noise.float())
    a, b = condition(single, known, y[:, :40]), condition(exact, known, y[:, :40])
    assert float(((a.mean - b.mean) / b.stddev).abs().max()) < 0.01
    torch.testing.assert_close(a.stddev.double(), b.stddev, rtol=1e-4, atol=0)
    full = MultivariateNormal(loc, torch.diag_embed(noise) + w @ w.mT)
    torch.testing.assert_close(b.mean, condition(full, known, y[:, :40]).mean, rtol=0, atol=1e-6)


def test_moments_and_intervals_of_a_copula() -> None:
    joint = SklarJoint(
        Gamma(torch.full((4, 2), 2.0, dtype=F64), 1.0),
        MultivariateNormal(
            torch.zeros(4, 2, dtype=F64), torch.tensor([[1.0, 0.9], [0.9, 1.0]], dtype=F64)
        ),
    )
    given = condition(joint, 0, torch.tensor([0.2, 1.0, 3.0, 8.0]))
    torch.manual_seed(0)
    draws = given.sample((20_000,))[..., 0]
    torch.testing.assert_close(given.mean[:, 0], draws.mean(0), rtol=0.02, atol=0)
    torch.testing.assert_close(given.stddev[:, 0], draws.std(0), rtol=0.03, atol=0)
    level = (draws <= quantile(marginal(given, 0), 0.9)).double().mean(0)
    torch.testing.assert_close(level, torch.full((4,), 0.9, dtype=F64), rtol=0, atol=0.01)


def test_gradients_reach_the_values_and_the_law() -> None:
    def mean(loc: torch.Tensor, root: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        given = condition(MultivariateNormal(loc, scale_tril=root.tril()), [2, 0], y)
        return torch.cat([given.mean, given.stddev], dim=-1)

    def score(loc: torch.Tensor, root: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = StudentTMixture(LOGITS[:2], loc, scale_tril=root.tril(), df=5.0)
        return condition(dist, [1], y).log_prob(torch.ones(2, D - 1, dtype=F64))

    inputs = [t[:2].clone().requires_grad_() for t in (LOC, TRIL, LOC[:, :2])]
    assert torch.autograd.gradcheck(mean, inputs)
    inputs = [t[:2].clone().requires_grad_() for t in (LOCS, TRILS, LOC[:, :1])]
    assert torch.autograd.gradcheck(score, inputs)


def test_what_cannot_be_conditioned() -> None:
    two = MultivariateNormal(torch.zeros(3, 2), torch.eye(2))
    with pytest.raises(ValueError, match="nothing is left"):
        condition(two, [0, 1], torch.zeros(3, 2))
    with pytest.raises(ValueError, match="twice"):
        condition(two, [0, 0], torch.zeros(3, 2))
    with pytest.raises(ValueError, match="out of range"):
        condition(two, 2, 0.0)
    with pytest.raises(ValueError, match="one target"):
        condition(Normal(0.0, 1.0), 0, 0.0)
    with pytest.raises(ValueError, match=r"values must be \[..., 1\]"):
        condition(two, [0], torch.zeros(3, 2))
    counts = SklarJoint(Poisson(torch.ones(3, 2)), two)
    flow = FlowDistribution(create_flow_model(2, 1), torch.zeros(3, 1))
    for law in (Empirical(torch.zeros(9, 3, 2), event_dims=1), flow, counts, as_joint(flow)):
        with pytest.raises(NotImplementedError, match="no closed form"):
            condition(law, 0, torch.zeros(3))
        with pytest.raises(NotImplementedError, match="no closed form"):
            condition(mixture([as_joint(two), as_joint(law)]), 0, torch.zeros(3))
