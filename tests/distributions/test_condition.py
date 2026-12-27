"""``condition(dist, dims, values)``: the other targets once some are known.

Every closed form is checked by the identity ``p(y) = p(y_known) p(y_rest | y_known)``, and the
integral along one target, for other densities, against the closed forms.
"""

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch.distributions import (
    AffineTransform,
    Categorical,
    Distribution,
    Exponential,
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
    Uniform,
)

from torchregress.distributions import (
    Empirical,
    FlowDistribution,
    Histogram,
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


class Unknown(Distribution):
    """A law with a density and draws, whose parts nobody can see."""

    arg_constraints: dict[str, Any] = {}

    def __init__(self, law: Distribution) -> None:
        self.hidden = [law]
        super().__init__(law.batch_shape, law.event_shape, validate_args=False)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        return self.hidden[0].log_prob(value)

    def sample(self, sample_shape: Any = torch.Size()) -> torch.Tensor:
        return self.hidden[0].sample(sample_shape)

    @property
    def support(self) -> Any:
        return self.hidden[0].support


def _ridges(width: float, dtype: torch.dtype) -> MixtureSameFamily:
    """``y2 = y1`` or ``y2 = -y1``, both within ``width``."""
    roots = [[[1.0, 0.0], [sign, width]] for sign in (1.0, -1.0)]
    parts = MultivariateNormal(
        torch.zeros(6, 2, 2, dtype=dtype), scale_tril=torch.tensor(roots, dtype=dtype)
    )
    return MixtureSameFamily(Categorical(logits=torch.tensor([0.5, 0.0]).expand(6, 2)), parts)


def _two(root: list[list[float]], loc: float = 0.0, dtype: torch.dtype = F64) -> Distribution:
    root_, centre = torch.tensor(root, dtype=dtype), torch.full((6, 2), loc, dtype=dtype)
    return MultivariateNormal(centre, scale_tril=root_)


INTEGRATED: dict[str, Callable[[torch.dtype], Distribution]] = {
    "Gaussian": lambda t: _two([[1.0, 0.0], [0.8, 0.6]], dtype=t),
    "far from zero": lambda t: _two([[1e-2, 0.0], [8e-3, 6e-3]], 10.0, dtype=t),
    "large units": lambda t: _two([[1e5, 0.0], [8e4, 6e4]], dtype=t),
    "almost one value": lambda t: _two([[1.0, 0.0], [1.0, 1e-4]], dtype=t),
    "heavy tails": lambda t: StudentTMixture(
        torch.zeros(6, 1, dtype=t),
        torch.zeros(6, 1, 2, dtype=t),
        scale_tril=torch.tensor([[1.0, 0.0], [0.9, 0.4]], dtype=t).expand(6, 1, 2, 2),
        df=1.0,
    ),
    "two ridges": lambda t: _ridges(0.02, t),
    "positive": lambda t: propagate(ExpTransform(), _two([[1.0, 0.0], [0.8, 0.6]], dtype=t)),
    "hard ends": lambda t: Independent(Uniform(torch.zeros(6, 2, dtype=t), 30.0), 1),
    "highest at its end": lambda t: Independent(Exponential(torch.ones(6, 2, dtype=t)), 1),
}


@pytest.mark.parametrize("dtype", [F64, torch.float32], ids=str)
@pytest.mark.parametrize("name", INTEGRATED)
def test_the_last_target_of_any_density(name: str, dtype: torch.dtype) -> None:
    law = INTEGRATED[name](dtype)
    loc, scale = {"far from zero": (10.0, 0.01), "large units": (0.0, 1e5)}.get(name, (0.0, 1.0))
    y = loc + scale * torch.tensor([-2.0, -1.0, -0.1, 0.4, 1.7, 3.0], dtype=dtype)
    y = y.exp() if name in ("positive", "hard ends", "highest at its end") else y
    exact = marginal(condition(law, 0, y), 0)
    given = condition(Unknown(law), 0, y)
    assert given.batch_shape == (6,) and given.event_shape == (1,)
    one = marginal(given, 0)
    assert isinstance(one, Histogram) and one.probs.dtype == dtype
    # In single precision a value of 1 is known to 6e-4 of a spread of 1e-4.
    k = 10.0 if name == "almost one value" and dtype == torch.float32 else 1.0
    for level in (0.001, 0.1, 0.5, 0.8, 0.999):
        at = quantile(exact, level)
        torch.testing.assert_close(one.cdf(at), torch.full_like(at, level), rtol=0, atol=k * 6e-4)
        assert float((one.log_prob(at) - exact.log_prob(at)).abs().max()) < 0.3
    if name != "heavy tails":  # which has no moments
        assert float(((one.mean - exact.mean) / exact.stddev).abs().max()) < k * 1e-3
        torch.testing.assert_close(one.stddev, exact.stddev, rtol=1e-3, atol=0)


def test_the_last_of_several_targets_in_any_order_and_batch() -> None:
    law = MultivariateNormal(LOCS, scale_tril=TRILS)  # batch [N, K]
    for left in range(D):
        known = [i for i in range(D) if i != left][::-1]
        y = LOCS[..., known] + 0.3
        exact, given = condition(law, known, y), condition(Unknown(law), known, y)
        assert given.batch_shape == (N, K) and given.event_shape == (1,)
        torch.testing.assert_close(given.mean, exact.mean, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(given.stddev, exact.stddev, rtol=1e-3, atol=0)
    alone = condition(Unknown(MultivariateNormal(torch.zeros(2), torch.eye(2))), 0, 3.0)
    assert alone.batch_shape == () and alone.mean.shape == (1,)


def test_a_flow_and_a_mixture_that_holds_one() -> None:
    torch.manual_seed(0)
    flow = create_flow_model(2, 3)
    with torch.no_grad():
        for p in flow.parameters():
            p.mul_(1.5)
    law = FlowDistribution(flow, torch.randn(400, 3))
    y = law.sample()
    state = torch.random.get_rng_state()
    for j in (0, 1):
        given = condition(law, j, y[:, j])
        # A sample is uniform within its own law, whichever target came first.
        u = marginal(given, 0).cdf(y[:, 1 - j]).sort()[0]
        steps = (torch.arange(400) + 0.5) / 400
        assert float((u - steps).abs().max()) < 1.63 / 20  # Kolmogorov, at 1%
        assert not given.log_prob(y[:, [1 - j]]).requires_grad
    assert torch.equal(state, torch.random.get_rng_state())
    two = MultivariateNormal(torch.zeros(400, 2), torch.eye(2))
    for both in (mixture([as_joint(two), as_joint(law)]), mixture([two, law])):
        given = condition(both, 0, y[:, 0])
        at = torch.linspace(-1, 1, 5)[:, None].expand(5, 400)
        points = torch.stack([y[:, 0].expand(5, 400), at], dim=-1)
        gap = both.log_prob(points).detach() - given.log_prob(at[..., None])
        assert float((gap - gap.mean(0)).abs().quantile(0.99)) < 0.1  # log p(y1), for every y2


def test_known_values_that_cannot_be() -> None:
    law = Unknown(propagate(ExpTransform(), _two([[1.0, 0.0], [0.8, 0.6]])))
    given = condition(law, 0, torch.tensor([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=F64))
    assert bool(given.mean[0].isnan()) and bool(given.mean[1:].isfinite().all())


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
    for law in (Empirical(torch.zeros(9, 3, 2), event_dims=1), counts):
        with pytest.raises(NotImplementedError, match="without a density"):
            condition(law, 0, torch.zeros(3))
        with pytest.raises(NotImplementedError, match="without a density"):
            condition(mixture([as_joint(two), as_joint(law)]), 0, torch.zeros(3))
    three = FlowDistribution(create_flow_model(3, 1), torch.zeros(3, 1))
    for law in (three, as_joint(three)):
        with pytest.raises(NotImplementedError, match="no closed form for 2 targets"):
            condition(law, 0, torch.zeros(3))
