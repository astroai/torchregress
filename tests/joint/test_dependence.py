"""``SklarJoint`` and the ladder of dependence models, on scores of known dependence."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from scipy.stats import kstest, spearmanr
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    MultivariateNormal,
    Normal,
    Poisson,
    StudentT,
)

from torchregress.distributions import (
    Empirical,
    QuantileDistribution,
    cdf,
    censor,
    contains,
    marginal,
    mixture,
    tree_map,
)
from torchregress.joint import (
    ConditionalGaussianCopula,
    Dependence,
    FlowDependence,
    GaussianCopula,
    IndependenceDependence,
    JointConformal,
    MixtureDependence,
    SchaakeShuffle,
    SklarJoint,
    as_joint,
)
from torchregress.joint.dependence import _select_dependence
from torchregress.metrics import crps

F64 = torch.float64
D = 3


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _correlations(n: int, d: int, gen: torch.Generator) -> Tensor:
    raw = torch.randn(n, d, d + 2, generator=gen, dtype=F64)
    cov = raw @ raw.mT
    sd = cov.diagonal(dim1=-2, dim2=-1).sqrt()
    return cov / sd.unsqueeze(-1) / sd.unsqueeze(-2)


# -- the joint -----------------------------------------------------------------


@pytest.fixture
def gaussian() -> tuple[SklarJoint, Any]:
    """Gaussian marginals and scores, and the multivariate normal they make."""
    gen = _generator(0)
    mean, std = torch.randn(2, 5, 4, generator=gen, dtype=F64)
    std = std.abs() + 0.3
    chol = torch.linalg.cholesky(_correlations(5, 4, gen))
    scores = MultivariateNormal(torch.zeros(5, 4, dtype=F64), scale_tril=chol)
    reference = MultivariateNormal(mean, scale_tril=std.unsqueeze(-1) * chol)
    return SklarJoint(Normal(mean, std), scores), as_joint(reference)


def test_gaussian_marginals_and_scores_make_a_multivariate_normal(gaussian):
    joint, ref = gaussian
    assert joint.has_density and joint.has_latent and joint.exact_marginals
    torch.manual_seed(1)
    y = 1.5 * ref.sample((7,))  # also points far out
    torch.testing.assert_close(joint.log_prob(y), ref.log_prob(y))
    torch.testing.assert_close(joint.log_prob(y[0]), ref.log_prob(y[0]))
    mask = torch.rand(5, 4) > 0.4
    mask[0] = False
    hidden = torch.where(mask, y, math.nan)
    torch.testing.assert_close(joint.log_prob(hidden, mask), ref.log_prob(y, mask))
    sub, sub_ref = joint.marginal([3, 1]), ref.marginal([3, 1])
    assert isinstance(sub, SklarJoint)
    torch.testing.assert_close(sub.log_prob(y[..., [3, 1]]), sub_ref.log_prob(y[..., [3, 1]]))
    torch.testing.assert_close(joint.to_latent(y), ref.to_latent(y))
    torch.testing.assert_close(joint.from_latent(joint.to_latent(y)), y)
    draws = []
    for dist in (joint, ref):
        torch.manual_seed(5)
        draws.append(dist.sample((9,)))
    torch.testing.assert_close(*draws)
    wrapped = SklarJoint(Independent(joint.marginals, 1), joint.scores)
    torch.testing.assert_close(wrapped.log_prob(y), ref.log_prob(y))


def test_shapes_and_eps_are_checked():
    scores = MultivariateNormal(torch.zeros(2, 2), torch.eye(2))
    with pytest.raises(ValueError, match="marginals must be univariate"):
        SklarJoint(Normal(torch.zeros(2, 3), 1.0), scores)
    with pytest.raises(ValueError, match="eps"):
        SklarJoint(Normal(torch.zeros(2, 2), 1.0), scores, eps=0.6)


def _cross(n: int, rho: float) -> Distribution:
    """Equal parts of correlation ``rho`` and ``-rho``: the marginals stay standard normal."""
    parts = [
        MultivariateNormal(
            torch.zeros(n, 2, dtype=F64), torch.tensor([[1.0, r], [r, 1.0]], dtype=F64)
        )
        for r in (rho, -rho)
    ]
    return mixture(parts)


def _skewed(n: int, d: int) -> QuantileDistribution:
    gen = _generator(11)
    levels = torch.linspace(0.02, 0.98, 25, dtype=F64)
    base = Normal(0.0, 1.0).icdf(levels)
    loc = torch.randn(n, d, 1, generator=gen, dtype=F64)
    scale = torch.rand(n, d, 1, generator=gen, dtype=F64) + 0.5
    return QuantileDistribution(levels, loc + scale * (base + 0.3 * base.square()))


_DRIFTED = {
    "affine": lambda z: IndependenceDependence(affine=True).fit(0.2 + 0.9 * z).predictive(4),
    "gaussian": lambda z: GaussianCopula(affine=True).fit(0.2 + 0.9 * z).predictive(4),
    "mixture": lambda z: mixture(
        [
            IndependenceDependence(affine=True).fit(shift + 0.7 * z).predictive(4)
            for shift in (-0.6, 0.9)
        ]
    ),
}


@pytest.mark.parametrize("d", [1, 3])
@pytest.mark.parametrize("name", list(_DRIFTED))
def test_marginals_have_a_density_when_the_scores_drift(name: str, d: int) -> None:
    """A fitted law of the scores is not exactly standard normal, and the marginals follow it."""
    scores = _DRIFTED[name](torch.randn(300, d, generator=_generator(12), dtype=F64))
    joint = SklarJoint(_skewed(4, d), scores)
    torch.manual_seed(7)
    y = joint.sample((4000,))
    for j in range(d):
        law = marginal(joint, j)
        torch.testing.assert_close(
            law.log_prob(y[..., j]), joint.marginal([j]).log_prob(y[..., [j]])
        )
        level = law.cdf(y[..., j])
        assert max(kstest(level[:, i], "uniform").statistic for i in range(4)) < 0.03
        torch.testing.assert_close(law.icdf(level[:9]), y[:9, :, j])
        rows = tree_map(lambda t: t[1:3], law)
        torch.testing.assert_close(rows.cdf(y[:, 1:3, j]), level[:, 1:3])
    normal = marginal(SklarJoint(Normal(torch.zeros(4, d, dtype=F64), 2.0), scores), 0)
    if name != "mixture":  # it stays a normal distribution
        assert type(normal) is Normal
        torch.testing.assert_close(normal.stddev, 2.0 * scores.stddev[:, 0])
        torch.testing.assert_close(normal.mean, 2.0 * scores.mean[:, 0])


def test_the_density_of_other_marginals_and_scores():
    marginals = _skewed(3, 2)
    joint = SklarJoint(marginals, _cross(3, 0.6))
    # total mass, by importance sampling from a proposal with heavier tails
    low, mid, high = (marginals.icdf(torch.tensor(p, dtype=F64)) for p in (0.25, 0.5, 0.75))
    proposal = Independent(StudentT(3.0, mid, high - low), 1)
    torch.manual_seed(6)
    y = proposal.sample((200_000,))
    w = (joint.log_prob(y) - proposal.log_prob(y)).exp()
    se = w.std(0) / math.sqrt(len(w))
    assert bool(((w.mean(0) - 1).abs() < 4 * se).all() and (se < 0.02).all())
    # the scores have standard-normal marginals, so one observed target has its own marginal
    mask = torch.tensor([[True, False]] * 3)
    torch.testing.assert_close(joint.log_prob(y[:5], mask), marginals.log_prob(y[:5])[..., 0])


def test_draws_have_the_marginals():
    marginals = _skewed(3, 2)
    torch.manual_seed(7)
    pit = marginals.cdf(SklarJoint(marginals, _cross(3, 0.8)).sample((4000,)))
    p_values = [kstest(pit[:, i, j].numpy(), "uniform").pvalue for i in range(3) for j in range(2)]
    assert min(p_values) > 1e-3 / 6


def test_scores_without_exact_marginals_or_without_a_density():
    z = torch.randn(200, 2, generator=_generator(2), dtype=F64)
    y, mask = torch.zeros(2, 2, dtype=F64), torch.ones(2, 2, dtype=torch.bool)
    flow = SklarJoint(_skewed(2, 2), FlowDependence(max_epochs=0).fit(z).predictive(2))
    assert flow.has_density and not flow.exact_marginals and not flow.marginal([1]).has_density
    with pytest.raises(NotImplementedError, match="cannot integrate out missing targets"):
        flow.log_prob(y, mask)
    draws = SklarJoint(_skewed(2, 2), SchaakeShuffle().fit(z).predictive(2))
    assert not draws.has_density and draws.sample((10,)).shape == (10, 2, 2)
    with pytest.raises(NotImplementedError, match="no density"):
        draws.log_prob(y)


_ATOMS = {
    "counts": lambda n: Poisson(torch.tensor([0.7, 4.0], dtype=F64).expand(n, -1)),
    "censored": lambda n: censor(Normal(torch.zeros(n, 2, dtype=F64), 1.0), low=-0.5),
    "draws": lambda n: Empirical(torch.randn(500, 1, 2, dtype=F64).expand(-1, n, -1)),
}


@pytest.mark.parametrize("name", list(_ATOMS))
def test_marginals_without_a_density_give_a_joint_that_only_draws(name: str) -> None:
    """A count has a range of normal scores. The density at one of them sums to 1.15 over two
    counts of rate 1 with a correlation of 0.5."""
    torch.manual_seed(8)
    n = 500
    marginals = _ATOMS[name](n)
    corr = torch.tensor([[1.0, 0.8], [0.8, 1.0]], dtype=F64)
    joint = SklarJoint(marginals, MultivariateNormal(torch.zeros(n, 2, dtype=F64), corr))
    assert not (joint.has_density or joint.has_latent or joint.exact_marginals)
    y = joint.sample()
    with pytest.raises(NotImplementedError, match="no density"):
        joint.log_prob(y)
    region = JointConformal(0.2).fit(joint, y)(joint)
    assert contains(region, joint.sample()).double().mean() == pytest.approx(0.8, abs=0.07)
    # The marginals stay exact, also when the scores drift.
    drifted = MultivariateNormal(torch.tensor([0.5, -0.3], dtype=F64).expand(n, -1), 0.7 * corr)
    for scores in (joint.scores, drifted):
        joint = SklarJoint(marginals, scores)
        draws = joint.sample((4000,))
        for j in range(2):
            below = (draws[..., j] <= y[:, j]).double().mean(0)
            torch.testing.assert_close(cdf(marginal(joint, j), y[:, j]), below, atol=0.05, rtol=0.0)
        exact, sampled = crps(joint, y), crps(Empirical(draws, event_dims=1), y)
        assert float(exact) == pytest.approx(float(sampled), rel=0.03)


# -- the ladder ----------------------------------------------------------------

CASES = ("independent", "constant", "depends on x", "two regimes")


def _loadings(case: str, x: Tensor, sign: Tensor) -> Tensor:
    """Loadings ``a`` of one factor: ``z = a f + sqrt(1 - a^2) e`` has N(0, 1) marginals."""
    t, one = x[:, 0], torch.ones_like(x[:, 0])
    columns = {
        "independent": [0 * one, 0 * one, 0 * one],
        "constant": [0.8 * one, 0.7 * one, -0.6 * one],
        "depends on x": [0.9 * t, 0.9 * one, -0.9 * t],
        "two regimes": [0.9 * one, 0.9 * sign, -0.9 * sign],
    }
    return torch.stack(columns[case], 1)


def _scores(case: str, n: int, seed: int) -> tuple[Tensor, Tensor]:
    gen = _generator(seed)
    x = 2 * torch.rand(n, 2, generator=gen, dtype=F64) - 1  # the second is irrelevant
    sign = 2 * (torch.rand(n, generator=gen) < 0.5).to(F64) - 1
    a = _loadings(case, x, sign)
    f, e = torch.randn(n, 1, generator=gen, dtype=F64), torch.randn(n, D, generator=gen, dtype=F64)
    return a * f + (1 - a.square()).sqrt() * e, x


def _true_log_density(case: str, z: Tensor, x: Tensor) -> Tensor:
    parts = []
    for sign in (1.0, -1.0):
        a = _loadings(case, x, torch.full((len(z),), sign, dtype=F64))
        cov = a.unsqueeze(-1) * a.unsqueeze(-2) + torch.diag_embed(1 - a.square())
        parts.append(MultivariateNormal(torch.zeros(D, dtype=F64), cov).log_prob(z))
    return torch.logsumexp(torch.stack(parts), 0) - math.log(2)


@pytest.mark.parametrize(
    "case, name, loss",
    [
        ("independent", "independence", 0.0),
        ("constant", "gaussian_copula", 0.01),
        ("depends on x", "conditional_gaussian_copula", 0.03),
        ("two regimes", "conditional_mixture", 0.03),
    ],
)
def test_the_ladder(case, name, loss):
    """Fitted on 4,000 rows, the right model is chosen on 2,000 others, where it reaches the
    true density."""
    k = CASES.index(case)
    z, x = _scores(case, 4000, 10 + k)
    z_val, x_val = _scores(case, 2000, 20 + k)
    models = {
        model.name: model.fit(z, x)
        for model in (
            IndependenceDependence(),
            GaussianCopula(),
            ConditionalGaussianCopula(),
            MixtureDependence(),
            FlowDependence(),
        )
    }
    chosen, table = _select_dependence(list(models.values()), z_val, x_val)
    truth = float(_true_log_density(case, z_val, x_val).mean())
    assert chosen.name == name, table
    assert truth - table[name] <= loss + 1e-12, table

    # the marginals of the scores stay standard normal
    for model in models.values():
        torch.manual_seed(8)
        features = x_val[:200] if model.conditional else None
        drift = model.marginal_drift(z_val[:200], features)
        assert set(drift) == {"mean", "std", "score_mean", "score_std"}
        assert float(drift["mean"].abs().max()) < 0.1, (model.name, drift)
        assert float((drift["std"] - 1).abs().max()) < 0.1, (model.name, drift)

    if case in ("constant", "depends on x"):  # the mixture costs little on Gaussian dependence
        assert table[name] - table["conditional_mixture"] < 0.02, table
    if case == "two regimes":  # the flow sees most of it, a Gaussian does not
        assert truth - table["flow"] < 0.1, table
        assert table["flow"] - table["gaussian_copula"] > 0.15, table
    if case == "constant":
        copula = models["gaussian_copula"]
        a = _loadings(case, x[:1], torch.ones(1, dtype=F64))[0]
        rho = torch.outer(a, a).fill_diagonal_(1.0)
        tolerance = 4 * (1 - rho.square()) / math.sqrt(4000) + copula.shrinkage_ * rho.abs()
        assert bool(((copula.correlation_ - rho).abs() <= tolerance + 1e-12).all())
    if case == "depends on x":
        at = torch.tensor([[-0.8, 0.0], [-0.3, 0.0], [0.3, 0.0], [0.8, 0.0]], dtype=F64)
        a = _loadings(case, at, torch.ones(4, dtype=F64))
        cov = models["conditional_gaussian_copula"].predictive(4, at).covariance_matrix
        sd = cov.diagonal(dim1=-2, dim2=-1).sqrt()
        error = cov / sd.unsqueeze(-1) / sd.unsqueeze(-2) - a.unsqueeze(-1) * a.unsqueeze(-2)
        assert float(error[:, ~torch.eye(D, dtype=torch.bool)].abs().max()) < 0.1


def test_the_mixture_keeps_exact_marginals():
    z, x = _scores("two regimes", 600, 30)
    scores = MixtureDependence(max_epochs=30).fit(z, x).predictive(50, x[:50])
    assert as_joint(scores).exact_marginals
    joint = SklarJoint(Normal(torch.zeros(50, D, dtype=F64), 1.0), scores)
    mask = torch.tensor([True, False, True]).expand(50, D)
    sub = joint.marginal([0, 2]).log_prob(z[:50][:, [0, 2]])
    torch.testing.assert_close(joint.log_prob(z[:50], mask), sub)
    constant = MixtureDependence(max_epochs=30).fit(z)
    assert not constant.conditional and constant.log_prob(z[:20]).shape == (20,)
    with pytest.raises(ValueError, match="n_components"):
        MixtureDependence(n_components=0)


@pytest.mark.parametrize("d", [2, 32])
@pytest.mark.parametrize("cls", [ConditionalGaussianCopula, FlowDependence])
def test_training_starts_from_independence(cls, d):
    gen = _generator(9)
    z = torch.randn(300, d, generator=gen, dtype=F64)
    x = torch.randn(300, 4, generator=gen, dtype=F64)
    reference = Normal(0.0, 1.0).log_prob(z).sum(-1)
    for features in (x, None) if cls is FlowDependence else (x,):
        model = cls(max_epochs=0).fit(z, features)
        torch.testing.assert_close(model.log_prob(z, features), reference, rtol=0, atol=1e-10)
        assert model.conditional is (features is not None)
        assert model.training_["initial_val_nll"] == model.training_["best_val_nll"]


@pytest.mark.parametrize("d", [2, 32])
def test_every_model_runs_with_few_and_many_targets(d):
    gen = _generator(12)
    x = torch.randn(800, 3, generator=gen, dtype=F64)
    chol = torch.linalg.cholesky(_correlations(1, d, gen)[0])
    z = torch.randn(800, d, generator=gen, dtype=F64) @ chol.mT
    models: list[Dependence] = [
        IndependenceDependence().fit(z),
        GaussianCopula().fit(z),
        GaussianCopula(rank=2).fit(z),
        ConditionalGaussianCopula(max_epochs=5).fit(z, x),
        FlowDependence(max_epochs=2, hidden_dims=(32, 32)).fit(z, x),
        SchaakeShuffle(n_neighbors=50).fit(z, x),
    ]
    for model in models:
        pred = model.predictive(4, x[:4])
        assert pred.sample((6,)).shape == (6, 4, d)
        if model.has_density:
            assert bool(torch.isfinite(pred.log_prob(z[:4])).all())
    chosen, table = _select_dependence(models, z, x)
    assert "schaake" not in table and chosen.has_density
    assert table["gaussian_copula"] > table["independence"]


@pytest.mark.parametrize(
    "model",
    [
        ConditionalGaussianCopula(max_epochs=5),
        MixtureDependence(max_epochs=5),
        FlowDependence(max_epochs=2, hidden_dims=(32, 32)),
        SchaakeShuffle(n_neighbors=50),
    ],
    ids=lambda model: type(model).__name__,
)
def test_covariates_have_any_units_and_stay_within_the_fitted_range(model):
    """One row of a public table lies 100 standard deviations out: a log density of -1e12."""
    z, x = _scores("depends on x", 400, 13)
    z = z.float()

    def draws(there: Tensor) -> Tensor:
        torch.manual_seed(0)
        return model.predictive(len(there), there).sample((5,))

    model.fit(z, x)
    reference = draws(x[:7])
    low, high = x.amin(0), x.amax(0)
    out = torch.stack([high + 100.0, low - 100.0])
    torch.testing.assert_close(draws(out), draws(torch.stack([high, low])))
    # Dates in days: single precision holds them to a quarter of a day only.
    model.fit(z, 2_460_000.0 + 1e-3 * x)
    torch.testing.assert_close(draws(2_460_000.0 + 1e-3 * x[:7]), reference, rtol=0, atol=1e-3)


def test_a_low_rank_copula():
    gen = _generator(14)
    factor = 0.6 * torch.randn(20, 2, generator=gen, dtype=F64)
    z = torch.randn(3000, 2, generator=gen, dtype=F64) @ factor.mT
    z = z + torch.randn(3000, 20, generator=gen, dtype=F64)
    low_rank, full = GaussianCopula(rank=2).fit(z), GaussianCopula().fit(z)
    diagonal = low_rank.correlation_.diagonal()
    torch.testing.assert_close(diagonal, torch.ones(20, dtype=F64))
    assert float((low_rank.correlation_ - full.correlation_).abs().max()) < 0.1


def test_the_shrinkage_is_the_ledoit_wolf_estimate():
    z = _scores("constant", 50, 5)[0]
    model = GaussianCopula().fit(z)
    s = (z - z.mean(0)) / z.std(0, unbiased=False)
    corr = s.mT @ s / 50
    off = ~torch.eye(D, dtype=torch.bool)
    variance = ((s.unsqueeze(-1) * s.unsqueeze(-2) - corr).square().sum(0) / 50**2)[off].sum()
    shrinkage = float(variance / corr[off].square().sum())
    assert math.isclose(model.shrinkage_, shrinkage, rel_tol=1e-9)
    expected = torch.where(off, (1 - shrinkage) * corr, 1.0)
    torch.testing.assert_close(model.correlation_, expected)
    for bad in ("ledoit", 1.5):
        with pytest.raises(ValueError, match="shrinkage"):
            GaussianCopula(shrinkage=bad)


# -- the Schaake shuffle -------------------------------------------------------


def test_the_schaake_shuffle_keeps_the_ranks_of_the_training_scores():
    z, _ = _scores("constant", 4000, 31)
    model = SchaakeShuffle().fit(3 * z + 1)  # only the ranks matter
    grid = torch.special.ndtri(torch.arange(1, 4001, dtype=F64) / 4001)
    torch.testing.assert_close(model.template_.sort(dim=0).values, grid[:, None].expand(-1, D))
    pred = model.predictive(1)
    assert isinstance(pred, Empirical) and not model.has_density
    torch.manual_seed(15)
    drawn = spearmanr(pred.sample((20_000,))[:, 0].numpy()).statistic
    assert abs(drawn - spearmanr(z.numpy()).statistic).max() < 4 / math.sqrt(20_000)


def test_the_schaake_shuffle_of_the_nearest_rows():
    z, x = _scores("depends on x", 4000, 32)
    model = SchaakeShuffle(n_neighbors=300).fit(z, x)
    pred = model.predictive(2, torch.tensor([[-0.9, 0.0], [0.9, 0.0]], dtype=F64))
    rho = [spearmanr(pred.samples[:, i, :2].numpy()).statistic for i in range(2)]
    assert pred.samples.shape == (300, 2, D) and rho[0] < -0.5 and rho[1] > 0.5
    with pytest.raises(ValueError, match=r"x must be \[n, p\]"):
        model.predictive(2)


# -- the choice ----------------------------------------------------------------


def test_the_choice_adds_independence_and_skips_draws():
    z, x = _scores("independent", 600, 40)
    models = [GaussianCopula(shrinkage=0.0).fit(z), SchaakeShuffle().fit(z)]
    chosen, table = _select_dependence(models, z, x)
    assert list(table) == ["independence", "gaussian_copula"]
    assert isinstance(chosen, IndependenceDependence)  # the gain on its own rows is no gain
    z, x = _scores("constant", 600, 41)
    models = [GaussianCopula().fit(z), GaussianCopula(shrinkage=0.5).fit(z)]
    chosen, table = _select_dependence(models, z, x, n_se=0.0)
    assert list(table) == ["independence", "gaussian_copula", "gaussian_copula#2"]
    assert chosen is models[0]
    with pytest.raises(ValueError, match="n_se"):
        _select_dependence(models, z, n_se=-1.0)


def _shifted(n: int, rho: float, loc: float, scale: float, seed: int) -> Tensor:
    corr = torch.full((D, D), rho, dtype=F64).fill_diagonal_(1.0)
    z = torch.randn(n, D, generator=_generator(seed), dtype=F64)
    return loc + scale * z @ torch.linalg.cholesky(corr).mT


def test_affine_models_are_gaussians_with_the_moments_of_the_scores():
    z = _shifted(3000, 0.6, 0.3, 1.5, 50)
    copula = GaussianCopula(shrinkage=0.0, affine=True).fit(z)
    reference = MultivariateNormal(z.mean(0), torch.cov(z.mT, correction=0))
    torch.testing.assert_close(copula.log_prob(z), reference.log_prob(z), rtol=1e-9, atol=1e-9)
    independent = IndependenceDependence(affine=True).fit(z)
    marginals = Normal(z.mean(0), z.std(0, unbiased=False)).log_prob(z).sum(-1)
    torch.testing.assert_close(independent.log_prob(z), marginals, rtol=1e-9, atol=1e-9)
    drift = GaussianCopula().fit(z).marginal_drift(z)
    torch.testing.assert_close(drift["mean"], torch.zeros(D, dtype=F64))
    torch.testing.assert_close(drift["std"], torch.ones(D, dtype=F64))
    torch.testing.assert_close(drift["score_mean"], z.mean(0))


@pytest.mark.parametrize(
    "rho, loc, scale, name",
    [
        (0.0, 0.25, 1.4, "affine_independence"),
        (0.6, 0.0, 1.0, "gaussian_copula"),
        (0.6, 0.25, 1.4, "affine_gaussian_copula"),
    ],
)
def test_wrong_marginals_are_not_read_as_dependence(rho, loc, scale, name):
    z, z_val = _shifted(3000, rho, loc, scale, 52), _shifted(1500, rho, loc, scale, 53)
    models: list[Dependence] = [
        IndependenceDependence().fit(z),
        IndependenceDependence(affine=True).fit(z),
        GaussianCopula().fit(z),
        GaussianCopula(affine=True).fit(z),
        FlowDependence(max_epochs=60, seed=0).fit(z),
    ]
    chosen, table = _select_dependence(models, z_val)
    assert chosen.name == name, table
    if rho == 0.0:  # without the affine models, the flow is chosen for the marginals alone
        plain = [m for m in models if not getattr(m, "affine", False)]
        assert _select_dependence(plain, z_val)[0].name == "flow"


@pytest.mark.parametrize(
    "model",
    [
        IndependenceDependence(affine=True),
        GaussianCopula(affine=True),
        ConditionalGaussianCopula(hidden_dim=8, max_epochs=2),
        SchaakeShuffle(n_neighbors=5),
    ],
    ids=lambda m: m.name,
)
def test_rows_may_be_arrays(model: Dependence) -> None:
    z, x = torch.randn(60, 2, generator=_generator(3)), torch.randn(60, 1, generator=_generator(4))
    expected = model.fit(z, x).predictive(4, x[:4]).mean
    found = model.fit(z.numpy(), x.numpy()).predictive(4, x[:4].numpy()).mean
    torch.testing.assert_close(found, expected)
    if model.has_density:
        torch.testing.assert_close(model.log_prob(z.numpy(), x.numpy()), model.log_prob(z, x))
        drift = model.marginal_drift(z.numpy(), x.numpy())
        torch.testing.assert_close(drift, model.marginal_drift(z, x))


def test_errors():
    z = torch.randn(20, 2)
    for model in (GaussianCopula(), SchaakeShuffle(), FlowDependence(), IndependenceDependence()):
        with pytest.raises(RuntimeError, match="fitted"):
            model.predictive(3)
    with pytest.raises(ValueError, match=r"z must be \[N, d\]"):
        GaussianCopula().fit(z[0])
    with pytest.raises(ValueError, match=r"x must be \[N, p\]"):
        ConditionalGaussianCopula().fit(z, torch.zeros(19, 1))
    with pytest.raises(ValueError, match="needs covariates x"):
        ConditionalGaussianCopula().fit(z)
    with pytest.raises(ValueError, match="rank"):
        GaussianCopula(rank=0)
