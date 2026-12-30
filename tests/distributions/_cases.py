"""Distributions with batch shape ``[N]`` covering every pytree-registered class.

Shared by the pytree and table tests.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.distributions as D
import torch.distributions.transforms as T

from torchregress.distributions import (
    GEV,
    AsymmetricLaplace,
    Empirical,
    Histogram,
    JohnsonSU,
    QuantileDistribution,
    SinhArcsinh,
    SkewNormal,
    SkewT,
    StudentTMixture,
    ZeroInflatedPoisson,
)

N, P, K = 4, 3, 2


def _g() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def _r(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=_g(), dtype=torch.float64)


def _pos(*shape: int) -> torch.Tensor:
    return torch.rand(*shape, generator=_g(), dtype=torch.float64) + 0.5


def _u(*shape: int) -> torch.Tensor:
    return 0.1 + 0.8 * torch.rand(*shape, generator=_g(), dtype=torch.float64)


def _tril(*batch: int) -> torch.Tensor:
    a = _r(*batch, P, P)
    return torch.linalg.cholesky(a @ a.transpose(-1, -2) + P * torch.eye(P, dtype=a.dtype))


CASES: dict[str, Callable[[], D.Distribution]] = {
    "Normal": lambda: D.Normal(_r(N), _pos(N)),
    "Normal_float_scale": lambda: D.Normal(_r(N), 2.0),
    "Laplace": lambda: D.Laplace(_r(N), _pos(N)),
    "Cauchy": lambda: D.Cauchy(_r(N), _pos(N)),
    "Gumbel": lambda: D.Gumbel(_r(N), _pos(N)),
    "LogNormal": lambda: D.LogNormal(_r(N), _pos(N)),
    "StudentT": lambda: D.StudentT(_pos(N) + 2, _r(N), _pos(N)),
    "Gamma": lambda: D.Gamma(_pos(N), _pos(N)),
    "InverseGamma": lambda: D.InverseGamma(_pos(N) + 1, _pos(N)),
    "Beta": lambda: D.Beta(_pos(N), _pos(N)),
    "Kumaraswamy": lambda: D.Kumaraswamy(_pos(N), _pos(N)),
    "Chi2": lambda: D.Chi2(_pos(N) + 1),
    "Exponential": lambda: D.Exponential(_pos(N)),
    "Poisson": lambda: D.Poisson(3 * _pos(N)),
    "Uniform": lambda: D.Uniform(_r(N), _r(N) + _pos(N)),
    "HalfNormal": lambda: D.HalfNormal(_pos(N)),
    "HalfCauchy": lambda: D.HalfCauchy(_pos(N)),
    "Pareto": lambda: D.Pareto(_pos(N), _pos(N) + 1),
    "Weibull": lambda: D.Weibull(_pos(N), _pos(N)),
    "FisherSnedecor": lambda: D.FisherSnedecor(_pos(N) + 2, _pos(N) + 4),
    "VonMises": lambda: D.VonMises(_r(N), _pos(N)),
    # float32: torch 2.16's GeneralizedPareto.log_prob compares against a float32 zero.
    "GeneralizedPareto": lambda: D.GeneralizedPareto(
        _r(N).float(), _pos(N).float(), 0.1 * _r(N).float()
    ),
    "Dirichlet": lambda: D.Dirichlet(_pos(N, P)),
    "LogisticNormal": lambda: D.LogisticNormal(_r(N, P - 1), _pos(N, P - 1)),
    "MultivariateNormal": lambda: D.MultivariateNormal(_r(N, P), scale_tril=_tril(N)),
    "MultivariateNormal_shared_cov": lambda: D.MultivariateNormal(
        _r(N, P), covariance_matrix=torch.eye(P, dtype=torch.float64)
    ),
    "LowRankMultivariateNormal": lambda: D.LowRankMultivariateNormal(
        _r(N, P), _r(N, P, 2), _pos(N, P)
    ),
    "Wishart": lambda: D.Wishart(
        torch.full((N,), P + 1.0, dtype=torch.float64), scale_tril=_tril(N)
    ),
    "LKJCholesky": lambda: D.LKJCholesky(P, _pos(N)),
    "Bernoulli_probs": lambda: D.Bernoulli(probs=_u(N)),
    "Bernoulli_logits": lambda: D.Bernoulli(logits=_r(N)),
    "Geometric_probs": lambda: D.Geometric(probs=_u(N)),
    "Geometric_logits": lambda: D.Geometric(logits=_r(N)),
    "Categorical_probs": lambda: D.Categorical(probs=_pos(N, K)),
    "Categorical_logits": lambda: D.Categorical(logits=_r(N, K)),
    "OneHotCategorical": lambda: D.OneHotCategorical(probs=_pos(N, K)),
    "OneHotCategoricalStraightThrough": lambda: D.OneHotCategoricalStraightThrough(logits=_r(N, K)),
    "Binomial": lambda: D.Binomial(torch.full((N,), 10.0, dtype=torch.float64), probs=_u(N)),
    "NegativeBinomial": lambda: D.NegativeBinomial(3 * _pos(N), logits=_r(N)),
    "Multinomial": lambda: D.Multinomial(10, logits=_r(N, K)),
    "ContinuousBernoulli": lambda: D.ContinuousBernoulli(probs=_u(N)),
    "Independent": lambda: D.Independent(D.Normal(_r(N, P), _pos(N, P)), 1),
    "MixtureSameFamily": lambda: D.MixtureSameFamily(
        D.Categorical(logits=_r(N, K)), D.Normal(_r(N, K), _pos(N, K))
    ),
    "MixtureSameFamily_shared_weights": lambda: D.MixtureSameFamily(
        D.Categorical(logits=_r(K)), D.Normal(_r(N, K), _pos(N, K))
    ),
    "MixtureSameFamily_mvn": lambda: D.MixtureSameFamily(
        D.Categorical(logits=_r(N, K)), D.MultivariateNormal(_r(N, K, P), scale_tril=_tril(N, K))
    ),
    "Transformed_exp": lambda: D.TransformedDistribution(
        D.Normal(_r(N), _pos(N)), [T.ExpTransform()]
    ),
    "Transformed_affine_tensor": lambda: D.TransformedDistribution(
        D.Normal(_r(N), _pos(N)),
        [T.AffineTransform(torch.tensor(2.0, dtype=torch.float64), torch.tensor(3.0))],
    ),
    "Transformed_affine_float": lambda: D.TransformedDistribution(
        D.Normal(_r(N), _pos(N)), [T.AffineTransform(1.0, 2.0), T.ExpTransform()]
    ),
    "Transformed_compose_event": lambda: D.TransformedDistribution(
        D.Independent(D.Normal(_r(N, P), _pos(N, P)), 1),
        T.ComposeTransform([T.AffineTransform(_r(P), _pos(P), event_dim=1), T.SigmoidTransform()]),
    ),
    "Transformed_inverse": lambda: D.TransformedDistribution(
        D.LogNormal(_r(N), _pos(N)), [T.ExpTransform().inv]
    ),
    "Transformed_stick_breaking": lambda: D.TransformedDistribution(
        D.Independent(D.Normal(_r(N, P - 1), _pos(N, P - 1)), 1), [T.StickBreakingTransform()]
    ),
    # constants shared by all rows, one level further down
    "Transformed_independent": lambda: D.TransformedDistribution(
        D.Independent(D.Normal(_r(N, P), _pos(N, P)), 1),
        [T.IndependentTransform(T.AffineTransform(_r(P), _pos(P)), 1)],
    ),
    "Transformed_cdf": lambda: D.TransformedDistribution(
        D.Uniform(torch.zeros(N, dtype=torch.float64), _u(N)),
        [T.CumulativeDistributionTransform(D.Normal(_r(1)[0], _pos(1)[0])).inv],
    ),
    "Transformed_power": lambda: D.TransformedDistribution(
        D.Exponential(_pos(N)), [T.PowerTransform(torch.tensor(0.5, dtype=torch.float64))]
    ),
    "SkewNormal": lambda: SkewNormal(_r(N), _pos(N), _r(N)),
    "SkewT": lambda: SkewT(_r(N), _pos(N), _r(N), _pos(N) + 3),
    "JohnsonSU": lambda: JohnsonSU(_r(N), _pos(N), _r(N), _pos(N)),
    "SinhArcsinh": lambda: SinhArcsinh(_r(N), _pos(N), _r(N), _pos(N)),
    "GEV": lambda: GEV(_r(N), _pos(N), 0.1 * _r(N)),
    "AsymmetricLaplace": lambda: AsymmetricLaplace(_r(N), _pos(N), _pos(N)),
    "ZeroInflatedPoisson": lambda: ZeroInflatedPoisson(3 * _pos(N), _r(N)),
    "Empirical": lambda: Empirical(_r(50, N)),
    "Empirical_event": lambda: Empirical(_r(50, N, P), event_dims=1),
    "QuantileDistribution": lambda: QuantileDistribution([0.1, 0.5, 0.9], _r(N, 3)),
    "Histogram": lambda: Histogram(torch.linspace(-3, 3, 7, dtype=torch.float64), _pos(N, 6)),
    "StudentTMixture": lambda: StudentTMixture(
        _r(N, K), _r(N, K, P), scale_tril=_tril(N, K), df=5.0
    ),
    "StudentTMixture_diag": lambda: StudentTMixture(
        _r(N, K), _r(N, K, P), scale_diag=_pos(N, K, P), df=_pos(N, K) + 3
    ),
}
