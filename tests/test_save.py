"""What is fitted or predicted can be kept in a file with ``torch.save``, and says the same
after."""

from __future__ import annotations

import inspect
import io
from collections.abc import Callable
from typing import Any

import pytest
import torch
from sklearn.linear_model import LinearRegression
from torch import Tensor
from torch.distributions import MultivariateNormal, Normal
from torch.utils._pytree import tree_leaves

import torchregress as tr
from tests.cases import CALIBRATION, NEW, STEPS
from tests.test_units import LAWS, LEVELS, LOC, SCALE, Z
from torchregress import inference, joint
from torchregress.algorithms import RegressionCalibration
from torchregress.losses import DensityWeights
from torchregress.models import create_flow_model
from torchregress.test_time import BayesianLinearHead, DensityRatio
from torchregress.utils import HistogramBasis

N = 80
X = torch.randn(N, 3, generator=torch.Generator().manual_seed(0))
Y = X[:, :2] + 0.5 * torch.randn(N, 2, generator=torch.Generator().manual_seed(1))
PLANE = MultivariateNormal(X[:, :2], 0.3 * torch.eye(2))
BINS = HistogramBasis(torch.linspace(-4, 4, 5))
TINY = {"hidden_dim": 8, "max_epochs": 2}


def _statistic(theta: Tensor, x: Tensor) -> Tensor:
    return (x.unsqueeze(1) - theta).square().sum(-1)


def _mean(theta: Tensor, rows: Any) -> Tensor:
    return rows["y"] - theta


def _dependence(make: Callable[[], Any]) -> tuple[Callable[[Tensor], Any], Callable[[Any], Any]]:
    return lambda y: make().fit(y, X), lambda fit: fit.predictive(4, X[:4]).sample((3,))


def _ratios(y: Tensor) -> inference.MarginalRatioEstimator:
    model = inference.MarginalRatioEstimator(2, [0], observation_dim=3, hidden_dim=8, n_blocks=1)
    return model.fit(y, X, max_epochs=2)


# Name -> how to fit it on two targets of 80 rows, and what to ask it then.
FITTED: dict[str, tuple[Callable[[Tensor], Any], Callable[[Any], Any]]] = {
    "ConformalRegressor": (
        lambda y: tr.ConformalRegressor(LinearRegression()).fit(X, y[:, 0]),
        lambda fit: torch.as_tensor(fit.predict_interval(X[:4])[0]),
    ),
    "CriticalValueRegressor": (
        lambda y: inference.CriticalValueRegressor(**TINY).fit(X, y[:, 0] ** 2),
        lambda fit: fit(X[:4]),
    ),
    "CriticalValueRegressor[knn]": (
        lambda y: inference.CriticalValueRegressor(method="knn").fit(X, y[:, 0] ** 2),
        lambda fit: fit(X[:4]),
    ),
    "CriticalValueRegressor[statistic]": (
        lambda y: inference.CriticalValueRegressor(method="knn", statistic_fn=_statistic).fit(
            y, _statistic(y.unsqueeze(1), X[:, :2]).squeeze(1), X[:, :2]
        ),
        lambda fit: fit(Y[:4]),
    ),
    "DistributionPPI": (
        lambda y: inference.DistributionPPI(
            BINS, y[:, 0], BINS.evaluate(X[:, 0]), BINS.evaluate(X[:, 1])
        ),
        lambda ppi: ppi.fit().theta,
    ),
    "EstimatingEquationPPI": (
        lambda y: inference.EstimatingEquationPPI(
            _mean, {"y": y[:, :1]}, {"y": X[:, :1]}, {"y": X[:, 1:2]}
        ),
        lambda ppi: ppi.fit(torch.zeros(1)).theta,
    ),
    "MarginalRatioEstimator": (_ratios, lambda fit: fit.posterior(X[:4], Y).mean),
    "RatioPosterior": (lambda y: _ratios(Y).posterior(X[:4], y), lambda law: law.mean),
    "ConditionalGaussianCopula": _dependence(lambda: joint.ConditionalGaussianCopula(**TINY)),
    "FlowDependence": _dependence(lambda: joint.FlowDependence(hidden_dims=[8], max_epochs=2)),
    "GaussianCopula": _dependence(joint.GaussianCopula),
    "IndependenceDependence": _dependence(joint.IndependenceDependence),
    "MixtureDependence": _dependence(lambda: joint.MixtureDependence(**TINY)),
    "SchaakeShuffle": _dependence(joint.SchaakeShuffle),
    "MixtureNetworkEngine": (
        lambda y: joint.MixtureNetworkEngine(**TINY).fit(X, y),
        lambda fit: fit.predict(X[:4]).mean,
    ),
    "QuantileNetworkEngine": (
        lambda y: joint.QuantileNetworkEngine(**TINY).fit(X, y),
        lambda fit: fit.predict(X[:4]).mean,
    ),
    "LatentRecalibrator": (
        lambda y: joint.LatentRecalibrator().fit(PLANE, y),
        lambda fit: fit(PLANE).log_prob(Y),
    ),
    "JointRegressor": (
        lambda y: tr.JointRegressor(**TINY, cv=2, device="cpu").fit(X, y),
        lambda fit: (fit.predict(X[:4]).log_prob(Y[:4]), fit.region(X[:4]).contains(Y[:4])),
    ),
    "JointRegion": (
        lambda y: joint.JointConformal().fit(PLANE, y).region(PLANE),
        lambda region: region.contains(Y),
    ),
    "FlowDistribution": (
        lambda _: tr.distributions.FlowDistribution(create_flow_model(2, 3), X),
        lambda law: law.log_prob(Y),
    ),
    "DensityWeights": (lambda y: DensityWeights().fit(y[:, 0]), lambda fit: fit(Y[:4, 0])),
    "BayesianLinearHead": (
        lambda y: BayesianLinearHead().fit(X, y),
        lambda fit: fit.distribution(X[:4]).stddev,
    ),
    "DensityRatio": (lambda y: DensityRatio().fit(X[:, :2], y), lambda fit: fit(X[:4, :2])),
    "RegressionCalibration": (
        lambda y: RegressionCalibration().fit(Normal(y[:, 0], 0.3)),
        lambda fit: fit(Normal(X[:, 0], 0.3)).mean,
    ),
}


def _same_after(held: Any, ask: Callable[[Any], Any]) -> None:
    file = io.BytesIO()
    torch.save(held, file)
    file.seek(0)
    answers = []
    for one in (held, torch.load(file, weights_only=False)):
        torch.manual_seed(0)
        answers.append([t for t in tree_leaves(ask(one)) if isinstance(t, Tensor)])
    assert answers[0]
    torch.testing.assert_close(answers[1], answers[0], rtol=1e-6, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize("name", FITTED)
def test_what_is_fitted(name: str) -> None:
    fit, ask = FITTED[name]
    torch.manual_seed(0)
    _same_after(fit(Y), ask)


@pytest.mark.parametrize("name", STEPS)
def test_a_post_hoc_step(name: str) -> None:
    step = STEPS[name]
    _same_after(step.fit(*CALIBRATION), lambda fitted: step.call(fitted, *NEW))


@pytest.mark.parametrize("name", LAWS)
def test_a_prediction(name: str) -> None:
    law = LAWS[name](torch.ones((), dtype=torch.float64), LOC, SCALE, Z, LEVELS)
    _same_after(law, lambda law: law.sample((3,)))


def test_every_class_with_a_fit_is_in_the_tables() -> None:
    found = {
        name
        for package in set(tr._SUBPACKAGES) - {"experimental"}
        for name in getattr(tr, package).__all__
        if inspect.isclass(cls := getattr(getattr(tr, package), name)) and hasattr(cls, "fit")
    }
    interfaces = {"Dependence", "MarginalEngine"}
    assert found - interfaces <= {name.partition("[")[0] for name in [*FITTED, *STEPS]}
