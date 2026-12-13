"""Docstring examples of the stable front-door modules run as written."""

from __future__ import annotations

import doctest
import importlib

import pytest

MODULES = (
    "torchregress.conformal",
    "torchregress.conformal.predictors",
    "torchregress.calibration.posthoc",
    # Multi-target (joint) regression.
    "torchregress.joint.adapters",
    "torchregress.joint.calibration",
    "torchregress.joint.dependence",
    "torchregress.joint.diagnostics",
    "torchregress.joint.estimator",
    "torchregress.joint.marginals",
    "torchregress.joint.predictive",
    "torchregress.joint.regions",
    "torchregress.losses.gaussian",
    "torchregress.losses.known_covariance",
    "torchregress.losses.mdn",
    "torchregress.losses.noise_aware_density",
    "torchregress.losses.sls",
    "torchregress.utils.gaussian_output",
    "torchregress.metrics.distribution",
    "torchregress.metrics.multivariate",
    "torchregress.metrics.ood",
    "torchregress.models.copula_spline",
    "torchregress.viz.joint",
    "torchregress.viz.results",
)


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples_run(name: str) -> None:
    module = importlib.import_module(name)
    result = doctest.testmod(module, optionflags=doctest.ELLIPSIS, verbose=False)
    assert result.attempted > 0, f"{name} has no docstring examples"
    assert result.failed == 0, f"{result.failed} docstring example(s) failed in {name}"
