"""What objects say of themselves: calibrators as the call that makes them, and distributions
made of others by their parts."""

from __future__ import annotations

import pytest
import torch
from torch.distributions import AffineTransform, ExpTransform, Independent, Normal, StudentT

from torchregress._parameters import Shown
from torchregress.calibration import (
    BinnedPITCalibrator,
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceTemperatureScaler,
)
from torchregress.conformal import CQR, CTI, CVPlus, DistributionalConformal, SplitConformal
from torchregress.distributions import (
    Empirical,
    Histogram,
    QuantileDistribution,
    censor,
    convolve,
    mixture,
    propagate,
    truncate,
)
from torchregress.inference import CriticalValueRegressor
from torchregress.joint import (
    ConditionalGaussianCopula,
    ConformalScore,
    GaussianCopula,
    HPDScore,
    JointConformal,
    JointRegressor,
    LatentRecalibrator,
    LatentScore,
    ScaleRecalibrator,
)
from torchregress.test_time import BayesianLinearHead, DensityRatio, LabelShift

CALLS = [
    BinnedPITCalibrator(n_bins=(3, 2), nested=True),
    IsotonicMeanCalibrator(),
    PITCalibrator(),
    PITCalibrator(n_knots="all"),
    VarianceTemperatureScaler(floor=True),
    SplitConformal(),
    SplitConformal(0.05, per_target=True),
    CQR(0.2, normalize=True),
    CTI(0.2),
    DistributionalConformal(0.2),
    CVPlus(CQR(0.2)),
    CriticalValueRegressor([0.1, 0.05], method="knn"),
    JointConformal([0.5, 0.1], LatentScore()),
    JointConformal(score=HPDScore(512)),
    JointRegressor("flow", hidden_dim=64, cv=3, device="cpu"),
    GaussianCopula(rank=2),
    ConditionalGaussianCopula(hidden_dim=32),
    ScaleRecalibrator("nll"),
    LatentRecalibrator(n_knots=8),
    BayesianLinearHead(noise_std=1.0),
    DensityRatio(l2=0.1),
    LabelShift(n_bins=20),
]


@pytest.mark.parametrize("obj", CALLS, ids=repr)
def test_the_repr_is_the_call_that_makes_the_object(obj: Shown) -> None:
    text = repr(obj)
    again = eval(text, globals())  # noqa: S307
    assert type(again) is type(obj) and repr(again) == text
    options = {k: v for k, v in vars(obj).items() if isinstance(v, (int, float, str, tuple))}
    assert options == {k: vars(again)[k] for k in options}


def test_only_what_is_not_a_default_is_shown() -> None:
    assert repr(SplitConformal(0.1)) == "SplitConformal()"
    assert repr(SplitConformal(0.05)) == "SplitConformal(alpha=0.05)"
    assert repr(CVPlus(CQR(0.2))) == "CVPlus(predictor=CQR(alpha=0.2))"


def test_a_score_that_does_not_keep_its_arguments_has_a_repr() -> None:
    class Own(ConformalScore):
        def __init__(self, power: float = 2.0) -> None:
            self._p = power

        def _evaluate(self, predictive, y, mask, state):  # type: ignore[no-untyped-def]
            return y.abs().pow(self._p).sum(-1)

    assert repr(Own(3.0)) == "Own()"


def test_distributions_show_their_parts() -> None:
    normal, row = Normal(torch.zeros(5), 1.0), "torch.Size([5])"
    inner = f"Normal(loc: {row}, scale: {row})"
    heavy = f"StudentT(df: {row}, loc: {row}, scale: {row})"
    law = mixture([normal, StudentT(torch.full((5,), 3.0))], torch.zeros(5, 2))
    parts = f"Mixture(logits: torch.Size([5, 2]), components[0]: {inner}, components[1]: {heavy})"
    assert repr(law) == parts
    assert repr(censor(law, low=0.0)) == f"Censored(base: {parts}, low: {row})"
    assert repr(truncate(Normal(0.0, 1.0), low=0.5)) == (
        "Truncated(base: Normal(loc: 0.0, scale: 1.0), low: 0.5)"
    )
    noisy = convolve(StudentT(torch.full((5,), 3.0)), Normal(0.0, 0.5))
    assert repr(noisy) == f"Convolved(base: {heavy}, noise: {inner})"
    assert repr(propagate(ExpTransform(), law)) == (
        f"Transformed(base_dist: {parts}, transforms[0]: ExpTransform())"
    )
    assert repr(Empirical(torch.zeros(100, 5))) == "Empirical(samples: torch.Size([100, 5]))"
    table = QuantileDistribution([0.1, 0.9], torch.tensor([[0.0, 1.0]]).expand(5, 2))
    assert (
        repr(table) == "QuantileDistribution(levels: torch.Size([2]), values: torch.Size([5, 2]))"
    )
    bins = Histogram(torch.linspace(0, 1, 4), torch.full((5, 3), 1 / 3))
    assert repr(bins) == "Histogram(edges: torch.Size([4]), probs: torch.Size([5, 3]))"
    vector = Independent(censor(Normal(torch.zeros(5, 2), 1.0), low=0.0), 1)
    assert repr(vector).startswith("Independent(Censored(base: Normal(")
    out = PITCalibrator().fit(Normal(torch.zeros(300), 1.0), torch.randn(300))(normal)
    assert repr(propagate(AffineTransform(1.0, 2.0), out)).startswith("Recalibrated(base: Normal(")
