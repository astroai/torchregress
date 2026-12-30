"""Fitted calibrators saved by ``state_dict`` and given back by ``load_state_dict``."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.distributions import MultivariateNormal, Normal

from torchregress.calibration import (
    BinnedPITCalibrator,
    DirichletCalibrator,
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceTemperatureScaler,
)
from torchregress.conformal import SplitConformal
from torchregress.distributions import Histogram
from torchregress.joint import LatentRecalibrator, ScaleRecalibrator

X = torch.linspace(0.0, 1.0, 1200)
Y = X + (0.3 + X) * torch.randn(1200, generator=torch.Generator().manual_seed(0))
ONE = (Normal(X, 1.0), Y)
BINS = (Histogram(torch.linspace(-3.0, 5.0, 6), torch.softmax(X[:, None] * torch.arange(5), 1)), Y)
TWO = (MultivariateNormal(X[::2, None].expand(-1, 2), torch.eye(2)), Y.view(-1, 2))


@pytest.mark.parametrize(
    ("make", "data"),
    [
        (lambda: VarianceTemperatureScaler(floor=True, student_t=True), ONE),
        (lambda: PITCalibrator(n_knots="all"), ONE),
        (lambda: BinnedPITCalibrator(n_bins=(3, 2), nested=True), ONE),
        (lambda: DirichletCalibrator([1.0, 30.0]), BINS),
        (IsotonicMeanCalibrator, ONE),
        (lambda: ScaleRecalibrator("nll"), TWO),
        (lambda: LatentRecalibrator(n_knots=6), TWO),
    ],
    ids=["scaler", "pit", "binned pit", "dirichlet", "isotonic", "scale per target", "latent"],
)
def test_a_saved_calibrator_comes_back(make: Callable[[], Any], data: Any, tmp_path: Path) -> None:
    """With its options, although the new object was made with others."""
    pred, y = data
    cal = make()
    more = (torch.stack([X, X.square()], 1),) if isinstance(cal, BinnedPITCalibrator) else ()
    cal.fit(pred, y, *more)
    torch.save(cal.state_dict(), tmp_path / "cal.pt")
    new = type(cal)().load_state_dict(torch.load(tmp_path / "cal.pt"))
    assert new.state_dict().keys() == cal.state_dict().keys()
    old, back = (c(pred, *more) for c in (cal, new))
    assert type(back) is type(old)
    torch.testing.assert_close(back.log_prob(y), old.log_prob(y), rtol=0, atol=0)


def test_the_state_of_a_scaler_is_plain_numbers() -> None:
    state = VarianceTemperatureScaler(power=True).fit(*ONE).state_dict()
    assert json.loads(json.dumps(state)) == state


def test_a_loaded_calibrator_knows_nothing_of_another_fit() -> None:
    pred, y = ONE
    cal = VarianceTemperatureScaler().fit(pred, y)
    with pytest.raises(ValueError, match="already used"):
        SplitConformal().fit(cal(pred), y)
    cal.load_state_dict(cal.state_dict())
    SplitConformal().fit(cal(pred), y)
    with pytest.raises(ValueError, match="needs the entries"):
        cal.load_state_dict(PITCalibrator().state_dict())
