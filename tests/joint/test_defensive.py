"""The heavy-tailed defensive component of ``JointRegressor`` (``defensive``)."""

from __future__ import annotations

import math
import warnings

import pytest
import torch

from torchregress.joint import GaussianJoint, JointRegressor
from torchregress.joint.estimator import _robust_location_scale
from torchregress.joint.predictive import DistributionJoint, MixtureJoint

FAST = dict(max_epochs=12, patience=4, seed=0, device="cpu")


def _data(n: int = 1200, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, generator=gen)
    y = torch.stack([x[:, 0].sin(), x[:, 1]], 1) + 0.3 * torch.randn(n, 2, generator=gen)
    return x, y


def _fit(**kw: object) -> JointRegressor:
    x, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return JointRegressor(**{**FAST, **kw}).fit(x, y)  # type: ignore[arg-type]


def test_auto_mixes_in_the_defensive_component_by_default() -> None:
    model = _fit()
    x, y = _data(50, seed=1)
    pred = model.predict(x)
    assert isinstance(pred, MixtureJoint)
    assert isinstance(pred.members[-1], DistributionJoint)
    torch.testing.assert_close(pred.weights.cpu(), torch.tensor([0.999, 0.001]))
    base = pred.members[0]
    # Every row costs at most -log(1 - eps); a row far away keeps a bounded log density.
    assert bool((pred.log_prob(y) >= base.log_prob(y) + math.log(0.999) - 1e-5).all())
    far = torch.tensor([[60.0, -45.0]]).expand(50, 2)
    floor = math.log(0.001) + pred.members[-1].log_prob(far)
    assert bool((pred.log_prob(far) >= floor - 1e-4).all())
    assert float(pred.log_prob(far).min()) > -40.0
    assert float(base.log_prob(far).max()) < float(pred.log_prob(far).min()) - 50.0


def test_single_heads_and_zero_weight_keep_their_predictive() -> None:
    assert isinstance(_fit(method="gaussian").predict(_data(5)[0]), GaussianJoint)
    plain = _fit(defensive=0.0).predict(_data(5)[0])
    assert not (
        isinstance(plain, MixtureJoint) and isinstance(plain.members[-1], DistributionJoint)
    )
    defended = _fit(method="gaussian", defensive=0.01).predict(_data(5)[0])
    assert isinstance(defended, MixtureJoint)
    torch.testing.assert_close(defended.weights.cpu(), torch.tensor([0.99, 0.01]))


@pytest.mark.parametrize("bad", [-0.1, 0.5, 1.0])
def test_invalid_weights_are_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="defensive"):
        JointRegressor(defensive=bad)


def test_missing_targets_and_regions_still_work() -> None:
    x, y = _data()
    y = y.clone()
    y[torch.rand(y.shape, generator=torch.Generator().manual_seed(3)) < 0.15] = float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = JointRegressor(**FAST).fit(x, y)  # type: ignore[arg-type]
    xt, yt = _data(300, seed=4)
    mask = torch.rand(yt.shape, generator=torch.Generator().manual_seed(5)) > 0.2
    lp = model.predict(xt).log_prob(yt, mask)
    assert bool(torch.isfinite(lp).all())
    covered = model.region(xt, alpha=0.1).contains(yt).float().mean()
    assert 0.8 < float(covered) <= 1.0


def test_cross_fitting_defends_each_fold_model() -> None:
    model = _fit(cv=3)
    x, y = _data(200, seed=6)
    pred = model.predict(x)
    assert all(isinstance(model._fold_base(k, x[:5]), MixtureJoint) for k in range(3))
    assert bool(torch.isfinite(pred.log_prob(y)).all())
    covered = model.region(x, alpha=0.1).contains(y).float().mean()
    assert 0.8 < float(covered) <= 1.0


def test_robust_scale_falls_back_to_the_standard_deviation_on_repeated_values() -> None:
    y = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [5.0, 4.0]])
    observed = torch.ones_like(y, dtype=torch.bool)
    loc, scale = _robust_location_scale(y, observed)
    torch.testing.assert_close(loc, torch.tensor([1.0, 2.0]))
    # target 0: MAD 0 (four equal values) -> population std 1.6; target 1: MAD 1 -> 1.4826
    torch.testing.assert_close(scale, 3.0 * torch.tensor([1.6, 1.4826]))
    observed[0, 1] = False  # a missing entry is ignored
    _, scale_m = _robust_location_scale(y, observed)
    assert bool(torch.isfinite(scale_m).all()) and bool((scale_m > 0).all())
