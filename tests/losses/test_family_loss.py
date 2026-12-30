"""``DistributionNLLLoss``: how the raw outputs of a network become parameters."""

from __future__ import annotations

from functools import partial

import pytest
import torch
from torch.distributions import MultivariateNormal, Normal, StudentT, Uniform

from torchregress.distributions import GEV, JohnsonSU, SinhArcsinh, SkewT, interval
from torchregress.losses import DistributionNLLLoss
from torchregress.metrics import crps

RAW = torch.tensor([-1e3, -50.0, -5.0, 0.0, 5.0, 50.0])


@pytest.mark.parametrize("family", [StudentT, SkewT, GEV])
def test_every_output_of_a_network_gives_a_mean_and_a_variance(family: type) -> None:
    loss = DistributionNLLLoss(family)
    raw = torch.zeros(len(RAW), loss.n_outputs)
    raw[:, list(family.arg_constraints).index("shape" if family is GEV else "df")] = RAW
    pred = loss.distribution(raw)
    assert pred.mean.isfinite().all() and pred.variance.isfinite().all()
    assert crps(pred, torch.full_like(RAW, 3.0), reduction="none").isfinite().all()


@pytest.mark.parametrize("family", [JohnsonSU, SinhArcsinh])
def test_no_output_of_a_network_gives_an_absurd_interval(family: type) -> None:
    loss = DistributionNLLLoss(family)
    shapes = torch.cartesian_prod(RAW, RAW)
    raw = torch.cat([torch.zeros(len(shapes), 2), shapes], -1).requires_grad_()
    pred = loss.distribution(raw)
    low, high = interval(pred, alpha=0.1)
    assert (high - low).max() < 1e3 * float(pred.scale[0].detach())
    assert pred.mean.isfinite().all() and pred.variance.isfinite().all()
    loss(raw, torch.zeros(len(shapes))).backward()
    assert raw.grad is not None and raw.grad.isfinite().all()


def test_a_skewed_family_starts_symmetric_and_any_shape_can_be_fixed() -> None:
    johnson = DistributionNLLLoss(JohnsonSU).distribution(torch.zeros(1, 4))
    assert float(johnson.gamma) == 0
    sinh = DistributionNLLLoss(SinhArcsinh).distribution(torch.zeros(1, 4))
    assert float(sinh.skewness) == 0 and float(sinh.tailweight) == pytest.approx(1.0)
    fixed = DistributionNLLLoss(partial(JohnsonSU, delta=0.25))
    assert fixed.columns == ("loc", "scale", "gamma")
    law = fixed.distribution(torch.tensor([[0.0, 0.0, 1e3]]))
    assert float(law.delta) == 0.25 and float(law.gamma) == pytest.approx(0.75)


def test_a_network_starts_with_moderate_tails_and_a_fixed_tail_is_free() -> None:
    assert float(DistributionNLLLoss(StudentT).distribution(torch.zeros(1, 3)).df) == pytest.approx(
        7.0, abs=0.01
    )
    fixed = DistributionNLLLoss(partial(StudentT, df=1.5))
    assert fixed.n_outputs == 2
    assert float(fixed.distribution(torch.zeros(1, 2)).df) == 1.5


def test_what_is_not_a_family_is_named() -> None:
    for slip in ("normal", Normal(0.0, 1.0), torch.nn.Linear):
        with pytest.raises(TypeError, match="family must be a distribution class"):
            DistributionNLLLoss(slip)
    with pytest.raises(TypeError, match="does not list its parameters"):
        DistributionNLLLoss(Uniform)
    with pytest.raises(TypeError, match="MultivariateNormal has vector parameters"):
        DistributionNLLLoss(MultivariateNormal)
