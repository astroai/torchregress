"""What every loss does with shapes, masks, weights, reductions and its distribution."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch.distributions import LowRankMultivariateNormal, Normal, StudentT

import torchregress.losses as losses
from tests.cases import LOSSES, Case, N
from torchregress.experimental import quantile, sls
from torchregress.losses import BaseLoss, DistributionLoss
from torchregress.metrics import nll

# Predictions and targets that are distributions; tests/losses/test_noisy_inputs.py.
DISTRIBUTIONS_ONLY = {"OrthogonalDistanceRegressionLoss"}
PUBLIC = {
    name: obj
    for module in (losses, quantile, sls)
    for name in module.__all__
    if inspect.isclass(obj := getattr(module, name)) and issubclass(obj, BaseLoss)
}


def _inputs(name: str) -> tuple[Case, Tensor, Tensor, dict[str, Any]]:
    torch.manual_seed(5)
    case = LOSSES[name]
    return case, case.y_pred(), case.target(), case.extra()


def _call(case: Case, *args: Any, reduction: str = "mean", **kwargs: Any) -> Tensor:
    torch.manual_seed(7)
    return case.make(reduction=reduction)(*args, **kwargs)


every = pytest.mark.parametrize("name", LOSSES)


def test_every_public_loss_has_a_case() -> None:
    covered = {name.split("-")[0] for name in LOSSES} | DISTRIBUTIONS_ONLY
    assert covered == set(PUBLIC) - {"BaseLoss", "DistributionLoss"}


@pytest.mark.parametrize("cls", PUBLIC.values(), ids=PUBLIC)
def test_signature_is_the_common_one(cls: type[BaseLoss]) -> None:
    params = list(inspect.signature(cls.forward).parameters.values())[1:]
    assert [p.name for p in params[:4]] == ["y_pred", "target", "mask", "weights"]
    assert params[2].default is None and params[3].default is None
    assert all(p.kind is p.KEYWORD_ONLY for p in params[4:])
    assert "reduction" in inspect.signature(cls.__init__).parameters
    assert cls.proper in (True, False, None)


@every
def test_reductions_are_the_weighted_mean_the_sum_and_the_values(name: str) -> None:
    case, y_pred, y, extra = _inputs(name)
    w = torch.rand(N) + 0.1
    each = _call(case, y_pred, y, reduction="none", **extra)
    assert each.shape == case.values and bool(each.isfinite().all())
    if name in ("SLSLoss", "GroupDROLoss", "CVaRLoss"):
        return  # not a mean of the values of the rows
    torch.testing.assert_close(_call(case, y_pred, y, **extra), each.mean())
    torch.testing.assert_close(_call(case, y_pred, y, reduction="sum", **extra), each.sum())
    if not case.plain and name != "FlowMatchingLoss":
        return  # weights also act inside the loss of a row
    wide = w.reshape((N,) + (1,) * (each.dim() - 1))
    weighted = _call(case, y_pred, y, weights=w, reduction="none", **extra)
    torch.testing.assert_close(weighted, wide * each)
    mean = _call(case, y_pred, y, weights=w, **extra)
    torch.testing.assert_close(mean, (wide * each).sum() / wide.expand_as(each).sum())


@every
def test_a_masked_row_is_a_missing_row(name: str) -> None:
    """NaN targets behind a mask change neither the value nor the gradient."""
    case, y_pred, y, extra = _inputs(name)
    keep = torch.arange(N) != 2
    bad = y.clone()
    bad[~keep] = 0 if not y.is_floating_point() else float("nan")
    y_pred.requires_grad_()
    got = _call(case, y_pred, bad, mask=keep, **extra)
    got.backward()
    assert bool(y_pred.grad.isfinite().all()) and not y_pred.grad[~keep].any()
    if name == "FlowMatchingLoss":  # draws noise per row
        return
    if "group" in extra:
        extra = {"group": extra["group"][keep]}
    torch.testing.assert_close(got.detach(), _call(case, y_pred.detach()[keep], y[keep], **extra))


@every
def test_nothing_to_learn_from_costs_nothing(name: str) -> None:
    """A batch of masked rows, and one without rows, as a semi-supervised step may have."""
    case, y_pred, y, extra = _inputs(name)
    empty = {k: v[:0] if v.dim() and len(v) == N else v for k, v in extra.items()}
    none = {"mask": torch.zeros(N, dtype=torch.bool)}
    for rows, target, more in ((y_pred, y, {**extra, **none}), (y_pred[:0], y[:0], empty)):
        rows = rows.clone().requires_grad_()
        for reduction in ("mean", "sum"):
            loss = _call(case, rows, target, reduction=reduction, **more)
            loss.backward()
            assert loss.item() == 0.0 and not rows.grad.any()
        each = _call(case, rows, target, reduction="none", **more)
        assert each.shape == (len(rows), *case.values[1:]) and not each.any()


@every
def test_a_missing_target_without_a_mask_shows(name: str) -> None:
    case, y_pred, y, extra = _inputs(name)
    y = y.float()
    y[2] = float("nan")
    if name == "CumulativeLinkLoss":  # NaN is no class
        with pytest.raises(ValueError, match="class indices"):
            _call(case, y_pred, y, **extra)
        return
    assert bool(_call(case, y_pred, y, **extra).isnan())
    each = _call(case, y_pred, y, reduction="none", **extra).isnan().reshape(N, -1)
    others = torch.arange(N) != 2
    assert bool(each[2].any()) and (name == "BalancedMSELoss" or not each[others].any())


@every
def test_dtypes(name: str) -> None:
    case, y_pred, y, extra = _inputs(name)
    double = {k: v.double() if v.is_floating_point() else v for k, v in extra.items()}
    y64 = y.double() if y.is_floating_point() else y
    torch.manual_seed(7)
    out = case.make().double()(y_pred.double(), y64, **double)
    assert out.dtype == torch.float64 and bool(out.isfinite())
    if name == "NeuralRatioLoss":  # its two inputs are both data
        return
    # The usual slip: targets from NumPy, in double precision, and a network in single.
    got, want = (_call(case, y_pred, t, **extra) for t in (y64, y))
    torch.testing.assert_close(got, want, check_dtype=False)


@every
def test_autocast_leaves_the_loss_in_single_precision(name: str) -> None:
    case, y_pred, y, extra = _inputs(name)
    half = y_pred.bfloat16()  # what a network returns there
    values = []
    for y_pred in (half, half.float()):
        torch.manual_seed(7)
        loss = case.make()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=y_pred is half):
            values.append(loss(y_pred, y, **extra))
    assert values[0].dtype == torch.float32 and torch.equal(*values)


@every
def test_a_wrong_width_names_the_loss_and_the_width(name: str) -> None:
    case, y_pred, y, extra = _inputs(name)
    loss = case.make()
    if loss.n_outputs is None:
        return
    assert y_pred.shape[-1] == loss.n_outputs
    with pytest.raises(ValueError, match=rf"{type(loss).__name__} needs {loss.n_outputs} outputs"):
        loss(torch.cat([y_pred, y_pred], -1), y, **extra)


@pytest.mark.parametrize("name", [n for n in LOSSES if hasattr(LOSSES[n].make(), "distribution")])
def test_the_distribution_of_the_output_is_what_the_loss_scores(name: str) -> None:
    case, y_pred, y, extra = _inputs(name)
    loss = case.make(reduction="none")
    if not isinstance(loss, DistributionLoss):
        assert loss.distribution(y_pred) is not None
        return
    dist = loss.distribution(y_pred)
    draws = dist.sample((3,))
    assert draws.shape[:2] == (3, N)
    if case.nll:
        want = nll(dist, y, reduction="none")
        torch.testing.assert_close(loss(y_pred, y), want.reshape(case.values))
    if case.nll and loss.accepts:
        torch.testing.assert_close(loss(dist, y), loss(y_pred, y))


@pytest.mark.parametrize("name", ["GaussianNLLLoss", "GaussianCRPSLoss", "BetaNLLLoss"])
def test_one_target_may_have_an_axis_or_not(name: str) -> None:
    loss, y_pred, y = PUBLIC[name](), torch.randn(N, 2), torch.randn(N)
    torch.testing.assert_close(loss(y_pred, y), loss(y_pred, y[:, None]))
    mask = torch.arange(N) < 5
    torch.testing.assert_close(loss(y_pred, y, mask=mask), loss(y_pred[:5], y[:5]))
    with pytest.raises(ValueError, match="shape"):
        loss(y_pred, torch.randn(N, 3))


def test_a_loss_refuses_a_distribution_it_does_not_score() -> None:
    with pytest.raises(TypeError, match="GaussianNLLLoss scores Normal .* got StudentT"):
        losses.GaussianNLLLoss()(StudentT(3.0, torch.zeros(4)), torch.zeros(4))
    with pytest.raises(TypeError, match="scores LowRankMultivariateNormal"):
        losses.LowRankGaussianLoss(2, 1)(Normal(torch.zeros(4), 1.0), torch.zeros(4))
    low_rank = LowRankMultivariateNormal(torch.zeros(4, 2), torch.ones(4, 2, 1), torch.ones(4, 2))
    y = torch.randn(4, 2)
    torch.testing.assert_close(losses.LowRankGaussianLoss(2, 1)(low_rank, y), nll(low_rank, y))


def test_the_point_losses_are_those_of_torch() -> None:
    y_pred, y = torch.randn(N, 3), torch.randn(N, 3)
    for ours, native, options in (
        (losses.WeightedMSELoss, nn.MSELoss, {}),
        (losses.WeightedL1Loss, nn.L1Loss, {}),
        (losses.WeightedHuberLoss, nn.HuberLoss, {"delta": 1.5}),
    ):
        for reduction in ("mean", "sum", "none"):
            got = ours(reduction=reduction, **options)(y_pred, y)
            torch.testing.assert_close(got, native(reduction=reduction, **options)(y_pred, y))


def test_an_unknown_reduction_is_refused_on_construction() -> None:
    with pytest.raises(ValueError, match="reduction must be"):
        losses.WeightedMSELoss(reduction="median")
