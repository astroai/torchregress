"""Losses for outliers, for the worst rows and for the worst group."""

from __future__ import annotations

import math

import pytest
import torch
from scipy import integrate

from torchregress.losses import (
    CVaRLoss,
    GaussianNLLLoss,
    GroupDROLoss,
    MultiQuantileLoss,
    MultivariateGaussianLoss,
    RobustLoss,
    TukeyBiweightLoss,
    WeightedHuberLoss,
    WeightedL1Loss,
    WeightedMSELoss,
)
from torchregress.losses.robust import barron_rho

F64 = torch.float64


def _rho(r: float, alpha: float) -> float:
    """The general robust loss of Barron (2019), eq. (8), at scale 1."""
    if alpha == 2:
        return r**2 / 2
    if alpha == 0:
        return math.log(r**2 / 2 + 1)
    b = abs(alpha - 2)
    return b / alpha * ((r**2 / b + 1) ** (alpha / 2) - 1)


@pytest.mark.parametrize("alpha", [2.0, 1.999, 1.0, 0.5, 0.005, 0.0, -0.005, -2.0, -8.0])
def test_general_robust_loss_is_the_published_family(alpha) -> None:
    r = torch.tensor([0.0, 0.3, -1.0, 5.0, 60.0], dtype=F64)
    want = torch.tensor([_rho(v / 0.5, alpha) for v in r.tolist()], dtype=F64)
    got = barron_rho(r, torch.tensor(alpha, dtype=F64), torch.tensor(0.5, dtype=F64))
    torch.testing.assert_close(got, want, rtol=5e-6, atol=1e-12)
    loss = RobustLoss(alpha, scale=0.5, reduction="none")
    torch.testing.assert_close(loss(r.float(), torch.zeros(5)), want.float(), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("alpha", [0.0, 2.0])
def test_general_robust_loss_has_gradients_where_the_formula_is_singular(alpha) -> None:
    r = torch.tensor([0.0, 0.5, 3.0], dtype=F64, requires_grad=True)
    a, c = (torch.tensor(v, dtype=F64, requires_grad=True) for v in (alpha, 1.3))
    barron_rho(r, a, c).sum().backward()
    h = 1e-3
    for t, up, down in (
        (a, barron_rho(r, a + h, c), barron_rho(r, a - h, c)),
        (c, barron_rho(r, a, c + h), barron_rho(r, a, c - h)),
    ):
        if t is c or alpha == 0.0:  # rho is not smooth in alpha at 2
            assert t.grad.item() == pytest.approx((up - down).sum().item() / (2 * h), rel=1e-3)
    assert r.grad.isfinite().all() and a.grad.isfinite()


@pytest.mark.parametrize("alpha, scale", [(0.3, 1.0), (1.0, 0.4), (1.9, 3.0)])
def test_adaptive_loss_is_a_normalised_likelihood(alpha, scale) -> None:
    loss = RobustLoss(alpha, scale, adaptive=True).double()

    def density(y: float) -> float:
        return math.exp(-loss(torch.zeros(1, dtype=F64), torch.tensor([y], dtype=F64)).item())

    mass = 2 * integrate.quad(density, 0, math.inf, limit=200)[0]
    assert mass == pytest.approx(1.0, abs=2e-3)


def test_adaptive_loss_learns_the_scale_of_the_noise() -> None:
    torch.manual_seed(0)
    r = 0.3 * torch.randn(4000)
    loss = RobustLoss(1.9, 1.0, adaptive=True)
    optimizer = torch.optim.Adam(loss.parameters(), lr=0.05)
    for _ in range(200):
        optimizer.zero_grad()
        loss(torch.zeros(4000), r).backward()
        optimizer.step()
    assert loss.scale.item() == pytest.approx(0.3, rel=0.05) and loss.alpha.item() > 1.9
    with pytest.raises(ValueError, match="alpha must be finite"):
        RobustLoss(2.0, adaptive=True)


def test_tukey_and_huber_are_the_textbook_formulas() -> None:
    r = torch.tensor([0.5, 2.0, 100.0])
    c = 4.685
    tukey = [c**2 / 6 * (1 - (1 - (v / c) ** 2) ** 3) if v < c else c**2 / 6 for v in r.tolist()]
    torch.testing.assert_close(TukeyBiweightLoss(reduction="none")(r, 0 * r), torch.tensor(tukey))
    small = torch.tensor([1e-4])  # the square of the residual, not a difference of ones
    torch.testing.assert_close(
        TukeyBiweightLoss(reduction="none")(small, 0 * small), small**2 / 2, rtol=1e-6, atol=0
    )
    torch.testing.assert_close(
        WeightedHuberLoss(1.0, reduction="none")(r, 0 * r), torch.tensor([0.125, 1.5, 99.5])
    )


# --- the worst rows ---------------------------------------------------------------------------


def _cvar(values: torch.Tensor, w: torch.Tensor, alpha: float) -> float:
    """min over t of t + sum w (l - t)+ / (alpha sum w); a minimum lies at a value."""
    each = [t + (w * (values - t).clamp_min(0)).sum() / (alpha * w.sum()) for t in values]
    return min(each).item()


@pytest.mark.parametrize("alpha", [0.05, 0.25, 0.37, 1.0])
def test_cvar_is_its_variational_formula(alpha) -> None:
    torch.manual_seed(0)
    y_pred, y, w = torch.randn(16).double(), torch.randn(16).double(), torch.rand(16).double()
    each = (y_pred - y).square()
    assert CVaRLoss(alpha)(y_pred, y).item() == pytest.approx(_cvar(each, torch.ones(16), alpha))
    for unit in (1, 1e-30):  # the units of the weights do not matter
        got = CVaRLoss(alpha)(y_pred, y, weights=unit * w)
        assert got.item() == pytest.approx(_cvar(each, w, alpha))


def test_cvar_ranks_rows_by_the_mean_over_their_observed_targets() -> None:
    r = torch.tensor([[1.0, 1.0], [5.0, 0.0], [2.0, float("nan")]])
    mask = r.isfinite()
    loss = CVaRLoss(1 / 3, WeightedL1Loss())
    assert loss(torch.zeros(3, 2), r, mask=mask) == 2.5
    rows = CVaRLoss(1 / 3, WeightedL1Loss(), "none")(torch.zeros(3, 2), r, mask=mask)
    torch.testing.assert_close(rows, torch.tensor([1.0, 2.5, 2.0]))


@pytest.mark.parametrize(
    "base, width", [(GaussianNLLLoss(), 2), (MultiQuantileLoss([0.1, 0.9]), 2)]
)
def test_cvar_and_group_dro_take_any_loss(base, width) -> None:
    y_pred, y = torch.randn(10, width, requires_grad=True), torch.randn(10)
    CVaRLoss(0.5, base)(y_pred, y).backward()
    assert y_pred.grad.abs().sum() > 0 and base.reduction == "mean"
    group = torch.arange(10) % 2
    assert GroupDROLoss(2, base_loss=base)(y_pred, y, group=group).isfinite()


def test_a_row_with_some_targets_missing_counts_under_a_joint_loss() -> None:
    """The joint loss integrates the missing targets out; the row keeps its weight, the mean over
    its observed targets, and a weight behind the mask may be NaN."""
    joint = MultivariateGaussianLoss(2, reduction="none")
    y_pred, y = torch.randn(6, joint.n_outputs), torch.randn(6, 2)
    mask = torch.tensor([[1, 1], [1, 0], [0, 1], [0, 0], [1, 1], [1, 0]], dtype=torch.bool)
    each, group = joint(y_pred, y, mask=mask), torch.zeros(6, dtype=torch.long)
    some = mask.any(1)
    for loss, extra in (
        (CVaRLoss(1.0, joint), {}),
        (GroupDROLoss(1, base_loss=joint), {"group": group}),
    ):
        torch.testing.assert_close(loss(y_pred, y, mask=mask, **extra), each[some].mean())
        w = torch.where(mask, torch.rand(6, 2), torch.nan)
        rows = w.nanmean(1).nan_to_num(0.0)
        want = (rows * each).sum() / rows.sum()
        torch.testing.assert_close(loss(y_pred, y, mask=mask, weights=w, **extra), want)
        joint.reduction = "mean"
        torch.testing.assert_close(joint(y_pred, y, mask=mask, weights=w), want)
        joint.reduction = "none"


@pytest.mark.parametrize("alpha", [0.0, 1.1, -0.1])
def test_cvar_fraction_is_checked(alpha) -> None:
    with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\]"):
        CVaRLoss(alpha)


# --- the worst group --------------------------------------------------------------------------


def test_group_dro_is_the_exponentiated_gradient_step() -> None:
    torch.manual_seed(0)
    loss = GroupDROLoss(3, step_size=0.3)
    q = torch.full((3,), 1 / 3)
    for _ in range(4):
        y_pred, y, w = torch.randn(12), torch.randn(12), torch.rand(12)
        group = torch.arange(12) % 2  # the third group is never there
        each = (y_pred - y).square()
        mean = torch.tensor(
            [(w * each)[group == g].sum() / w[group == g].sum().clamp_min(1e-9) for g in range(3)]
        )
        q = q * (0.3 * mean).exp()
        q = q / q.sum()
        torch.testing.assert_close(loss(y_pred, y, weights=w, group=group), (q * mean).sum())
        torch.testing.assert_close(loss.group_weights, q)


def test_group_dro_keeps_its_weights_in_eval_mode_and_in_the_state_dict() -> None:
    y_pred, y, group = (
        torch.zeros(4),
        torch.tensor([0.0, 0.0, 2.0, 2.0]),
        torch.tensor([0, 0, 1, 1]),
    )
    loss = GroupDROLoss(2, step_size=0.5)
    loss(y_pred, y, group=group)
    before = loss.group_weights.clone()
    loss.eval()(y_pred, y, group=group)
    torch.testing.assert_close(loss.group_weights, before)
    copy = GroupDROLoss(2)
    copy.load_state_dict(loss.state_dict())
    torch.testing.assert_close(copy.group_weights, before)
    assert before[1] > 0.7


def test_group_dro_ignores_the_group_of_a_masked_row() -> None:
    y, group = torch.tensor([1.0, float("nan"), 2.0]), torch.tensor([0, 99, 1])
    a = GroupDROLoss(2)(torch.zeros(3), y, mask=y.isfinite(), group=group)
    b = GroupDROLoss(2)(torch.zeros(2), y[[0, 2]], group=torch.tensor([0, 1]))
    torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="one integer per row"):
        GroupDROLoss(2)(torch.zeros(3), torch.zeros(3), group=torch.zeros(3))


def test_group_dro_trades_the_average_for_the_worst_group() -> None:
    """Two groups with opposite slopes of different size: one common intercept to choose."""
    torch.manual_seed(1)
    y = torch.cat([torch.full((90,), 0.0), torch.full((10,), 4.0)]) + 0.1 * torch.randn(100)
    group = (torch.arange(100) >= 90).long()
    worst = {}
    for name, loss in (("mean", WeightedMSELoss()), ("dro", GroupDROLoss(2, step_size=0.05))):
        b = torch.zeros((), requires_grad=True)
        optimizer = torch.optim.SGD([b], lr=0.05)
        for _ in range(600):
            optimizer.zero_grad()
            extra = {"group": group} if name == "dro" else {}
            loss(b.expand(100), y, **extra).backward()
            optimizer.step()
        each = (b.detach() - y).square()
        worst[name] = max(each[group == g].mean().item() for g in (0, 1))
    assert worst["dro"] < 5.0 < 11.0 < worst["mean"]  # 2^2 against 3.6^2
