"""``tree_map`` carries what a prediction carries.

A conformal output carries its calibrated level and set, and every post-hoc output the record of
the steps that made it. ``tree_map`` maps them as it maps the prediction: rows that are selected,
cast or concatenated keep their calibration. A calibrated interval also follows a change of
units and a choice of targets. torch's own pytree functions and the other operators drop them.
"""

from __future__ import annotations

import pytest
import torch
import torch.utils._pytree as pytree
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    ComposeTransform,
    Distribution,
    ExpTransform,
    Independent,
    LogNormal,
    MultivariateNormal,
    Normal,
    PowerTransform,
)

from torchregress.conformal import CQR, CTI, SplitConformal
from torchregress.distributions import (
    Histogram,
    censor,
    contains,
    interval,
    marginal,
    mixture,
    propagate,
    tree_map,
)
from torchregress.joint import JointConformal

ALPHA = 0.2
F64 = torch.float64
IDX = torch.tensor([0, 3, 4, 9])
CARRIED = ("_torchregress_set", "_torchregress_provenance")


def _rows(n: int, seed: int) -> tuple[Tensor, Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = 3 * torch.rand(n, generator=g, dtype=F64)
    return x, x + (0.2 + 0.5 * x) * torch.randn(n, generator=g, dtype=F64)


def _model(x: Tensor) -> Normal:
    return Normal(x, 0.3 + 0.1 * x)


X_CAL, Y_CAL = _rows(300, 0)
X_TEST, Y_TEST = _rows(40, 1)


def _close(got: tuple[Tensor, Tensor], want: tuple[Tensor, Tensor]) -> None:
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b)


def _twice(t: Tensor) -> Tensor:
    return torch.cat([t, t])


def test_the_level_follows_rows_casts_and_concatenation():
    out = SplitConformal(alpha=ALPHA).fit(_model(X_CAL), Y_CAL)(_model(X_TEST))
    lower, upper = interval(out)
    rows = tree_map(lambda t: t[IDX], out)
    _close(interval(rows), (lower[IDX], upper[IDX]))
    _close(interval(tree_map(lambda t: t.float(), out)), (lower.float(), upper.float()))
    _close(
        interval(tree_map(lambda a, b: torch.cat([a, b]), rows, rows)),
        (
            _twice(lower[IDX]),
            _twice(upper[IDX]),
        ),
    )
    # together they have no level
    other = SplitConformal(alpha=0.1).fit(_model(X_CAL), Y_CAL)(_model(X_TEST))
    with pytest.raises(TypeError, match="calibrated at different levels"):
        tree_map(lambda a, b: torch.cat([a, b]), out, other)
    # torch's own pytree functions drop it
    assert getattr(pytree.tree_map(lambda t: t[IDX], out), CARRIED[0], None) is None


def _cti() -> tuple[Distribution, Tensor]:
    return CTI(alpha=ALPHA).fit(_model(X_CAL), Y_CAL)(_model(X_TEST)), Y_TEST


def _histograms(x: Tensor) -> Histogram:
    edges = torch.linspace(-2.0, 6.0, 17, dtype=F64)
    return Histogram(edges, torch.softmax(-((edges[:-1] - x[:, None]) ** 2), -1))


def _bins() -> tuple[Distribution, Tensor]:
    return CTI(alpha=ALPHA).fit(_histograms(X_CAL), Y_CAL)(_histograms(X_TEST)), Y_TEST


LEVEL_SETS = {"density": _cti, "histogram": _bins}


@pytest.mark.parametrize("name", list(LEVEL_SETS))
def test_level_sets_follow_rows_casts_and_concatenation(name: str):
    out, y = LEVEL_SETS[name]()
    inside = contains(out, y)
    lower, upper = interval(out)
    rows = tree_map(lambda t: t[IDX], out)
    assert contains(rows, y[IDX]).equal(inside[IDX])
    _close(interval(rows), (lower[IDX], upper[IDX]))
    both = tree_map(lambda a, b: torch.cat([a, b]), rows, rows)
    assert contains(both, _twice(y[IDX])).equal(_twice(inside[IDX]))
    single = tree_map(lambda t: t.float() if t.is_floating_point() else t, out)
    assert contains(single, y.float()).shape == inside.shape
    _close(interval(single), (lower.float(), upper.float()))


def test_sets_that_cannot_follow_raise():
    cti, _ = _cti()
    with pytest.raises(TypeError, match="some of these predictions carry a calibrated set"):
        tree_map(lambda a, b: torch.cat([a, b]), cti, _model(X_TEST))

    def pair(x: Tensor) -> MultivariateNormal:
        cov = torch.tensor([[0.3, 0.1], [0.1, 0.3]], dtype=F64)
        return MultivariateNormal(torch.stack([x, x], -1), cov)

    cp = JointConformal(alpha=ALPHA).fit(pair(X_CAL), torch.stack([Y_CAL, Y_CAL], -1))
    with pytest.raises(TypeError, match="does not follow tree_map"):
        tree_map(lambda t: t[IDX], cp(pair(X_TEST)))


def test_mixtures_carry_nothing():
    cti, _ = _cti()
    assert all(hasattr(cti, name) for name in CARRIED)
    assert not any(hasattr(mixture([cti, cti]), name) for name in CARRIED)


# ── changes of units ──────────────────────────────────────────────────────────

UNITS = AffineTransform(5.0, 3.0)


def test_calibrated_intervals_follow_a_change_of_units():
    out = SplitConformal(alpha=ALPHA).fit(_model(X_CAL), Y_CAL)(_model(X_TEST))
    lower, upper = interval(out)
    _close(interval(propagate(UNITS, out)), (5 + 3 * lower, 5 + 3 * upper))
    assert contains(propagate(UNITS, out), 5 + 3 * Y_TEST).equal(contains(out, Y_TEST))
    per_row = AffineTransform(X_TEST, 2.0)  # one origin per row, for a law with a target axis
    column = tree_map(lambda t: t.unsqueeze(-1), out)
    _close(
        interval(propagate(per_row, column)),
        ((X_TEST + 2 * lower)[:, None], (X_TEST + 2 * upper)[:, None]),
    )
    both = ComposeTransform([UNITS, ExpTransform()])
    _close(interval(propagate(both, out)), ((5 + 3 * lower).exp(), (5 + 3 * upper).exp()))


def test_a_bound_outside_the_domain_becomes_infinite():
    narrow = LogNormal(_model(X_CAL).loc, 0.01), Y_CAL.exp()  # so all of them become wider by one q
    out = CQR(alpha=ALPHA).fit(*narrow)(LogNormal(_model(X_TEST).loc, 0.01))
    lower, upper = interval(out)
    assert bool((lower < 0).any()) and bool((upper > 0).all())
    logs = propagate(ExpTransform().inv, out)
    want = torch.where(lower > 0, lower.log(), -torch.inf)
    _close(interval(logs), (want, upper.log()))
    assert contains(logs, Y_TEST).equal(contains(out, Y_TEST.exp()))


def test_limits_cut_a_calibrated_interval():
    """The interval of a target that cannot be negative ends at zero, and covers as many rows."""
    pred, y = _model(X_CAL), Y_CAL.clamp_min(0.0)
    out = SplitConformal(alpha=ALPHA).fit(pred, y)(_model(X_TEST))
    lower, upper = interval(out)
    cut = censor(out, low=0.0, high=X_TEST + 1)
    _close(interval(cut), (lower.clamp_min(0.0), torch.minimum(upper, X_TEST + 1)))
    assert bool((lower < 0).any())
    assert contains(censor(out, low=0.0), y_test := Y_TEST.clamp_min(0.0)).equal(
        contains(out, y_test)
    )

    def pair(x: Tensor) -> Independent:
        return Independent(Normal(torch.stack([x, -x], -1), 0.3), 1)

    cp = SplitConformal(alpha=ALPHA).fit(pair(X_CAL), torch.stack([Y_CAL, -Y_CAL], -1))
    both = censor(cp(pair(X_TEST)), low=torch.tensor([0.0, -torch.inf], dtype=F64))
    lower, upper = interval(cp(pair(X_TEST)))
    _close(interval(both), (torch.stack([lower[:, 0].clamp_min(0.0), lower[:, 1]], -1), upper))
    assert contains(both, torch.stack([Y_TEST, -Y_TEST], -1)).shape == (40,)  # whole rows still
    more = censor(cp(pair(X_TEST)), low=torch.zeros(3, 1, 1, dtype=F64))  # three limits per row
    assert contains(more, torch.stack([Y_TEST, -Y_TEST], -1).expand(3, 40, 2)).shape == (3, 40)


def test_the_marginal_of_calibrated_targets_keeps_its_interval():
    def pair(x: Tensor) -> Independent:
        return Independent(Normal(torch.stack([x, -x], -1), 0.3), 1)

    cp = SplitConformal(alpha=ALPHA).fit(pair(X_CAL), torch.stack([Y_CAL, -Y_CAL], -1))
    out = cp(pair(X_TEST))
    lower, upper = interval(out)
    _close(interval(marginal(out, 1)), (lower[:, 1], upper[:, 1]))
    _close(interval(marginal(out, [1, 0])), (lower[:, [1, 0]], upper[:, [1, 0]]))


def test_a_set_that_cannot_follow_a_transform_raises():
    cti, _ = _cti()
    with pytest.raises(TypeError, match="transform the predictions first"):
        propagate(UNITS, cti)
    split = SplitConformal(alpha=ALPHA).fit(_model(X_CAL).loc.exp(), Y_CAL.exp())
    with pytest.raises(TypeError, match="transform the predictions first"):  # decreasing
        propagate(PowerTransform(-1.0), split(_model(X_TEST).loc.exp()))
