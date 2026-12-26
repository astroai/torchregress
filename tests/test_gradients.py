"""Gradients of every loss, operator, metric, joint prediction and post-hoc step: equal to finite
differences, and finite wherever a target lies."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest
import torch
import torch.utils._pytree as pytree
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Distribution,
    Independent,
    Laplace,
    LowRankMultivariateNormal,
    MultivariateNormal,
    Normal,
    StudentT,
)

import torchregress.metrics as metrics
from tests.cases import CALIBRATION, LOC, LOSSES, METRICS, NEW, OPERATORS, STEPS, Y, loss_call
from tests.test_units import LAWS, LEVELS, REFUSED, SCALE, TARGETS, Z
from tests.test_units import LOC as MEANS
from tests.test_units import STEPS as POST_HOC
from tests.test_units import Y as TRUTH
from torchregress.distributions import (
    FlowDistribution,
    QuantileDistribution,
    StudentTMixture,
    cdf,
    censor,
    condition,
    convolve,
    mixture,
    propagate,
    truncate,
)
from torchregress.joint import (
    JointPredictive,
    LatentRecalibrator,
    ScaleRecalibrator,
    SklarJoint,
    as_joint,
)
from torchregress.joint.predictive import rescale
from torchregress.models import create_flow_model

# Their gradient is not that of their value, on purpose.
SURROGATES = {
    "BalancedMSELoss": "holds the noise of the batch fixed",
    "BetaNLLLoss": "weights a row by its variance",
    "FaithfulGaussianLoss": "trains the mean as the squared error does",
    "GroupDROLoss": "holds the weights of the groups fixed",
    "RankSimLoss": "has steps, and takes a slope from a second ranking",
    "SLSLoss": "holds the quantiles fixed that select the draws",
}
# At a corner of the function for these inputs.
CORNERS = {"nmad", "hpd_level[histogram]"}


@pytest.fixture(autouse=True)
def _no_argument_checks() -> Iterator[None]:
    before = Distribution._validate_args
    Distribution.set_default_validate_args(False)
    yield
    Distribution.set_default_validate_args(before)


def _total(out: Any) -> Tensor:
    """The sum of all finite numbers of an output, each with a weight of its own."""
    parts = [t for t in pytree.tree_leaves(out) if isinstance(t, Tensor) and t.is_floating_point()]
    gen = torch.Generator().manual_seed(3)
    weights = [torch.rand(t.shape, generator=gen, dtype=torch.float64) + 0.5 for t in parts]
    sums = [
        torch.where(t.isfinite(), w * t, 0.0).sum() for t, w in zip(parts, weights, strict=True)
    ]
    return torch.stack(sums).sum() if sums else torch.zeros(())


def _check(
    fn: Callable[..., Any], args: Sequence[Tensor], exact: bool = True, rtol: float = 1e-4
) -> None:
    """The slope along a random direction is that of central differences."""

    def value(*args: Tensor) -> Tensor:
        torch.manual_seed(7)
        return _total(fn(*args))

    inputs = [a.detach().clone().requires_grad_() for a in args]
    with torch.autograd.set_detect_anomaly(True):  # raises where a slope is NaN on the way
        total = value(*inputs)
        if not total.requires_grad:
            return
        slopes = torch.autograd.grad(total, inputs, allow_unused=True)
    slopes = [torch.zeros_like(a) if s is None else s for a, s in zip(args, slopes, strict=True)]
    assert all(bool(s.isfinite().all()) for s in slopes)
    if not exact:
        return
    gen = torch.Generator().manual_seed(4)
    ways = [torch.randn(a.shape, generator=gen, dtype=a.dtype) for a in args]
    got = sum((s * w).sum() for s, w in zip(slopes, ways, strict=True))
    step = 1e-5
    with torch.no_grad():
        near, far = (
            value(*(a + k * step * w for a, w in zip(args, ways, strict=True)))
            - value(*(a - k * step * w for a, w in zip(args, ways, strict=True)))
            for k in (1, 2)
        )
    torch.testing.assert_close(got, (8 * near - far) / (12 * step), rtol=rtol, atol=1e-7)


@pytest.mark.parametrize("name", LOSSES)
def test_losses(name: str) -> None:
    loss, (y_pred, target), kwargs = loss_call(name)

    def run(y_pred: Tensor, weights: Tensor, y: Tensor = target) -> Tensor:
        return copy.deepcopy(loss)(y_pred, y, **kwargs | {"weights": weights})

    args = [y_pred, kwargs["weights"]] + [target] * target.is_floating_point()
    _check(run, args, exact=name not in SURROGATES)


@pytest.mark.parametrize("name", OPERATORS)
def test_operators(name: str) -> None:
    _check(OPERATORS[name], (LOC, Y))


@pytest.mark.parametrize("name", METRICS)
def test_metrics(name: str) -> None:
    _check(METRICS[name], (LOC, Y), exact=name not in CORNERS)


@pytest.mark.parametrize("name", STEPS)
def test_post_hoc_steps(name: str) -> None:
    fitted = STEPS[name].fit(*CALIBRATION)
    _check(lambda x, y: STEPS[name].call(fitted, x, y), NEW)


# ------------------------------------------------------------------------ joint predictions

_NOISE = torch.Generator().manual_seed(5)
M, E = (torch.randn(4, 3, generator=_NOISE, dtype=torch.float64) for _ in range(2))
R = torch.randn(4, 3, 3, generator=_NOISE, dtype=torch.float64).tril(-1) * 0.4 + 0.7 * torch.eye(3)
SEEN = torch.tensor([[1, 1, 1], [0, 1, 1], [1, 0, 1], [0, 1, 0]], dtype=torch.bool)


def _copula(marginals: Distribution, r: Tensor) -> SklarJoint:
    root = r / r.norm(dim=-1, keepdim=True)
    return SklarJoint(marginals, MultivariateNormal(torch.zeros_like(M), scale_tril=root))


def _flow(m: Tensor) -> FlowDistribution:
    torch.manual_seed(3)
    return FlowDistribution(create_flow_model(3, 3, n_transforms=1).double(), m)


# From a mean [n, d] and a square root [n, d, d].
JOINTS: dict[str, Callable[[Tensor, Tensor], Distribution]] = {
    "Gaussian": lambda m, r: MultivariateNormal(m, scale_tril=r),
    "low rank": lambda m, r: LowRankMultivariateNormal(m, r[..., :1], 0.3 + m.square()),
    "independent": lambda m, r: Independent(Laplace(m, r.diagonal(dim1=-2, dim2=-1)), 1),
    "Student-t mixture": lambda m, r: StudentTMixture(
        m[:, :2], torch.stack([m, m + 1], 1), scale_tril=torch.stack([r, 2 * r], 1)
    ),
    "mixture": lambda m, r: mixture(
        [MultivariateNormal(m, scale_tril=r), Independent(Laplace(-m, 1.0), 1)],
        m[:, :2].softmax(-1),
    ),
    "flow": lambda m, r: _flow(m),
    "flow, other units": lambda m, r: propagate(AffineTransform(m, 1 + m.square()), _flow(-m)),
    "copula": lambda m, r: _copula(StudentT(5.0, m, r.diagonal(dim1=-2, dim2=-1)), r),
    "copula, other units": lambda m, r: rescale(
        _copula(QuantileDistribution(LEVELS, m[..., None] + LEVELS.logit()), r), m[0], m[1].exp()
    ),
}
# Of a prediction, the targets, and the same step fitted on other rows.
FUNCTIONS: dict[str, Callable[[JointPredictive, Tensor], Any]] = {
    "log_prob": lambda d, y: d.log_prob(y),
    "log_prob[mask]": lambda d, y: d.log_prob(torch.where(SEEN, y, math.nan), SEEN),
    "to_latent": lambda d, y: d.to_latent(y),
    "from_latent": lambda d, y: d.from_latent(y),
    "marginal": lambda d, y: d.marginal([0, 2]).log_prob(y[:, :2]),
    "condition": lambda d, y: condition(d, [1], y[:, [1]]).log_prob(y[:, [0, 2]]),
    "covariance_matrix": lambda d, y: d.covariance_matrix,
    "center": lambda d, y: d.center,
    "rsample": lambda d, y: d.rsample((5,)),
}


@pytest.mark.parametrize("law", JOINTS)
@pytest.mark.parametrize("name", [*FUNCTIONS, "ScaleRecalibrator", "LatentRecalibrator"])
def test_joint_predictions(name: str, law: str) -> None:
    step: Any = {"ScaleRecalibrator": ScaleRecalibrator, "LatentRecalibrator": LatentRecalibrator}
    try:
        after = step[name]().fit(JOINTS[law](M + 0.1, R), M - E) if name in step else as_joint
        score = FUNCTIONS.get(name, FUNCTIONS["log_prob"])
        rtol = 1e-3 if name == "covariance_matrix" else 1e-4  # draws of a flow cross its knots
        _check(
            lambda m, r, y: score(as_joint(after(JOINTS[law](m, r))), y), (M, R, M + E), rtol=rtol
        )
    except (NotImplementedError, ValueError) as error:
        assert law != "Gaussian", error


# ------------------------------------------------------------------ wherever a target lies

# Outside the support, at a limit or an edge, and far from all of the mass.
PLACES = torch.tensor(
    [-1e6, -30.0, -5.0, -1.0, -0.5, 0.0, 1.2, 6.0, 30.0, 1e6], dtype=torch.float64
)
ROWS = len(PLACES)
UNIT = torch.ones((), dtype=torch.float64)
OTHER = Normal(torch.zeros(ROWS, dtype=torch.float64), 0.3 * UNIT)
AFTER: dict[str, Callable[[Any], Any]] = {
    "plain": lambda d: d,
    "mirror": lambda d: propagate(AffineTransform(0.0 * UNIT, -UNIT), d),
    "truncate": lambda d: truncate(d, high=1.2),
    "censor": lambda d: censor(d, low=-1.0, high=1.2),
    "mixture": lambda d: mixture([d, OTHER]),
    "noise": lambda d: convolve(d, OTHER),
}
SCORES: dict[str, Callable[[Distribution, Tensor], Tensor]] = {
    "nll": lambda d, y: metrics.nll(d, y, reduction="none"),
    "crps": lambda d, y: metrics.crps(d, y, reduction="none"),
    "cdf": cdf,
}


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("name", [*AFTER, *POST_HOC])
def test_scores_have_a_slope_everywhere(name: str, law: str) -> None:
    if (name, law) in REFUSED or (name, law) == ("noise", "limited"):
        pytest.skip(f"{name} has no use for {law}")
    make = LAWS[law]
    after = AFTER.get(name)
    if after is None:
        step, y = POST_HOC[name](), TARGETS.get(law, torch.clone)(TRUTH)
        source = make(UNIT, MEANS, SCALE, Z, LEVELS)
        if name == "LabelShift":
            step.fit(source, make(UNIT, 0.8 * MEANS + 0.3, SCALE, Z, LEVELS))
        else:
            step.fit(source, y, *([y] if name == "BinnedPITCalibrator" else []))
        after = step if name != "BinnedPITCalibrator" else lambda d: step(d, TRUTH[:ROWS])
    for score, fn in SCORES.items():
        args = [t[:ROWS].clone().requires_grad_() for t in (MEANS, SCALE, Z)]
        y = PLACES.clone().requires_grad_()
        try:
            out = fn(after(make(UNIT, *args, LEVELS)), y)
        except NotImplementedError:  # no density, or a set instead of a distribution
            continue
        assert not out.isnan().any() and (score == "nll" or out.isfinite().all()), score
        if not out.requires_grad:  # the CDF of draws has steps
            continue
        slopes = torch.autograd.grad(out.sum(), (*args, y), allow_unused=True)
        assert all(s is None or bool(s.isfinite().all()) for s in slopes), score


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("name", AFTER)
def test_no_value_lies_beyond_infinity(name: str, law: str) -> None:
    if (name, law) == ("noise", "limited"):
        pytest.skip("a limited prediction takes no noise")
    d = AFTER[name](LAWS[law](UNIT, *(t[:ROWS] for t in (MEANS, SCALE, Z)), LEVELS))
    for end, level in ((-math.inf, 0.0), (math.inf, 1.0)):
        torch.testing.assert_close(cdf(d, end * UNIT).expand(ROWS), level * torch.ones_like(PLACES))
