"""One small case for each loss, operator, metric and post-hoc step.

The tests of the loss conventions, of ``torch.compile`` and of the accelerators all run these
tables, so a new object needs one entry here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Binomial,
    Categorical,
    ComposeTransform,
    Distribution,
    ExpTransform,
    Gamma,
    Gumbel,
    Laplace,
    LogNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
    Poisson,
    StudentT,
)

import torchregress.losses as losses
import torchregress.metrics as metrics
from torchregress.calibration import (
    BinnedPITCalibrator,
    DirichletCalibrator,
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
    condition,
    contains,
    convolve,
    interval,
    marginal,
    mixture,
    propagate,
    tree_map,
    truncate,
)
from torchregress.ensemble import stacking_weights
from torchregress.experimental.quantile import AdaptiveQuantileLoss
from torchregress.experimental.sls import SLSLoss
from torchregress.joint import JointConformal, ScaleRecalibrator
from torchregress.losses import BaseLoss
from torchregress.models import FlowMatchingMLP, RatioClassifier, create_flow_model
from torchregress.test_time import LabelShift

# ---------------------------------------------------------------------------------- losses

N, D = 8, 2
EDGES = torch.linspace(-3.0, 3.0, 9)


def _real(*shape: int) -> Callable[[], Tensor]:
    return lambda: 0.7 * torch.randn(*shape)


def _positive(*shape: int) -> Callable[[], Tensor]:
    return lambda: torch.rand(*shape) * 3 + 0.2


@dataclass
class Case:
    """A loss, its inputs, and what sets it apart."""

    make: Callable[..., BaseLoss]
    y_pred: Callable[[], Tensor]
    target: Callable[[], Tensor]
    extra: Callable[[], dict[str, Any]] = field(default=lambda: {})
    values: tuple[int, ...] = (N,)  # shape of reduction="none"
    plain: bool = True  # the mean is that of the rows' own losses
    nll: bool = False  # the loss is -log p of its distribution


def _flow(**kwargs: Any) -> BaseLoss:
    torch.manual_seed(1)
    return losses.NormalizingFlowLoss(create_flow_model(D, 3, n_transforms=1), **kwargs)


def _matching(**kwargs: Any) -> BaseLoss:
    torch.manual_seed(1)
    return losses.FlowMatchingLoss(FlowMatchingMLP(D, 3, hidden_dim=8, n_blocks=1), D, **kwargs)


def _ratio(**kwargs: Any) -> BaseLoss:
    torch.manual_seed(1)
    return losses.NeuralRatioLoss(RatioClassifier(3, D, hidden_dim=8, n_blocks=1), **kwargs)


def _sls(**kwargs: Any) -> BaseLoss:
    torch.manual_seed(1)
    loss = SLSLoss(D, 3, hidden_dim=8, n_transforms=2, warmup_steps=0, **kwargs)
    return loss.eval()


def _mdn(cov: str, **fixed: Any) -> Case:
    make = partial(losses.MixtureDensityLoss, 3, D, cov, **fixed)
    return Case(make, _real(N, make().n_outputs), _real(N, D), nll=True)


VALUE = (N, D)
LOSSES: dict[str, Case] = {
    "WeightedMSELoss": Case(losses.WeightedMSELoss, _real(*VALUE), _real(*VALUE), values=VALUE),
    "WeightedL1Loss": Case(losses.WeightedL1Loss, _real(*VALUE), _real(*VALUE), values=VALUE),
    "WeightedHuberLoss": Case(
        partial(losses.WeightedHuberLoss, 0.5), _real(*VALUE), _real(*VALUE), values=VALUE
    ),
    "RobustLoss": Case(losses.RobustLoss, _real(*VALUE), _real(*VALUE), values=VALUE),
    "TukeyBiweightLoss": Case(losses.TukeyBiweightLoss, _real(*VALUE), _real(*VALUE), values=VALUE),
    "TweedieLoss": Case(losses.TweedieLoss, _real(*VALUE), _positive(*VALUE), values=VALUE),
    "PoissonGaussianLoss": Case(
        losses.PoissonGaussianLoss, _positive(*VALUE), _positive(*VALUE), values=VALUE, nll=True
    ),
    "CVaRLoss": Case(partial(losses.CVaRLoss, 0.4), _real(*VALUE), _real(*VALUE), plain=False),
    "BalancedMSELoss": Case(losses.BalancedMSELoss, _real(N, D), _real(N, D), plain=False),
    "GroupDROLoss": Case(
        partial(losses.GroupDROLoss, 2),
        _real(N),
        _real(N),
        lambda: {"group": torch.arange(N) % 2},
        plain=False,
    ),
    "MultiQuantileLoss": Case(
        partial(losses.MultiQuantileLoss, [0.1, 0.5, 0.9]),
        _real(N, D, 3),
        _real(N, D),
        values=(N, D),
    ),
    "MultiExpectileLoss": Case(
        partial(losses.MultiExpectileLoss, [0.1, 0.5, 0.9]),
        _real(N, D, 3),
        _real(N, D),
        values=(N, D),
    ),
    "AdaptiveQuantileLoss": Case(partial(AdaptiveQuantileLoss, 5), _real(N, 6), _real(N)),
    "DistributionNLLLoss": Case(
        partial(losses.DistributionNLLLoss, Gamma), _real(N, 2), _positive(N), nll=True
    ),
    "DistributionNLLLoss-t": Case(
        partial(losses.DistributionNLLLoss, partial(StudentT, df=4.0)),
        _real(N, 2),
        _real(N),
        nll=True,
    ),
    "GaussianNLLLoss": Case(
        losses.GaussianNLLLoss, _real(N, 2 * D), _real(N, D), values=(N, D), nll=True
    ),
    "BetaNLLLoss": Case(losses.BetaNLLLoss, _real(N, 2 * D), _real(N, D), values=(N, D)),
    "GaussianCRPSLoss": Case(losses.GaussianCRPSLoss, _real(N, 2 * D), _real(N, D), values=(N, D)),
    "FaithfulGaussianLoss": Case(
        losses.FaithfulGaussianLoss, _real(N, 2 * D), _real(N, D), values=(N, D)
    ),
    "MultivariateGaussianLoss": Case(
        partial(losses.MultivariateGaussianLoss, D), _real(N, 5), _real(N, D), nll=True
    ),
    "LowRankGaussianLoss": Case(
        partial(losses.LowRankGaussianLoss, D, 1), _real(N, 6), _real(N, D), nll=True
    ),
    "EvidentialRegressionLoss": Case(
        losses.EvidentialRegressionLoss, _real(N, 4 * D), _real(N, D), values=(N, D)
    ),
    "MixtureDensityLoss": _mdn("diagonal"),
    "MixtureDensityLoss-full": _mdn("full"),
    "MixtureDensityLoss-t": _mdn("diagonal", df=4.0),
    "BinnedDensityLoss": Case(partial(losses.BinnedDensityLoss, EDGES), _real(N, 8), _real(N)),
    "CumulativeLinkLoss": Case(
        losses.CumulativeLinkLoss,
        lambda: _real(N, 3)().sort(-1, descending=True).values,
        lambda: torch.randint(4, (N,)),
    ),
    "DiscreteWasserstein1Loss": Case(
        partial(losses.DiscreteWasserstein1Loss, EDGES, from_logits=True), _real(N, 8), _real(N)
    ),
    "GaussianCopulaSplineLoss": Case(
        partial(losses.GaussianCopulaSplineLoss, D, bins=4), _real(N, 27), _real(N, D), nll=True
    ),
    "NormalizingFlowLoss": Case(_flow, _real(N, 3), _real(N, D), nll=True),
    "FlowMatchingLoss": Case(_matching, _real(N, 3), _real(N, D), plain=False),
    "NeuralRatioLoss": Case(
        _ratio, _real(N, 3), _real(N, D), lambda: {"negatives": torch.randn(1, 4, 3)}
    ),
    "SLSLoss": Case(_sls, _real(N, 3), _real(N, D), plain=False),
    "RankNContrastLoss": Case(losses.RankNContrastLoss, _real(N, 4), _real(N), plain=False),
    "RankSimLoss": Case(losses.RankSimLoss, _real(N, 4), _real(N), plain=False),
}


def loss_call(name: str) -> tuple[BaseLoss, tuple[Tensor, Tensor], dict[str, Any]]:
    """The loss ``name`` in double precision with a mask and weights: ``(loss, args, kwargs)``."""
    torch.manual_seed(5)
    case = LOSSES[name]
    double = partial(map_floats, torch.Tensor.double)
    args = double((case.y_pred(), case.target()))
    kwargs = double(case.extra())
    kwargs |= {"mask": torch.arange(N) != 2, "weights": torch.linspace(0.5, 1.5, N).double()}
    return case.make().double(), args, kwargs


def map_floats(fn: Callable[[Tensor], Tensor], obj: Any) -> Any:
    """``fn`` applied to the floating tensors of nested tuples, lists and dicts."""
    if isinstance(obj, Tensor):
        return fn(obj) if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: map_floats(fn, v) for k, v in obj.items()}
    if isinstance(obj, tuple | list):
        return type(obj)(map_floats(fn, v) for v in obj)
    return obj


# ------------------------------------------------------------- operators on distributions

LOC = torch.linspace(-0.5, 1.0, N, dtype=torch.float64)
Y = torch.linspace(-1.47, 2.03, N, dtype=torch.float64)
UNITS = AffineTransform(0.2, 1.5)
LOG1P = ComposeTransform([AffineTransform(1.0, 1.0), ExpTransform().inv])


def _plane(t: Tensor) -> MultivariateNormal:
    cov = torch.eye(2, dtype=t.dtype, device=t.device) + 0.3
    return MultivariateNormal(torch.stack([t, 0.5 * t], -1), cov, validate_args=False)  # no rows


def _two_bumps(t: Tensor) -> MixtureSameFamily:
    equal = Categorical(torch.ones_like(t)[:, None].expand(-1, 2))
    return MixtureSameFamily(equal, Normal(torch.stack([t, t + 1.0], -1), 1.0))


def _often_zero(t: Tensor) -> Distribution:
    """An amount that is zero in half of the cases."""
    return mixture([Poisson(0.0 * t), LogNormal(t, 0.5)])


def _draws(t: Tensor) -> Empirical:
    """The same 16 draws on every device."""
    z = Normal(0.0, 1.0).icdf((torch.arange(16, dtype=t.dtype, device=t.device) + 0.5) / 16)
    return Empirical(t + z[:, None])


def _weighted_draws(t: Tensor) -> Distribution:
    """The draws of two models, one more likely than the other, above a limit."""
    return truncate(mixture([_draws(t), _draws(-t)], torch.stack([t, 0.0 * t], -1)), low=-1.0)


_crps = partial(metrics.crps, reduction="none")

# Name -> f(loc, y), one Gaussian-like prediction per row.
OPERATORS: dict[str, Callable[[Tensor, Tensor], Any]] = {
    "mixture": lambda t, y: mixture([Normal(t, 1.0), Laplace(-t, 0.5)]).log_prob(y),
    "mixture[dim]": lambda t, y: mixture(Normal(torch.stack([t, -t], -1), 1.0), dim=-1).cdf(y),
    "mixture[numbers]": lambda t, y: mixture([Normal(t, 1.0), Normal(0.0, 9.0)]).log_prob(y),
    "mixture[often zero]": lambda t, y: _often_zero(t).log_prob(y.clamp(min=0.0)),
    "convolve[closed form]": lambda t, y: convolve(Normal(t, 1.0), Normal(0.0, 0.5)).log_prob(y),
    "convolve[mixture]": lambda t, y: convolve(_two_bumps(t), Normal(0.0, 0.5)).log_prob(y),
    "convolve[quadrature]": lambda t, y: convolve(Laplace(t, 1.0), Normal(0.0, 0.5)).log_prob(y),
    "convolve[counts]": lambda t, y: convolve(Binomial(40, t.sigmoid()), Laplace(0.0, 0.5)).cdf(
        20.0 + 5.0 * y
    ),
    "convolve[weighted draws]": lambda t, y: convolve(
        _weighted_draws(t), Normal(0.0, 0.5)
    ).log_prob(y),
    "propagate[function]": lambda t, y: propagate(torch.sin, Normal(t, 0.1)).log_prob(y),
    "propagate[units]": lambda t, y: propagate(UNITS, Laplace(t, 0.1)).log_prob(y),
    "propagate[counts]": lambda t, y: propagate(LOG1P, Poisson(t.exp())).log_prob(
        y.exp().round().log1p()
    ),
    "propagate[limits]": lambda t, y: propagate(ExpTransform(), censor(Laplace(t, 1.0), -0.5)).cdf(
        y.exp()
    ),
    "censor": lambda t, y: censor(Normal(t, 1.0), -0.5, 1.0).log_prob(y.clamp(-0.5, 1.0)),
    "censor[counts]": lambda t, y: censor(Binomial(40, t.sigmoid()), 20.0).log_prob(
        (20.0 + 5.0 * y).round().clamp(min=20.0)
    ),
    "truncate": lambda t, y: truncate(Normal(t, 1.0), -2.0, 3.0).log_prob(y),
    "marginal": lambda t, y: marginal(_plane(t), 0).log_prob(y),
    "condition": lambda t, y: condition(_plane(t), 0, y).log_prob(t[:, None]),
    "interval[closed form]": lambda t, y: interval(Normal(t, 1.0), alpha=0.2),
    "interval[bisection]": lambda t, y: interval(_two_bumps(t), alpha=0.2),
    "interval[LogNormal]": lambda t, y: interval(LogNormal(t, 1.0), alpha=0.2),
    "interval[weighted draws]": lambda t, y: interval(_weighted_draws(t), alpha=0.2),
    "contains": lambda t, y: contains(Normal(t, 1.0), y, alpha=0.2),
    "nll[missing targets]": lambda t, y: metrics.nll(_plane(t), _pair(y), mask=_pair(y) > 0.0),
    "crps": lambda t, y: _crps(Normal(t, 1.0), y),
    "crps[StudentT]": lambda t, y: _crps(StudentT(5.0, t, 1.0), y),
    "crps[censored]": lambda t, y: _crps(censor(Normal(t, 1.0), -0.5, 1.0), y),
    "crps[truncated]": lambda t, y: _crps(truncate(Normal(t, 1.0), -2.0, 3.0), y),
    "crps[Poisson]": lambda t, y: _crps(Poisson(t.exp()), y.exp().round()),
    "tree_map": lambda t, y: tree_map(lambda v: v[:3], Normal(t, t.exp())).log_prob(y[:3]),
}


# ---------------------------------------------------------------------------- metrics

LEVELS = torch.linspace(0.1, 0.9, 5, dtype=torch.float64)


def _joint_draws(t: Tensor) -> Empirical:
    z = _draws(torch.zeros_like(t)).samples
    return Empirical(torch.stack([t + z, 0.5 * t + z.roll(3, 0)], -1), event_dims=1)


def _quantiles(t: Tensor) -> QuantileDistribution:
    return QuantileDistribution(LEVELS, t[:, None] + LEVELS.to(t).logit())


def _histogram(t: Tensor) -> Histogram:
    edges = torch.linspace(-4.0, 4.0, 21, dtype=t.dtype, device=t.device)
    return Histogram(edges, (-((edges[:-1] + 0.2 - t[:, None]) ** 2)).exp() + 1e-3)


def _pair(y: Tensor) -> Tensor:
    return torch.stack([y, 0.3 * y + 0.1], -1)


def _splines(t: Tensor) -> Distribution:
    """A law whose transforms hold tensors."""
    loss = losses.GaussianCopulaSplineLoss(D, bins=4)
    steps = torch.linspace(-1.0, 1.0, loss.n_outputs, dtype=t.dtype, device=t.device)
    return loss.distribution(t[:, None] * steps)


# Name -> f(loc, y); what depends on random draws is left out, as those differ by device.
METRICS: dict[str, Callable[[Tensor, Tensor], Any]] = {
    **{
        name: getattr(metrics, name)
        for name in ("bias concordance_index mae mse nmad r2 rmse".split())
    },
    "mae[tail]": lambda t, y: metrics.mae(t, y, mask=metrics.tail_mask(y, quantile=0.8)),
    "outlier_fraction": lambda t, y: metrics.outlier_fraction(t, y, threshold=0.5),
    "mae[distribution]": lambda t, y: metrics.mae(Gumbel(t, 1.0), y),
    "nll": lambda t, y: metrics.nll(Normal(t, 1.0), y),
    "nll[vector]": lambda t, y: metrics.nll(_plane(t), _pair(y)),
    "nll[masked rows]": lambda t, y: metrics.nll(_splines(t), _pair(y), mask=y > 0.0),
    "crps[draws]": lambda t, y: metrics.crps(_draws(t), y),
    "crps[weighted draws]": lambda t, y: metrics.crps(_weighted_draws(t), y),
    "crps[quantiles]": lambda t, y: metrics.crps(_quantiles(t), y),
    "crps[histogram]": lambda t, y: metrics.crps(_histogram(t), y),
    "crps[quadrature]": lambda t, y: metrics.crps(Gumbel(t, 1.0), y),
    "crps[mixed counts]": lambda t, y: metrics.crps(
        mixture([Poisson(t.exp()), Binomial(9, t.sigmoid())]), y.exp().round()
    ),
    "crps[counts on a log scale]": lambda t, y: metrics.crps(
        propagate(LOG1P, censor(Poisson(t.exp()), high=6.0)), y.exp().round().clamp(max=6.0).log1p()
    ),
    "dawid_sebastiani": lambda t, y: metrics.dawid_sebastiani(_plane(t), _pair(y)),
    "energy_score": lambda t, y: metrics.energy_score(_joint_draws(t), _pair(y)),
    "variogram_score[draws]": lambda t, y: metrics.variogram_score(_joint_draws(t), _pair(y)),
    "variogram_score[Gaussian]": lambda t, y: metrics.variogram_score(_plane(t), _pair(y), p=1.0),
    "pinball": lambda t, y: metrics.pinball(_quantiles(t), y),
    "cde_loss": lambda t, y: metrics.cde_loss(_histogram(t), y),
    "reduced_chi2": lambda t, y: metrics.reduced_chi2(Normal(t, 1.0), y),
    "interval_score": lambda t, y: metrics.interval_score(Normal(t, 1.0), y, alpha=0.1),
    "interval_score[bounds]": lambda t, y: metrics.interval_score((t - 1.0, t + 1.0), y, alpha=0.1),
    "interval_width": lambda t, y: metrics.interval_width(Normal(t, 1.0), alpha=0.1),
    "coverage": lambda t, y: metrics.coverage(Normal(t, 1.0), y, alpha=0.1),
    "pit": lambda t, y: metrics.pit(Normal(t, 1.0), y),
    "pit_ks": lambda t, y: metrics.pit_ks(metrics.pit(Normal(t, 1.0), y)),
    "hpd_level[histogram]": lambda t, y: metrics.hpd_level(_histogram(t), y),
    "hpd_level[Gaussian]": lambda t, y: metrics.hpd_level(_plane(t), _pair(y)),
    "hpd_coverage": lambda t, y: metrics.hpd_coverage(_histogram(t), y),
    "tarp_level": lambda t, y: metrics.tarp_level(_joint_draws(t), _pair(y), _pair(-y)),
    "sbc_ranks": lambda t, y: metrics.sbc_ranks(_joint_draws(t), _pair(y)),
    "calibration_error": lambda t, y: metrics.calibration_error(_quantiles(t), y),
    "dependence_error": lambda t, y: metrics.dependence_error(_plane(t), _pair(y)),
    "uncertainty_decomposition": lambda t, y: metrics.uncertainty_decomposition(
        Normal(torch.stack([t, y]), 1.0), dim=0
    ),
    "risk_coverage_curve": lambda t, y: metrics.risk_coverage_curve(y.abs(), t.exp(), n_points=5),
    "stacking_weights": lambda t, y: stacking_weights([Normal(t, 1.0), Laplace(-t, 0.5)], y),
    "stacking_weights[crps]": lambda t, y: stacking_weights(
        [Normal(t, 1.0), Normal(-t, 0.5)], y, score="crps"
    ),
    "report": lambda t, y: metrics.report(_quantiles(t), y),
}


# ------------------------------------------------------------------- post-hoc steps


@dataclass
class Step:
    """``fit(x, y)`` on calibration rows, then ``call(step, x, y)`` on new ones."""

    fit: Callable[[Tensor, Tensor], Any]
    call: Callable[[Any, Tensor, Tensor], Any]


def rows(n: int, seed: int) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = 3 * torch.rand(n, generator=gen, dtype=torch.float64)
    return x, x + (0.2 + 0.5 * x) * torch.randn(n, generator=gen, dtype=torch.float64)


CALIBRATION, NEW = rows(200, 0), rows(N, 1)


def _law(x: Tensor) -> Normal:
    return Normal(x, 0.3 + 0.1 * x)


def _bars(x: Tensor) -> Histogram:
    edges = torch.linspace(-2.0, 6.0, 17, dtype=x.dtype, device=x.device)
    return Histogram(edges, torch.softmax(-((edges[:-1] - x[:, None]) ** 2), -1))


def _classes(x: Tensor) -> Categorical:
    logits = torch.stack([2 - 4 * x, 0.0 * x, 4 * x - 2], -1)
    return Categorical(logits=logits, validate_args=False)  # torch checks no batch without rows


def _counts(x: Tensor) -> Poisson:
    return Poisson(0.5 + x)


def _limited(x: Tensor) -> Distribution:
    return censor(_law(x), low=0.5)


def _rounded(y: Tensor) -> Tensor:
    return y.abs().round()


def _calibrator(
    make: Callable[[], Any],
    law: Callable[[Tensor], Any] = _law,
    target: Callable[[Tensor], Tensor] = torch.clone,
) -> Step:
    return Step(
        lambda x, y: make().fit(law(x), target(y)),
        lambda step, x, y: step(law(x)).log_prob(target(y)),
    )


def _conformal(
    make: Callable[[], Any],
    law: Callable[[Tensor], Any] = _law,
    target: Callable[[Tensor], Tensor] = torch.clone,
) -> Step:
    def call(step: Any, x: Tensor, y: Tensor) -> Any:
        out = step(law(x))
        return interval(out), contains(out, target(y))

    return Step(lambda x, y: make().fit(law(x), target(y)), call)


def _folds(x: Tensor) -> Tensor:
    return torch.arange(len(x), device=x.device) % 4


def _members(x: Tensor) -> Tensor:
    """One model per fold."""
    return x + 0.05 * torch.arange(4, dtype=x.dtype, device=x.device)[:, None]


def _after_scaling(rows: slice) -> Step:
    """Split conformal after a variance scaler, with one cross-fit through both steps."""

    def fit(x: Tensor, y: Tensor) -> Any:
        scaler = VarianceTemperatureScaler().fit(_law(x), y)
        return scaler, SplitConformal(0.2).fit(scaler(_law(x)), y, folds=4)

    def call(steps: Any, x: Tensor, y: Tensor) -> Any:
        scaler, conformal = steps
        return interval(conformal(tree_map(lambda t: t[rows], scaler(_law(x)))))

    return Step(fit, call)


STEPS: dict[str, Step] = {
    "VarianceTemperatureScaler": _calibrator(VarianceTemperatureScaler),
    "PITCalibrator": _calibrator(PITCalibrator),
    "PITCalibrator[counts]": _calibrator(PITCalibrator, _counts, _rounded),
    "PITCalibrator[limits]": _calibrator(PITCalibrator, _limited, lambda y: y.clamp(min=0.5)),
    "PITCalibrator[draws]": Step(
        lambda x, y: PITCalibrator().fit(_draws(x), y), lambda step, x, y: step(_draws(x)).samples
    ),
    "BinnedPITCalibrator": Step(
        lambda x, y: BinnedPITCalibrator(n_bins=2, min_count=40).fit(_law(x), y, x[:, None]),
        lambda step, x, y: step(_law(x), x[:, None]).cdf(y),
    ),
    "DirichletCalibrator": Step(
        lambda x, y: DirichletCalibrator().fit(_bars(x), y),
        lambda step, x, y: step(_bars(x)).cdf(y),
    ),
    "IsotonicMeanCalibrator": _calibrator(IsotonicMeanCalibrator),
    "IsotonicMeanCalibrator[means]": Step(
        lambda x, y: IsotonicMeanCalibrator().fit(x, y), lambda step, x, y: step(x)
    ),
    "SplitConformal": _conformal(lambda: SplitConformal(0.2)),
    "SplitConformal[points]": _conformal(lambda: SplitConformal(0.2), lambda x: x),
    "SplitConformal[cv]": _after_scaling(slice(None)),
    "SplitConformal[cv, fewer rows]": _after_scaling(slice(3)),
    "CQR": _conformal(lambda: CQR(0.2)),
    "DistributionalConformal": _conformal(lambda: DistributionalConformal(0.2)),
    "DistributionalConformal[limits]": _conformal(
        lambda: DistributionalConformal(0.2), _limited, lambda y: y.clamp(min=0.5)
    ),
    "CTI": _conformal(lambda: CTI(0.2)),
    "CTI[histogram]": _conformal(lambda: CTI(0.2), _bars),
    "CTI[fewer rows]": Step(
        lambda x, y: CTI(0.2).fit(_law(x), y),
        lambda step, x, y: contains(tree_map(lambda t: t[:3], step(_law(x))), y[:3]),
    ),
    "CVPlus": Step(
        lambda x, y: CVPlus(SplitConformal(0.2)).fit(
            _members(x)[_folds(x), torch.arange(len(x), device=x.device)], y, folds=_folds(x)
        ),
        lambda step, x, y: interval(step(_members(x), dim=0)),
    ),
    "LabelShift": Step(
        lambda x, y: LabelShift().fit(_bars(x + 0.5), _bars(x)),
        lambda step, x, y: step(_bars(x)).cdf(y),
    ),
    "LabelShift[limits]": Step(
        lambda x, y: LabelShift(n_bins=4).fit(_limited(x + 0.5), _limited(x)),
        lambda step, x, y: step(_limited(x)).cdf(y),
    ),
    "LabelShift[classes]": Step(
        lambda x, y: LabelShift().fit(_classes(x + 0.5), _classes(x)),
        lambda step, x, y: step(_classes(x)).logits,
    ),
    "ScaleRecalibrator": Step(
        lambda x, y: ScaleRecalibrator().fit(_plane(x), _pair(y)),
        lambda step, x, y: step(_plane(x)).log_prob(_pair(y)),
    ),
    "JointConformal": Step(
        lambda x, y: JointConformal(0.2).fit(_plane(x), _pair(y)),
        lambda step, x, y: contains(step(_plane(x)), _pair(y)),
    ),
}
