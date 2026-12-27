"""Targets, masks, weights and features may come as arrays, lists or frames: the same numbers
give the same result to the last digits, whatever holds them."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
import torch.utils._pytree as pytree
from sklearn.linear_model import LinearRegression
from torch import Tensor
from torch.distributions import MultivariateNormal, Normal

import torchregress.algorithms as algorithms
import torchregress.inference as inference
import torchregress.metrics as metrics
from torchregress.calibration import (
    BinnedPITCalibrator,
    IsotonicMeanCalibrator,
    PITCalibrator,
    VarianceTemperatureScaler,
)
from torchregress.conformal import CQR, CVPlus, SplitConformal
from torchregress.distributions import (
    Empirical,
    FlowDistribution,
    Histogram,
    QuantileDistribution,
    cdf,
    condition,
    contains,
    interval,
    quantile,
    tree_map,
)
from torchregress.estimators import ConformalRegressor
from torchregress.experimental.multiple_testing import benjamini_hochberg
from torchregress.joint import JointConformal, ScaleRecalibrator
from torchregress.losses import DensityWeights
from torchregress.models import create_flow_model
from torchregress.test_time import BayesianLinearHead, DensityRatio, LabelShift

N = 120
gen = torch.Generator().manual_seed(0)
X = 3 * torch.rand(N, generator=gen, dtype=torch.float64)
# Far from zero, as dates are: single precision would move them by up to a sixteenth.
ZERO = 2.0**20
Y = ZERO + X + 0.5 * torch.randn(N, generator=gen, dtype=torch.float64)
LAW, SEEN, W, GROUP = Normal(ZERO + X, 0.4 + 0.1 * X), X > 0.3, 0.5 + X, (X > 1.5).long()
INPUTS = torch.stack([X, X.square()], 1)
PAIR = torch.stack([Y, Y + 0.3 * torch.randn(N, generator=gen, dtype=torch.float64)], 1)
PLANE = MultivariateNormal(LAW.loc.unsqueeze(1).expand(N, 2), 0.3 * torch.eye(2).double())
FOLD = torch.arange(N) % 4
MEMBERS = LAW.loc + 0.05 * torch.arange(4, dtype=torch.float64)[:, None]
LEVELS = torch.linspace(0.05, 0.95, 9, dtype=torch.float64)
FLOW = create_flow_model(2, 2, "maf", n_transforms=1, hidden_dims=(4,))


def _read_only(t: Tensor) -> np.ndarray:
    out = t.numpy().copy()
    out.flags.writeable = False
    return out


CONTAINERS: dict[str, Callable[[Tensor], Any]] = {
    "numpy": lambda t: t.numpy().copy(),
    "read-only": _read_only,
    "column-major": lambda t: np.asfortranarray(t.numpy()),
    "big-endian": lambda t: t.numpy().astype(t.numpy().dtype.newbyteorder(">")),
    "masked": lambda t: np.ma.masked_invalid(t.numpy()),
    "list": Tensor.tolist,
    "pandas": lambda t: (
        pd.Series(t.numpy(), index=range(len(t), 0, -1))
        if t.dim() == 1
        else pd.DataFrame(t.numpy())
    ),
    "polars": lambda t: pl.Series(t.numpy()) if t.dim() == 1 else pl.DataFrame(t.numpy()),
}


def _after(step: Any, *rows: Any) -> Any:
    return interval(step(LAW, *rows), alpha=0.2)


def _crossed(y: Any, x: Any, new: Any) -> Any:
    """Conformal after a calibrator that takes features, cross-fitted, on some of the rows."""
    step = BinnedPITCalibrator(n_bins=2, min_count=20).fit(LAW, y, x)
    cp = CQR(0.2).fit(step(LAW, x), y, folds=4)
    return interval(cp(tree_map(lambda t: t[:9], step(LAW, new))))


def _head(x: Any, y: Any, weights: Any, new: Any) -> Any:
    pred = BayesianLinearHead().fit(x, y, weights=weights).distribution(new)
    return pred.mean, pred.variance


def _squared(theta: Tensor, x: Tensor) -> Tensor:
    return -0.5 * (x - theta).square().sum(-1)


def _likelihood(x: Any, start: Any) -> Any:
    box = [[ZERO - 9.0, ZERO + 9.0]] * 2
    best = inference.maximize_score(_squared, x, box, init=start)
    ends = inference.profile_interval(_squared, x, best.theta, best.score, 0, box)
    return best.theta, ends, inference.likelihood_ratio_statistic(_squared, x, start, best.score)


def _marginal_ratio(theta: Any, x: Any, new: Any) -> Any:
    head = inference.MarginalRatioEstimator(2, [1], observation_dim=2, hidden_dim=8, n_blocks=1)
    return head.fit(theta, x, max_epochs=2).posterior(new, theta).mean


def _least_squares(beta: Tensor, rows: Any) -> Tensor:
    return (rows["y"] - rows["x"] @ beta).unsqueeze(-1) * rows["x"]


def _line(theta: Tensor, rows: Any) -> Tensor:
    return theta @ torch.stack([torch.ones(6), torch.arange(6.0)]).double()


def _robust_lines(target: Any, precision: Any, mask: Any, start: Any, weights: Any) -> Any:
    problem = algorithms.BatchedIRLSProblem.gauss_newton(_line)
    data = start, target, precision, mask
    fit = algorithms.batched_iteratively_reweighted_fit(problem, *data, initial_weights=weights)
    return fit.theta, fit.standard_errors, fit.objective


def _robust_line(y: Any, precision: Any, mask: Any) -> Any:
    """scikit-learn's own arrays in and out, and tensors as its weights."""
    x = INPUTS.numpy()
    fit = algorithms.iteratively_reweighted_fit(
        lambda model: np.asarray(y) - model.predict(x),
        lambda model, w: LinearRegression().fit(x, y, sample_weight=w),
        LinearRegression().fit(x, y),
        precision=precision,
        mask=mask,
    )
    return fit["state"].coef_, fit["weights"], fit["scale"]


def _masked(name: str, pred: Any = LAW, **kwargs: Any) -> Callable[..., Any]:
    score = getattr(metrics, name)
    return lambda y, mask, w: score(pred, y, mask=mask, weights=w, **kwargs)


CASES: dict[str, tuple[Callable[..., Any], tuple[Tensor, ...]]] = {
    "mae": (metrics.mae, (LAW.loc, Y)),
    "nll": (_masked("nll"), (Y, SEEN, W)),
    "crps": (_masked("crps"), (Y, SEEN, W)),
    "coverage": (_masked("coverage", alpha=0.1), (Y, SEEN, W)),
    "report": (_masked("report"), (Y, SEEN, W)),
    "coverage[bounds]": (lambda a, b, y: metrics.coverage((a, b), y), (Y - 1, Y + 0.5, Y)),
    "nll[pair]": (_masked("nll", PLANE), (PAIR, SEEN, W)),
    "energy_score": (lambda y: metrics.energy_score(PLANE, y), (PAIR,)),
    "tarp_level": (lambda y, at: metrics.tarp_level(PLANE, y, at), (PAIR, PAIR + 1.0)),
    "concordance_index": (
        lambda x, y, c: metrics.concordance_index(x, y, censoring=c),
        (X, Y, GROUP),
    ),
    "conditional_coverage": (metrics.conditional_coverage, (SEEN, INPUTS, INPUTS[:5])),
    "block_bootstrap_ci": (
        lambda b: metrics.block_bootstrap_ci(lambda r: Y[r].mean(), b, n_boot=9),
        (GROUP,),
    ),
    "VarianceTemperatureScaler": (
        lambda y, mask, var: _after(
            VarianceTemperatureScaler().fit(LAW, y, mask=mask, target_var=var)
        ),
        (Y, SEEN, 0.01 * W),
    ),
    "PITCalibrator": (lambda y: _after(PITCalibrator().fit(LAW, y)), (Y,)),
    "IsotonicMeanCalibrator": (
        lambda x, y, new: IsotonicMeanCalibrator().fit(x, y)(new),
        (LAW.loc, Y, LAW.loc[:7]),
    ),
    "ScaleRecalibrator": (lambda y: ScaleRecalibrator().fit(PLANE, y).scale_, (PAIR,)),
    "SplitConformal[points]": (
        lambda x, y, new: interval(SplitConformal(0.2).fit(x, y)(new)),
        (LAW.loc, Y, LAW.loc[:7]),
    ),
    "SplitConformal[update]": (
        lambda x, y: interval(SplitConformal(0.2).fit(LAW.loc, Y).update(x, y)(LAW.loc)),
        (LAW.loc[:7], Y[:7]),
    ),
    "SplitConformal[groups]": (
        lambda y, g, new: interval(SplitConformal(0.2).fit(LAW, y, groups=g)(LAW, groups=new)),
        (Y, GROUP, GROUP),
    ),
    "SplitConformal[weights]": (
        lambda w, new: interval(SplitConformal(0.2).fit(LAW, Y, weights=w)(LAW, test_weights=new)),
        (W, W),
    ),
    "SplitConformal[x]": (
        lambda x, new: interval(SplitConformal(0.2).fit(LAW, Y, x=x)(LAW, x=new)),
        (INPUTS, INPUTS),
    ),
    "CQR[folds]": (_crossed, (Y, INPUTS[:, :1], INPUTS[:, :1])),
    "CVPlus": (
        lambda x, y, f: interval(CVPlus(SplitConformal(0.2)).fit(x, y, folds=f)(MEMBERS, dim=0)),
        (MEMBERS[FOLD, torch.arange(N)], Y, FOLD),
    ),
    "ConformalRegressor": (
        lambda x, y, g, late: (
            ConformalRegressor(LinearRegression())
            .fit(x, y, groups=g)
            .update(x, late, groups=g)
            .predict_interval(x, groups=g)
        ),
        (INPUTS, Y, GROUP, Y + 0.1),
    ),
    "JointConformal": (
        lambda y, g: contains(JointConformal(0.2).fit(PLANE, y, groups=g)(PLANE, groups=g), PAIR),
        (PAIR, GROUP),
    ),
    "LabelShift": (
        lambda y: LabelShift().fit(Normal(ZERO + X + 0.5, 0.5), LAW).weights(y),
        (Y,),
    ),
    "DensityRatio": (
        lambda a, b, w, new: DensityRatio().fit(a, b, source_weights=w)(new),
        (INPUTS, INPUTS + 0.2, W, INPUTS[:5]),
    ),
    "BayesianLinearHead": (_head, (INPUTS, Y, W, INPUTS[:5])),
    "ppi_mean": (lambda *data: inference.ppi_mean(*data).mean, (Y, LAW.loc, LAW.loc + 0.1)),
    "partially_linear_effect": (
        lambda *data: inference.partially_linear_effect(*data).mean,
        (Y - ZERO, W + torch.sin(9.0 * Y), INPUTS[:, 0]),
    ),
    "null_outcomes": (
        lambda y, z, b: inference.null_outcomes(y, z, model=LinearRegression(), blocks=b, draws=3),
        (Y - ZERO, INPUTS, torch.arange(N) // 4),
    ),
    "block_folds": (lambda b, w: inference.block_folds(b, 3, weights=w), (torch.arange(N) // 4, W)),
    "EstimatingEquationPPI": (
        lambda x, y, new, start: (
            inference.EstimatingEquationPPI(
                _least_squares, {"x": x, "y": y}, {"x": x, "y": X}, {"x": new, "y": X}
            )
            .fit(start)
            .theta
        ),
        (INPUTS, Y - ZERO, INPUTS + 0.1, torch.zeros(2)),
    ),
    "CriticalValueRegressor": (
        lambda theta, stat, new: inference.CriticalValueRegressor([0.1, 0.3], method="knn").fit(
            theta, stat
        )(new),
        (INPUTS, (Y - LAW.loc).square(), INPUTS[:5]),
    ),
    "maximize_score": (_likelihood, (PAIR[:4], PAIR[:4] + 0.1)),
    "MarginalRatioEstimator": (_marginal_ratio, (PAIR, PAIR + 0.1 * INPUTS, PAIR[:3])),
    "FlowDistribution": (lambda c: FlowDistribution(FLOW, c).log_prob(INPUTS), (INPUTS,)),
    "robust_weights": (algorithms.robust_weights, (Y - LAW.loc,)),
    "iteratively_reweighted_fit": (_robust_line, (Y - ZERO, W, SEEN)),
    "batched_iteratively_reweighted_fit": (
        _robust_lines,
        (
            (Y - ZERO).reshape(20, 6),
            W.reshape(20, 6),
            SEEN.reshape(20, 6),
            torch.zeros(20, 2).double(),
            (W * SEEN).reshape(20, 6),
        ),
    ),
    "DensityWeights": (lambda y, new: DensityWeights().fit(y)(new), (Y, Y[:7])),
    "benjamini_hochberg": (lambda p: benjamini_hochberg(p, 0.1), ((X / 3) ** 40,)),
    "contains": (lambda y: contains(LAW, y, alpha=0.1), (Y,)),
    "cdf": (lambda y: cdf(LAW, y), (Y,)),
    "quantile": (lambda q: quantile(LAW, q), (LEVELS,)),
    "condition": (lambda y: condition(PLANE, 0, y), (Y,)),
}


def _numbers(result: Any) -> list[Tensor]:
    return [torch.as_tensor(leaf).double() for leaf in pytree.tree_leaves(result)]


@pytest.mark.filterwarnings("error", "ignore:.torch.jit.script")
@pytest.mark.parametrize("name", CASES)
def test_the_same_numbers_in_any_container(name: str) -> None:
    run, tensors = CASES[name]

    def of(*data: Any) -> list[Tensor]:
        torch.manual_seed(0)
        return _numbers(run(*data))

    want = of(*tensors)
    for i, t in enumerate(tensors):
        for kind, make in CONTAINERS.items():
            got = of(*tensors[:i], make(t), *tensors[i + 1 :])
            message = f"argument {i} as {kind}"
            torch.testing.assert_close(
                got,
                want,
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True,
                msg=lambda m, s=message: f"{s}: {m}",
            )


@pytest.mark.parametrize("frame", [pd.DataFrame, pl.DataFrame])
def test_the_rows_of_an_estimating_equation_may_be_a_frame(frame: Any) -> None:
    def slope(beta: Tensor, rows: Any) -> Tensor:
        return ((rows["y"] - rows["x"] * beta) * rows["x"]).unsqueeze(-1)

    gold, pred = {"x": X, "y": Y - ZERO}, {"x": X, "y": 0.9 * X}
    frames = [frame({k: v.numpy() for k, v in rows.items()}) for rows in (gold, pred, pred)]
    want = inference.EstimatingEquationPPI(slope, gold, pred, pred).fit([0.0])
    got = inference.EstimatingEquationPPI(slope, *frames).fit([0.0])
    torch.testing.assert_close((got.theta, got.se), (want.theta, want.se), rtol=0.0, atol=0.0)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("kind", CONTAINERS)
def test_predictions_from_any_container(kind: str) -> None:
    """Lists have torch's default precision here, as they have in ``torch.tensor``."""
    make, (draws, q) = CONTAINERS[kind], (X + torch.linspace(-1, 1, 15).double()[:, None], LEVELS)
    edges = torch.linspace(0, 3, 6, dtype=torch.float64)
    probs = torch.softmax(X[:, None] * edges[:-1], -1)
    for law, want in [
        (Empirical(make(draws)), Empirical(draws)),
        (Empirical(make(draws), event_dims=1), Empirical(draws, event_dims=1)),
        (
            QuantileDistribution(make(q), make(X[:, None] + q)),
            QuantileDistribution(q, X[:, None] + q),
        ),
        (Histogram(make(edges), make(probs)), Histogram(edges, probs)),
    ]:
        single = kind == "list"
        assert law.mean.dtype == (torch.get_default_dtype() if single else torch.float64)
        torch.testing.assert_close(law.mean.double(), want.mean, rtol=1e-6, atol=1e-6)
