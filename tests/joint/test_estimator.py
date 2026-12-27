"""``JointRegressor``: heads, stacking, recalibration, regions, cross-fitting and inputs."""

from __future__ import annotations

import io
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
from scipy.stats import kstest
from torch import Tensor
from torch.distributions import MultivariateNormal

from tests.accelerator import DEVICE
from torchregress.distributions import Empirical
from torchregress.distributions._draws import MOMENTS
from torchregress.joint import (
    CrossConformalRegion,
    JointConformal,
    JointPredictive,
    JointRegressor,
    MahalanobisScore,
    MaxResidualScore,
)
from torchregress.joint import dependence as dependence_module
from torchregress.joint import estimator as estimator_module
from torchregress.joint._heads import EnergyHead, robust_location_scale
from torchregress.joint.dependence import ConditionalGaussianCopula, FlowDependence
from torchregress.joint.estimator import (
    _auto_batch_size,
    _SklarHead,
    _stacking_weights,
)
from torchregress.joint.predictive import DistributionJoint, GaussianJoint, MixtureJoint
from torchregress.metrics import energy_score

METHODS = ("gaussian", "mixture", "flow", "gp", "sklar", "energy", "auto")
TINY: dict[str, Any] = {
    "hidden_dim": 8,
    "n_blocks": 1,
    "max_epochs": 4,
    "patience": 2,
    "device": "cpu",
}
SHORT: dict[str, Any] = {"hidden_dim": 48, "max_epochs": 50, "patience": 10, "device": "cpu"}


def _data(n: int, seed: int) -> tuple[Tensor, Tensor]:
    """Three targets: nonlinear means, a correlation that follows ``x``, a skewed target."""
    gen = torch.Generator().manual_seed(seed)
    x, e = torch.randn(n, 4, generator=gen), torch.randn(n, 3, generator=gen)
    rho = torch.tanh(x[:, 0])
    y = torch.stack(
        [
            torch.sin(x[:, 1]) + 0.5 * e[:, 0],
            x[:, 2] ** 2 + 0.5 * (rho * e[:, 0] + (1 - rho**2).sqrt() * e[:, 1]),
            0.3 * x[:, 3] + 0.3 * torch.exp(0.6 * e[:, 2]),
        ],
        1,
    )
    return x, y


def _holes(y: Tensor, share: float = 0.25, seed: int = 0) -> Tensor:
    missing = torch.rand(y.shape, generator=torch.Generator().manual_seed(seed)) < share
    return torch.where(missing, math.nan, y)


def _covers(inside: Tensor, level: float, n_cal: int) -> bool:
    """Coverage within four standard errors: the test rows and the calibration rows."""
    error = math.sqrt(level * (1 - level) * (1 / len(inside) + 1 / (n_cal + 2)))
    return abs(float(inside.float().mean()) - level) < 4 * error + 1 / (n_cal + 1)


# ═════════════════════════════════════════════════════════════════ every method


@pytest.mark.parametrize("method", METHODS)
def test_every_method_gives_predictions_and_regions(method: str) -> None:
    x, y = _data(200, 0)
    model = JointRegressor(method, cv=None, n_members=1, **TINY).fit(x, y)
    pred = model.predict(x[:7])
    assert isinstance(pred, JointPredictive)
    assert pred.batch_shape == (7,) and pred.event_shape == (3,)
    draws = pred.sample((5,))
    assert draws.shape == (5, 7, 3) and bool(torch.isfinite(draws).all())
    assert model.scale_ is not None and model.scale_.shape == (3,)
    assert (model.n_val_, model.n_recal_, model.n_conformal_, model.n_train_) == (20, 10, 20, 150)
    if method == "energy":
        assert not pred.has_density and model.validation_log_score_ == {}
        assert set(model.validation_energy_score_) == {"energy"}
    else:
        assert bool(torch.isfinite(pred.log_prob(y[:7])).all())
        assert set(model.validation_log_score_) == set(model.members_)
        assert model.validation_energy_score_ == {}
    members = ["gaussian", "mixture", "sklar", "flow", "gp"] if method == "auto" else [method]
    assert model.members_ == members and model.weights_ is not None
    assert float(model.weights_.sum()) == pytest.approx(1.0, abs=1e-6)
    assert (model.dependence_ is None) == ("sklar" not in members)
    region = model.region(x[:7], alpha=[0.3, 0.1])
    assert region.score.name == ("mahalanobis" if method == "gaussian" else "hpd")
    inside = region.contains(y[:7])
    assert inside.shape == (7, 2) and bool((inside[:, 0] <= inside[:, 1]).all())


@pytest.mark.parametrize("method", METHODS)
def test_every_method_cross_fits(method: str) -> None:
    x, y = _data(120, 1)
    model = JointRegressor(method, cv=3, **TINY).fit(x, y)
    pred = model.predict(x[:7])
    assert isinstance(pred, MixtureJoint) and pred.event_shape == (3,)
    assert not any(isinstance(part, MixtureJoint) for part in pred.components)  # one flat mixture
    assert [len(copies) for s in model._stacks for copies in s.heads.values()] == (
        [1] * 3 * len(model.members_)
    )
    assert model.n_parameters_ == sum(s.n_parameters for s in model._stacks)
    assert (model.n_parameters_ > 0) == (method != "gp")  # which has no network
    assert model.n_recal_ == model.n_conformal_ == 120
    if method == "sklar":
        assert len(model.fold_choices_["dependence"]) == 3
        assert model.dependence_ in model.fold_choices_["dependence"]
        assert model.marginal_engine_ in model.fold_choices_["marginal_engine"]
    region = model.region(x[:7], alpha=0.2)
    assert isinstance(region, CrossConformalRegion) and len(region.score.bases) == 3
    assert region.contains(y[:7]).shape == (7,)
    # Where the fold models disagree the set can be empty, but it is never the whole space.
    assert bool((region.log_volume(256)[0] < math.inf).all())


def test_few_rows_are_cross_fitted_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = _data(120, 1)
    model = JointRegressor(**TINY).fit(x, y)
    assert model.cv == "auto" and model.folds_ is not None  # what the user gave stays
    assert model.folds_.bincount().tolist() == [24] * 5
    assert model.members_[-1] == "gp"
    # A head by its name has one split, and so have many rows, without the Gaussian process.
    assert JointRegressor("gaussian", **TINY).fit(x, y).folds_ is None
    monkeypatch.setattr(estimator_module, "_FEW_ROWS", 119)
    many = JointRegressor(**{**TINY, "max_epochs": 1, "n_members": 1}).fit(x, y)
    assert many.folds_ is None and many.members_[-1] == "flow"


@pytest.mark.parametrize("method", ["gaussian", "gp", "sklar", "auto"])
def test_one_target_and_a_constant_target(method: str) -> None:
    x, y = _data(120, 2)
    one = JointRegressor(method, n_members=1, **TINY).fit(x, y[:, :1])
    assert one.predict(x[:5]).sample((4,)).shape == (4, 5, 1)
    assert one.region(x[:5]).contains(y[:5, :1]).shape == (5,)
    if "sklar" in one.members_:
        assert one.dependence_ == "independence"  # a copula needs two targets
    constant = torch.cat([y[:, :1], torch.full((120, 1), 3.0)], 1)
    draws = JointRegressor(method, n_members=1, **TINY).fit(x, constant).predict(x[:5]).sample()
    assert bool(torch.isfinite(draws).all()) and float((draws[:, 1] - 3.0).abs().max()) < 1e-2


# ═══════════════════════════════════════════════════════════════════ fit quality


@pytest.fixture(scope="module")
def stack() -> JointRegressor:
    return JointRegressor(cv=None, **{**SHORT, "hidden_dim": 32}).fit(*_data(1600, 3))


def test_the_stack_beats_a_constant_gaussian_and_its_regions_cover(stack: JointRegressor) -> None:
    x, y = _data(1600, 3)
    x_new, y_new = _data(800, 4)
    baseline = MultivariateNormal(y.mean(0), torch.cov(y.T)).log_prob(y_new).mean()
    pred = stack.predict(x_new)
    score = pred.log_prob(y_new).mean()
    assert float(score) > float(baseline) + 1.0
    # Each head of the stack learned the problem, and the weights are not degenerate.
    assert set(stack.validation_log_score_) == {"gaussian", "mixture", "sklar", "flow", "gp"}
    assert min(stack.validation_log_score_.values()) > float(baseline) + 0.3
    assert {k: len(v) for k, v in stack._stacks[0].heads.items()} == {
        "gaussian": 3,
        "mixture": 3,
        "sklar": 1,
        "flow": 3,
        "gp": 1,
    }
    assert stack.n_conformal_ == 160
    torch.manual_seed(0)
    inside = stack.region(x_new, alpha=[0.1, 0.32]).contains(y_new)
    assert _covers(inside[:, 0], 0.9, 160) and _covers(inside[:, 1], 0.68, 160)


def test_a_region_for_some_targets_is_tighter_than_the_projection(stack: JointRegressor) -> None:
    x_new, y_new = _data(800, 5)
    torch.manual_seed(0)
    region = stack.region(x_new, alpha=0.1, interest=[1])
    assert region.predictive.event_shape == (1,)
    assert _covers(region.contains(y_new[:, [1]]), 0.9, 160)
    few = x_new[:50]
    low, high = stack.region(few, alpha=0.1, interest=[1]).bounding_box()
    all_low, all_high = stack.region(few, alpha=0.1).bounding_box()
    assert float((high - low).mean()) < float((all_high - all_low)[:, 1].mean())


def test_the_low_rank_head_learns_a_strong_correlation() -> None:
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1500, 2, generator=gen)
    common = torch.randn(1500, 1, generator=gen)
    y = common + 0.1 * torch.randn(1500, 40, generator=gen)  # correlations of 0.99
    model = JointRegressor("gaussian", max_epochs=25, patience=5, device="cpu").fit(x, y)
    assert model._stacks[0].heads["gaussian"][0].nll.rank == 8  # beyond 32 targets
    cov = model.predict(x[:3]).covariance_matrix[0]
    sd = cov.diagonal().sqrt()
    off = (cov / sd.outer(sd))[~torch.eye(40, dtype=torch.bool)]
    assert float(off.mean()) > 0.8


def test_the_energy_head_learns_a_skewed_joint_distribution() -> None:
    def draw(x: Tensor, gen: torch.Generator) -> Tensor:
        # A smooth map of Gaussian noise, the class the head represents: y0 is skewed with a
        # spread that follows x, y1 follows y0, and y2 shares the noise of y0.
        e = torch.randn(len(x), 3, generator=gen)
        skewed = e[:, 0] + 0.6 * torch.sqrt(e[:, 0] ** 2 + 0.25)
        y0 = torch.sin(x[:, 0]) + 0.4 * (1 + 0.5 * x[:, 1].abs()) * skewed
        y1 = 0.8 * y0 + (0.3 * torch.sigmoid(2 * x[:, 0]) + 0.1) * e[:, 1]
        return torch.stack([y0, y1, x[:, 1] ** 2 / 2 + 0.3 * (e[:, 2] - e[:, 0])], 1)

    def correlation(draws: Tensor) -> Tensor:
        centred = draws - draws.mean(0)
        cov = torch.einsum("sni,snj->nij", centred, centred)
        sd = cov.diagonal(dim1=-2, dim2=-1).sqrt()
        return (cov / (sd.unsqueeze(-1) * sd.unsqueeze(-2))).mean(0)

    gen = torch.Generator().manual_seed(0)
    x, x_new = torch.randn(8000, 2, generator=gen), torch.randn(1500, 2, generator=gen)
    y, y_new = draw(x, gen), draw(x_new, gen)
    # Energy-score training has long plateaus: a smaller step and more patience.
    budget = {"hidden_dim": 64, "lr": 1e-3, "max_epochs": 100, "patience": 30, "device": "cpu"}
    model = JointRegressor("energy", **budget).fit(x, y)
    torch.manual_seed(1)
    draws = model.predict(x_new).sample((200,))
    truth = torch.stack([draw(x_new, gen) for _ in range(200)])
    ours, best = (float(energy_score(Empirical(d, event_dims=1), y_new)) for d in (draws, truth))
    assert ours < 1.05 * best, (ours, best)
    pit = (draws < y_new).double().mean(0)
    assert min(kstest(pit[:, j].numpy(), "uniform").pvalue for j in range(3)) > 1e-4
    assert float((correlation(draws) - correlation(truth)).abs().max()) < 0.12
    assert _covers(model.region(x_new, alpha=0.1).contains(y_new), 0.9, 800)


# ═════════════════════════════════════════════════ units, splits and the training


def test_units_do_not_matter() -> None:
    x, y = _data(500, 6)
    scale, shift = torch.tensor([1000.0, 0.01, 5.0]), torch.tensor([5000.0, -3.0, 0.0])
    plain = JointRegressor("gaussian", **TINY).fit(x, y).predict(x[:50])
    moved = JointRegressor("gaussian", **TINY).fit(100 * x - 7, shift + scale * y)
    moved = moved.predict(100 * x[:50] - 7)
    torch.testing.assert_close(
        moved.log_prob(shift + scale * y[:50]) + scale.log().sum(),
        plain.log_prob(y[:50]),
        atol=2e-2,
        rtol=0,
    )
    torch.testing.assert_close((moved.mean - shift) / scale, plain.mean, atol=2e-2, rtol=0)


def test_sizes_of_the_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = _data(4000, 7)
    small = JointRegressor("gaussian", **TINY).fit(x[:400], y[:400])
    assert (small.n_val_, small.n_recal_, small.n_conformal_) == (40, 20, 40)
    assert small.n_train_ == 300 and small.batch_size_ == 32  # 10 steps per epoch
    monkeypatch.setattr("torchregress.joint.estimator._MAX_HOLDOUT", 150)
    capped = JointRegressor("gaussian", batch_size=500, **TINY).fit(x, y)
    assert (capped.n_val_, capped.n_recal_, capped.n_conformal_) == (150, 150, 150)
    assert capped.n_train_ == 3550 and capped.batch_size_ == 500


@pytest.mark.parametrize(
    ("n_train", "batch"),
    [(40, 16), (255, 16), (256, 32), (1000, 64), (2047, 128), (2048, 256), (102_400, 256)]
    + [(102_401, 512), (245_000, 1024), (5_000_000, 4096)],
)
def test_an_epoch_has_between_8_and_400_steps(n_train: int, batch: int) -> None:
    assert _auto_batch_size(n_train) == batch
    assert (n_train / batch >= 8 or batch == 16) and (n_train / batch <= 400 or batch == 4096)


def test_the_flow_head_stops_at_32_targets() -> None:
    gen = torch.Generator().manual_seed(8)
    x = torch.randn(100, 3, generator=gen)
    y = x @ torch.randn(3, 33, generator=gen) + 0.5 * torch.randn(100, 33, generator=gen)
    budget = {**TINY, "max_epochs": 1, "n_members": 1, "cv": None}
    assert "flow" in JointRegressor(**budget).fit(x, y[:, :32]).members_
    assert JointRegressor(**budget).fit(x, y).members_ == ["gaussian", "mixture", "sklar", "gp"]


def test_a_short_budget_also_bounds_the_dependence_models(monkeypatch: pytest.MonkeyPatch) -> None:
    epochs = []
    original = dependence_module.train

    def recording(*args: Any, **kwargs: Any) -> Any:
        epochs.append((kwargs["max_epochs"], kwargs["patience"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(dependence_module, "train", recording)
    JointRegressor("sklar", **TINY).fit(*_data(120, 9))
    assert epochs == [(4, 2)] * 3  # the conditional copula, the mixture and the flow
    # With the defaults each of them keeps its own budget.
    ladder = _SklarHead._ladder(JointRegressor("sklar", device="cpu"), 256, 0, 3)
    kept = {type(rung): rung for rung in ladder}
    assert (kept[FlowDependence].max_epochs, kept[FlowDependence].patience) == (300, 25)
    copula = kept[ConditionalGaussianCopula]
    assert (copula.max_epochs, copula.patience) == (200, 20)


def test_copies_of_a_head_are_averaged() -> None:
    x, y = _data(200, 10)
    one = JointRegressor("gaussian", recalibrate=False, **TINY).fit(x, y)
    assert isinstance(one.predict(x[:5]), GaussianJoint)
    # (4 -> 8), a normalization and two layers, then 3 means, 3 scales and 3 regressions
    block = 2 * 8 + 2 * (8 * 8 + 8)
    assert one.n_parameters_ == (4 * 8 + 8) + block + (8 * 9 + 9)
    three = JointRegressor("gaussian", n_members=3, recalibrate=False, **TINY).fit(x, y)
    assert three.n_parameters_ == 3 * one.n_parameters_
    pred = three.predict(x[:30])
    assert isinstance(pred, MixtureJoint) and len(pred.components) == 3
    each = torch.stack([part.log_prob(y[:30]) for part in pred.components])
    assert float(each.std(0).min()) > 0  # different networks
    torch.testing.assert_close(pred.log_prob(y[:30]), each.logsumexp(0) - math.log(3))


def test_features_are_clamped_near_the_training_range() -> None:
    x, y = _data(400, 11)
    model = JointRegressor("gaussian", **TINY).fit(x, y)
    glitch, edge = x[:5].clone(), x[:5].clone()
    glitch[:, 2] = 500.0  # a sensor glitch, hundreds of standard deviations out
    stack = model._stacks[0]
    assert stack.x_range is not None
    edge[:, 2] = stack.x_units[0][2] + stack.x_units[1][2] * stack.x_range[1][2]
    beyond = (edge[0, 2] - x[:, 2].max()) / x[:, 2].std()  # one standard deviation, or less if
    assert 0.3 < float(beyond) < 1.1  # the largest value is not in the training rows
    torch.testing.assert_close(model.predict(glitch).mean, model.predict(edge).mean)
    free = JointRegressor("gaussian", clip_features=False, **TINY).fit(x, y)
    assert not torch.allclose(free.predict(glitch).mean, model.predict(glitch).mean)
    inside = (stack.features(x) == (x - stack.x_units[0]) / stack.x_units[1]).all(1)
    assert int(inside.sum()) >= 300  # every training row is left as it is


@pytest.mark.parametrize("d", [3, 8, 12])
def test_draws_of_a_mixture_stay_in_range_far_outside_the_features(d: int) -> None:
    # Up to 8 targets full covariances from precision factors, beyond diagonal ones.
    gen = torch.Generator().manual_seed(d)
    x = torch.randn(400, 4, generator=gen)
    y = x @ torch.randn(4, d, generator=gen) + 0.3 * torch.randn(400, d, generator=gen)
    budget = {**TINY, "hidden_dim": 16, "max_epochs": 30, "patience": 5}
    model = JointRegressor("mixture", clip_features=False, **budget).fit(x, y)
    bound = model._stacks[0].heads["mixture"][0].bound
    assert 5.0 <= bound <= 25.0
    draws = model.predict(torch.full((8, 4), 1e4)).sample((2000,))
    reach = float(((draws - y.mean(0)) / y.std(0)).abs().max())
    # means within the bound, standard deviations within sqrt(d) times the bound
    assert reach < 1.5 * bound * (1 + 8 * math.sqrt(d))


def test_the_density_of_a_flow_needs_no_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = _data(400, 12)
    model = JointRegressor("flow", **TINY).fit(x, 3 * y)
    pred = model.predict(x[:50])

    def refuse(*_: Any) -> None:
        raise AssertionError("a draw")

    monkeypatch.setattr(DistributionJoint, "sample", refuse)
    assert bool(torch.isfinite(pred.log_prob(3 * y[:50])).all())


# ═══════════════════════════════════════════ stacking, recalibration, defence


def test_stacking_weights_keep_rows_that_one_head_calls_impossible() -> None:
    scores = torch.tensor([[-1.5, -1.0]], dtype=torch.float64).repeat(1000, 1)
    scores[:100, 1] = -math.inf  # better on 90% of the rows, impossible on 10%
    weights = _stacking_weights(scores)
    assert float(weights.sum()) == pytest.approx(1.0)
    # The maximum of 0.9 log(w a + (1 - w) b) + 0.1 log(w a): w = 0.1 b / (b - a).
    a, b = math.exp(-1.5), math.exp(-1.0)
    assert float(weights[0]) == pytest.approx(0.1 * b / (b - a), abs=1e-3)
    # A head that is NaN everywhere gets nothing, and a NaN row is left out.
    with_nan = torch.cat([scores, torch.full((1000, 1), math.nan, dtype=torch.float64)], 1)
    torch.testing.assert_close(_stacking_weights(with_nan)[:2], weights)
    with_nan = torch.cat([scores, torch.full((5, 2), math.nan, dtype=torch.float64)])
    torch.testing.assert_close(_stacking_weights(with_nan), weights)
    nothing = torch.full((5, 3), -math.inf, dtype=torch.float64)
    torch.testing.assert_close(_stacking_weights(nothing), torch.full((3,), 1 / 3))


def test_the_validation_score_is_the_log_density_in_data_units() -> None:
    x, y = _data(300, 13)
    model = JointRegressor("gaussian", recalibrate=False, **TINY).fit(x, 100 * y)
    order = torch.randperm(300, generator=torch.Generator().manual_seed(0))
    val = order[: model.n_val_]
    expected = float(model.predict(x[val]).log_prob(100 * y[val]).mean())
    assert model.validation_log_score_["gaussian"] == pytest.approx(expected, abs=1e-4)


def test_recalibration_is_used_only_when_the_validation_rows_improve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y = _data(300, 14)
    for factor in (1.01, 30.0, None):
        with monkeypatch.context() as patch:
            if factor is not None:

                class Fixed(estimator_module.ScaleRecalibrator):
                    def fit(self, pred: Any, y: Any, **kw: Any) -> Any:
                        super().fit(pred, y, **kw)
                        self.scale_ = torch.full_like(self.scale_, factor)
                        return self

                patch.setattr(estimator_module, "ScaleRecalibrator", Fixed)
            model = JointRegressor("gaussian", **TINY).fit(x, y)
        assert model.scale_ is not None
        if factor is not None:  # too small to matter, or worse on the validation rows
            assert model._recalibrator is None
            assert torch.equal(model.scale_, torch.ones(3))
        else:  # the fitted factors, about the mean
            assert model._recalibrator is not None
            variance = model.predict(x[:20]).variance
            model._recalibrator = None
            before = model.predict(x[:20]).variance
            torch.testing.assert_close(variance, before * model.scale_.square())


def test_a_heavy_tailed_component_bounds_the_log_loss() -> None:
    x, y = _data(400, 15)
    pred = JointRegressor(cv=None, n_members=1, **TINY).fit(x, y).predict(x[:50])
    weights = pred.logits.exp()
    torch.testing.assert_close(weights[:, -1], torch.full((50,), 1e-3), rtol=1e-3, atol=0)
    far = torch.full((50, 3), 80.0)
    assert float(pred.log_prob(far).min()) > -50.0
    # A single head keeps its closed form, and its thin tails.
    alone = JointRegressor("gaussian", **TINY).fit(x, y).predict(x[:50])
    assert isinstance(alone, GaussianJoint)
    assert float(alone.log_prob(far).max()) < -60.0


def test_robust_location_and_scale() -> None:
    y = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [5.0, 4.0]])
    observed = torch.ones_like(y, dtype=torch.bool)
    loc, scale = robust_location_scale(y, observed)
    torch.testing.assert_close(loc, torch.tensor([1.0, 2.0]))
    # Four equal values have no median deviation: the standard deviation (3.2^0.5) instead.
    torch.testing.assert_close(scale, 3.0 * torch.tensor([3.2**0.5, 1.4826]))
    observed[0, 1] = False  # 1, 2, 3 and 4 are left
    loc, scale = robust_location_scale(torch.where(observed, y, 1e9), observed)
    torch.testing.assert_close(loc[1], torch.tensor(2.5))
    torch.testing.assert_close(scale[1], torch.tensor(3.0 * 1.4826))


# ══════════════════════════════════════════════════════════════ missing targets


def test_missing_targets_are_integrated_out() -> None:
    x, y = _data(1500, 16)
    budget = {**SHORT, "max_epochs": 25}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no row is dropped
        model = JointRegressor(cv=None, n_members=1, **budget).fit(x, _holes(y))
    # The Gaussian process learns from the 40% that are complete; the others cannot score a gap.
    assert model.members_ == ["gaussian", "mixture", "gp"]
    x_new, y_new = _data(2000, 17)
    mask = torch.isfinite(_holes(y_new, seed=1))
    assert bool(torch.isfinite(model.predict(x_new).log_prob(y_new, mask)).all())
    region = model.region(x_new, alpha=0.1)
    # Complete rows are calibrated on the complete ones, rows with a mask on all of them.
    n_complete = int(model._conformal.complete.sum())
    assert 40 < n_complete < 90 and model.n_conformal_ == 150
    assert _covers(region.contains(y_new), 0.9, n_complete)
    assert _covers(region.contains(y_new, mask=mask), 0.9, 150)
    with pytest.raises(ValueError, match="complete calibration rows"):
        JointRegressor("gaussian", **TINY).fit(x[:100], _holes(y[:100], 0.6)).region(x[:2])


@pytest.mark.parametrize("method", ["flow", "gp"])
def test_incomplete_rows_are_dropped_with_a_warning(method: str) -> None:
    x, y = _data(200, 18)
    with pytest.warns(UserWarning, match=f"the {method} head needs complete rows"):
        model = JointRegressor(method, **TINY).fit(x, _holes(y, 0.1))
    assert bool(torch.isfinite(model.predict(x[:5]).log_prob(y[:5])).all())


def test_a_target_needs_two_training_values() -> None:
    x, y = _data(100, 19)
    order = torch.randperm(100, generator=torch.Generator().manual_seed(0))
    train = order[10 + 8 + 10 :]  # after the validation, recalibration and conformal rows
    sparse = torch.where(torch.arange(3) == 1, math.nan, y)
    sparse[order[:2], 1] = 5.0  # two values in the validation rows
    sparse[train[0], 1] = 5.0  # and a single one to train on
    with pytest.raises(ValueError, match=r"at least 2 observed values.*\{1: 1\}"):
        JointRegressor("gaussian", **TINY).fit(x, sparse)
    sparse[train[1], 1] = 5.5
    model = JointRegressor("gaussian", **TINY).fit(x, sparse)
    torch.testing.assert_close(model._stacks[0].y_units[0][1], torch.tensor(5.25))


# ═══════════════════════════════════════════════════════════════ cross-fitting


def test_a_fold_model_never_sees_its_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = _data(151, 22)
    given = []
    original = estimator_module._Stack.__init__

    def recording(self: Any, est: Any, data: Any, names: Any, rows: Any, val: Any, **kw: Any):
        given.append((rows, val))
        original(self, est, data, names, rows, val, **kw)

    monkeypatch.setattr(estimator_module._Stack, "__init__", recording)
    model = JointRegressor("gaussian", cv=4, **TINY).fit(x, y)
    folds = model.folds_
    assert folds is not None and sorted(folds.bincount().tolist()) == [37, 38, 38, 38]
    assert len(given) == 4
    for k, (rows, val) in enumerate(given):
        used = torch.cat([rows, val]).sort().values
        assert torch.equal(used, (folds != k).nonzero().squeeze(1))
    assert model.n_train_ + model.n_val_ == 113


def test_the_cross_conformal_region_is_the_p_value_of_the_fold_models() -> None:
    x, y = _data(120, 23)
    model = JointRegressor("gaussian", cv=3, **TINY).fit(x, y)
    x_new, y_new = _data(40, 24)
    region = model.region(x_new, alpha=0.25)
    assert region.score.name == "cross-mahalanobis" and region.n_calibration_ == 120
    # by hand: how many out-of-fold scores are at least the score of the new row
    count = torch.ones(40)
    for k, stack in enumerate(model._stacks):
        held = model.folds_ == k
        scores = MahalanobisScore().score(stack.predictive(x[held]), y[held])
        new = MahalanobisScore().score(stack.predictive(x_new), y_new)
        count += (scores >= new.unsqueeze(1)).sum(1)
    assert torch.equal(region.contains(y_new), count / 121 > 0.25)


def test_cross_conformal_coverage_over_data_sets() -> None:
    """Close to 1 - alpha, and it varies less between data sets than after one split."""
    covered: dict[int | None, list[float]] = {None: [], 5: []}
    for seed in range(20):
        x, y = _data(320, 100 + seed)
        for cv, out in covered.items():
            model = JointRegressor("gaussian", cv=cv, seed=seed, **TINY).fit(x[:120], y[:120])
            out.append(float(model.region(x[120:], alpha=0.2).contains(y[120:]).float().mean()))
    split, cross = torch.tensor(covered[None]), torch.tensor(covered[5])
    assert abs(float(cross.mean()) - 0.8) < 0.05, cross.mean()
    assert float(split.mean()) > 0.8 - 3 * float(split.std()) / math.sqrt(20)
    assert float(cross.std()) < float(split.std())  # 120 calibration rows against 12


def test_cross_fitting_with_missing_targets() -> None:
    x, y = _data(200, 25)
    holes = y.clone()
    holes[::4, 0] = math.nan
    model = JointRegressor("gaussian", cv=4, **TINY).fit(x, holes)
    x_new, y_new = _data(60, 26)
    region = model.region(x_new, alpha=0.2)
    assert region.n_calibration_ == 150  # the complete rows
    assert isinstance(region.mask_region, CrossConformalRegion)
    assert region.mask_region.n_calibration_ == 200
    nothing = torch.zeros(60, 3, dtype=torch.bool)
    assert bool(region.contains(y_new, mask=nothing).all())
    assert region.contains(y_new, mask=torch.rand(60, 3) > 0.3).shape == (60,)


def test_fold_models_share_the_recalibration_factors() -> None:
    x, y = _data(150, 27)
    model = JointRegressor("mixture", cv=3, **TINY).fit(x, y)
    if model._recalibrator is None:
        pytest.skip("the factors are within 2% of one for this seed")
    scale = model.scale_
    expected = []
    for stack in model._stacks:  # p'(y) = p(c + (y - c) / s) / prod(s), about its own center
        part = stack.predictive(x[:4], model.weights_)
        moved = part.center + (y[:4] - part.center) / scale
        expected.append(part.log_prob(moved) - scale.log().sum())
    average = torch.stack(expected).logsumexp(0) - math.log(3)
    torch.testing.assert_close(model.predict(x[:4]).log_prob(y[:4]), average, atol=1e-4, rtol=0)


def test_levels_boxes_and_draws_of_a_cross_conformal_region() -> None:
    x, y = _data(150, 28)
    model = JointRegressor("mixture", cv=3, **TINY).fit(x, y)
    x_new, y_new = _data(20, 29)
    region = model.region(x_new, alpha=[0.3, 0.1], interest=[0, 2])
    inside = region.contains(y_new[:, [0, 2]])
    assert inside.shape == (20, 2) and bool((inside[:, 0] <= inside[:, 1]).all())
    candidates = y_new[:, [0, 2]] + 0.5 * torch.randn(6, 20, 2)
    assert region.contains(candidates).shape == (6, 20, 2)
    low, high = region.bounding_box(256)
    assert low.shape == high.shape == (20, 2, 2)
    draws = region.sample((16,), level=1)
    assert draws.shape == (16, 20, 2)
    kept = torch.isfinite(draws).all(-1)
    assert bool(region.contains(draws)[..., 1][kept].all())


# ═════════════════════════════════════════════════════════════════ calibration


@pytest.mark.parametrize("cv", [None, 3])
def test_calibrate_replaces_the_conformal_rows(cv: int | None) -> None:
    x, y = _data(200, 30)
    model = JointRegressor("gaussian", cv=cv, **TINY).fit(x, y)
    x_cal, y_cal = _data(300, 31)
    x_new, y_new = _data(50, 32)
    before = model.region(x_new, alpha=0.2).contains(y_new)
    assert model.calibrate(x_cal.numpy(), y_cal.numpy()) is model and model.n_conformal_ == 300
    torch.manual_seed(0)
    region = model.region(x_new, alpha=0.2)
    assert not isinstance(region, CrossConformalRegion)
    torch.manual_seed(0)
    by_hand = JointConformal(0.2).fit(model.predict(x_cal), y_cal)
    torch.testing.assert_close(region.threshold, by_hand.region(model.predict(x_new)).threshold)
    assert before.shape == region.contains(y_new).shape == (50,)


def test_the_score_can_be_chosen() -> None:
    x, y = _data(300, 33)
    model = JointRegressor("gaussian", score=MaxResidualScore(), **TINY).fit(x, y)
    region = model.region(x[:5], alpha=0.2)
    assert isinstance(region.score, MaxResidualScore)
    model.score_fn = MahalanobisScore()  # the cached calibration follows
    assert isinstance(model.region(x[:5], alpha=0.2).score, MahalanobisScore)
    assert len(model._calibrated) == 2
    model.region(x[5:9], alpha=0.2)
    assert len(model._calibrated) == 2  # computed once per level, targets and score


@pytest.mark.parametrize("cv", [None, 2])
def test_kept_rows_do_not_alias_the_callers_arrays(cv: int | None) -> None:
    x, y = (t.numpy() for t in _data(200, 34))
    x_cal, y_cal = (t.numpy() for t in _data(100, 35))

    def regions(alias: bool) -> list[Tensor]:
        model, out = JointRegressor("gaussian", cv=cv, **TINY), []
        for step, (a, b) in ((model.fit, (x.copy(), y)), (model.calibrate, (x_cal.copy(), y_cal))):
            step(a, b)
            if alias:
                a *= 0.0  # the scores are computed at the first region() call
            torch.manual_seed(0)
            out.append(model.region(x[:40], alpha=0.2).contains(1.3 * y[:40]))
        return out

    for kept, reference in zip(regions(True), regions(False)):
        assert torch.equal(kept, reference)


# ══════════════════════════════════════════════════════════════ what users pass


@pytest.mark.parametrize("kind", ["numpy", "read-only", "pandas", "polars", "lists"])
def test_arrays_and_frames_give_the_fit_of_the_tensors(kind: str) -> None:
    x, y = _data(150, 36)
    given: Any = (x.numpy(), y.double().numpy())
    if kind == "read-only":
        for array in given:
            array.flags.writeable = False
    elif kind != "numpy":
        make = {"pandas": pd.DataFrame, "polars": pl.DataFrame, "lists": np.ndarray.tolist}[kind]
        given = tuple(make(array) for array in given)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # such as torch's "array is not writable"
        model = JointRegressor("gaussian", **TINY).fit(*given)
        pred = model.predict(given[0][:7])
    y = y.double()  # numbers of 64 bits keep their digits, and Python's own have 64
    x = x.double() if kind == "lists" else x
    reference = JointRegressor("gaussian", **TINY).fit(x, y)
    assert pred.dtype == y.dtype
    assert torch.equal(pred.mean, reference.predict(x[:7]).mean)
    assert torch.equal(pred.log_prob(given[1][:7]), reference.predict(x[:7]).log_prob(y[:7]))
    inside = model.region(given[0][:7], alpha=0.2).contains(given[1][:7])
    assert torch.equal(inside, reference.region(x[:7], alpha=0.2).contains(y[:7]))


def test_one_dimensional_targets_are_one_target() -> None:
    x, y = _data(150, 37)
    column = JointRegressor("gaussian", **TINY).fit(x, y[:, :1])
    for flat in (y[:, 0], pd.Series(y[:, 0].numpy())):
        model = JointRegressor("gaussian", **TINY).fit(x, flat).calibrate(x, flat)
        assert model.n_targets_ == 1 and model.n_conformal_ == 150
        assert torch.equal(model.predict(x[:5]).mean, column.predict(x[:5]).mean)


def test_a_seed_gives_one_fit_and_leaves_the_callers_generator_alone() -> None:
    x, y = _data(120, 38)
    torch.manual_seed(1)
    untouched = torch.rand(3)
    torch.manual_seed(1)
    fits = [JointRegressor(seed=seed, cv=2, **TINY).fit(x, y) for seed in (3, 3, 4)]
    assert torch.equal(torch.rand(3), untouched)
    first, second, other = (m.predict(x[:9]).log_prob(y[:9]) for m in fits)
    assert torch.equal(first, second) and not torch.equal(first, other)
    assert fits[0].dependence_scores_ == fits[1].dependence_scores_


def test_a_refit_forgets_the_previous_one() -> None:
    x, y = _data(120, 39)
    model = JointRegressor(cv=None, n_members=1, **TINY).fit(x, y)
    model.region(x[:3], alpha=0.2)
    assert model.dependence_ is not None and model._calibrated
    model.fit(x, _holes(y, 0.3))
    assert model.members_ == ["gaussian", "mixture"] and not model._calibrated
    assert model.dependence_ is None and model.dependence_scores_ == {}
    assert model.marginal_engine_ is None and model.marginal_scores_ == {}


@pytest.mark.parametrize("method", ["energy", "sklar"])
def test_a_model_follows_map_location(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = EnergyHead._noise  # with a seed it is drawn on the CPU, the same for every device
    monkeypatch.setattr(EnergyHead, "_noise", lambda self, x, n, seed=0: fresh(self, x, n, seed))
    x, y = _data(200, 41)
    model = JointRegressor(method, **TINY).fit(x, y)
    if method == "sklar":  # a rung of the ladder that takes the features
        copula = ConditionalGaussianCopula(max_epochs=2).fit(torch.randn(200, 3), x)
        model._stacks[0].heads["sklar"][0].dependence = copula
    saved = io.BytesIO()
    torch.save(model, saved)

    def load(place: str) -> JointRegressor:
        saved.seek(0)
        return torch.load(saved, map_location=place, weights_only=False)

    def predicted(model: JointRegressor) -> Tensor:
        law = model.predict(x[:9])  # the mean of a copula may come from draws of the device
        return (law.mean if method == "energy" else law.log_prob(y[:9])).cpu()

    for place in ("cpu", *["cuda"] * torch.cuda.is_available()):
        same = {"rtol": 1e-3, "atol": 1e-3}
        torch.testing.assert_close(predicted(load(place)), predicted(model), **same)
    stack, there = load("meta")._stacks[0], x.to("meta")  # stands for any other device
    assert stack.features(there).device.type == "meta"
    if method == "sklar":
        context = stack.heads["sklar"][0].dependence._context(200, there)
        assert context.device.type == "meta"


def test_no_rows_are_held_out_for_a_recalibration_that_is_off() -> None:
    x, y = _data(400, 42)
    model = JointRegressor("gaussian", recalibrate=False, **TINY).fit(x, y)
    assert (model.n_train_, model.n_recal_, model.scale_) == (320, 0, None)


def test_the_representation_shows_what_is_not_a_default() -> None:
    assert repr(JointRegressor(device="cpu")) == "JointRegressor(device='cpu')"
    model = JointRegressor("flow", hidden_dim=64, cv=3, device="cpu")
    assert repr(model) == "JointRegressor(method='flow', hidden_dim=64, cv=3, device='cpu')"
    assert "hidden" not in repr(JointRegressor(hidden_dim=128, device="cpu"))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"method": "forest"}, "unknown method 'forest'"),
        ({"val_fraction": 0.5, "conformal_fraction": 0.4}, "sum to at most 0.8"),
        ({"batch_size": "big"}, "batch_size must be an integer of at least 1"),
        ({"cv": 1}, "cv must be an integer of at least 2"),
        ({"cv": 2.5}, "cv must be an integer"),
        ({"cv": True}, "cv must be an integer"),
        ({"n_members": 0}, "n_members must be an integer of at least 1"),
    ],
)
def test_settings_are_checked(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        JointRegressor(**settings)


def test_data_are_checked() -> None:
    with pytest.raises(TypeError, match="score must be a ConformalScore"):
        JointRegressor(score="hpd")  # type: ignore[arg-type]
    x, y = _data(100, 40)
    model = JointRegressor("gaussian", **TINY)
    for call in (model.predict, model.region):
        with pytest.raises(RuntimeError, match=r"call fit\(X, Y\) first"):
            call(x)
    with pytest.raises(RuntimeError, match=r"call fit\(X, Y\) first"):
        model.calibrate(x, y)
    with pytest.raises(RuntimeError, match=r"call fit\(X, Y\) first"):
        _ = model.n_parameters_
    text = pd.DataFrame(x.numpy()).assign(site="north")
    with pytest.raises(TypeError, match="X must hold numbers.*DataFrame"):
        model.fit(text, y)
    for a, b, message in (
        (x[:, 0], y, r"got X \(100,\) and Y \(100, 3\)"),
        (x[:60], y, r"got X \(60, 4\) and Y \(100, 3\)"),
        (torch.where(x > 2, math.inf, x), y, "X must be finite; fill the gaps"),
        (x, torch.where(y > 1, math.inf, y), "mark missing targets with NaN"),
        (x, torch.where(torch.arange(3) == 1, math.nan, y), "at least one observed value"),
        (x[:40], y[:40], "at least 50 rows"),
    ):
        with pytest.raises(ValueError, match=message):
            model.fit(a, b)
    with pytest.raises(ValueError, match="exceeds the 60 rows"):
        JointRegressor("gaussian", cv=61, **TINY).fit(x[:60], y[:60])
    few = torch.where((torch.arange(100) > 1)[:, None] & (torch.arange(3) == 1), math.nan, y)
    with pytest.raises(ValueError, match="at least 3 complete training rows"):
        JointRegressor("sklar", **TINY).fit(x, few)

    model.fit(x, y)
    for new, message in (
        (x[:5, :2], r"X must be \[n, 4\], got \(5, 2\)"),
        (x[0], r"got \(4,\); for a single row pass X\[None\]"),
        (torch.where(x[:5] > 1, math.nan, x[:5]), "of 5 rows hold NaN or inf"),
    ):
        for call in (model.predict, model.region):
            with pytest.raises(ValueError, match=message):
                call(new)
    with pytest.raises(ValueError, match="X must have 4 columns and Y 3, got 1 and 3"):
        model.calibrate(x[:, :1], y)
    for interest, message in (([5], r"target index 5 is outside \[0, 3\)"), ([0, 0], "distinct")):
        with pytest.raises(ValueError, match=message):
            model.region(x[:3], interest=interest)
    with pytest.raises(ValueError, match="needs at least 99: raise alpha, fit with cv=5"):
        model.region(x[:3], alpha=0.01)


@pytest.mark.parametrize(("method", "cv"), [("auto", None), ("gp", 2), ("energy", 2)])
def test_predictions_are_on_the_device_of_the_rows(method: Any, cv: int | None) -> None:
    x, y = _data(200, 41)
    settings = {**TINY, "device": DEVICE, "cv": cv}
    model = JointRegressor(method, n_members=1, **settings).fit(x.to(DEVICE), y.to(DEVICE))
    densities = []
    for rows in (x[:5].to(DEVICE), x[:5], x[:5].numpy()):
        pred, region = model.predict(rows), model.region(rows, alpha=0.2)
        out = [pred.mean, pred.sample((6,)), region.contains(y[:5])]
        if pred.has_density:
            out.append(pred.log_prob(y[:5]))
            densities.append(out[-1].cpu())
        assert {t.device for t in out} == {torch.as_tensor(rows).device}
        assert [tuple(t.shape) for t in out[:3]] == [(5, 3), (6, 5, 3), (5,)]
    for other in densities[1:]:
        torch.testing.assert_close(other, densities[0], rtol=1e-3, atol=1e-3)


def test_many_targets_from_the_energy_head() -> None:
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(3000, 3, generator=gen)
    factors = torch.tanh(x[:, :1]) + torch.randn(3000, 4, generator=gen) * (0.5 + x[:, 1:2].abs())
    y = factors @ torch.randn(4, 64, generator=gen) / 2 + 0.1 * torch.randn(3000, 64, generator=gen)
    model = JointRegressor("energy", max_epochs=30, patience=10, device="cpu").fit(x, y)
    pred = model.predict(x[:50])
    assert pred.sample((20,)).shape == (20, 50, 64)
    with MOMENTS.of(256):
        spectrum = torch.linalg.eigvalsh(pred.covariance_matrix)
    # Most of the predicted variance is in the four directions of the factors.
    assert float((spectrum[:, -4:].sum(-1) / spectrum.sum(-1)).mean()) > 0.8
