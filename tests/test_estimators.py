"""``ConformalRegressor``: the conformal predictors behind the interface of scikit-learn."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
from scipy.sparse import csr_array
from sklearn.base import clone, is_regressor
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted
from torch.distributions import Distribution, Normal

from torchregress import ConformalRegressor, crps
from torchregress.conformal import CQR, CTI, CVPlus, DistributionalConformal, SplitConformal
from torchregress.distributions import QuantileDistribution, interval
from torchregress.joint import JointRegressor

TOOLS = {
    "conformal": lambda: ConformalRegressor(Ridge(), SplitConformal(0.2)),
    "joint": lambda: JointRegressor("gaussian", hidden_dim=16, max_epochs=20, device="cpu"),
}


def _data(n: int, seed: int, d: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Linear mean, noise that grows with ``|x_1|``."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, d))
    return X, X[:, 0] + (0.2 + 0.6 * np.abs(X[:, 1])) * rng.normal(size=n)


def _quantiles(level: float) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(loss="quantile", alpha=level, n_estimators=20, random_state=0)


def _gaussian(model, X) -> Normal:
    """A linear model with a known noise model."""
    return Normal(torch.tensor(model.predict(X)), torch.tensor(0.2 + 0.6 * np.abs(X[:, 1])))


def _assert_same(got, expected) -> None:
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_allclose(a, b.numpy(), rtol=0, atol=1e-12)


@pytest.fixture(scope="module")
def split():
    X, y = _data(900, 0)
    return (X[:400], y[:400]), (X[400:700], y[400:700]), X[700:]


# -- the same intervals as the predictors --------------------------------------


@pytest.mark.parametrize(
    "predictor, predict",
    [
        (None, None),
        (SplitConformal(0.2), _gaussian),
        (DistributionalConformal(0.2), _gaussian),
    ],
    ids=["points", "distributions", "distributional"],
)
def test_a_trained_model_gives_the_intervals_of_the_predictor(split, predictor, predict):
    (X, y), (Xc, yc), Xt = split
    model = LinearRegression().fit(X, y)
    cr = ConformalRegressor(model, predictor, predict=predict, prefit=True).fit(Xc, yc)
    predict = predict or (lambda m, X: torch.tensor(m.predict(X)))
    by_hand = copy.deepcopy(predictor or SplitConformal(0.1))
    by_hand.fit(predict(model, Xc), torch.tensor(yc))
    _assert_same(cr.predict_interval(Xt), interval(by_hand(predict(model, Xt))))
    assert cr.models_ == [model]


def test_two_quantile_models_with_cqr(split):
    (X, y), (Xc, yc), Xt = split
    models = [_quantiles(q).fit(X, y) for q in (0.1, 0.9)]

    def predict(X):
        return QuantileDistribution(
            [0.1, 0.9], torch.tensor(np.stack([m.predict(X) for m in models], axis=-1))
        )

    cr = ConformalRegressor(models, CQR(0.2), prefit=True).fit(Xc, yc)
    by_hand = CQR(0.2).fit(predict(Xc), torch.tensor(yc))
    _assert_same(cr.predict_interval(Xt), interval(by_hand(predict(Xt))))
    default = ConformalRegressor(models, prefit=True).fit(Xc, yc)
    assert isinstance(default.predictor_, CQR) and default.predictor_.alpha == 0.1
    points = ConformalRegressor(models, predict=lambda m, X: m[0].predict(X), prefit=True)
    assert isinstance(points.fit(Xc, yc).predictor_, SplitConformal)


def test_level_sets_from_a_forest(split):
    (X, y), (Xc, yc), Xt = split
    forest = RandomForestRegressor(30, min_samples_leaf=10, random_state=0).fit(X, y)

    def spread(forest, X):
        trees = np.stack([tree.predict(X) for tree in forest.estimators_])
        return Normal(torch.tensor(trees.mean(0)), torch.tensor(trees.std(0) + 0.3))

    cr = ConformalRegressor(forest, CTI(0.2), predict=spread, prefit=True).fit(Xc, yc)
    by_hand = CTI(0.2).fit(spread(forest, Xc), torch.tensor(yc))
    _assert_same(cr.predict_interval(Xt), interval(by_hand(spread(forest, Xt))))


@pytest.mark.parametrize("predict", [None, _gaussian], ids=["points", "distributions"])
def test_cv_equals_cv_plus_by_hand(split, predict):
    (X, y), _, Xt = split
    cr = ConformalRegressor(LinearRegression(), SplitConformal(0.2), predict=predict, cv=5, seed=3)
    cr.fit(X, y)
    predict = predict or (lambda m, X: torch.tensor(m.predict(X)))
    labels = np.empty(len(y), dtype=int)
    labels[np.random.default_rng(3).permutation(len(y))] = np.arange(len(y)) % 5
    models = [LinearRegression().fit(X[labels != k], y[labels != k]) for k in range(5)]
    order = np.argsort(labels, kind="stable")
    parts = [predict(m, X[labels == k]) for k, m in enumerate(models)]
    if isinstance(parts[0], Normal):
        oof = Normal(torch.cat([p.loc for p in parts]), torch.cat([p.scale for p in parts]))
    else:
        oof = torch.cat(parts)
    cv = CVPlus(SplitConformal(0.2)).fit(
        oof, torch.tensor(y[order]), folds=torch.tensor(labels[order])
    )
    _assert_same(cr.predict_interval(Xt), interval(cv([predict(m, Xt) for m in models])))
    assert len(cr.models_) == 5


@pytest.mark.parametrize("cv", [None, 4])
def test_a_torch_network_needs_no_detach(cv):
    class Network(torch.nn.Linear):
        def fit(self, X, y):
            return self

    def predict(network, X):
        return Normal(network(torch.as_tensor(X)).squeeze(-1), 1.0)

    X, y = _data(100, 4)
    network = Network(3, 1, dtype=torch.float64)
    cr = ConformalRegressor(network, SplitConformal(0.2), predict=predict, cv=cv).fit(X, y)
    assert all(np.isfinite(v).all() for v in (*cr.predict_interval(X), cr.predict(X)))


# -- the split -----------------------------------------------------------------


def test_the_calibration_rows_are_not_seen_by_the_model():
    class Memory:
        """Predicts the target of the rows it was trained on, and 0 elsewhere."""

        def fit(self, X, y):
            self.seen = dict(zip(X[:, 0].tolist(), y.tolist()))
            return self

        def predict(self, X):
            return np.array([self.seen.get(v, 0.0) for v in X[:, 0].tolist()])

    X, y = _data(200, 1)
    cr = ConformalRegressor(Memory(), SplitConformal(0.1), held_out=0.4).fit(X, y)
    held_out = np.array([v not in cr.models_[0].seen for v in X[:, 0].tolist()])
    assert held_out.sum() == 80
    rank = int(np.ceil(0.9 * 81))
    assert float(cr.predictor_.threshold_) == np.sort(np.abs(y[held_out]))[rank - 1]


@pytest.mark.parametrize(
    "predictor, predict, cv",
    [
        (SplitConformal(0.2), None, None),
        (SplitConformal(0.2), _gaussian, None),
        (SplitConformal(0.2), None, 10),
    ],
    ids=["points", "distributions", "cv"],
)
def test_coverage(predictor, predict, cv):
    hits = []
    for seed in range(40):
        X, y = _data(400, seed)
        cr = ConformalRegressor(LinearRegression(), predictor, predict=predict, cv=cv, seed=seed)
        lower, upper = cr.fit(X[:200], y[:200]).predict_interval(X[200:])
        hits.append(np.mean((lower <= y[200:]) & (y[200:] <= upper)))
    n_cal = 200 if cv else 50
    tolerance = 3 * np.sqrt(0.16 * (1 / n_cal + 1 / 200) / 40)
    assert 0.8 - tolerance < np.mean(hits) < 0.8 + 1 / 51 + tolerance


# -- rows, types and shapes ----------------------------------------------------


def test_row_arguments_follow_the_rows_held_out(split):
    (X, y), _, Xt = split
    groups = (X[:, 2] > 0).astype(int)
    weights = np.exp(X[:, 0])
    model = LinearRegression()
    cr = ConformalRegressor(model, SplitConformal(0.2)).fit(X, y, groups=groups, weights=weights)
    assert not hasattr(model, "coef_")  # a copy was trained
    held_out = np.random.default_rng(0).permutation(len(y))[:100]
    by_hand = SplitConformal(0.2).fit(
        torch.tensor(cr.models_[0].predict(X[held_out])),
        torch.tensor(y[held_out]),
        groups=torch.tensor(groups[held_out]),
        weights=torch.tensor(weights[held_out]),
    )
    new = {"groups": (Xt[:, 2] > 0).astype(int), "test_weights": np.exp(Xt[:, 0])}
    expected = by_hand(
        torch.tensor(cr.models_[0].predict(Xt)), **{k: torch.tensor(v) for k, v in new.items()}
    )
    _assert_same(cr.predict_interval(Xt, **new), interval(expected))


@pytest.mark.parametrize("cv", [None, 4])
def test_data_frames_and_several_targets(split, cv):
    (X, y), _, Xt = split
    frame = pd.DataFrame(X, columns=["a", "b", "c"], index=np.arange(len(X))[::-1])
    targets = pd.DataFrame({"y": y, "z": -2 * y})
    cr = ConformalRegressor(LinearRegression(), SplitConformal(0.2, per_target=True), cv=cv)
    lower, upper = cr.fit(frame, targets).predict_interval(
        pd.DataFrame(Xt, columns=["a", "b", "c"])
    )
    assert lower.shape == upper.shape == (len(Xt), 2)
    np.testing.assert_allclose(-2 * lower[:, 0], upper[:, 1], atol=1e-9)
    same = ConformalRegressor(LinearRegression(), SplitConformal(0.2), cv=cv).fit(X, y)
    np.testing.assert_allclose(lower[:, 0], same.predict_interval(Xt)[0], atol=1e-9)


@pytest.mark.parametrize("cv", [None, 4])
@pytest.mark.parametrize("make", [csr_array, pl.DataFrame, torch.tensor, np.ndarray.tolist])
def test_the_model_gets_rows_of_the_kind_that_was_given(split, make, cv):
    (X, y), _, Xt = split

    class Checked(LinearRegression):
        def fit(self, X, y):
            assert isinstance(X, np.ndarray if make is np.ndarray.tolist else type(make(Xt)))
            return super().fit(X, y)

    lower, _ = ConformalRegressor(Checked(), cv=cv).fit(make(X), y).predict_interval(make(Xt))
    want, _ = ConformalRegressor(LinearRegression(), cv=cv).fit(X, y).predict_interval(Xt)
    np.testing.assert_allclose(lower, want, atol=1e-9)


def test_point_predictions_are_the_means(split):
    (X, y), (Xc, yc), Xt = split
    model = LinearRegression().fit(X, y)
    cr = ConformalRegressor(model, prefit=True).fit(Xc, yc)
    np.testing.assert_allclose(cr.predict(Xt), model.predict(Xt), atol=1e-9)


# -- errors --------------------------------------------------------------------


def test_errors(split):
    (X, y), _, Xt = split
    model = LinearRegression()
    with pytest.raises(RuntimeError, match="must be fitted before use"):
        ConformalRegressor(model).predict_interval(Xt)
    with pytest.raises(ValueError, match="cv= trains a model per fold"):
        ConformalRegressor(model, cv=5, prefit=True)
    with pytest.raises(ValueError, match="held_out must lie in"):
        ConformalRegressor(model, held_out=1.0)
    with pytest.raises(TypeError, match="cv= does not combine with groups"):
        ConformalRegressor(model, cv=5).fit(X, y, groups=np.zeros(len(y)))
    with pytest.raises(ValueError, match="cv must lie between 2 and 400"):
        ConformalRegressor(model, cv=1).fit(X, y)
    with pytest.raises(ValueError, match="X and y must have the same rows, got 400 and 300"):
        ConformalRegressor(model).fit(X, y[:300])
    with pytest.raises(ValueError, match="groups and y must have the same rows, got 401 and 400"):
        ConformalRegressor(model).fit(X, y, groups=[0] * 401)


@pytest.mark.parametrize("name", TOOLS)
def test_tools_of_scikit_learn(name):
    """A frame with gaps and text, in a pipeline, scored by cross-validation and tuned."""
    X, y = _data(300, 5, d=2)
    table = pd.DataFrame({"a": X[:, 0], "b": X[:, 1], "site": np.where(y > 0, "north", "south")})
    table.loc[::7, "b"] = np.nan
    fill = make_column_transformer(
        (SimpleImputer(add_indicator=True), ["a", "b"]),
        (OneHotEncoder(sparse_output=False), ["site"]),
    )
    pipeline = make_pipeline(fill, TOOLS[name]())

    def score(model, X, y):
        pred = model.predict(X)
        y = torch.as_tensor(np.asarray(y))
        if isinstance(pred, Distribution):
            return -float(crps(pred, y[:, None]))
        return -float((torch.as_tensor(pred) - y).abs().mean())

    assert is_regressor(pipeline)
    scores = cross_val_score(pipeline, table, y, cv=2, scoring=score)
    assert np.isfinite(scores).all() and scores.min() > -1.0
    default = cross_val_score(pipeline, table, y, cv=2)  # R2 of the means
    assert default.min() > 0.5
    step = {"joint": "jointregressor__n_blocks", "conformal": "conformalregressor__model__alpha"}
    search = GridSearchCV(pipeline, {step[name]: [1, 2]}, scoring=score, cv=2).fit(table, y)
    assert set(search.best_params_) == {step[name]}
    check_is_fitted(search.best_estimator_[-1])
    with pytest.raises(NotFittedError):
        check_is_fitted(TOOLS[name]())


def test_the_score_is_the_r2_of_scikit_learn():
    X, y = _data(300, 5, d=2)
    y = pd.DataFrame({"u": y, "v": X[:, 0] ** 2})
    w = np.random.default_rng(0).uniform(size=300)
    joint = JointRegressor("gaussian", hidden_dim=16, max_epochs=5).fit(X, y)
    trees = ConformalRegressor(RandomForestRegressor(20, random_state=0)).fit(X, y)
    means = joint.predict(X).mean.cpu().numpy()
    for model, pred in ((joint, means), (trees, trees.predict(X))):
        assert model.score(X, y) == pytest.approx(r2_score(y, pred), abs=1e-6)
        assert model.score(X, y, w) == pytest.approx(r2_score(y, pred, sample_weight=w), abs=1e-6)
    seen = X[:, 0] < 0.8  # the others lack the first target
    by_target = r2_score(y["u"][seen], means[seen, 0]), r2_score(y["v"], means[:, 1])
    score = joint.score(X, y.assign(u=y["u"].where(seen)))
    assert score == pytest.approx(np.mean(by_target), abs=1e-6)


def test_parameters_are_kept_as_given():
    cr = ConformalRegressor(Ridge(alpha=3.0), predict=_gaussian, held_out=0.5)
    copy_ = clone(cr)
    assert copy_.get_params(deep=False)["predict"] is _gaussian and copy_.predictor is None
    assert copy_.get_params()["model__alpha"] == 3.0 and copy_.model is not cr.model
    copy_.set_params(model__alpha=2.0, held_out=0.3)
    assert (copy_.model.alpha, copy_.held_out, cr.model.alpha) == (2.0, 0.3, 3.0)
    assert repr(ConformalRegressor(Ridge(), seed=3)) == "ConformalRegressor(model=Ridge(), seed=3)"
    with pytest.raises(TypeError, match="colour"):
        cr.set_params(colour="red")
    joint = clone(JointRegressor("flow", hidden_dim=64, seed=5))
    assert (joint.method, joint.hidden_dim, joint.seed, joint.device) == ("flow", 64, 5, None)
