"""fit_tabular: Muon optimizer option and the AdaQR / HL-Gauss output layouts."""

import numpy as np
import pytest
import torch

from torchregress.losses import AdaptiveQuantileLoss, BinnedDensityLoss, WeightedMSELoss
from torchregress.models import TabularMLP, fit_tabular
from torchregress.models.training import _muon_split


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=n)
    return X, y


def test_muon_split_keeps_head_and_biases_on_adamw():
    model = TabularMLP(4, 1, hidden=(16, 16))
    muon, other = _muon_split(model)
    assert muon and all(p.ndim == 2 for p in muon)
    assert id(model.head.weight) not in {id(p) for p in muon}
    assert {id(p) for p in muon}.isdisjoint({id(p) for p in other})
    assert len(muon) + len(other) == len(list(model.parameters()))


@pytest.mark.parametrize("scheduler", ["onecycle", "cosine", "none"])
def test_muon_trains(scheduler):
    X, y = _data()
    torch.manual_seed(0)
    fit = fit_tabular(
        TabularMLP(4, 1, hidden=(32, 32)),
        WeightedMSELoss(),
        X,
        y,
        epochs=15,
        optimizer="muon",
        scheduler=scheduler,
    )
    assert fit.history["train_loss"][-1] < fit.history["train_loss"][0]
    assert np.isfinite(fit.best_val_loss)


def test_unknown_optimizer():
    X, y = _data(50)
    with pytest.raises(ValueError, match="unknown optimizer"):
        fit_tabular(TabularMLP(4, 1), WeightedMSELoss(), X, y, epochs=1, optimizer="sgd")


def test_adaptive_quantile_layout_maps_scale_by_std():
    X, y = _data()
    y = 50.0 + 10.0 * y
    loss = AdaptiveQuantileLoss(9)
    torch.manual_seed(0)
    fit = fit_tabular(TabularMLP(4, 10, hidden=(32,)), loss, X, y, epochs=10)
    assert fit.output_layout == "location_scale"
    out = fit.predict(X)
    z = fit.model(torch.as_tensor(fit.preprocessor.transform(X), dtype=torch.float32)).detach()
    sd, mu = fit.target_std, fit.target_mean
    assert torch.allclose(out[:, :-1], z[:, :-1] * sd + mu, atol=1e-4)
    assert torch.allclose(out[:, -1:], z[:, -1:] * sd, atol=1e-4)
    point = loss.point_prediction(out)
    assert abs(float(point.mean()) - float(np.mean(y))) < 5.0


def test_binned_density_layout_returns_logits():
    X, y = _data()
    edges = torch.linspace(-4, 4, 41)
    loss = BinnedDensityLoss(edges, sigma=0.75 * 0.2)
    torch.manual_seed(0)
    fit = fit_tabular(TabularMLP(4, 40, hidden=(32,)), loss, X, y, epochs=100)
    assert fit.output_layout == "none"
    logits = fit.predict(X)
    point = loss.mean(logits) * fit.target_std + fit.target_mean
    rmse = float(((point.numpy() - np.sin(X[:, 0])) ** 2).mean() ** 0.5)
    assert rmse < 0.2
