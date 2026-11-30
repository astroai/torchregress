"""The shared training loop of ``torchregress.joint``: early stopping, skipped batches,
and the accelerator path that takes a step without a host sync."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

import torchregress.joint._common as common
from torchregress.joint._common import train


def _problem(seed: int = 0) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(400, 3, generator=gen)
    y = x @ torch.tensor([[1.0], [-2.0], [0.5]]) + 0.1 * torch.randn(400, 1, generator=gen)
    return x, y


def _fit(skip_every: int, deferred: bool, monkeypatch: pytest.MonkeyPatch, **kw: object):
    """Train a linear model; every batch whose first position is a multiple of
    ``skip_every`` returns a NaN loss."""
    devices = ("cuda", "mps", "cpu") if deferred else ("cuda", "mps")
    monkeypatch.setattr(common, "_DEFERRED_DEVICES", devices)
    x, y = _problem()
    torch.manual_seed(0)
    model = nn.Linear(3, 1)
    calls: list[int] = []

    def batch_loss(idx: Tensor) -> Tensor:
        calls.append(int(idx[0]))
        loss = (model(x[idx]) - y[idx]).square().mean()
        if skip_every and int(idx[0]) % skip_every == 0:
            return loss * float("nan")
        return loss

    result = train(
        model,
        batch_loss,
        300,
        lambda: (model(x[300:]) - y[300:]).square().mean(),
        max_epochs=20,
        patience=50,
        batch_size=32,
        lr=1e-2,
        generator=torch.Generator().manual_seed(1),
        skip_nonfinite=True,
        **kw,  # type: ignore[arg-type]
    )
    return model, result, calls


@pytest.mark.parametrize("optimizer", ["adam", "adamw"])
def test_deferred_path_skips_the_same_batches_and_trains_the_same_model(
    monkeypatch: pytest.MonkeyPatch, optimizer: str
) -> None:
    with pytest.warns(RuntimeWarning, match="skipped"):
        plain, r_plain, c_plain = _fit(
            5, False, monkeypatch, optimizer=optimizer, weight_decay=1e-3
        )
    with pytest.warns(RuntimeWarning, match="skipped"):
        fused, r_fused, c_fused = _fit(5, True, monkeypatch, optimizer=optimizer, weight_decay=1e-3)
    assert c_plain == c_fused  # same permutations, same batches
    assert r_plain.n_skipped == r_fused.n_skipped > 0
    assert r_plain.n_steps == r_fused.n_steps
    assert r_plain.best_epoch == r_fused.best_epoch
    for a, b in zip(plain.parameters(), fused.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_deferred_path_raises_when_every_batch_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="not finite on any"):
        _fit(1, True, monkeypatch)


def test_deferred_path_warns_about_skipped_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.warns(RuntimeWarning, match="skipped"):
        _fit(7, True, monkeypatch)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device")
def test_mps_training_skips_non_finite_batches() -> None:
    with pytest.warns(RuntimeWarning, match="skipped"):
        model, result, _ = _fit_on("mps")
    assert 0 < result.n_skipped < result.n_steps
    assert all(bool(torch.isfinite(p).all()) for p in model.parameters())


def _fit_on(device: str):
    x, y = (t.to(device) for t in _problem())
    torch.manual_seed(0)
    model = nn.Linear(3, 1).to(device)

    def batch_loss(idx: Tensor) -> Tensor:
        idx = idx.to(device)
        loss = (model(x[idx]) - y[idx]).square().mean()
        # a Python branch: torch.where would give NaN gradients on the finite branch too
        return loss * float("nan") if int(idx[0]) % 5 == 0 else loss

    result = train(
        model,
        batch_loss,
        300,
        lambda: (model(x[300:]) - y[300:]).square().mean(),
        max_epochs=10,
        patience=50,
        batch_size=32,
        lr=1e-2,
        generator=torch.Generator().manual_seed(1),
        skip_nonfinite=True,
    )
    return model, result, None


def _cuda_device() -> str:
    import os

    return os.environ.get("TORCHREGRESS_PARITY_DEVICE", "cuda")


def _fit_graphed(device: str, graphs: bool, monkeypatch: pytest.MonkeyPatch, sync_in_loss: bool):
    monkeypatch.setattr(common, "_CUDA_GRAPHS", graphs)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4096, 5, generator=gen).to(device)
    y = (x[:, :2].sin() + 0.1 * torch.randn(4096, 2, generator=gen).to(device)).to(device)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 4)).to(device)

    def batch_loss(idx: Tensor) -> Tensor:
        r = idx.to(device)
        out = model(x[r])
        mu, log_s = out[:, :2], out[:, 2:].clamp(-5, 5)
        loss = (0.5 * ((y[r] - mu) / log_s.exp()).square() + log_s).mean()
        if sync_in_loss:
            float(loss)  # a host read: the step cannot be captured
        return loss

    result = train(
        model,
        batch_loss,
        3500,
        lambda: (model(x[3500:])[:, :2] - y[3500:]).square().mean(),
        max_epochs=6,
        patience=50,
        batch_size=128,
        lr=3e-3,
        generator=torch.Generator().manual_seed(1),
        clip_norm=10.0,
        skip_nonfinite=True,
    )
    return model, result


@pytest.mark.cuda
def test_cuda_graph_steps_train_the_same_model_as_eager_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = _cuda_device()
    eager, r_eager = _fit_graphed(device, False, monkeypatch, sync_in_loss=False)
    graphed, r_graph = _fit_graphed(device, True, monkeypatch, sync_in_loss=False)
    assert r_graph.graphed is (device == "cuda") and not r_eager.graphed
    assert r_eager.n_steps == r_graph.n_steps and r_eager.best_epoch == r_graph.best_epoch
    for a, b in zip(eager.parameters(), graphed.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.cuda
def test_a_step_that_cannot_be_captured_trains_eagerly(monkeypatch: pytest.MonkeyPatch) -> None:
    device = _cuda_device()
    eager, r_eager = _fit_graphed(device, False, monkeypatch, sync_in_loss=True)
    fallback, r_fall = _fit_graphed(device, True, monkeypatch, sync_in_loss=True)
    assert not r_fall.graphed and r_fall.n_steps == r_eager.n_steps
    for a, b in zip(eager.parameters(), fallback.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("covariance", "max_std"),
    [("full", 3.0), ("diagonal", (1.0, 2.0, 30.0))],
)
def test_mixture_density_losses_are_captured(covariance: str, max_std: object) -> None:
    """MDN steps (full precision factors with a spread bound, diagonal with per-target
    bounds) stay capturable: no host copies or reads inside the loss."""
    from torchregress.losses import MixtureDensityLoss

    device = _cuda_device()
    bound = torch.tensor(max_std) if isinstance(max_std, tuple) else max_std
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4096, 4, generator=gen).to(device)
    y = torch.randn(4096, 3, generator=gen).to(device)
    mdn = MixtureDensityLoss(
        n_components=3, n_features=3, covariance_type=covariance, max_std=bound
    )
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, mdn.expected_output_size))
    net = net.to(device)

    def batch_loss(idx: Tensor) -> Tensor:
        r = idx.to(device)
        return mdn(net(x[r]), y[r])

    result = train(
        net,
        batch_loss,
        3500,
        lambda: mdn(net(x[3500:]), y[3500:]),
        max_epochs=3,
        patience=50,
        batch_size=128,
        lr=1e-3,
        generator=torch.Generator().manual_seed(1),
        skip_nonfinite=True,
    )
    assert result.graphed is (device == "cuda")
    assert result.n_skipped == 0 and all(bool(torch.isfinite(p).all()) for p in net.parameters())


def test_a_validation_loss_never_finite_raises_instead_of_keeping_the_initial_state() -> None:
    x, y = _problem()
    model = nn.Linear(3, 1)
    with pytest.raises(RuntimeError, match="validation loss was not finite"):
        train(
            model,
            lambda idx: (model(x[idx]) - y[idx]).square().mean(),
            300,
            lambda: torch.tensor(float("nan")),
            max_epochs=3,
            patience=5,
            batch_size=32,
            lr=1e-2,
            generator=torch.Generator().manual_seed(1),
        )
