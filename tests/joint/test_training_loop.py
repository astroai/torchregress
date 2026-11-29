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
