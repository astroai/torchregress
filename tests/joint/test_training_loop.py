"""The training loop shared by ``torchregress.joint``: early stopping, averaged weights,
skipped batches and CUDA graphs."""

from __future__ import annotations

from typing import Any, Optional

import pytest
import torch
from torch import Tensor, nn
from torch.optim.optimizer import register_optimizer_step_post_hook

import torchregress.joint._common as common
from tests.accelerator import DEVICE
from torchregress.joint._common import train


def _problem(seed: int = 0) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(400, 3, generator=gen)
    y = x @ torch.tensor([[1.0], [-2.0], [0.5]]) + 0.1 * torch.randn(400, 1, generator=gen)
    return x, y


def test_the_model_is_a_weighted_mean_of_all_steps() -> None:
    """Step ``t`` of ``T`` has a weight proportional to ``t (t + 1) ... (t + k - 2)``, the
    polynomial averaging of Shamir and Zhang (2013); the validation sees that mean."""
    x, y = _problem()
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
    steps: list[list[Tensor]] = []
    hook = register_optimizer_step_post_hook(
        lambda *_: steps.append([t.detach().clone() for t in model.state_dict().values()])
    )
    seen: list[Tensor] = []

    def val_loss() -> Tensor:
        seen.append(model[0].weight.detach().clone())
        return -torch.tensor(float(len(seen)))  # the last epoch is the best

    try:
        train(
            model,
            lambda idx: (model(x[idx]) - y[idx]).square().mean(),
            300,
            val_loss,
            max_epochs=3,
            patience=5,
            batch_size=32,
            lr=1e-1,
            generator=torch.Generator().manual_seed(1),
        )
    finally:
        hook.remove()
    t = torch.arange(1.0, len(steps) + 1, dtype=torch.float64)
    share = torch.stack([t + i for i in range(common._RECENT - 1)]).log().sum(0).softmax(0)
    for name, got, *all_steps in zip(
        model.state_dict(), model.state_dict().values(), *steps, strict=True
    ):
        if got.is_floating_point():  # the parameters and the statistics of the batches
            want = torch.einsum("t,t...->...", share, torch.stack(all_steps).double())
            torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-6, msg=name)
    assert len(steps) == 30 and torch.equal(seen[-1], model[0].weight)


def _fit(skip_every: int, **kw: Any) -> tuple[Any, nn.Linear, list[Tensor], list[Tensor]]:
    """Train a linear model with a NaN loss on every batch whose first position is a multiple
    of ``skip_every``; also returns the batches and the weights after each step."""
    x, y = _problem()
    torch.manual_seed(0)
    model = nn.Linear(3, 1)
    batches: list[Tensor] = []
    weights: list[Tensor] = []

    def batch_loss(idx: Tensor) -> Tensor:
        batches.append(idx)
        loss = (model(x[idx]) - y[idx]).square().mean()
        return loss * float("nan") if int(idx[0]) % skip_every == 0 else loss

    hook = register_optimizer_step_post_hook(
        lambda *_: weights.append(model.weight.detach().clone())
    )
    try:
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
            **kw,
        )
    finally:
        hook.remove()
    return result, model, batches, weights


@pytest.mark.parametrize("clip_norm", [None, 0.5])
def test_the_steps_are_those_of_a_plain_loop_without_the_skipped_batches(
    clip_norm: Optional[float],
) -> None:
    with pytest.warns(RuntimeWarning, match="skipped"):
        result, _, batches, weights = _fit(5, weight_decay=1e-3, clip_norm=clip_norm)
    x, y = _problem()
    torch.manual_seed(0)
    plain = nn.Linear(3, 1)
    opt = torch.optim.AdamW(plain.parameters(), lr=1e-2, weight_decay=1e-3)
    for idx, weight in zip(batches, weights, strict=True):
        if int(idx[0]) % 5:
            opt.zero_grad()
            (plain(x[idx]) - y[idx]).square().mean().backward()
            if clip_norm is not None:
                nn.utils.clip_grad_norm_(plain.parameters(), clip_norm)
            opt.step()
        torch.testing.assert_close(weight, plain.weight, rtol=1e-5, atol=1e-6)
    skipped = sum(int(idx[0]) % 5 == 0 for idx in batches)
    assert result.n_skipped == skipped > 0 and result.n_steps == len(batches) - skipped


def test_training_raises_when_every_batch_is_skipped() -> None:
    with pytest.raises(RuntimeError, match="not finite on any"):
        _fit(1)


def test_training_on_the_accelerator_skips_non_finite_batches() -> None:
    x, y = (t.to(DEVICE) for t in _problem())
    torch.manual_seed(0)
    model = nn.Linear(3, 1).to(DEVICE)

    def batch_loss(idx: Tensor) -> Tensor:
        idx = idx.to(DEVICE)
        loss = (model(x[idx]) - y[idx]).square().mean()
        # a Python branch: torch.where would give NaN gradients on the finite branch too
        return loss * float("nan") if int(idx[0]) % 5 == 0 else loss

    with pytest.warns(RuntimeWarning, match="skipped"):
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
    assert 0 < result.n_skipped < result.n_steps
    assert all(bool(torch.isfinite(p).all()) for p in model.parameters())


def _fit_graphed(graphs: bool, monkeypatch: pytest.MonkeyPatch, sync_in_loss: bool):
    monkeypatch.setattr(common, "_CUDA_GRAPHS", graphs)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4096, 5, generator=gen).to(DEVICE)
    y = x[:, :2].sin() + 0.1 * torch.randn(4096, 2, generator=gen).to(DEVICE)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 4)).to(DEVICE)

    def batch_loss(idx: Tensor) -> Tensor:
        r = idx.to(DEVICE)
        out = model(x[r])
        mu, log_s = out[:, :2], out[:, 2:].clamp(-5, 5)
        loss = (0.5 * ((y[r] - mu) / log_s.exp()).square() + log_s).mean()
        if sync_in_loss:
            loss.item()  # a host read: the step cannot be captured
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


def test_cuda_graph_steps_train_the_same_model_as_eager_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eager, r_eager = _fit_graphed(False, monkeypatch, sync_in_loss=False)
    graphed, r_graph = _fit_graphed(True, monkeypatch, sync_in_loss=False)
    assert r_graph.graphed is (DEVICE == "cuda") and not r_eager.graphed
    assert r_eager.n_steps == r_graph.n_steps and r_eager.best_epoch == r_graph.best_epoch
    for a, b in zip(eager.parameters(), graphed.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_a_step_that_cannot_be_captured_trains_eagerly(monkeypatch: pytest.MonkeyPatch) -> None:
    eager, r_eager = _fit_graphed(False, monkeypatch, sync_in_loss=True)
    fallback, r_fall = _fit_graphed(True, monkeypatch, sync_in_loss=True)
    assert not r_fall.graphed and r_fall.n_steps == r_eager.n_steps
    for a, b in zip(eager.parameters(), fallback.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    ("covariance", "max_std"),
    [("full", 3.0), ("diagonal", (1.0, 2.0, 30.0))],
)
def test_mixture_density_losses_are_captured(covariance: str, max_std: object) -> None:
    """MDN steps (full precision factors with a spread bound, diagonal with per-target
    bounds) stay capturable: no host copies or reads inside the loss. A loss whose bound is a
    number need not move to the device."""
    from torchregress.losses import MixtureDensityLoss

    bound = torch.tensor(max_std) if isinstance(max_std, tuple) else max_std
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4096, 4, generator=gen).to(DEVICE)
    y = torch.randn(4096, 3, generator=gen).to(DEVICE)
    mdn = MixtureDensityLoss(3, 3, covariance, max_std=bound)
    if isinstance(bound, Tensor):
        mdn.to(DEVICE)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, mdn.n_outputs))
    net = net.to(DEVICE)

    def batch_loss(idx: Tensor) -> Tensor:
        r = idx.to(DEVICE)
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
    assert result.graphed is (DEVICE == "cuda")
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
