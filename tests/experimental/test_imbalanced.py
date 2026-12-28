"""ConR against its formula, written with loops."""

from __future__ import annotations

import math
from functools import partial

import pytest
import torch

from torchregress.experimental.imbalanced import ConRLoss

F64 = torch.float64


def _batch(n: int = 24) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(0)
    y = 10 * torch.rand(n, dtype=F64)
    features = torch.randn(n, 5, dtype=F64, requires_grad=True)
    return features, y, y + 3 * torch.randn(n, dtype=F64), torch.rand(n, dtype=F64)


def _by_loops(features, y, p, eta, width: float, tau: float) -> torch.Tensor:
    s = torch.nn.functional.cosine_similarity(features[:, None], features[None], dim=-1)
    out = []
    for j in range(len(y)):
        others = [i for i in range(len(y)) if i != j]
        pos = [i for i in others if abs(y[i] - y[j]) < width]
        neg = [i for i in others if abs(y[i] - y[j]) >= width and abs(p[i] - p[j]) < width]
        if not pos or not neg:
            out.append(torch.zeros((), dtype=F64))
            continue
        pull = sum(math.exp(s[i, j] / tau) for i in pos)
        push = sum(eta[j] * abs(y[j] - y[q]) * math.exp(s[j, q] / tau) for q in neg)
        out.append(-torch.log(pull / (pull + push) / len(pos)))
    return torch.stack(out)


def test_conr_is_the_formula() -> None:
    features, y, p, w = _batch()
    loss = ConRLoss(1.0, temperature=0.3, push=0.5, reduction="none")
    want = _by_loops(features.detach(), y, p, 0.5 * w, 1.0, 0.3)
    assert 5 < int((want > 0).sum()) < len(y)  # some rows are no anchors
    close = partial(torch.testing.assert_close, rtol=1e-11, atol=1e-11)
    close(loss(features, y, weights=w, prediction=p).detach(), want)
    ones = _by_loops(features.detach(), y, p, 0.5 * torch.ones_like(w), 1.0, 0.3)
    close(loss(features, y[:, None], prediction=p[:, None]).detach(), ones)


def test_conr_masked_rows_do_not_exist() -> None:
    features, y, p, _ = _batch()
    keep = torch.arange(len(y)) % 4 > 0
    loss = ConRLoss(1.0)
    y_nan = torch.where(keep, y, math.nan)
    got = loss(features, y_nan, mask=keep, prediction=torch.where(keep, p, math.nan))
    torch.testing.assert_close(got, loss(features[keep], y[keep], prediction=p[keep]))
    (grad,) = torch.autograd.grad(got, features)
    assert bool(torch.isfinite(grad).all()) and float(grad[~keep].abs().max()) == 0.0


def test_conr_without_a_confused_pair_is_zero_with_zero_gradient() -> None:
    features, y, _, _ = _batch()
    value = ConRLoss(1.0)(features, y, prediction=y)
    (grad,) = torch.autograd.grad(value, features)
    assert value.item() == 0.0 and grad.abs().max().item() == 0.0


def test_conr_with_a_weight_of_zero() -> None:
    """Such a row pushes nothing away, but the others still pull it and push it."""
    features, y, p, w = _batch()
    loss, some = ConRLoss(1.0, reduction="none"), torch.arange(len(y)) % 5 > 0
    each = loss(features, y, weights=some * w, prediction=p)
    want = torch.where(some, loss(features, y, weights=w, prediction=p), 0.0)
    torch.testing.assert_close(each, want)
    (grad,) = torch.autograd.grad(each.sum(), features)
    assert bool(grad.isfinite().all())


def test_conr_needs_one_prediction_per_row() -> None:
    features, y, p, _ = _batch()
    with pytest.raises(ValueError, match=r"need features \[N, F\]"):
        ConRLoss(1.0)(features, y, prediction=p[:3])
