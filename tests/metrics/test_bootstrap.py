"""Bootstrap intervals over blocks of correlated rows."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from torchregress.metrics import block_bootstrap_ci


def test_draws_take_whole_blocks() -> None:
    blocks = np.array(["a", "c", "a", "b", "c", "c"])
    taken = []
    block_bootstrap_ci(lambda rows: taken.append(blocks[rows]) or 0.0, blocks, n_boot=60, seed=1)
    assert sorted(taken[0]) == sorted(blocks)  # first the value on all rows
    counts = torch.tensor([[int((draw == b).sum()) for b in "abc"] for draw in taken[1:]])
    assert bool((counts % torch.tensor([2, 1, 3]) == 0).all())
    assert bool(((counts // torch.tensor([2, 1, 3])).sum(1) == 3).all())


def test_error_of_a_mean() -> None:
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(400, generator=generator, dtype=torch.float64)
    out = block_bootstrap_ci(lambda rows: x[rows].mean(), range(400))
    error = float(x.std()) / 20
    assert float(out["value"]) == pytest.approx(float(x.mean()))
    assert float(out["se"]) == pytest.approx(error, rel=0.06)
    assert float(out["upper"] - out["lower"]) == pytest.approx(2 * 1.96 * error, rel=0.08)
    again = block_bootstrap_ci(lambda rows: x[rows].mean(), range(400))
    assert out == again and out["value"].shape == () and int(out["n_blocks"]) == 400


def test_interval_widens_for_correlated_blocks() -> None:
    rng = np.random.default_rng(0)
    blocks = np.repeat(np.arange(40), 25)
    x = rng.normal(size=40)[blocks] + 0.1 * rng.normal(size=blocks.size)
    blocked = block_bootstrap_ci(lambda rows: x[rows].mean(), blocks, n_boot=400)
    alone = block_bootstrap_ci(lambda rows: x[rows].mean(), np.arange(x.size), n_boot=400)
    assert blocked["lower"] < x.mean() < blocked["upper"]
    # Treating rows as independent understates the error about five-fold here.
    assert blocked["se"] > 3 * alone["se"]


def test_vector_statistics_paired_differences_and_empty_subsets() -> None:
    rng = np.random.default_rng(3)
    blocks = np.repeat(np.arange(30), 10)
    a = rng.normal(size=blocks.size) + rng.normal(size=30)[blocks]
    b = a + 0.2  # the same rows, a fixed offset: the paired difference is exact
    out = block_bootstrap_ci(
        lambda rows: [a[rows].mean(), b[rows].mean(), (b[rows] - a[rows]).mean()],
        torch.as_tensor(blocks),
        n_boot=200,
    )
    assert out["value"].shape == (3,)
    assert float(out["lower"][2]) == pytest.approx(0.2) == float(out["upper"][2])
    assert out["se"][0] > 0.05
    empty = block_bootstrap_ci(
        lambda rows: math.nan if not (blocks[rows] == 0).any() else 1.0, blocks, n_boot=100
    )
    assert 0 < int(empty["n_finite"]) < 100 and float(empty["lower"]) == 1.0


def test_wrong_arguments() -> None:
    for blocks, more in (([], {}), ([1, 2], {"alpha": 1.5}), ([1, 2], {"n_boot": 1})):
        with pytest.raises(ValueError, match="empty|alpha|n_boot"):
            block_bootstrap_ci(lambda rows: 0.0, blocks, **more)
