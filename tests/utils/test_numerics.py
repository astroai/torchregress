"""Numerical helpers against SciPy, NumPy and finite differences."""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
from scipy import special
from torch.distributions import Normal

from tests.accelerator import DEVICE
from torchregress.utils.numerics import (
    MAD_TO_SIGMA,
    clip,
    full_precision,
    interp,
    inverse_softplus,
    lbfgs,
    matvec,
    median,
    mills_ratio,
    normal_cdf,
    normal_icdf,
    normal_log_cdf,
    pinball,
    safe_cholesky,
    seeded,
    solve_root,
    to_tensor,
    units_of,
)

F64 = torch.float64

MASK = [[False, True], [False, False]]
TABLES = {
    "list": [[1.0, None], [3, True]],
    "masked": np.ma.array([[1.0, -999.0], [3.0, 1.0]], mask=MASK),
    "masked integers": np.ma.array([[1, -999], [3, 1]], mask=MASK, dtype=">i4"),
    "objects": np.array([[1.0, None], [3, True]], dtype=object),
    "pandas booleans": pd.DataFrame(
        {"a": [1.0, 3.0], "b": pd.array([None, True], dtype="boolean")}
    ),
    "pandas integers": pd.DataFrame({"a": [1, 3], "b": pd.array([None, 1], dtype="Int64")}),
    "polars": pl.DataFrame({"a": [1.0, 3.0], "b": [None, True]}),
}


@pytest.mark.parametrize("kind", TABLES)
def test_a_missing_value_of_a_table_is_nan(kind: str) -> None:
    want = torch.tensor([[1.0, math.nan], [3.0, 1.0]], dtype=F64)
    got = to_tensor(TABLES[kind])
    torch.testing.assert_close(got, want, rtol=0.0, atol=0.0, equal_nan=True)


def test_what_is_not_a_number_is_named() -> None:
    days = pd.Series(pd.to_datetime(["2026-12-27"]))
    for table, kind in ((["a", "b"], "strings"), (days, "datetime64")):
        with pytest.raises(TypeError, match=f"expected numbers, got an array of {kind}"):
            to_tensor(table)
    with pytest.raises(ValueError, match="could not convert string to float: 'x'"):
        to_tensor(pd.DataFrame({"a": [1.0], "b": ["x"]}))


def test_a_list_of_tensors_or_arrays_is_stacked() -> None:
    a, b = torch.arange(3.0, requires_grad=True), torch.ones(3)
    got = to_tensor((a, b))
    assert got.shape == (2, 3) and got.requires_grad
    assert torch.equal(to_tensor([a.detach().numpy(), b.numpy()]), got)


@pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
def test_full_precision(half: torch.dtype) -> None:
    @full_precision
    def gram(law: Normal, *, x: torch.Tensor) -> torch.Tensor:
        return (x.mT @ x) / law.variance  # 1e-8, which is 0 in float16

    x, loc, scale = torch.randn(5, 3, dtype=half), torch.zeros(3, dtype=half), torch.tensor(1e-4)
    law = Normal(loc, scale.to(half).expand(3))
    want = (x.float().mT @ x.float()) / law.scale.float().square()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(gram(law, x=x), want)
        assert (x.mT @ x).dtype == torch.bfloat16  # autocast is on again
    law = Normal(loc.to("meta"), 1.0, validate_args=False)
    assert gram(law, x=x.to("meta")).is_meta


@pytest.mark.parametrize("device", ["cpu", DEVICE])
def test_a_seeded_block_gives_the_random_state_back(device: str) -> None:
    def draw() -> list[float]:
        return torch.randn(3, device=device).tolist()

    torch.manual_seed(5)
    first, second = draw(), draw()
    torch.manual_seed(5)
    assert draw() == first
    with seeded(0):
        inside = draw()
    with seeded(None):  # from the caller's state
        assert draw() == second
    assert draw() == second
    with seeded(0):
        assert draw() == inside


@pytest.mark.parametrize(
    ("ours", "reference", "grid"),
    [
        (normal_cdf, special.ndtr, np.linspace(-37.0, 9.0, 47)),
        (normal_log_cdf, special.log_ndtr, np.linspace(-200.0, 9.0, 47)),
        (normal_icdf, special.ndtri, np.logspace(-300.0, -1e-12, 47)),
    ],
)
def test_normal_functions_match_scipy(ours, reference, grid: np.ndarray) -> None:
    x = torch.as_tensor(grid).requires_grad_()
    out = ours(x)
    np.testing.assert_allclose(out.detach().numpy(), reference(grid), rtol=1e-12)
    assert torch.isfinite(torch.autograd.grad(out.sum(), x)[0]).all()
    assert ours(x.detach().float()).dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_the_slope_of_the_normal_tail(dtype: torch.dtype) -> None:
    """phi / Phi, which is close to -z: that of torch.special.log_ndtr cancels, and in single
    precision ends at 0."""
    z = torch.tensor([-1e7, -1e4, -1000.0, -30.0, -1.0, 0.0, 2.0, 30.0], dtype=dtype)
    (slope,) = torch.autograd.grad(normal_log_cdf(z.requires_grad_()).sum(), z)
    want = math.sqrt(2 / math.pi) / special.erfcx(-z.detach().double().numpy() / math.sqrt(2))
    np.testing.assert_allclose(slope, want, rtol=8 * torch.finfo(dtype).eps, atol=1e-30)
    z = torch.tensor([-math.inf, math.inf], dtype=dtype, requires_grad=True)  # no slope there
    out = normal_log_cdf(z)
    assert out.tolist() == [-math.inf, 0.0]
    assert torch.autograd.grad(out.sum(), z)[0].tolist() == [0.0, 0.0]


def test_mills_ratio_neither_underflows_nor_cancels() -> None:
    z = torch.tensor([3.0, 0.0, -5.0, -40.0, -1e4, -1e9], dtype=F64)
    want = [special.ndtr(v) * math.sqrt(2 * math.pi) * math.exp(v * v / 2) for v in (3.0, 0, -5.0)]
    want += [(1 - 1 / 1600 + 3 / 1600**2 - 15 / 1600**3) / 40, (1 - 1e-8) * 1e-4, 1e-9]
    np.testing.assert_allclose(mills_ratio(z), want, rtol=1e-10)
    np.testing.assert_allclose(mills_ratio(z.float()), want, rtol=1e-6)


def test_lbfgs_turns_back_where_the_loss_is_not_finite() -> None:
    """The loss falls up to an edge at 3. torch's line search lengthens a step whose loss is nan
    until it overflows."""

    def edge(t: torch.Tensor) -> torch.Tensor:
        return torch.where(t < 3.0, -t, math.nan).sum() + 0.1 * (t - 2.0).square().sum()

    out = lbfgs(edge, torch.zeros(1), max_iter=50)
    assert 2.9 < float(out) < 3.0
    smooth = lbfgs(lambda t: (t - torch.tensor([1.0, -2.0])).cosh().sum(), torch.zeros(2))
    torch.testing.assert_close(smooth, torch.tensor([1.0, -2.0]), atol=1e-3, rtol=0)
    torch.testing.assert_close(lbfgs(lambda t: t.log().sum(), -torch.ones(1)), -torch.ones(1))


def test_inverse_softplus_round_trip() -> None:
    x = torch.logspace(-6, 3, 30, dtype=F64)
    torch.testing.assert_close(torch.nn.functional.softplus(inverse_softplus(x)), x)
    assert torch.isfinite(inverse_softplus(torch.tensor(500.0)))


def test_pinball_is_the_quantile_loss() -> None:
    y = torch.randn(4001, dtype=F64, generator=torch.Generator().manual_seed(0))
    for level in (0.1, 0.5, 0.9):
        candidates = y.sort().values
        loss = pinball(candidates[:, None], y[None], level).mean(1)
        assert candidates[loss.argmin()] == torch.quantile(y, level)
    q = pinball(torch.zeros(3, 2), torch.tensor([[1.0], [-1.0], [0.0]]), torch.tensor([0.1, 0.9]))
    torch.testing.assert_close(q, torch.tensor([[0.1, 0.9], [0.9, 0.1], [0.0, 0.0]]))


def test_interp_matches_numpy() -> None:
    gen = torch.Generator().manual_seed(0)
    xp = torch.randn(3, 7, dtype=F64, generator=gen).sort(1).values
    xp[0, 3] = xp[0, 2]  # a step
    fp = torch.randn(3, 7, dtype=F64, generator=gen)
    x = torch.cat([4 * torch.rand(3, 50, dtype=F64, generator=gen) - 2, xp[:, 4:]], 1)
    want = np.stack([np.interp(*(v.numpy() for v in row)) for row in zip(x, xp, fp, strict=True)])
    np.testing.assert_allclose(interp(x, xp, fp).numpy(), want, rtol=1e-12)
    shared = interp(x, xp[1], fp[1])  # one curve for x of any shape
    np.testing.assert_allclose(shared.numpy(), np.interp(x, xp[1], fp[1]), rtol=1e-12)
    x = torch.tensor([-1.0, 0.5, 1.5, 4.0], requires_grad=True)
    interp(x, torch.tensor([0.0, 1.0, 3.0]), torch.tensor([0.0, 2.0, 1.0])).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([0.0, 2.0, -0.5, 0.0]))
    fp = torch.tensor([-math.inf, -math.inf, 1.0, math.inf])  # infinite up to a knot that is not
    x = torch.tensor([-1.0, 0.5, 1.5, 2.0, 2.5, 4.0])
    want = [-math.inf, -math.inf, -math.inf, 1.0, math.inf, math.inf]
    assert interp(x, torch.arange(4.0), fp).tolist() == want


def test_a_limit_keeps_the_slope_of_a_value_that_meets_it() -> None:
    x = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.0], requires_grad=True)
    low, high = (torch.tensor(v, requires_grad=True) for v in (0.0, 1.0))
    for limits in ((0.0, 1.0), (low, high)):
        out = clip(x, *limits)
        assert out.tolist() == [0.0, 0.0, 0.5, 1.0, 1.0]
        (slope,) = torch.autograd.grad(out.sum(), x, retain_graph=True)
        assert slope.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]
    assert [float(g) for g in torch.autograd.grad(out.sum(), (low, high))] == [1.0, 1.0]
    knots, y = torch.tensor([0.0, 1.0, 3.0]), torch.tensor([0.0, 2.0, 1.0])
    at = knots.clone().requires_grad_()
    interp(at, knots, y).sum().backward()  # the piece before a knot, and none before the first
    assert at.grad is not None and at.grad.tolist() == [0.0, 2.0, -0.5]


@pytest.mark.parametrize("n", [1, 2, 5, 6])
def test_median_matches_numpy(n: int) -> None:
    x = torch.randn(3, n, dtype=F64, generator=torch.Generator().manual_seed(n))
    np.testing.assert_array_equal(median(x, dim=1).numpy(), np.median(x.numpy(), axis=1))
    assert median(x, dim=1, keepdim=True).shape == (3, 1)
    assert float(median(x)) == np.median(x.numpy())
    keep = torch.rand(3, n, generator=torch.Generator().manual_seed(1)) < 0.6
    masked = median(torch.where(keep, x, 1e9), dim=1, mask=keep)
    for row, seen, got in zip(x, keep, masked, strict=True):
        want = np.median(row[seen].numpy()) if seen.any() else math.nan
        np.testing.assert_equal(float(got), want)
    assert math.isnan(float(median(torch.empty(0))))


def test_the_units_of_columns() -> None:
    x = torch.tensor([[1.0, 1e-17, 3.0, 0.0], [2.0, 3e-17, 3.0, 0.0], [6.0, 5e-17, 3.0, 0.0]])
    loc, scale = units_of(x)
    close = partial(torch.testing.assert_close, rtol=1e-6, atol=0.0)
    close(loc, torch.tensor([3.0, 3e-17, 3.0, 0.0]))
    # The standard deviation, or the size of a constant column (1 for zeros).
    close(scale, torch.tensor([7**0.5, 2e-17, 3.0, 1.0]))
    close(units_of(x, still=1e-6)[1], torch.tensor([7**0.5, 2e-17, 3e-6, 1e-6]))
    close(units_of(x[:1])[1], torch.tensor([1.0, 1e-17, 3.0, 1.0]))  # one row does not vary
    # A sum of a tenth and rounding is no variation either.
    close(units_of(torch.tensor([[0.1 + 0.2], [0.3]], dtype=F64))[1], torch.tensor([0.3]).to(F64))
    seen = torch.tensor([[1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 1]], dtype=torch.bool)
    loc, scale = units_of(torch.where(seen, x, math.nan), seen)
    close(loc, torch.tensor([1.5, 4e-17, 3.0, 0.0]))
    close(scale, torch.tensor([0.5**0.5, 2**0.5 * 1e-17, 3.0, 1.0]))


def test_mad_constant() -> None:
    assert math.isclose(MAD_TO_SIGMA, 1.0 / special.ndtri(0.75), rel_tol=1e-15)


@pytest.mark.parametrize(
    ("rows", "draws"),
    [((), ()), ((), (5,)), ((4,), (4,)), ((4,), (2, 5, 4)), ((1,), (5, 4)), ((4, 2), (5, 4, 1))],
)
def test_products_and_solves_of_many_draws(rows: tuple[int, ...], draws: tuple[int, ...]) -> None:
    root = torch.randn(*rows, 3, 3, dtype=F64).tril(-1) + torch.eye(3)
    x = torch.randn(*draws, 3, dtype=F64)
    y = matvec(root, x)
    torch.testing.assert_close(y, (root @ x.unsqueeze(-1)).squeeze(-1))
    torch.testing.assert_close(solve_root(root, y), x.expand_as(y))
    y = matvec(root.mT, x)
    torch.testing.assert_close(solve_root(root.mT, y, upper=True), x.expand_as(y))


def test_safe_cholesky_touches_only_the_rows_that_fail() -> None:
    good = torch.tensor([[2.0, 0.5], [0.5, 1.0]], dtype=F64)
    singular = torch.ones(2, 2, dtype=F64)
    out = safe_cholesky(torch.stack([good, singular]))
    torch.testing.assert_close(out[0], torch.linalg.cholesky(good), rtol=0, atol=0)
    torch.testing.assert_close(out[1] @ out[1].T, singular, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="not positive definite"):
        safe_cholesky(torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=F64))
