"""The incomplete beta function, and the Student-t CDF with one number of degrees of freedom per
element, on an accelerator."""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest
import torch
from scipy import special, stats

from tests.accelerator import DEVICE
from torchregress.distributions import SkewT, _special

F64 = torch.float64
DF = [1.0 + 1e-6, 1.1, 2.0, 3.0, 10.0, 100.0, 1e3]


def _grid(df: float) -> np.ndarray:
    """The centre, the tails, and points around the switch between the two series."""
    u = 1.5 / (0.5 * df + 2.5)
    switch = math.sqrt(df * u / (1.0 - u)) * (1.0 + np.linspace(-1e-2, 1e-2, 201))
    tail = np.logspace(-8, 6, 281)
    x = np.concatenate([np.linspace(-30, 30, 1201), tail, -tail, switch, -switch, [0.0]])
    return x[stats.t.logcdf(x, df) > -700.0]  # where scipy's own value is exact


@pytest.mark.parametrize("a", [1e-3, 0.5, 30.0, 1e4, 1e8])
@pytest.mark.parametrize("b", [1e-3, 0.5, 30.0, 1e4, 1e8])
def test_incomplete_beta_matches_scipy(a, b) -> None:
    mean, std = a / (a + b), math.sqrt(a / (a + b) * b / (a + b) / (a + b + 1.0))
    x = mean + std * np.linspace(-9.0, 9.0, 61)
    x = np.concatenate([[0.0, 1e-9, 0.5, 1.0 - 1e-9, 1.0], x[(x > 0.0) & (x < 1.0)]])
    args = [torch.as_tensor(v, dtype=F64, device=DEVICE) for v in (a, b, x, 1.0 - x)]
    # Against 40 digits, scipy's own error is up to 1.4e-9 (a = 30, b = 1e8). Where its long double
    # has 64 bits, as on Apple silicon, it grows like a + b.
    tol = 5e-9 + 2e-16 * (a + b)
    for upper, exact in ((False, special.betainc), (True, special.betaincc)):
        want = torch.from_numpy(exact(a, b, x))
        got = _special._reg_inc_beta(*args, upper=upper).cpu()
        torch.testing.assert_close(got, want, rtol=tol, atol=1e-290)
        log = _special._reg_inc_beta(*args, upper=upper, log=True).cpu()
        seen = want > 1e-290
        torch.testing.assert_close(log[seen], want[seen].log(), rtol=tol, atol=tol)


def test_incomplete_beta_at_the_ends() -> None:
    a, b = torch.cartesian_prod(*[torch.tensor([1e-3, 0.5, 1e8, 1e17], dtype=F64)] * 2).to(DEVICE).T
    zero, one = torch.zeros_like(a), torch.ones_like(a)
    assert _special._reg_inc_beta(a, b, zero, one).eq(0.0).all()
    assert _special._reg_inc_beta(a, b, one, zero).eq(1.0).all()


def test_incomplete_beta_gradients() -> None:
    a = torch.tensor([0.3, 2.0, 40.0, 40.0, 7.0], dtype=F64, device=DEVICE, requires_grad=True)
    b = torch.tensor([0.5, 0.7, 3.0, 90.0, 60.0], dtype=F64, device=DEVICE, requires_grad=True)
    x = torch.tensor([0.2, 0.98, 0.9, 0.3, 0.2], dtype=F64, device=DEVICE, requires_grad=True)

    def f(a, b, x):
        return _special._reg_inc_beta(a, b, x, 1.0 - x)

    assert torch.autograd.gradcheck(f, (a, b, x))
    assert torch.autograd.gradgradcheck(f, (a, b, x))


def test_incomplete_beta_has_finite_gradients_in_float32() -> None:
    a = torch.tensor([0.35, 2.0, 50.0, 1e6, 3.0, 3.0], device=DEVICE, requires_grad=True)
    b = torch.tensor([0.5, 0.5, 1.0, 1e6, 2.0, 0.5], device=DEVICE, requires_grad=True)
    x = torch.tensor([1 - 1e-7, 0.999999, 1e-7, 0.5, 0.0, 1.0], device=DEVICE, requires_grad=True)
    out = _special._reg_inc_beta(a, b, x, 1.0 - x)
    assert ((out >= 0) & (out <= 1)).all()
    out.sum().backward()
    assert all(t.grad.isfinite().all() for t in (a, b, x))


@pytest.mark.parametrize("df", DF)
def test_log_cdf_and_its_gradients_match_scipy(df) -> None:
    grid = _grid(df)
    x = torch.from_numpy(grid).to(DEVICE).requires_grad_()
    nu = torch.full_like(x, df).requires_grad_()
    log_cdf = _special._student_t_log_cdf_vec(x, nu)
    want = torch.from_numpy(stats.t.logcdf(grid, df))
    torch.testing.assert_close(log_cdf.detach().cpu(), want, rtol=1e-10, atol=1e-14)
    log_cdf.sum().backward()
    want = torch.from_numpy(np.exp(stats.t.logpdf(grid, df) - stats.t.logcdf(grid, df)))
    torch.testing.assert_close(x.grad.cpu(), want, rtol=1e-9, atol=1e-300)
    if df < 1.01:  # too close to the edge for a difference of scipy's values
        return
    near = np.abs(grid) < 40
    h = 1e-5 * df
    slope = (stats.t.logcdf(grid, df + h) - stats.t.logcdf(grid, df - h)) / (2 * h)
    torch.testing.assert_close(
        nu.grad.cpu()[near], torch.from_numpy(slope[near]), rtol=1e-4, atol=1e-9
    )


@pytest.mark.parametrize("df", [0.5, 3.0, 9.0])
def test_far_tails_and_their_slope_in_df(df) -> None:
    grid = np.array([1e4, 1e7, 1e9, 1e12, 1e18])
    nu = torch.full((5,), df, dtype=F64, device=DEVICE, requires_grad=True)
    left, right = (
        _special._student_t_log_cdf_vec(torch.from_numpy(sign * grid).to(DEVICE), nu)
        for sign in (-1.0, 1.0)
    )
    torch.testing.assert_close(left.detach().cpu(), torch.from_numpy(stats.t.logcdf(-grid, df)))
    h = 1e-5 * df
    slope = (stats.t.logcdf(-grid, df + h) - stats.t.logcdf(-grid, df - h)) / (2 * h)
    (got,) = torch.autograd.grad(left.sum(), nu, retain_graph=True)
    torch.testing.assert_close(got.cpu(), torch.from_numpy(slope), rtol=1e-6, atol=0)
    (got,) = torch.autograd.grad(right.sum(), nu)
    want = torch.from_numpy(-slope) * left.detach().cpu().exp() / right.detach().cpu().exp()
    torch.testing.assert_close(got.cpu(), want, rtol=1e-6, atol=1e-15)


def test_log_cdf_at_infinity() -> None:
    x = torch.tensor([-math.inf, math.inf], dtype=F64, device=DEVICE, requires_grad=True)
    for df in (0.05, 1.0, 4.0, 1e6):
        log_cdf = _special._student_t_log_cdf_vec(x, torch.full_like(x, df))
        assert log_cdf.tolist() == [-math.inf, 0.0]
        (grad,) = torch.autograd.grad(log_cdf.exp().sum(), x)
        assert grad.tolist() == [0.0, 0.0]


@mp.workdps(40)
def _t_log_cdf(x: float, df: float) -> float:
    tail = mp.betainc(df / 2, 0.5, 0, df / (df + mp.mpf(x) ** 2), regularized=True) / 2
    return float(mp.log(tail if x < 0 else 1 - tail))


@pytest.mark.parametrize("df", [1e5, 1e8, 1e12])
def test_log_cdf_with_many_degrees_of_freedom(df) -> None:
    x = [-8.0, -1.75, -0.3, 1.75, 4.0]  # the series switch at 1.73
    z = torch.tensor(x, dtype=F64, device=DEVICE, requires_grad=True)
    nu = torch.full_like(z, df).requires_grad_()
    got = _special._student_t_log_cdf_vec(z, nu)
    want = torch.tensor([_t_log_cdf(v, df) for v in x], dtype=F64)
    torch.testing.assert_close(got.detach().cpu(), want, rtol=1e-12, atol=0.0)
    got.sum().backward()
    assert z.grad.isfinite().all() and nu.grad.isfinite().all()


def test_skew_t_density() -> None:
    for alpha in (-4.0, 0.0, 6.0):
        for df in (0.05, 4.0, 1e3):
            y = np.linspace(-20.0, 20.0, 81)
            z = (y - 0.3) / 0.8
            w = alpha * z * np.sqrt((df + 1.0) / (df + z * z))
            want = math.log(2 / 0.8) + stats.t.logpdf(z, df) + stats.t.logcdf(w, df + 1.0)
            keep = np.isfinite(want)
            dist = SkewT(*(torch.tensor(v, dtype=F64) for v in (0.3, 0.8, alpha, df)))
            got = dist.log_prob(torch.from_numpy(y))[keep]
            torch.testing.assert_close(got, torch.from_numpy(want[keep]), rtol=1e-10, atol=1e-10)


def test_no_value_is_read_back_from_the_device() -> None:
    """Control flow that depends on a value raises on the meta device."""
    raw = torch.ones(8, 4, device="meta", requires_grad=True)
    SkewT(*raw.unbind(-1), validate_args=False).log_prob(raw[:, 0]).sum().backward()
    assert raw.grad.shape == raw.shape
