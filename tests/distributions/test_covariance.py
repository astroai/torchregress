"""Strongly correlated targets in single precision: no density, marginal or condition may square the
condition number of a covariance that its factor gives."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch.distributions import Independent, LowRankMultivariateNormal, MultivariateNormal, Normal

from torchregress.distributions import StudentTMixture, condition, convolve, marginal, propagate
from torchregress.distributions._special import _low_rank_terms, _lower_factor
from torchregress.distributions.masking import observed_log_prob
from torchregress.joint import as_joint
from torchregress.metrics import hpd_level, nll

F64 = torch.float64


def _factor(*shape: int, d: int, own: float, precision: bool = False) -> torch.Tensor:
    """The lower factor of a covariance, or of its inverse: two shared noises, and ``own`` is the
    size of the noise of each target alone."""
    noise = torch.diag_embed(own * (0.5 + torch.rand(*shape, d, dtype=F64)))
    lower = _lower_factor(torch.cat([torch.randn(*shape, d, 2, dtype=F64), noise], dim=-1))
    return (_lower_factor(lower.inverse().mT) if precision else lower).float()


def _double(dist: Any) -> Any:
    """The same parameters in double precision."""
    if isinstance(dist, LowRankMultivariateNormal):
        return type(dist)(dist.loc.double(), dist.cov_factor.double(), dist.cov_diag.double())
    if isinstance(dist, MultivariateNormal):
        return MultivariateNormal(dist.loc.double(), scale_tril=dist.scale_tril.double())
    form = {dist._form: dist._factor.double()}
    return StudentTMixture(dist.log_weights.double(), dist.loc.double(), **form)


def _laws(n: int, d: int, own: float) -> dict[str, Any]:
    loc, weights = torch.randn(n, d), torch.full((n, 3), 1 / 3).log()
    several = torch.randn(n, 3, d)
    return {
        "full": MultivariateNormal(loc, scale_tril=_factor(n, d=d, own=own)),
        "low rank": LowRankMultivariateNormal(
            loc, torch.randn(n, d, 3), (own * (0.5 + torch.rand(n, d))).square()
        ),
        "scale mixture": StudentTMixture(weights, several, scale_tril=_factor(n, 3, d=d, own=own)),
        "precision mixture": StudentTMixture(
            weights, several, precision_tril=_factor(n, 3, d=d, own=own, precision=True)
        ),
    }


def test_the_lower_factor_and_its_derivatives() -> None:
    torch.manual_seed(0)
    root = torch.randn(3, 4, 7, dtype=F64, requires_grad=True)
    lower = _lower_factor(root)
    assert (lower.diagonal(dim1=-2, dim2=-1) > 0).all()
    torch.testing.assert_close(lower, torch.linalg.cholesky(root @ root.mT))
    torch.autograd.gradcheck(_lower_factor, root, check_batched_grad=True)
    torch.autograd.gradgradcheck(_lower_factor, root)

    def value(root: torch.Tensor) -> torch.Tensor:
        return _lower_factor(root).sin().sum()

    (grad,) = torch.autograd.grad(value(root), root)
    torch.testing.assert_close(torch.vmap(torch.func.grad(value))(root.detach()), grad)


def _score(pred: Any, y: torch.Tensor) -> torch.Tensor:
    return nll(pred, y, reduction="none").double()


@pytest.mark.parametrize("name", ["full", "low rank", "scale mixture", "precision mixture"])
def test_missing_targets(name) -> None:
    torch.manual_seed(0)
    n, d = 500, 5
    pred = _laws(n, d, own=1e-3)[name]
    y, mask = pred.sample(), torch.rand(n, d) < 0.7
    exact = _double(pred)
    leaves = [law.loc.requires_grad_() for law in (pred, exact)]
    got, seen = observed_log_prob(pred, torch.where(mask, y, float("nan")), mask)
    want, _ = observed_log_prob(exact, y.double(), mask)
    assert got[~seen].eq(0).all() and (got - want).abs().max() < 0.02
    grad, want_grad = (torch.autograd.grad(v.sum(), t)[0] for v, t in zip((got, want), leaves))
    off = (grad - want_grad).flatten(1).norm(dim=1) / want_grad.flatten(1).norm(dim=1)
    assert grad.isfinite().all() and off[seen].median() < 0.01
    whole = mask.all(-1)  # a complete row does not change beside rows with gaps
    torch.testing.assert_close(got[whole].double(), -_score(pred, y)[whole], rtol=1e-6, atol=1e-5)


def test_a_low_rank_density_with_a_small_diagonal() -> None:
    """PyTorch's own is off by up to 20 here, and by 3000 with a tenth of this noise."""
    torch.manual_seed(0)
    n, d, k = 200, 40, 8
    own = (1e-3 * (0.5 + torch.rand(n, d))).square()
    pred = LowRankMultivariateNormal(torch.randn(n, d), torch.randn(n, d, k), own)
    y, dense = pred.sample((3,)), as_joint(_double(pred))
    want = _score(dense, y[0])
    assert (_score(pred, y[0]) - want).abs().max() < 0.05
    # Several targets for each row go another way than one.
    quad, half_log_det = _low_rank_terms(pred.cov_factor, pred.cov_diag, y - pred.loc)
    got = -0.5 * quad - half_log_det - 0.5 * d * math.log(2 * math.pi)
    for one, value in zip(y, got, strict=True):
        assert (value + _score(dense, one)).abs().max() < 0.05
    level = hpd_level(_double(pred), y[0].double())
    torch.testing.assert_close(level, hpd_level(dense, y[0].double()), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", ["full", "low rank", "scale mixture", "precision mixture"])
def test_operators_keep_the_digits(name) -> None:
    torch.manual_seed(0)
    n, d = 200, 5
    pred = _laws(n, d, own=1e-3)[name]
    noise = _laws(n, d, own=1e-3)["full"]
    extra = Independent(Normal(torch.zeros(n, d), 1e-3), 1)
    turn = torch.randn(4, d)
    made = {
        "marginal": lambda p, to: marginal(p, [3, 0, 2]),
        "one target": lambda p, to: marginal(p, 3),
        "correlated noise": lambda p, to: convolve(p, to(noise)),
        "independent noise": lambda p, to: convolve(p, to(extra)),
    }
    given = pred.sample()[:, 1:3]
    made["condition"] = lambda p, to: condition(p, [1, 2], given)
    if name in ("full", "low rank"):
        made["map"] = lambda p, to: propagate(lambda x: x @ turn.T.to(x), p)

    def double(dist: Any) -> Any:
        if isinstance(dist, Independent):
            return Independent(Normal(dist.mean.double(), dist.stddev.double()), 1)
        return _double(dist)

    for step, make in made.items():
        got, exact = make(pred, lambda law: law), make(_double(pred), double)
        y = exact.sample()
        assert (_score(got, y.float()) - _score(exact, y.float())).abs().max() < 0.1, step
