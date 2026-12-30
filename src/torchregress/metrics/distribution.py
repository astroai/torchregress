r"""Scores of predictive distributions.

Every function takes the prediction first and the truth second,
``score(pred, y_true, *, mask=None, weights=None, reduction="mean")``, where
``pred`` is a :class:`torch.distributions.Distribution`. Draws, quantile sets and
binned densities are distributions too: wrap them in
:class:`~torchregress.distributions.Empirical`,
:class:`~torchregress.distributions.QuantileDistribution` or
:class:`~torchregress.distributions.Histogram`.

``y_true`` has shape ``pred.batch_shape + pred.event_shape``. A score takes ``n_samples``
draws only of a type for which it has neither a formula nor a quadrature. The scores of one
target, :func:`crps` and :func:`pinball`, score each target of a vector event under its own
marginal. Draws carry gradients where the distribution has ``rsample``, but those behind a
marginal carry none.

Masks (``True`` = scored) and weights follow the losses: ``"mean"`` divides the
weighted sum by the total effective weight, ``"none"`` returns the zero-filled
weighted scores. Every function returns a tensor.
"""

from __future__ import annotations

import math

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MultivariateNormal,
    Normal,
)

from torchregress.distributions import Histogram, QuantileDistribution
from torchregress.distributions._draws import MARGINALS
from torchregress.distributions._special import _lower_factor, _observed_terms
from torchregress.distributions._support import is_a, with_moments
from torchregress.distributions._univariate import _quantile
from torchregress.distributions.crps import ensemble_crps, exact_crps, mean_distance
from torchregress.distributions.masking import match_target, observed_log_prob
from torchregress.distributions.operators import _covariance, _per_target, _root
from torchregress.utils.numerics import (
    as_like,
    full_precision,
    row_blocks,
    safe_cholesky,
    solve_root,
    to_tensor,
)
from torchregress.utils.numerics import pinball as pinball_loss
from torchregress.utils.reduction import by_row, effective_weights
from torchregress.utils.validation import as_dist

from ._common import draws_of, reduce_scores

__all__ = [
    "cde_loss",
    "crps",
    "dawid_sebastiani",
    "energy_score",
    "nll",
    "pinball",
    "reduced_chi2",
    "variogram_score",
]


def nll(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Negative log score, :math:`-\log f(y \mid x)`.

    A partially masked row of a vector event is scored by the exact marginal of
    its observed entries (independent dimensions, Gaussians, Gaussian mixtures,
    :class:`~torchregress.distributions.StudentTMixture`), as in the losses.
    A target outside the support has an infinite score.

    Args:
        pred: Predictive distribution with a density.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per row.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import nll
        >>> nll(Normal(torch.zeros(3), torch.ones(3)), torch.zeros(3))
        tensor(0.9189)
    """
    dist = as_dist(pred, "nll")
    y = match_target(dist, y_true)
    if mask is not None:
        mask = to_tensor(mask, torch.bool, y.device)
    score = -observed_log_prob(dist, y, mask, strict=False)[0]
    mask, weights = by_row(score, mask, weights)
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


@full_precision
def crps(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    n_samples: int = 256,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Continuous ranked probability score, one per target.

    .. math:: \mathrm{CRPS}(F, y) = \int (F(t) - \mathbf 1\{y \le t\})^2\,dt
       = \mathbb E|X - y| - \tfrac12 \mathbb E|X - X'|.

    Exact for Normal (also censored, truncated or mixed), Laplace, Student-t, Cauchy, Gamma,
    Beta, Poisson, Categorical (ordered classes: the ranked probability score),
    :class:`~torchregress.distributions.Empirical` (fair estimator),
    :class:`~torchregress.distributions.QuantileDistribution` and
    :class:`~torchregress.distributions.Histogram` (piecewise-linear CDF). Any other
    distribution with a CDF is integrated numerically, to a relative error near :math:`10^{-5}` if
    it has a mean. Only one without a CDF, such as a flow over several targets, is scored on
    ``n_samples`` draws, by the same fair estimator, which has no bias at any number of draws. A
    vector event is scored target by target, ``[N, D]``; :func:`energy_score` is its joint
    counterpart.

    Args:
        pred: Predictive distribution.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        n_samples: Number of draws, for a distribution without a CDF.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per target.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import crps
        >>> crps(Normal(torch.zeros(2), torch.ones(2)), torch.zeros(2))
        tensor(0.2337)
        >>> crps(Empirical(torch.tensor([[0.0], [1.0]])), torch.tensor([0.0]))
        tensor(0.)
    """
    dist = as_dist(pred, "crps")
    with MARGINALS.of(n_samples):
        dist = _per_target(dist)
    y = match_target(dist, y_true)
    if mask is not None:
        y = torch.where(effective_weights(y, mask) > 0, y, 0.0)
    score = exact_crps(dist, y)
    if score is None:
        score = ensemble_crps(draws_of(dist, n_samples, y), y)
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def _energy(draws: Tensor, y: Tensor, beta: float) -> Tensor:
    """Fair energy score of draws ``[S, ..., D]`` at ``y [..., D]``."""
    s = draws.shape[0]

    def size(gap: Tensor) -> Tensor:
        norm = torch.linalg.vector_norm(gap, dim=-1)
        return norm if beta == 1.0 else norm.pow(beta)

    term1 = mean_distance(draws, y, size)
    if s < 2:
        return term1
    batch, spread = draws.shape[1:-1], []
    members = draws.reshape(s, -1, draws.shape[-1]).transpose(0, 1)  # [N, S, D]
    for b in row_blocks(len(members), s**2):
        # Direct differences: the matmul path of cdist cancels in float32 for offset data.
        pair = torch.cdist(members[b], members[b], compute_mode="donot_use_mm_for_euclid_dist")
        spread.append((pair if beta == 1.0 else pair.pow(beta)).sum(dim=(1, 2)))
    return term1 - torch.cat(spread).reshape(batch) / (2.0 * s * (s - 1))


def energy_score(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    beta: float = 1.0,
    n_samples: int = 256,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Energy score, the CRPS of a vector (fair estimator from draws).

    .. math::
        \operatorname{ES}_\beta(F, y) = \mathbb E \lVert X - y \rVert^\beta
        - \tfrac12\, \mathbb E \lVert X - X' \rVert^\beta, \qquad X, X' \sim F,
        \quad 0 < \beta < 2

    Args:
        pred: Predictive distribution of several targets: any, or draws in an
            :class:`~torchregress.distributions.Empirical` (``event_dims=1`` scores a row as one
            vector; ``event_dims=0`` scores each entry, which is the CRPS at ``beta=1``).
        y_true: Targets, ``[N, D]``.
        beta: Exponent of the distances, above 0 and below 2.
        n_samples: Number of draws, for a distribution that is not an ``Empirical``.
        mask: True where a target counts, ``[N]`` or ``[N, D]``; the others may be NaN. A row of
            several targets needs all of them.
        weights: Weight of each row, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per row.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import energy_score
        >>> _ = torch.manual_seed(0)
        >>> y = torch.zeros(100, 2)
        >>> good = Empirical(torch.randn(500, 100, 2), event_dims=1)  # draws [S, N, D]
        >>> biased = Empirical(torch.randn(500, 100, 2) + 1.0, event_dims=1)
        >>> bool(energy_score(good, y) < energy_score(biased, y))
        True
    """
    if not 0.0 < beta < 2.0:
        raise ValueError(f"beta must lie in (0, 2), got {beta}")
    dist = as_dist(pred, "energy_score")
    if len(dist.event_shape) > 1:
        raise ValueError("energy_score needs a scalar or a vector event (event_shape [D])")
    y = match_target(dist, y_true)
    draws = draws_of(dist, n_samples, y)
    if not dist.event_shape:
        draws, y = draws.unsqueeze(-1), y.unsqueeze(-1)
    return reduce_scores(_energy(draws, y, beta), mask=mask, weights=weights, reduction=reduction)


def _covariance_of(dist: Distribution, what: str) -> Tensor:
    """Covariance ``[..., D, D]`` of a vector event."""
    if len(dist.event_shape) != 1:
        raise ValueError(f"{what} needs a vector event (event_shape [D])")
    cov = _covariance(dist)
    if cov is None:
        raise NotImplementedError(f"{what} needs a covariance; {type(dist).__name__} has none")
    return cov


def _covariance_factor(dist: Distribution, what: str) -> Tensor:
    """Lower factor of the covariance, from a square root where ``dist`` is Gaussian."""
    root = _root(dist)
    return safe_cholesky(_covariance_of(dist, what)) if root is None else _lower_factor(root)


def _gaussian_variogram(dist: Distribution, p: float) -> Tensor | None:
    """``E|X_i - X_j|^p`` of a Gaussian for ``p`` in {1, 2}, ``[..., D, D]``."""
    gaussian = is_a(dist, MultivariateNormal, LowRankMultivariateNormal) or (
        is_a(dist, Independent) and is_a(dist.base_dist, Normal)
    )
    if p not in (1.0, 2.0) or not gaussian:
        return None
    cov = _covariance_of(dist, "variogram_score")
    dm = dist.mean.unsqueeze(-1) - dist.mean.unsqueeze(-2)
    var = torch.diagonal(cov, dim1=-2, dim2=-1)
    dv = (var.unsqueeze(-1) + var.unsqueeze(-2) - 2.0 * cov).clamp_min(0.0)
    if p == 2.0:
        return dm.square() + dv
    sd = dv.sqrt().clamp_min(torch.finfo(dv.dtype).tiny)
    z = dm / sd
    density = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return dm * (2.0 * torch.special.ndtr(z) - 1.0) + 2.0 * sd * density


def variogram_score(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    p: float = 0.5,
    n_samples: int = 256,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Variogram score: the differences between targets, against those predicted.

    .. math:: \mathrm{VS}_p(F, y) = \sum_{i<j} \big(|y_i - y_j|^p - \mathbb E_F|X_i - X_j|^p\big)^2

    It sees the dependence between the targets, which the energy score barely does (Scheuerer &
    Hamill 2015). Exact for :class:`~torchregress.distributions.Empirical` (``event_dims=1``)
    and, for ``p`` = 1 or 2, for Gaussians (``MultivariateNormal``,
    ``LowRankMultivariateNormal``, ``Independent(Normal)``).

    Args:
        pred: Predictive distribution of several targets.
        y_true: Targets, ``[N, D]``.
        p: Order. The usual choice is 0.5; a larger one gives more weight to large differences.
        n_samples: Number of draws, for a distribution without an exact form.
        mask: True where a target counts, ``[N]`` or ``[N, D]``; the others may be NaN. A row of
            several targets needs all of them.
        weights: Weight of each row, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per row.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import variogram_score
        >>> _ = torch.manual_seed(0)
        >>> z = torch.randn(300, 2)
        >>> y = torch.stack([z[:, 0], 0.9 * z[:, 0] + 0.44 * z[:, 1]], -1)  # correlated targets
        >>> e = torch.randn(500, 300, 2)
        >>> right = torch.stack([e[..., 0], 0.9 * e[..., 0] + 0.44 * e[..., 1]], -1)
        >>> independent = torch.randn(500, 300, 2)  # right marginals, no dependence
        >>> vs = lambda s: variogram_score(Empirical(s, event_dims=1), y)
        >>> bool(vs(right) < vs(independent))
        True
    """
    dist = as_dist(pred, "variogram_score")
    if len(dist.event_shape) != 1:
        raise ValueError("variogram_score needs a vector event (event_shape [D])")
    y = match_target(dist, y_true)
    i, j = torch.triu_indices(y.shape[-1], y.shape[-1], 1, device=y.device)

    def gaps(t: Tensor) -> Tensor:  # one per pair of targets
        return (t[..., i] - t[..., j]).abs().pow(p)

    observed, expected = gaps(y), _gaussian_variogram(dist, p)
    if expected is not None:
        expected = expected[..., i, j]
    else:
        draws = draws_of(dist, n_samples, y)
        blocks = row_blocks(len(draws), observed.numel())
        expected = sum(gaps(draws[b]).sum(0) for b in blocks) / len(draws)
    score = (observed - expected).square().sum(-1)
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def dawid_sebastiani(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Dawid-Sebastiani score from the predictive mean and (co)variance.

    Univariate: :math:`(y - \mu)^2 / \sigma^2 + \log \sigma^2`. Vector events
    (``MultivariateNormal``, ``Empirical`` with ``event_dims=1``, ...):
    :math:`\log\det\Sigma + (y - \mu)^\top \Sigma^{-1} (y - \mu)`.

    Args:
        pred: Predictive distribution with a mean and a variance or covariance.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        mask: True where a target counts, ``[N]`` or ``[N, D]``; the others may be NaN. A row of
            several targets needs all of them.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per row.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import dawid_sebastiani
        >>> dawid_sebastiani(Normal(torch.zeros(2), torch.ones(2)), torch.ones(2))
        tensor(1.)
    """
    dist = with_moments(as_dist(pred, "dawid_sebastiani"))
    y = match_target(dist, y_true)
    if len(dist.event_shape) == 0:
        var = dist.variance
        score = (y - dist.mean).square() / var + torch.log(var)
    else:
        chol = _covariance_factor(dist, "dawid_sebastiani")
        logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
        score = logdet + solve_root(chol, y - dist.mean).square().sum(-1)
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def reduced_chi2(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Squared error in units of the predicted covariance, per target.

    .. math:: \chi^2_\mathrm{red} = \frac{\sum_i r_i^\top \Sigma_i^{-1} r_i}{\sum_i |O_i|},
       \qquad r_i = y_i - \mu_i ,

    over the :math:`|O_i|` observed targets of row :math:`i` (``mask`` drops the others, with
    their rows and columns of :math:`\Sigma_i`). It is 1 on average when the predicted
    covariance is right, above 1 when it is too small (over-confident) and below 1 when it is
    too large. For Gaussian predictions, the sum over :math:`N` observed targets follows
    :math:`\chi^2_N`, so values outside about :math:`1 \pm 2 \sqrt{2 / N}` are significant.
    Also known as the normalised estimation error squared (NEES; Bar-Shalom, Li &
    Kirubarajan 2001, sec. 5.4).

    Args:
        pred: Predictive distribution with a mean and a variance or covariance.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"`` for :math:`\chi^2_\mathrm{red}`, ``"sum"`` for the total
            :math:`\chi^2`, ``"none"`` for :math:`r_i^\top \Sigma_i^{-1} r_i / |O_i|` per row.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.metrics import reduced_chi2
        >>> _ = torch.manual_seed(0)
        >>> cov = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
        >>> y = MultivariateNormal(torch.zeros(2), cov).sample((2000,))
        >>> right = MultivariateNormal(torch.zeros(2000, 2), cov)
        >>> narrow = MultivariateNormal(torch.zeros(2000, 2), 0.25 * cov)
        >>> reduced_chi2(right, y).round(decimals=1), reduced_chi2(narrow, y).round(decimals=1)
        (tensor(1.), tensor(3.9000))
    """
    dist = with_moments(as_dist(pred, "reduced_chi2"))
    y = match_target(dist, y_true)
    if len(dist.event_shape) > 1:
        raise ValueError("reduced_chi2 needs a scalar or a vector event (event_shape [D])")
    if not dist.event_shape:
        if mask is not None:
            y = torch.where(effective_weights(y, mask) > 0, y, 0.0)
        score = (y - dist.mean).square() / dist.variance
        return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)
    seen = torch.ones_like(y, dtype=torch.bool)
    if mask is not None:
        seen = effective_weights(y, mask) > 0
    resid = torch.where(seen, y - dist.mean, 0.0)
    count = seen.sum(-1).to(y.dtype)
    if is_a(dist, Independent):
        chi2 = (resid.square() / dist.variance).sum(-1)
    else:
        chi2 = _observed_terms(_covariance_factor(dist, "reduced_chi2"), resid, seen)[0]
    if reduction != "none":  # rows count by their number of observed targets
        row = by_row(count, seen, weights)[1]
        weights = count if row is None else count * row
    score = chi2 / count.clamp_min(1.0)
    return reduce_scores(score, mask=count > 0, weights=weights, reduction=reduction)


def pinball(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    levels: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Mean pinball (quantile) loss over ``levels``.

    .. math:: \frac1K \sum_{k=1}^K \max\big(\tau_k (y - q_k),\ (\tau_k - 1)(y - q_k)\big)

    A vector event is scored target by target.

    Args:
        pred: Predictive distribution.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        levels: Levels of the quantiles. Default: those of a
            :class:`~torchregress.distributions.QuantileDistribution`, else 0.05, 0.10, ..., 0.95.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per target.

    Example:
        >>> import torch
        >>> from torchregress.distributions import QuantileDistribution
        >>> from torchregress.metrics import pinball
        >>> q = QuantileDistribution([0.1, 0.5, 0.9], torch.tensor([[-1.0, 0.0, 1.0]]))
        >>> pinball(q, torch.tensor([0.0]))
        tensor(0.0667)
    """
    dist = _per_target(as_dist(pred, "pinball"))
    y = match_target(dist, y_true)
    if levels is None and isinstance(dist, QuantileDistribution):
        tau, q = dist.levels, dist.values
    else:
        levels = torch.arange(1, 20, dtype=torch.float64) / 20 if levels is None else levels
        tau = as_like(levels, y).reshape(-1)
        q = torch.stack([_quantile(dist, y.new_full(dist.batch_shape, t.item())) for t in tau], -1)
    score = pinball_loss(q, y.unsqueeze(-1), tau).mean(dim=-1)
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)


def cde_loss(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
    reduction: str = "mean",
) -> Tensor:
    r"""Squared error of a predicted density, up to a constant.

    .. math:: \int \hat f(t)^2\,dt - 2 \hat f(y)

    Exact for the piecewise-constant density of a
    :class:`~torchregress.distributions.Histogram` (Izbicki & Lee 2017), the only type
    it takes.

    Args:
        pred: A :class:`~torchregress.distributions.Histogram`.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` for one score per target.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Histogram
        >>> from torchregress.metrics import cde_loss
        >>> pred = Histogram(torch.tensor([0.0, 1.0, 2.0]), torch.tensor([[0.5, 0.5]]))
        >>> cde_loss(pred, torch.tensor([0.5]))  # 0.5 - 2 * 0.5
        tensor(-0.5000)
    """
    dist = as_dist(pred, "cde_loss")
    if not isinstance(dist, Histogram):
        raise TypeError(f"cde_loss needs a Histogram, got {type(dist).__name__}")
    y = match_target(dist, y_true)
    integral = (dist.probs * dist.density).sum(-1)
    score = integral - 2.0 * dist.log_prob(y).exp()
    return reduce_scores(score, mask=mask, weights=weights, reduction=reduction)
