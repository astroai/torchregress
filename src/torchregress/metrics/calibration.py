r"""Calibration of predictive distributions.

Three functions map a prediction and its target to a *level* that is uniform on
``[0, 1]`` when the predictions are calibrated: :func:`pit` (each target, from the CDF),
:func:`hpd_level` (any dimension, from the density) and :func:`tarp_level` (any
dimension, from draws). :func:`pit_ks` measures how far a set of
levels is from uniform, and :func:`calibration_error` and :func:`hpd_coverage` compare
the share of levels below nominal values with those values.

Predictions known by their draws are checked by *ranks*, uniform on
:math:`\{0, \dots, S\}`: :func:`sbc_ranks` for each target or parameter and
:func:`multivariate_ranks` for several together, each with its test
:func:`rank_pvalues`. :func:`dependence_error` compares the predicted correlations with
those of the residuals.

References:
- Gneiting, Balabdaoui & Raftery (2007), JRSS B 69, 243-268 (probabilistic and marginal
  calibration).
- Hamill (2001), Mon. Weather Rev. 129, 550-560 (ranks among draws).
- Talts et al. (2018), arXiv:1804.06788 (simulation-based calibration).
- Lemos et al. (2023), ICML, arXiv:2302.03026 (TARP).
- Thorarinsdottir, Scheuerer & Heinz (2016), J. Comput. Graph. Stat. 25, 105-122, and
  Allen, Ziegel & Ginsbourger (2024), arXiv:2307.05846 (multivariate ranks).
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

from torchregress.distributions import Empirical, Histogram, QuantileDistribution
from torchregress.distributions._support import is_a, log_density, with_moments
from torchregress.distributions._univariate import _cdf_ends
from torchregress.distributions.empirical import _one_row, together, weighted_draws
from torchregress.distributions.masking import match_target
from torchregress.distributions.operators import (
    _covariance,
    _diag_normal,
    _per_target,
)
from torchregress.distributions.pytree import _draw
from torchregress.utils.numerics import (
    as_float,
    as_like,
    full_precision,
    row_blocks,
    traced,
    units_of,
    work_dtype,
)
from torchregress.utils.validation import as_dist

from ._common import beside, draws_of, entry_weights, reduce_scores

__all__ = [
    "calibration_error",
    "dependence_error",
    "hpd_coverage",
    "hpd_level",
    "multivariate_ranks",
    "pit",
    "pit_ks",
    "rank_pvalues",
    "sbc_ranks",
    "tarp_level",
]


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------


def pit(pred: Distribution, y_true: ArrayLike, /, *, seed: int = 0) -> Tensor:
    r"""Probability integral transform :math:`F(y)`, one value per target.

    For a calibrated prediction the values are uniform on ``[0, 1]``. A vector event gives
    the transform of each target under its own marginal, ``[N, D]``.

    Beyond its outer levels a :class:`~torchregress.distributions.QuantileDistribution` was
    told nothing, so its tails are a convention that says nothing about calibration. There
    the PIT is random: a target below the lowest quantile gets :math:`U \tau_1` and one above
    the highest :math:`\tau_K + U (1 - \tau_K)` with :math:`U \sim \mathrm{Uniform}(0, 1)`
    drawn from ``seed``, which is exactly uniform if the quantiles are right.

    So is the PIT at a point mass, uniform between :math:`P(Y < y)` and :math:`P(Y \le y)`: for
    counts (Czado, Gneiting & Held 2009), for a value that several quantiles share, such as an
    amount of zero, and at the limits of a censored distribution, where a test of uniformity is
    the D-calibration of survival analysis (Haider et al. 2020).

    Of :math:`S` draws only the rank of the target counts (Hamill 2001). With :math:`b` draws below
    it and :math:`e` equal to it, the PIT is uniform between :math:`b / (S + 1)` and
    :math:`(b + e + 1) / (S + 1)`, which is exactly uniform for a target that is one more draw.

    Args:
        pred: Predictive distribution.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        seed: Seed of the random parts: tails, ties and point masses.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import pit
        >>> pit(Normal(torch.zeros(2), torch.ones(2)), torch.tensor([0.0, 1.0]))
        tensor([0.5000, 0.8413])
    """
    dist = _per_target(as_dist(pred, "pit"))
    y = match_target(dist, y_true)
    below, upto = _cdf_ends(dist, y, wide=True)
    if isinstance(dist, QuantileDistribution):
        lo, hi = y < dist.values[..., 0], y > dist.values[..., -1]
        below = torch.where(lo, 0.0, torch.where(hi, dist.levels[..., -1], below))
        upto = torch.where(hi, 1.0, torch.where(lo, dist.levels[..., 0], upto))
    elif (found := weighted_draws(dist)) is not None:
        s = 1.0 / together(found)[1].square().sum(0)  # as many of equal weight
        below, upto = below * s / (s + 1), (upto * s + 1) / (s + 1)
    if below is not upto:
        u = _uniform(upto.shape, _generator(seed)).to(upto)
        upto = torch.lerp(below, upto, u)
    return upto.clamp(0.0, 1.0)


def _generator(seed: int) -> torch.Generator:
    """A stream of random numbers of its own. Targets simulated after ``torch.manual_seed(seed)``
    come from the same numbers as those of a generator with that seed."""
    return torch.Generator().manual_seed(seed ^ 0x5DEECE66)


def _uniform(shape: torch.Size, generator: torch.Generator) -> Tensor:
    """Uniform numbers in double precision on the CPU, the same whatever the device."""
    return torch.rand(shape, generator=generator, dtype=torch.float64)


def _rank_level(value: Tensor, draws: Tensor, slack: Tensor | float = 0.0) -> Tensor:
    """Fraction of draws (axis 0) above ``value``; ties count half, and NaN gives NaN."""
    draws = beside(draws, value)
    above = (draws > value + slack).to(draws.dtype).mean(dim=0)
    ties = ((draws <= value + slack) & (draws >= value - slack)).to(draws.dtype).mean(dim=0)
    return torch.where(value.isnan() | draws.isnan().any(0), math.nan, above + 0.5 * ties)


def _rounding(log_p: Tensor) -> Tensor:
    """What two equal log densities may differ by, computed in tensors of other shapes."""
    return 4.0 * torch.finfo(log_p.dtype).eps * (1.0 + log_p.abs().clamp(max=1e3))


def _exact_hpd_level(dist: Distribution, y: Tensor) -> Tensor | None:
    if isinstance(dist, Histogram):
        log_p = dist.log_prob(y).unsqueeze(-1)
        bins, slack = dist.density.log(), 16.0 * _rounding(log_p)  # a width is a difference
        above, ties = bins > log_p + slack, (bins <= log_p + slack) & (bins >= log_p - slack)
        level = (dist.probs * above).sum(-1) + 0.5 * (dist.probs * ties).sum(-1)
        return torch.where(y.isnan(), math.nan, level.clamp(0.0, 1.0))
    if is_a(dist, Normal):
        return torch.special.erf(((y - dist.loc) / dist.scale).abs() / math.sqrt(2.0))
    gaussian = is_a(dist, MultivariateNormal, LowRankMultivariateNormal)
    if not gaussian and _diag_normal(dist) is None:
        return None
    half_m2 = (log_density(dist, dist.mean) - log_density(dist, y)).clamp_min(0.0)
    return torch.special.gammainc(torch.full_like(half_m2, 0.5 * dist.event_shape[-1]), half_m2)


def hpd_level(pred: Distribution, y_true: ArrayLike, /, *, n_samples: int = 256) -> Tensor:
    r"""Mass of the smallest highest-density region that contains ``y``.

    .. math::
        h = \Pr_{y' \sim F}\bigl(f(y') > f(y)\bigr)

    Uniform on ``[0, 1]`` for a calibrated prediction, in any dimension:
    over-confident predictions pile up near 1, under-confident ones near 0.
    Exact for :class:`~torchregress.distributions.Histogram`, ``Normal``,
    ``MultivariateNormal``, ``LowRankMultivariateNormal`` and
    ``Independent(Normal)`` (chi-square of the Mahalanobis distance). For other types it is
    the fraction of ``n_samples`` draws with a higher density than ``y`` (ties count half),
    which needs ``log_prob``.

    Returns the unreduced levels, shape ``batch_shape``.

    Args:
        pred: Predictive distribution.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        n_samples: Number of draws, for a distribution without an exact form.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.metrics import hpd_level
        >>> dist = MultivariateNormal(torch.zeros(3, 2), torch.eye(2))
        >>> y = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        >>> hpd_level(dist, y)  # 1 - exp(-|y|^2 / 2)
        tensor([0.0000, 0.6321, 0.9817])
    """
    dist = as_dist(pred, "hpd_level")
    y = match_target(dist, y_true)
    level = _exact_hpd_level(dist, y)
    if level is not None:
        return level
    if isinstance(dist, Empirical):
        raise NotImplementedError(
            "hpd_level needs a density and Empirical draws have none; use tarp_level"
        )
    with torch.no_grad():
        draws = _draw(dist, n_samples, lambda x: log_density(dist, x))
        log_p = log_density(dist, y)
        return _rank_level(log_p, draws, _rounding(log_p))


def tarp_level(
    pred: Distribution, y_true: ArrayLike, reference: ArrayLike, *, n_samples: int = 256
) -> Tensor:
    r"""Mass of the ball around ``reference`` whose surface passes through ``y`` (TARP).

    .. math::
        t = \Pr_{y' \sim F}\bigl(\lVert y' - r \rVert < \lVert y - r \rVert\bigr)

    The fraction of draws closer to the reference point than the target is (ties count
    half). Uniform on ``[0, 1]`` for a calibrated prediction, whatever the reference, as
    long as it does not depend on the target: draw it from the prior, or permute the
    targets of the other rows. It needs draws only, no density, and it sees errors in the
    joint distribution that the marginals hide. Distances are Euclidean, so put the
    targets in comparable units first.

    Args:
        pred: Prediction with event shape ``[D]``: an
            :class:`~torchregress.distributions.Empirical` (``event_dims=1``), or any
            distribution with ``n_samples`` draws.
        y_true: Targets ``[N, D]``.
        reference: Reference points, ``[N, D]`` or one ``[D]`` for every row.
        n_samples: Number of draws for a distribution that is not an ``Empirical``.

    Returns:
        The unreduced levels, shape ``batch_shape``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import pit_ks, tarp_level
        >>> _ = torch.manual_seed(0)
        >>> y, reference = torch.randn(500, 2), torch.randn(500, 2)
        >>> draws = torch.randn(200, 500, 2)
        >>> right = tarp_level(Empirical(draws, event_dims=1), y, reference)
        >>> narrow = tarp_level(Empirical(0.3 * draws, event_dims=1), y, reference)
        >>> bool(pit_ks(right) < 0.1 < pit_ks(narrow))
        True
    """
    dist = as_dist(pred, "tarp_level")
    if len(dist.event_shape) != 1:
        raise ValueError("tarp_level needs a vector event (event_shape [D])")
    y = match_target(dist, y_true)
    with torch.no_grad():  # ranks have no gradient
        draws = draws_of(dist, n_samples, y)
    ref = as_like(reference, y)
    distance = torch.linalg.vector_norm(y - ref, dim=-1)
    # The draws nearer to the reference are the ones above ``-distance``.
    return _rank_level(-distance, -torch.linalg.vector_norm(draws - ref, dim=-1))


# ---------------------------------------------------------------------------
# Distance of levels from uniform
# ---------------------------------------------------------------------------


def _sorted_levels(levels: ArrayLike) -> Tensor:
    u = as_float(levels).reshape(-1)
    if not traced() and not bool(((u >= 0) & (u <= 1)).all()):
        raise ValueError("levels must be values in [0, 1]")
    return torch.sort(u).values


def pit_ks(levels: ArrayLike, /) -> Tensor:
    r"""Kolmogorov-Smirnov distance of levels from uniform, :math:`\max_u |\hat F(u) - u|`.

    Args:
        levels: Values in ``[0, 1]`` from :func:`pit`, :func:`hpd_level` or :func:`tarp_level`.

    Example:
        >>> import torch
        >>> from torchregress.metrics import pit_ks
        >>> pit_ks(torch.tensor([0.1, 0.4, 0.6, 0.9]))
        tensor(0.1500)
    """
    u = _sorted_levels(levels)
    n = u.numel()
    if n == 0:
        return u.new_tensor(math.nan)
    rank = torch.arange(1, n + 1, device=u.device, dtype=u.dtype)
    return torch.maximum((rank / n - u).max(), (u - (rank - 1) / n).max())


# ---------------------------------------------------------------------------
# Nominal against empirical
# ---------------------------------------------------------------------------


def calibration_error(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    levels: ArrayLike | None = None,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> Tensor:
    r"""Mean gap between nominal levels and the share of targets below those quantiles.

    .. math:: \frac1K \sum_{k=1}^{K} \Bigl| \tfrac1N \#\{i : F_i(y_i) \le \tau_k\} - \tau_k \Bigr|

    A vector event gives the average of the errors of the targets that have a row.

    Args:
        pred: Predictive distribution.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        levels: The nominal levels. Default: those of a
            :class:`~torchregress.distributions.QuantileDistribution`, else 0.05, 0.10, ..., 0.95.
        mask: True where a target counts, ``[N]`` or in the shape of ``y_true``; the others may be
            NaN.
        weights: Weight of each row or of each target, zero or more.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import calibration_error
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(2000)
        >>> right, narrow = Normal(torch.zeros(2000), 1.0), Normal(torch.zeros(2000), 0.5)
        >>> bool(calibration_error(right, y) < 0.02 < calibration_error(narrow, y))
        True
    """
    pred = as_dist(pred, "calibration_error")
    value = pit(pred, y_true)
    if levels is None:
        base = pred.base_dist if is_a(pred, Independent) else pred
        levels = _one_row(base.levels) if isinstance(base, QuantileDistribution) else None
        if levels is None:
            levels = torch.linspace(0.05, 0.95, 19, dtype=torch.float64)
    tau = _levels(levels, value)
    if not pred.event_shape:
        return (_share_below(value, tau, mask, weights) - tau).abs().mean()

    w = entry_weights(value, mask, weights)
    shares = [_share_below(value[..., j], tau, None, w[..., j]) for j in range(value.shape[-1])]
    seen = (w > 0).flatten(0, -2).any(0)
    error = (torch.stack(shares) - tau).abs().mean(-1)
    return torch.where(seen, error, 0.0).sum() / seen.sum()


def hpd_coverage(
    pred: Distribution,
    y_true: ArrayLike,
    /,
    *,
    credibility: ArrayLike = (0.5, 0.68, 0.9, 0.95),
    n_samples: int = 256,
    mask: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> Tensor:
    r"""Share of the targets inside the highest-density region of mass :math:`c`.

    .. math::
        \frac1n \sum_{i=1}^n \mathbf 1\{h_i \le c\}

    with :math:`h_i` the :func:`hpd_level` of row :math:`i`.

    Args:
        pred: Predictive distribution.
        y_true: Targets, ``[N]`` or ``[N, D]``.
        credibility: Mass of the region: 0.9 is a 90% region, not a miscoverage rate. One or
            several.
        n_samples: Number of draws, for a distribution without an exact :func:`hpd_level`.
        mask: True where a target counts, ``[N]`` or ``[N, D]``; the others may be NaN. A row of
            several targets needs all of them.
        weights: Weight of each row, zero or more.

    Returns:
        One share per value of ``credibility``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.metrics import hpd_coverage
        >>> _ = torch.manual_seed(0)
        >>> y = torch.randn(5000)
        >>> hpd_coverage(Normal(torch.zeros(5000), torch.ones(5000)), y, credibility=[0.5, 0.9])
        tensor([0.5064, 0.9026])
    """
    level = hpd_level(pred, y_true, n_samples=n_samples).detach()
    return _share_below(level, _levels(credibility, level), mask, weights)


def _levels(levels: ArrayLike, like: Tensor) -> Tensor:
    tau = as_like(levels, like).reshape(-1)
    if bool(((tau < 0) | (tau > 1)).any()):
        raise ValueError("levels must lie in [0, 1]")
    return tau


def _share_below(
    value: Tensor, tau: Tensor, mask: ArrayLike | None, weights: ArrayLike | None
) -> Tensor:
    """Weighted share of ``value`` at or below each ``tau``, shape ``[len(tau)]``. It is NaN if a
    value that counts is."""

    def share(t: Tensor) -> Tensor:
        below = torch.where(value.isnan(), value, (value <= t).to(value))
        return reduce_scores(below, mask=mask, weights=weights)

    return torch.stack([share(t) for t in tau])


# ---------------------------------------------------------------------------
# Ranks among draws
# ---------------------------------------------------------------------------


def _refuse_nan(value: Tensor, draws: Tensor) -> None:
    if not traced() and bool(value.isnan().any() | draws.isnan().any()):
        raise ValueError("targets and draws hold NaN; score the complete rows only")


def _rank(value: Tensor, draws: Tensor, generator: torch.Generator) -> Tensor:
    """Rank ``0, ..., S`` of ``value`` among ``draws [S, *]``, ties broken at random."""
    below, ties = (draws < value).sum(0), (draws == value).sum(0)
    shift = (_uniform(value.shape, generator) * (ties.cpu() + 1)).long()
    return below + shift.to(below.device)


def sbc_ranks(
    pred: Distribution, y_true: ArrayLike, /, *, n_samples: int = 256, seed: int = 0
) -> Tensor:
    r"""Rank :math:`\#\{s : \theta_s < \theta^\star\}` of each target among its draws.

    Simulation-based calibration: draw true parameters from the prior and simulate one data
    set from each. If the posteriors are right, the ranks are uniform on
    :math:`\{0, \dots, S\}`; test them with :func:`rank_pvalues`. The same holds for the
    targets of any calibrated prediction. A U-shaped histogram means over-confident
    predictions, a hump under-confident ones, a slope a bias. Each target is checked on its
    own: :func:`tarp_level` and :func:`multivariate_ranks` check them together. The draws
    must be independent, so thin an MCMC chain first. Ties are broken at random, which
    keeps the ranks of discrete targets uniform.

    Args:
        pred: Prediction or posterior: an :class:`~torchregress.distributions.Empirical` of
            draws ``[S, N, D]`` or ``[S, N]``, or any distribution with ``n_samples`` draws.
        y_true: Targets or true parameters, ``[N, D]`` or ``[N]``.
        n_samples: Number of draws for a distribution that is not an ``Empirical``.
        seed: Seed of the random order of ties.

    Returns:
        Integer ranks in ``[0, S]``, shaped like ``y_true``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import sbc_ranks
        >>> draws = torch.tensor([[0.0], [1.0], [2.0]])  # 3 draws for one row
        >>> sbc_ranks(Empirical(draws), torch.tensor([1.5]))
        tensor([2])
    """
    dist = as_dist(pred, "sbc_ranks")
    y = match_target(dist, y_true)
    with torch.no_grad():  # ranks have no gradient
        draws = draws_of(dist, n_samples, y)
    _refuse_nan(y, draws)
    return _rank(y, draws, _generator(seed))


def _mean_distance(pool: Tensor) -> Tensor:
    """Mean distance of each member of ``pool [M, N, D]`` to the others, ``[M, N]``."""
    m, by_row = len(pool), pool.movedim(0, 1)
    parts = [torch.cdist(by_row[b], by_row[b]).sum(-1) for b in row_blocks(len(by_row), m**2)]
    return torch.cat(parts).mT / (m - 1)


def multivariate_ranks(
    pred: Distribution, y_true: ArrayLike, /, *, n_samples: int = 256, seed: int = 0
) -> dict[str, Tensor]:
    r"""Ranks of each observation among its draws by six summaries of all the targets.

    Pool the observation :math:`x_0 = y` with its draws :math:`x_1, \dots, x_S`, standardise
    each target over the pool, summarise every member by one number :math:`\rho(x)` (a
    *pre-rank*) and rank :math:`\rho(x_0)` among the :math:`\rho(x_s)`. If the joint
    prediction is right, each rank is uniform on :math:`\{0, \dots, S\}`, whatever
    :math:`\rho`, and each :math:`\rho` shows another way to be wrong. With :math:`D`
    targets, and :math:`r_j` the rank of :math:`x_j` in the pool:

    ================  ================================================  =======================
    Key               :math:`\rho(x)`                                   Not uniform when
    ================  ================================================  =======================
    ``location``      :math:`\bar x = \frac1D \sum_j x_j`               the mean is off
    ``scale``         :math:`\frac1D \sum_j (x_j - \bar x)^2`           the spread is off
    ``dependence``    :math:`\binom D2^{-1} \sum_{j<k} x_j x_k`         the correlation is off
    ``energy``        mean distance to the other members                too narrow or too wide
    ``average_rank``  :math:`\frac1D \sum_j r_j`                        the mean is off
    ``band_depth``    :math:`\frac1D \sum_j r_j (S - r_j)`              too narrow or too wide
    ================  ================================================  =======================

    A few hundred draws are enough; ``energy`` compares all pairs of them.

    Args:
        pred: Prediction with event shape ``[D]``, ``D >= 2``: an
            :class:`~torchregress.distributions.Empirical` (``event_dims=1``), or any
            distribution with ``n_samples`` draws.
        y_true: Targets ``[N, D]``.
        n_samples: Number of draws for a distribution that is not an ``Empirical``.
        seed: Seed of the random order of ties.

    Returns:
        Integer ranks ``[N]`` per pre-rank; test them with :func:`rank_pvalues`.

    Example:
        >>> import torch
        >>> from torchregress.distributions import Empirical
        >>> from torchregress.metrics import multivariate_ranks, rank_pvalues
        >>> _ = torch.manual_seed(0)
        >>> z = torch.randn(500, 2)
        >>> y = torch.stack([z[:, 0], 0.8 * z[:, 0] + 0.6 * z[:, 1]], -1)  # correlation 0.8
        >>> independent = Empirical(torch.randn(199, 500, 2), event_dims=1)  # ignores it
        >>> ranks = multivariate_ranks(independent, y)
        >>> bool(rank_pvalues(ranks["dependence"], 199) < 1e-6)
        True
    """
    dist = as_dist(pred, "multivariate_ranks")
    if len(dist.event_shape) != 1 or dist.event_shape[0] < 2:
        raise ValueError("multivariate_ranks needs a vector of targets; use sbc_ranks for one")
    y = match_target(dist, y_true)
    with torch.no_grad():  # ranks have no gradient
        draws = draws_of(dist, n_samples, y)
    _refuse_nan(y, draws)
    batch, d = y.shape[:-1], y.shape[-1]
    pool = torch.cat([y.unsqueeze(0), draws.expand(-1, *y.shape)]).to(work_dtype(y.device))
    pool = pool.reshape(len(pool), -1, d)  # [S + 1, N, D]
    loc, scale = units_of(pool)
    pool = (pool - loc) / scale
    # Ranks in the pool, 0 .. S; tied members share their average rank.
    values = pool.movedim(0, -1).contiguous()
    ordered = values.sort(-1).values
    last = torch.searchsorted(ordered, values, right=True)
    rank = (torch.searchsorted(ordered, values) + last - 1).to(pool.dtype).movedim(-1, 0) / 2.0
    preranks = {
        "location": pool.mean(-1),
        "scale": pool.var(-1, correction=0),
        "dependence": (pool.sum(-1).square() - pool.square().sum(-1)) / (d * (d - 1)),
        "energy": _mean_distance(pool),
        "average_rank": rank.mean(-1),
        "band_depth": (rank * (len(pool) - 1 - rank)).mean(-1),
    }
    generator = _generator(seed)
    return {k: _rank(v[0], v[1:], generator).reshape(batch) for k, v in preranks.items()}


def rank_pvalues(ranks: ArrayLike, n_samples: int, *, n_bins: int | None = None) -> Tensor:
    r"""P-value of a chi-square test that ranks are uniform on :math:`\{0, \dots, S\}`.

    The :math:`S + 1` possible ranks are grouped in ``n_bins`` bins of nearly equal width
    and the counts are compared with their expectation :math:`N w_b / (S + 1)`, where
    :math:`w_b` is the number of ranks in bin :math:`b`. Few bins see broad departures
    best. With several tests, compare the smallest p-value with the significance level
    divided by their number (Bonferroni).

    Args:
        ranks: Ranks from :func:`sbc_ranks` or :func:`multivariate_ranks`, ``[N]`` or
            ``[N, D]``.
        n_samples: Number of draws :math:`S` behind each rank.
        n_bins: Number of bins, at least 2. Default: one for every 10 rows, at most 20.

    Returns:
        One p-value per column of ranks, shape ``[]`` or ``[D]``.

    Example:
        >>> import torch
        >>> from torchregress.metrics import rank_pvalues
        >>> _ = torch.manual_seed(0)
        >>> uniform = torch.randint(0, 100, (1000,))
        >>> bool(rank_pvalues(uniform, 99) > 0.01), bool(rank_pvalues(uniform // 2, 99) < 0.01)
        (True, True)
    """
    r = as_float(ranks)
    if r.dim() not in (1, 2) or r.numel() == 0:
        raise ValueError("ranks must have shape [N] or [N, D]")
    if not bool(((r >= 0) & (r <= n_samples)).all()):
        raise ValueError(f"ranks must lie in [0, n_samples={n_samples}]")
    n, values = r.shape[0], n_samples + 1
    if n_bins is None:
        n_bins = max(2, min(20, values, n // 10))
    if not 2 <= n_bins <= values:
        raise ValueError(f"n_bins must lie in [2, n_samples + 1 = {values}], got {n_bins}")
    edges = torch.arange(n_bins + 1) * values // n_bins
    expected = n * edges.diff().to(torch.float64) / values
    if float(expected.min()) < 5.0:
        raise ValueError(
            f"{n} ranks in {n_bins} bins leave {float(expected.min()):.2g} expected ranks in a "
            "bin; the test needs 5: use fewer bins or more rows"
        )
    index = torch.bucketize(r.cpu().contiguous(), edges.to(r.dtype), right=True) - 1
    counts = torch.nn.functional.one_hot(index, n_bins).sum(0).to(torch.float64)  # [(D,) n_bins]
    chi2 = ((counts - expected).square() / expected).sum(-1)
    dof = torch.full_like(chi2, (n_bins - 1) / 2.0)
    return torch.special.gammaincc(dof, chi2 / 2.0).to(r)


@full_precision
def dependence_error(
    pred: Distribution, y_true: ArrayLike, /, *, n_samples: int = 256
) -> dict[str, Tensor]:
    r"""Predicted correlations of the targets against those of the residuals.

    With the predictive mean :math:`m_i` and standard deviations :math:`s_i` of row
    :math:`i`, a right prediction has
    :math:`\operatorname{corr}(r_j, r_k) = \mathbb E_x[\rho_{jk}(x)]` for the standardised
    residuals :math:`r_{ij} = (y_{ij} - m_{ij}) / s_{ij}`: their correlation is the average
    predicted one. A wrong mean or scale moves it too, so read it next to :func:`pit`.

    Args:
        pred: Prediction with event shape ``[D]``. Its covariance is used where it has one,
            else that of ``n_samples`` draws.
        y_true: Targets ``[N, D]``.
        n_samples: Number of draws for a distribution without a covariance.

    Returns:
        ``predicted`` and ``empirical`` correlations ``[D, D]``, and the ``frobenius`` norm
        of their difference.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.metrics import dependence_error
        >>> _ = torch.manual_seed(0)
        >>> cov = torch.tensor([[1.0, 0.9], [0.9, 1.0]])
        >>> y = MultivariateNormal(torch.zeros(2), cov).sample((400,))
        >>> independent = MultivariateNormal(torch.zeros(400, 2), torch.eye(2))
        >>> dependence_error(independent, y)["frobenius"].round(decimals=1)  # about 0.9 * sqrt(2)
        tensor(1.2000)
    """
    dist = as_dist(pred, "dependence_error")
    if len(dist.event_shape) != 1:
        raise ValueError("dependence_error needs a vector event (event_shape [D])")
    y = match_target(dist, y_true)
    covariance = _covariance(dist)
    if covariance is None:
        dist = Empirical(_draw(dist, n_samples), event_dims=1)
        covariance = dist.covariance_matrix
    scale = covariance.diagonal(dim1=-2, dim2=-1).sqrt()
    correlation = covariance / (scale.unsqueeze(-1) * scale.unsqueeze(-2))
    predicted = correlation.reshape(-1, *correlation.shape[-2:]).mean(0)
    residual = (y - with_moments(dist).mean) / scale
    empirical = torch.corrcoef(residual.reshape(-1, y.shape[-1]).mT)
    return {
        "predicted": predicted,
        "empirical": empirical,
        "frobenius": torch.linalg.matrix_norm(empirical - predicted),
    }
