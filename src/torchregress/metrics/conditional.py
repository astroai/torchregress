r"""Does the coverage hold everywhere, or only on average?

A 90% region can cover 99% of the easy rows and 70% of the rare ones. These functions take the
indicators ``covered``, one per row (``contains(pred, y)``, or ``region.contains(y)``), and what
the coverage might depend on:

- :func:`coverage_by_group`: the coverage in each group of rows, such as the bins of a covariate
  or the patterns of missing targets;
- :func:`conditional_coverage`: the coverage as a smooth function of ``x``, with a band;
- :func:`conditional_coverage_gap`: one number, and a test;
- :func:`worst_slab_coverage`: the slab of feature space where it is lowest.

None can prove that the coverage holds at every ``x``: they find the violations they look for.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import torch
from numpy.typing import ArrayLike
from scipy.special import chdtri
from torch import Tensor

from ..utils.numerics import row_blocks, to_tensor, units_of, work_dtype

__all__ = [
    "conditional_coverage",
    "conditional_coverage_gap",
    "coverage_by_group",
    "worst_slab_coverage",
]


def _indicators(covered: ArrayLike) -> Tensor:
    """One per row, ``[N]``; ``[N, 1]`` is the same."""
    hits = to_tensor(covered)
    return hits.squeeze(1) if hits.dim() == 2 and hits.shape[1] == 1 else hits


def _inputs(covered: ArrayLike, x: ArrayLike) -> tuple[Tensor, Tensor]:
    """Indicators ``[N]`` and features ``[N, P]`` in double precision."""
    features, hits = to_tensor(x), _indicators(covered)
    features = features.unsqueeze(1) if features.dim() == 1 else features
    if features.dim() != 2 or hits.shape != features.shape[:1] or len(features) < 2:
        raise ValueError(
            "covered must be [N] and x [N, P] or [N] with at least two rows, got "
            f"{tuple(hits.shape)} and {tuple(to_tensor(x).shape)}"
        )
    work = work_dtype(features.device)
    return hits.to(features.device, work), features.to(work)


def _check_confidence(confidence: float) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")


def _standardise(x: Tensor, like: Tensor) -> Tensor:
    loc, scale = units_of(like)
    return (x - loc) / scale


def _logistic(basis: Tensor, hits: Tensor, penalty: Tensor) -> tuple[Tensor, Tensor]:
    r"""Ridge logistic regression by Newton steps: coefficients ``[K]`` and their covariance.

    Minimises :math:`-\log L(\beta) + \tfrac12 \sum_k \lambda_k \beta_k^2` with ``penalty``
    :math:`\lambda > 0`, which keeps the fit finite even where every row is covered. The
    covariance is the inverse penalised Fisher information.
    """
    beta = torch.zeros(basis.shape[1], device=basis.device, dtype=basis.dtype)
    ridge = torch.diag(penalty)
    tol = torch.finfo(basis.dtype).eps ** 0.5
    for _ in range(100):
        p = torch.sigmoid(basis @ beta)
        fisher = (basis.mT * (p * (1.0 - p))) @ basis + ridge
        step = torch.linalg.solve(fisher, basis.mT @ (hits - p) - penalty * beta)
        beta = beta + step
        if bool(step.abs().max() < tol):
            break
    p = torch.sigmoid(basis @ beta)
    return beta, torch.linalg.inv((basis.mT * (p * (1.0 - p))) @ basis + ridge)


def coverage_by_group(
    covered: ArrayLike, group: ArrayLike, /, *, confidence: float = 0.95
) -> dict[str, Tensor]:
    r"""Coverage in each group of rows, with intervals that hold for all groups at once.

    Wilson score intervals at level :math:`1 - (1 - \texttt{confidence}) / G` for :math:`G`
    groups (Bonferroni), so an interval that misses the nominal coverage is evidence that this
    group is off, however many groups there are.

    Args:
        covered: Indicators ``[N]``.
        group: The group of each row: labels ``[N]``, or rows of labels ``[N, K]`` such as the
            mask of the observed targets. For bins of a covariate pass
            ``torch.bucketize(x, edges)``.
        confidence: Probability that all the intervals hold.

    Returns:
        ``group`` (the distinct labels, sorted), and per group ``count``, ``coverage``,
        ``lower`` and ``upper``.

    Example:
        >>> import torch
        >>> from torchregress.metrics import coverage_by_group
        >>> _ = torch.manual_seed(0)
        >>> x = torch.rand(4000)
        >>> covered = torch.rand(4000) < torch.where(x < 0.5, 0.98, 0.82)  # 0.9 on average
        >>> bins = coverage_by_group(covered, torch.bucketize(x, torch.tensor([0.25, 0.5, 0.75])))
        >>> bins["coverage"]
        tensor([0.9819, 0.9836, 0.8107, 0.8262])
        >>> (bins["upper"] < 0.9) | (bins["lower"] > 0.9)  # every bin is off
        tensor([True, True, True, True])
    """
    _check_confidence(confidence)
    labels, hits = to_tensor(group), _indicators(covered)
    if labels.dim() not in (1, 2) or hits.shape != labels.shape[:1] or not len(labels):
        raise ValueError(
            "covered must be [N] and group [N] or [N, K], got "
            f"{tuple(hits.shape)} and {tuple(labels.shape)}"
        )
    groups, index, count = torch.unique(labels, dim=0, return_inverse=True, return_counts=True)
    n = count.to(work_dtype(count.device))
    p = torch.zeros_like(n).index_add_(0, index, hits.to(n)) / n
    z = -NormalDist().inv_cdf((1.0 - confidence) / (2.0 * len(groups)))
    centre = (p + z * z / (2.0 * n)) / (1.0 + z * z / n)
    half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / (1.0 + z * z / n)
    dtype = torch.get_default_dtype()
    return {
        "group": groups,
        "count": count,
        "coverage": p.to(dtype),
        "lower": (centre - half).clamp_min(0.0).to(dtype),
        "upper": (centre + half).clamp_max(1.0).to(dtype),
    }


def conditional_coverage(
    covered: ArrayLike,
    x: ArrayLike,
    /,
    at: ArrayLike | None = None,
    *,
    degree: int = 3,
    confidence: float = 0.95,
    ridge: float = 1e-3,
) -> dict[str, Tensor]:
    r"""Coverage :math:`P(y \in C(x) \mid x)` as a smooth function of ``x``, with a band.

    Logistic regression of the indicators on a polynomial of the standardised features: powers
    up to ``degree`` and pairwise products (the coverage diagnostic of Dalmasso et al. 2024).
    The band on the logit is :math:`\hat\eta \pm \sqrt{\chi^2_K(\texttt{confidence})}\,
    \mathrm{se}` for :math:`K` coefficients (Scheffé), so it holds at all points together and a
    point whose ``upper`` is below the nominal coverage is evidence of under-coverage there. A
    smooth function cannot follow an isolated dip: bin with :func:`coverage_by_group` too.

    Args:
        covered: Indicators ``[N]``.
        x: What the coverage may depend on, ``[N, P]`` or ``[N]``: features, or parameters.
        at: Points ``[M, P]`` or ``[M]`` at which to evaluate it. Default: ``x``.
        degree: Highest power of each feature.
        confidence: Probability that the band holds everywhere.
        ridge: Penalty on the squared coefficients, in units of the log-likelihood.

    Returns:
        ``coverage``, ``lower`` and ``upper``, each ``[M]``.

    Example:
        >>> import torch
        >>> from torchregress.metrics import conditional_coverage
        >>> _ = torch.manual_seed(0)
        >>> x = torch.rand(4000)
        >>> covered = torch.rand(4000) < 0.98 - 0.16 * x  # from 0.98 to 0.82
        >>> curve = conditional_coverage(covered, x, torch.tensor([0.0, 0.5, 1.0]))
        >>> curve["coverage"].round(decimals=2)
        tensor([0.9800, 0.8900, 0.8300])
        >>> curve["lower"][0] > 0.9, curve["upper"][2] < 0.9
        (tensor(True), tensor(True))
    """
    _check_confidence(confidence)
    if degree < 1 or ridge <= 0:
        raise ValueError(f"degree and ridge must be positive, got {degree} and {ridge}")
    hits, features = _inputs(covered, x)
    points = features if at is None else to_tensor(at).to(features)
    points = points.unsqueeze(1) if points.dim() == 1 else points
    if points.dim() != 2 or points.shape[1] != features.shape[1]:
        raise ValueError(f"at must be [M, {features.shape[1]}], got {tuple(points.shape)}")

    def polynomial(rows: Tensor) -> Tensor:
        z = _standardise(rows, features)
        i, j = torch.triu_indices(z.shape[1], z.shape[1], offset=1, device=z.device)
        powers = [z**k for k in range(1, degree + 1)]
        return torch.cat([torch.ones_like(z[:, :1]), *powers, z[:, i] * z[:, j]], dim=1)

    basis = polynomial(features)
    beta, cov = _logistic(basis, hits, torch.full_like(basis[0], ridge))
    basis = polynomial(points)
    eta = basis @ beta
    # Scheffé: the chi-square quantile of K degrees of freedom, by its tail probability.
    radius = math.sqrt(float(chdtri(basis.shape[1], 1.0 - confidence)))
    half = radius * ((basis @ cov) * basis).sum(-1).clamp_min(0.0).sqrt()
    dtype = torch.get_default_dtype()
    return {
        "coverage": torch.sigmoid(eta).to(dtype),
        "lower": torch.sigmoid(eta - half).to(dtype),
        "upper": torch.sigmoid(eta + half).to(dtype),
    }


def conditional_coverage_gap(
    covered: ArrayLike,
    x: ArrayLike,
    /,
    *,
    alpha: float,
    n_splits: int = 5,
    n_fourier: int = 64,
    ridge: float = 1e-3,
    seed: int = 0,
) -> dict[str, Tensor]:
    r"""How much better than :math:`1 - \alpha` a classifier predicts coverage from ``x``.

    The excess risk of the target coverage (ERT; Braun et al., ICML 2026): with
    :math:`Z_i = \mathbf 1[y_i \in C(x_i)]` and a classifier :math:`h(x) \approx P(Z = 1 \mid x)`
    fitted out of fold,

    .. math::
        \mathrm{ERT} = \frac1n \sum_i \big[(1 - \alpha - Z_i)^2 - (h(x_i) - Z_i)^2\big] .

    If the coverage is :math:`1 - \alpha` at every :math:`x`, no classifier beats that constant
    in expectation, so a gap above its standard error shows that the coverage depends on
    :math:`x`, or is off on average. A gap near zero proves nothing: the classifier may be too
    weak. It is a ridge logistic regression on the standardised features and ``n_fourier``
    random Fourier features of them.

    Args:
        covered: Indicators ``[N]``.
        x: Features ``[N, P]`` or ``[N]``.
        alpha: Nominal miscoverage.
        n_splits: Folds.
        n_fourier: Random Fourier features (0 for a linear classifier).
        ridge: Penalty on the squared weights, in units of the mean log-likelihood.
        seed: Seed of the folds and of the random features.

    Returns:
        ``gap``, its ``standard_error``, the one-sided normal ``p_value`` of ``gap > 0`` and
        ``coverage``, the out-of-fold :math:`h(x_i)`.

    Example:
        >>> import torch
        >>> from torchregress.metrics import conditional_coverage_gap
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(2000, 2)
        >>> even = torch.rand(2000) < 0.9
        >>> uneven = torch.rand(2000) < torch.where(x[:, 0] > 0, 0.98, 0.82)  # 0.9 on average
        >>> bool(conditional_coverage_gap(even, x, alpha=0.1)["p_value"] > 0.05)
        True
        >>> bool(conditional_coverage_gap(uneven, x, alpha=0.1)["p_value"] < 0.001)
        True
    """
    hits, features = _inputs(covered, x)
    n, p = features.shape
    if not 2 <= n_splits <= n:
        raise ValueError(f"n_splits must be in [2, N = {n}], got {n_splits}")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=generator).to(features.device)
    frequency = torch.randn(p, n_fourier, generator=generator, dtype=torch.float64) / math.sqrt(p)
    phase = 2.0 * math.pi * torch.rand(n_fourier, generator=generator, dtype=torch.float64)
    frequency, phase = frequency.to(features), phase.to(features)
    predicted = torch.empty_like(hits)
    for fold in order.tensor_split(n_splits):
        train = torch.ones(n, dtype=torch.bool, device=features.device)
        train[fold] = False
        z = _standardise(features, features[train])
        waves = math.sqrt(2.0 / max(n_fourier, 1)) * torch.cos(z @ frequency + phase)
        basis = torch.cat([torch.ones_like(z[:, :1]), z, waves], dim=1)
        penalty = torch.full_like(basis[0], 2.0 * ridge * int(train.sum()))
        penalty[0] = ridge  # the intercept is free, but finite where every row is covered
        beta, _ = _logistic(basis[train], hits[train], penalty)
        predicted[fold] = torch.sigmoid(basis[fold] @ beta)
    excess = (1.0 - alpha - hits).square() - (predicted - hits).square()
    gap, error = excess.mean(), excess.std() / math.sqrt(n)
    dtype = torch.get_default_dtype()
    p_value = 0.5 * torch.erfc(gap / error.clamp_min(torch.finfo(error.dtype).tiny) / 2**0.5)
    return {
        "gap": gap.to(dtype),
        "standard_error": error.to(dtype),
        "p_value": p_value.to(dtype),
        "coverage": predicted.to(dtype),
    }


def worst_slab_coverage(
    covered: ArrayLike,
    x: ArrayLike,
    /,
    *,
    delta: float = 0.2,
    n_directions: int = 1000,
    n_grid: int = 50,
    seed: int = 0,
) -> dict[str, Tensor]:
    r"""Coverage in the slab of feature space where it is lowest (Cauchois et al. 2021).

    A slab is :math:`\{x : a \le v^\top x \le b\}` for a unit direction :math:`v` of the
    standardised features. On a random half of the rows, the slab with the lowest coverage among
    ``n_directions`` random directions and ``n_grid`` quantiles of :math:`v^\top x` for its ends,
    holding at least a share ``delta`` of them, is found; its coverage is then measured on the
    other half, which had no part in the choice, so the estimate is unbiased for that slab.

    Args:
        covered: Indicators ``[N]``.
        x: Features ``[N, P]`` or ``[N]``.
        delta: Smallest share of the rows in a slab.
        n_directions: Number of random directions.
        n_grid: Number of quantile steps for the ends of a slab.
        seed: Seed of the split and of the directions.

    Returns:
        ``coverage`` in the slab and its binomial ``standard_error``, ``marginal`` (the coverage
        of the whole evaluation half), ``mass`` (the share of it inside the slab),
        ``direction`` ``[P]`` and ``bounds`` ``[2]`` of the slab.

    Example:
        >>> import torch
        >>> from torchregress.metrics import worst_slab_coverage
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(4000, 2)
        >>> covered = torch.rand(4000) < torch.where(x[:, 0] > 0, 0.98, 0.82)  # 0.9 on average
        >>> slab = worst_slab_coverage(covered, x)
        >>> slab["coverage"].round(decimals=2), slab["marginal"].round(decimals=2)
        (tensor(0.8100), tensor(0.9000))
    """
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    hits, features = _inputs(covered, x)
    n, p = features.shape
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=generator).to(features.device)
    chosen, held = order[: n // 2], order[n // 2 :]
    z = _standardise(features, features[chosen])
    directions = torch.randn(n_directions, p, generator=generator, dtype=torch.float64).to(z)
    directions = directions / directions.norm(dim=1, keepdim=True)

    lowest, direction, bounds = math.inf, directions[0], z.new_zeros(2)
    for block in row_blocks(n_directions, len(chosen)):
        # The rows of each direction in order, and the hits up to each of them.
        projected, rank = (directions[block] @ z[chosen].mT).sort(dim=1)  # [V, n / 2]
        cumulative = torch.nn.functional.pad(hits[chosen][rank].cumsum(1), (1, 0))
        edges = torch.quantile(
            projected, torch.linspace(0.0, 1.0, n_grid + 1).to(z), dim=1
        ).mT.contiguous()  # [V, G + 1]
        first = torch.searchsorted(projected, edges)
        last = torch.searchsorted(projected, edges, right=True)
        # Slab [edges[a], edges[b]] holds the rows first[a], ..., last[b] - 1.
        count = last.unsqueeze(1) - first.unsqueeze(2)  # [V, a, b]
        inside = cumulative.gather(1, last).unsqueeze(1) - cumulative.gather(1, first).unsqueeze(2)
        large = count >= math.ceil(delta * len(chosen))
        rate = torch.where(large, inside / count.clamp_min(1), math.inf)
        v, a, b = (int(i) for i in torch.unravel_index(rate.argmin(), rate.shape))
        if float(rate[v, a, b]) < lowest:
            lowest = float(rate[v, a, b])
            direction, bounds = directions[block][v], torch.stack([edges[v, a], edges[v, b]])

    position = z[held] @ direction
    kept = hits[held][(position >= bounds[0]) & (position <= bounds[1])]
    coverage = kept.mean()  # NaN if the slab holds no row of this half
    dtype = torch.get_default_dtype()
    return {
        "coverage": coverage.to(dtype),
        "standard_error": (coverage * (1.0 - coverage) / max(len(kept), 1)).sqrt().to(dtype),
        "marginal": hits[held].mean().to(dtype),
        "mass": torch.tensor(len(kept) / len(held), dtype=dtype, device=z.device),
        "direction": direction.to(dtype),
        "bounds": bounds.to(dtype),
    }
