"""Semi-supervised regression: teacher-student consistency on predictive distributions.

A *view* is the predictive distribution of one stochastic forward pass on a batch of
unlabelled rows, a :class:`torch.distributions.Distribution` with one scalar target per
row: batch shape ``[n]`` or ``[n, 1]`` (or ``Independent(..., 1)`` over ``[n, 1]``).
Any family with a density works, such as ``Normal`` heads,
:class:`~torchregress.distributions.QuantileDistribution` for quantile heads,
:class:`~torchregress.distributions.Histogram` for binned (bar) heads, mixtures and flows.
The consensus of several views is their equal-weight mixture,
:func:`torchregress.distributions.mixture`.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import islice
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Distribution, Independent, MixtureSameFamily, Normal

from ..distributions import Histogram, QuantileDistribution, mixture
from ..distributions._support import is_a, is_discrete, log_density, with_moments
from ..distributions.operators import Mixture
from ..utils.numerics import as_like, interp


@torch.no_grad()
def _ema_update(teacher: nn.Module, student: nn.Module, decay: float) -> None:
    """Move the teacher's parameters towards the student's; copy the buffers."""
    for old, new in zip(teacher.parameters(), student.parameters()):
        old.lerp_(new, 1.0 - decay)
    for old, new in zip(teacher.buffers(), student.buffers()):
        old.copy_(new)


@dataclass(frozen=True)
class SAGERegAgreement:
    """How well the teacher's views agree on one batch of unlabelled rows.

    Attributes:
        loss: Pseudo-label loss of the batch.
        disagreement: Disagreement of the views, per row.
        weights: Trust weight of each row.
        consensus: Mixture of the views.
    """

    loss: Tensor
    disagreement: Tensor
    weights: Tensor
    consensus: Distribution


@dataclass(frozen=True)
class SAGERegOutput:
    """Result of :class:`SAGERegLoss`.

    Attributes:
        total_loss: ``supervised_loss`` plus the weighted pseudo-label loss.
        supervised_loss: Loss of the labelled rows.
        agreement: The :class:`SAGERegAgreement` of the unlabelled rows.
    """

    total_loss: Tensor
    supervised_loss: Tensor
    agreement: SAGERegAgreement


def disagreement_to_weight(
    disagreement: Tensor,
    tau: float,
    *,
    power: float = 1.0,
    eps: float = 1e-8,
    hard_weight_threshold: float | None = None,
    batch_relative_mode: bool | None = None,
    batch_trust_top_k: int | None = None,
) -> Tensor:
    """Convert disagreement scores into trust weights.

    Computes ``w = min(exp(-d / tau), 1) ** power`` per sample, with optional
    batch-relative normalisation and gating.

    Args:
        disagreement: Disagreement scores, lower for a sample that can be trusted more.
        tau: Temperature: a larger value gives flatter weights.
        power: Exponent of the weights.
        eps: Floor of the batch's standard deviation in ``batch_relative_mode``.
        hard_weight_threshold: Weights below this value become zero (applied last).
        batch_relative_mode: Standardize the disagreement within the batch,
            ``d <- (d - mean(d)) / max(std(d), eps)``, before the exponential.
        batch_trust_top_k: Only the ``k`` samples of the batch with the lowest disagreement
            keep their weight.

    Returns:
        Weights in ``[0, 1]`` with the shape of ``disagreement``.
    """
    if tau <= 0.0:
        raise ValueError("tau must be positive")
    if power <= 0.0:
        raise ValueError("power must be positive")
    d = disagreement
    if batch_relative_mode:
        d = (d - d.mean()) / d.std(unbiased=False).clamp_min(eps)
    weight = torch.exp(-d / tau).clamp_max(1.0)
    if batch_trust_top_k is not None:
        k = int(batch_trust_top_k)
        if k != batch_trust_top_k or k < 1:
            raise ValueError(
                f"batch_trust_top_k must be a positive integer, got {batch_trust_top_k}"
            )
        flat = disagreement.reshape(-1)
        keep = torch.zeros(flat.numel(), dtype=torch.bool, device=flat.device)
        keep[torch.topk(flat, min(k, flat.numel()), largest=False).indices] = True
        weight = torch.where(keep.reshape(weight.shape), weight, torch.zeros_like(weight))
    if power != 1.0:
        weight = weight.pow(power)
    if hard_weight_threshold is not None:
        weight = torch.where(weight >= hard_weight_threshold, weight, torch.zeros_like(weight))
    return weight


def uncertainty_to_weight(
    prediction: Distribution,
    tau: float,
    *,
    power: float = 1.0,
    eps: float = 1e-8,
) -> Tensor:
    """Convert a teacher's predictive standard deviation into trust weights.

    The standard deviation of each row (averaged over any trailing axes) goes
    through :func:`disagreement_to_weight`.

    Args:
        prediction: Prediction of the teacher.
        tau: Temperature: a larger value gives flatter weights.
        power: Exponent of the weights.
        eps: As in :func:`disagreement_to_weight`.
    """
    std = with_moments(prediction).variance.sqrt()
    if std.ndim > 1:
        std = std.mean(dim=list(range(1, std.ndim)))
    return disagreement_to_weight(std, tau, power=power, eps=eps)


def _value_shape(dist: Distribution) -> torch.Size:
    return dist.batch_shape + dist.event_shape


def _n_rows(dist: Distribution) -> int:
    shape = _value_shape(dist)
    if len(shape) == 1 or (len(shape) == 2 and shape[1] == 1):
        return int(shape[0])
    raise ValueError(
        "SAGE-Reg views predict one scalar target per row (batch shape [n] or [n, 1]), got "
        f"batch shape {tuple(dist.batch_shape)} and event shape {tuple(dist.event_shape)}"
    )


def _rows_of(views: Sequence[Distribution]) -> int:
    if len(views) == 0:
        raise ValueError("predictive_views must not be empty")
    sizes = {_n_rows(view) for view in views}
    if len(sizes) != 1:
        raise ValueError("all predictive views must share the same batch size")
    return sizes.pop()


def _per_row(value: Tensor, dist: Distribution, n: int) -> Tensor:
    """A statistic that broadcasts to ``dist``'s value shape, one entry per row."""
    return torch.broadcast_to(value, _value_shape(dist)).reshape(n)


def _bounds(
    dist: Distribution, *, span: float, margin: float, min_scale: float
) -> tuple[Tensor, Tensor]:
    """A range that holds (nearly) all of ``dist``'s mass, broadcastable to its value shape.

    Histograms use the ends of their support widened by ``margin`` times its width,
    quantile distributions their central 99.8% interval, mixtures the union of their
    components' ranges, and any other family ``mean -/+ span * stddev``.
    """
    if is_a(dist, Independent):
        return _bounds(dist.base_dist, span=span, margin=margin, min_scale=min_scale)
    if is_a(dist, MixtureSameFamily):
        comp = dist.component_distribution
        lo, hi = _bounds(comp, span=span, margin=margin, min_scale=min_scale)
        axis = len(comp.batch_shape) - 1
        shape = _value_shape(comp)
        return (
            torch.broadcast_to(lo, shape).amin(dim=axis),
            torch.broadcast_to(hi, shape).amax(dim=axis),
        )
    if isinstance(dist, Mixture):
        parts = [_bounds(c, span=span, margin=margin, min_scale=min_scale) for c in dist.components]
        shape = _value_shape(dist)
        lo = torch.stack([torch.broadcast_to(p[0], shape) for p in parts]).amin(dim=0)
        hi = torch.stack([torch.broadcast_to(p[1], shape) for p in parts]).amax(dim=0)
        return lo, hi
    if isinstance(dist, Histogram):
        lo, hi = dist.edges[..., 0], dist.edges[..., -1]
        width = (hi - lo).clamp_min(min_scale)
        return lo - margin * width, hi + margin * width
    if isinstance(dist, QuantileDistribution):
        tail = torch.full_like(dist.values[..., 0], 1e-3)
        return dist.icdf(tail), dist.icdf(1.0 - tail)
    try:
        known = with_moments(dist)
        mean, std = known.mean, known.variance.sqrt()
    except NotImplementedError as exc:
        raise TypeError(
            f"SAGE-Reg needs a mean and a standard deviation to place its grid, and "
            f"{type(dist).__name__} has none; pass a Histogram or QuantileDistribution "
            "of the prediction instead"
        ) from exc
    std = std.clamp_min(min_scale)
    return mean - span * std, mean + span * std


def _support_grid(lo: Tensor, hi: Tensor, *, n_support: int) -> Tensor:
    steps = torch.linspace(0.0, 1.0, n_support, device=lo.device, dtype=lo.dtype)
    return lo.unsqueeze(-1) + (hi - lo).unsqueeze(-1) * steps.unsqueeze(0)


def _common_grid(
    dists: Sequence[Distribution],
    n: int,
    *,
    n_support: int,
    range_margin: float,
    gaussian_std_span: float,
    min_scale: float,
) -> Tensor:
    """Per-row grid ``[n, n_support]`` over the union of the distributions' ranges.

    The grid is a quadrature grid, so it carries no gradient.
    """
    los: list[Tensor] = []
    his: list[Tensor] = []
    for dist in dists:
        lo, hi = _bounds(dist, span=gaussian_std_span, margin=range_margin, min_scale=min_scale)
        los.append(_per_row(lo, dist, n).detach())
        his.append(_per_row(hi, dist, n).detach())
    dtype = reduce(torch.promote_types, (t.dtype for t in los + his))
    lo = torch.stack([t.to(dtype) for t in los]).amin(dim=0)
    hi = torch.stack([t.to(dtype) for t in his]).amax(dim=0)
    return _support_grid(lo, hi.clamp_min(lo + min_scale), n_support=n_support)


def _log_density(dist: Distribution, grid: Tensor) -> Tensor:
    """The log density at each row's grid points, some of them maybe outside the support:
    ``[n, G] -> [n, G]``. A count is a bar of width 1."""
    n, g = grid.shape
    at = grid.T.reshape((g,) + _value_shape(dist))
    try:
        log_p = log_density(dist, at.round() if is_discrete(dist) else at)
    except NotImplementedError as exc:
        raise TypeError(
            f"SAGE-Reg needs views with a density, and {type(dist).__name__} has no "
            "log_prob; for draws, pass a Histogram of them"
        ) from exc
    return log_p.reshape(g, n).T


def _normalize_density(density: Tensor, support: Tensor, eps: float) -> Tensor:
    non_negative = density.clamp_min(0.0)
    integral = torch.trapezoid(non_negative, support, dim=-1).clamp_min(eps)
    return non_negative / integral.unsqueeze(-1)


def _density_on(dist: Distribution, grid: Tensor, eps: float) -> Tensor:
    return _normalize_density(_log_density(dist, grid).exp(), grid, eps)


def predictive_agreement_score(
    predictive_views: Sequence[Distribution],
    *,
    n_support: int = 128,
    range_margin: float = 0.05,
    gaussian_std_span: float = 4.0,
    min_scale: float = 1e-4,
    eps: float = 1e-8,
    reduction: str = "none",
) -> Tensor:
    """Average pairwise symmetric KL divergence between predictive views, per row.

    Each view's density is evaluated on a common per-row grid of ``n_support``
    points, which spans every view (``mean -/+ gaussian_std_span * stddev``, the central
    99.8% of a quantile distribution, or the support of a histogram widened by
    ``range_margin``), and normalised there; the divergences are trapezoid integrals on
    that grid.

    Args:
        predictive_views: At least two predictions for the same rows.
        n_support: Points of the grid on which two densities are compared.
        range_margin: Margin added on both sides of a histogram's support, as a share of its width.
        gaussian_std_span: Half width of the grid around the mean, in standard deviations.
        min_scale: Smallest standard deviation of a view.
        eps: Floor of a density before its logarithm.
        reduction: ``"none"`` for one score per row, ``"mean"`` or ``"sum"``.
    """
    views = list(predictive_views)
    if len(views) < 2:
        raise ValueError("predictive_agreement_score requires at least two predictive views")
    n = _rows_of(views)
    grid = _common_grid(
        views,
        n,
        n_support=n_support,
        range_margin=range_margin,
        gaussian_std_span=gaussian_std_span,
        min_scale=min_scale,
    )
    densities = [_density_on(view, grid, eps) for view in views]
    pairwise_terms: list[Tensor] = []
    for left in range(len(views) - 1):
        p = densities[left]
        log_p = torch.log(p.clamp_min(eps))
        for right in range(left + 1, len(views)):
            q = densities[right]
            log_q = torch.log(q.clamp_min(eps))
            kl_pq = torch.trapezoid(p * (log_p - log_q), grid, dim=-1)
            kl_qp = torch.trapezoid(q * (log_q - log_p), grid, dim=-1)
            pairwise_terms.append(0.5 * (kl_pq + kl_qp))

    disagreement = torch.stack(pairwise_terms, dim=0).mean(dim=0)
    if reduction == "mean":
        return disagreement.mean()
    if reduction == "sum":
        return disagreement.sum()
    if reduction != "none":
        raise ValueError("reduction must be one of {'none', 'mean', 'sum'}")
    return disagreement


def _reduce_pseudo_loss_rows(
    row_loss: Tensor,
    sample_weights: Tensor | None,
    reduction: str,
    eps: float,
) -> Tensor:
    if sample_weights is not None:
        weights = sample_weights.to(device=row_loss.device, dtype=row_loss.dtype).reshape(-1)
        if weights.shape[0] != row_loss.shape[0]:
            raise ValueError("sample_weights must match the batch dimension")
        weighted = row_loss * weights
        if reduction == "mean":
            return weighted.sum() / weights.sum().clamp_min(eps)
        if reduction == "sum":
            return weighted.sum()
        if reduction == "none":
            return weighted
        raise ValueError("reduction must be one of {'none', 'mean', 'sum'}")

    if reduction == "mean":
        return row_loss.mean()
    if reduction == "sum":
        return row_loss.sum()
    if reduction == "none":
        return row_loss
    raise ValueError("reduction must be one of {'none', 'mean', 'sum'}")


def _is_gaussian(dist: Distribution) -> bool:
    base = dist.base_dist if is_a(dist, Independent) else dist
    return is_a(base, Normal)


def _row_moments(dist: Distribution, n: int, min_scale: float) -> tuple[Tensor, Tensor]:
    mean = _per_row(dist.mean, dist, n)
    var = _per_row(dist.variance, dist, n).clamp_min(min_scale**2)
    return mean, var


def _bin_masses(
    consensus: Distribution, edges: Tensor, grid: Callable[[], Tensor], eps: float
) -> Tensor:
    """Consensus probability of each bin ``[n, K]`` between per-row ``edges [n, K + 1]``; the end
    bins hold everything beyond the edges.

    Exact from ``consensus.cdf``; when the family has none, from the cumulative
    trapezoid of its density on ``grid()``.
    """
    n, k1 = edges.shape
    try:
        cdf = consensus.cdf(edges.T.reshape((k1,) + _value_shape(consensus))).reshape(k1, n).T
    except NotImplementedError:
        support = grid()
        density = _density_on(consensus, support, eps)
        cum = torch.cumulative_trapezoid(density, support, dim=-1)
        cum = torch.cat([torch.zeros_like(cum[:, :1]), cum], dim=-1)
        cdf = interp(edges.to(support.dtype), support, cum)
    upto = F.pad(F.pad(cdf[:, 1:-1], (1, 0)), (0, 1), value=1.0)
    return upto.diff(dim=-1).clamp_min(0.0)


def distributional_pseudo_loss(
    student_prediction: Distribution,
    consensus_prediction: Distribution,
    *,
    sample_weights: Tensor | None = None,
    reduction: str = "mean",
    n_support: int = 128,
    range_margin: float = 0.05,
    gaussian_std_span: float = 4.0,
    min_scale: float = 1e-4,
    eps: float = 1e-8,
) -> Tensor:
    r"""Cross-entropy of the student's predictive under the consensus, per row.

    The loss is :math:`-\mathbb{E}_{y \sim c}[\log p_s(y)]` for the consensus
    :math:`c` and the student :math:`p_s`, computed the way the student's family
    allows:

    * a ``Normal`` student: in closed form from the consensus mean and variance;
    * a :class:`~torchregress.distributions.Histogram` student: the cross-entropy of
      its bin probabilities with the consensus mass in each bin (from
      ``consensus.cdf``);
    * a :class:`~torchregress.distributions.QuantileDistribution` student: instead of
      a cross-entropy, the expected pinball loss of its quantiles under the consensus,
      averaged over its levels. This is the loss quantile heads train on, and it is
      smallest at the consensus quantiles;
    * any other student with a ``log_prob``: a trapezoid integral on a per-row grid
      that spans both distributions (see :func:`predictive_agreement_score`).

    Args:
        student_prediction: Prediction of the network in training.
        consensus_prediction: Prediction to follow, such as the mixture of several teacher views.
        sample_weights: Weight of each row, ``[n]``, for a weighted mean.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.
        n_support: Points of the grid on which two densities are compared.
        range_margin: Margin added on both sides of a histogram's support, as a share of its width.
        gaussian_std_span: Half width of the grid around the mean, in standard deviations.
        min_scale: Smallest standard deviation of a view.
        eps: Floor of a density before its logarithm.
    """
    student, consensus = student_prediction, consensus_prediction
    n = _rows_of([student, consensus])

    def grid() -> Tensor:
        return _common_grid(
            [student, consensus],
            n,
            n_support=n_support,
            range_margin=range_margin,
            gaussian_std_span=gaussian_std_span,
            min_scale=min_scale,
        )

    row_loss: Tensor | None = None
    if _is_gaussian(student):
        try:
            target_mean, target_var = _row_moments(consensus, n, min_scale)
        except NotImplementedError:
            pass
        else:
            student_mean, student_var = _row_moments(student, n, min_scale)
            row_loss = 0.5 * (
                math.log(2.0 * math.pi)
                + torch.log(student_var)
                + (target_var + (target_mean - student_mean).square()) / student_var
            )
    elif isinstance(student, QuantileDistribution):
        support = grid()
        target_density = _density_on(consensus, support, eps)
        q = student.values.reshape(n, -1)
        levels = torch.broadcast_to(student.levels, student.values.shape).reshape(n, -1)
        diff = support.unsqueeze(1) - q.unsqueeze(-1)  # [n, Q, G]
        tau = levels.unsqueeze(-1).to(diff.dtype)
        pinball = torch.maximum(tau * diff, (tau - 1.0) * diff)
        expected = torch.trapezoid(target_density.unsqueeze(1) * pinball, support.unsqueeze(1))
        row_loss = expected.mean(dim=-1)
    elif isinstance(student, Histogram):
        k1 = student.edges.shape[-1]
        edges = torch.broadcast_to(student.edges, student.batch_shape + (k1,)).reshape(n, k1)
        target = _bin_masses(consensus, edges, grid, eps)
        log_probs = student.probs.reshape(n, k1 - 1).clamp_min(eps).log()
        row_loss = -(target.to(log_probs.dtype) * log_probs).sum(dim=-1)
    if row_loss is None:
        support = grid()
        target_density = _density_on(consensus, support, eps)
        log_student = _log_density(student, support).clamp_min(math.log(eps))
        row_loss = -torch.trapezoid(target_density * log_student, support, dim=-1)

    return _reduce_pseudo_loss_rows(row_loss, sample_weights, reduction, eps)


def doubly_robust_pseudo_loss(
    labeled_loss: Tensor,
    labeled_pseudo_loss: Tensor,
    unlabeled_pseudo_loss: Tensor,
    *,
    weight: float = 1.0,
    labeled_weights: Tensor | None = None,
    pool: str = "all",
    eps: float = 1e-12,
) -> Tensor:
    """Doubly robust self-training loss (Zhu et al. 2023, NeurIPS, arXiv:2306.00265).

    Per-row student losses enter: ``labeled_loss`` against the true labels and
    ``labeled_pseudo_loss`` against the teacher's pseudo-labels on the same labelled
    rows, and ``unlabeled_pseudo_loss`` against the pseudo-labels on unlabelled rows.
    The loss is

    ``mean_L(l(y)) + weight * (mean_P(l(y_hat)) - mean_L(l(y_hat)))``

    where ``P`` pools every row (``pool="all"``, the paper's eq. with ``weight=1``)
    or only the unlabelled rows (``pool="unlabeled"``). When labelled and
    unlabelled rows share one distribution, the bracket has mean zero whatever the
    teacher, so a wrong teacher cannot pull the minimiser away from the labelled
    one; a good teacher cancels the labelled pseudo term and leaves the
    full-sample loss. ``weight`` (in ``[0, 1]`` for the usual curriculum) scales
    the correction; ``weight=0`` is the labelled loss alone.

    ``labeled_weights`` (e.g. gold weights ``a / pi(x)`` under label selection)
    turn both labelled means into Hajek means, so they estimate the population
    mean of the selected rows; the pooled mean stays unweighted.

    Args:
        labeled_loss: Loss of each labelled row against its label, ``[n]``.
        labeled_pseudo_loss: Loss of the same rows against the pseudo-labels, ``[n]``.
        unlabeled_pseudo_loss: Loss of the unlabelled rows against the pseudo-labels, ``[N]``.
        weight: Weight of the correction, from 0 (the labelled loss alone) to 1.
        labeled_weights: Weight of each labelled row, such as ``a / pi(x)`` under selection.
        pool: ``"all"`` or ``"unlabeled"``: the rows of the pooled mean.
        eps: Floor of the sum of ``labeled_weights``.
    """
    if pool not in ("all", "unlabeled"):
        raise ValueError(f"pool is 'all' or 'unlabeled', got {pool!r}")
    if not 0.0 <= float(weight) < math.inf:
        raise ValueError(f"weight must be finite and >= 0, got {weight}")
    ll = labeled_loss.reshape(-1)
    lp = labeled_pseudo_loss.reshape(-1)
    up = unlabeled_pseudo_loss.reshape(-1)
    if ll.shape != lp.shape:
        raise ValueError(
            "labeled_loss and labeled_pseudo_loss must hold the same labelled rows, "
            f"got {tuple(ll.shape)} and {tuple(lp.shape)}"
        )
    if ll.numel() == 0:
        raise ValueError("the doubly robust loss needs at least one labelled row")
    if labeled_weights is None:
        w = torch.ones_like(ll)
    else:
        w = labeled_weights.reshape(-1).to(ll)
        if w.shape != ll.shape:
            raise ValueError("labeled_weights must have one entry per labelled row")
        if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
            raise ValueError("labeled_weights must be finite and non-negative")
    wsum = w.sum()
    if float(wsum) <= eps:
        raise ValueError("labeled_weights sum to zero")
    supervised = (w * ll).sum() / wsum
    if float(weight) == 0.0:
        return supervised
    pooled = up if pool == "unlabeled" else torch.cat([up, lp])
    if pooled.numel() == 0:
        raise ValueError("pool='unlabeled' needs at least one unlabelled row")
    correction = pooled.mean() - (w * lp).sum() / wsum
    return supervised + float(weight) * correction


class SAGERegLoss(nn.Module):
    """Composite supervised + weighted distributional pseudo-supervision loss.

    The consensus of the unlabelled views is their equal-weight mixture, and the
    first view is pulled towards it with :func:`distributional_pseudo_loss`.
    Each row counts by its trust weight, from :func:`disagreement_to_weight`.

    Args:
        agreement_weight: Weight of the pseudo-label loss next to the supervised one.
        n_support: Points of the grid on which two densities are compared.
        range_margin: Margin added on both sides of a histogram's support, as a share of its width.
        gaussian_std_span: Half width of the grid around the mean, in standard deviations.
        min_scale: Smallest standard deviation of a view.
        eps: Floor of a density before its logarithm.
        detach_weights: Pass no gradient through the trust weights.
        tau: Temperature of the trust weights: a larger value gives flatter ones.
        weight_power: Exponent of the trust weights.
        hard_weight_threshold: Trust weights below this value become zero.
        batch_relative_mode: Standardize the disagreement within the batch first.
        batch_trust_top_k: Only the ``k`` rows of the batch on which the views agree best count.
    """

    def __init__(
        self,
        *,
        tau: float = 0.2,
        agreement_weight: float = 1.0,
        n_support: int = 128,
        range_margin: float = 0.05,
        gaussian_std_span: float = 4.0,
        min_scale: float = 1e-4,
        eps: float = 1e-8,
        detach_weights: bool = True,
        weight_power: float = 1.0,
        hard_weight_threshold: float | None = None,
        batch_relative_mode: bool = False,
        batch_trust_top_k: int | None = None,
    ) -> None:
        super().__init__()
        if tau <= 0.0:
            raise ValueError("tau must be positive")
        if agreement_weight < 0.0:
            raise ValueError("agreement_weight must be non-negative")
        if n_support < 8:
            raise ValueError("n_support must be at least 8")
        if weight_power <= 0.0:
            raise ValueError("weight_power must be positive")
        self.tau = tau
        self.agreement_weight = agreement_weight
        self.n_support = n_support
        self.range_margin = range_margin
        self.gaussian_std_span = gaussian_std_span
        self.min_scale = min_scale
        self.eps = eps
        self.detach_weights = detach_weights
        self.weight_power = weight_power
        self.hard_weight_threshold = hard_weight_threshold
        self.batch_relative_mode = batch_relative_mode
        self.batch_trust_top_k = batch_trust_top_k

    def agreement(self, unlabeled_views: Sequence[Distribution]) -> SAGERegAgreement:
        views = list(unlabeled_views)
        consensus = mixture(views)
        disagreement = predictive_agreement_score(
            views,
            n_support=self.n_support,
            range_margin=self.range_margin,
            gaussian_std_span=self.gaussian_std_span,
            min_scale=self.min_scale,
            eps=self.eps,
            reduction="none",
        )
        raw_weights = disagreement_to_weight(
            disagreement,
            self.tau,
            power=self.weight_power,
            eps=self.eps,
            hard_weight_threshold=self.hard_weight_threshold,
            batch_relative_mode=self.batch_relative_mode,
            batch_trust_top_k=self.batch_trust_top_k,
        )
        weights = raw_weights.detach() if self.detach_weights else raw_weights
        loss = distributional_pseudo_loss(
            views[0],
            consensus,
            sample_weights=weights,
            reduction="mean",
            n_support=self.n_support,
            range_margin=self.range_margin,
            gaussian_std_span=self.gaussian_std_span,
            min_scale=self.min_scale,
            eps=self.eps,
        )
        return SAGERegAgreement(
            loss=loss,
            disagreement=disagreement,
            weights=weights,
            consensus=consensus,
        )

    def forward(
        self,
        supervised_loss: Tensor,
        unlabeled_views: Sequence[Distribution],
    ) -> SAGERegOutput:
        agreement = self.agreement(unlabeled_views)
        supervised = as_like(supervised_loss, agreement.loss)
        if supervised.ndim > 0:
            supervised = supervised.mean()
        return SAGERegOutput(
            total_loss=supervised + self.agreement_weight * agreement.loss,
            supervised_loss=supervised,
            agreement=agreement,
        )


class TeacherStudentTrainer:
    """Modular Teacher-Student consistency trainer for semi-supervised regression.

    ``predictive_fn(model, x)`` returns the predictive distribution of the rows of
    ``x`` (one scalar target per row; see the module docstring). Each step draws
    ``n_views`` teacher views of the unlabelled rows (the first on ``x``, the others
    on ``augment_fn(x)``), takes their mixture as the consensus, and adds
    ``agreement_weight`` times the weighted :func:`distributional_pseudo_loss` of the
    student's predictive to the supervised loss.

    Orchestrates labeled and unlabeled training steps. Custom sample weighting
    policies can be injected to handle continuous heteroscedastic pseudo-labeling,
    conformal width gating, and target label shift prior correction.

    When ``sample_weight_fn`` is not given, per-sample trust weights come from
    :func:`disagreement_to_weight` applied to the inter-view disagreement, using
    ``tau``, ``weight_power``, ``hard_weight_threshold``, ``batch_relative_mode``
    and ``batch_trust_top_k`` (see that function for their meaning). These
    arguments are ignored when a custom ``sample_weight_fn`` is supplied.

    Args:
        optimizer: Optimizer of the student's parameters.
        supervised_loss_fn: ``supervised_loss_fn(model, x, y)``, the loss of labelled rows.
        predictive_fn: ``predictive_fn(model, x)``, the prediction for the rows of ``x``.
        augment_fn: Random change of the inputs for the teacher's views after the first.
        unsupervised_loss_fn: ``unsupervised_loss_fn(student, consensus, weights)`` in place of
            :func:`distributional_pseudo_loss`.
        sample_weight_fn: ``sample_weight_fn(views, consensus)``, the trust weight of each row, in
            place of the weights from the disagreement of the views.
        n_views: Number of teacher views.
        agreement_weight: Weight of the pseudo-label loss next to the supervised one.
        ema_decay: Decay of the teacher, an average of the student's past parameters. ``None``
            takes the student itself as the teacher.
        n_support: Points of the grid on which two densities are compared.
        range_margin: Margin added on both sides of a histogram's support, as a share of its width.
        gaussian_std_span: Half width of the grid around the mean, in standard deviations.
        min_scale: Smallest standard deviation of a view.
        eps: Floor of a density before its logarithm.
        detach_weights: Pass no gradient through the trust weights.
        tau: Temperature of the trust weights: a larger value gives flatter ones.
        weight_power: Exponent of the trust weights.
        hard_weight_threshold: Trust weights below this value become zero.
        batch_relative_mode: Standardize the disagreement within the batch first.
        batch_trust_top_k: Only the ``k`` rows of the batch on which the views agree best count.
    """

    def __init__(
        self,
        *,
        optimizer: torch.optim.Optimizer,
        supervised_loss_fn: Callable[[nn.Module, Tensor, Tensor], Tensor],
        predictive_fn: Callable[[nn.Module, Tensor], Distribution],
        augment_fn: Callable[[Tensor], Tensor] | None = None,
        unsupervised_loss_fn: Callable[[Distribution, Distribution, Tensor], Tensor] | None = None,
        sample_weight_fn: Callable[[Sequence[Distribution], Distribution], Tensor] | None = None,
        n_views: int = 4,
        agreement_weight: float = 1.0,
        ema_decay: float | None = 0.99,
        n_support: int = 128,
        range_margin: float = 0.05,
        gaussian_std_span: float = 4.0,
        min_scale: float = 1e-4,
        eps: float = 1e-8,
        detach_weights: bool = True,
        tau: float = 0.2,
        weight_power: float = 1.0,
        hard_weight_threshold: float | None = None,
        batch_relative_mode: bool = False,
        batch_trust_top_k: int | None = None,
    ) -> None:
        if n_views < 2:
            raise ValueError("n_views must be at least 2")
        if tau <= 0.0:
            raise ValueError("tau must be positive")
        if weight_power <= 0.0:
            raise ValueError("weight_power must be positive")

        self.optimizer = optimizer
        self.supervised_loss_fn = supervised_loss_fn
        self.predictive_fn = predictive_fn
        self.augment_fn = augment_fn if augment_fn is not None else (lambda x: x)
        self.n_views = n_views
        self.agreement_weight = agreement_weight
        self.ema_decay = ema_decay
        self.n_support = n_support
        self.range_margin = range_margin
        self.gaussian_std_span = gaussian_std_span
        self.min_scale = min_scale
        self.eps = eps
        self.detach_weights = detach_weights
        self.tau = tau
        self.weight_power = weight_power
        self.hard_weight_threshold = hard_weight_threshold
        self.batch_relative_mode = batch_relative_mode
        self.batch_trust_top_k = batch_trust_top_k

        # Set default loss function if not provided
        if unsupervised_loss_fn is not None:
            self.unsupervised_loss_fn = unsupervised_loss_fn
        else:
            self.unsupervised_loss_fn = self._default_unsupervised_loss

        # Set default weight function if not provided (uses SAGEReg KL disagreement weights)
        if sample_weight_fn is not None:
            self.sample_weight_fn = sample_weight_fn
        else:
            self.sample_weight_fn = self._default_sample_weight

    def _default_unsupervised_loss(
        self,
        student_pred: Distribution,
        consensus_pred: Distribution,
        weight: Tensor,
    ) -> Tensor:
        weights = weight.detach() if self.detach_weights else weight
        return distributional_pseudo_loss(
            student_pred,
            consensus_pred,
            sample_weights=weights,
            reduction="mean",
            n_support=self.n_support,
            range_margin=self.range_margin,
            gaussian_std_span=self.gaussian_std_span,
            min_scale=self.min_scale,
            eps=self.eps,
        )

    def _default_sample_weight(
        self,
        predictive_views: Sequence[Distribution],
        consensus_pred: Distribution,
    ) -> Tensor:
        disagreement = predictive_agreement_score(
            predictive_views,
            n_support=self.n_support,
            range_margin=self.range_margin,
            gaussian_std_span=self.gaussian_std_span,
            min_scale=self.min_scale,
            eps=self.eps,
            reduction="none",
        )
        return disagreement_to_weight(
            disagreement,
            tau=self.tau,
            power=self.weight_power,
            eps=self.eps,
            hard_weight_threshold=self.hard_weight_threshold,
            batch_relative_mode=self.batch_relative_mode,
            batch_trust_top_k=self.batch_trust_top_k,
        )

    def compute_consensus(self, predictive_views: Sequence[Distribution]) -> Distribution:
        """The consensus of the teacher's views: their equal-weight mixture."""
        return mixture(list(predictive_views))

    def _teacher_views(self, teacher: nn.Module, x_unlabeled: Tensor) -> list[Distribution]:
        with torch.no_grad():
            views = [self.predictive_fn(teacher, x_unlabeled)]
            for _ in range(self.n_views - 1):
                views.append(self.predictive_fn(teacher, self.augment_fn(x_unlabeled)))
        return views

    def fit(
        self,
        model: nn.Module,
        labeled_loader: Sequence[Any] | torch.utils.data.DataLoader[Any],
        unlabeled_loader: Sequence[Any] | torch.utils.data.DataLoader[Any],
        val_loader: Sequence[Any] | torch.utils.data.DataLoader[Any] | None = None,
        *,
        epochs: int = 1,
        lr_schedule: str = "constant",
        lr_min: float = 0.0,
        steps_per_epoch: str | int = "labeled",
        patience: int | None = None,
    ) -> dict[str, list[float]]:
        """Train ``model`` for ``epochs`` epochs.

        With ``val_loader`` (labelled ``(x, y)`` batches held out from training)
        the supervised loss is evaluated on it after every epoch and recorded in
        ``history["val_loss"]``; at the end the model gets the weights of the
        epoch with the lowest validation loss (``history["best_epoch"]``,
        1-based).  ``patience`` stops training after that many epochs without
        improvement; it needs ``val_loader``.

        ``lr_schedule="cosine"`` lowers the learning rate of each parameter group from
        its own value to ``lr_min`` over the epochs, and puts it back at the end.

        ``steps_per_epoch`` sets how many paired (labelled, unlabelled) steps an
        epoch takes, so that unlabelled exposure is a choice rather than a side
        effect of the labelled loader's length:

        * ``"labeled"``: one pass over the labelled loader; the unlabelled loader is
          cycled or cut short.
        * ``"unlabeled"``: one pass over the unlabelled loader; the labelled
          loader is cycled.
        * ``"max"``: as many steps as the longer of the two.
        * an ``int``: that many steps, cycling both.

        A loader that runs out is restarted (re-iterated, so a shuffling
        ``DataLoader`` reshuffles). ``history["unlabeled_rows"]`` records the
        unlabelled rows seen in each epoch, the quantity a budget-matched
        comparison has to hold fixed.
        """
        n_steps = _resolve_steps_per_epoch(steps_per_epoch, labeled_loader, unlabeled_loader)
        if patience is not None:
            if val_loader is None:
                raise ValueError("patience needs a val_loader")
            if isinstance(patience, bool) or int(patience) < 1:
                raise ValueError("patience must be a positive int")
        best_val, best_state, best_epoch, bad = math.inf, None, 0, 0
        teacher = copy.deepcopy(model).eval() if self.ema_decay is not None else model
        history: dict[str, list[float]] = {
            "total_loss": [],
            "supervised_loss": [],
            "unsupervised_loss": [],
            "mean_weight": [],
            "mean_disagreement": [],
            "unlabeled_rows": [],
        }
        if val_loader is not None:
            history["val_loss"] = []
        if lr_schedule not in ("constant", "cosine"):
            raise ValueError(
                f"unknown lr_schedule: {lr_schedule!r} (expected 'constant' or 'cosine')"
            )
        groups = self.optimizer.param_groups
        rates = [float(g["lr"]) for g in groups]
        for epoch_idx in range(epochs):
            if lr_schedule == "cosine":
                share = 0.5 * (1.0 + math.cos(math.pi * epoch_idx / max(epochs - 1, 1)))
                for g, rate in zip(groups, rates, strict=True):
                    g["lr"] = max(rate * share, float(lr_min))
            unlabeled_rows = 0
            if n_steps is None:  # "labeled": one pass, any iterable (no len needed)
                pairs = zip(labeled_loader, _restarting(unlabeled_loader))
            else:
                pairs = islice(
                    zip(_restarting(labeled_loader), _restarting(unlabeled_loader)), n_steps
                )
            for labeled_batch, unlabeled_batch in pairs:
                model.train()
                x_labeled, y_labeled = _split_labeled_batch(labeled_batch)
                x_unlabeled = _split_unlabeled_batch(unlabeled_batch)
                unlabeled_rows += int(x_unlabeled.shape[0])

                self.optimizer.zero_grad()
                supervised_loss = self.supervised_loss_fn(model, x_labeled, y_labeled)
                student_pred = self.predictive_fn(model, x_unlabeled)
                predictive_views = self._teacher_views(teacher, x_unlabeled)
                consensus = self.compute_consensus(predictive_views)

                # Compute pluggable sample weights
                weight = self.sample_weight_fn(predictive_views, consensus)
                if self.detach_weights:
                    weight = weight.detach()

                unsupervised_loss = self.unsupervised_loss_fn(student_pred, consensus, weight)
                total_loss = supervised_loss + self.agreement_weight * unsupervised_loss
                total_loss.backward()
                self.optimizer.step()
                if teacher is not model and self.ema_decay is not None:
                    _ema_update(teacher, model, self.ema_decay)

                disagreement = predictive_agreement_score(
                    predictive_views,
                    n_support=self.n_support,
                    range_margin=self.range_margin,
                    gaussian_std_span=self.gaussian_std_span,
                    min_scale=self.min_scale,
                    eps=self.eps,
                    reduction="none",
                )
                history["total_loss"].append(float(total_loss.detach().item()))
                history["supervised_loss"].append(float(supervised_loss.detach().item()))
                history["unsupervised_loss"].append(float(unsupervised_loss.detach().item()))
                history["mean_weight"].append(float(weight.detach().mean().item()))
                history["mean_disagreement"].append(float(disagreement.detach().mean().item()))
            if not history["total_loss"]:
                raise ValueError("loaders passed to TeacherStudentTrainer.fit must not be empty")
            history["unlabeled_rows"].append(float(unlabeled_rows))
            if val_loader is not None:
                val = self._validation_loss(model, val_loader)
                history["val_loss"].append(val)
                if val < best_val:
                    best_val, best_epoch, bad = val, epoch_idx + 1, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    bad += 1
                    if patience is not None and bad >= int(patience):
                        break
        if lr_schedule == "cosine":
            for g, rate in zip(groups, rates, strict=True):
                g["lr"] = rate
        if best_state is not None:
            model.load_state_dict(best_state)
            history["best_epoch"] = [float(best_epoch)]
        return history

    def _validation_loss(self, model: nn.Module, val_loader: Any) -> float:
        """Row-weighted mean supervised loss over ``val_loader`` in eval mode."""
        was_training = model.training
        model.eval()
        total, rows = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                x, y = _split_labeled_batch(batch)
                n = int(x.shape[0])
                total += float(self.supervised_loss_fn(model, x, y)) * n
                rows += n
        model.train(was_training)
        if rows == 0:
            raise ValueError("val_loader must not be empty")
        return total / rows


def _restarting(loader: Any) -> Any:
    """Yield from ``loader`` forever, re-iterating it each time it runs out."""
    while True:
        empty = True
        for batch in loader:
            empty = False
            yield batch
        if empty:
            raise ValueError("loaders passed to TeacherStudentTrainer.fit must not be empty")


def _resolve_steps_per_epoch(steps: str | int, labeled: Any, unlabeled: Any) -> int | None:
    """Steps per epoch, or ``None`` for one pass over the labelled loader."""
    if isinstance(steps, bool):
        raise TypeError("steps_per_epoch must be 'labeled', 'unlabeled', 'max' or an int")
    if isinstance(steps, int):
        if steps < 1:
            raise ValueError("steps_per_epoch must be >= 1")
        return steps
    if steps not in ("labeled", "unlabeled", "max"):
        raise ValueError(
            f"unknown steps_per_epoch {steps!r} (expected 'labeled', 'unlabeled', 'max' or an int)"
        )
    if steps == "labeled":
        return None
    try:
        n_lab, n_unl = len(labeled), len(unlabeled)
    except TypeError as exc:
        raise TypeError(
            f"steps_per_epoch={steps!r} needs loaders with len(); pass an int instead"
        ) from exc
    if n_lab == 0 or n_unl == 0:
        raise ValueError("loaders passed to TeacherStudentTrainer.fit must not be empty")
    return n_unl if steps == "unlabeled" else max(n_lab, n_unl)


def _split_labeled_batch(batch: Any) -> tuple[Tensor, Tensor]:
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        x, y = batch[0], batch[1]
    else:
        raise ValueError("labeled batches must yield (x, y, ...) tuples")
    if not torch.is_tensor(x) or not torch.is_tensor(y):
        raise ValueError("labeled batch entries must be tensors")
    return x, y


def _split_unlabeled_batch(batch: Any) -> Tensor:
    x = batch[0] if isinstance(batch, (tuple, list)) else batch
    if not torch.is_tensor(x):
        raise ValueError(
            "unlabeled batches must yield tensors or tuples whose first entry is a tensor"
        )
    return x


__all__ = [
    "SAGERegAgreement",
    "SAGERegLoss",
    "SAGERegOutput",
    "TeacherStudentTrainer",
    "disagreement_to_weight",
    "uncertainty_to_weight",
    "distributional_pseudo_loss",
    "doubly_robust_pseudo_loss",
    "predictive_agreement_score",
]
