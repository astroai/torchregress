r"""Joint conformal regions of any predictive distribution over several targets.

A :class:`ConformalScore` says how atypical a target vector is under a prediction,
:class:`JointConformal` calibrates it, and a :class:`JointRegion` is the set of targets below
the calibrated threshold. :class:`CrossConformalRegion` does the same with the fold models of a
cross-validation, built by :meth:`JointRegressor.region
<torchregress.joint.JointRegressor.region>` with ``cv``.

:class:`HPDScore` draws from the prediction, and is valid only when calibration and test scores
are computed the same way: each :class:`JointRegion` draws its own reference set once, with the
``n_samples`` stored on the score, so its membership test is deterministic.
"""

from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import ArrayLike
from scipy.special import chdtri, gammaincinv, gammaln
from torch import Tensor
from torch.distributions import Distribution, MixtureSameFamily
from torch.types import _size

from .._parameters import Shown
from .._rows import check_fresh, mark, not_fitted, records_fit, row_keys
from ..conformal import _outputs as _out
from ..conformal._thresholds import Calibration, rank
from ..distributions._special import _observed_terms
from ..distributions._support import atoms, is_a, is_discrete, massive, nearest
from ..distributions.operators import Mixture
from ..distributions.pytree import _draw, tree_map
from ..utils.numerics import (
    as_float,
    as_like,
    full_precision,
    safe_cholesky,
    seeded,
    solve_root,
    to_tensor,
)
from ..utils.validation import alpha_levels, refuse_missing
from ._common import sample_shape_of
from .predictive import (
    AffineJoint,
    DistributionJoint,
    GaussianJoint,
    JointPredictive,
    MixtureJoint,
    SampleJoint,
    as_joint,
    kernel_centres,
    rescale,
    smoothed,
)

__all__ = [
    "ConformalScore",
    "CrossConformalRegion",
    "DensityScore",
    "HPDScore",
    "JointConformal",
    "JointRegion",
    "LatentScore",
    "MahalanobisScore",
    "MaxResidualScore",
]

_State = dict[str, Tensor]
# How much wider than the prediction its copies are that propose points for a volume.
_WIDTHS = (1.0, 2.0, 4.0, 8.0)
_BOX_SEED = 0x2F6E2B1


# ═══════════════════════════════════════════════════════════════════════════════
# helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _nan_as_inf(scores: Tensor) -> Tensor:
    """``NaN`` scores become ``+inf`` (other values, ``+inf`` included, are kept)."""
    return torch.where(torch.isnan(scores), torch.full_like(scores, math.inf), scores)


#: Below this survival probability the masked Mahalanobis score switches from
#: ``-log Q(a, x)`` to the large-``x`` expansion of the upper incomplete gamma.
_SF_SWITCH = 1e-280


def _chi2_tail_terms(a: Any, x: Any) -> Any:
    """``1 + (a-1)/x + (a-1)(a-2)/x^2 + (a-1)(a-2)(a-3)/x^3`` (works on tensors and arrays)."""
    t1 = (a - 1.0) / x
    t2 = t1 * (a - 2.0) / x
    return 1.0 + t1 + t2 + t2 * (a - 3.0) / x


def _chi2_neg_log_sf(quad: Tensor, dof: Tensor) -> Tensor:
    r"""``-log P(chi2_dof > quad)``, accurate far into the tail.

    Computed in double precision (on the host for MPS, which has none) as
    :math:`-\log Q(k/2, q/2)`; where :math:`Q` drops below ``1e-280`` the
    expansion :math:`\Gamma(a, x) \approx x^{a-1} e^{-x}\,(1 + (a-1)/x + \dots)`
    takes over, so the value keeps growing with ``quad`` instead of overflowing.
    """
    host = quad.device.type == "mps"
    q = (quad.cpu() if host else quad).to(torch.float64).clamp(min=0.0)
    a = 0.5 * (dof.cpu() if host else dof).to(q).clamp(min=1.0)
    x = 0.5 * q
    sf = torch.special.gammaincc(a, x)
    cdf = torch.special.gammainc(a, x)
    # -log1p(-F) keeps typical rows apart where 1 - F rounds to 1 (small F, large k).
    direct = torch.where(cdf < 0.5, -torch.log1p(-cdf), -torch.log(sf))
    xs = x.clamp(min=1.0)
    series = _chi2_tail_terms(a, xs).clamp(min=1e-300)
    asymptotic = x - (a - 1.0) * torch.log(xs) + torch.lgamma(a) - torch.log(series)
    out = torch.where(sf > _SF_SWITCH, direct, asymptotic)
    return out.to(device=quad.device, dtype=quad.dtype)


def _chi2_isf_from_neg_log(t: np.ndarray, dof: int) -> np.ndarray:
    """Inverse of :func:`_chi2_neg_log_sf` in ``quad`` for ``dof`` degrees of freedom."""
    t = np.asarray(t, dtype=np.float64)
    out = np.where(np.isinf(t), np.inf, 0.0)
    finite = np.isfinite(t)
    with np.errstate(under="ignore"):
        p = np.exp(-np.where(finite, t, 0.0))
    direct = finite & (p > _SF_SWITCH)
    low = direct & (p > 0.5)  # small t: F = -expm1(-t) keeps its digits
    out[low] = 2.0 * gammaincinv(0.5 * dof, -np.expm1(-t[low]))
    high = direct & ~low
    out[high] = chdtri(dof, p[high])
    tail = finite & ~direct
    if tail.any():
        a, target = 0.5 * dof, t[tail]
        x = target + max(a - 1.0, 0.0) * np.log(target)  # start near the solution
        for _ in range(60):
            f = x - (a - 1.0) * np.log(x) + gammaln(a) - np.log(_chi2_tail_terms(a, x)) - target
            x = np.maximum(x - f / (1.0 - (a - 1.0) / x), 0.5 * x)
        out[tail] = 2.0 * x
    return out


def _like_input(out: Tensor, y: Tensor) -> Tensor:
    """Scores ``[n, S]`` of the flattened candidates of ``y`` back to ``y.shape[:-1]``."""
    return out.T.reshape(y.shape[:-1])


# ═══════════════════════════════════════════════════════════════════════════════
# scores
# ═══════════════════════════════════════════════════════════════════════════════


class ConformalScore(Shown, ABC):
    """Conformity score :math:`s(x, y)`: small means typical under the predictive.

    Subclasses implement :meth:`_evaluate`, and :meth:`_prepare` when the score
    needs per-row reference quantities (draws, moments).  A
    :class:`JointRegion` prepares them once and keeps them, so its membership
    test is a fixed function of ``y``.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import ConformalScore
        >>> class L1Score(ConformalScore):  # custom score: L1 distance to the centre
        ...     name = "l1"
        ...     def _evaluate(self, predictive, y, mask, state):
        ...         return (y - predictive.center).abs().sum(-1)  # y: [n, d] or [*S, n, d]
        ...
        >>> dist = MultivariateNormal(torch.zeros(2, 2), torch.eye(2))
        >>> L1Score().score(dist, torch.tensor([[1.0, -2.0], [0.5, 0.5]]))
        tensor([3., 1.])
    """

    name: str = "score"
    #: The score accepts a missing-target mask (``True`` = observed).
    supports_mask: bool = False
    #: With a mask, rows with different observed targets are scored on one scale, so a
    #: threshold calibrated on rows with missing targets also applies to a complete row.
    mask_comparable: bool = False
    #: The score reads the density: draws are smoothed by a normal kernel to have one.
    needs_density: bool = False

    def _on(self, predictive: Distribution) -> JointPredictive:
        """The predictive that the score reads."""
        joint = as_joint(predictive)
        if self.needs_density and not joint.has_density:
            with torch.no_grad():
                joint = smoothed(joint)
        self._require(joint)
        return joint

    def _require(self, predictive: JointPredictive) -> None:
        """Raise a clear error if the predictive lacks a needed capability."""

    def _require_mask(self, predictive: JointPredictive) -> None:
        """Raise if the score cannot handle missing targets for this predictive."""
        if not self.supports_mask:
            raise ValueError(f"{type(self).__name__} does not support missing-target masks")

    def score(self, predictive: Distribution, y: Tensor, mask: Tensor | None = None) -> Tensor:
        """Scores: ``y [n, d] -> [n]``, ``y [*S, n, d] -> [*S, n]``.

        Monte Carlo scores draw a fresh reference set on every call.
        """
        joint = self._on(predictive)
        y = joint._check(y)
        if mask is not None:
            self._require_mask(joint)
            mask = joint._check_mask(y, mask, density=False)
        with torch.no_grad():
            return self._evaluate(joint, y, mask, self._prepare(joint))

    def _prepare(self, predictive: JointPredictive) -> _State:
        return {}

    @abstractmethod
    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Tensor | None, state: _State
    ) -> Tensor:
        """Scores of ``y`` given the prepared ``state``."""

    def _closed_log_volume(self, state: _State, threshold: Tensor, masked: bool) -> Tensor | None:
        """Closed-form log-volume ``[n, L]`` of the region, if any."""
        return None

    def _closed_box(
        self, state: _State, threshold: Tensor, masked: bool
    ) -> tuple[Tensor, Tensor] | None:
        """Exact bounding box ``([n, L, d], [n, L, d])``, if any."""
        return None


class DensityScore(ConformalScore):
    r"""Regions above one density level, the same for every row (DR-CP).

    The score is the negative log density, :math:`s(x, y) = -\log \hat p(y \mid x)`, so the
    region is :math:`\{y : \hat p(y \mid x) \ge e^{-\hat t}\}`: the smallest volume, on average
    over the rows, if the prediction is correct (Lei et al. 2018; Dheur et al. 2025).  With a
    mask the score is the negative log density of the observed sub-vector, which
    needs a predictive with ``exact_marginals``.  That value depends on how many
    targets are observed (each one adds about 1.4 nats for a standard normal), so a
    region calibrated with a mask answers ``contains(y, mask=...)`` only: for a
    complete row without a mask, and for volumes, draws and boxes, calibrate on
    complete rows.  A row with a broad prediction has less of its mass above the common
    level, and so a lower coverage: :class:`HPDScore` gives every row the same mass, and
    says what the density of draws is.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import DensityScore
        >>> dist = MultivariateNormal(torch.zeros(2, 2), torch.eye(2))
        >>> y = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
        >>> torch.allclose(DensityScore().score(dist, y), -dist.log_prob(y))
        True
    """

    name = "density"
    supports_mask = True
    needs_density = True

    def _require_mask(self, predictive: JointPredictive) -> None:
        if not predictive.exact_marginals:
            raise ValueError(
                "DensityScore with a mask needs a predictive with exact_marginals; "
                f"{predictive!r} cannot integrate out missing targets"
            )

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Tensor | None, state: _State
    ) -> Tensor:
        return -predictive.log_prob(y, mask)


class HPDScore(ConformalScore):
    r"""Regions of highest density with the same mass in every row (HPD-split).

    .. math::
        s(x, y) = h(x, y) = P_{Y' \sim \hat p(\cdot \mid x)}
        \big[\hat p(Y' \mid x) > \hat p(y \mid x)\big] \in [0, 1].

    The region is the HPD set of :math:`\hat p(\cdot \mid x)` with mass
    :math:`\hat t`, so its density level adapts to each row (Izbicki, Shimizu,
    Stern 2022).

    The level is estimated from ``n_samples`` reference draws per row, linear in the log
    density between them.  Beyond them it goes on by the difference in log density: above 1
    for a target that is less likely than every draw, below 0 for one that is more likely.
    So the targets that a predictive is too narrow for keep their order, and the region a
    finite size.  Calibration and test scores must use the same ``n_samples``, which is why it
    is stored here.

    Draws alone (``Empirical``, a network trained by the energy score) have no density.  They
    get the one of 256 of them, each with a normal kernel, as wide as is best for a normal
    law (Scott 1992): their standard deviation times :math:`(4 / ((d + 2) K))^{1 / (d + 4)}`.

    Args:
        n_samples: Reference draws per row, at least 2.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import HPDScore
        >>> _ = torch.manual_seed(0)
        >>> dist = MultivariateNormal(torch.zeros(2, 2), torch.eye(2))
        >>> y = torch.tensor([[0.5, 0.0], [2.0, 1.0]])
        >>> s = HPDScore(n_samples=4000).score(dist, y)
        >>> s.round(decimals=1)  # 1 - exp(-r^2 / 2) at a distance r from the mode
        tensor([0.1000, 0.9000])
    """

    name = "hpd"
    needs_density = True

    def __init__(self, n_samples: int = 256) -> None:
        if n_samples < 2:
            raise ValueError(f"n_samples must be at least 2, got {n_samples}")
        self.n_samples = int(n_samples)

    def _prepare(self, predictive: JointPredictive) -> _State:
        ref = _draw(predictive, self.n_samples, predictive.log_prob)  # [M, n]
        return {"ref": ref.T.sort(dim=1).values.contiguous()}  # [n, M]

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Tensor | None, state: _State
    ) -> Tensor:
        ref = state["ref"]
        lp = predictive.log_prob(y).reshape(-1, len(ref)).T.to(ref).contiguous()  # [n, S]
        last = ref.shape[1] - 1
        above = torch.searchsorted(ref, lp, right=True).clamp(1, last)
        low, high = ref.gather(1, above - 1), ref.gather(1, above)
        inner = lp.clamp(ref[:, :1], ref[:, -1:])
        share = torch.where(high > low, (inner - low) / (high - low), 1.0)
        level = 1.0 - (above - 1 + share) / last
        return _like_input(level + (inner - lp), y)


class LatentScore(ConformalScore):
    r"""Latent norm, :math:`s(x, y) = \lVert T^{-1}(y; x) \rVert_2` (L-CP).

    :math:`T^{-1}` is the predictive's map to a standard-normal latent space
    (``to_latent``).  The region is the pre-image of a latent ball of radius
    :math:`\hat t`; for a Gaussian predictive it is the Mahalanobis ellipsoid.
    Exact and about a hundred times cheaper than sampling scores (Dheur et al.
    2025).

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import LatentScore
        >>> dist = MultivariateNormal(torch.zeros(2, 2), 4.0 * torch.eye(2))
        >>> LatentScore().score(dist, torch.tensor([[6.0, 8.0], [0.0, 0.0]]))  # |y| / 2
        tensor([5., 0.])
    """

    name = "latent"

    def _require(self, predictive: JointPredictive) -> None:
        if not predictive.has_latent:
            raise ValueError(
                f"LatentScore needs a predictive with a latent map; {predictive!r} has none"
            )

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Tensor | None, state: _State
    ) -> Tensor:
        return torch.linalg.vector_norm(predictive.to_latent(y), dim=-1)


class MahalanobisScore(ConformalScore):
    r"""Standardized residual (ellipsoid), from the predictive mean and covariance.

    Without a mask,

    .. math::
        s(x, y) = \sqrt{(y - m)^\top \Sigma^{-1} (y - m)},
        \qquad m = \hat{\mathbb E}[Y \mid x],\ \Sigma = \widehat{\mathrm{Cov}}[Y \mid x].

    With a mask (observed set :math:`O`, :math:`k = |O|`) the quadratic form of
    the observed sub-vector is mapped through the :math:`\chi^2_k` log survival
    function,

    .. math::
        s(x, y) = -\log\Big(1 - F_{\chi^2_k}\big((y_O - m_O)^\top \Sigma_{OO}^{-1}
        (y_O - m_O)\big)\Big),

    so that rows with different numbers of observed targets share one scale
    (Braun et al. 2025, who use :math:`F_{\chi^2_k}` itself; the log survival
    function orders rows the same way but does not round to the constant 1 for
    distant rows, which tied calibration scores and made the region the whole
    space).  It is computed in double precision, with an asymptotic expansion
    far in the tail.  The guarantee then holds for test points with the
    same missingness mechanism.  A region calibrated with a mask keeps this scale
    at test time (a test row without a mask is treated as fully observed).  For
    heads whose moments are Monte Carlo the moments are drawn once per call
    (calibration) and once per region (test).

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import MahalanobisScore
        >>> dist = MultivariateNormal(torch.zeros(2, 2), torch.eye(2))
        >>> MahalanobisScore().score(dist, torch.tensor([[3.0, 4.0], [0.0, 0.0]]))  # 5 and 0
        tensor([5., 0.])
    """

    name = "mahalanobis"
    supports_mask = True
    mask_comparable = True  # every pattern is on the chi-square log-survival scale

    def _prepare(self, predictive: JointPredictive) -> _State:
        if isinstance(predictive, GaussianJoint):
            return {"mean": predictive.loc, "chol": predictive.scale_tril}
        cov = predictive.covariance_matrix  # first: Monte Carlo moments then draw once for both
        # The covariance of a constant target, or of few draws, is singular and gets a jitter.
        return {"mean": predictive.mean, "chol": safe_cholesky(cov)}

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Tensor | None, state: _State
    ) -> Tensor:
        resid, chol = y - state["mean"].to(y), state["chol"].to(y)
        if mask is None:
            return torch.linalg.vector_norm(solve_root(chol, resid), dim=-1)
        # Exact marginalisation of the missing targets.
        quad, k = _observed_terms(chol, resid, mask)[0], mask.sum(-1).to(y)
        level = _chi2_neg_log_sf(quad, k)
        return torch.where(k > 0, level, torch.zeros_like(level))

    @staticmethod
    def _radius(threshold: Tensor, masked: bool, d: int) -> Tensor:
        if not masked:
            return threshold
        t = threshold.detach().cpu().double().clamp(min=0.0).numpy()
        r2 = as_like(_chi2_isf_from_neg_log(t, d), threshold)
        return r2.sqrt()

    def _closed_log_volume(self, state: _State, threshold: Tensor, masked: bool) -> Tensor | None:
        d = int(state["mean"].shape[-1])
        r = self._radius(threshold, masked, d)
        log_ball = 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1.0)
        half_log_det = state["chol"].diagonal(dim1=-2, dim2=-1).log().sum(-1).to(r)
        return log_ball + d * r.log() + half_log_det.unsqueeze(-1)

    def _closed_box(
        self, state: _State, threshold: Tensor, masked: bool
    ) -> tuple[Tensor, Tensor] | None:
        d = int(state["mean"].shape[-1])
        r = self._radius(threshold, masked, d).unsqueeze(-1)  # [n, L, 1]
        mean = state["mean"].to(r).unsqueeze(1)
        half = r * torch.linalg.vector_norm(state["chol"], dim=-1).to(r).unsqueeze(1)
        return mean - half, mean + half


class MaxResidualScore(ConformalScore):
    r"""Largest standardized absolute residual (a box with a joint guarantee).

    .. math::
        s(x, y) = \max_j \frac{\lvert y_j - m_j \rvert}{s_j},
        \qquad s_j = \sqrt{\Sigma_{jj}},

    with the maximum over observed targets only under a mask.  The region is the
    box :math:`\prod_j [m_j - \hat t s_j, m_j + \hat t s_j]`.  A maximum over
    fewer targets is smaller, so a threshold calibrated with a mask is too small for
    a complete row: such a region answers ``contains(y, mask=...)`` only, and the
    box, its volume and draws need a calibration on complete rows.  A target with
    zero predicted spread contributes 0 when its residual is 0 and ``+inf``
    otherwise.

    Why one calibrated maximum gives a *joint* guarantee:
    :math:`Y \in \text{box}` if and only if :math:`s(X, Y) \le \hat t`, and the
    conformal argument applies to that single scalar, so
    :math:`P(\text{all } d \text{ targets inside}) \ge 1 - \alpha`.  Calibrating
    each target separately at :math:`1 - \alpha` only controls each marginal;
    the probability that *all* are covered is only bounded below by
    :math:`1 - d\alpha` (Bonferroni) and falls short of :math:`1 - \alpha`
    unless the targets are perfectly dependent.

    The *max-rank* variant (rank each target's residual first, then take the
    maximum rank) needs the corrected order statistic of Schlembach, Smirnov and
    Winands (COPA 2026): the usual score-space implementation is one order
    statistic too small.  Max-rank is not implemented here.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import MaxResidualScore
        >>> cov = torch.diag(torch.tensor([1.0, 4.0, 9.0]))  # standard deviations 1, 2, 3
        >>> dist = MultivariateNormal(torch.zeros(1, 3), cov)
        >>> MaxResidualScore().score(dist, torch.tensor([[1.0, 4.0, 3.0]]))  # max(1/1, 4/2, 3/3)
        tensor([2.])
    """

    name = "max_residual"
    supports_mask = True

    def _prepare(self, predictive: JointPredictive) -> _State:
        std = predictive.variance.sqrt()  # first: Monte Carlo moments then draw once for both
        mean = predictive.mean
        return {"mean": mean, "std": std}

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Tensor | None, state: _State
    ) -> Tensor:
        mean, std = state["mean"].to(y), state["std"].to(y)
        resid = (y - mean).abs()
        # A target with zero predicted spread: no residual is no excess (0, not 0 / 0),
        # any residual is infinitely far.
        r = torch.where(resid == 0, torch.zeros_like(resid), resid / std)
        if mask is not None:
            r = torch.where(mask, r, torch.zeros_like(r))
        return r.amax(dim=-1)

    def _closed_log_volume(self, state: _State, threshold: Tensor, masked: bool) -> Tensor | None:
        log_std = state["std"].to(threshold).log().sum(-1, keepdim=True)  # [n, 1]
        d = int(state["std"].shape[-1])
        return d * (2.0 * threshold).log() + log_std

    def _closed_box(
        self, state: _State, threshold: Tensor, masked: bool
    ) -> tuple[Tensor, Tensor] | None:
        t = threshold.unsqueeze(-1)  # [n, L, 1]
        mean = state["mean"].to(t).unsqueeze(1)
        half = t * state["std"].to(t).unsqueeze(1)
        return mean - half, mean + half


def default_score(predictive: JointPredictive, masked: bool = False) -> ConformalScore:
    """The score of a prediction that names none (``masked``: some targets are missing)."""
    if masked or isinstance(predictive, GaussianJoint):
        return MahalanobisScore()
    return HPDScore()


# ═══════════════════════════════════════════════════════════════════════════════
# calibration
# ═══════════════════════════════════════════════════════════════════════════════


class JointConformal(Shown):
    r"""Conformal regions of several targets, from one score of the whole vector.

    A :class:`ConformalScore` :math:`s(x, y)` is small for targets that are typical under the
    prediction. With :math:`\hat t` the :math:`\lceil (n + 1)(1 - \alpha) \rceil`-th smallest
    score of the :math:`n` calibration rows, the region of a new row is

    .. math::
        R_\alpha(x) = \{\, y : s(x, y) \le \hat t \,\}, \qquad
        P\bigl(Y_{n+1} \in R_\alpha(X_{n+1})\bigr) \ge 1 - \alpha,

    if the calibration rows and the new row are exchangeable, whatever the model. The coverage is
    that of the whole vector, on average over rows. ``groups``, ``weights`` and ``x`` work as in
    :mod:`torchregress.conformal`.

    A call returns the predictions carrying their regions:
    :func:`~torchregress.distributions.contains` tests joint membership, and
    :func:`~torchregress.distributions.interval` gives the bounding boxes.
    :meth:`region` returns the :class:`JointRegion` itself, for volumes and draws.

    Args:
        alpha: Miscoverage rate, or several (nested regions, in that order).
        score: The conformity score. Default: :class:`MahalanobisScore` for a Gaussian (its
            ellipsoids are the sets of highest density) and for calibration rows with missing
            targets, otherwise :class:`HPDScore`, whose sets follow several modes.

    Attributes:
        score_: The score of the fit.
        threshold_: The threshold :math:`\hat t`, ``[]``; one per level for several, and a
            leading axis for the groups.
        groups_: The groups, sorted.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.distributions import contains, interval
        >>> from torchregress.joint import JointConformal
        >>> _ = torch.manual_seed(0)
        >>> cov = torch.tensor([[1.0, 0.9], [0.9, 1.0]])
        >>> def predict(n):
        ...     return MultivariateNormal(torch.zeros(n, 2), cov)
        >>> cp = JointConformal(alpha=0.1).fit(predict(500), predict(500).sample())
        >>> out = cp(predict(2000))  # the predictions, carrying their ellipses
        >>> round(contains(out, predict(2000).sample()).float().mean().item(), 2)
        0.91
        >>> lower, upper = interval(out)  # bounding boxes
        >>> lower.shape
        torch.Size([2000, 2])

    References:
        Dheur, Fontana, Estievenart, Desobry & Ben Taieb (2025). A Unified Comparative Study
        with Generalized Conformity Scores for Multi-Output Conformal Regression. *ICML*.
        https://arxiv.org/abs/2501.10533

        Braun, Berta, Jordan & Bach (2025). Multivariate Standardized Residuals for Conformal
        Prediction. https://arxiv.org/abs/2507.20941
    """

    _fit_call = "fit(pred, y)"

    def __init__(
        self,
        alpha: float | Sequence[float] = 0.1,
        score: ConformalScore | None = None,
    ) -> None:
        if not (score is None or isinstance(score, ConformalScore)):
            raise TypeError(f"score must be a ConformalScore, got {score!r}")
        self.alpha = alpha
        self.score = score
        self._alphas, self._scalar = alpha_levels(alpha)
        self.threshold_: Tensor | None = None
        self.groups_: Tensor | None = None
        self._calibration: Calibration | None = None
        self._rows: tuple[Tensor | None, Tensor | None] = (None, None)

    def _calibrate(
        self,
        pred: JointPredictive,
        y: ArrayLike,
        *,
        mask: ArrayLike | None = None,
        **kwargs: Any,
    ) -> JointConformal:
        """The thresholds of :meth:`fit`, without its checks of the calibration rows."""
        score = self.score_ = self.score or default_score(pred, mask is not None)
        pred = score._on(pred)
        y = pred._check(y)
        if y.dim() != 2:
            raise ValueError(f"calibration y must be [n, d], got {tuple(y.shape)}")
        if mask is not None:
            score._require_mask(pred)
            mask = pred._check_mask(y, mask, density=False)
        seen = torch.ones_like(y, dtype=torch.bool) if mask is None else mask
        refuse_missing(f"{type(self).__name__}.fit", "y", y, seen)
        with torch.no_grad():
            scores = score._evaluate(pred, y, mask, score._prepare(pred))
        scores = _nan_as_inf(scores)  # a failed score counts as atypical (see JointRegion)
        if mask is not None:  # rows with nothing observed say nothing
            keep = mask.any(-1).to(scores.device)
            scores = scores[keep]
            for name in ("groups", "weights", "x"):
                if kwargs.get(name) is not None:
                    value = to_tensor(kwargs[name])
                    kwargs[name] = value[keep.to(value.device)]
        cal = self._calibration = Calibration(scores, self._alphas, type(self).__name__, **kwargs)
        table = cal.table[:, :, 0]
        table = table[:, 0] if self._scalar else table
        self.groups_ = cal.group_ids
        self.threshold_ = table[0] if cal.group_ids is None else table
        self._masked = mask is not None
        self._event_dim = pred.event_dim
        return self

    @records_fit
    def fit(
        self,
        pred: Distribution,
        y: ArrayLike,
        *,
        mask: ArrayLike | None = None,
        groups: ArrayLike | None = None,
        weights: ArrayLike | None = None,
        x: ArrayLike | None = None,
        bandwidth: float | None = None,
        rows: ArrayLike | None = None,
    ) -> JointConformal:
        """Calibrate on held-out rows.

        Args:
            pred: Predictions of ``n`` rows that the model was not trained on.
            y: Their targets ``[n, d]``.
            mask: ``[n, d]``, ``True`` where a target is observed, for scores with
                ``supports_mask`` (and, for :class:`DensityScore`, predictions with
                ``exact_marginals``). The guarantee then holds for new rows with the same
                missingness, scored with their mask (``region.contains(y, mask=...)``). Only
                :class:`MahalanobisScore` puts all patterns on one scale, and so also gives
                regions of complete rows.
            groups: ``[n]`` integers, for one threshold per group.
            weights: ``[n]`` weights of the rows, for covariate shift: the density ratio of the
                new inputs to these inputs, on any scale. The call then needs ``test_weights``.
            x: ``[n, p]`` features, for thresholds that count the rows near a new row more.
            bandwidth: Width of these neighbourhoods, in standard deviations of each feature.
                Default: Scott's rule ``n ** (-1 / (p + 4))``, or what leaves about ``10 / alpha``
                rows in each if that is wider.
            rows: Integer ids of the rows, if these are what tells a repeated row, rather than
                equal predictions and targets.

        Raises:
            ValueError: If a step upstream of ``pred`` was fitted on some of these rows, or if
                they are too few for ``alpha``.
        """
        joint = self._joint(pred)
        target = joint._check(y)
        keys, ids = row_keys(pred, target, rows)
        check_fresh(pred, keys, ids, type(self).__name__, cross_fits=False)
        self._calibrate(
            joint, target, mask=mask, groups=groups, weights=weights, x=x, bandwidth=bandwidth
        )
        assert self._calibration is not None
        self._calibration.require_bounded()
        self._rows = (keys, ids)
        return self

    @full_precision
    def __call__(
        self,
        pred: Distribution,
        *,
        groups: ArrayLike | None = None,
        test_weights: ArrayLike | None = None,
        x: ArrayLike | None = None,
    ) -> Distribution:
        """The predictions of new rows, carrying their calibrated regions.

        Args:
            pred: Predictions of ``m`` new rows.
            groups: ``[m]`` groups of the new rows, after a fit with ``groups``.
            test_weights: ``[m]`` weights of the new rows, or one number, on the scale of
                ``weights``, after a fit with these.
            x: ``[m, p]`` features of the new rows, after a fit with ``x``.

        Raises:
            ValueError: If a region is the whole space of the targets, because too little weight
                is left to the calibration rows.
        """
        call = {"groups": groups, "test_weights": test_weights, "x": x}
        region = self._bounded_region(pred, **call)
        return mark(_out.with_set(pred, _out.RegionSet(region)), pred, self, **call)

    def _joint(self, pred: Any) -> JointPredictive:
        return as_joint(pred)

    def _make_region(self, *args: Any) -> JointRegion:
        return JointRegion(*args)

    def _bounded_region(self, pred: Any, **call: Any) -> JointRegion:
        """:meth:`region`, refused when some row's region is the whole target space."""
        region = self.region(pred, **call)
        hint = _out.UNBOUNDED_HINT if call["x"] is None else _out.LOCAL_HINT
        _out.require_bounded(
            region.threshold.amax(-1), min(self._alphas), type(self).__name__, hint
        )
        return region

    @full_precision
    def region(
        self,
        pred: Distribution,
        *,
        groups: ArrayLike | None = None,
        test_weights: ArrayLike | None = None,
        x: ArrayLike | None = None,
    ) -> JointRegion:
        """The regions themselves, for volumes, draws and bounding boxes. Takes the arguments of
        the call; a row left with too little calibration weight gets an infinite threshold."""
        if self._calibration is None:
            raise not_fitted(self, self._fit_call)
        joint = self.score_._on(self._joint(pred))
        if joint.event_dim != self._event_dim:
            raise ValueError(
                f"calibrated on {self._event_dim} targets, but the prediction has "
                f"{joint.event_dim}: a threshold belongs to the target vector it was calibrated "
                "on (for a subset, fit on marginal(pred, dims))"
            )
        threshold = self._calibration.at(
            joint.batch_size, groups=groups, test_weights=test_weights, x=x
        )[:, :, 0]
        with torch.no_grad():
            state = self.score_._prepare(joint)
        return self._make_region(
            joint, self.score_, self.alpha, threshold, state, self._masked, self._scalar
        )


# ═══════════════════════════════════════════════════════════════════════════════
# regions
# ═══════════════════════════════════════════════════════════════════════════════


class _SpreadLatent(JointPredictive):
    r"""``base`` with a latent normal 1, 2, 4 and 8 times as wide, in equal parts.

    Its density is that of ``base`` times the mean over these widths :math:`c` of
    :math:`c^{-d} \exp(r^2 (1 - c^{-2}) / 2)`, with :math:`r` the latent norm of the point.
    """

    has_density = True

    def __init__(self, base: JointPredictive) -> None:
        self.base = base
        super().__init__(base.batch_shape, base.event_shape)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        shape = self._extended_shape(sample_shape)
        z = torch.randn(shape, dtype=self.dtype, device=self.device)
        widths = z.new_tensor(_WIDTHS)
        pick = torch.randint(len(widths), (*shape[:-1], 1), device=z.device)
        return self.base.from_latent(widths[pick] * z)

    def log_prob(self, value: Tensor, mask: Tensor | None = None) -> Tensor:
        r2 = self.base.to_latent(value).square().sum(-1, keepdim=True)
        widths = r2.new_tensor(_WIDTHS)
        log_ratio = 0.5 * r2 * (1 - widths**-2) - self.event_dim * widths.log()
        return self.base.log_prob(value) + log_ratio.logsumexp(-1) - math.log(len(widths))


def _law(joint: JointPredictive) -> Distribution:
    """The distribution in ``joint``, which knows where it has point masses."""
    if isinstance(joint, MixtureJoint):
        return Mixture([_law(c) for c in joint._joints], joint.logits)
    return joint.distribution if isinstance(joint, DistributionJoint) else joint


def _spread(law: JointPredictive) -> JointPredictive:
    """A density that covers ``law`` and what lies far outside it, to propose points from. That
    of counts covers the unit cells around them."""
    if isinstance(law, AffineJoint):
        return rescale(_spread(law.base), law.loc, law.scale)
    if isinstance(law, MixtureJoint):
        return MixtureJoint([_spread(c) for c in law._joints], law.logits)
    if law.has_latent:
        return _SpreadLatent(law)
    dist = getattr(law, "distribution", None)
    if law.has_density and is_a(dist, MixtureSameFamily):
        each, logits = dist.component_distribution, cast(Tensor, dist.mixture_distribution.logits)
        parts = [tree_map(lambda t, i=i: t[:, i], each) for i in range(each.batch_shape[1])]
        return MixtureJoint([_spread(as_joint(c)) for c in parts], logits)
    if is_discrete(_law(law)):
        draws = as_float(law.sample((256,)))
        law = SampleJoint(draws + torch.rand_like(draws) - 0.5)
    first = law if law.has_density else smoothed(law)
    return MixtureJoint([first, *(smoothed(law, 64, c) for c in _WIDTHS[1:])])


class JointRegion:
    r"""Calibrated joint regions :math:`R_\alpha(x_i) = \{y : s(x_i, y) \le t_i\}`.

    Built by :meth:`JointConformal.region`; one region per row and level.  Every function
    that takes a prediction takes a region in its place: ``coverage(region, y)`` counts the rows
    whose targets are all inside, and ``interval(region)`` gives the :meth:`bounding_box`.

    **Targets of interest and nuisance targets.**  To obtain a region for a
    subset of targets only (integrating out the nuisance ones), calibrate and
    build the region on ``marginal(predictive, dims)`` with targets
    ``y[:, dims]``.  The guarantee then applies to the sub-vector ``y[:, dims]``.

    Attributes:
        predictive: Predictive of the rows.
        score: The conformity score.
        alpha: Level(s), as given to :class:`JointConformal`.
        threshold: ``[n, L]`` per-row thresholds (after weights and groups).
        mask_region: Optional region used by :meth:`contains` when a mask is
            passed (set by :meth:`JointRegressor.region
            <torchregress.joint.JointRegressor.region>` when the conformal rows
            had missing targets: this region is then calibrated on complete rows
            and ``mask_region`` on the masked scores).

    A score that is ``NaN`` (a failed evaluation) counts as ``+inf``, in
    calibration and in membership alike: such a point is outside every region
    with a finite threshold and inside a region whose threshold is ``+inf``.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.joint import JointConformal, LatentScore
        >>> _ = torch.manual_seed(0)
        >>> dist = MultivariateNormal(torch.zeros(300, 2), torch.eye(2))
        >>> y_cal = dist.sample()  # [n, d]
        >>> cp = JointConformal([0.5, 0.1], LatentScore()).fit(dist, y_cal)
        >>> new = MultivariateNormal(torch.zeros(3, 2), torch.eye(2))
        >>> region = cp.region(new)  # nested 50% and 90% regions of 3 rows
        >>> region.n_levels
        2
        >>> region.contains(torch.zeros(3, 2))  # the mode is inside both levels
        tensor([[True, True],
                [True, True],
                [True, True]])
        >>> log_vol, _ = region.log_volume()  # closed form for a Gaussian latent ball
        >>> log_vol.shape
        torch.Size([3, 2])
        >>> lower, upper = region.bounding_box()
        >>> lower.shape  # [n, levels, d]
        torch.Size([3, 2, 2])
        >>> region.sample((5,), level=1).shape  # draws from inside the 90% region, [S, n, d]
        torch.Size([5, 3, 2])
    """

    def __init__(
        self,
        predictive: JointPredictive,
        score: ConformalScore,
        alpha: float | Sequence[float],
        threshold: Tensor,
        state: _State,
        masked: bool,
        scalar: bool,
    ) -> None:
        self.predictive = predictive
        self.score = score
        self.alpha = alpha
        self.threshold = threshold
        self._state = state
        self._masked = masked
        self._scalar = scalar
        self.mask_region: JointRegion | None = None

    @property
    def n_levels(self) -> int:
        return int(self.threshold.shape[1])

    @property
    def _carrier(self) -> Distribution:
        """The prediction that carries this region, for the functions that take predictions."""
        return _out.with_set(self.predictive, _out.RegionSet(self))

    def _squeeze(self, out: Tensor, axis: int) -> Tensor:
        return out.select(axis, 0) if self._scalar else out

    def _level(self, level: int | None) -> int:
        if level is None:
            if self.n_levels != 1:
                raise ValueError("several levels: pass level= (an index into alpha)")
            return 0
        if not 0 <= level < self.n_levels:
            raise ValueError(f"level must be in [0, {self.n_levels}), got {level}")
        return level

    def _scores(self, y: Tensor, mask: Tensor | None = None) -> Tensor:
        if self._masked and mask is None:
            mask = torch.ones(
                self.predictive.batch_size,
                self.predictive.event_dim,
                dtype=torch.bool,
                device=y.device,
            )
        with torch.no_grad():
            return _nan_as_inf(self.score._evaluate(self.predictive, y, mask, self._state))

    @property
    def covers_complete_rows(self) -> bool:
        """Whether the threshold applies to complete rows.

        ``False`` for a region calibrated with a mask by a score without
        ``mask_comparable`` (:class:`DensityScore`, :class:`MaxResidualScore`): it
        answers ``contains(y, mask=...)`` only, and ``contains(y)``,
        :meth:`log_volume`, :meth:`sample` and :meth:`bounding_box` raise.
        """
        return not self._masked or self.score.mask_comparable

    def _require_complete_rows(self, what: str) -> None:
        """Refuse a complete-row use of a threshold that is only valid with a mask."""
        if not self.covers_complete_rows:
            raise ValueError(
                f"{what} needs a threshold for complete rows, but this region was calibrated "
                f"on rows with missing targets with {self.score!r}, whose values depend on how "
                "many targets are observed (on complete rows such a 90% region covered 33% "
                "in a five-target example). Pass mask= to contains(), fit on complete "
                "rows, or use MahalanobisScore, which puts every pattern on one scale."
            )

    def _inside(self, y: Tensor) -> Tensor:
        """Membership of fully observed ``y [*S, n, d]``: ``[*S, n, L]``."""
        self._require_complete_rows("membership of complete rows")
        s = self._scores(y)
        return s.unsqueeze(-1) <= self.threshold.to(s)

    def contains(self, y: ArrayLike, mask: ArrayLike | None = None) -> Tensor:
        """Membership: ``y [n, d] -> [n, L]``, ``[*S, n, d] -> [*S, n, L]``.

        The level axis ``L`` is dropped for a scalar ``alpha``.

        Args:
            y: Targets.
            mask: Boolean ``[n, d]`` (``True`` = observed); only for a region
                calibrated with a mask.  A row with nothing observed is inside.
        """
        y = self.predictive._check(y)
        if mask is not None and self.mask_region is not None:
            return self.mask_region.contains(y, mask)
        if mask is not None:
            if not self._masked:
                raise ValueError("this region was calibrated without a mask; pass none")
            mask = self.predictive._check_mask(y, mask, density=False)
        else:
            self._require_complete_rows("contains() without a mask")
        s = self._scores(y, mask)
        inside = s.unsqueeze(-1) <= self.threshold.to(s)
        if mask is not None:
            inside = inside | (~mask.any(-1)).unsqueeze(-1)
        return self._squeeze(inside, -1)

    def log_volume(self, n_samples: int = 1024) -> tuple[Tensor, Tensor]:
        r"""Log Lebesgue volume of each region and its standard error, ``[n]`` or ``[n, L]``.

        Closed forms for the Mahalanobis ellipsoid
        (:math:`\log V = \log V_d + d \log r + \tfrac12 \log\det\Sigma`, with
        :math:`V_d` the unit-ball volume) and the max-residual box
        (:math:`\sum_j \log(2 \hat t s_j)`); their standard error is zero.
        Otherwise importance sampling,

        .. math::
            \hat V = \frac1K \sum_{k=1}^K
            \frac{\mathbf 1[Y_k \in R]}{q(Y_k \mid x)},
            \qquad Y_k \sim q(\cdot \mid x),

        with the delta-method standard error
        :math:`\mathrm{se}(\log \hat V) = \mathrm{sd}(w_k) / (\sqrt K\, \bar w)`.
        The region of a prediction that is too narrow reaches far into its tails, where draws
        of the prediction itself hardly come: they miss most of the volume, and the
        standard error does not tell.  So :math:`q` averages the prediction and copies of it
        that are 2, 4 and 8 times as wide, with a wider latent normal where it has
        one, and otherwise wider normal kernels around 64 draws (Owen and Zhou 2000).

        ``+inf`` for an infinite threshold; ``-inf`` (standard error ``nan``) when no draw
        falls inside.  The volume of counts or classes is the number of points in the region.
        A single value that has a probability, such as the limit of censored targets, has none.

        Args:
            n_samples: Number of draws :math:`K` per row, where there is no closed form.
        """
        self._require_complete_rows("log_volume()")
        t = self.threshold
        closed = self.score._closed_log_volume(self._state, t, self._masked)
        if closed is not None:
            est, se = closed, torch.zeros_like(closed)
        else:
            est, se = self._importance_log_volume(n_samples)
        infinite = torch.isinf(t) & (t > 0)
        est = torch.where(infinite.to(est.device), torch.full_like(est, math.inf), est)
        se = torch.where(infinite.to(se.device), torch.zeros_like(se), se)
        return self._squeeze(est, -1), self._squeeze(se, -1)

    def _importance_log_volume(self, n_samples: int) -> tuple[Tensor, Tensor]:
        law = _law(self.predictive)
        whole, masses = is_discrete(law), atoms(law)
        with torch.no_grad():
            # Counts in other units, as 0.1 times a count, have cells of no known size.
            q = self.predictive if masses > 1 and not whole else _spread(self.predictive)

            def each(y: Tensor) -> tuple[Tensor, Tensor]:
                inside = self._inside(y.round() if whole else y)
                if masses == 1:  # the limit of censored targets has no length
                    inside = inside & ~massive(law, y).any(-1, keepdim=True)
                return q.log_prob(y), inside

            log_q, inside = _draw(q, n_samples, each)
            inside = inside & torch.isfinite(log_q).unsqueeze(-1)  # [K, n, L]
        neg = (-log_q).unsqueeze(-1).expand_as(inside)
        terms = torch.where(inside, neg, torch.full_like(neg, -math.inf))
        est = torch.logsumexp(terms, dim=0) - math.log(n_samples)  # [n, L]
        ratio = (terms - est).exp()  # w_k / mean(w)
        se = ratio.std(dim=0) / math.sqrt(n_samples)
        return est, se

    def _propose(self, n_draws: int, level: int) -> tuple[Tensor, Tensor]:
        """One rejection round: candidate draws ``[B, n, d]`` and which are kept ``[B, n]``."""
        with torch.no_grad():
            return _draw(
                self.predictive, n_draws, lambda y: (as_float(y), self._inside(y)[..., level])
            )

    def sample(
        self,
        sample_shape: _size = torch.Size(),
        *,
        level: int | None = None,
        max_rounds: int = 50,
    ) -> Tensor:
        """Draws ``[*sample_shape, n, d]`` from the predictive restricted to the region.

        Rejection sampling: batches of ``2 S`` predictive draws per round are
        kept when inside the region, for at most ``max_rounds`` rounds.
        Fallback when acceptance is tiny: a row that is still short is filled
        by resampling its accepted draws with replacement (no longer
        independent), and a row with no accepted draw is filled with ``nan``;
        both cases emit a ``RuntimeWarning``.

        Args:
            sample_shape: Draws per row, such as ``(S,)`` (draws first, as for a
                predictive).
            level: Index into ``alpha`` (required with several levels).
            max_rounds: Rejection rounds.
        """
        shape = sample_shape_of(sample_shape)
        n_samples = shape.numel()
        lvl = self._level(level)
        n, d = self.predictive.batch_size, self.predictive.event_dim
        out: Tensor | None = None
        count: Tensor | None = None
        for _ in range(max_rounds):
            draws, inside = self._propose(2 * n_samples, lvl)  # [B, n, d], [B, n]
            if out is None or count is None:
                out = torch.full(
                    (n_samples, n, d), math.nan, dtype=draws.dtype, device=draws.device
                )
                count = torch.zeros(n, dtype=torch.long, device=draws.device)
            rank = inside.long().cumsum(dim=0) - 1 + count
            keep = inside & (rank < n_samples)
            cols, rows = keep.nonzero(as_tuple=True)
            out[rank[cols, rows], rows] = draws[cols, rows]
            count = count + keep.sum(dim=0)
            if bool((count >= n_samples).all()):
                break
        assert out is not None and count is not None
        short = count < n_samples
        if bool(short.any()):
            warnings.warn(
                f"{int(short.sum())} row(s) accepted fewer than {n_samples} draws in "
                f"{max_rounds} rounds; resampling accepted draws (nan where none)",
                RuntimeWarning,
                stacklevel=2,
            )
            pos = torch.arange(n_samples, device=out.device).unsqueeze(1)
            src = torch.rand(n_samples, n, device=out.device) * count.clamp(min=1)
            src = src.long().clamp(max=n_samples - 1)
            filled = torch.gather(out, 0, src.unsqueeze(-1).expand(n_samples, n, d))
            need = (pos >= count) & (count > 0)
            out = torch.where(need.unsqueeze(-1), filled, out)
        return out.reshape(shape + (n, d))

    def _outermost(self, draws: Tensor, level: int, sign: int) -> Tensor:
        """The largest (``sign=1``) or smallest value ``[n, d]`` of each target in the region.

        The outermost of ``draws [S, n, d]`` moves on in rounds of 32 trial points: by the
        difference of two draws, as in differential evolution (Storn and Price 1997), or
        toward the pole of the ellipsoid with the covariance of the draws. The search ends ten
        rounds after the last one that moved a row by a fifth of its distance.
        """
        s, n, d = draws.shape
        rows, half = torch.arange(n, device=draws.device), 16
        law = _law(self.predictive)
        masses = atoms(law)
        centre = draws.mean(0)
        away = draws - centre
        ends = []
        for j in range(d):
            slope = (away * away[..., j : j + 1]).mean(0)  # of all targets on target j
            slope = slope / slope[:, j : j + 1].clamp_min(torch.finfo(slope.dtype).tiny)
            slope[:, j] = 1.0  # also where all draws are equal
            end = draws[(sign * draws[..., j]).argmax(0), rows]
            size, left = torch.ones_like(end[:, 0]), 10
            for _ in range(100):
                one, other = torch.randint(s, (2, half, n), device=draws.device)
                step = draws[one, rows] - draws[other, rows]
                step = step * (sign * step[..., j : j + 1]).sign()
                u, v, w = torch.rand(3, half, n, 1, dtype=draws.dtype, device=draws.device)
                gone = end[:, j : j + 1] - centre[:, j : j + 1]
                far = gone * (1.0 + 0.5 * u.square())
                far = far + sign if masses > 1 else far  # the next count
                w[: half // 2] = 1.0
                toward = w * (centre + far * slope - end)
                trial = end + torch.cat([size.unsqueeze(-1) * v * step, toward])
                trial = nearest(law, trial) + 0.0 if masses else trial  # and not -0.0
                inside = self._inside(trial)[..., level]
                best, i = torch.where(inside, sign * trial[..., j], -math.inf).max(0)
                gain = best - sign * end[:, j]
                end = torch.where(gain.unsqueeze(-1) > 0, trial[i, rows], end)
                size = size * torch.where(inside[:half].float().mean(0) > 0.2, 1.3, 0.7)
                left = 10 if bool((gain > 0.2 * gone[:, 0].abs()).any()) else left - 1
                if not left:
                    break
            ends.append(end[:, j])
        return torch.stack(ends, dim=-1)

    def bounding_box(self, n_samples: int = 512) -> tuple[Tensor, Tensor]:
        """Lower and upper corners ``[n, d]`` (``[n, L, d]`` with several levels).

        Exact for the box and the ellipsoid.  Otherwise a search inside the region, for each
        target and side, from the outermost of ``n_samples`` draws (:meth:`sample`) outward in
        rounds of 32 trial points, ten or more.  For a prediction given as draws, it also starts
        from these.  The box is never too large.  It is 0.3% too small for an ellipsoid in five
        dimensions, and 1.2% in 16; for counts, 0.5% in five and 3% in 12.  The search has a
        random stream of its own, so a region always gets the same box.  ``-inf``/``+inf`` for
        an infinite threshold.

        Args:
            n_samples: Draws per row from which the search starts.
        """
        self._require_complete_rows("bounding_box()")
        closed = self.score._closed_box(self._state, self.threshold, self._masked)
        if closed is not None:
            lower, upper = closed
        else:
            ends = []
            kernels = kernel_centres(self.predictive)
            with seeded(_BOX_SEED):
                for level in range(self.n_levels):
                    draws = self.sample((n_samples,), level=level)
                    if kernels is not None:  # a lone kernel far out hardly gives a draw
                        inside = self._inside(kernels)[..., level].unsqueeze(-1)
                        other = draws[torch.arange(len(kernels)) % len(draws)]
                        draws = torch.cat([draws, torch.where(inside, kernels, other)])
                    ends.append(torch.stack([self._outermost(draws, level, s) for s in (-1, 1)]))
            lower, upper = torch.stack(ends, dim=2)  # [2, n, L, d]
            infinite = (torch.isinf(self.threshold) & (self.threshold > 0)).unsqueeze(-1)
            infinite = infinite.to(lower.device)
            lower = torch.where(infinite, -math.inf, lower)
            upper = torch.where(infinite, math.inf, upper)
        return self._squeeze(lower, 1), self._squeeze(upper, 1)

    def __repr__(self) -> str:
        return (
            f"JointRegion(score={self.score!r}, alpha={self.alpha}, "
            f"n={self.predictive.batch_size}, d={self.predictive.event_dim})"
        )


class _CrossScore(ConformalScore):
    r"""Rank of a candidate among the out-of-fold calibration scores.

    :math:`r(y) = \sum_k \#\{i \in S_k : s_i < t_k(y)\}`, with :math:`t_k(y)` the
    score of :math:`y` under fold predictive :math:`k` (``bases[k]``).  Holds the
    fold predictives of the test rows, their prepared states and the sorted fold
    scores, so it belongs to one :class:`CrossConformalRegion`.
    """

    supports_mask = True

    def __init__(
        self,
        bases: Sequence[ConformalScore],
        fold_predictives: Sequence[JointPredictive],
        fold_states: Sequence[_State],
        fold_scores: Sequence[Tensor],
    ) -> None:
        self.bases = list(bases)
        self.mask_comparable = all(b.mask_comparable for b in self.bases)
        names = list(dict.fromkeys(b.name for b in self.bases))
        self.name = "cross-" + "/".join(names)
        self.fold_predictives = list(fold_predictives)
        self._fold_states = list(fold_states)
        self._sorted = [s.sort().values.contiguous() for s in fold_scores]

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Tensor | None, state: _State
    ) -> Tensor:
        rank: Tensor | None = None
        for base, pred, fold_state, ref in zip(
            self.bases, self.fold_predictives, self._fold_states, self._sorted
        ):
            t = _nan_as_inf(base._evaluate(pred, y.to(pred.dtype), mask, fold_state))
            below = torch.searchsorted(ref.to(t), t.contiguous(), right=False)
            rank = below if rank is None else rank + below.to(rank.device)
        assert rank is not None
        return rank.to(y.dtype)

    def __repr__(self) -> str:
        return f"_CrossScore(bases={self.bases!r})"


class CrossConformalRegion(JointRegion):
    r"""Cross-conformal regions (Vovk 2015) from ``K`` fold models.

    Every calibration row :math:`i` belongs to one fold :math:`k(i)` and is
    scored by the fold predictive that was fitted without that fold,
    :math:`s_i = s(\hat p_{k(i)}(\cdot \mid x_i), y_i)`.  A candidate :math:`y` at a
    test row :math:`x` gets the :math:`K` scores
    :math:`t_k(y) = s(\hat p_k(\cdot \mid x), y)` and the p-value

    .. math::
        p(y) = \frac{1 + \sum_{i=1}^N \mathbf 1\big[s_i \ge t_{k(i)}(y)\big]}{N + 1},
        \qquad R_\alpha(x) = \{\, y : p(y) > \alpha \,\}.

    Equivalently :math:`r(y) = \sum_k \#\{i \in S_k : s_i < t_k(y)\} \le
    \lceil (N + 1)(1 - \alpha) \rceil - 1`, which is how membership is computed:
    ``threshold`` holds that rank bound (``+inf`` when every point is inside)
    and ``score`` is the rank (``score.name`` is ``"cross-"`` and the names of the
    fold scores), whose ``score.bases`` are the conformity scores of the fold
    predictives, one per fold (they may differ: ``score="auto"`` picks per fold
    predictive).  With :math:`K = 1` this is the split conformal set.

    **Guarantee.**  Barber, Candès, Ramdas and Tibshirani (2021, Theorem 4 and
    Remark 1) prove, for exchangeable data, folds of equal size :math:`N/K` and
    a fitting procedure that treats its training rows symmetrically,

    .. math::
        P\big(Y \in R_\alpha(X)\big) \ge 1 - 2\alpha
        - \min\Big\{\frac{2(1 - 1/K)}{N/K + 1}, \frac{1 - K/N}{K + 1}\Big\}
        \ge 1 - 2\alpha - \sqrt{2/N}.

    Their proof is written for the absolute residual and uses the score only
    through comparisons of :math:`s_i` with :math:`t_{k(i)}`, so it applies to
    any score computed from the fold model.  The bound is not :math:`1 - \alpha`:
    realised coverage is typically close to :math:`1 - \alpha` (and varies less
    across data sets than a split region on a fraction of the rows), but only
    :math:`1 - 2\alpha` minus the term above is proved.

    :meth:`sample`, :meth:`bounding_box` and :meth:`log_volume` propose points from
    ``predictive``, the average of the fold predictives.

    Args:
        predictive: Predictive of the test rows used to propose points (the
            equal-weight mixture of the fold predictives).
        score: Conformity score of the fold predictives, or one per fold.
        alpha: Miscoverage level(s).
        fold_predictives: The ``K`` fold predictives of the test rows.
        fold_scores: ``K`` one-dimensional tensors: the out-of-fold calibration
            scores of the rows of each fold (``NaN`` counts as ``+inf``).
        masked: The calibration scores were computed with a missing-target mask
            (``score.supports_mask`` required); test candidates are then scored
            as fully observed unless :meth:`contains` gets a mask.

    Attributes:
        n_calibration_: Calibration scores :math:`N` (all folds).

    Example:
        >>> import torch
        >>> from torchregress.joint import CrossConformalRegion, JointRegressor
        >>> _ = torch.manual_seed(0)
        >>> x, y = torch.randn(150, 2), torch.randn(150, 2)
        >>> model = JointRegressor("gaussian", hidden_dim=16, max_epochs=10, cv=3, device="cpu")
        >>> model = model.fit(x, y)
        >>> region = model.region(x[:4], alpha=0.2)  # cross-conformal: every row calibrates
        >>> isinstance(region, CrossConformalRegion), region.contains(y[:4]).shape
        (True, torch.Size([4]))
    """

    def __init__(
        self,
        predictive: Distribution,
        score: ConformalScore | Sequence[ConformalScore],
        alpha: float | Sequence[float],
        fold_predictives: Sequence[Distribution],
        fold_scores: Sequence[Tensor],
        *,
        masked: bool = False,
    ) -> None:
        joint, folds = as_joint(predictive), [as_joint(p) for p in fold_predictives]
        if len(folds) != len(fold_scores) or not folds:
            raise ValueError("one score tensor is needed per fold predictive")
        n, d = joint.batch_size, joint.event_dim
        if any(p.batch_size != n or p.event_dim != d for p in folds):
            raise ValueError("fold predictives must have the rows and targets of predictive")
        bases = [score] * len(folds) if isinstance(score, ConformalScore) else list(score)
        if len(bases) != len(folds):
            raise ValueError("one score is needed per fold predictive")
        for base in bases:
            if masked and not base.supports_mask:
                raise ValueError(f"{type(base).__name__} does not support missing-target masks")
        alphas, scalar = alpha_levels(alpha)
        folds = [base._on(pred) for base, pred in zip(bases, folds)]
        scores = [_nan_as_inf(s.detach().reshape(-1)) for s in fold_scores]
        with torch.no_grad():
            states = [base._prepare(pred) for base, pred in zip(bases, folds)]
        n_cal = sum(int(s.numel()) for s in scores)
        n_inf = sum(int(torch.isposinf(s).sum()) for s in scores)
        bounds = []
        for a in alphas:
            k = rank(n_cal, a)
            # r(y) <= N - n_inf for every y: the region is everything once that fits.
            bounds.append(math.inf if n_cal - n_inf <= k - 1 else float(k - 1))
        threshold = torch.tensor(bounds, dtype=joint.dtype).expand(n, len(alphas)).clone()
        cross = _CrossScore(bases, folds, states, scores)
        super().__init__(joint, cross, alpha, threshold, {}, masked, scalar)
        self.n_calibration_ = n_cal

    def __repr__(self) -> str:
        score = self.score
        assert isinstance(score, _CrossScore)
        return (
            f"CrossConformalRegion(scores={score.bases!r}, "
            f"alpha={self.alpha}, n={self.predictive.batch_size}, "
            f"d={self.predictive.event_dim})"
        )
