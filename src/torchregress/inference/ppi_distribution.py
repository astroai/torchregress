"""Prediction-powered inference for the distribution of a scalar label."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal, Protocol

import torch
from numpy.typing import ArrayLike
from torch import Tensor

from ..test_time.density_ratio import DensityRatio
from ..utils.numerics import read, to_f64, to_tensor
from ..utils.validation import refuse_missing
from ._projections import project_monotone_cdf, project_simplex
from .ppi_ee import EstimatingEquationPPI, PPIEstimate, PPIRegion, _ratio, _weights

_DTYPE = torch.float64


class _FeatureMap(Protocol):
    def evaluate(self, y: Tensor) -> Tensor: ...


Features = _FeatureMap | Callable[[Tensor], Tensor]


def _apply(features: Features, y: Tensor) -> Tensor:
    fn = features.evaluate if hasattr(features, "evaluate") else features
    out = to_f64(fn(y))  # type: ignore[operator]
    return out.unsqueeze(-1) if out.dim() == y.dim() else out


# ---------------------------------------------------------------------------
# Density ratio
# ---------------------------------------------------------------------------


def cross_fit_density_ratio(
    x_gold: ArrayLike,
    x_target: ArrayLike,
    gold_folds: ArrayLike,
    target_folds: ArrayLike,
    *,
    target_weights: ArrayLike | None = None,
    gold_weights: ArrayLike | None = None,
    l2: float = 1e-3,
) -> Tensor:
    r"""Out-of-fold density ratio :math:`r(x) = p_T(x) / p_G(x)` ``[n]`` at the gold rows.

    Each fold gets the ratio of a :class:`~torchregress.test_time.DensityRatio` fitted on the
    gold and target rows of the other folds: a logistic regression, so :math:`\log r` is linear
    in the features you pass, with the ridge penalty ``l2``. Use folds that share the block
    labels of the PPI step (:func:`block_folds`). With ``l2=0``, samples that a plane separates
    raise an error.

    Args:
        x_gold: Features of the labelled (gold) rows, ``[n]`` or ``[n, P]``, such as ``[x, x ** 2]``
            for a Gaussian shift.
        x_target: The same features of the target rows, ``[N]`` or ``[N, P]``.
        gold_folds: Fold of each gold row, integers from 0, ``[n]``.
        target_folds: Fold of each target row, ``[N]``.
        target_weights: Weight of each target row, for a target population of its own.
        gold_weights: Weight of each gold row.
        l2: Ridge penalty on the slopes of :math:`\log r`.

    Examples:
        >>> import torch
        >>> from torchregress.inference import block_folds, cross_fit_density_ratio
        >>> _ = torch.manual_seed(0)
        >>> x_gold, x_tgt = torch.randn(200, 1), torch.randn(400, 1) + 0.5
        >>> r = cross_fit_density_ratio(
        ...     x_gold, x_tgt, block_folds(torch.arange(200), 2), block_folds(torch.arange(400), 2)
        ... )
        >>> r.shape, bool((r > 0).all())
        (torch.Size([200]), True)
    """
    xg = to_f64(x_gold)
    xt = to_f64(x_target).to(xg.device)
    fg, wg = _per_row(gold_folds, gold_weights, xg, "gold")
    ft, wt = _per_row(target_folds, target_weights, xt, "target")
    ratio = xg.new_empty(len(xg))
    for fold in torch.unique(fg):
        test, train_t = fg == fold, ft != fold
        model = DensityRatio(l2).fit(
            xg[~test], xt[train_t], source_weights=wg[~test], target_weights=wt[train_t]
        )
        ratio[test] = model(xg[test])
    return ratio


def _per_row(
    folds: ArrayLike, weights: ArrayLike | None, x: Tensor, name: str
) -> tuple[Tensor, Tensor]:
    """Fold labels and weights, one per row of ``x``."""
    f = to_tensor(folds, device=x.device).reshape(-1)
    w = torch.ones(len(x), dtype=_DTYPE, device=x.device)
    if weights is not None:
        w = to_f64(weights).to(x.device).reshape(-1)
    if len(f) != len(x) or len(w) != len(x):
        raise ValueError(f"{name} needs one fold label and one weight per row")
    return f, w


# ---------------------------------------------------------------------------
# Distribution PPI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DistributionEstimate:
    """Estimated distribution of an outcome, as the averages of a set of features, with errors.

    Attributes:
        theta: Estimate ``[Q]`` (with the implied last coordinate for sum-to-one bases).
        cov: Covariance ``[Q, Q]`` (singular along ``sum`` for sum-to-one bases).
        se: ``sqrt(diag(cov))``.
        variance_ratio: ``Var(PPI) / Var(gold only)`` per coordinate ``[Q]``.
        sum_to_one: Whether the last coordinate was implied.
        gold_support: Gold rows with a non-zero true feature, per coordinate ``[Q]``.
            Where it is small (an empty bin) the gold term carries no information
            and ``se`` can be near zero: the variance is then not trustworthy.
        ppi: The underlying :class:`PPIEstimate` over the free coordinates. One power per
            feature in its ``lam`` ``[Q]`` is NaN for a feature that is what the others leave.

    Examples:
        >>> import torch
        >>> from torchregress.inference import DistributionPPI
        >>> from torchregress.utils import HistogramBasis
        >>> _ = torch.manual_seed(0)
        >>> y = torch.rand(300)
        >>> pred_lab = (y + 0.05 * torch.randn(300)).clamp(0, 1)
        >>> pred_unl = torch.rand(3000)
        >>> basis = HistogramBasis(torch.linspace(0, 1, 5))
        >>> ppi = DistributionPPI(basis, y, basis.evaluate(pred_lab), basis.evaluate(pred_unl))
        >>> est = ppi.fit()
        >>> type(est).__name__, est.sum_to_one
        ('DistributionEstimate', True)
    """

    theta: Tensor
    cov: Tensor
    se: Tensor
    variance_ratio: Tensor
    sum_to_one: bool
    gold_support: Tensor
    ppi: PPIEstimate

    def constrained(
        self,
        kind: Literal["simplex", "monotone"] = "simplex",
        *,
        metric: Literal["mahalanobis", "euclidean"] = "mahalanobis",
    ) -> Tensor:
        """The nearest possible distribution to ``theta``, as a point summary.

        Args:
            kind: ``"simplex"`` for masses, which are at least 0 and sum to 1, or
                ``"monotone"`` for values of a CDF, which increase.
            metric: ``"mahalanobis"`` weights the distance with the inverse of ``cov``, the
                generalised least-squares projection. It raises an error if ``cov`` is degenerate,
                as with an empty bin at ``lam=0``, where ``"euclidean"`` still works.
        """
        if metric not in ("mahalanobis", "euclidean"):
            raise ValueError("metric must be 'mahalanobis' or 'euclidean'")
        cov = self.cov if metric == "mahalanobis" else None
        if kind == "simplex":
            return project_simplex(self.theta, cov, whole=self.sum_to_one)
        if kind == "monotone":
            return project_monotone_cdf(self.theta, cov)
        raise ValueError("kind must be 'simplex' or 'monotone'")


def _off_the_means(theta: Tensor, features: Tensor, left_out: int | None) -> Tensor:
    """If the features sum to one, ``theta`` is without the last mean, which follows from the
    others, and the score without the feature ``left_out``."""
    if left_out is None:
        return features - theta
    off = features - torch.cat([theta, 1 - theta.sum(0, keepdim=True)])
    return torch.cat([off[:, :left_out], off[:, left_out + 1 :]], dim=1)


class DistributionPPI:
    r"""Prediction-powered estimate of the distribution of a label in a population.

    The estimand is :math:`\theta = \mathbb E_T[h(Y)]` over the target population :math:`T`: masses
    of a histogram, values of a CDF or coefficients of a spline, as the features :math:`h` say.
    A model predicts :math:`m(x) = \mathbb E[h(Y) \mid x]`: the sum of its masses times
    :math:`h` on a grid, or the mean of :math:`h` over its draws. With the gold rows' weights
    :math:`b`, this is :class:`EstimatingEquationPPI` for :math:`\psi = h(y) - \theta`:

    .. math::
        \hat\theta = \Lambda\,\bar m_T + \frac{\sum_i b_i\,[h(y_i) - \Lambda m(x_i)]}{\sum_i b_i},

    with a diagonal :math:`\Lambda`, one power per feature. The weights of the gold rows are

    * :math:`b_i = a_i / \pi_i` for a sample of the target drawn with probability :math:`\pi_i`
      (the regression estimator of survey sampling);
    * :math:`b_i = a_i\, p_T(x_i) / p_G(x_i)` for labels from another population :math:`G` with the
      same :math:`p(y \mid x)` (:func:`cross_fit_density_ratio`). The estimate is then right when
      the ratio is, and with ``lam=1`` also when only the prediction is (Robins, Rotnitzky and
      Zhao, 1994). Any other ``lam``, the default included, keeps :math:`1 - \Lambda` times the
      difference between the weighted gold rows and the target.

    Features that sum to one (a histogram) need one equation less. The feature with the largest
    mean has none: its estimate is what the others leave. It takes up the differences between
    their powers, which would be large errors for a rare one.

    Args:
        features: Feature map ``h`` (a basis from :mod:`torchregress.utils.bases`, or a
            callable ``y -> [..., Q]``), or ``None`` when ``labels`` already are
            features ``[n, Q]``.
        labels: Gold labels ``[n]`` (or features ``[n, Q]`` with ``features=None``).
        labeled_pred: Out-of-fold ``E_q[h(Y) | x]`` at the gold rows ``[n, Q]``.
        unlabeled_pred: ``E_q[h(Y) | x]`` at the target rows ``[N, Q]``.
        labeled_weights: Gold weights ``b`` (``a / pi`` for a probability sample,
            ``a * r(x)`` under covariate shift).
        unlabeled_weights: Target analysis weights ``a`` ``[N]``.
        labeled_blocks, unlabeled_blocks: Shared integer block labels.
        lam: As in :class:`EstimatingEquationPPI`; default ``"auto_diag"``. Use ``1`` where the
            weights are estimated. One power per feature ``[Q]`` may have NaN for the feature
            without an equation, as the ``lam`` of an estimate has.
        sum_to_one: Whether the features sum to one, so that the last mean follows from the
            others.  Default: the feature map's ``partition_of_unity`` attribute (``False``
            for a plain callable).  When set, every feature row (true and predicted) must sum
            to one within ``atol``, so labels outside the basis support fail.
        atol: Tolerance of that check.

    Examples:
        >>> import torch
        >>> from torchregress.inference import DistributionPPI
        >>> from torchregress.utils import HistogramBasis
        >>> _ = torch.manual_seed(0)
        >>> y = torch.rand(300)
        >>> pred_lab = (y + 0.05 * torch.randn(300)).clamp(0, 1)
        >>> pred_unl = torch.rand(3000)
        >>> basis = HistogramBasis(torch.linspace(0, 1, 5))
        >>> ppi = DistributionPPI(basis, y, basis.evaluate(pred_lab), basis.evaluate(pred_unl))
        >>> est = ppi.fit()
        >>> est.theta.shape, round(float(est.theta.sum()), 4)
        (torch.Size([4]), 1.0)
    """

    def __init__(
        self,
        features: Features | None,
        labels: ArrayLike,
        labeled_pred: ArrayLike,
        unlabeled_pred: ArrayLike,
        *,
        labeled_weights: ArrayLike | None = None,
        unlabeled_weights: ArrayLike | None = None,
        labeled_blocks: ArrayLike | None = None,
        unlabeled_blocks: ArrayLike | None = None,
        lam: ArrayLike | Literal["auto", "auto_diag"] = "auto_diag",
        sum_to_one: bool | None = None,
        atol: float = 1e-6,
    ) -> None:
        labels = to_tensor(labels)
        refuse_missing("DistributionPPI", "labels", labels)
        h_gold = to_f64(labels) if features is None else _apply(features, labels.reshape(-1))
        if h_gold.dim() == 1:
            h_gold = h_gold.unsqueeze(-1)
        pred_g = to_f64(labeled_pred).to(h_gold.device)
        pred_u = to_f64(unlabeled_pred).to(h_gold.device)
        if pred_g.dim() == 1:
            pred_g = pred_g.unsqueeze(-1)
        if pred_u.dim() == 1:
            pred_u = pred_u.unsqueeze(-1)
        refuse_missing("DistributionPPI", "labeled_pred", pred_g)
        refuse_missing("DistributionPPI", "unlabeled_pred", pred_u)
        q = h_gold.shape[1]
        if pred_g.shape != h_gold.shape or pred_u.dim() != 2 or pred_u.shape[1] != q:
            raise ValueError(
                f"labeled_pred must be {tuple(h_gold.shape)} and unlabeled_pred [N, {q}]"
            )
        if sum_to_one is None:
            sum_to_one = bool(getattr(features, "partition_of_unity", False))
        if sum_to_one:
            if q < 2:
                raise ValueError("sum_to_one needs at least 2 features")
            for name, t in (
                ("labels", h_gold),
                ("labeled_pred", pred_g),
                ("unlabeled_pred", pred_u),
            ):
                off = (t.sum(1) - 1.0).abs()
                if bool((off > atol).any()):
                    raise ValueError(
                        f"{name} features do not sum to one (max deviation {off.max():.3g}); "
                        "labels or predictions fall outside the basis support"
                    )
        self.q = q
        self.sum_to_one = bool(sum_to_one)
        self.p = p = q - 1 if self.sum_to_one else q
        b = _weights(labeled_weights, len(h_gold), "labeled_weights", h_gold.device)
        self.left_out = int((b @ h_gold).argmax()) if self.sum_to_one else None
        lam = read(lam)
        if isinstance(lam, Tensor) and lam.numel() > 1:
            lam = lam.reshape(-1)
            if len(lam) != q:
                raise ValueError(f"lam must be a number or have one per feature [{q}]")
            if self.left_out is not None:
                if int(lam.isnan().sum()) == 1:
                    self.left_out = int(lam.isnan().nonzero())
                lam = lam[torch.arange(q, device=lam.device) != self.left_out]
        self.ee = EstimatingEquationPPI(
            partial(_off_the_means, left_out=self.left_out),
            h_gold,
            pred_g,
            pred_u,
            labeled_weights=b,
            unlabeled_weights=unlabeled_weights,
            labeled_blocks=labeled_blocks,
            unlabeled_blocks=unlabeled_blocks,
            lam=lam,
        )
        if self.sum_to_one:
            self.ee._implied = -torch.ones(1, p, dtype=_DTYPE, device=self.ee.device)
        self._support = (h_gold != 0).sum(0)
        self._theta0 = (b[:, None] * h_gold[:, :p]).sum(0) / b.sum()

    def _embed(self, theta: Tensor, cov: Tensor) -> tuple[Tensor, Tensor]:
        if not self.sum_to_one:
            return theta, cov
        jac = torch.cat(
            [
                torch.eye(self.p, dtype=_DTYPE, device=theta.device),
                -torch.ones(1, self.p, dtype=_DTYPE, device=theta.device),
            ]
        )
        full = jac @ cov @ jac.T
        if full[-1, -1] <= 1e-12 * cov.abs().sum():  # rounding errors of the others
            full[-1] = full[:, -1] = 0.0
        return torch.cat([theta, (1.0 - theta.sum()).reshape(1)]), full

    def fit(self, *, method: Literal["solve", "one_step"] = "solve") -> DistributionEstimate:
        """Solve the (linear) estimating equation; see :meth:`EstimatingEquationPPI.fit`."""
        est = self.ee.fit(self._theta0, method=method)
        theta, cov = self._embed(est.theta, est.cov)
        _, cov_gold = self._embed(est.theta, est.cov_gold)
        if (k := self.left_out) is not None and isinstance(lam := est.lam, Tensor):
            est = replace(est, lam=torch.cat([lam[:k], lam.new_full((1,), math.nan), lam[k:]]))
        return DistributionEstimate(
            theta=theta,
            cov=cov,
            se=torch.sqrt(torch.diagonal(cov).clamp_min(0)),
            variance_ratio=_ratio(cov, cov_gold),
            sum_to_one=self.sum_to_one,
            gold_support=self._support,
            ppi=est,
        )

    def region(
        self,
        estimate: DistributionEstimate,
        grid: ArrayLike,
        *,
        interest: Sequence[int],
        alpha: float = 0.05,
        critical: Literal["chi2", "block_bootstrap"] = "block_bootstrap",
        n_boot: int = 999,
        seed: int = 0,
    ) -> PPIRegion:
        """Score-test region over ``grid`` for the ``interest`` coordinates (others profiled).

        The arguments are those of :meth:`EstimatingEquationPPI.region`. For a sum-to-one basis
        the implied last coordinate cannot be an interest coordinate; reorder the basis if it is
        the one of interest.
        """
        interest_t = tuple(int(i) for i in interest)
        if any(i < 0 or i >= self.p for i in interest_t):
            raise ValueError(f"interest coordinates must be in [0, {self.p})")
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        lam = estimate.ppi.lam
        ppi = replace(estimate.ppi, lam=lam[~lam.isnan()] if isinstance(lam, Tensor) else lam)
        region = self.ee.region(
            ppi,
            grid,
            interest=interest_t,
            alpha=alpha,
            critical=critical,
            n_boot=n_boot,
            seed=seed,
        )
        return replace(region, lam=lam)


__all__ = [
    "DistributionEstimate",
    "DistributionPPI",
    "cross_fit_density_ratio",
]
