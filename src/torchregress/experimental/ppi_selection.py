r"""Prediction-powered inference when the gold labels were selected on the label itself.

:class:`~torchregress.inference.DistributionPPI` is unbiased for any predictor as long
as its gold weights :math:`b_i` undo the way gold rows were chosen.  The existing
designs cover a probability sample (known :math:`\pi_i`) and covariate shift
(:math:`b_i \propto p_T(x_i)/p_G(x_i)`): selection that is ignorable given :math:`x`.
When the chance of being labelled depends on the label itself -- a spectrum yields a
redshift only when its lines fall in the spectrograph's window, a supernova enters a
sample only when it is bright enough -- every such weight leaves a bias, and so does
the gold-only estimator.

This module covers that case.

* :func:`selection_gold_weights` turns a selection probability evaluated at each gold
  row's own label, :math:`\pi(x_i, y_i)`, into gold weights :math:`b_i = a_i /
  \pi(x_i, y_i)`.  With the right :math:`\pi` the Hájek gold term estimates the
  parent-sample average, so the rectified estimate is again unbiased for any
  predictor.  The ``selection`` that a :class:`~torchregress.experimental.latent.LabelSource`
  has learned gives it as ``torch.sigmoid(selection(y))``.
* :math:`\pi` is never known exactly.  Under the marginal sensitivity model (Tan 2006)
  the true probability has odds within a factor :math:`\Gamma \ge 1` of a nominal
  one, so each gold weight lies in a box (:func:`gold_weight_box`).
  :func:`ppi_selection_bounds` returns the sharp range of the PPI estimate over that
  box and a percentile block-bootstrap band around it (Zhao, Small & Bhattacharya
  2019).  :math:`\Gamma = 1` with a correct nominal :math:`\pi` recovers the point
  estimate; reporting the :math:`\Gamma` at which a conclusion breaks is honest
  whatever :math:`\pi` is.

**Sharp bounds.** For a linear score :math:`h(y) - \theta` with diagonal power tuning
:math:`\lambda`, each coordinate of the estimate is a constant plus a Hájek ratio,

.. math::

    \hat\theta_c(w) = \lambda_c \bar m_{T,c}
        + \frac{\sum_i w_i\,[h_c(y_i) - \lambda_c m_c(x_i)]}{\sum_i w_i},
    \qquad w_i \in [\ell_i, u_i].

A ratio of this form is maximised by giving the upper weight to the rows with the
largest residuals and the lower weight to the rest, at one threshold; scanning the
sorted residuals finds it in :math:`O(n \log n)` (Zhao, Small & Bhattacharya 2019,
Proposition 2).  The implied last coordinate of a sum-to-one basis is a Hájek ratio
of the residual :math:`1 - \sum_c r_c`, so it is bounded the same way.  The power
tuning :math:`\lambda` is held at its nominal value.

The band resamples blocks (shared by gold and target rows, as in
:class:`~torchregress.inference.EstimatingEquationPPI`), recomputes both bounds per
draw and takes the :math:`\alpha/2` quantile of the lower bounds and the
:math:`1 - \alpha/2` quantile of the upper ones.  It covers the true parameter with
probability at least :math:`1 - \alpha` asymptotically whenever the true weights lie
in the box.

Scope: the bounds are exact for linear estimating equations (means, histogram
masses, CDF values, spline coefficients).  A nonlinear score such as a cosmological
distance-redshift fit takes :func:`selection_gold_weights` directly as
``labeled_weights``; its sensitivity band is not covered here.  The sandwich
covariance of an estimate with fitted :math:`\pi` ignores the uncertainty of
:math:`\pi`; fit :math:`\pi` on folds that exclude the scored blocks and read the
sensitivity band alongside.

References:
    - Tan, Z. (2006). A distributional approach for causal inference using propensity scores.
      *JASA* 101, 1619-1637. https://doi.org/10.1198/016214506000000023
    - Zhao, Q., Small, D. S., & Bhattacharya, B. B. (2019). Sensitivity analysis for inverse
      probability weighting estimators via the percentile bootstrap. *JRSS B* 81, 735-761.
      https://arxiv.org/abs/1711.11286
    - Little, R. J. A., & Rubin, D. B. (2019). *Statistical Analysis with Missing Data*, 3rd ed.,
      ch. 15 (selection models).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from torchregress.inference.ppi_distribution import DistributionEstimate, DistributionPPI
from torchregress.utils.numerics import row_blocks, to_tensor

_DTYPE = torch.float64

__all__ = [
    "SelectionSensitivity",
    "gold_weight_box",
    "hajek_bounds",
    "ppi_selection_bounds",
    "selection_gold_weights",
]


def _probability(pi: Tensor, name: str = "selection_probability") -> Tensor:
    pi = to_tensor(pi, dtype=_DTYPE).reshape(-1)
    if not bool(torch.isfinite(pi).all()) or bool(((pi <= 0) | (pi > 1)).any()):
        raise ValueError(f"{name} must lie in (0, 1]")
    return pi


def _analysis(a: Tensor | None, n: int, like: Tensor) -> Tensor:
    if a is None:
        return torch.ones(n, dtype=_DTYPE, device=like.device)
    a = to_tensor(a, dtype=_DTYPE, device=like.device).reshape(-1)
    if a.numel() != n:
        raise ValueError(f"analysis_weights must have {n} entries, got {a.numel()}")
    if not bool(torch.isfinite(a).all()) or bool((a < 0).any()):
        raise ValueError("analysis_weights must be finite and non-negative")
    return a


def selection_gold_weights(
    selection_probability: Tensor,
    analysis_weights: Tensor | None = None,
    *,
    min_probability: float | None = None,
) -> Tensor:
    r"""Gold weights ``b = a / pi(x, y)`` for labels selected on the label.

    Args:
        selection_probability: ``pi(x_i, y_i)`` at each gold row, evaluated at the
            row's own label, in ``(0, 1]``.
        analysis_weights: Optional target analysis weights ``a`` of the gold rows.
        min_probability: Optional floor on ``pi`` (weight trimming).  Trimming trades
            bias for variance; report how many rows it touched.

    Returns:
        ``[n]`` float64 weights for ``labeled_weights`` of
        :class:`~torchregress.inference.DistributionPPI` or
        :class:`~torchregress.inference.EstimatingEquationPPI`.
    """
    pi = _probability(selection_probability)
    if min_probability is not None:
        if not 0 < float(min_probability) <= 1:
            raise ValueError("min_probability must lie in (0, 1]")
        pi = pi.clamp_min(float(min_probability))
    return _analysis(analysis_weights, pi.numel(), pi) / pi


def gold_weight_box(
    nominal_probability: Tensor,
    gamma: float,
    analysis_weights: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Box of gold weights under the marginal sensitivity model.

    The true selection probability has odds within a factor ``gamma`` of the nominal
    one, so the inverse-probability weight ``1 / pi`` lies in
    ``[1 + (1/pi0 - 1)/gamma, 1 + gamma (1/pi0 - 1)]``, times the analysis weight.

    Args:
        nominal_probability: Nominal ``pi0`` at each gold row, in ``(0, 1]``.  It may
            depend on ``x`` only (a missing-at-random model whose ``y`` dependence is
            in doubt) or on ``(x, y)`` (a fitted selection model).
        gamma: Sensitivity parameter, at least 1.
        analysis_weights: Optional analysis weights ``a``.

    Returns:
        ``(lower, upper)`` float64 ``[n]`` tensors.
    """
    pi0 = _probability(nominal_probability, "nominal_probability")
    gamma = float(gamma)
    if not 1.0 <= gamma < math.inf:
        raise ValueError(f"gamma must be finite and >= 1, got {gamma}")
    odds = 1.0 / pi0 - 1.0
    a = _analysis(analysis_weights, pi0.numel(), pi0)
    return a * (1.0 + odds / gamma), a * (1.0 + odds * gamma)


def _check_box(lower: Tensor, upper: Tensor, n: int) -> tuple[Tensor, Tensor]:
    lower = to_tensor(lower, dtype=_DTYPE).reshape(-1)
    upper = to_tensor(upper, dtype=_DTYPE).reshape(-1)
    if lower.numel() != n or upper.numel() != n:
        raise ValueError(f"weight box must have {n} entries per side")
    finite = torch.isfinite(lower).all() & torch.isfinite(upper).all()
    if not bool(finite) or bool((lower < 0).any()) or bool((upper < lower).any()):
        raise ValueError("weight box needs finite 0 <= lower <= upper")
    if float(upper.sum()) <= 0:
        raise ValueError("weight box is all zero")
    return lower, upper


def _scan_max(r_sorted: Tensor, lo_sorted: Tensor, hi_sorted: Tensor) -> Tensor:
    """Max over thresholds ``k`` of the Hájek ratio with upper weights on the first ``k``.

    Inputs are ``[..., n]`` with residuals sorted in decreasing order along the last
    axis.  Returns ``[...]``; ``nan`` where every weight is zero.
    """
    zero = torch.zeros(*r_sorted.shape[:-1], 1, dtype=_DTYPE, device=r_sorted.device)
    hi_num = torch.cat([zero, torch.cumsum(hi_sorted * r_sorted, -1)], -1)
    hi_den = torch.cat([zero, torch.cumsum(hi_sorted, -1)], -1)
    lo_num = torch.cumsum((lo_sorted * r_sorted).flip(-1), -1).flip(-1)
    lo_den = torch.cumsum(lo_sorted.flip(-1), -1).flip(-1)
    lo_num = torch.cat([lo_num, zero], -1)
    lo_den = torch.cat([lo_den, zero], -1)
    num, den = hi_num + lo_num, hi_den + lo_den
    ratio = torch.where(den > 0, num / den.clamp_min(1e-300), torch.full_like(num, -math.inf))
    best = ratio.amax(-1)
    return torch.where(torch.isfinite(best), best, torch.full_like(best, math.nan))


def hajek_bounds(residuals: Tensor, lower: Tensor, upper: Tensor) -> tuple[Tensor, Tensor]:
    r"""Sharp range of ``sum w r / sum w`` over ``lower <= w <= upper``.

    Args:
        residuals: ``[n]`` or ``[n, Q]`` (one ratio per column).
        lower, upper: Weight box ``[n]``.

    Returns:
        ``(min, max)``, each ``[]`` or ``[Q]``.
    """
    r = to_tensor(residuals, dtype=_DTYPE)
    squeeze = r.dim() == 1
    if squeeze:
        r = r.unsqueeze(-1)
    lower, upper = _check_box(lower, upper, r.shape[0])
    lower, upper = lower.to(r.device), upper.to(r.device)
    rt = r.T  # [Q, n]
    order = torch.argsort(rt, dim=-1, descending=True)
    hi_s, lo_s = upper[order], lower[order]
    up = _scan_max(torch.gather(rt, -1, order), lo_s, hi_s)
    order_n = torch.argsort(-rt, dim=-1, descending=True)
    low = -_scan_max(torch.gather(-rt, -1, order_n), lower[order_n], upper[order_n])
    if squeeze:
        return low[0], up[0]
    return low, up


@dataclass(frozen=True)
class SelectionSensitivity:
    """Range of a PPI estimate over a box of gold weights, with a confidence band.

    Attributes:
        estimate: The nominal estimate ``[Q]`` (from the fit passed in).
        lower, upper: Sharp range of the point estimate over the weight box ``[Q]``.
        ci_lower, ci_upper: ``1 - alpha`` percentile block-bootstrap band ``[Q]``.
        lam: Power tuning held fixed, per coordinate ``[Q]``. For features that sum to one, NaN
            for the one whose estimate is what the others leave.
        effective_gold_size: Kish effective size of the nominal gold weights.
        alpha: Level of the band.
        n_boot: Bootstrap draws used; ``n_degenerate`` of them had no gold weight.
    """

    estimate: Tensor
    lower: Tensor
    upper: Tensor
    ci_lower: Tensor
    ci_upper: Tensor
    lam: Tensor
    effective_gold_size: float
    alpha: float
    n_boot: int
    n_degenerate: int


def _lam_vector(lam: float | Tensor, p: int) -> Tensor:
    if isinstance(lam, Tensor):
        lam_t = lam.detach().to(_DTYPE).reshape(-1)
        if lam_t.numel() == 1:
            return lam_t.expand(p).clone()
        if lam_t.numel() != p:
            raise ValueError(f"lam must have 1 or {p} entries")
        return lam_t
    return torch.full((p,), float(lam), dtype=_DTYPE)


def ppi_selection_bounds(
    ppi: DistributionPPI,
    estimate: DistributionEstimate,
    weight_box: tuple[Tensor, Tensor],
    *,
    alpha: float = 0.05,
    n_boot: int = 999,
    seed: int = 0,
) -> SelectionSensitivity:
    r"""Sensitivity of a :class:`DistributionPPI` estimate to the gold weights.

    Args:
        ppi: The fitted problem.  Its own ``labeled_weights`` give the nominal
            estimate; the box replaces them for the bounds.
        estimate: ``ppi.fit()``; its power tuning ``lam`` is held fixed.
        weight_box: ``(lower, upper)`` gold weights ``[n]``, for example from
            :func:`gold_weight_box`.  Analysis weights must already be included.
        alpha: Level of the band.
        n_boot: Block-bootstrap draws (``0`` skips the band; it then equals the
            sharp range).
        seed: Seed of the draws.

    Returns:
        :class:`SelectionSensitivity`.
    """
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if n_boot < 0:
        raise ValueError("n_boot must be >= 0")
    ee = ppi.ee
    h = to_tensor(ee.labeled, dtype=_DTYPE)
    mg = to_tensor(ee.labeled_pred, dtype=_DTYPE)
    mu = to_tensor(ee.unlabeled_pred, dtype=_DTYPE)
    dev = h.device
    lam = _lam_vector(estimate.ppi.lam, ppi.q).to(dev)
    a = ee.a.to(dev)
    lower, upper = _check_box(*weight_box, n=ee.n)
    lower, upper = lower.to(dev), upper.to(dev)

    # coordinate c: theta_c = const_c + sum w r_c / sum w
    resid = h - lam * mg  # [n, q]
    const_cols = lam * mu  # [N, q], averaged with weights a
    if (k := ppi.left_out) is not None:  # what the others leave
        lam[k], resid[:, k], const_cols[:, k] = math.nan, 0.0, 0.0
        resid[:, k] = 1.0 - resid.sum(1)
        const_cols[:, k] = -const_cols.sum(1)
    q = resid.shape[1]

    lo_ratio, hi_ratio = hajek_bounds(resid, lower, upper)
    c0 = (a @ const_cols) / a.sum()
    b = ee.b.to(dev)
    nominal = c0 + (b[:, None] * resid).sum(0) / b.sum()
    lo_pt, hi_pt = c0 + lo_ratio, c0 + hi_ratio

    if n_boot == 0:
        ci_lo, ci_hi, n_bad = lo_pt.clone(), hi_pt.clone(), 0
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        k = ee.n_blocks
        g_block, u_block = ee.gold_block.to(dev), ee.unlabeled_block.to(dev)
        order_up = torch.argsort(resid.T, dim=-1, descending=True)  # [q, n]
        order_dn = torch.argsort(-resid.T, dim=-1, descending=True)
        r_up = torch.gather(resid.T, -1, order_up)
        r_dn = torch.gather(-resid.T, -1, order_dn)
        # Sums of the unlabelled rows of each block: [K, q] and [K].
        const_sum = a.new_zeros(k, q).index_add_(0, u_block, a[:, None] * const_cols)
        a_sum = a.new_zeros(k).index_add_(0, u_block, a)
        los, his = [], []
        for block in row_blocks(n_boot, k + ee.n):
            m = block.stop - block.start
            draws = torch.randint(0, k, (m, k), generator=gen)
            counts = torch.zeros(m, k, dtype=_DTYPE).scatter_add_(
                1, draws, torch.ones(m, k, dtype=_DTYPE)
            )
            counts = counts.to(dev)
            mult_g = counts[:, g_block]  # [m, n]
            c_b = (counts @ const_sum) / (counts @ a_sum).clamp_min(1e-300)[:, None]  # [m, q]
            lo_b = torch.empty(m, q, dtype=_DTYPE, device=dev)
            hi_b = torch.empty(m, q, dtype=_DTYPE, device=dev)
            for c in range(q):
                mu_c = mult_g[:, order_up[c]]
                hi_b[:, c] = _scan_max(
                    r_up[c].expand(m, -1), lower[order_up[c]] * mu_c, upper[order_up[c]] * mu_c
                )
                md_c = mult_g[:, order_dn[c]]
                lo_b[:, c] = -_scan_max(
                    r_dn[c].expand(m, -1), lower[order_dn[c]] * md_c, upper[order_dn[c]] * md_c
                )
            los.append(c_b + lo_b)
            his.append(c_b + hi_b)
        lo_all, hi_all = torch.cat(los), torch.cat(his)
        bad = torch.isnan(lo_all).any(1) | torch.isnan(hi_all).any(1)
        n_bad = int(bad.sum())
        if n_bad == n_boot:
            raise ValueError("every bootstrap draw lost all gold weight; too few gold blocks")
        lo_all, hi_all = lo_all[~bad], hi_all[~bad]
        ci_lo = torch.quantile(lo_all, alpha / 2, dim=0)
        ci_hi = torch.quantile(hi_all, 1 - alpha / 2, dim=0)

    n_eff = float(b.sum() ** 2 / (b**2).sum())
    return SelectionSensitivity(
        estimate=nominal,
        lower=lo_pt,
        upper=hi_pt,
        ci_lower=torch.minimum(ci_lo, lo_pt),
        ci_upper=torch.maximum(ci_hi, hi_pt),
        lam=lam,
        effective_gold_size=n_eff,
        alpha=float(alpha),
        n_boot=int(n_boot),
        n_degenerate=n_bad,
    )
