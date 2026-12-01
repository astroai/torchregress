"""Thresholds calibrated across labelled environments, for a new target environment.

A new environment (survey, instrument, site, period) is predicted from K labelled source
environments.  The threshold is the conformal ``1 - delta`` quantile, over environments, of each
environment's own ``1 - alpha`` quantile (Duchi, Gupta, Jiang and Sur 2024, Algorithm 2), so
with probability at least ``1 - delta`` over environments the target's coverage is at least
``1 - alpha``: an ``(alpha, delta)`` statement about the target environment as a whole, not an
average over environments (hierarchical conformal, Lee, Barber and Willett 2023).

Without weights this needs the environments, covariates included, to be exchangeable with the
target.  With density ratios to the target's unlabelled inputs (``ratios`` and
``target_ratios``), it needs only the conditional laws ``p_e(y | x)`` to be exchangeable; the
covariate laws may differ arbitrarily.  Every environment is then rejection-sampled to one
common reference law ``P~ ∝ min(p_T, B min_k p_k)``, close to the target's covariate law
(total variation ``tau``, absorbed into the level), so the accepted rows are exactly
exchangeable with a target batch and Duchi et al.'s argument applies unchanged.  The price is
overlap: at least ``1 / delta - 1`` environments must cover the target's inputs, and each must
keep ``1 / alpha - 1`` accepted rows; otherwise the threshold is infinite, which is the honest
answer.  Weighting on a low-dimensional sketch of x recovers overlap, provided the target is
typical in what the sketch leaves out.

Research track (added 2026-12): the evidence is in torchregress-research,
``shared/drift/TRACK_R_2026-12-01.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
from torch import Tensor

__all__ = ["EnvironmentThreshold", "environment_threshold", "ratios_from_class_probs"]


def _conformal_order_stat(values: Tensor, alpha: float) -> float:
    """``ceil((1 - alpha)(n + 1))``-th smallest value; ``inf`` when that exceeds ``n``."""
    n = int(values.numel())
    k = math.ceil((1.0 - alpha) * (n + 1) - 1e-9)
    if n == 0 or k > n:
        return math.inf
    return float(torch.sort(values).values[k - 1])


@dataclass(frozen=True)
class EnvironmentThreshold:
    """Result of :func:`environment_threshold`.

    Attributes:
        threshold: Score threshold (``inf`` when the environments cannot certify the target).
        alpha: Requested miscoverage within the target environment.
        delta: Allowed probability, over environments, that the target is not covered at
            ``1 - alpha``.
        n_envs: Environments used.
        rows_per_env: Rows per environment behind each environment's quantile (the smallest
            accepted count when weighted).
        cap: Rejection cap ``B`` (``nan`` when unweighted).
        tau: Upper bound on the total variation between the reference law and the target's
            covariate law (0 when unweighted); the level absorbs it.
        weighted: Whether target density ratios were used.
    """

    threshold: float
    alpha: float
    delta: float
    n_envs: int
    rows_per_env: int
    cap: float
    tau: float
    weighted: bool

    def __str__(self) -> str:
        if self.weighted:
            what = (
                "the conditional laws p_e(y | x) are exchangeable across environments, target "
                "included; covariate laws may differ (ratios to the target's unlabelled x)"
            )
        else:
            what = "the environments, covariates included, are exchangeable with the target"
        head = (
            f"With probability >= {1 - self.delta:.3g} over environments, the target's coverage "
            f"is >= {1 - self.alpha:.3g}"
        )
        if not math.isfinite(self.threshold):
            return (
                f"No finite threshold: {self.n_envs} environments with {self.rows_per_env} rows "
                f"each cannot certify {head[0].lower() + head[1:]}."
            )
        return f"{head} if {what}. Threshold {self.threshold:.4g}."


def ratios_from_class_probs(probs: Tensor, counts: Sequence[int]) -> Tensor:
    """Density ratios ``p_T(x) / p_k(x)`` from a ``K + 1``-class environment classifier.

    Args:
        probs: ``[n, K + 1]`` class probabilities, the last class being the target, from any
            probabilistic classifier fitted to tell the environments' and the target's inputs
            apart.
        counts: Rows per class used to fit it (``K + 1`` entries).

    Returns:
        ``[n, K]`` ratios ``P(T | x) / P(k | x) * n_k / n_T``.
    """
    if probs.dim() != 2 or probs.shape[1] != len(counts):
        raise ValueError("probs must be [n, K + 1] with one count per class")
    c = torch.as_tensor(list(counts), dtype=probs.dtype, device=probs.device)
    tiny = torch.finfo(probs.dtype).tiny
    return probs[:, -1:] / probs[:, :-1].clamp_min(tiny) * (c[:-1] / c[-1])[None, :]


def _tau(r_u: Tensor, keep: Tensor, cap: float) -> float:
    """``E_T[(1 - B min_k p_k / p_T)_+]`` on target rows (``p_k / p_T = 1 / r_k``)."""
    inv_min = (1.0 / r_u[:, keep]).min(dim=1).values
    return float(torch.clamp(1.0 - cap * inv_min, min=0.0).mean())


def environment_threshold(
    scores: Sequence[Tensor],
    alpha: float,
    delta: float = 0.1,
    *,
    ratios: Optional[Sequence[Tensor]] = None,
    target_ratios: Optional[Tensor] = None,
    tau_max: float = 0.03,
    keep_fractions: Sequence[float] = (1.0, 0.75, 0.5),
    generator: Optional[torch.Generator] = None,
) -> EnvironmentThreshold:
    """Threshold calibrated across labelled environments for a new target environment.

    Args:
        scores: One tensor of calibration scores per source environment (larger = worse),
            from a score fitted on other data.
        alpha: Miscoverage allowed within the target environment.
        delta: Probability, over environments, that the target is not covered at
            ``1 - alpha``.  Needs at least ``1 / delta - 1`` environments.
        ratios: Optional, one ``[n_e, K]`` tensor per environment: ``p_T(x) / p_k(x)`` for
            every environment ``k`` at environment ``e``'s rows (all ``K`` columns are needed
            to build the common reference law).  See :func:`ratios_from_class_probs`.
        target_ratios: ``[n_u, K]`` ratios at the target's unlabelled rows; required with
            ``ratios``.
        tau_max: Largest total variation allowed between the reference and the target's
            covariate law; the level is lowered by the realised ``tau``.
        keep_fractions: Shares of environments, ranked by overlap with the target, to try;
            the one keeping the most rows per environment wins.  The choice uses inputs and
            random draws only, never labels, so it keeps the guarantee.
        generator: Random generator for the rejection step.

    Returns:
        An :class:`EnvironmentThreshold`; its ``str`` states the assumption behind it.
    """
    if not 0.0 < alpha < 1.0 or not 0.0 < delta < 1.0:
        raise ValueError("alpha and delta must be in (0, 1)")
    flat: List[Tensor] = []
    for s in scores:
        v = s.reshape(-1).detach().to(torch.float64).cpu()
        if v.numel() == 0 or bool(torch.isnan(v).any()):
            raise ValueError("each environment needs non-empty scores without NaN")
        flat.append(v)
    k_all = len(flat)
    if k_all == 0:
        raise ValueError("no environments")
    if (ratios is None) != (target_ratios is None):
        raise ValueError("pass ratios and target_ratios together")

    if ratios is None:
        per_env = torch.tensor([_conformal_order_stat(v, alpha) for v in flat], dtype=torch.float64)
        return EnvironmentThreshold(
            threshold=_conformal_order_stat(per_env, delta),
            alpha=alpha,
            delta=delta,
            n_envs=k_all,
            rows_per_env=min(int(v.numel()) for v in flat),
            cap=math.nan,
            tau=0.0,
            weighted=False,
        )

    assert target_ratios is not None
    r_u = target_ratios.detach().to(torch.float64).cpu()
    r_cal = [r.detach().to(torch.float64).cpu() for r in ratios]
    if len(r_cal) != k_all or r_u.dim() != 2 or r_u.shape[1] != k_all:
        raise ValueError(
            "ratios need one [n_e, K] tensor per environment and target_ratios [n_u, K]"
        )
    for v, r in zip(flat, r_cal):
        if r.shape != (v.numel(), k_all):
            raise ValueError("each ratios[e] must be [n_e, K]")
        if bool((r <= 0).any()) or not bool(torch.isfinite(r).all()):
            raise ValueError("ratios must be positive and finite")
    if bool((r_u <= 0).any()) or not bool(torch.isfinite(r_u).all()):
        raise ValueError("target_ratios must be positive and finite")

    gen = generator if generator is not None else torch.Generator().manual_seed(0)
    min_envs = max(math.ceil(1.0 / delta) - 1, 1)
    overlap = torch.clamp(1.0 / r_u, max=1.0).mean(dim=0)
    order = torch.argsort(overlap, descending=True)
    u_cal = [torch.rand(v.numel(), generator=gen, dtype=torch.float64) for v in flat]
    perm = [torch.randperm(v.numel(), generator=gen) for v in flat]

    best = None
    for frac in keep_fractions:
        n_keep = max(min_envs, int(round(frac * k_all)))
        if n_keep > k_all:
            continue
        keep = torch.sort(order[:n_keep]).values
        lo, hi = 0.0, 60.0  # log cap, B >= 1
        if _tau(r_u, keep, math.exp(hi)) > tau_max:
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _tau(r_u, keep, math.exp(mid)) <= tau_max:
                hi = mid
            else:
                lo = mid
        cap = math.exp(hi)
        tau = _tau(r_u, keep, cap)
        batches = []
        for col, e in enumerate(keep.tolist()):
            r = r_cal[e][:, keep]
            w_e = r[:, col]
            # acceptance = min(p_T, B min_k p_k) / (B p_e) = min(w_e / B, min_k w_e / w_k)
            acc = torch.minimum(w_e / cap, (w_e[:, None] / r).min(dim=1).values)
            p = perm[e]
            batches.append(flat[e][p[u_cal[e][p] < acc[p]]])
        m = min(int(b.numel()) for b in batches)
        if best is None or m > best[0]:
            best = (m, n_keep, cap, tau, [b[:m] for b in batches])

    if best is None or best[0] == 0:
        return EnvironmentThreshold(math.inf, alpha, delta, k_all, 0, math.inf, 1.0, True)
    m, n_keep, cap, tau, batches = best
    a_env = alpha - tau
    if a_env <= 0.0:
        return EnvironmentThreshold(math.inf, alpha, delta, n_keep, m, cap, tau, True)
    per_env = torch.tensor([_conformal_order_stat(b, a_env) for b in batches], dtype=torch.float64)
    return EnvironmentThreshold(
        threshold=_conformal_order_stat(per_env, delta),
        alpha=alpha,
        delta=delta,
        n_envs=n_keep,
        rows_per_env=m,
        cap=cap,
        tau=tau,
        weighted=True,
    )
