r"""Prediction-powered inference for general estimating equations, with block resampling.

The other helpers in :mod:`torchregress.inference.ppi` cover a mean, a quantile and
ordinary least squares.  This module takes any parameter :math:`\theta \in
\mathbb{R}^P` defined by a moment condition :math:`\mathbb{E}[\psi(\theta; Z)] = 0`
with :math:`Q \ge P` components, and combines a small *gold* set (true labels) with a
large set carrying only predictions.

Estimating equation
-------------------
With gold rows :math:`i \in \mathcal G` (weights :math:`b_i`), unlabeled rows
:math:`j \in \mathcal U` (weights :math:`a_j`), the score on true data
:math:`\psi_i(\theta)` and the same score on predicted data :math:`m_i(\theta)`
(identical prediction in both terms), the power-tuned PPI score is

.. math::

    \hat U_\lambda(\theta) =
        \lambda\,\frac{\sum_{\mathcal U} a_j m_j(\theta)}{\sum_{\mathcal U} a_j}
        + \frac{\sum_{\mathcal G} b_i\,[\psi_i(\theta) - \lambda\, m_i(\theta)]}
               {\sum_{\mathcal G} b_i}.

:math:`\lambda = 0` is the gold-only estimator, :math:`\lambda = 1` classical PPI
(Angelopoulos et al., 2023) and ``lam="auto"`` the PPI++ choice (Angelopoulos, Duchi
& Zrnic, 2023) computed from the block influence functions below.  Unbiasedness of
:math:`\hat U_\lambda` needs only that the predictions do not use the gold row's own
label: pass out-of-fold predictions (see :func:`block_folds` and
:func:`cross_fit_predict`, after Zrnic & Candès, 2024).  The weights are Hájek
(self-normalized); use them for inclusion-probability or transport corrections.

Dependent rows
--------------
Rows carry an integer *block* label (a spatial cell, an exposure, a field).  Gold and
unlabeled rows sharing a label are one resampling unit, so correlation inside a block
and between the gold and unlabeled terms of a block is kept.  With block totals
:math:`E_k = \sum_{i \in k} b_i(\psi_i - \lambda m_i)`, :math:`A_k = \sum_{j \in k} a_j
m_j`, :math:`n_k = \sum_{i\in k} b_i`, :math:`N_k = \sum_{j \in k} a_j`, the score is a
ratio of block sums, its linearised block influence is

.. math::

    \mathrm{IF}_k = \frac{E_k - \bar r\,n_k}{\sum n} + \lambda\,\frac{A_k - \bar m\,N_k}{\sum N},

and :math:`\hat\Sigma = \tfrac{K}{K-1}\sum_k \mathrm{IF}_k\mathrm{IF}_k^\mathsf T`.
Without labels every row is its own block (independent rows).

Confidence regions
------------------
A hypothesis :math:`\theta_0` (interest coordinates fixed, nuisance coordinates
profiled by iterated GMM) is tested with the score statistic

.. math::

    T(\theta_0) = \hat U^\mathsf T M \hat U, \qquad
    M = \hat\Sigma^{-1} - \hat\Sigma^{-1}H_N
        (H_N^\mathsf T\hat\Sigma^{-1}H_N)^{-1}H_N^\mathsf T\hat\Sigma^{-1},

with :math:`H_N` the Jacobian columns of the nuisance coordinates.  It does not need a
consistent point estimate, so the region stays valid along a degeneracy such as
:math:`(\Omega_m, w_0)`.  Its critical value is either :math:`\chi^2_{Q - P_N}` or
from a studentized block bootstrap: blocks are resampled with replacement and the
bootstrap score and covariance are recomputed *exactly* from the block totals (the
score is a ratio of block sums), so a draw costs :math:`O(K Q^2)` and never
re-evaluates :math:`\psi`.  The region is :math:`\{\theta_0 : p(\theta_0) > \alpha\}`.

References
----------
.. [1] Angelopoulos, Bates, Fannjiang, Jordan & Zrnic (2023). Prediction-powered
   inference. *Science* 382, 669. arXiv:2301.09633.
.. [2] Angelopoulos, Duchi & Zrnic (2023). PPI++: Efficient prediction-powered
   inference. arXiv:2311.01453.
.. [3] Zrnic & Candès (2024). Cross-prediction-powered inference. *PNAS* 121.
   arXiv:2309.16598.
.. [4] Hansen (1982). Large sample properties of generalized method of moments
   estimators. *Econometrica* 50, 1029.
.. [5] Stock & Wright (2000). GMM with weak identification. *Econometrica* 68, 1055.
.. [6] Cameron, Gelbach & Miller (2008). Bootstrap-based improvements for inference
   with clustered errors. *Rev. Econ. Stat.* 90, 414.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Union

import torch
from torch import Tensor

Batch = Union[Tensor, Mapping[str, Tensor]]
Lam = Union[float, Tensor]
"""A scalar power-tuning parameter, or one per score component ``[Q]``."""
ScoreFn = Callable[[Tensor, Any], Tensor]
"""``score(theta: Tensor[P], batch) -> Tensor[rows, Q]``; twice differentiable in theta."""

_DTYPE = torch.float64
# Above this many blocks the exact bootstrap is refused (it materialises [B, K] counts).
_MAX_BOOTSTRAP_BLOCKS = 200_000
_COUNT_CHUNK_ELEMENTS = 2**22


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------


def _n_rows(batch: Batch, name: str) -> int:
    if isinstance(batch, Tensor):
        return int(batch.shape[0])
    if not isinstance(batch, Mapping) or not batch:
        raise TypeError(f"{name} must be a Tensor or a non-empty mapping of Tensors")
    sizes = {int(v.shape[0]) for v in batch.values()}
    if len(sizes) != 1:
        raise ValueError(f"all tensors in {name} must have the same number of rows, got {sizes}")
    return sizes.pop()


def _take(batch: Batch, index: slice | Tensor) -> Batch:
    if isinstance(batch, Tensor):
        return batch[index]
    return {k: v[index] for k, v in batch.items()}


def _device(batch: Batch) -> torch.device:
    if isinstance(batch, Tensor):
        return batch.device
    return next(iter(batch.values())).device


def _weights(w: Tensor | None, n: int, name: str, device: torch.device) -> Tensor:
    if w is None:
        return torch.ones(n, dtype=_DTYPE, device=device)
    w = torch.as_tensor(w, device=device).to(_DTYPE).reshape(-1)
    if w.numel() != n:
        raise ValueError(f"{name} must have {n} entries, got {w.numel()}")
    if not bool(torch.isfinite(w).all()) or bool((w < 0).any()):
        raise ValueError(f"{name} must be finite and non-negative")
    return w


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PPIEstimate:
    """Point estimate of a prediction-powered estimating equation.

    Attributes:
        theta: Solution ``[P]`` (float64).
        cov: Godambe sandwich covariance ``(H^T W H)^{-1} H^T W Sigma W H (H^T W H)^{-1}``
            of the free coordinates, embedded in ``[P, P]`` (zeros on fixed ones).
            A diagnostic: the authoritative region is :meth:`EstimatingEquationPPI.region`.
        se: ``sqrt(diag(cov))``.
        cov_gold: Same sandwich for the gold-only score (``lam=0``) at ``theta``.
        lam: Power-tuning parameter used (a float, or ``[Q]`` for ``lam="auto_diag"``
            or a vector ``lam``).
        score_norm: ``||U(theta)||`` at the returned point.
        statistic: Score statistic ``U^T Sigma^{-1} U`` (Hansen J for ``Q > P``).
        converged: Whether the Gauss-Newton iteration met its tolerance (for
            ``method="one_step"``, whether a second step would move less than it).
        n_iter: Iterations run.
        n_blocks: Resampling blocks ``K``.
        method: ``"solve"`` or ``"one_step"``.
    """

    theta: Tensor
    cov: Tensor
    se: Tensor
    cov_gold: Tensor
    lam: Lam
    score_norm: float
    statistic: float
    converged: bool
    n_iter: int
    n_blocks: int
    method: str

    @property
    def variance_ratio(self) -> Tensor:
        """Per-coordinate ``Var(PPI) / Var(gold only)`` (below 1 means the predictions help)."""
        gold = torch.diagonal(self.cov_gold)
        return torch.diagonal(self.cov) / torch.where(gold > 0, gold, torch.ones_like(gold))


@dataclass(frozen=True)
class PPIRegion:
    """Joint confidence region over a grid of interest values.

    Attributes:
        grid: Tested interest values ``[G, P_I]``.
        interest: Indices of the interest coordinates in ``theta``.
        statistic: ``T`` at each grid point ``[G]``.
        critical: Critical value at each point ``[G]`` (level ``1 - alpha``).
        pvalue: p-value at each point ``[G]``.
        contains: ``pvalue > alpha`` ``[G]``.
        theta: Full parameter at each point, nuisances profiled ``[G, P]``.
        dof: ``Q - P_N`` (the chi-square degrees of freedom).
        alpha: Level.
        critical_method: ``"chi2"`` or ``"block_bootstrap"``.
        lam: Power-tuning parameter used.
    """

    grid: Tensor
    interest: tuple[int, ...]
    statistic: Tensor
    critical: Tensor
    pvalue: Tensor
    contains: Tensor
    theta: Tensor
    dof: int
    alpha: float
    critical_method: str
    lam: Lam


@dataclass
class _BlockTotals:
    """Lambda-free block sums of one parameter value (see module docstring)."""

    psi: Tensor  # [K, Q]   sum b * psi over gold rows
    mg: Tensor  # [K, Q]    sum b * m over gold rows
    mu: Tensor  # [K, Q]    sum a * m over unlabeled rows
    n: Tensor  # [K]        sum b
    big_n: Tensor  # [K]    sum a
    jac_psi: Tensor | None = None  # [Q, P] d/dtheta of sum b * psi
    jac_mg: Tensor | None = None
    jac_mu: Tensor | None = None

    def score(self, lam: Lam) -> Tensor:
        n, big_n = self.n.sum(), self.big_n.sum()
        return (self.psi.sum(0) - lam * self.mg.sum(0)) / n + lam * self.mu.sum(0) / big_n

    def jacobian(self, lam: Lam) -> Tensor:
        assert self.jac_psi is not None and self.jac_mg is not None and self.jac_mu is not None
        n, big_n = self.n.sum(), self.big_n.sum()
        col = lam.reshape(-1, 1) if isinstance(lam, Tensor) else lam
        return (self.jac_psi - col * self.jac_mg) / n + col * self.jac_mu / big_n

    def influence(self, lam: Lam) -> Tensor:
        """Block influence ``[K, Q]`` of the score."""
        n, big_n = self.n.sum(), self.big_n.sum()
        e = self.psi - lam * self.mg
        r_bar = e.sum(0) / n
        m_bar = self.mu.sum(0) / big_n
        return (e - self.n[:, None] * r_bar) / n + lam * (
            self.mu - self.big_n[:, None] * m_bar
        ) / big_n

    def covariance(self, lam: Lam) -> Tensor:
        inf = self.influence(lam)
        k = inf.shape[0]
        return inf.T @ inf * (k / max(k - 1, 1))


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class EstimatingEquationPPI:
    """Cross-fitted, block-aware prediction-powered inference for an estimating equation.

    Args:
        score: ``score(theta, batch) -> [rows, Q]``.  Row ``i`` of the output depends
            only on row ``i`` of ``batch``; differentiable in ``theta``.  The same
            callable is applied to true and to predicted batches.
        labeled: Gold rows with their true labels (a Tensor or a mapping of
            row-aligned Tensors).
        labeled_pred: The same gold rows with the label replaced by its out-of-fold
            prediction (same layout as ``labeled``).
        unlabeled_pred: Rows that carry only predictions.
        labeled_weights: Optional non-negative gold weights ``b`` ``[n]``.
        unlabeled_weights: Optional non-negative unlabeled weights ``a`` ``[N]``.
        labeled_blocks: Optional integer block labels ``[n]``.
        unlabeled_blocks: Optional integer block labels ``[N]`` (same label space as
            ``labeled_blocks``; a shared label is a shared resampling unit).
        lam: ``"auto"`` (PPI++, clipped to ``[0, 1]``), ``"auto_diag"`` (one PPI++
            weight per score component, in ``[0, 1]^Q``: the optimal diagonal control
            variate, useful when components are predicted with unequal quality, such
            as histogram bins), a fixed float (``0`` is gold only, ``1`` classical
            PPI) or a fixed ``[Q]`` tensor.
        chunk_size: Rows per score call.

    Example:
        >>> import torch
        >>> def score(theta, z):  # mean of a 1-D label
        ...     return (z - theta).unsqueeze(-1)
        >>> y = torch.randn(200, dtype=torch.float64)
        >>> f = y + 0.3 * torch.randn(200, dtype=torch.float64)
        >>> fu = torch.randn(5000, dtype=torch.float64)
        >>> ee = EstimatingEquationPPI(score, y, f, fu)
        >>> est = ee.fit(torch.zeros(1))
        >>> est.theta.shape
        torch.Size([1])
    """

    def __init__(
        self,
        score: ScoreFn,
        labeled: Batch,
        labeled_pred: Batch,
        unlabeled_pred: Batch,
        *,
        labeled_weights: Tensor | None = None,
        unlabeled_weights: Tensor | None = None,
        labeled_blocks: Tensor | None = None,
        unlabeled_blocks: Tensor | None = None,
        lam: float | Tensor | Literal["auto", "auto_diag"] = "auto",
        chunk_size: int = 65_536,
    ) -> None:
        self.score_fn = score
        n = _n_rows(labeled, "labeled")
        if _n_rows(labeled_pred, "labeled_pred") != n:
            raise ValueError("labeled and labeled_pred must have the same number of rows")
        big_n = _n_rows(unlabeled_pred, "unlabeled_pred")
        if n < 2 or big_n < 1:
            raise ValueError("need at least 2 gold rows and 1 unlabeled row")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if isinstance(lam, str):
            if lam not in ("auto", "auto_diag"):
                raise ValueError("lam must be 'auto', 'auto_diag', a float or a [Q] tensor")
        elif isinstance(lam, Tensor):
            lam = lam.detach().to(device=_device(labeled), dtype=_DTYPE).reshape(-1)
            if lam.numel() == 0 or not bool(torch.isfinite(lam).all()):
                raise ValueError("lam must be finite")
        elif not math.isfinite(float(lam)):
            raise ValueError("lam must be finite")
        self.labeled, self.labeled_pred, self.unlabeled_pred = labeled, labeled_pred, unlabeled_pred
        self.n, self.big_n = n, big_n
        self.device = _device(labeled)
        self.b = _weights(labeled_weights, n, "labeled_weights", self.device)
        self.a = _weights(unlabeled_weights, big_n, "unlabeled_weights", self.device)
        if float(self.b.sum()) <= 0 or float(self.a.sum()) <= 0:
            raise ValueError("weights must not all be zero")
        self.lam_spec = lam
        self.chunk_size = int(chunk_size)
        self.gold_block, self.unlabeled_block, self.n_blocks = self._index_blocks(
            labeled_blocks, unlabeled_blocks
        )

    # -- blocks -------------------------------------------------------------

    def _index_blocks(
        self, gold: Tensor | None, unlab: Tensor | None
    ) -> tuple[Tensor, Tensor, int]:
        if (gold is None) != (unlab is None):
            raise ValueError("give both labeled_blocks and unlabeled_blocks, or neither")
        if gold is None or unlab is None:
            g = torch.arange(self.n, device=self.device)
            u = torch.arange(self.n, self.n + self.big_n, device=self.device)
            return g, u, self.n + self.big_n
        gold = torch.as_tensor(gold, device=self.device).reshape(-1)
        unlab = torch.as_tensor(unlab, device=self.device).reshape(-1)
        if gold.numel() != self.n or unlab.numel() != self.big_n:
            raise ValueError("block labels must have one entry per row")
        if gold.is_floating_point() or unlab.is_floating_point():
            raise TypeError("block labels must be integers")
        _, inverse = torch.unique(torch.cat([gold, unlab]), return_inverse=True)
        k = int(inverse.max()) + 1
        if k < 2:
            raise ValueError("need at least 2 blocks")
        return inverse[: self.n], inverse[self.n :], k

    # -- block totals -------------------------------------------------------

    def _call(self, theta: Tensor, batch: Batch, rows: int) -> Tensor:
        out = self.score_fn(theta, batch)
        if out.dim() == 1:
            out = out.unsqueeze(-1)
        if out.dim() != 2 or out.shape[0] != rows:
            raise ValueError(f"score must return [rows, Q], got {tuple(out.shape)}")
        return out.to(_DTYPE)

    def _accumulate(
        self,
        theta: Tensor,
        batch: Batch,
        rows: int,
        weights: Tensor,
        blocks: Tensor,
        jac: bool,
    ) -> tuple[Tensor, Tensor | None]:
        sums: Tensor | None = None
        jacobian: Tensor | None = None
        for start in range(0, rows, self.chunk_size):
            sl = slice(start, min(start + self.chunk_size, rows))
            th = theta.detach().clone().requires_grad_(jac)
            with torch.set_grad_enabled(jac):
                val = self._call(th, _take(batch, sl), sl.stop - sl.start) * weights[sl, None]
            if sums is None:
                sums = torch.zeros(self.n_blocks, val.shape[1], dtype=_DTYPE, device=self.device)
            sums.index_add_(0, blocks[sl], val.detach())
            if jac:
                total = val.sum(0)
                rows_j = []
                for q in range(total.numel()):
                    (g,) = torch.autograd.grad(
                        total[q], th, retain_graph=q + 1 < total.numel(), allow_unused=True
                    )
                    rows_j.append(torch.zeros_like(th) if g is None else g)
                part = torch.stack(rows_j).to(_DTYPE)
                jacobian = part if jacobian is None else jacobian + part
        assert sums is not None
        return sums, jacobian

    def block_totals(self, theta: Tensor, *, jacobian: bool = False) -> _BlockTotals:
        """Per-block sums at ``theta`` (and the summed Jacobians if requested)."""
        theta = torch.as_tensor(theta, device=self.device).to(_DTYPE).reshape(-1)
        psi, jp = self._accumulate(theta, self.labeled, self.n, self.b, self.gold_block, jacobian)
        mg, jg = self._accumulate(
            theta, self.labeled_pred, self.n, self.b, self.gold_block, jacobian
        )
        mu, ju = self._accumulate(
            theta, self.unlabeled_pred, self.big_n, self.a, self.unlabeled_block, jacobian
        )
        if not (psi.shape[1] == mg.shape[1] == mu.shape[1]):
            raise ValueError("score must return the same Q for true and predicted batches")
        n_k = torch.zeros(self.n_blocks, dtype=_DTYPE, device=self.device).index_add_(
            0, self.gold_block, self.b
        )
        big_n_k = torch.zeros(self.n_blocks, dtype=_DTYPE, device=self.device).index_add_(
            0, self.unlabeled_block, self.a
        )
        return _BlockTotals(psi, mg, mu, n_k, big_n_k, jp, jg, ju)

    # -- power tuning ---------------------------------------------------------

    @staticmethod
    def _tuned_lambda(tot: _BlockTotals, diagonal: bool = False) -> Lam:
        """PPI++ lambda minimising ``tr(S Var(U) S^T)``, S = inverse gold Jacobian.

        With ``diagonal`` one weight per component: the influence is affine,
        ``g + d diag(lam)``, so the objective ``||(g + d diag(lam)) S^T||_F^2`` is a
        quadratic in ``lam`` with Hessian ``(d^T d) * (S^T S)`` (Hadamard product),
        minimised exactly over ``[0, 1]^Q``.
        """
        g = tot.influence(0.0)
        d = tot.influence(1.0) - g  # influence is affine in lambda
        scale: Tensor | None = None
        if tot.jac_psi is not None and tot.jac_psi.shape[0] == tot.jac_psi.shape[1]:
            jpsi = tot.jac_psi / tot.n.sum()
            if (
                bool(torch.isfinite(torch.linalg.cond(jpsi)))
                and float(torch.linalg.cond(jpsi)) < 1e12
            ):
                scale = torch.linalg.inv(jpsi)
        if diagonal:
            from torchregress.constraints.projections import active_set_qp

            q = g.shape[1]
            sts = (
                scale.T @ scale
                if scale is not None
                else torch.eye(q, dtype=_DTYPE, device=g.device)
            )
            hess = (d.T @ d) * sts
            lin = (d * (g @ sts)).sum(0)
            ridge = 1e-12 * float(torch.diagonal(hess).max().clamp_min(1e-300))
            hess = hess + ridge * torch.eye(q, dtype=_DTYPE, device=g.device)
            return active_set_qp(
                hess,
                lin,
                torch.zeros(q, dtype=_DTYPE, device=g.device),
                torch.ones(q, dtype=_DTYPE, device=g.device),
                x0=torch.zeros(q, dtype=_DTYPE, device=g.device),
            )
        if scale is not None:
            g, d = g @ scale.T, d @ scale.T
        den = float((d * d).sum())
        if den <= 0:
            return 0.0
        lam = -float((g * d).sum()) / den
        return min(1.0, max(0.0, lam))

    # -- solving --------------------------------------------------------------

    @staticmethod
    def _weight_matrix(sigma: Tensor) -> Tensor:
        jitter = 1e-12 * float(torch.diagonal(sigma).mean().clamp_min(1e-300))
        eye = torch.eye(sigma.shape[0], dtype=sigma.dtype, device=sigma.device)
        return torch.linalg.inv(sigma + jitter * eye)

    def _objective(self, theta: Tensor, lam: Lam, w: Tensor) -> float:
        u = self.block_totals(theta).score(lam)
        return float(0.5 * u @ w @ u)

    def _gauss_newton(
        self,
        theta: Tensor,
        lam: Lam,
        free: Tensor,
        *,
        max_iter: int,
        tol: float,
        single_step: bool = False,
    ) -> tuple[Tensor, _BlockTotals, bool, int]:
        theta = theta.clone()
        tot = self.block_totals(theta, jacobian=True)
        converged = False
        it = 0
        if not bool(free.any()):
            return theta, tot, True, 0

        def gauss_newton_step(tot: _BlockTotals) -> tuple[Tensor, Tensor, Tensor]:
            u = tot.score(lam)
            h = tot.jacobian(lam)[:, free]
            w = self._weight_matrix(tot.covariance(lam))
            hw = h.T @ w
            step = -torch.linalg.lstsq(hw @ h, (hw @ u).unsqueeze(-1)).solution.squeeze(-1)
            return step, u, w

        for it in range(1, max_iter + 1):
            step, u, w = gauss_newton_step(tot)
            q0 = float(0.5 * u @ w @ u)
            t = 1.0
            candidate = theta.clone()
            for _ in range(30):
                candidate = theta.clone()
                candidate[free] = theta[free] + t * step
                if single_step or self._objective(candidate, lam, w) <= q0:
                    break
                t *= 0.5
            moved = float((t * step).abs().max())
            theta = candidate
            tot = self.block_totals(theta, jacobian=True)
            scale = float(theta[free].abs().max().clamp_min(1.0))
            if single_step:  # converged if a second step would not move
                converged = float(gauss_newton_step(tot)[0].abs().max()) <= tol * scale
                break
            if moved <= tol * scale:
                converged = True
                break
        return theta, tot, converged, it

    def _free_mask(self, p: int, fixed: Sequence[int] | Tensor | None) -> Tensor:
        free = torch.ones(p, dtype=torch.bool, device=self.device)
        if fixed is not None:
            idx = torch.as_tensor(fixed, device=self.device)
            if idx.dtype == torch.bool:
                if idx.numel() != p:
                    raise ValueError(f"boolean fixed mask must have {p} entries")
                free = ~idx
            else:
                free[idx.long()] = False
        return free

    def _sandwich(self, tot: _BlockTotals, lam: Lam, free: Tensor) -> Tensor:
        p = free.numel()
        h = tot.jacobian(lam)[:, free]
        sigma = tot.covariance(lam)
        w = self._weight_matrix(sigma)
        bread = torch.linalg.pinv(h.T @ w @ h)
        meat = h.T @ w @ sigma @ w @ h
        sub = bread @ meat @ bread.T
        cov = torch.zeros(p, p, dtype=_DTYPE, device=self.device)
        idx = torch.nonzero(free).reshape(-1)
        cov[idx[:, None], idx[None, :]] = sub
        return cov

    def fit(
        self,
        theta0: Tensor | Sequence[float],
        *,
        method: Literal["solve", "one_step"] = "solve",
        fixed: Sequence[int] | Tensor | None = None,
        max_iter: int = 50,
        tol: float = 1e-10,
    ) -> PPIEstimate:
        """Solve the PPI estimating equation by iterated-GMM Gauss-Newton.

        Args:
            theta0: Starting value ``[P]``.  For ``method="one_step"`` this is the
                first guess (a published value, or a prediction-only fit) that one
                Gauss-Newton step on the full PPI score corrects: the classical
                one-step estimator, asymptotically equivalent to ``"solve"`` when
                ``theta0`` is root-n consistent.
            method: ``"solve"`` iterates to convergence; ``"one_step"`` takes one step.
            fixed: Coordinates held at ``theta0`` (indices or a boolean mask).
            max_iter: Gauss-Newton iterations.
            tol: Relative step tolerance.

        With ``lam="auto"`` the equation is first solved at ``lam=1``, the PPI++
        ``lam`` is computed there, and the equation is solved again.
        """
        theta = torch.as_tensor(theta0, device=self.device).to(_DTYPE).reshape(-1).clone()
        free = self._free_mask(theta.numel(), fixed)
        single = method == "one_step"
        if method not in ("solve", "one_step"):
            raise ValueError(f"method must be 'solve' or 'one_step', got {method!r}")
        lam: Lam
        if isinstance(self.lam_spec, str):
            diag = self.lam_spec == "auto_diag"
            if single:
                lam = self._tuned_lambda(self.block_totals(theta, jacobian=True), diag)
            else:
                theta1, tot1, _, _ = self._gauss_newton(
                    theta, 1.0, free, max_iter=max_iter, tol=tol
                )
                lam = self._tuned_lambda(tot1, diag)
                theta = theta1
        elif isinstance(self.lam_spec, Tensor):
            lam = self.lam_spec
        else:
            lam = float(self.lam_spec)
        theta, tot, converged, n_iter = self._gauss_newton(
            theta, lam, free, max_iter=max_iter, tol=tol, single_step=single
        )
        u = tot.score(lam)
        w = self._weight_matrix(tot.covariance(lam))
        cov = self._sandwich(tot, lam, free)
        return PPIEstimate(
            theta=theta,
            cov=cov,
            se=torch.sqrt(torch.diagonal(cov).clamp_min(0)),
            cov_gold=self._sandwich(tot, 0.0, free),
            lam=lam,
            score_norm=float(torch.linalg.vector_norm(u)),
            statistic=float(u @ w @ u),
            converged=converged,
            n_iter=n_iter,
            n_blocks=self.n_blocks,
            method=method,
        )

    # -- testing and regions -------------------------------------------------

    def _counts(self, n_boot: int, generator: torch.Generator) -> Tensor:
        k = self.n_blocks
        if k > _MAX_BOOTSTRAP_BLOCKS:
            raise ValueError(
                f"block bootstrap over {k} blocks is too large; pass coarser blocks "
                "or use critical='chi2'"
            )
        chunk = max(1, _COUNT_CHUNK_ELEMENTS // k)
        parts = []
        for start in range(0, n_boot, chunk):
            b = min(chunk, n_boot - start)
            idx = torch.randint(0, k, (b, k), generator=generator, device=self.device)
            c = torch.zeros(b, k, dtype=_DTYPE, device=self.device)
            c.scatter_add_(1, idx, torch.ones(b, k, dtype=_DTYPE, device=self.device))
            parts.append(c)
        return torch.cat(parts)

    @staticmethod
    def _resampled_statistic(
        tot: _BlockTotals, lam: Lam, counts: Tensor, h_nuis: Tensor | None, centre: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Exact block-bootstrap score and studentized statistic for count rows ``[B, K]``.

        Returns ``(U* [B, Q], T* [B])`` with ``T*`` centred at ``centre``.
        """
        q = tot.psi.shape[1]
        e = tot.psi - lam * tot.mg  # [K, Q]
        n_b = counts @ tot.n  # [B]
        bign_b = counts @ tot.big_n
        e_b = counts @ e  # [B, Q]
        mu_b = counts @ tot.mu
        safe_n = torch.where(n_b > 0, n_b, torch.ones_like(n_b))
        safe_bign = torch.where(bign_b > 0, bign_b, torch.ones_like(bign_b))
        r_bar = e_b / safe_n[:, None]
        m_bar = mu_b / safe_bign[:, None]
        u_b = r_bar + lam * m_bar
        # IF_bk = Gamma_b Z_k with Z_k = [E_k, A_k, n_k, N_k].
        z = torch.cat([e, tot.mu, tot.n[:, None], tot.big_n[:, None]], dim=1)  # [K, d]
        d = z.shape[1]
        m2 = (counts @ (z[:, :, None] * z[:, None, :]).reshape(z.shape[0], -1)).reshape(-1, d, d)
        eye = torch.eye(q, dtype=_DTYPE, device=z.device)
        bsz = counts.shape[0]
        gamma = torch.cat(
            [
                eye.expand(bsz, q, q) / safe_n[:, None, None],
                lam * eye.expand(bsz, q, q) / safe_bign[:, None, None],
                (-r_bar / safe_n[:, None]).unsqueeze(-1),
                (-lam * m_bar / safe_bign[:, None]).unsqueeze(-1),
            ],
            dim=2,
        )  # [B, Q, d]
        k_eff = counts.shape[1]
        sigma = gamma @ m2 @ gamma.transpose(1, 2) * (k_eff / max(k_eff - 1, 1))
        delta = u_b - centre
        stat = _quadratic_statistic(delta, sigma, h_nuis)
        bad = (n_b <= 0) | (bign_b <= 0)
        stat = torch.where(bad, torch.full_like(stat, math.inf), stat)
        return u_b, stat

    def test(
        self,
        theta: Tensor | Sequence[float],
        *,
        lam: Lam,
        nuisance: Sequence[int] | None = None,
        critical: Literal["chi2", "block_bootstrap"] = "block_bootstrap",
        alpha: float = 0.05,
        n_boot: int = 999,
        seed: int = 0,
        max_iter: int = 50,
        tol: float = 1e-10,
    ) -> tuple[float, float, float, Tensor]:
        """Score test of ``theta`` (nuisance coordinates profiled from their values in it).

        Returns ``(statistic, critical_value, pvalue, theta_profiled)``.
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        theta = torch.as_tensor(theta, device=self.device).to(_DTYPE).reshape(-1).clone()
        p = theta.numel()
        nuis = tuple(int(i) for i in (nuisance or ()))
        fixed = torch.ones(p, dtype=torch.bool, device=self.device)
        if nuis:
            fixed[list(nuis)] = False
        theta, tot, _, _ = self._gauss_newton(theta, lam, ~fixed, max_iter=max_iter, tol=tol)
        u = tot.score(lam)
        q = u.numel()
        dof = q - len(nuis)
        if dof < 1:
            raise ValueError(f"no degrees of freedom left: Q={q}, nuisances={len(nuis)}")
        h_nuis = tot.jacobian(lam)[:, list(nuis)] if nuis else None
        sigma = tot.covariance(lam)
        stat = float(_quadratic_statistic(u[None], sigma[None], h_nuis)[0])
        if critical == "chi2":
            crit = _chi2_quantile(1 - alpha, dof)
            pval = _chi2_sf(stat, dof)
        elif critical == "block_bootstrap":
            if n_boot < 1:
                raise ValueError("n_boot must be >= 1")
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
            counts = self._counts(n_boot, gen)
            _, boot = self._resampled_statistic(tot, lam, counts, h_nuis, u)
            boot_sorted = torch.sort(boot).values
            rank = min(n_boot, math.ceil((n_boot + 1) * (1 - alpha)))
            crit = float(boot_sorted[rank - 1])
            pval = float((1 + (boot >= stat).sum()) / (n_boot + 1))
        else:
            raise ValueError(f"critical must be 'chi2' or 'block_bootstrap', got {critical!r}")
        return stat, crit, pval, theta

    def region(
        self,
        estimate: PPIEstimate,
        grid: Tensor,
        *,
        interest: Sequence[int],
        alpha: float = 0.05,
        critical: Literal["chi2", "block_bootstrap"] = "block_bootstrap",
        n_boot: int = 999,
        seed: int = 0,
        max_iter: int = 50,
        tol: float = 1e-10,
    ) -> PPIRegion:
        """Invert the score test over ``grid`` ``[G, P_I]`` of interest values.

        Coordinates not in ``interest`` are nuisances, profiled at each grid point
        from ``estimate.theta``.  The same bootstrap draws (``seed``) are used at
        every point, and ``lam`` is held at ``estimate.lam``.
        """
        interest_t = tuple(int(i) for i in interest)
        grid = torch.as_tensor(grid, device=self.device).to(_DTYPE)
        if grid.dim() == 1:
            grid = grid.unsqueeze(-1)
        if grid.shape[1] != len(interest_t):
            raise ValueError("grid must have one column per interest coordinate")
        p = estimate.theta.numel()
        nuis = [i for i in range(p) if i not in interest_t]
        stats, crits, pvals, thetas = [], [], [], []
        for row in grid:
            start = estimate.theta.clone()
            start[list(interest_t)] = row
            s, c, pv, th = self.test(
                start,
                lam=estimate.lam,
                nuisance=nuis,
                critical=critical,
                alpha=alpha,
                n_boot=n_boot,
                seed=seed,
                max_iter=max_iter,
                tol=tol,
            )
            stats.append(s)
            crits.append(c)
            pvals.append(pv)
            thetas.append(th)
        pvalue = torch.tensor(pvals, dtype=_DTYPE)
        return PPIRegion(
            grid=grid,
            interest=interest_t,
            statistic=torch.tensor(stats, dtype=_DTYPE),
            critical=torch.tensor(crits, dtype=_DTYPE),
            pvalue=pvalue,
            contains=pvalue > alpha,
            theta=torch.stack(thetas),
            dof=self.block_totals(estimate.theta).psi.shape[1] - len(nuis),
            alpha=float(alpha),
            critical_method=critical,
            lam=estimate.lam,
        )


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------


def _quadratic_statistic(delta: Tensor, sigma: Tensor, h_nuis: Tensor | None) -> Tensor:
    """``delta^T M delta`` with ``M`` the nuisance-projected inverse of ``sigma`` (batched)."""
    q = delta.shape[-1]
    eye = torch.eye(q, dtype=sigma.dtype, device=sigma.device)
    scale = torch.diagonal(sigma, dim1=-2, dim2=-1).mean(-1).clamp_min(1e-300)
    chol, info = torch.linalg.cholesky_ex(sigma + 1e-12 * scale[:, None, None] * eye)
    ok = info == 0
    chol = torch.where(ok[:, None, None], chol, eye.expand_as(chol))
    x = torch.cholesky_solve(delta.unsqueeze(-1), chol)  # [B, Q, 1]
    stat = (delta.unsqueeze(-2) @ x).reshape(-1)
    if h_nuis is not None and h_nuis.shape[1] > 0:
        hb = h_nuis.expand(delta.shape[0], -1, -1)
        xh = torch.cholesky_solve(hb, chol)  # Sigma^{-1} H
        a = hb.transpose(1, 2) @ x  # H^T Sigma^{-1} delta  [B, P_N, 1]
        g = hb.transpose(1, 2) @ xh  # H^T Sigma^{-1} H
        stat = stat - (a.transpose(1, 2) @ torch.linalg.pinv(g) @ a).reshape(-1)
    return torch.where(ok, stat.clamp_min(0.0), torch.full_like(stat, math.inf))


def _chi2_quantile(level: float, df: int) -> float:
    from scipy.special import gammaincinv

    return float(2.0 * gammaincinv(0.5 * df, level))


def _chi2_sf(x: float, df: int) -> float:
    from scipy.special import gammaincc

    return float(gammaincc(0.5 * df, 0.5 * x)) if math.isfinite(x) else 0.0


# ---------------------------------------------------------------------------
# Cross-fitting helpers
# ---------------------------------------------------------------------------


def block_folds(
    blocks: Tensor, n_folds: int, *, seed: int = 0, weights: Tensor | None = None
) -> Tensor:
    """Assign whole blocks to ``n_folds`` folds, balancing total size (or weight).

    Blocks are shuffled with ``seed`` and then placed greedily, largest first, into
    the currently lightest fold.  Returns a fold index per row.
    """
    blocks = torch.as_tensor(blocks).reshape(-1)
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    uniq, inverse = torch.unique(blocks, return_inverse=True)
    if uniq.numel() < n_folds:
        raise ValueError(f"{uniq.numel()} blocks cannot fill {n_folds} folds")
    w = (
        torch.ones(blocks.numel(), dtype=_DTYPE)
        if weights is None
        else torch.as_tensor(weights, dtype=_DTYPE).reshape(-1)
    )
    size = torch.zeros(uniq.numel(), dtype=_DTYPE).index_add_(0, inverse.cpu(), w.cpu())
    gen = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(uniq.numel(), generator=gen)
    order = perm[torch.argsort(size[perm], descending=True, stable=True)]
    load = [0.0] * n_folds
    fold_of_block = torch.empty(uniq.numel(), dtype=torch.long)
    for blk in order.tolist():
        f = min(range(n_folds), key=load.__getitem__)
        fold_of_block[blk] = f
        load[f] += float(size[blk])
    return fold_of_block[inverse.cpu()].to(blocks.device)


def cross_fit_predict(
    fit: Callable[[Any, Any], Any],
    predict: Callable[[Any, Any], Tensor],
    x_labeled: Batch,
    y_labeled: Batch,
    x_unlabeled: Batch,
    folds: Tensor,
) -> tuple[Tensor, Tensor]:
    """Out-of-fold gold predictions and fold-averaged unlabeled predictions.

    ``fit(x, y) -> model`` and ``predict(model, x) -> Tensor``.  Gold row ``i``
    is predicted by the model trained without its fold; unlabeled rows get the
    average of the ``K`` fold models (cross-prediction, Zrnic & Candès 2024).
    """
    folds = torch.as_tensor(folds).reshape(-1)
    n = _n_rows(x_labeled, "x_labeled")
    if folds.numel() != n:
        raise ValueError("folds must have one entry per gold row")
    fold_ids = torch.unique(folds)
    pred_l: Tensor | None = None
    pred_u: Tensor | None = None
    for f in fold_ids.tolist():
        test = torch.nonzero(folds == f).reshape(-1)
        train = torch.nonzero(folds != f).reshape(-1)
        model = fit(_take(x_labeled, train), _take(y_labeled, train))
        p_test = predict(model, _take(x_labeled, test))
        p_unl = predict(model, x_unlabeled)
        if pred_l is None:
            pred_l = torch.empty((n, *p_test.shape[1:]), dtype=p_test.dtype, device=p_test.device)
        pred_l[test] = p_test
        pred_u = p_unl if pred_u is None else pred_u + p_unl
    assert pred_l is not None and pred_u is not None
    return pred_l, pred_u / fold_ids.numel()


__all__ = [
    "EstimatingEquationPPI",
    "PPIEstimate",
    "PPIRegion",
    "block_folds",
    "cross_fit_predict",
]
