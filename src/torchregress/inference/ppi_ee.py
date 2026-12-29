"""Prediction-powered inference for a parameter defined by an estimating equation.

Everything is computed from sums over blocks of rows. The score is a ratio of block sums, so
the block bootstrap recomputes the score and its covariance exactly from those sums, at a cost
of ``O(K Q^2)`` per draw, without evaluating the user's function again.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from numpy.typing import ArrayLike
from scipy.special import chdtrc, chdtri, fdtrc
from torch import Tensor
from torch.nn.functional import pad

from ..conformal._thresholds import rank
from ..utils.numerics import learns, read, row_blocks, to_f64, to_tensor
from ..utils.quadratic import box_program

Batch = Tensor | Mapping[str, Tensor]
Lam = float | Tensor
"""A scalar power-tuning parameter, or one per score component ``[Q]``."""
ScoreFn = Callable[[Tensor, Any], Tensor]
"""``score(theta: Tensor[P], batch) -> Tensor[rows, Q]``; twice differentiable in theta."""
External = tuple[Callable[[Tensor], Tensor], Tensor]
"""``residual(theta: Tensor[P]) -> Tensor[R]`` of a measurement, and its covariance ``[R, R]``."""

_DTYPE = torch.float64
# Above this many blocks the exact bootstrap is refused (it materialises [B, K] counts).
_MAX_BOOTSTRAP_BLOCKS = 200_000
# The rows do not identify a direction of the parameters if the score changes less than by this
# fraction of its change in the others, with all of them in units of their effect on the score.
_RANK_TOL = math.sqrt(torch.finfo(_DTYPE).eps)
# How a score refuses a parameter outside its domain; NaN is the other way.
_OUT_OF_DOMAIN = (ValueError, ArithmeticError, torch.linalg.LinAlgError)


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------


def _batch(rows: Any, name: str) -> tuple[Batch, int]:
    """Rows as a tensor, or as tensors by name (a mapping, or a frame), and how many."""
    if hasattr(rows, "columns"):
        rows = {key: rows[key] for key in rows.columns}
    if not isinstance(rows, Mapping):
        rows = to_tensor(rows)
        return rows, len(rows)
    batch = {key: to_tensor(value) for key, value in rows.items()}
    sizes = {len(value) for value in batch.values()}
    if len(sizes) != 1:
        raise ValueError(f"{name} needs tensors of one number of rows, got {sorted(sizes)}")
    return batch, sizes.pop()


def _take(batch: Batch, index: slice | Tensor) -> Batch:
    if isinstance(batch, Tensor):
        return batch[index]
    return {k: v[index] for k, v in batch.items()}


def _double(batch: Batch, device: torch.device) -> Batch:
    """The rows in the dtype of ``theta`` (a matrix product of two dtypes is an error) and on
    the device of the sums."""

    def move(rows: Tensor) -> Tensor:
        return (to_f64(rows) if rows.is_floating_point() else rows).to(device)

    return move(batch) if isinstance(batch, Tensor) else {k: move(v) for k, v in batch.items()}


def _device(batch: Batch) -> torch.device:
    """Where the float64 sums live: on the device of the rows, or on the CPU for MPS."""
    rows = batch if isinstance(batch, Tensor) else next(iter(batch.values()))
    return torch.device("cpu") if rows.device.type == "mps" else rows.device


def _weights(w: ArrayLike | None, n: int, name: str, device: torch.device) -> Tensor:
    if w is None:
        return torch.ones(n, dtype=_DTYPE, device=device)
    w = to_f64(w).to(device).reshape(-1)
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
    """Solution of a prediction-powered estimating equation, with its covariance and checks.

    Attributes:
        theta: Solution ``[P]``, in float64: on the CPU if the rows are on an Apple GPU.
        cov: Jackknife covariance ``[P, P]``: the sum over the blocks of the squared change of
            ``theta`` when a block is left out, by one Gauss-Newton step (zeros on fixed
            coordinates), and what the errors of the external measurements add. For least squares
            on gold rows alone this is HC3 (MacKinnon and White 1985), which keeps its level in
            small samples much better than the plain sandwich. The variance is infinite where a
            single block identifies a coordinate, such as the coefficient of a category with one
            gold row: no other row tells how far that one is off.
            The authoritative region is :meth:`EstimatingEquationPPI.region`.
        se: ``sqrt(diag(cov))``.
        cov_gold: The same for the gold-only score (``lam=0``) at ``theta``, with an infinite
            variance also where the gold rows alone do not identify a coordinate.
        lam: Power-tuning parameter used (a float, or ``[Q]`` for ``lam="auto_diag"``
            or a vector ``lam``).
        score_norm: ``||U(theta)||`` at the returned point.
        statistic: Squared length, in standard errors, of the part of the score that no change of
            the free parameters explains: Hansen's J, a test of the model with more equations
            (and external measurements) than free parameters. Otherwise 0.
        converged: Whether the Gauss-Newton iteration met its tolerance (for
            ``method="one_step"``, whether a second step would move less than it).
        n_iter: Iterations run.
        n_blocks: Resampling blocks ``K``.
        method: ``"solve"`` or ``"one_step"``.
        n_eff: Effective numbers of gold and of unlabeled rows, ``(sum w)^2 / sum w^2``.
        balance: Mean predicted score of the unlabeled rows minus that of the gold rows, in
            standard errors ``[Q]``.  The method takes their difference for noise: values far
            from zero say that the rows are not samples of one population, or that the weights
            do not make them so, and that the predictions bias the estimate.
        balance_pvalue: p-value of zero difference in all components (Hotelling's test).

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
        >>> type(est.ppi).__name__, est.ppi.converged
        ('PPIEstimate', True)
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
    n_eff: tuple[float, float]
    balance: Tensor
    balance_pvalue: float

    @property
    def variance_ratio(self) -> Tensor:
        """Per-coordinate ``Var(PPI) / Var(gold only)`` (below 1 means the predictions help)."""
        return _ratio(self.cov, self.cov_gold)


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
        dof: ``Q - P_N`` (the chi-square degrees of freedom), or ``P - P_N`` with external
            measurements.
        alpha: Level.
        critical_method: ``"chi2"`` or ``"block_bootstrap"``.
        lam: Power-tuning parameter used.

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
        >>> grid = torch.linspace(0.1, 0.4, 7).unsqueeze(-1)
        >>> region = ppi.region(est, grid, interest=[0], critical="chi2")
        >>> type(region).__name__, region.contains.shape
        ('PPIRegion', torch.Size([7]))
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
    """Block sums at one value of the parameter, before the choice of ``lam``."""

    theta: Tensor  # [P]
    psi: Tensor  # [K, Q]   sum b * psi over gold rows
    mg: Tensor  # [K, Q]    sum b * m over gold rows with a prediction
    mu: Tensor  # [K, Q]    sum a * m over unlabeled rows
    n: Tensor  # [K]        sum b over gold rows
    n_pred: Tensor  # [K]   sum b over gold rows with a prediction
    big_n: Tensor  # [K]    sum a
    external: Tensor  # [R] residuals of the external measurements in units of their errors
    jac_psi: Tensor | None = None  # [Q, P] d/dtheta of sum b * psi
    jac_mg: Tensor | None = None
    jac_mu: Tensor | None = None
    jac_external: Tensor | None = None  # [R, P]

    def score(self, lam: Lam) -> Tensor:
        """Score of the rows, then the external residuals ``[Q + R]``."""
        sums = (t.sum(0) for t in (self.psi, self.mg, self.mu, self.n, self.n_pred, self.big_n))
        return torch.cat([_ppi(lam, *sums), self.external])

    def score_without(self, lam: Lam) -> Tensor:
        """The same without the rows of each block, ``[K, Q + R]``."""
        sums = (t.sum(0) - t for t in (self.psi, self.mg, self.mu))
        sizes = ((t.sum() - t)[:, None] for t in (self.n, self.n_pred, self.big_n))
        rows = _ppi(lam, *sums, *sizes)
        return torch.cat([rows, self.external.expand(len(rows), -1)], dim=1)

    def jacobian(
        self, lam: Lam, without: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
    ) -> Tensor:
        """Jacobian ``[Q + R, P]`` of the score or, given some blocks ``[k]`` and the three sums
        ``[k, Q, P]`` of each, of the scores without one of them, ``[k, Q + R, P]``."""
        assert self.jac_psi is not None and self.jac_mg is not None and self.jac_mu is not None
        assert self.jac_external is not None
        col = lam.reshape(-1, 1) if isinstance(lam, Tensor) else lam
        weights = (self.n, self.n_pred, self.big_n)
        sums, sizes = [self.jac_psi, self.jac_mg, self.jac_mu], [t.sum() for t in weights]
        external = self.jac_external
        if without is not None:
            k, *parts = without
            sums = [a - b for a, b in zip(sums, parts, strict=True)]
            sizes = [a - t[k][:, None, None] for a, t in zip(sizes, weights, strict=True)]
            external = external.expand(len(k), -1, -1)
        return torch.cat([_ppi(col, *sums, *sizes), external], dim=-2)

    def influences(self) -> tuple[Tensor, Tensor]:
        """Block influences ``[K, Q]`` of the score of the labels, and of what the predictions add
        to it at ``lam=1``: zeros for a component that is the same in all rows, whose sums differ
        from their mean by rounding errors only."""
        n, big_n, share = self.n.sum(), self.big_n.sum(), self.n_pred.sum() / self.n.sum()
        m_bar = self.mu.sum(0) / big_n
        labels = (self.psi - self.n[:, None] * (self.psi.sum(0) / n)) / n
        predictions = (
            (self.n[:, None] * (self.mg.sum(0) / n) - self.mg) / n
            + share * (self.mu - self.big_n[:, None] * m_bar) / big_n
            + (self.n_pred - share * self.n)[:, None] * m_bar / n
        )
        size = self.mg.abs().sum(0) / n + self.mu.abs().sum(0) / big_n
        return (
            torch.where(labels.abs().sum(0) > 1e-12 * self.psi.abs().sum(0) / n, labels, 0.0),
            torch.where(predictions.abs().sum(0) > 1e-12 * size, predictions, 0.0),
        )

    def influence(self, lam: Lam) -> Tensor:
        """Block influence ``[K, Q]`` of the score of the rows."""
        labels, predictions = self.influences()
        return labels + lam * predictions

    def covariance(self, lam: Lam, rows: Tensor | None = None) -> Tensor:
        """Covariance ``[..., Q + R, Q + R]`` of the whole score, from that of the score of the
        rows ``[..., Q, Q]`` (by default from the influence of the blocks). The external residuals
        are independent, in units of their errors.

        Each variance grows by that of rounding errors, 1e-14 of the terms that cancel in the
        score, and by 1e-12 of itself, for components that add up to a constant.
        """
        if rows is None:
            rows = _block_covariance(self.influence(lam))
        variance = torch.diagonal(rows, dim1=-2, dim2=-1)
        r = len(self.external)
        terms = self.jacobian(lam).abs() @ self.theta.abs()
        extra = pad(1e-12 * variance, (0, r), value=1.0) + (1e-14 * terms).square() + 1e-200
        return pad(rows, (0, r, 0, r)) + torch.diag_embed(extra)

    def balance(self) -> tuple[Tensor, float]:
        """What the predictions add to the score, zero on average if both samples have the same
        population: in standard errors ``[Q]``, and the p-value of zero."""
        gap = (self.score(1.0) - self.score(0.0))[: self.psi.shape[1]]
        cov = _block_covariance(self.influences()[1])
        se = torch.sqrt(torch.diagonal(cov))
        some = se > 0  # without predictions, or with the same one in all rows, nothing differs
        z = torch.where(some, gap / torch.where(some, se, 1.0), 0.0)
        k, q = len(self.n), int(some.sum())
        if not 0 < q < k:
            return z, math.nan
        corr = (cov / torch.outer(se, se))[some][:, some]
        squared = float(z[some] @ torch.linalg.lstsq(corr, z[some, None]).solution[:, 0])
        return z, float(fdtrc(q, k - q, squared * (k - q) / (q * (k - 1))))


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class EstimatingEquationPPI:
    r"""Prediction-powered inference for a parameter defined by an estimating equation.

    For a parameter with :math:`\mathbb E[\psi(\theta; Z)] = 0`, such as the coefficients of a
    regression, from a small *gold* sample with true labels (weights :math:`b_i`) and many rows
    with predictions only (weights :math:`a_j`). It solves :math:`\hat U_\lambda(\theta) = 0` for

    .. math::
        \hat U_\lambda(\theta) =
            \lambda\,\frac{\sum_{j} a_j m_j(\theta)}{\sum_{j} a_j}
            + \frac{\sum_{i} b_i\,[\psi_i(\theta) - \lambda\, m_i(\theta)]}{\sum_{i} b_i},

    where :math:`m` is the score :math:`\psi` with the predicted label. Gold rows without a
    prediction have :math:`m_i = 0`, and the first sum is then multiplied by the share of the gold
    weight that has one (``labeled_pred_mask``). :math:`\lambda = 0` uses
    the gold rows alone, :math:`\lambda = 1` is the original estimator, and the default has the
    smallest variance. It is unbiased for any model that did not see the gold row's own label:
    a model trained on gold rows predicts each of them without its fold (:func:`block_folds`), and
    the unlabeled rows by the average of the models of all folds.

    Rows that share a *block* label (a field, a patient, an exposure) are resampled together, so
    their correlation is kept. :meth:`fit` gives the estimate, and :meth:`region` the confidence
    region, by inverting a score test that stays valid when the parameter is hardly identified.

    Args:
        score: ``score(theta, batch) -> [rows, Q]``.  Row ``i`` of the output depends
            only on row ``i`` of ``batch``; differentiable in ``theta``.  The same
            callable is applied to true and to predicted batches.  It is called in float64,
            whatever the dtype of the rows, and on the CPU if they are on an Apple GPU.
            Outside its domain it may raise a ``ValueError`` or return NaN: the solver then
            shortens its step.
        labeled: Gold rows with their true labels: a tensor or array, or row-aligned ones by
            name in a mapping or a frame. The score gets tensors.
        labeled_pred: The same gold rows with the label replaced by its out-of-fold
            prediction (same layout as ``labeled``).
        unlabeled_pred: Rows that carry only predictions.
        labeled_pred_mask: Optional ``[n]``, false for the gold rows without a prediction, whose
            rows of ``labeled_pred`` are not used (they may be NaN).  They count with their
            label alone.
        labeled_weights: Optional non-negative gold weights ``b`` ``[n]``.
        unlabeled_weights: Optional non-negative unlabeled weights ``a`` ``[N]``.
        labeled_blocks: Optional integer block labels ``[n]``.
        unlabeled_blocks: Optional integer block labels ``[N]`` (same label space as
            ``labeled_blocks``; a shared label is a shared resampling unit).
        lam: ``"auto"`` for the power in ``[0, 1]`` with the smallest variances, on average over
            the parameters and each relative to that of the gold rows alone, so that no unit
            matters (PPI++ adds the variances). A parameter that the gold rows fit exactly, such
            as the rate of a group without an event, or leave infinite, such as its log-odds, has
            no variance to compare with and does not count. ``"auto_diag"`` for one such power per
            score component, useful when the model predicts some of them better than others, such
            as the bins of a histogram; a float (``0`` is gold only, ``1`` classical PPI) or a
            ``[Q]`` tensor for fixed ones.
        external: Independent measurements that depend on ``theta``: pairs of a function
            ``residual(theta) -> [R]``, zero on average at the truth, and the covariance
            ``[R, R]`` of these Gaussian residuals.  They may bring parameters of their own,
            which the score then ignores.
        chunk_size: Rows per score call.

    Example:
        >>> import torch
        >>> from torchregress.inference import EstimatingEquationPPI
        >>> def score(beta, rows):  # least squares: x (y - x beta)
        ...     return (rows["y"] - rows["x"] @ beta).unsqueeze(-1) * rows["x"]
        >>> _ = torch.manual_seed(0)
        >>> x, x_new = torch.randn(200, 2), torch.randn(5000, 2)
        >>> beta = torch.tensor([1.0, -2.0])
        >>> y = x @ beta + torch.randn(200)
        >>> f, f_new = 0.8 * (x @ beta), 0.8 * (x_new @ beta)  # predictions of some model
        >>> gold, gold_pred = {"x": x, "y": y}, {"x": x, "y": f}
        >>> ppi = EstimatingEquationPPI(score, gold, gold_pred, {"x": x_new, "y": f_new})
        >>> est = ppi.fit(torch.zeros(2))
        >>> bool(((est.theta - beta).abs() < 3 * est.se).all())
        True

    References:
        - Angelopoulos, A. N., et al. (2023). Prediction-powered inference. *Science* 382.
          https://arxiv.org/abs/2301.09633
        - Angelopoulos, A. N., Duchi, J. C., & Zrnic, T. (2023). PPI++: Efficient
          Prediction-Powered Inference. https://arxiv.org/abs/2311.01453
        - Zrnic, T., & Candès, E. J. (2024). Cross-prediction-powered inference. *PNAS* 121.
          https://arxiv.org/abs/2309.16598
        - Stock, J. H., & Wright, J. H. (2000). GMM with weak identification. *Econometrica* 68.
          https://doi.org/10.1111/1468-0262.00151
        - MacKinnon, J. G., & White, H. (1985). Some heteroskedasticity-consistent covariance
          matrix estimators with improved finite sample properties. *Journal of Econometrics* 29.
          https://doi.org/10.1016/0304-4076(85)90158-7
    """

    @learns
    def __init__(
        self,
        score: ScoreFn,
        labeled: Batch,
        labeled_pred: Batch,
        unlabeled_pred: Batch,
        *,
        labeled_pred_mask: ArrayLike | None = None,
        labeled_weights: ArrayLike | None = None,
        unlabeled_weights: ArrayLike | None = None,
        labeled_blocks: ArrayLike | None = None,
        unlabeled_blocks: ArrayLike | None = None,
        lam: ArrayLike | Literal["auto", "auto_diag"] = "auto",
        external: Sequence[External] = (),
        chunk_size: int = 65_536,
    ) -> None:
        self.score_fn = score
        labeled, n = _batch(labeled, "labeled")
        labeled_pred, n_pred = _batch(labeled_pred, "labeled_pred")
        if n_pred != n:
            raise ValueError("labeled and labeled_pred must have the same number of rows")
        unlabeled_pred, big_n = _batch(unlabeled_pred, "unlabeled_pred")
        if n < 2 or big_n < 2:
            raise ValueError("need at least 2 gold rows and 2 unlabeled rows")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if isinstance(lam, str):
            if lam not in ("auto", "auto_diag"):
                raise ValueError(
                    "lam must be 'auto', 'auto_diag', a number or one per component [Q]"
                )
        elif isinstance(lam := read(lam), Tensor):
            lam = to_f64(lam).to(_device(labeled)).reshape(-1)
            if lam.numel() == 0 or not bool(torch.isfinite(lam).all()):
                raise ValueError("lam must be finite")
        elif not math.isfinite(float(lam)):
            raise ValueError("lam must be finite")
        self.labeled, self.unlabeled_pred = labeled, unlabeled_pred
        self.n, self.big_n = n, big_n
        self.device = _device(labeled)
        self._predicted = torch.arange(n, device=self.device)  # gold rows with a prediction
        if labeled_pred_mask is not None:
            mask = to_tensor(labeled_pred_mask, dtype=torch.bool, device=self.device)
            if mask.shape != (n,):
                raise ValueError(f"labeled_pred_mask must have {n} entries")
            self._predicted = self._predicted[mask]
            if not len(self._predicted):
                raise ValueError("no gold row has a prediction")
            labeled_pred = _take(labeled_pred, self._predicted)
        self.labeled_pred = labeled_pred
        self.b = _weights(labeled_weights, n, "labeled_weights", self.device)
        self.a = _weights(unlabeled_weights, big_n, "unlabeled_weights", self.device)
        self.lam_spec = lam
        self.external = [
            (residual, torch.linalg.cholesky(to_f64(cov).to(self.device)))
            for residual, cov in external
        ]
        self.chunk_size = int(chunk_size)
        self.gold_block, self.unlabeled_block, self.n_blocks = self._index_blocks(
            labeled_blocks, unlabeled_blocks
        )
        for kind, weights, block in (
            ("gold", self.b, self.gold_block),
            ("unlabeled", self.a, self.unlabeled_block),
        ):
            if len(block[weights > 0].unique()) < 2:
                raise ValueError(f"the {kind} rows need a positive weight in at least 2 blocks")

    # -- blocks -------------------------------------------------------------

    def _index_blocks(
        self, gold: ArrayLike | None, unlab: ArrayLike | None
    ) -> tuple[Tensor, Tensor, int]:
        if (gold is None) != (unlab is None):
            raise ValueError("give both labeled_blocks and unlabeled_blocks, or neither")
        if gold is None or unlab is None:
            g = torch.arange(self.n, device=self.device)
            u = torch.arange(self.n, self.n + self.big_n, device=self.device)
            return g, u, self.n + self.big_n
        gold = to_tensor(gold, device=self.device).reshape(-1)
        unlab = to_tensor(unlab, device=self.device).reshape(-1)
        if gold.numel() != self.n or unlab.numel() != self.big_n:
            raise ValueError("block labels must have one entry per row")
        if gold.is_floating_point() or unlab.is_floating_point():
            raise TypeError("block labels must be integers")
        _, inverse = torch.unique(torch.cat([gold, unlab]), return_inverse=True)
        return inverse[: self.n], inverse[self.n :], int(inverse.max()) + 1

    # -- block totals -------------------------------------------------------

    def _call(self, theta: Tensor, batch: Batch, rows: int) -> Tensor:
        out = self.score_fn(theta, _double(batch, self.device))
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
                part = _jacobian(val.sum(0), th)
                jacobian = part if jacobian is None else jacobian + part
        assert sums is not None
        return sums, jacobian

    def _external_residuals(self, theta: Tensor, jac: bool) -> tuple[Tensor, Tensor | None]:
        th = theta.detach().clone().requires_grad_(jac)
        with torch.set_grad_enabled(jac):
            parts = [
                torch.linalg.solve_triangular(chol, residual(th).to(_DTYPE)[:, None], upper=False)
                for residual, chol in self.external
            ]
            values = torch.cat([th.new_zeros(0, 1), *parts])[:, 0]
        return values.detach(), _jacobian(values, th) if jac else None

    def _block_totals(
        self, theta: Tensor, *, jacobian: bool = False, alone: bool = False
    ) -> _BlockTotals:
        """Per-block sums at ``theta`` (and the summed Jacobians if requested), with zeros for the
        predictions if the labels stand ``alone``, for ``lam=0``."""
        theta = to_f64(theta).to(self.device).reshape(-1)
        psi, jp = self._accumulate(theta, self.labeled, self.n, self.b, self.gold_block, jacobian)
        has = self._predicted
        if alone:
            mg = mu = torch.zeros_like(psi)
            jg = ju = None if jp is None else torch.zeros_like(jp)
        else:
            mg, jg = self._accumulate(
                theta, self.labeled_pred, len(has), self.b[has], self.gold_block[has], jacobian
            )
            mu, ju = self._accumulate(
                theta, self.unlabeled_pred, self.big_n, self.a, self.unlabeled_block, jacobian
            )
        if not (psi.shape[1] == mg.shape[1] == mu.shape[1]):
            raise ValueError("score must return the same Q for true and predicted batches")
        if not bool(torch.cat([psi, mg, mu]).isfinite().all()):
            raise ValueError(
                "the score is not finite at this theta: leave out rows with missing values, or "
                "start inside the domain of the score"
            )
        n_k, n_pred_k, big_n_k = (
            torch.zeros(self.n_blocks, dtype=_DTYPE, device=self.device).index_add_(0, block, w)
            for block, w in (
                (self.gold_block, self.b),
                (self.gold_block[has], self.b[has]),
                (self.unlabeled_block, self.a),
            )
        )
        external, je = self._external_residuals(theta, jacobian)
        return _BlockTotals(theta, psi, mg, mu, n_k, n_pred_k, big_n_k, external, jp, jg, ju, je)

    # -- power tuning ---------------------------------------------------------

    def _tuned_lambda(self, tot: _BlockTotals, free: Tensor, diagonal: bool = False) -> Lam:
        """The power with the smallest variances of the free coordinates, on average over them and
        relative to those of the gold rows alone (PPI++ adds the variances, whatever their units).

        The influence of a block on the score is affine in the power, ``g + d diag(lam)``, and that
        on the estimate from the gold rows is ``(g + d diag(lam)) S^T``. The mean square of its
        columns is a quadratic in ``lam`` with Hessian ``(d^T d) * (S^T S)`` (Hadamard product),
        minimised exactly over ``[0, 1]^Q``, or over one common number.

        A coordinate counts only if the gold rows alone settle it with a variance: one that they
        fit exactly would decide for all, though that 0 says nothing of its error. The estimate
        for a group without an event is 0 in a linear model, and infinite in a logistic or a
        Poisson one. If they settle none of the coordinates, all count.
        """
        q = tot.psi.shape[1]
        g, d = tot.influences()
        slope = tot.jacobian(0.0)[:q, free]
        solver, _ = _split(slope, tot.covariance(0.0)[:q, :q])
        try:
            _, gold, _, _ = self._gauss_newton(
                tot.theta, 0.0, free, max_iter=25, tol=1e-9, alone=True
            )
        except _OUT_OF_DOMAIN:
            gold = tot
        own, _ = gold.influences()
        se, both, least = (
            torch.linalg.vector_norm(part @ solver.T, dim=0) for part in (g, g + d, own)
        )
        cov = gold.covariance(0.0)
        back, _ = _split(gold.jacobian(0.0)[:, free], cov)
        # An estimate that runs off to infinity keeps moving by a standard error or more per step.
        settled = (back @ gold.score(0.0)).abs() <= 0.1 * _errors(back, cov)
        settled &= least > 1e-9 * torch.maximum(se, both)
        known = se > 0
        known[_null_space(_balanced(slope)[0])[1]] = False
        if bool((known & settled).any()):
            known &= settled
        solver = solver[known] / se[known, None]
        metric = solver.T @ solver
        hess = (d.T @ d) * metric
        lin = (d * (g @ metric)).sum(0)
        curvature = float(hess.sum())
        common = min(1.0, max(0.0, -float(lin.sum()) / curvature)) if curvature > 0 else 0.0
        if not diagonal:
            return common
        # A component of the score that the gold rows fit exactly takes the common power.
        size = torch.maximum(*(torch.linalg.vector_norm(part, dim=0) for part in (g, d)))
        rounding = 1e-14 * (gold.jacobian(0.0).abs() @ gold.theta.abs())[:q]
        flat = torch.linalg.vector_norm(own, dim=0) <= 1e-9 * size + rounding
        flat |= torch.diagonal(metric) == 0
        lower, upper = (torch.full_like(lin, v).masked_fill(flat, common) for v in (0.0, 1.0))
        ridge = 1e-12 * torch.diagonal(hess).max().clamp_min(1e-300)
        return box_program(hess + ridge * torch.eye(q).to(hess), lin, lower, upper, lower)

    # -- solving --------------------------------------------------------------

    def _objective(self, theta: Tensor, lam: Lam, root: Tensor, alone: bool) -> float:
        """Squared length of ``root @ score``: infinite outside the domain of the score."""
        try:
            score = self._block_totals(theta, alone=alone).score(lam)
            value = float((root @ score).square().sum())
        except _OUT_OF_DOMAIN:
            return math.inf
        return value if math.isfinite(value) else math.inf

    def _gauss_newton(
        self,
        theta: Tensor,
        lam: Lam,
        free: Tensor,
        *,
        max_iter: int,
        tol: float,
        single_step: bool = False,
        alone: bool = False,
    ) -> tuple[Tensor, _BlockTotals, bool, int]:
        theta = theta.clone()
        tot = self._block_totals(theta, jacobian=True, alone=alone)
        converged = False
        it = 0
        if not bool(free.any()):
            return theta, tot, True, 0
        if single_step:  # the result rests on the derivative here, not only on the one it ends at
            self._check_identified(tot, lam, free)

        def gauss_newton_step(tot: _BlockTotals) -> tuple[Tensor, Tensor, Tensor]:
            """The step, the inverse of the standard errors of the parameters, and the matrix
            that turns a score into the step from it and what no step explains, in these."""
            cov = tot.covariance(lam)
            solver, rest = _split(tot.jacobian(lam)[:, free], cov)
            size = 1.0 / _errors(solver, cov)
            return -solver @ tot.score(lam), size, torch.cat([size[:, None] * solver, rest])

        for it in range(1, max_iter + 1):
            step, size, root = gauss_newton_step(tot)
            # With more equations than parameters the objective is not zero at the solution, and
            # its rounding errors hide what the last steps change.
            highest = float((root @ tot.score(lam)).square().sum()) * (1 + tol)
            moved = False
            for halvings in range(30):
                candidate = theta.clone()
                candidate[free] = theta[free] + 0.5**halvings * step
                moved = single_step or self._objective(candidate, lam, root, alone) <= highest
                if moved:
                    theta = candidate
                    tot = self._block_totals(candidate, jacobian=True, alone=alone)
                    break
            if single_step:  # converged if a second step would not move
                step, size, _ = gauss_newton_step(tot)
            # The full step counts, not the part of it that was taken: a step that the domain of
            # the score cuts short is no sign of a solution. It counts in standard errors, so that
            # the units of the parameters do not matter.
            scale = float((theta[free] * size).abs().max().clamp_min(1.0))
            converged = float((step * size).abs().max()) <= tol * scale
            if converged or single_step or not moved:
                break
        return theta, tot, converged, it

    def _free_mask(self, p: int, fixed: Sequence[int] | Tensor | None) -> Tensor:
        free = torch.ones(p, dtype=torch.bool, device=self.device)
        if fixed is not None:
            idx = to_tensor(fixed, device=self.device)
            if idx.dtype == torch.bool:
                if idx.numel() != p:
                    raise ValueError(f"boolean fixed mask must have {p} entries")
                free = ~idx
            else:
                free[idx.long()] = False
        return free

    @staticmethod
    def _check_identified(tot: _BlockTotals, lam: Lam, free: Tensor) -> None:
        """Raise if some change of the free coordinates leaves the score as it is."""
        rank, loose = _null_space(_balanced(tot.jacobian(lam)[:, free])[0])
        if bool(loose.any()):
            names = torch.nonzero(free).reshape(-1)[loose].tolist()
            raise ValueError(
                f"the rows do not identify the parameters {names} (positions in theta): the "
                f"derivative of the score has rank {int(rank)} of {len(loose)}. Hold some of them "
                "fixed, or add rows that tell them apart"
            )

    def _block_jacobians(
        self, theta: Tensor, batch: Batch, weights: Tensor, block: Tensor, kept: slice, q: int
    ) -> Tensor:
        """Jacobian ``[len(kept), Q, P]`` of the weighted score of ``batch``, summed over the rows
        of each of the ``kept`` blocks.

        The derivative of a product of the score with a variable per block, with respect to
        ``theta`` and then to that variable: one reverse pass per parameter, not per row.
        """
        size, p = kept.stop - kept.start, theta.numel()
        total = torch.zeros(size, q, p, dtype=_DTYPE, device=self.device)
        inside = ((block >= kept.start) & (block < kept.stop)).nonzero().squeeze(-1)
        for rows in inside.split(self.chunk_size) if len(inside) else ():
            with torch.enable_grad():
                th = theta.detach().clone().requires_grad_()
                dual = torch.zeros(size, q, dtype=_DTYPE, device=self.device, requires_grad=True)
                value = self._call(th, _take(batch, rows), len(rows)) * weights[rows, None]
                product = (value * dual[block[rows] - kept.start]).sum()
                (slope,) = torch.autograd.grad(product, th, create_graph=True, allow_unused=True)
            if slope is None or not slope.requires_grad:  # a score without theta
                continue
            for j in range(p):
                (part,) = torch.autograd.grad(slope[j], dual, retain_graph=True, allow_unused=True)
                if part is not None:
                    total[:, :, j] += part
        return total

    def _jackknife(
        self, theta: Tensor, tot: _BlockTotals, lams: Sequence[Lam], free: Tensor
    ) -> list[Tensor]:
        """Covariance of the estimate for each power-tuning parameter: the sum over the blocks
        of the squared change of the estimate when the block is left out, and what the errors of
        the external measurements add. The variance of a coordinate is infinite if nothing
        identifies it, or one block alone: no other row tells how that block errs.

        The estimates with and without a block are one Gauss-Newton step from ``theta``, each
        with the score and the Jacobian of its rows. Blocks without gold rows keep the Jacobian
        of all blocks: they are many, so one of them hardly changes it.
        """
        q, p = tot.psi.shape[1], len(free)
        columns = free.nonzero().squeeze(-1)
        fits = []
        for lam in lams:
            h, cov = tot.jacobian(lam)[:, columns], tot.covariance(lam)
            solver, _ = _split(h, cov)
            se = _errors(solver, cov)  # the unit of each parameter
            solver = solver / se[:, None]
            loose = _null_space(_balanced(h)[0])[1]
            fits.append((lam, h * se, se, solver, tot.score_without(lam) @ solver.T, loose))
        gold, has = self.gold_block.unique(), self._predicted
        place = torch.full((self.n_blocks,), len(gold), device=self.device)
        place[gold] = torch.arange(len(gold), device=self.device)
        eye = torch.eye(len(columns), dtype=_DTYPE, device=self.device)
        for kept in row_blocks(len(gold), q * p):
            k = gold[kept]
            psi, mg, mu = (
                self._block_jacobians(theta, batch, weights, place[block], kept, q)
                for batch, weights, block in (
                    (self.labeled, self.b, self.gold_block),
                    (self.labeled_pred, self.b[has], self.gold_block[has]),
                    (self.unlabeled_pred, self.a, self.unlabeled_block),
                )
            )
            for lam, h, se, solver, step, loose in fits:
                without = tot.jacobian(lam, (k, psi, mg, mu))[:, :, columns] * se
                slope = eye + solver @ (without - h)
                inverse = torch.linalg.inv_ex(slope).inverse
                alone = ~(inverse.abs() < 1 / _RANK_TOL).all((1, 2))
                if bool(alone.any()):  # without this block, nothing identifies some direction
                    inverse[alone] = torch.linalg.pinv(slope[alone], rtol=_RANK_TOL)
                    loose |= _null_space(slope[alone])[1].any(0)
                step[k] = (inverse @ step[k].unsqueeze(-1)).squeeze(-1)
        out = []
        for lam, _, se, solver, step, loose in fits:
            change, errors = step - solver @ tot.score(lam), solver[:, q:]
            part = (change.T @ change + errors @ errors.T) * torch.outer(se, se)
            part[loose, :] = part[:, loose] = math.nan
            part[loose, loose] = math.inf
            cov = torch.zeros(p, p, dtype=_DTYPE, device=self.device)
            cov[columns[:, None], columns] = part
            out.append(cov)
        return out

    @learns
    def fit(
        self,
        theta0: ArrayLike,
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

        Raises:
            ValueError: if the rows do not identify every free coordinate (the derivative of
                the score is rank deficient). The message names the coordinates.
        """
        theta = to_f64(theta0).to(self.device).reshape(-1).clone()
        free = self._free_mask(theta.numel(), fixed)
        single = method == "one_step"
        if method not in ("solve", "one_step"):
            raise ValueError(f"method must be 'solve' or 'one_step', got {method!r}")
        lam: Lam
        if isinstance(self.lam_spec, str):
            diag = self.lam_spec == "auto_diag"
            if single:
                lam = self._tuned_lambda(self._block_totals(theta, jacobian=True), free, diag)
            else:
                theta1, tot1, _, _ = self._gauss_newton(
                    theta, 1.0, free, max_iter=max_iter, tol=tol
                )
                lam = self._tuned_lambda(tot1, free, diag)
                theta = theta1
        elif isinstance(self.lam_spec, Tensor):
            lam = self.lam_spec
        else:
            lam = float(self.lam_spec)
        theta, tot, converged, n_iter = self._gauss_newton(
            theta, lam, free, max_iter=max_iter, tol=tol, single_step=single
        )
        self._check_identified(tot, lam, free)
        u = tot.score(lam)
        cov, cov_gold = self._jackknife(theta, tot, [lam, 0.0], free)
        _, rest = _split(tot.jacobian(lam)[:, free], tot.covariance(lam))
        balance, balance_pvalue = tot.balance()
        return PPIEstimate(
            theta=theta,
            cov=cov,
            se=torch.diagonal(cov).sqrt(),
            cov_gold=cov_gold,
            lam=lam,
            score_norm=float(torch.linalg.vector_norm(u)),
            statistic=float((rest @ u).square().sum()),
            converged=converged,
            n_iter=n_iter,
            n_blocks=self.n_blocks,
            method=method,
            n_eff=(_effective_rows(self.b), _effective_rows(self.a)),
            balance=balance,
            balance_pvalue=balance_pvalue,
        )

    # -- testing and regions -------------------------------------------------

    def _counts(self, n_boot: int, generator: torch.Generator) -> Tensor:
        """How often each resample draws each block, ``[n_boot, K]``: the same on every device."""
        k = self.n_blocks
        if k > _MAX_BOOTSTRAP_BLOCKS:
            raise ValueError(
                f"block bootstrap over {k} blocks is too large; pass coarser blocks "
                "or use critical='chi2'"
            )
        counts = torch.zeros(n_boot, k, dtype=_DTYPE)
        for b in row_blocks(n_boot, k):
            drawn = torch.randint(k, counts[b].shape, generator=generator)
            counts[b].scatter_add_(1, drawn, torch.ones_like(counts[b]))
        return counts.to(self.device)

    def _statistic(self, u: Tensor, cov: Tensor, h: Tensor, nuis: Sequence[int]) -> Tensor:
        """``T`` of the scores ``u`` ``[B, Q + R]`` of covariances ``cov``: their squared length
        in standard errors, without what a change of the nuisances explains.

        External measurements make more equations than parameters. What no parameter explains is
        then a misfit of the model, which is no evidence against one ``theta``: it is left out.
        """
        stat = _unexplained(u, cov, h[:, list(nuis)])
        if self.external:
            stat = stat - _unexplained(u, cov, h)
        return torch.where(stat.isnan(), math.inf, stat.clamp_min(0.0))

    def _dof(self, tot: _BlockTotals, p: int, nuis: Sequence[int]) -> int:
        return (p if self.external else tot.psi.shape[1]) - len(nuis)

    def _resampled_statistic(
        self, tot: _BlockTotals, lam: Lam, counts: Tensor, noise: Tensor, nuis: Sequence[int]
    ) -> tuple[Tensor, Tensor]:
        """Exact block-bootstrap score of the rows and studentized statistic.

        For count rows ``[B, K]`` and draws ``[B, R]`` of the errors of the external
        measurements. Returns ``(U* [B, Q], T* [B])`` with ``T*`` centred at the sample.
        """
        q = tot.psi.shape[1]
        e = tot.psi - lam * tot.mg  # [K, Q]
        n_b = counts @ tot.n  # [B]
        n_pred_b = counts @ tot.n_pred
        bign_b = counts @ tot.big_n
        e_b = counts @ e  # [B, Q]
        mu_b = counts @ tot.mu
        safe_n = torch.where(n_b > 0, n_b, torch.ones_like(n_b))
        safe_bign = torch.where(bign_b > 0, bign_b, torch.ones_like(bign_b))
        share = (n_pred_b / safe_n)[:, None]
        r_bar = e_b / safe_n[:, None]
        m_bar = mu_b / safe_bign[:, None]
        u_b = r_bar + lam * share * m_bar
        # IF_bk = Gamma_b Z_k with Z_k = [E_k, A_k, n_k, n_pred_k, N_k].
        z = torch.cat([e, tot.mu, torch.stack([tot.n, tot.n_pred, tot.big_n], 1)], dim=1)  # [K, d]
        d = z.shape[1]
        m2 = (counts @ (z[:, :, None] * z[:, None, :]).reshape(z.shape[0], -1)).reshape(-1, d, d)
        eye = torch.eye(q, dtype=_DTYPE, device=z.device)
        bsz = counts.shape[0]
        gamma = torch.cat(
            [
                eye.expand(bsz, q, q) / safe_n[:, None, None],
                lam * eye.expand(bsz, q, q) * (share / safe_bign[:, None]).unsqueeze(-1),
                (-(r_bar + lam * share * m_bar) / safe_n[:, None]).unsqueeze(-1),
                (lam * m_bar / safe_n[:, None]).unsqueeze(-1),
                (-lam * share * m_bar / safe_bign[:, None]).unsqueeze(-1),
            ],
            dim=2,
        )  # [B, Q, d]
        k_eff = counts.shape[1]
        sigma = gamma @ m2 @ gamma.transpose(1, 2) * (k_eff / max(k_eff - 1, 1))
        delta = torch.cat([u_b - tot.score(lam)[:q], noise], dim=1)
        stat = self._statistic(delta, tot.covariance(lam, sigma), tot.jacobian(lam), nuis)
        bad = (n_b <= 0) | (bign_b <= 0)
        stat = torch.where(bad, torch.full_like(stat, math.inf), stat)
        return u_b, stat

    @learns
    def test(
        self,
        theta: ArrayLike,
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

        Returns ``(statistic, critical_value, pvalue, theta_profiled)``. As :meth:`fit`, it
        raises an error if the rows do not identify the nuisance coordinates at ``theta``. The
        others may be unidentified: the test keeps its level.

        Args:
            theta: Parameters under the null hypothesis, ``[P]``.
            lam: Weight of the predictions, a number or one per component, such as the ``lam``
                of a :class:`PPIEstimate`.
            nuisance: Coordinates of ``theta`` that are not under test.
            critical: ``"block_bootstrap"``, or ``"chi2"`` for many blocks.
            alpha: Level of the test.
            n_boot: Number of bootstrap draws.
            seed: Seed of the bootstrap.
            max_iter: Gauss-Newton iterations for the nuisance coordinates.
            tol: Relative step tolerance of these.
        """
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        theta = to_f64(theta).to(self.device).reshape(-1).clone()
        p = theta.numel()
        nuis = tuple(int(i) for i in (nuisance or ()))
        fixed = torch.ones(p, dtype=torch.bool, device=self.device)
        if nuis:
            fixed[list(nuis)] = False
        theta, tot, _, _ = self._gauss_newton(theta, lam, ~fixed, max_iter=max_iter, tol=tol)
        if nuis:
            self._check_identified(tot, lam, ~fixed)
        dof = self._dof(tot, p, nuis)
        if dof < 1:
            raise ValueError(f"no degrees of freedom left with {len(nuis)} nuisances")
        u, cov = tot.score(lam)[None], tot.covariance(lam)[None]
        stat = float(self._statistic(u, cov, tot.jacobian(lam), nuis)[0])
        if critical == "chi2":
            crit, pval = float(chdtri(dof, alpha)), float(chdtrc(dof, stat))
        elif critical == "block_bootstrap":
            if n_boot < 1:
                raise ValueError("n_boot must be >= 1")
            generator = torch.Generator().manual_seed(int(seed))
            counts = self._counts(n_boot, generator)
            noise = torch.randn(n_boot, len(tot.external), generator=generator, dtype=_DTYPE)
            _, boot = self._resampled_statistic(tot, lam, counts, noise.to(self.device), nuis)
            boot_sorted = torch.sort(boot).values
            crit = float(boot_sorted[min(n_boot, rank(n_boot, alpha)) - 1])
            pval = (1 + int((boot >= stat).sum())) / (n_boot + 1)
        else:
            raise ValueError(f"critical must be 'chi2' or 'block_bootstrap', got {critical!r}")
        return stat, crit, pval, theta

    @learns
    def region(
        self,
        estimate: PPIEstimate,
        grid: ArrayLike,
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

        Args:
            estimate: What :meth:`fit` returned.
            grid: Values of the interest coordinates to test, one row each.
            interest: These coordinates, as indices into ``theta``.
            alpha: One minus the confidence level.
            critical: ``"block_bootstrap"``, or ``"chi2"`` for many blocks.
            n_boot: Number of bootstrap draws.
            seed: Seed of the bootstrap.
            max_iter: Gauss-Newton iterations for the nuisance coordinates.
            tol: Relative step tolerance of these.
        """
        interest_t = tuple(int(i) for i in interest)
        grid = to_f64(grid).to(self.device)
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
            dof=self._dof(self._block_totals(estimate.theta), p, nuis),
            alpha=float(alpha),
            critical_method=critical,
            lam=estimate.lam,
        )


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------


def _ppi(
    lam: Lam, psi: Tensor, mg: Tensor, mu: Tensor, n: Tensor, n_pred: Tensor, big_n: Tensor
) -> Tensor:
    """The score, or its Jacobian, from the sums over the rows and those of their weights."""
    return (psi - lam * mg) / n + lam * (n_pred / n) * mu / big_n


def _ratio(cov: Tensor, cov_gold: Tensor) -> Tensor:
    """Ratios of the variances of two covariances: 1 where both are 0, or both infinite."""
    a, b = (torch.diagonal(c).clamp_min(0) for c in (cov, cov_gold))
    return torch.where(a == b, 1.0, a / b)


def _block_covariance(influence: Tensor) -> Tensor:
    """Covariance ``[Q, Q]`` of a sum from the contributions of its blocks ``[K, Q]``."""
    k = influence.shape[0]
    return influence.T @ influence * (k / max(k - 1, 1))


def _balanced(h: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """A Jacobian ``[M, P]`` with first its rows and then its columns scaled to unit length, so
    that the units of the scores and of the parameters do not matter, and what they were divided
    by, ``[M, 1]`` and ``[1, P]``: 1 for a row or a column of zeros."""
    scales = []
    for dim in (1, 0):
        length = torch.linalg.vector_norm(h, dim=dim, keepdim=True)
        scales.append(torch.where(length > 0, length, 1.0))
        h = h / scales[-1]
    return h, scales[0], scales[1]


def _split(h: Tensor, cov: Tensor) -> tuple[Tensor, Tensor]:
    """Generalized least squares for scores ``u`` ``[M]`` of covariance ``cov`` ``[..., M, M]``
    whose Jacobian is ``h`` ``[M, P]``.

    Returns ``solver`` ``[..., P, M]`` and ``rest`` ``[..., M - rank, M]``: ``-solver @ u`` is the
    change of the parameters that brings the score nearest to zero, and ``rest @ u`` is what no
    change explains, in independent standard errors.

    The unweighted solution is corrected by its covariance with the rest. Nothing is divided by
    the variance of a component, which is zero where one row fixes a parameter and fits exactly.
    """
    balanced, row, column = _balanced(h)
    left, sv, right = torch.linalg.svd(balanced, full_matrices=False)
    rank = int((sv > _RANK_TOL * sv[:1]).sum())
    left, inverse = left[:, :rank], right[:rank].mT / sv[:rank] / column.mT
    # As many equations as the rank fix the parameters. Each of the others is compared with what
    # these predict for it: a mixture of all would lose the digits of equations in small units.
    first = torch.linalg.lu(left).P[:, :rank].argmax(0)
    spare = torch.ones(len(h), dtype=torch.bool, device=h.device)
    spare[first] = False
    rest = torch.eye(len(h), dtype=h.dtype, device=h.device)[spare]
    rest[:, first] = -left[spare] @ torch.linalg.inv(left[first])
    solver, rest = inverse @ left.mT / row.mT, rest / row.mT
    root, info = torch.linalg.cholesky_ex(rest @ cov @ rest.mT)
    root = torch.where(info[..., None, None] == 0, root, math.nan)
    rest = torch.linalg.solve_triangular(root, rest, upper=False)
    return solver - solver @ cov @ rest.mT @ rest, rest


def _errors(solver: Tensor, cov: Tensor) -> Tensor:
    """Standard errors ``[P]`` of the parameters, with 1 for one that no score depends on."""
    se = torch.diagonal(solver @ cov @ solver.T).sqrt()
    return torch.where(se > 0, se, 1.0)


def _unexplained(u: Tensor, cov: Tensor, h: Tensor) -> Tensor:
    """Squared length ``[B]``, in standard errors, of the part of the scores ``u`` ``[B, M]`` that
    no change of the parameters of ``h`` ``[M, P]`` explains."""
    _, rest = _split(h, cov)
    return (rest @ u.unsqueeze(-1)).square().sum((-2, -1))


def _jacobian(values: Tensor, theta: Tensor) -> Tensor:
    """``d values / d theta`` ``[Q, P]``, with zeros where a value does not depend on theta."""
    out = torch.zeros(values.numel(), theta.numel(), dtype=_DTYPE, device=theta.device)
    for q in range(len(out)):
        (g,) = torch.autograd.grad(
            values[q], theta, retain_graph=q + 1 < len(out), allow_unused=True
        )
        if g is not None:
            out[q] = g
    return out


def _effective_rows(weights: Tensor) -> float:
    return float(weights.sum() ** 2 / weights.square().sum())


def _null_space(h: Tensor) -> tuple[Tensor, Tensor]:
    """Rank ``[...]`` of matrices ``[..., M, P]``, and whether each column has a part in the null
    space ``[..., P]``."""
    _, sv, right = torch.linalg.svd(h, full_matrices=True)
    null = pad(sv <= _RANK_TOL * sv[..., :1], (0, h.shape[-1] - sv.shape[-1]), value=True)
    size = torch.linalg.vector_norm(right * null.unsqueeze(-1), dim=-2)
    return (~null).sum(-1), size > _RANK_TOL


# ---------------------------------------------------------------------------
# Cross-fitting helpers
# ---------------------------------------------------------------------------


def block_folds(
    blocks: ArrayLike, n_folds: int, *, seed: int = 0, weights: ArrayLike | None = None
) -> Tensor:
    """Assign whole blocks to ``n_folds`` folds, balancing total size (or weight).

    Blocks are shuffled with ``seed`` and then placed greedily, largest first, into
    the currently lightest fold.  Returns a fold index per row.

    Args:
        blocks: Block label of each row, ``[n]``: rows that depend on each other share one.
        n_folds: Number of folds, at most the number of blocks.
        seed: Seed of the shuffle.
        weights: Size of each row, for folds of equal weight instead of equal counts.

    Examples:
        >>> import torch
        >>> from torchregress.inference import block_folds
        >>> blocks = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        >>> folds = block_folds(blocks, 2)
        >>> bool((folds[::2] == folds[1::2]).all())  # a block never splits
        True
    """
    blocks = to_tensor(blocks).reshape(-1)
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    uniq, inverse = torch.unique(blocks, return_inverse=True)
    if uniq.numel() < n_folds:
        raise ValueError(f"{uniq.numel()} blocks cannot fill {n_folds} folds")
    w = torch.ones(blocks.numel(), dtype=_DTYPE) if weights is None else to_f64(weights).reshape(-1)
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


__all__ = [
    "EstimatingEquationPPI",
    "PPIEstimate",
    "PPIRegion",
    "block_folds",
]
