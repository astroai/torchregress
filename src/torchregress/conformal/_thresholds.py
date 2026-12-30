r"""From the scores of calibration rows to the thresholds of new rows (private).

Every conformal predictor, scalar or joint, keeps its calibration scores in a
:class:`Calibration`. Groups, covariate-shift weights and local weights change which rows
count, and by how much, in one weighted quantile (Tibshirani et al. 2019).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from numpy.typing import ArrayLike
from torch import Tensor

from ..utils.numerics import row_blocks, to_tensor, traced, work_dtype

__all__ = ["Calibration", "finite_sample_quantile", "rank", "rows_needed"]

# Relative tolerance of a rank: (n + 1)(1 - alpha) = 18 must not round up to 19.
_ROUND_OFF = 1e-12
_ROUND_OFF_32 = 1e-6  # of a cumulative weight, on devices without float64


def rank(n: int, alpha: float) -> int:
    r""":math:`\lceil (n + 1)(1 - \alpha) \rceil`, the rank of the threshold among ``n`` scores."""
    return math.ceil((n + 1) * (1.0 - alpha) * (1.0 - _ROUND_OFF))


def rows_needed(alpha: float) -> int:
    """Fewest calibration rows with a finite threshold at ``alpha``."""
    n = max(1, int((1.0 - alpha) / alpha) - 2)
    while rank(n, alpha) > n:
        n += 1
    return n


def finite_sample_quantile(
    scores: ArrayLike,
    alpha: float,
    *,
    weights: ArrayLike | None = None,
    test_weights: ArrayLike | None = None,
) -> Tensor:
    r"""The threshold of split conformal prediction, for a score of your own.

    With scores :math:`s_1, \dots, s_n` of held-out rows, it is the smallest :math:`t` with

    .. math::
        \sum_{i : s_i \le t} w_i \;\ge\; (1 - \alpha) \Bigl(\sum_{i=1}^n w_i + w_{n+1}\Bigr),

    or :math:`+\infty` when no :math:`t` reaches that mass (too few rows for
    :math:`\alpha`). Without weights it is the
    :math:`\lceil (n + 1)(1 - \alpha) \rceil`-th smallest score, and the score of a new
    exchangeable row is at most :math:`t` with probability at least :math:`1 - \alpha`. The same
    holds under covariate shift when the weights are the density ratio of the new inputs to the
    calibration inputs.

    Args:
        scores: ``[n]``, or ``[n, ...]`` for one threshold per column.
        alpha: Miscoverage rate.
        weights: ``[n]`` finite, non-negative weights of the rows, on any scale.
        test_weights: The weight :math:`w_{n+1}` of a new row, on the scale of ``weights``, with
            which it is needed (1 without them), or ``[m]`` for one threshold per new row.

    Returns:
        ``[...]``, or ``[m, ...]`` with ``test_weights [m]``.

    Example:
        >>> import torch
        >>> from torchregress.conformal import finite_sample_quantile
        >>> scores = torch.arange(1.0, 20.0)  # 19 rows: rank ceil(20 * 0.9) = 18
        >>> finite_sample_quantile(scores, alpha=0.1)
        tensor(18.)
        >>> finite_sample_quantile(scores, alpha=0.1, test_weights=torch.tensor([0.0, 1.0, 5.0]))
        tensor([18., 18., inf])

    References:
        Vovk, Gammerman & Shafer (2005). Algorithmic Learning in a Random World. Springer.

        Tibshirani, Barber, Candès & Ramdas (2019). Conformal Prediction Under Covariate
        Shift. *NeurIPS*. https://arxiv.org/abs/1904.06019
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    scores = to_tensor(scores)
    if not scores.dim():
        raise ValueError("scores need one entry per row, got a scalar")
    if not scores.is_floating_point():
        scores = scores.to(torch.get_default_dtype())
    cal = Calibration(scores, (alpha,), "finite_sample_quantile", weights=weights)
    own = None if test_weights is None else to_tensor(test_weights)
    m = 1 if own is None else own.numel()
    out = cal.at(m, test_weights=own)[:, 0].reshape((m,) + scores.shape[1:])
    return out if own is not None and own.dim() else out[0]


def _order_statistics(scores: Tensor, alphas: Sequence[float]) -> Tensor:
    """Unweighted thresholds ``[L, K]`` of ``scores [n, K]``."""
    n = scores.shape[0]
    ranks = [min(rank(n, a), n + 1) - 1 for a in alphas]
    ordered = scores.sort(0).values
    return torch.cat([ordered, torch.full_like(ordered[:1], math.inf)])[ranks]


def _weighted(scores: Tensor, alphas: Sequence[float], weights: Tensor, own: Tensor) -> Tensor:
    """Thresholds ``[m, L, K]`` of ``m`` new rows with weights ``own [m]``; the calibration rows
    have weights ``[n]``, or ``[m, n]`` when they depend on the new row."""
    slack = _ROUND_OFF if own.dtype == torch.float64 else _ROUND_OFF_32
    share = own.new_tensor([1.0 - a for a in alphas]) * (1.0 - slack)
    mass = weights.sum(-1) + own
    need = torch.where(mass > 0, mass, math.inf).unsqueeze(-1) * share  # [m, L]
    columns = []
    for column in scores.unbind(-1):
        order = column.argsort()
        padded = torch.cat([column[order], column.new_full((1,), math.inf)])
        reached = weights[..., order].cumsum(-1)
        columns.append(padded[torch.searchsorted(reached, need)])
    return torch.stack(columns, dim=-1)


def _bandwidth(n: int, p: int, alpha: float) -> float:
    r"""Scott's rule :math:`n^{-1 / (p + 4)}` for the kernel width :math:`h`, or, where that is
    wider, the one that leaves :math:`10 / \alpha` effective rows of ``n`` around a new row, for
    ``p`` features that are independent standard normal variables.

    With the weights :math:`\mathcal N(x_i; c, h^2)` around a typical centre,
    :math:`\|c\|^2 = p (1 + h^2)`, the effective number of rows (Kish) is

    .. math::
        n \left(\frac{h^2 (2 + h^2)}{(1 + h^2)^2}\right)^{p / 2} e^{-p / (2 + h^2)} .

    Dependent features leave more rows. A width that depends on the values of the features would
    cost the exact coverage.
    """
    goal = math.log(min(10.0 / (alpha * n), 0.95)) / p
    low, high = 1e-9, 1e9  # of h^2
    for _ in range(60):
        h2 = math.sqrt(low * high)
        log_share = 0.5 * math.log(h2 * (2.0 + h2)) - math.log1p(h2) - 1.0 / (2.0 + h2)
        low, high = (h2, high) if log_share < goal else (low, h2)
    return max(n ** (-1.0 / (p + 4)), math.sqrt(high))


class _LocalWeights:
    r"""Random weights that favour the calibration rows near a new row (Hore & Barber 2025).

    A centre :math:`\tilde x \sim \mathcal N(x, h^2 D^2)` is drawn next to the features ``x`` of
    the new row, and row :math:`i` gets the weight :math:`\mathcal N(x_i; \tilde x, h^2 D^2)`:
    given the centre and the set of the ``n + 1`` rows, these are the odds that row :math:`i` is
    the new one, so the weighted quantile keeps its exact coverage. The scales :math:`D` are the
    standard deviations of the features over the same ``n + 1`` rows. ``size`` is the number of
    rows that a new row is compared with, the smallest group.
    """

    def __init__(
        self, x: Tensor, bandwidth: float | None, n: int, who: str, *, size: int, alpha: float
    ) -> None:
        x = self._features(x, n, who)
        if bandwidth is None:
            bandwidth = _bandwidth(size, x.shape[1], alpha)
        elif not bandwidth > 0:
            raise ValueError(f"{who}: bandwidth must be positive, got {bandwidth}")
        self.bandwidth = float(bandwidth)
        self.mean = x.mean(0)
        self.x = x - self.mean

    @staticmethod
    def _features(x: Any, n: int, who: str) -> Tensor:
        x = to_tensor(x)
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        if x.dim() != 2 or x.shape[0] != n:
            raise ValueError(f"{who}: x must be [{n}] or [{n}, p], got {tuple(x.shape)}")
        return x.detach().to(work_dtype(x.device))

    def near(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Weights of the calibration rows ``[m, n]`` and of the new rows themselves ``[m]``."""
        n = self.x.shape[0]
        z = x.to(self.mean) - self.mean
        variance = (self.x.square().sum(0) + z.square() * n / (n + 1)) / (n + 1)
        rate = torch.where(variance > 0, 0.5 / (self.bandwidth**2 * variance), 0.0)
        step = self.bandwidth * variance.sqrt() * torch.randn_like(z)
        centre = z + step
        distance = rate @ self.x.square().mT - 2.0 * (rate * centre) @ self.x.mT
        distance = distance + (rate * centre.square()).sum(-1, keepdim=True)
        own = (rate * step.square()).sum(-1)
        nearest = torch.minimum(distance.amin(-1), own)
        return (nearest.unsqueeze(-1) - distance).exp(), (nearest - own).exp()


class Calibration:
    """Scores of the calibration rows, and the thresholds they give to new rows.

    ``scores [n, ...]`` count ``K`` columns, each with a threshold of its own, at every level of
    ``alphas``. ``table [G, L, K]`` holds the thresholds of a row of mean weight, one per group
    (``G = 1`` without groups).
    """

    def __init__(
        self,
        scores: Tensor,
        alphas: Sequence[float],
        who: str,
        *,
        groups: Any = None,
        weights: Any = None,
        x: Any = None,
        bandwidth: float | None = None,
    ) -> None:
        n = scores.shape[0]
        if not n:
            raise ValueError(f"{who}: no calibration rows")
        self.scores = scores.detach().reshape(n, -1)
        self.alphas = tuple(alphas)
        self.who = who
        self.weights = None if weights is None else self._weights(weights, n, "weights")
        self.group_ids: Tensor | None = None
        self.group: Tensor | None = None
        if groups is not None:
            self.group_ids, self.group = torch.unique(self._groups(groups, n), return_inverse=True)
        if bandwidth is not None and x is None:
            raise ValueError(f"{who}: bandwidth= is for local weights: pass x= too")
        self.local = None
        if x is not None:
            size = n if self.group is None else int(self.group.bincount().min())
            self.local = _LocalWeights(x, bandwidth, n, who, size=size, alpha=min(self.alphas))
        table = []
        for rows in self._members():
            s = self.scores[rows]
            if self.weights is None:
                table.append(_order_statistics(s, self.alphas))
                continue
            w = self.weights[rows]
            if not float(w.sum()) > 0:
                raise ValueError(f"{who}: the weights of the calibration rows sum to zero")
            table.append(_weighted(s, self.alphas, w, w.mean().unsqueeze(0))[0])
        self.table = torch.stack(table)

    def _members(self) -> list[Any]:
        """The calibration rows of each group."""
        if self.group_ids is None:
            return [slice(None)]
        return [self.group == g for g in range(len(self.group_ids))]

    def _weights(self, weights: Any, n: int, name: str) -> Tensor:
        w = to_tensor(weights)
        if name == "test_weights" and not w.dim():  # one number for all rows
            w = w.expand(n)
        if w.numel() != n:
            raise ValueError(f"{self.who}: {name} must be [{n}], got {tuple(w.shape)}")
        w = w.detach().reshape(-1).to(self.scores.device).to(work_dtype(self.scores.device))
        fine = w >= 0  # false for NaN
        if name == "weights":  # an infinite one hides all other rows; a new row gets all values
            fine = fine & (w < math.inf)
        if not traced() and not bool(fine.all()):
            kind = "finite, non-negative" if name == "weights" else "non-negative"
            raise ValueError(f"{self.who}: {name} must be {kind} numbers")
        return w

    def _groups(self, groups: Any, n: int) -> Tensor:
        g = to_tensor(groups, device=self.scores.device)
        if g.numel() != n or g.is_floating_point():
            raise ValueError(
                f"{self.who}: groups must be [{n}] integers, got {tuple(g.shape)} of {g.dtype}"
            )
        return g.reshape(-1).long()

    def require_bounded(self) -> None:
        """Raise when a threshold is infinite, so that every set would be unbounded."""
        bad = ~torch.isfinite(self.table).flatten(1).all(1)
        if not bool(bad.any()):
            return
        alpha = min(self.alphas)
        some = "" if self.group_ids is None else f" in group(s) {self.group_ids[bad].tolist()}"
        need = f"it needs at least {rows_needed(alpha)}{' per group' if some else ''}"
        if self.weights is not None:
            need = "or their weights leave too little mass below the new row"
        outside = int(torch.isinf(self.scores).any(1).sum())
        if outside:
            need += f"; {outside} targets lie outside the support of their prediction"
        raise ValueError(
            f"{self.who}: too few calibration rows{some} for alpha={alpha} ({need}), so the "
            "prediction sets would be unbounded; raise alpha or calibrate on more rows"
        )

    def at(self, n: int, *, groups: Any = None, test_weights: Any = None, x: Any = None) -> Tensor:
        """Thresholds ``[n, L, K]`` of ``n`` new rows."""
        for name, given, fitted in (("groups", groups, self.group_ids), ("x", x, self.local)):
            if (given is None) != (fitted is None):
                raise ValueError(f"{self.who}: pass {name}= to fit and to the call, or to neither")
        if self.weights is not None and test_weights is None:
            raise ValueError(
                f"{self.who}: weights= in the fit needs test_weights=, the weights of the new rows"
            )
        index = None if groups is None else self._index(groups, n)
        if test_weights is None and self.local is None:
            return self.table.expand(n, -1, -1) if index is None else self.table[index]
        own = self._weights(1.0 if test_weights is None else test_weights, n, "test_weights")
        if self.local is not None:
            x = self.local._features(x, n, self.who).to(self.scores.device)
        if index is None and self.local is None:
            weights = torch.ones_like(self.scores[:, 0], dtype=own.dtype)
            weights = weights if self.weights is None else self.weights
            return _weighted(self.scores, self.alphas, weights, own)
        out = self.scores.new_empty((n,) + self.table.shape[1:])
        for g, rows in enumerate(self._members()):
            new = torch.arange(n, device=out.device) if index is None else (index == g).nonzero()
            for block in row_blocks(new.numel(), len(self.scores)):
                part = new.reshape(-1)[block]
                near = own.new_ones(self.scores.shape[0])
                weight = own[part]
                if self.local is not None:
                    near, itself = (t.to(own) for t in self.local.near(x[part]))
                    weight = weight * itself
                if self.weights is not None:
                    near = near * self.weights
                out[part] = _weighted(self.scores[rows], self.alphas, near[..., rows], weight)
        return out

    def spread(self) -> Tensor:
        """Distance ``[G, K]`` between two quantiles of the scores, one on each side of the
        threshold (of all, where these are equal), in double precision on the CPU."""
        alpha, out = self.alphas[0], []
        for rows in self._members():
            s = self.scores[rows]
            s = s[torch.isfinite(s).all(-1)].cpu().double().sort(0).values
            low, high = (s[int(p * len(s))] for p in (0.5 - 0.5 * alpha, 1.0 - 0.5 * alpha))
            out.append(torch.where(high > low, high - low, s[-1] - s[0]))
        width = torch.stack(out)
        if not bool((width > 0).all()):
            raise ValueError(f"{self.who}: the calibration rows all have the same score")
        return width

    def position(self, groups: Any, n: int) -> Tensor:
        """Position ``[n]`` of the group of each new row in ``table``."""
        if groups is None:
            return torch.zeros(n, dtype=torch.long)
        return self._index(groups, n).cpu()

    def _index(self, groups: Any, n: int) -> Tensor:
        """Position of the group of each new row among ``group_ids``."""
        assert self.group_ids is not None
        g = self._groups(groups, n)
        index = torch.searchsorted(self.group_ids, g).clamp(max=len(self.group_ids) - 1)
        if not traced():
            unseen = g[self.group_ids[index] != g].unique().tolist()
            if unseen:
                raise ValueError(f"{self.who}: group(s) {unseen} had no calibration rows")
        return index
