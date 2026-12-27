r"""Confidence sets with the right coverage at every value of the parameter.

A test statistic :math:`\lambda(\theta; x)` is large when the data :math:`x` speak against
:math:`\theta`, for example minus a log-likelihood ratio. The Neyman construction collects the
parameters that are not rejected,

.. math::

    R(x) = \{\theta : \lambda(\theta; x) \le C(\theta)\}, \qquad
    C(\theta) = \text{the } 1 - \alpha \text{ quantile of } \lambda(\theta; X),
    \; X \sim p(x \mid \theta),

and holds the truth with probability :math:`1 - \alpha` whatever its value. Theory gives
:math:`C` only for regular problems with much data (Wilks: half a :math:`\chi^2` quantile). In
general it is learned: draw pairs :math:`(\theta_i, x_i)`, compute :math:`\lambda(\theta_i; x_i)`
and regress its :math:`1 - \alpha` quantile on :math:`\theta_i` (likelihood-free frequentist
inference, LF2I). The distribution of the :math:`\theta_i` does not enter the sets; it only
decides where :math:`C` is well estimated.

A single threshold, as in split conformal prediction, covers :math:`1 - \alpha` on average over
that distribution, and too little at some values of :math:`\theta`. Check the learned one with
:func:`torchregress.metrics.conditional_coverage` on pairs that were not used in the fit.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Self

import torch
import torch.nn.functional as F
from numpy.typing import ArrayLike
from scipy.special import bdtr
from torch import Tensor, nn

from .._parameters import Shown
from .._rows import not_fitted
from ..conformal._thresholds import rank
from ..joint._common import train
from ..models._residual import ResidualNetwork
from ..utils.numerics import (
    as_float,
    full_precision,
    inverse_softplus,
    learns,
    nearest_rows,
    pinball,
    read,
    row_blocks,
    seeded,
    to_f64,
    units_of,
)
from ..utils.validation import alpha_levels


class _QuantileNetwork(nn.Module):
    """Quantiles of a standardised statistic: the lowest one plus positive steps."""

    def __init__(self, n_params: int, hidden_dim: int, n_blocks: int, start: Tensor) -> None:
        super().__init__()
        self.net = ResidualNetwork(n_params, len(start), hidden_dim, n_blocks, normalize=False)
        nn.init.zeros_(self.net.last.weight)
        nn.init.zeros_(self.net.last.bias)
        # Starts at the same quantiles for every theta and learns how they change.
        steps = inverse_softplus(start.diff().clamp_min(1e-3))
        self.offset = nn.Parameter(torch.cat([start[:1], steps]))

    def forward(self, z: Tensor) -> Tensor:
        raw = self.net(z) + self.offset
        return torch.cat([raw[:, :1], F.softplus(raw[:, 1:])], dim=1).cumsum(1)


class CriticalValueRegressor(Shown):
    r"""Critical value :math:`C(\theta)` of a test statistic, learned from simulated pairs.

    Args:
        alpha: Miscoverage, or a sequence of them; the critical values of several levels never
            cross.
        method: ``"mlp"`` for quantile regression with a residual network, or ``"knn"`` for the
            order statistic of the nearest calibration parameters, which needs no training and
            is noisier.
        hidden_dim, n_blocks: Width of the network, and its number of blocks.
        max_epochs, patience, batch_size, lr, val_fraction: Training of the network by AdamW,
            stopped when the pinball loss of the held-out share ``val_fraction`` has not
            improved for ``patience`` epochs.
        n_neighbors: Number of neighbours :math:`k` for ``"knn"``. The default grows as
            :math:`n^{4 / (4 + P)}`, the best rate for a smooth quantile, and leaves about ten
            neighbours above the highest one.
        statistic_fn: For ``"knn"``: ``statistic_fn(theta [M, 1, P], x [M, ...]) -> [M, 1]``.
            The data of the neighbours are then scored at the parameter asked for, instead of
            their own. The critical value of a discrete statistic (counts) jumps with
            :math:`\theta`, and only this version follows it.
        confidence: For ``"knn"``: take an upper confidence bound of the quantile at this level
            instead of the order statistic :math:`\lceil (k + 1)(1 - \alpha) \rceil`, whose
            coverage is right on average over calibration sets. The sets become a little larger.
        seed: Seed of the network and its training.

    The fitted object maps parameters ``[..., P]`` (or ``[...]`` for one parameter) to critical
    values ``[...]``, with a last axis for the levels if ``alpha`` is a sequence.

    Example:
        >>> import torch
        >>> from torchregress.inference import CriticalValueRegressor
        >>> _ = torch.manual_seed(0)
        >>> theta = 4.0 * torch.rand(2000)  # one parameter per simulation
        >>> x = theta + torch.randn(2000)
        >>> def statistic(theta, x):  # minus the log-likelihood ratio of N(theta, 1)
        ...     return 0.5 * (x - theta) ** 2
        ...
        >>> critical = CriticalValueRegressor(alpha=0.32, method="knn")
        >>> _ = critical.fit(theta, statistic(theta, x))
        >>> grid = torch.linspace(0.0, 4.0, 81)
        >>> inside = statistic(grid, 2.0) <= critical(grid)  # the set for the observation x = 2
        >>> grid[inside].min(), grid[inside].max()
        (tensor(1.0500), tensor(2.9500))

    References:
        Dalmasso, Masserano, Zhao, Izbicki & Lee (2024), "Likelihood-free frequentist
        inference: bridging classical statistics and machine learning for reliable
        simulator-based inference", Electronic Journal of Statistics 18,
        doi:10.1214/24-EJS2307, `arXiv:2107.03920 <https://arxiv.org/abs/2107.03920>`_.

        Masserano, Dorigo, Izbicki, Kuusela & Lee (2023), "Simulator-Based Inference with
        WALDO", AISTATS, `arXiv:2205.15680 <https://arxiv.org/abs/2205.15680>`_: the statistic
        :math:`(\theta - \mu)^\mathsf T \Sigma^{-1} (\theta - \mu)` of a posterior with mean
        :math:`\mu(x)` and covariance :math:`\Sigma(x)`.
    """

    def __init__(
        self,
        alpha: float | Sequence[float] = 0.1,
        *,
        method: str = "mlp",
        hidden_dim: int = 64,
        n_blocks: int = 2,
        max_epochs: int = 300,
        patience: int = 25,
        batch_size: int = 512,
        lr: float = 3e-3,
        val_fraction: float = 0.2,
        n_neighbors: int | None = None,
        statistic_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        confidence: float | None = None,
        seed: int = 0,
    ) -> None:
        self._levels, self._scalar = alpha_levels(alpha)
        if method not in ("mlp", "knn"):
            raise ValueError(f"method must be 'mlp' or 'knn', got {method!r}")
        if method == "mlp" and (n_neighbors, statistic_fn, confidence) != (None, None, None):
            raise ValueError("n_neighbors, statistic_fn and confidence are for method='knn'")
        if n_neighbors is not None and n_neighbors < 1:
            raise ValueError(f"n_neighbors must be positive, got {n_neighbors}")
        if confidence is not None and not 0.0 < confidence < 1.0:
            raise ValueError(f"confidence must be in (0, 1), got {confidence}")
        if not 0.0 < val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
        self.alpha = alpha
        self.method = method
        self.hidden_dim, self.n_blocks = hidden_dim, n_blocks
        self.max_epochs, self.patience = max_epochs, patience
        self.batch_size, self.lr, self.val_fraction = batch_size, lr, val_fraction
        self.n_neighbors = n_neighbors
        self.statistic_fn = statistic_fn
        self.confidence = confidence
        self.seed = seed
        self._learned: tuple | None = None  # what `_by_network` or `_by_neighbours` needs

    @learns
    def fit(self, theta: ArrayLike, statistic: ArrayLike, x: ArrayLike | None = None) -> Self:
        """Fit on ``n`` independent pairs.

        Args:
            theta: Parameters ``[n, P]``, or ``[n]`` for one parameter.
            statistic: The statistic of each pair at its own parameter ``[n]``.
            x: The data ``[n, ...]``, needed with ``statistic_fn`` only.
        """
        theta, statistic, x = as_float(theta), as_float(statistic), read(x)
        theta = theta.unsqueeze(-1) if theta.dim() == 1 else theta
        if theta.dim() != 2 or statistic.shape != theta.shape[:1] or len(theta) < 10:
            raise ValueError(
                "theta needs shape [n, P] and statistic [n] with n >= 10, got "
                f"{tuple(theta.shape)} and {tuple(statistic.shape)}"
            )
        if not bool(theta.isfinite().all() and statistic.isfinite().all()):
            raise ValueError("theta and statistic must be finite")
        if (x is None) != (self.statistic_fn is None) or (x is not None and len(x) != len(theta)):
            raise ValueError("x goes with statistic_fn, and needs one row per parameter")
        self._loc, self._scale = units_of(theta)
        z = (theta - self._loc) / self._scale
        if self.method == "mlp":
            self._learned = self._fit_network(z, statistic)
        else:
            self._learned = (z, statistic, x, *self._ranks(*z.shape))
        return self

    @full_precision
    def __call__(self, theta: ArrayLike) -> Tensor:
        """Critical values at ``theta``."""
        if self._learned is None:
            raise not_fitted(self, "fit(theta, statistic)")
        theta, n_params = as_float(theta), len(self._loc)
        if n_params == 1 and (theta.dim() == 0 or theta.shape[-1] != 1):
            theta = theta.unsqueeze(-1)
        if theta.shape[-1] != n_params:
            raise ValueError(f"theta needs {n_params} parameters on its last axis")
        points = theta.detach().reshape(-1, n_params).to(self._loc)
        predict = self._by_network if self.method == "mlp" else self._by_neighbours
        with torch.no_grad():
            out = predict(points, *self._learned).to(theta)
        out = out.reshape(theta.shape[:-1] + (len(self._levels),))
        return out.squeeze(-1) if self._scalar else out

    def _fit_network(self, z: Tensor, statistic: Tensor) -> tuple:
        # A statistic such as a likelihood ratio is positive and its scale changes with theta:
        # its logarithm is easier to learn, and quantiles follow a monotone map.
        shift = 0.01 * statistic.mean()
        logs = bool((statistic >= 0).all()) and bool(shift > 0)
        target = (statistic + shift).log() if logs else statistic
        loc, scale = units_of(target)
        target = (target - loc) / scale
        order = sorted(range(len(self._levels)), key=lambda i: -self._levels[i])
        levels = target.new_tensor([1.0 - self._levels[i] for i in order])
        n = len(z)
        with seeded(self.seed):
            generator = torch.Generator().manual_seed(self.seed)
            shuffled = torch.randperm(n, generator=generator).to(z.device)
            n_val = max(2, round(self.val_fraction * n))
            val, rows = shuffled[:n_val], shuffled[n_val:]
            start = torch.quantile(to_f64(target[rows]), to_f64(levels)).to(target)
            net = _QuantileNetwork(z.shape[1], self.hidden_dim, self.n_blocks, start).to(z)

            def loss(idx: Tensor) -> Tensor:
                return pinball(net(z[idx]), target[idx].unsqueeze(-1), levels).mean()

            train(
                net,
                lambda batch: loss(rows[batch.to(rows.device)]),
                len(rows),
                lambda: loss(val),
                max_epochs=self.max_epochs,
                patience=self.patience,
                batch_size=self.batch_size,
                lr=self.lr,
                generator=generator,
                name="the critical-value network",
            )
        columns = torch.tensor(order, device=z.device).argsort()
        return net, columns, loc, scale, shift if logs else None

    def _by_network(
        self,
        points: Tensor,
        net: nn.Module,
        columns: Tensor,
        loc: Tensor,
        scale: Tensor,
        shift: Tensor | None,
    ) -> Tensor:
        out = net((points - self._loc) / self._scale)[:, columns] * scale + loc
        return out if shift is None else (out.exp() - shift).clamp_min(0.0)

    def _ranks(self, n: int, n_params: int) -> tuple[int, Tensor]:
        """The number of neighbours, and the place of each critical value among them."""
        k = self.n_neighbors
        if k is None:
            k = max(math.ceil(n ** (4 / (4 + n_params)) / 2), math.ceil(10 / min(self._levels)))
        k = min(k, n)
        if self.confidence is None:
            ranks = [rank(k, a) for a in self._levels]
        else:  # the smallest with P(Binomial(k, 1 - a) < rank) >= confidence
            below = (bdtr(range(k + 1), k, 1.0 - a) for a in self._levels)
            ranks = [int((cdf < self.confidence).sum()) + 1 for cdf in below]
        return k, torch.tensor(ranks, device=self._loc.device) - 1

    def _by_neighbours(
        self, points: Tensor, z: Tensor, statistic: Tensor, x: Tensor | None, k: int, at: Tensor
    ) -> Tensor:
        if not len(points):
            return points.new_empty(0, len(self._levels))
        near = nearest_rows((points - self._loc) / self._scale, z, k)
        if x is None:
            values = statistic[near]
        else:
            blocks = row_blocks(len(near), 16 * k)
            values = torch.cat([self._statistics(points[b], x, near[b]) for b in blocks])
        values = values.to(statistic).sort(dim=1).values[:, at.clamp_max(k - 1)]
        return torch.where(at < k, values, torch.inf)

    def _statistics(self, points: Tensor, x: Tensor, near: Tensor) -> Tensor:
        """The statistic of the data of the neighbours ``near [M, k]``, at the points."""
        assert self.statistic_fn is not None
        asked = points.unsqueeze(1).expand(-1, near.shape[1], -1).reshape(-1, 1, points.shape[1])
        values = self.statistic_fn(asked.to(x.device), x[near.reshape(-1).to(x.device)])
        if values.shape != (len(asked), 1):
            raise ValueError(
                f"statistic_fn must return {(len(asked), 1)}, got {tuple(values.shape)}"
            )
        return values.reshape(near.shape)


__all__ = ["CriticalValueRegressor"]
