"""Super-level-set regression: learn the smallest region that has a given coverage, and calibrate
it (Braun, Jordan & Bach 2026)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.types import _size

from ..distributions._special import _lower_factor
from ..distributions.pytree import _register
from ..joint.predictive import JointPredictive
from ..joint.regions import ConformalScore, JointConformal, JointRegion, _State
from ..losses.base import BaseLoss
from ..utils.numerics import pinball, solve_root, to_tensor
from ..utils.validation import match_shape

__all__ = ["SLSConformal", "SLSLoss"]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


class _Coupling(nn.Module):
    """Shift the second half of the targets by a function of the first half and of the context, or
    the first by the second (``swap``).

    The Jacobian determinant is 1. The shift is 0 where the other targets are 0.
    """

    def __init__(self, n_targets: int, swap: bool, context_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.halves, self.swap = (n_targets // 2, n_targets - n_targets // 2), swap
        n_kept = self.halves[int(swap)]
        self.net = nn.Sequential(
            nn.Linear(n_kept + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_targets - n_kept),
        )
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)  # the flow starts as the identity
        nn.init.zeros_(last.bias)

    def shift(self, y: Tensor, context: Tensor) -> Tensor:
        kept = y.split(self.halves, dim=-1)[int(self.swap)]
        zero, context = torch.zeros_like(kept), context.expand(*kept.shape[:-1], -1)
        moved = self.net(torch.cat([kept, context], dim=-1))
        moved = moved - self.net(torch.cat([zero, context], dim=-1))
        return torch.cat([moved, zero] if self.swap else [zero, moved], dim=-1)


def _lower_triangular(raw: Tensor, size: int, min_diagonal: float) -> Tensor:
    """Lower-triangular matrices from raw outputs ``[..., size (size + 1) / 2]``, row by row.

    The diagonal goes through softplus and is at least ``min_diagonal``.
    """
    row, column = torch.tril_indices(size, size, device=raw.device)
    out = raw.new_zeros(raw.shape[:-1] + (size, size))
    out[..., row, column] = torch.where(row == column, F.softplus(raw) + min_diagonal, raw)
    return out


class _Component(nn.Module):
    r"""Level sets :math:`\{y : (F(y) - \mu)^\top P (F(y) - \mu) \le t\}` for one row each.

    :math:`F` preserves volumes, so each set has the volume of an ellipsoid.
    """

    def __init__(
        self, n_targets: int, context_dim: int, rank: Optional[int], hidden: int, n_transforms: int
    ) -> None:
        super().__init__()
        self.n_targets, self.rank = n_targets, rank
        self.flow = nn.ModuleList(
            _Coupling(n_targets, i % 2 == 1, context_dim, hidden)
            for i in range(n_transforms if n_targets > 1 else 0)
        )
        n_shape = n_targets * (n_targets + 1) // 2 if rank is None else n_targets * (1 + rank)
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_targets + n_shape),
        )

    def ellipsoid(self, context: Tensor) -> tuple[Tensor, Tensor]:
        """Centre ``[..., D]`` and lower factor ``L [..., D, D]`` of ``P = L L^T``."""
        d = self.n_targets
        out = self.net(context)
        centre, shape = out[..., :d], out[..., d:]
        if self.rank is None:
            return centre, _lower_triangular(shape, d, 1e-6)
        diagonal = (F.softplus(shape[..., :d]) + 1e-6).sqrt()  # P = diag + V V^T
        factor = shape[..., d:].reshape(*shape.shape[:-1], d, self.rank)
        return centre, _lower_factor(torch.cat([torch.diag_embed(diagonal), factor], dim=-1))

    def push(self, y: Tensor, context: Tensor) -> Tensor:
        """The flow :math:`F`."""
        for layer in self.flow:
            y = y + layer.shift(y, context)  # type: ignore[operator]
        return y

    def pull(self, z: Tensor, context: Tensor) -> Tensor:
        """Its inverse."""
        for layer in reversed(self.flow):
            z = z - layer.shift(z, context)  # type: ignore[operator]
        return z

    def forward(self, y: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        """The quadratic form at ``y`` and ``log det P / 2``."""
        centre, factor = self.ellipsoid(context)
        z = (self.push(y, context) - centre).unsqueeze(-1)
        value = (factor.mT @ z).square().sum((-2, -1))
        return value, factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)


class SLSLoss(BaseLoss):
    r"""Super-level-set regression: the smallest region that holds the target with ``1 - alpha``.

    The region of a row with context :math:`c` is :math:`\{y : G(c, y) \le q(c)\}`. The
    frontier :math:`G` is an ellipsoid bent by a volume-preserving flow, or a soft union of
    several for targets with separate modes, so its volume is known in closed form. The loss
    fits the volume through :math:`\log G` and :math:`\det P`, and the quantiles of
    :math:`G` with the pinball loss:

    .. math::

        \ell = w(y) \Bigl[\tfrac{D}{2} \log G(c, y) + \log v(c)\Bigr]
            + \sum_{\tau} \rho_\tau\bigl(G(c, y) - q_\tau(c)\bigr) .

    For the first ``warmup_steps`` training steps :math:`w = 1`, which fits the whole
    distribution. Afterwards :math:`w` keeps the targets whose :math:`G` lies between the
    quantiles of levels :math:`1 - \alpha \pm \epsilon`, where :math:`\epsilon` shrinks along
    ``window``. A step is a call in training mode; :meth:`~torch.nn.Module.eval` stops the
    count.

    The learned region has approximate coverage. Calibrate it on held-out rows with
    :class:`SLSConformal`, which returns the regions with their
    membership, volume and draws.

    Args:
        n_targets: Number of targets ``D``.
        context_dim: Size ``C`` of the context, the output of the network.
        alpha: Share of the targets left outside.
        n_components: Pieces of the region; more than one for several modes.
        rank: ``None`` for a full ellipsoid matrix, or the rank :math:`r` of
            :math:`P = \mathrm{diag}(d) + V V^\top`, for many targets.
        hidden_dim: Width of the networks inside the loss. On our synthetic benchmark, 32
            instead of 64 lowered the coverage of the regions from 0.92 to 0.88.
        n_transforms: Layers of the volume-preserving flow.
        warmup_steps: Training steps that fit the whole distribution.
        window: Half-width :math:`\epsilon` during the warmup and its final value, nearly
            reached 2,000 steps after it.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is the context ``[N, C]``, ``target`` is ``[N, D]``, ``mask`` and
        ``weights`` are ``[N]``. The networks inside the loss have parameters: give the
        optimiser ``loss_fn.parameters()`` as well.

    Example:
        >>> import torch
        >>> from torchregress.experimental.sls import SLSLoss
        >>> loss_fn = SLSLoss(n_targets=2, context_dim=8, hidden_dim=16)
        >>> context, y = torch.randn(32, 8), torch.randn(32, 2)
        >>> loss_fn(context, y).shape
        torch.Size([])
        >>> inside = loss_fn.frontier(context, y) <= loss_fn.level(context)
        >>> inside.shape
        torch.Size([32])

    Reference:
        Braun, Jordan & Bach (2026), "Super-Level-Set Regression: Conditional Quantiles via
        Volume Minimization", arXiv:2605.06210.
    """

    def __init__(
        self,
        n_targets: int,
        context_dim: int,
        *,
        alpha: float = 0.1,
        n_components: int = 1,
        rank: Optional[int] = None,
        hidden_dim: int = 64,
        n_transforms: int = 4,
        warmup_steps: int = 500,
        window: tuple[float, float] = (0.4, 0.05),
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if min(n_targets, context_dim, n_components) < 1:
            raise ValueError("n_targets, context_dim and n_components must be positive")
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        self.n_targets, self.context_dim = int(n_targets), int(context_dim)
        self.n_outputs = self.context_dim
        self.alpha = float(alpha)
        self.warmup_steps = int(warmup_steps)
        self.window = window
        self.step_counter = 0
        self.components = nn.ModuleList(
            _Component(self.n_targets, self.context_dim, rank, hidden_dim, n_transforms)
            for _ in range(n_components)
        )
        self.mixing = nn.Sequential(
            nn.Linear(context_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, n_components)
        )
        self.levels = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def get_extra_state(self) -> dict[str, Any]:
        return {"step_counter": self.step_counter}  # so that a checkpoint resumes its schedule

    def set_extra_state(self, state: dict[str, Any]) -> None:
        self.step_counter = int(state["step_counter"])

    def log_weights(self, context: Tensor) -> Tensor:
        """Log weights ``[..., K]`` of the components, uniform during the warmup."""
        k = len(self.components)
        if k == 1 or self.step_counter <= self.warmup_steps:
            return context.new_full((*context.shape[:-1], k), -math.log(k))
        return torch.log_softmax(self.mixing(context), dim=-1).clamp_min(math.log(1e-8))

    def _frontier(self, context: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        """The frontier at ``y`` and the log volume of the unit level set, up to a constant."""
        log_p = self.log_weights(context)
        pairs = [component(y, context) for component in self.components]
        values = torch.stack([value for value, _ in pairs], dim=-1)
        values = values * torch.exp(-2.0 / self.n_targets * log_p)
        log_volume = torch.logsumexp(
            log_p - torch.stack([half_log_det for _, half_log_det in pairs], dim=-1), dim=-1
        )
        # Soft minimum over the components, sharper by 1% per step after the warmup.
        steps = min(max(self.step_counter - self.warmup_steps, 0), 1000)
        nearest = torch.softmax(-min(1.01**steps, 1e4) * values, dim=-1)
        return (nearest * values).sum(-1), log_volume

    def frontier(self, context: Tensor, y: Tensor) -> Tensor:
        """:math:`G(c, y)`, ``[*S, N]`` for ``context [N, C]`` and candidates ``y [*S, N, D]``."""
        return self._frontier(context, y)[0]

    def _quantiles(self, context: Tensor) -> Tensor:
        return (self.levels(context).exp() + 1e-6).sort(dim=-1).values

    def level(self, context: Tensor) -> Tensor:
        """The level :math:`q(c)` that holds ``1 - alpha`` of the targets, ``[...]``."""
        return self._quantiles(context)[..., 1]

    def _half_width(self) -> float:
        """Half-width of the coverage window at the current step."""
        start, end = self.window
        steps = self.step_counter - self.warmup_steps
        if steps <= 0:
            return start
        low = _sigmoid(-5.0)
        done = (_sigmoid(0.005 * steps - 5.0) - low) / (1.0 - low)
        return start + (end - start) * done

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Optional[Tensor] = None,
        weights: Optional[Tensor] = None,
    ) -> Tensor:
        if self.training:
            self.step_counter += 1
        context = self._outputs(y_pred)
        rows = context.shape[:-1]
        target = match_shape(target, rows + (self.n_targets,)).to(context)
        if mask is not None:
            mask = match_shape(mask, rows).to(torch.bool)
            target = torch.where(mask.unsqueeze(-1), target, 0.0)
        value, log_volume = self._frontier(context, target)
        quantiles = self._quantiles(context)
        fit = 0.5 * self.n_targets * torch.log(value + 1e-8) + log_volume
        width = self._half_width()
        if self.step_counter > self.warmup_steps:
            low, _, high = quantiles.detach().unbind(-1)
            fit = torch.where((value >= low) & (value <= high), fit, 0.0) / (2.0 * width)
        coverage = 1.0 - self.alpha
        taus = value.new_tensor(
            [max(0.01, coverage - width), coverage, min(0.99, coverage + width)]
        )
        fit_levels = pinball(quantiles, value.detach().unsqueeze(-1), taus).sum(-1)
        return self._reduce(fit + fit_levels, mask, weights)

    def extra_repr(self) -> str:
        return f"n_targets={self.n_targets}, alpha={self.alpha}, {super().extra_repr()}"


class _Contexts(JointPredictive):
    """The rows of a super-level-set model: their contexts, and no distribution."""

    def __init__(self, context: Tensor, n_targets: int) -> None:
        self.context = context
        super().__init__(context.shape[:1], torch.Size([n_targets]), validate_args=False)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        raise NotImplementedError(
            "a super-level-set model has regions but no predictive distribution; "
            "region.sample draws from inside them"
        )


_register(
    _Contexts, lambda d: (("context",), [d.context], d.event_dim), lambda c, d: _Contexts(c[0], d)
)


class _FrontierScore(ConformalScore):
    """The frontier of a target in units of the level learned for its row."""

    name = "sls"

    def __init__(self, loss: SLSLoss) -> None:
        self.loss = loss

    def _evaluate(
        self, predictive: JointPredictive, y: Tensor, mask: Optional[Tensor], state: _State
    ) -> Tensor:
        assert isinstance(predictive, _Contexts)
        return self.loss.frontier(predictive.context, y) / self.loss.level(predictive.context)

    def __repr__(self) -> str:
        return "SLSFrontier()"


class _FrontierRegion(JointRegion):
    """Super-level sets: volumes and draws come from the geometry of the frontier.

    Each component of the frontier is an ellipsoid bent by a volume-preserving flow, so its
    level set has a volume in closed form, and uniform points of the ellipsoid pulled back
    through the flow are uniform in the set. The soft minimum of several components lies above
    the smallest, so the region lies inside the union of their sets.
    """

    def _pieces(self, level: int) -> tuple[Tensor, Tensor]:
        """Squared radius and log volume ``[K, n]`` of the set of each component."""
        assert isinstance(self.predictive, _Contexts) and isinstance(self.score, _FrontierScore)
        loss, context, d = self.score.loss, self.predictive.context, self.predictive.event_dim
        edge = self.threshold[:, level].to(context) * loss.level(context)
        log_radius = edge.log() + 2.0 / d * loss.log_weights(context).mT
        factors = torch.stack([c.ellipsoid(context)[1] for c in loss.components])  # type: ignore[operator]
        half_log_det = factors.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        log_ball = 0.5 * d * math.log(math.pi) - math.lgamma(0.5 * d + 1.0)
        return log_radius.exp(), log_ball + 0.5 * d * log_radius - half_log_det

    def _directions(self, n_draws: int) -> Tensor:
        """Uniform points ``[B, n, d]`` of the unit sphere."""
        assert isinstance(self.predictive, _Contexts)
        context = self.predictive.context
        shape = (n_draws, context.shape[0], self.predictive.event_dim)
        return F.normalize(torch.randn(shape, dtype=context.dtype, device=context.device), dim=-1)

    def _place(self, points: Tensor, k: int, radius: Tensor) -> Tensor:
        """The map of the unit ball ``[B, n, d]`` onto the set of component ``k``."""
        assert isinstance(self.predictive, _Contexts) and isinstance(self.score, _FrontierScore)
        context, component = self.predictive.context, self.score.loss.components[k]
        centre, factor = component.ellipsoid(context)  # type: ignore[operator]
        z = centre + radius.sqrt().unsqueeze(-1) * solve_root(factor.mT, points, upper=True)
        return component.pull(z, context)  # type: ignore[operator, no-any-return]

    def _draw_union(self, n_draws: int, level: int) -> tuple[Tensor, Tensor, Tensor]:
        """Uniform points ``[B, n, d]`` of the union of the sets, a component chosen by its
        volume; how many sets hold each, ``[B, n]``; and the log volumes ``[K, n]``."""
        assert isinstance(self.predictive, _Contexts) and isinstance(self.score, _FrontierScore)
        context, components = self.predictive.context, self.score.loss.components
        radius, log_volume = self._pieces(level)
        share = torch.softmax(torch.nan_to_num(log_volume, posinf=0.0).mT, dim=-1)
        pick = torch.multinomial(share, n_draws, replacement=True).mT
        ball = self._directions(n_draws)
        ball = ball * torch.rand_like(ball[..., :1]) ** (1.0 / ball.shape[-1])
        draws, count = torch.zeros_like(ball), torch.zeros_like(ball[..., 0])
        for k in range(len(components)):
            y = self._place(ball, k, radius[k])
            draws = torch.where((pick == k).unsqueeze(-1), y, draws)
        for k, component in enumerate(components):
            count = count + (component(draws, context)[0] <= radius[k]).to(count)
        return draws, count.clamp_min(1.0), log_volume

    def _propose(self, n_draws: int, level: int) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            draws, count, _ = self._draw_union(n_draws, level)
        kept = torch.rand_like(count) < 1.0 / count  # else points in several sets count twice
        bounded = torch.isfinite(self.threshold[:, level]).to(kept.device)
        return draws, self._inside(draws)[..., level] & kept & bounded

    def bounding_box(self, n_samples: int = 512) -> tuple[Tensor, Tensor]:
        """Lower and upper corners, as for any :class:`~torchregress.joint.JointRegion`.

        The region of one component is the image of a ball, so ``n_samples`` points of its
        boundary give the box. Several components need draws from inside the region.
        """
        assert isinstance(self.score, _FrontierScore)
        if len(self.score.loss.components) > 1:
            return super().bounding_box(n_samples)
        with torch.no_grad():
            sphere = self._directions(n_samples)
            edges = [self._place(sphere, 0, self._pieces(i)[0][0]) for i in range(self.n_levels)]
        edge = torch.stack(edges, dim=2)  # [B, n, L, d]
        unbounded = torch.isinf(self.threshold).unsqueeze(-1).to(edge.device)
        lower = torch.where(unbounded, -math.inf, edge.amin(dim=0))
        upper = torch.where(unbounded, math.inf, edge.amax(dim=0))
        return self._squeeze(lower, 1), self._squeeze(upper, 1)

    def log_volume(self, n_samples: int = 1024) -> tuple[Tensor, Tensor]:
        """Log volume of each region and its standard error, ``[n]`` or ``[n, L]``.

        Exact for one component. For several, the unbiased estimate from ``n_samples`` uniform
        points of the union of their sets.
        """
        estimates, errors = [], []
        for level in range(self.n_levels):
            with torch.no_grad():
                estimate = self._pieces(level)[1]
                error = torch.zeros_like(estimate[0])
                if len(estimate) > 1:
                    draws, count, estimate = self._draw_union(n_samples, level)
                    weight = self._inside(draws)[..., level] / count
                    error = weight.std(0) / (math.sqrt(n_samples) * weight.mean(0))
                    estimate = torch.logsumexp(estimate, 0, keepdim=True) + weight.mean(0).log()
            unbounded = torch.isinf(self.threshold[:, level]).to(error.device)
            estimates.append(torch.where(unbounded, math.inf, estimate[0]))
            errors.append(torch.where(unbounded, 0.0, error))
        return self._squeeze(torch.stack(estimates, -1), -1), self._squeeze(
            torch.stack(errors, -1), -1
        )


class SLSConformal(JointConformal):
    r"""Conformal regions of a trained :class:`SLSLoss`.

    The loss learns a frontier :math:`G(c, y)` and the level :math:`q(c)` that should hold
    :math:`1 - \alpha` of the targets of a row with context :math:`c`. ``fit(x, y)`` finds on
    held-out rows the factor :math:`r` by which that level must grow, the conformal quantile
    of :math:`G(c, y) / q(c)`, and ``cp(x)`` returns the regions

    .. math:: R(c) = \{\, y : G(c, y) \le r\, q(c) \,\},

    which hold a new target with probability at least :math:`1 - \alpha` on average over rows
    exchangeable with the calibration rows. Groups and weights work as in
    :class:`~torchregress.joint.JointConformal`.

    A super-level-set model has regions but no predictive distribution, so both calls take its
    contexts ``x`` (what the loss was trained on) in the place of a distribution, and the call
    returns the :class:`~torchregress.joint.JointRegion` itself: ``contains``, ``log_volume``,
    ``sample`` (uniform in the region) and ``bounding_box``. The volume is exact for one
    component and an unbiased estimate for several.

    Args:
        loss: The trained loss.
        alpha: Miscoverage level, or several. Default: the level the loss was trained for.

    Example:
        >>> import torch
        >>> from torchregress.experimental.sls import SLSConformal, SLSLoss
        >>> _ = torch.manual_seed(0)
        >>> loss_fn = SLSLoss(n_targets=2, context_dim=8, hidden_dim=16)  # train it first
        >>> x, y = torch.randn(200, 8), torch.randn(200, 2)  # held-out rows
        >>> region = SLSConformal(loss_fn).fit(x, y)(torch.randn(5, 8))  # 90% regions
        >>> region.contains(torch.zeros(5, 2)).shape, region.sample((100,)).shape
        (torch.Size([5]), torch.Size([100, 5, 2]))
        >>> log_volume, standard_error = region.log_volume()
        >>> bool((standard_error == 0).all())  # exact
        True

    Reference:
        Braun, Jordan & Bach (2026), "Super-Level-Set Regression: Conditional Quantiles via
        Volume Minimization", arXiv:2605.06210.
    """

    _fit_call = "fit(x, y)"

    def __init__(
        self, loss: SLSLoss, alpha: Optional[Union[float, Sequence[float]]] = None
    ) -> None:
        super().__init__(loss.alpha if alpha is None else alpha, _FrontierScore(loss))
        self.loss = loss

    def _joint(self, pred: Any) -> JointPredictive:
        context = to_tensor(pred).to(next(self.loss.parameters()))
        if context.dim() != 2 or context.shape[1] != self.loss.context_dim:
            raise ValueError(
                f"SLSConformal takes contexts [n, {self.loss.context_dim}], "
                f"got {tuple(context.shape)}"
            )
        return _Contexts(context, self.loss.n_targets)

    def _make_region(self, *args: Any) -> JointRegion:
        return _FrontierRegion(*args)

    def __call__(  # type: ignore[override]
        self,
        x: Any,
        *,
        groups: Optional[Tensor] = None,
        test_weights: Union[Tensor, float, None] = None,
    ) -> JointRegion:
        """The calibrated regions of rows with contexts ``x [m, C]``.

        Args:
            x: Contexts of the new rows.
            groups: ``[m]`` groups of the new rows, after a fit with ``groups``.
            test_weights: ``[m]`` weights of the new rows, or one number, on the scale of
                ``weights``, after a fit with these.
        """
        return self._bounded_region(x, groups=groups, test_weights=test_weights, x=None)
