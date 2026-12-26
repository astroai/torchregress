r"""`JointRegressor`: arrays in, calibrated joint predictive distributions out.

.. code-block:: python

    model = JointRegressor().fit(X, Y)          # Y [n, d]; NaN marks a missing target
    dist = model.predict(X_new)                 # JointPredictive, one distribution per row
    dist.sample((256,)); dist.log_prob(Y_new); dist.marginal([0, 2])
    region = model.region(X_new, alpha=0.1)     # conformal region, finite-sample coverage
    region.contains(Y_new); region.log_volume()

What ``fit`` does, in order:

1. **Standardise** features and targets (statistics of the training rows).  Heads are
   fitted on standardised targets and their predictives are mapped back to the units of the
   data, so raw units never meet a bounded spline.
2. **Fit the heads** on the training split with early stopping on a validation split.
3. **Stack** the heads' densities with weights that maximise the validation log score
   (a convex problem; Yao et al. 2018), giving a mixture predictive.
4. **Recalibrate** on a held-out split: one scale factor per target, chosen by held-out
   log score (by matching the variance of standardised residuals for a draws-only
   predictive), kept only if it improves the validation score.
5. **Conformalise** on another held-out split: ``region`` returns a set with
   :math:`P(Y \in R(X)) \ge 1 - \alpha` under exchangeability, whatever the model.

Steps 4 and 5 use different rows: a recalibrator fitted on the conformal rows would break
the exchangeability the coverage statement rests on.

With ``cv=K`` (cross-fitting) the rows are not split once: ``K`` fold models each train
on all rows but one fold, stacking and recalibration use the out-of-fold densities of
every row, ``predict`` averages the fold models and ``region`` is cross-conformal (a
weaker guarantee, see :class:`~torchregress.joint.CrossConformalRegion`).
"""

from __future__ import annotations

import copy
import inspect
import math
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, Literal, NamedTuple, Optional, Union, cast, get_args

import torch
from torch import Tensor, nn
from torch.distributions import Distribution

from .._parameters import Parameters
from ..conformal._thresholds import rows_needed
from ..distributions._univariate import _normal_scores
from ..distributions.empirical import Empirical
from ..distributions.student_t_mixture import StudentTMixture
from ..ensemble.stacking import _em_mixture_weights
from ..metrics.distribution import energy_score
from ..utils.numerics import median, seeded, to_tensor, units_of
from ..utils.validation import alpha_levels
from ._common import target_index, train
from ._heads import VALIDATION_DRAWS, EnergyHead, FlowHead, GaussianHead, Head, MixtureHead
from .calibration import ScaleRecalibrator
from .dependence import (
    ConditionalGaussianCopula,
    Dependence,
    FlowDependence,
    GaussianCopula,
    IndependenceDependence,
    MixtureDependence,
    SklarJoint,
    _select_dependence,
    _univariate,
)
from .engines import MarginalEngine, MixtureNetworkEngine, QuantileNetworkEngine
from .predictive import (
    AffineJoint,
    JointPredictive,
    MixtureJoint,
    as_joint,
    rescale,
)
from .regions import (
    ConformalScore,
    CrossConformalRegion,
    JointConformal,
    JointRegion,
    MahalanobisScore,
    default_score,
)

__all__ = ["JointRegressor"]

#: ``method="auto"`` trains the flow head up to this many targets.  A draw from an
#: autoregressive flow costs one step per target and layer.  On real sets with 2 to 16 targets
#: the stack gives it most of the weight; at 32 (harness design ``joint_nuisance_d32``) the
#: default is 1.3 nats from the truth with it and 1.5 without, for 2.8 times the training
#: time.  Beyond 32 targets it has not been measured.
_AUTO_FLOW_MAX_TARGETS = 32
#: Degrees of freedom of the defensive component (finite mean and covariance, heavy tails).
_DEFENSIVE_DF = 3.0
#: Its weight with ``method="auto"``; a single named head keeps its closed form.
_DEFENSIVE_WEIGHT = 1e-3
#: Share of the rows that fit the recalibration.
_RECAL_FRACTION = 0.05
#: Most rows of a held-out split: a conformal quantile from 20,000 rows is within 5e-5 of its
#: level, and the other rows are worth more for the training.
_MAX_HOLDOUT = 20_000
#: Folds for the out-of-fold normal scores of the Sklar route.
_SKLAR_FOLDS = 3
#: Draws per row in the energy-score loss, the choice of Shen and Meinshausen (2024): the
#: estimate has no bias for any number of at least 2.
_ENERGY_DRAWS = 2
#: Rows evaluated at once: a whole fold of a 10^7-row fit ran a 12 GB GPU out of memory.
_CHUNK = 65_536

Method = Literal["auto", "gaussian", "mixture", "flow", "sklar", "energy"]
ArrayLike = Any  # a tensor, a NumPy array, nested lists, or a pandas or polars frame or series


# ═══════════════════════════════════════════════════════════════════════════════
# rows
# ═══════════════════════════════════════════════════════════════════════════════


def _float_tensor(data: ArrayLike, name: str) -> Tensor:
    """``data`` as a tensor on the CPU without gradients: in double precision if its numbers have
    64 bits, else in single."""
    try:
        values = to_tensor(data).detach().cpu()
        return values.to(torch.float64 if values.dtype.itemsize == 8 else torch.float32)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise TypeError(
            f"{name} must hold numbers (a tensor, a NumPy array, nested lists, or a pandas "
            f"or polars frame with numeric columns), got {type(data).__name__}: {exc}"
        ) from exc


class _Table(NamedTuple):
    """Features ``x [n, p]``, targets ``y [n, d]`` (zero where missing) and which targets are
    ``observed``.  Tables stay on the CPU, in the precision of the data; the networks see their
    rows standardised, on their own device and in single precision."""

    x: Tensor
    y: Tensor
    observed: Tensor

    @classmethod
    def read(cls, X: ArrayLike, Y: ArrayLike) -> _Table:
        x, y = _float_tensor(X, "X"), _float_tensor(Y, "Y")
        if y.dim() == 1:
            y = y.unsqueeze(1)
        if x.dim() != 2 or y.dim() != 2 or len(x) != len(y):
            raise ValueError(
                "X must be [N, p] and Y [N, d] (or [N] for one target) with the same number of "
                f"rows, got X {tuple(x.shape)} and Y {tuple(y.shape)}"
            )
        if not bool(torch.isfinite(x).all()):
            raise ValueError(
                "X must be finite; fill the gaps first, for example with "
                "sklearn.impute.SimpleImputer(add_indicator=True) in a pipeline"
            )
        if bool(torch.isinf(y).any()):
            raise ValueError("Y contains +-inf; mark missing targets with NaN")
        observed = torch.isfinite(y)
        return cls(x, torch.where(observed, y, 0.0), observed)

    @property
    def complete(self) -> Tensor:
        """The rows ``[n]`` with every target observed."""
        return self.observed.all(1)

    def rows(self, index: Tensor) -> _Table:
        return _Table(self.x[index], self.y[index], self.observed[index])

    def targets(self, dims: Optional[Sequence[int]]) -> _Table:
        if dims is None:
            return self
        return _Table(self.x, self.y[:, dims], self.observed[:, dims])


def _target_units(y: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
    """Mean and standard deviation ``[d]`` of the observed values. A constant target is predicted
    within about 1e-6 of its size."""
    return units_of(y, observed, still=1e-6)


def _robust_location_scale(y: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
    """Per-target median and 3 times the normalised MAD of the observed values ``[d]``, or 3
    times their standard deviation where the MAD is zero (repeated values)."""
    centre = median(y, 0, mask=observed)
    mad = 1.4826 * median((y - centre).abs(), 0, mask=observed)
    varies = mad > torch.finfo(y.dtype).eps * centre.abs()
    return centre, 3.0 * torch.where(varies, mad, _target_units(y, observed)[1])


def _auto_batch_size(n_train: int) -> int:
    """Minibatch size of ``batch_size="auto"`` for ``n_train`` training rows.

    256, halved while an epoch would have fewer than 8 steps (down to 16) and doubled
    while it would have more than 400 (up to 4096).  Early stopping counts epochs: with
    300 rows and batches of 256 an epoch is two steps and a patience of 30 epochs is
    60 steps, too few to fit a head.  On two real sets with 215 and 461 training rows
    (``mt_jura`` and ``mt_enb`` of the harness, three seeds each) batches of 16 and 32
    improve the test log score by 0.14 and 0.67 nats over batches of 256.
    """
    batch = 256
    while batch > 16 and n_train < 8 * batch:
        batch //= 2
    while batch < 4096 and n_train > 400 * batch:
        batch *= 2
    return batch


def _stacking_weights(log_density: Tensor) -> Tensor:
    r"""Weights ``[H]`` that maximise :math:`\sum_i \log \sum_h w_h p_h(y_i \mid x_i)`.

    ``log_density`` is ``[N, H]``.  A head that is ``NaN`` on every row gets weight zero; rows
    that are ``NaN`` under another head, or have no density under any, are left out.  Equal
    weights when no row is left.
    """
    usable = ~log_density.isnan().all(0)
    if not bool(usable.any()):
        usable = torch.ones_like(usable)
    scores = log_density[:, usable]
    rows = ~scores.isnan().any(1) & (scores > -math.inf).any(1)
    fitted = scores.new_ones(scores.shape[1])
    if bool(rows.any()):
        fitted = _em_mixture_weights(scores[rows].T)
    weights = torch.zeros_like(log_density[0]).masked_scatter(usable, fitted / fitted.sum())
    return weights.to(torch.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# one training split
# ═══════════════════════════════════════════════════════════════════════════════


class _Split(NamedTuple):
    """Training and validation rows in the units of the heads, on their device."""

    x: Tensor
    y: Tensor
    observed: Tensor
    train: Tensor
    val: Tensor
    generator: torch.Generator

    def complete(self, rows: Tensor) -> Tensor:
        """The ``rows`` with every target observed."""
        return rows[self.observed[rows].all(1)]


class _SklarHead:
    """The Sklar route: a marginal engine and a dependence model, chosen on validation rows."""

    supports_missing = False

    def __init__(
        self, est: JointRegressor, split: _Split, batch_size: int, seed: int, log_units: float
    ) -> None:
        xs, ys, val, train = (
            split.x,
            split.y,
            split.complete(split.val),
            split.complete(split.train),
        )
        if len(train) < _SKLAR_FOLDS:
            raise ValueError(
                f"the Sklar route needs at least {_SKLAR_FOLDS} complete training rows, got "
                f"{len(train)}"
            )
        order = torch.randperm(len(train), generator=split.generator).to(train.device)
        # Choose the engine from one fit of each on the training rows, by the held-out sum
        # of marginal log densities; only the chosen one is refitted out of fold.
        templates = self._templates(est, batch_size, seed)
        fitted, self.marginal_scores = {}, {}
        for name, template in templates.items():
            fitted[name] = self._fit_engine(template, split, split.train)
            log_density = self._marginal(fitted[name], xs[val], ys[val], _log_prob)
            self.marginal_scores[name] = float(log_density.sum(-1).mean()) - log_units
        finite = {k: v for k, v in self.marginal_scores.items() if math.isfinite(v)}
        self.engine_name = max(finite, key=finite.__getitem__) if finite else next(iter(templates))
        self.engine: MarginalEngine = fitted[self.engine_name]

        scores, rows = [], []
        for fold in range(_SKLAR_FOLDS):
            held = order[fold::_SKLAR_FOLDS]
            keep = torch.ones_like(train, dtype=torch.bool)
            keep[held] = False
            engine = self._fit_engine(templates[self.engine_name], split, train[keep])
            rows.append(train[held])
            scores.append(self._marginal(engine, xs[rows[-1]], ys[rows[-1]], _scores))
        ladder = self._ladder(est, batch_size, seed, ys.shape[1])
        for rung in ladder:
            rung.fit(torch.cat(scores), xs[torch.cat(rows)])
        held_out = self._marginal(self.engine, xs[val], ys[val], _scores)
        self.dependence, self.dependence_scores = _select_dependence(ladder, held_out, xs[val])

    @staticmethod
    def _templates(est: JointRegressor, batch_size: int, seed: int) -> dict[str, MarginalEngine]:
        """Unfitted marginal engines to choose from: the user's, or the three built-in ones."""
        if est.marginals is not None:
            return {type(est.marginals).__name__: est.marginals}
        budget: dict[str, Any] = {
            "hidden_dim": est.hidden_dim,
            "n_blocks": est.n_blocks,
            "max_epochs": est.max_epochs,
            "patience": est.patience,
            "batch_size": batch_size,
            "lr": est.lr,
            "weight_decay": est.weight_decay,
            "seed": seed,
        }
        return {
            "quantile": QuantileNetworkEngine(**budget),
            "mixture": MixtureNetworkEngine(est.n_components, **budget),
            "gaussian": MixtureNetworkEngine(1, **budget),
        }

    @staticmethod
    def _ladder(est: JointRegressor, batch_size: int, seed: int, d: int) -> list[Dependence]:
        """Dependence models, simplest first.

        The affine rungs absorb a global bias or mis-scaling of the marginals, so the
        conditional and flow rungs are kept for dependence only.  The networks keep their own
        epochs and patience, capped by the estimator's: a quick fit stays quick.
        """
        ladder: list[Dependence] = [IndependenceDependence(), IndependenceDependence(affine=True)]
        if d == 1:  # a copula on one target is the independence copula
            return ladder
        ladder += [GaussianCopula(), GaussianCopula(affine=True)]
        for rung in (ConditionalGaussianCopula, MixtureDependence, FlowDependence):
            default = inspect.signature(rung).parameters
            ladder.append(
                rung(
                    seed=seed,
                    batch_size=batch_size,
                    max_epochs=min(default["max_epochs"].default, est.max_epochs),
                    patience=min(default["patience"].default, est.patience),
                )
            )
        return ladder

    @staticmethod
    def _fit_engine(template: MarginalEngine, split: _Split, rows: Tensor) -> MarginalEngine:
        return copy.deepcopy(template).fit(split.x[rows], split.y[rows], split.observed[rows])

    @staticmethod
    def _marginal(
        engine: MarginalEngine,
        xs: Tensor,
        ys: Tensor,
        function: Callable[[Distribution, Tensor], Tensor],
    ) -> Tensor:
        """``function(marginals, y)`` ``[n, d]`` over the rows, in chunks."""
        parts = []
        with torch.no_grad():
            for x, y in zip(xs.split(_CHUNK), ys.split(_CHUNK)):
                parts.append(function(_univariate(engine.predict(x)), y))
        return torch.cat(parts)

    def predictive(self, xs: Tensor) -> JointPredictive:
        return SklarJoint(self.engine.predict(xs), self.dependence.predictive(len(xs), xs))


def _log_prob(marginals: Distribution, y: Tensor) -> Tensor:
    return marginals.log_prob(y)


def _scores(marginals: Distribution, y: Tensor) -> Tensor:
    return _normal_scores(marginals, y, 1e-6)


class _Stack:
    """The heads fitted on one training split, the units they work in and their weights.

    Heads see standardised features, clamped to the range of the training rows, and
    standardised targets, in single precision.  Their predictions are put back in the units of
    the data in its own precision: single would lose the digits of a date or a position.

    Attributes:
        heads: The copies of each head, by name.
        scores: :meth:`row_scores` of the validation rows.
        weights: Stacking weights of the heads from these scores.
    """

    def __init__(
        self,
        est: JointRegressor,
        data: _Table,
        names: Sequence[str],
        train_rows: Tensor,
        val_rows: Tensor,
        *,
        seed: int,
        generator: torch.Generator,
    ) -> None:
        x, y, observed = data.rows(train_rows)
        count = observed.sum(0)
        if bool((count < 2).any()):
            # One value has no spread, and none has no location.
            short = {j: int(count[j]) for j in (count < 2).nonzero().flatten().tolist()}
            raise ValueError(
                f"each target needs at least 2 observed values among the {len(x)} training "
                f"rows; observed counts by target index: {short}"
                + (" (in one fold model of cv)" if est.cv is not None else "")
            )
        self.seed, self.n_train, self.n_val = seed, len(x), len(val_rows)
        self.batch_size = (
            _auto_batch_size(len(x)) if est.batch_size == "auto" else int(est.batch_size)
        )
        dev = est.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._like = torch.empty(0, dtype=torch.float32, device=dev)  # follows map_location
        self.x_units, self.y_units = units_of(x), _target_units(y, observed)
        self.x_range: Optional[tuple[Tensor, Tensor]] = None
        if est.clip_features:
            xs = self.features(x)
            self.x_range = xs.amin(0), xs.amax(0)
        self.defensive = _DEFENSIVE_WEIGHT if est.method == "auto" else 0.0
        self.robust = _robust_location_scale(y, observed)

        held_in = data.rows(torch.cat([train_rows, val_rows]))
        xs = self.features(held_in.x)
        train, val = torch.arange(len(xs), device=xs.device).split([self.n_train, self.n_val])
        observed = held_in.observed.to(xs.device)
        split = _Split(xs, self.targets(held_in), observed, train, val, generator)
        copies = est.n_members or (3 if est.method == "auto" and est.cv is None else 1)
        self.heads: dict[str, list[Union[Head, _SklarHead]]] = {}
        for offset, name in enumerate(names):
            if name == "sklar":
                torch.manual_seed(seed + offset)
                log_units = float(self.y_units[1].log().sum())
                self.heads[name] = [_SklarHead(est, split, self.batch_size, seed, log_units)]
            else:
                self.heads[name] = [
                    self._fit_head(est, name, split, offset, copy_id)
                    for copy_id in range(1 if name == "energy" else copies)
                ]
        self.scores = self.row_scores(data.rows(val_rows))
        self.weights = _stacking_weights(self.scores)

    # ------------------------------------------------------------- units
    def features(self, x: Tensor) -> Tensor:
        """Features ``x [n, p]`` as the networks see them."""
        loc, scale = (unit.to(x.device) for unit in self.x_units)  # map_location moves them
        xs = ((x - loc) / scale).to(self._like)
        if self.x_range is not None:
            xs = xs.clamp(*self.x_range)
        return xs

    def targets(self, data: _Table) -> Tensor:
        """Targets of the rows as the heads see them, zero where missing."""
        loc, scale = self.y_units
        ys = torch.where(data.observed, (data.y - loc) / scale, 0.0)
        return ys.to(self._like)

    # ------------------------------------------------------------- fit
    def _train(
        self,
        est: JointRegressor,
        net: nn.Module,
        loss: Callable[[Tensor], Tensor],
        rows: Tensor,
        validation: Callable[[], Tensor],
        generator: torch.Generator,
        name: str,
    ) -> None:
        train(
            net,
            lambda index: loss(rows[index.to(rows.device)]),
            len(rows),
            validation,
            max_epochs=est.max_epochs,
            patience=est.patience,
            batch_size=self.batch_size,
            lr=est.lr,
            weight_decay=est.weight_decay,
            generator=generator,
            clip_norm=10.0,
            skip_nonfinite=True,
            name=name,
        )
        net.requires_grad_(False)

    def _fit_head(
        self, est: JointRegressor, name: str, split: _Split, offset: int, copy_id: int
    ) -> Head:
        """One copy of a network head, with early stopping on the validation rows."""
        torch.manual_seed(self.seed + offset + 7919 * copy_id)
        d = split.y.shape[1]
        size = split.x.shape[1], d, est.hidden_dim, est.n_blocks
        rows, val = split.train, split.val
        head: Head
        if name == "gaussian":
            head = GaussianHead(*size, est.rank if est.rank or d <= 32 else 8)
        elif name == "mixture":
            largest = float(split.y[rows].abs().max())
            head = MixtureHead(*size, est.n_components, max_std=min(max(1.25 * largest, 5.0), 25.0))
        elif name == "flow":
            head = FlowHead(*size, n_transforms=3)
        else:
            head = EnergyHead(*size, noise_dim=d, n_draws=_ENERGY_DRAWS)
        head = head.to(split.x.device)
        if not head.supports_missing:
            rows, val = split.complete(rows), split.complete(val)
        missing = not bool(split.observed[rows].all() and split.observed[val].all())

        def batch(index: Tensor) -> tuple[Tensor, Tensor, Optional[Tensor]]:
            return split.x[index], split.y[index], split.observed[index] if missing else None

        self._train(
            est,
            head,
            lambda index: head.loss(*batch(index)),
            rows,
            head.validation(*batch(val), self.seed + offset),
            split.generator,
            f"the {name} head",
        )
        return head

    # ------------------------------------------------------------- predict
    @torch.no_grad()
    def row_scores(self, data: _Table) -> Tensor:
        """Score of each row under each head ``[n, H]``, in data units, on the CPU.

        The log density of the observed targets or, for the energy head, their energy
        score.  ``NaN`` where the head cannot score the row: one with a missing target for a
        head that does not integrate it out, one with no observed target for the energy head.
        """
        if len(data.x) > _CHUNK:
            chunks = torch.arange(len(data.x)).split(_CHUNK)
            return torch.cat([self.row_scores(data.rows(rows)) for rows in chunks])
        xs = self.features(data.x)
        ys, observed = self.targets(data), data.observed.to(xs.device)
        # The largest unit apart: the square of a flux of 1e-25 is zero in single precision.
        scale = self.y_units[1]
        largest = float(scale.max())
        log_units = (data.observed * scale.log()).sum(-1)
        out = torch.full((len(xs), len(self.heads)), math.nan, dtype=torch.float64)
        for h, copies in enumerate(self.heads.values()):
            if isinstance(copies[0], EnergyHead):
                relative = (scale / largest).to(xs)
                scores = copies[0].row_scores(xs, ys, observed, relative, self.seed + h)
                out[:, h] = scores.cpu().double() * largest
                continue
            keep = observed.all(1) | copies[0].supports_missing
            if not bool(keep.any()):
                continue
            mask = None if bool(observed[keep].all()) else observed[keep]
            head = _average([c.predictive(xs[keep]) for c in copies])
            log_density = head.log_prob(ys[keep], mask).cpu().double()
            out[keep.cpu(), h] = log_density - log_units[keep.cpu()]
        return out

    def predictive(self, x: Tensor, weights: Optional[Tensor] = None) -> JointPredictive:
        """Stacked predictive of the rows ``x [n, p]`` in data units: one flat mixture of the
        copies of every head and the defensive component.

        ``weights`` replaces the ``weights`` of this stack.
        """
        xs = self.features(x)
        units, robust = (
            [t.to(xs.device, torch.float32 if xs.device.type == "mps" else t.dtype) for t in pair]
            for pair in (self.y_units, self.robust)
        )
        parts, shares = [], []
        for copies, weight in zip(
            self.heads.values(), (self.weights if weights is None else weights).tolist()
        ):
            if weight > 1e-4:
                parts += [rescale(head.predictive(xs), *units) for head in copies]
                shares += [weight / len(copies)] * len(copies)
        if self.defensive > 0.0:
            centre, spread = (t.expand(len(xs), 1, -1) for t in robust)
            logits = centre.new_zeros(len(xs), 1)
            parts.append(
                as_joint(StudentTMixture(logits, centre, scale_diag=spread, df=_DEFENSIVE_DF))
            )
            shares.append(sum(shares) * self.defensive / (1.0 - self.defensive))
        if len(parts) == 1:
            return parts[0]
        return MixtureJoint(parts, torch.tensor(shares, dtype=parts[0].dtype).log().to(xs.device))

    @property
    def n_parameters(self) -> int:
        """Network parameters of every head."""
        return sum(_n_parameters(head) for copies in self.heads.values() for head in copies)


def _n_parameters(part: object) -> int:
    """Parameters of a module, or of the modules an engine or a dependence model holds."""
    if isinstance(part, nn.Module):
        return sum(p.numel() for p in part.parameters())
    if isinstance(part, (_SklarHead, MarginalEngine, Dependence)):
        return sum(map(_n_parameters, vars(part).values()))
    return 0


# ═══════════════════════════════════════════════════════════════════════════════
# predictives of several stacks
# ═══════════════════════════════════════════════════════════════════════════════


def _average(predictives: Sequence[JointPredictive]) -> JointPredictive:
    """Equal-weight average, as one flat mixture."""
    if len(predictives) == 1:
        return predictives[0]
    parts: list[JointPredictive] = []
    logits: list[Tensor] = []
    for pred in predictives:
        base = pred.base if isinstance(pred, AffineJoint) else pred
        if not isinstance(base, MixtureJoint):
            parts.append(pred)
            logits.append(torch.zeros(pred.batch_size, 1, dtype=pred.dtype, device=pred.device))
            continue
        components = cast(list[JointPredictive], base.components)
        if isinstance(pred, AffineJoint):  # a recalibrated mixture
            components = [rescale(c, pred.loc, pred.scale) for c in components]
        parts += components
        logits.append(base.logits)
    return MixtureJoint(parts, torch.cat(logits, -1))


class _Blocks(JointPredictive):
    """The rows of several predictives one after the other: the out-of-fold predictive of
    ``cv``, with what :class:`ScaleRecalibrator` needs of it."""

    def __init__(self, blocks: Sequence[JointPredictive]) -> None:
        self.blocks = list(blocks)
        self._sizes = [b.batch_size for b in self.blocks]
        super().__init__(torch.Size((sum(self._sizes),)), self.blocks[0].event_shape)
        self.has_density = all(b.has_density for b in self.blocks)

    def _reference(self) -> Tensor:
        return self.blocks[0]._reference()

    def log_prob(self, value: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        rows = self._check(value).split(self._sizes, dim=-2)
        return torch.cat([b.log_prob(y) for b, y in zip(self.blocks, rows)], dim=-1)

    @property
    def mean(self) -> Tensor:
        return torch.cat([b.mean for b in self.blocks])

    @property
    def center(self) -> Tensor:
        return torch.cat([b.center for b in self.blocks])

    @property
    def variance(self) -> Tensor:
        return torch.cat([b.variance for b in self.blocks])


def _mean_score(predictive: JointPredictive, y: Tensor, seed: int) -> float:
    """Mean log density or, without a density, minus the mean energy score of a few draws."""
    if predictive.has_density:
        return float(predictive.log_prob(y).mean())
    with seeded(seed):
        draws = predictive.sample((VALIDATION_DRAWS,))
    return -float(energy_score(Empirical(draws, event_dims=1), predictive._as_input(y)))


def _mean_tables(tables: Sequence[dict[str, float]]) -> dict[str, float]:
    """Mean of each entry over tables with the same keys."""
    return {k: sum(t[k] for t in tables) / len(tables) for k in (tables[0] if tables else {})}


def _most_frequent(names: Sequence[str]) -> Optional[str]:
    """The most frequent name, the first one seen among ties."""
    return Counter(names).most_common(1)[0][0] if names else None


# ═══════════════════════════════════════════════════════════════════════════════
# the estimator
# ═══════════════════════════════════════════════════════════════════════════════


class JointRegressor(Parameters):
    r"""Joint predictive distributions :math:`p(y \mid x)` for :math:`y \in \mathbb R^d`.

    Args:
        method: ``"auto"`` (default) fits several heads and stacks their densities by
            validation log score.  A single head can be requested instead:
            ``"gaussian"`` (full or low-rank covariance, the reference model),
            ``"mixture"`` (mixture density network), ``"flow"`` (conditional spline
            flow), ``"sklar"`` (per-target marginals joined by the lowest rung of the
            dependence ladder that validation supports: independence, constant Gaussian
            copula, covariate-dependent Gaussian copula, conditional Gaussian mixture,
            conditional flow) or
            ``"energy"`` (engression: a generator :math:`g(x, \varepsilon)` trained by
            the energy score; draws only, see below).  ``"auto"`` never includes
            ``"energy"`` (its stacking is by log score).  It gives a weight of 0.001 to
            independent Student-t distributions with 3 degrees of freedom around the
            median of each target, 3 times as wide as the targets: a row far outside
            what the heads learned then has a finite log density that means something.
        marginals: Marginal engine for the Sklar route (a :class:`MarginalEngine`),
            used as is.  ``None`` (default) fits three built-in engines,
            :class:`QuantileNetworkEngine` (``"quantile"``),
            :class:`MixtureNetworkEngine` with ``n_components`` components
            (``"mixture"``) and with one component (``"gaussian"``: a heteroscedastic
            Gaussian per target), once each on the training rows and keeps the one
            with the larger mean held-out sum of marginal log densities
            :math:`\sum_j \log f_j(y_j \mid x)` on the complete validation rows (the
            rows the dependence ladder is selected on).  Only the chosen engine is
            refitted out of fold to produce the normal scores the dependence model is
            trained on.
        hidden_dim, n_blocks: Width of the residual networks of the heads, and their number of
            blocks.
        n_components: Mixture components of the mixture head and, per target, of the
            built-in :class:`MixtureNetworkEngine` of the Sklar route.
        rank: Rank of the Gaussian head's low-rank covariance; ``None`` uses a full
            covariance up to 32 targets and rank 8 beyond.
        max_epochs, patience, lr, weight_decay: Training budget per head (and per
            marginal engine of the Sklar route).  The network dependence rungs of the
            Sklar route keep their own epochs and patience (200/20 or 300/25), capped
            by these.
        batch_size: Minibatch size, or ``"auto"`` (default): 256, halved while an
            epoch would have fewer than 8 steps, down to 16 (below about 2,000 training
            rows), and doubled while it would take more than 400 steps, up to 4096
            (256 up to about 100,000 training rows, 4096 from about 800,000).
        val_fraction, conformal_fraction: Held-out shares for early stopping and
            stacking, and for conformal calibration, at most 20,000 rows each.
        cv: ``None`` (default): one split, as described below.  An integer
            :math:`K \ge 2`: cross-fitting for small data sets, see
            **Cross-fitting** below.  ``K`` fits instead of one.
        recalibrate: Fit the per-target scale recalibration, on 5% of the rows.
        clip_features: Clamp every feature to the range seen in the training rows
            before it enters the networks (default).  A network has no information
            beyond that range and extrapolates arbitrarily: one test row with a
            feature 178 standard deviations out (a sensor glitch in a river-flow
            data set) had a log density of :math:`-10^{11}` without it.  Rows inside
            the range are untouched; the clamp is applied to calibration and test
            rows alike, so the coverage statement of :meth:`region` is unchanged.
        score: Conformity score of :meth:`region`. Default: the choice of
            :class:`~torchregress.joint.JointConformal`.
        n_members: Independently initialised copies of each network head (Gaussian,
            mixture, flow), averaged with equal weights: a deep ensemble
            (Lakshminarayanan et al. 2017).  ``None`` (default) means 3 for
            ``method="auto"`` and 1 for a single named head or with ``cv``.  With more
            than one copy the head's predictive is a mixture of its copies (a Gaussian
            head is then no longer a single Gaussian); stacking is across head types.
            The Sklar and energy heads always have one copy.
        device: Training device (default: CUDA when available, else CPU).
        seed: Seed for splits, initialisation and shuffling.

    Missing targets (``NaN`` in ``Y``) are integrated out exactly by the Gaussian and
    mixture heads.  The flow head needs complete rows, so ``"auto"`` leaves it out when
    targets are missing; it also leaves it out beyond 32 targets, where its cost has not
    been measured (``method="flow"`` has no such limit).

    **The energy head** (``method="energy"``, engression; Shen and Meinshausen 2024)
    is a network :math:`g(x, \varepsilon)`, :math:`\varepsilon \sim \mathcal N(0, I_d)`,
    trained to minimise the energy score (Gneiting and Raftery 2007) of two draws per row,

    .. math::
        \tfrac12 \lVert y - g_1 \rVert + \tfrac12 \lVert y - g_2 \rVert
        - \tfrac12 \lVert g_1 - g_2 \rVert .

    It assumes no density family and draws in one forward pass, but has no density:
    its predictive is draws only (``has_density`` is ``False``), so there is no log
    score and no latent region, and recalibration uses the variance objective.
    :meth:`region` smooths the draws.  With missing targets the norms run
    over the observed coordinates of each row: that is the energy score of the
    predictive marginal of the observed sub-vector, a proper score for that marginal
    (not for the joint), so the head is fitted on every row in that sense.  Early
    stopping uses the validation energy score with the same noise every epoch.

    **How** ``fit`` **splits the rows.**  A random permutation (from ``seed``) gives
    ``round(val_fraction * N)`` validation rows (early stopping and stacking),
    5% recalibration rows and ``round(conformal_fraction * N)`` conformal rows (each
    at least 8 and at most 20,000); the rest (75% with the defaults, 94% at a million
    rows) trains the heads.  :meth:`calibrate` replaces the conformal rows with data
    you supply.

    **Cross-fitting** (``cv=K``).  One seeded permutation cuts the ``N`` rows into
    ``K`` folds (sizes differ by at most one).  Fold model :math:`k` is fitted on the
    other ``K - 1`` folds, with its own standardisation, feature clamp, defensive
    component and an inner validation split for early stopping: it never sees fold
    :math:`k`.  No recalibration or conformal rows are held out.  Then:

    * **Stacking** maximises the out-of-fold log density of every row (each row scored
      by the fold model that did not see it).
    * **Prediction**: :meth:`predict` is the equal-weight average of the ``K``
      stacked fold predictives, one flat mixture whose components carry the
      recalibration of their fold.
    * **Recalibration**: one :class:`~torchregress.joint.ScaleRecalibrator` fitted
      on the out-of-fold predictive of every complete row and applied to every
      fold model, each scaled about its own center.  No rows are left to accept or
      reject the factors on: factors within 2% of one are skipped, and with a
      density the ``"nll"`` objective never returns factors that score worse
      than leaving the predictive alone on those rows (an in-sample statement).
    * **Regions**: cross-conformal (:meth:`region`).  The fold models used for its
      scores are stacked with their own inner-validation weights and not
      recalibrated, so that fold model :math:`k` depends on no row of fold
      :math:`k`, as the guarantee requires.  The training rows are kept on the
      estimator to compute the out-of-fold scores.

    The cost is ``K`` fits and ``K`` times the scoring work at :meth:`region`.

    Attributes:
        members_: Names of the fitted heads.
        weights_: Their stacking weights.
        validation_log_score_: Mean validation log density per head (out of fold with
            ``cv``), in the units of the data: comparable with
            ``predict(X).log_prob(Y).mean()`` before the defensive component and the
            recalibration, and over the observed targets when targets are missing.
            Heads with a density only.
        validation_energy_score_: Mean validation energy score (lower is better) of
            each head without a density (``"energy"``), in the units of the data and
            over the observed targets of each row, from fixed draws (16 per row).
        n_train_, n_val_, n_recal_, n_conformal_: Rows in each split
            (``n_conformal_`` follows :meth:`calibrate`).  With ``cv``: the
            training and inner validation rows of one fold model (the smallest
            over the folds), and ``N`` recalibration and conformal rows (every row,
            out of fold).
        folds_: Fold of each training row ``[N]`` (``cv`` only, else ``None``).
        batch_size_: Minibatch size used by :meth:`fit`.
        n_parameters_: Number of network parameters of the fitted model: every copy of
            every head, of every fold model.
        scale_: Per-target recalibration factors in use, ones where the recalibration did
            not help (``None`` when not fitted).
        marginal_engine_: Name of the marginal engine the Sklar route uses (``"quantile"``,
            ``"mixture"``, ``"gaussian"``, or the class name of yours).
        marginal_scores_: Mean held-out sum of marginal log densities of each marginal
            engine of the Sklar route, in the units of the data, on the complete
            validation rows.
        dependence_: Name of the dependence rung the Sklar route uses.
        dependence_scores_: Validation log score of each dependence rung.
        fold_choices_: Choices of the Sklar route in each fold model of ``cv``:
            ``{"marginal_engine": [...], "dependence": [...]}``.  ``marginal_engine_`` and
            ``dependence_`` are then the most frequent choice, and ``marginal_scores_`` and
            ``dependence_scores_`` means over the fold models.

    Example:
        >>> import torch
        >>> from torchregress.joint import JointRegressor
        >>> _ = torch.manual_seed(0)
        >>> x = torch.rand(400, 2)
        >>> e = torch.randn(400, 2)
        >>> noise = 0.3 * torch.stack([e[:, 0], 0.8 * e[:, 0] + 0.6 * e[:, 1]], -1)  # correlated
        >>> y = x + noise
        >>> model = JointRegressor("gaussian", hidden_dim=32, max_epochs=20, device="cpu")
        >>> model = model.fit(x, y)
        >>> dist = model.predict(x[:5])  # a joint predictive per row
        >>> dist.sample((100,)).shape  # draws first: [S, n, d]
        torch.Size([100, 5, 2])
        >>> region = model.region(x[:5], alpha=0.1)  # a 90% region per row
        >>> region.contains(y[:5]).shape
        torch.Size([5])
    """

    _fitted_by = "n_features_in_"

    def __init__(
        self,
        method: Method = "auto",
        *,
        marginals: Optional[MarginalEngine] = None,
        hidden_dim: int = 128,
        n_blocks: int = 2,
        n_components: int = 5,
        rank: Optional[int] = None,
        max_epochs: int = 300,
        patience: int = 30,
        batch_size: Union[int, Literal["auto"]] = "auto",
        lr: float = 2e-3,
        weight_decay: float = 1e-5,
        val_fraction: float = 0.1,
        conformal_fraction: float = 0.1,
        cv: Optional[int] = None,
        recalibrate: bool = True,
        clip_features: bool = True,
        score: Optional[ConformalScore] = None,
        n_members: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        seed: int = 0,
    ) -> None:
        if method not in get_args(Method):
            raise ValueError(f"unknown method {method!r}: choose from {get_args(Method)}")
        if min(val_fraction, conformal_fraction) <= 0 or val_fraction + conformal_fraction > 0.8:
            raise ValueError("held-out fractions must be positive and sum to at most 0.8")
        for name, value, low in (
            ("batch_size", None if batch_size == "auto" else batch_size, 1),
            ("cv", cv, 2),
            ("n_members", n_members, 1),
        ):
            whole = isinstance(value, (int, float)) and not isinstance(value, bool)
            if value is not None and not (whole and value == int(value) and value >= low):
                raise ValueError(f"{name} must be an integer of at least {low}, got {value!r}")
        if not (score is None or isinstance(score, ConformalScore)):
            raise TypeError(f"score must be a ConformalScore, got {score!r}")
        self.method: Method = method
        self.marginals = marginals
        self.hidden_dim, self.n_blocks = int(hidden_dim), int(n_blocks)
        self.n_components, self.rank = n_components, rank
        self.max_epochs, self.patience, self.batch_size = max_epochs, patience, batch_size
        self.lr, self.weight_decay = lr, weight_decay
        self.val_fraction, self.conformal_fraction = val_fraction, conformal_fraction
        self.cv, self.recalibrate, self.clip_features = cv, recalibrate, clip_features
        self.score_fn, self.n_members, self.device, self.seed = score, n_members, device, int(seed)

        self.members_: list[str] = []
        self.weights_: Optional[Tensor] = None
        self.validation_log_score_: dict[str, float] = {}
        self.validation_energy_score_: dict[str, float] = {}
        self.marginal_engine_: Optional[str] = None
        self.marginal_scores_: dict[str, float] = {}
        self.dependence_: Optional[str] = None
        self.dependence_scores_: dict[str, float] = {}
        self.fold_choices_: dict[str, list[str]] = {}
        self.folds_: Optional[Tensor] = None
        self.scale_: Optional[Tensor] = None
        self.batch_size_: Optional[int] = None
        self.n_features_in_: Optional[int] = None
        self.n_targets_: Optional[int] = None
        self.n_train_: Optional[int] = None
        self.n_val_: Optional[int] = None
        self.n_recal_: Optional[int] = None
        self.n_conformal_: Optional[int] = None
        self._stacks: list[_Stack] = []  # one, or one per fold of cv
        self._recalibrator: Optional[ScaleRecalibrator] = None
        # Rows that calibrate regions. Cross-conformal: every training row, scored by the
        # fold model that did not see it.
        self._conformal: Optional[_Table] = None
        self._cross = False
        self._calibrated: dict[Any, Any] = {}  # what region() has computed from them

    # ----------------------------------------------------------------- fit
    def fit(self, X: ArrayLike, Y: ArrayLike) -> JointRegressor:
        """Fit on features ``X [N, p]`` and targets ``Y [N, d]`` (``NaN`` = missing).

        ``X`` and ``Y`` are tensors, NumPy arrays, nested lists, or pandas or polars
        frames with numeric columns; a one-dimensional ``Y`` is a single target.
        The networks work on standardized values in single precision, and the
        predictions have the units and the precision of ``Y``.
        Deterministic for a given ``seed``; the caller's torch RNG state is left as
        it was.  ``±inf`` in ``Y`` is an error (only ``NaN`` marks a missing target).
        """
        data = _Table.read(X, Y)
        n, d = data.y.shape
        if not bool(data.observed.any(0).all()):
            raise ValueError("every target needs at least one observed value")
        if n < 50:
            raise ValueError("at least 50 rows are needed to hold out calibration splits")
        if self.cv is not None and self.cv > n:
            raise ValueError(f"cv = {self.cv} exceeds the {n} rows: every fold needs a row")
        names = self._member_names(d, not bool(data.complete.all()))
        self.n_features_in_, self.n_targets_ = data.x.shape[1], d
        with seeded(self.seed):
            scores = (
                self._fit_split(data, names) if self.cv is None else self._fit_folds(data, names)
            )
        self._calibrated = {}
        self._report(names, scores)
        return self

    def _member_names(self, d: int, has_missing: bool) -> list[str]:
        if self.method != "auto":
            if self.method == "flow" and has_missing:
                warnings.warn(
                    "the flow head needs complete rows: rows with missing targets are dropped",
                    UserWarning,
                    stacklevel=3,
                )
            return [self.method]
        names = ["gaussian", "mixture"]
        if not has_missing:
            names += ["sklar", "flow"] if d <= _AUTO_FLOW_MAX_TARGETS else ["sklar"]
        return names

    def _held_out(self, fraction: float, n: int) -> int:
        """Rows of a held-out split of ``n`` rows."""
        return min(_MAX_HOLDOUT, max(8, round(fraction * n)))

    def _fit_split(self, data: _Table, names: list[str]) -> Tensor:
        """One split of the rows; returns the scores of its validation rows."""
        n, generator = len(data.x), torch.Generator().manual_seed(self.seed)
        fractions = (self.val_fraction, _RECAL_FRACTION, self.conformal_fraction)
        sizes = [self._held_out(fraction, n) for fraction in fractions]
        sizes[1] *= self.recalibrate
        order = torch.randperm(n, generator=generator)
        val, recal, conformal, rows = order.split([*sizes, n - sum(sizes)])
        stack = _Stack(self, data, names, rows, val, seed=self.seed, generator=generator)
        self._stacks, self.weights_, self.folds_ = [stack], stack.weights, None
        self._recalibrate(data, [recal], check=val)
        self._conformal, self._cross = data.rows(conformal), False
        self.n_recal_, self.n_conformal_ = len(recal), len(conformal)
        return stack.scores

    def _fit_folds(self, data: _Table, names: list[str]) -> Tensor:
        """``K`` fold models; returns the out-of-fold scores of every row."""
        assert self.cv is not None
        n = len(data.x)
        order = torch.randperm(n, generator=torch.Generator().manual_seed(self.seed))
        folds = torch.empty(n, dtype=torch.long)
        scores = torch.empty(n, len(names), dtype=torch.float64)
        self._stacks, held = [], [order[k :: self.cv].sort().values for k in range(self.cv)]
        for k, rows in enumerate(held):
            folds[rows] = k
        for k in range(self.cv):
            seed = self.seed + 1009 * (k + 1)
            generator = torch.Generator().manual_seed(seed)
            rest = (folds != k).nonzero().squeeze(1)
            rest = rest[torch.randperm(len(rest), generator=generator)]
            val, rows = rest.tensor_split([self._held_out(self.val_fraction, len(rest))])
            stack = _Stack(self, data, names, rows, val, seed=seed, generator=generator)
            scores[held[k]] = stack.row_scores(data.rows(held[k]))
            self._stacks.append(stack)
        self.weights_, self.folds_ = _stacking_weights(scores), folds
        self._recalibrate(data, held)
        # A copy of X: region() reads these rows later, and the caller may change theirs.
        self._conformal, self._cross = data._replace(x=data.x.clone()), True
        self.n_recal_ = self.n_conformal_ = n
        return scores

    def _recalibrate(
        self, data: _Table, held: Sequence[Tensor], check: Optional[Tensor] = None
    ) -> None:
        """Fit the scale factors on the complete rows ``held[k]`` that stack ``k`` did not see.

        They are dropped when all are within 2% of one, which changes nothing that matters
        (and saves the center of every later predictive), or when they do not improve the
        score of the ``check`` rows, which the recalibrator has not seen.
        """
        self._recalibrator = self.scale_ = None
        if not self.recalibrate:
            return
        blocks, targets = [], []
        for stack, index in zip(self._stacks, held):
            rows = data.rows(index[data.complete[index]])
            if len(rows.x):
                blocks.append(stack.predictive(rows.x, self.weights_))
                targets.append(rows.y)
        if sum(map(len, targets)) < 8:
            return
        base = blocks[0] if len(blocks) == 1 else _Blocks(blocks)
        objective: Literal["nll", "variance"] = "nll" if base.has_density else "variance"
        recalibrator = ScaleRecalibrator(objective).fit(base, torch.cat(targets))
        assert recalibrator.scale_ is not None
        scale = recalibrator.scale_.cpu()
        useful = float(scale.log().abs().max()) > 0.02
        if useful and check is not None:
            rows = data.rows(check[data.complete[check]])
            if len(rows.x) >= 8:
                before = self._stacks[0].predictive(rows.x, self.weights_)
                after = recalibrator(before)
                useful = _mean_score(after, rows.y, self.seed) > _mean_score(
                    before, rows.y, self.seed
                )
        self._recalibrator = recalibrator if useful else None
        self.scale_ = scale if useful else torch.ones_like(scale)

    def _report(self, names: list[str], scores: Tensor) -> None:
        """The fitted attributes that describe the stacks."""
        stacks = self._stacks
        self.members_ = names
        means = dict(zip(names, scores.nanmean(0).tolist()))
        self.validation_log_score_ = {k: v for k, v in means.items() if k != "energy"}
        self.validation_energy_score_ = {k: v for k, v in means.items() if k == "energy"}
        self.n_train_, self.n_val_ = min(s.n_train for s in stacks), min(s.n_val for s in stacks)
        self.batch_size_ = max(s.batch_size for s in stacks)
        sklar = [cast(_SklarHead, s.heads["sklar"][0]) for s in stacks if "sklar" in s.heads]
        engines = [head.engine_name for head in sklar]
        rungs = [head.dependence.name for head in sklar]
        self.marginal_engine_, self.dependence_ = _most_frequent(engines), _most_frequent(rungs)
        self.marginal_scores_ = _mean_tables([head.marginal_scores for head in sklar])
        self.dependence_scores_ = _mean_tables([head.dependence_scores for head in sklar])
        self.fold_choices_ = {}
        if self.cv is not None and sklar:
            self.fold_choices_ = {"marginal_engine": engines, "dependence": rungs}

    @property
    def n_parameters_(self) -> int:
        if not self._stacks:
            raise RuntimeError("Call fit() first.")
        return sum(stack.n_parameters for stack in self._stacks)

    # ------------------------------------------------------------- predict
    def predict(self, X: ArrayLike) -> JointPredictive:
        """Joint predictive distributions for the rows of ``X`` (data units, recalibrated).

        ``X [n, p]`` must be finite, as at :meth:`fit`: a row with a ``NaN`` feature
        has no prediction, and an error says so rather than a ``NaN`` density later.
        """
        return self._predict(self._features(X))

    def _predict(self, x: Tensor) -> JointPredictive:
        parts = [stack.predictive(x, self.weights_) for stack in self._stacks]
        if self._recalibrator is not None:
            parts = [self._recalibrator(part) for part in parts]
        return _average(parts)

    def _features(self, X: ArrayLike) -> Tensor:
        """Features of new rows as a finite ``[n, p]`` tensor on the CPU."""
        if self.n_features_in_ is None:
            raise RuntimeError("Call fit() first.")
        x, p = _float_tensor(X, "X"), self.n_features_in_
        if x.dim() != 2 or x.shape[1] != p:
            hint = "; for a single row pass X[None]" if x.shape == (p,) else ""
            raise ValueError(f"X must be [n, {p}], got {tuple(x.shape)}{hint}")
        bad = int((~torch.isfinite(x).all(1)).sum())
        if bad:
            raise ValueError(f"X must be finite: {bad} of {len(x)} rows hold NaN or inf")
        return x

    # -------------------------------------------------------------- region
    def calibrate(self, X: ArrayLike, Y: ArrayLike) -> JointRegressor:
        r"""Replace the conformal rows with calibration data ``X [N, p]``, ``Y [N, d]``.

        For example fresh simulations.  These rows must **not** have been used to
        fit the model (training, validation or recalibration): the coverage
        guarantee of :meth:`region` rests on their exchangeability with test
        rows under the fitted model.  ``NaN`` marks a missing target (``±inf`` is
        an error).  Returns ``self``.

        With ``cv`` the external rows replace the cross-conformal calibration:
        :meth:`region` is then the split conformal region of the averaged
        predictive of :meth:`predict` on these rows, with the
        :math:`1 - \alpha` guarantee (refit to go back to cross-conformal).
        """
        if self.n_features_in_ is None:
            raise RuntimeError("Call fit() first.")
        data = _Table.read(X, Y)
        if data.x.shape[1] != self.n_features_in_ or data.y.shape[1] != self.n_targets_:
            raise ValueError(
                f"X must have {self.n_features_in_} columns and Y {self.n_targets_}, "
                f"got {data.x.shape[1]} and {data.y.shape[1]}"
            )
        if len(data.x) < 1:
            raise ValueError("at least one calibration row is needed")
        self._conformal, self._cross = data._replace(x=data.x.clone()), False
        self._calibrated = {}
        self.n_conformal_ = len(data.x)
        return self

    def region(
        self,
        X: ArrayLike,
        alpha: Union[float, Sequence[float]] = 0.1,
        *,
        interest: Optional[Sequence[int]] = None,
    ) -> JointRegion:
        r"""Conformal prediction region for the rows of ``X``.

        Without missing targets in the conformal rows, the region has
        :math:`P(Y \in R(X)) \ge 1 - \alpha` for a test pair exchangeable with
        the conformal pairs.

        **Score.**  Unless the estimator was given one, a Gaussian predictive gets
        :class:`~torchregress.joint.MahalanobisScore`, whose ellipsoids are the
        highest-density regions, computed exactly.  Every other predictive
        (mixture, flow, Sklar, stack, draws) gets
        :class:`~torchregress.joint.HPDScore`: the highest-density set, the
        smallest region at a given coverage when the model is right, which follows
        multimodal predictives (a latent ball pulled back through a flow can be
        several times larger).  HPD costs ``n_samples`` draws and densities per
        row; pass ``score=LatentScore()`` to the estimator for the fast choice on
        flows.  ``region.score`` is the score used.

        With missing targets in the conformal rows, two calibrations are kept:

        * ``region.contains(y)`` (no mask, complete test rows) is calibrated on
          the complete conformal rows only, so
          :math:`P(Y \in R(X) \mid \text{row complete}) \ge 1 - \alpha` when the
          complete conformal rows and the test row are exchangeable (for
          example when targets are missing completely at random).  Volumes,
          samples and boxes refer to this region.
        * ``region.contains(y, mask=m)`` uses the masked calibration on every
          conformal row (the :math:`\chi^2`-scaled
          :class:`~torchregress.joint.MahalanobisScore` of the observed
          sub-vector, Braun et al. 2025), whose guarantee holds for test rows
          whose missingness is generated by the same mechanism as in the
          conformal rows.  It is *not* a guarantee for complete rows passed
          with an all-true mask.

        **Cross-conformal** (``cv=K``, no :meth:`calibrate`).  Every training row
        :math:`i` is scored by the fold model that did not see it,
        :math:`s_i = s(\hat p_{k(i)}(\cdot \mid x_i), y_i)`; a candidate
        :math:`y` at :math:`x` gets the ``K`` scores
        :math:`t_k(y) = s(\hat p_k(\cdot \mid x), y)` and

        .. math::
            R_\alpha(x) = \Big\{ y : \frac{1 + \sum_{i=1}^N
            \mathbf 1[s_i \ge t_{k(i)}(y)]}{N + 1} > \alpha \Big\}

        (Vovk 2015), a :class:`~torchregress.joint.CrossConformalRegion`.  For
        exchangeable rows Barber et al. (2021, Theorem 4 and Remark 1) prove
        :math:`P(Y \in R_\alpha(X)) \ge 1 - 2\alpha - \min\{2(1 - 1/K)/(N/K + 1),
        (1 - K/N)/(K + 1)\}`, not :math:`1 - \alpha`; realised coverage is
        typically close to :math:`1 - \alpha`.  The score is chosen per fold
        predictive as above (``region.score.bases``, one per fold) with the same number of
        draws for training and test rows.  With missing targets the two calibrations
        above (complete rows; ``contains(y, mask=)``) are kept, from out-of-fold
        scores and with this weaker bound in place of :math:`1 - \alpha`.

        Calibration scores are computed once and kept for later calls.

        Args:
            X: Features ``[n, p]``.
            alpha: Miscoverage level(s).
            interest: Targets of interest.  The region is then built for that
                sub-vector, with the other (nuisance) targets integrated out of the
                predictive before calibration.

        Raises:
            ValueError: when there are too few complete calibration rows for ``alpha``
                (fewer than :math:`1/\alpha - 1`): the region would be the whole target
                space.
        """
        x = self._features(X)
        assert self._conformal is not None
        dims = None if interest is None else target_index(interest, self._conformal.y.shape[1])
        rows = self._conformal.targets(dims)
        lowest = min(alpha_levels(alpha)[0])
        n_complete, need = int(rows.complete.sum()), rows_needed(lowest)
        if n_complete < need:
            more = ", fit with cv=5 to calibrate on every row, or call calibrate() with more rows"
            raise ValueError(
                f"only {n_complete} complete calibration rows (every target observed); a region "
                f"at alpha = {lowest} needs at least {need}: raise alpha"
                + ("" if self._cross else more)
            )
        # Rows with missing targets calibrate a second region, for test rows with a mask.
        masked = self.score_fn or MahalanobisScore()
        if n_complete == len(rows.x) or not masked.supports_mask:
            masked = None
        return (self._cross_region if self._cross else self._split_region)(
            x, rows, alpha, dims, masked
        )

    def _split_region(
        self,
        x: Tensor,
        rows: _Table,
        alpha: Union[float, Sequence[float]],
        dims: Optional[list[int]],
        masked: Optional[ConformalScore],
    ) -> JointRegion:
        """Split conformal region of :meth:`predict`, calibrated on held-out rows."""

        def predict(x: Tensor) -> JointPredictive:
            pred = self._predict(x)
            return pred if dims is None else pred.marginal(dims)

        key = (alpha_levels(alpha), dims and tuple(dims), self.score_fn)
        if key not in self._calibrated:
            complete = rows.rows(rows.complete)
            pred = predict(complete.x)
            fitted = [JointConformal(alpha, self.score_fn)._calibrate(pred, complete.y)]
            if masked is not None:
                conformal = JointConformal(alpha, masked)
                fitted.append(conformal._calibrate(predict(rows.x), rows.y, mask=rows.observed))
            self._calibrated[key] = fitted
        test = predict(x)
        region, *mask_region = [fit.region(test) for fit in self._calibrated[key]]
        if mask_region:
            region.mask_region = mask_region[0]
        return region

    def _cross_region(
        self,
        x: Tensor,
        rows: _Table,
        alpha: Union[float, Sequence[float]],
        dims: Optional[list[int]],
        masked: Optional[ConformalScore],
    ) -> JointRegion:
        """Cross-conformal region from the out-of-fold scores of the training rows."""
        assert self.folds_ is not None
        folds = self.folds_

        def predict(k: int, x: Tensor) -> JointPredictive:
            # With its own weights and no recalibration, fold model k depends on no row of
            # fold k.
            pred = self._stacks[k].predictive(x)
            return pred if dims is None else pred.marginal(dims)

        def out_of_fold(scores: list[ConformalScore], keep: Tensor, mask: bool) -> list[Tensor]:
            out = []
            for k, score in enumerate(scores):
                fold = rows.rows(keep & (folds == k))
                observed = fold.observed if mask else None
                values = (
                    score.score(predict(k, fold.x), fold.y, observed)
                    if len(fold.x)
                    else fold.x[:, 0]
                )
                out.append(values.cpu())
            return out

        key = (dims and tuple(dims), self.score_fn)
        if key not in self._calibrated:
            # Chosen per fold model: their stacks may differ.
            folds_of = (predict(k, rows.x[:1]) for k in range(len(self._stacks)))
            scores = [self.score_fn or default_score(pred) for pred in folds_of]
            fitted = [(scores, out_of_fold(scores, rows.complete, False), False)]
            if masked is not None:
                scores = [masked] * len(self._stacks)
                fitted.append((scores, out_of_fold(scores, rows.observed.any(1), True), True))
            self._calibrated[key] = fitted
        tests = [predict(k, x) for k in range(len(self._stacks))]
        proposal = _average(tests)
        region, *mask_region = [
            CrossConformalRegion(proposal, scores, alpha, tests, values, masked=mask)
            for scores, values, mask in self._calibrated[key]
        ]
        if mask_region:
            region.mask_region = mask_region[0]
        return region
