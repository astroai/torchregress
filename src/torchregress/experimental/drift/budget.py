"""Conformal thresholds that stay valid under a declared amount of conditional drift.

Weighted conformal prediction (Tibshirani et al. 2019) corrects a change in the
input distribution ``p(x)``.  No weights of ``x`` can see a change in
``p(y | x)``: that drift is not identifiable from unlabelled inputs, so every
guarantee about it needs a declared budget.  This module turns a budget into a
conformal threshold.

1. A :class:`DriftBudget` names a family of targets around the source and its
   size: an averaged KL, chi-square or total-variation ball on ``p(y | x)``, a
   bounded odds tilt, or a Lévy–Prokhorov ball on the score distribution.
2. Its worst-case coverage function ``g`` maps the coverage ``beta`` that a
   threshold has under the source to the coverage it keeps under every target
   in the family.  :class:`DriftRobustConformal` runs split or weighted
   conformal at ``beta = g^{-1}(1 - alpha)`` (Cauchois et al. 2024).
3. A weight box ``l_i <= w_i <= u_i`` replaces exact weights when the weights
   are only known to lie in an interval: selection that depends on ``y`` (the
   marginal sensitivity model, Jin, Ren and Candès 2023: with a propensity
   ``e(x)`` of being labelled whose odds may be off by a factor ``gamma``, the
   unlabelled rows have ``w = (1/e - 1) / gamma`` to ``(1/e - 1) * gamma``) or
   estimated density ratios with confidence bounds (Jonkers and Ziegel 2026).
   The worst case over the box is one sort and two prefix sums, and it
   composes with any budget.

Every output is a threshold or a band; ``+inf`` means the requested coverage
cannot be certified at this sample size, budget and test weight.
:meth:`DriftRobustConformal.breakdown_budget` reports where that happens, and
:meth:`DriftRobustConformal.statement` lists the assumptions in words.

Conventions: KL in nats; chi-square is Pearson's, ``f(t) = (t - 1)^2``; TV is
the total-variation distance ``sup_A |Q(A) - P(A)|`` (half the L1 distance);
the odds tilt bounds ``dQ_{Y|X=x} / dP_{Y|X=x}`` within a factor ``Lambda``
over ``y`` at every ``x`` (the density-ratio class of DeRobertis and Hartigan
1981).  These are research-track APIs: validated by the tests in
``tests/experimental/test_drift.py``, not yet library defaults.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
from scipy.special import betaincinv
from torch import Tensor

from torchregress._parameters import Shown
from torchregress._rows import not_fitted
from torchregress.conformal._outputs import rounding
from torchregress.conformal._thresholds import _ROUND_OFF, finite_sample_quantile
from torchregress.utils.numerics import as_float, as_like, to_f64, to_tensor

__all__ = [
    "DriftBudget",
    "DriftRobustConformal",
    "DriftStatement",
]

BudgetFamily = Literal["none", "kl", "chi2", "tv", "odds_tilt", "levy_prokhorov"]
_FAMILIES: tuple[str, ...] = ("none", "kl", "chi2", "tv", "odds_tilt", "levy_prokhorov")
_BISECTION_STEPS = 120

WeightBox = tuple[Tensor, Tensor]


# ---------------------------------------------------------------------------
# Worst-case coverage functions (float64 tensors)
# ---------------------------------------------------------------------------


def _kl_bernoulli(z: Tensor, beta: Tensor) -> Tensor:
    """``KL(Bern(z) || Bern(beta))`` in nats, with ``0 log 0 = 0``."""
    zeros = torch.zeros_like(z)
    t1 = torch.where(z > 0, z * (torch.log(z) - torch.log(beta)), zeros)
    t2 = torch.where(z < 1, (1 - z) * (torch.log1p(-z) - torch.log1p(-beta)), zeros)
    return t1 + t2


def _kl_worst_case(beta: Tensor, rho: float) -> Tensor:
    """Smallest ``z`` in ``[0, beta]`` with ``KL(Bern(z) || Bern(beta)) <= rho``.

    Bisection; returns the lower end, so the bound is never above the exact
    value (conservative by at most one bisection step, below float64 ulp).
    """
    if math.isinf(rho):
        return torch.where(beta >= 1, torch.ones_like(beta), torch.zeros_like(beta))
    zero_ok = -torch.log1p(-beta) <= rho
    lo = torch.zeros_like(beta)
    hi = beta.clone()
    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        bad = _kl_bernoulli(mid, beta) > rho
        lo = torch.where(bad, mid, lo)
        hi = torch.where(bad, hi, mid)
    return torch.where(zero_ok, torch.zeros_like(beta), lo)


def _kl_effective_alpha(alpha: float, rho: float) -> float:
    """``a = 1 - beta`` with ``KL(Bern(1 - alpha) || Bern(1 - a)) = rho``, ``a < alpha``.

    Solved in ``log a`` so that tiny levels (large ``rho``) keep full relative
    precision.  Returns the smaller end of the bracket (conservative).
    """
    if rho == 0.0:
        return alpha
    if math.isinf(rho):
        return 0.0
    c = 1.0 - alpha

    def kl_at(log_a: float) -> float:
        a = math.exp(log_a)
        return c * (math.log(c) - math.log1p(-a)) + alpha * (math.log(alpha) - log_a)

    hi = math.log(alpha)  # KL = 0 <= rho
    # KL >= alpha log(alpha / a) + c log c, so this end has KL > rho.
    lo = hi - (rho - c * math.log(c)) / alpha - 1.0
    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if kl_at(mid) > rho:
            lo = mid
        else:
            hi = mid
    return math.exp(lo)


def _worst_case(family: str, value: float, beta: Tensor) -> Tensor:
    """Worst-case target coverage ``g(beta)`` for a level-type budget (float64)."""
    beta = beta.clamp(0.0, 1.0)
    if family == "none":
        return beta
    if family == "kl":
        return _kl_worst_case(beta, value)
    if family == "chi2":
        if math.isinf(value):
            return torch.where(beta >= 1, torch.ones_like(beta), torch.zeros_like(beta))
        return (beta - torch.sqrt(value * beta * (1.0 - beta))).clamp_min(0.0)
    if family in ("tv", "levy_prokhorov"):
        return (beta - value).clamp_min(0.0)
    if family == "odds_tilt":
        if math.isinf(value):
            return torch.where(beta >= 1, torch.ones_like(beta), torch.zeros_like(beta))
        return beta / (beta + value * (1.0 - beta))
    raise ValueError(f"unknown budget family {family!r}")


def _effective_alpha(family: str, value: float, alpha: float) -> float:
    """``1 - g^{-1}(1 - alpha)``; ``0.0`` when no finite set has the guarantee."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if family == "none":
        return alpha
    if family == "kl":
        return _kl_effective_alpha(alpha, value)
    if family == "chi2":
        if value == 0.0:
            return alpha
        if math.isinf(value):
            return 0.0
        # 1 - beta for the larger root of (beta - c)^2 = rho beta (1 - beta),
        # rationalised so that it never cancels.
        root = math.sqrt(value * value + 4.0 * value * alpha * (1.0 - alpha))
        return 2.0 * alpha * alpha / (2.0 * alpha + value + root)
    if family in ("tv", "levy_prokhorov"):
        if value == 0.0:
            return alpha
        return max(alpha - value, 0.0)
    if family == "odds_tilt":
        if value == 1.0:
            return alpha
        if math.isinf(value):
            return 0.0
        return alpha / (alpha + (1.0 - alpha) * value)
    raise ValueError(f"unknown budget family {family!r}")


def _budget_for_level(family: str, beta: Tensor, coverage: float) -> Tensor:
    """Largest budget of ``family`` whose required level is at most ``beta``.

    ``NaN`` where ``beta < coverage`` (no budget, not even zero, is certified);
    ``+inf`` where every budget is (``beta = 1``).
    """
    c = float(coverage)
    a = 1.0 - c
    beta = beta.to(torch.float64)
    nan = torch.full_like(beta, float("nan"))
    ok = beta >= c
    b = beta.clamp(c, 1.0)
    if family == "kl":
        val = _kl_bernoulli(torch.full_like(b, c), b)
    elif family == "chi2":
        val = (b - c) ** 2 / (b * (1.0 - b))
    elif family in ("tv", "levy_prokhorov"):
        val = b - c
    elif family == "odds_tilt":
        val = b * a / (c * (1.0 - b))
    else:
        raise ValueError("breakdown budgets need a budget family other than 'none'")
    val = torch.where(b >= 1.0, torch.full_like(b, float("inf")), val)
    if family in ("tv", "levy_prokhorov"):
        val = torch.where(b >= 1.0, b - c, val)
    return torch.where(ok, val, nan)


# ---------------------------------------------------------------------------
# DriftBudget
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriftBudget:
    r"""A declared family of targets around the source, and its size.

    Every target :math:`Q` of a family satisfies :math:`Q(A) \ge g(\tilde P(A))` for every
    event :math:`A`, where :math:`\tilde P = Q_X \times P_{Y \mid X}` is the source relation on
    the target inputs. A conformal set of source level :math:`\beta = g^{-1}(1 - \alpha)` then
    keeps :math:`1 - \alpha` on all of them (Cauchois et al. 2024). The class methods build the
    families:

    - :meth:`kl`: the KL divergence of :math:`p(y \mid x)`, averaged over the target inputs, is
      at most :math:`\rho` nats; :math:`g(\beta)` is the smallest :math:`z` with
      :math:`\mathrm{KL}(z \,\|\, \beta) \le \rho`.
    - :meth:`chi2`: the averaged Pearson divergence is at most :math:`\rho`;
      :math:`g(\beta) = \beta - \sqrt{\rho\, \beta (1 - \beta)}`.
    - :meth:`tv`: the total variation is at most :math:`\epsilon`;
      :math:`g(\beta) = \beta - \epsilon`.
    - :meth:`odds_tilt`: at every :math:`x` the density ratio varies by at most a factor
      :math:`\Lambda`; :math:`g(\beta) = \beta / (\beta + \Lambda (1 - \beta))`.
    - :meth:`levy_prokhorov`: the scores move by at most ``local``, except a fraction
      :math:`m` (``mass``) that may move anywhere; :math:`g(\beta) = \beta - m`, and the
      threshold grows by ``local``.
    - :meth:`none`: no drift.

    Without weights the inputs count as unchanged, and the first three cover any joint change of
    that size.

    Attributes:
        family: One of ``"none"``, ``"kl"``, ``"chi2"``, ``"tv"``,
            ``"odds_tilt"``, ``"levy_prokhorov"``.
        value: ``rho`` (KL in nats, chi-square), ``eps`` (TV), ``Lambda``
            (odds tilt, at least 1) or the global ``mass`` (Lévy–Prokhorov).
        local: Lévy–Prokhorov local radius in score units (0 otherwise).
    """

    family: BudgetFamily = "none"
    value: float = 0.0
    local: float = 0.0

    def __post_init__(self) -> None:
        if self.family not in _FAMILIES:
            raise ValueError(f"family must be one of {_FAMILIES}, got {self.family!r}")
        value = float(self.value)
        local = float(self.local)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "local", local)
        if math.isnan(value) or math.isnan(local):
            raise ValueError("budget values must not be NaN")
        if self.family != "levy_prokhorov" and local != 0.0:
            raise ValueError("only the Lévy–Prokhorov family has a local radius")
        if self.family == "none" and value != 0.0:
            raise ValueError("the 'none' budget has value 0")
        if self.family == "odds_tilt":
            if value < 1.0:
                raise ValueError(f"odds tilt Lambda must be >= 1, got {value}")
        elif value < 0.0:
            raise ValueError(f"budget value must be >= 0, got {value}")
        if self.family in ("tv", "levy_prokhorov") and value > 1.0:
            raise ValueError(f"{self.family} mass must be in [0, 1], got {value}")
        if local < 0.0 or math.isinf(local):
            raise ValueError(f"local radius must be finite and >= 0, got {local}")

    # -- constructors -----------------------------------------------------
    @classmethod
    def none(cls) -> DriftBudget:
        """No drift of ``p(y | x)``: plain split or weighted conformal."""
        return cls("none", 0.0)

    @classmethod
    def kl(cls, rho: float) -> DriftBudget:
        """Averaged KL ball, ``E_{Q_X} KL(Q_{Y|X} || P_{Y|X}) <= rho`` (nats)."""
        return cls("kl", rho)

    @classmethod
    def chi2(cls, rho: float) -> DriftBudget:
        """Averaged Pearson chi-square ball, ``f(t) = (t - 1)^2``."""
        return cls("chi2", rho)

    @classmethod
    def tv(cls, eps: float) -> DriftBudget:
        """Total-variation ball of radius ``eps`` (half the L1 distance)."""
        return cls("tv", eps)

    @classmethod
    def odds_tilt(cls, lam: float) -> DriftBudget:
        """At every ``x``, ``dQ_{Y|X}/dP_{Y|X}`` varies by at most a factor ``lam``."""
        return cls("odds_tilt", lam)

    @classmethod
    def levy_prokhorov(cls, *, local: float, mass: float) -> DriftBudget:
        """Scores move by at most ``local``; a fraction ``mass`` moves anywhere."""
        return cls("levy_prokhorov", mass, local)

    # -- maths ------------------------------------------------------------
    @property
    def is_zero(self) -> bool:
        """True when the budget allows no drift (same thresholds as no budget)."""
        null = 1.0 if self.family == "odds_tilt" else 0.0
        return self.value == null and self.local == 0.0

    @property
    def threshold_shift(self) -> float:
        """Amount added to the threshold (the Lévy–Prokhorov local radius)."""
        return self.local

    def with_value(self, value: float) -> DriftBudget:
        """Same family (and local radius) with another size."""
        if self.family == "none":
            raise ValueError("the 'none' budget has no size to change")
        return DriftBudget(self.family, value, self.local)

    def worst_case_coverage(self, beta: float | Tensor) -> float | Tensor:
        """Coverage kept under every target in the family, ``g(beta)``.

        For the Lévy–Prokhorov family this is the coverage of the threshold
        after the ``local`` shift is added.

        Args:
            beta: Source coverage, a float or a tensor in ``[0, 1]``.

        Returns:
            ``g(beta)`` of the same kind (a float64 tensor for tensor input).
        """
        if isinstance(beta, Tensor):
            return _worst_case(self.family, self.value, beta.to(torch.float64))
        t = torch.tensor([float(beta)], dtype=torch.float64)
        return float(_worst_case(self.family, self.value, t)[0])

    def effective_alpha(self, alpha: float) -> float:
        """Miscoverage to run a source conformal method at: ``1 - g^{-1}(1 - alpha)``.

        Any conformal predictor run at this level keeps coverage ``1 - alpha``
        under the budget (for Lévy–Prokhorov, after adding
        :attr:`threshold_shift` to its threshold).  ``0.0`` means no finite
        set can carry the guarantee (TV or Lévy–Prokhorov mass of at least
        ``alpha``).  A zero budget returns ``alpha`` exactly.
        """
        return _effective_alpha(self.family, self.value, float(alpha))

    def required_level(self, coverage: float) -> float:
        """Source level ``g^{-1}(coverage)``; ``1 - effective_alpha(1 - coverage)``."""
        return 1.0 - self.effective_alpha(1.0 - float(coverage))

    def budget_for_level(self, beta: float, coverage: float) -> float:
        """Largest budget of this family at which source level ``beta`` certifies ``coverage``.

        The inverse of :meth:`required_level` in the budget: ``KL(c || beta)``,
        ``(beta - c)^2 / (beta (1 - beta))``, ``beta - c`` (TV, and the
        Lévy–Prokhorov mass at this local radius) or
        ``beta (1 - c) / (c (1 - beta))`` (odds tilt).  ``NaN`` when
        ``beta < coverage``.
        """
        t = torch.tensor([float(beta)], dtype=torch.float64)
        return float(_budget_for_level(self.family, t, float(coverage))[0])

    def describe(self) -> str:
        """One line naming the family and size."""
        if self.family == "none":
            return "no drift of p(y | x)"
        if self.family == "kl":
            return f"KL divergence <= {self.value:g} nats (averaged over target inputs)"
        if self.family == "chi2":
            return f"chi-square divergence <= {self.value:g} (averaged over target inputs)"
        if self.family == "tv":
            return f"total-variation distance <= {self.value:g}"
        if self.family == "odds_tilt":
            return f"odds tilt <= {self.value:g} at every input"
        return f"Lévy–Prokhorov ball on the score: local {self.local:g}, mass {self.value:g}"


# ---------------------------------------------------------------------------
# Statement
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriftStatement:
    """What a calibrated :class:`DriftRobustConformal` guarantees, and under which assumptions.

    ``str(statement)`` is the guarantee in words.

    Attributes:
        requested_coverage: The coverage that was asked for, ``1 - alpha``.
        shift_budget: Size of the :class:`DriftBudget`, its ``value``.
        modulus_kind: Family of the budget, such as ``"kl"`` or ``"tv"``.
        local_radius: Local radius of a Lévy–Prokhorov budget, 0 for the others.
        budget_description: The budget in words.
        weights: Where the weights of the calibration rows come from, ``"none"`` without any.
        guarantee: ``"marginal"`` or ``"calibration-conditional"``.
        calibration_conditional: Probability that a calibration set misses the coverage, for
            the second kind of guarantee.
        n_calibration: Number of calibration scores.
        source_level: Coverage under the source that keeps the requested one under the drift.
        threshold: Largest score inside a set.
        assumptions: What the guarantee rests on, one sentence each.
        status: ``"vacuous"`` when the threshold is infinite.
    """

    requested_coverage: float
    shift_budget: float
    modulus_kind: str
    local_radius: float
    budget_description: str
    weights: str
    guarantee: str
    calibration_conditional: float | None
    n_calibration: int
    source_level: float
    threshold: float
    assumptions: tuple[str, ...]
    status: str

    def __str__(self) -> str:
        if self.guarantee == "marginal":
            head = f"Coverage >= {self.requested_coverage:.4g}"
        else:
            head = (
                f"With probability >= {1.0 - float(self.calibration_conditional or 0.0):.4g} "
                f"over the calibration set, coverage >= {self.requested_coverage:.4g}"
            )
        lines = [
            f"{head} under {self.budget_description}.",
            f"Status: {self.status}. Source level {self.source_level:.6g} from "
            f"{self.n_calibration} calibration scores; threshold {self.threshold:.6g}.",
            "Assumptions:",
        ]
        lines += [f"  {i}. {text}" for i, text in enumerate(self.assumptions, start=1)]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# DriftRobustConformal
# ---------------------------------------------------------------------------


def _as_1d_float64(values: Any, name: str, device: torch.device) -> Tensor:
    out = to_f64(values).detach().reshape(-1).to(device)
    if bool((~torch.isfinite(out)).any()) or bool((out < 0).any()):
        raise ValueError(f"{name} must be finite and non-negative")
    return out


def _weight_diagnostics(weights: Tensor | None, n: int) -> dict[str, float]:
    """Kish effective sample size, largest weight share and TV distance from uniform weights
    (``weights=None``)."""
    w = torch.ones(n, dtype=torch.float64) if weights is None else weights.reshape(-1).double()
    p = w / w.sum()
    return {
        "n": float(n),
        "effective_sample_size": float(w.sum() ** 2 / (w * w).sum()),
        "max_weight_ratio": float(p.max()),
        "tv_from_uniform": float(0.5 * (p - 1.0 / n).abs().sum()),
    }


class DriftRobustConformal(Shown):
    """Split or weighted conformal threshold that keeps ``1 - alpha`` under a drift budget.

    The source procedure runs at level ``beta = g^{-1}(1 - alpha)``, where
    ``g`` is the budget's worst-case coverage function.  With exact weights
    this is the augmented weighted quantile of Tibshirani et al. (2019); with a
    weight box it is the worst case over the box (one sort and two prefix
    sums); with ``calibration_conditional=delta`` (unweighted only) it is the
    order statistic that holds with probability ``1 - delta`` over the
    calibration set (Vovk 2012).  A zero budget reproduces
    :func:`~torchregress.conformal.finite_sample_quantile` bit for bit.

    Scores are any nonconformity scores (larger = worse); ``interval``
    assumes absolute residuals, optionally divided by a scale.  Test weights
    are on the same raw scale as the calibration weights (unit scale when
    unweighted).  After a fit with weights, a new row without one gets the
    largest of them (or of their upper bounds), which is safe for every row
    that is no rarer among the calibration rows.

    Args:
        alpha: Requested miscoverage in ``(0, 1)``.
        budget: Declared drift; defaults to :meth:`DriftBudget.none`.
        calibration_conditional: Optional ``delta`` in ``(0, 1)`` for a
            guarantee that holds with probability ``1 - delta`` over the
            calibration set rather than on average.

    Example:
        >>> import torch
        >>> from torchregress.experimental.drift import DriftBudget, DriftRobustConformal
        >>> scores = torch.rand(500, generator=torch.Generator().manual_seed(0))
        >>> cp = DriftRobustConformal(0.1, DriftBudget.kl(0.05)).fit(scores)
        >>> bool(cp.threshold_ > DriftRobustConformal(0.1).fit(scores).threshold_)
        True
    """

    def __init__(
        self,
        alpha: float,
        budget: DriftBudget | None = None,
        *,
        calibration_conditional: float | None = None,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if calibration_conditional is not None and not 0.0 < calibration_conditional < 1.0:
            raise ValueError(
                f"calibration_conditional must be in (0, 1), got {calibration_conditional}"
            )
        self.alpha = float(alpha)
        self.budget = DriftBudget.none() if budget is None else budget
        self.calibration_conditional = (
            None if calibration_conditional is None else float(calibration_conditional)
        )
        self.threshold_: Tensor | None = None
        self.n_calibrated_: int = 0
        self._scores: Tensor | None = None
        self._weights: Tensor | None = None
        self._box: WeightBox | None = None
        self._weights_known = False
        self._box_failure_prob = 0.0

    # -- calibration ------------------------------------------------------
    def fit(
        self,
        scores: Tensor,
        weights: Tensor | None = None,
        *,
        weight_box: WeightBox | None = None,
        weights_known: bool = False,
        box_failure_prob: float = 0.0,
    ) -> DriftRobustConformal:
        """Store calibration scores and their weights (or weight box).

        Args:
            scores: Calibration nonconformity scores ``[n]``.
            weights: Optional input density ratios ``dQ_X/dP_X`` at the
                calibration rows (any positive scale).
            weight_box: Optional ``(lower, upper)`` bounds on each calibration
                weight, for weights known only up to an interval (selection
                that depends on ``y``, or estimated ratios with confidence
                bounds).  Mutually exclusive with ``weights``.
            weights_known: ``True`` when ``weights`` are the true ratios
                (for instance a designed sampling scheme); ``False`` records
                them as estimates in :meth:`statement`.
            box_failure_prob: Probability that the true weights leave the box
                (a confidence box at ``1 - delta`` has ``delta``).  The level
                absorbs it, so the requested coverage still holds.

        Returns:
            ``self``.
        """
        flat = as_float(scores).detach().reshape(-1)
        self._device = flat.device
        if flat.device.type == "mps":  # it has no double precision
            flat = flat.cpu()
        if flat.numel() == 0:
            raise ValueError("Input scores tensor is empty.")
        if bool(torch.isnan(flat).any()):
            raise ValueError("scores must not contain NaN")
        if weights is not None and weight_box is not None:
            raise ValueError("pass either weights or weight_box, not both")
        if not 0.0 <= box_failure_prob < 1.0:
            raise ValueError(f"box_failure_prob must be in [0, 1), got {box_failure_prob}")
        if box_failure_prob > 0.0 and weight_box is None:
            raise ValueError("box_failure_prob needs a weight_box")
        weighted = weights is not None or weight_box is not None
        if self.calibration_conditional is not None and weighted:
            raise ValueError("calibration_conditional supports unweighted scores only")
        n = int(flat.numel())
        self._weights = None
        self._box = None
        if weights is not None:
            w = to_tensor(weights).detach().reshape(-1).to(flat.device)
            if w.numel() != n:
                raise ValueError(f"scores and weights disagree: {n} vs {int(w.numel())}")
            w64 = _as_1d_float64(w, "weights", flat.device)
            if not float(w64.sum()) > 0.0:
                raise ValueError("Sum of sample weights must be positive and finite.")
            self._weights = w
        if weight_box is not None:
            lo = _as_1d_float64(weight_box[0], "weight_box lower", flat.device)
            hi = _as_1d_float64(weight_box[1], "weight_box upper", flat.device)
            if lo.numel() != n or hi.numel() != n:
                raise ValueError(f"weight_box bounds must have shape ({n},)")
            if bool((lo > hi).any()):
                raise ValueError("weight_box lower bounds must not exceed the upper bounds")
            if not float(hi.sum()) > 0.0:
                raise ValueError("weight_box upper bounds must have a positive sum")
            self._box = (lo, hi)
        self._scores = flat
        self.n_calibrated_ = n
        self._weights_known = bool(weights_known)
        self._box_failure_prob = float(box_failure_prob)
        self.threshold_ = self._thresholds(self.budget, None)[0].reshape(())
        return self

    def _check_calibrated(self) -> Tensor:
        if self._scores is None:
            raise not_fitted(self, "fit(scores)")
        return self._scores

    # -- core -------------------------------------------------------------
    def _level_alpha(self, budget: DriftBudget) -> float:
        """Miscoverage the source procedure runs at (``<= 0``: no finite set)."""
        return budget.effective_alpha(self.alpha) - self._box_failure_prob

    def _test_upper(
        self, test_weights: Tensor | None, test_weight_box: WeightBox | None
    ) -> Tensor | None:
        if test_weights is not None and test_weight_box is not None:
            raise ValueError("pass either test_weights or test_weight_box, not both")
        scores = self._check_calibrated()
        if test_weights is not None:
            return _as_1d_float64(test_weights, "test_weights", scores.device)
        if test_weight_box is not None:
            lo = _as_1d_float64(test_weight_box[0], "test_weight_box lower", scores.device)
            hi = _as_1d_float64(test_weight_box[1], "test_weight_box upper", scores.device)
            if lo.shape != hi.shape or bool((lo > hi).any()):
                raise ValueError("test_weight_box needs matching bounds with lower <= upper")
            return hi
        return None

    def _box_arrays(self, test_upper: Tensor | None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sorted scores, sorted box bounds and test upper bounds, scaled to mean(upper) = 1."""
        scores = self._check_calibrated()
        assert self._box is not None
        order = scores.argsort()
        lo, hi = self._box
        scale = hi.mean()
        lo_s = lo[order] / scale
        hi_s = hi[order] / scale
        if test_upper is None:
            ut = hi_s.max().reshape(1)
        else:
            ut = test_upper / scale
        return scores[order], lo_s, hi_s, ut

    def _box_thresholds(self, q: float, test_upper: Tensor | None) -> Tensor:
        s, lo, hi, ut = self._box_arrays(test_upper)
        a_cum = torch.cumsum(lo, dim=0)
        rev = torch.flip(torch.cumsum(torch.flip(hi, [0]), dim=0), [0])
        b_rest = torch.cat([rev[1:], rev.new_zeros(1)])  # sum of upper over i > k
        lhs = ((1.0 - q) * a_cum - q * b_rest).contiguous()
        need = q * ut - _ROUND_OFF * q * (rev[0] + ut)
        idx = torch.searchsorted(lhs, need.contiguous())
        out = torch.full(idx.shape, float("inf"), dtype=s.dtype, device=s.device)
        hit = idx < s.numel()
        out[hit] = s[idx[hit]]
        return out

    def _pac_threshold(self, q: float) -> Tensor:
        scores = self._check_calibrated()
        assert self.calibration_conditional is not None
        n = scores.numel()
        ks = torch.arange(1, n + 1, dtype=torch.float64)
        lower = torch.as_tensor(
            betaincinv(ks.numpy(), (n - ks + 1).numpy(), self.calibration_conditional),
            dtype=torch.float64,
        )
        need = q - _ROUND_OFF * q
        idx = int(torch.searchsorted(lower, torch.tensor([need], dtype=torch.float64))[0])
        if idx >= n:
            return torch.full((1,), float("inf"), dtype=scores.dtype, device=scores.device)
        return torch.sort(scores).values[idx].reshape(1)

    def _thresholds(self, budget: DriftBudget, test_upper: Tensor | None) -> Tensor:
        scores = self._check_calibrated()
        m = 1 if test_upper is None else int(test_upper.numel())
        a_eff = self._level_alpha(budget)
        if a_eff <= 0.0:
            out = torch.full((m,), float("inf"), dtype=scores.dtype, device=scores.device)
        elif self._box is not None:
            out = self._box_thresholds(1.0 - a_eff, test_upper)
        elif self.calibration_conditional is not None:
            if test_upper is not None:
                raise ValueError("calibration_conditional supports unweighted scores only")
            out = self._pac_threshold(1.0 - a_eff)
        else:
            own = test_upper
            if own is None and self._weights is not None:
                own = self._weights.max()
            thr = finite_sample_quantile(scores, a_eff, weights=self._weights, test_weights=own)
            out = thr.reshape(-1).to(scores.dtype)
        if budget.threshold_shift != 0.0:
            out = out + budget.threshold_shift
        return out.to(self._device)

    # -- outputs ----------------------------------------------------------
    @property
    def effective_alpha_(self) -> float:
        """Miscoverage the source procedure runs at for the current budget."""
        return max(self._level_alpha(self.budget), 0.0)

    def thresholds(
        self,
        test_weights: Tensor | None = None,
        *,
        test_weight_box: WeightBox | None = None,
    ) -> Tensor:
        """Per-test-point thresholds.

        Args:
            test_weights: Optional ``[m]`` weights of the test points (raw
                scale of the calibration weights).
            test_weight_box: Optional ``(lower, upper)`` bounds on the test
                weights; the threshold uses the upper bound (its worst case).

        Returns:
            ``[m]`` thresholds, ``[1]`` without test weights (then the test
            weight is the largest calibration weight, or the largest upper
            bound with a weight box).  ``+inf`` where nothing can be certified.
        """
        upper = self._test_upper(test_weights, test_weight_box)
        return self._thresholds(self.budget, upper)

    def interval(
        self,
        y_pred: Tensor,
        *,
        scale: Tensor | None = None,
        test_weights: Tensor | None = None,
        test_weight_box: WeightBox | None = None,
    ) -> tuple[Tensor, Tensor]:
        """``y_pred -/+ threshold * scale`` for absolute (optionally scaled) residual scores.

        Args:
            y_pred: Point predictions; the first dimension indexes test points.
            scale: Optional positive scale per prediction (scores were
                ``|y - y_pred| / scale``).
            test_weights: Optional per-test-point weights.
            test_weight_box: Optional per-test-point weight bounds.

        Returns:
            ``(lower, upper)`` shaped like ``y_pred``; infinite where the
            threshold is.
        """
        y_pred = as_float(y_pred)
        thr = self.thresholds(test_weights, test_weight_box=test_weight_box)
        thr = thr.to(device=y_pred.device, dtype=y_pred.dtype)
        if thr.numel() == 1:
            thr = thr.reshape(())
        else:
            if y_pred.shape[0] != thr.numel():
                raise ValueError(
                    f"y_pred has {y_pred.shape[0]} rows but {thr.numel()} test weights"
                )
            thr = thr.reshape((-1,) + (1,) * (y_pred.dim() - 1))
        half = thr if scale is None else thr * as_like(scale, y_pred)
        half = torch.where(torch.isinf(thr), torch.full_like(half, float("inf")), half)
        lower, upper = y_pred - half, y_pred + half
        slack = rounding(y_pred, lower, upper)  # a target that ties with the threshold is inside
        return lower - slack, upper + slack

    def _source_envelopes(
        self, points: Tensor, test_upper: Tensor | None, *, left_limit: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Source envelopes ``L(r) <= P(S <= r) <= U(r)`` at ``points`` ``[m, r]`` (float64).

        ``L(r)`` sums the calibration mass at or below ``r``; ``U(r)`` adds the
        test-point atom.  ``left_limit=True`` uses only the scores strictly
        below ``r`` (``L(r-)``, for decision breakdowns).
        """
        scores = self._check_calibrated()
        s = torch.sort(scores.to(torch.float64)).values
        n = s.numel()
        r = to_f64(points).to(s.device).contiguous()
        k = torch.searchsorted(s, r, right=not left_limit)
        if self.calibration_conditional is not None:
            # One-sided Clopper-Pearson bounds on P(S <= r) from k ~ Binom(n, P(S <= r)).
            delta = self.calibration_conditional
            j = k.cpu().to(torch.float64)
            low = torch.as_tensor(
                betaincinv(j.clamp_min(1).numpy(), (n - j + 1).numpy(), delta),
                dtype=torch.float64,
            )
            low = torch.where(j > 0, low, torch.zeros_like(low))
            up = torch.as_tensor(
                betaincinv((j + 1).numpy(), (n - j).clamp_min(1).numpy(), 1.0 - delta),
                dtype=torch.float64,
            )
            up = torch.where(j < n, up, torch.ones_like(up))
            return low.to(s.device), up.to(s.device)
        if self._box is not None:
            # Worst cases over the box: lower bounds below r and upper bounds above
            # it for L, the reverse for U, and the test weight at its upper bound.
            _, lo, hi, ut = self._box_arrays(test_upper)
            ut = ut.reshape(-1, 1)
            cl = torch.cat([lo.new_zeros(1), torch.cumsum(lo, 0)])
            cu = torch.cat([hi.new_zeros(1), torch.cumsum(hi, 0)])
            a_below, u_below = cl[k], cu[k]
            u_above = (cu[-1] - u_below).clamp_min(0.0)
            l_above = (cl[-1] - a_below).clamp_min(0.0)
            low = a_below / (a_below + u_above + ut)
            up = (u_below + ut) / (u_below + l_above + ut)
            return low, up
        if self._weights is None and test_upper is None:
            kf = k.to(torch.float64)
            return kf / (n + 1), (kf + 1) / (n + 1)
        if self._weights is None:
            w = torch.ones(n, dtype=torch.float64, device=s.device)
        else:
            w = self._weights.reshape(-1).to(device=s.device, dtype=torch.float64)
        w_mean = w.mean()
        w = w[scores.argsort()] / w_mean
        wt = (w.max() if test_upper is None else test_upper / w_mean).reshape(-1, 1)
        cw = torch.cat([w.new_zeros(1), torch.cumsum(w, 0)])
        total = cw[-1] + wt
        return cw[k] / total, (cw[k] + wt) / total

    def cdf_band(
        self,
        points: Tensor,
        *,
        test_weights: Tensor | None = None,
        test_weight_box: WeightBox | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Lower and upper bands for the target CDF of the test score at ``points``.

        Inverting the band at a level ``c`` gives one-sided bounds that hold
        under the budget: the test score is at most
        ``inf {r : lower(r) >= c}`` with probability at least ``c``, and at
        least ``sup {r : upper(r) <= 1 - c}`` with probability at least
        ``c``.  ``inf {r : lower(r) >= 1 - alpha}`` equals :meth:`thresholds`.
        Each level holds separately (not simultaneously); with
        ``calibration_conditional=delta`` each point of the band holds with
        probability ``1 - delta`` over the calibration set.  With signed
        residual scores ``y - y_pred`` this is a drift-robust predictive CDF
        for ``y`` (a conformal predictive system; with a weight box, the
        envelopes of Jonkers and Ziegel 2026).

        Args:
            points: Score values ``[r]`` (shared) or ``[m, r]`` (per test point).
            test_weights: Optional ``[m]`` test weights.
            test_weight_box: Optional ``[m]`` test weight bounds.

        Returns:
            ``(lower, upper)``, each ``[r]`` (one test point, shared points)
            or ``[m, r]``, in ``[0, 1]``.
        """
        points = as_float(points)
        if points.dim() not in (1, 2):
            raise ValueError("points must be [r] or [m, r]")
        upper_w = self._test_upper(test_weights, test_weight_box)
        pts = points if points.dim() == 2 else points.reshape(1, -1)
        m = pts.shape[0] if upper_w is None else int(upper_w.numel())
        if pts.shape[0] not in (1, m):
            raise ValueError(f"points has {pts.shape[0]} rows but there are {m} test points")
        pts = pts.expand(m, -1)
        if upper_w is not None and self.calibration_conditional is not None:
            raise ValueError("calibration_conditional supports unweighted scores only")
        budget = self.budget
        shift = budget.threshold_shift
        delta_b = self._box_failure_prob
        low, _ = self._source_envelopes(pts - shift, upper_w)
        _, up = self._source_envelopes(pts + shift, upper_w)
        low = (low - delta_b).clamp(0.0, 1.0)
        up = (up + delta_b).clamp(0.0, 1.0)
        low = cast(Tensor, budget.worst_case_coverage(low))
        up = 1.0 - cast(Tensor, budget.worst_case_coverage(1.0 - up))
        low, up = (t.to(points.dtype).to(points.device) for t in (low, up))
        if points.dim() == 1 and upper_w is None:
            return low[0], up[0]
        return low, up

    def breakdown_budget(
        self,
        *,
        test_weights: Tensor | None = None,
        test_weight_box: WeightBox | None = None,
        score: float | Tensor | None = None,
    ) -> Tensor:
        """Largest budget of this family the calibration data can certify.

        Without ``score``: the largest budget with a finite threshold at this
        sample size and test weight (the larger a test point's weight, the less
        drift can be certified there).  With ``score``: the largest budget at
        which the set still excludes that score, that is, how much drift would
        overturn the call (Jin, Ren and Candès's 2023 per-unit sensitivity
        value, for every family).  The Lévy–Prokhorov budget is the mass at
        this local radius.

        Args:
            test_weights: Optional ``[m]`` test weights.
            test_weight_box: Optional ``[m]`` test weight bounds.
            score: Optional score value(s), scalar or ``[m]``.

        Returns:
            ``[m]`` float64 budgets (``[1]`` without test weights or scores):
            ``NaN`` where even a zero budget fails (infinite set, or the score
            already inside the set), ``+inf`` where every budget is certified.
        """
        if self.budget.family == "none":
            raise ValueError("breakdown budgets need a budget family other than 'none'")
        upper_w = self._test_upper(test_weights, test_weight_box)
        scores = self._check_calibrated()
        if upper_w is not None and self.calibration_conditional is not None:
            raise ValueError("calibration_conditional supports unweighted scores only")
        c = 1.0 - self.alpha
        if score is None:
            n = scores.numel()
            if self.calibration_conditional is not None:
                beta = torch.tensor(
                    [self.calibration_conditional ** (1.0 / n)], dtype=torch.float64
                )
            else:
                big = torch.full((1,), float("inf"), dtype=torch.float64)
                low, _ = self._source_envelopes(big.reshape(1, 1), upper_w)
                beta = low.reshape(-1)
        else:
            t = to_f64(score).reshape(-1) - self.budget.threshold_shift
            if upper_w is not None and t.numel() not in (1, upper_w.numel()):
                raise ValueError("score must be a scalar or have one value per test weight")
            m = t.numel() if upper_w is None else int(upper_w.numel())
            # The set excludes t at source level beta iff beta <= L(t-).
            low, _ = self._source_envelopes(t.expand(m).reshape(m, 1), upper_w, left_limit=True)
            beta = low[:, 0]
        beta = beta.cpu() - self._box_failure_prob
        return _budget_for_level(self.budget.family, beta, c)

    def budget_curve(
        self,
        values: Sequence[float],
        *,
        test_weights: Tensor | None = None,
        test_weight_box: WeightBox | None = None,
    ) -> Tensor:
        """Thresholds over a grid of budget sizes of the current family.

        Returns:
            ``[k, m]`` thresholds (``m = 1`` without test weights).
        """
        if self.budget.family == "none":
            raise ValueError("budget curves need a budget family other than 'none'")
        upper_w = self._test_upper(test_weights, test_weight_box)
        rows = [self._thresholds(self.budget.with_value(float(v)), upper_w) for v in values]
        return torch.stack(rows)

    def weight_diagnostics(self) -> dict[str, float]:
        """Describe the calibration weights; this is not a coverage bound.

        Kish effective sample size, largest normalised weight and TV distance
        from uniform.
        With a weight box they describe the upper bounds, and
        ``max_bound_ratio`` (largest ``upper / lower``) says how loose the box is.
        """
        self._check_calibrated()
        if self._box is not None:
            lo, hi = self._box
            out = _weight_diagnostics(hi, self.n_calibrated_)
            ratio = torch.where(lo > 0, hi / lo, torch.full_like(hi, float("inf")))
            ratio = torch.where(hi == 0, torch.ones_like(hi), ratio)
            out["max_bound_ratio"] = float(ratio.max())
            return out
        return _weight_diagnostics(self._weights, self.n_calibrated_)

    def statement(self) -> DriftStatement:
        """What is guaranteed, under which assumptions, for the default test weight."""
        self._check_calibrated()
        assert self.threshold_ is not None
        budget = self.budget
        if self._box is not None:
            weights = "bounded"
        elif self._weights is None:
            weights = "none"
        else:
            weights = "known" if self._weights_known else "estimated"
        assumptions = []
        if weights == "none":
            assumptions.append(
                "Calibration and test pairs are exchangeable under the source "
                "(independent draws suffice)."
            )
        else:
            assumptions.append(
                "Calibration pairs are independent draws from the source and the test "
                "pair is drawn from the target."
            )
        if weights == "known":
            assumptions.append(
                "The weights equal the input density ratio dQ_X/dP_X (Tibshirani et al. 2019)."
            )
        elif weights == "estimated":
            assumptions.append(
                "The weights estimate dQ_X/dP_X; coverage can fall by up to "
                "0.5 E|w_hat - w| for mean-one weights fitted on data independent of the "
                "calibration scores (Lei and Candès 2021, Thm 3), and by more when they are "
                "fitted on the same rows. A weight box removes this loss."
            )
        elif weights == "bounded":
            text = (
                "Each calibration weight lies in its box and the test weight is at most "
                "its upper bound"
            )
            if self._box_failure_prob > 0.0:
                text += (
                    f", with probability at least {1.0 - self._box_failure_prob:.4g} "
                    "(the level absorbs the rest)"
                )
            assumptions.append(text + " (Jin, Ren and Candès 2023; Jonkers and Ziegel 2026).")
        if weights != "none":
            assumptions.append(
                "threshold_ and statement() give the test point the largest calibration weight "
                "(or upper bound), which is safe for a point that is no rarer among the "
                "calibration rows; pass test weights for per-point validity."
            )
        family = budget.family
        if family == "none":
            assumptions.append("p(y | x) is the same under the source and the target.")
        elif family in ("kl", "chi2", "tv"):
            name = {"kl": "KL", "chi2": "chi-square", "tv": "total-variation"}[family]
            if weights == "none":
                text = (
                    f"The target law of (x, y) is within {name} {budget.value:g} of the "
                    "source; with unchanged inputs this bounds the drift of p(y | x) "
                    "averaged over inputs (Cauchois et al. 2024)."
                )
            else:
                text = (
                    f"The target is within {name} {budget.value:g} of the source p(y | x) "
                    "taken on the target inputs, which bounds the drift of p(y | x) "
                    "averaged over target inputs (Cauchois et al. 2024; Ai and Ren 2024)."
                )
            assumptions.append(text)
        elif family == "odds_tilt":
            assumptions.append(
                f"At every input, the target and source densities of y differ by a factor "
                f"that varies by at most {budget.value:g} over y (DeRobertis and Hartigan "
                "1981)."
            )
        else:
            assumptions.append(
                f"The target score distribution is within Lévy–Prokhorov distance "
                f"(local {budget.local:g}, mass {budget.value:g}) of the source one: scores "
                "move by at most the local radius except for a fraction equal to the mass "
                "(Aolaritei et al. 2025)."
            )
        if self.calibration_conditional is not None:
            guarantee = "calibration-conditional"
            assumptions.append(
                f"With probability at least {1.0 - self.calibration_conditional:.4g} over the "
                "calibration set, the coverage of a new test point given that set meets "
                "the target (Vovk 2012)."
            )
        else:
            guarantee = "marginal"
        finite = bool(torch.isfinite(self.threshold_))
        return DriftStatement(
            requested_coverage=1.0 - self.alpha,
            shift_budget=budget.value,
            modulus_kind=family,
            local_radius=budget.local,
            budget_description=budget.describe(),
            weights=weights,
            guarantee=guarantee,
            calibration_conditional=self.calibration_conditional,
            n_calibration=self.n_calibrated_,
            source_level=min(1.0 - self._level_alpha(budget), 1.0),
            threshold=float(self.threshold_),
            assumptions=tuple(assumptions),
            status="valid if the assumptions hold" if finite else "vacuous",
        )
