r"""Several noisy, biased and incomplete sources of labels for one true label.

The true label of a row is never seen. Each source reports it with an error, some with an offset,
sometimes wrongly, and not for every row. :class:`LatentLabelLoss` is the likelihood of all the
reports, averaged over the true label; it fits a network together with one :class:`LabelSource`
per source.

:class:`OrthogonalResidualForward` adds a learned residual to a cheap simulator without changing
what the parameters of the simulator mean.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import (
    AffineTransform,
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MixtureSameFamily,
    MultivariateNormal,
    Normal,
)

from .._predictions import rows2d
from ..distributions import (
    Empirical,
    Histogram,
    StudentTMixture,
    convolve,
    marginal,
    mixture,
    propagate,
    tree_map,
)
from ..distributions._special import _lower_factor, _sum_factor
from ..distributions._support import is_a, log_density
from ..distributions._univariate import _quantile
from ..distributions.operators import _in_layout, _root
from ..distributions.pytree import _expanded, _reference_tensor
from ..losses.base import BaseLoss
from ..utils.numerics import (
    as_float,
    as_like,
    full_precision,
    inverse_softplus,
    to_tensor,
    traced,
)

__all__ = [
    "ForwardComponents",
    "LabelSource",
    "LatentLabelLoss",
    "OrthogonalResidualForward",
    "jacobian_rows",
]

_LOG_2PI = math.log(2.0 * math.pi)
_SLICES = 64


# ---------------------------------------------------------------------------
# Mixtures of normal distributions
# ---------------------------------------------------------------------------


class _Normals(NamedTuple):
    """For each row, a mixture of ``H`` normal distributions over ``D`` targets, with a square root
    of each covariance, so that no update subtracts one covariance from another."""

    log_w: Tensor  # [N, H]
    loc: Tensor  # [N, H, D]
    root: Tensor  # [N, H, D, D], or with more columns


def _by_row(law: Distribution) -> Distribution:
    """``law`` with batch shape ``[N]``, and with an event axis only for several targets."""
    if len(law.batch_shape) == 2 and not law.event_shape:
        law = Independent(law, 1, validate_args=False)
    if len(law.batch_shape) != 1 or len(law.event_shape) > 1:
        raise ValueError(
            "needs one distribution per row, of batch shape [N], or [N, D] for D targets; got "
            f"batch shape {tuple(law.batch_shape)} and event shape {tuple(law.event_shape)}"
        )
    return marginal(law, 0) if law.event_shape == (1,) else law


def _normals(law: Distribution) -> _Normals | None:
    """``law`` as normal distributions: its components, its draws (without width) or its bins (with
    half of their width as standard deviation). ``None`` if it has none of these."""
    if isinstance(law, StudentTMixture):
        if not bool(law.df.isinf().all()):
            return None
        return _Normals(law.log_weights, law.loc, law._sqrt_matrix())
    if isinstance(law, Empirical):
        loc = law.samples.transpose(0, 1)
        loc = loc if law.event_shape else loc[..., None]
        log_w = torch.full_like(loc[..., 0], -math.log(law.n_samples))
        return _Normals(log_w, loc, torch.zeros_like(loc).diag_embed())
    if isinstance(law, Histogram):
        edges = law.edges.expand(*law.batch_shape, -1)
        centres, half = 0.5 * (edges[:, 1:] + edges[:, :-1]), 0.5 * edges.diff()
        log_w = law.probs.expand_as(half).clamp_min(torch.finfo(edges.dtype).tiny).log()
        return _Normals(log_w, centres[..., None], half[..., None, None])
    log_w = None
    if is_a(law, MixtureSameFamily):
        log_w, law = cast(Tensor, law.mixture_distribution.logits), law.component_distribution
    if is_a(law, MultivariateNormal, LowRankMultivariateNormal):
        loc, root = law.loc, cast(Tensor, _root(law))
    else:
        base = law.base_dist if is_a(law, Independent) else law
        if not is_a(base, Normal):
            return None
        loc, scale = (p if law.event_shape else p[..., None] for p in (base.loc, base.scale))
        root = scale.diag_embed()
    if log_w is None:
        return _Normals(loc.new_zeros(len(loc), 1), loc[:, None], root[:, None])
    return _Normals(log_w, loc, root)


def _slices(law: Distribution) -> Histogram:
    """A univariate ``law`` as bins of equal probability."""
    levels = torch.linspace(0.0, 1.0, _SLICES + 1, dtype=torch.float64)
    levels[0], levels[-1] = 0.125 / _SLICES, 1.0 - 0.125 / _SLICES
    levels = levels.to(_reference_tensor(law))
    edges = _quantile(law, levels[:, None].expand(-1, *law.batch_shape)).mT
    return Histogram(edges, torch.ones_like(edges[:, 1:]), validate_args=False)


def _relevant(laws: _Normals) -> _Normals:
    """``laws`` without the components that weigh less than 1e-20 of the largest of their row."""
    if traced() or not len(laws.log_w):
        return laws
    least = laws.log_w.detach().amax(1, keepdim=True) + math.log(1e-20)
    keep = max(1, int((laws.log_w > least).sum(1).amax()))
    if keep == laws.log_w.shape[1]:
        return laws
    log_w, order = laws.log_w.topk(keep, 1)
    order = order[..., None].expand(-1, -1, laws.loc.shape[2])
    root = laws.root.gather(1, order[..., None].expand(-1, -1, -1, laws.root.shape[3]))
    return _Normals(log_w, laws.loc.gather(1, order), root)


def _measured(laws: _Normals, design: Tensor, value: Tensor, std: Tensor, seen: Tensor) -> _Normals:
    """``laws`` of ``y`` given that ``design . y`` was measured as ``value`` with the error ``std``,
    where ``seen``; each weight is multiplied by the density of the value.

    The Kalman update of a square root of the covariance (Potter & Stern 1963, AIAA paper 63-333).
    """
    f = (laws.root * design[..., None]).sum(-2)  # root' design
    var = (f.square().sum(-1) + std.square()).clamp_min(torch.finfo(f.dtype).tiny)
    gain = (laws.root * f[..., None, :]).sum(-1)
    off = value - (laws.loc * design).sum(-1)
    log_w = laws.log_w - 0.5 * (off.square() / var + var.log() + _LOG_2PI)
    loc = laws.loc + gain * (off / var)[..., None]
    shrink = f / (var + std * var.sqrt())[..., None]
    root = laws.root - gain[..., None] * shrink[..., None, :]
    return _Normals(
        torch.where(seen, log_w, laws.log_w),
        torch.where(seen[..., None], loc, laws.loc),
        torch.where(seen[..., None, None], root, laws.root),
    )


# ---------------------------------------------------------------------------
# One source
# ---------------------------------------------------------------------------


def _read(
    label: Tensor | Distribution, shape: tuple[int, int], like: Tensor
) -> tuple[_Normals, Tensor, bool]:
    """A label of ``shape`` ``(N, K)`` as normal distributions, which targets ``[N, K]`` it holds
    (NaN stands for none), and whether the errors of its targets are correlated.

    A target that is missing has no error, and a component without all of the others no weight.
    """
    tied = False
    if isinstance(label, Distribution):
        law = _by_row(label)
        laws = _normals(law)
        if laws is None and law.event_shape:
            raise TypeError(
                f"cannot read a {type(law).__name__} of several targets as a label; its draws "
                "work: Empirical(label.sample((64,)), event_dims=1)"
            )
        log_w, loc, root = _relevant(laws or cast(_Normals, _normals(_slices(law))))
        tied = bool(law.event_shape) and not is_a(law, Independent, Empirical)
    else:  # exact values
        loc = rows2d(as_float(label))[:, None]
        log_w, root = torch.zeros_like(loc[..., 0]), torch.zeros_like(loc).diag_embed()
    if (len(loc), loc.shape[2]) != shape:
        raise ValueError(
            f"needs {shape[0]} rows of {shape[1]} targets, got {len(loc)} rows of {loc.shape[2]}"
        )
    log_w, loc, root = (t.to(like) for t in (log_w, loc, root))
    known = loc.isfinite() & (log_w > -math.inf)[..., None]
    seen = known.any(1)
    valid = (known | ~seen[:, None]).all(-1) & seen.any(1, keepdim=True)
    use = valid[..., None] & seen[:, None]
    if not traced() and bool((use & ~root.isfinite().all(-1)).any()):
        raise ValueError("a label has an error that is not finite")
    root = torch.where(use[..., None], root, 0.0)
    unit = torch.eye(root.shape[-1], dtype=root.dtype, device=root.device)
    none = log_w.new_full(log_w.shape[1:], -math.inf)
    none[0] = 0.0  # the weights of a row without a label
    log_w = torch.where(seen.any(1, keepdim=True), torch.where(valid, log_w, -math.inf), none)
    laws = _Normals(
        log_w.log_softmax(1),
        torch.where(use, loc, 0.0),
        torch.where(valid[..., None, None], root, unit),
    )
    return laws, seen, tied


class _Report(NamedTuple):
    """What a source says of each row: ``J`` alternatives, each with ``K`` independent
    measurements of ``design . y``."""

    log_w: Tensor  # [N, J]
    design: Tensor  # [1, 1, K, D] or [N, J, K, D]
    value: Tensor  # [N, J, K]
    std: Tensor  # [N, J, K]
    seen: Tensor  # [N, K]
    log_split: Tensor | None  # [N, 2]: that it is right, and that it is wrong and says this

    def given(self, laws: _Normals) -> _Normals:
        """``laws`` of ``y`` given this report; each weight is multiplied by its density."""
        good = _Normals(
            laws.log_w[:, :, None] + self.log_w[:, None],
            laws.loc[:, :, None],
            laws.root[:, :, None],
        )
        for k in range(self.seen.shape[1]):
            design, value, std = (t[:, None, :, k] for t in (self.design, self.value, self.std))
            good = _measured(good, design, value, std, self.seen[:, None, None, k])
        good = _Normals(*(t.flatten(1, 2) for t in good))
        if self.log_split is None:
            return good
        good = good._replace(log_w=good.log_w + self.log_split[:, :1])
        wrong = laws._replace(log_w=laws.log_w + self.log_split[:, 1:])
        return _Normals(*(torch.cat(pair, 1) for pair in zip(good, wrong, strict=True)))


class LabelSource(nn.Module):
    r"""How one source reports the true label :math:`y` of a row.

    .. math::

        \tilde y = a\, y + b + e, \qquad e \sim \mathcal N(0,\; \sigma^2 + \tau^2) ,

    where :math:`\sigma` is the error that comes with the label and :math:`\tau` a scatter beyond
    it. With probability :math:`\eta` the report is wrong instead: it says nothing about
    :math:`y` and follows the distribution ``outliers``.

    Args:
        targets: The index of the target that the source reports, or several.
        bias: ``True`` to learn the offset :math:`b` of each target, ``False`` for a source
            without one, or a module that gives it from the context, ``[N, C]`` to ``[N, K]``.
        slope: Learn the factor :math:`a > 0` too.
        scatter: Where :math:`\tau` starts. ``None`` takes the errors of the source as complete.
        outliers: The distribution of the wrong reports, such as ``Uniform(-3.0, 3.0)``.
        outlier_rate: Where :math:`\eta` starts, or a module that gives its logit from the
            context, ``[N, C]`` to ``[N, 1]``.
        interim_prior: The normal prior that the source has used, if its reports are posteriors.
            It is divided out, so that it does not count once more for every row.
        selection: Why the source has labelled some rows and not others: a module or a function
            that gives the logit of the chance of a label from the true label, ``[..., D]`` to
            ``[..., 1]``, such as ``torch.nn.Linear(1, 1)``. The context, if there is one, follows
            the ``D`` targets. A choice that depends on the inputs alone needs no model.

    Called with a prediction, a source gives the distribution of its reports, for any metric to
    compare with the reports.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.experimental.latent import LabelSource
        >>> source = LabelSource(scatter=None)
        >>> _ = torch.nn.init.constant_(source.bias, 0.5)  # as a fit would find it
        >>> report = source(Normal(torch.zeros(2), 0.3), noise_std=0.4)
        >>> report.mean.tolist(), report.stddev.tolist()
        ([0.5, 0.5], [0.5, 0.5])
    """

    def __init__(
        self,
        *,
        targets: int | Sequence[int] = 0,
        bias: bool | nn.Module = True,
        slope: bool = False,
        scatter: float | None = 0.1,
        outliers: Distribution | None = None,
        outlier_rate: float | nn.Module = 0.02,
        interim_prior: Normal | None = None,
        selection: Callable[[Tensor], Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.targets = (targets,) if isinstance(targets, int) else tuple(targets)
        k = len(self.targets)
        if scatter is not None and not scatter > 0:
            raise ValueError("scatter must be positive, or None for a source without any")
        if interim_prior is not None and (k > 1 or not isinstance(interim_prior, Normal)):
            raise ValueError("interim_prior must be a Normal, for a source of one target")
        rate: Any = outlier_rate
        if not isinstance(rate, nn.Module):
            if not 0 < rate < 1:
                raise ValueError("outlier_rate must lie in (0, 1)")
            rate = nn.Parameter(torch.tensor(math.log(rate / (1 - rate))))
        self.bias: nn.Module | nn.Parameter | None = None
        if bias is not False:
            self.bias = nn.Parameter(torch.zeros(k)) if bias is True else bias
        self.log_slope = nn.Parameter(torch.zeros(k)) if slope else None
        self.raw_scatter = None
        if scatter is not None:
            self.raw_scatter = nn.Parameter(inverse_softplus(torch.full((k,), float(scatter))))
        self.outliers = outliers
        self.outlier_logit = None if outliers is None else rate
        self.interim_prior = interim_prior
        self.selection = selection

    @property
    def slope(self) -> Tensor:
        """The factor :math:`a` of each target."""
        return torch.ones(len(self.targets)) if self.log_slope is None else self.log_slope.exp()

    @property
    def scatter(self) -> Tensor:
        r"""The scatter :math:`\tau` of each target."""
        raw = self.raw_scatter
        return torch.zeros(len(self.targets)) if raw is None else F.softplus(raw)

    @property
    def outlier_rate(self) -> Tensor:
        r"""The share :math:`\eta` of wrong reports, where it is the same for all rows."""
        if isinstance(self.outlier_logit, nn.Module):
            raise AttributeError("the rate depends on the context: call outlier_logit(context)")
        return torch.zeros(()) if self.outlier_logit is None else self.outlier_logit.sigmoid()

    def _of(self, part: Any, context: Tensor | None, like: Tensor) -> Tensor:
        """A learned constant, or the output of a module for the context."""
        if isinstance(part, nn.Module):
            if context is None:
                raise ValueError("a module of this source needs context=")
            part = part(context)
        return part.to(like)

    def _calibration(self, context: Tensor | None, like: Tensor) -> tuple[Tensor, ...]:
        """Offsets ``[N or 1, K]``, factors ``[K]`` and squared scatters ``[K]``."""
        k = len(self.targets)
        bias = torch.zeros(k) if self.bias is None else self.bias
        bias = self._of(bias, context, like).reshape(-1, k)
        return bias, self.slope.to(like), self.scatter.square().to(like)

    @full_precision
    def forward(
        self,
        pred: Distribution,
        *,
        noise_std: Tensor | float = 0.0,
        context: Tensor | None = None,
    ) -> Distribution:
        r"""The distribution of the reports of rows whose true label follows ``pred``.

        Args:
            pred: The prediction, as :class:`LatentLabelLoss` takes it.
            noise_std: The error :math:`\sigma` of each report, ``[N]`` or ``[N, K]``.
            context: The input of the modules of the source, ``[N, C]``.
        """
        law, one = _by_row(pred), len(self.targets) == 1
        alone = not law.event_shape
        if not alone:
            law = marginal(law, self.targets[0] if one else self.targets)
        like = _reference_tensor(law)
        bias, slope, var = self._calibration(context, like)
        noise = as_like(noise_std, like)
        std = (var + (rows2d(noise) if noise.dim() else noise).square()).sqrt()
        if one:
            bias, slope, std = bias[:, 0], slope[0], std[..., 0]
        law = propagate(AffineTransform(bias, slope), law)
        if self.raw_scatter is not None or noise.dim() or noise_std:
            error: Distribution = Normal(torch.zeros_like(std), std, validate_args=False)
            law = convolve(law, error if one else Independent(error, 1, validate_args=False))
        if self.outliers is not None:
            wrong = tree_map(lambda t: t.to(like), self.outliers)
            if not one:
                wrong = _expanded(wrong, torch.Size((len(self.targets),)))
                wrong = Independent(wrong, 1, validate_args=False)
            logit = self._of(self.outlier_logit, context, like).reshape(-1)
            law = mixture([law, wrong], torch.stack([torch.zeros_like(logit), logit], -1))
        return _in_layout(law, pred) if alone else law

    def _report(
        self,
        label: Tensor | Distribution,
        context: Tensor | None,
        like: Tensor,
        wrong: bool,
    ) -> _Report:
        """What ``label`` says about the true labels ``like [N, H, D]``: nothing if it is known to
        be ``wrong``."""
        n, _, d = like.shape
        (log_w, value, root), seen, tied = _read(label, (n, len(self.targets)), like)
        log_split = None
        if self.outliers is not None:
            labelled = seen.any(1)
            outliers = tree_map(lambda t: t.to(like), self.outliers)
            density = torch.where(seen[:, None], log_density(outliers, value), 0.0).sum(-1)
            density = (log_w + density).logsumexp(1)
            if not traced() and bool((labelled & density.isneginf()).any()):
                raise ValueError("a label lies outside the support of the outliers of its source")
            logit = self._of(self.outlier_logit, context, like).reshape(-1)
            right = torch.full_like(logit, -math.inf) if wrong else F.logsigmoid(-logit)
            log_split = torch.stack(
                [
                    torch.where(labelled, right, 0.0),
                    torch.where(labelled, F.logsigmoid(logit) + density, -math.inf),
                ],
                1,
            )
        if self.interim_prior is not None:
            loc, scale = (t.to(like) for t in (self.interim_prior.loc, self.interim_prior.scale))
            var = torch.where((log_w > -math.inf)[..., None], root[..., 0].square(), 0.0)
            left = scale.square() - var
            if not traced() and not bool((left > 0).all()):
                raise ValueError("a label is not more precise than the interim prior of its source")
            off = value - loc
            log_w = (log_w + 0.5 * (off.square() / left - left.log())[..., 0]).log_softmax(1)
            value = value + var / left * off
            root = root * (scale.square() / left).sqrt()[..., None]

        bias, slope, var = self._calibration(context, like)
        var = torch.where(seen[:, None], var, 1.0)
        std = (root.square().sum(-1) + var).sqrt()
        design = slope[:, None] * F.one_hot(torch.tensor(self.targets, device=like.device), d)
        design, value = design[None, None], value - bias[:, None]
        if tied:  # the same as independent measurements of sums of the targets
            chol = _sum_factor(root, var.sqrt().diag_embed())
            std = chol.diagonal(dim1=-2, dim2=-1)
            unit = chol / std[..., None, :]
            design, value = (
                torch.linalg.solve_triangular(unit, t, upper=False, unitriangular=True)
                for t in (design, value[..., None])
            )
            value = value[..., 0]
        return _Report(log_w, design, value, std, seen, log_split)


# ---------------------------------------------------------------------------
# All sources
# ---------------------------------------------------------------------------


class LatentLabelLoss(BaseLoss):
    r"""Negative log likelihood of what several sources report about one true label.

    Source :math:`s` reports the true label :math:`y` of row :math:`i` as :math:`\tilde y_{is}`,
    with a density :math:`p_s(\tilde y \mid y)` that its :class:`LabelSource` learns. With
    :math:`r_{is} = 1` for the rows that it has labelled, 0 for the others,

    .. math::

        \ell_i = -\log \int p(y \mid x_i)
            \prod_{s:\, r_{is} = 1} p_s(\tilde y_{is} \mid y)
            \prod_s \pi_s(y)^{r_{is}} \{1 - \pi_s(y)\}^{1 - r_{is}}\, \mathrm dy ,

    where :math:`\pi_s` is the chance that a source with a ``selection`` labels a row of true
    label :math:`y`. Rows without any label count through :math:`1 - \pi_s`, so pass them too.

    For normal distributions and mixtures of them the integral is a sum over components, updated
    label by label (Alspach & Sorenson 1972); only the factors :math:`\pi_s` need a quadrature.
    A draw is a component without width. A bin counts as a normal distribution with half of its
    width as standard deviation, and any other distribution of one target as 64 bins of equal
    probability. The numbers of components of the prediction and of all labels multiply, so give
    dozens of draws rather than thousands.

    Args:
        sources: The :class:`LabelSource` of each name.
        require_anchor: Refuse sources that all have a free offset or slope: they cannot tell
            :math:`y` from :math:`y + c`.
        order: Nodes per target of the Gauss-Hermite quadrature of :math:`\pi_s`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Called as ``loss(y_pred, target, mask=None, weights=None, *, in_parent=None, context=None)``:

    - ``y_pred``: The distribution of the true label, of one target (batch shape ``[N]``) or
      several (``[N, D]``, or event shape ``[D]``): ``Normal``, ``MultivariateNormal``, a mixture
      of them, bins (``Histogram``) or draws (``Empirical``).
    - ``target``: The labels of each source, ``{name: label}``. A label is a distribution, such
      as ``Normal(value, error)``, ``MultivariateNormal``, a mixture, ``Histogram``,
      ``QuantileDistribution`` or ``Empirical``; a plain tensor stands for exact values. NaN
      marks the rows, or the targets of a row, that the source has not labelled.
    - ``in_parent``: ``{name: [N]}``, true for the rows that a source with a ``selection`` could
      have labelled. Default: all.
    - ``context``: What the modules of the sources take, ``[N, C]``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal, Uniform
        >>> from torchregress.experimental.latent import LabelSource, LatentLabelLoss
        >>> loss_fn = LatentLabelLoss({
        ...     "precise": LabelSource(bias=False, scatter=None, outliers=Uniform(-3.0, 3.0)),
        ...     "cheap": LabelSource(),
        ... })
        >>> nan = float("nan")
        >>> labels = {
        ...     "precise": Normal(torch.tensor([0.1, nan, nan]), 0.05, validate_args=False),
        ...     "cheap": Normal(torch.tensor([0.4, 0.3, nan]), 0.3, validate_args=False),
        ... }
        >>> pred = Normal(torch.zeros(3, requires_grad=True), 1.0)
        >>> loss_fn(pred, labels).backward()
        >>> loss_fn.posterior(pred, labels).mean
        tensor([0.1080, 0.2727, 0.0000])
        >>> loss_fn.outlier_probability(pred, labels)["precise"]
        tensor([0.0038,    nan,    nan])

    References:
        - Alspach & Sorenson (1972), "Nonlinear Bayesian Estimation Using Gaussian Sum
          Approximations", IEEE Transactions on Automatic Control 17, 439-448.
        - Hogg, Bovy & Lang (2010), "Data analysis recipes: Fitting a model to data",
          arXiv:1008.4686 (wrong labels as a mixture).
        - Hogg, Myers & Bovy (2010), "Inferring the eccentricity distribution", The Astrophysical
          Journal 725, 2166-2175, arXiv:1008.4146 (labels as draws, and their interim prior).
    """

    proper = True

    def __init__(
        self,
        sources: Mapping[str, LabelSource],
        *,
        require_anchor: bool = True,
        order: int = 16,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if not sources:
            raise ValueError("needs at least one LabelSource")
        fixed = [s for s in sources.values() if s.bias is None and s.log_slope is None]
        free = {t for s in sources.values() for t in s.targets} - {
            t for s in fixed for t in s.targets
        }
        if require_anchor and free:
            raise ValueError(
                f"every source of target {min(free)} has a free offset or slope, so the labels "
                "cannot tell y from y + c: give one of them bias=False, or pass "
                "require_anchor=False"
            )
        self.sources = nn.ModuleDict(sources)
        self.order = int(order)
        nodes, weights = np.polynomial.hermite_e.hermegauss(self.order)  # of a standard normal
        self._rule = nodes.tolist(), np.log(weights / math.sqrt(2.0 * math.pi)).tolist()

    def _given(
        self,
        y_pred: Distribution,
        target: Any,
        in_parent: Mapping[str, Tensor] | None,
        context: Tensor | None,
        *,
        wrong: str | None = None,
        weights_only: bool = True,
    ) -> tuple[_Normals, dict[str, Tensor]]:
        """The true labels given all reports, with the likelihood of a row as the sum of its
        weights, and which rows each source has labelled. The labels of the source ``wrong`` are
        known to be so. With ``weights_only`` a selection changes nothing but the weights."""
        if unknown := sorted({*target, *(in_parent or {})} - {*self.sources}):
            raise ValueError(f"unknown sources: {unknown}")
        laws = _normals(_by_row(y_pred))
        if laws is None:
            raise TypeError(
                f"cannot use a {type(y_pred).__name__} as the distribution of the true label: it "
                "takes normal distributions, mixtures of them, a Histogram or draws, as in "
                "Empirical(y_pred.rsample((64,)))"
            )
        reports = {
            name: cast(LabelSource, self.sources[name])._report(
                label, context, laws.loc, name == wrong
            )
            for name, label in target.items()
        }
        for report in sorted(reports.values(), key=lambda r: r.log_w.shape[1]):
            laws = _relevant(report.given(laws))
        labelled = {name: report.seen.any(1) for name, report in reports.items()}
        if any(source.selection is not None for source in self.sources.values()):
            laws = self._selected(laws, labelled, in_parent or {}, context, weights_only)
        return laws, labelled

    def _selected(
        self,
        laws: _Normals,
        labelled: Mapping[str, Tensor],
        in_parent: Mapping[str, Tensor],
        context: Tensor | None,
        weights_only: bool,
    ) -> _Normals:
        """``laws`` given the rows that each source has chosen: each weight times the chance of
        this choice, with the mean and the covariance that go with it."""
        log_w, loc, root = laws
        d = loc.shape[2]
        root = root if root.shape[3] == d else _lower_factor(root)
        nodes, weights = (loc.new_tensor(t) for t in self._rule)
        z = torch.cartesian_prod(*[nodes] * d).reshape(-1, d)  # [Q, D]
        log_p = torch.cartesian_prod(*[weights] * d).reshape(-1, d).sum(1)  # to [N, H, Q]
        y = loc[:, :, None] + z @ root.mT
        shape = y.shape[:-1]
        if context is not None:
            y = torch.cat([y, context.to(y)[:, None, None].expand(*shape, -1)], -1)
        for name, source in self.sources.items():
            if source.selection is None:
                continue
            if name not in labelled:
                raise ValueError(f"source {name!r} has a selection: pass its labels, NaN for none")
            has = labelled[name]
            logit = cast(Callable, source.selection)(y).reshape(shape)
            log_s = F.logsigmoid(torch.where(has[:, None, None], logit, -logit))
            if name in in_parent:
                could = to_tensor(in_parent[name], device=has.device).reshape(-1).bool()
                if not traced() and bool((has & ~could).any()):
                    raise ValueError(f"source {name!r} has labels outside of its parent sample")
                log_s = torch.where(could[:, None, None], log_s, 0.0)
            log_p = log_p + log_s
        log_w = log_w + log_p.logsumexp(-1)
        if weights_only:
            return laws._replace(log_w=log_w)
        p = log_p.softmax(-1)
        mean = p @ z
        spread = p.sqrt()[..., None] * (z - mean[..., None, :])
        return _Normals(log_w, loc + (root @ mean[..., None])[..., 0], root @ spread.mT)

    def forward(  # type: ignore[override]
        self,
        y_pred: Distribution,
        target: Mapping[str, Tensor | Distribution],
        mask: Tensor | None = None,
        weights: Tensor | None = None,
        *,
        in_parent: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
    ) -> Tensor:
        laws, _ = self._given(y_pred, target, in_parent, context)
        return self._reduce(-laws.log_w.logsumexp(1), mask, weights)

    @torch.no_grad()
    @full_precision
    def posterior(
        self,
        y_pred: Distribution,
        target: Mapping[str, Tensor | Distribution],
        *,
        in_parent: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
    ) -> Distribution:
        """The distribution of the true label of each row given the prediction and all its labels: a
        mixture of normal distributions, in the layout of ``y_pred``.

        With a ``selection``, each of these has the right mean and covariance, but only
        approximately the right shape.
        """
        (log_w, loc, root), _ = self._given(y_pred, target, in_parent, context, weights_only=False)
        factor = _lower_factor(root)
        # An exact label, or a draw, has the spread of its rounding.
        info = torch.finfo(loc.dtype)
        least = (info.eps * loc.abs()).clamp_min(info.tiny**0.5)
        width = factor.diagonal(dim1=-2, dim2=-1)
        factor = factor + (least - width).clamp_min(0.0).diag_embed()
        law = StudentTMixture(log_w, loc, scale_tril=factor, validate_args=False)
        return _in_layout(law, y_pred)

    @torch.no_grad()
    @full_precision
    def outlier_probability(
        self,
        y_pred: Distribution,
        target: Mapping[str, Tensor | Distribution],
        *,
        in_parent: Mapping[str, Tensor] | None = None,
        context: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """For each source with ``outliers``, the probability ``[N]`` that its label is wrong,
        given the prediction and all the labels; NaN where it has none."""
        laws, labelled = self._given(y_pred, target, in_parent, context)
        out = {}
        for name, has in labelled.items():
            if cast(LabelSource, self.sources[name]).outliers is not None:
                wrong, _ = self._given(y_pred, target, in_parent, context, wrong=name)
                share = wrong.log_w.logsumexp(1) - laws.log_w.logsumexp(1)
                out[name] = torch.where(has, share.exp(), math.nan)
        return out


# ---------------------------------------------------------------------------
# A simulator and a residual
# ---------------------------------------------------------------------------

PhysicsFn = Callable[[Tensor, Tensor | None], Tensor]


def jacobian_rows(physics: PhysicsFn, theta: Tensor, context: Tensor | None = None) -> Tensor:
    """Row-wise Jacobian ``[N, P, D]`` of ``physics(theta [N, D], context) -> [N, P]``.

    Uses ``D`` forward-mode products (:func:`torch.func.jvp`), so the cost is
    ``D`` forward passes and the result stays differentiable in ``theta``.

    Args:
        physics: Function of the parameters (and of the context) that treats each row on its own.
        theta: Parameters, ``[N, D]``.
        context: Second argument of ``physics``, one row each, if it takes one.
    """

    def f(t: Tensor) -> Tensor:
        return physics(t, context)

    cols = []
    for d in range(theta.shape[-1]):
        tangent = torch.zeros_like(theta)
        tangent[:, d] = 1.0
        cols.append(torch.func.jvp(f, (theta,), (tangent,))[1])
    return torch.stack(cols, dim=-1)


@dataclass(frozen=True)
class ForwardComponents:
    """Parts of a forward model: ``prediction = physics + residual``.

    Attributes:
        prediction: The sum, ``[N, P]``.
        physics: Output of the physical model, ``[N, P]``.
        residual: What the network adds, orthogonal to the columns of ``jacobian``.
        residual_parallel: What was projected out of it, ``[N, P]``.
        jacobian: Derivatives of ``physics`` by the parameters, ``[N, P, D]``.
    """

    prediction: Tensor
    physics: Tensor
    residual: Tensor
    residual_parallel: Tensor
    jacobian: Tensor


class OrthogonalResidualForward(nn.Module):
    r"""Physics-anchored forward model: a cheap model plus a learned residual.

    .. math::

        m(\theta) = g(\theta) + (I - P_\theta)\, r(\theta), \qquad
        P_\theta = J (J^\top W J)^{-1} J^\top W, \qquad J = \frac{\partial g}{\partial \theta},

    with :math:`W` the inverse noise variances. The residual cannot imitate a change of
    :math:`\theta`, so it leaves the fit of :math:`\theta` unchanged to first order. The part of a
    real discrepancy that does look like a change of :math:`\theta` still biases it.

    Args:
        physics: Cheap differentiable model ``(theta [N, D], context [N, F] | None) -> [N, P]``
            (any simulator or emulator written in torch). It may hold parameters.
        residual: Learned discrepancy ``(theta, context) -> [N, P]``.
        jacobian_fn: Optional ``(theta, context) -> [N, P, D]``; defaults to
            :func:`jacobian_rows` (forward-mode autodiff).
        ridge: Relative Tikhonov term on ``J^T W J`` for nearly degenerate
            parameters; the residual leaks into the Jacobian span at this relative level.
        detach_jacobian: Treat ``P_theta`` as constant in backprop (cheaper; exact
            when only the residual network is trained).
    """

    def __init__(
        self,
        physics: PhysicsFn,
        residual: nn.Module | Callable[[Tensor, Tensor | None], Tensor],
        *,
        jacobian_fn: Callable[[Tensor, Tensor | None], Tensor] | None = None,
        ridge: float = 1e-8,
        detach_jacobian: bool = False,
    ) -> None:
        super().__init__()
        self.physics = physics
        self.residual = residual
        self.jacobian_fn = jacobian_fn
        self.ridge = ridge
        self.detach_jacobian = detach_jacobian

    def _jacobian(self, theta: Tensor, context: Tensor | None) -> Tensor:
        if self.jacobian_fn is not None:
            return self.jacobian_fn(theta, context)
        return jacobian_rows(self.physics, theta, context)

    def _project(self, jac: Tensor, resid: Tensor, noise_std: Tensor | None) -> Tensor:
        if self.detach_jacobian:
            jac = jac.detach()
        if noise_std is not None:
            s = noise_std.expand_as(resid)
            jac_w, resid_w = jac / s.unsqueeze(-1), resid / s
        else:
            s, jac_w, resid_w = None, jac, resid
        # Columns of unit length: the units of a parameter do not matter.
        length = torch.linalg.vector_norm(jac_w, dim=-2, keepdim=True)
        jac_w = jac_w / torch.where(length > 0, length, 1.0)
        gram = jac_w.mT @ jac_w + self.ridge * torch.eye(jac_w.shape[-1]).to(jac_w)  # [N, D, D]
        coef = torch.linalg.solve(gram, jac_w.mT @ resid_w.unsqueeze(-1))
        par_w = (jac_w @ coef).squeeze(-1)
        return par_w if s is None else par_w * s

    def components(
        self, theta: Tensor, context: Tensor | None = None, *, noise_std: Tensor | None = None
    ) -> ForwardComponents:
        """Physics, projected residual, the projected-out part and the Jacobian."""
        base = self.physics(theta, context)
        raw = self.residual(theta, context)
        jac = self._jacobian(theta, context)
        par = self._project(jac, raw, noise_std)
        return ForwardComponents(base + raw - par, base, raw - par, par, jac)

    def forward(
        self, theta: Tensor, context: Tensor | None = None, *, noise_std: Tensor | None = None
    ) -> Tensor:
        return self.components(theta, context, noise_std=noise_std).prediction

    @torch.no_grad()
    def parallel_fraction(
        self,
        theta: Tensor,
        discrepancy: Tensor,
        context: Tensor | None = None,
        *,
        noise_std: Tensor | None = None,
    ) -> Tensor:
        """Per-row fraction ``|P d|^2 / |d|^2`` (in the ``W`` metric) of a discrepancy ``d [N, P]``.

        Apply it to ``observed - physics(theta_true)`` on anchor rows to measure
        how much of the real missing physics is degenerate with ``theta``.
        """
        jac = self._jacobian(theta, context)
        par = self._project(jac, discrepancy, noise_std)
        s = 1.0 if noise_std is None else noise_std
        num, den = (torch.linalg.vector_norm(v / s, dim=-1) for v in (par, discrepancy))
        return (num / den.clamp_min(torch.finfo(den.dtype).tiny)).square()
