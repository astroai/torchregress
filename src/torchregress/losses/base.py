r"""Base classes of the losses, and the losses that need nothing else.

Every loss is a module called as ``loss(y_pred, target, mask=None, weights=None)``:

- ``target`` has the shape of the prediction, or of its leading axes when the last axis of
  ``y_pred`` holds parameters (quantiles, bins, distribution parameters). ``[N]`` and
  ``[N, 1]`` match; nothing else broadcasts.
- ``mask`` is true where the target is observed. Masked targets may hold NaN: they change
  neither the value nor the gradient.
- ``weights`` and ``mask`` align on the leading axes, so ``[N]`` applies to ``[N, D]``. A weight
  of 0 takes a target out of the mean, but the gradient of a NaN stays NaN: mask it too.
- ``reduction="mean"`` returns :math:`\sum_i w_i \ell_i / \sum_i w_i`, ``"sum"`` returns
  :math:`\sum_i w_i \ell_i` and ``"none"`` the :math:`w_i \ell_i`.
- Under ``torch.autocast`` the loss is still computed in single precision.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    StudentT,
    constraints,
    transform_to,
)

from ..distributions._support import is_a, student_t, unchecked
from ..distributions.families import GEV, JohnsonSU, SinhArcsinh, SkewT
from ..distributions.masking import observed_log_prob
from ..utils.numerics import as_like, full_precision, not_half
from ..utils.reduction import by_row, effective_weights, reduce_values
from ..utils.validation import (
    match_shape,
    validate_positive,
    validate_reduction,
)

__all__ = [
    "BaseLoss",
    "DistributionLoss",
    "DistributionNLLLoss",
    "WeightedHuberLoss",
    "WeightedL1Loss",
    "WeightedMSELoss",
]


class BaseLoss(nn.Module):
    r"""Base class of every loss: shapes, masks, weights and reduction.

    A subclass defines :meth:`elementwise`, the loss :math:`\ell_i` of each entry.

    Args:
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Attributes:
        proper: ``True`` when the loss is a proper score of its prediction (its
            expectation is minimised by the true value of what it predicts), ``False``
            when it is not, ``None`` when the question does not apply (robust losses,
            penalties, representation losses).
        n_outputs: Size of the last axis of ``y_pred`` when the loss fixes it, the width
            to give the last layer of the network; ``None`` otherwise.

    Example:
        >>> import torch
        >>> from torchregress.losses import BaseLoss
        >>> class QuarticLoss(BaseLoss):
        ...     def elementwise(self, y_pred, target):
        ...         return (y_pred - target) ** 4
        >>> y = torch.tensor([0.0, float("nan"), 2.0])
        >>> QuarticLoss()(torch.zeros(3), y, mask=y.isfinite())
        tensor(8.)
    """

    proper: bool | None = None
    n_outputs: int | None = None
    _parameter_axes = 0  # trailing axes of y_pred that hold parameters, not targets

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = validate_reduction(reduction)

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        """Loss of each entry, in the shape of ``target``."""
        raise NotImplementedError(f"{type(self).__name__} must define elementwise or forward")

    __call__ = full_precision(nn.Module.__call__)

    def _outputs(self, y_pred: Tensor) -> Tensor:
        """``y_pred`` with its width checked, and in float32 where autocast gave less."""
        if self.n_outputs is not None and y_pred.shape[-1:] != (self.n_outputs,):
            raise ValueError(
                f"{type(self).__name__} needs {self.n_outputs} outputs on the last axis of "
                f"y_pred, got shape {tuple(y_pred.shape)}"
            )
        return not_half(y_pred)

    def _observed_target(self, y_pred: Tensor, target: Tensor, mask: Tensor | None) -> Tensor:
        """``target`` in the shape and dtype of the prediction, 1 where it is masked."""
        shape = y_pred.shape[: y_pred.dim() - self._parameter_axes]
        target = match_shape(target, shape).to(device=y_pred.device, dtype=y_pred.dtype)
        if mask is None:
            return target
        # A masked NaN must not reach the loss: its gradient would be NaN, even times 0.
        return torch.where(effective_weights(target, mask) > 0, target, 1.0)

    def _reduce(
        self, loss: Tensor, mask: Tensor | None = None, weights: Tensor | None = None
    ) -> Tensor:
        return reduce_values(loss, mask, weights, self.reduction)

    def forward(
        self,
        y_pred: Tensor,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        y_pred = self._outputs(y_pred)
        target = self._observed_target(y_pred, target, mask)
        return self._reduce(self.elementwise(y_pred, target), mask, weights)

    def extra_repr(self) -> str:
        return f"reduction={self.reduction!r}"


class WeightedMSELoss(BaseLoss):
    r"""Squared error :math:`\ell = (\hat y - y)^2`, with masks and sample weights.

    Args:
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.losses import WeightedMSELoss
        >>> y_pred, y = torch.tensor([1.0, 2.0]), torch.tensor([0.0, 0.0])
        >>> WeightedMSELoss()(y_pred, y, weights=torch.tensor([3.0, 1.0]))
        tensor(1.7500)
    """

    proper = True

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        return (y_pred - target).square()


class WeightedL1Loss(BaseLoss):
    r"""Absolute error :math:`\ell = |\hat y - y|`, minimised by the median.

    Args:
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.losses import WeightedL1Loss
        >>> WeightedL1Loss()(torch.tensor([1.0, 2.0]), torch.tensor([0.0, 0.0]))
        tensor(1.5000)
    """

    proper = True

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        return (y_pred - target).abs()


class WeightedHuberLoss(BaseLoss):
    r"""Huber loss: quadratic for small residuals :math:`r = \hat y - y`, linear beyond.

    .. math::

        \ell = \begin{cases} r^2 / 2 & |r| \le \delta \\
        \delta\,(|r| - \delta / 2) & |r| > \delta \end{cases}

    Args:
        delta: Residual size :math:`\delta` where the loss turns linear; 1.345 times the
            noise scale keeps 95% efficiency under Gaussian noise.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.losses import WeightedHuberLoss
        >>> loss = WeightedHuberLoss(delta=1.0, reduction="none")
        >>> loss(torch.tensor([0.5, 3.0]), torch.zeros(2))
        tensor([0.1250, 2.5000])

    Reference:
        Huber (1964), "Robust Estimation of a Location Parameter", Annals of
        Mathematical Statistics 35, 73-101.
    """

    def __init__(self, delta: float = 1.0, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.delta = float(validate_positive(delta, "delta"))

    def elementwise(self, y_pred: Tensor, target: Tensor) -> Tensor:
        return F.huber_loss(y_pred, target, reduction="none", delta=self.delta)


class DistributionLoss(BaseLoss):
    r"""Base class of the losses that score a predictive distribution.

    ``y_pred`` is a :class:`torch.distributions.Distribution` or the raw output of the
    network, which :meth:`distribution` turns into one. The default loss is the negative
    log likelihood :math:`\ell = -\log p(y)`; a partially masked row of a multivariate
    target is scored by the exact marginal of its observed entries.

    Subclass it for a head that :class:`DistributionNLLLoss` cannot build.

    Args:
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torch.distributions import Gumbel
        >>> from torchregress.losses import DistributionLoss
        >>> class GumbelLoss(DistributionLoss):
        ...     def distribution(self, y_pred):
        ...         loc, log_scale = y_pred.chunk(2, dim=-1)
        ...         return Gumbel(loc, log_scale.exp())
        ...
        >>> GumbelLoss()(torch.zeros(4, 2), torch.zeros(4, 1))
        tensor(1.)
    """

    accepts: tuple[type, ...] = ()  # Distribution types the loss scores; empty: any

    def distribution(self, y_pred: Any) -> Distribution:
        """The predictive distribution given by the network output ``y_pred``."""
        raise NotImplementedError(f"{type(self).__name__} has no packed form; pass a Distribution")

    def _resolve(self, pred: Any) -> Distribution:
        if not isinstance(pred, Distribution):
            return self.distribution(pred)
        base = pred.base_dist if is_a(pred, Independent) else pred
        if self.accepts and not isinstance(base, self.accepts):
            names = ", ".join(t.__name__ for t in self.accepts)
            raise TypeError(
                f"{type(self).__name__} scores {names} predictions, got "
                f"{type(pred).__name__}; use DistributionNLLLoss for any distribution"
            )
        return pred

    def _nll(
        self,
        dist: Distribution,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        loss = -observed_log_prob(dist, target, mask)[0]
        return self._reduce(loss, *by_row(loss, mask, weights))

    def forward(
        self,
        y_pred: Any,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        return self._nll(self._resolve(y_pred), target, mask, weights)


def _df(raw: Tensor, eps: float, others: Mapping[str, Any]) -> Tensor:
    return 2.0 + F.softplus(raw + 5.0) + eps


def _lean(raw: Tensor) -> Tensor:
    return 3.0 * torch.tanh(raw / 3.0)


# Shapes with a link of their own, from the raw output, ``eps`` and the parameters that come later
# in the family. They keep the mean and the variance where a prediction can be used: without the
# last four, an unusual row can get an interval 1e20 wide.
_LINKS: dict[tuple[type, str], Callable[[Tensor, float, Mapping[str, Any]], Tensor]] = {
    (StudentT, "df"): _df,
    (SkewT, "df"): _df,
    (GEV, "shape"): lambda raw, eps, others: (0.5 - eps) * torch.tanh(2.0 * raw),
    (JohnsonSU, "delta"): lambda raw, eps, others: 0.5 + F.softplus(raw),
    (JohnsonSU, "gamma"): lambda raw, eps, others: others["delta"] * _lean(raw),
    (SinhArcsinh, "tailweight"): lambda raw, eps, others: (
        0.5 + 2.5 * torch.sigmoid(raw - math.log(4.0))
    ),
    (SinhArcsinh, "skewness"): lambda raw, eps, others: _lean(raw),
}


def _constrain(raw: Tensor, constraint: constraints.Constraint, eps: float) -> Tensor:
    """Map a raw network output to a parameter that satisfies ``constraint``."""
    if isinstance(constraint, type(constraints.real)):
        return raw
    low = getattr(constraint, "lower_bound", None)
    if low is not None and getattr(constraint, "upper_bound", None) is None:
        if isinstance(constraint, type(constraints.nonnegative)):
            return low + raw.exp()
        return low + F.softplus(raw) + eps
    return transform_to(constraint)(raw)


class DistributionNLLLoss(DistributionLoss):
    r"""Negative log likelihood :math:`\ell = -\log p(y)` of any distribution.

    With a ``family``, ``y_pred`` is the raw output ``[..., P]`` of the network, one column
    per parameter of the family in the order of its ``arg_constraints`` (``columns``
    lists them). Each column goes through the link of its constraint: none for a real
    parameter, softplus for a positive one, exp for a nonnegative one (the log link of a
    count rate), a sigmoid for a bounded one. Without a ``family``, ``y_pred`` is the
    distribution itself.

    The shapes have narrower links, so that every prediction has a mean and a variance, and an
    unusual row no interval of an absurd width:

    - ``df`` of ``StudentT`` and ``SkewT``: :math:`2 + \mathrm{softplus}(z + 5)`, 7 for an
      output :math:`z = 0`;
    - ``shape`` of ``GEV``: :math:`\tanh(2z) / 2`, where its likelihood is regular too
      (Smith 1985);
    - ``delta`` of ``JohnsonSU``: :math:`1/2 + \mathrm{softplus}(z)`, and ``gamma``:
      :math:`3 \delta \tanh(z / 3)`;
    - ``tailweight`` of ``SinhArcsinh``: a sigmoid from 1/2 to 3, 1 for :math:`z = 0`, and
      ``skewness``: :math:`3 \tanh(z / 3)`.

    ``partial`` fixes any other value.

    The families of :mod:`torch.distributions` and :mod:`torchregress.distributions` with
    scalar parameters all work: ``Gamma``, ``Weibull``, ``Beta``, ``Poisson``,
    ``NegativeBinomial``, ``SkewNormal``, ``SkewT``, ``JohnsonSU``, ``SinhArcsinh``, ``GEV``,
    ``AsymmetricLaplace``, ``ZeroInflatedPoisson`` ...

    Args:
        family: Distribution class, or ``functools.partial`` of one to fix some of its
            parameters (``partial(StudentT, df=4.0)``). ``None`` scores distributions.
        eps: Smallest value of a positive parameter, and smallest distance of ``df`` from 2
            and of the shape of a ``GEV`` from its limits.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import SkewNormal
        >>> from torchregress.losses import DistributionNLLLoss
        >>> loss_fn = DistributionNLLLoss(SkewNormal)
        >>> loss_fn.columns
        ('loc', 'scale', 'alpha')
        >>> net = torch.nn.Linear(4, loss_fn.n_outputs)
        >>> x, y = torch.randn(8, 4), torch.randn(8)
        >>> loss_fn(net(x), y).shape, loss_fn.distribution(net(x)).batch_shape
        (torch.Size([]), torch.Size([8]))
        >>> DistributionNLLLoss()(torch.distributions.Laplace(torch.zeros(8), 1.0), y).shape
        torch.Size([])

    Reference:
        Smith (1985), "Maximum likelihood estimation in a class of nonregular cases",
        Biometrika 72, 67-90, doi:10.1093/biomet/72.1.67. Cannon (2010), "A flexible
        nonlinear modelling framework for nonstationary generalized extreme value analysis in
        hydroclimatology", Hydrological Processes 24, 673-685, doi:10.1002/hyp.7506 (the
        range of the shape).
    """

    proper = True

    def __init__(
        self,
        family: type[Distribution] | partial | None = None,
        *,
        eps: float = 1e-6,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        self.family = family
        self.eps = float(eps)
        self.columns: tuple[str, ...] = tuple(self._constraints())
        self.n_outputs = len(self.columns) or None

    def _constraints(self) -> dict[str, constraints.Constraint]:
        if self.family is None:
            return {}
        cls, fixed = self.family, ()
        if isinstance(cls, partial):
            if cls.args:
                raise ValueError("fix the parameters of a family by keyword")
            cls, fixed = cls.func, tuple(cls.keywords)
        if not (isinstance(cls, type) and issubclass(cls, Distribution)):
            raise TypeError(
                f"family must be a distribution class, as torch.distributions.Gamma is, got {cls!r}"
            )
        named = getattr(cls, "arg_constraints", None)
        if not isinstance(named, dict) or not named:
            raise TypeError(
                f"{cls!r} does not list its parameters; build the distribution yourself"
            )
        free = {k: c for k, c in named.items() if k not in fixed}
        if "logits" in free or "logits" in fixed or "probs" in fixed:
            free = {
                k: c for k, c in free.items() if k != ("logits" if "probs" in fixed else "probs")
            }
        if any(c.event_dim > 0 for c in free.values()):
            raise TypeError(
                f"{cls.__name__} has vector parameters; build the distribution yourself"
            )
        return free

    def distribution(self, y_pred: Tensor) -> Distribution:
        if self.family is None:
            raise TypeError(
                f"DistributionNLLLoss() scores a torch Distribution, got {type(y_pred).__name__}; "
                "pass family= to build one from network outputs"
            )
        y_pred = self._outputs(y_pred)
        fixed = isinstance(self.family, partial)
        cls: Any = self.family.func if fixed else self.family
        values: dict[str, Any] = dict(self.family.keywords) if fixed else {}
        for name in values.keys() & cls.arg_constraints:
            values[name] = as_like(values[name], y_pred)
        columns = zip(self._constraints().items(), y_pred.unbind(-1), strict=True)
        for (name, constraint), raw in reversed(list(columns)):
            if (cls, name) in _LINKS:
                values[name] = _LINKS[cls, name](raw, self.eps, values)
            else:
                values[name] = _constrain(raw, constraint, self.eps)
        if cls is StudentT:
            return student_t(values["df"], values["loc"], values["scale"])
        with unchecked():  # torch checks what a law builds inside
            return cls(**values | {"validate_args": False})

    def extra_repr(self) -> str:
        if self.family is None:
            return super().extra_repr()
        cls = self.family.func if isinstance(self.family, partial) else self.family
        return f"{cls.__name__}({', '.join(self.columns)}), {super().extra_repr()}"
