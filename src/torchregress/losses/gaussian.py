"""Gaussian predictions: diagonal, full and low-rank covariances, and stabler variants."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import (
    Distribution,
    Independent,
    LowRankMultivariateNormal,
    MultivariateNormal,
    Normal,
)

from ..distributions._special import _low_rank_terms, _observed_terms
from ..distributions._support import is_a
from ..distributions.crps import exact_crps
from ..distributions.masking import decoupled, fill_masked, match_target
from ..utils.numerics import as_like, matvec
from ..utils.reduction import by_row, effective_weights
from ..utils.validation import match_shape, validate_positive
from .base import DistributionLoss

__all__ = [
    "BetaNLLLoss",
    "FaithfulGaussianLoss",
    "GaussianCRPSLoss",
    "GaussianNLLLoss",
    "LowRankGaussianLoss",
    "MultivariateGaussianLoss",
]


def spread(raw: Tensor) -> Tensor:
    """Standard deviations from raw outputs ``s``: ``exp(s / 2)`` up to 1, then ``1 + s / 2``."""
    half = 0.5 * raw
    above = half > 0
    return torch.where(above, 1.0 + half, half.masked_fill(above, 0.0).exp())


def regressions(
    raw: Tensor, size: int, min_std: float, positive: Callable[[Tensor], Tensor] = spread
) -> tuple[Tensor, Tensor]:
    """Slopes ``[..., size, size]`` of each target on those before it, zero from the diagonal
    on, and spreads ``[..., size]``, from the raw outputs ``[..., size (size + 1) / 2]``: a lower
    triangle row by row, with the spreads on the diagonal, before ``positive``.

    A slope is its output divided by ``size``. A target has up to ``size - 1`` of them: read as
    they are, those of an untrained layer add up to noise, and together they learn too fast.
    """
    row, column = torch.tril_indices(size, size, device=raw.device)
    table = raw.new_zeros(raw.shape[:-1] + (size, size))
    table[..., row, column] = raw
    return table.tril(-1) / size, positive(table.diagonal(dim1=-2, dim2=-1)) + min_std


def regression_factor(
    raw: Tensor, size: int, min_std: float, positive: Callable[[Tensor], Tensor] = spread
) -> Tensor:
    r"""Cholesky factor :math:`(I - \Phi)^{-1} \operatorname{diag}(\sigma)` of the covariance of
    those :func:`regressions`."""
    slopes, std = regressions(raw, size, min_std, positive)
    return torch.linalg.solve_triangular(
        -slopes, torch.diag_embed(std), upper=False, unitriangular=True
    )


class GaussianNLLLoss(DistributionLoss):
    r"""Negative log likelihood of a Gaussian with predicted mean and spread.

    .. math::

        \ell = \frac{1}{2} \left[ \log(2\pi\sigma^2) + \frac{(y - \mu)^2}{\sigma^2} \right],
        \qquad \sigma = \begin{cases} e^{s / 2} & s \le 0 \\ 1 + s / 2 & s > 0 \end{cases}

    The network outputs :math:`\mu` and :math:`s`, which is the log variance as long as
    :math:`\sigma \le 1`. Beyond, :math:`\sigma` grows linearly: the exponential of what a
    network extrapolates to on an unusual row can be astronomical. Standardize the targets.

    Args:
        min_variance: Smallest variance, which keeps the loss finite when the network fits
            a target exactly.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Shapes:
        ``y_pred`` is ``[..., 2 D]``, the ``D`` means and then the ``D`` values of :math:`s`,
        for a ``target`` of ``[..., D]``; or a pair ``(mean, s)``; or a ``Normal``.
        With ``Independent(Normal, 1)`` the loss is one joint value per row.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.losses import GaussianNLLLoss
        >>> loss_fn = GaussianNLLLoss()
        >>> output, y = torch.zeros(4, 2), torch.zeros(4)  # mean 0, variance 1
        >>> loss_fn(output, y)  # log(2 pi) / 2
        tensor(0.9189)
        >>> loss_fn(Normal(torch.zeros(4), 2.0), y)  # any Normal
        tensor(1.6121)
        >>> loss_fn.distribution(output).stddev.shape
        torch.Size([4, 1])
    """

    proper = True
    accepts = (Normal,)

    def __init__(self, min_variance: float = 1e-6, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.min_variance = float(validate_positive(min_variance, "min_variance"))

    def distribution(self, y_pred: Tensor | tuple[Tensor, Tensor]) -> Normal:
        if isinstance(y_pred, Tensor):
            if y_pred.shape[-1] % 2:
                raise ValueError(
                    "y_pred needs a mean and a spread per target on its last axis, got "
                    f"{tuple(y_pred.shape)}"
                )
            y_pred = y_pred.chunk(2, dim=-1)
        mean, raw = map(self._outputs, y_pred)
        std = spread(raw)
        # The gradient passes the floor, so that a spread below it can grow again.
        std = std + (math.sqrt(self.min_variance) - std).clamp_min(0.0).detach()
        return Normal(mean, std, validate_args=False)

    def _elementwise(
        self, y_pred: Any, target: Tensor, mask: Tensor | None
    ) -> tuple[Normal, Tensor]:
        """The Normal per entry, and the target in its shape with masked entries filled."""
        dist = self._resolve(y_pred)
        dist = dist.base_dist if is_a(dist, Independent) else dist
        target = match_target(dist, target)
        if mask is not None:
            target = fill_masked(dist, target, effective_weights(target, mask) > 0)
        return dist, target


class GaussianCRPSLoss(GaussianNLLLoss):
    r"""Continuous ranked probability score of a Gaussian prediction.

    With :math:`z = (y - \mu) / \sigma` and the standard normal :math:`\varphi, \Phi`,

    .. math::

        \ell = \sigma \left[ z\,(2\Phi(z) - 1) + 2\varphi(z) - \frac{1}{\sqrt\pi} \right].

    It is in the units of the target, and grows linearly with the error where the
    likelihood grows quadratically, so outliers pull less on the variance.
    Outputs and shapes are those of :class:`GaussianNLLLoss`.

    Args:
        min_variance: Smallest variance, as in :class:`GaussianNLLLoss`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.losses import GaussianCRPSLoss
        >>> GaussianCRPSLoss()(torch.zeros(4, 2), torch.zeros(4))  # (sqrt(2) - 1) / sqrt(pi)
        tensor(0.2337)

    Reference:
        Gneiting & Raftery (2007), "Strictly Proper Scoring Rules, Prediction, and
        Estimation", JASA 102, 359-378.
    """

    def forward(
        self,
        y_pred: Any,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        dist, target = self._elementwise(y_pred, target, mask)
        crps = exact_crps(dist, target)
        assert crps is not None
        return self._reduce(crps, mask, weights)


class BetaNLLLoss(GaussianNLLLoss):
    r"""Gaussian likelihood with the pull of each point on the mean evened out.

    The gradient of the Gaussian likelihood in the mean is divided by the variance, so points
    predicted as noisy hardly train the mean, and a poor fit can look like noise. This loss
    multiplies each term by a power of its variance, without gradient (:math:`\mathrm{sg}`):

    .. math::

        \ell = \mathrm{sg}(\sigma^{2})^{\beta}\;
            \frac{1}{2} \left[ \log(2\pi\sigma^2) + \frac{(y - \mu)^2}{\sigma^2} \right].

    :math:`\beta = 0` is :class:`GaussianNLLLoss`, and :math:`\beta = 1` trains the mean as
    squared error does. The value is no longer a likelihood: compare models with
    :func:`torchregress.metrics.nll`.

    Args:
        beta: Exponent :math:`\beta \ge 0`; the paper recommends 0.5.
        min_variance: As in :class:`GaussianNLLLoss`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.losses import BetaNLLLoss
        >>> output = torch.tensor([[0.0, 0.0], [0.0, 2.0]])  # standard deviations 1 and 2
        >>> BetaNLLLoss(beta=0.5, reduction="none")(output, torch.zeros(2)).squeeze(-1)
        tensor([0.9189, 3.2242])

    Reference:
        Seitzer et al. (2022), "On the Pitfalls of Heteroscedastic Uncertainty Estimation
        with Probabilistic Neural Networks", ICLR, arXiv:2203.09168.
    """

    def __init__(
        self, beta: float = 0.5, min_variance: float = 1e-6, reduction: str = "mean"
    ) -> None:
        super().__init__(min_variance, reduction)
        self.beta = float(validate_positive(beta, "beta", allow_zero=True))

    def forward(
        self,
        y_pred: Any,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        dist, target = self._elementwise(y_pred, target, mask)
        scale = dist.variance.detach() ** self.beta
        return self._reduce(-scale * dist.log_prob(target), mask, weights)


class FaithfulGaussianLoss(GaussianNLLLoss):
    r"""Squared error for the mean, likelihood for the variance, with no gradient between them.

    .. math::

        \ell = w\,(\mu - y)^2 + \frac{1}{2} \left[ \log(2\pi\sigma^2)
            + \frac{(y - \mathrm{sg}(\mu))^2}{\sigma^2} \right].

    The gradient on the mean output is that of plain least squares, whatever the variance output
    says, and the variance fits the residuals of that mean (:math:`\mathrm{sg}` stops the
    gradient). Layers that both outputs share still learn from the variance term. For a mean
    that trains as if it were alone, give each its own head and stop that gradient too:
    ``torch.cat([mean_head(h), spread_head(h.detach())], -1)`` of the shared features ``h``.

    Args:
        mean_weight: Weight :math:`w \ge 0` of the mean term: one number, or one per target.
        huber_delta: Replace :math:`(\mu - y)^2` by twice the Huber loss with this
            threshold, so that outliers pull less on the mean.
        min_variance: As in :class:`GaussianNLLLoss`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Example:
        >>> import torch
        >>> from torchregress.losses import FaithfulGaussianLoss
        >>> FaithfulGaussianLoss()(torch.zeros(4, 2), torch.ones(4))  # 1 + (log(2 pi) + 1) / 2
        tensor(2.4189)

    Reference:
        Stirn et al. (2023), "Faithful Heteroscedastic Regression with Neural Networks",
        AISTATS, arXiv:2212.09184.
    """

    mean_weight: float | Tensor

    def __init__(
        self,
        mean_weight: float | Sequence[float] | Tensor = 1.0,
        huber_delta: float | None = None,
        min_variance: float = 1e-6,
        reduction: str = "mean",
    ) -> None:
        super().__init__(min_variance, reduction)
        weight = torch.as_tensor(mean_weight, dtype=torch.get_default_dtype())
        if weight.dim() > 1 or not bool((weight.isfinite() & (weight >= 0)).all()):
            raise ValueError("mean_weight must be a nonnegative number, or one per target")
        if isinstance(mean_weight, (int, float)):
            self.mean_weight = mean_weight
        else:
            self.register_buffer("mean_weight", weight)
        self.huber_delta = (
            None if huber_delta is None else float(validate_positive(huber_delta, "huber_delta"))
        )
        self.proper = huber_delta is None

    def forward(
        self,
        y_pred: Any,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        dist, target = self._elementwise(y_pred, target, mask)
        if self.huber_delta is None:
            mean_term = (dist.loc - target).square()
        else:
            mean_term = 2.0 * F.huber_loss(
                dist.loc, target, reduction="none", delta=self.huber_delta
            )
        spread = Normal(dist.loc.detach(), dist.scale, validate_args=False)
        loss = as_like(self.mean_weight, mean_term) * mean_term - spread.log_prob(target)
        return self._reduce(loss, mask, weights)


class _CovarianceLoss(DistributionLoss):
    """Scores the outputs themselves. A ``Distribution`` would first factorize or invert a matrix
    for each row, which loses digits, can fail, and lets a GPU wait."""

    proper = True
    n_targets: int

    def _terms(self, raw: Tensor, resid: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor]:
        r"""``r^T Sigma^{-1} r`` and ``log det(Sigma) / 2`` over the observed targets."""
        raise NotImplementedError

    def forward(
        self,
        y_pred: Any,
        target: Tensor,
        mask: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> Tensor:
        if isinstance(y_pred, Distribution):
            return super().forward(y_pred, target, mask, weights)
        y_pred, d = self._outputs(y_pred), self.n_targets
        mean = y_pred[..., :d]
        resid = match_shape(target.to(mean), mean.shape) - mean
        count = torch.full_like(mean[..., 0], d)
        if mask is not None:
            mask = effective_weights(mean, mask) > 0
            count = mask.sum(-1).to(mean)
            resid = torch.where(mask, resid, 0.0)
        quad, half_log_det = self._terms(y_pred[..., d:], resid, mask)
        loss = 0.5 * quad + half_log_det + 0.5 * math.log(2.0 * math.pi) * count
        return self._reduce(loss, *by_row(loss, mask, weights))


class MultivariateGaussianLoss(_CovarianceLoss):
    r"""Negative log likelihood of a Gaussian with full covariance over ``D`` targets.

    .. math::

        \ell = \frac{1}{2} \left[ D \log 2\pi + \log\det\Sigma
            + (y - \mu)^\top \Sigma^{-1} (y - \mu) \right] .

    The network predicts the covariance as a regression of each target on those before it,
    with any slopes :math:`\phi_{jk}` and spreads :math:`\sigma_j > 0`:

    .. math::

        y_j = \mu_j + \sum_{k < j} \phi_{jk} (y_k - \mu_k) + \sigma_j \varepsilon_j,
        \qquad \Sigma = L L^\top, \quad L = (I - \Phi)^{-1} \operatorname{diag}(\sigma) .

    A row with missing targets is scored by the exact marginal of the others.

    Args:
        n_targets: Number of targets ``D``.
        min_std: Smallest :math:`\sigma_j`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Attributes:
        n_outputs: Size of the network output, ``D (D + 3) / 2``.

    Shapes:
        ``y_pred`` is ``[..., n_outputs]``: the mean, then the regressions one after the
        other, each with its :math:`D\phi_{jk}` and then its :math:`s` for a spread as in
        :class:`GaussianNLLLoss`; or a ``MultivariateNormal``. ``target`` is ``[..., D]``.
        The factor :math:`D` lets a network start near independent targets and keeps its many
        slopes from learning faster than the rest.

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal
        >>> from torchregress.losses import MultivariateGaussianLoss
        >>> loss_fn = MultivariateGaussianLoss(n_targets=3)
        >>> net = torch.nn.Linear(8, loss_fn.n_outputs)
        >>> loss_fn(net(torch.randn(16, 8)), torch.randn(16, 3)).shape
        torch.Size([])
        >>> cov = torch.tensor([[1.0, 0.6], [0.6, 1.0]])
        >>> dist = MultivariateNormal(torch.zeros(4, 2), cov)
        >>> MultivariateGaussianLoss(2)(dist, torch.zeros(4, 2))
        tensor(1.6147)

    Reference:
        Pourahmadi (1999), "Joint Mean-Covariance Models with Applications to Longitudinal
        Data: Unconstrained Parameterisation", Biometrika 86, 677-690.
    """

    accepts = (MultivariateNormal,)

    def __init__(self, n_targets: int, min_std: float = 1e-3, reduction: str = "mean") -> None:
        super().__init__(reduction)
        self.n_targets = int(n_targets)
        self.n_outputs = self.n_targets * (self.n_targets + 3) // 2
        self.min_std = float(validate_positive(min_std, "min_std"))

    def distribution(self, y_pred: Tensor) -> MultivariateNormal:
        y_pred, d = self._outputs(y_pred), self.n_targets
        factor = regression_factor(y_pred[..., d:], d, self.min_std)
        return MultivariateNormal(y_pred[..., :d], scale_tril=factor, validate_args=False)

    def _terms(self, raw: Tensor, resid: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor]:
        slopes, std = regressions(raw, self.n_targets, self.min_std)
        if mask is None:  # the regressions one by one
            z = (resid - matvec(slopes, resid)) / std
            return z.square().sum(-1), std.log().sum(-1)
        eye = torch.eye(self.n_targets, dtype=std.dtype, device=std.device)
        root = ((eye - slopes) / std.unsqueeze(-1)).mT  # Sigma^-1 = root root^T
        return _observed_terms(root, resid, mask, precision=True)


class LowRankGaussianLoss(_CovarianceLoss):
    r"""Negative log likelihood of a Gaussian with a low-rank plus diagonal covariance.

    .. math::

        \Sigma = V V^\top + \operatorname{diag}(\sigma_1^2, \dots, \sigma_D^2), \qquad
        V \in \mathbb R^{D \times r} .

    The cost grows as :math:`D r^2`, against :math:`D^3` for the full covariance of
    :class:`MultivariateGaussianLoss`: use it for spectra, images and other long targets.

    Args:
        n_targets: Number of targets ``D``.
        rank: Number of columns ``r`` of :math:`V`.
        min_std: Smallest :math:`\sigma_d`.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Attributes:
        n_outputs: Size of the network output, ``D (r + 2)``.

    Shapes:
        ``y_pred`` is ``[..., n_outputs]``: the mean, :math:`\sqrt D\, V` row by row, then the
        :math:`s` of each :math:`\sigma_d`, as in :class:`GaussianNLLLoss`; or a
        ``LowRankMultivariateNormal``. ``target`` is ``[..., D]``.

    Example:
        >>> import torch
        >>> from torchregress.losses import LowRankGaussianLoss
        >>> loss_fn = LowRankGaussianLoss(n_targets=100, rank=2)
        >>> net = torch.nn.Linear(8, loss_fn.n_outputs)
        >>> pred = loss_fn.distribution(net(torch.randn(16, 8)))
        >>> pred.cov_factor.shape, loss_fn(pred, torch.randn(16, 100)).shape
        (torch.Size([16, 100, 2]), torch.Size([]))
    """

    accepts = (LowRankMultivariateNormal,)

    def __init__(
        self, n_targets: int, rank: int, min_std: float = 1e-3, reduction: str = "mean"
    ) -> None:
        super().__init__(reduction)
        self.n_targets, self.rank = int(n_targets), int(rank)
        self.n_outputs = self.n_targets * (self.rank + 2)
        self.min_std = float(validate_positive(min_std, "min_std"))

    def _factor(self, raw: Tensor) -> tuple[Tensor, Tensor]:
        """``V`` and the variances ``sigma^2``."""
        factor, spreads = raw.split([self.n_targets * self.rank, self.n_targets], dim=-1)
        variance = (spread(spreads) + self.min_std).square()
        # A column adds up over all targets: its scale must not grow with their number.
        factor = factor.unflatten(-1, (self.n_targets, self.rank)) / math.sqrt(self.n_targets)
        return factor, variance

    def distribution(self, y_pred: Tensor) -> LowRankMultivariateNormal:
        y_pred, d = self._outputs(y_pred), self.n_targets
        factor, variance = self._factor(y_pred[..., d:])
        return LowRankMultivariateNormal(y_pred[..., :d], factor, variance, validate_args=False)

    def _terms(self, raw: Tensor, resid: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor]:
        factor, variance = self._factor(raw)
        if mask is not None:
            factor, variance = decoupled(factor, variance, mask)
        return _low_rank_terms(factor, variance, resid)
