"""Mixture density networks: a mixture of Gaussians or Student-t's as predictive density."""

from __future__ import annotations

import math
from typing import Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import MixtureSameFamily

from ..distributions.student_t_mixture import StudentTMixture
from ..utils.numerics import as_like, traced, work_dtype
from ..utils.validation import validate_positive
from .base import DistributionLoss
from .gaussian import regressions

__all__ = ["MixtureDensityLoss"]


class MixtureDensityLoss(DistributionLoss):
    r"""Negative log likelihood of a mixture density network.

    The network outputs the logits :math:`a_k`, means :math:`\mu_k` and spreads of ``K``
    components over ``D`` targets:

    .. math::

        \ell = -\log \sum_{k=1}^{K} \operatorname{softmax}(a)_k\;
            t_\nu(y;\, \mu_k, \Sigma_k) ,

    with Gaussian components for ``df = inf``. The mixture describes several modes, skewness
    and dependence between the targets. A row with missing targets is scored by the exact
    marginal of the others.

    Args:
        n_components: Number of components ``K``.
        n_targets: Number of targets ``D``.
        covariance_type: ``"diagonal"``: one standard deviation per target. ``"full"``: a
            linear regression of each target on those after it, for each component, as in
            :class:`MultivariateGaussianLoss`. The slopes and spreads make a triangular factor
            of :math:`\Sigma_k^{-1}`, so the log density needs no matrix solve.
        df: Degrees of freedom :math:`\nu` of the components; finite values tolerate outliers.
        learn_df: Train one shared :math:`\nu = \texttt{df}\, e^{\rho}` with the network,
            :math:`\rho` starting at 0. Give the optimiser ``loss_fn.parameters()`` too, at a
            learning rate of about 0.01.
        min_std: Smallest standard deviation of a target (diagonal) or of the noise of a
            regression (full).
        max_std: Largest spread of a component. Without it, the likelihood hardly sees a
            component of tiny weight and huge spread, whose draws are absurd. Diagonal: a
            bound on each standard deviation, one number or a tensor that broadcasts to
            ``[..., K, D]``. Full: one number, the largest root-mean-square standard deviation
            over the targets; a wider component shrinks as a whole. Components within the
            bound do not change.
        reduction: ``"mean"``, ``"sum"`` or ``"none"``.

    Attributes:
        n_outputs: Size of the network output: ``K (1 + 2 D)``, or
            ``K (1 + D + D (D + 1) / 2)`` with full covariance.

    Shapes:
        ``y_pred`` is ``[..., n_outputs]``: the logits, the means component by component, then
        the spreads before softplus (diagonal), or one lower triangle per component, row by row
        (full): entry ``(j, k)`` is ``D`` times the slope of target ``k`` on target ``j``, and
        ``(j, j)`` the :math:`s` of target ``j``, as in :class:`MultivariateGaussianLoss`. Or
        ``y_pred`` is a ``StudentTMixture`` or ``MixtureSameFamily``. ``target`` is
        ``[..., D]``, or ``[...]`` when ``D = 1``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import interval
        >>> from torchregress.losses import MixtureDensityLoss
        >>> loss_fn = MixtureDensityLoss(n_components=3, n_targets=2)
        >>> output = torch.nn.Linear(8, loss_fn.n_outputs)(torch.randn(16, 8))
        >>> loss_fn(output, torch.randn(16, 2)).shape
        torch.Size([])
        >>> low, high = interval(loss_fn.distribution(output), alpha=0.1)
        >>> low.shape
        torch.Size([16, 2])

    Reference:
        Bishop (1994), "Mixture Density Networks", Aston University, NCRG/94/004.
    """

    proper = True
    accepts = (StudentTMixture, MixtureSameFamily)
    max_std: Union[float, Tensor, None]

    def __init__(
        self,
        n_components: int,
        n_targets: int = 1,
        covariance_type: str = "diagonal",
        *,
        df: float = math.inf,
        learn_df: bool = False,
        min_std: float = 1e-3,
        max_std: Union[float, Tensor, None] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction)
        if covariance_type not in ("diagonal", "full"):
            raise ValueError(
                f"covariance_type must be 'diagonal' or 'full', got {covariance_type!r}"
            )
        if not df > 0:
            raise ValueError(f"df must be positive (math.inf for Gaussian components), got {df}")
        if learn_df and math.isinf(df):
            raise ValueError("learn_df needs a finite starting df")
        self.n_components, self.n_targets = int(n_components), int(n_targets)
        self.covariance_type = covariance_type
        spreads = n_targets if covariance_type == "diagonal" else n_targets * (n_targets + 1) // 2
        self.n_outputs = self.n_components * (1 + self.n_targets + spreads)
        self._df = float(df)
        self.raw_df = nn.Parameter(torch.zeros(())) if learn_df else None
        self.min_std = float(validate_positive(min_std, "min_std"))
        bound = None if max_std is None else torch.as_tensor(max_std)
        if bound is not None and not bool(((bound > min_std) & bound.isfinite()).all()):
            raise ValueError("max_std must be finite and larger than min_std")
        if bound is not None and covariance_type == "full" and bound.numel() != 1:
            raise ValueError("full components take one max_std")
        if isinstance(max_std, Tensor):
            self.register_buffer("max_std", max_std, persistent=False)
        else:
            self.max_std = max_std

    @property
    def df(self) -> Union[float, Tensor]:
        """Degrees of freedom of the components: a tensor when trained."""
        return self._df if self.raw_df is None else self._df * self.raw_df.exp()

    def _components(self, y_pred: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Logits ``[..., K]``, means ``[..., K, D]`` and spreads of a network output."""
        y_pred = self._outputs(y_pred)
        k, d = self.n_components, self.n_targets
        logits, means, raw = y_pred.split([k, k * d, y_pred.shape[-1] - k * (1 + d)], dim=-1)
        raw = raw.unflatten(-1, (k, -1))
        if self.covariance_type == "full":
            slopes, std = regressions(raw, d, self.min_std)
            eye = torch.eye(d, dtype=std.dtype, device=std.device)
            factor = (eye - slopes) / std.unsqueeze(-2)  # each target on those after it
            return logits, means.unflatten(-1, (k, d)), self._shrink(factor)
        std = F.softplus(raw) + self.min_std
        if self.max_std is not None:
            std = torch.minimum(std, as_like(self.max_std, std))
        return logits, means.unflatten(-1, (k, d)), std

    def _shrink(self, factor: Tensor) -> Tensor:
        r"""Bound the spread of full components, given their precision factors ``[..., K, D, D]``.

        The total variance :math:`\operatorname{tr} \Sigma_k` is the squared Frobenius norm of
        :math:`T_k^{-1}`. Above :math:`D\,\texttt{max\_std}^2`, the factor is scaled up to that
        total, which keeps its shape and its gradient. A factor too ill-conditioned for its
        dtype cannot be rescued by a scalar: it becomes the isotropic component at the bound.
        """
        if self.max_std is None:
            return factor
        work = work_dtype(factor.device)  # a nearly singular factor inverts in float64
        eye = torch.eye(factor.shape[-1], dtype=factor.dtype, device=factor.device)
        limit = self.max_std * math.sqrt(factor.shape[-1])

        def spread(f: Tensor) -> Tensor:
            inverse = torch.linalg.solve_triangular(f.to(work), eye.to(work), upper=False)
            return inverse.square().sum((-2, -1)).sqrt()

        with torch.no_grad():
            wide = factor.isfinite().all(-1).all(-1) & ~(spread(factor) <= limit)
        if not traced() and not bool(wide.any()):
            return factor
        # Without boolean indexing or host reads, so that a CUDA graph can capture it: the
        # other components see the identity, which keeps NaN out of their gradient.
        wide = wide[..., None, None]
        chosen = torch.where(wide, factor, eye)
        total = spread(chosen)
        fixed = chosen * (total / limit).to(factor.dtype)[..., None, None]
        condition = chosen.detach().to(work).square().sum((-2, -1)).sqrt() * total.detach()
        lost = ~fixed.isfinite().all(-1).all(-1) | ~(
            condition <= 0.01 / torch.finfo(factor.dtype).eps
        )
        isotropic = eye / self.max_std
        fixed = torch.where(lost[..., None, None], isotropic, fixed)
        return torch.where(wide, fixed, factor)

    def _mixture(self, logits: Tensor, means: Tensor, spreads: Tensor) -> StudentTMixture:
        df = self.df
        if isinstance(df, Tensor):
            df = df.to(means)
        name = "scale_diag" if self.covariance_type == "diagonal" else "precision_tril"
        return StudentTMixture(logits, means, df=df, **{name: spreads})

    def distribution(self, y_pred: Tensor) -> StudentTMixture:
        """The predicted mixture, with exact marginals, conditionals and quantiles."""
        return self._mixture(*self._components(y_pred))

    def extra_repr(self) -> str:
        return (
            f"n_components={self.n_components}, n_targets={self.n_targets}, "
            f"covariance_type={self.covariance_type!r}, {super().extra_repr()}"
        )
