r"""Dependence on normal scores: marginals plus a copula-like model make a joint.

By Sklar's theorem, any joint distribution with continuous marginal CDFs
:math:`F_j(\cdot \mid x)` factors into its marginals and a copula.  With normal
scores :math:`z_j = \Phi^{-1}(F_j(y_j \mid x))` and any density
:math:`q(z \mid x)` on the score space, the change of variables
:math:`y \mapsto z` gives the joint density

.. math::
    \log p(y \mid x) = \sum_{j=1}^d \log f_j(y_j \mid x) + \log q(z \mid x)
        - \sum_{j=1}^d \log \varphi(z_j),

which is a valid density for every :math:`q` (:class:`SklarJoint`).  The
marginals are any univariate distributions.  The models of the dependence, from the
simplest to the most flexible:

==================================  ===============================  =======
Model of :math:`q(z \mid x)`        Fit                              Density
==================================  ===============================  =======
:class:`IndependenceDependence`     none                             yes
:class:`SchaakeShuffle`             template of training scores      no
:class:`GaussianCopula`             shrunk correlation, closed form  yes
:class:`ConditionalGaussianCopula`  NLL, regressions in x            yes
:class:`MixtureDependence`          NLL, Gaussian mixture in x       yes
:class:`FlowDependence`             NLL, conditional spline flow     yes
==================================  ===============================  =======

:class:`~torchregress.joint.JointRegressor` takes the simplest one that held-out scores
support.  :class:`IndependenceDependence` and :class:`GaussianCopula` have an
``affine=True`` form that also fits a location and scale of each score.  Vine copulas are
not implemented.

:math:`q` is a *copula* density only if its marginals are standard normal.  A
fitted :math:`q` whose marginals drift also reshapes the per-target
predictives; that acts as a recalibration of the marginals and is allowed, but
then the joint is a marginally preconditioned model rather than "marginals plus
copula".  :meth:`Dependence.marginal_drift` reports it.

References:
    Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.

    Clark, M. et al. (2004). The Schaake shuffle. J. Hydrometeorology 5.

    Pinson, P. et al. (2009). From probabilistic forecasts to statistical
    scenarios of short-term wind power production. Wind Energy 12.

    Ledoit, O., Wolf, M. (2004). A well-conditioned estimator for
    large-dimensional covariance matrices. J. Multivariate Anal. 88.

    Pourahmadi, M. (1999). Joint mean-covariance models with applications to
    longitudinal data: unconstrained parameterisation. Biometrika 86.

    Klein, N., Hothorn, T., Barbanti, L., Kneib, T. (2022). Multivariate
    conditional transformation models. Scand. J. Statist. 49.

    Wen, R., Torkkola, K. (2019). Deep generative quantile-copula models for
    probabilistic forecasting. ICML time-series workshop.

    Ashok, A. et al. (2024). TACTiS-2: better, faster, simpler attentional
    copulas for multivariate time series. ICLR.

    Arpogaus, M., Kneib, T., Nagler, T., Rügamer, D. (2025). Hybrid Bernstein
    normalizing flows for flexible multivariate density regression.
    arXiv:2505.14164.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, cast

import torch
from numpy.typing import ArrayLike
from torch import Tensor, nn
from torch.distributions import Distribution, Independent, MultivariateNormal, Normal
from torch.types import _size

from .._parameters import Shown
from .._rows import not_fitted
from ..distributions._affine import _apply, _Map
from ..distributions._recalibrated import Rescored
from ..distributions._support import atoms, is_a
from ..distributions._univariate import _from_normal_scores, _normal_scores
from ..distributions.empirical import Empirical
from ..distributions.flow import FlowDistribution
from ..distributions.operators import _has_density
from ..distributions.pytree import _map_params, _register
from ..losses.gaussian import regression_factor
from ..losses.mdn import MixtureDensityLoss
from ..models._residual import ResidualNetwork
from ..models.flows import create_flow_model
from ..utils.numerics import (
    as_float,
    full_precision,
    learns,
    nearest_rows,
    normal_icdf,
    safe_cholesky,
    seeded,
    units_of,
)
from ..utils.validation import refuse_missing
from ._common import target_index, train
from .predictive import GaussianJoint, JointPredictive, as_joint

__all__ = [
    "ConditionalGaussianCopula",
    "Dependence",
    "FlowDependence",
    "GaussianCopula",
    "IndependenceDependence",
    "MixtureDependence",
    "SchaakeShuffle",
    "SklarJoint",
]

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


# ═══════════════════════════════════════════════════════════════════════════════
# the joint
# ═══════════════════════════════════════════════════════════════════════════════


def _univariate(marginals: Distribution) -> Distribution:
    """The univariate distributions behind ``Independent(marginals, 1)``."""
    while is_a(marginals, Independent):
        marginals = marginals.base_dist
    return marginals


class SklarJoint(JointPredictive):
    r"""Joint predictive from per-target marginals and a distribution of their normal scores.

    With :math:`z_j = \Phi^{-1}(\mathrm{clip}(F_j(y_j \mid x), \varepsilon, 1 - \varepsilon))`,

    .. math::
        \log p(y \mid x) = \sum_j \log f_j(y_j \mid x) + \log q(z \mid x)
            - \sum_j \log \varphi(z_j).

    A draw is :math:`y_j = F_j^{-1}(\Phi(z_j))` for :math:`z \sim q`. Missing targets, marginals
    and the latent map are those of ``scores``: exact for a Gaussian :math:`q` and for mixtures.
    Marginals without a density (draws) or with point masses (counts) give a joint that only draws.

    The density integrates to one when the clipping is inactive (``eps`` only alters it where
    some :math:`F_j` lies within ``eps`` of 0 or 1). When :math:`q` has standard-normal marginals
    those of the joint are exactly :math:`F_j`. When it does not (a fitted :math:`q` can drift,
    see :meth:`Dependence.marginal_drift`), the joint is still a valid density, with the
    :math:`F_j` recalibrated by the marginals of :math:`q`.

    Args:
        marginals: Univariate distributions with batch shape ``[n, d]``, such as
            ``Normal(mean, std)`` or a
            :class:`~torchregress.distributions.QuantileDistribution`.
        scores: Distribution of the normal scores with batch shape ``[n]`` and event shape
            ``[d]``, such as :meth:`Dependence.predictive` returns.
        eps: Clipping of the PIT values before :math:`\Phi^{-1}` (normal marginals need none).

    Example:
        >>> import torch
        >>> from torch.distributions import MultivariateNormal, Normal
        >>> from torchregress.joint import GaussianCopula, SklarJoint
        >>> _ = torch.manual_seed(0)
        >>> marginals = Normal(torch.zeros(3, 2), torch.tensor([1.0, 5.0]))
        >>> corr = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
        >>> z = MultivariateNormal(torch.zeros(2), corr).sample((2000,))
        >>> dist = SklarJoint(marginals, GaussianCopula().fit(z).predictive(3))
        >>> draws = dist.sample((4000,))  # [S, n, d]
        >>> draws[:, 0].std(dim=0).round(decimals=0)  # the marginals' scales
        tensor([1., 5.])
        >>> round(torch.corrcoef(draws[:, 0].T)[0, 1].item(), 1)  # the copula's dependence
        0.8
    """

    def __init__(self, marginals: Distribution, scores: Distribution, eps: float = 1e-6) -> None:
        marginals, scores = _univariate(marginals), as_joint(scores)
        shape = scores.batch_shape + scores.event_shape
        if marginals.event_shape or marginals.batch_shape != shape:
            raise ValueError(
                f"marginals must be univariate with the batch shape [n, d] = {list(shape)} of the "
                f"scores, got {list(marginals.batch_shape)} and event {list(marginals.event_shape)}"
            )
        if not 0.0 < eps < 0.5:
            raise ValueError("eps must lie in (0, 0.5)")
        self.marginals, self.scores, self.eps = marginals, scores, float(eps)
        super().__init__(scores.batch_shape, scores.event_shape)
        # A point mass has a range of normal scores, not one.
        smooth = _has_density(marginals) and not atoms(marginals)
        self.has_density = smooth and scores.has_density
        self.has_latent = smooth and scores.has_latent
        self.has_rsample = smooth and scores.has_rsample
        self.exact_marginals = smooth and scores.exact_marginals

    def _targets(self, z: Tensor) -> Tensor:
        return _from_normal_scores(self.marginals, z.to(self.device, self.dtype), self.eps)

    def sample(self, sample_shape: _size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self._targets(self.scores.sample(sample_shape))

    def rsample(self, sample_shape: _size = torch.Size()) -> Tensor:
        if not self.has_rsample:
            return super().rsample(sample_shape)
        return self._targets(self.scores.rsample(sample_shape))

    def normal_scores(self, y: Tensor) -> Tensor:
        """Normal scores of ``y`` under the marginals (same shape)."""
        return _normal_scores(self.marginals, self._check(y), self.eps)

    def log_prob(self, value: Tensor, mask: Tensor | None = None) -> Tensor:
        if not self.has_density:
            return super().log_prob(value)
        y = self._check(value)
        if mask is not None:
            mask = self._check_mask(y, mask)
            with torch.no_grad():
                medians = self._targets(torch.zeros_like(mask, dtype=y.dtype))
            y = torch.where(mask, y, medians)
        z = _normal_scores(self.marginals, y, self.eps)
        jac = self.marginals.log_prob(y) + 0.5 * z.square() + _HALF_LOG_2PI
        if mask is not None:
            jac = torch.where(mask, jac, 0.0)
        return jac.sum(-1) + self.scores.log_prob(z, mask)

    def to_latent(self, y: Tensor) -> Tensor:
        return self.scores.to_latent(self.normal_scores(y))

    def from_latent(self, z: Tensor) -> Tensor:
        return self._targets(self.scores.from_latent(self._check(z)))

    def marginal(self, dims: int | Sequence[int]) -> SklarJoint:
        idx = target_index(dims, self.event_dim)
        kept = _map_params(lambda t: t[:, idx], self.marginals)
        return SklarJoint(kept, self.scores.marginal(idx), self.eps)

    def _condition(self, known: list[int], rest: list[int], y: Tensor) -> Distribution | None:
        if not (_has_density(self.marginals) and not atoms(self.marginals)):
            return None  # a draw or a count has a range of normal scores, not one
        seen, left = (_map_params(lambda t: t[:, idx], self.marginals) for idx in (known, rest))
        given = self.scores._condition(known, rest, _normal_scores(seen, y, self.eps))
        return None if given is None else SklarJoint(left, given, self.eps)

    def _closed_marginals(self) -> Distribution | None:
        q = self.scores
        if isinstance(q, GaussianJoint):
            drift = torch.maximum(q.loc.abs(), (q.variance - 1.0).abs())
            if bool((drift <= 1e-5).all()):
                return self.marginals
        z = q._per_target() if q.exact_marginals else None
        if z is None or isinstance(z, Empirical):
            return None
        if type(self.marginals) is Normal:
            return _apply(z, _Map(0.0, self.marginals.scale, self.marginals.loc))
        return Rescored(self.marginals, z)


_register(
    SklarJoint,
    lambda d: (("marginals", "scores"), [d.marginals, d.scores], d.eps),
    lambda c, eps: SklarJoint(c[0], c[1], eps),
)


# ═══════════════════════════════════════════════════════════════════════════════
# the ladder
# ═══════════════════════════════════════════════════════════════════════════════


class Dependence(Shown, ABC):
    r"""Interface for a model of how the targets move together.

    It is a density :math:`q(z \mid x)` of the normal scores
    :math:`z_j = \Phi^{-1}(F_j(y_j \mid x))`, one per target, fitted on training rows.
    ``fit(z, x)`` learns from scores ``z [N, d]`` (and optionally covariates
    ``x [N, p]``); ``predictive(n, x)`` returns the distribution of the scores of ``n`` new
    rows (batch shape ``[n]``, event shape ``[d]``), to be passed to :class:`SklarJoint`.
    The models that use the covariates take them in any units, and clamp those of a new row to
    the range of the fitted ones.

    Examples:
        >>> import torch
        >>> from torchregress.joint import Dependence, GaussianCopula
        >>> _ = torch.manual_seed(0)
        >>> copula = GaussianCopula().fit(torch.randn(500, 2))  # a Dependence subclass
        >>> isinstance(copula, Dependence), copula.predictive(4).sample((10,)).shape
        (True, torch.Size([10, 4, 2]))
    """

    #: Short name used in the selection table.
    name: str = "dependence"
    #: ``predictive(...).log_prob`` is available.
    has_density: bool = True

    def __init__(self) -> None:
        self._event_dim: int | None = None
        self._like = torch.empty(0)  # of the dtype and on the device of the scores
        # Location, scale, minimum and maximum of each covariate
        self._units: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        #: Whether the model was fitted with covariates (and needs them to predict).
        self.conditional: bool = False
        #: Wall-clock seconds of the last :meth:`fit`.
        self.fit_time_: float = 0.0

    @abstractmethod
    def fit(self, z: ArrayLike, x: ArrayLike | None = None) -> Dependence:
        """Fit on training normal scores ``z [N, d]`` (and covariates ``x [N, p]``).

        The scores must be **out of fold**: computed from marginals that were
        not fitted on these rows (cross-fitting, or a held-out split).
        In-sample PITs are too uniform and too central, so the dependence
        stage would learn the marginal model's overfit rather than the
        dependence of the targets.  This is the caller's responsibility.
        """

    @abstractmethod
    def predictive(self, n: int, x: ArrayLike | None = None) -> Distribution:
        """Distribution of the scores of ``n`` rows (covariates ``x [n, p]`` when conditional)."""

    # -------------------------------------------------------------- derived
    @property
    def event_dim(self) -> int:
        """Number of targets ``d`` seen by :meth:`fit`."""
        if self._event_dim is None:
            raise not_fitted(self, "fit(z)")
        return self._event_dim

    def log_prob(self, z: ArrayLike, x: ArrayLike | None = None) -> Tensor:
        """Log score density ``[N]`` of ``z [N, d]`` (no gradient)."""
        if not self.has_density:
            raise NotImplementedError(f"{type(self).__name__} has no density")
        z = as_float(z)
        with torch.no_grad():
            return self.predictive(len(z), x).log_prob(z)

    def marginal_drift(self, z: ArrayLike, x: ArrayLike | None = None) -> dict[str, Tensor]:
        r"""How far the fitted :math:`q` is from having standard-normal marginals.

        For the rows of ``z`` (and ``x``), the implied marginal of each score
        :math:`z_j` under :math:`q(\cdot \mid x_i)` has mean :math:`m_{ij}`
        and variance :math:`s^2_{ij}`; returned per target ``[d]``:

        * ``"mean"``: :math:`\frac1n \sum_i m_{ij}` (0 for a copula),
        * ``"std"``: :math:`(\frac1n \sum_i s^2_{ij})^{1/2}` (1 for a copula),
        * ``"score_mean"``, ``"score_std"``: the same moments of the held-out
          scores ``z`` themselves (0 and 1 when the marginals are calibrated).

        Large drift means :math:`q` is recalibrating the marginals, see :class:`SklarJoint`.
        """
        z = as_float(z)
        with torch.no_grad():
            pred = as_joint(self.predictive(len(z), x))
            mean, var = pred.mean, pred.variance
        return {
            "mean": mean.mean(0),
            "std": var.mean(0).sqrt(),
            "score_mean": z.mean(0),
            "score_std": z.std(0),
        }

    # -------------------------------------------------------------- helpers
    def _remember(self, z: ArrayLike, x: ArrayLike | None) -> tuple[Tensor, Tensor | None]:
        """The rows of a fit as tensors, checked; keeps the units of the covariates."""
        z, x = as_float(z), None if x is None else as_float(x)
        if z.dim() != 2 or z.shape[0] < 2:
            raise ValueError(f"z must be [N, d] with N >= 2, got {tuple(z.shape)}")
        if x is not None and (x.dim() != 2 or x.shape[0] != z.shape[0]):
            raise ValueError(f"x must be [N, p] with N = {z.shape[0]}, got {tuple(x.shape)}")
        who = f"{type(self).__name__}.fit"
        refuse_missing(who, "z", z)
        if x is not None:
            refuse_missing(who, "x", x)
        self._event_dim = int(z.shape[1])
        self._like, self._units = z.new_empty(0), None
        if x is not None:
            x = x.to(z.device, torch.promote_types(x.dtype, z.dtype))
            self._units = (*units_of(x), x.amin(0), x.amax(0))
        return z, x

    def _covariates(self, n: int, x: ArrayLike | None) -> Tensor:
        """The covariates of ``n`` rows, standardised, within the range of the fitted rows: beyond
        it a network extrapolates arbitrarily."""
        assert self._units is not None
        x = None if x is None else as_float(x)
        if x is None or len(x) != n:
            raise ValueError(f"x must be [n, p] with n = {n}")
        loc, scale, low, high = self._units
        return ((x.to(loc).clamp(low, high) - loc) / scale).to(self._like)


def _score_moments(z: Tensor) -> tuple[Tensor, Tensor]:
    """Per-target mean and standard deviation ``[d]`` of scores ``z [N, d]`` (std floored)."""
    loc = z.mean(0)
    scale = (z - loc).square().mean(0).sqrt().clamp(min=1e-3)
    return loc, scale


class IndependenceDependence(Dependence):
    r"""Independent targets: :math:`q(z \mid x) = \mathcal N(0, I)`.

    The joint is the product of the marginals,
    :math:`p(y \mid x) = \prod_j f_j(y_j \mid x)`.

    With ``affine=True`` the location and scale of each score are fitted,
    :math:`q(z) = \mathcal N(m, \mathrm{diag}(s^2))` with :math:`m_j, s_j` the
    mean and standard deviation of the training scores of target ``j``.  The
    targets stay independent, but marginals that are biased, too wide or too
    narrow are corrected.  :class:`~torchregress.joint.JointRegressor` tries both
    forms, so that it does not take a richer model for that reason alone.

    Args:
        affine: Fit a per-target location and scale of the scores.

    Attributes:
        loc_, scale_: The fitted :math:`m` and :math:`s` ``[d]`` (0 and 1 without ``affine``).

    Example:
        >>> import torch
        >>> from torchregress.joint import IndependenceDependence
        >>> dep = IndependenceDependence().fit(torch.randn(100, 3))
        >>> dep.predictive(4).covariance_matrix[0].shape
        torch.Size([3, 3])
    """

    name = "independence"

    def __init__(self, affine: bool = False) -> None:
        super().__init__()
        self.affine = bool(affine)
        if self.affine:
            self.name = f"affine_{type(self).name}"
        self.loc_: Tensor | None = None
        self.scale_: Tensor | None = None

    @learns
    def fit(self, z: ArrayLike, x: ArrayLike | None = None) -> IndependenceDependence:
        start = time.perf_counter()
        z, _ = self._remember(z, None)
        if self.affine:
            self.loc_, self.scale_ = _score_moments(z)
        else:
            self.loc_, self.scale_ = torch.zeros_like(z[0]), torch.ones_like(z[0])
        self.fit_time_ = time.perf_counter() - start
        return self

    def predictive(self, n: int, x: ArrayLike | None = None) -> MultivariateNormal:
        if self.loc_ is None or self.scale_ is None:
            raise not_fitted(self, "fit(z)")
        return MultivariateNormal(
            self.loc_.expand(n, -1), scale_tril=torch.diag(self.scale_), validate_args=False
        )


def _low_rank_correlation(corr: Tensor, rank: int, n_iter: int = 50) -> Tensor:
    r"""Principal-factor fit :math:`R \approx V V^\top + \mathrm{diag}(\psi)` with unit diagonal."""
    d = corr.shape[0]
    psi = torch.zeros(d, dtype=corr.dtype, device=corr.device)
    factor = corr.new_zeros(d, rank)
    for _ in range(n_iter):
        reduced = corr - torch.diag(psi)
        vals, vecs = torch.linalg.eigh(reduced)
        top_vals = vals[-rank:].clamp(min=0.0)
        factor = vecs[:, -rank:] * top_vals.sqrt()
        psi = (1.0 - factor.square().sum(-1)).clamp(min=1e-3)
    approx = factor @ factor.mT + torch.diag(psi)
    inv_sd = approx.diagonal().rsqrt()
    return approx * inv_sd.unsqueeze(0) * inv_sd.unsqueeze(1)


class GaussianCopula(Dependence):
    r"""One correlation matrix for every row: :math:`q(z \mid x) = \mathcal N(0, R)`.

    :math:`R` is the sample correlation :math:`S` of the training scores,
    shrunk towards the identity, :math:`R = (1 - \lambda) S + \lambda I`.
    With ``shrinkage="auto"`` the intensity is the Ledoit--Wolf estimate
    restricted to the off-diagonal entries (the diagonal of a correlation
    matrix is not estimated): with standardised rows :math:`x_i`,

    .. math::
        \lambda = \min\Big(1, \frac{\sum_i \sum_{j \ne k}(x_{ij}x_{ik} - S_{jk})^2 / N^2}
            {\sum_{j \ne k} S_{jk}^2}\Big).

    With ``rank = r`` the shrunk correlation is replaced by a
    low-rank-plus-diagonal fit :math:`V V^\top + \mathrm{diag}(\psi)`
    (principal factors, rescaled to unit diagonal), ``r (d + 1)``
    parameters instead of ``d (d - 1) / 2``.  Covariates are ignored.

    With ``affine=True`` the location and scale of each score are fitted as
    well, :math:`q(z) = \mathcal N(m, D R D)` with :math:`D = \mathrm{diag}(s)`
    (see :class:`IndependenceDependence`): the same dependence, plus a
    correction of a global bias or mis-scaling of the marginals.

    Args:
        shrinkage: ``"auto"`` or an intensity in ``[0, 1]``.
        rank: Rank of the low-rank-plus-diagonal correlation (full when ``None``).
        affine: Fit a per-target location and scale of the scores.

    Attributes:
        correlation_: The fitted :math:`R` ``[d, d]``.
        shrinkage_: The intensity :math:`\lambda` used.
        loc_, scale_: The fitted :math:`m` and :math:`s` ``[d]`` (0 and 1 without ``affine``).

    Example:
        >>> import torch
        >>> from torchregress.joint import GaussianCopula
        >>> _ = torch.manual_seed(0)
        >>> corr = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
        >>> z = torch.distributions.MultivariateNormal(torch.zeros(2), corr).sample((2000,))
        >>> copula = GaussianCopula().fit(z)  # z: normal scores of the training targets
        >>> copula.predictive(3).covariance_matrix[0].round(decimals=1)
        tensor([[1.0000, 0.8000],
                [0.8000, 1.0000]])
    """

    name = "gaussian_copula"

    def __init__(
        self,
        shrinkage: str | float = "auto",
        rank: int | None = None,
        affine: bool = False,
    ) -> None:
        super().__init__()
        self.affine = bool(affine)
        if self.affine:
            self.name = f"affine_{type(self).name}"
        self.loc_: Tensor | None = None
        self.scale_: Tensor | None = None
        if isinstance(shrinkage, str):
            if shrinkage != "auto":
                raise ValueError(f"shrinkage must be 'auto' or a float, got {shrinkage!r}")
        elif not 0.0 <= float(shrinkage) <= 1.0:
            raise ValueError("shrinkage must lie in [0, 1]")
        if rank is not None and rank < 1:
            raise ValueError("rank must be at least 1")
        self.shrinkage = shrinkage
        self.rank = rank
        self.correlation_: Tensor | None = None
        self.shrinkage_: float = 0.0
        self._chol: Tensor | None = None

    @learns
    def fit(self, z: ArrayLike, x: ArrayLike | None = None) -> GaussianCopula:
        start = time.perf_counter()
        z, _ = self._remember(z, None)
        n_rows, d = z.shape
        centred = z - z.mean(0)
        std = centred.square().mean(0).sqrt().clamp(min=torch.finfo(z.dtype).tiny)
        xs = centred / std
        sample = xs.mT @ xs / n_rows
        eye = torch.eye(d).to(device=z.device, dtype=z.dtype)
        if isinstance(self.shrinkage, str):
            off = sample - eye
            delta = off.square().sum()
            row_sq = xs.square().sum(-1)
            beta = (
                row_sq.square().sum()
                - n_rows * sample.square().sum()
                - (xs.square() - 1.0).square().sum()
            ) / n_rows**2
            lam = 1.0 if float(delta) <= 0.0 else float((beta / delta).clamp(0.0, 1.0))
        else:
            lam = float(self.shrinkage)
        corr = (1.0 - lam) * sample + lam * eye
        # A constant score column has zero sample variance; a correlation matrix
        # has a unit diagonal whatever the data.
        corr = corr - torch.diag_embed(corr.diagonal()) + eye
        if self.rank is not None and self.rank < d:
            corr = _low_rank_correlation(corr, self.rank)
        self.shrinkage_ = lam
        self.correlation_ = corr
        self._chol = safe_cholesky(corr)
        if self.affine:
            self.loc_, self.scale_ = _score_moments(z)
        else:
            self.loc_, self.scale_ = torch.zeros_like(z[0]), torch.ones_like(z[0])
        self.fit_time_ = time.perf_counter() - start
        return self

    def predictive(self, n: int, x: ArrayLike | None = None) -> MultivariateNormal:
        if self._chol is None or self.loc_ is None or self.scale_ is None:
            raise not_fitted(self, "fit(z)")
        tril = self.scale_.unsqueeze(-1) * self._chol
        return MultivariateNormal(self.loc_.expand(n, -1), scale_tril=tril, validate_args=False)


# ────────────────────────────────────────────────────────────── models with a network


class _NetworkDependence(Dependence):
    """A score density whose parameters a network gives for each ``x``.

    Trained by Adam on the negative log-likelihood of the scores, with early stopping on
    ``val_fraction`` of the rows. The best weights are restored, and the initial ones are a
    candidate. Without ``x`` the network has a constant input.
    """

    def __init__(
        self,
        max_epochs: int,
        patience: int,
        lr: float,
        batch_size: int,
        val_fraction: float,
        seed: int,
    ) -> None:
        super().__init__()
        self.max_epochs, self.patience = int(max_epochs), int(patience)
        self.lr, self.batch_size = float(lr), int(batch_size)
        self.val_fraction, self.seed = float(val_fraction), int(seed)
        self.net_: nn.Module | None = None
        self.training_: dict[str, Any] = {}

    @abstractmethod
    def _network(self, d: int, context_dim: int) -> nn.Module:
        """The untrained network for ``d`` scores (``context_dim = 0`` without covariates)."""

    @abstractmethod
    def _distribution(self, context: Tensor) -> Distribution:
        """Distribution of the scores for the standardised covariates ``context``."""

    def _context(self, n: int, x: ArrayLike | None) -> Tensor:
        return self._like.new_ones(n, 1) if self._units is None else self._covariates(n, x)

    @learns
    def fit(self, z: ArrayLike, x: ArrayLike | None = None) -> _NetworkDependence:
        start = time.perf_counter()
        z, x = self._remember(z, x)
        self.conditional = x is not None
        n_rows, d = z.shape
        with seeded(self.seed):
            net = self._network(d, 0 if x is None else int(x.shape[1]))
        self.net_ = net.to(device=z.device, dtype=z.dtype)
        context = self._context(n_rows, x)
        generator = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(n_rows, generator=generator).to(z.device)
        n_val = min(max(1, round(self.val_fraction * n_rows)), n_rows - 1)
        val, rows = order[:n_val], order[n_val:]

        def nll(idx: Tensor) -> Tensor:
            return -self._distribution(context[idx]).log_prob(z[idx]).mean()

        result = train(
            self.net_,
            lambda idx: nll(rows[idx.to(z.device)]),
            int(rows.numel()),
            lambda: nll(val),
            max_epochs=self.max_epochs,
            patience=self.patience,
            batch_size=self.batch_size,
            lr=self.lr,
            generator=generator,
            include_initial=True,
            name=type(self).__name__,
        )
        self.net_.requires_grad_(False)
        self.training_ = {
            "initial_val_nll": result.initial,
            "best_val_nll": result.best,
            "epochs": len(result.history),
            "history": result.history,
        }
        self.fit_time_ = time.perf_counter() - start
        return self

    @full_precision
    def predictive(self, n: int, x: ArrayLike | None = None) -> Distribution:
        if self.net_ is None:
            raise not_fitted(self, "fit(z)")
        with torch.no_grad():
            return self._distribution(self._context(n, x))


class ConditionalGaussianCopula(_NetworkDependence):
    r"""Correlations that change with ``x``: a Gaussian on the scores, from a network.

    Each score is a linear regression on those before it (Pourahmadi 1999):

    .. math::
        z_j = \sum_{k < j} \phi_{jk}(x)\, z_k + \sigma_j(x)\, \varepsilon_j,
        \qquad \varepsilon \sim \mathcal N(0, I),

    so :math:`q(z \mid x)` is a Gaussian with mean zero. A network of the standardised
    covariates gives the slopes :math:`\phi` and the spreads :math:`\sigma`, trained by the
    negative log-likelihood of the scores. Its output layer starts at zero, where every slope
    is 0 and every spread 1: training starts from independent targets.  Early stopping on a
    held-out ``val_fraction`` of the rows restores the best weights (the initial weights
    included).

    The variances of :math:`q` are free, so it can rescale the score marginals; see
    :meth:`Dependence.marginal_drift`.

    Args:
        hidden_dim, n_blocks: Width of the residual network, and its number of blocks.
        max_epochs, patience, lr, batch_size, val_fraction: Adam training and
            early stopping (``max_epochs=0`` returns the initial model).
        seed: Initialisation and shuffling seed.

    Example:
        >>> import torch
        >>> from torchregress.joint import ConditionalGaussianCopula
        >>> _ = torch.manual_seed(0)
        >>> x = torch.rand(400, 1) * 2 - 1
        >>> e = torch.randn(400, 2)
        >>> z = torch.stack([e[:, 0], x[:, 0] * e[:, 0] + (1 - x[:, 0] ** 2).sqrt() * e[:, 1]], -1)
        >>> dep = ConditionalGaussianCopula(hidden_dim=16, max_epochs=50).fit(z, x)  # corr = x
        >>> cov = dep.predictive(2, x=torch.tensor([[-0.9], [0.9]])).covariance_matrix
        >>> bool(cov[0, 0, 1] < 0 < cov[1, 0, 1])  # the dependence changes sign with x
        True
    """

    name = "conditional_gaussian_copula"

    def __init__(
        self,
        *,
        hidden_dim: int = 64,
        n_blocks: int = 2,
        max_epochs: int = 200,
        patience: int = 20,
        lr: float = 1e-3,
        batch_size: int = 256,
        val_fraction: float = 0.15,
        seed: int = 0,
    ) -> None:
        super().__init__(max_epochs, patience, lr, batch_size, val_fraction, seed)
        self.hidden_dim, self.n_blocks = int(hidden_dim), int(n_blocks)

    def _network(self, d: int, context_dim: int) -> nn.Module:
        if not context_dim:
            raise ValueError("ConditionalGaussianCopula needs covariates x")
        net = ResidualNetwork(context_dim, d * (d + 1) // 2, self.hidden_dim, self.n_blocks)
        nn.init.zeros_(net.last.weight)
        nn.init.zeros_(net.last.bias)
        return net

    def _distribution(self, context: Tensor) -> MultivariateNormal:
        assert self.net_ is not None
        loc = context.new_zeros(self.event_dim)
        factor = regression_factor(self.net_(context), self.event_dim, 0.0)
        return MultivariateNormal(loc, scale_tril=factor, validate_args=False)


class MixtureDependence(_NetworkDependence):
    r"""Dependence with a few regimes: a Gaussian mixture on the scores, from a network.

    .. math::
        q(z \mid x) = \sum_{k=1}^{K} \pi_k(x)\,
            \mathcal N\big(z;\ \mu_k(x),\ L_k(x) L_k(x)^\top\big),

    a mixture density network (:class:`~torchregress.losses.MixtureDensityLoss`,
    full covariances up to 8 targets, diagonal beyond) of the standardised
    covariates, trained by negative log-likelihood with held-out early stopping
    (best weights restored, the initial ones included).  Without ``x`` the
    mixture is constant.

    It is meant for targets that move together between modes, or a correlation that
    switches sign, which no single Gaussian has.  Compared with :class:`FlowDependence` it
    has fewer parameters and needs fewer rows, and its predictive keeps exact
    marginals and exact densities under missing targets (a mixture of
    Gaussians marginalises in closed form), so
    :class:`SklarJoint` keeps ``exact_marginals``.  The component means and
    scales are free, so the fitted :math:`q` can also move and rescale the
    score marginals; see :meth:`Dependence.marginal_drift`.

    Args:
        n_components: Mixture components :math:`K`.
        hidden_dim, n_blocks: Width of the residual network, and its number of blocks.
        max_epochs, patience, lr, batch_size, val_fraction: Adam training and
            early stopping (``max_epochs=0`` returns the initial model).
        seed: Initialisation and shuffling seed.

    Example:
        >>> import torch
        >>> from torchregress.joint import MixtureDependence
        >>> _ = torch.manual_seed(0)
        >>> x = torch.randn(300, 1)
        >>> z = torch.randn(300, 2)
        >>> dep = MixtureDependence(n_components=2, hidden_dim=16, max_epochs=5).fit(z, x)
        >>> dep.predictive(4, x=torch.randn(4, 1)).sample((10,)).shape
        torch.Size([10, 4, 2])
    """

    name = "conditional_mixture"

    def __init__(
        self,
        n_components: int = 3,
        *,
        hidden_dim: int = 64,
        n_blocks: int = 2,
        max_epochs: int = 300,
        patience: int = 25,
        lr: float = 1e-3,
        batch_size: int = 256,
        val_fraction: float = 0.15,
        seed: int = 0,
    ) -> None:
        super().__init__(max_epochs, patience, lr, batch_size, val_fraction, seed)
        if int(n_components) < 1:
            raise ValueError(f"n_components must be positive, got {n_components}")
        self.hidden_dim, self.n_blocks = int(hidden_dim), int(n_blocks)
        self.n_components = int(n_components)
        self._loss: MixtureDensityLoss | None = None

    def _network(self, d: int, context_dim: int) -> nn.Module:
        covariance: Any = "full" if d <= 8 else "diagonal"
        self._loss = MixtureDensityLoss(self.n_components, d, covariance)
        return ResidualNetwork(
            max(context_dim, 1), self._loss.n_outputs, self.hidden_dim, self.n_blocks
        )

    def _distribution(self, context: Tensor) -> Distribution:
        assert self.net_ is not None and self._loss is not None
        return self._loss.distribution(self.net_(context))


def _zero_output_layer(layer: nn.Module) -> None:
    """Zero the parameters that produce a flow layer's spline parameters (identity map).

    Conditional and autoregressive layers have a hyper-network ``hyper``: its last
    module with a weight is zeroed.  Unconditional element-wise layers hold the
    spline parameters directly (``phi``): they are zeroed.
    """
    hyper = getattr(layer, "hyper", None)
    if isinstance(hyper, nn.Module):
        outputs = [
            m for m in hyper.modules() if isinstance(getattr(m, "weight", None), torch.Tensor)
        ]
        if not outputs:
            raise RuntimeError(f"no output layer found in {type(layer).__name__}.hyper")
        nn.init.zeros_(outputs[-1].weight)
        bias = getattr(outputs[-1], "bias", None)
        if isinstance(bias, torch.Tensor):
            nn.init.zeros_(bias)
        return
    phi = getattr(layer, "phi", None)
    params = list(phi.parameters()) if isinstance(phi, nn.Module) else []
    if not params:
        raise RuntimeError(f"cannot locate the spline parameters of {type(layer).__name__}")
    with torch.no_grad():
        for p in params:
            p.zero_()


class FlowDependence(_NetworkDependence):
    r"""Dependence of any shape: a conditional spline flow on the scores.

    :math:`q(z \mid x)` is a masked autoregressive rational-quadratic spline
    flow (:func:`~torchregress.models.create_flow_model`) conditioned on the
    standardised covariates, or unconditional when ``fit`` gets no ``x``; trained
    by negative log-likelihood with held-out early stopping (best weights
    restored, the initial ones included).

    **Identity initialisation.**  The last layer of every autoregressive
    conditioner is set to zero.  A zero output means equal bin widths and
    heights and unit knot derivatives (zuko's parametrisation,
    :math:`\exp(0) = 1`), which is exactly the identity spline on
    :math:`[-B, B]`; outside :math:`[-B, B]` the spline is the identity by
    construction.  Every layer is therefore the identity map for every
    ``x``, and the initial flow is exactly :math:`q(z \mid x) = \mathcal N(0, I)`
    (to floating-point rounding): training starts from independent targets.
    The earlier layers keep their random initialisation, so the gradient
    with respect to the zeroed layer is not zero.

    Scores are clipped to :math:`|z| \le \Phi^{-1}(1 - \varepsilon)` (4.75 for
    the default ``eps``), inside the default ``bound = 5``.

    Args:
        n_transforms: Autoregressive layers.
        hidden_dims: Widths of the hidden layers of each conditioner.
        max_epochs, patience, lr, batch_size, val_fraction: Training and early
            stopping (``max_epochs=0`` returns the identity flow).
        bound: Spline half-width :math:`B`.
        bins: Spline bins.
        seed: Initialisation and shuffling seed.

    Example:
        >>> import torch
        >>> from torchregress.joint import FlowDependence
        >>> _ = torch.manual_seed(0)
        >>> z = torch.randn(300, 2)
        >>> dep = FlowDependence(n_transforms=1, hidden_dims=(16,), max_epochs=3).fit(z)
        >>> dep.predictive(4).log_prob(torch.zeros(4, 2)).shape
        torch.Size([4])
    """

    name = "flow"

    def __init__(
        self,
        n_transforms: int = 3,
        *,
        hidden_dims: Sequence[int] = (64, 64),
        max_epochs: int = 300,
        patience: int = 25,
        lr: float = 1e-3,
        bound: float = 5.0,
        bins: int = 8,
        batch_size: int = 256,
        val_fraction: float = 0.15,
        seed: int = 0,
    ) -> None:
        super().__init__(max_epochs, patience, lr, batch_size, val_fraction, seed)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.n_transforms, self.bound, self.bins = int(n_transforms), float(bound), int(bins)

    def _network(self, d: int, context_dim: int) -> nn.Module:
        flow = create_flow_model(
            d,
            context_dim,
            n_transforms=self.n_transforms,
            hidden_dims=self.hidden_dims,
            bound=self.bound,
            bins=self.bins,
        )
        for layer in cast(Any, flow).transform.transforms:
            _zero_output_layer(layer)
        return flow

    def _distribution(self, context: Tensor) -> FlowDistribution:
        assert self.net_ is not None
        return FlowDistribution(self.net_, context)


# ─────────────────────────────────────────────────────────────── Schaake shuffle


def _rank_normal_scores(z: Tensor) -> Tensor:
    """Per-column normal scores of the ranks, :math:`\\Phi^{-1}(r / (N + 1))` (ties by order)."""
    n_rows = z.shape[0]
    ranks = torch.argsort(torch.argsort(z, dim=0, stable=True), dim=0, stable=True)
    return normal_icdf((ranks + 1).to(z.dtype) / (n_rows + 1))


class SchaakeShuffle(Dependence):
    r"""The ranks of the training rows as a template for draws (Schaake shuffle).

    The template is the set of training score vectors, each coordinate
    replaced by the normal score of its rank,
    :math:`t_{ij} = \Phi^{-1}(r_{ij} / (N + 1))`, so every template
    coordinate is the same standard-normal grid and the template carries
    only the rank dependence of the training scores (their empirical
    copula).  A draw for a new row is a template row drawn uniformly; pushed
    through :class:`SklarJoint`, this is the Schaake shuffle: marginal
    draws reordered to the ranks of a historical template (Clark et al.,
    2004).

    With ``n_neighbors = k`` the template of a new row is restricted to the
    ``k`` training rows nearest in standardised ``x`` (the "SimSchaake"
    variant of Schefzik, 2016), so the dependence can vary with
    ``x``.  There is no density.

    Args:
        n_neighbors: Template size per row (``None``: all training rows).

    Example:
        >>> import torch
        >>> from torchregress.joint import SchaakeShuffle
        >>> _ = torch.manual_seed(0)
        >>> z = torch.randn(500, 2)
        >>> z[:, 1] = 0.9 * z[:, 0] + 0.44 * z[:, 1]
        >>> shuffle = SchaakeShuffle().fit(z)  # resamples whole training score vectors
        >>> draws = shuffle.predictive(2).sample((1000,))  # [S, n, d]
        >>> round(torch.corrcoef(draws[:, 0].T)[0, 1].item(), 1)
        0.9
    """

    name = "schaake"
    has_density = False

    def __init__(self, n_neighbors: int | None = None) -> None:
        super().__init__()
        if n_neighbors is not None and n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1")
        self.n_neighbors = n_neighbors
        self.template_: Tensor | None = None
        self._x_train: Tensor | None = None

    @learns
    def fit(self, z: ArrayLike, x: ArrayLike | None = None) -> SchaakeShuffle:
        start = time.perf_counter()
        z, x = self._remember(z, x)
        self.template_ = _rank_normal_scores(z)
        if self.n_neighbors is not None:
            if x is None:
                raise ValueError("n_neighbors needs covariates x")
            self._x_train = self._covariates(len(x), x)
            self.conditional = True
        self.fit_time_ = time.perf_counter() - start
        return self

    def _neighbours(self, n: int, x: ArrayLike | None) -> Tensor:
        """The template rows ``[n, k]`` nearest to each row of ``x``."""
        assert self._x_train is not None and self.n_neighbors is not None
        k = min(self.n_neighbors, len(self._x_train))
        return nearest_rows(self._covariates(n, x), self._x_train, k)

    def predictive(self, n: int, x: ArrayLike | None = None) -> Empirical:
        if self.template_ is None:
            raise not_fitted(self, "fit(z)")
        if self.n_neighbors is None:
            rows = self.template_.unsqueeze(1).expand(-1, n, -1)
        else:
            rows = self.template_[self._neighbours(n, x).T]
        return Empirical(rows, event_dims=1)


# ─────────────────────────────────────────────────────────────── selection


def _select_dependence(
    candidates: Sequence[Dependence],
    z_val: Tensor,
    x_val: Tensor | None = None,
    n_se: float = 2.0,
) -> tuple[Dependence, dict[str, float]]:
    r"""Choose the simplest model that held-out scores support.

    Every fitted density candidate is scored by its held-out mean log score
    density :math:`\bar\ell_c = \frac1N \sum_i \log q_c(z_i \mid x_i)`.  An
    :class:`IndependenceDependence` is added in front when the list has
    none, and draws-only candidates (:class:`SchaakeShuffle`) are skipped.
    The list goes from the simplest model to the most complex one, and the choice is
    the first candidate that

    * scores at least as well as independence, :math:`\bar\ell_c \ge \bar\ell_0`, and
    * is within ``n_se`` standard errors of the best,
      :math:`\bar\ell_{\max} - \bar\ell_c \le n_{se}\,\mathrm{SE}`, with SE the
      standard error of the paired per-row differences.

    So the choice is never worse than independence on the validation data,
    and a more complex model is kept only when its gain is resolved.
    ``n_se = 0`` gives the plain arg-max.

    The conditional models and the flow can move and rescale the score marginals,
    so with miscalibrated marginals they gain log score without any
    dependence.  Put ``IndependenceDependence(affine=True)`` and
    ``GaussianCopula(affine=True)`` in the list (as
    :class:`~torchregress.joint.JointRegressor` does) so that a cheap model
    can absorb a global miscalibration and the richer ones are kept only
    for what they add beyond it; :meth:`Dependence.marginal_drift` reports
    how much of the chosen model is such a correction.

    Args:
        candidates: Fitted dependence models, simplest first.
        z_val: Held-out normal scores ``[N, d]`` (out of fold, as for ``fit``).
        x_val: Held-out covariates ``[N, p]`` (needed by conditional candidates).
        n_se: Tolerance in standard errors.

    Returns:
        The chosen model and the table ``{name: mean held-out log q}``
        (duplicate names get a ``#k`` suffix).
    """
    if n_se < 0:
        raise ValueError("n_se must be non-negative")

    def baseline(c: Dependence) -> bool:
        return isinstance(c, IndependenceDependence) and not c.affine

    ladder = [c for c in candidates if c.has_density]
    if not any(baseline(c) for c in ladder):
        ladder.insert(0, IndependenceDependence().fit(z_val))
    else:
        ladder.sort(key=lambda c: not baseline(c))
    names: list[str] = []
    scores: list[Tensor] = []
    for c in ladder:
        name, k = c.name, 2
        while name in names:
            name, k = f"{c.name}#{k}", k + 1
        names.append(name)
        scores.append(c.log_prob(z_val, x_val if c.conditional else None))
    raw_means = torch.stack([s.mean() for s in scores])
    # A candidate whose held-out score is not finite (NaN from a failed evaluation)
    # can never be chosen.
    means = torch.where(torch.isfinite(raw_means), raw_means, torch.full_like(raw_means, -math.inf))
    best = int(means.argmax())
    n_rows = int(z_val.shape[0])
    chosen = best
    for i in range(len(ladder)):
        if bool(means[i] < means[0]):
            continue
        diff = scores[best] - scores[i]
        se = float(diff.std() / math.sqrt(n_rows)) if n_rows > 1 else 0.0
        if float(means[best] - means[i]) <= n_se * se:
            chosen = i
            break
    return ladder[chosen], {name: float(m) for name, m in zip(names, raw_means)}
