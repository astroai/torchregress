"""Bayesian linear regression on fixed features, in one batch or online."""

from __future__ import annotations

import math

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Normal, StudentT

from .._parameters import Shown
from .._rows import not_fitted
from ..distributions._support import student_t
from ..utils.numerics import to_f64, to_tensor

__all__ = ["BayesianLinearHead"]


class BayesianLinearHead(Shown):
    r"""Bayesian linear regression on fixed features, with an exact posterior.

    A last layer for a frozen network, or a correction of its predictions that follows a stream
    of labels. For features :math:`\phi(x)` of dimension :math:`d`,

    .. math::
        y = a + \beta^\top \phi(x) + \varepsilon, \qquad
        \varepsilon \sim \mathcal N(0, \sigma^2), \qquad
        \beta_j \mid \sigma \sim \mathcal N(0, \tfrac{\sigma^2}{\tau s_j^2}),

    with flat priors on :math:`a` and :math:`\log \sigma`. All :math:`s_j = 1`, so that small
    features have small effects, as in the last layer of a network, or :math:`s_j` is the standard
    deviation of feature :math:`j`, if the rows favour that prior by a log Bayes factor above 3
    (Kass and Raftery 1995), as for features in different units. With rows weighted by
    :math:`w_i`, :math:`S = \operatorname{diag}(s^2)`,
    :math:`\Lambda = \tau S + \sum_i w_i (\phi_i - \bar\phi)(\phi_i - \bar\phi)^\top` and
    :math:`m = \Lambda^{-1} \sum_i w_i (\phi_i - \bar\phi)(y_i - \bar y)`, the prediction is a
    Student-t with :math:`\nu = \sum_i w_i - 1` degrees of freedom:

    .. math::
        y \mid x \sim t_\nu\Bigl(\bar y + m^\top (\phi - \bar\phi),\; s^2 \bigl[1
        + \tfrac{1}{\sum_i w_i} + (\phi - \bar\phi)^\top \Lambda^{-1} (\phi - \bar\phi)\bigr]\Bigr),
        \qquad \nu s^2 = \sum_i w_i (y_i - \bar y)^2 - m^\top \Lambda m .

    ``fit`` starts from no data and ``update`` adds rows. They give the same posterior however
    the rows are split between calls. With ``forgetting`` :math:`\lambda < 1` a row counts
    :math:`\lambda^k` after :math:`k` more rows, so the head follows a drift over the last
    :math:`1 / (1 - \lambda)` rows or so.

    Args:
        prior_precision: :math:`\tau`, with all :math:`s_j = 1`. Default: the value that maximizes
            the marginal likelihood of the rows seen so far, for each target.
        noise_std: :math:`\sigma`, if it is known; the prediction is then a Normal.
        forgetting: :math:`\lambda`, in ``(0, 1]``.

    Example:
        >>> import torch
        >>> from torchregress.test_time import BayesianLinearHead
        >>> _ = torch.manual_seed(0)
        >>> phi = torch.randn(50, 3)
        >>> y = 1.0 + phi @ torch.tensor([1.0, -2.0, 0.5]) + 0.1 * torch.randn(50)
        >>> head = BayesianLinearHead().fit(phi, y)
        >>> dist = head.distribution(torch.zeros(1, 3))
        >>> dist.mean, dist.stddev  # the truth is 1 and 0.1
        (tensor([1.0104]), tensor([0.1114]))

        Recalibrate a model online, as the labels arrive:

        >>> online = BayesianLinearHead(forgetting=0.99)
        >>> for step in range(10):
        ...     x = torch.randn(20)
        ...     prediction, label = x, 2.0 * x + 1.0 + 0.1 * torch.randn(20)
        ...     if step:
        ...         corrected = online.distribution(prediction[:, None])
        ...     _ = online.update(prediction[:, None], label)
        >>> (corrected.mean - label).square().mean().sqrt()
        tensor(0.0823)

    References:
        Bishop (2006). *Pattern Recognition and Machine Learning*, sections 3.3 and 3.5.

        Kass & Raftery (1995). Bayes factors. *JASA*, 90, 773-795.
        https://doi.org/10.1080/01621459.1995.10476572

        Harrison, Willes & Snoek (2024). Variational Bayesian Last Layers. *ICLR*.
        https://arxiv.org/abs/2404.11599
    """

    def __init__(
        self,
        *,
        prior_precision: float | None = None,
        noise_std: float | None = None,
        forgetting: float = 1.0,
    ) -> None:
        if prior_precision is not None and not prior_precision > 0:
            raise ValueError(f"prior_precision must be positive, got {prior_precision}")
        if noise_std is not None and not noise_std > 0:
            raise ValueError(f"noise_std must be positive, got {noise_std}")
        if not 0.0 < forgetting <= 1.0:
            raise ValueError(f"forgetting must be in (0, 1], got {forgetting}")
        self.prior_precision = prior_precision
        self.noise_std = noise_std
        self.forgetting = float(forgetting)
        # Weighted second moments of (1, features, targets), about the mean of the newest rows.
        self._moments: Tensor | None = None
        self._origin: Tensor | None = None
        self._n_features = 0
        self._target_shape = torch.Size()
        self._posterior: dict[str, Tensor] | None = None

    def fit(
        self, features: ArrayLike, y: ArrayLike, *, weights: ArrayLike | None = None
    ) -> BayesianLinearHead:
        """The posterior from rows ``features [n, d]`` and ``y [n]`` or ``[n, D]``, for which
        the ``D`` targets have their own coefficients and noise. ``weights`` multiply the log
        likelihood of each row."""
        self._moments = None
        return self.update(features, y, weights=weights)

    def update(
        self, features: ArrayLike, y: ArrayLike, *, weights: ArrayLike | None = None
    ) -> BayesianLinearHead:
        """Add rows to those seen so far, after forgetting some of these.

        Args:
            features: Features ``[n, d]`` of the new rows.
            y: Their targets, ``[n]`` or ``[n, D]``.
            weights: Weight of each new row, which multiplies its log likelihood.
        """
        phi, target = _rows(features), to_tensor(y).detach()
        n = len(phi)
        if not n:
            raise ValueError("BayesianLinearHead needs at least one row to learn from")
        if target.dim() not in (1, 2) or len(target) != n:
            raise ValueError(f"y must be [{n}] or [{n}, D], got {list(target.shape)}")
        z = torch.cat([phi, to_f64(target).to(phi).reshape(n, -1)], 1)
        if not bool(z.isfinite().all()):  # it would stay in the moments for good
            raise ValueError("features and y must be finite; leave out rows with missing values")
        if self._moments is None or self._origin is None:
            self._n_features, self._target_shape = phi.shape[1], target.shape[1:]
            self._origin = z.new_zeros(z.shape[1])
            self._moments = z.new_zeros(z.shape[1] + 1, z.shape[1] + 1)
        elif phi.shape[1] != self._n_features or target.shape[1:] != self._target_shape:
            raise ValueError(
                f"features and y have shapes {list(phi.shape)} and {list(target.shape)}, the "
                f"rows seen so far {[None, self._n_features]} and {[None, *self._target_shape]}"
            )
        w = self.forgetting ** torch.arange(n - 1, -1, -1, dtype=z.dtype, device=z.device)
        if weights is not None:
            given = to_f64(weights).to(z).reshape(-1)
            if len(given) != n or not bool(((given >= 0) & given.isfinite()).all()):
                raise ValueError(f"weights must hold {n} non-negative values")
            w = w * given
        if bool(w.sum() > 0):  # the origin goes along, or a stream far from its start loses digits
            origin = w @ z / w.sum()
            shift = torch.cat([z.new_zeros(1), self._origin - origin])
            cross = torch.outer(shift, self._moments[0] + 0.5 * self._moments[0, 0] * shift)
            self._moments, self._origin = self._moments + cross + cross.T, origin
        z = torch.cat([z.new_ones(n, 1), z - self._origin], 1)
        self._moments = self._moments * self.forgetting**n + (z * w.unsqueeze(1)).T @ z
        self._posterior = None
        return self

    def distribution(self, features: ArrayLike, *, include_noise: bool = True) -> Normal | StudentT:
        """The prediction for rows ``features [n, d]``, with the batch shape of ``y``. Without
        ``include_noise`` it is the posterior of the mean :math:`a + \\beta^\\top \\phi(x)`."""
        post = self._solve()
        phi = _rows(features)
        if phi.shape[1] != self._n_features:
            raise ValueError(f"expected {self._n_features} features, got {phi.shape[1]}")
        centred = phi.to(post["center"]) - post["center"]
        along = centred @ post["basis"]
        leverage = 1.0 / post["count"] + along.square() @ post["gain"]
        mean = post["mean"] + along @ post["coefficients"]
        scale = post["noise"] * (leverage + float(include_noise)).sqrt()
        x = to_tensor(features)
        ref = torch.empty(
            0,
            dtype=x.dtype if x.is_floating_point() else torch.get_default_dtype(),
            device=x.device,
        )
        shape = (len(phi), *self._target_shape)
        mean, scale = mean.to(ref).reshape(shape), scale.to(ref).reshape(shape)
        if self.noise_std is not None:
            return Normal(mean, scale, validate_args=False)
        df = post["df"].to(ref).expand(shape)
        return student_t(df, mean, scale)

    def _solve(self) -> dict[str, Tensor]:
        if self._moments is None or self._origin is None:
            raise not_fitted(self, "fit(features, y)")
        if self._posterior is not None:
            return self._posterior
        d = self._n_features
        count = self._moments[0, 0]
        least = 1 if self.noise_std is None else 0
        if not float(count) > least:
            raise RuntimeError(
                f"BayesianLinearHead needs a total weight above {least}, got {float(count):.3g}; "
                f"add rows{', or pass noise_std=' * least}"
            )
        center = self._moments[0, 1:] / count
        scatter = self._moments[1:, 1:] - count * torch.outer(center, center)
        total = scatter.diagonal()[d:]  # [D]
        df = count - 1.0
        one = torch.ones_like(center[:d])
        basis, gain, projected, evidence = self._ridge(scatter, total, df, one)
        if self.prior_precision is None:
            spread = (scatter.diagonal()[:d].clamp_min(0.0) / count).sqrt()
            rounding = 4.0 * torch.finfo(spread.dtype).eps * self._origin[:d].abs()
            spread = torch.where(spread > rounding, spread, 1.0)  # constant features have none
            other = self._ridge(scatter, total, df, spread)
            scaled = other[3] > evidence + 3.0  # [D]
            basis = torch.cat([basis, other[0]], 1)
            gain = torch.cat([gain * ~scaled, other[1] * scaled])
            projected = torch.cat([projected, other[2]])
        coefficients = gain * projected
        if self.noise_std is None:
            residual = total - (coefficients * projected).sum(0)
            floor = torch.finfo(total.dtype).eps * total + torch.finfo(total.dtype).tiny
            noise = (torch.maximum(residual, floor) / df).sqrt()
        else:
            noise = torch.full_like(total, self.noise_std)
        self._posterior = {
            "count": count,
            "df": df,
            "center": self._origin[:d] + center[:d],
            "mean": self._origin[d:] + center[d:],
            "basis": basis,
            "gain": gain,
            "coefficients": coefficients,
            "noise": noise,
        }
        return self._posterior

    def _ridge(
        self, scatter: Tensor, total: Tensor, df: Tensor, spread: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The fit with the prior ``N(0, sigma^2 / (tau spread^2))``, in the basis ``[d, d]`` that
        makes the scatter of the features diagonal: the basis, the variance ``[d, D]`` of each
        coefficient over that of the noise, the projected targets ``[d, D]`` and the log
        evidence ``[D]``."""
        d = len(spread)
        eigenvalues, vectors = torch.linalg.eigh(scatter[:d, :d] / torch.outer(spread, spread))
        eigenvalues = eigenvalues.clamp_min(0.0)
        basis = vectors / spread.unsqueeze(1)
        projected = basis.T @ scatter[:d, d:]

        def evidence(log_tau: Tensor) -> Tensor:
            """For ``[grid, D]`` prior precisions."""
            shrunk = eigenvalues.unsqueeze(1) + log_tau.exp().unsqueeze(1)  # [grid, d, D]
            log_det = (log_tau.unsqueeze(1) - shrunk.log()).sum(1)
            residual = total - (projected.square() / shrunk).sum(1)
            residual = torch.maximum(residual, 1e-12 * total + torch.finfo(total.dtype).tiny)
            if self.noise_std is None:
                return 0.5 * (log_det - df * residual.log())
            return 0.5 * (log_det - residual / self.noise_std**2)

        scale = eigenvalues.mean()
        if self.prior_precision is not None:
            log_tau = torch.full_like(total, math.log(self.prior_precision))
        else:  # the largest evidence, on nested grids; it is flat if all features are constant
            log_tau = torch.where(scale > 0, scale, 1.0).log().expand_as(total)
            # From 1e-16 of the scatter, as a prior must be this weak for targets without noise.
            step = torch.linspace(-2.0, 1.0, 61, dtype=total.dtype, device=total.device)[:, None]
            width = math.log(1e8) * (scale > 0)
            for _ in range(4):
                grid = log_tau + width * step
                log_tau = grid.gather(0, evidence(grid).argmax(0, keepdim=True))[0]
                width = 1.5 / 20 * width
        gain = (eigenvalues.unsqueeze(1) + log_tau.exp()).reciprocal()
        return basis, gain, projected, evidence(log_tau.unsqueeze(0))[0]


def _rows(features: ArrayLike) -> Tensor:
    phi = to_f64(features).detach()
    if phi.dim() != 2:
        raise ValueError(f"features must be [n, d], got {list(phi.shape)}")
    return phi
