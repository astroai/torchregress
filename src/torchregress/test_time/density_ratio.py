"""Covariate shift: importance weights between two samples of inputs."""

from __future__ import annotations

import math

import torch
from numpy.typing import ArrayLike
from torch import Tensor

from .._parameters import Shown
from .._rows import not_fitted
from ..utils.numerics import as_like, to_f64, to_tensor, units_of

__all__ = ["DensityRatio"]


class DensityRatio(Shown):
    r"""Importance weights :math:`w(x) = p_t(x) / p_s(x)` between two samples of inputs.

    A logistic regression tells the target rows from the source rows. With both samples given
    the same total weight, its odds are the density ratio,

    .. math::
        w(x) = \frac{P(\text{target} \mid x)}{P(\text{source} \mid x)} = \exp(a + b^\top x),

    when :math:`\log w` is linear in the features (Qin 1998; Bickel, Brückner & Scheffer 2009).
    Pass features in which that is plausible: a few inputs and their squares, or the
    representation of the network whose predictions are to be corrected.

    With the weights of source rows, a mean over the source estimates one over the target, and a
    conformal predictor keeps its coverage on the target:
    ``SplitConformal().fit(pred, y, weights=w(x_cal))``, then ``cp(pred, test_weights=w(x))``.

    Args:
        l2: Ridge penalty on the coefficients of the standardized features. At zero, samples that
            a plane separates, whose ratio is unbounded, raise an error.

    Example:
        >>> import torch
        >>> from torchregress.test_time import DensityRatio
        >>> _ = torch.manual_seed(0)
        >>> source, target = torch.randn(2000, 1), torch.randn(2000, 1) + 1.0
        >>> w = DensityRatio().fit(source, target)
        >>> x = torch.tensor([[-1.0], [0.0], [1.0]])
        >>> w(x)  # the exact ratio is exp(x - 1 / 2): 0.22, 0.61, 1.65
        tensor([0.2350, 0.6198, 1.6345])

    References:
        Qin (1998). Inferences for case-control and semiparametric two-sample density ratio
        models. *Biometrika* 85, 619-630. https://doi.org/10.1093/biomet/85.3.619

        Bickel, Brückner & Scheffer (2009). Discriminative Learning Under Covariate Shift.
        *Journal of Machine Learning Research* 10, 2137-2155.
        https://www.jmlr.org/papers/v10/bickel09a.html
    """

    def __init__(self, l2: float = 1e-3) -> None:
        if not l2 >= 0:
            raise ValueError(f"l2 must be at least 0, got {l2}")
        self.l2 = float(l2)
        self._center: Tensor | None = None
        self._scale: Tensor | None = None
        self._beta: Tensor | None = None  # intercept first

    def fit(
        self,
        source: ArrayLike,
        target: ArrayLike,
        *,
        source_weights: ArrayLike | None = None,
        target_weights: ArrayLike | None = None,
    ) -> DensityRatio:
        """Fit on the features of both samples.

        Args:
            source: Features of the rows that the weights are for, ``[n, d]``.
            target: Features of the rows they should stand for, ``[m, d]``.
            source_weights: Weight of each source row, if it has one already.
            target_weights: Weight of each target row.
        """
        x_s = _features(source, "source")
        x_t = _features(target, "target").to(x_s.device)
        if x_s.shape[1] != x_t.shape[1]:
            raise ValueError(f"source has {x_s.shape[1]} features and target {x_t.shape[1]}")
        w = torch.cat(
            [_shares(source_weights, x_s, "source"), _shares(target_weights, x_t, "target")]
        )
        label = torch.cat([x_s.new_zeros(len(x_s)), x_t.new_ones(len(x_t))])
        x = torch.cat([x_s, x_t])
        self._center, self._scale = center, scale = units_of(x)
        self._beta = _logistic_regression((x - center) / scale, label, w, self.l2)
        return self

    def __call__(self, x: ArrayLike) -> Tensor:
        """Weights ``[n]`` of rows ``x [n, d]``."""
        if self._beta is None or self._center is None or self._scale is None:
            raise not_fitted(self, "fit(source, target)")
        x = to_tensor(x)
        z = (_features(x, "x").to(self._center) - self._center) / self._scale
        if z.shape[1] != len(self._center):
            raise ValueError(f"x has {z.shape[1]} features, the fit {len(self._center)}")
        dtype = x.dtype if x.is_floating_point() else torch.get_default_dtype()
        return (self._beta[0] + z @ self._beta[1:]).exp().to(device=x.device, dtype=dtype)


def _features(x: ArrayLike, name: str) -> Tensor:
    x = to_f64(x).detach()
    x = x.unsqueeze(1) if x.dim() == 1 else x
    if x.dim() != 2:
        raise ValueError(f"{name} must hold one row of features per sample, got {list(x.shape)}")
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"{name} has non-finite features")
    return x


def _shares(weights: ArrayLike | None, x: Tensor, name: str) -> Tensor:
    """Row weights that sum to one."""
    if not len(x):
        raise ValueError(f"{name} needs at least one row")
    if weights is None:
        return x.new_full((len(x),), 1.0 / len(x))
    w = as_like(weights, x).reshape(-1)
    if len(w) != len(x):
        raise ValueError(f"{name}_weights has {len(w)} entries for {len(x)} rows")
    if bool((w < 0).any()) or not 0.0 < float(w.sum()) < math.inf:
        raise ValueError(f"{name}_weights must be finite, non-negative and not all zero")
    return w / w.sum()


def _logistic_regression(x: Tensor, label: Tensor, w: Tensor, l2: float) -> Tensor:
    """Coefficients ``[1 + d]`` of a weighted ridge-logistic regression, by Newton's method. The
    intercept is not penalized, and the loss is a weighted mean."""
    x = torch.cat([torch.ones_like(x[:, :1]), x], 1)
    w = w / w.sum()
    penalty = torch.full_like(x[0], l2)
    penalty[0] = 0.0
    beta = torch.zeros_like(x[0])

    def loss(b: Tensor) -> tuple[float, float]:
        z = x @ b
        fit = float((w * (torch.nn.functional.softplus(z) - label * z)).sum())
        return fit, fit + 0.5 * float((penalty * b * b).sum())

    current = loss(beta)[1]
    for _ in range(100):
        p = torch.sigmoid(x @ beta)
        gradient = x.T @ (w * (p - label)) + penalty * beta
        if float(gradient.abs().max()) <= 1e-10:
            return beta
        hessian = (x * (w * p * (1 - p)).unsqueeze(1)).T @ x + torch.diag(penalty)
        step = torch.linalg.lstsq(hessian, gradient.unsqueeze(1)).solution.squeeze(1)
        slope, size = float(gradient @ step), 1.0
        while True:  # halve the step until the loss decreases enough
            candidate = beta - size * step
            fit, new = loss(candidate)
            if new <= current - 1e-4 * size * slope or size < 1e-10:
                break
            size *= 0.5
        gain, beta, current = current - new, candidate, new
        # Separable samples have no maximum-likelihood fit: the loss goes to zero, or one
        # coefficient to infinity.
        if fit < 1e-10 or float(beta.abs().max()) > 1e3:
            break
        if gain <= 1e-10 * max(1.0, abs(current)):
            return beta
    raise RuntimeError(
        "the two samples can be separated, so their density ratio is unbounded: they may not "
        "overlap, or pass l2 > 0"
    )
