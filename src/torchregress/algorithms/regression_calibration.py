"""Regression calibration: the clean inputs of a regression, given the noisy ones."""

from __future__ import annotations

from typing import Self

import torch
from torch import Tensor
from torch.distributions import Distribution, MultivariateNormal, Normal

from .._parameters import Shown
from .._rows import not_fitted
from ..distributions._special import _lower_factor
from ..distributions._support import with_moments
from ..utils.numerics import full_precision, learns
from ..utils.validation import refuse_missing
from ._noisy_inputs import noisy_rows

__all__ = ["RegressionCalibration"]

_FLOOR = 1e-6  # smallest standard deviation kept, relative to that of the input
_N_ITERATIONS = 20  # of the row weights, which settle in a few


class RegressionCalibration(Shown):
    r"""Distribution of the clean inputs :math:`x` given the noisy ones :math:`w = x + u`.

    With :math:`x_i \sim \mathcal N(\mu, \Sigma_x)` and known noise
    :math:`u_i \sim \mathcal N(0, \Sigma_i)`,

    .. math::

        x_i \mid w_i \sim \mathcal N\bigl(\mu + K_i (w_i - \mu),\;
        (I - K_i)\, \Sigma_x\bigr), \qquad K_i = \Sigma_x (\Sigma_x + \Sigma_i)^{-1} .

    Train the regression of ``y`` on ``rc(x).mean`` instead of the noisy inputs. For a linear
    regression this gives the coefficients of the clean inputs, whatever their distribution, as
    long as the size of the noise does not depend on them. For a nonlinear one it is accurate
    where the function is close to linear over the width of ``rc(x)``.

    ``fit`` estimates :math:`\mu` and :math:`\Sigma_x` from the observed inputs alone, by
    moments: the covariance of :math:`w` minus that of the noise. An input with less noise
    counts more, with weight
    :math:`v_{ij} = 1 / (\Sigma_{x,jj} + \Sigma_{i,jj})` for input :math:`j` of row :math:`i`:

    .. math::

        \Sigma_{x,jk} = \frac{\sum_i v_{ij} v_{ik} \bigl[(w_{ij} - \mu_j)(w_{ik} - \mu_k)
        - \Sigma_{i,jk}\bigr]}{\sum_i v_{ij} v_{ik}} .

    Shapes:
        ``Normal(w, sigma)`` with ``w`` ``[N, D]``, or ``MultivariateNormal`` with batch shape
        ``[N]``, gives a ``MultivariateNormal`` over the ``D`` inputs; ``Normal`` with ``w``
        ``[N]`` gives a ``Normal``. The noise may differ from row to row, and is zero for an
        input known exactly.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.algorithms import RegressionCalibration
        >>> _ = torch.manual_seed(0)
        >>> clean = torch.randn(2000)
        >>> y = 2.0 * clean + 0.1 * torch.randn(2000)
        >>> x = Normal(clean + 0.5 * torch.randn(2000), 0.5)
        >>> rc = RegressionCalibration().fit(x)
        >>> rc(x).mean.shape
        torch.Size([2000])

    Reference:
        Carroll, Ruppert, Stefanski & Crainiceanu (2006), "Measurement Error in Nonlinear
        Models", 2nd ed., chapter 4, doi:10.1201/9781420010138.
    """

    def __init__(self) -> None:
        self.mean_: Tensor | None = None  # [D]
        self.covariance_: Tensor | None = None  # [D, D]

    @learns
    def fit(self, x: Distribution) -> Self:
        """Estimate the mean and covariance of the clean inputs from noisy rows ``x``."""
        w, noise = noisy_rows(x, least=2)
        refuse_missing("RegressionCalibration.fit", "x", w)
        dense = noise.dim() == 3
        noise_var = noise.diagonal(dim1=-2, dim2=-1) if dense else noise
        total = w.var(0)
        scale = torch.where(total > 0, total, 1.0).sqrt()
        signal = total
        for _ in range(_N_ITERATIONS):
            v = 1.0 / (signal + noise_var).clamp_min(_FLOOR**2 * scale.square()).expand(w.shape)
            mean = (v * w).sum(0) / v.sum(0)
            residual = v * (w - mean)
            if dense:
                noise_sum = torch.einsum("ni,nij,nj->ij", v, noise.expand(len(w), -1, -1), v)
            else:
                noise_sum = (v.square() * noise).sum(0).diag()
            covariance = (residual.T @ residual - noise_sum) / (v.T @ v)
            signal = covariance.diagonal().clamp_min(0.0)
        # In units of the observed scatter, the closest covariance without negative variances.
        values, vectors = torch.linalg.eigh(covariance / scale.outer(scale))
        root = scale.unsqueeze(-1) * vectors * values.clamp_min(_FLOOR**2).sqrt()
        self.mean_, self.covariance_ = mean, root @ root.T
        return self

    @full_precision
    def __call__(self, x: Distribution) -> Normal | MultivariateNormal:
        """Distribution of the clean inputs of the rows ``x``."""
        if self.mean_ is None or self.covariance_ is None:
            raise not_fitted(self, "fit(x)")
        w, noise = noisy_rows(x)
        noise = noise.diag_embed() if noise.dim() == 2 else noise
        mean, signal = self.mean_.to(w), self.covariance_.to(w)
        if w.shape[1] != len(mean):
            raise ValueError(f"fitted on {len(mean)} inputs, got {w.shape[1]}")
        gain = torch.linalg.solve(signal + noise, signal.expand(noise.shape)).mT
        centre = mean + (gain @ (w - mean).unsqueeze(-1)).squeeze(-1)
        eye = torch.eye(len(mean), dtype=w.dtype, device=w.device)
        # The covariance as a sum of squares, (I - K) S (I - K)' + K N K', never negative.
        floor = _FLOOR * signal.diagonal().sqrt().diag().expand(noise.shape)
        parts = [(eye - gain) @ torch.linalg.cholesky(signal), gain @ _root(noise), floor]
        factor = _lower_factor(torch.cat(parts, dim=-1))
        like = with_moments(x).mean
        if like.dim() == 1:
            sd = factor[:, 0, 0].expand(len(w))
            return Normal(centre[:, 0].to(like), sd.to(like), validate_args=False)
        return MultivariateNormal(centre.to(like), scale_tril=factor.to(like), validate_args=False)


def _root(covariance: Tensor) -> Tensor:
    """A square root of a covariance that may have rows of zeros."""
    values, vectors = torch.linalg.eigh(covariance)
    return vectors * values.clamp_min(0.0).sqrt().unsqueeze(-2)
