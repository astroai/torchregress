"""Simulation extrapolation (SIMEX): remove the bias that noise in the inputs gives an estimate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.distributions import Distribution
from torch.utils import _pytree as pytree

from ..distributions._support import with_moments
from ..distributions.pytree import _lean
from ..utils.numerics import seeded, to_f64, to_tensor
from ._noisy_inputs import noisy_rows

__all__ = ["simex"]


def simex(
    estimator: Callable[[Tensor], Any],
    x: Distribution,
    *,
    levels: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0),
    n_replicates: int = 20,
    extrapolant: str = "reliability",
) -> dict[str, Any]:
    r"""Estimate what ``estimator`` would give on inputs without measurement noise.

    Noise in the inputs biases most estimates: it flattens a slope and washes out the
    structure of a curve. The noise cannot be taken out, but more can be added. With the
    observed inputs :math:`w_i = x_i + u_i`, :math:`u_i \sim \mathcal N(0, \Sigma_i)`, compute
    the estimate on inputs whose noise variance is :math:`1 + \lambda` times larger,

    .. math::

        \hat\theta(\lambda) = \mathbb E_{\epsilon}\Bigl[
        \hat\theta\bigl(w_i + \sqrt{\lambda}\, \epsilon_i\bigr)\Bigr], \qquad
        \epsilon_i \sim \mathcal N(0, \Sigma_i),

    fit a curve through its values at :math:`\lambda \ge 0`, and read the curve at
    :math:`\lambda = -1`, where no noise is left. This works for any estimator that can be run
    again, and needs no model of the clean inputs.

    The curve is a straight line in the reliability of the inputs, the share of their variance
    that is not noise:

    .. math::

        \hat\theta(\lambda) \approx a + b\, \rho(\lambda), \qquad
        \rho(\lambda) = \frac{1 - q}{1 + \lambda q}, \qquad \rho(-1) = 1,

    where :math:`q` is the share of noise in the variance of the observed inputs, in the
    direction where it is largest (the first eigenvalue of
    :math:`\operatorname{cov}(w)^{-1}\, \overline{\Sigma}`). The coefficients of a linear
    regression on one noisy input, with any number of exact ones, follow this line exactly.

    Args:
        estimator: Maps inputs in the shape of ``x`` to the estimate: a tensor, or a dict,
            list or tuple of tensors, such as the coefficients of a fit, or the predictions
            that a network trained on these inputs makes at clean inputs of your choice.
        x: The observed inputs with their noise: ``Normal(w, sigma)`` or
            ``MultivariateNormal(w, covariance)`` over the rows. The noise may differ from row
            to row, and is zero for an input known exactly.
        levels: Values of :math:`\lambda \ge 0` at which to compute the estimate.
        n_replicates: Number of noise draws per level, an even number.
        extrapolant: ``"reliability"`` as above, or ``"quadratic"``, the usual parabola in
            :math:`\lambda`, which corrects less but does not need the share of noise.

    Returns:
        A dict: ``"estimate"`` in the structure that ``estimator`` returns, ``"levels"``
        ``[L]``, and ``"curve"``, the estimates at the levels, with a first axis ``L``.

    Notes:
        Draws come in pairs :math:`\pm\epsilon`, and every level uses the same draws, and the
        same state of the random number generator inside ``estimator``. The noise of the
        simulation then mostly cancels in the extrapolation.

        To predict ``y`` for a new input that carries the same noise, regression of ``y`` on
        the noisy inputs is already right. SIMEX is for the relation with the clean input.

        For an error bar, resample the rows:
        ``block_bootstrap_ci(lambda i: simex(...)["estimate"], range(n))``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.algorithms import simex
        >>> _ = torch.manual_seed(0)
        >>> clean = torch.randn(2000)
        >>> y = 2.0 * clean + 0.1 * torch.randn(2000)
        >>> w = clean + 0.5 * torch.randn(2000)
        >>> def slope(w):
        ...     return torch.cov(torch.stack([w, y]))[0, 1] / w.var()
        ...
        >>> slope(w)
        tensor(1.6226)
        >>> simex(slope, Normal(w, 0.5))["estimate"]
        tensor(2.0178)

    Reference:
        Cook & Stefanski (1994), "Simulation-Extrapolation Estimation in Parametric
        Measurement Error Models", JASA 89, 1314-1328, doi:10.1080/01621459.1994.10476871.
    """
    if not isinstance(x, Distribution):
        raise TypeError(
            f"x must be a distribution such as Normal(w, sigma), got {type(x).__name__}"
        )
    if n_replicates < 2 or n_replicates % 2:
        raise ValueError(f"n_replicates must be an even number from 2 up, got {n_replicates}")
    grid = to_f64(levels)
    if grid.dim() != 1 or not (grid >= 0.0).all() or len(grid.unique()) < len(grid):
        raise ValueError(f"levels must be distinct numbers from 0 up, got {tuple(levels)}")
    weights = _extrapolation_weights(grid, extrapolant, x)

    w, x = with_moments(x).mean, _lean(x)
    totals: list[list[Tensor]] = [[] for _ in grid]
    counts = [0] * len(grid)
    values: list[Tensor] = []
    structure: Any = None
    for _ in range(n_replicates // 2):
        noise = x.sample() - w
        for sign in (1.0, -1.0):
            for i, level in enumerate(grid.tolist()):
                if level == 0.0 and sign < 0:
                    continue  # nothing to add: the inputs are those of +noise
                with seeded(None):
                    result = estimator(w + sign * level**0.5 * noise)
                leaves, structure = pytree.tree_flatten(result)
                values = [to_tensor(leaf).detach() for leaf in leaves]
                terms = [to_f64(v).clone() for v in values]
                totals[i] = [a + b for a, b in zip(totals[i], terms)] if counts[i] else terms
                counts[i] += 1

    curves, estimates = [], []
    for k, value in enumerate(values):
        curve = torch.stack([total[k] / count for total, count in zip(totals, counts)])
        dtype = value.dtype if value.is_floating_point() else torch.get_default_dtype()
        curves.append(curve.to(value.device, dtype))
        estimates.append(torch.tensordot(weights.to(curve), curve, 1).to(value.device, dtype))
    return {
        "estimate": pytree.tree_unflatten(estimates, structure),
        "levels": grid.to(w),
        "curve": pytree.tree_unflatten(curves, structure),
    }


def _extrapolation_weights(levels: Tensor, extrapolant: str, x: Distribution) -> Tensor:
    """Weights of the levels in the value at -1 of the least-squares curve through them."""
    step = 1.0 + levels  # every term but the constant vanishes at -1
    if extrapolant == "reliability":
        terms = [torch.ones_like(step), step / (1.0 + levels * _noise_share(x))]
    elif extrapolant == "quadratic":
        terms = [torch.ones_like(step), step, step**2]
    else:
        raise ValueError(f"extrapolant must be 'reliability' or 'quadratic', got {extrapolant!r}")
    if len(levels) < len(terms):
        raise ValueError(f"extrapolant={extrapolant!r} needs at least {len(terms)} levels")
    return torch.linalg.pinv(torch.stack(terms, dim=1))[0]


def _noise_share(x: Distribution) -> float:
    """Share of noise in the variance of the inputs, in the direction where it is largest."""
    w, noise = noisy_rows(x, least=2)
    covariance = noise.mean(0)
    covariance = covariance.diag() if covariance.dim() == 1 else covariance
    total = torch.atleast_2d(torch.cov(w.T))
    scale = total.diagonal().sqrt()
    scale = torch.where(scale > 0, scale, 1.0)
    # An exact input that is constant or repeated has no variance of its own: 1e-10 keeps the
    # factorisation, and its noise share stays zero.
    total = total / scale.outer(scale) + 1e-10 * torch.eye(len(scale)).to(total)
    root = torch.linalg.cholesky(total)
    half = torch.linalg.solve_triangular(root, covariance / scale.outer(scale), upper=False)
    share = torch.linalg.eigvalsh(torch.linalg.solve_triangular(root, half.T, upper=False))
    q = max(float(share[-1]), 0.0)
    if not q < 1.0:
        raise ValueError(
            f"in one direction the noise has {q:.2f} times the variance of the observed inputs, "
            "so no signal is left there: check the size of the noise, or drop noisy inputs that "
            "repeat each other"
        )
    return q
