r"""Multiple testing: false-discovery-rate control and sparse-signal detection.

For scans that test many hypotheses at once, such as the positions and widths of a candidate
feature, the objects of a survey or the cells of a map.

- :func:`benjamini_hochberg` keeps the false-discovery rate below a level, from p-values.
- :func:`e_benjamini_hochberg` does so under any dependence, from e-values. Those of successive
  rounds of a scan can be averaged or multiplied first.
- :func:`higher_criticism` detects a signal in a few of many tests, which their sum would dilute.
- :func:`empirical_p_values` turns any statistic into p-values, from draws under the null.
- :func:`shift_log_e_value` computes the log-likelihood-ratio e-value
  :math:`\log p(y - \delta) - \log p(y)` of an additive shift against any predictive distribution.
- :func:`combine_log_e_values` merges log-e-values in log space by product (independent or
  sequential; Ramdas et al. 2023) or weighted average / method of mixtures (arbitrary dependence;
  Vovk and Wang 2021).
- :func:`calibrate_log_e_values` recalibrates learned log-e-values against held-out null draws
  so :math:`\mathbb{E}[\tilde E] \le 1` before multiplying or applying :func:`e_benjamini_hochberg`.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor
from torch.distributions import Distribution

__all__ = [
    "benjamini_hochberg",
    "calibrate_log_e_values",
    "combine_log_e_values",
    "e_benjamini_hochberg",
    "empirical_p_values",
    "higher_criticism",
    "shift_log_e_value",
]


def _probabilities(p_values: Tensor, *, missing: bool) -> Tensor:
    p = torch.as_tensor(p_values)
    if not p.is_floating_point():
        p = p.to(torch.get_default_dtype())
    finite = p[~torch.isnan(p)] if missing else p
    if bool(torch.isnan(finite).any()) or bool(((finite < 0) | (finite > 1)).any()):
        raise ValueError("p-values must lie in [0, 1]")
    return p


def benjamini_hochberg(
    p_values: Tensor,
    q: float,
    *,
    dependence: Literal["prds", "arbitrary"] = "prds",
) -> Tensor:
    r"""Benjamini-Hochberg step-up rejections over the last dimension.

    Rejects the tests whose p-values are at most the largest :math:`p_{(i)} \le q\, i / m`. With
    :math:`m_0` true null hypotheses, the false-discovery rate is then at most
    :math:`q\, m_0 / m` for independent or positively dependent (PRDS) p-values.
    ``dependence="arbitrary"`` divides :math:`q` by :math:`\sum_{i \le m} 1/i`, which holds
    under any dependence (Benjamini & Yekutieli 2001).

    Args:
        p_values: ``[..., m]`` p-values in ``[0, 1]``; each row along the last
            dimension is one family.
        q: target false-discovery rate, in ``(0, 1)``.
        dependence: ``"prds"`` (independent or positively dependent p-values)
            or ``"arbitrary"`` (the Benjamini--Yekutieli correction).

    Returns:
        bool ``[..., m]``, True for a rejected hypothesis.

    Example:
        >>> import torch
        >>> from torchregress.experimental.multiple_testing import benjamini_hochberg
        >>> benjamini_hochberg(torch.tensor([0.001, 0.02, 0.03, 0.5]), 0.1).tolist()
        [True, True, True, False]

    References:
        Benjamini & Hochberg (1995). Controlling the false discovery rate: a practical and
        powerful approach to multiple testing. *JRSS B* 57(1), 289-300.
        https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

        Benjamini & Yekutieli (2001). The control of the false discovery rate in multiple testing
        under dependency. *Annals of Statistics* 29(4). https://doi.org/10.1214/aos/1013699998
    """
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie in (0, 1)")
    if dependence not in ("prds", "arbitrary"):
        raise ValueError("dependence must be 'prds' or 'arbitrary'")
    p = _probabilities(p_values, missing=False)
    m = p.shape[-1]
    if m == 0:
        return torch.zeros_like(p, dtype=torch.bool)
    ranks = torch.arange(1, m + 1, dtype=p.dtype, device=p.device)
    level = q / torch.sum(1.0 / ranks) if dependence == "arbitrary" else q
    ordered, _ = torch.sort(p, dim=-1)
    below = ordered <= level * ranks / m
    # The largest rank under the line; every p at or below its value is rejected.
    count = torch.where(below, ranks, torch.zeros_like(ranks)).amax(-1, keepdim=True)
    cut = torch.gather(ordered, -1, (count.long() - 1).clamp_min(0))
    return (p <= cut) & (count > 0)


def e_benjamini_hochberg(e_values: Tensor, q: float) -> Tensor:
    r"""e-BH rejections over the last dimension.

    An e-value is a statistic :math:`E \ge 0` with :math:`\mathbb E[E] \le 1` under the null. The
    rule rejects the :math:`\hat k` largest, :math:`\hat k = \max\{k : k\, e_{(k)} / m \ge 1/q\}`,
    and keeps the false-discovery rate below :math:`q` under any dependence.

    Args:
        e_values: ``[..., m]`` non-negative e-values; each row along the last
            dimension is one family.
        q: target false-discovery rate, in ``(0, 1)``.

    Returns:
        bool ``[..., m]``, True for a rejected hypothesis.

    Example:
        >>> import torch
        >>> from torchregress.experimental.multiple_testing import e_benjamini_hochberg
        >>> e_benjamini_hochberg(torch.tensor([200.0, 50.0, 1.0, 0.5]), 0.1).tolist()
        [True, True, False, False]

    References:
        Wang & Ramdas (2022). False discovery rate control with e-values. *JRSS B* 84(3), 822-852.
        https://arxiv.org/abs/2009.02824
    """
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie in (0, 1)")
    e = torch.as_tensor(e_values)
    if not e.is_floating_point():
        e = e.to(torch.get_default_dtype())
    if bool(torch.isnan(e).any()) or bool((e < 0).any()):
        raise ValueError("e-values must be non-negative")
    m = e.shape[-1]
    if m == 0:
        return torch.zeros_like(e, dtype=torch.bool)
    ranks = torch.arange(1, m + 1, dtype=e.dtype, device=e.device)
    ordered, _ = torch.sort(e, dim=-1, descending=True)
    above = ranks * ordered / m >= 1.0 / q
    count = torch.where(above, ranks, torch.zeros_like(ranks)).amax(-1, keepdim=True)
    cut = torch.gather(ordered, -1, (count.long() - 1).clamp_min(0))
    return (e >= cut) & (count > 0)


def higher_criticism(
    p_values: Tensor,
    *,
    alpha0: float = 0.5,
    plus: bool = False,
) -> Tensor:
    r"""Donoho-Jin higher criticism over the last dimension.

    .. math::
        \mathrm{HC} = \max_{1 \le i \le \alpha_0 n}
        \sqrt n\, \frac{i/n - p_{(i)}}{\sqrt{p_{(i)} (1 - p_{(i)})}}

    for the sorted p-values :math:`p_{(1)} \le \dots \le p_{(n)}`. ``plus=True`` leaves out those
    below :math:`1/n`, whose terms have a heavy tail under the null. For independent uniform
    p-values the null distribution depends on :math:`n` alone: simulate it, or compare with the
    same statistic of null draws (:func:`empirical_p_values`).

    Args:
        p_values: ``[..., n]`` p-values in ``[0, 1]``; NaN marks a missing test,
            so each row uses its own number ``n`` of p-values.
        alpha0: the fraction of the smallest p-values searched, in ``(0, 1]``.
        plus: only p-values above ``1/n`` enter (HC+).

    Returns:
        ``[...]`` the statistic; ``-inf`` for a row with no eligible p-value.
        A p-value of 0 gives ``+inf``.

    Example:
        >>> import torch
        >>> from torchregress.experimental.multiple_testing import higher_criticism
        >>> p = torch.tensor([1e-6, 0.2, 0.4, 0.6, 0.8])
        >>> bool(higher_criticism(p) > 10.0)
        True

    References:
        Donoho & Jin (2004). Higher criticism for detecting sparse heterogeneous mixtures.
        *Annals of Statistics* 32(3), 962-994. https://doi.org/10.1214/009053604000000265
    """
    if not 0.0 < alpha0 <= 1.0:
        raise ValueError("alpha0 must lie in (0, 1]")
    p = _probabilities(p_values, missing=True)
    valid = ~torch.isnan(p)
    n = valid.sum(-1, keepdim=True).to(p.dtype)
    ordered, _ = torch.sort(torch.where(valid, p, torch.inf), dim=-1)
    ranks = torch.arange(1, p.shape[-1] + 1, dtype=p.dtype, device=p.device)
    eligible = (ranks <= torch.floor(alpha0 * n)) & torch.isfinite(ordered)
    if plus:
        eligible = eligible & (ordered > 1.0 / n)
    # p = 1 never exceeds i/n; p = 0 is infinitely critical.
    eligible = eligible & (ordered < 1.0)
    safe = torch.where(eligible, ordered, torch.full_like(ordered, 0.5))
    score = torch.sqrt(n) * (ranks / n - safe) / torch.sqrt(safe * (1.0 - safe))
    score = torch.where(safe > 0, score, torch.full_like(score, torch.inf))
    score = torch.where(eligible, score, torch.full_like(score, -torch.inf))
    return score.amax(-1)


def empirical_p_values(statistics: Tensor, null_statistics: Tensor) -> Tensor:
    """p-values of ``statistics`` by their rank among ``null_statistics``.

    ``p_j = (1 + #{null >= s_j}) / (1 + n_0)``: larger statistics are more
    extreme. Valid when the statistic is exchangeable with the null draws, and tests that
    share one set of null draws can go to :func:`benjamini_hochberg`.

    Args:
        statistics: ``[...]`` observed statistics.
        null_statistics: ``[n_0]`` draws of the statistic under the null.

    Returns:
        ``[...]`` p-values in ``[1/(1 + n_0), 1]``.

    Example:
        >>> import torch
        >>> from torchregress.experimental.multiple_testing import empirical_p_values
        >>> null = torch.tensor([-1.0, 0.5, 1.0, 2.0], dtype=torch.float64)
        >>> empirical_p_values(torch.tensor([3.0, 0.0], dtype=torch.float64), null).tolist()
        [0.2, 0.8]

    References:
        Bates, Candès, Lei, Romano & Sesia (2023). Testing for outliers with conformal p-values.
        *Annals of Statistics* 51(1), 149-178. https://arxiv.org/abs/2104.08279
    """
    s = torch.as_tensor(statistics)
    null = torch.as_tensor(null_statistics).reshape(-1)
    if not s.is_floating_point():
        s = s.to(torch.get_default_dtype())
    null = null.to(dtype=s.dtype, device=s.device)
    if bool(torch.isnan(s).any()) or bool(torch.isnan(null).any()):
        raise ValueError("statistics must not be NaN")
    ordered, _ = torch.sort(null)
    below = torch.searchsorted(ordered, s.contiguous(), right=False)
    count = null.numel() - below
    return (1.0 + count.to(s.dtype)) / (1.0 + null.numel())


def shift_log_e_value(
    null_dist: Distribution,
    y: Tensor,
    shift: Tensor | float,
) -> Tensor:
    r"""Log-likelihood-ratio e-value for an additive shift against a predictive null.

    Computes

    .. math::

        \ell(y; \delta) = \log p(y - \delta) - \log p(y),

    where :math:`p` is ``null_dist``. For any normalized continuous density
    supported on :math:`\mathbb{R}^d`, :math:`E = \exp(\ell)` is an exact
    e-value (:math:`\mathbb{E}_{y\sim p}[E] = 1`). Differentiable with respect
    to ``y``, ``shift``, and the parameters of ``null_dist``.

    Args:
        null_dist: predictive null :class:`~torch.distributions.Distribution`.
        y: observed values compatible with ``null_dist.log_prob``.
        shift: additive signal shift :math:`\delta` (scalar or broadcastable
            with ``y``; extra leading dimensions evaluate a grid of shifts).

    Returns:
        Log-e-values matching the broadcasted batch shape of
        ``null_dist.log_prob(y - shift)``.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.experimental.multiple_testing import shift_log_e_value
        >>> dist = Normal(torch.zeros(2), torch.ones(2))
        >>> shift_log_e_value(dist, torch.tensor([0.0, 2.0]), 2.0).tolist()
        [-2.0, 2.0]
    """
    y_t = torch.as_tensor(y)
    if not y_t.is_floating_point():
        y_t = y_t.to(torch.get_default_dtype())
    delta = torch.as_tensor(shift, dtype=y_t.dtype, device=y_t.device)
    if bool(torch.isnan(y_t).any()) or bool(torch.isnan(delta).any()):
        raise ValueError("y and shift must not contain NaN")
    return null_dist.log_prob(y_t - delta) - null_dist.log_prob(y_t)


def combine_log_e_values(
    log_e: Tensor,
    *,
    dim: int = -1,
    method: Literal["average", "product"] = "average",
    weights: Tensor | None = None,
) -> Tensor:
    r"""Combine log-e-values along ``dim`` in log space.

    * ``method="average"`` computes :math:`\log \sum_k w_k e^{\ell_k}` via
      ``logsumexp``: the admissible symmetric merger under arbitrary dependence
      (Vovk and Wang 2021), and the exact method-of-mixtures composite e-value
      when averaging over a prior on unknown alternative parameters.
    * ``method="product"`` computes :math:`\sum_k \ell_k`: exact for
      independent or sequentially adapted e-values (Ramdas et al. 2023).

    Args:
        log_e: ``[..., K, ...]`` log-e-values (no NaNs; ``-inf`` is valid and
            corresponds to :math:`E = 0`).
        dim: dimension along which to combine.
        method: ``"average"`` or ``"product"``.
        weights: optional 1-D non-negative weights of length ``log_e.shape[dim]``
            summing to 1 (used only when ``method="average"``; default uniform).

    Returns:
        Combined log-e-values with ``dim`` removed.

    Example:
        >>> import math, torch
        >>> from torchregress.experimental.multiple_testing import combine_log_e_values
        >>> le = torch.tensor([0.0, math.log(3.0)])
        >>> round(float(combine_log_e_values(le, method="average").exp()), 6)
        2.0
        >>> round(float(combine_log_e_values(le, method="product").exp()), 6)
        3.0
    """
    if method not in ("average", "product"):
        raise ValueError("method must be 'average' or 'product'")
    le = torch.as_tensor(log_e)
    if not le.is_floating_point():
        le = le.to(torch.get_default_dtype())
    if bool(torch.isnan(le).any()):
        raise ValueError("log_e must not contain NaN")
    ndim = le.ndim
    if ndim == 0:
        raise ValueError("log_e must have at least one dimension")
    axis = dim if dim >= 0 else ndim + dim
    if axis < 0 or axis >= ndim:
        raise ValueError(f"dim {dim} out of range for tensor with {ndim} dims")
    k = le.shape[axis]
    if k == 0:
        raise ValueError("cannot combine an empty dimension")

    if method == "product":
        if weights is not None:
            raise ValueError("weights are only valid when method='average'")
        return le.sum(dim=axis)

    if weights is None:
        return torch.logsumexp(le, dim=axis) - math.log(k)

    w = torch.as_tensor(weights, dtype=le.dtype, device=le.device)
    if w.ndim != 1 or w.shape[0] != k:
        raise ValueError(f"weights must be 1-D with length {k}")
    if bool(torch.isnan(w).any()) or bool((w < 0).any()):
        raise ValueError("weights must be finite and non-negative")
    w_sum = w.sum()
    if not bool(torch.isfinite(w_sum)) or float(w_sum) <= 0.0:
        raise ValueError("weights must have positive finite sum")
    w_norm = w / w_sum
    shape = [1] * ndim
    shape[axis] = k
    log_w = torch.where(
        w_norm > 0,
        torch.log(w_norm.clamp_min(torch.finfo(le.dtype).tiny)),
        torch.full_like(w_norm, -math.inf),
    ).reshape(shape)
    return torch.logsumexp(le + log_w, dim=axis)


def calibrate_log_e_values(
    log_e: Tensor,
    null_log_e: Tensor,
    *,
    finite_sample: bool = True,
) -> Tensor:
    r"""Recalibrate log-e-values using held-out null draws so :math:`\mathbb{E}[\tilde E] \le 1`.

    When a learned null density is slightly miscalibrated in the tails, its raw
    likelihood ratios may have :math:`a = \mathbb{E}_{H_0}[e^\ell] > 1`.
    Subtracting :math:`\hat c = \log \hat a` estimated on independent held-out
    null draws restores unit null expectation before multiplying across
    observations or applying :func:`e_benjamini_hochberg`.

    With ``finite_sample=True`` (default), one unit null draw (:math:`e^0 = 1`)
    is included in the denominator,
    :math:`\hat c = \log\!\bigl((1 + \sum_{i=1}^{n_0} e^{\ell_i^0}) / (1 + n_0)\bigr)`,
    preventing downward bias when all null draws are tiny.

    Args:
        log_e: ``[...]`` observed log-e-values to calibrate.
        null_log_e: ``[n_0]`` (or any shape, flattened) held-out null
            log-e-values.
        finite_sample: include one unit null draw in the empirical mean
            (default ``True``).

    Returns:
        Calibrated log-e-values of the same shape and dtype as ``log_e``.

    Example:
        >>> import math, torch
        >>> from torchregress.experimental.multiple_testing import calibrate_log_e_values
        >>> null = torch.full((4,), math.log(2.0), dtype=torch.float64)
        >>> cal = calibrate_log_e_values(null, null, finite_sample=False)
        >>> round(float(cal.exp().mean()), 6)
        1.0
    """
    le = torch.as_tensor(log_e)
    if not le.is_floating_point():
        le = le.to(torch.get_default_dtype())
    null = torch.as_tensor(null_log_e).reshape(-1)
    if not null.is_floating_point():
        null = null.to(dtype=le.dtype)
    null = null.to(device=le.device)
    if bool(torch.isnan(le).any()) or bool(torch.isnan(null).any()):
        raise ValueError("log_e and null_log_e must not contain NaN")
    n0 = null.numel()
    if n0 == 0:
        raise ValueError("null_log_e must be non-empty")

    work_dtype = torch.float32 if le.device.type == "mps" else torch.float64
    null_w = null.to(dtype=work_dtype)
    if finite_sample:
        zero = torch.zeros(1, dtype=work_dtype, device=le.device)
        log_mean = torch.logsumexp(torch.cat([null_w, zero], dim=0), dim=0) - math.log(n0 + 1)
    else:
        log_mean = torch.logsumexp(null_w, dim=0) - math.log(n0)
    return le - log_mean.to(dtype=le.dtype)
