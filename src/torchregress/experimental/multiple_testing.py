r"""Multiple testing: false-discovery-rate control and sparse-signal detection.

For scans that test many hypotheses at once, such as the positions and widths of a candidate
feature, the objects of a survey or the cells of a map.

- :func:`benjamini_hochberg` keeps the false-discovery rate below a level, from p-values.
- :func:`e_benjamini_hochberg` does so under any dependence, from e-values. Those of successive
  rounds of a scan can be averaged or multiplied first.
- :func:`higher_criticism` detects a signal in a few of many tests, which their sum would dilute.
- :func:`empirical_p_values` turns any statistic into p-values, from draws under the null.
- :func:`shift_log_e_value`, :func:`combine_log_e_values`, :func:`calibrate_log_e_values` and
  :func:`leave_top_k_log_e` make e-values from a predicted density under the null, merge them,
  correct them with draws under the null, and check multi-observation coherence.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor
from torch.distributions import Distribution

from torchregress.utils.numerics import to_tensor, work_dtype

__all__ = [
    "benjamini_hochberg",
    "calibrate_log_e_values",
    "combine_log_e_values",
    "e_benjamini_hochberg",
    "empirical_p_values",
    "higher_criticism",
    "leave_top_k_log_e",
    "shift_log_e_value",
]


def _probabilities(p_values: Tensor, *, missing: bool) -> Tensor:
    p = to_tensor(p_values)
    if not p.is_floating_point():
        p = p.to(torch.get_default_dtype())
    finite = p[~torch.isnan(p)] if missing else p
    if bool(torch.isnan(finite).any()) or bool(((finite < 0) | (finite > 1)).any()):
        raise ValueError("p-values must lie in [0, 1]")
    return p


def _log_values(values: Tensor, name: str) -> Tensor:
    out = to_tensor(values)
    if not out.is_floating_point():
        out = out.to(torch.get_default_dtype())
    if bool(torch.isnan(out).any()):
        raise ValueError(f"{name} must not hold NaN")
    return out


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
    e = to_tensor(e_values)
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
    s = to_tensor(statistics)
    null = to_tensor(null_statistics).reshape(-1)
    if not s.is_floating_point():
        s = s.to(torch.get_default_dtype())
    null = null.to(dtype=s.dtype, device=s.device)
    if bool(torch.isnan(s).any()) or bool(torch.isnan(null).any()):
        raise ValueError("statistics must not be NaN")
    ordered, _ = torch.sort(null)
    below = torch.searchsorted(ordered, s.contiguous(), right=False)
    count = null.numel() - below
    return (1.0 + count.to(s.dtype)) / (1.0 + null.numel())


def shift_log_e_value(null_dist: Distribution, y: Tensor, shift: Tensor | float) -> Tensor:
    r"""The log e-value of a shift of ``y`` against a predictive distribution without it.

    .. math::
        \log E = \log p(y - \delta) - \log p(y)

    for the density :math:`p` of ``null_dist``. If ``y`` follows :math:`p`, then
    :math:`\mathbb E[E] = 1`, or less where :math:`p` has bounds. This needs the right :math:`p`:
    correct a learned one with :func:`calibrate_log_e_values`.

    Args:
        null_dist: the prediction without a shift, with a density.
        y: ``[*batch]`` the observed values, ``[*batch, *event]`` for several targets at once.
        shift: :math:`\delta`, a number or a tensor that broadcasts with ``y``. More leading axes
            hold a grid of shifts.

    Returns:
        ``[*batch]`` log e-values, after the axes of a grid; ``+inf`` where ``y`` is possible only
        with the shift.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.experimental.multiple_testing import shift_log_e_value
        >>> shift_log_e_value(Normal(torch.zeros(2), 1.0), torch.tensor([0.0, 2.0]), 2.0).tolist()
        [-2.0, 2.0]
    """
    from torchregress.distributions._support import log_density

    y = _log_values(y, "y")
    shift = _log_values(to_tensor(shift, dtype=y.dtype, device=y.device), "shift")
    return log_density(null_dist, y - shift) - log_density(null_dist, y)


def combine_log_e_values(
    log_e: Tensor,
    *,
    dim: int = -1,
    method: Literal["average", "product"] = "average",
    weights: Tensor | None = None,
) -> Tensor:
    r"""The log e-value of several e-values together.

    - ``"average"``: :math:`\log \sum_k w_k E_k`, an e-value under any dependence. Over a grid of
      alternatives, such as the shifts of :func:`shift_log_e_value`, the weights are their prior.
    - ``"product"``: :math:`\sum_k \log E_k`, an e-value if they are independent, or if each one
      has a mean of at most 1 given those before it.

    Args:
        log_e: ``[..., K, ...]`` log e-values; ``-inf`` for an e-value of 0.
        dim: their axis.
        method: ``"average"`` or ``"product"``.
        weights: ``[K]`` weights of the average, chosen without looking at the e-values; they are
            divided by their sum. Default: equal ones.

    Returns:
        ``[...]`` log e-values, without ``dim``.

    Example:
        >>> import torch
        >>> from torchregress.experimental.multiple_testing import combine_log_e_values
        >>> log_e = torch.tensor([1.0, 3.0]).log()
        >>> combine_log_e_values(log_e).exp().round(decimals=4).item()
        2.0
        >>> combine_log_e_values(log_e, method="product").exp().round(decimals=4).item()
        3.0

    References:
        Vovk & Wang (2021). E-values: Calibration, combination and applications. *Annals of
        Statistics* 49(3), 1736-1754. https://arxiv.org/abs/1912.06116

        Ramdas, Grünwald, Vovk & Shafer (2023). Game-theoretic statistics and safe anytime-valid
        inference. *Statistical Science* 38(4), 576-601. https://arxiv.org/abs/2210.01948
    """
    if method not in ("average", "product"):
        raise ValueError("method must be 'average' or 'product'")
    if method == "product" and weights is not None:
        raise ValueError("weights belong to method='average'")
    log_e = _log_values(log_e, "log_e")
    k = log_e.shape[dim]
    if k == 0:
        raise ValueError("log_e holds no e-value to combine")
    if method == "product":
        return log_e.sum(dim)
    if weights is None:
        return torch.logsumexp(log_e, dim) - math.log(k)
    w = to_tensor(weights, dtype=log_e.dtype, device=log_e.device)
    if w.shape != (k,) or not bool((w >= 0).all()) or not 0.0 < float(w.sum()) < math.inf:
        raise ValueError(f"weights must be {k} numbers of at least 0 with a positive sum")
    used = w > 0
    return torch.logsumexp(log_e.movedim(dim, -1)[..., used] + (w[used] / w.sum()).log(), -1)


def calibrate_log_e_values(
    log_e: Tensor,
    null_log_e: Tensor,
    *,
    dim: int | None = None,
    finite_sample: bool = True,
) -> Tensor:
    r"""Log e-values that are valid whatever the density behind them, from draws under the null.

    A likelihood ratio of a learned density is no e-value where the density is wrong: its mean
    under the null can exceed 1. With :math:`E_1, \dots, E_n` the values of draws under the null,

    .. math::
        \tilde E = \frac{(n + 1)\, E}{E + \sum_i E_i}

    has :math:`\mathbb E[\tilde E] = 1` for every :math:`n` if :math:`E` is exchangeable with them
    under the null (Ramdas & Wang 2024, the soft-rank e-value). It is at most :math:`n + 1`.

    The results share their draws. That is allowed in an average and in
    :func:`e_benjamini_hochberg`. For a product, multiply first, the null draws too, and calibrate
    the products: the product of calibrated values has a mean of 1 only for many draws.

    Pass ``dim`` to calibrate a whole batch or grid of alternatives (such as a flux grid of size
    ``M``) in one vectorized call: ``dim`` selects the null-draw axis of ``null_log_e``, and the
    remaining axes broadcast against ``log_e``.

    Args:
        log_e: ``[...]`` log e-values, or the logarithms of any scores of at least 0.
        null_log_e: ``[n]`` (when ``dim=None``) or ``[..., n, ...]`` draws under the null which the
            density has not seen.
        dim: optional axis of ``null_log_e`` holding the null draws. ``None`` flattens
            ``null_log_e`` into a single pool of draws.
        finite_sample: False divides by the mean of the :math:`E_i` alone. Its values have no upper
            limit, but their mean is 1 only for many draws.

    Returns:
        ``[...]`` calibrated log e-values.

    Example:
        >>> import torch
        >>> from torchregress.experimental.multiple_testing import calibrate_log_e_values
        >>> null = torch.tensor([1.0, 2.0, 3.0]).log()
        >>> e = calibrate_log_e_values(torch.tensor([0.0, 6.0]).log(), null).exp()
        >>> e.round(decimals=3).tolist()
        [0.0, 2.0]
        >>> null_grid = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).log()
        >>> cal = calibrate_log_e_values(torch.tensor([2.0, 6.0]).log(), null_grid, dim=0)
        >>> cal.exp().round(decimals=4).tolist()
        [1.0, 1.5]

    References:
        Ramdas & Wang (2024). Hypothesis testing with e-values, section 1.7.
        https://arxiv.org/abs/2410.23614
    """
    log_e = _log_values(log_e, "log_e")
    null = _log_values(null_log_e, "null_log_e")
    exact = work_dtype(log_e.device)
    if dim is None:
        null_1d = null.reshape(-1)
        n = null_1d.numel()
        if n == 0:
            raise ValueError("null_log_e holds no draw")
        total = torch.logsumexp(null_1d.to(log_e.device).to(exact), 0)
    else:
        if null.ndim == 0:
            raise ValueError("null_log_e must have at least one dimension when dim is set")
        n = null.shape[dim]
        if n == 0:
            raise ValueError("null_log_e holds no draw")
        total = torch.logsumexp(null.to(log_e.device).to(exact), dim)
    # Where all are 0, or two are infinite, the ratio is that of equal ones.
    excess = (total - log_e.to(exact)).nan_to_num(math.log(n), math.inf, -math.inf)
    if finite_sample:
        out = math.log(n + 1) - torch.logaddexp(excess, torch.zeros_like(excess))
    else:
        out = math.log(n) - excess
    return out.to(log_e.dtype)


def leave_top_k_log_e(
    log_e: Tensor,
    k: int = 1,
    *,
    dim: int = -1,
    mask: Tensor | None = None,
) -> Tensor:
    r"""Product log e-value after removing the ``k`` largest positive per-step contributions.

    Tests whether a multi-observation product e-value :math:`\sum_i \ell_i` is coherent across
    observations rather than driven by up to ``k`` single-observation outliers or glints:

    .. math::
        \log E_{(-k)} = \sum_i \ell_i - \sum_{j=1}^{k} \max\!\bigl(\ell_{(j)},\, 0\bigr),

    where :math:`\ell_{(1)} \ge \ell_{(2)} \ge \dots` are the valid per-step log e-values along
    ``dim``. Because only positive contributions are removed,
    :math:`\log E_{(-k)} \le \sum_i \ell_i` holds pointwise, preserving
    :math:`\mathbb E_{H_0}[E_{(-k)}] \le 1` under the null whenever the full product is a valid
    e-value, while handling ``+inf`` steps cleanly without ``inf - inf``.

    Args:
        log_e: ``[..., E, ...]`` per-step log e-values.
        k: non-negative number of largest positive contributions to remove (default ``1``).
        dim: observation axis (default ``-1``).
        mask: optional Boolean tensor broadcastable to ``log_e``; ``False`` marks missing or
            invalid steps (excluded from both the sum and the top-``k`` drop).

    Returns:
        ``[...]`` coherence log e-values without ``dim``.

    Example:
        >>> import torch
        >>> from torchregress.experimental.multiple_testing import leave_top_k_log_e
        >>> leave_top_k_log_e(torch.tensor([[10.0, 2.0, 1.5], [10.0, -0.5, -0.5]]), k=1).tolist()
        [3.5, -1.0]
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")
    x = _log_values(log_e, "log_e").movedim(dim, -1)
    n = x.shape[-1]
    if n == 0:
        return torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
    exact = work_dtype(x.device)
    x64 = x.to(exact)
    if mask is None:
        m = torch.ones_like(x, dtype=torch.bool)
    else:
        m = (
            torch.as_tensor(mask, dtype=torch.bool, device=x.device)
            .broadcast_to(log_e.shape)
            .movedim(dim, -1)
        )
    if k == 0:
        return torch.where(m, x64, torch.zeros_like(x64)).sum(-1).to(x.dtype)

    key = torch.where(m, x64, torch.full_like(x64, -math.inf))
    sorted_vals, order = torch.sort(key, dim=-1, descending=True)
    sorted_m = torch.gather(m, -1, order)
    ranks = torch.arange(n, device=x.device)
    dropped = (ranks < k) & sorted_m & (sorted_vals > 0.0)
    kept = torch.where(sorted_m & ~dropped, sorted_vals, torch.zeros_like(sorted_vals))
    return kept.sum(-1).to(x.dtype)
