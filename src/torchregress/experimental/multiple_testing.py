r"""Multiple testing: false-discovery-rate control and sparse-signal detection.

For scans that test many hypotheses at once, such as the positions and widths of a candidate
feature, the objects of a survey or the cells of a map.

- :func:`benjamini_hochberg` keeps the false-discovery rate below a level, from p-values.
- :func:`e_benjamini_hochberg` does so under any dependence, from e-values. Those of successive
  rounds of a scan can be averaged or multiplied first.
- :func:`higher_criticism` detects a signal in a few of many tests, which their sum would dilute.
- :func:`empirical_p_values` turns any statistic into p-values, from draws under the null.
- :func:`shift_log_e_value`, :func:`combine_log_e_values` and :func:`calibrate_log_e_values` make
  e-values from a predicted density under the null, merge them (optionally dropping the largest
  factors of a product), and correct them with draws under the null.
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
    from torchregress.distributions._support import log_density  # which loads zuko

    y = _log_values(y, "y")
    shift = _log_values(to_tensor(shift, dtype=y.dtype, device=y.device), "shift")
    return log_density(null_dist, y - shift) - log_density(null_dist, y)


def combine_log_e_values(
    log_e: Tensor,
    *,
    dim: int = -1,
    method: Literal["average", "product"] = "average",
    weights: Tensor | None = None,
    mask: Tensor | None = None,
    drop_largest: int = 0,
) -> Tensor:
    r"""The log e-value of several e-values together.

    - ``"average"``: :math:`\log \sum_k w_k E_k`, an e-value under any dependence. Over a grid of
      alternatives, such as the shifts of :func:`shift_log_e_value`, the weights are their prior.
    - ``"product"``: :math:`\sum_k \log E_k`, an e-value if they are independent, or if each one
      has a mean of at most 1 given those before it. With ``drop_largest > 0``, the ``k`` largest
      positive terms are replaced by 0:

      .. math::
          \log E_{(-k)} = \sum_i \ell_i - \sum_{j=1}^{k} \max(\ell_{(j)}, 0),

      which is never above the full product, so it stays an e-value while requiring agreement
      across more than ``k`` observations.

    Args:
        log_e: ``[..., K, ...]`` log e-values; ``-inf`` for an e-value of 0.
        dim: their axis.
        method: ``"average"`` or ``"product"``.
        weights: ``[K]`` weights of the average, chosen without looking at the e-values; they are
            divided by their sum. Default: equal ones.
        mask: False at missing observations, which may be NaN. It broadcasts to ``log_e`` and is
            chosen without looking at the e-values. Masked entries are excluded from averages and
            contribute 0 to products (a factor of 1); a slice with no observed entries returns 0.
        drop_largest: how many largest positive log e-values to drop from a product (default 0).
            Must be 0 when ``method="average"``.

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
        >>> combine_log_e_values(
        ...     torch.tensor([[10.0, 2.0, 1.5], [10.0, -0.5, -0.5]]),
        ...     method="product",
        ...     drop_largest=1,
        ... ).tolist()
        [3.5, -1.0]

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
    if isinstance(drop_largest, bool) or not isinstance(drop_largest, int) or drop_largest < 0:
        raise ValueError(f"drop_largest must be an integer of at least 0, got {drop_largest!r}")
    if drop_largest > 0 and method != "product":
        raise ValueError("drop_largest belongs to method='product'")

    raw = to_tensor(log_e)
    if not raw.is_floating_point():
        raw = raw.to(torch.get_default_dtype())
    k = raw.shape[dim]
    if k == 0:
        raise ValueError("log_e holds no e-value to combine")

    seen: Tensor | None = None
    if mask is not None:
        seen = to_tensor(mask, torch.bool, raw.device).broadcast_to(raw.shape)
        fill_val = 0.0 if method == "product" else -math.inf
        checked = _log_values(raw.masked_fill(~seen, fill_val), "log_e")
    else:
        checked = _log_values(raw, "log_e")

    if method == "product":
        x = checked.movedim(dim, -1).to(work_dtype(checked.device))
        if drop_largest == 0:
            return x.sum(-1).to(checked.dtype)
        top, where = x.topk(min(drop_largest, x.shape[-1]), -1)
        return x.scatter(-1, where, top.masked_fill(top > 0, 0.0)).sum(-1).to(checked.dtype)

    if weights is None:
        if seen is None:
            return torch.logsumexp(checked, dim) - math.log(k)
        x = checked.movedim(dim, -1)
        s = seen.movedim(dim, -1)
        cnt = s.sum(-1)
        out = torch.logsumexp(x, -1) - cnt.clamp_min(1).to(x.dtype).log()
        return torch.where(cnt > 0, out, torch.zeros_like(out))

    w = to_tensor(weights, dtype=checked.dtype, device=checked.device)
    if w.shape != (k,) or not bool((w >= 0).all()) or not 0.0 < float(w.sum()) < math.inf:
        raise ValueError(f"weights must be {k} numbers of at least 0 with a positive sum")
    if seen is None:
        used = w > 0
        return torch.logsumexp(checked.movedim(dim, -1)[..., used] + (w[used] / w.sum()).log(), -1)

    x = checked.movedim(dim, -1)
    s = seen.movedim(dim, -1)
    eff_w = torch.where(s, w, torch.zeros_like(w))
    w_sum = eff_w.sum(-1)
    used = eff_w > 0
    tiny = torch.finfo(x.dtype).tiny
    x_safe = torch.where(used, x, torch.zeros_like(x))
    log_w = torch.where(
        used,
        eff_w.clamp_min(tiny).log() - w_sum.clamp_min(tiny)[..., None].log(),
        torch.zeros_like(x),
    )
    term = torch.where(used, x_safe + log_w, torch.full_like(x, -math.inf))
    return torch.where(w_sum > 0, torch.logsumexp(term, -1), torch.zeros_like(w_sum))


def calibrate_log_e_values(
    log_e: Tensor,
    null_log_e: Tensor,
    *,
    null_dim: int | None = None,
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

    With ``null_dim``, each alternative of a grid, or each row of a batch, has draws of its own.

    Args:
        log_e: ``[...]`` log e-values, or the logarithms of any scores of at least 0.
        null_log_e: ``[n]`` those of draws under the null which the density has not seen, or
            ``[..., n, ...]`` with ``null_dim``.
        null_dim: the axis of the null draws in ``null_log_e``; its remaining axes broadcast with
            ``log_e``. None takes all of ``null_log_e`` as draws for every e-value.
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

        Two alternatives, each with its own two draws:

        >>> null = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).log()
        >>> e = calibrate_log_e_values(torch.tensor([2.0, 6.0]).log(), null, null_dim=0).exp()
        >>> e.round(decimals=3).tolist()
        [1.0, 1.5]

    References:
        Ramdas & Wang (2024). Hypothesis testing with e-values, section 1.7.
        https://arxiv.org/abs/2410.23614
    """
    log_e = _log_values(log_e, "log_e")
    null = _log_values(null_log_e, "null_log_e").to(log_e.device)
    if null_dim is None:
        null, null_dim = null.reshape(-1), 0
    n = null.shape[null_dim] if null.dim() else 0
    if n == 0:
        raise ValueError("null_log_e holds no draw")
    exact = work_dtype(log_e.device)
    total = torch.logsumexp(null.to(exact), null_dim)
    # Where all are 0, or two are infinite, the ratio is that of equal ones.
    excess = (total - log_e.to(exact)).nan_to_num(math.log(n), math.inf, -math.inf)
    if finite_sample:
        out = math.log(n + 1) - torch.logaddexp(excess, torch.zeros_like(excess))
    else:
        out = math.log(n) - excess
    return out.to(log_e.dtype)
