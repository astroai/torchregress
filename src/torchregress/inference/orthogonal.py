r"""Effect of one input on an outcome, adjusted for the others.

The outcome :math:`y` depends on an input of interest :math:`t` and on confounders :math:`z` that
also drive :math:`t`. Regressing :math:`y` on :math:`t` alone mixes the two effects; a flexible
regression of :math:`y` on both shrinks the one of interest. Both functions here learn how
:math:`y` and :math:`t` depend on :math:`z` with any regressor, and combine the two in a score
that is *orthogonal*: an error of either regression changes the estimate only through the product
of the two errors. The regressions are fitted out of fold, so that no row is predicted by a model
that has seen it (double machine learning, Chernozhukov et al. 2018).

* :func:`partially_linear_effect`: a continuous :math:`t`, or several, with a constant effect.
  :func:`null_outcomes` makes outcomes of no effect, for its test and error with few blocks.
* :func:`doubly_robust_scores`: a :math:`t` with a few values (treated or not), and an effect that
  may change with :math:`z`.

The regressors are scikit-learn style objects: ``fit(z, y)`` and ``predict(z)`` on NumPy arrays.
Neither function can adjust for a confounder that is not in ``z``.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import MultivariateNormal, Normal, StudentT

from ..conformal._crossfit import fold_ids
from ..distributions._support import student_t
from ..utils.numerics import as_float, to_f64, to_tensor


def _splines(z: Tensor) -> Tensor:
    """A constant and natural cubic splines of each column of ``z [n, K]``, ``[n, P]``: about a
    quarter as many as there are rows, at most 39 for a column. The knots of a column go from its
    smallest value to its largest and are denser, in ranks, towards both, where a few rows with a
    value of their own weigh as much as many in the middle."""
    n, k = z.shape
    m = min(max(1 + n // (4 * k), 2), 40)
    level = 0.5 - 0.5 * torch.cos(math.pi * torch.arange(m, dtype=torch.float64) / (m - 1))
    z = z - z.mean(0)
    z = z / z.abs().amax(0).clamp_min(torch.finfo(z.dtype).tiny)
    columns = [torch.ones_like(z[:, :1]), z]
    for x, some in zip(z.T, z.sort(0).values[(level * (n - 1)).round().long()].T, strict=True):
        knots = some.unique()
        if len(knots) > 2:
            cubes = (x.unsqueeze(-1) - knots).clamp_min(0.0) ** 3
            ramps = (cubes[:, :-1] - cubes[:, -1:]) / (knots[-1] - knots[:-1])
            columns.append(ramps[:, :-1] - ramps[:, -1:])
    return torch.cat(columns, 1)


def _rows(
    y: ArrayLike, t: ArrayLike, z: ArrayLike, *, several: bool = False
) -> tuple[Tensor, Tensor, np.ndarray]:
    """Outcome ``[n]`` in float64, input of interest ``[n]``, and the confounders as an array. With
    ``several`` the first two may be ``[n, R]`` and ``[n, T]``."""
    y, t, z = (to_tensor(v).detach() for v in (y, t, z))
    z = z.unsqueeze(-1) if z.dim() == 1 else z
    y, t = (v.squeeze(-1) if v.dim() == 2 and v.shape[1] == 1 else v for v in (y, t))
    most = 2 if several else 1
    fits = all(1 <= v.dim() <= most and len(v) == len(z) for v in (y, t))
    if not fits or z.dim() != 2:
        raise ValueError(
            f"y and t need shape [n]{' (or [n, R] and [n, T])' if several else ''} and z [n] or "
            f"[n, K], got {tuple(y.shape)}, {tuple(t.shape)} and {tuple(z.shape)}"
        )
    if not len(z) or not all(bool(v.isfinite().all()) for v in (y, t, z)):
        raise ValueError("y, t and z need rows, and must be finite")
    y = to_f64(y)
    return y, t.to(y.device), to_f64(z).cpu().numpy()


def _out_of_fold(
    model: Any,
    z: np.ndarray,
    target: Tensor,
    folds: np.ndarray,
    *,
    train: np.ndarray | None = None,
    method: str = "predict",
) -> Tensor:
    """``model.<method>(z)`` ``[n, C]``, each fold by a copy fitted on the other folds (on the
    rows in ``train`` only)."""
    values = target.cpu().numpy()
    parts, rows = [], []
    for fold in range(int(folds.max()) + 1):
        inside = folds == fold
        used = ~inside if train is None else ~inside & train
        fitted = copy.deepcopy(model)
        fitted.fit(z[used], values[used])
        out = np.asarray(getattr(fitted, method)(z[inside]), dtype=np.float64)
        parts.append(out.reshape(int(inside.sum()), -1))
        rows.append(np.flatnonzero(inside))
    order = np.argsort(np.concatenate(rows))
    return torch.from_numpy(np.concatenate(parts)[order]).to(target.device)


def partially_linear_effect(
    y: ArrayLike,
    t: ArrayLike,
    z: ArrayLike,
    *,
    model: Any = None,
    folds: int | ArrayLike | None = None,
    blocks: ArrayLike | None = None,
) -> Normal | StudentT | MultivariateNormal:
    r"""Effect :math:`\theta` of ``t`` in :math:`y = \theta\, t + g(z) + \varepsilon`.

    With the residuals :math:`u = y - \hat{\mathbb E}[y \mid z]` and :math:`v = t -
    \hat{\mathbb E}[t \mid z]` of two regressions on the confounders,

    .. math::

        \hat\theta = \frac{\sum_i v_i u_i}{\sum_i v_i^2}, \qquad
        \widehat{\operatorname{Var}}(\hat\theta) =
        \frac{\sum_i v_i^2 (u_i - \hat\theta v_i)^2 / (1 - h_i)}{\bigl(\sum_i v_i^2\bigr)^2}.

    By default :math:`g` is a sum of natural cubic splines, one of each confounder. The estimate is
    then the coefficient of ``t`` in ordinary least squares of ``y`` on ``t`` and the splines
    (Donald & Newey 1994), :math:`h_i` is the leverage of a row, and the degrees of freedom of the
    Student-t are those of the variance above, after Bell and McCaffrey (Imbens & Kolesár 2016).
    Both hold with many terms, so there are as many as a quarter of the rows, up to 39 for each
    confounder. In simulations with smooth effects of one to five confounders, at least 30 rows
    for each and noise of three kinds, 90% intervals covered 90% of the time, and 83 to 95% in
    every one of 210 settings.

    Confounders that act together, as in :math:`g(z) = z_1 z_2`, need a ``model``, and so do many
    of them with few rows. Its residuals are out of fold, and :math:`h_i = 0`.

    Several inputs of interest :math:`t_i \in \mathbb R^T`, such as the indicators of groups or the
    components of a direction, share one :math:`g`, and have one covariance:

    .. math::

        \hat\theta = A^{-1} \sum_i v_i u_i, \qquad
        \widehat{\operatorname{Cov}}(\hat\theta) =
        A^{-1} \Bigl[\sum_i \frac{v_i v_i^\top (u_i - v_i^\top \hat\theta)^2}{1 - h_i}\Bigr] A^{-1},
        \qquad A = \sum_i v_i v_i^\top .

    With ``blocks`` of :math:`G` labels the noise of the rows of one block may be correlated in any
    way: the sum in the middle runs over blocks, of the squares of what their rows add up to, times
    :math:`G / (G - 1)` (Liang & Zeger 1986). It needs many blocks, 40 or more for each input, and
    leaves out the noise of the two regressions. :func:`null_outcomes` needs neither.

    Args:
        y: Outcomes ``[n]``, or several of the same rows ``[n, R]``, which need a ``model`` that
            fits them all at once. Each has an estimate of its own.
        t: Input of interest ``[n]``, or several ``[n, T]``.
        z: Confounders ``[n]`` or ``[n, K]``.
        model: Regressor for :math:`\mathbb E[y \mid z]` and :math:`\mathbb E[t \mid z]`, for
            example ``RandomForestRegressor()``; copied for every fit.
        folds: Number of folds of ``model`` (5 by default), or one fold label per row.
        blocks: One label ``[n]`` per row, the same for rows whose noise is dependent, such as
            neighbours on a map or the visits of a patient. A fold gets whole blocks. Needs a
            ``model``.

    Returns:
        The distribution of the estimate: a Student-t, or with a ``model`` a Normal. The error of
        a ``model`` is not in the latter, which is too narrow for few rows. Several inputs have a
        MultivariateNormal. Several outcomes have batch shape ``[R]``.

    Example:
        >>> import torch
        >>> from torchregress.distributions import interval
        >>> from torchregress.inference import partially_linear_effect
        >>> _ = torch.manual_seed(0)
        >>> z = torch.randn(500)
        >>> t = z**2 + 0.5 * torch.randn(500)
        >>> y = 1.5 * t + 2.0 * z**2 + 0.1 * torch.randn(500)
        >>> torch.cov(torch.stack([t, y]))[0, 1] / t.var()  # the slope that ignores z
        tensor(3.2953)
        >>> effect = partially_linear_effect(y, t, z)
        >>> effect.mean, interval(effect, alpha=0.05)
        (tensor(1.5040), (tensor(1.4856), tensor(1.5225)))

    References:
        Robinson (1988), "Root-N-Consistent Semiparametric Regression", Econometrica 56, 931-954,
        doi:10.2307/1912705.

        Donald & Newey (1994), "Series Estimation of Semilinear Models", Journal of Multivariate
        Analysis 50, 30-40, doi:10.1006/jmva.1994.1032.

        Imbens & Kolesár (2016), "Robust Standard Errors in Small Samples: Some Practical Advice",
        The Review of Economics and Statistics 98, 701-712, doi:10.1162/REST_a_00552.

        Chernozhukov et al. (2018), "Double/debiased machine learning for treatment and
        structural parameters", The Econometrics Journal 21, C1-C68, doi:10.1111/ectj.12097.

        Liang & Zeger (1986), "Longitudinal data analysis using generalized linear models",
        Biometrika 73, 13-22, doi:10.1093/biomet/73.1.13.
    """
    like = as_float(y)
    y, t, confounders = _rows(y, t, z, several=True)
    t = to_f64(t)
    if y.dim() == 2 and model is None:
        raise ValueError("several outcomes need a model=")
    if t.dim() == 2 or y.dim() == 2 or blocks is not None:
        return _effects(like, y, t, confounders, model, folds, blocks)
    spread = (t - t.mean()).square().sum()
    tiny = torch.finfo(like.dtype).tiny
    if model is None:
        if folds is not None:
            raise ValueError("folds are those of a model=, and the default has none")
        terms = _splines(torch.from_numpy(confounders).to(y))
        if len(y) < terms.shape[1] + 2:
            raise ValueError(f"{len(y)} rows are too few for {confounders.shape[1]} confounders")
        # The last two columns of Q are the residuals of t, and those of y on t and the splines.
        q, r = torch.linalg.qr(torch.cat([terms, _column(t), _column(y)], 1))
        total, theta = r[-2, -2].square(), r[-2, -1] / r[-2, -2]
        q, e = q[:, :-1], q[:, -1]
        room = 1.0 - q.square().sum(1)  # 0 for a row that a column of its own fits
        w = torch.where(room > 1e-9, q[:, -1].square() / room, 0.0)
        scale = (w * e.square()).sum().sqrt() * (r[-1, -1] / r[-2, -2]).abs()
        # 2 mean^2 / variance of that variance under Normal noise of one scale: tr(A)^2 / tr(A^2).
        cross = (q.T @ (w.unsqueeze(1) * q)).square().sum()
        free = (w * room).sum().square() / ((w.square() * (2.0 * room - 1.0)).sum() + cross)
    else:  # one split for both: with two, the product of their errors does not vanish
        fold = fold_ids(5 if folds is None else folds, len(y), "partially_linear_effect").numpy()
        u, v = (w - _out_of_fold(model, confounders, w, fold).squeeze(-1) for w in (y, t))
        total = v.square().sum()
        theta = (v * u).sum() / total
        scale = (v * (u - theta * v)).square().sum().sqrt() / total
    if not total > 1e-8 * spread:
        raise ValueError("t is a function of z, so its effect cannot be told apart")
    theta, scale = theta.to(like), scale.to(like).clamp_min(tiny)
    if model is not None:
        return Normal(theta, scale, validate_args=False)
    return student_t(free.to(like), theta, scale)


def _column(w: Tensor) -> Tensor:
    return (w - w.mean()).unsqueeze(-1)


def _effects(
    like: Tensor,
    y: Tensor,
    t: Tensor,
    confounders: np.ndarray,
    model: Any,
    folds: int | ArrayLike | None,
    blocks: ArrayLike | None,
) -> Normal | MultivariateNormal:
    """:func:`partially_linear_effect` of several inputs, or with blocks of dependent rows."""
    who = "partially_linear_effect"
    many, one = len(y), t.dim() == 1
    t = t.unsqueeze(-1) if one else t
    spread = (t - t.mean(0)).square().sum(0).sqrt()
    block = torch.arange(many) if blocks is None else fold_ids(blocks, many, f"{who} (blocks)")
    count = int(block.max()) + 1
    if model is None:
        if folds is not None or blocks is not None:
            raise ValueError("folds and blocks are those of a model=, and the default has none")
        terms = _splines(torch.from_numpy(confounders).to(y))
        if many < terms.shape[1] + t.shape[1] + 1:
            raise ValueError(f"{many} rows are too few for {confounders.shape[1]} confounders")
        q, r = torch.linalg.qr(torch.cat([terms, t - t.mean(0), _column(y)], 1))
        at = slice(terms.shape[1], -1)
        rows, r_t, r_y = q[:, at], r[at, at], r[at, -1:]  # residuals of t: rows @ r_t
        room = 1.0 - q[:, :-1].square().sum(1)
        left = torch.where(room > 1e-9, q[:, -1] * r[-1, -1] / room.clamp_min(1e-9).sqrt(), 0.0)
        left = left.unsqueeze(-1)
    else:
        fold = _whole_blocks(5 if folds is None else folds, block, blocks is not None, who)
        u, *v = (_residual(model, confounders, w, fold.numpy()) for w in (y, *t.T))
        rows, r_t = torch.linalg.qr(torch.cat(v, 1))
        r_y = rows.T @ u
        left = u - rows @ r_y
    small = torch.linalg.svdvals(r_t / spread.clamp_min(torch.finfo(y.dtype).tiny))[-1]
    if not small > 1e-4:
        raise ValueError("t is a function of z, or its columns of each other: no effect to tell")
    parts = rows * left.T.unsqueeze(-1)  # [R, n, T]
    if blocks is not None:
        if count <= t.shape[1]:
            raise ValueError(f"{count} blocks are too few for {t.shape[1]} effects")
        parts = parts.new_zeros(len(parts), count, t.shape[1]).index_add(
            1, block.to(t.device), parts
        )
        parts = parts * math.sqrt(count / (count - 1))
    theta = torch.linalg.solve_triangular(r_t, r_y, upper=True).T
    half = torch.linalg.solve_triangular(r_t, parts.mT, upper=True)  # half @ half.mT: covariance
    if y.dim() == 1:
        theta, half = theta.squeeze(0), half.squeeze(0)
    if one:
        scale = half.square().sum((-2, -1)).sqrt().to(like).clamp_min(torch.finfo(like.dtype).tiny)
        return Normal(theta.squeeze(-1).to(like), scale, validate_args=False)
    lower = torch.linalg.qr(half.mT, mode="r").R.mT
    sign = lower.diagonal(dim1=-2, dim2=-1).sign()
    lower = lower * sign.where(sign != 0, 1.0).unsqueeze(-2)
    return MultivariateNormal(theta.to(like), scale_tril=lower.to(like), validate_args=False)


def null_outcomes(
    y: ArrayLike,
    z: ArrayLike,
    *,
    model: Any,
    folds: int | ArrayLike = 5,
    blocks: ArrayLike | None = None,
    draws: int = 199,
    seed: int = 0,
) -> Tensor:
    r"""Outcomes ``[n, draws]`` on which nothing but ``z`` acts: the wild bootstrap.

    A draw keeps what the confounders say of an outcome, and gives what they leave a random sign,
    the same one for all rows of a block:

    .. math::

        y^*_i = \hat g(z_i) + w_{b(i)} \bigl(y_i - \hat g(z_i)\bigr), \qquad
        \hat g(z) = \hat{\mathbb E}[y \mid z], \qquad w_b = \pm 1 .

    Its noise has the size of the data's in each row, and their correlations inside a block, and
    there is no effect. So whatever is done to ``y`` can be done to the draws, regressions and all.
    The estimates that come out scatter as noise alone makes them, also with few blocks, where the
    formula of :func:`partially_linear_effect` is too narrow. The share of draws, ``y`` among
    them, whose statistic is as large as that of ``y`` is a p-value. In simulations without any
    effect, 12 to 50 blocks and a level of 10%, that test rejected in 9 to 12% of them, and the
    one with the formula in 22 to 46%.

    Compare statistics that each have the error of their own draw, such as ``mean / stddev``. In
    the size of the estimates alone a true effect hides: what the confounders leave of ``y`` holds
    it too, and the draws scatter more. For the error of an effect that is there, take its estimate
    off first: ``null_outcomes(y - effect.mean * t, z, ...)``. In the same simulations these draws
    scattered 0.9 to 1.1 times as much as the estimate, whatever the size of the effect, and the
    formula promised 0.7 to 0.9 times as much.

    With fewer patterns of signs than draws the weights are the six of Webb (2023), :math:`\pm
    \sqrt{1/2}`, :math:`\pm 1` and :math:`\pm \sqrt{3/2}`. With one input that is not 0 in only a
    few blocks the test is conservative (MacKinnon & Webb 2018).

    Args:
        y: Outcomes ``[n]``.
        z: Confounders ``[n]`` or ``[n, K]``.
        model: Regressor for :math:`\mathbb E[y \mid z]`, copied for every fit.
        folds: Number of folds of ``model``, or one fold label per row.
        blocks: One label ``[n]`` per row, the same for rows whose noise is dependent. By default
            each row is a block of its own.
        draws: Number of draws.
        seed: Seed of the signs.

    Example:
        >>> import torch
        >>> from sklearn.linear_model import LinearRegression
        >>> from torchregress.inference import null_outcomes, partially_linear_effect
        >>> _ = torch.manual_seed(0)
        >>> blocks = torch.arange(300) // 20  # 15 clinics with 20 patients each
        >>> z = torch.randn(300, 1)
        >>> t = torch.randn(15)[blocks]  # one dose per clinic
        >>> y = 2.0 * z[:, 0] + torch.randn(15)[blocks] + torch.randn(300)  # and no effect of it
        >>> how = {"model": LinearRegression(), "blocks": blocks}
        >>> both = torch.column_stack([y, null_outcomes(y, z, **how)])
        >>> effect = partially_linear_effect(both, t, z, **how)
        >>> size = (effect.mean / effect.stddev).abs()
        >>> (size >= size[0]).float().mean()  # the chance of such an effect if there is none
        tensor(0.5400)

    References:
        Wu (1986), "Jackknife, Bootstrap and Other Resampling Methods in Regression Analysis",
        The Annals of Statistics 14, 1261-1295, doi:10.1214/aos/1176350142.

        Cameron, Gelbach & Miller (2008), "Bootstrap-Based Improvements for Inference with
        Clustered Errors", The Review of Economics and Statistics 90, 414-427,
        doi:10.1162/rest.90.3.414.

        MacKinnon & Webb (2018), "The wild bootstrap for few (treated) clusters", The
        Econometrics Journal 21, 114-135, doi:10.1111/ectj.12107.

        Webb (2023), "Reworking wild bootstrap-based inference for clustered errors", Canadian
        Journal of Economics 56, 839-858, doi:10.1111/caje.12661.
    """
    who = "null_outcomes"
    if draws < 1:
        raise ValueError(f"draws must be at least 1, got {draws}")
    like = as_float(y)
    y, _, confounders = _rows(y, y, z)
    block = torch.arange(len(y)) if blocks is None else fold_ids(blocks, len(y), f"{who} (blocks)")
    count = int(block.max()) + 1
    fold = _whole_blocks(folds, block, blocks is not None, who)
    known = _out_of_fold(model, confounders, y, fold.numpy())
    choice = torch.Generator().manual_seed(seed)
    sizes = [1.0] if count > draws.bit_length() else [0.5**0.5, 1.0, 1.5**0.5]
    weights = torch.tensor([sign * size for sign in (-1.0, 1.0) for size in sizes])
    weight = weights[torch.randint(len(weights), (count, draws), generator=choice)]
    return (known + weight.to(y)[block.to(y.device)] * (y.unsqueeze(-1) - known)).to(like)


def _whole_blocks(folds: int | ArrayLike, block: Tensor, told: bool, who: str) -> Tensor:
    """One fold per row, the same for all rows of a block."""
    if isinstance(folds, int):  # whole blocks are dealt to the folds
        return fold_ids(folds, int(block.max()) + 1, who)[block]
    fold = fold_ids(folds, len(block), who)
    if told and len(torch.stack([block, fold]).unique(dim=1).T) > int(block.max()) + 1:
        raise ValueError("a block of dependent rows lies in several folds")
    return fold


def _residual(model: Any, z: np.ndarray, target: Tensor, folds: np.ndarray) -> Tensor:
    """What the regression of ``target [n]`` or ``[n, C]`` leaves out of fold, ``[n, C]``."""
    known = _out_of_fold(model, z, target, folds)
    target = target.reshape(len(target), -1)
    if known.shape != target.shape:
        raise ValueError(f"the model predicts {known.shape[1]} of {target.shape[1]} outcomes")
    return target - known


def doubly_robust_scores(
    y: ArrayLike,
    t: ArrayLike,
    z: ArrayLike,
    *,
    outcome_model: Any,
    propensity_model: Any,
    folds: int | ArrayLike = 5,
    min_propensity: float = 0.01,
) -> dict[str, Tensor]:
    r"""One value per row and treatment whose mean is the outcome under that treatment.

    With the out-of-fold regressions :math:`\hat\mu_k(z)` of the outcome on the rows that got
    treatment :math:`k`, and the probability :math:`\hat e_k(z)` of getting it,

    .. math::

        s_{ik} = \hat\mu_k(z_i)
            + \frac{\mathbb 1\{t_i = k\}}{\hat e_k(z_i)}\, \bigl(y_i - \hat\mu_k(z_i)\bigr),
        \qquad \mathbb E[s_{ik} \mid z_i] = \mathbb E[Y(k) \mid z_i],

    which holds if either regression is right. Averages of these scores answer the usual
    questions, with the standard error of a mean:

    * average effect: the mean of ``s[:, 1] - s[:, 0]``;
    * effect as a function of ``z``: any regressor fitted to ``s[:, 1] - s[:, 0]`` on ``z``;
    * value of a rule that gives treatment ``k(z)``: the mean of ``s[i, k(z_i)]``.

    Args:
        y: Outcomes ``[n]``.
        t: Treatment of each row ``[n]``, with ``K`` distinct values.
        z: Confounders ``[n]`` or ``[n, K]``.
        outcome_model: Regressor with ``fit`` and ``predict``; copied for every fit.
        propensity_model: Classifier with ``fit`` and ``predict_proba``.
        folds: Number of folds, or one fold label per row to keep dependent rows together.
        min_propensity: Smaller probabilities are raised to this value, which bounds the
            weights. Rows near it have no comparable row under the other treatment: leave
            them out of the averages if there are many.

    Returns:
        A dict of ``"scores"`` and ``"propensity"``, both ``[n, K]``, with the treatments in
        sorted order.

    Example:
        >>> import torch
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from torchregress.inference import doubly_robust_scores
        >>> _ = torch.manual_seed(0)
        >>> z = torch.randn(400, 2)
        >>> t = torch.bernoulli(torch.sigmoid(z[:, 0]))
        >>> y = 2.0 * t + z.sum(-1) + 0.1 * torch.randn(400)
        >>> y[t == 1].mean() - y[t == 0].mean()  # confounded: the truth is 2
        tensor(2.6869)
        >>> out = doubly_robust_scores(
        ...     y, t, z, outcome_model=LinearRegression(), propensity_model=LogisticRegression()
        ... )
        >>> effect = out["scores"][:, 1] - out["scores"][:, 0]
        >>> effect.mean(), effect.std() / 400**0.5  # the average effect and its error
        (tensor(2.0182), tensor(0.0115))

    References:
        Robins, Rotnitzky & Zhao (1994), "Estimation of Regression Coefficients When Some
        Regressors Are Not Always Observed", JASA 89, 846-866,
        doi:10.1080/01621459.1994.10476818.

        Chernozhukov et al. (2018), "Double/debiased machine learning for treatment and
        structural parameters", The Econometrics Journal 21, C1-C68, doi:10.1111/ectj.12097.

        Kennedy (2023), "Towards optimal doubly robust estimation of heterogeneous causal
        effects", Electronic Journal of Statistics 17, 3008-3049, doi:10.1214/23-EJS2157.
    """
    if not 0.0 < min_propensity < 0.5:
        raise ValueError(f"min_propensity must be in (0, 0.5), got {min_propensity}")
    like = as_float(y)
    y, t, confounders = _rows(y, t, z)
    values, arm = torch.unique(t, return_inverse=True)
    k, n = len(values), len(y)
    if not 2 <= k <= n // 4:
        raise ValueError(f"t needs a few distinct values, got {k} in {n} rows")
    fold = fold_ids(folds, n, "doubly_robust_scores")
    if isinstance(folds, int):  # deal the rows of every treatment to the folds in turn
        shuffled = fold.argsort(stable=True)
        order = shuffled[arm.cpu()[shuffled].argsort(stable=True)]
        fold[order] = torch.arange(n) % folds
    split = fold.numpy()
    got = (arm.unsqueeze(-1) == torch.arange(k, device=arm.device)).cpu().numpy()
    for i in range(k):
        if len(np.unique(split[got[:, i]])) < 2:
            raise ValueError(f"treatment {values[i]} needs rows in two folds or more")

    propensity = _out_of_fold(propensity_model, confounders, arm, split, method="predict_proba")
    mu = torch.cat(
        [_out_of_fold(outcome_model, confounders, y, split, train=got[:, i]) for i in range(k)],
        dim=1,
    )
    weight = torch.from_numpy(got).to(y) / propensity.clamp_min(min_propensity)
    scores = mu + weight * (y.unsqueeze(-1) - mu)
    return {"scores": scores.to(like), "propensity": propensity.to(like)}


__all__ = ["doubly_robust_scores", "null_outcomes", "partially_linear_effect"]
