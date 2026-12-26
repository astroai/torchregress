r"""Effect of one input on an outcome, adjusted for the others.

The outcome :math:`y` depends on an input of interest :math:`t` and on confounders :math:`z` that
also drive :math:`t`. Regressing :math:`y` on :math:`t` alone mixes the two effects; a flexible
regression of :math:`y` on both shrinks the one of interest. Both functions here learn how
:math:`y` and :math:`t` depend on :math:`z` with any regressor, and combine the two in a score
that is *orthogonal*: an error of either regression changes the estimate only through the product
of the two errors. The regressions are fitted out of fold, so that no row is predicted by a model
that has seen it (double machine learning, Chernozhukov et al. 2018).

* :func:`partially_linear_effect`: a continuous :math:`t`, or several, with a constant effect.
* :func:`doubly_robust_scores`: a :math:`t` with a few values (treated or not), and an effect that
  may change with :math:`z`.

The regressors are scikit-learn style objects: ``fit(z, y)`` and ``predict(z)`` on NumPy arrays.
Neither function can adjust for a confounder that is not in ``z``.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Optional, Union

import numpy as np
import torch
from torch import Tensor
from torch.distributions import MultivariateNormal, Normal, StudentT

from ..conformal._crossfit import fold_ids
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
    y: Tensor, t: Tensor, z: Tensor, *, several: bool = False
) -> tuple[Tensor, Tensor, np.ndarray]:
    """Outcome ``[n]`` in float64, input of interest ``[n]`` (or ``several``, ``[n, T]``), and the
    confounders as an array."""
    y, t, z = (to_tensor(v).detach() for v in (y, t, z))
    z = z.unsqueeze(-1) if z.dim() == 1 else z
    y, t = (v.squeeze(-1) if v.dim() == 2 and v.shape[1] == 1 else v for v in (y, t))
    fits = t.shape == y.shape or (several and t.dim() == 2 and len(t) == len(y))
    if y.dim() != 1 or not fits or z.dim() != 2 or len(z) != len(y):
        raise ValueError(
            f"y and t need shape [n]{' (or t [n, T])' if several else ''} and z [n] or [n, K], "
            f"got {tuple(y.shape)}, {tuple(t.shape)} and {tuple(z.shape)}"
        )
    if not all(bool(v.isfinite().all()) for v in (y, t, z)):
        raise ValueError("y, t and z must be finite")
    y = to_f64(y)
    return y, t.to(y.device), to_f64(z).cpu().numpy()


def _out_of_fold(
    model: Any,
    z: np.ndarray,
    target: Tensor,
    folds: np.ndarray,
    *,
    train: Optional[np.ndarray] = None,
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
    y: Tensor,
    t: Tensor,
    z: Tensor,
    *,
    model: Any = None,
    folds: Union[int, Tensor, None] = None,
    blocks: Optional[Tensor] = None,
) -> Union[Normal, StudentT, MultivariateNormal]:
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
    :math:`G / (G - 1)` (Liang & Zeger 1986). It needs many blocks, 40 or more.

    Args:
        y: Outcomes ``[n]``.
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
        MultivariateNormal.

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
    if t.dim() == 2 or blocks is not None:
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
    return StudentT(free.to(like), theta, scale) if model is None else Normal(theta, scale)


def _column(w: Tensor) -> Tensor:
    return (w - w.mean()).unsqueeze(-1)


def _effects(
    like: Tensor,
    y: Tensor,
    t: Tensor,
    confounders: np.ndarray,
    model: Any,
    folds: Union[int, Tensor, None],
    blocks: Optional[Tensor],
) -> Union[Normal, MultivariateNormal]:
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
        rows, r_t, r_y = q[:, at], r[at, at], r[at, -1]  # residuals of t: rows @ r_t
        room = 1.0 - q[:, :-1].square().sum(1)
        left = torch.where(room > 1e-9, q[:, -1] * r[-1, -1] / room.clamp_min(1e-9).sqrt(), 0.0)
    else:
        split = 5 if folds is None else folds
        if isinstance(split, int):  # whole blocks are dealt to the folds
            fold = fold_ids(split, count, who)[block]
        else:
            fold = fold_ids(split, many, who)
            if blocks is not None and len(torch.stack([block, fold]).unique(dim=1).T) > count:
                raise ValueError("a block of dependent rows lies in several folds")
        u, *v = (
            (w - _out_of_fold(model, confounders, w, fold.numpy()).squeeze(-1)) for w in (y, *t.T)
        )
        rows, r_t = torch.linalg.qr(torch.stack(v, 1))
        r_y = rows.T @ u
        left = u - rows @ r_y
    small = torch.linalg.svdvals(r_t / spread.clamp_min(torch.finfo(y.dtype).tiny))[-1]
    if not small > 1e-4:
        raise ValueError("t is a function of z, or its columns of each other: no effect to tell")
    parts = rows * left.unsqueeze(-1)
    if blocks is not None:
        if count <= t.shape[1]:
            raise ValueError(f"{count} blocks are too few for {t.shape[1]} effects")
        parts = parts.new_zeros(count, t.shape[1]).index_add(0, block.to(t.device), parts)
        parts = parts * math.sqrt(count / (count - 1))
    theta = torch.linalg.solve_triangular(r_t, r_y.unsqueeze(-1), upper=True).squeeze(-1)
    half = torch.linalg.solve_triangular(r_t, parts.T, upper=True)  # half @ half.T: covariance
    if one:
        scale = half.square().sum().sqrt().to(like).clamp_min(torch.finfo(like.dtype).tiny)
        return Normal(theta[0].to(like), scale)
    lower = torch.linalg.qr(half.T, mode="r").R.T
    lower = lower * lower.diagonal().sign().where(lower.diagonal() != 0, torch.ones(()).to(lower))
    return MultivariateNormal(theta.to(like), scale_tril=lower.to(like))


def doubly_robust_scores(
    y: Tensor,
    t: Tensor,
    z: Tensor,
    *,
    outcome_model: Any,
    propensity_model: Any,
    folds: Union[int, Tensor] = 5,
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


__all__ = ["doubly_robust_scores", "partially_linear_effect"]
