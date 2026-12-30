"""Label shift: inputs that share a label look alike in both samples, and only the labels are
distributed differently."""

from __future__ import annotations

import math
import warnings
from typing import cast

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.distributions import Categorical, Distribution
from torch.nn.functional import binary_cross_entropy_with_logits, softplus

from .._parameters import Shown
from .._predictions import scalar_base
from .._rows import mark, not_fitted
from ..distributions._recalibrated import Reweighted, log_bin_masses
from ..distributions.intervals import quantile
from ..utils.numerics import full_precision, learns, to_f64, to_tensor
from ..utils.validation import refuse_missing

__all__ = ["LabelShift"]

_EM_STEPS, _EM_TOLERANCE = 2000, 1e-7
_NEWTON_STEPS = 200
_LEVELS = 10  # quantiles of each prediction that place the bins


class LabelShift(Shown):
    r"""Correction of predictions for a shift of the labels.

    Under label shift the inputs of a given label have the same law in the source and in the
    target sample, :math:`p_s(x \mid y) = p_t(x \mid y)`, and only the law of the labels moves.
    With :math:`r(y) = p_t(y) / p_s(y)`, a prediction :math:`p_s(y \mid x)` learned on the source
    and the density of the inputs then become

    .. math::
        p_t(y \mid x) \propto p_s(y \mid x)\, r(y), \qquad
        \rho(x) = \frac{p_t(x)}{p_s(x)} = \int p_s(y \mid x)\, r(y)\, dy.

    ``fit(source, target)`` estimates :math:`r` from the predictions for rows of the two samples;
    it needs no labels. Calling the object corrects the predictions for target rows, and
    ``weights(y)`` returns :math:`r(y)`, with which labelled source rows stand for the target:
    ``SplitConformal().fit(pred, y, weights=shift.weights(y))``.

    The estimate maximizes a likelihood of the inputs. It is only valid for calibrated predictions
    (Garg et al. 2020), so recalibrate them first.

    Classes (a :class:`~torch.distributions.Categorical`) have one free ratio each. They maximize
    :math:`\sum_i \log \rho(x_i)` over the target rows, with
    :math:`\int p_s(y)\, r(y)\, dy = 1` (Saerens et al. 2002), where :math:`p_s(y)` is the mean
    prediction for the source rows. With label frequencies instead, a shift would be found where
    there is none (Alexandari et al. 2020).

    For numbers, where neighbouring labels are hard to tell apart, :math:`\log r` is a smooth
    function. A row belongs to the target sample with the odds :math:`(n_t / n_s)\, \rho(x)`, and
    :math:`r` maximizes the likelihood of that (Qin 1998), so the noise of a small sample is not
    taken for a shift. Subtracted is the penalty :math:`\tfrac{1}{2} \lVert \log r \rVert^2` in the
    norm of a Gaussian kernel, i.e. a Gaussian-process prior with unit variance. The ratio is
    evaluated on ``n_bins`` bins, so a corrected density has small steps at their edges. Each draw
    of an ``Empirical`` gets the ratio of its bin as a weight.

    Args:
        n_bins: Number of bins of a target that is a number, with equal shares of the predicted
            labels. Small counts have one bin each.
        length_scale: Distance over which the log ratio of such a target changes, in
            standard deviations of the target. Lower it when the shift moves labels in or out
            of a narrow range and there are thousands of rows.

    Attributes:
        source_prior_: Estimated probability of each class or bin in the source sample, shape
            ``[K]``.
        target_prior_: The same in the target sample.
        edges_: The ``K - 1`` inner bin edges, or ``None`` for classes.

    Example:
        >>> import torch
        >>> from torch.distributions import Normal
        >>> from torchregress.test_time import LabelShift
        >>> _ = torch.manual_seed(0)
        >>> def sample(n, mean):  # y ~ N(mean, 1), and x = y + noise in both samples
        ...     y = mean + torch.randn(n)
        ...     return y + torch.randn(n), y
        >>> model = lambda x: Normal(0.5 * x, 0.5**0.5)  # p(y | x) for mean 0
        >>> (x_s, y_s), (x_t, y_t) = sample(1000, 0.0), sample(1000, 1.0)
        >>> shift = LabelShift().fit(model(x_s), model(x_t))
        >>> before, after = model(x_t), shift(model(x_t))
        >>> before.log_prob(y_t).mean(), after.log_prob(y_t).mean()
        (tensor(-1.2516), tensor(-1.0576))

    References:
        Saerens, Latinne & Decaestecker (2002). Adjusting the outputs of a classifier to new a
        priori probabilities: a simple procedure. *Neural Computation* 14, 21-41.
        https://doi.org/10.1162/089976602753284446

        Alexandari, Kundaje & Shrikumar (2020). Maximum Likelihood with Bias-Corrected
        Calibration is Hard-To-Beat at Label Shift Adaptation. *ICML*.
        https://arxiv.org/abs/1901.06852

        Garg, Wu, Balakrishnan & Lipton (2020). A Unified View of Label Shift Estimation.
        *NeurIPS*. https://arxiv.org/abs/2003.07554

        Qin (1998). Inferences for case-control and semiparametric two-sample density ratio
        models. *Biometrika* 85, 619-630. https://doi.org/10.1093/biomet/85.3.619
    """

    def __init__(self, *, n_bins: int = 50, length_scale: float = 2.0) -> None:
        if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 3:
            raise ValueError(f"n_bins must be an integer of at least 3, got {n_bins!r}")
        if not length_scale > 0:
            raise ValueError(f"length_scale must be positive, got {length_scale}")
        self.n_bins = n_bins
        self.length_scale = float(length_scale)
        self.edges_: Tensor | None = None
        self.source_prior_: Tensor | None = None
        self.target_prior_: Tensor | None = None
        self._log_ratio: Tensor | None = None

    @learns
    def fit(self, source: Distribution, target: Distribution) -> LabelShift:
        """Estimate the ratio from the predictions for source and for target rows, made by the
        same model, which was trained on neither of them."""
        classes = _is_classes(source)
        for pred in (source, target):
            _check(pred, classes, "LabelShift.fit")
            if not pred.batch_shape.numel():
                raise ValueError("LabelShift.fit: there are no rows")
        self.edges_, kernel = None, torch.empty(0)
        levels, labels = (torch.arange(_LEVELS) + 0.5) / _LEVELS, []
        for name, pred in (("source", source), ("target", target)):
            some = self._log_mass(pred) if classes else quantile(pred, levels)
            refuse_missing("LabelShift.fit", name, some)
            labels.append(to_f64(some.reshape(-1)))
        if not classes:
            self.edges_, kernel = self._bins(torch.cat(labels))
        log_source, log_target = (to_f64(self._log_mass(pred)) for pred in (source, target))
        k = log_source.shape[-1]
        if log_target.shape[-1] != k:
            raise ValueError(f"source has {k} classes, target {log_target.shape[-1]}")
        log_source, log_target = log_source.reshape(-1, k), log_target.reshape(-1, k)
        if self.edges_ is None:
            log_prior = log_source.logsumexp(0) - math.log(len(log_source))
            self._log_ratio = _free_ratio(log_target, log_prior)
        else:
            self._log_ratio, log_prior = _smooth_ratio(log_source, log_target, kernel)
        self.source_prior_ = log_prior.exp()
        self.target_prior_ = (log_prior + self._log_ratio).exp()
        return self

    def weights(self, y: ArrayLike) -> Tensor:
        """The ratio ``p_t(y) / p_s(y)`` at labels ``y``, in their shape."""
        ratio = self._fitted().exp()
        y = to_tensor(y, device=ratio.device)
        if self.edges_ is None:
            return ratio[y.long()].to(torch.get_default_dtype())
        ratio = ratio.to(y.dtype if y.is_floating_point() else torch.get_default_dtype())
        return ratio[torch.bucketize(y.to(self.edges_).contiguous(), self.edges_)]

    @full_precision
    def __call__(self, pred: Distribution) -> Distribution:
        """The corrected predictions: a ``Categorical``, or the density of ``pred`` times the
        ratio of each bin."""
        log_ratio = self._fitted()
        _check(pred, self.edges_ is None, "LabelShift")
        if self.edges_ is not None:
            return mark(Reweighted.by_bin(pred, self.edges_, log_ratio), pred, self)
        logits = cast(Tensor, cast(Categorical, pred).logits)
        logits = logits + log_ratio.to(logits)
        return mark(Categorical(logits=logits, validate_args=False), pred, self)

    def _fitted(self) -> Tensor:
        if self._log_ratio is None:
            raise not_fitted(self, "fit(source, target)")
        return self._log_ratio

    def _bins(self, labels: Tensor) -> tuple[Tensor, Tensor]:
        """Inner edges with equal shares of ``labels``, and the kernel between the bins."""
        levels = torch.linspace(0, 1, self.n_bins + 1, dtype=labels.dtype, device=labels.device)
        edges = torch.quantile(labels, levels[1:-1]).unique()
        if len(edges) < 2:
            raise ValueError("LabelShift.fit: the predictions put all labels at one value")
        width = edges.diff()
        centers = torch.cat(
            [edges[:1] - width[0] / 2, edges[:-1] + width / 2, edges[-1:] + width[-1] / 2]
        )
        distance = (centers.unsqueeze(1) - centers) / (self.length_scale * labels.std())
        return edges, (-0.5 * distance.square()).exp()

    def _log_mass(self, pred: Distribution) -> Tensor:
        """Log probabilities ``[*batch, K]`` of the classes or bins."""
        if self.edges_ is None:
            return cast(Tensor, cast(Categorical, pred).logits)
        return log_bin_masses(pred, self.edges_)


def _check(pred: Distribution, classes: bool, who: str) -> None:
    if _is_classes(pred) != classes:
        kind = "classes" if classes else "numbers"
        raise TypeError(f"{who} was fitted on {kind}, got a {type(pred).__name__}")
    if not classes and (scalar_base(pred).event_shape or pred.event_shape):
        raise ValueError(
            f"{who} corrects one target per prediction, got event shape "
            f"{tuple(pred.event_shape)}; take a marginal first"
        )


def _is_classes(pred: Distribution) -> bool:
    return isinstance(pred, Categorical)


def _free_ratio(log_mass: Tensor, log_prior: Tensor) -> Tensor:
    """The maximum-likelihood log ratio ``[K]`` from log masses ``[n, K]``, by EM."""
    ratio = (log_mass - torch.where(log_prior.isinf(), math.inf, log_prior)).exp()
    prior = q = log_prior.exp()
    for _ in range(_EM_STEPS):
        joint = ratio * q
        new = (joint / joint.sum(1, keepdim=True)).mean(0)
        converged = float((new - q).abs().max()) <= _EM_TOLERANCE
        q = new
        if converged:
            break
    else:
        warnings.warn(
            f"LabelShift: EM had not converged after {_EM_STEPS} steps, because the predictions "
            "hardly tell the classes apart",
            stacklevel=3,
        )
    return torch.where(prior > 0, q / prior, 0.0).log()


def _smooth_ratio(log_source: Tensor, log_target: Tensor, kernel: Tensor) -> tuple[Tensor, Tensor]:
    """The log ratio ``[K]`` of largest likelihood minus half its squared norm, and the log
    probabilities ``[K]`` in the source sample. With a free level, this is a logistic regression
    of the sample of a row on the coefficients in the eigenvectors of ``kernel``."""
    values, vectors = torch.linalg.eigh(kernel)
    keep = values > 1e-8 * values[-1]
    basis = vectors[:, keep] * values[keep].sqrt()  # kernel = basis basis^T
    basis = torch.cat([torch.ones_like(basis[:, :1]), basis], 1)  # the level, without a penalty
    penalty = torch.ones_like(basis[0])
    penalty[0] = 0.0
    log_mass = torch.cat([log_source, log_target])
    is_target = torch.zeros_like(log_mass[:, 0])
    is_target[len(log_source) :] = 1.0
    log_odds = math.log(len(log_target) / len(log_source))

    def evaluate(coef: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = log_odds + (log_mass + basis @ coef).logsumexp(1)
        loss = binary_cross_entropy_with_logits(logits, is_target, reduction="sum")
        return loss + 0.5 * (penalty * coef.square()).sum(), logits, coef

    loss, logits, coef = evaluate(torch.zeros_like(penalty))
    for _ in range(_NEWTON_STEPS):
        slopes = (log_mass + basis @ coef).softmax(1) @ basis  # of the logits
        share = logits.sigmoid()
        gradient = slopes.T @ (share - is_target) + penalty * coef
        information = (slopes.T * (share * (1 - share))) @ slopes + penalty.diag()
        step = torch.linalg.solve(information, gradient)
        slope, size = float(gradient @ step), 1.0
        while True:  # halve the step until the loss decreases enough
            new = evaluate(coef - size * step)
            if float(new[0]) <= float(loss) - 1e-4 * size * slope or size < 1e-10:
                break
            size *= 0.5
        gain = float(loss - new[0])
        loss, logits, coef = new
        if gain <= 1e-12 * len(log_mass):
            break
    # The inputs have the mass 1 / (n_s + n_t rho(x)) each in the source sample.
    log_weight = -math.log(len(log_source)) - softplus(logits)
    return basis @ coef, (log_mass + log_weight.unsqueeze(1)).logsumexp(0)
