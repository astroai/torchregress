"""
Quantile regression loss functions.

Quantile regression provides a more complete view of the conditional distribution,
useful for estimating prediction intervals and handling heteroscedastic data.
These losses support:
- Single quantile estimation
- Multiple quantile prediction
- Strictly ascending quantile levels (enforced at construction)

References
----------
Koenker, R., & Bassett, G. (1978). Regression Quantiles. Econometrica,
46(1), 33-50.

Rudenko, D., Bulgakov, G., Kartashev, N., Rubachev, I., Krasylnikov, D., &
Babenko, A. (2026). Revisiting Tabular Deep Regression: Objectives and the
Limits of Global Early Stopping. arXiv:2610.13909.
"""

import math
from typing import Any, List, Optional, Union, cast

import torch
import torch.nn.functional as F

from ..utils.quantile import multi_quantile_loss
from ..utils.quantile import pinball_residual as _util_quantile_loss
from ..utils.validation import validate_quantile, validate_range
from .base import RegressionLoss
from .loss_registry import register_regression_loss


@register_regression_loss("quantile")
class QuantileLoss(RegressionLoss):
    """
    Quantile regression loss function.

    The quantile loss is asymmetric, penalizing overestimation and
    underestimation differently based on the quantile level:

    L(y, f(x)) = q * (y - f(x))    if y > f(x)
                 (1-q) * (f(x) - y) if y ≤ f(x)

    or equivalently:

    L(y, f(x)) = max(q * (y - f(x)), (q-1) * (y - f(x)))

    where q is the quantile level (0 < q < 1).

    Args:
        quantile: Quantile level (0 < q < 1). Default: 0.5 (median)
        reduction: Reduction method ('none', 'mean', 'sum'). Default: 'mean'

    Example:
        >>> # Median (q=0.5)
        >>> loss_fn = QuantileLoss(quantile=0.5)
        >>> y_pred = torch.tensor([1.0, 2.0, 3.0])
        >>> target = torch.tensor([0.0, 2.0, 4.0])
        >>> loss_fn(y_pred, target)
        tensor(0.3333)  # mean of |0.5*1|, 0, |0.5*1| per-element pinball losses

        >>> # 90th percentile (q=0.9)
        >>> loss_fn = QuantileLoss(quantile=0.9)
        >>> y_pred = torch.tensor([2.0, 3.0, 4.0])
        >>> target = torch.tensor([1.0, 3.0, 5.0])
        >>> loss_fn(y_pred, target)
        tensor(0.3333)  # overestimation costs 0.1/unit, underestimation 0.9/unit
    """

    def __init__(self, quantile: float = 0.5, reduction: str = "mean") -> None:
        super().__init__(reduction=reduction)
        self.quantile = validate_range(quantile, 0.0, 1.0, "quantile")

    def forward(
        self,
        y_pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Calculate quantile loss.

        Args:
            y_pred: Predicted values [batch_size, ...]
            target: Target values [batch_size, ...]
            mask: Optional boolean mask [batch_size, ...]
            weights: Optional weights [batch_size, ...]

        Returns:
            Quantile loss
        """
        self._validate_inputs(y_pred, target, mask)

        # Elementwise quantile loss via shared utility
        loss = _util_quantile_loss(y_pred, target, self.quantile)
        return self._reduce(loss, mask, weights)


@register_regression_loss("multi_quantile")
class MultiQuantileLoss(RegressionLoss):
    """
    Loss for multiple quantile levels simultaneously.

    Joint API: ``torchregress.joint.as_joint(loss, q, dependence=...)`` joins the predicted
    quantiles ``[n, Q, d]`` by a dependence model (:class:`~torchregress.joint.SklarJoint`).

    This loss is useful for models that predict multiple quantiles at once,
    such as when generating prediction intervals.

    The combined loss is:
    L(y, f₁(x), f₂(x), ..., fₖ(x)) = (1/k) * ∑ᵢ L_qᵢ(y, fᵢ(x))

    where L_qᵢ is the quantile loss for the i-th quantile level qᵢ.

    Args:
        quantiles: List of quantile levels in ascending order
        joint_prediction: Whether predictions are passed as a joint tensor
        reduction: Reduction method ('none', 'mean', 'sum'). Default: 'mean'

    Example:
        >>> # Predict 10th, 50th and 90th percentiles together
        >>> loss_fn = MultiQuantileLoss(quantiles=[0.1, 0.5, 0.9])
        >>> # Predictions shape: [batch_size, num_quantiles, features]
        >>> y_pred = torch.tensor([[[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]])
        >>> target = torch.tensor([[2.0, 3.0]])
        >>> loss_fn(y_pred, target)
        tensor(0.0667)
    """

    def __init__(
        self,
        quantiles: Union[List[float], torch.Tensor],
        joint_prediction: bool = True,
        quantile_weights: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction=reduction)

        # Convert list to tensor if needed
        if isinstance(quantiles, list):
            quantiles = torch.tensor(quantiles, dtype=torch.float32)

        # A8: enforce strictly ascending quantile levels at construction
        levels = torch.as_tensor(quantiles)
        if levels.numel() > 1 and not bool(torch.all(levels[1:] > levels[:-1])):
            raise ValueError(f"quantiles must be ascending, got {levels.tolist()}")

        # Validate quantile levels
        validated_quantiles = validate_quantile(quantiles)
        self.register_buffer("quantiles", validated_quantiles)
        self.num_quantiles = validated_quantiles.size(0)
        self.joint_prediction = joint_prediction

        # Handle quantile weights
        if quantile_weights is not None:
            if isinstance(quantile_weights, list):
                quantile_weights = torch.tensor(quantile_weights, dtype=torch.float32)
            if len(quantile_weights) != self.num_quantiles:
                raise ValueError(
                    f"quantile_weights length {len(quantile_weights)} must match "
                    f"number of quantiles {self.num_quantiles}"
                )
            self.register_buffer("quantile_weights", quantile_weights)
        else:
            self.register_buffer(
                "quantile_weights", torch.ones(self.num_quantiles) / self.num_quantiles
            )

    def forward(
        self,
        y_pred: Union[torch.Tensor, List[torch.Tensor]],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Calculate combined quantile loss for multiple levels.

        Args:
            y_pred: When joint_prediction=True: [batch_size, num_quantiles, n_features]
                   or [batch_size, n_features * num_quantiles]
                   Otherwise: List of quantile predictions, each [batch_size, n_features]
            target: Target values [batch_size, n_features]
            mask: Optional boolean mask [batch_size, n_features]
            weights: Optional weights [batch_size, n_features]

        Returns:
            Combined quantile loss value
        """
        batch_size = target.shape[0]
        n_features = target.shape[1] if target.dim() > 1 else 1

        # Reshape target for broadcasting if it's a 1D tensor
        if target.dim() == 1:
            target = target.unsqueeze(1)

        # Handle mask and weights
        if mask is not None and mask.dim() == 1:
            mask = mask.unsqueeze(1)
        if weights is not None and weights.dim() == 1:
            weights = weights.unsqueeze(1)

        # Process predictions based on format
        if self.joint_prediction:
            # Handle joint predictions
            if isinstance(y_pred, torch.Tensor):
                y_pred_tensor = y_pred  # Type narrowing
                # Process based on prediction shape
                if y_pred_tensor.dim() == 3 and y_pred_tensor.shape[1] == self.num_quantiles:
                    # [batch_size, num_quantiles, n_features] format
                    quantile_preds = y_pred_tensor
                elif (
                    y_pred_tensor.dim() == 2
                    and n_features == 1
                    and y_pred_tensor.shape[1] == self.num_quantiles
                ):
                    # [batch_size, num_quantiles] format for a single feature
                    quantile_preds = y_pred_tensor.reshape(
                        batch_size, self.num_quantiles, n_features
                    )
                elif y_pred_tensor.dim() == 2:
                    raise ValueError(
                        "ambiguous 2-D input for multi-feature heads; "
                        "pass [batch, quantiles, features]"
                    )
                else:
                    raise ValueError(
                        f"Expected y_pred shape to be either "
                        f"[batch_size, {self.num_quantiles}, {n_features}] or "
                        f"[batch_size, {n_features * self.num_quantiles}], "
                        f"got {list(y_pred_tensor.shape)}"
                    )
            else:
                raise TypeError("With joint_prediction=True, y_pred must be a tensor")
        else:
            # Handle separate predictions (list of tensors)
            if isinstance(y_pred, (list, tuple)) and len(y_pred) == self.num_quantiles:
                # Stack predictions [batch_size, num_quantiles, n_features]
                quantile_preds = torch.stack(cast(List[torch.Tensor], y_pred), dim=1)
            else:
                raise TypeError(
                    f"With joint_prediction=False, y_pred must be a list or tuple "
                    f"of {self.num_quantiles} tensors"
                )

        # Elementwise multi-quantile loss via shared utility
        loss = multi_quantile_loss(
            quantile_preds,
            target,
            cast(torch.Tensor, self.quantiles),
            quantile_weights=cast(torch.Tensor, self.quantile_weights),
        )
        return self._reduce(loss, mask, weights)


@register_regression_loss("quantile_crossover")
class QuantileCrossoverLoss(RegressionLoss):
    """
    Loss that encourages proper ordering of quantile curves.

    In quantile regression, we expect lower quantiles to be below higher ones.
    This loss adds a penalty when this constraint is violated.

    The loss is defined as:
    L(y, {fᵢ(x)}) = base_loss * L_quantile(y, {fᵢ(x)}) +
                    crossover_penalty * ∑ᵢmax(fᵢ(x) - fᵢ₊₁(x), 0)

    where L_quantile is the standard quantile loss for multiple levels,
    and the second term penalizes cases where fᵢ(x) > fᵢ₊₁(x).

    Args:
        quantiles: List of quantile levels in ascending order
        base_loss: Weight for standard quantile loss term
        crossover_penalty: Weight for crossover penalty term
        reduction: Reduction method ('none', 'mean', 'sum'). Default: 'mean'

    Example:
        >>> # Create loss that predicts 10th, 50th, 90th percentiles
        >>> loss_fn = QuantileCrossoverLoss(quantiles=[0.1, 0.5, 0.9], crossover_penalty=5.0)
        >>> # Properly ordered predictions
        >>> good_pred = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]])
        >>> # Predictions with crossover (q₁ > q₂)
        >>> bad_pred = torch.tensor([[[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]]])
        >>> target = torch.tensor([[2.0, 2.0]])
        >>> loss_fn(good_pred, target)  # Normal loss
        tensor(0.4667)
        >>> loss_fn(bad_pred, target)  # Higher loss due to crossover penalty
        tensor(3.1333)
    """

    def __init__(
        self,
        quantiles: Union[List[float], torch.Tensor],
        base_loss: float = 1.0,
        crossover_penalty: float = 10.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction=reduction)
        # A8: require strictly ascending levels — silently sorting hid the
        # mismatch between the level order and the prediction head layout.
        if isinstance(quantiles, list):
            quantiles_tensor = torch.tensor(quantiles, dtype=torch.float32)
        else:
            quantiles_tensor = quantiles
        levels = torch.as_tensor(quantiles_tensor)
        if levels.numel() > 1 and not bool(torch.all(levels[1:] > levels[:-1])):
            raise ValueError(f"quantiles must be ascending, got {levels.tolist()}")
        quantiles_tensor = levels.to(torch.float32)

        self.register_buffer("quantiles", quantiles_tensor)
        self.num_quantiles = len(quantiles)
        self.base_loss = base_loss
        self.crossover_penalty = crossover_penalty

    def forward(
        self,
        y_pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """
        Calculate quantile loss with crossover penalty.

        Args:
            y_pred: Predicted quantiles [batch_size, num_quantiles, n_features]
            target: Target values [batch_size, n_features]
            mask: Optional boolean mask [batch_size, n_features]
            weights: Optional weights [batch_size, n_features] or [batch_size]

        Returns:
            Loss combining standard quantile loss and crossover penalty
        """
        # Shape validation for y_pred
        if y_pred.shape[1] != self.num_quantiles:
            raise ValueError(
                f"Expected y_pred shape [batch_size, {self.num_quantiles}, n_features], "
                f"got shape {y_pred.shape}"
            )

        # Calculate standard quantile losses using vectorized utility
        # multi_quantile_loss returns [batch_size, n_features] (mean over quantiles)
        base_loss_val = multi_quantile_loss(
            y_pred, target, cast(torch.Tensor, self.quantiles), quantile_weights=None
        )

        # Calculate crossover penalties vectorized
        # violations: [batch_size, num_quantiles - 1, n_features]
        violations = F.relu(y_pred[:, :-1] - y_pred[:, 1:])

        # Apply mask if provided
        if mask is not None:
            # Mask typically [batch_size, n_features], needs unsqueeze for quantiles
            if mask.dim() == violations.dim() - 1:
                mask_expanded = mask.unsqueeze(1)
            else:
                mask_expanded = mask
            violations = violations * mask_expanded

        # Sum violations across quantiles [batch_size, n_features]
        crossover_penalties = torch.sum(violations, dim=1)

        # Handle weights for the final combination if provided
        if weights is not None:
            if weights.dim() < base_loss_val.dim():
                for _ in range(base_loss_val.dim() - weights.dim()):
                    weights = weights.unsqueeze(-1)
            # We apply weights during reduction, but here we combine losses first
            # Since _reduce handles weighting, we just return the combined loss map

        # Final loss is weighted combination of base loss and crossover penalty
        final_loss = self.base_loss * base_loss_val + self.crossover_penalty * crossover_penalties

        # Apply final reduction
        return self._reduce(final_loss, mask, weights)


@register_regression_loss("adaptive_quantile")
class AdaptiveQuantileLoss(RegressionLoss):
    r"""Adaptive quantile regression (AdaQR): pinball loss with learned target smoothing.

    The model predicts ``Q`` quantiles :math:`q_1 \le \dots \le q_Q` at levels
    :math:`\tau_i` plus one extra output that sets a per-input smoothing scale
    :math:`\sigma_\ell(x)`. The observed target is replaced by the Gaussian
    :math:`\mathcal N(y, \sigma_\ell^2)` and the loss is half the squared energy
    distance between the predicted quantile distribution :math:`F` and that Gaussian,
    plus a penalty on the scale (Rudenko et al. 2026, eq. 1):

    .. math::

        L = \frac{1}{Q}\sum_{i=1}^{Q}\Big[(q_i - y)\big(2\Phi(z_i) - 1\big)
            + 2\sigma_\ell\,\varphi(z_i) + (2\tau_i - 1)(y - q_i)\Big]
            - \frac{\sigma_\ell}{\sqrt{\pi}} + \lambda\,\sigma_\ell,
        \qquad z_i = \frac{q_i - y}{\sigma_\ell}.

    The :math:`(2\tau_i - 1)\,y` term does not depend on the model; it is kept so
    that as :math:`\sigma_\ell \to 0` the loss is exactly twice
    :class:`MultiQuantileLoss` (the pinball / quantile-CRPS loss). Larger
    :math:`\sigma_\ell` makes the quantile updates less sensitive to single labels,
    and under Gaussian noise the optimal :math:`\sigma_\ell^2` is proportional to
    :math:`\operatorname{Var}[y \mid x]` (the paper's Proposition 1). The aim is to
    slow overfitting in noisy regions while quiet regions keep learning, so that one
    global early-stopping epoch suits both.

    The scale is only used in training. The point prediction is the mean of the
    predicted quantiles (:meth:`point_prediction`), as for quantile regression.

    Args:
        quantiles: Ascending quantile levels, or an integer ``Q`` for the ``Q``
            equally spaced levels ``(i - 1/2) / Q``. The paper uses 999 levels from
            0.001 to 0.999.
        scale_penalty: :math:`\lambda \ge 0`. The authors' code tunes
            ``regularizer = 1 - lambda * sqrt(pi)`` instead; their tuned values span
            about 0.01 to 0.7, i.e. :math:`\lambda` from about 0.17 to 0.56.
        scale_offset: Added to the raw scale output before
            :math:`\sigma_\ell = |a(x) + b_0| + \epsilon`, so that a head
            initialised near zero starts at :math:`\sigma_\ell \approx b_0` (the
            paper starts at 0.5, in standardised target units).
        min_scale: :math:`\epsilon`, the floor of :math:`\sigma_\ell`.
        reduction: ``'mean'``, ``'sum'`` or ``'none'`` (per sample and target, ``[B, D]``).

    Shapes:
        ``y_pred`` is ``[B, Q + 1]`` for one target or ``[B, Q + 1, D]``: the first
        ``Q`` entries along dim 1 are the quantiles, the last one is the raw scale.
        ``target`` is ``[B]`` or ``[B, D]``. With
        :func:`~torchregress.models.fit_tabular` give the model ``Q + 1`` outputs per
        target; the ``"location_scale"`` output layout is picked automatically.

    Example:
        >>> loss_fn = AdaptiveQuantileLoss(quantiles=3, scale_penalty=0.4)
        >>> y_pred = torch.tensor([[-1.0, 0.0, 1.0, 0.0]])  # 3 quantiles + raw scale
        >>> loss_fn(y_pred, torch.tensor([0.2]))
        tensor(0.2923)
        >>> loss_fn.point_prediction(y_pred)
        tensor([[0.]])

    Reference:
        Rudenko et al. (2026), arXiv:2610.13909.
    """

    def __init__(
        self,
        quantiles: Union[int, List[float], torch.Tensor] = 99,
        scale_penalty: float = 0.4,
        scale_offset: float = 0.5,
        min_scale: float = 1e-5,
        reduction: str = "mean",
    ) -> None:
        super().__init__(reduction=reduction)
        if isinstance(quantiles, int):
            if quantiles < 1:
                raise ValueError("quantiles must be a positive integer or a list of levels")
            levels = (torch.arange(quantiles, dtype=torch.float32) + 0.5) / quantiles
        else:
            levels = torch.as_tensor(quantiles, dtype=torch.float32).reshape(-1)
        if levels.numel() > 1 and not bool(torch.all(levels[1:] > levels[:-1])):
            raise ValueError(f"quantiles must be ascending, got {levels.tolist()}")
        self.register_buffer("quantiles", validate_quantile(levels))
        self.num_quantiles = int(levels.numel())
        if not math.isfinite(scale_penalty) or scale_penalty < 0:
            raise ValueError("scale_penalty must be a finite nonnegative number")
        if not math.isfinite(min_scale) or min_scale <= 0:
            raise ValueError("min_scale must be positive")
        self.scale_penalty = float(scale_penalty)
        self.scale_offset = float(scale_offset)
        self.min_scale = float(min_scale)

    def _split3(self, y_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.num_quantiles + 1
        if y_pred.dim() == 2:
            y_pred = y_pred.unsqueeze(-1)
        if y_pred.dim() != 3 or y_pred.shape[1] != k:
            raise ValueError(
                f"y_pred must be [batch, {k}] or [batch, {k}, targets] "
                f"({self.num_quantiles} quantiles + 1 scale), got {list(y_pred.shape)}"
            )
        return y_pred[:, :-1], y_pred[:, -1]

    def smoothing_scale(self, y_pred: torch.Tensor) -> torch.Tensor:
        r"""Smoothing scale :math:`\sigma_\ell`, shape ``[B, D]``."""
        _, raw = self._split3(y_pred)
        return (raw + self.scale_offset).abs() + self.min_scale

    def point_prediction(self, y_pred: torch.Tensor) -> torch.Tensor:
        """Mean of the predicted quantiles, shape ``[B, D]``."""
        q, _ = self._split3(y_pred)
        return q.mean(dim=1)

    def forward(
        self,
        y_pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Per-sample AdaQR loss; see the class docstring."""
        q, raw = self._split3(y_pred)
        if target.dim() == 1:
            target = target.unsqueeze(1)
        if target.dim() != 2 or target.shape[0] != q.shape[0] or target.shape[1] != q.shape[2]:
            raise ValueError(
                f"target shape {list(target.shape)} does not match {q.shape[2]} targets "
                f"for batch {q.shape[0]}"
            )
        if mask is not None and mask.dim() == 1:
            mask = mask.unsqueeze(1)
        if weights is not None and weights.dim() == 1:
            weights = weights.unsqueeze(1)
        target = target.to(q.dtype)
        if mask is not None:
            # Masked labels may be NaN; replace them so no NaN reaches the gradient.
            target = torch.where(mask.to(torch.bool).expand_as(target), target, q.detach()[:, 0])
        sigma = ((raw + self.scale_offset).abs() + self.min_scale).unsqueeze(1)  # [B, 1, D]
        y = target.unsqueeze(1)
        tau = cast(torch.Tensor, self.quantiles).to(q).reshape(1, -1, 1)
        err = q - y
        z = err / sigma
        smoothed_abs = err * torch.erf(z / math.sqrt(2.0)) + sigma * math.sqrt(
            2.0 / math.pi
        ) * torch.exp(-0.5 * z.square())
        per_level = smoothed_abs - (2.0 * tau - 1.0) * err
        loss = per_level.mean(dim=1) + (self.scale_penalty - 1.0 / math.sqrt(math.pi)) * (
            sigma.squeeze(1)
        )
        return self._reduce(loss, mask, weights)


def quantile_loss(
    y_pred: torch.Tensor,
    target: torch.Tensor,
    quantile: float = 0.5,
    mask: Optional[torch.Tensor] = None,
    weights: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Functional wrapper for :class:`QuantileLoss` (pinball / quantile loss).

    Equivalent to ``QuantileLoss(quantile=quantile, reduction=reduction)``
    followed by a ``forward`` call.  ``quantile=0.5`` recovers MAE.

    Args:
        y_pred: Predicted values.
        target: Ground truth.
        quantile: Asymmetric loss level in (0, 1).  ``0.5`` = median.
        mask: Optional boolean mask of valid entries.
        weights: Optional per-element weights.
        reduction: ``'mean'`` | ``'sum'`` | ``'none'``.

    Returns:
        Quantile (pinball) loss value.
    """
    return QuantileLoss(quantile=quantile, reduction=reduction)(
        y_pred, target, mask=mask, weights=weights
    )
