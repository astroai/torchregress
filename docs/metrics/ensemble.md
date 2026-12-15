# Ensemble Metrics

> ← [OOD Metrics](ood.md) | [Decision Metrics](decision.md) →

Ensemble metrics evaluate predictive performance and decompose predictive uncertainty across multiple model predictions.

An ensemble is a finite sample from an epistemic distribution over models. Writing member means $\mu_m(x)$ and (optional) member variances $\sigma_m^2(x)$ for $m=1,\dots,M$, the two useful summaries are the ensemble mean and the total predictive variance. The **law of total variance** gives the decomposition used throughout the library:

$$
\underbrace{\operatorname{Var}\big(y \mid x\big)}_{\text{total}}
= \underbrace{\frac{1}{M}\sum_{m=1}^{M}\sigma_m^2(x)}_{\text{aleatoric}}
+ \underbrace{\frac{1}{M}\sum_{m=1}^{M}\big(\mu_m(x)-\bar{\mu}(x)\big)^2}_{\text{epistemic}},
\qquad \bar{\mu}(x)=\frac{1}{M}\sum_m \mu_m(x).
$$

The first term is irreducible noise the members agree on; the second is model disagreement. With point-only members the aleatoric term is unavailable and only the disagreement (epistemic) part is identified — an important limitation, not a detail. → See [Uncertainty decomposition](../guide/uncertainty-decomposition.md) for the semantics and [Ensemble methods](../methods/ensemble/index.md) for training patterns.

---

## `ensemble_statistics`

Aggregates individual predictions from $M$ ensemble members $\{y^{(1)}, \dots, y^{(M)}\}$ to compute the ensemble mean and sample variance:

$$
\bar{y}_i = \frac{1}{M} \sum_{m=1}^M y_i^{(m)}
$$

$$
\text{Var}(y_i) = \frac{1}{M} \sum_{m=1}^M \left(y_i^{(m)} - \bar{y}_i\right)^2
$$

```python
import torch
from torchregress.metrics.ensemble import ensemble_statistics

predictions = torch.randn(5, 100)  # 5 ensemble members, 100 predictions each
mean, variance = ensemble_statistics(predictions)
```
See also: [ensemble_statistics](../api/metrics.md).

---

## `uncertainty_decomposition`

Decomposes total predictive uncertainty into **epistemic** (model disagreement) and **aleatoric** (data noise) uncertainty using the Law of Total Variance.

For ensemble members predicting means $\mu_m(x)$ and aleatoric variances $\sigma_m^2(x)$, the decomposition is:

- **Ensemble mean**:

    $$\bar{\mu}(x) = \frac{1}{M} \sum_{m=1}^M \mu_m(x)$$

- **Epistemic uncertainty** (variance of predicted means):

    $$\sigma^2_{\text{epistemic}}(x) = \frac{1}{M} \sum_{m=1}^M (\mu_m(x) - \bar{\mu}(x))^2$$

- **Aleatoric uncertainty** (mean of predicted variances):

    $$\sigma^2_{\text{aleatoric}}(x) = \frac{1}{M} \sum_{m=1}^M \sigma_m^2(x)$$

- **Total uncertainty**:

    $$\sigma^2_{\text{total}}(x) = \sigma^2_{\text{epistemic}}(x) + \sigma^2_{\text{aleatoric}}(x)$$

```python
from torchregress.metrics.ensemble import uncertainty_decomposition

# means: [M, N], variances: [M, N]
uncertainty = uncertainty_decomposition(means, variances)
```
See also: [uncertainty_decomposition](../api/metrics.md).

---

## `gaussian_nll_ensemble`

Computes the Gaussian negative log-likelihood of the targets under the ensembled predictive distribution:

$$
\mathcal{L}(y_i) = \frac{1}{2} \log(2\pi \sigma^2_{\text{total}, i}) + \frac{(y_i - \bar{\mu}_i)^2}{2\sigma^2_{\text{total}, i}}
$$

where $\bar{\mu}_i$ is the ensemble mean and $\sigma^2_{\text{total}, i}$ is the total uncertainty.

```python
from torchregress.metrics.ensemble import gaussian_nll_ensemble

nll = gaussian_nll_ensemble(means, variances, y_true)
```
See also: [gaussian_nll_ensemble](../api/metrics.md).

!!! info "Variance floor (`min_variance`)"
    `gaussian_nll_ensemble`, `GaussianNLLEnsemble`, `ensemble_interval_bounds`,
    `ensemble_interval_metrics` and `EnsembleIntervalMetrics` bound
    $\sigma^2_{\text{total}}$ below by `min_variance`. The default `None` uses
    the dtype's smallest normal number (`torch.finfo(dtype).tiny`), which only
    prevents division by zero, so targets on tiny physical scales (for
    example redshifts with $\sigma \sim 10^{-4}$) are scored exactly. Before
    0.3 the floor was an absolute $10^{-6}$, which inflated such variances
    100-fold. Pass `min_variance=1e-6` to restore that behaviour.

---

## `ensemble_interval_bounds`

Computes symmetric Gaussian prediction intervals at significance level $\alpha$:

$$
L_i = \bar{\mu}_i - z_{1 - \alpha/2} \cdot \sigma_{\text{total}, i}
$$

$$
U_i = \bar{\mu}_i + z_{1 - \alpha/2} \cdot \sigma_{\text{total}, i}
$$

where $z_{p} = \Phi^{-1}(p)$ is the standard normal quantile.

```python
from torchregress.metrics.ensemble import ensemble_interval_bounds

lower, upper = ensemble_interval_bounds(means, variances, alpha=0.1)
```
See also: [ensemble_interval_bounds](../api/metrics.md).

---

## `ensemble_interval_metrics`

Computes the ensembled PICP (empirical coverage) and Winkler interval score for the generated prediction intervals.

```python
from torchregress.metrics.ensemble import ensemble_interval_metrics

metrics = ensemble_interval_metrics(means, variances, y_true, alpha=0.1)
```
See also: [ensemble_interval_metrics](../api/metrics.md).

---

## Limitations

1. **Gaussian approximation**: `gaussian_nll_ensemble` and `ensemble_interval_bounds` assume the ensemble predictive distribution is Gaussian. For multi-modal ensembles (MDN heads, flow-based members), this approximation can be poor — use sample-based methods instead.
2. **Member independence assumed**: `uncertainty_decomposition` treats ensemble members as independent draws from the posterior. Correlated members (e.g., same initialization, shared data) produce underestimated epistemic uncertainty.
3. **Minimum ensemble size**: With $M < 5$ members, variance estimates are noisy and epistemic uncertainty is unreliable. For reliable decomposition, use $M \ge 5$ with diverse initializations.
4. **Not a calibration check**: The decomposition separates epistemic from aleatoric variance but does not guarantee either component is well-calibrated. Validate calibration separately with [Calibration metrics](calibration.md).

## Recommendations

- **Standard ensemble size**: Use $M = 5$ for a good cost-accuracy tradeoff. Increase to $M = 10$ if epistemic uncertainty is mission-critical.
- **Ensure diversity**: Random initialization + different data order (shuffle seed per member) is the minimum. For stronger diversity, use different architectures or [BatchEnsemble](../methods/ensemble/index.md).
- **[uncertainty_decomposition](../api/metrics.md)** for heteroscedastic ensembles that output per-member $\mu_m$ and $\sigma_m^2$.
- **[ensemble_statistics](../api/metrics.md)** for ensembles that output only point predictions $\hat{y}_m$.
- **Compare with conformal**: Ensemble intervals are Gaussian approximations. For distribution-free coverage guarantees, wrap with [Conformal prediction](../methods/conformal/index.md).

## Next steps

- [Uncertainty decomposition](../guide/uncertainty-decomposition.md) — semantics and contracts for epistemic vs aleatoric uncertainty
- [Ensemble methods](../methods/ensemble/index.md) — Deep Ensembles, BatchEnsemble, and SWAG training patterns
- [Calibration metrics](calibration.md) — verify that ensemble uncertainty is well-calibrated
- [Decision metrics](decision.md) — risk-coverage evaluation of ensemble-based selective prediction

---

## References

| # | Reference |
|:-:|:----------|
| 1 | B. Lakshminarayanan, A. Pritzel, C. Blundell. ["Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles."](https://arxiv.org/abs/1612.01474) *NeurIPS*, **2017**. |
| 2 | F.K. Gustafsson, M. Danelljan, T.B. Schön. ["Evaluating Scalable Bayesian Deep Learning Methods for Robust Computer Vision."](https://arxiv.org/abs/1906.01620) *CVPR Workshops*, **2020**. |
