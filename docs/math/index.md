---
icon: lucide/sigma
---

# Math

The definitions behind the losses, scores and methods, in one notation: the
formula, the property that justifies it, the conditions it needs and the paper
it comes from. Every class and function has its own formula in the
[API reference](../api/index.md).

| Page | What it covers |
|:--|:--|
| [Likelihood losses](likelihood.md) | Gaussian (diagonal, full, low-rank), Student-t, mixtures, flows, counts, histograms, flow matching |
| [Scoring rules](scores.md) | Log score, CRPS and its closed forms, energy, variogram, Dawid-Sebastiani, interval score |
| [Calibration and coverage](checks.md) | PIT, calibration errors, coverage by group and by \(x\), levels and correlations of a vector, selective prediction, point scores, error bars |
| [Quantiles and expectiles](quantiles.md) | Pinball and expectile losses, what they estimate |
| [Robust estimation](robust.md) | M-estimators, influence functions, IRLS |
| [Special targets](special.md) | Censored, truncated, ordinal and imbalanced targets |
| [Measurement errors](noise.md) | Errors in the targets and in the inputs, shared nuisances, inversion |
| [Uncertainty](uncertainty.md) | Aleatoric and epistemic parts, ensembles, posteriors over the weights, stacking |
| [Conformal prediction](conformal.md) | The split conformal quantile and its guarantee, CQR, level sets, groups, weights, CV+ |
| [Recalibration and shift](calibration.md) | Variance scaling, PIT maps, isotonic regression, density ratios, label shift |
| [Joint prediction](joint.md) | Conditionals, copulas, a Gaussian process for few rows, conformal regions, latent calibration |
| [Inference](inference.md) | Prediction-powered estimates, effects, likelihood ratios, Neyman sets, simulators |

## Notation

| Symbol | Meaning |
|:--|:--|
| \(x \in \R^p\) | inputs (features) of one row |
| \(y \in \R^d\) | target of one row; \(d = 1\) unless stated |
| \((x_i, y_i)_{i=1}^n\) | training, calibration or test rows |
| \(F(\cdot \given x)\), \(f(\cdot \given x)\) | predictive CDF and density for the row with inputs \(x\) |
| \(\mu, \sigma^2\) | predictive mean and variance; \(\Sigma\) the covariance when \(d > 1\) |
| \(z = (y - \mu)/\sigma\) | standardised residual |
| \(r = y - \yhat\) | residual of a point prediction \(\yhat\) |
| \(q_\tau = F^{-1}(\tau)\) | predictive \(\tau\)-quantile, \(\tau \in (0, 1)\) |
| \(\alpha\) | miscoverage: a \(1 - \alpha\) interval should contain \(y\) with probability \(1 - \alpha\) |
| \(\Phi, \varphi\) | standard normal CDF and density |
| \(\1\{A\}\) | 1 if \(A\) holds, else 0 |
| \(S(F, y)\) | a scoring rule: the penalty for forecasting \(F\) when \(y\) happens; lower is better |
| \(m_i \in \{0, 1\}\), \(w_i \ge 0\) | mask (1 = observed) and weight of a row or entry |
| \(M\) | number of ensemble members; \(S\) number of samples |
| \(\theta\) | network parameters |

## Masks, weights and reductions

Every loss returns its per-element value \(\ell_i\) and reduces it the same
way. With mask \(m_i\) and weights \(w_i\) (both default to 1):

<a id="eq-reduction"></a>

$$
\text{mean} = \frac{\sum_i m_i\, w_i\, \ell_i}{\sum_i m_i\, w_i},
\qquad
\text{sum} = \sum_i m_i\, w_i\, \ell_i,
\qquad
\text{none} = (m_i\, w_i\, \ell_i)_i .
\tag{N1}
$$

A masked entry contributes exactly zero, even when \(y_i\) is NaN. Where nothing counts, the mean
of a loss is 0, without a gradient, and that of a metric is NaN. A mask or weight of shape
`[n]` applies to the whole row of an `[n, d]` target. A Gaussian or a mixture over several
targets scores a partly observed row by the marginal of its observed entries
([J1](joint.md#eq-joint-conditional)).

## Shapes

| Object | Shape |
|:--|:--|
| inputs | `[n, p]` |
| targets | `[n]` or `[n, d]` |
| Gaussian head | `[n, 2d]`: means, then spreads \(s\) ([L2](likelihood.md#eq-gaussian-nll)) |
| quantile head | `[n, Q]`, or `[n, d, Q]`: the \(Q\) levels on the last axis |
| draws, `dist.sample((S,))` | `[S, n]` or `[S, n, d]`: the draws first |
| interval bounds | two tensors shaped like the target |

## Conventions

- Logarithms are natural.
- Predicted variances are floored at `min_variance` before use.
- A score is negatively oriented: the smaller, the better.
- "Proper" means: if the truth is \(G\), forecasting \(G\) minimises the
  expected score. "Strictly proper" means only \(G\) does
  ([Gneiting and Raftery 2007](https://doi.org/10.1198/016214506000001437)).
