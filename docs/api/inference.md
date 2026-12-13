# Inference API

Complete reference for `torchregress.inference`. This package implements
**Prediction-Powered Inference (PPI)** — confidence-interval estimators that
combine a small trusted-labeled set with a large model-predicted unlabeled set
to improve statistical efficiency while preserving frequentist coverage —,
**likelihood-ratio posterior reweighting** utilities for neural ratio
estimation (NRE), contrastive ratio models and grid likelihood scans,
**marginal ratio estimation** with posteriors from learned ratios, and
**maximum-likelihood estimates with profile-likelihood intervals** for any
score function, and **Neyman confidence sets** with learned,
parameter-dependent critical values (LF2I).

For background, see [PPI + conformal](../guide/method-selection.md) and the
[inference example](../examples/index.md).

---

## Configuration

| Symbol | Description |
|:-------|:------------|
| `PPIConfig` | Frozen dataclass with `alpha` (target error rate), `method` (always `"bootstrap"`), `n_boot` (default `2000`), `seed`. Bootstrap means use O(N) memory (chunked); for samples above 100,000 points the bootstrap mean of that component is drawn from its CLT approximation `N(mean, var/N)`. All PPI functions keep the floating dtype of their inputs (float64 stays float64). |

---

## Mean CI (rectified)

| Symbol | Description |
|:-------|:------------|
| `ppi_mean_ci(y_labeled, pred_labeled, pred_unlabeled, *, config=None)` | PPI CI for a population mean. Estimator: `E[Y] ≈ mean(pred_unlabeled) + mean(y_labeled − pred_labeled)`. Returns `{"estimate", "se", "ci_lower", "ci_upper", "alpha", "n_labeled", "n_unlabeled", "bootstrap_samples"}`. |
| `ppi_pp_mean_ci` | `(y_labeled, pred_labeled, pred_unlabeled, *, lambdas=None, cross_fits=0, alpha=0.05)` — PPI++ confidence interval for a population mean: selects the power-tuning parameter λ minimizing first-order PPI variance (optionally cross-fitted). |

**Reference:** Angelopoulos, Bates, Fannjiang, Jordan, Zrnic,
"Prediction-Powered Inference" (Science 2023).

```python
from torchregress.inference import ppi_mean_ci, PPIConfig

cfg = PPIConfig(alpha=0.1, n_boot=2000, seed=42)
res = ppi_mean_ci(y_labeled, pred_labeled, pred_unlabeled, config=cfg)
# res["estimate"], res["ci_lower"], res["ci_upper"]
```

---

## Linearly-calibrated mean CI

| Symbol | Description |
|:-------|:------------|
| `ppi_calibrated_mean_ci` | `(y_labeled, pred_labeled, pred_unlabeled, *, config=None)` — Like `ppi_mean_ci`, but fits an affine map `m⋆(x) = â + b̂ m(x)` by OLS on labeled pairs, then refits `(â, b̂)` on every bootstrap resample. Returns the same dict as `ppi_mean_ci` but with `method="ppi_calibrated_mean_ci"`. |

**Reference:** van der Laan and van der Laan, "Calibeating Prediction-Powered Inference" ([arXiv:2604.21260](https://arxiv.org/abs/2604.21260), 2026).

```python
from torchregress.inference import ppi_calibrated_mean_ci
res = ppi_calibrated_mean_ci(y_labeled, pred_labeled, pred_unlabeled,
                              config=PPIConfig(alpha=0.1, n_boot=2000, seed=42))
```

---

## Quantile CI

| Symbol | Description |
|:-------|:------------|
| `ppi_quantile_ci` | `(y_labeled, pred_labeled, pred_unlabeled, *, q, config=None)` — PPI CI for a target quantile (Angelopoulos et al., 2023). Inverts the rectified CDF `F(θ) = mean_u 1{f_u ≤ θ} + mean_l(1{y ≤ θ} − 1{f_l ≤ θ})`: estimate `inf{θ : F(θ) ≥ q}`, CI `{θ : |F(θ) − q| ≤ z·sqrt(F_u(1−F_u)/N + Var_l(rectifier)/n)}` on a grid of observed values. Analytic (CLT) interval: `n_boot`/`seed` are unused, `bootstrap_samples` is 0 and `se` is the normal-equivalent half-width. |

---

## OLS coefficient CI

| Symbol | Description |
|:-------|:------------|
| `ppi_ols_ci` | `(x_labeled, y_labeled, x_unlabeled, pred_labeled, pred_unlabeled, *, add_intercept=True, config=None)` — PPI CI for linear-regression coefficients. `β̂ = β̂_unlabeled + β̂_(labeled residual)`. Bootstrap refits both regressions. Returns `{"coef", "se", "ci_lower", "ci_upper", "alpha", "n_labeled", "n_unlabeled", "bootstrap_samples"}`. Default `n_boot=1000`. |

---

## Diagnostics

| Symbol | Description |
|:-------|:------------|
| `ppi_diagnostics` | `(y_labeled, pred_labeled, pred_unlabeled)` — Returns `{"n_labeled", "n_unlabeled", "prediction_label_correlation", "residual_rmse_labeled", "residual_mean_labeled", "prediction_mean_shift_unlabeled_vs_labeled", "prediction_range_overlap_ratio"}`. Use to assess PPI validity before trusting a CI. |

---

## Estimating equations with block resampling

Prediction-powered inference for any parameter defined by a moment condition
$\mathbb{E}[\psi(\theta; Z)] = 0$ with $Q \ge P$ components (means, quantiles,
regression, GMM systems, physical models), for rows that are dependent within blocks
(spatial cells, exposures, fields). The power-tuned PPI score is

$$
\hat U_\lambda(\theta) = \lambda\,\frac{\sum_{j\in\mathcal U} a_j\,m_j(\theta)}{\sum_{j\in\mathcal U} a_j}
+ \frac{\sum_{i\in\mathcal G} b_i\,[\psi_i(\theta) - \lambda\,m_i(\theta)]}{\sum_{i\in\mathcal G} b_i},
$$

where $\psi_i$ is the score on gold row $i$ with its true label, $m_i$ the same score
with the label replaced by its out-of-fold prediction, and $a, b$ Hájek weights.
$\lambda=0$ is gold only, $\lambda=1$ classical PPI, `lam="auto"` the PPI++ choice.
Gold and unlabeled rows that share a block label are one resampling unit. A
hypothesis $\theta_0$ (nuisance coordinates profiled) is tested with the score
statistic $T = \hat U^\top M \hat U$, $M$ the nuisance-projected inverse of the block
covariance, against $\chi^2_{Q-P_N}$ or a studentized block bootstrap computed exactly
from block totals (no re-evaluation of $\psi$). Regions are the grid points with
$p > \alpha$; they do not need a well-identified point estimate.

| Symbol | Description |
|:-------|:------------|
| `EstimatingEquationPPI(score, labeled, labeled_pred, unlabeled_pred, *, labeled_weights=None, unlabeled_weights=None, labeled_blocks=None, unlabeled_blocks=None, lam="auto" | "auto_diag" | float | Tensor[Q], chunk_size=65536)` | `score(theta, batch) -> [rows, Q]`, applied to true and predicted batches (a Tensor or a mapping of row-aligned Tensors). Methods: `fit(theta0, *, method="solve" \| "one_step", fixed=None)` returns a `PPIEstimate`; `test(theta, *, lam, nuisance=None, critical="block_bootstrap" \| "chi2", alpha, n_boot, seed)` returns `(statistic, critical, pvalue, theta_profiled)`; `region(estimate, grid, *, interest, alpha=0.05, critical="block_bootstrap", n_boot=999, seed=0)` returns a `PPIRegion`. |
| `PPIEstimate` | `theta`, Godambe sandwich `cov` and `se` (diagnostics), `cov_gold` (same at `lam=0`), `variance_ratio`, `lam`, `statistic` (Hansen J when over-identified), `converged`, `n_iter`, `n_blocks`, `method`. |
| `PPIRegion` | `grid`, `interest`, `statistic`, `critical`, `pvalue`, `contains`, profiled `theta`, `dof`, `alpha`, `critical_method`, `lam`. |
| `block_folds(blocks, n_folds, *, seed=0, weights=None)` | Fold index per row with whole blocks kept together, balanced by size. |
| `cross_fit_predict(fit, predict, x_labeled, y_labeled, x_unlabeled, folds)` | Out-of-fold gold predictions and fold-averaged unlabeled predictions (cross-prediction). |

`lam="auto_diag"` tunes one PPI++ weight per score component, exactly over
$[0,1]^Q$ (the objective is quadratic in $\lambda$): the optimal diagonal control
variate when components are predicted with unequal quality, such as histogram bins.

`method="one_step"` takes one Gauss-Newton step on the full PPI score from `theta0`:
the one-step estimator that corrects a first guess (a published value, or a
prediction-only fit) with the gold labels.

**References:** Angelopoulos et al., "Prediction-Powered Inference" (Science 2023);
Angelopoulos, Duchi & Zrnic, "PPI++" (arXiv 2311.01453); Zrnic & Candès,
"Cross-prediction-powered inference" (PNAS 2024); Stock & Wright, "GMM with weak
identification" (Econometrica 2000); Cameron, Gelbach & Miller, "Bootstrap-based
improvements for inference with clustered errors" (REStat 2008).

```python
import torch
from torchregress.inference import EstimatingEquationPPI

def score(theta, z):          # two population means
    return z - theta

g = torch.Generator().manual_seed(0)
blocks_g = torch.arange(40).repeat_interleave(10)
blocks_u = torch.arange(40).repeat_interleave(200)
effect = 0.5 * torch.randn(40, 2, generator=g, dtype=torch.float64)
y = effect[blocks_g] + torch.randn(400, 2, generator=g, dtype=torch.float64)
f = y + 0.5 * torch.randn(400, 2, generator=g, dtype=torch.float64)
fu = effect[blocks_u] + 1.1 * torch.randn(8000, 2, generator=g, dtype=torch.float64)

ee = EstimatingEquationPPI(score, y, f, fu,
                           labeled_blocks=blocks_g, unlabeled_blocks=blocks_u)
est = ee.fit(torch.zeros(2))
grid = torch.cartesian_prod(torch.linspace(-0.6, 0.6, 21, dtype=torch.float64),
                            torch.linspace(-0.6, 0.6, 21, dtype=torch.float64))
region = ee.region(est, grid, interest=[0, 1], alpha=0.05, n_boot=499)
inside = region.grid[region.contains]
```

---

## Population distributions (`DistributionPPI`)

Population functionals $\theta = \mathbb E_T[h(Y)]$ of a scalar label over a target
population: histogram masses, CDF values, linear-spline coefficients, a mean, or a
kernel integral $\int K(y)\,p(y)\,dy$. The score is $h(y) - \theta$ on
`EstimatingEquationPPI`, with per-row predictions $m(x) = \mathbb E_q[h(Y)\mid x]$ from a
predictive distribution. The gold weights carry the design:

- probability sample of the target with inclusion probabilities $\pi_i$: weights
  $a_i/\pi_i$ give the generalised-regression (GREG) estimator;
- covariate shift: weights $a_i\,r(x_i)$, $r = p_T/p_G$, give the doubly robust
  (AIPW) estimator; `cross_fit_density_ratio` estimates $r$ out of fold.

For a partition-of-unity basis the implied last coordinate is dropped from the free
parameters (the score covariance would be singular) and restored in the result.

| Symbol | Description |
|:-------|:------------|
| `DistributionPPI(features, labels, labeled_pred, unlabeled_pred, *, labeled_weights=None, unlabeled_weights=None, labeled_blocks=None, unlabeled_blocks=None, lam="auto_diag", sum_to_one=None, atol=1e-6)` | `features`: a basis from `torchregress.utils` (`HistogramBasis`, `CDFBasis`, `LinearSplineBasis`), a callable `y -> [..., Q]`, or `None` for precomputed features. `fit()` returns a `DistributionEstimate`; `region(estimate, grid, *, interest, ...)` inverts the score test. Labels or predictions outside a sum-to-one basis raise. |
| `DistributionEstimate` | `theta [Q]`, `cov [Q, Q]`, `se`, `variance_ratio`, `gold_support` (gold rows with a non-zero feature, per coordinate: a near-empty bin has an untrustworthy `se`), `ppi`; `constrained("simplex" \| "monotone", metric="mahalanobis" \| "euclidean")` projects exactly onto the simplex or monotone CDFs as a point summary. |
| `grid_expectation(prob, grid, features)` | `E_q[h(Y)]` per row from gridded predictive masses `[N, G]`. |
| `cross_fit_density_ratio(x_gold, x_target, gold_folds, target_folds, *, target_weights=None, gold_weights=None, l2=0.0)` | Out-of-fold $p_T(x)/p_G(x)$ at gold rows from a weighted logistic classifier (Newton); raises on separable samples instead of returning unbounded weights. |

**References:** Särndal, Swensson & Wretman, *Model Assisted Survey Sampling* (1992);
Robins, Rotnitzky & Zhao, JASA 89, 846 (1994); Bickel, Brückner & Scheffer, JMLR 10
(2009).

### Gold labels selected on the label (`experimental.ppi_selection`, research track)

When the chance that a row gets a gold label depends on the label itself (a flux-limited
spectroscopic follow-up, a supernova sample that keeps the bright events), covariate
weights $r(x)$ leave a bias that no predictor removes: the gold rows are missing not at
random. If a model of the labelling probability $\pi(x, y)$ is available (a survey
completeness function, or a `torchregress.experimental.latent` selection head fitted with several
sources), the gold weights $b_i = a_i/\pi(x_i, y_i)$ restore the estimator. They depend on
$y$, which is allowed: PPI only needs the predictor to be free of the gold labels.

If $\pi$ is only trusted up to a factor, the marginal sensitivity model (Tan 2006) keeps
the true odds of labelling within $[1/\Gamma, \Gamma]$ of a nominal $\pi_0$. For a linear
score the extreme Hájek estimates over that box are exact (a sort and a scan, Zhao, Small
& Bhattacharya 2019), and a percentile block bootstrap of the two extremes gives a band
that covers the target whenever the true weights lie in the box.

| Symbol | Description |
|:-------|:------------|
| `selection_gold_weights(selection_probability, analysis_weights=None, *, min_probability=None)` | $b_i = a_i/\pi_i$, with $\pi_i \in (0, 1]$; `min_probability` floors $\pi$ (state it, it trades bias for variance). |
| `latent_selection_probability(head, labels, context=None)` | $\pi(x_i, y_i)$ at the observed gold labels from a fitted `SelectionHead` (`LogisticSelection`, `KnownSelection`, ...), detached, `float64`. |
| `gold_weight_box(nominal_probability, gamma, analysis_weights=None)` | `(lower, upper)` gold weights for odds within a factor $\Gamma \ge 1$ of $\pi_0$; $\Gamma = 1$ returns $a/\pi_0$ twice. |
| `hajek_bounds(residuals, lower, upper)` | Sharp min and max of $\sum_i w_i r_i / \sum_i w_i$ over the box, per column of `residuals [N]` or `[N, Q]`. |
| `ppi_selection_bounds(ppi, estimate, weight_box, *, alpha=0.05, n_boot=999, seed=0)` | Bounds on every coordinate of a fitted `DistributionPPI` (its $\lambda$ held fixed) and a block-bootstrap band; returns `SelectionSensitivity`. The implied last coordinate of a sum-to-one basis is bounded on its own. |
| `SelectionSensitivity` | `estimate`, `lower`, `upper`, `ci_lower`, `ci_upper` `[Q]`; `lam`; `effective_gold_size` (Kish, nominal weights); `alpha`; `n_boot`; `n_degenerate` (resamples with no gold weight). |

When the gold rows are part of the unlabelled sample (a survey's own follow-up), give
each row one block shared by its gold and unlabelled terms
(`labeled_blocks=rows[gold]`, `unlabeled_blocks=rows`), so that the variance and the
power-tuned $\lambda$ account for the overlap. With separate blocks, $\lambda$ is tuned
as if the two samples were independent. In the harness `ppi_selection` runs it then fell
below 1, let part of the raw gold labels' selection bias back in, and 90 % intervals
covered 83 % of repeats.

A non-linear estimating equation takes the weights directly through
`EstimatingEquationPPI(labeled_weights=...)`; sharp bounds are only implemented for the
linear scores of `DistributionPPI`. A $y$-dependent $\pi$ is not identified from one
labelled source without an anchor (a known completeness model, or several sources with
different selections); see [Latent-label regression](../methods/latent_label.md).

**References:** Tan, JASA 101, 1619 (2006); Zhao, Small & Bhattacharya, JRSS-B 81, 735
(2019); Little & Rubin, *Statistical Analysis with Missing Data*, 3rd ed. (2019).

---

## Orthogonal (double/debiased ML) inference

Cross-fitted estimation of a low-dimensional target `theta` in the partially linear
model `y = theta x + eta(z) + eps` (Chernozhukov et al., 2018); the nuisances
`E[y|z]` and `E[x|z]` are ridge regressions on a feature basis of `z`, fitted out of fold
on one shared split.

| Symbol | Description |
|:-------|:------------|
| `orthogonal_partially_linear(y, x, z, *, folds=5, ridge=1e-6, nuisance_degree=3, nuisance_features=None, confidence=0.95, seed=0)` | Returns an `OrthogonalEstimate` (`theta`, influence-function `sigma`, `ci_low`, `ci_high`, `n`, `folds`, `nuisance_r2_x`, `nuisance_r2_y`, `cross_fitted`). `ridge` is a float penalty (default `1e-6`, a jitter for the polynomial basis) or `"gcv"` / `"loo"`: the penalty is then chosen per nuisance and training fold by generalized cross-validation or exact leave-one-out error (closed form from one SVD, unpenalised intercept). `nuisance_features` maps `z` to a custom basis. |
| `random_fourier_features(z, *, n_features=256, bandwidth="median", standardize=True, polynomial_degree=3, seed=0)` | Random Fourier features of a Gaussian kernel (Rahimi and Recht, 2007) for `nuisance_features`. `bandwidth="median"` is the median pairwise distance of the standardised `z` on a seeded subsample; a float fixes it. `polynomial_degree` appends per-covariate powers of the standardised `z` (`0` for the bare features). |
| `median_heuristic_bandwidth(z, *, n_subsample=1000, seed=0)` | The median-heuristic kernel bandwidth used above. |
| `naive_linear_estimate(y, x)` | OLS slope ignoring `z`: the biased baseline. |

```python
from torchregress.inference import orthogonal_partially_linear, random_fourier_features

estimate = orthogonal_partially_linear(
    y, x, z,
    nuisance_features=lambda z: random_fourier_features(z, seed=0),
    ridge="gcv",
)
print(estimate.theta, estimate.ci_low, estimate.ci_high)
```

!!! tip "Choosing the nuisance basis"
    Monte Carlo over 200 replications, n = 500, 95% intervals (harness
    `orthogonal_inference` designs):

    | Design | Nuisance | Bias | Coverage | SE ratio |
    |:--|:--|--:|--:|--:|
    | CCDDHNR-2018 (p = 20, theta = 0.5) | RFF, unit bandwidth, `ridge=1e-2` (old recipe) | +0.008 | 0.785 | 0.65 |
    | | RFF, median bandwidth, `ridge="gcv"`, `polynomial_degree=1` | +0.004 | 0.955 | 1.02 |
    | | cubic polynomial (default basis) | +0.005 | 0.930 | 0.91 |
    | cubic (p = 5, theta = 1) | RFF, unit bandwidth, `ridge=1e-2` (old recipe) | +0.060 | 0.820 | 0.73 |
    | | RFF, median bandwidth, `ridge="gcv"`, `polynomial_degree=1` | +0.016 | 0.900 | 0.84 |
    | | the same with `polynomial_degree=3` (default) | -0.002 | 0.945 | 0.93 |
    | | cubic polynomial (default basis) | -0.001 | 0.945 | 0.92 |

    Random features alone cannot reproduce a cubic trend, which is why
    `polynomial_degree` defaults to 3 (cubic per-covariate terms). Across five
    designs (CCDDHNR-2018, linear, cubic, smooth interactions, 1-D periodic;
    300 replications) its 95% coverage stays within 0.90-0.95, whereas
    `polynomial_degree=1` falls to 0.78 on cubic confounding; on the smooth
    sigmoid nuisances of CCDDHNR degree 1 is slightly better (0.94 vs 0.92).
    The previous recipe (`W ~ N(0, 1/K)` on raw `z`, no polynomial part,
    `ridge=1e-2`) is `random_fourier_features(z, bandwidth=K**0.5,
    standardize=False, polynomial_degree=0)` with `ridge=1e-2`.

**Reference:** Chernozhukov, Chetverikov, Demirer, Duflo, Hansen, Newey, Robins,
"Double/debiased machine learning for treatment and structural parameters" (Econometrics
Journal, 2018).

---

## Quick example

```python
import torch
from torchregress.inference import ppi_mean_ci, ppi_quantile_ci, ppi_ols_ci, PPIConfig

# Toy data
y_l = torch.randn(40)
p_l = y_l + 0.1 * torch.randn(40)
p_u = torch.randn(2000) + 0.05    # model on unlabeled
x_l = torch.randn(40, 3)
x_u = torch.randn(2000, 3)

# Mean CI
cfg = PPIConfig(alpha=0.1, n_boot=2000, seed=42)
mean_ci = ppi_mean_ci(y_l, p_l, p_u, config=cfg)

# Quantile CI
q_ci = ppi_quantile_ci(y_l, p_l, p_u, q=0.9, config=cfg)

# OLS coefficient CI
ols_ci = ppi_ols_ci(x_l, y_l, x_u, p_l, p_u, add_intercept=True, config=cfg)
# ols_ci["coef"] -> list of length 4 (intercept + 3 coefs)
```

---

## wifi ensembles

→ **Guide:** [NRE: frequentist uncertainties](../losses/nre.md#frequentist-uncertainties-wifi-ensembles)

| Symbol | Description |
|:-------|:------------|
| `WifiRatioEnsemble(*, max_iter=100, tol=1e-12, rcond=1e-10)` | Benevedes & Thaler (2025). `fit(numerator_features, denominator_features)` fits $\log r = w_0 + \sum_i w_i f_i$ over frozen member outputs (`[N, M]`) by a convex symmetrised MLC loss (Newton), with sandwich covariance `covariance_`. `log_ratio(features)`, `log_ratio_std(features)`, `mixture_fraction(features)`; static `member_features(members, *inputs)` stacks member outputs. |
| `MixtureFractionEstimate` | Frozen dataclass returned by `mixture_fraction`: `fraction`, `std`, `std_statistical`, `std_ratio` (Gong–Samaniego term), `at_boundary`. |

## Likelihood-ratio posterior reweighting (`inference.ratio`)

For a ratio estimator $r(x,\theta) = p(x \mid \theta) / p_{\mathrm{ref}}(x)$ over a finite
candidate bank $\{\theta_k\}_{k=1}^{K}$ drawn from a proposal $q(\theta)$, the self-normalized
importance-sampling posterior is

$$p(\theta \mid x) \;\propto\; \frac{r(x,\theta)\,p(\theta)}{q(\theta)},
\qquad \log w_k = \log r(x,\theta_k) + \log p(\theta_k) - \log q(\theta_k).$$

| Symbol | Description |
|:-------|:------------|
| `posterior_log_weights(log_ratio, *, log_prior=None, log_reference=None, dim=-1)` | Normalize candidate log ratios into log posterior weights via `log_softmax(log_ratio + log_prior - log_reference)`. `log_prior` is the target prior, `log_reference` the proposal actually used for the candidates; when candidates are drawn from the prior the two cancel. |
| `effective_sample_size(log_weights, *, dim=-1)` | Kish ESS $1/\sum_k w_k^2 = \exp(-\operatorname{logsumexp}_k 2\log w_k)$, per bank, in $[1,K]$. Gate posterior summaries on a reasonable ESS (near 1 means one candidate dominates the bank). |
| `grid_log_posterior(log_scores, *, log_prior=None, log_reference=None, dim=-1)` | Same semantics for likelihood scans / parameter grids. A uniform grid proposal cancels; non-uniform or importance grids pass `log_reference` (including log cell volumes). Weights are posterior probabilities *within the supplied grid*. |
| `maximum_likelihood_estimate(scores, hypotheses, *, log_prior=None, dim=-1)` | Returns `(hypotheses[best_index], best_index)`. `log_prior` turns MLE into MAP; the MLE itself is invariant to the training/sampling prior. Ties break to the first index. |

```python
import torch
from torchregress.inference import (
    effective_sample_size,
    maximum_likelihood_estimate,
    posterior_log_weights,
)

# Candidates drawn from the prior: prior/reference corrections cancel.
theta = torch.linspace(-5.0, 5.0, 201)
log_ratio = -(0.7 - theta) ** 2 / 2          # estimated log r(x, theta)
log_w = posterior_log_weights(log_ratio)     # normalized log posterior weights
ess = effective_sample_size(log_w)           # 1 <= ess <= 201
posterior_mean = (log_w.exp() * theta).sum()
mle, index = maximum_likelihood_estimate(log_ratio[None, :], theta)
```

!!! warning "Finite candidate banks only"
    These utilities summarize a *finite supplied bank*. They do not correct for a truncated or
    poorly covering proposal; check the ESS and widen the bank/proposal if it is small. `-inf`
    log-ratios are rejected — encode hard exclusions with a large finite penalty.

## Marginal ratio estimation

→ **Guide:** [NRE: marginal ratio estimation](../losses/nre.md#marginal-ratio-estimation)

The posterior of chosen subsets ("marginals") $\vartheta = \theta_M$ of the parameters, one ratio
$r_M(\vartheta, x) = p(\vartheta \mid x)/p(\vartheta)$ per marginal, without learning the joint
(the marginal estimation of TMNRE, Miller et al. 2021; no truncation, no rounds). The nuisance
parameters are integrated out by the simulator, so a head's cost does not depend on their number.

| Symbol | Description |
|:-------|:------------|
| `MarginalRatioEstimator(n_params, marginals, observation_dim=None, *, embedding=None, embedding_dim=32, embedding_hidden=(64, 64), head_hidden=(64, 64), criterion="cnre", gamma=1.0, n_negatives=None)` | `nn.Module`: one embedding of `x` shared by every marginal and one `build_ratio_classifier` head per marginal, each trained by its own `NeuralRatioLoss` (CNRE, $\gamma = 1$ by default). Negatives are drawn inside the batch (`in_batch_negative_index`), $K$ = half the batch by default; every marginal is scored on the same pairs. Static helpers `univariate(dims)`, `pairs(dims)`, `jointly(dims)` build marginal lists. |
| `.fit(theta, x, *, max_epochs=200, patience=20, batch_size=256, lr=1e-3, weight_decay=0.0, val_fraction=0.1, standardize=True, seed=0)` | AdamW with early stopping on held-out rows (best checkpoint restored, eval mode); `theta` and `x` are standardised by default (the ratio is invariant). Returns `self`; the record is `training_result_`. |
| `.loss(theta, x, *, generator=None)` | Sum over marginals of the ratio losses on one batch, for custom training loops. |
| `.log_ratio(theta, x, marginal=None)` / `.candidate_log_ratio(theta, x, marginal=None)` | $\log r_M$ on matched rows `[N]`, or for `S` candidates per row (`[n, S, d]` or a shared `[S, d]` bank) `[n, S]`, embedding each `x` once. |
| `.posterior(x, prior_samples, marginal=None, prior_log_prob=None, *, n_proposals=4096, min_ess=100.0)` | `RatioPosterior` of one marginal. `prior_samples`: draws of the training prior, `[M, d]` for the marginal or `[M, P]` (its columns are taken), or a sampler `m -> [m, d]`. Also `torchregress.joint.as_joint(estimator, x, prior_samples=..., marginal=...)`. |
| `RatioPosterior(log_ratio, x, prior_samples, *, prior_log_prob=None, n_proposals=4096, min_ess=100.0)` | `JointPredictive` $p(\vartheta \mid x) = p(\vartheta)\,r(\vartheta, x)$ from any `log_ratio(theta [n, S, d], x [n, ...]) -> [n, S]` and prior draws. `sample(S)` `[n, S, d]` by importance resampling of the prior draws (warns when an ESS is below `min_ess`); `log_prob` (with `prior_log_prob`) $\log r + \log p - \log \hat Z$; `normalisation()` $\hat Z = \frac1M\sum_k r(\vartheta_k, x)$, 1 for an exact ratio (relative Monte Carlo error $\approx\sqrt{1/\mathrm{ESS} - 1/M}$); `effective_sample_size()`, `log_weights()` (from `posterior_log_weights`); `mean()` and `covariance()` are the weighted moments of the prior draws. `marginal(dims)` is draws-only. |

```python
import torch
from torchregress.inference import MarginalRatioEstimator

estimator = MarginalRatioEstimator(
    n_params=20,
    marginals=MarginalRatioEstimator.univariate([0, 1]) + MarginalRatioEstimator.pairs([0, 1]),
    observation_dim=4,
)
estimator.fit(theta, x)                       # theta [N, 20] prior draws, x [N, 4] simulations
with torch.no_grad():
    post = estimator.posterior(x_obs, torch.randn(16_384, 2), (0, 1))
    draws = post.sample(1000)                 # [n_obs, 1000, 2]
    z = post.normalisation()                  # ~1 per row for a well-trained ratio
```

## Maximum likelihood and profile intervals (`inference.likelihood`)

→ **Guide:** [Likelihood-ratio inference](../methods/likelihood_inference.md)

A *score function* is any callable `score(theta [M, P], x [M, ...]) -> [M]` equal to
$\log p(x \mid \theta)$ up to an additive function of $x$, evaluated row by row and twice
differentiable in $\theta$. All results are detached; `bounds` is a `[P, 2]` box.

| Symbol | Description |
|:-------|:------------|
| `maximize_score(score, x, bounds, *, n_candidates=256, n_starts=4, steps=50, init=None, tol=None, chunk_size=None, generator=None)` | Batched global maximization (the MLE). Scrambled Sobol candidates, topographical start selection (discrete local maxima over the $2P$ nearest candidates), projected saddle-free Newton ascent with exact Hessians and Armijo backtracking. `init` `[N, P]` adds a start per row. Returns `ScoreMaximum(theta [N, P], score [N], at_bound [N, P])`. Deterministic given `generator`. |
| `profile_interval(score, x, theta_hat, s_max, index, threshold, bounds, *, n_scan=8, steps=20, max_iter=50, tol=None, chunk_size=None)` | Profile-likelihood interval $\{t: \max_{\theta_j = t} s \ge s_{\max} - c\}$ for parameter `index`; `threshold` $c$ is a scalar or `[N]`. Scans the profile to each bound (warm-started inner Newton maximization), brackets the **outermost** crossing, refines it by Illinois regula falsi on $\sqrt{2(s_{\max} - p)}$. Returns `ProfileInterval(lower, upper, lower_at_bound, upper_at_bound)`. |
| `likelihood_ratio_statistic(score, x, theta0, s_max, *, clamp=True, chunk_size=None)` | $\lambda = s_{\max} - s(\theta_0, x)$ for `theta0` `[N, P]` (result `[N]`) or a bank `[N or 1, K, P]` (result `[N, K]`). Clamped at 0: a negative value means `theta0` scores above the reported maximum and is never rejected. |
| `wilks_threshold(confidence, df=1)` | $\tfrac12\chi^2_{\mathrm{df}}(\text{confidence})$ (0.5 for 68.27 %, 1.92 for 95 % at `df=1`). |
| `ratio_classifier_score(classifier)` | Score of a `build_ratio_classifier` module or of the `NeuralRatioLoss` holding it. |
| `flow_score(flow)` | Score of a `ContrastiveFlowLoss` / `NormalizingFlowLoss` (`log_prob(theta, x)`) or of a conditional flow (`flow(theta).log_prob(x)`). |
| `ScoreMaximum` / `ProfileInterval` | Named tuples returned by `maximize_score` and `profile_interval`. |

```python
from torchregress.inference import (
    maximize_score, profile_interval, ratio_classifier_score, wilks_threshold,
)

score = ratio_classifier_score(classifier.eval())           # NRE logit = log p(x|theta) + c(x)
theta_hat, s_max, at_bound = maximize_score(score, x, bounds, init=posterior_mean)
lo, hi, lo_flag, hi_flag = profile_interval(
    score, x, theta_hat, s_max, index=2, threshold=wilks_threshold(0.68), bounds=bounds
)
```

---

## Neyman confidence sets (LF2I)

→ **Guide:** [Neyman Confidence Sets](../methods/neyman.md)

Neyman construction $R(x) = \{\theta : \lambda(\theta; x) \le C_\alpha(\theta)\}$
for any statistic $\lambda$ that is large for incompatible $\theta$, with
$C_\alpha(\theta)$, the $1-\alpha$ quantile of $\lambda(\theta; X)$ under
$X \sim p(x \mid \theta)$, learned by quantile regression of
$\lambda_i = \lambda(\theta_i; x_i)$ on $\theta_i$ over labelled calibration pairs
(Dalmasso et al., LF2I).  Coverage targets every $\theta$, independently of the
calibration population.

| Symbol | Description |
|:-------|:------------|
| `CriticalValueRegressor(alpha=0.1, *, method="mlp", hidden=(64, 64), max_epochs=300, batch_size=512, lr=3e-3, weight_decay=0.0, val_fraction=0.2, patience=25, n_neighbors=None, transform="auto", seed=0)` | Estimates $C_\alpha(\theta)$ for one level (`alpha` scalar, `predict -> [M]`) or several (`alpha` sequence, `predict -> [M, L]`, columns in the given order, never crossing). `method="mlp"`: quantile-regression MLP on standardised `theta` (pinball loss, head = lowest quantile + softplus increments, initialised at the marginal quantiles, held-out early stopping with reduce-on-plateau, deterministic for a `seed`); `transform="auto"` fits `log(lambda + 0.01 mean(lambda))` when every statistic is non-negative. `method="knn"`: finite-sample quantile of the `k` nearest calibration statistics in standardised `theta` (default `k = ceil(N**(4/(4+P))/2)`, at least `ceil(10/min(alpha))`; `+inf` when `alpha < 1/(k+1)`). `fit(theta [N, P], statistic [N])`, `predict(theta)`, `predict_critical(theta)` (single level; the `WaldoConformal(critical_value_regressor=...)` interface). Attributes `levels`, `method_`, `transform_`, `n_neighbors_`, `best_epoch_`, `history_`. |
| `NeymanConfidenceSet(critical_value)` | Wraps a fitted `CriticalValueRegressor` or a callable `theta [M, P] -> [M]` / `[M, L]`. `NeymanConfidenceSet.calibrate(theta, statistic, alpha=0.1, **regressor_kwargs)` fits and wraps. `contains(statistic [...], theta [..., P]) -> bool [...]` (or `[..., L]`); `region(statistic_fn, theta_bank, x, *, chunk_size=None) -> bool [N, K]` (or `[N, K, L]`) with `statistic_fn(theta_bank, x) -> [n, K]` and a shared `[K, P]` or per-row `[N, K, P]` bank; `critical_value(theta [..., P])`. |
| `binned_conditional_coverage(theta, covered, *, nominal, bins=10, binning="uniform", confidence=0.95, bonferroni=True)` | Empirical coverage in bins along each parameter, with Wilson score intervals (Bonferroni over all non-empty bins). Returns one `BinnedCoverage` per parameter. |
| `BinnedCoverage` | Frozen dataclass: `parameter`, `edges`, `count`, `coverage`, `lower`, `upper`, `under_covered` (upper bound below nominal), `over_covered`, `nominal`. |
| `smooth_conditional_coverage(theta, covered, *, nominal, evaluate_at=None, degree=3, interactions=True, ridge=1e-3, confidence=0.95, simultaneous=True, max_iter=100, tol=1e-10)` | Logistic regression of the indicators on a polynomial basis of standardised `theta` (ridge-penalised Newton), with a Scheffé simultaneous band (or pointwise). Returns `SmoothCoverage`. |
| `SmoothCoverage` | Frozen dataclass: `probability`, `lower`, `upper`, `under_covered`, `over_covered`, `nominal`, `coefficients`, `covariance`. |

```python
from torchregress.inference import NeymanConfidenceSet, binned_conditional_coverage

cs = NeymanConfidenceSet.calibrate(theta_cal, stat_cal, alpha=[0.32, 0.05])
covered = cs.contains(stat_test, theta_test)            # [N, 2] bool
report = binned_conditional_coverage(theta_test, covered[:, 0], nominal=0.68)
masks = cs.region(statistic_fn, theta_bank, x_test)     # [N, K, 2] bool
```

### WALDO regions (`inference.waldo`)

→ **Guide:** [WALDO Wald Regions](../methods/waldo.md)

WALDO (Masserano et al., AISTATS 2023) uses the Wald statistic
$(\mu - y)^\top \Sigma^{-1} (\mu - y)$ from a conditional mean and covariance
as $\lambda$ in the Neyman construction above; a constant critical value is the
split-conformal special case.

| Symbol | Signature | Description |
|:-------|:----------|:------------|
| `WaldoConformal` | `WaldoConformal(alpha=0.1, critical_bins=None, critical_value_regressor=None, covariance_type="diagonal")` | Wald-statistic confidence regions from conditional mean/covariance |
| `WaldoCriticalValueRegressor` | `WaldoCriticalValueRegressor(alpha=0.1, n_bins=10, min_samples_per_bin=8)` | Simulator-free local/quantile critical-value approximation for WALDO |
| `waldo_statistic` | `waldo_statistic(mean, target, covariance=None, *, covariance_type="diagonal", eps=1e-8)` | Per-row Wald statistic $(\mu-y)^\top\Sigma^{-1}(\mu-y)$ |
| `WaldoPosteriorCalibrator` | `WaldoPosteriorCalibrator(alpha=0.1, covariance_type="full")` | WALDO calibration from predictive samples |
| `WaldoDensityConformal` | `WaldoDensityConformal(alpha=0.1, covariance_type="full", n_samples=256)` | Simulator-free WALDO regions from a conditional-density sampler |

### Multiple testing (`experimental.multiple_testing`, research track)

A scan that tests many hypotheses at once (the positions and widths of a candidate
feature, the objects of a survey, the cells of a map) needs an error rate over the whole
family. Benjamini–Hochberg rejects the $p$-values under the step-up line $q\,i/m$ and
keeps the false-discovery rate at $q\,m_0/m$ for independent or positively dependent
$p$-values (Benjamini and Hochberg 1995); dividing $q$ by $\sum_{i\le m}1/i$ holds under
any dependence (Benjamini and Yekutieli 2001). e-BH applies the same rule to e-values,
rejecting the $\hat k$ largest with $\hat k=\max\{k: k\,e_{(k)}/m\ge 1/q\}$, at level
$q$ under any dependence; e-values of successive rounds of a scan can be averaged before
it (Wang and Ramdas 2022). Higher criticism detects a signal carried by a few of many
tests, where a sum of the statistics is diluted (Donoho and Jin 2004):

$$
\mathrm{HC}=\max_{1\le i\le\alpha_0 n}\sqrt n\,\frac{i/n-p_{(i)}}{\sqrt{p_{(i)}(1-p_{(i)})}}.
$$

Its null distribution depends on $n$ alone for independent uniform $p$-values. When the
statistics are correlated, or a scan takes a maximum, their $p$-values come from their
rank among null draws of the same statistic, $p_j=(1+\#\{s^0\ge s_j\})/(1+n_0)$, which
is valid when the null statistic is exchangeable with the draws; Benjamini–Hochberg on
such $p$-values sharing one set of draws controls the false-discovery rate (Bates et al.
2023).

| Symbol | Description |
|:-------|:------------|
| `benjamini_hochberg(p_values, q, *, dependence="prds")` | Bool rejections along the last dimension (one family per row); `dependence="arbitrary"` is the Benjamini–Yekutieli correction. |
| `e_benjamini_hochberg(e_values, q)` | Bool e-BH rejections along the last dimension. |
| `higher_criticism(p_values, *, alpha0=0.5, plus=False)` | HC over the smallest $\alpha_0 n$ $p$-values of each row; NaN marks a missing test; `plus=True` keeps only $p_{(i)}>1/n$ (HC$^+$). |
| `empirical_p_values(statistics, null_statistics)` | $(1+\#\{s^0\ge s\})/(1+n_0)$ for each statistic: larger is more extreme. |

**References:** Benjamini & Hochberg, JRSS B 57, 289 (1995); Benjamini & Yekutieli,
Ann. Statist. 29, 1165 (2001); Wang & Ramdas, JRSS B 84, 822 (2022); Donoho & Jin,
Ann. Statist. 32, 962 (2004); Bates, Candès, Lei, Romano & Sesia, Ann. Statist. 51, 149
(2023).

---

## Next steps

- [Uncertainty decomposition](../guide/uncertainty-decomposition.md)
- [PPI examples](../examples/index.md) — coverage and efficiency in practice
- [Method selection guide](../guide/method-selection.md) — when PPI vs other UQ approaches
