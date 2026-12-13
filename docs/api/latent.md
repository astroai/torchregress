# Latent API

Reference for `torchregress.experimental.latent`: a latent true label seen through noisy, biased and selected label sources, a physics-anchored forward model, and leave-one-source-out evaluation. Method, identifiability and references: [Latent-label regression](../methods/latent_label.md).

```python
import torchregress as tr

latent = tr.experimental.latent  # lazy submodule
from torchregress.experimental.latent import LatentLabelNLL, GaussianMeasurement, LogisticSelection
```

**Layouts.** Latent nodes are `values [B, Q, D]` with `log_weights [B, Q]`. Observations map source names to `[B]` or `[B, K]` tensors with `nan` where the source gave no label, or to a `ReportedDistribution` for a source that reports distributions; `noise_std` uses the tensor layout (`nan` allowed at missing labels, finite and positive at observed ones). `in_parent` maps a source to a boolean `[B]` (default: every row is in its parent sample). Heads return `[B, Q]` log-densities.

## Likelihood

| Symbol | Description |
|:-------|:------------|
| `LatentLabelNLL(measurement, selection=None, *, require_anchor=True, reduction="mean")` | Negative log marginal likelihood. `forward(nodes, observations, *, noise_std=None, in_parent=None, context=None, selection_context=None, weight=None)`; `log_marginal(...)` per row; `posterior(...) -> LatentPosterior`; `posterior_guess(mean, std, observations, ...)`; `foci(mean, std, observations, *, noise_std=None, context=None, failed=(), report_components=2)`; `adaptive_nodes(mean, std, observations, *, noise_std=None, context=None, order=16, report_components=2, max_branch_sources=4)` (split by failure pattern of outlier sources and into pieces of each reported distribution). Unknown source names in `observations`, `noise_std` or `in_parent` raise. |
| `LatentPosterior` | `log_responsibility [B, Q]`, `mean [B, D]`, `std [B, D]`, `outlier_probability {source: [B]}`, `nodes` (posterior nodes). |

## Nodes

| Symbol | Description |
|:-------|:------------|
| `LatentNodes(values, log_weights, branches=None, branch_sources=(), pieces=None)` | Weighted nodes of $p(y \mid x)$; `mean()`. `branches [B, Q, S]` marks the failure pattern of each node; `pieces` maps a reported source to `(node_piece [B, Q], component_piece [B, K])`. |
| `gaussian_nodes(mean, std, order=24)` | Tensor-product Gauss–Hermite nodes (at most 4096). |
| `mixture_nodes(logits, means, stds, order=16)` | Diagonal Gaussian mixture (MDN). |
| `grid_nodes(logits, centres)` | Binned predictive. |
| `sample_nodes(samples)` | Equal-weight reparametrised samples. |
| `focused_nodes(log_prob, predictive, focus, order=16, *, window=7.0)` | Broad and narrow rules glued by a stick-breaking partition of unity (`focus` is one `(mean, std)` or a list, narrowest first wins overlaps). |
| `concat_nodes(parts, branches=None, branch_sources=(), pieces=None, assignments=None)` | Concatenate node sets (one per failure pattern and report piece). |
| `gaussian_log_prob(mean, std)` | Log-density callable for `focused_nodes`. |

## Measurement heads

| Symbol | Description |
|:-------|:------------|
| `MeasurementHead` | Base class: `log_prob(observed, latent, *, mask, noise_std=None, context=None)`, `is_anchored`. |
| `GaussianMeasurement(dim, *, observed_dims=None, learn_bias=True, learn_slope=False, learn_scatter=True, scatter_init=0.1, bias_net=None, latent_net=None)` | Offset, slope and extra scatter; `scatter`; `location_and_scatter(latent, context)`. `latent_net` maps $y$ to `[bias shift, log scatter factor]` per component (label-dependent bias and scatter; not an anchor). |
| `StudentTMeasurement(dim, *, df=4.0, learn_df=False, **kwargs)` | Student-$t$ errors. |
| `OutlierMixtureMeasurement(base, *, rate=0.02, learn_rate=True, rate_net=None, low=None, high=None, outlier_loc=0.0, outlier_scale=10.0)` | Catastrophic failures; `components(...)`. |
| `ForwardModelMeasurement(forward_model, *, scatter_init=0.0, learn_scatter=False, out_dim=None, pass_noise=None)` | High-dimensional observation through a forward model. `pass_noise` (default: on for `OrthogonalResidualForward`) passes the observation errors so the projection uses the noise metric. |
| `ReportedMeasurement(dim=1, *, observed_dim=0, interim_prior=None, learn_bias=True, learn_slope=False, learn_scatter=True, scatter_init=0.05, bias_net=None, latent_net=None)` | A source that reports a distribution. `interim_prior` is `(mean, std)` (divided out exactly) or a log-density callable. `likelihood_components(report)`, `gaussian_summary(report)`, `mode_components(report, count)`, `pieces(report, count)`; `log_prob(..., component_mask=None)`. |

## Reported distributions

| Symbol | Description |
|:-------|:------------|
| `ReportedDistribution(weights, means, stds, observed)` | Gaussian mixture per row, `[B, K]` each, `observed [B]`. `mean_value()`, `variance()`, `log_prob(y)`, `cdf(y)`, `modes(count=2, *, prominence=0.5)`, `mode_assignment(count=2, *, prominence=0.5)`, `pruned(tol=1e-12)`, indexing, `to(...)`. |
| `report_from_gaussian(mean, std)` | One component; `nan` mean = no report. |
| `report_from_mixture(weights, means, stds, observed=None)` | Mixture as given. |
| `report_from_grid(centres, density, observed=None, *, smoothing=0.7, prune=1e-12)` | Tabulated PDF. |
| `report_from_samples(samples, bandwidth=None, observed=None, *, max_components=128)` | Kernel density of samples (`nan` padded), pooled into moment-preserving blocks. |
| `report_from_quantiles(levels, values, observed=None)` | Quantile reports. |
| `divide_gaussian_prior(report, mean, std)` | Exact division by a Gaussian interim prior. |

## Selection heads

| Symbol | Description |
|:-------|:------------|
| `SelectionHead` | Base class: `logit(latent, context)`, `log_probs(latent, context)`. |
| `ConstantSelection(rate=0.1, learn=True)` | MCAR. |
| `LogisticSelection(latent_dim, context_dim=0, *, depends_on_latent=True, hidden=None, init_rate=0.5)` | MAR (`depends_on_latent=False`) or MNAR. |
| `KnownSelection(logit_fn)` | Externally known selection function. |

## Physics

| Symbol | Description |
|:-------|:------------|
| `OrthogonalResidualForward(physics, residual, *, jacobian_fn=None, ridge=1e-8, detach_jacobian=False)` | `forward(theta, context=None, *, noise_std=None)`, `components(...) -> ForwardComponents`, `parallel_fraction(theta, discrepancy, context=None, *, noise_std=None)`. |
| `ForwardComponents` | `prediction`, `physics`, `residual`, `residual_parallel`, `jacobian`. |
| `jacobian_rows(physics, theta, context=None)` | Row-wise Jacobian `[N, P, D]` by forward-mode autodiff. |

## Evaluation

| Symbol | Description |
|:-------|:------------|
| `source_holdout_scores(pred_mean, pred_std, observed, noise_std=None, *, outlier_z=5.0)` | `bias`, `nmad`, `outlier_fraction`, `nll`, `coverage_68`, `coverage_95`, `z_std`, `n`. |
| `leave_one_source_out(sources, fit, score)` | Refit without each source and score on it. |
| `LeaveOneSourceOutResult` | `per_source`, `mean`, `table()`. |

## Distribution measurements

| Symbol | Description |
|:-------|:------------|
| `label_scores(head, observed, *, nodes=None, mean=None, std=None, noise_std=None, context=None, order=16)` | Per-row `log_score`, `pit`, `crps`, `z` of one source's labels under the predictive pushed through its head (`nan` where unlabelled). |
| `mixture_moments(weights, means, variances)` | Mean, variance, skewness, excess kurtosis of Gaussian mixtures. |
| `node_moments(nodes)` | Same, per latent component, from nodes. |
| `stacked_moments(source, row_weights=None)` | Moments of the stacked distribution over rows (nodes or reports). |
| `gaussian_mixture_crps(weights, means, stds, y)` | Closed-form CRPS of a Gaussian mixture. |
| `distribution_distances(p, q, *, grid_size=512)` | Per-row `wasserstein1`, `wasserstein2`, `hellinger`, `kl_pq`, `kl_qp`, `energy`, `mean_diff`, `std_diff`, `skewness_diff`, `kurtosis_diff`. |
