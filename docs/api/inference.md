---
icon: lucide/sigma
---

# Inference {#torchregress.inference}

::: torchregress.inference
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`CriticalValueRegressor`][torchregress.inference.CriticalValueRegressor] | Critical value \(C(\theta)\) of a test statistic, learned from simulated pairs. |
| [`DistributionEstimate`][torchregress.inference.DistributionEstimate] | Estimated distribution of an outcome, as the averages of a set of features, with errors. |
| [`DistributionPPI`][torchregress.inference.DistributionPPI] | Prediction-powered estimate of the distribution of a label in a population. |
| [`EstimatingEquationPPI`][torchregress.inference.EstimatingEquationPPI] | Prediction-powered inference for a parameter defined by an estimating equation. |
| [`MarginalRatioEstimator`][torchregress.inference.MarginalRatioEstimator] | Learns the posterior of chosen subsets ("marginals") of the parameters of a simulator. |
| [`PPIEstimate`][torchregress.inference.PPIEstimate] | Solution of a prediction-powered estimating equation, with its covariance and checks. |
| [`PPIRegion`][torchregress.inference.PPIRegion] | Joint confidence region over a grid of interest values. |
| [`ProfileInterval`][torchregress.inference.ProfileInterval] | Result of [`profile_interval`][torchregress.inference.profile_interval] (unpacks as ``lower, upper, ...``). |
| [`RatioPosterior`][torchregress.inference.RatioPosterior] | Posterior \(p(\vartheta \mid x) = p(\vartheta)\, r(\vartheta, x)\) from a learned ratio. |
| [`ScoreMaximum`][torchregress.inference.ScoreMaximum] | Result of [`maximize_score`][torchregress.inference.maximize_score] (unpacks as ``theta, score, at_bound``). |
| [`block_folds`][torchregress.inference.block_folds] | Assign whole blocks to ``n_folds`` folds, balancing total size (or weight). |
| [`cross_fit_density_ratio`][torchregress.inference.cross_fit_density_ratio] | Out-of-fold density ratio \(r(x) = p_T(x) / p_G(x)\) ``[n]`` at the gold rows. |
| [`doubly_robust_scores`][torchregress.inference.doubly_robust_scores] | One value per row and treatment whose mean is the outcome under that treatment. |
| [`likelihood_ratio_statistic`][torchregress.inference.likelihood_ratio_statistic] | Likelihood-ratio statistic \(\lambda = s_{\max} - s(\theta_0, x)\). |
| [`maximize_score`][torchregress.inference.maximize_score] | The parameters with the highest score in a box, for many rows at once (the MLE). |
| [`null_outcomes`][torchregress.inference.null_outcomes] | Outcomes ``[n, draws]`` on which nothing but ``z`` acts: the wild bootstrap. |
| [`partially_linear_effect`][torchregress.inference.partially_linear_effect] | Effect \(\theta\) of ``t`` in \(y = \theta\, t + g(z) + \varepsilon\). |
| [`ppi_mean`][torchregress.inference.ppi_mean] | Mean of an outcome, from a few labels and many predictions. |
| [`ppi_quantile`][torchregress.inference.ppi_quantile] | Quantile of an outcome, from a few labels and many predictions. |
| [`profile_interval`][torchregress.inference.profile_interval] | Profile-likelihood interval for one parameter, batched over rows. |

::: torchregress.inference.CriticalValueRegressor
    options:
      heading_level: 2

::: torchregress.inference.DistributionEstimate
    options:
      heading_level: 2

::: torchregress.inference.DistributionPPI
    options:
      heading_level: 2

::: torchregress.inference.EstimatingEquationPPI
    options:
      heading_level: 2

::: torchregress.inference.MarginalRatioEstimator
    options:
      heading_level: 2

::: torchregress.inference.PPIEstimate
    options:
      heading_level: 2

::: torchregress.inference.PPIRegion
    options:
      heading_level: 2

::: torchregress.inference.ProfileInterval
    options:
      heading_level: 2

::: torchregress.inference.RatioPosterior
    options:
      heading_level: 2

::: torchregress.inference.ScoreMaximum
    options:
      heading_level: 2

::: torchregress.inference.block_folds
    options:
      heading_level: 2

::: torchregress.inference.cross_fit_density_ratio
    options:
      heading_level: 2

::: torchregress.inference.doubly_robust_scores
    options:
      heading_level: 2

::: torchregress.inference.likelihood_ratio_statistic
    options:
      heading_level: 2

::: torchregress.inference.maximize_score
    options:
      heading_level: 2

::: torchregress.inference.null_outcomes
    options:
      heading_level: 2

::: torchregress.inference.partially_linear_effect
    options:
      heading_level: 2

::: torchregress.inference.ppi_mean
    options:
      heading_level: 2

::: torchregress.inference.ppi_quantile
    options:
      heading_level: 2

::: torchregress.inference.profile_interval
    options:
      heading_level: 2
