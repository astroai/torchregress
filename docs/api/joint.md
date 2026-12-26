---
icon: lucide/chart-scatter
---

# Several targets {#torchregress.joint}

::: torchregress.joint
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`ConditionalGaussianCopula`][torchregress.joint.ConditionalGaussianCopula] | Correlations that change with ``x``: a Gaussian on the scores, from a network. |
| [`ConformalScore`][torchregress.joint.ConformalScore] | Conformity score \(s(x, y)\): small means typical under the predictive. |
| [`CrossConformalRegion`][torchregress.joint.CrossConformalRegion] | Cross-conformal regions (Vovk 2015) from ``K`` fold models. |
| [`DensityScore`][torchregress.joint.DensityScore] | Regions above one density level, the same for every row (DR-CP). |
| [`Dependence`][torchregress.joint.Dependence] | Interface for a model of how the targets move together. |
| [`FlowDependence`][torchregress.joint.FlowDependence] | Dependence of any shape: a conditional spline flow on the scores. |
| [`GaussianCopula`][torchregress.joint.GaussianCopula] | One correlation matrix for every row: \(q(z \mid x) = \mathcal N(0, R)\). |
| [`HPDScore`][torchregress.joint.HPDScore] | Regions of highest density with the same mass in every row (HPD-split). |
| [`IndependenceDependence`][torchregress.joint.IndependenceDependence] | Independent targets: \(q(z \mid x) = \mathcal N(0, I)\). |
| [`JointConformal`][torchregress.joint.JointConformal] | Conformal regions of several targets, from one score of the whole vector. |
| [`JointPredictive`][torchregress.joint.JointPredictive] | A batch of ``n`` joint predictive distributions over ``d`` targets. |
| [`JointRegion`][torchregress.joint.JointRegion] | Calibrated joint regions \(R_\alpha(x_i) = \{y : s(x_i, y) \le t_i\}\). |
| [`JointRegressor`][torchregress.joint.JointRegressor] | Joint predictive distributions \(p(y \mid x)\) for \(y \in \mathbb R^d\). |
| [`LatentRecalibrator`][torchregress.joint.LatentRecalibrator] | Recalibrates the norm of the latent residuals (Dheur and Ben Taieb 2025). |
| [`LatentScore`][torchregress.joint.LatentScore] | Latent norm, \(s(x, y) = \lVert T^{-1}(y; x) \rVert_2\) (L-CP). |
| [`MahalanobisScore`][torchregress.joint.MahalanobisScore] | Standardized residual (ellipsoid), from the predictive mean and covariance. |
| [`MarginalEngine`][torchregress.joint.MarginalEngine] | Interface for a model that predicts each target alone. |
| [`MaxResidualScore`][torchregress.joint.MaxResidualScore] | Largest standardized absolute residual (a box with a joint guarantee). |
| [`MixtureDependence`][torchregress.joint.MixtureDependence] | Dependence with a few regimes: a Gaussian mixture on the scores, from a network. |
| [`MixtureNetworkEngine`][torchregress.joint.MixtureNetworkEngine] | Built-in marginal engine: one network predicting a Gaussian mixture per target. |
| [`QuantileNetworkEngine`][torchregress.joint.QuantileNetworkEngine] | Built-in marginal engine: one network predicting a grid of quantiles per target. |
| [`ScaleRecalibrator`][torchregress.joint.ScaleRecalibrator] | One scale factor per target about the centre of the prediction. |
| [`SchaakeShuffle`][torchregress.joint.SchaakeShuffle] | The ranks of the training rows as a template for draws (Schaake shuffle). |
| [`SklarJoint`][torchregress.joint.SklarJoint] | Joint predictive from per-target marginals and a distribution of their normal scores. |
| [`as_joint`][torchregress.joint.as_joint] | The operations of a [`JointPredictive`][torchregress.joint.JointPredictive] on any distribution over ``d`` targets. |

::: torchregress.joint.ConditionalGaussianCopula
    options:
      heading_level: 2
      show_bases: false

::: torchregress.joint.ConformalScore
    options:
      heading_level: 2

::: torchregress.joint.CrossConformalRegion
    options:
      heading_level: 2

::: torchregress.joint.DensityScore
    options:
      heading_level: 2

::: torchregress.joint.Dependence
    options:
      heading_level: 2

::: torchregress.joint.FlowDependence
    options:
      heading_level: 2
      show_bases: false

::: torchregress.joint.GaussianCopula
    options:
      heading_level: 2

::: torchregress.joint.HPDScore
    options:
      heading_level: 2

::: torchregress.joint.IndependenceDependence
    options:
      heading_level: 2

::: torchregress.joint.JointConformal
    options:
      heading_level: 2

::: torchregress.joint.JointPredictive
    options:
      heading_level: 2

::: torchregress.joint.JointRegion
    options:
      heading_level: 2

::: torchregress.joint.JointRegressor
    options:
      heading_level: 2

::: torchregress.joint.LatentRecalibrator
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [load_state_dict, state_dict]

::: torchregress.joint.LatentScore
    options:
      heading_level: 2

::: torchregress.joint.MahalanobisScore
    options:
      heading_level: 2

::: torchregress.joint.MarginalEngine
    options:
      heading_level: 2

::: torchregress.joint.MaxResidualScore
    options:
      heading_level: 2

::: torchregress.joint.MixtureDependence
    options:
      heading_level: 2
      show_bases: false

::: torchregress.joint.MixtureNetworkEngine
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [fit]

::: torchregress.joint.QuantileNetworkEngine
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [fit]

::: torchregress.joint.ScaleRecalibrator
    options:
      heading_level: 2
      show_bases: false
      inherited_members: [load_state_dict, state_dict]

::: torchregress.joint.SchaakeShuffle
    options:
      heading_level: 2

::: torchregress.joint.SklarJoint
    options:
      heading_level: 2

::: torchregress.joint.as_joint
    options:
      heading_level: 2
