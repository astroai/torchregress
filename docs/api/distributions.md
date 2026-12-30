---
icon: lucide/chart-area
---

# Distributions {#torchregress.distributions}

::: torchregress.distributions
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`GEV`][torchregress.distributions.GEV] | Generalized extreme value distribution, for the largest of many values. |
| [`AsymmetricLaplace`][torchregress.distributions.AsymmetricLaplace] | Asymmetric Laplace: exponential tails, a longer one on one side. |
| [`Empirical`][torchregress.distributions.Empirical] | A prediction given by draws, all of the same weight. |
| [`FlowDistribution`][torchregress.distributions.FlowDistribution] | The distribution over ``D`` targets that a flow gives for each row of its context. |
| [`Histogram`][torchregress.distributions.Histogram] | Distribution with a density that is constant in each bin. |
| [`JohnsonSU`][torchregress.distributions.JohnsonSU] | Johnson's SU: a normal stretched by a sinh, for skewness and heavy tails. |
| [`QuantileDistribution`][torchregress.distributions.QuantileDistribution] | Distribution given by quantiles: a CDF linear between them, with exponential tails. |
| [`SinhArcsinh`][torchregress.distributions.SinhArcsinh] | Sinh-arcsinh (Jones and Pewsey): a normal with adjustable skewness and tails. |
| [`SkewNormal`][torchregress.distributions.SkewNormal] | Skew-normal (Azzalini): a normal that leans to one side. |
| [`SkewT`][torchregress.distributions.SkewT] | Skew-t (Azzalini and Capitanio): a skew-normal with the heavy tails of a Student-t. |
| [`StudentTMixture`][torchregress.distributions.StudentTMixture] | Mixture of Student-t distributions over one or several targets, one mixture per row. |
| [`ZeroInflatedPoisson`][torchregress.distributions.ZeroInflatedPoisson] | Zero-inflated Poisson: a Poisson count, or else an extra zero. |
| [`cdf`][torchregress.distributions.cdf] | Probability \(F(x) = P(Y \le x)\) of a predictive distribution. |
| [`censor`][torchregress.distributions.censor] | What an instrument with limits reports: values below ``low`` read ``low``, values above ``high`` read ``high``. |
| [`condition`][torchregress.distributions.condition] | Distribution of the other targets, once the targets ``dims`` are known. |
| [`contains`][torchregress.distributions.contains] | Whether ``y`` lies in the prediction set of ``dist``. |
| [`convolve`][torchregress.distributions.convolve] | Distribution of ``y = f + e`` for independent ``f ~ dist`` and ``e ~ noise``. |
| [`from_table`][torchregress.distributions.from_table] | Rebuild the distribution that [`to_table`][torchregress.distributions.to_table] stored. |
| [`interval`][torchregress.distributions.interval] | Central ``1 - alpha`` prediction interval of a predictive distribution. |
| [`marginal`][torchregress.distributions.marginal] | Distribution of some of the targets, with the others integrated out. |
| [`mixture`][torchregress.distributions.mixture] | Mixture of predictive distributions. |
| [`propagate`][torchregress.distributions.propagate] | Distribution of ``fn(Y)`` for ``Y ~ dist``. |
| [`quantile`][torchregress.distributions.quantile] | Quantiles \(F^{-1}(q)\) of a predictive distribution, the inverse of [`cdf`][torchregress.distributions.cdf]. |
| [`to_table`][torchregress.distributions.to_table] | Columns and metadata that store ``dist``, one row per batch element. |
| [`tree_map`][torchregress.distributions.tree_map] | Apply ``fn`` to every tensor of a distribution (or any pytree of them). |
| [`truncate`][torchregress.distributions.truncate] | ``dist`` given that the value lies in ``[low, high]``: cut there and renormalised. |

::: torchregress.distributions.GEV
    options:
      heading_level: 2
      show_bases: false

::: torchregress.distributions.AsymmetricLaplace
    options:
      heading_level: 2
      show_bases: false

::: torchregress.distributions.Empirical
    options:
      heading_level: 2

::: torchregress.distributions.FlowDistribution
    options:
      heading_level: 2

::: torchregress.distributions.Histogram
    options:
      heading_level: 2
      show_bases: false

::: torchregress.distributions.JohnsonSU
    options:
      heading_level: 2
      show_bases: false

::: torchregress.distributions.QuantileDistribution
    options:
      heading_level: 2
      show_bases: false

::: torchregress.distributions.SinhArcsinh
    options:
      heading_level: 2
      show_bases: false

::: torchregress.distributions.SkewNormal
    options:
      heading_level: 2
      show_bases: false

::: torchregress.distributions.SkewT
    options:
      heading_level: 2
      show_bases: false

::: torchregress.distributions.StudentTMixture
    options:
      heading_level: 2

::: torchregress.distributions.ZeroInflatedPoisson
    options:
      heading_level: 2
      show_bases: false

::: torchregress.distributions.cdf
    options:
      heading_level: 2

::: torchregress.distributions.censor
    options:
      heading_level: 2

::: torchregress.distributions.condition
    options:
      heading_level: 2

::: torchregress.distributions.contains
    options:
      heading_level: 2

::: torchregress.distributions.convolve
    options:
      heading_level: 2

::: torchregress.distributions.from_table
    options:
      heading_level: 2

::: torchregress.distributions.interval
    options:
      heading_level: 2

::: torchregress.distributions.marginal
    options:
      heading_level: 2

::: torchregress.distributions.mixture
    options:
      heading_level: 2

::: torchregress.distributions.propagate
    options:
      heading_level: 2

::: torchregress.distributions.quantile
    options:
      heading_level: 2

::: torchregress.distributions.to_table
    options:
      heading_level: 2

::: torchregress.distributions.tree_map
    options:
      heading_level: 2

::: torchregress.distributions.truncate
    options:
      heading_level: 2
