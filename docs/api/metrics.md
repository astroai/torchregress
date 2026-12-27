---
icon: lucide/ruler
---

# Metrics {#torchregress.metrics}

::: torchregress.metrics
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`bias`][torchregress.metrics.bias] | Mean residual \(\overline{\hat y - y}\). |
| [`concordance_index`][torchregress.metrics.concordance_index] | Harrell's concordance index: the share of comparable pairs ranked correctly. |
| [`mae`][torchregress.metrics.mae] | Mean absolute error, \(\overline{\vert \hat y - y\vert }\). |
| [`mse`][torchregress.metrics.mse] | Mean squared error, \(\overline{(\hat y - y)^2}\). |
| [`nmad`][torchregress.metrics.nmad] | Normalised median absolute deviation of the residuals, a robust standard deviation. |
| [`outlier_fraction`][torchregress.metrics.outlier_fraction] | Fraction of residuals with \(\vert \hat y - y\vert \) above ``threshold``. |
| [`r2`][torchregress.metrics.r2] | Coefficient of determination \(1 - \sum (y - \hat y)^2 / \sum (y - \bar y)^2\). |
| [`rmse`][torchregress.metrics.rmse] | Root mean squared error, \(\sqrt{\overline{(\hat y - y)^2}}\). |
| [`tail_mask`][torchregress.metrics.tail_mask] | Rows whose target lies in a tail of the target distribution, a ``mask`` for any metric. |
| [`cde_loss`][torchregress.metrics.cde_loss] | Squared error of a predicted density, up to a constant. |
| [`crps`][torchregress.metrics.crps] | Continuous ranked probability score, one per target. |
| [`dawid_sebastiani`][torchregress.metrics.dawid_sebastiani] | Dawid-Sebastiani score from the predictive mean and (co)variance. |
| [`energy_score`][torchregress.metrics.energy_score] | Energy score, the CRPS of a vector (fair estimator from draws). |
| [`nll`][torchregress.metrics.nll] | Negative log score, \(-\log f(y \mid x)\). |
| [`pinball`][torchregress.metrics.pinball] | Mean pinball (quantile) loss over ``levels``. |
| [`reduced_chi2`][torchregress.metrics.reduced_chi2] | Squared error in units of the predicted covariance, per target. |
| [`variogram_score`][torchregress.metrics.variogram_score] | Variogram score: the differences between targets, against those predicted. |
| [`coverage`][torchregress.metrics.coverage] | Fraction of targets inside the prediction set, \(\overline{\mathbf 1\{y \in C(x)\}}\). |
| [`interval_score`][torchregress.metrics.interval_score] | Interval (Winkler) score: the width, plus a penalty for each target outside. |
| [`interval_width`][torchregress.metrics.interval_width] | Mean width of the intervals, \(\overline{u(x) - l(x)}\): lower is sharper. |
| [`calibration_error`][torchregress.metrics.calibration_error] | Mean gap between nominal levels and the share of targets below those quantiles. |
| [`dependence_error`][torchregress.metrics.dependence_error] | Predicted correlations of the targets against those of the residuals. |
| [`hpd_coverage`][torchregress.metrics.hpd_coverage] | Share of the targets inside the highest-density region of mass \(c\). |
| [`hpd_level`][torchregress.metrics.hpd_level] | Mass of the smallest highest-density region that contains ``y``. |
| [`multivariate_ranks`][torchregress.metrics.multivariate_ranks] | Ranks of each observation among its draws by six summaries of all the targets. |
| [`pit`][torchregress.metrics.pit] | Probability integral transform \(F(y)\), one value per target. |
| [`pit_ks`][torchregress.metrics.pit_ks] | Kolmogorov-Smirnov distance of levels from uniform, \(\max_u \vert \hat F(u) - u\vert \). |
| [`rank_pvalues`][torchregress.metrics.rank_pvalues] | P-value of a chi-square test that ranks are uniform on \(\{0, \dots, S\}\). |
| [`sbc_ranks`][torchregress.metrics.sbc_ranks] | Rank \(\#\{s : \theta_s < \theta^\star\}\) of each target among its draws. |
| [`tarp_level`][torchregress.metrics.tarp_level] | Mass of the ball around ``reference`` whose surface passes through ``y`` (TARP). |
| [`conditional_coverage`][torchregress.metrics.conditional_coverage] | Coverage \(P(y \in C(x) \mid x)\) as a smooth function of ``x``, with a band. |
| [`conditional_coverage_gap`][torchregress.metrics.conditional_coverage_gap] | How much better than \(1 - \alpha\) a classifier predicts coverage from ``x``. |
| [`coverage_by_group`][torchregress.metrics.coverage_by_group] | Coverage in each group of rows, with intervals that hold for all groups at once. |
| [`worst_slab_coverage`][torchregress.metrics.worst_slab_coverage] | Coverage in the slab of feature space where it is lowest (Cauchois et al. 2021). |
| [`risk_coverage_curve`][torchregress.metrics.risk_coverage_curve] | Mean risk of the rows a model keeps when it rejects its most uncertain ones. |
| [`uncertainty_decomposition`][torchregress.metrics.uncertainty_decomposition] | Split the uncertainty of an ensemble into aleatoric and epistemic parts. |
| [`block_bootstrap_ci`][torchregress.metrics.block_bootstrap_ci] | Confidence interval of any statistic of the rows, from the block bootstrap. |
| [`report`][torchregress.metrics.report] | Scores of one prediction as floats, under the names of the functions behind them. |

::: torchregress.metrics.bias
    options:
      heading_level: 2

::: torchregress.metrics.concordance_index
    options:
      heading_level: 2

::: torchregress.metrics.mae
    options:
      heading_level: 2

::: torchregress.metrics.mse
    options:
      heading_level: 2

::: torchregress.metrics.nmad
    options:
      heading_level: 2

::: torchregress.metrics.outlier_fraction
    options:
      heading_level: 2

::: torchregress.metrics.r2
    options:
      heading_level: 2

::: torchregress.metrics.rmse
    options:
      heading_level: 2

::: torchregress.metrics.tail_mask
    options:
      heading_level: 2

::: torchregress.metrics.cde_loss
    options:
      heading_level: 2

::: torchregress.metrics.crps
    options:
      heading_level: 2

::: torchregress.metrics.dawid_sebastiani
    options:
      heading_level: 2

::: torchregress.metrics.energy_score
    options:
      heading_level: 2

::: torchregress.metrics.nll
    options:
      heading_level: 2

::: torchregress.metrics.pinball
    options:
      heading_level: 2

::: torchregress.metrics.reduced_chi2
    options:
      heading_level: 2

::: torchregress.metrics.variogram_score
    options:
      heading_level: 2

::: torchregress.metrics.coverage
    options:
      heading_level: 2

::: torchregress.metrics.interval_score
    options:
      heading_level: 2

::: torchregress.metrics.interval_width
    options:
      heading_level: 2

::: torchregress.metrics.calibration_error
    options:
      heading_level: 2

::: torchregress.metrics.dependence_error
    options:
      heading_level: 2

::: torchregress.metrics.hpd_coverage
    options:
      heading_level: 2

::: torchregress.metrics.hpd_level
    options:
      heading_level: 2

::: torchregress.metrics.multivariate_ranks
    options:
      heading_level: 2

::: torchregress.metrics.pit
    options:
      heading_level: 2

::: torchregress.metrics.pit_ks
    options:
      heading_level: 2

::: torchregress.metrics.rank_pvalues
    options:
      heading_level: 2

::: torchregress.metrics.sbc_ranks
    options:
      heading_level: 2

::: torchregress.metrics.tarp_level
    options:
      heading_level: 2

::: torchregress.metrics.conditional_coverage
    options:
      heading_level: 2

::: torchregress.metrics.conditional_coverage_gap
    options:
      heading_level: 2

::: torchregress.metrics.coverage_by_group
    options:
      heading_level: 2

::: torchregress.metrics.worst_slab_coverage
    options:
      heading_level: 2

::: torchregress.metrics.risk_coverage_curve
    options:
      heading_level: 2

::: torchregress.metrics.uncertainty_decomposition
    options:
      heading_level: 2

::: torchregress.metrics.block_bootstrap_ci
    options:
      heading_level: 2

::: torchregress.metrics.report
    options:
      heading_level: 2
