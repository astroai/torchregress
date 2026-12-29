---
icon: lucide/flask-conical
---

# Experimental {#torchregress.experimental}

Research-track methods: useful, tested, but their API and defaults may change.

## drift {#torchregress.experimental.drift}

::: torchregress.experimental.drift
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`BudgetCheck`][torchregress.experimental.drift.BudgetCheck] | Exact one-sided binomial test of ``H0: target miss rate <= alpha``. |
| [`DriftBudget`][torchregress.experimental.drift.DriftBudget] | A declared family of targets around the source, and its size. |
| [`DriftRobustConformal`][torchregress.experimental.drift.DriftRobustConformal] | Split or weighted conformal threshold that keeps ``1 - alpha`` under a drift budget. |
| [`DriftStatement`][torchregress.experimental.drift.DriftStatement] | What a calibrated [`DriftRobustConformal`][torchregress.experimental.drift.DriftRobustConformal] guarantees, and under which assumptions. |
| [`SubgroupBudget`][torchregress.experimental.drift.SubgroupBudget] | Per-group budgets backtested on labelled source subgroups. |
| [`check_budget`][torchregress.experimental.drift.check_budget] | Test whether a few labelled target rows miss more often than the budget allows. |
| [`labels_needed`][torchregress.experimental.drift.labels_needed] | Fewest target labels for [`check_budget`][torchregress.experimental.drift.check_budget] to detect ``miss_rate`` with ``power``. |
| [`worst_subgroup_budget`][torchregress.experimental.drift.worst_subgroup_budget] | Smallest budget at which the pooled threshold reaches every subgroup's own. |

::: torchregress.experimental.drift.BudgetCheck
    options:
      heading_level: 3

::: torchregress.experimental.drift.DriftBudget
    options:
      heading_level: 3

::: torchregress.experimental.drift.DriftRobustConformal
    options:
      heading_level: 3

::: torchregress.experimental.drift.DriftStatement
    options:
      heading_level: 3

::: torchregress.experimental.drift.SubgroupBudget
    options:
      heading_level: 3

::: torchregress.experimental.drift.check_budget
    options:
      heading_level: 3

::: torchregress.experimental.drift.labels_needed
    options:
      heading_level: 3

::: torchregress.experimental.drift.worst_subgroup_budget
    options:
      heading_level: 3

## imbalanced {#torchregress.experimental.imbalanced}

::: torchregress.experimental.imbalanced
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`ConRLoss`][torchregress.experimental.imbalanced.ConRLoss] | ConR: push apart the features of rows that the model confuses. |

::: torchregress.experimental.imbalanced.ConRLoss
    options:
      heading_level: 3

## latent {#torchregress.experimental.latent}

::: torchregress.experimental.latent
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`ForwardComponents`][torchregress.experimental.latent.ForwardComponents] | Parts of a forward model: ``prediction = physics + residual``. |
| [`LabelSource`][torchregress.experimental.latent.LabelSource] | How one source reports the true label \(y\) of a row. |
| [`LatentLabelLoss`][torchregress.experimental.latent.LatentLabelLoss] | Negative log likelihood of what several sources report about one true label. |
| [`OrthogonalResidualForward`][torchregress.experimental.latent.OrthogonalResidualForward] | Physics-anchored forward model: a cheap model plus a learned residual. |
| [`jacobian_rows`][torchregress.experimental.latent.jacobian_rows] | Row-wise Jacobian ``[N, P, D]`` of ``physics(theta [N, D], context) -> [N, P]``. |

::: torchregress.experimental.latent.ForwardComponents
    options:
      heading_level: 3

::: torchregress.experimental.latent.LabelSource
    options:
      heading_level: 3

::: torchregress.experimental.latent.LatentLabelLoss
    options:
      heading_level: 3

::: torchregress.experimental.latent.OrthogonalResidualForward
    options:
      heading_level: 3

::: torchregress.experimental.latent.jacobian_rows
    options:
      heading_level: 3

## multiple_testing {#torchregress.experimental.multiple_testing}

::: torchregress.experimental.multiple_testing
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`benjamini_hochberg`][torchregress.experimental.multiple_testing.benjamini_hochberg] | Benjamini-Hochberg step-up rejections over the last dimension. |
| [`calibrate_log_e_values`][torchregress.experimental.multiple_testing.calibrate_log_e_values] | Log e-values that are valid whatever the density behind them, from draws under the null. |
| [`combine_log_e_values`][torchregress.experimental.multiple_testing.combine_log_e_values] | The log e-value of several e-values together. |
| [`e_benjamini_hochberg`][torchregress.experimental.multiple_testing.e_benjamini_hochberg] | e-BH rejections over the last dimension. |
| [`empirical_p_values`][torchregress.experimental.multiple_testing.empirical_p_values] | p-values of ``statistics`` by their rank among ``null_statistics``. |
| [`higher_criticism`][torchregress.experimental.multiple_testing.higher_criticism] | Donoho-Jin higher criticism over the last dimension. |
| [`leave_top_k_log_e`][torchregress.experimental.multiple_testing.leave_top_k_log_e] | The log e-value of a product without its ``k`` largest factors above 1. |
| [`shift_log_e_value`][torchregress.experimental.multiple_testing.shift_log_e_value] | The log e-value of a shift of ``y`` against a predictive distribution without it. |

::: torchregress.experimental.multiple_testing.benjamini_hochberg
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.calibrate_log_e_values
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.combine_log_e_values
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.e_benjamini_hochberg
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.empirical_p_values
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.higher_criticism
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.leave_top_k_log_e
    options:
      heading_level: 3

::: torchregress.experimental.multiple_testing.shift_log_e_value
    options:
      heading_level: 3

## multisource {#torchregress.experimental.multisource}

::: torchregress.experimental.multisource
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`CommonScaleSplineHead`][torchregress.experimental.multisource.CommonScaleSplineHead] | Unconstrained common correction: only fit with independent anchors. |
| [`ConditionBiasHead`][torchregress.experimental.multisource.ConditionBiasHead] | Quality-conditioned source biases exactly zero at source reference q. |
| [`RelativeSurveySplineHead`][torchregress.experimental.multisource.RelativeSurveySplineHead] | Additive per-source corrections with exact per-target zero-sum gauge. |

::: torchregress.experimental.multisource.CommonScaleSplineHead
    options:
      heading_level: 3
      show_bases: false
      inherited_members: [regularization, support_diagnostics]

::: torchregress.experimental.multisource.ConditionBiasHead
    options:
      heading_level: 3
      show_bases: false
      inherited_members: [regularization, support_diagnostics]

::: torchregress.experimental.multisource.RelativeSurveySplineHead
    options:
      heading_level: 3
      show_bases: false
      inherited_members: [regularization, support_diagnostics]

## ppi_selection {#torchregress.experimental.ppi_selection}

::: torchregress.experimental.ppi_selection
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`SelectionSensitivity`][torchregress.experimental.ppi_selection.SelectionSensitivity] | Range of a PPI estimate over a box of gold weights, with a confidence band. |
| [`gold_weight_box`][torchregress.experimental.ppi_selection.gold_weight_box] | Box of gold weights under the marginal sensitivity model. |
| [`hajek_bounds`][torchregress.experimental.ppi_selection.hajek_bounds] | Sharp range of ``sum w r / sum w`` over ``lower <= w <= upper``. |
| [`ppi_selection_bounds`][torchregress.experimental.ppi_selection.ppi_selection_bounds] | Sensitivity of a `DistributionPPI` estimate to the gold weights. |
| [`selection_gold_weights`][torchregress.experimental.ppi_selection.selection_gold_weights] | Gold weights ``b = a / pi(x, y)`` for labels selected on the label. |

::: torchregress.experimental.ppi_selection.SelectionSensitivity
    options:
      heading_level: 3

::: torchregress.experimental.ppi_selection.gold_weight_box
    options:
      heading_level: 3

::: torchregress.experimental.ppi_selection.hajek_bounds
    options:
      heading_level: 3

::: torchregress.experimental.ppi_selection.ppi_selection_bounds
    options:
      heading_level: 3

::: torchregress.experimental.ppi_selection.selection_gold_weights
    options:
      heading_level: 3

## quantile {#torchregress.experimental.quantile}

::: torchregress.experimental.quantile
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`AdaptiveQuantileLoss`][torchregress.experimental.quantile.AdaptiveQuantileLoss] | Adaptive quantile regression (AdaQR): pinball loss with learned target smoothing. |

::: torchregress.experimental.quantile.AdaptiveQuantileLoss
    options:
      heading_level: 3

## semi_supervised {#torchregress.experimental.semi_supervised}

::: torchregress.experimental.semi_supervised
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`SAGERegAgreement`][torchregress.experimental.semi_supervised.SAGERegAgreement] | How well the teacher's views agree on one batch of unlabelled rows. |
| [`SAGERegLoss`][torchregress.experimental.semi_supervised.SAGERegLoss] | Composite supervised + weighted distributional pseudo-supervision loss. |
| [`SAGERegOutput`][torchregress.experimental.semi_supervised.SAGERegOutput] | Result of [`SAGERegLoss`][torchregress.experimental.semi_supervised.SAGERegLoss]. |
| [`TeacherStudentTrainer`][torchregress.experimental.semi_supervised.TeacherStudentTrainer] | Modular Teacher-Student consistency trainer for semi-supervised regression. |
| [`disagreement_to_weight`][torchregress.experimental.semi_supervised.disagreement_to_weight] | Convert disagreement scores into trust weights. |
| [`uncertainty_to_weight`][torchregress.experimental.semi_supervised.uncertainty_to_weight] | Convert a teacher's predictive standard deviation into trust weights. |
| [`distributional_pseudo_loss`][torchregress.experimental.semi_supervised.distributional_pseudo_loss] | Cross-entropy of the student's predictive under the consensus, per row. |
| [`doubly_robust_pseudo_loss`][torchregress.experimental.semi_supervised.doubly_robust_pseudo_loss] | Doubly robust self-training loss (Zhu et al. 2023, NeurIPS, arXiv:2306.00265). |
| [`predictive_agreement_score`][torchregress.experimental.semi_supervised.predictive_agreement_score] | Average pairwise symmetric KL divergence between predictive views, per row. |

::: torchregress.experimental.semi_supervised.SAGERegAgreement
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.SAGERegLoss
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.SAGERegOutput
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.TeacherStudentTrainer
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.disagreement_to_weight
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.uncertainty_to_weight
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.distributional_pseudo_loss
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.doubly_robust_pseudo_loss
    options:
      heading_level: 3

::: torchregress.experimental.semi_supervised.predictive_agreement_score
    options:
      heading_level: 3

## sls {#torchregress.experimental.sls}

::: torchregress.experimental.sls
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`SLSConformal`][torchregress.experimental.sls.SLSConformal] | Conformal regions of a trained [`SLSLoss`][torchregress.experimental.sls.SLSLoss]. |
| [`SLSLoss`][torchregress.experimental.sls.SLSLoss] | Super-level-set regression: the smallest region that holds the target with ``1 - alpha``. |

::: torchregress.experimental.sls.SLSConformal
    options:
      heading_level: 3

::: torchregress.experimental.sls.SLSLoss
    options:
      heading_level: 3

## wifi {#torchregress.experimental.wifi}

::: torchregress.experimental.wifi
    options:
      show_root_heading: false
      show_root_toc_entry: false
      members: false

| Name | What it is |
|:--|:--|
| [`MixtureFractionEstimate`][torchregress.experimental.wifi.MixtureFractionEstimate] | Pseudo-MLE of a mixture fraction with its frequentist uncertainty. |
| [`WifiRatioEnsemble`][torchregress.experimental.wifi.WifiRatioEnsemble] | wifi ensemble: weighted log-ratio ensemble with frequentist error bars. |

::: torchregress.experimental.wifi.MixtureFractionEstimate
    options:
      heading_level: 3

::: torchregress.experimental.wifi.WifiRatioEnsemble
    options:
      heading_level: 3
