"""
Task-first method capability catalog for discovery and docs integration.

This is an evidence-neutral metadata layer: it helps users shortlist methods by
capability and family without forcing a Bayesian-first or non-Bayesian-first API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Literal, Optional

CapabilityValue = Literal["yes", "partial", "no"]


@dataclass(frozen=True)
class MethodMetadata:
    name: str
    family: str
    public_path: str
    task_tags: tuple[str, ...]
    maturity: str
    multimodal: CapabilityValue = "no"
    multi_target: CapabilityValue = "yes"
    non_gaussian: CapabilityValue = "partial"
    epistemic: CapabilityValue = "no"
    aleatoric: CapabilityValue = "no"
    decomposition: CapabilityValue = "no"
    calibration: CapabilityValue = "partial"
    ood_support: CapabilityValue = "partial"
    imbalance: CapabilityValue = "no"
    noisy_features_eiv: CapabilityValue = "no"
    notes: str = ""


@dataclass(frozen=True)
class TaskRecommendation:
    task: str
    recommended_start: str
    strong_alternatives: tuple[str, ...]
    notes: str


@dataclass(frozen=True)
class DecisionWorkflowStep:
    order: int
    question: str
    primary_recommendation: str
    alternatives: tuple[str, ...] = ()
    caveat: str = ""


@dataclass(frozen=True)
class ComparativeEvidenceRow:
    task: str
    examples: tuple[str, ...]
    comparison_grade: str
    fairness_controls: tuple[str, ...]
    metrics_coverage: tuple[str, ...]
    peer_methods_visible: tuple[str, ...]
    gaps: str
    notes: str = ""


_METHODS: tuple[MethodMetadata, ...] = (
    MethodMetadata(
        name="WeightedMSELoss",
        family="point_loss",
        public_path="torchregress.losses.WeightedMSELoss",
        task_tags=("baseline",),
        maturity="Core",
        non_gaussian="no",
        calibration="partial",
        notes=(
            "Strong clean-data baseline; pair with calibration/OOD metrics for deployment checks."
        ),
    ),
    MethodMetadata(
        name="WeightedHuberLoss",
        family="robust_loss",
        public_path="torchregress.losses.WeightedHuberLoss",
        task_tags=("outliers", "noisy_labels"),
        maturity="Core",
        notes="Robust default for moderate outliers before heavier methods.",
    ),
    MethodMetadata(
        name="PseudoHuberLoss",
        family="robust_loss",
        public_path="torchregress.losses.PseudoHuberLoss",
        task_tags=("outliers", "noisy_labels", "smooth_approx"),
        maturity="Strong",
        notes=(
            "Smooth, everywhere-differentiable approximation to Huber. "
            "Safer default than Huber when second-order optimisers or "
            "automatic curvature estimation are in use."
        ),
    ),
    MethodMetadata(
        name="LogCoshLoss",
        family="robust_loss",
        public_path="torchregress.losses.LogCoshLoss",
        task_tags=("outliers", "noisy_labels", "smooth_approx"),
        maturity="Strong",
        notes=(
            "Smooth log-cosh penalty; behaves like L2 near zero and L1 in the "
            "tails.  Numerically stable variant using log1p for large residuals."
        ),
    ),
    MethodMetadata(
        name="CharbonnierLoss",
        family="robust_loss",
        public_path="torchregress.losses.CharbonnierLoss",
        task_tags=("outliers", "noisy_labels", "smooth_approx"),
        maturity="Strong",
        notes=(
            "Smooth L1 surrogate sqrt(r² + ε²).  Differentiable at zero unlike "
            "plain L1; tune ε for the expected noise floor."
        ),
    ),
    MethodMetadata(
        name="TukeyBiweightLoss",
        family="robust_loss",
        public_path="torchregress.losses.TukeyBiweightLoss",
        task_tags=("outliers", "redescending", "noisy_labels"),
        maturity="Available",
        notes=(
            "Redescending M-estimator that caps and eventually ignores extreme "
            "residuals.  Non-convex; start from a Huber/PseudoHuber warm-up "
            "before switching."
        ),
    ),
    MethodMetadata(
        name="CauchyLoss",
        family="robust_loss",
        public_path="torchregress.losses.CauchyLoss",
        task_tags=("outliers", "redescending", "noisy_labels"),
        maturity="Available",
        notes=(
            "Negative log-likelihood of the Cauchy distribution.  Very robust "
            "to extreme outliers; heavier-tailed than Huber/PseudoHuber.  "
            "Non-convex — prefer a convex warm-up."
        ),
    ),
    MethodMetadata(
        name="BarronLoss",
        family="robust_loss",
        public_path="torchregress.losses.BarronLoss",
        task_tags=("outliers", "adaptive_shape"),
        maturity="Available",
        notes=(
            "Continuous family parameterised by shape α that interpolates "
            "between L2 (α=2), Cauchy-like (α=0), and more robust penalties "
            "(α<0).  Useful for ablations and hyper-parameter sweeps."
        ),
    ),
    MethodMetadata(
        name="AdaptiveRobustLoss",
        family="robust_loss",
        public_path="torchregress.losses.AdaptiveRobustLoss",
        task_tags=("outliers", "adaptive_shape", "learnable"),
        maturity="Available",
        notes=(
            "Learnable Barron loss: α and scale are optimised jointly with "
            "the model.  Add ``loss_fn.parameters()`` to the optimizer.  "
            "Strongest when the noise regime is unknown a priori."
        ),
    ),
    MethodMetadata(
        name="CVaRLoss",
        family="robust_loss",
        public_path="torchregress.losses.CVaRLoss",
        task_tags=("outliers", "tail_focused", "worst_case", "noisy_labels"),
        maturity="Available",
        notes=(
            "Conditional Value-at-Risk: averages the worst α fraction of "
            "per-sample losses.  Pairs with any base loss (MSE, Huber, "
            "Cauchy, Tukey).  For multi-output targets, CVaR selects the "
            "worst samples, not the worst per-element errors."
        ),
    ),
    MethodMetadata(
        name="iteratively_reweighted_fit",
        family="robust_algorithm",
        public_path="torchregress.algorithms.iteratively_reweighted_fit",
        task_tags=("outliers", "noisy_labels", "robust_fitting", "irls"),
        maturity="Strong",
        notes=(
            "Solver-agnostic, refit-capable IRLS controller with scalar and block "
            "Mahalanobis residuals, continuation, masks, precision weights, and "
            "finite/convergence diagnostics. The caller retains weighted-solver ownership."
        ),
    ),
    MethodMetadata(
        name="batched_iteratively_reweighted_fit",
        family="robust_algorithm",
        public_path="torchregress.algorithms.batched_iteratively_reweighted_fit",
        task_tags=("outliers", "robust_fitting", "irls", "many_small_fits", "known_noise"),
        maturity="Available",
        multi_target="no",
        notes=(
            "IRLS for many independent rows at once (one spectrum, light curve or source "
            "per row) with known per-observation precision, masks and an optional "
            "model-proportional error term. Student-t (exact NLL with constants) or any "
            "robust_weights family; per-row convergence on the full step in standard "
            "errors, early exit of finished rows, Levenberg-Marquardt acceptance hook, "
            "penalty/prior term, fail-closed NaN rows. The caller owns the weighted "
            "solve; solve_normal_equations covers linear and non-negative cases."
        ),
    ),
    MethodMetadata(
        name="DensityWeightedLoss",
        family="imbalanced_loss",
        public_path="torchregress.losses.DensityWeightedLoss",
        task_tags=("imbalance", "rare_targets"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "Research/Advanced method. Validate calibration after reweighting; "
            "astronomical benchmarks currently show this is highly data- and "
            "protocol-sensitive. Not recommended as a default."
        ),
    ),
    MethodMetadata(
        name="PropensityWeightedLoss",
        family="imbalanced_loss",
        public_path="torchregress.losses.PropensityWeightedLoss",
        task_tags=("imbalance", "selection_bias", "missing_labels"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes="IPW-style loss for covariate-dependent label observation bias.",
    ),
    MethodMetadata(
        name="LDSLoss",
        family="imbalanced_loss",
        public_path="torchregress.losses.LDSLoss",
        task_tags=("imbalance", "rare_targets"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "Research/Advanced method. Aggressive reweighting can distort "
            "calibration; check intervals post-hoc."
        ),
    ),
    MethodMetadata(
        name="FocalRLoss",
        family="imbalanced_loss",
        public_path="torchregress.losses.FocalRLoss",
        task_tags=("imbalance", "rare_targets", "focal"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes="Focal regression loss focusing on hard (rare) examples via adaptive weighting.",
    ),
    MethodMetadata(
        name="FeatureDistributionSmoother",
        family="imbalanced_loss",
        public_path="torchregress.losses.FeatureDistributionSmoother",
        task_tags=("imbalance", "rare_targets"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "Feature Distribution Smoothing (FDS) layer. Smooths feature mean "
            "and variance across target bins to transfer representation power to tail regions."
        ),
    ),
    MethodMetadata(
        name="GaussianCRPSLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.GaussianCRPSLoss",
        task_tags=("heteroscedastic_noise", "aleatoric_uq", "calibration"),
        maturity="Strong",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Analytic Continuous Ranked Probability Score for diagonal Gaussian predictions. "
            "Proper scoring rule with target-native units; less tail-sensitive than NLL."
        ),
    ),
    MethodMetadata(
        name="GaussianNLLLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.GaussianNLLLoss",
        task_tags=("heteroscedastic_noise", "aleatoric_uq"),
        maturity="Core",
        aleatoric="yes",
        calibration="partial",
    ),
    MethodMetadata(
        name="MultivariateGaussianLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.MultivariateGaussianLoss",
        task_tags=("multi_target", "correlated_targets"),
        maturity="Strong",
        multi_target="yes",
        aleatoric="yes",
        calibration="partial",
    ),
    MethodMetadata(
        name="GaussianLatentForwardObservationNLLLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.GaussianLatentForwardObservationNLLLoss",
        task_tags=("forward_observation", "measurement_noise", "quadrature"),
        maturity="Available",
        multi_target="no",
        non_gaussian="partial",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Scalar latent Gaussian integrated through a nonlinear observation map "
            "by finite Gauss-Hermite quadrature."
        ),
    ),
    MethodMetadata(
        name="MarginalizedMultiSourceGaussianNLLLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.MarginalizedMultiSourceGaussianNLLLoss",
        task_tags=("multi_target", "correlated_targets", "missing_labels", "noisy_labels"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="no",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Joint observed-source Gaussian likelihood, exact only for the supplied "
            "linearized observation model; does not independently establish calibration."
        ),
    ),
    MethodMetadata(
        name="RobustMultiSourceGaussianNLLLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.RobustMultiSourceGaussianNLLLoss",
        task_tags=("multi_target", "correlated_targets", "missing_labels", "robust"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="partial",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Normalized measurement-block outlier mixture for one shared latent; "
            "enumeration is bounded and cross-block noise covariance is rejected."
        ),
    ),
    MethodMetadata(
        name="LowRankGaussianLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.LowRankGaussianLoss",
        task_tags=("multi_target", "scalability"),
        maturity="Strong",
        multi_target="yes",
        aleatoric="yes",
        calibration="partial",
    ),
    MethodMetadata(
        name="MarginalizedNuisanceGaussianNLLLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.MarginalizedNuisanceGaussianNLLLoss",
        task_tags=("sequence", "known_noise", "nuisance_marginalization", "missing_labels"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="no",
        aleatoric="partial",
        calibration="partial",
        notes=(
            "Exact Gaussian NLL of [B, N] rows with known per-sample precision and a linear "
            "nuisance (continuum, baseline, calibration polynomial) integrated out by "
            "Woodbury: one m x m Cholesky per row, exact masking, flat priors as the "
            "restricted likelihood (fail closed when unidentified). "
            "marginalize_linear_nuisance also returns the posterior nuisance and the "
            "conditional residual. Noise is known, not learned."
        ),
    ),
    MethodMetadata(
        name="KnownCovarianceGaussianNLL",
        family="probabilistic_loss",
        public_path="torchregress.losses.KnownCovarianceGaussianNLL",
        task_tags=("multi_target", "known_noise", "missing_labels", "calibration"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="no",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Exact Gaussian NLL of [B, D] residuals under a per-row known covariance (dense or "
            "diagonal) plus a model covariance diag(s^2) + U U^T that is learned (fractional "
            "(a*y)^2 + b^2 or constant scatter, fractional or constant low-rank factor) and/or "
            "predicted per row. Equilibrated batched Cholesky, exact marginalisation of masked "
            "dimensions, opt-in reported jitter; known_covariance_gaussian_nll returns chi2, "
            "log-det, dof and whitened residuals for calibration diagnostics. O(D^3) per row."
        ),
    ),
    MethodMetadata(
        name="StructuralSimilarity1dLoss",
        family="point_loss",
        public_path="torchregress.losses.StructuralSimilarity1dLoss",
        task_tags=("sequence", "shape_similarity", "missing_labels"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="partial",
        calibration="no",
        ood_support="no",
        notes=(
            "1 - SSIM along the last dim of [..., N] sequences with masked/weighted local "
            "moments (normalised convolution) and coverage-based window exclusion; matches "
            "torchmetrics on [B, 1, N, 1] with padding='reflect'. A similarity index, not a "
            "likelihood: no noise model, depends on data_range, insensitive to local "
            "gain/offset. Pair with a likelihood loss for calibrated fits."
        ),
    ),
    MethodMetadata(
        name="QuantileLoss",
        family="quantile",
        public_path="torchregress.losses.QuantileLoss",
        task_tags=("prediction_intervals", "non_gaussian"),
        maturity="Core",
        non_gaussian="yes",
        calibration="yes",
    ),
    MethodMetadata(
        name="MultiQuantileLoss",
        family="quantile",
        public_path="torchregress.losses.MultiQuantileLoss",
        task_tags=("prediction_intervals", "non_gaussian", "multi_quantile"),
        maturity="Strong",
        non_gaussian="yes",
        calibration="yes",
        notes="Multi-quantile loss; multiple quantile predictions per target dimension.",
    ),
    MethodMetadata(
        name="ExpectileLoss",
        family="expectile",
        public_path="torchregress.losses.ExpectileLoss",
        task_tags=("prediction_intervals", "non_gaussian", "expectile"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Asymmetric least-squares expectile estimation; L2 analog of quantile regression.",
    ),
    MethodMetadata(
        name="MultiExpectileLoss",
        family="expectile",
        public_path="torchregress.losses.MultiExpectileLoss",
        task_tags=("prediction_intervals", "non_gaussian", "multi_expectile"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Simultaneous multi-expectile loss for distribution-free interval estimation.",
    ),
    MethodMetadata(
        name="ConformalLoss",
        family="conformal",
        public_path="torchregress.losses.ConformalLoss",
        task_tags=("coverage_guarantees", "calibration"),
        maturity="Core",
        non_gaussian="yes",
        calibration="yes",
        decomposition="no",
        notes="Coverage guarantees, not epistemic/aleatoric decomposition.",
    ),
    MethodMetadata(
        name="UACQR",
        family="conformal",
        public_path="torchregress.losses.UACQR",
        task_tags=("coverage_guarantees", "calibration", "heteroscedastic_noise"),
        maturity="Available",
        non_gaussian="yes",
        calibration="yes",
        notes="CQR with nonconformity scores divided by predicted quantile band width.",
    ),
    MethodMetadata(
        name="DensityConformal",
        family="conformal",
        public_path="torchregress.losses.DensityConformal",
        task_tags=("coverage_guarantees", "density_conformal", "imbalance"),
        maturity="Available",
        non_gaussian="yes",
        calibration="yes",
        imbalance="yes",
        notes="Density-adaptive conformal intervals for long-tail target regions.",
    ),
    MethodMetadata(
        name="PrevalenceAdjustedCP",
        family="conformal",
        public_path="torchregress.losses.PrevalenceAdjustedCP",
        task_tags=("coverage_guarantees", "density_conformal", "imbalance"),
        maturity="Available",
        non_gaussian="yes",
        calibration="yes",
        imbalance="yes",
        notes="Group-prevalence adjusted conformal intervals for rare-target coverage.",
    ),
    MethodMetadata(
        name="MonteCarloConformal",
        family="conformal",
        public_path="torchregress.losses.MonteCarloConformal",
        task_tags=("coverage_guarantees", "density_conformal", "epistemic_uq"),
        maturity="Available",
        non_gaussian="yes",
        calibration="yes",
        epistemic="partial",
        notes="Conformal on MC predictive samples with uncertainty-normalized residual scores.",
    ),
    MethodMetadata(
        name="SLSConformal",
        family="conformal",
        public_path="torchregress.losses.SLSConformal",
        task_tags=("coverage_guarantees", "multimodal", "calibration"),
        maturity="Available",
        multimodal="yes",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "Conformal prediction regions using Super-Level-Set regression frontiers; "
            "torchregress.joint.SLSRegion exposes them as a JointRegion (exact volume, "
            "uniform draws, corner plots, diagnostics)."
        ),
    ),
    MethodMetadata(
        name="SplitConformal",
        family="conformal",
        public_path="torchregress.losses.SplitConformal",
        task_tags=("coverage_guarantees", "calibration", "baseline"),
        maturity="Core",
        non_gaussian="yes",
        calibration="yes",
        notes="Standard split conformal prediction with finite-sample coverage guarantees.",
    ),
    MethodMetadata(
        name="CQR",
        family="conformal",
        public_path="torchregress.losses.CQR",
        task_tags=("coverage_guarantees", "calibration", "heteroscedastic_noise"),
        maturity="Strong",
        non_gaussian="yes",
        calibration="yes",
        notes="Conformalized Quantile Regression: adapts interval width to heteroscedasticity.",
    ),
    MethodMetadata(
        name="CTI",
        family="conformal",
        public_path="torchregress.losses.CTI",
        task_tags=("coverage_guarantees", "calibration", "distributional"),
        maturity="Available",
        non_gaussian="yes",
        calibration="yes",
        notes="Conditional Tightness Indicator for distributional conformal prediction.",
    ),
    MethodMetadata(
        name="CVPlus",
        family="conformal",
        public_path="torchregress.losses.CVPlus",
        task_tags=("coverage_guarantees", "calibration", "ensemble"),
        maturity="Available",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "CV+ conformal prediction utilizing out-of-fold residuals "
            "for cross-validation ensembles."
        ),
    ),
    MethodMetadata(
        name="EnsembleBatchCP",
        family="conformal",
        public_path="torchregress.losses.EnsembleBatchCP",
        task_tags=("coverage_guarantees", "calibration", "ensemble"),
        maturity="Available",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "Ensemble Batch CP (EnbPI) using out-of-bag ensemble residuals "
            "to compute conformal intervals."
        ),
    ),
    MethodMetadata(
        name="NoisyTargetGaussianNLL",
        family="uncertain_gt",
        public_path="torchregress.losses.NoisyTargetGaussianNLL",
        task_tags=("uncertain_ground_truth", "noisy_labels", "weak_supervision"),
        maturity="Available",
        non_gaussian="partial",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Adds target-noise variance to predictive variance before NLL scoring; "
            "strongest when probabilistic label uncertainty is genuinely available."
        ),
    ),
    MethodMetadata(
        name="ConsistencyRegLoss",
        family="uncertain_gt",
        public_path="torchregress.losses.ConsistencyRegLoss",
        task_tags=("uncertain_ground_truth", "weak_supervision", "noisy_labels"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Teacher/student consistency regularization with regression base loss.",
    ),
    MethodMetadata(
        name="PseudoLabelNLL",
        family="uncertain_gt",
        public_path="torchregress.losses.PseudoLabelNLL",
        task_tags=("uncertain_ground_truth", "weak_supervision", "noisy_labels"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Blends observed labels and pseudo-labels with confidence weighting.",
    ),
    MethodMetadata(
        name="PseudoLabelConsistencyLoss",
        family="uncertain_gt",
        public_path="torchregress.losses.PseudoLabelConsistencyLoss",
        task_tags=("uncertain_ground_truth", "weak_supervision", "semi_supervised"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Composite point-regression loss for pseudo-label and teacher-consistency training.",
    ),
    MethodMetadata(
        name="TransformedTargetLoss",
        family="target_transform",
        public_path="torchregress.losses.TransformedTargetLoss",
        task_tags=("target_transform", "skewed_targets"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Base class for target-transformed losses; any forward/inverse transform pair.",
    ),
    MethodMetadata(
        name="LogTransformLoss",
        family="target_transform",
        public_path="torchregress.losses.LogTransformLoss",
        task_tags=("target_transform", "skewed_targets"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Positive-support log-space loss for multiplicative noise and strong right skew.",
    ),
    MethodMetadata(
        name="BoxCoxTransformLoss",
        family="target_transform",
        public_path="torchregress.losses.BoxCoxTransformLoss",
        task_tags=("target_transform", "skewed_targets"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Tunable positive-support power transform for skewed targets.",
    ),
    MethodMetadata(
        name="SqrtTransformLoss",
        family="target_transform",
        public_path="torchregress.losses.SqrtTransformLoss",
        task_tags=("target_transform", "skewed_targets"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Square-root-space loss for count-like or moderate variance-growth targets.",
    ),
    MethodMetadata(
        name="YeoJohnsonTransformLoss",
        family="target_transform",
        public_path="torchregress.losses.YeoJohnsonTransformLoss",
        task_tags=("target_transform", "skewed_targets"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Signed-target power transform when Box-Cox/log are invalid.",
    ),
    MethodMetadata(
        name="PredictionPoweredInference",
        family="inference",
        public_path="torchregress.inference.ppi_mean_ci",
        task_tags=("inference", "limited_labels", "population_estimation"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes=(
            "Frequentist population/parameter inference layer that combines "
            "small labeled sets with larger prediction-only sets."
        ),
    ),
    MethodMetadata(
        name="dr_ate",
        family="causal",
        public_path="torchregress.causal.dr_ate",
        task_tags=("causal_inference", "ate", "selection_bias"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Cross-fitted doubly-robust ATE with overlap diagnostics and robust CI.",
    ),
    MethodMetadata(
        name="dr_cate",
        family="causal",
        public_path="torchregress.causal.dr_cate",
        task_tags=("causal_inference", "cate", "selection_bias"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Cross-fitted DR pseudo-outcome regression for heterogeneous treatment effects.",
    ),
    MethodMetadata(
        name="OrdinalCrossEntropyLoss",
        family="ordinal",
        public_path="torchregress.losses.OrdinalCrossEntropyLoss",
        task_tags=("ordinal", "ordered_targets"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes=(
            "Class-logit baseline for ordered targets; also accepts soft bin targets "
            "for ambiguous labels and soft pseudo labels."
        ),
    ),
    MethodMetadata(
        name="CumulativeLinkLoss",
        family="ordinal",
        public_path="torchregress.losses.CumulativeLinkLoss",
        task_tags=("ordinal", "ordered_targets", "calibration"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes=(
            "Cumulative-threshold objective with K-1 logits for ordinal labels or "
            "soft ordered-bin PMFs."
        ),
    ),
    MethodMetadata(
        name="CensoredGaussianNLLLoss",
        family="censored",
        public_path="torchregress.losses.CensoredGaussianNLLLoss",
        task_tags=("censored", "interval_censored", "survival_regression"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Gaussian censored likelihood for left/right/interval-censored targets.",
    ),
    MethodMetadata(
        name="CensoredQuantileLoss",
        family="censored",
        public_path="torchregress.losses.CensoredQuantileLoss",
        task_tags=("censored", "interval_censored", "non_gaussian"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Quantile-style objective for censored and bounded target intervals.",
    ),
    MethodMetadata(
        name="AFTLoss",
        family="censored",
        public_path="torchregress.losses.AFTLoss",
        task_tags=("censored", "interval_censored", "survival_regression"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Log-normal accelerated failure-time objective with censoring support.",
    ),
    MethodMetadata(
        name="PoissonDevianceLoss",
        family="poisson",
        public_path="torchregress.losses.PoissonDevianceLoss",
        task_tags=("count_data", "non_gaussian", "poisson"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Poisson deviance (negative log-likelihood) for count targets with variance = mean.",
    ),
    MethodMetadata(
        name="PoissonLikelihoodRatioLoss",
        family="poisson",
        public_path="torchregress.losses.PoissonLikelihoodRatioLoss",
        task_tags=("count_data", "non_gaussian", "poisson", "ablation"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Poisson likelihood-ratio loss for model comparison and ablation studies.",
    ),
    MethodMetadata(
        name="NegativeBinomialNLLLoss",
        family="poisson",
        public_path="torchregress.losses.NegativeBinomialNLLLoss",
        task_tags=("count_data", "non_gaussian", "overdispersion"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Negative Binomial NLL for overdispersed count data with variance = mu + mu^2/r.",
    ),
    MethodMetadata(
        name="ZeroInflatedPoissonNLLLoss",
        family="poisson",
        public_path="torchregress.losses.ZeroInflatedPoissonNLLLoss",
        task_tags=("count_data", "non_gaussian", "zero_inflated"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Zero-inflated Poisson NLL for count data with excess zeros.",
    ),
    MethodMetadata(
        name="TweedieLoss",
        family="tweedie",
        public_path="torchregress.losses.TweedieLoss",
        task_tags=("tweedie", "non_gaussian", "positive_targets", "compound_poisson"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Tweedie loss; variance ∝ mean^p (1<p<2 for compound Poisson-gamma).",
    ),
    MethodMetadata(
        name="GammaLoss",
        family="tweedie",
        public_path="torchregress.losses.GammaLoss",
        task_tags=("tweedie", "non_gaussian", "positive_targets", "right_skewed"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Gamma NLL for positive, right-skewed continuous targets (Tweedie p=2).",
    ),
    MethodMetadata(
        name="InverseGaussianLoss",
        family="tweedie",
        public_path="torchregress.losses.InverseGaussianLoss",
        task_tags=("tweedie", "non_gaussian", "positive_targets"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Inverse Gaussian NLL for positive targets; variance ∝ mean^3 (Tweedie p=3).",
    ),
    MethodMetadata(
        name="CompoundPoissonLoss",
        family="tweedie",
        public_path="torchregress.losses.CompoundPoissonLoss",
        task_tags=("tweedie", "non_gaussian", "zero_inflated", "positive_targets"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Compound Poisson-gamma loss for mixed zero-inflated continuous positive targets.",
    ),
    MethodMetadata(
        name="EvidentialRegressionLoss",
        family="evidential",
        public_path="torchregress.losses.EvidentialRegressionLoss",
        task_tags=("uq_decomposition", "single_pass", "evidential"),
        maturity="Available",
        epistemic="yes",
        aleatoric="yes",
        decomposition="yes",
        calibration="partial",
        notes="NIG evidential regression; single-pass aleatoric and epistemic uncertainty.",
    ),
    MethodMetadata(
        name="PoissonGaussianLoss",
        family="poisson_gaussian",
        public_path="torchregress.losses.PoissonGaussianLoss",
        task_tags=("count_data", "non_gaussian", "noisy_counts"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Poisson shot noise convolved with Gaussian read noise (detector likelihood).",
    ),
    MethodMetadata(
        name="PoissonGaussianContaminationMixtureLoss",
        family="poisson_gaussian",
        public_path="torchregress.losses.PoissonGaussianContaminationMixtureLoss",
        task_tags=("count_data", "non_gaussian", "mixture", "noisy_counts"),
        maturity="Available",
        non_gaussian="yes",
        multimodal="yes",
        calibration="partial",
        notes="Two-component Poisson/Gaussian mixture; not the shot-plus-read-noise model.",
    ),
    MethodMetadata(
        name="EnhancedPoissonGaussianContaminationMixtureLoss",
        family="poisson_gaussian",
        public_path="torchregress.losses.EnhancedPoissonGaussianContaminationMixtureLoss",
        task_tags=("count_data", "non_gaussian", "mixture", "noisy_counts"),
        maturity="Available",
        non_gaussian="yes",
        multimodal="yes",
        calibration="partial",
        notes="Two-component Poisson/Gaussian mixture with gain, offset and learnable noise.",
    ),
    MethodMetadata(
        name="PoissonGaussianLikelihoodRatioLoss",
        family="poisson_gaussian",
        public_path="torchregress.losses.PoissonGaussianLikelihoodRatioLoss",
        task_tags=("count_data", "non_gaussian", "mixture", "ablation"),
        maturity="Available",
        non_gaussian="yes",
        calibration="partial",
        notes="Poisson-Gaussian likelihood-ratio loss for model comparison and hypothesis testing.",
    ),
    MethodMetadata(
        name="BoundedHead",
        family="constraints",
        public_path="torchregress.constraints.BoundedHead",
        task_tags=("constraints", "bounded_outputs"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Enforces bounded output support via sigmoid scaling.",
    ),
    MethodMetadata(
        name="NonCrossingSort",
        family="constraints",
        public_path="torchregress.constraints.NonCrossingSort",
        task_tags=("constraints", "ordered_outputs"),
        maturity="Available",
        non_gaussian="partial",
        calibration="partial",
        notes="Post-head sorting transform to remove crossing violations.",
    ),
    MethodMetadata(
        name="RelativeSurveySplineHead",
        family="observation_mapping",
        public_path="torchregress.calibration.RelativeSurveySplineHead",
        task_tags=("multi_source", "relative_bias", "correlated_targets"),
        maturity="Available",
        non_gaussian="no",
        calibration="partial",
        notes="Fixed per-target zero-sum gauge; does not identify an absolute scale.",
    ),
    MethodMetadata(
        name="CommonScaleSplineHead",
        family="observation_mapping",
        public_path="torchregress.calibration.CommonScaleSplineHead",
        task_tags=("multi_source", "common_bias"),
        maturity="Available",
        calibration="partial",
        notes="Common correction requires independent anchoring for physical interpretation.",
    ),
    MethodMetadata(
        name="ConditionBiasHead",
        family="observation_mapping",
        public_path="torchregress.calibration.ConditionBiasHead",
        task_tags=("multi_source", "conditional_bias"),
        maturity="Available",
        calibration="partial",
        notes="Source-specific condition correction centered at a reference condition.",
    ),
    MethodMetadata(
        name="VarianceTemperatureScaler",
        family="calibration_transform",
        public_path="torchregress.calibration.VarianceTemperatureScaler",
        task_tags=("calibration", "posthoc_calibration"),
        maturity="Available",
        calibration="yes",
        notes="Scalar variance temperature fitted by NLL minimization.",
    ),
    MethodMetadata(
        name="ConformalRegressor",
        family="conformal",
        public_path="torchregress.estimators.ConformalRegressor",
        task_tags=("coverage_guarantees", "prediction_intervals", "calibration"),
        maturity="Available",
        multi_target="no",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "Experimental sklearn-style wrapper (may change in 0.4): split, normalized, CQR, "
            "CV+ and Jackknife+ intervals on any base (scikit-learn, LightGBM, torch module, "
            "TabularFit) through SplitConformal / CQR / CVPlus; parity with MAPIE on shared "
            "bases is tested."
        ),
    ),
    MethodMetadata(
        name="CalibratedRegressor",
        family="calibration_transform",
        public_path="torchregress.estimators.CalibratedRegressor",
        task_tags=("calibration", "posthoc_calibration", "prediction_intervals"),
        maturity="Available",
        multi_target="no",
        calibration="yes",
        notes=(
            "Experimental wrapper (may change in 0.4): variance temperature (optionally with an "
            "isotonic mean map) fitted on a held-out split for any Gaussian-output base; "
            "optional conformal intervals."
        ),
    ),
    MethodMetadata(
        name="calibrated_deep_ensemble",
        family="ensemble",
        public_path="torchregress.estimators.calibrated_deep_ensemble",
        task_tags=("uq_decomposition", "epistemic_uq", "aleatoric_uq", "calibration", "tabular"),
        maturity="Available",
        multi_target="no",
        epistemic="yes",
        aleatoric="yes",
        decomposition="partial",
        calibration="yes",
        notes=(
            "Experimental one-call recipe (may change in 0.4): Gaussian TabularMLP ensemble with "
            "mixture moments, variance temperature on a held-out carve and optional conformal "
            "intervals. Evidence so far is synthetic."
        ),
    ),
    MethodMetadata(
        name="IsotonicMeanCalibrator",
        family="calibration_transform",
        public_path="torchregress.calibration.IsotonicMeanCalibrator",
        task_tags=("calibration", "posthoc_calibration"),
        maturity="Available",
        calibration="yes",
        notes="Monotonic regression map for mean prediction calibration.",
    ),
    MethodMetadata(
        name="PITCalibrator",
        family="calibration_transform",
        public_path="torchregress.calibration.PITCalibrator",
        task_tags=("calibration", "posthoc_calibration", "distribution_calibration"),
        maturity="Available",
        calibration="yes",
        notes="Empirical CDF remapping for PIT distribution calibration.",
    ),
    MethodMetadata(
        name="MixtureDensityLoss",
        family="mdn",
        public_path="torchregress.losses.MixtureDensityLoss",
        task_tags=("multimodal", "non_gaussian", "multi_target"),
        maturity="Available",
        multimodal="yes",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="yes",
        decomposition="no",
        notes=(
            "Gaussian components by default; df < inf gives multivariate Student-t "
            "components (df fixed or learned) through StudentTMixture. "
            "Single-model mixture predictive spread is not epistemic/aleatoric "
            "decomposition; use MDNEnsembleModel for model-disagreement signals."
        ),
    ),
    MethodMetadata(
        name="StudentTMixture",
        family="mdn",
        public_path="torchregress.losses.StudentTMixture",
        task_tags=("multimodal", "non_gaussian", "multi_target", "missing_labels", "censored"),
        maturity="Available",
        multimodal="yes",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Batched mixture of multivariate Student-t (df = inf is Gaussian) with "
            "components folded into the batch: masked log densities, noisy linear "
            "observations with per-component designs (Gaussian noise treated inside "
            "the t), exact Student-t censored limits, conditioning on a measured "
            "coordinate, exact marginal CDF and quantiles, sampling and moments."
        ),
    ),
    MethodMetadata(
        name="NoiseAwareDensityLoss",
        family="density_loss",
        public_path="torchregress.losses.NoiseAwareDensityLoss",
        task_tags=("noisy_labels", "conditional_density", "measurement_model"),
        maturity="Available",
        multimodal="partial",
        non_gaussian="yes",
        aleatoric="yes",
        notes=(
            "Known Gaussian label-error convolution: exact diagonal MDN, scalar-flow "
            "quadrature, otherwise Monte Carlo. Joint densities require complete target "
            "vectors or whole-row masks; no latent-truth calibration guarantee."
        ),
    ),
    MethodMetadata(
        name="BinnedDensityLoss",
        family="density_loss",
        public_path="torchregress.losses.BinnedDensityLoss",
        task_tags=("scalar_targets", "conditional_density", "soft_targets"),
        maturity="Available",
        multi_target="no",
        multimodal="yes",
        non_gaussian="yes",
        aleatoric="yes",
        notes=(
            "Finite-bin scalar distribution with uniform within-bin sampling/CDF. "
            "Gaussian-smoothed target cross-entropy is not a measurement marginal "
            "likelihood or deconvolution estimator."
        ),
    ),
    MethodMetadata(
        name="JointBinnedDensityLoss",
        family="density_loss",
        public_path="torchregress.losses.JointBinnedDensityLoss",
        task_tags=("multi_target", "conditional_density", "soft_targets", "low_dimensional"),
        maturity="Available",
        multi_target="yes",
        multimodal="yes",
        non_gaussian="yes",
        aleatoric="yes",
        notes=(
            "Exact joint histogram over low-dimensional multi-target bins with uniform "
            "within-cell density/CDF/sampling; Gaussian-smoothed soft targets. Cost grows "
            "as product of per-target bins (hard cap max_joint_bins=4096); not a "
            "deconvolved measurement likelihood."
        ),
    ),
    MethodMetadata(
        name="UncertaintyAwareConR",
        family="representation_regularizer",
        public_path="torchregress.losses.UncertaintyAwareConR",
        task_tags=("imbalanced_regression", "noisy_labels", "scalar_targets"),
        maturity="Available",
        multi_target="no",
        calibration="no",
        imbalance="yes",
        notes=(
            "Scalar Gaussian-error interval probabilities soften ConR memberships; "
            "zero errors recover the hard objective. No multivariate radial-noise "
            "approximation or calibrated predictive uncertainty."
        ),
    ),
    MethodMetadata(
        name="GaussianCopulaSplineHead",
        family="flow",
        public_path="torchregress.models.GaussianCopulaSplineHead",
        task_tags=("multi_target", "correlated_targets", "missing_labels", "conditional_density"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Joint conditional spline flow with a Gaussian copula; intrinsic arbitrary-mask "
            "marginals are exact, while Gaussian-error convolution uses finite quadrature. "
            "torchregress.joint.CopulaSplineJoint wraps it for the joint API (latent map, "
            "exact masks)."
        ),
    ),
    MethodMetadata(
        name="MarginalContrastiveDensity",
        family="flow",
        public_path="torchregress.models.MarginalContrastiveDensity",
        task_tags=("multi_target", "correlated_targets", "conditional_density"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "MCD (Meziani et al. 2022): p(y|x) = p(y) r(x, y) from an unconditional flow and "
            "a CNRE ratio classifier; Monte-Carlo-normalized log-density and "
            "importance-resampled samples, whose effective sample size drops when p(y|x) "
            "is much narrower than p(y). Baseline for flow heads."
        ),
    ),
    MethodMetadata(
        name="NormalizingFlowMap",
        family="flow_map",
        public_path="torchregress.models.NormalizingFlowMap",
        task_tags=("multimodal", "multi_target", "conditional_density", "flow_map"),
        maturity="Available",
        multimodal="yes",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Time-conditioned invertible flow map with exact endpoint likelihood and "
            "few-step transport; arch='coupling' or 'tarflow'. Tabular instantiation, "
            "not the full image-scale autoregressive NFM; no built-in label-noise model."
        ),
    ),
    MethodMetadata(
        name="ConformalizedDensity",
        family="conformal",
        public_path="torchregress.losses.ConformalizedDensity",
        task_tags=("conformal", "density", "calibration", "multimodal"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "Split-conformal level sets for any -log p(y|x) score; scalar intervals via "
            "CTI grid inversion, multi-target level-set membership. Valid marginal coverage, "
            "not conditional coverage."
        ),
    ),
    MethodMetadata(
        name="ContrastiveFlowConformal",
        family="conformal",
        public_path="torchregress.losses.ContrastiveFlowConformal",
        task_tags=("conformal", "contrastive", "density", "calibration"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "Conformal level sets around a ContrastiveFlowLoss positive density; "
            "coverage is split-conformal, not a likelihood-ratio calibration."
        ),
    ),
    MethodMetadata(
        name="WaldoConformal",
        family="conformal",
        public_path="torchregress.losses.WaldoConformal",
        task_tags=("conformal", "calibration", "confidence_regions", "multi_target"),
        maturity="Available",
        multi_target="yes",
        calibration="yes",
        notes=(
            "WALD-statistic Neyman-inversion regions from conditional mean/covariance; "
            "binned critical values approximate WALDO's quantile regression. Valid "
            "marginal coverage; conditional coverage depends on critical-value fit."
        ),
    ),
    MethodMetadata(
        name="WaldoPosteriorCalibrator",
        family="conformal",
        public_path="torchregress.losses.WaldoPosteriorCalibrator",
        task_tags=("conformal", "calibration", "posterior", "confidence_regions"),
        maturity="Available",
        multi_target="yes",
        calibration="yes",
        notes=(
            "WALD regions using conditional moments estimated from predictive samples "
            "(flows/ensembles); supports joint multi-target regions."
        ),
    ),
    MethodMetadata(
        name="WaldoDensityConformal",
        family="conformal",
        public_path="torchregress.losses.WaldoDensityConformal",
        task_tags=("conformal", "calibration", "conditional_density", "confidence_regions"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "Simulator-free WALDO adaptation for any conditional-density sampler: "
            "moments estimated from samples, split-conformal calibration on held-out "
            "targets. Marginal coverage; binned critical values approximate conditional "
            "coverage. Not the full simulator-based WALDO guarantee."
        ),
    ),
    MethodMetadata(
        name="WaldoCriticalValueRegressor",
        family="conformal",
        public_path="torchregress.losses.WaldoCriticalValueRegressor",
        task_tags=("conformal", "calibration", "confidence_regions", "heteroscedastic"),
        maturity="Available",
        multi_target="yes",
        calibration="yes",
        notes=(
            "Dependency-free local quantile approximation to WALDO's critical-value "
            "function, learned from held-out scores instead of simulator draws. "
            "Simulator-free local approximation; not the original conditional guarantee."
        ),
    ),
    MethodMetadata(
        name="NeymanConfidenceSet",
        family="neyman_construction",
        public_path="torchregress.inference.NeymanConfidenceSet",
        task_tags=(
            "parameter_estimation",
            "confidence_regions",
            "calibration",
            "simulation_based_inference",
            "heteroscedastic",
            "imbalance",
        ),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        calibration="yes",
        imbalance="partial",
        notes=(
            "LF2I Neyman construction {theta : lambda(theta; x) <= C(theta)} for any test "
            "statistic (likelihood ratio, WALDO, ...). CriticalValueRegressor learns "
            "C(theta) by non-crossing multi-level quantile regression (MLP) or a k-NN "
            "finite-sample quantile on labelled calibration pairs, so coverage targets every "
            "theta independently of the calibration population; binned_conditional_coverage "
            "and smooth_conditional_coverage flag regions below nominal. Approximate: "
            "accuracy is limited where calibration data are sparse."
        ),
    ),
    MethodMetadata(
        name="JointRegressor",
        family="joint_distribution",
        public_path="torchregress.joint.JointRegressor",
        task_tags=(
            "multi_target",
            "correlated_targets",
            "conditional_density",
            "coverage_guarantees",
            "missing_targets",
        ),
        maturity="Available",
        multimodal="yes",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="yes",
        calibration="yes",
        notes=(
            "Joint predictive p(y | x) for y in R^d from arrays: Gaussian (full or low-rank), "
            "mixture, conditional-flow and Sklar heads on standardised targets (Sklar: "
            "quantile- or mixture-network marginals, whichever has the better held-out "
            "marginal log score), stacked by "
            "held-out log score, per-target scale recalibration, and conformal regions with "
            "finite-sample marginal (not per-x) coverage under exchangeability. NaN targets "
            "are integrated out exactly by the Gaussian and mixture heads. method='energy' is "
            "an engression generator trained by the energy score (draws only, no log score, "
            "not stacked; sample-ball regions). cv=K cross-fits for small data: K fold "
            "models, out-of-fold stacking and recalibration, an averaged predictive and "
            "cross-conformal regions (CrossConformalRegion; coverage >= 1 - 2 alpha - "
            "O(K/N) proved, Barber et al. 2021, not 1 - alpha). Stacking weights are "
            "not a posterior (same EM as DensityEnsemble.fit_weights). Related shipped classes: "
            "MultivariateGaussianLoss / LowRankGaussianLoss / MixtureDensityLoss / "
            "NormalizingFlowLoss (the head losses), DensityEnsemble; every multi-target head, "
            "loss and ensemble enters the joint API through torchregress.joint.as_joint."
        ),
    ),
    MethodMetadata(
        name="SklarJoint",
        family="joint_distribution",
        public_path="torchregress.joint.SklarJoint",
        task_tags=("multi_target", "correlated_targets", "conditional_density", "copula"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="yes",
        calibration="partial",
        notes=(
            "Any per-target marginals (Gaussian, Gaussian mixture, quantile grid, histogram, "
            "draws) joined by a "
            "density on normal scores: a valid joint density for any score model. Dependence "
            "ladder IndependenceDependence / SchaakeShuffle / GaussianCopula / "
            "ConditionalGaussianCopula / MixtureDependence / FlowDependence, chosen by "
            "select_dependence on "
            "held-out out-of-fold scores (lowest rung within 2 paired standard errors of the "
            "best, never below independence). Score models with drifting marginals also "
            "reshape the marginals (Dependence.marginal_drift). Related shipped class: "
            "GaussianCopulaSplineHead (Gaussian copula with spline marginals, trained end to "
            "end)."
        ),
    ),
    MethodMetadata(
        name="JointConformal",
        family="conformal",
        public_path="torchregress.joint.JointConformal",
        task_tags=("coverage_guarantees", "multi_target", "prediction_regions", "missing_targets"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "Split conformal regions for any JointPredictive with P(Y in R(X)) >= 1 - alpha "
            "under exchangeability (marginal over x): density, HPD, latent-ball, Mahalanobis, "
            "max-residual (joint box) and sample-ball scores; weighted (covariate shift with "
            "the true likelihood ratio) and Mondrian variants; missing calibration targets via "
            "the chi-square-mapped Mahalanobis score; closed-form or importance-sampled volumes. "
            "Thresholds from finite_sample_quantile and the weighted helper of "
            "losses.conformal: same rule as the raw-tensor MultivariateScoreConformal "
            "(Mahalanobis / NLL) and ConformalizedDensity (density level sets); "
            "MultiTargetConformal is per-target with no joint guarantee."
        ),
    ),
    MethodMetadata(
        name="ScaleRecalibrator",
        family="calibration_transform",
        public_path="torchregress.joint.ScaleRecalibrator",
        task_tags=("calibration", "posthoc_calibration", "multi_target"),
        maturity="Available",
        multi_target="yes",
        calibration="yes",
        notes=(
            "One scale factor per target about the predictive mean (variance or held-out NLL "
            "objective) for any joint predictive; dependence kept. Fixes global over- or "
            "under-dispersion only; no finite-sample guarantee. Univariate counterpart: "
            "VarianceTemperatureScaler."
        ),
    ),
    MethodMetadata(
        name="LatentRecalibrator",
        family="calibration_transform",
        public_path="torchregress.joint.LatentRecalibrator",
        task_tags=("calibration", "posthoc_calibration", "multi_target"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "Latent recalibration (Dheur and Ben Taieb, NeurIPS 2025): a radial map of the "
            "latent space of a Gaussian or flow predictive so the latent norm follows its "
            "calibration distribution; keeps a density and a latent map. Corrects the norm, not "
            "the direction; measured by latent_calibration_error."
        ),
    ),
    MethodMetadata(
        name="MarginalRecalibrator",
        family="calibration_transform",
        public_path="torchregress.joint.MarginalRecalibrator",
        task_tags=("calibration", "posthoc_calibration", "multi_target", "coverage_guarantees"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        calibration="yes",
        notes=(
            "Per-target conformal calibrators (split conformal predictive systems) with the "
            "base dependence kept: finite-sample probabilistic calibration of each target at "
            "the knot levels, marginal over x; nothing about joint calibration. Exact density "
            "for a GaussianJoint, draws-only otherwise. Univariate counterpart: PITCalibrator."
        ),
    ),
    MethodMetadata(
        name="FlowMatchingMLP",
        family="flow_matching",
        public_path="torchregress.models.FlowMatchingMLP",
        task_tags=("multimodal", "multi_target", "conditional_density", "sampling"),
        maturity="Available",
        multimodal="yes",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="partial",
        calibration="partial",
        notes=(
            "OT-CFM velocity field with a short Euler sampler. No exact likelihood; "
            "use sample-based CRPS/energy/coverage/PIT, or an ODE likelihood if NLL is required."
        ),
    ),
    MethodMetadata(
        name="NormalizingFlowLoss",
        family="flow",
        public_path="torchregress.losses.NormalizingFlowLoss",
        task_tags=("multimodal", "non_gaussian", "multi_target"),
        maturity="Available",
        multimodal="yes",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="yes",
        decomposition="partial",
        notes="Optional dependency (`zuko`); often compared after MDN baselines.",
    ),
    MethodMetadata(
        name="SLSLoss",
        family="flow",
        public_path="torchregress.losses.SLSLoss",
        task_tags=("multimodal", "non_gaussian", "prediction_intervals"),
        maturity="Available",
        multimodal="yes",
        non_gaussian="yes",
        notes=(
            "Super-Level-Set Regression. Estimates minimum-volume prediction regions using "
            "strictly volume-preserving flows. Zero external dependencies."
        ),
    ),
    MethodMetadata(
        name="ContrastiveFlowLoss",
        family="flow",
        public_path="torchregress.losses.ContrastiveFlowLoss",
        task_tags=("parameter_estimation", "domain_shift", "simulation_based_inference"),
        maturity="Available",
        multimodal="yes",
        multi_target="yes",
        non_gaussian="yes",
        aleatoric="yes",
        decomposition="partial",
        calibration="partial",
        notes=(
            "InfoNCE-style contrastive likelihood-ratio ranking over flow log-densities; "
            "temperature=1 and margin=0 is the likelihood-ratio regime, otherwise the "
            "scores are tempered rankings. Distinct from the Elsharkawy-Kahn contrastive "
            "normalizing-flow density-shaping method. For classifier-based NRE see "
            "NeuralRatioLoss."
        ),
    ),
    MethodMetadata(
        name="WifiRatioEnsemble",
        family="likelihood_ratio",
        public_path="torchregress.inference.WifiRatioEnsemble",
        task_tags=(
            "parameter_estimation",
            "simulation_based_inference",
            "likelihood_ratio",
            "confidence_intervals",
        ),
        maturity="Available",
        multi_target="partial",
        non_gaussian="yes",
        epistemic="partial",
        calibration="yes",
        notes=(
            "wifi ensembles (Benevedes & Thaler 2025): log r = w0 + sum_i w_i f_i over frozen "
            "ratio estimators, convex weight fit on held-out data, sandwich covariance; "
            "frequentist error bars on log r(x) and mixture fractions (Gong-Samaniego). Valid "
            "when the member span contains the true log ratio."
        ),
    ),
    MethodMetadata(
        name="MarginalRatioEstimator",
        family="likelihood_ratio",
        public_path="torchregress.inference.MarginalRatioEstimator",
        task_tags=(
            "parameter_estimation",
            "simulation_based_inference",
            "likelihood_ratio",
            "multi_target",
        ),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        calibration="partial",
        notes=(
            "Marginal neural ratio estimation (the marginal half of TMNRE, Miller et al. 2021): "
            "one shared embedding of x and one CNRE ratio head per requested marginal of the "
            "parameters, in-batch negatives (K = half the batch), all marginals on the same "
            "pairs. Nuisance parameters are integrated out by the simulator, so head cost does "
            "not grow with their number. No truncation or sequential rounds; amortised over "
            "the training prior. posterior() returns a RatioPosterior."
        ),
    ),
    MethodMetadata(
        name="RatioPosterior",
        family="likelihood_ratio",
        public_path="torchregress.inference.RatioPosterior",
        task_tags=(
            "parameter_estimation",
            "simulation_based_inference",
            "likelihood_ratio",
            "multi_target",
        ),
        maturity="Available",
        multi_target="yes",
        non_gaussian="yes",
        calibration="partial",
        notes=(
            "JointPredictive p(theta|x) = p(theta) r(theta, x) from any learned log ratio and "
            "prior draws: sampling-importance-resampling with Kish ESS and a low-ESS warning, "
            "Monte-Carlo-normalised log_prob, and normalisation() = E_p[r] (1 for an exact "
            "ratio, the CNRE diagnostic). Works with joint regions, diagnostics and corner "
            "plots; validate with SBC/TARP/HPD calibration."
        ),
    ),
    MethodMetadata(
        name="maximize_score",
        family="likelihood_ratio",
        public_path="torchregress.inference.maximize_score",
        task_tags=(
            "parameter_estimation",
            "simulation_based_inference",
            "likelihood_ratio",
            "confidence_intervals",
        ),
        maturity="Available",
        multimodal="partial",
        multi_target="yes",
        non_gaussian="yes",
        calibration="partial",
        notes=(
            "Estimator-agnostic MLE and profile-likelihood intervals (inference.likelihood: "
            "maximize_score, profile_interval, likelihood_ratio_statistic, wilks_threshold) "
            "for any score log p(x|theta) + c(x): NRE classifier, conditional flow or analytic. "
            "Batched Sobol multistart with topographical start selection and projected Newton "
            "ascent in a box; profile intervals by continuation scan + Illinois root finding "
            "(outermost crossing). Prior-free, so no pull toward the training population; "
            "Wilks thresholds are asymptotic, pass per-row Neyman critical values otherwise."
        ),
    ),
    MethodMetadata(
        name="NeuralRatioLoss",
        family="likelihood_ratio",
        public_path="torchregress.losses.NeuralRatioLoss",
        task_tags=(
            "parameter_estimation",
            "simulation_based_inference",
            "domain_shift",
            "likelihood_ratio",
        ),
        maturity="Available",
        multi_target="partial",
        non_gaussian="partial",
        calibration="partial",
        notes=(
            "Classifier-based neural ratio estimation (binary BCE, multiclass NRE-B, or "
            "bias-free contrastive CNRE with criterion='cnre'). Trains a "
            "classifier to distinguish true (x, theta) pairs from mismatched ones; the "
            "logit estimates log p(x|theta)-log p(x), so argmax over candidate hypotheses "
            "is the MLE and the training label/simulation prior cancels. Needs a reference "
            "prior for the negative contexts; validate with SBC/TARP before trusting "
            "posterior weights."
        ),
    ),
    MethodMetadata(
        name="LatentNN",
        family="eiv",
        public_path="torchregress.algorithms.LatentNN",
        task_tags=("noisy_features", "measurement_error", "latent_input"),
        maturity="Available",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Jointly optimises network parameters and per-sample latent clean inputs "
            "under a Gaussian quadratic penalty. Requires known input noise sigma_x."
        ),
    ),
    MethodMetadata(
        name="RegressionCalibration",
        family="eiv",
        public_path="torchregress.algorithms.RegressionCalibration",
        task_tags=("noisy_features", "measurement_error", "calibration"),
        maturity="Strong",
        noisy_features_eiv="yes",
        calibration="yes",
        notes=(
            "Classical Regression Calibration. Replaces noisy features with their "
            "conditional expectation given the observed features and noise model. "
            "Provides analytical posterior samplers for Gaussian priors."
        ),
    ),
    MethodMetadata(
        name="SIMEX",
        family="eiv",
        public_path="torchregress.algorithms.SIMEX",
        task_tags=("noisy_features", "measurement_error", "simex"),
        maturity="Strong",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Simulation-Extrapolation (SIMEX) algorithm for parameter/estimand-level "
            "bias correction. Adds simulated noise to features and extrapolates back to the "
            "zero-noise limit."
        ),
    ),
    MethodMetadata(
        name="ErrorAwareFeatureEncoder",
        family="eiv",
        public_path="torchregress.algorithms.ErrorAwareFeatureEncoder",
        task_tags=("noisy_features", "measurement_error", "feature_encoding"),
        maturity="Available",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Encodes raw features alongside derived quality signals (log-uncertainty, SNR, "
            "quality-gated features). Lightweight alternative to latent-input optimization."
        ),
    ),
    MethodMetadata(
        name="NoiseAwareRegressor",
        family="eiv",
        public_path="torchregress.algorithms.NoiseAwareRegressor",
        task_tags=("noisy_features", "measurement_error", "feature_encoding"),
        maturity="Available",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Convenience wrapper pairing an ErrorAwareFeatureEncoder with a "
            "configurable prediction backbone for noisy-input regression."
        ),
    ),
    MethodMetadata(
        name="FunctionalEIVLoss",
        family="eiv",
        public_path="torchregress.losses.FunctionalEIVLoss",
        task_tags=("noisy_features", "measurement_error"),
        maturity="Available",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Research/Advanced method. Powerful but ergonomically awkward; explicit "
            "adapters or simpler MC input-noise baselines can be easier to debug in "
            "practice."
        ),
    ),
    MethodMetadata(
        name="InputNoiseAugmentationLoss",
        family="eiv",
        public_path="torchregress.losses.InputNoiseAugmentationLoss",
        task_tags=("noisy_features", "measurement_error", "augmentation"),
        maturity="Strong",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Monte-Carlo input-noise augmentation. Perturbs observed inputs to average the "
            "downstream loss, providing data augmentation and regularization."
        ),
    ),
    MethodMetadata(
        name="LatentMarginalizationLoss",
        family="eiv",
        public_path="torchregress.losses.LatentMarginalizationLoss",
        task_tags=("noisy_features", "measurement_error", "marginalization"),
        maturity="Strong",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Proper latent-variable Errors-in-Variables Loss. Computes marginal likelihood "
            "via Monte Carlo integration over the input error posterior."
        ),
    ),
    MethodMetadata(
        name="NoisyInputPredictor",
        family="eiv",
        public_path="torchregress.losses.NoisyInputPredictor",
        task_tags=("noisy_features", "measurement_error", "inference"),
        maturity="Strong",
        noisy_features_eiv="yes",
        notes="High-level wrapper for performing inference on noisy inputs via marginalization.",
    ),
    MethodMetadata(
        name="InputNoiseMDNLoss",
        family="eiv",
        public_path="torchregress.losses.InputNoiseMDNLoss",
        task_tags=("noisy_features", "measurement_error", "multimodal"),
        maturity="Available",
        multimodal="yes",
        noisy_features_eiv="yes",
        notes="Marginalization for MDN heads; robust to input noise in multimodal scenarios.",
    ),
    MethodMetadata(
        name="InputNoiseBinnedPDFLoss",
        family="eiv",
        public_path="torchregress.losses.InputNoiseBinnedPDFLoss",
        task_tags=("noisy_features", "measurement_error", "multimodal"),
        maturity="Available",
        multimodal="yes",
        noisy_features_eiv="yes",
        notes="Marginalization for binned-PDF/ordinal heads.",
    ),
    MethodMetadata(
        name="StructuralEIVLoss",
        family="eiv",
        public_path="torchregress.losses.StructuralEIVLoss",
        task_tags=("noisy_features", "measurement_error"),
        maturity="Available",
        noisy_features_eiv="yes",
        calibration="partial",
    ),
    MethodMetadata(
        name="OrthogonalDistanceRegressionLoss",
        family="eiv",
        public_path="torchregress.losses.OrthogonalDistanceRegressionLoss",
        task_tags=("noisy_features", "measurement_error"),
        maturity="Available",
        noisy_features_eiv="yes",
        calibration="partial",
    ),
    MethodMetadata(
        name="BaseEnsembleModel",
        family="ensemble",
        public_path="torchregress.ensemble.BaseEnsembleModel",
        task_tags=("epistemic_uq", "ood", "selective_prediction"),
        maturity="Core",
        epistemic="yes",
        ood_support="yes",
        aleatoric="partial",
        decomposition="partial",
    ),
    MethodMetadata(
        name="HeteroscedasticEnsembleModel",
        family="ensemble",
        public_path="torchregress.ensemble.HeteroscedasticEnsembleModel",
        task_tags=("uq_decomposition", "ood", "calibration"),
        maturity="Strong",
        epistemic="yes",
        aleatoric="yes",
        decomposition="yes",
        ood_support="yes",
        calibration="partial",
    ),
    MethodMetadata(
        name="HeteroscedasticBatchEnsembleModel",
        family="ensemble",
        public_path="torchregress.ensemble.HeteroscedasticBatchEnsembleModel",
        task_tags=("uq_decomposition", "epistemic_uq", "aleatoric_uq", "ood", "low_compute"),
        maturity="Strong",
        epistemic="yes",
        aleatoric="yes",
        decomposition="yes",
        ood_support="partial",
        calibration="partial",
        notes="Shared-weight ensemble variant for lower-latency uncertainty decomposition.",
    ),
    MethodMetadata(
        name="TabularMLP",
        family="tabular_network",
        public_path="torchregress.models.TabularMLP",
        task_tags=("baseline", "tabular", "heteroscedastic"),
        maturity="Available",
        multi_target="yes",
        non_gaussian="partial",
        aleatoric="partial",
        calibration="partial",
        notes=(
            "Strong-default tabular backbone (periodic embeddings, robust-scaled inputs, "
            "AdamW + one-cycle, early stopping via fit_tabular); head width is set to match "
            "any torchregress loss. Evidence so far is synthetic and diabetes benchmarks, "
            "not real medium-size tabular suites."
        ),
    ),
    MethodMetadata(
        name="BatchEnsembleRegressor",
        family="ensemble",
        public_path="torchregress.ensemble.BatchEnsembleRegressor",
        task_tags=("uq_decomposition", "epistemic_uq", "aleatoric_uq", "ood", "low_compute"),
        maturity="Available",
        epistemic="yes",
        aleatoric="partial",
        decomposition="partial",
        ood_support="partial",
        calibration="partial",
        notes=(
            "Facade over batch-ensemble heads with optional alpha scaling and "
            "BatchEnsembleOutput for mean/std_epistemic-style access."
        ),
    ),
    MethodMetadata(
        name="BinnedPDFEnsembleModel",
        family="ensemble",
        public_path="torchregress.ensemble.BinnedPDFEnsembleModel",
        task_tags=("multimodal_targets", "non_gaussian", "calibration"),
        maturity="Available",
        epistemic="yes",
        aleatoric="partial",
        decomposition="partial",
        non_gaussian="yes",
        calibration="partial",
        notes=(
            "Averages bin-wise probabilities in predictive-distribution space; "
            "strongest when discrete PDFs are the desired output surface."
        ),
    ),
    MethodMetadata(
        name="CumulativeLinkEnsembleModel",
        family="ensemble",
        public_path="torchregress.ensemble.CumulativeLinkEnsembleModel",
        task_tags=("ordinal", "non_gaussian", "calibration"),
        maturity="Available",
        epistemic="yes",
        aleatoric="partial",
        decomposition="partial",
        non_gaussian="yes",
        calibration="partial",
        notes=(
            "Averages ordinal CDF / PMF predictions across members rather than "
            "averaging thresholds."
        ),
    ),
    MethodMetadata(
        name="MDNEnsembleModel",
        family="ensemble",
        public_path="torchregress.ensemble.MDNEnsembleModel",
        task_tags=("multimodal_targets", "non_gaussian", "calibration", "uq_decomposition"),
        maturity="Available",
        epistemic="yes",
        aleatoric="yes",
        decomposition="yes",
        non_gaussian="yes",
        calibration="partial",
        notes=(
            "Uses a mixture-of-mixtures aggregation to avoid MDN component "
            "label-switching across members."
        ),
    ),
    MethodMetadata(
        name="DensityEnsemble",
        family="ensemble",
        public_path="torchregress.ensemble.DensityEnsemble",
        task_tags=(
            "multimodal_targets",
            "multi_target",
            "conditional_density",
            "uq_decomposition",
        ),
        maturity="Available",
        multimodal="yes",
        multi_target="yes",
        non_gaussian="yes",
        epistemic="yes",
        aleatoric="yes",
        decomposition="yes",
        calibration="partial",
        notes=(
            "Mixture of independently trained conditional flows; entropy decomposition "
            "(member entropy + member mutual information); fit_weights gives ML weights "
            "with a sandwich covariance and log_prob_std error bars. Check joint "
            "calibration with sample_hpd_coverage."
        ),
    ),
    MethodMetadata(
        name="MCDropoutWrapper",
        family="mc_dropout",
        public_path="torchregress.ensemble.MCDropoutWrapper",
        task_tags=("epistemic_uq", "low_compute"),
        maturity="Strong",
        epistemic="yes",
        aleatoric="partial",
        decomposition="partial",
        ood_support="partial",
    ),
    MethodMetadata(
        name="SWAG",
        family="swag",
        public_path="torchregress.ensemble.SWAG",
        task_tags=("epistemic_uq", "ood"),
        maturity="Available",
        epistemic="yes",
        aleatoric="partial",
        decomposition="partial",
        ood_support="partial",
    ),
    MethodMetadata(
        name="MultiSWAG",
        family="swag",
        public_path="torchregress.ensemble.MultiSWAG",
        task_tags=("epistemic_uq", "ood"),
        maturity="Available",
        epistemic="yes",
        aleatoric="partial",
        decomposition="partial",
        ood_support="partial",
    ),
    MethodMetadata(
        name="BayesianNeuralNetwork",
        family="bnn",
        public_path="torchregress.ensemble.BayesianNeuralNetwork",
        task_tags=("epistemic_uq", "ood"),
        maturity="Available",
        epistemic="yes",
        aleatoric="partial",
        decomposition="partial",
        ood_support="partial",
    ),
    MethodMetadata(
        name="HeteroscedasticBNN",
        family="bnn",
        public_path="torchregress.ensemble.HeteroscedasticBNN",
        task_tags=("uq_decomposition", "ood", "calibration"),
        maturity="Available",
        epistemic="yes",
        aleatoric="yes",
        decomposition="yes",
        ood_support="partial",
        calibration="partial",
    ),
    MethodMetadata(
        name="BayesianLinearHead",
        family="test_time",
        public_path="torchregress.test_time.BayesianLinearHead",
        task_tags=("low_shot", "test_time_adaptation", "last_layer", "linear_head"),
        maturity="Available",
        epistemic="partial",
        aleatoric="partial",
        decomposition="partial",
        calibration="partial",
        ood_support="no",
        notes=(
            "Exact conjugate Gaussian linear regression on fixed features; pairs with frozen "
            "representations. See examples/benchmarks/bayesian_linear_head_lowshot_adaptation.py "
            "and bayesian_linear_head_online_drift.py for synthetic adaptation baselines."
        ),
    ),
    MethodMetadata(
        name="RecursiveBayesianHead",
        family="test_time",
        public_path="torchregress.test_time.RecursiveBayesianHead",
        task_tags=("low_shot", "test_time_adaptation", "last_layer", "streaming"),
        maturity="Available",
        epistemic="partial",
        aleatoric="partial",
        decomposition="partial",
        calibration="partial",
        ood_support="no",
        notes=(
            "Streaming conjugate updates with optional precision forgetting; not a substitute "
            "for ensembles/SWAG/BNN when nonlinear epistemic UQ is required."
        ),
    ),
    MethodMetadata(
        name="BetaNLLLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.BetaNLLLoss",
        task_tags=("heteroscedastic_noise", "aleatoric_uq", "optimization_stability"),
        maturity="Available",
        aleatoric="yes",
        calibration="partial",
        notes="Variance-detached weighting on Gaussian NLL for heteroscedastic heads.",
    ),
    MethodMetadata(
        name="FaithfulGaussianLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.FaithfulGaussianLoss",
        task_tags=("heteroscedastic_noise", "aleatoric_uq", "mean_variance_decoupling"),
        maturity="Available",
        aleatoric="yes",
        calibration="partial",
        notes="MSE on mean plus NLL on variance with detached mean in the residual.",
    ),
    MethodMetadata(
        name="BalancedMSELoss",
        family="imbalanced_loss",
        public_path="torchregress.losses.BalancedMSELoss",
        task_tags=("imbalance", "rare_targets", "long_tail"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes="Inverse bin-frequency weighted MSE; call fit(train_targets) on fixed bin edges.",
    ),
    MethodMetadata(
        name="BalancedMSEBMC",
        family="imbalanced_loss",
        public_path="torchregress.losses.BalancedMSEBMC",
        task_tags=("imbalance", "rare_targets", "long_tail", "noise_adaptive"),
        maturity="Available",
        imbalance="yes",
        multi_target="no",
        calibration="partial",
        notes=(
            "True noise-adaptive Balanced MSE (BMC; Ren et al. 2022). Batch-coupled "
            "softmax over targets with a label prior and target-noise scale; call "
            "fit(train_targets), single-output targets, batches >= ~64 recommended."
        ),
    ),
    MethodMetadata(
        name="RankSimLoss",
        family="imbalanced_loss",
        public_path="torchregress.losses.RankSimLoss",
        task_tags=("imbalance", "rare_targets", "representation_learning", "ranking"),
        maturity="Available",
        imbalance="yes",
        multi_target="no",
        calibration="partial",
        notes=(
            "RankSim ranking-similarity regularizer (Gong et al. 2022): matches "
            "label-distance and feature-similarity rankings; add gamma * loss to a "
            "task loss. O(B^2); distinct from Rank-N-Contrast."
        ),
    ),
    MethodMetadata(
        name="BinReweightedMSELoss",
        family="imbalanced_loss",
        public_path="torchregress.losses.BinReweightedMSELoss",
        task_tags=("imbalance", "rare_targets", "long_tail"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "Inverse bin counts with Laplace-style noise_sigma smoothing; optional quantile bins."
        ),
    ),
    MethodMetadata(
        name="GaussianWassersteinBoundLoss",
        family="probabilistic_loss",
        public_path="torchregress.losses.GaussianWassersteinBoundLoss",
        task_tags=("heteroscedastic_noise", "multivariate_targets", "mean_covariance_supervision"),
        maturity="Available",
        aleatoric="partial",
        calibration="partial",
        notes=(
            "Frobenius surrogate on matrix roots for mean+covariance supervision; pair with "
            "pseudo-labels or oracle covariance targets."
        ),
    ),
    MethodMetadata(
        name="NeighborhoodCovariancePseudoLabeler",
        family="probabilistic_loss",
        public_path="torchregress.algorithms.NeighborhoodCovariancePseudoLabeler",
        task_tags=("pseudo_labels", "heteroscedastic_noise", "self_supervision"),
        maturity="Available",
        aleatoric="partial",
        calibration="partial",
        notes=(
            "Heuristic local target-covariance estimates from input-space neighbours; "
            "experimental. See examples/gaussian_wasserstein_bound_demo.py --mode hybrid."
        ),
    ),
    MethodMetadata(
        name="OptimalTransportCoverageGap",
        family="test_time",
        public_path="torchregress.test_time.OptimalTransportCoverageGap",
        task_tags=("distribution_shift", "conformal", "calibration"),
        maturity="Available",
        calibration="partial",
        ood_support="partial",
        notes="Score ECDF gap diagnostics between calibration and target pools.",
    ),
    MethodMetadata(
        name="ScoreCDFReweighter",
        family="test_time",
        public_path="torchregress.test_time.ScoreCDFReweighter",
        task_tags=("distribution_shift", "conformal", "calibration"),
        maturity="Available",
        calibration="partial",
        ood_support="partial",
        notes="Simplex weights on calibration scores via CDF matching (OT-inspired surrogate).",
    ),
    MethodMetadata(
        name="WeightedSplitConformalAdapter",
        family="test_time",
        public_path="torchregress.test_time.WeightedSplitConformalAdapter",
        task_tags=("distribution_shift", "conformal", "calibration"),
        maturity="Available",
        calibration="partial",
        notes="Weighted split conformal threshold for classification-style nonconformity scores.",
    ),
    MethodMetadata(
        name="weighted_split_classification_predictive_batch",
        family="test_time",
        public_path="torchregress.test_time.weighted_split_classification_predictive_batch",
        task_tags=("distribution_shift", "conformal", "calibration"),
        maturity="Available",
        calibration="partial",
        notes="Builds PredictiveBatch from a calibrated WeightedSplitConformalAdapter.",
    ),
    MethodMetadata(
        name="DelayedLabelResidualAdapter",
        family="test_time",
        public_path="torchregress.test_time.DelayedLabelResidualAdapter",
        task_tags=("streaming", "point_correction", "variance_inflation", "cosa"),
        maturity="Available",
        notes="COSA-style output-space residual adaptation under delayed label observations.",
    ),
    MethodMetadata(
        name="WeightedConformalRegressionAdapter",
        family="test_time",
        public_path="torchregress.test_time.WeightedConformalRegressionAdapter",
        task_tags=("distribution_shift", "conformal", "calibration", "covariate_shift"),
        maturity="Available",
        calibration="yes",
        notes="Weighted split-conformal regression using classifier density-ratio estimation.",
    ),
    MethodMetadata(
        name="TaylorInducedCovarianceHead",
        family="tictac",
        public_path="torchregress.algorithms.TaylorInducedCovarianceHead",
        task_tags=(
            "heteroscedastic_noise",
            "multivariate_targets",
            "gradient_curvature_parameterization",
        ),
        maturity="Available",
        aleatoric="yes",
        notes=(
            "Taylor-Induced Covariance head tying predicted covariance "
            "to Jacobian and Hessian of the mean model."
        ),
    ),
    MethodMetadata(
        name="NaturalHeteroscedasticHead",
        family="bnn",
        public_path="torchregress.algorithms.NaturalHeteroscedasticHead",
        task_tags=("natural_parameterization", "optimization_stability"),
        maturity="Available",
        aleatoric="yes",
        notes="Gaussian natural parameterization head mapping output to mean and log-variance.",
    ),
    MethodMetadata(
        name="NaturalReparamHead",
        family="bnn",
        public_path="torchregress.algorithms.NaturalReparamHead",
        task_tags=("natural_parameterization", "optimization_stability"),
        maturity="Available",
        aleatoric="yes",
        notes="Reparameterization helper mapping natural parameters to mean and log-variance.",
    ),
    MethodMetadata(
        name="HeteroscedasticLaplaceRegressor",
        family="bnn",
        public_path="torchregress.algorithms.HeteroscedasticLaplaceRegressor",
        task_tags=("laplace_approximation", "epistemic_uq", "aleatoric_uq", "last_layer"),
        maturity="Available",
        epistemic="yes",
        aleatoric="yes",
        decomposition="yes",
        notes="Last-layer Laplace posterior approximation over heteroscedastic heads.",
    ),
    MethodMetadata(
        name="VIDSRegressor",
        family="bnn",
        public_path="torchregress.algorithms.VIDSRegressor",
        task_tags=("distribution_shift", "variational_inference", "adaptive_prior"),
        maturity="Available",
        epistemic="yes",
        aleatoric="yes",
        notes=(
            "Variational inference regressor under distribution shift "
            "using covariate-conditional adaptive priors."
        ),
    ),
    MethodMetadata(
        name="IVON",
        family="bnn",
        public_path="torchregress.algorithms.IVON",
        task_tags=(
            "variational_inference",
            "optimizer",
            "natural_gradient",
            "bayesian_learning_rule",
        ),
        maturity="Available",
        epistemic="yes",
        notes=(
            "Improved Variational Online Newton optimizer "
            "derived from the Bayesian Learning Rule framework."
        ),
    ),
    MethodMetadata(
        name="TaskAgnosticCorrelations",
        family="multivariate",
        public_path="torchregress.metrics.TaskAgnosticCorrelations",
        task_tags=("covariance_evaluation", "conditioning"),
        maturity="Available",
        notes="Task-Agnostic Correlations metric to evaluate covariance prediction quality.",
    ),
    MethodMetadata(
        name="SemiConformalCalibrator",
        family="calibration_transform",
        public_path="torchregress.calibration.SemiConformalCalibrator",
        task_tags=("calibration", "conformal", "semi_supervised", "shift_adaptation"),
        maturity="Strong",
        calibration="yes",
        notes="Semi-supervised conformal prediction intervals under covariate/label shift.",
    ),
    MethodMetadata(
        name="DriftRobustConformal",
        family="calibration_transform",
        public_path="torchregress.calibration.DriftRobustConformal",
        task_tags=("calibration", "conformal", "shift_adaptation", "ood", "sensitivity_analysis"),
        maturity="Available",
        multi_target="partial",
        calibration="yes",
        ood_support="partial",
        notes=(
            "Research-track. Split/weighted conformal that keeps 1 - alpha under a declared "
            "drift of p(y|x) (KL, chi2, TV, odds tilt, Levy-Prokhorov; weight boxes for "
            "selection on y), with breakdown budgets, CDF bands and an assumptions statement."
        ),
    ),
    MethodMetadata(
        name="worst_subgroup_budget",
        family="calibration_transform",
        public_path="torchregress.calibration.worst_subgroup_budget",
        task_tags=("calibration", "conformal", "shift_adaptation", "diagnostics"),
        maturity="Available",
        multi_target="partial",
        calibration="partial",
        notes=(
            "Research-track. Backtests a drift budget on labelled source subgroups; pair with "
            "check_budget / BudgetMonitor on a few target labels to falsify it."
        ),
    ),
    MethodMetadata(
        name="environment_threshold",
        family="calibration_transform",
        public_path="torchregress.calibration.environment_threshold",
        task_tags=("calibration", "conformal", "shift_adaptation", "ood"),
        maturity="Available",
        multi_target="partial",
        calibration="yes",
        ood_support="partial",
        notes=(
            "Research-track. Threshold calibrated across labelled environments for a new target "
            "environment: (alpha, delta) coverage (Duchi et al. 2024); with density ratios to "
            "the target's unlabelled x, only p(y|x) must be exchangeable across environments."
        ),
    ),
    MethodMetadata(
        name="BinnedLabelShiftEstimator",
        family="calibration_transform",
        public_path="torchregress.calibration.BinnedLabelShiftEstimator",
        task_tags=("calibration", "shift_adaptation", "label_shift"),
        maturity="Strong",
        calibration="yes",
        notes=(
            "Estimates and corrects target prior distributions under label shift using BBSE or EM."
        ),
    ),
    MethodMetadata(
        name="TeacherStudentTrainer",
        family="semi_supervised",
        public_path="torchregress.semi_supervised.TeacherStudentTrainer",
        task_tags=("semi_supervised", "weak_supervision", "pseudo_labeling"),
        maturity="Strong",
        notes=(
            "Orchestrates teacher-student training with "
            "heteroscedastic weight gating and instability scoring."
        ),
    ),
    MethodMetadata(
        name="ForwardInversionRegressor",
        family="eiv",
        public_path="torchregress.algorithms.ForwardInversionRegressor",
        task_tags=("noisy_features", "measurement_error", "attenuation_bias", "generative_model"),
        maturity="Available",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Generative y->x surrogate (inverse-regression / auto-decoder construction) "
            "trained with the known observable errors (full heteroscedastic Gaussian NLL, "
            "robust Student-t, or weighted least squares), then inverted per object by "
            "maximum likelihood. Removes input attenuation and inverse-regression prior "
            "bias; assumes accurate labels, an identifiable decoder and an observation "
            "model that covers every pixel channel."
        ),
    ),
    MethodMetadata(
        name="SplitMeasurementLoss",
        family="eiv",
        public_path="torchregress.losses.SplitMeasurementLoss",
        task_tags=(
            "noisy_features",
            "measurement_error",
            "attenuation_bias",
            "repeated_measures",
        ),
        maturity="Available",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Cross-product loss over two independent noisy measurements; cancels input "
            "attenuation without a noise model. Requires paired exposures and a model "
            "linear in the features for exact unbiasedness."
        ),
    ),
    MethodMetadata(
        name="CorrectedScoreEIVLoss",
        family="eiv",
        public_path="torchregress.losses.CorrectedScoreEIVLoss",
        task_tags=("noisy_features", "measurement_error", "attenuation_bias", "corrected_score"),
        maturity="Available",
        noisy_features_eiv="yes",
        calibration="partial",
        notes=(
            "Stefanski-Nakamura corrected score: subtracts the measurement-error curvature "
            "from the squared residual instead of adding a TLS gradient penalty. Needs the "
            "input-noise covariance and a vmap-safe model; can produce negative per-sample "
            "losses."
        ),
    ),
    MethodMetadata(
        name="PrimeLoss",
        family="imbalanced_loss",
        public_path="torchregress.losses.PrimeLoss",
        task_tags=(
            "imbalance",
            "rare_targets",
            "representation_learning",
            "imbalanced_regression",
        ),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "PRIME proxy alignment: learnable feature proxies with uniformly spaced targets; "
            "every mini-batch receives tail gradient even when no tail samples are present. "
            "Scalar targets only; proxies must be added to the optimizer."
        ),
    ),
    MethodMetadata(
        name="ConR",
        family="imbalanced_loss",
        public_path="torchregress.losses.ConR",
        task_tags=("imbalance", "rare_targets", "representation_learning", "contrastive"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "Contrastive regularizer for imbalanced regression: pushes apart label-distant "
            "pairs whose predictions collapsed, weighted by inverse label density. Needs the "
            "model prediction; O(B^2) per batch."
        ),
    ),
    MethodMetadata(
        name="VIRLoss",
        family="imbalanced_algorithm",
        public_path="torchregress.algorithms.VIRLoss",
        task_tags=(
            "imbalance",
            "rare_targets",
            "imbalanced_regression",
            "aleatoric_uq",
            "evidential",
        ),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "Variational Imbalanced Regression loss: Normal-Inverse-Gamma evidential head with "
            "label-density reweighting and evidential regularisation. Call fit(train_targets) "
            "to estimate the smoothed label density; outputs a Student-t predictive."
        ),
    ),
    MethodMetadata(
        name="VIRRegressor",
        family="imbalanced_algorithm",
        public_path="torchregress.algorithms.VIRRegressor",
        task_tags=(
            "imbalance",
            "rare_targets",
            "imbalanced_regression",
            "aleatoric_uq",
            "evidential",
        ),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "End-to-end variational imbalanced regressor: feature encoder + probabilistic latent "
            "smoothing + NIG predictive head; predict(return_std=True) returns mean and "
            "evidential predictive uncertainty. Single-output scalar targets."
        ),
    ),
    MethodMetadata(
        name="ContinuousGroupDRO",
        family="imbalanced_algorithm",
        public_path="torchregress.algorithms.ContinuousGroupDRO",
        task_tags=("imbalance", "rare_targets", "group_robust", "distributionally_robust"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "Group DRO over target bins: exponentiated-gradient weights on the worst-performing "
            "target regime. Equalizes per-regime mean loss (unlike CVaR, which chases individual "
            "outliers); needs physical target bins."
        ),
    ),
    MethodMetadata(
        name="GroupDROTrainer",
        family="imbalanced_algorithm",
        public_path="torchregress.algorithms.GroupDROTrainer",
        task_tags=("imbalance", "rare_targets", "group_robust", "distributionally_robust"),
        maturity="Available",
        imbalance="yes",
        calibration="partial",
        notes=(
            "Convenience trainer wrapping a model with ContinuousGroupDRO; exposes final group "
            "weights and per-regime losses for diagnosis."
        ),
    ),
    MethodMetadata(
        name="VarianceRestoringCalibrator",
        family="calibration_transform",
        public_path="torchregress.calibration.VarianceRestoringCalibrator",
        task_tags=(
            "calibration",
            "posthoc_calibration",
            "distribution_matching",
            "attenuation_bias",
        ),
        maturity="Available",
        calibration="yes",
        notes=(
            "Marginal de-shrinkage of conditional-mean predictions via moment matching or 1-D "
            "optimal transport. Restores population variance/tails but is not conditional "
            "calibration: for an already calibrated MSE predictor it can increase MSE."
        ),
    ),
)


_TASK_RECOMMENDATIONS: tuple[TaskRecommendation, ...] = (
    TaskRecommendation(
        task="Clean regression baseline",
        recommended_start="WeightedMSELoss",
        strong_alternatives=("WeightedHuberLoss",),
        notes="Start simple; add UQ only if needed.",
    ),
    TaskRecommendation(
        task="Outliers / robust regression",
        recommended_start="WeightedHuberLoss",
        strong_alternatives=("CauchyLoss", "TukeyBiweightLoss", "CharbonnierLoss"),
        notes="Huber is the best default tradeoff.",
    ),
    TaskRecommendation(
        task="Worst-case / tail-focused robust regression",
        recommended_start="CVaRLoss",
        strong_alternatives=("WeightedHuberLoss", "CauchyLoss", "TukeyBiweightLoss"),
        notes=(
            "CVaR optimises the average of the worst α fraction of per-sample losses, "
            "directly shrinking the upper tail of the error distribution.  Start with "
            "CVaR(base_loss='mse', alpha=0.1) and tune alpha for the desired "
            "tail-robustness tradeoff.  For multi-output targets, CVaR selects the "
            "worst samples (not per-element errors), preserving sample-wise semantics."
        ),
    ),
    TaskRecommendation(
        task="Unknown noise regime / learnable loss shape",
        recommended_start="AdaptiveRobustLoss",
        strong_alternatives=("BarronLoss", "CVaRLoss", "WeightedHuberLoss"),
        notes=(
            "AdaptiveRobustLoss jointly optimises the Barron shape parameter α and scale "
            "alongside the model weights so the penalty function adapts to the observed "
            "noise.  Add ``loss_fn.parameters()`` to the optimizer.  Useful as a "
            "diagnostic (what α does the data prefer?) or when the noise regime is "
            "genuinely unknown a priori.  For a fixed α sweep instead, use BarronLoss."
        ),
    ),
    TaskRecommendation(
        task="Heteroscedastic noise (aleatoric UQ)",
        recommended_start="GaussianCRPSLoss",
        strong_alternatives=(
            "GaussianNLLLoss",
            "HeteroscedasticEnsembleModel",
            "MixtureDensityLoss",
        ),
        notes=(
            "Astronomical benchmarks favor CRPS-trained Gaussian heads as the safest "
            "calibrated Gaussian baseline."
        ),
    ),
    TaskRecommendation(
        task="Epistemic uncertainty",
        recommended_start="BaseEnsembleModel",
        strong_alternatives=(
            "HeteroscedasticBatchEnsembleModel",
            "BinnedPDFEnsembleModel",
            "MDNEnsembleModel",
            "SWAG",
            "BayesianNeuralNetwork",
            "MCDropoutWrapper",
        ),
        notes="Ensembles are easiest operationally.",
    ),
    TaskRecommendation(
        task="Low-shot / streaming linear head on fixed features",
        recommended_start="BayesianLinearHead",
        strong_alternatives=(
            "RecursiveBayesianHead",
            "WeightedMSELoss (ridge MAP, matched L2)",
        ),
        notes=(
            "Conjugate exact BLR for last-layer adaptation; synthetic RMSE/NLL and drift sweeps "
            "live under examples/benchmarks/. Prefer ensembles/SWAG/BNN when epistemic UQ must "
            "track representation-level ambiguity."
        ),
    ),
    TaskRecommendation(
        task="Epistemic + aleatoric decomposition",
        recommended_start="HeteroscedasticEnsembleModel",
        strong_alternatives=(
            "HeteroscedasticBNN",
            "MDNEnsembleModel",
            "HeteroscedasticBatchEnsembleModel",
        ),
        notes="Requires both model-disagreement and per-member variance/distribution modeling.",
    ),
    TaskRecommendation(
        task="Multimodal targets",
        recommended_start="MixtureDensityLoss",
        strong_alternatives=("MDNEnsembleModel", "BinnedPDFEnsembleModel", "NormalizingFlowLoss"),
        notes=(
            "MDN is usually easier to debug first; ensembles of MDN or ordered-bin "
            "heads are the next move when mode averaging matters."
        ),
    ),
    TaskRecommendation(
        task="Non-Gaussian / skewed tails",
        recommended_start="QuantileLoss / ExpectileLoss / TweedieLoss",
        strong_alternatives=("MixtureDensityLoss", "NormalizingFlowLoss"),
        notes="Choose by target support and evaluation metric.",
    ),
    TaskRecommendation(
        task="Multi-target correlated outputs",
        recommended_start="MultivariateGaussianLoss / LowRankGaussianLoss",
        strong_alternatives=("MixtureDensityLoss", "NormalizingFlowLoss", "JointRegressor"),
        notes=(
            "Prefer low-rank/full covariance when Gaussian is enough. JointRegressor fits and "
            "stacks joint heads from arrays and gives conformal regions with a joint coverage "
            "guarantee (see the Joint Multi-Target Regression guide)."
        ),
    ),
    TaskRecommendation(
        task="Noisy features / measurement error",
        recommended_start=(
            "InputNoiseAugmentationLoss + GaussianCRPSLoss / "
            "MixtureDensityLoss / InputNoiseBinnedPDFLoss"
        ),
        strong_alternatives=(
            "FunctionalEIVLoss",
            "StructuralEIVLoss",
            "OrthogonalDistanceRegressionLoss",
            "ForwardInversionRegressor",
            "SplitMeasurementLoss",
            "CorrectedScoreEIVLoss",
        ),
        notes=(
            "Start with explicit input-noise marginalization and test-time "
            "predictive averaging, then escalate to Jacobian-based EIV losses "
            "only if they clearly help. When attenuation bias dominates and labels "
            "are much more precise than the features, prefer the generative y->x "
            "inversion or a corrected-score loss; with repeat exposures use the "
            "split-measurement loss."
        ),
    ),
    TaskRecommendation(
        task="Noisy labels / label corruption",
        recommended_start="WeightedHuberLoss",
        strong_alternatives=("BaseEnsembleModel", "ConformalLoss"),
        notes="Prefer robust baselines before heavier methods.",
    ),
    TaskRecommendation(
        task="Imbalanced / rare-target regression",
        recommended_start="GaussianCRPSLoss / QuantileLoss + tail-slice evaluation",
        strong_alternatives=(
            "DensityConformal",
            "FeatureDistributionSmoother",
            "PrimeLoss",
            "ConR",
            "ContinuousGroupDRO",
            "VIRRegressor",
            "BalancedMSEBMC",
            "RankSimLoss",
        ),
        notes=(
            "VIR adds evidential predictive uncertainty to imbalanced regression; use it when "
            "tail accuracy and calibrated uncertainty are both required. "
            "Astronomical benchmarks do not justify density weighting as default. "
            "Advanced research methods (DensityWeightedLoss, LDSLoss) should "
            "only be tried if coverage/calibration allow for tail gains. "
            "Representation-level methods (FDS, PRIME, ConR) and group-robust "
            "training (Group DRO over target bins) address feature collapse and "
            "worst-regime bias that output reweighting cannot fix."
        ),
    ),
    TaskRecommendation(
        task="Likelihood-ratio / simulation-based parameter estimation",
        recommended_start="NeuralRatioLoss",
        strong_alternatives=(
            "ContrastiveFlowLoss",
            "NormalizingFlowLoss",
            "MarginalRatioEstimator (posterior of a few parameters among many nuisances)",
            "NeymanConfidenceSet (prior-free confidence sets from any statistic)",
        ),
        notes=(
            "Use NRE when a simulator can generate (parameters, observations) and the "
            "target is an MLE/MAP estimate, likelihood-ratio test or hypothesis ranking. "
            "Draw negative contexts from the simulation/prior distribution, and validate "
            "posterior weights and intervals with SBC/TARP before trusting them. "
            "ContrastiveFlowLoss is the flow-log-density variant; an NPE-style "
            "p(theta|x) conditional flow is the alternative when amortised posterior "
            "samples are needed. When only a few parameters matter, MarginalRatioEstimator "
            "learns their posterior directly (nuisances integrated out by the simulator) and "
            "RatioPosterior samples it from prior draws. For confidence sets with nominal "
            "coverage at every theta, "
            "whatever the training population, calibrate the statistic with "
            "NeymanConfidenceSet on labelled (theta, x) pairs."
        ),
    ),
    TaskRecommendation(
        task="Selection bias / covariate-dependent missing labels",
        recommended_start="PropensityWeightedLoss",
        strong_alternatives=("DensityWeightedLoss",),
        notes="Estimate p(observed|x) and apply IPW to reduce selection bias.",
    ),
    TaskRecommendation(
        task="Output constraints / monotonicity",
        recommended_start="BoundedHead / NonNegativeHead / NonCrossingSort",
        strong_alternatives=("SimplexHead", "SpectralNormWrapper"),
        notes="Apply structural constraints in the head before post-hoc calibration.",
    ),
    TaskRecommendation(
        task="Post-hoc calibration transforms",
        recommended_start="VarianceTemperatureScaler",
        strong_alternatives=(
            "IsotonicMeanCalibrator",
            "PITCalibrator",
            "VarianceRestoringCalibrator",
        ),
        notes=(
            "Fit transforms on a held-out calibration split. "
            "VarianceRestoringCalibrator matches the marginal distribution "
            "(tails/population variance) and is not a substitute for conditional "
            "mean/variance calibration."
        ),
    ),
    TaskRecommendation(
        task="Calibrated intervals with coverage guarantees",
        recommended_start="ConformalLoss on top of a strong probabilistic backbone",
        strong_alternatives=("QuantileLoss", "MonteCarloConformal", "DensityConformal"),
        notes=(
            "Conformal gives coverage, not density estimation; keep CRPS/NLL "
            "reporting from the underlying predictive model."
        ),
    ),
    TaskRecommendation(
        task="Density-aware conformal under long-tail targets",
        recommended_start="DensityConformal",
        strong_alternatives=("PrevalenceAdjustedCP", "MonteCarloConformal"),
        notes=(
            "Prefer density/prevalence variants when tail-region coverage is a "
            "key objective; point-accuracy gains are not guaranteed."
        ),
    ),
    TaskRecommendation(
        task="Uncertain ground-truth / weak labels",
        recommended_start="NoisyTargetGaussianNLL",
        strong_alternatives=(
            "OrdinalCrossEntropyLoss",
            "PseudoLabelConsistencyLoss",
            "PseudoLabelNLL",
        ),
        notes=(
            "Use NoisyTargetGaussianNLL for Gaussian label uncertainty and soft-bin / "
            "PMF supervision when target PDFs or intervals are the natural label form."
        ),
    ),
    TaskRecommendation(
        task="Semi-supervised regression",
        recommended_start="PseudoLabelConsistencyLoss",
        strong_alternatives=("PseudoLabelNLL", "NoisyTargetGaussianNLL"),
        notes=("Use confidence-gated pseudo labels and keep a clean held-out evaluation split."),
    ),
    TaskRecommendation(
        task="Target transforms for skewed / multiplicative-noise regression",
        recommended_start="LogTransformLoss",
        strong_alternatives=(
            "BoxCoxTransformLoss",
            "SqrtTransformLoss",
            "YeoJohnsonTransformLoss",
        ),
        notes=("Match transform support to target support before tuning model complexity."),
    ),
    TaskRecommendation(
        task="Causal inference regression (ATE/CATE)",
        recommended_start="dr_ate / dr_cate",
        strong_alternatives=("PredictionPoweredInference",),
        notes=("Use cross-fitting and overlap diagnostics before interpreting treatment effects."),
    ),
    TaskRecommendation(
        task="Population inference with few labels",
        recommended_start="PredictionPoweredInference",
        strong_alternatives=("ConformalLoss", "QuantileLoss"),
        notes=("Use PPI for means/quantiles/regression coefficients with limited labels."),
    ),
    TaskRecommendation(
        task="Ordinal / ordered targets",
        recommended_start="CumulativeLinkLoss",
        strong_alternatives=("OrdinalCrossEntropyLoss",),
        notes="Prefer cumulative objectives when rank-distance errors matter.",
    ),
    TaskRecommendation(
        task="Censored / interval-censored regression",
        recommended_start="CensoredGaussianNLLLoss",
        strong_alternatives=("AFTLoss", "CensoredQuantileLoss"),
        notes="Use censoring code 0/1/-1 and explicit interval bounds when available.",
    ),
    TaskRecommendation(
        task="OOD scoring / selective prediction",
        recommended_start="BaseEnsembleModel + OOD metrics",
        strong_alternatives=(
            "HeteroscedasticBatchEnsembleModel + OOD metrics",
            "SWAG + OOD metrics",
            "BayesianNeuralNetwork + OOD metrics",
        ),
        notes="Use multiple signals; no single OOD score is sufficient.",
    ),
)


_DECISION_WORKFLOW: tuple[DecisionWorkflowStep, ...] = (
    DecisionWorkflowStep(
        order=1,
        question="Need coverage guarantees?",
        primary_recommendation="ConformalLoss (split / CQR / ACI patterns)",
        caveat="Coverage guarantees are not uncertainty decomposition.",
    ),
    DecisionWorkflowStep(
        order=2,
        question="Need epistemic + aleatoric decomposition?",
        primary_recommendation="HeteroscedasticEnsembleModel",
        alternatives=(
            "HeteroscedasticBNN",
            "MDNEnsembleModel",
            "HeteroscedasticBatchEnsembleModel",
        ),
        caveat="Requires variance/distribution modeling and stronger compute budget.",
    ),
    DecisionWorkflowStep(
        order=3,
        question="Need multimodal outputs?",
        primary_recommendation="MixtureDensityLoss",
        alternatives=("NormalizingFlowLoss",),
        caveat="Move to flows when MDN component count/training stability is the bottleneck.",
    ),
    DecisionWorkflowStep(
        order=4,
        question="Have noisy features / measurement error?",
        primary_recommendation=(
            "InputNoiseAugmentationLoss + GaussianCRPSLoss / "
            "MixtureDensityLoss / InputNoiseBinnedPDFLoss"
        ),
        alternatives=("FunctionalEIVLoss / StructuralEIVLoss / OrthogonalDistanceRegressionLoss",),
        caveat=(
            "Use the simpler explicit input-noise path first, including test-time "
            "predictive averaging; Jacobian-style EIV losses are more fragile and "
            "need careful benchmarking."
        ),
    ),
    DecisionWorkflowStep(
        order=5,
        question="Have imbalanced tails / rare targets?",
        primary_recommendation="GaussianCRPSLoss / QuantileLoss + tail-slice evaluation",
        alternatives=("DensityConformal", "DensityWeightedLoss", "LDSLoss"),
        caveat=(
            "Density-aware weighting is not yet a universally strong default "
            "on astronomical benchmarks."
        ),
    ),
    DecisionWorkflowStep(
        order=6,
        question="Need OOD scoring / selective prediction under a latency budget?",
        primary_recommendation="BaseEnsembleModel + OOD metrics",
        alternatives=(
            "HeteroscedasticBatchEnsembleModel + OOD metrics",
            "SWAG + OOD metrics",
            "BayesianNeuralNetwork + OOD metrics",
            "MCDropoutWrapper",
        ),
        caveat="Use multiple signals and benchmark runtime against deployment latency targets.",
    ),
    DecisionWorkflowStep(
        order=7,
        question="Are labels uncertain or weak (noisy targets, pseudo-labels, partial trust)?",
        primary_recommendation="NoisyTargetGaussianNLL",
        alternatives=("OrdinalCrossEntropyLoss", "PseudoLabelNLL", "ConsistencyRegLoss"),
        caveat=(
            "Retain held-out clean-label evaluation where available to avoid self-confirming loops."
        ),
    ),
    DecisionWorkflowStep(
        order=8,
        question="Need treatment-effect estimation under confounding (ATE/CATE)?",
        primary_recommendation="dr_ate / dr_cate",
        alternatives=("PredictionPoweredInference",),
        caveat=(
            "Check overlap/ESS diagnostics and avoid causal claims under severe "
            "positivity violations."
        ),
    ),
)


_COMPARATIVE_EVIDENCE_ROWS: tuple[ComparativeEvidenceRow, ...] = (
    ComparativeEvidenceRow(
        task="Robust regression / outliers",
        examples=(
            "examples/comprehensive_comparison.py",
            "examples/loss_comparison.py",
        ),
        comparison_grade="Decision-grade",
        fairness_controls=(
            "fixed seeds",
            "shared scenarios / domain split",
            "runtime summaries",
        ),
        metrics_coverage=("MSE", "MAE", "R2", "runtime"),
        peer_methods_visible=(
            "WeightedHuberLoss",
            "PseudoHuberLoss",
            "LogCoshLoss",
            "CharbonnierLoss",
            "CauchyLoss",
            "TukeyBiweightLoss",
            "BarronLoss",
            "AdaptiveRobustLoss",
            "CVaRLoss",
            "WeightedMSELoss",
        ),
        gaps="Needs broader real-domain coverage beyond synthetic and tabular comparison tasks.",
        notes=(
            "Robust/probabilistic/EIV comparisons run under shared budgets; results are "
            "available in the reports directory."
        ),
    ),
    ComparativeEvidenceRow(
        task="Imbalanced / rare-target regression",
        examples=("examples/imbalanced_regression.py",),
        comparison_grade="Strong",
        fairness_controls=("shared split", "summary tables"),
        metrics_coverage=(
            "tail vs dense metrics",
            "tail MAE/RMSE",
            "native interval coverage/width",
            "runtime",
        ),
        peer_methods_visible=(
            "DensityWeightedLoss",
            "PropensityWeightedLoss",
            "LDSLoss",
            "VIRRegressor",
            "GaussianNLLLoss",
            "MultiQuantileLoss",
        ),
        gaps="Needs additional real-data long-tail benchmarks beyond synthetic selection proxies.",
    ),
    ComparativeEvidenceRow(
        task="Output constraints + post-hoc calibration transforms",
        examples=("examples/constraints_calibration_comparison.py",),
        comparison_grade="Strong",
        fairness_controls=("fixed seed", "shared synthetic split", "shared calibrator fit budget"),
        metrics_coverage=("MAE", "NLL", "PIT chi-square", "crossing/bound violations", "runtime"),
        peer_methods_visible=(
            "BoundedHead",
            "NonCrossingSort",
            "VarianceTemperatureScaler",
            "IsotonicMeanCalibrator",
            "PITCalibrator",
        ),
        gaps="Needs additional domain benchmarks beyond synthetic stress tests.",
    ),
    ComparativeEvidenceRow(
        task="Target transforms for skewed regression",
        examples=("examples/transformed_target_regression_comparison.py",),
        comparison_grade="Strong",
        fairness_controls=("fixed seed", "shared architecture", "shared optimizer/epoch budget"),
        metrics_coverage=("MSE", "MAE", "R2", "MAPE", "upper-tail MAE", "runtime"),
        peer_methods_visible=(
            "WeightedMSELoss",
            "LogTransformLoss",
            "BoxCoxTransformLoss",
            "SqrtTransformLoss",
        ),
        gaps=(
            "Needs real-data positive-target benchmarks beyond synthetic "
            "multiplicative-noise tasks."
        ),
        notes="Focused evidence for target-transform choice under skewed positive targets.",
    ),
    ComparativeEvidenceRow(
        task="Semi-supervised regression / limited labels",
        examples=("examples/semi_supervised_regression_comparison.py",),
        comparison_grade="Strong",
        fairness_controls=(
            "fixed seed",
            "shared architecture",
            "shared labeled/unlabeled split",
            "shared teacher bootstrap",
        ),
        metrics_coverage=("MSE", "MAE", "R2", "pseudo-label acceptance", "runtime"),
        peer_methods_visible=(
            "PseudoLabelConsistencyLoss",
            "PseudoLabelNLL",
            "WeightedMSELoss",
        ),
        gaps=(
            "Current evidence is one real-data proxy benchmark; add domain-native "
            "SSL regression tracks."
        ),
        notes=(
            "Real-data proxy benchmark uses Diabetes with masked labels and "
            "confidence-gated pseudo labels."
        ),
    ),
    ComparativeEvidenceRow(
        task="Uncertain ground-truth + density-aware conformal",
        examples=(
            "examples/semi_supervised_regression_comparison.py",
            "examples/uncertain_gt_density_conformal_comparison.py",
            "examples/uncertain_gt_density_conformal_comparison.py --dataset diabetes",
        ),
        comparison_grade="Strong",
        fairness_controls=(
            "fixed seed",
            "shared synthetic/real-data split",
            "shared calibration budget",
        ),
        metrics_coverage=(
            "coverage",
            "interval width",
            "noisy-target NLL",
            "consistency loss",
            "pseudo-label NLL",
            "runtime",
        ),
        peer_methods_visible=(
            "SplitConformal",
            "DensityConformal",
            "PrevalenceAdjustedCP",
            "MonteCarloConformal",
            "NoisyTargetGaussianNLL",
            "PseudoLabelNLL",
            "ConsistencyRegLoss",
            "PseudoLabelConsistencyLoss",
        ),
        gaps=(
            "Includes one real-data proxy benchmark; needs domain-native uncertain-label datasets "
            "for stronger external validity."
        ),
        notes=(
            "Evidence now includes synthetic conformal tracks plus a real-data "
            "masked-label SSL proxy benchmark and real-data (Diabetes) "
            "uncertain-label evaluation."
        ),
    ),
    ComparativeEvidenceRow(
        task="Causal inference regression (DR ATE/CATE)",
        examples=(
            "examples/causal_dr_uplift_comparison.py",
            "examples/causal_dr_uplift_comparison.py --dataset diabetes",
        ),
        comparison_grade="Strong",
        fairness_controls=(
            "fixed seed",
            "shared synthetic/real-covariate scenarios",
            "matched nuisance models",
        ),
        metrics_coverage=(
            "ATE absolute error",
            "CI contains true ATE",
            "CI width",
            "overlap rate",
            "effective sample size",
            "runtime",
        ),
        peer_methods_visible=("dr_ate", "dr_cate"),
        gaps=(
            "Includes real-covariate proxy benchmarks; needs external treatment-effect datasets "
            "for stronger external validity."
        ),
        notes=(
            "Evidence includes synthetic uplift/astronomy-style scenarios plus real-covariate "
            "Diabetes proxy scenarios, all with cross-fitted DR estimators and overlap "
            "diagnostics. A naive difference-in-means baseline is reported alongside "
            "``dr_ate``/``dr_cate`` for both ``--dataset`` choices (see ``_naive_ate`` "
            "helper) for reference."
        ),
    ),
    ComparativeEvidenceRow(
        task="Calibrated intervals / coverage",
        examples=(
            "examples/conformal_regression_example.py",
            "examples/ood_selective_prediction_comparison.py",
            "examples/ood_selective_prediction_comparison.py --dataset diabetes",
        ),
        comparison_grade="Strong",
        fairness_controls=(
            "shared evaluation budget",
            "coverage/width summaries",
            "shared train budget",
        ),
        metrics_coverage=("coverage", "interval width", "runtime", "domain error metrics"),
        peer_methods_visible=(
            "ConformalLoss",
            "QuantileLoss",
            "GaussianNLLLoss",
            "BaseEnsembleModel",
            "SWAG",
            "BayesianNeuralNetwork",
        ),
        gaps=(
            "Coverage evidence now spans ensemble/SWAG/BNN base models; still needs "
            "multi-domain real-data calibration benchmarks under stronger shift."
        ),
        notes=(
            "OOD/selective comparisons now include split-conformal interval diagnostics "
            "across ensemble/MCDropout/SWAG/BNN."
        ),
    ),
    ComparativeEvidenceRow(
        task="Ordinal regression / ordered targets",
        examples=(
            "examples/ordinal_regression_comparison.py",
            "examples/ordinal_regression_comparison.py --dataset diabetes",
            "examples/ordinal_uncertain_ground_truth_comparison.py",
        ),
        comparison_grade="Strong",
        fairness_controls=(
            "fixed seed",
            "shared synthetic/real-data split",
            "matched model capacity",
        ),
        metrics_coverage=("accuracy", "ordinal class MAE", "QWK", "true-class NLL", "runtime"),
        peer_methods_visible=("OrdinalCrossEntropyLoss", "CumulativeLinkLoss"),
        gaps=(
            "Includes one quantile-binned real-data benchmark; needs domain-native ordinal-label "
            "datasets for stronger external validity."
        ),
        notes=(
            "Comparison examples evaluate hard-label, soft-plausibility, and cumulative "
            "objectives under shared training budgets and ordinal-aware metrics."
        ),
    ),
    ComparativeEvidenceRow(
        task="Censored / interval-censored regression",
        examples=(
            "examples/censored_regression_comparison.py",
            "examples/censored_regression_comparison.py --dataset diabetes",
        ),
        comparison_grade="Strong",
        fairness_controls=(
            "fixed seed",
            "shared synthetic/real-data censoring split",
            "matched model capacity",
        ),
        metrics_coverage=("true-target MAE", "observed MAE", "concordance index", "runtime"),
        peer_methods_visible=("CensoredGaussianNLLLoss", "CensoredQuantileLoss", "AFTLoss"),
        gaps=(
            "Includes one real-data synthetic-censoring benchmark; needs naturally censored "
            "datasets for stronger external validity."
        ),
        notes=(
            "Examples include right/left censoring plus explicit interval-censored samples "
            "under shared training budgets on synthetic and real-data tracks."
        ),
    ),
    ComparativeEvidenceRow(
        task="OOD robustness / selective prediction",
        examples=(
            "examples/ood_selective_prediction_comparison.py",
            "examples/ood_selective_prediction_comparison.py --dataset diabetes",
            "examples/comprehensive_comparison.py",
        ),
        comparison_grade="Decision-grade",
        fairness_controls=(
            "fixed seeds",
            "shared synthetic ID/OOD splits",
            "shared train budget",
        ),
        metrics_coverage=(
            "ID/OOD MSE",
            "AURC",
            "rejection policy",
            "OOD uncertainty gap",
            "runtime",
        ),
        peer_methods_visible=(
            "BaseEnsembleModel",
            "HeteroscedasticEnsembleModel",
            "MCDropoutWrapper",
            "SWAG",
            "BayesianNeuralNetwork",
        ),
        gaps=(
            "Needs multiple real-data OOD/selective benchmarks (beyond one covariate-shift proxy) "
            "for stronger external validity and regression tracking."
        ),
        notes=(
            "Dedicated OOD/selective examples now include synthetic and real-data (Diabetes "
            "covariate-shift proxy) comparisons with SWAG and BNN under shared budgets; "
            "committed smoke/audit/full JSON summary artifacts are available."
        ),
    ),
    ComparativeEvidenceRow(
        task="Multimodal / multi-target non-Gaussian",
        examples=(
            "examples/multimodal_method_comparison.py",
            "examples/multimodal_method_comparison.py --dataset diabetes",
            "examples/normalizing_flows_multitarget.py",
            "examples/joint_regression_comparison.py",
        ),
        comparison_grade="Strong",
        fairness_controls=(
            "fixed seeds",
            "shared synthetic / real-covariate multimodal splits",
            "shared train budget",
        ),
        metrics_coverage=(
            "point metrics",
            "NLL",
            "energy score",
            "marginal calibration error",
            "runtime",
        ),
        peer_methods_visible=(
            "GaussianNLLLoss",
            "MixtureDensityLoss",
            "NormalizingFlowLoss",
            "JointRegressor",
        ),
        gaps=(
            "Needs domain-specific real-data multimodal benchmark(s) (beyond synthetic multimodal "
            "targets on real covariates)."
        ),
        notes=(
            "Dedicated comparisons now include synthetic and real-covariate tracks. "
            "joint_regression_comparison.py scores every JointRegressor head against the true "
            "conditional density of one synthetic problem (NLL gap, energy and variogram scores, "
            "joint region coverage and volume)."
        ),
    ),
    ComparativeEvidenceRow(
        task="Noisy features / EIV",
        examples=(
            "examples/eiv_method_comparison.py",
            "examples/eiv_method_comparison.py --dataset diabetes",
        ),
        comparison_grade="Strong",
        fairness_controls=(
            "fixed seeds",
            "shared synthetic/real-data measurement-error splits",
            "shared train budget",
        ),
        metrics_coverage=("clean test MSE", "observed test MSE", "stress MSE", "runtime"),
        peer_methods_visible=(
            "FunctionalEIVLoss",
            "StructuralEIVLoss",
            "OrthogonalDistanceRegressionLoss",
            "EnsembleEIVLoss",
        ),
        gaps=(
            "Needs additional larger-scale/nonlinear real-data benchmarks (beyond Diabetes and "
            "one astronomical domain benchmark) for stronger "
            "external validity."
        ),
        notes=(
            "EIV comparisons now include synthetic and real-data (Diabetes with synthetic "
            "measurement-error injection) tracks, plus an astronomical benchmark with SDSS-style "
            "feature errors."
        ),
    ),
    ComparativeEvidenceRow(
        task="Noisy labels / corruption",
        examples=(
            "examples/noisy_label_comparison.py",
            "examples/noisy_label_comparison.py --dataset diabetes",
            "examples/loss_comparison.py",
        ),
        comparison_grade="Strong",
        fairness_controls=(
            "fixed seeds",
            "shared corrupted train/cal/test splits",
            "shared train budget",
        ),
        metrics_coverage=(
            "clean/observed point metrics",
            "split-conformal coverage/width",
            "interval score",
            "runtime",
        ),
        peer_methods_visible=(
            "WeightedHuberLoss",
            "PseudoHuberLoss",
            "LogCoshLoss",
            "CharbonnierLoss",
            "CauchyLoss",
            "TukeyBiweightLoss",
            "BarronLoss",
            "AdaptiveRobustLoss",
            "CVaRLoss",
            "GaussianNLLLoss",
            "MultiQuantileLoss",
        ),
        gaps=(
            "Needs comparisons against explicit noisy-label algorithms "
            "(co-teaching / sample-weight meta-learning) if/when implemented, plus more than "
            "one real dataset for stronger external validity."
        ),
        notes=(
            "Dedicated runnable comparisons now include synthetic and real-data (Diabetes with "
            "synthetic corruption) calibration-aware evaluations via shared split-conformal "
            "metrics."
        ),
    ),
    ComparativeEvidenceRow(
        task="Low-shot linear adaptation on fixed features (last layer)",
        examples=(
            "examples/benchmarks/bayesian_linear_head_lowshot_adaptation.py",
            "examples/benchmarks/bayesian_linear_head_online_drift.py",
        ),
        comparison_grade="Strong",
        fairness_controls=(
            "fixed seeds",
            "matched ridge L2 vs conjugate prior in low-shot script",
            "tabular stdout summaries (RMSE / NLL / streaming RMSE)",
        ),
        metrics_coverage=("RMSE", "Gaussian NLL", "streaming RMSE under forgetting"),
        peer_methods_visible=(
            "BayesianLinearHead",
            "RecursiveBayesianHead",
            "WeightedMSELoss",
        ),
        gaps=(
            "Synthetic Gaussian linear benchmarks only; needs real frozen-backbone protocols "
            "before deployment-grade ranking against ensembles or SWAG."
        ),
        notes=(
            "CPU-only benchmarks: low-shot path aligns BLR posterior mean with ridge MAP under "
            "matched L2 and contrasts predictive NLL with an oracle homoscedastic ridge baseline; "
            "drift path evaluates recursive partial_fit versus a phase-only batch oracle."
        ),
    ),
)


def list_methods(
    *,
    family: Optional[str] = None,
    task_tag: Optional[str] = None,
    capability_filters: Optional[Dict[str, CapabilityValue]] = None,
    maturity: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """
    List cataloged methods with optional filtering.

    Filters are exact matches on capability values (`yes`/`partial`/`no`).
    """
    maturity_set = set(maturity) if maturity is not None else None
    rows: list[MethodMetadata] = list(_METHODS)

    if family is not None:
        rows = [m for m in rows if m.family == family]
    if task_tag is not None:
        rows = [m for m in rows if task_tag in m.task_tags]
    if maturity_set is not None:
        rows = [m for m in rows if m.maturity in maturity_set]
    if capability_filters:
        filtered: list[MethodMetadata] = []
        for m in rows:
            ok = True
            for key, expected in capability_filters.items():
                if not hasattr(m, key) or getattr(m, key) != expected:
                    ok = False
                    break
            if ok:
                filtered.append(m)
        rows = filtered

    return [asdict(m) for m in rows]


def get_method_metadata(name: str) -> Dict[str, Any]:
    """Return metadata for a single method by display name."""
    for method in _METHODS:
        if method.name == name:
            return asdict(method)
    raise KeyError(f"Unknown method '{name}'.")


def list_task_recommendations() -> List[Dict[str, Any]]:
    """Return task-first starting-point recommendations for docs and onboarding."""
    return [asdict(row) for row in _TASK_RECOMMENDATIONS]


def list_decision_workflow_steps() -> List[Dict[str, Any]]:
    """Return fast-path decision workflow steps for onboarding docs."""
    return [asdict(row) for row in _DECISION_WORKFLOW]


def list_comparative_evidence_rows() -> List[Dict[str, Any]]:
    """Return comparative example evidence coverage rows used for docs/audit reporting."""
    return [asdict(row) for row in _COMPARATIVE_EVIDENCE_ROWS]


__all__ = [
    "CapabilityValue",
    "ComparativeEvidenceRow",
    "DecisionWorkflowStep",
    "MethodMetadata",
    "TaskRecommendation",
    "get_method_metadata",
    "list_comparative_evidence_rows",
    "list_decision_workflow_steps",
    "list_methods",
    "list_task_recommendations",
]
