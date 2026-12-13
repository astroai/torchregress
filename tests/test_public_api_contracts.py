"""Export and signature contract tests for non-loss public modules."""

from __future__ import annotations

import importlib
import inspect
import re

import torchregress as tr

EXPECTED_EXPORTS = {
    "torchregress": [
        "losses",
        "conformal",
        "experimental",
        "metrics",
        "algorithms",
        "ensemble",
        "test_time",
        "inference",
        "constraints",
        "calibration",
        "causal",
        "prediction",
        "viz",
        "comparison",
        "utils",
        "models",
        "estimators",
        "joint",
        "BaseLoss",
        "RegressionLoss",
        "DistributionLoss",
        "iteratively_reweighted_fit",
        "reweight_fixed_predictions",
        "__version__",
    ],
    "metrics": [
        "frozen_readout_metrics",
        "binned_cdf",
        "simulation_based_calibration_ranks",
        "sbc_rank_histogram",
        "sbc_uniformity_pvalue",
        "tarp_coverage",
        "censoring_rate",
        "observed_mae",
        "concordance_index",
        "interval_overlap_rate",
        "ContinuousRankedProbabilityScore",
        "DawidSebastianiScore",
        "EnergyScore",
        "PinballMetric",
        "VarioScore",
        "VariogramScore",
        "WassersteinGaussian",
        "conditional_density_estimation_loss",
        "continuous_ranked_probability_score",
        "crps_from_samples",
        "crps_from_binned_cdf",
        "dss_score",
        "energy_score",
        "gaussian_nll",
        "crps_gaussian",
        "highest_posterior_density_coverage",
        "highest_posterior_density_level",
        "model_hpd_level",
        "sample_hpd_coverage",
        "sample_hpd_level",
        "kolmogorov_smirnov_uniform_statistic",
        "pinball_loss",
        "pinball_metric",
        "paired_bootstrap_ci",
        "block_bootstrap_ci",
        "block_bootstrap_indices",
        "pit_cvm",
        "probability_integral_transform",
        "vario_score",
        "variogram_score",
        "wasserstein_gaussian_p2",
        "distribution_metrics_report",
        "RiskCoverageCurve",
        "RejectionPolicy",
        "risk_coverage_curve",
        "GaussianNLLEnsemble",
        "EnsembleIntervalMetrics",
        "gaussian_nll_ensemble",
        "ensemble_interval_bounds",
        "ensemble_interval_metrics",
        "ensemble_mean",
        "ensemble_std",
        "ensemble_statistics",
        "ensemble_variance_decomposition",
        "uncertainty_decomposition",
        "IntervalScore",
        "MeanPredictionIntervalWidth",
        "PredictionIntervalCoverageProbability",
        "Sharpness",
        "interval_score",
        "sharpness",
        "prediction_interval_coverage_probability",
        "interval_metrics_report",
        "MultivariateMAE",
        "MultivariateRMSE",
        "TaskAgnosticCorrelations",
        "task_agnostic_correlations",
        "EntropyScore",
        "KernelDensityScore",
        "MahalanobisDistance",
        "TypicalityScore",
        "entropy_score",
        "kernel_density_score",
        "mahalanobis_distance",
        "typicality_score",
        "ood_metrics_report",
        "ordinal_accuracy",
        "mean_absolute_class_error",
        "quadratic_weighted_kappa",
        "HuberMetric",
        "MedianAbsoluteError",
        "MedianAbsoluteDeviation",
        "NormalizedMedianAbsoluteDeviation",
        "NormalizedRMSE",
        "OutlierFraction",
        "TrimmedMeanSquaredError",
        "attenuation_factor",
        "mean_squared_error",
        "mean_absolute_error",
        "median_absolute_error",
        "huber_loss",
        "rmse",
        "r2_score",
        "trimmed_mean_squared_error",
        "median_absolute_deviation",
        "normalized_rmse",
        "tail_mae",
        "tail_rmse",
        "regression_metrics_report",
        "noisy_target_gaussian_nll",
        "consistency_error",
        "pseudo_label_acceptance_rate",
        "uncertain_gt_metrics_report",
        "neighbour_target_gap",
        "nmad",
        "representation_geometry_report",
        "target_ordering",
    ],
    "models": [
        "FTTransformer",
        "FeatureTokenizer",
        "FlowMatchingMLP",
        "GaussianCopulaSplineHead",
        "MarginalContrastiveDensity",
        "NormalizingFlowMap",
        "cfm_loss",
        "sample_cfm",
        "TabularMLP",
        "PeriodicEmbedding",
        "TabularPreprocessor",
        "TabularFit",
        "TabularEnsembleFit",
        "fit_tabular",
        "fit_tabular_ensemble",
    ],
    "estimators": [
        "ConformalRegressor",
        "CalibratedRegressor",
        "calibrated_deep_ensemble",
    ],
    "experimental.latent": [
        "LatentLabelNLL",
        "LatentPosterior",
        "LatentNodes",
        "gaussian_nodes",
        "mixture_nodes",
        "grid_nodes",
        "sample_nodes",
        "focused_nodes",
        "concat_nodes",
        "gaussian_log_prob",
        "MeasurementHead",
        "GaussianMeasurement",
        "StudentTMeasurement",
        "OutlierMixtureMeasurement",
        "ForwardModelMeasurement",
        "ReportedMeasurement",
        "ReportedDistribution",
        "report_from_gaussian",
        "report_from_mixture",
        "report_from_samples",
        "report_from_grid",
        "report_from_quantiles",
        "divide_gaussian_prior",
        "SelectionHead",
        "ConstantSelection",
        "LogisticSelection",
        "KnownSelection",
        "OrthogonalResidualForward",
        "ForwardComponents",
        "jacobian_rows",
        "source_holdout_scores",
        "leave_one_source_out",
        "LeaveOneSourceOutResult",
        "label_scores",
        "node_moments",
        "mixture_moments",
        "stacked_moments",
        "gaussian_mixture_crps",
        "distribution_distances",
    ],
    "joint": [
        "AffineJoint",
        "BinnedMarginals",
        "ConditionalGaussianCopula",
        "ConditionalModelJoint",
        "ConformalScore",
        "CopulaSplineJoint",
        "CoverageByMask",
        "CoverageGap",
        "CrossConformalRegion",
        "DensityScore",
        "Dependence",
        "DependenceError",
        "DistributionJoint",
        "FlowDependence",
        "FlowJoint",
        "GaussianCopula",
        "GaussianJoint",
        "GaussianMarginals",
        "HPDCalibration",
        "HPDScore",
        "IndependenceDependence",
        "JointConformal",
        "JointPredictive",
        "JointRegion",
        "JointRegressor",
        "LatentRecalibratedJoint",
        "LatentRecalibrator",
        "LatentScore",
        "MahalanobisScore",
        "MarginalEngine",
        "MaskedMarginalJoint",
        "MarginalRecalibratedJoint",
        "MarginalRecalibrator",
        "Marginals",
        "MaxResidualScore",
        "MixtureDependence",
        "MixtureJoint",
        "MixtureMarginals",
        "MixtureNetworkEngine",
        "NEESConsistency",
        "PreRankHistograms",
        "ProjectedJoint",
        "QuantileMarginals",
        "QuantileNetworkEngine",
        "SLSRegion",
        "SampleBallScore",
        "SampleJoint",
        "SampleMarginals",
        "ScaleRecalibrator",
        "SchaakeShuffle",
        "SklarJoint",
        "TemplateJoint",
        "WorstSlabCoverage",
        "as_joint",
        "conditional_coverage_gap",
        "coverage_by_mask",
        "dependence_error",
        "hpd_calibration",
        "latent_calibration_error",
        "nees_consistency",
        "prerank_histograms",
        "select_dependence",
        "worst_slab_coverage",
    ],
    "ensemble": [
        "BaseEnsembleModel",
        "EnsembleFitConfig",
        "BatchEnsembleLinear",
        "HeteroscedasticEnsembleModel",
        "BatchEnsembleMLPBackbone",
        "BinnedPDFEnsembleModel",
        "CumulativeLinkEnsembleModel",
        "MDNEnsembleModel",
        "RandomPartitionEnsembleModel",
        "HeteroscedasticBatchEnsembleModel",
        "BatchEnsembleRegressor",
        "BatchEnsembleOutput",
        "SoftmaxModelCombiner",
        "StackingEnsemble",
        "DensityEnsemble",
        "SWAG",
        "MultiSWAG",
        "FullNetworkLaplace",
        "SnapshotEnsemble",
        "parse_heteroscedastic_output",
        "MCDropoutWrapper",
        "enable_dropout",
        "VariationalLinear",
        "BayesianNeuralNetwork",
        "HeteroscedasticBNN",
    ],
    "algorithms": [
        "IVON",
        "iteratively_reweighted_fit",
        "reweight_fixed_predictions",
        "robust_weights",
        "IRLSProblem",
        "IRLSCallbacks",
        "IRLSFitConfig",
        "IRLSContinuationStage",
        "IRLSIteration",
        "IRLSFitResult",
        "IRLSBreakdownError",
        "IRLSConfig",
        "batched_iteratively_reweighted_fit",
        "BatchedIRLSProblem",
        "BatchedIRLSStep",
        "BatchedIRLSFitConfig",
        "BatchedIRLSFitResult",
        "IRLSRowStatus",
        "solve_normal_equations",
        "NormalEquationsSolution",
        "RegressionCalibration",
        "SIMEX",
        "LatentNN",
        "ErrorAwareFeatureEncoder",
        "NeighborhoodCovarianceConfig",
        "NeighborhoodCovariancePseudoLabeler",
        "NoiseAwareRegressor",
        "TaylorInducedCovarianceHead",
        "NaturalHeteroscedasticHead",
        "NaturalReparamHead",
        "HeteroscedasticLaplaceRegressor",
        "AdaptivePriorGuide",
        "VIDSRegressor",
        "sample_synthetic_environments",
        "WarmupMCTrainer",
        "ForwardInversionRegressor",
        "build_decoder_mlp",
        "ContinuousGroupDRO",
        "GroupDROTrainer",
        "VIRLoss",
        "VIRRegressor",
    ],
    "causal": [
        "dr_ate",
        "dr_cate",
        "dr_policy_value",
        "causal_overlap_report",
    ],
    "inference": [
        "OrthogonalEstimate",
        "PPIConfig",
        "median_heuristic_bandwidth",
        "naive_linear_estimate",
        "orthogonal_partially_linear",
        "random_fourier_features",
        "ppi_calibrated_mean_ci",
        "ppi_mean_ci",
        "ppi_pp_mean_ci",
        "ppi_quantile_ci",
        "ppi_ols_ci",
        "ppi_diagnostics",
        "EstimatingEquationPPI",
        "DistributionEstimate",
        "DistributionPPI",
        "cross_fit_density_ratio",
        "grid_expectation",
        "PPIEstimate",
        "PPIRegion",
        "block_folds",
        "cross_fit_predict",
        "posterior_log_weights",
        "effective_sample_size",
        "grid_log_posterior",
        "maximum_likelihood_estimate",
        "MarginalRatioEstimator",
        "RatioPosterior",
        "MixtureFractionEstimate",
        "WifiRatioEnsemble",
        "ProfileInterval",
        "ScoreMaximum",
        "flow_score",
        "likelihood_ratio_statistic",
        "maximize_score",
        "profile_interval",
        "ratio_classifier_score",
        "wilks_threshold",
        "BinnedCoverage",
        "CriticalValueRegressor",
        "NeymanConfidenceSet",
        "SmoothCoverage",
        "binned_conditional_coverage",
        "smooth_conditional_coverage",
        "WaldoConformal",
        "WaldoCriticalValueRegressor",
        "WaldoDensityConformal",
        "WaldoPosteriorCalibrator",
        "waldo_statistic",
    ],
    "constraints": [
        "NonNegativeHead",
        "BoundedHead",
        "SimplexHead",
        "NonCrossingSort",
        "SpectralNormWrapper",
        "active_set_qp",
        "project_monotone_cdf",
        "project_simplex",
        "project_simplex_euclidean",
    ],
    "comparison": [
        "compute_point_metrics",
        "print_comparison_summary",
        "print_fairness_notes",
        "set_comparison_seed",
        "timed_call",
        "write_comparison_summary_json",
    ],
    "calibration": [
        "CommonScaleSplineHead",
        "ConditionBiasHead",
        "RelativeSurveySplineHead",
        "bspline_basis_with_derivative",
        "VarianceTemperatureScaler",
        "IsotonicMeanCalibrator",
        "PITCalibrator",
        "BinnedPITCalibrator",
        "VarianceRestoringCalibrator",
        "SemiConformalCalibrator",
        "ExpectedCalibrationError",
        "MarginalCalibrationError",
        "bias",
        "calibration_metrics_report",
        "calibration_score",
        "expected_calibration_error",
        "marginal_calibration_error",
        "RepresentationShiftInflator",
        "BinnedLabelShiftEstimator",
    ],
    "test_time": [
        "AdaptationBatch",
        "BayesianLinearHead",
        "DomainClassifierRatioEstimator",
        "estimate_label_shift_weights",
        "CausalTTAHarness",
        "DelayedLabelResidualAdapter",
        "estimate_target_prior_bbse",
        "FeatureStatNormalizer",
        "GaussianLabelShiftConfig",
        "LabelShiftEMConfig",
        "LabelShiftEstimate",
        "OptimalTransportCoverageGap",
        "ScoreCDFReweighter",
        "ParameterEMA",
        "PosteriorLabelShiftAdapter",
        "RecursiveBayesianHead",
        "WeightedSubspaceMomentAligner",
        "SubspaceAlignmentState",
        "SupportsPredictiveBatch",
        "WeightedConformalRegressionAdapter",
        "WeightedSplitConformalAdapter",
        "weighted_split_classification_predictive_batch",
        "apply_label_shift_correction",
        "confidence_scores",
        "correct_gaussian_predictions_for_label_shift",
        "entropy_scores",
        "estimate_target_prior_em",
        "flatten_adaptation_parameters",
        "gaussian_bin_edges_from_targets",
        "gaussian_bin_probabilities",
        "gaussian_moments_from_binned_probabilities",
        "LocalConsistencyConfig",
        "local_consistency_weights",
        "pseudo_label_targets",
        "select_high_confidence",
    ],
    "prediction": [
        "PredictiveBatch",
        "bars_to_density_grid",
        "quantiles_to_density_grid",
        "samples_to_density_grid",
    ],
    "experimental.semi_supervised": [
        "SAGERegAgreement",
        "SAGERegLoss",
        "SAGERegOutput",
        "TeacherStudentTrainer",
        "build_consensus_predictive_batch",
        "disagreement_to_weight",
        "uncertainty_to_weight",
        "conformal_width_to_weight",
        "distributional_pseudo_loss",
        "doubly_robust_pseudo_loss",
        "predictive_agreement_score",
    ],
    "conformal": [
        "CQR",
        "CTI",
        "CVPlus",
        "ConformalPredictor",
        "ConformalizedDensity",
        "ContrastiveFlowConformal",
        "DensityConformal",
        "DistributionalConformal",
        "EnsembleBatchCP",
        "LevelSetConformalPredictor",
        "LocalConformal",
        "LocalConformalMAD",
        "MonteCarloConformal",
        "MultiTargetConformal",
        "MultivariateScoreConformal",
        "PrevalenceAdjustedCP",
        "R2CConformal",
        "SLSConformal",
        "SplitConformal",
        "UACQR",
        "finite_sample_quantile",
    ],
    "experimental": [
        "drift",
        "joint_tta",
        "latent",
        "multiple_testing",
        "ppi_selection",
        "semi_supervised",
        "transport",
    ],
    "experimental.drift": [
        "BudgetCheck",
        "BudgetFamily",
        "BudgetMonitor",
        "DriftBudget",
        "DriftRobustConformal",
        "DriftStatement",
        "EnvironmentThreshold",
        "SubgroupBudget",
        "check_budget",
        "environment_threshold",
        "labels_needed",
        "ratios_from_class_probs",
        "selection_weight_box",
        "worst_subgroup_budget",
    ],
    "experimental.multiple_testing": [
        "benjamini_hochberg",
        "e_benjamini_hochberg",
        "empirical_p_values",
        "higher_criticism",
    ],
    "experimental.ppi_selection": [
        "SelectionSensitivity",
        "gold_weight_box",
        "hajek_bounds",
        "latent_selection_probability",
        "ppi_selection_bounds",
        "selection_gold_weights",
    ],
    "experimental.joint_tta": [
        "JointDistributionalTTA",
        "JointTTAResult",
    ],
    "experimental.transport": [
        "ShiftFactoredPredictiveTransport",
        "ShiftFactoredTransportConfig",
        "ShiftFactoredTransportState",
    ],
}


EXPECTED_SIGNATURES = {
    "algorithms.batched_iteratively_reweighted_fit": (
        "(problem: 'BatchedIRLSProblem', initial_theta: 'Tensor', target: 'Tensor', "
        "precision: 'Tensor', mask: 'Tensor | None' = None, "
        "config: 'BatchedIRLSFitConfig | None' = None, *, "
        "initial_weights: 'Tensor | None' = None) -> 'BatchedIRLSFitResult'"
    ),
    "algorithms.solve_normal_equations": (
        "(normal: 'Tensor', rhs: 'Tensor', *, nonnegative: 'Tensor | None' = None, "
        "start: 'Tensor | None' = None, ridge: 'float' = 1e-08, kkt_tol: 'float' = 1e-10, "
        "rank_tol: 'float' = 0.0) -> 'NormalEquationsSolution'"
    ),
    "algorithms.iteratively_reweighted_fit": (
        "(problem: 'IRLSProblem[StateT] | IRLSCallbacks[StateT]', initial_state: 'StateT', "
        "config: 'IRLSFitConfig | None' = None) -> 'IRLSFitResult[StateT]'"
    ),
    "algorithms.reweight_fixed_predictions": (
        "(model: torch.nn.modules.module.Module, x: torch.Tensor, y_true: torch.Tensor, "
        "initial_precision: torch.Tensor | None = None, "
        "covariance_matrices: torch.Tensor | None = None, "
        "mask: torch.Tensor | None = None, "
        "config: Optional[torchregress.algorithms.irls.IRLSConfig] = None, **kwargs: Any) -> "
        "Union[Tuple[torch.Tensor, List[float], torch.Tensor], "
        "Tuple[torch.Tensor, List[float], torch.Tensor, List[torch.Tensor]]]"
    ),
    "algorithms.RegressionCalibration.fit": (
        "(self, X_observed: torch.Tensor) -> 'RegressionCalibration'"
    ),
    "algorithms.RegressionCalibration.transform": (
        "(self, X_observed: torch.Tensor) -> torch.Tensor"
    ),
    "algorithms.SIMEX.fit": "(self, X_train: torch.Tensor, y_train: torch.Tensor) -> 'SIMEX'",
    "algorithms.SIMEX.predict": "(self, X: torch.Tensor) -> torch.Tensor",
    "algorithms.LatentNN.fit": (
        "(self, X_observed: 'torch.Tensor', y_observed: 'torch.Tensor', *, "
        "X_val: 'torch.Tensor | None' = None, y_val: 'torch.Tensor | None' = None) -> \"'LatentNN'\""
    ),
    "algorithms.LatentNN.predict": (
        "(self, X: 'torch.Tensor', *, sigma_x: 'float | torch.Tensor | None' = None, "
        "n_samples: 'int' = 20) -> 'torch.Tensor'"
    ),
    "algorithms.ErrorAwareFeatureEncoder.forward": (
        "(self, x: 'torch.Tensor', sigma_x: 'float | torch.Tensor') -> 'torch.Tensor'"
    ),
    "algorithms.NoiseAwareRegressor.forward": (
        "(self, x: 'torch.Tensor', sigma_x: 'float | torch.Tensor') -> 'torch.Tensor'"
    ),
    "metrics.rmse": (
        "(y_pred: torch.Tensor | numpy.ndarray, y_true: torch.Tensor | numpy.ndarray, "
        "sample_weight: torch.Tensor | numpy.ndarray | None = None, "
        "reduction: str = 'mean', "
        "as_numpy: bool = False) -> torch.Tensor | float | numpy.ndarray"
    ),
    "calibration.expected_calibration_error": (
        "(y_pred_quantiles: Dict[float, torch.Tensor | numpy.ndarray], "
        "y_true: torch.Tensor | numpy.ndarray, return_diagnostics: bool = False, "
        "as_numpy: bool = False) -> Dict[str, torch.Tensor | float | numpy.ndarray]"
    ),
    "calibration.calibration_score": (
        "(y_true: torch.Tensor | numpy.ndarray, "
        "pred_mean: torch.Tensor | numpy.ndarray, "
        "pred_std: torch.Tensor | numpy.ndarray, n_levels: int = 19, as_numpy: bool = False) "
        "-> Dict[str, torch.Tensor | float | numpy.ndarray]"
    ),
    "metrics.prediction_interval_coverage_probability": (
        "(lower_bound: torch.Tensor | numpy.ndarray, "
        "upper_bound: torch.Tensor | numpy.ndarray, "
        "y_true: torch.Tensor | numpy.ndarray, alpha: float = 0.1, "
        "return_diagnostics: bool = False) "
        "-> torch.Tensor | float | Dict[str, torch.Tensor]"
    ),
    "metrics.ensemble_variance_decomposition": (
        "(means: torch.Tensor | numpy.ndarray, "
        "variances: torch.Tensor | numpy.ndarray, "
        "dim: int = 0) -> Tuple[torch.Tensor, torch.Tensor]"
    ),
    "metrics.mahalanobis_distance": (
        "(x: torch.Tensor | numpy.ndarray, mean: torch.Tensor | numpy.ndarray, "
        "cov: torch.Tensor | numpy.ndarray, reduction: str = 'none', "
        "jitter: float = 1e-06) -> torch.Tensor"
    ),
    "ensemble.BaseEnsembleModel.predict": "(self, x: torch.Tensor, correction: int = 0) -> Dict[str, torch.Tensor]",
    "ensemble.HeteroscedasticEnsembleModel.predict": (
        "(self, x: torch.Tensor, correction: int = 0) -> Dict[str, torch.Tensor]"
    ),
    "ensemble.HeteroscedasticBatchEnsembleModel.predict": (
        "(self, x: torch.Tensor, correction: int = 0) -> Dict[str, torch.Tensor]"
    ),
    "ensemble.MCDropoutWrapper.predict_with_uncertainty": (
        "(self, x: torch.Tensor, n_samples: int | None = None) -> Tuple[torch.Tensor, torch.Tensor]"
    ),
    "ensemble.SWAG.sample": "(self, scale: float = 1.0, diag_noise: bool = True) -> None",
    "ensemble.MultiSWAG.predict_with_uncertainty": (
        "(self, x: torch.Tensor, n_samples: int = 30, scale: float = 1.0, correction: int = 0) -> "
        "tuple[torch.Tensor, torch.Tensor, torch.Tensor]"
    ),
    "metrics.task_agnostic_correlations": "(y_pred: 'torch.Tensor | np.ndarray', y_true: 'torch.Tensor | np.ndarray', covariance: 'torch.Tensor | np.ndarray', jitter: 'float' = 1e-06) -> 'torch.Tensor'",
    "algorithms.TaylorInducedCovarianceHead": "(base_model: 'nn.Module', target_dim: 'int', input_dim: 'int | None' = None, k1_init: 'float' = 1.0, k2_init: 'float' = 1.0, k3_init: 'float' = 1.0, jitter: 'float' = 1e-06) -> 'None'",
    "algorithms.NaturalHeteroscedasticHead": "(in_features: 'int', out_features: 'int', link_fn: 'str' = 'exp') -> 'None'",
    "algorithms.NaturalReparamHead": "(link_fn: 'str' = 'exp') -> 'None'",
    "algorithms.HeteroscedasticLaplaceRegressor": "(base_model: 'nn.Module', head: 'nn.Module', prior_precision: 'float' = 1.0, n_samples: 'int' = 30, jitter: 'float' = 1e-06) -> 'None'",
    "algorithms.HeteroscedasticLaplaceRegressor.fit": "(self, train_loader: 'DataLoader', lr: 'float' = 0.001, epochs: 'int' = 10, device: 'str | torch.device' = 'cpu') -> 'HeteroscedasticLaplaceRegressor'",
    "algorithms.HeteroscedasticLaplaceRegressor.predict_distribution": "(self, x: 'torch.Tensor', n_samples: 'int | None' = None) -> 'PredictiveBatch'",
    "algorithms.sample_synthetic_environments": "(X: 'torch.Tensor', Y: 'torch.Tensor', *, bootstrap_fraction: 'float' = 0.3, n_environments: 'int' = 32) -> 'list[tuple[torch.Tensor, torch.Tensor]]'",
    "algorithms.AdaptivePriorGuide": "(in_features: 'int', target_dim: 'int', param_dim: 'int', hidden_dim: 'int' = 64) -> 'None'",
    "algorithms.VIDSRegressor": "(in_features: 'int', target_dim: 'int' = 1, hidden_dim: 'int' = 64, prior_variance_init: 'float' = 1.0, noise_variance_init: 'float' = 0.1, jitter: 'float' = 1e-06) -> 'None'",
    "algorithms.VIDSRegressor.fit": "(self, x_train_features: 'torch.Tensor', y_train: 'torch.Tensor', n_environments: 'int' = 32, bootstrap_fraction: 'float' = 0.3, lr: 'float' = 0.001, epochs: 'int' = 50, beta: 'float' = 1.0, n_samples: 'int' = 10) -> 'VIDSRegressor'",
    "algorithms.VIDSRegressor.predict_distribution": "(self, x_test: 'torch.Tensor', n_samples: 'int | None' = None) -> 'PredictiveBatch'",
    "algorithms.WarmupMCTrainer": (
        "(*, model_factory: 'Callable[[], nn.Module]', "
        "sigma_x: 'float | torch.Tensor', "
        "sigma_y: 'float | torch.Tensor | None' = None, "
        "total_epochs: 'int' = 60, warmup_epochs: 'int' = 20, "
        "lr: 'float' = 0.001, batch_size: 'int' = 64, "
        "n_mc_samples: 'int' = 20) -> 'None'"
    ),
    "algorithms.WarmupMCTrainer.fit": (
        "(self, X: 'torch.Tensor', y: 'torch.Tensor') -> \"'WarmupMCTrainer'\""
    ),
    "algorithms.WarmupMCTrainer.predict": ("(self, X: 'torch.Tensor') -> 'torch.Tensor'"),
    "joint.JointRegressor": (
        "(method: 'Method' = 'auto', *, marginals: 'Optional[MarginalEngine]' = None, "
        "hidden: 'Sequence[int]' = (128, 128), n_components: 'int' = 5, "
        "rank: 'Optional[int]' = None, max_epochs: 'int' = 300, patience: 'int' = 30, "
        "batch_size: 'Union[int, str]' = 'auto', lr: 'float' = 0.002, "
        "weight_decay: 'float' = 1e-05, "
        "val_fraction: 'float' = 0.1, recal_fraction: 'float' = 0.05, "
        "conformal_fraction: 'float' = 0.1, max_holdout: 'int' = 20000, "
        "cv: 'Optional[int]' = None, location: 'Optional[str]' = None, recalibrate: 'bool' = True, clip_features: 'bool' = True, "
        "defensive: 'Optional[float]' = None, "
        "score: 'Union[str, ConformalScore]' = 'auto', n_folds: 'int' = 3, "
        "n_members: 'Optional[int]' = None, "
        "noise_dim: 'Optional[int]' = None, energy_draws: 'int' = 2, "
        "device: 'Optional[Union[str, torch.device]]' = None, seed: 'int' = 0) -> 'None'"
    ),
    "joint.JointRegressor.fit": "(self, X: 'ArrayLike', Y: 'ArrayLike') -> \"'JointRegressor'\"",
    "joint.JointRegressor.calibrate": (
        "(self, X: 'ArrayLike', Y: 'ArrayLike') -> \"'JointRegressor'\""
    ),
    "joint.JointRegressor.predict": "(self, X: 'ArrayLike') -> 'JointPredictive'",
    "joint.JointRegressor.region": (
        "(self, X: 'ArrayLike', alpha: 'Union[float, Sequence[float]]' = 0.1, *, "
        "interest: 'Optional[Sequence[int]]' = None) -> 'JointRegion'"
    ),
    "joint.JointConformal": (
        "(score: 'ConformalScore', alpha: 'Union[float, Sequence[float]]' = 0.1) -> 'None'"
    ),
    "joint.CrossConformalRegion": (
        "(predictive: 'JointPredictive', "
        "score: 'Union[ConformalScore, Sequence[ConformalScore]]', "
        "alpha: 'Union[float, Sequence[float]]', "
        "fold_predictives: 'Sequence[JointPredictive]', fold_scores: 'Sequence[Tensor]', *, "
        "masked: 'bool' = False) -> 'None'"
    ),
    "joint.JointConformal.calibrate": (
        "(self, predictive: 'JointPredictive', y: 'Tensor', *, "
        "mask: 'Optional[Tensor]' = None, weights: 'Optional[Tensor]' = None, "
        "groups: 'Optional[Tensor]' = None) -> \"'JointConformal'\""
    ),
    "joint.JointConformal.region": (
        "(self, predictive: 'JointPredictive', *, test_weights: 'Optional[Tensor]' = None, "
        "groups: 'Optional[Tensor]' = None) -> \"'JointRegion'\""
    ),
    "joint.ConditionalModelJoint": (
        "(model: 'Any', context: 'Tensor', event_dim: 'Optional[int]' = None) -> 'None'"
    ),
    "joint.as_joint": (
        "(obj: 'Any', inputs: 'Any' = None, /, **kwargs: 'Any') "
        "-> 'Union[JointPredictive, JointRegion]'"
    ),
    "joint.CopulaSplineJoint": ("(head: 'GaussianCopulaSplineHead', context: 'Tensor') -> 'None'"),
    "joint.SLSRegion": (
        "(conformal: 'SLSConformal', x: 'Tensor', *, groups: 'Optional[Tensor]' = None, "
        "test_weights: 'Optional[Tensor]' = None) -> 'None'"
    ),
    "joint.GaussianJoint.from_known_covariance": (
        "(y_pred: 'Tensor', *, loss: 'Any' = None, "
        "known_covariance: 'Optional[Tensor]' = None, "
        "known_variance: 'Optional[Tensor]' = None, "
        "model_scale: 'Optional[Tensor]' = None, "
        "model_factor: 'Optional[Tensor]' = None) -> \"'GaussianJoint'\""
    ),
    "inference.MarginalRatioEstimator": (
        "(n_params: 'int', marginals: 'Sequence[Union[int, Sequence[int]]]', "
        "observation_dim: 'Optional[int]' = None, *, embedding: 'Optional[nn.Module]' = None, "
        "embedding_dim: 'int' = 32, embedding_hidden: 'Sequence[int]' = (64, 64), "
        "head_hidden: 'Sequence[int]' = (64, 64), criterion: 'str' = 'cnre', "
        "gamma: 'float' = 1.0, n_negatives: 'Optional[int]' = None) -> 'None'"
    ),
    "inference.RatioPosterior": (
        "(log_ratio: 'LogRatioFn', x: 'Tensor', prior_samples: 'PriorSource', *, "
        "prior_log_prob: 'Optional[Callable[[Tensor], Tensor]]' = None, "
        "n_proposals: 'int' = 4096, min_ess: 'float' = 100.0) -> 'None'"
    ),
    "joint.select_dependence": (
        "(candidates: 'Sequence[Dependence]', z_val: 'Tensor', "
        "x_val: 'Optional[Tensor]' = None, n_se: 'float' = 2.0) "
        "-> 'tuple[Dependence, dict[str, float]]'"
    ),
}


EXPECTED_PARAM_ORDERS = {
    "inference.ppi_mean_ci": [
        "y_labeled",
        "pred_labeled",
        "pred_unlabeled",
        "config",
    ],
    "inference.ppi_calibrated_mean_ci": [
        "y_labeled",
        "pred_labeled",
        "pred_unlabeled",
        "config",
    ],
    "inference.ppi_quantile_ci": [
        "y_labeled",
        "pred_labeled",
        "pred_unlabeled",
        "q",
        "config",
    ],
    "inference.ppi_ols_ci": [
        "x_labeled",
        "y_labeled",
        "x_unlabeled",
        "pred_labeled",
        "pred_unlabeled",
        "add_intercept",
        "config",
    ],
    "inference.ppi_diagnostics": ["y_labeled", "pred_labeled", "pred_unlabeled"],
    "inference.MarginalRatioEstimator.fit": [
        "self",
        "theta",
        "x",
        "max_epochs",
        "patience",
        "batch_size",
        "lr",
        "weight_decay",
        "val_fraction",
        "standardize",
        "seed",
    ],
    "inference.MarginalRatioEstimator.posterior": [
        "self",
        "x",
        "prior_samples",
        "marginal",
        "prior_log_prob",
        "n_proposals",
        "min_ess",
    ],
    "causal.dr_ate": [
        "x",
        "t",
        "y",
        "outcome_model",
        "propensity_model",
        "folds",
        "alpha",
        "seed",
        "trim_threshold",
        "eps",
        "se_method",
    ],
    "causal.dr_cate": [
        "x",
        "t",
        "y",
        "cate_model",
        "outcome_model",
        "propensity_model",
        "folds",
        "alpha",
        "seed",
        "trim_threshold",
        "eps",
        "se_method",
    ],
    "calibration.VarianceTemperatureScaler.fit": [
        "self",
        "pred_mean",
        "pred_var",
        "target",
        "max_iter",
        "lr",
        "target_var",
        "fit_floor",
        "clip",
        "temperature_bounds",
    ],
    "calibration.VarianceTemperatureScaler.transform": ["self", "pred_var"],
    "calibration.IsotonicMeanCalibrator.fit": ["self", "pred_mean", "target"],
    "calibration.IsotonicMeanCalibrator.transform": ["self", "pred_mean"],
    "calibration.PITCalibrator.fit": ["self", "pit_values"],
    "calibration.PITCalibrator.transform": ["self", "pit_values"],
    "calibration.PITCalibrator.pit_from_gaussian": ["pred_mean", "pred_std", "target"],
    "constraints.NonNegativeHead.forward": ["self", "x", "args", "kwargs"],
    "constraints.BoundedHead.forward": ["self", "x", "args", "kwargs"],
    "constraints.SimplexHead.forward": ["self", "x", "args", "kwargs"],
    "constraints.NonCrossingSort.forward": ["self", "x"],
    "constraints.SpectralNormWrapper.forward": ["self", "args", "kwargs"],
    "test_time.BayesianLinearHead.fit": ["self", "features", "y", "sample_weight", "generator"],
    "test_time.BayesianLinearHead.predict": ["self", "features", "return_std", "include_noise"],
    "test_time.BayesianLinearHead.predictive_batch": ["self", "features", "include_noise"],
    "test_time.BayesianLinearHead.reset_posterior": ["self"],
    "test_time.BayesianLinearHead.sample_weights": ["self", "n_samples", "generator"],
    "test_time.RecursiveBayesianHead.partial_fit": [
        "self",
        "features",
        "y",
        "sample_weight",
        "generator",
    ],
    "test_time.WeightedSplitConformalAdapter.coverage_diagnostics": [
        "self",
        "calibration_scores",
        "calibration_weights",
    ],
    "test_time.local_consistency_weights": ["features", "probabilities", "config"],
    "test_time.weighted_split_classification_predictive_batch": [
        "adapter",
        "candidate_scores",
        "gap_diagnostics",
        "calibration_ess_inv_square",
    ],
    "metrics.task_agnostic_correlations": ["y_pred", "y_true", "covariance", "jitter"],
    "algorithms.HeteroscedasticLaplaceRegressor.fit": [
        "self",
        "train_loader",
        "lr",
        "epochs",
        "device",
    ],
    "algorithms.VIDSRegressor.fit": [
        "self",
        "x_train_features",
        "y_train",
        "n_environments",
        "bootstrap_fraction",
        "lr",
        "epochs",
        "beta",
        "n_samples",
    ],
}


def _resolve(name: str):
    obj = tr
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def _split_top_level(text: str, delimiter: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
        elif ch == delimiter and depth == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def _find_matching_bracket(text: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        if text[idx] == "[":
            depth += 1
        elif text[idx] == "]":
            depth -= 1
            if depth == 0:
                return idx
    raise ValueError(f"Unmatched bracket in signature text: {text!r}")


def _normalize_union_optional(text: str) -> str:
    i = 0
    out: list[str] = []
    while i < len(text):
        if text.startswith("Union[", i):
            open_idx = i + len("Union")
            close_idx = _find_matching_bracket(text, open_idx)
            inner = text[open_idx + 1 : close_idx]
            parts = _split_top_level(inner)
            normalized_parts = [_normalize_union_optional(part) for part in parts]
            out.append(" | ".join(normalized_parts))
            i = close_idx + 1
            continue
        if text.startswith("Optional[", i):
            open_idx = i + len("Optional")
            close_idx = _find_matching_bracket(text, open_idx)
            inner = text[open_idx + 1 : close_idx]
            out.append(f"{_normalize_union_optional(inner)} | None")
            i = close_idx + 1
            continue
        if text.startswith("Tuple[", i):
            open_idx = i + len("Tuple")
            close_idx = _find_matching_bracket(text, open_idx)
            inner = text[open_idx + 1 : close_idx]
            parts = _split_top_level(inner)
            normalized_parts = [_normalize_union_optional(part) for part in parts]
            out.append("tuple[" + ", ".join(normalized_parts) + "]")
            i = close_idx + 1
            continue
        if text.startswith("List[", i):
            open_idx = i + len("List")
            close_idx = _find_matching_bracket(text, open_idx)
            inner = text[open_idx + 1 : close_idx]
            out.append(f"list[{_normalize_union_optional(inner)}]")
            i = close_idx + 1
            continue
        if text.startswith("Dict[", i):
            open_idx = i + len("Dict")
            close_idx = _find_matching_bracket(text, open_idx)
            inner = text[open_idx + 1 : close_idx]
            parts = _split_top_level(inner)
            normalized_parts = [_normalize_union_optional(part) for part in parts]
            out.append("dict[" + ", ".join(normalized_parts) + "]")
            i = close_idx + 1
            continue
        out.append(text[i])
        i += 1

    normalized = "".join(out).replace("NoneType", "None")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = re.sub(r"\s*\|\s*", " | ", normalized)
    normalized = re.sub(r"\s*,\s*", ", ", normalized)
    return normalized


def test_public_exports_snapshot_non_losses() -> None:
    module_map = {
        "torchregress": tr,
        "metrics": tr.metrics,
        "models": tr.models,
        "estimators": tr.estimators,
        "joint": tr.joint,
        "ensemble": tr.ensemble,
        "conformal": tr.conformal,
        "experimental": tr.experimental,
        "experimental.latent": tr.experimental.latent,
        "experimental.semi_supervised": tr.experimental.semi_supervised,
        "experimental.drift": tr.experimental.drift,
        "experimental.ppi_selection": tr.experimental.ppi_selection,
        "experimental.multiple_testing": tr.experimental.multiple_testing,
        "experimental.joint_tta": tr.experimental.joint_tta,
        "experimental.transport": tr.experimental.transport,
        "algorithms": tr.algorithms,
        "test_time": tr.test_time,
        "prediction": tr.prediction,
        "causal": tr.causal,
        "inference": tr.inference,
        "constraints": tr.constraints,
        "calibration": tr.calibration,
        "comparison": tr.comparison,
    }
    for module_name, expected in EXPECTED_EXPORTS.items():
        actual = list(module_map[module_name].__all__)
        assert actual == expected, module_name
        for symbol in actual:
            assert hasattr(module_map[module_name], symbol), f"{module_name}.{symbol}"


def test_signature_snapshots_non_losses() -> None:
    for path, expected in EXPECTED_SIGNATURES.items():
        actual = str(inspect.signature(_resolve(path)))
        assert _normalize_union_optional(actual) == _normalize_union_optional(expected), (
            f"{path}\nEXPECTED: {expected}\nACTUAL:   {actual}"
        )


def test_parameter_order_contracts_for_new_helper_apis() -> None:
    for path, expected_order in EXPECTED_PARAM_ORDERS.items():
        actual_order = list(inspect.signature(_resolve(path)).parameters.keys())
        assert actual_order == expected_order, (
            f"{path}\nEXPECTED PARAMS: {expected_order}\nACTUAL PARAMS:   {actual_order}"
        )


def test_top_level_submodules_are_lazy_loaded() -> None:
    module = importlib.import_module("torchregress")
    module.__dict__.pop("viz", None)
    module.__dict__.pop("metrics", None)
    module = importlib.reload(module)
    assert "viz" not in module.__dict__
    assert "metrics" not in module.__dict__
    _ = module.viz
    _ = module.metrics
    assert "viz" in module.__dict__
    assert "metrics" in module.__dict__
