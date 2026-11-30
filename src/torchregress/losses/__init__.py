"""
Loss functions for regression tasks.

This module contains a variety of loss functions designed for regression problems,
including weighted losses, Gaussian-based losses, robust losses, and more.
"""
# ruff: noqa: F401 — re-exports

# Base classes and wrappers
# Balanced MSE (imbalanced targets)
from ..utils.gaussian_output import low_rank_output_dim, split_low_rank_gaussian_output
from .balanced_mse import BalancedMSELoss, BinReweightedMSELoss
from .balanced_mse_bmc import BalancedMSEBMC, balanced_mse_bmc_loss
from .base import (
    BaseLoss,
    DistributionLoss,
    RegressionLoss,
    WeightedCrossEntropyLoss,
    WeightedHuberLoss,
    WeightedL1Loss,
    WeightedLossWrapper,
    WeightedMSELoss,
    WeightedNLLLoss,
)

# Heteroscedastic Gaussian: β-NLL
from .beta_nll import BetaNLLLoss, beta_nll_loss

# Neural ratio estimation (classifier-based likelihood ratios)
from .cdf import CumulativeCDFLoss, cumulative_cdf_loss

# Censored regression
from .censored import AFTLoss, CensoredGaussianNLLLoss, CensoredQuantileLoss
from .conformal import (
    CQR,
    CTI,
    UACQR,
    ConformalizedDensity,
    ConformalLoss,
    ConformalPredictor,
    ContrastiveFlowConformal,
    CVPlus,
    DensityConformal,
    DistributionalConformal,
    EnsembleBatchCP,
    LevelSetConformalPredictor,
    LocalConformal,
    LocalConformalMAD,
    MonteCarloConformal,
    MultiTargetConformal,
    MultivariateScoreConformal,
    NonExchangeableConformalRegressor,
    PrevalenceAdjustedCP,
    R2CConformal,
    SLSConformal,
    SplitConformal,
)

# Conformal prediction
from .contrastive import RankNContrastLoss, rank_n_contrast_loss
from .eiv import (
    BaseEIVLoss,
    EnsembleEIVLoss,
    FunctionalEIVLoss,
    InputNoiseAugmentationLoss,
    InputNoiseBinnedPDFLoss,
    InputNoiseMDNLoss,
    LatentMarginalizationLoss,
    NoisyInputPredictor,
    OrthogonalDistanceRegressionLoss,
    StructuralEIVLoss,
)

# Evidential regression
from .evidential import EvidentialRegressionLoss

# Expectile losses
from .expectile import (
    ExpectileCrossoverLoss,
    ExpectileLoss,
    MultiExpectileLoss,
    expectile_loss,
)

# Faithful heteroscedastic (mean / variance decoupling)
from .faithful_gaussian import FaithfulGaussianLoss

# Flexible-shape distributional families (F5)
from .families import (
    AsymmetricLaplaceNLLLoss,
    BetaRegressionNLLLoss,
    GEVNLLLoss,
    JohnsonSUNLLLoss,
    SinhArcsinhNLLLoss,
    SkewNormalNLLLoss,
    SkewTLoss,
    SQRLoss,
    asymmetric_laplace_nll,
    beta_regression_nll,
    gev_nll,
    johnson_su_nll,
    sinh_arcsinh_nll,
    skew_normal_nll,
    skew_t_nll,
    sqr_loss,
)
from .forward_quadrature import GaussianLatentForwardObservationNLLLoss
from .gaussian import (
    GaussianCRPSLoss,
    GaussianNLLLoss,
    LowRankGaussianLoss,
    MultivariateGaussianLoss,
    create_gaussian_nll,
)
from .gaussian_wasserstein import (
    GaussianWassersteinBoundLoss,
    gaussian_wasserstein_bound_loss,
    symmetric_spd_matrix_sqrt,
)
from .imbalanced import (
    DensityWeightedLoss,
    FeatureDistributionSmoother,
    FocalRLoss,
    LDSLoss,
    PropensityWeightedLoss,
)
from .known_covariance import (
    KnownCovarianceGaussianNLL,
    KnownCovarianceGaussianResult,
    known_covariance_gaussian_nll,
)
from .linear_nuisance import (
    LinearNuisanceMarginal,
    MarginalizedNuisanceGaussianNLLLoss,
    marginalize_linear_nuisance,
)
from .loss_registry import create_loss_from_config, get_regression_loss, list_regression_losses

# Mixture Density Networks
from .mdn import MixtureDensityLoss
from .multisource import MarginalizedMultiSourceGaussianNLLLoss, PackedObservations
from .multisource_robust import RobustMultiSourceGaussianNLLLoss

# Normalizing flows
from .nflows import (
    ContrastiveFlowLoss,
    NormalizingFlowLoss,
    create_contrastive_flow_loss,
    create_flow_loss,
    create_flow_model,
    recommended_tail_bound,
)
from .noise_aware_density import BinnedDensityLoss, JointBinnedDensityLoss, NoiseAwareDensityLoss

# Neural ratio estimation (classifier-based likelihood ratios)
from .nre import (
    NeuralRatioLoss,
    build_ratio_classifier,
    in_batch_negative_index,
    neural_ratio_logits,
    neural_ratio_loss,
)

# Poisson losses
# Ordinal losses
from .ordinal import CumulativeLinkLoss, OrdinalCrossEntropyLoss
from .poisson import (
    NegativeBinomialNLLLoss,
    PoissonDevianceLoss,
    PoissonLikelihoodRatioLoss,
    ZeroInflatedPoissonNLLLoss,
)

# Mixed Poisson-Gaussian losses
from .poisson_gaussian import (
    EnhancedPoissonGaussianContaminationMixtureLoss,
    PoissonGaussianContaminationMixtureLoss,
    PoissonGaussianLikelihoodRatioLoss,
    PoissonGaussianLoss,
)

# Representation-level imbalanced-regression losses (PRIME proxies, ConR)
from .prime import ConR, PrimeLoss, UncertaintyAwareConR, conr_loss, uniform_proxy_targets

# Quantile losses
from .quantile import (
    MultiQuantileLoss,
    QuantileCrossoverLoss,
    QuantileLoss,
    quantile_loss,
)
from .rank_sim import RankSimLoss, rank_sim_regularizer

# Robust losses
from .robust import (
    AdaptiveRobustLoss,
    BarronLoss,
    CauchyLoss,
    CharbonnierLoss,
    CVaRLoss,
    LogCoshLoss,
    PseudoHuberLoss,
    TukeyBiweightLoss,
)

# SLS regression
from .sls import (
    MahalanobisFrontier,
    SLSLoss,
    UnionFrontier,
    VolumePreservingFlow,
)

# Split-measurement and corrected-score EIV losses
from .split_eiv import (
    CorrectedScoreEIVLoss,
    SplitMeasurementLoss,
    corrected_score_eiv_loss,
    split_measurement_loss,
)

# 1-D structural similarity (spectra, time series, profiles)
from .ssim import StructuralSimilarity1dLoss, structural_similarity_1d
from .student_t import (
    StudentTLoss,
    effective_precision,
    student_t_efficiency,
    student_t_nll,
)
from .student_t_mixture import StudentTMixture
from .transforms import (
    BoxCoxTransformLoss,
    LogTransformLoss,
    SqrtTransformLoss,
    TransformedTargetLoss,
    YeoJohnsonTransformLoss,
)

# Tweedie losses
from .tweedie import (
    CompoundPoissonLoss,
    GammaLoss,
    InverseGaussianLoss,
    TweedieLoss,
    tweedie_loss,
)
from .uncertain_gt import (
    ConsistencyRegLoss,
    NoisyTargetGaussianNLL,
    PseudoLabelConsistencyLoss,
    PseudoLabelNLL,
)

# Imbalanced regression losses
from .waldo import (
    WaldoConformal,
    WaldoCriticalValueRegressor,
    WaldoDensityConformal,
    WaldoPosteriorCalibrator,
    waldo_statistic,
)
from .wasserstein1d import DiscreteWasserstein1Loss, discrete_wasserstein1

__all__ = [
    "AFTLoss",
    "AdaptiveRobustLoss",
    "AsymmetricLaplaceNLLLoss",
    "BalancedMSELoss",
    "BalancedMSEBMC",
    "balanced_mse_bmc_loss",
    "BarronLoss",
    "BaseEIVLoss",
    "BaseLoss",
    "BetaNLLLoss",
    "BetaRegressionNLLLoss",
    "BinnedDensityLoss",
    "JointBinnedDensityLoss",
    "BinReweightedMSELoss",
    "BoxCoxTransformLoss",
    "CQR",
    "CTI",
    "ConformalizedDensity",
    "ContrastiveFlowConformal",
    "CVPlus",
    "CVaRLoss",
    "CauchyLoss",
    "CensoredGaussianNLLLoss",
    "CensoredQuantileLoss",
    "CharbonnierLoss",
    "CompoundPoissonLoss",
    "ConformalLoss",
    "ConformalPredictor",
    "ConR",
    "ConsistencyRegLoss",
    "ContrastiveFlowLoss",
    "CorrectedScoreEIVLoss",
    "CumulativeCDFLoss",
    "CumulativeLinkLoss",
    "DensityConformal",
    "DensityWeightedLoss",
    "DiscreteWasserstein1Loss",
    "DistributionLoss",
    "DistributionalConformal",
    "EnhancedPoissonGaussianContaminationMixtureLoss",
    "EnsembleBatchCP",
    "EnsembleEIVLoss",
    "EvidentialRegressionLoss",
    "ExpectileCrossoverLoss",
    "ExpectileLoss",
    "FaithfulGaussianLoss",
    "FeatureDistributionSmoother",
    "FocalRLoss",
    "FunctionalEIVLoss",
    "GEVNLLLoss",
    "GammaLoss",
    "GaussianCRPSLoss",
    "GaussianLatentForwardObservationNLLLoss",
    "GaussianNLLLoss",
    "GaussianWassersteinBoundLoss",
    "InputNoiseAugmentationLoss",
    "InputNoiseBinnedPDFLoss",
    "InputNoiseMDNLoss",
    "InverseGaussianLoss",
    "JohnsonSUNLLLoss",
    "KnownCovarianceGaussianNLL",
    "KnownCovarianceGaussianResult",
    "LDSLoss",
    "LatentMarginalizationLoss",
    "LevelSetConformalPredictor",
    "LinearNuisanceMarginal",
    "LocalConformal",
    "LocalConformalMAD",
    "LogCoshLoss",
    "LogTransformLoss",
    "LowRankGaussianLoss",
    "MahalanobisFrontier",
    "MarginalizedMultiSourceGaussianNLLLoss",
    "MarginalizedNuisanceGaussianNLLLoss",
    "MixtureDensityLoss",
    "MonteCarloConformal",
    "MultiExpectileLoss",
    "MultiQuantileLoss",
    "MultiTargetConformal",
    "MultivariateScoreConformal",
    "MultivariateGaussianLoss",
    "NegativeBinomialNLLLoss",
    "NeuralRatioLoss",
    "NoisyInputPredictor",
    "NoiseAwareDensityLoss",
    "NoisyTargetGaussianNLL",
    "NonExchangeableConformalRegressor",
    "NormalizingFlowLoss",
    "OrdinalCrossEntropyLoss",
    "PackedObservations",
    "OrthogonalDistanceRegressionLoss",
    "PoissonDevianceLoss",
    "PoissonGaussianLikelihoodRatioLoss",
    "PoissonGaussianLoss",
    "PoissonGaussianContaminationMixtureLoss",
    "PoissonLikelihoodRatioLoss",
    "PrevalenceAdjustedCP",
    "PrimeLoss",
    "PropensityWeightedLoss",
    "PseudoHuberLoss",
    "PseudoLabelConsistencyLoss",
    "PseudoLabelNLL",
    "QuantileCrossoverLoss",
    "QuantileLoss",
    "R2CConformal",
    "RankNContrastLoss",
    "RankSimLoss",
    "rank_sim_regularizer",
    "RegressionLoss",
    "RobustMultiSourceGaussianNLLLoss",
    "SLSConformal",
    "SLSLoss",
    "SQRLoss",
    "SinhArcsinhNLLLoss",
    "SkewNormalNLLLoss",
    "SkewTLoss",
    "SplitConformal",
    "SplitMeasurementLoss",
    "SqrtTransformLoss",
    "StructuralEIVLoss",
    "StructuralSimilarity1dLoss",
    "StudentTLoss",
    "StudentTMixture",
    "TransformedTargetLoss",
    "TukeyBiweightLoss",
    "TweedieLoss",
    "UACQR",
    "WaldoConformal",
    "WaldoCriticalValueRegressor",
    "WaldoDensityConformal",
    "WaldoPosteriorCalibrator",
    "waldo_statistic",
    "UnionFrontier",
    "UncertaintyAwareConR",
    "VolumePreservingFlow",
    "WeightedCrossEntropyLoss",
    "WeightedHuberLoss",
    "WeightedL1Loss",
    "WeightedLossWrapper",
    "WeightedMSELoss",
    "WeightedNLLLoss",
    "YeoJohnsonTransformLoss",
    "ZeroInflatedPoissonNLLLoss",
    "asymmetric_laplace_nll",
    "beta_nll_loss",
    "beta_regression_nll",
    "create_contrastive_flow_loss",
    "cumulative_cdf_loss",
    "discrete_wasserstein1",
    "create_flow_loss",
    "create_flow_model",
    "recommended_tail_bound",
    "create_gaussian_nll",
    "create_loss_from_config",
    "expectile_loss",
    "gaussian_wasserstein_bound_loss",
    "get_regression_loss",
    "gev_nll",
    "johnson_su_nll",
    "list_regression_losses",
    "known_covariance_gaussian_nll",
    "low_rank_output_dim",
    "marginalize_linear_nuisance",
    "quantile_loss",
    "rank_n_contrast_loss",
    "sinh_arcsinh_nll",
    "skew_normal_nll",
    "skew_t_nll",
    "student_t_nll",
    "student_t_efficiency",
    "effective_precision",
    "split_low_rank_gaussian_output",
    "sqr_loss",
    "structural_similarity_1d",
    "symmetric_spd_matrix_sqrt",
    "tweedie_loss",
    "conr_loss",
    "corrected_score_eiv_loss",
    "split_measurement_loss",
    "uniform_proxy_targets",
    "build_ratio_classifier",
    "in_batch_negative_index",
    "neural_ratio_logits",
    "neural_ratio_loss",
]
