"""PrismBO: Unified SOTA telemetry-aware hyperparameter optimization for LightBench."""

from .acquisition import TrustRegionState, generate_raasp_candidates, log_ei_max, log_ei_min, optimize_acquisition
from .multifidelity import FreezeThawRunner, FreezeThawScheduler, FrozenConfig, StartAction, ThawAction
from .optimizer import PrismBO, PrismBOConfig
from .sampler import PrismBOSampler
from .space import ParamSpec, SearchSpace, infer_role_and_group
from .surrogate import (
    CalibratedGradGP,
    ExactGPModel,
    FreezeThawGP,
    LogRhoLinearModel,
    MultiFidelityGP,
    PriorStudy,
    RGPETransferPrior,
    TargetWarper,
    TelemetryCalibrator,
    TelemetrySurrogateSuite,
    TrajectoryPredictor,
    fit_hdiff_prior,
    fit_telemetry_ensemble_prior,
)
from .telemetry import (
    TELEMETRY_FEATURE_NAMES,
    GroupDiagnostics,
    OnlinePruner,
    TelemetryTracker,
    TrialTelemetry,
    extrapolate_learning_curve,
)

__all__ = [
    "CalibratedGradGP",
    "ExactGPModel",
    "FreezeThawGP",
    "FreezeThawRunner",
    "FreezeThawScheduler",
    "FrozenConfig",
    "GroupDiagnostics",
    "LogRhoLinearModel",
    "MultiFidelityGP",
    "OnlinePruner",
    "ParamSpec",
    "PriorStudy",
    "PrismBO",
    "PrismBOConfig",
    "PrismBOSampler",
    "RGPETransferPrior",
    "SearchSpace",
    "StartAction",
    "TELEMETRY_FEATURE_NAMES",
    "TargetWarper",
    "TelemetryCalibrator",
    "TelemetrySurrogateSuite",
    "TelemetryTracker",
    "ThawAction",
    "TrajectoryPredictor",
    "TrialTelemetry",
    "TrustRegionState",
    "extrapolate_learning_curve",
    "fit_hdiff_prior",
    "fit_telemetry_ensemble_prior",
    "generate_raasp_candidates",
    "infer_role_and_group",
    "log_ei_max",
    "log_ei_min",
    "optimize_acquisition",
]
