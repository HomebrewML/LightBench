"""PrismBO: Unified SOTA telemetry-aware hyperparameter optimization for LightBench."""

from .acquisition import TrustRegionState, generate_raasp_candidates, log_ei_max, log_ei_min, optimize_acquisition
from .multifidelity import FreezeThawRunner, FrozenConfig
from .optimizer import PrismBO, PrismBOConfig
from .sampler import PrismBOSampler
from .space import ParamSpec, SearchSpace, infer_role_and_group
from .surrogate import (
    ExactGPModel,
    LogRhoLinearModel,
    MultiFidelityGP,
    TargetWarper,
    TelemetryCalibrator,
    TelemetrySurrogateSuite,
    fit_hdiff_prior,
)
from .telemetry import GroupDiagnostics, TelemetryTracker, TrialTelemetry, extrapolate_learning_curve

__all__ = [
    "ExactGPModel",
    "FreezeThawRunner",
    "FrozenConfig",
    "GroupDiagnostics",
    "LogRhoLinearModel",
    "MultiFidelityGP",
    "ParamSpec",
    "PrismBO",
    "PrismBOConfig",
    "PrismBOSampler",
    "SearchSpace",
    "TargetWarper",
    "TelemetryCalibrator",
    "TelemetrySurrogateSuite",
    "TelemetryTracker",
    "TrialTelemetry",
    "TrustRegionState",
    "extrapolate_learning_curve",
    "fit_hdiff_prior",
    "generate_raasp_candidates",
    "infer_role_and_group",
    "log_ei_max",
    "log_ei_min",
    "optimize_acquisition",
]
