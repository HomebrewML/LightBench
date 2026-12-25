"""LightBench: minimal, general capability benchmark for optimizers and adjacent training axes."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

try:
    __version__ = _pkg_version("lightbench")
except PackageNotFoundError:
    __version__ = "1.0.0"

from lightbench.audit import BenchmarkAudit, TaskAudit, audit_result
from lightbench.hpo import (
    HPO,
    FixedHPO,
    HPOConfig,
    HyperbandHPO,
    OptunaHPO,
    RandomHPO,
    SobolHPO,
    SuccessiveHalvingHPO,
    TransferHPO,
    TrialEvaluator,
    TrialResult,
    ZoomedSHAHPO,
    evaluate_probe,
    resolve_hpo,
)
from lightbench.modifiers import (
    ClipSpec,
    EMASpec,
    available_clips,
    available_emas,
    resolve_clip,
    resolve_ema,
)
from lightbench.optim import OptimizerSpec, normalize_storage, resolve_optimizer, storage_kwargs
from lightbench.precision import (
    PrecisionSpec,
    available_precisions,
    float_stochastic_round,
    fp8_quantize,
    resolve_precision,
    uniform_quantize,
)
from lightbench.runner import RunConfig, grid, run
from lightbench.schedule import ScheduleSpec, available_schedules, resolve_schedule
from lightbench.scoring import BenchmarkResult, cell_bracket
from lightbench.task import (
    Task,
    TaskState,
    TaskSuite,
    available,
    get_task,
    register,
    suite,
)
from lightbench.types import (
    ALL_DTYPES,
    Candidate,
    CellKey,
    CellSummary,
    PairwiseComparison,
    ProbeRecord,
    Rating,
    SpaceDim,
    TaskMeta,
    dtype_name,
    resolve_dtype,
)

__all__ = [
    "ALL_DTYPES",
    "HPO",
    "BenchmarkAudit",
    "BenchmarkResult",
    "Candidate",
    "CellKey",
    "CellSummary",
    "ClipSpec",
    "EMASpec",
    "FixedHPO",
    "HPOConfig",
    "HyperbandHPO",
    "OptimizerSpec",
    "OptunaHPO",
    "PairwiseComparison",
    "PrecisionSpec",
    "ProbeRecord",
    "RandomHPO",
    "Rating",
    "RunConfig",
    "ScheduleSpec",
    "SobolHPO",
    "SpaceDim",
    "SuccessiveHalvingHPO",
    "Task",
    "TaskAudit",
    "TaskMeta",
    "TaskState",
    "TaskSuite",
    "TransferHPO",
    "TrialEvaluator",
    "TrialResult",
    "ZoomedSHAHPO",
    "__version__",
    "audit_result",
    "available",
    "available_clips",
    "available_emas",
    "available_precisions",
    "available_schedules",
    "cell_bracket",
    "dtype_name",
    "evaluate_probe",
    "float_stochastic_round",
    "fp8_quantize",
    "get_task",
    "grid",
    "normalize_storage",
    "register",
    "resolve_clip",
    "resolve_dtype",
    "resolve_ema",
    "resolve_hpo",
    "resolve_optimizer",
    "resolve_precision",
    "resolve_schedule",
    "run",
    "storage_kwargs",
    "suite",
    "uniform_quantize",
]
