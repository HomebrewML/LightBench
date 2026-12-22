"""LightBench 2.0: minimal, general capability benchmark for optimizers and adjacent axes."""

import os

# HeavyBall 4.0 invokes torch.compile/inductor on tiny models unless disabled; eager is far faster here.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from lightbench.hpo import (  # noqa: E402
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
from lightbench.optim import OptimizerSpec, normalize_storage, resolve_optimizer, storage_kwargs  # noqa: E402
from lightbench.precision import (  # noqa: E402
    PrecisionSpec,
    available_precisions,
    float_stochastic_round,
    fp8_quantize,
    resolve_precision,
    uniform_quantize,
)
from lightbench.runner import RunConfig, grid, run  # noqa: E402
from lightbench.schedule import ScheduleSpec, available_schedules, resolve_schedule  # noqa: E402
from lightbench.scoring import BenchmarkResult, cell_bracket  # noqa: E402
from lightbench.task import (  # noqa: E402
    BatchedTemplate,
    Task,
    TaskState,
    TaskSuite,
    available,
    get_task,
    register,
    suite,
)
from lightbench.types import (  # noqa: E402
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
    "BatchedTemplate",
    "BenchmarkResult",
    "Candidate",
    "CellKey",
    "CellSummary",
    "FixedHPO",
    "HPO",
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
    "TaskMeta",
    "TaskState",
    "TaskSuite",
    "TransferHPO",
    "TrialEvaluator",
    "TrialResult",
    "ZoomedSHAHPO",
    "available",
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
    "resolve_dtype",
    "resolve_hpo",
    "resolve_optimizer",
    "resolve_precision",
    "resolve_schedule",
    "run",
    "storage_kwargs",
    "suite",
    "uniform_quantize",
]
