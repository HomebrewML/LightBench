"""LightBench 2.0: principled, fast capability benchmark suite for PyTorch optimizers."""

from lightbench.hpo import HPOConfig
from lightbench.optim import OptimizerSpec, resolve_optimizer
from lightbench.runner import RunConfig, run
from lightbench.scoring import BenchmarkResult, cell_bracket
from lightbench.task import BatchedTemplate, Task, TaskState, TaskSuite, available, get_task, register, suite
from lightbench.types import (
    ALL_DTYPES,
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
    "CellKey",
    "CellSummary",
    "HPOConfig",
    "OptimizerSpec",
    "PairwiseComparison",
    "ProbeRecord",
    "Rating",
    "RunConfig",
    "SpaceDim",
    "Task",
    "TaskMeta",
    "TaskState",
    "TaskSuite",
    "available",
    "cell_bracket",
    "dtype_name",
    "get_task",
    "register",
    "resolve_dtype",
    "resolve_optimizer",
    "run",
    "suite",
]
