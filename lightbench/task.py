"""Single-class batched task interface, registry, filtering suite, and LRU cache."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import torch
from torch import Tensor, nn

from lightbench.types import TaskMeta, make_meta_filter


@dataclass(slots=True)
class TaskState:
    """Mutable per-run state for a batch of task replicas."""

    tensors: dict[str, Tensor] = field(default_factory=dict)
    batch_dims: dict[str, int] = field(default_factory=dict)
    shared: dict[str, Any] = field(default_factory=dict)

    def compact(self, keep_idx: Tensor) -> None:
        """Restrict all per-replica state tensors to ``keep_idx``."""
        for key in list(self.tensors.keys()):
            dim = self.batch_dims.get(key, 0)
            self.tensors[key] = self.tensors[key].index_select(dim, keep_idx.to(device=self.tensors[key].device))


class Task(ABC):
    """Base class for every LightBench 2.2 capability task.

    Subclasses define ``meta``, ``describe_difficulty(d)``, ``__init__`` (calling
    ``super().__init__`` with ``init_params`` and ``target_metric``), ``loss_batch``,
    and ``metric_batch``. An instance IS a deterministic problem template at a
    specific ``(difficulty, device, dtype, seed)`` with ``d >= 0.0`` calibrated
    on ``[0, 1]`` and physical guard ``meta.max_d``.
    """

    meta: TaskMeta

    def __init__(
        self,
        difficulty: float,
        device: torch.device,
        dtype: torch.dtype,
        seed: int,
        init_params: tuple[Tensor, ...],
        target_metric: float,
    ) -> None:
        self.difficulty = float(difficulty)
        self.difficulty_desc = self.describe_difficulty(self.difficulty)
        self.device = device
        self.dtype = dtype
        self.seed = int(seed)
        self.init_params = tuple(p.detach().to(device=device, dtype=dtype).contiguous() for p in init_params)
        self.target_metric = float(target_metric)
        with torch.no_grad():
            stacked = tuple(p.unsqueeze(0) for p in self.init_params)
            self.init_metric = float(self.metric_batch(stacked, 0, self.new_state(1))[0].item())

    @property
    def task(self) -> Task:
        return self

    @classmethod
    @abstractmethod
    def describe_difficulty(cls, d: float) -> str:
        """Human-readable description of the task's knob(s) at difficulty ``d in [0, 1]``."""

    @classmethod
    def build_template(cls, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> Task:
        """Instantiate this task at ``(difficulty, device, dtype, seed)``."""
        return cls(difficulty, device, dtype, seed)  # type: ignore[call-arg]

    def spawn_replicas(self, n: int) -> list[list[nn.Parameter]]:
        """Create ``n`` independent parameter lists preserving native shapes."""
        return [[nn.Parameter(p.detach().clone()) for p in self.init_params] for _ in range(n)]

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        """Allocate fresh mutable state for ``n`` replicas."""
        return TaskState()

    def effective_steps(self, steps: int) -> int:
        """Return effective optimization step budget for this template (overridden by step-scaling tasks)."""
        return int(steps)

    def sample_batch(self, step: int, gen: torch.Generator) -> Any:
        """Sample a single shared batch (deterministic tasks return ``None``)."""
        return None

    @abstractmethod
    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Any, step: int, state: TaskState) -> Tensor:
        """Compute per-replica losses of shape ``(B,)`` from stacked params ``(B, *shape)``."""

    @abstractmethod
    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        """Compute per-replica non-negative error metrics of shape ``(B,)`` (lower is better)."""


BatchedTemplate = Task  # Back-compat alias for callers importing BatchedTemplate.
TaskClass = type[Task]

_REGISTRY: dict[str, TaskClass] = {}


def register(cls: TaskClass) -> TaskClass:
    """Register a ``Task`` subclass in the global registry."""
    name = cls.meta.name
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"Duplicate task registration: '{name}'")
    _REGISTRY[name] = cls
    return cls


def _ensure_loaded() -> None:
    if not _REGISTRY:
        import lightbench.tasks  # noqa: F401


def available() -> list[str]:
    """Return sorted names of all registered tasks."""
    _ensure_loaded()
    return sorted(_REGISTRY)


def get_task(name: str) -> TaskClass:
    """Fetch a registered ``Task`` class by name."""
    _ensure_loaded()
    if name not in _REGISTRY:
        raise KeyError(f"Unknown task '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


class TaskSuite:
    """Immutable, filterable collection of LightBench task classes."""

    def __init__(self, tasks: Iterable[TaskClass]) -> None:
        self.tasks: tuple[TaskClass, ...] = tuple(tasks)

    def __len__(self) -> int:
        return len(self.tasks)

    def __iter__(self):
        return iter(self.tasks)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(t.meta.name for t in self.tasks)

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(sorted({t.meta.family for t in self.tasks}))

    def filter(
        self,
        *,
        tasks: Iterable[str] | None = None,
        families: Iterable[str] | None = None,
        exclude_families: Iterable[str] | None = None,
        tags: Iterable[str] | None = None,
        exclude_tags: Iterable[str] | None = None,
        dtypes: Iterable[str | torch.dtype] | None = None,
        predicate: Callable[[TaskMeta], bool] | None = None,
    ) -> TaskSuite:
        """Return a new ``TaskSuite`` matching all specified filters."""
        match = make_meta_filter(
            tasks=tasks,
            families=families,
            exclude_families=exclude_families,
            tags=tags,
            exclude_tags=exclude_tags,
            dtypes=dtypes,
        )
        selected = [
            t
            for t in self.tasks
            if match(t.meta.name, t.meta.family, t.meta.tags, t.meta.supported_dtypes)
            and (predicate is None or predicate(t.meta))
        ]
        return TaskSuite(selected)


def suite(
    *,
    tasks: Iterable[str] | None = None,
    families: Iterable[str] | None = None,
    exclude_families: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    exclude_tags: Iterable[str] | None = None,
    dtypes: Iterable[str | torch.dtype] | None = None,
    predicate: Callable[[TaskMeta], bool] | None = None,
) -> TaskSuite:
    """Return all registered tasks filtered by the given criteria."""
    _ensure_loaded()
    base = TaskSuite(sorted(_REGISTRY.values(), key=lambda t: (t.meta.family, t.meta.name)))
    return base.filter(
        tasks=tasks,
        families=families,
        exclude_families=exclude_families,
        tags=tags,
        exclude_tags=exclude_tags,
        dtypes=dtypes,
        predicate=predicate,
    )


@lru_cache(maxsize=64)
def _cached_template(task_name: str, diff_key: float, device_str: str, dtype: torch.dtype, seed: int) -> Task:
    return get_task(task_name).build_template(diff_key, torch.device(device_str), dtype, seed)


def get_template(
    task: TaskClass | str,
    difficulty: float,
    device: torch.device | str,
    dtype: torch.dtype,
    seed: int,
) -> Task:
    """Return a deterministically cached ``Task`` instance reused across optimizers."""
    t = get_task(task) if isinstance(task, str) else task
    diff_key = round(max(0.0, float(difficulty)), 6)
    return _cached_template(t.meta.name, diff_key, str(torch.device(device)), dtype, int(seed))


def make_cpu_generator(seed: int, salt: int = 0) -> torch.Generator:
    """Create a deterministic CPU ``torch.Generator`` for reproducible initialization."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed((int(seed) * 1_000_003 + int(salt) * 97_409) & 0x7FFF_FFFF_FFFF_FFFF)
    return gen
