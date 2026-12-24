"""Core data structures, Candidate model, and dtype/filter helpers for LightBench 2.0."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import torch

ALL_DTYPES: frozenset[torch.dtype] = frozenset({torch.float64, torch.float32, torch.bfloat16, torch.float16})

_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "fp64": torch.float64,
    "float64": torch.float64,
    "double": torch.float64,
    "fp32": torch.float32,
    "float32": torch.float32,
    "float": torch.float32,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "half": torch.float16,
}

_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.float64: "float64",
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
}


def resolve_dtype(value: str | torch.dtype | None) -> torch.dtype | None:
    """Normalize a dtype alias or ``torch.dtype`` to a canonical ``torch.dtype``."""
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[key]
        raise ValueError(f"Unknown dtype '{value}'. Expected one of {sorted(_DTYPE_ALIASES)}.")
    raise TypeError(f"Unsupported dtype specification: {type(value)!r}")


def dtype_name(dt: torch.dtype) -> str:
    """Return the canonical string name for a ``torch.dtype``."""
    return _DTYPE_NAMES.get(dt, str(dt).removeprefix("torch."))


def normalize_precision_alias(value: str | torch.dtype) -> str:
    """Normalize dtype aliases (e.g. ``bf16`` -> ``bfloat16``) while preserving custom precision names."""
    if isinstance(value, torch.dtype):
        return dtype_name(value)
    key = value.strip().lower()
    if key in _DTYPE_ALIASES:
        return dtype_name(_DTYPE_ALIASES[key])
    return key


def _encode_float(value: float) -> float | str:
    if math.isfinite(value):
        return float(value)
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


def _decode_float(value: Any) -> float:
    return float(value)


@dataclass(frozen=True, slots=True)
class SpaceDim:
    """A single bounded hyperparameter search dimension mapped onto ``[0, 1]``."""

    name: str
    low: float
    high: float
    log: bool = True

    def decode(self, u: float) -> float:
        u = min(1.0, max(0.0, float(u)))
        if self.log:
            lo, hi = math.log10(self.low), math.log10(self.high)
            return float(10.0 ** (lo + u * (hi - lo)))
        return float(self.low + u * (self.high - self.low))

    def encode(self, v: float) -> float:
        v = float(v)
        if self.log:
            v = min(self.high, max(self.low, v))
            lo, hi = math.log10(self.low), math.log10(self.high)
            return float((math.log10(v) - lo) / (hi - lo))
        v = min(self.high, max(self.low, v))
        return float((v - self.low) / (self.high - self.low))


@dataclass(frozen=True, slots=True)
class TaskMeta:
    """Static metadata describing a LightBench capability task."""

    name: str
    family: str
    summary: str
    tags: frozenset[str] = field(default_factory=frozenset)
    default_steps: int = 1024
    cost_hint: float = 1.0
    supported_dtypes: frozenset[torch.dtype] = ALL_DTYPES
    stagnation_pruning: bool = True
    stochastic: bool = False
    max_d: float = 8.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "summary": self.summary,
            "tags": sorted(self.tags),
            "default_steps": self.default_steps,
            "cost_hint": self.cost_hint,
            "supported_dtypes": sorted(dtype_name(d) for d in self.supported_dtypes),
            "stagnation_pruning": self.stagnation_pruning,
            "stochastic": self.stochastic,
            "max_d": self.max_d,
        }


@dataclass(frozen=True, slots=True)
class Candidate:
    """Unified benchmarked configuration combining optimizer, HPO, precision, schedule, stabilizer, and metadata axes."""

    name: str
    optimizer: Any
    hpo: Any
    precision: Any
    schedule: Any = None
    clip: Any = None
    ema: Any = None
    axes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schedule is None:
            from lightbench.schedule import resolve_schedule

            object.__setattr__(self, "schedule", resolve_schedule("constant"))
        if self.clip is None:
            from lightbench.modifiers import resolve_clip

            object.__setattr__(self, "clip", resolve_clip("none"))
        if self.ema is None:
            from lightbench.modifiers import resolve_ema

            object.__setattr__(self, "ema", resolve_ema("none"))
        populated = dict(self.axes)
        populated.setdefault("optimizer", getattr(self.optimizer, "name", str(self.optimizer)))
        populated.setdefault("hpo", getattr(self.hpo, "name", str(self.hpo)))
        populated.setdefault("precision", getattr(self.precision, "name", str(self.precision)))
        populated.setdefault("storage", getattr(self.optimizer, "storage", "float32") or "float32")
        populated.setdefault("schedule", getattr(self.schedule, "name", str(self.schedule)))
        populated.setdefault("clip", getattr(self.clip, "name", str(self.clip)))
        populated.setdefault("ema", getattr(self.ema, "name", str(self.ema)))
        object.__setattr__(self, "axes", populated)


CellKey = tuple[str, str, int]  # (candidate_name, task_name, seed)


@dataclass(frozen=True, slots=True)
class ProbeRecord:
    """Outcome of testing one candidate at one continuous unbounded difficulty ``d >= 0.0``."""

    candidate: str
    axes: dict[str, str]
    task: str
    family: str
    tags: tuple[str, ...]
    seed: int
    difficulty: float
    difficulty_desc: str
    solved: bool
    progress: float
    best_metric: float
    init_metric: float
    target_metric: float
    steps_used: int
    steps_budget: int
    step_evals: int
    configs_tried: int
    wall_seconds: float
    hparams: dict[str, float]
    weight_decay: float = 0.0
    configs_solved: int = 0

    @property
    def optimizer(self) -> str:
        return self.axes.get("optimizer", self.candidate)

    @property
    def hpo(self) -> str:
        return self.axes.get("hpo", "unknown")

    @property
    def precision(self) -> str:
        return self.axes.get("precision", "float32")

    @property
    def dtype(self) -> str:
        return self.axes.get("precision", "float32")

    @property
    def storage(self) -> str:
        return self.axes.get("storage", "float32")

    @property
    def schedule(self) -> str:
        return self.axes.get("schedule", "constant")

    @property
    def clip(self) -> str:
        return self.axes.get("clip", "none")

    @property
    def ema(self) -> str:
        return self.axes.get("ema", "none")

    @property
    def solve_rate(self) -> float:
        return self.configs_solved / max(1, self.configs_tried)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate,
            "axes": dict(self.axes),
            "task": self.task,
            "family": self.family,
            "tags": list(self.tags),
            "seed": self.seed,
            "difficulty": _encode_float(self.difficulty),
            "difficulty_desc": self.difficulty_desc,
            "solved": bool(self.solved),
            "progress": _encode_float(self.progress),
            "best_metric": _encode_float(self.best_metric),
            "init_metric": _encode_float(self.init_metric),
            "target_metric": _encode_float(self.target_metric),
            "steps_used": int(self.steps_used),
            "steps_budget": int(self.steps_budget),
            "step_evals": int(self.step_evals),
            "configs_tried": int(self.configs_tried),
            "wall_seconds": _encode_float(self.wall_seconds),
            "hparams": {k: _encode_float(v) for k, v in self.hparams.items()},
            "weight_decay": _encode_float(self.weight_decay),
            "configs_solved": int(self.configs_solved),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeRecord:
        raw_axes = {str(k): str(v) for k, v in data.get("axes", {}).items()}
        candidate = str(data.get("candidate") or raw_axes.get("optimizer", data.get("optimizer", "")))
        if not raw_axes:
            prec = normalize_precision_alias(str(data.get("precision", data.get("dtype", "float32"))))
            raw_axes = {
                "optimizer": str(data.get("optimizer", candidate)),
                "hpo": str(data.get("hpo", "unknown")),
                "precision": prec,
                "storage": str(data.get("storage", "float32")),
                "schedule": str(data.get("schedule", "constant")),
                "clip": str(data.get("clip", "none")),
                "ema": str(data.get("ema", "none")),
            }
        elif "precision" in raw_axes:
            raw_axes["precision"] = normalize_precision_alias(raw_axes["precision"])

        steps_used = int(data.get("steps_used", 0))
        solved = bool(data["solved"])
        configs_solved = int(data["configs_solved"]) if "configs_solved" in data else (1 if solved else 0)
        return cls(
            candidate=candidate,
            axes=raw_axes,
            task=str(data["task"]),
            family=str(data["family"]),
            tags=tuple(str(t) for t in data.get("tags", ())),
            seed=int(data["seed"]),
            difficulty=_decode_float(data["difficulty"]),
            difficulty_desc=str(data.get("difficulty_desc", "")),
            solved=solved,
            progress=_decode_float(data.get("progress", 0.0)),
            best_metric=_decode_float(data.get("best_metric", math.inf)),
            init_metric=_decode_float(data.get("init_metric", 1.0)),
            target_metric=_decode_float(data.get("target_metric", 0.0)),
            steps_used=steps_used,
            steps_budget=int(data.get("steps_budget", 0)),
            step_evals=int(data.get("step_evals", steps_used)),
            configs_tried=int(data.get("configs_tried", 1)),
            wall_seconds=_decode_float(data.get("wall_seconds", 0.0)),
            hparams={k: _decode_float(v) for k, v in data.get("hparams", {}).items()},
            weight_decay=_decode_float(data.get("weight_decay", 0.0)),
            configs_solved=configs_solved,
        )


@dataclass(frozen=True, slots=True)
class CellSummary:
    """Bracketed difficulty summary in raw difficulty units ``d >= 0.0`` for one ``(candidate, task)``."""

    candidate: str
    axes: dict[str, str]
    task: str
    family: str
    tags: tuple[str, ...]
    lo: float
    hi: float
    score: float
    probes: int
    step_evals: int
    wall_seconds: float
    best_hparams: dict[str, float]
    difficulty_desc: str
    configs_tried: int = 0
    configs_solved: int = 0

    @property
    def optimizer(self) -> str:
        return self.axes.get("optimizer", self.candidate)

    @property
    def hpo(self) -> str:
        return self.axes.get("hpo", "unknown")

    @property
    def precision(self) -> str:
        return self.axes.get("precision", "float32")

    @property
    def dtype(self) -> str:
        return self.axes.get("precision", "float32")

    @property
    def storage(self) -> str:
        return self.axes.get("storage", "float32")

    @property
    def schedule(self) -> str:
        return self.axes.get("schedule", "constant")

    @property
    def clip(self) -> str:
        return self.axes.get("clip", "none")

    @property
    def ema(self) -> str:
        return self.axes.get("ema", "none")


@dataclass(frozen=True, slots=True)
class Rating:
    """Aggregated rating with both evaluation-bracket and cross-task bootstrap uncertainty."""

    candidate: str
    axes: dict[str, str]
    group: str
    score: float
    eval_lo: float
    eval_hi: float
    ci_lo: float
    ci_hi: float
    stat_se: float
    n_tasks: int
    n_probed_tasks: int
    n_probes: int
    step_evals: int
    wall_seconds: float
    status: str = "active"
    hp_solve_rate: float = 0.0

    @property
    def optimizer(self) -> str:
        return self.axes.get("optimizer", self.candidate)


@dataclass(frozen=True, slots=True)
class PairwiseComparison:
    """Paired comparison between two candidates over their common tasks."""

    a: str
    b: str
    delta: float
    eval_lo: float
    eval_hi: float
    ci_lo: float
    ci_hi: float
    prob_a_beats_b: float
    deterministic_winner: str | None


def make_meta_filter(
    *,
    tasks: Iterable[str] | None = None,
    families: Iterable[str] | None = None,
    exclude_families: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    exclude_tags: Iterable[str] | None = None,
    dtypes: Iterable[str | torch.dtype] | None = None,
) -> Callable[[str, str, Iterable[str], frozenset[torch.dtype] | str | None], bool]:
    """Return a reusable predicate matching task name, family, tags, and dtype support."""
    want_tasks = set(tasks) if tasks is not None else None
    want_fams = set(families) if families is not None else None
    drop_fams = set(exclude_families) if exclude_families is not None else set()
    want_tags = set(tags) if tags is not None else set()
    drop_tags = set(exclude_tags) if exclude_tags is not None else set()

    want_dtype_objs: frozenset[torch.dtype] | None = None
    want_dtype_names: frozenset[str] | None = None
    if dtypes is not None:
        raw_list = [d for d in dtypes if d is not None]
        norm_names: set[str] = set()
        resolved_objs: set[torch.dtype] = set()
        for item in raw_list:
            norm_names.add(normalize_precision_alias(item))
            try:
                dt = resolve_dtype(item)
                if dt is not None:
                    resolved_objs.add(dt)
            except (ValueError, TypeError):
                pass
        want_dtype_names = frozenset(norm_names)
        want_dtype_objs = frozenset(resolved_objs) if len(resolved_objs) == len(raw_list) else None

    def _match(
        name: str,
        family: str,
        item_tags: Iterable[str],
        supported_dtypes: frozenset[torch.dtype] | str | None = None,
    ) -> bool:
        if want_tasks is not None and name not in want_tasks:
            return False
        if want_fams is not None and family not in want_fams:
            return False
        if family in drop_fams:
            return False
        if want_tags or drop_tags:
            tset = set(item_tags)
            if want_tags and not want_tags.issubset(tset):
                return False
            if drop_tags and not drop_tags.isdisjoint(tset):
                return False
        if want_dtype_names is not None and supported_dtypes is not None:
            if isinstance(supported_dtypes, str):
                if normalize_precision_alias(supported_dtypes) not in want_dtype_names:
                    return False
            elif want_dtype_objs is not None and not want_dtype_objs.issubset(supported_dtypes):
                return False
        return True

    return _match
