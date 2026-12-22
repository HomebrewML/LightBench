"""Core data structures and dtype helpers for LightBench 2.0."""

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
    if dt in _DTYPE_NAMES:
        return _DTYPE_NAMES[dt]
    return str(dt).removeprefix("torch.")


def _encode_float(value: float) -> float | str:
    if math.isfinite(value):
        return float(value)
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


def _decode_float(value: Any) -> float:
    if isinstance(value, str):
        return float(value)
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
        }


@dataclass(frozen=True, slots=True)
class ProbeRecord:
    """Outcome of testing one optimizer at one continuous difficulty ``d in [0, 1]``."""

    optimizer: str
    task: str
    family: str
    tags: tuple[str, ...]
    dtype: str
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
    wall_seconds: float
    hparams: dict[str, float]
    weight_decay: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer,
            "task": self.task,
            "family": self.family,
            "tags": list(self.tags),
            "dtype": self.dtype,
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
            "wall_seconds": _encode_float(self.wall_seconds),
            "hparams": {k: _encode_float(v) for k, v in self.hparams.items()},
            "weight_decay": _encode_float(self.weight_decay),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeRecord:
        return cls(
            optimizer=str(data["optimizer"]),
            task=str(data["task"]),
            family=str(data["family"]),
            tags=tuple(str(t) for t in data.get("tags", ())),
            dtype=dtype_name(resolve_dtype(data["dtype"]) or torch.float32),
            seed=int(data["seed"]),
            difficulty=_decode_float(data["difficulty"]),
            difficulty_desc=str(data.get("difficulty_desc", "")),
            solved=bool(data["solved"]),
            progress=_decode_float(data.get("progress", 0.0)),
            best_metric=_decode_float(data.get("best_metric", math.inf)),
            init_metric=_decode_float(data.get("init_metric", 1.0)),
            target_metric=_decode_float(data.get("target_metric", 0.0)),
            steps_used=int(data.get("steps_used", 0)),
            steps_budget=int(data.get("steps_budget", 0)),
            wall_seconds=_decode_float(data.get("wall_seconds", 0.0)),
            hparams={k: _decode_float(v) for k, v in data.get("hparams", {}).items()},
            weight_decay=_decode_float(data.get("weight_decay", 0.0)),
        )


CellKey = tuple[str, str, str, int]  # (optimizer, task, dtype, seed)


@dataclass(frozen=True, slots=True)
class CellSummary:
    """Bracketed difficulty summary (0..100 scale) for one ``(optimizer, task, dtype)``."""

    optimizer: str
    task: str
    family: str
    tags: tuple[str, ...]
    dtype: str
    lo: float
    hi: float
    score: float
    probes: int
    wall_seconds: float
    best_hparams: dict[str, float]
    difficulty_desc: str


@dataclass(frozen=True, slots=True)
class Rating:
    """Aggregated rating with both evaluation-bracket and cross-task bootstrap uncertainty."""

    optimizer: str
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
    wall_seconds: float
    status: str = "active"


@dataclass(frozen=True, slots=True)
class PairwiseComparison:
    """Paired comparison between two optimizers over their common ``(task, dtype)`` cells."""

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
) -> Callable[[str, str, Iterable[str], frozenset[torch.dtype] | None], bool]:
    """Return a reusable predicate matching task name, family, tags, and dtype support."""
    want_tasks = set(tasks) if tasks is not None else None
    want_fams = set(families) if families is not None else None
    drop_fams = set(exclude_families) if exclude_families is not None else set()
    want_tags = set(tags) if tags is not None else set()
    drop_tags = set(exclude_tags) if exclude_tags is not None else set()
    want_dtypes = frozenset(resolve_dtype(d) for d in dtypes if d is not None) if dtypes is not None else None
    want_dtype_names = frozenset(dtype_name(d) for d in want_dtypes) if want_dtypes is not None else None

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
        if want_dtypes is not None and supported_dtypes is not None:
            if isinstance(supported_dtypes, str):
                if supported_dtypes not in want_dtype_names:  # type: ignore[operator]
                    return False
            elif not want_dtypes.issubset(supported_dtypes):
                return False
        return True

    return _match
