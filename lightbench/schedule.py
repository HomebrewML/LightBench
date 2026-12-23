"""First-class learning-rate schedule specifications and presets."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

ScheduleFn = Callable[[int, int], float]

_WARMUP_FRAC = 0.05
_MIN_MULT = 0.01


def _warmup_steps(total_steps: int, frac: float = _WARMUP_FRAC) -> int:
    if total_steps <= 1:
        return 0
    return max(1, min(total_steps - 1, round(frac * total_steps)))


def _sched_constant(step: int, total_steps: int) -> float:
    return 1.0


def _sched_warmup_constant(step: int, total_steps: int) -> float:
    w = _warmup_steps(total_steps)
    if w > 0 and step < w:
        return float(step + 1) / float(w)
    return 1.0


def _sched_cosine(step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    w = _warmup_steps(total_steps)
    if w > 0 and step < w:
        return float(step + 1) / float(w)
    denom = max(1, total_steps - 1 - w)
    prog = min(1.0, max(0.0, float(step - w) / float(denom)))
    return _MIN_MULT + (1.0 - _MIN_MULT) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _sched_cosine_zero(step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    w = _warmup_steps(total_steps)
    if w > 0 and step < w:
        return float(step + 1) / float(w)
    denom = max(1, total_steps - 1 - w)
    prog = min(1.0, max(0.0, float(step - w) / float(denom)))
    return 0.5 * (1.0 + math.cos(math.pi * prog))


def _sched_wsd(step: int, total_steps: int) -> float:
    """Warmup (5%) -> Stable (75%) -> linear Decay (20%) down to ``0.01``."""
    if total_steps <= 1:
        return 1.0
    w = _warmup_steps(total_steps)
    if w > 0 and step < w:
        return float(step + 1) / float(w)
    stable_end = max(w, round(0.80 * total_steps))
    if step < stable_end:
        return 1.0
    denom = max(1, total_steps - 1 - stable_end)
    prog = min(1.0, max(0.0, float(step - stable_end) / float(denom)))
    return 1.0 - (1.0 - _MIN_MULT) * prog


def _sched_linear(step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    w = _warmup_steps(total_steps)
    if w > 0 and step < w:
        return float(step + 1) / float(w)
    denom = max(1, total_steps - 1 - w)
    prog = min(1.0, max(0.0, float(step - w) / float(denom)))
    return 1.0 - (1.0 - _MIN_MULT) * prog


def _sched_inv_sqrt(step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    w = _warmup_steps(total_steps)
    if w > 0 and step < w:
        return float(step + 1) / float(w)
    return 1.0 / math.sqrt(max(1.0, float(step + 1) / float(max(1, w))))


@dataclass(frozen=True, slots=True)
class ScheduleSpec:
    """Named learning-rate multiplier schedule evaluated at ``(step, total_steps)``."""

    name: str
    fn: ScheduleFn
    warmup_frac: float = 0.0


_PRESETS: dict[str, ScheduleSpec] = {
    "constant": ScheduleSpec("constant", _sched_constant, warmup_frac=0.0),
    "warmup_constant": ScheduleSpec("warmup_constant", _sched_warmup_constant, warmup_frac=_WARMUP_FRAC),
    "cosine": ScheduleSpec("cosine", _sched_cosine, warmup_frac=_WARMUP_FRAC),
    "cosine_zero": ScheduleSpec("cosine_zero", _sched_cosine_zero, warmup_frac=_WARMUP_FRAC),
    "wsd": ScheduleSpec("wsd", _sched_wsd, warmup_frac=_WARMUP_FRAC),
    "linear": ScheduleSpec("linear", _sched_linear, warmup_frac=_WARMUP_FRAC),
    "inv_sqrt": ScheduleSpec("inv_sqrt", _sched_inv_sqrt, warmup_frac=_WARMUP_FRAC),
}


def available_schedules() -> list[str]:
    """Return sorted names of all built-in LR schedule presets."""
    return sorted(_PRESETS)


def resolve_schedule(spec: str | ScheduleSpec) -> ScheduleSpec:
    """Normalize a schedule preset name or ``ScheduleSpec``."""
    if isinstance(spec, ScheduleSpec):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in _PRESETS:
            return _PRESETS[key]
        raise ValueError(f"Unknown schedule '{spec}'. Available: {sorted(_PRESETS)}")
    raise TypeError(f"Unsupported schedule specification: {type(spec)!r}")
