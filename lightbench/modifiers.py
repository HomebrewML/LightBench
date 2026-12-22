"""Orthogonal stabilizer axes: gradient clipping (ClipSpec) and weight averaging (EMASpec)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

ClipFn = Callable[[Sequence[nn.Parameter]], None]


def _clip_global_norm(params: Sequence[nn.Parameter], max_norm: float) -> None:
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    total_sq = 0.0
    for g in grads:
        total_sq += float(g.detach().float().square().sum().item())
    total_norm = math.sqrt(total_sq)
    if not math.isfinite(total_norm) or total_norm <= max_norm:
        return
    scale = max_norm / (total_norm + 1e-6)
    with torch.no_grad():
        for g in grads:
            g.mul_(scale)


def _clip_norm_0_5(params: Sequence[nn.Parameter]) -> None:
    _clip_global_norm(params, 0.5)


def _clip_norm_1(params: Sequence[nn.Parameter]) -> None:
    _clip_global_norm(params, 1.0)


def _clip_norm_5(params: Sequence[nn.Parameter]) -> None:
    _clip_global_norm(params, 5.0)


def _clip_value_1(params: Sequence[nn.Parameter]) -> None:
    with torch.no_grad():
        for p in params:
            if p.grad is not None and torch.isfinite(p.grad).all():
                p.grad.clamp_(-1.0, 1.0)


def _clip_agc(params: Sequence[nn.Parameter]) -> None:
    """NFNet Adaptive Gradient Clipping (clip_factor=0.05, eps=1e-3)."""
    clip_factor = 0.05
    eps = 1e-3
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                continue
            g_norm = float(p.grad.detach().float().norm().item())
            if not math.isfinite(g_norm):
                continue
            p_norm = max(float(p.detach().float().norm().item()), eps)
            max_g = clip_factor * p_norm
            if g_norm > max_g:
                p.grad.mul_(max_g / (g_norm + 1e-6))


@dataclass(frozen=True, slots=True)
class ClipSpec:
    """Named per-replica gradient clipping policy applied before optimizer steps."""

    name: str
    fn: ClipFn | None = None
    description: str = ""


@dataclass(frozen=True, slots=True)
class EMASpec:
    """Named weight-averaging policy maintained in float32 shadow buffers for evaluation."""

    name: str
    beta: float = 0.0
    swa_start_frac: float | None = None
    description: str = ""


_CLIP_PRESETS: dict[str, ClipSpec] = {
    "none": ClipSpec("none", None, "No gradient clipping"),
    "norm0.5": ClipSpec("norm0.5", _clip_norm_0_5, "Global L2 norm clip (max_norm=0.5)"),
    "norm1": ClipSpec("norm1", _clip_norm_1, "Global L2 norm clip (max_norm=1.0)"),
    "norm5": ClipSpec("norm5", _clip_norm_5, "Global L2 norm clip (max_norm=5.0)"),
    "agc": ClipSpec("agc", _clip_agc, "NFNet Adaptive Gradient Clipping (factor=0.05, eps=1e-3)"),
    "value1": ClipSpec("value1", _clip_value_1, "Elementwise value clip in [-1, 1]"),
}

_EMA_PRESETS: dict[str, EMASpec] = {
    "none": EMASpec("none", beta=0.0, swa_start_frac=None, description="No weight averaging"),
    "ema99": EMASpec("ema99", beta=0.99, swa_start_frac=None, description="Bias-corrected EMA (beta=0.99)"),
    "ema995": EMASpec("ema995", beta=0.995, swa_start_frac=None, description="Bias-corrected EMA (beta=0.995)"),
    "swa": EMASpec(
        "swa",
        beta=0.0,
        swa_start_frac=0.75,
        description="Stochastic Weight Averaging over final 25% of steps",
    ),
}


def available_clips() -> list[str]:
    """Return sorted names of all built-in gradient clipping presets."""
    return sorted(_CLIP_PRESETS)


def resolve_clip(spec: str | ClipSpec) -> ClipSpec:
    """Normalize a clipping preset name or ``ClipSpec``."""
    if isinstance(spec, ClipSpec):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in _CLIP_PRESETS:
            return _CLIP_PRESETS[key]
        raise ValueError(f"Unknown clip '{spec}'. Available: {sorted(_CLIP_PRESETS)}")
    raise TypeError(f"Unsupported clip specification: {type(spec)!r}")


def available_emas() -> list[str]:
    """Return sorted names of all built-in weight-averaging presets."""
    return sorted(_EMA_PRESETS)


def resolve_ema(spec: str | EMASpec) -> EMASpec:
    """Normalize a weight-averaging preset name or ``EMASpec``."""
    if isinstance(spec, EMASpec):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in _EMA_PRESETS:
            return _EMA_PRESETS[key]
        raise ValueError(f"Unknown ema '{spec}'. Available: {sorted(_EMA_PRESETS)}")
    raise TypeError(f"Unsupported ema specification: {type(spec)!r}")
