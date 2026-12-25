"""Shared task helpers: RMS error, bf16/fp16-exact nonzero optima, and exact Student-t sampling."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def rms(x: Tensor) -> Tensor:
    """Per-replica root-mean-square across all non-batch dimensions."""
    return x.flatten(1).square().mean(dim=-1).sqrt()


def nonzero_optimum(
    shape: tuple[int, ...],
    gen: torch.Generator,
    *,
    low: float = 0.5,
    high: float = 2.0,
    scale: float = 1.0,
) -> Tensor:
    """Generate a random-sign nonzero optimum exact in ``bfloat16``, ``float16``, ``float32``, and ``float64``."""
    signs = torch.where(torch.randint(0, 2, shape, generator=gen) == 0, -1.0, 1.0).to(torch.float64)
    mags = low + (high - low) * torch.rand(shape, generator=gen, dtype=torch.float64)
    # Values in [0.5, 2.0] quantized to bfloat16 (7 mantissa bits) are also exact in float16 (10 mantissa bits).
    exact = (signs * mags).to(torch.bfloat16).to(torch.float64)
    return exact * float(scale)


def sample_gamma(shape: tuple[int, ...], alpha: float, gen: torch.Generator) -> Tensor:
    """Exact deterministic Gamma(alpha, rate=1) sampler using a caller-supplied CPU ``torch.Generator``."""
    if alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if alpha < 1.0:
        g_boost = sample_gamma(shape, alpha + 1.0, gen)
        u = torch.rand(shape, generator=gen, dtype=torch.float64).clamp_min(1e-12)
        return g_boost * u.pow(1.0 / alpha)

    d = alpha - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    out = torch.empty(shape, dtype=torch.float64)
    remaining = torch.ones(shape, dtype=torch.bool)
    # Marsaglia-Tsang acceptance rate exceeds 95% for all alpha >= 1.
    while bool(remaining.any()):
        n_rem = int(remaining.sum().item())
        z = torch.randn(n_rem, generator=gen, dtype=torch.float64)
        v = (1.0 + c * z).pow(3)
        u = torch.rand(n_rem, generator=gen, dtype=torch.float64).clamp_min(1e-15)
        accept = (v > 0.0) & (
            (u < 1.0 - 0.0331 * z.pow(4))
            | (torch.log(u) < 0.5 * z.square() + d * (1.0 - v + torch.log(v.clamp_min(1e-15))))
        )
        if bool(accept.any()):
            idx = remaining.nonzero(as_tuple=False)[accept]
            vals = d * v[accept]
            out[tuple(idx.T)] = vals
            remaining[tuple(idx.T)] = False
    return out


def sample_student_t(shape: tuple[int, ...], df: float, gen: torch.Generator) -> Tensor:
    """Exact deterministic Student-t(df) draws via ``Z / sqrt(Chi2(df) / df)``."""
    z = torch.randn(shape, generator=gen, dtype=torch.float64)
    chi2 = 2.0 * sample_gamma(shape, 0.5 * df, gen)
    return z / (chi2 / df).clamp_min(1e-12).sqrt()
