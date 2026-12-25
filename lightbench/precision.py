"""First-class precision, mixed-precision, stochastic-rounding, and quantization specs."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from lightbench.types import dtype_name, resolve_dtype

Quantizer = Callable[[Tensor, torch.Generator], Tensor]


def _rand_like_cpu_safe(x: Tensor, gen: torch.Generator | None) -> Tensor:
    """Draw uniform ``[0, 1)`` floats on ``x.device`` using a generator matching device safely."""
    if gen is None:
        return torch.rand(x.shape, device=x.device, dtype=torch.float32)
    if gen.device == x.device:
        return torch.rand(x.shape, generator=gen, device=x.device, dtype=torch.float32)
    return torch.rand(x.shape, generator=gen, device=gen.device, dtype=torch.float32).to(device=x.device)


def uniform_quantize(
    x: Tensor,
    bits: int,
    *,
    stochastic: bool = False,
    block_size: int | None = None,
    gen: torch.Generator | None = None,
) -> Tensor:
    """Symmetric uniform INT-``bits`` quantization with per-tensor or blockwise absmax scaling."""
    if bits < 2:
        raise ValueError(f"bits must be >= 2, got {bits}")
    orig_dtype = x.dtype
    xf = x.float()
    levels = float((1 << (bits - 1)) - 1)

    if block_size is not None and xf.numel() > 0:
        flat = xf.reshape(-1)
        finite_flat = torch.isfinite(flat)
        pad = (-flat.numel()) % block_size
        if pad:
            flat_p = torch.nn.functional.pad(flat, (0, pad))
            fin_p = torch.nn.functional.pad(finite_flat, (0, pad), value=False)
        else:
            flat_p = flat
            fin_p = finite_flat
        blocks = flat_p.view(-1, block_size)
        fin_blocks = fin_p.view(-1, block_size)
        safe_blocks = torch.where(fin_blocks, blocks.abs(), torch.zeros_like(blocks))
        scale = safe_blocks.amax(dim=-1, keepdim=True).clamp_min(1e-12) / levels
        scaled = blocks / scale
        if stochastic:
            u = _rand_like_cpu_safe(scaled, gen)
            q = torch.floor(scaled + u)
        else:
            q = torch.round(scaled)
        q = q.clamp(-levels, levels) * scale
        q_flat = q.reshape(-1)[: xf.numel()]
        return torch.where(finite_flat, q_flat, flat).view_as(x).to(orig_dtype)

    finite_mask = torch.isfinite(xf)
    absmax = torch.where(finite_mask, xf.abs(), torch.zeros_like(xf)).amax().clamp_min(1e-12)
    scale = absmax / levels
    scaled = xf / scale
    if stochastic:
        u = _rand_like_cpu_safe(scaled, gen)
        q = torch.floor(scaled + u)
    else:
        q = torch.round(scaled)
    q_out = q.clamp(-levels, levels) * scale
    return torch.where(finite_mask, q_out, xf).to(orig_dtype)


def fp8_quantize(
    x: Tensor,
    fmt: str = "e4m3",
    *,
    stochastic: bool = False,
    gen: torch.Generator | None = None,
) -> Tensor:
    """OCP FP8 (``e4m3`` or ``e5m2``) with per-tensor dynamic scaling.

    Uses native ``torch.float8_e4m3fn`` / ``torch.float8_e5m2`` for round-to-nearest
    and bit-accurate PyTorch rounding when ``stochastic=True``.
    """
    key = fmt.lower()
    if key == "e4m3":
        ebits, mbits, max_val, fp8_dtype = 4, 3, 448.0, torch.float8_e4m3fn
    elif key == "e5m2":
        ebits, mbits, max_val, fp8_dtype = 5, 2, 57344.0, torch.float8_e5m2
    else:
        raise ValueError(f"Unsupported FP8 format '{fmt}'. Expected 'e4m3' or 'e5m2'.")

    orig_dtype = x.dtype
    xf = x.float()
    finite_mask = torch.isfinite(xf)
    absmax = torch.where(finite_mask, xf.abs(), torch.zeros_like(xf)).amax().clamp_min(1e-12)
    scale = absmax / max_val
    scaled = xf / scale

    if not stochastic:
        q_nat = scaled.to(fp8_dtype).to(torch.float32) * scale
        return torch.where(finite_mask, q_nat, xf).to(orig_dtype)

    sign = torch.sign(scaled)
    mag = scaled.abs()
    bias = (1 << (ebits - 1)) - 1
    min_normal_exp = 1 - bias
    min_normal = math.ldexp(1.0, min_normal_exp)
    subnormal_step = math.ldexp(1.0, min_normal_exp - mbits)
    levels = float(1 << mbits)

    # Normal numbers: quantize mantissa in [1, 2) with mbits fractional bits.
    safe_mag = mag.clamp_min(min_normal)
    mant, exp = torch.frexp(safe_mag)  # safe_mag = mant * 2^exp, mant in [0.5, 1)
    norm_mant = mant * 2.0  # in [1, 2)
    norm_exp = exp - 1
    frac = (norm_mant - 1.0) * levels
    u = _rand_like_cpu_safe(mag, gen)
    q_frac = torch.floor(frac + u)
    q_norm = torch.ldexp(1.0 + q_frac / levels, norm_exp)

    # Subnormal numbers: uniform grid with spacing 2^(min_normal_exp - mbits).
    sub_scaled = mag / subnormal_step
    q_sub = torch.floor(sub_scaled + u) * subnormal_step

    q_mag = torch.where(mag >= min_normal, q_norm, q_sub).clamp(0.0, max_val)
    out = sign * q_mag * scale
    return torch.where(finite_mask, out, xf).to(orig_dtype)


def float_stochastic_round(x: Tensor, target_dtype: torch.dtype, gen: torch.Generator | None = None) -> Tensor:
    """Bit-level stochastic rounding from ``float32`` onto the exact ``bfloat16`` or ``float16`` lattice.

    Returns a tensor of the same dtype as ``x`` (typically ``float32``) whose values lie strictly on the
    representable grid of ``target_dtype``, with unbiased rounding expectation.
    """
    if target_dtype == torch.bfloat16:
        orig_dtype = x.dtype
        xf = x.float().contiguous()
        bits = xf.view(torch.int32)
        u = _rand_like_cpu_safe(xf, gen)
        noise = (u * float(1 << 16)).to(torch.int32)
        # Round magnitude toward +inf / -inf unbiasedly by keeping finite signed magnitude rounding.
        abs_bits = bits & 0x7FFF_FFFF
        sign_bit = bits & -2147483648  # 0x8000_0000
        rounded_abs = (abs_bits + noise).bitwise_and(-65536)  # clear lower 16 bits
        rounded_abs = rounded_abs.clamp_max(0x7F7F_0000)  # max finite bfloat16
        out = (sign_bit | rounded_abs).view(torch.float32)
        return torch.where(torch.isfinite(xf), out, xf).to(orig_dtype)

    if target_dtype == torch.float16:
        orig_dtype = x.dtype
        xf = x.float().contiguous()
        # FP32 has 23 mantissa bits; FP16 has 10 -> 13 discarded mantissa bits for normals.
        bits = xf.view(torch.int32)
        u = _rand_like_cpu_safe(xf, gen)
        noise = (u * float(1 << 13)).to(torch.int32)
        abs_bits = bits & 0x7FFF_FFFF
        sign_bit = bits & -2147483648
        rounded_abs = (abs_bits + noise).bitwise_and(-8192)  # clear lower 13 bits
        norm_val = (sign_bit | rounded_abs).view(torch.float32)

        # Handle FP16 subnormal range [0, 2^-14) on exact step 2^-24.
        sub_step = math.ldexp(1.0, -24)
        sub_scaled = xf.abs() / sub_step
        sub_mag = torch.floor(sub_scaled + u) * sub_step
        sub_val = torch.copysign(sub_mag, xf)

        min_norm_fp16 = math.ldexp(1.0, -14)
        out = torch.where(xf.abs() >= min_norm_fp16, norm_val, sub_val)
        out = out.clamp(-65504.0, 65504.0)
        return torch.where(torch.isfinite(xf), out, xf).to(orig_dtype)

    raise ValueError(f"float_stochastic_round only supports bfloat16/float16, got {target_dtype}")


@dataclass(frozen=True, slots=True)
class PrecisionSpec:
    """Controls parameter dtype, compute dtype, and optional param/grad/post-step quantizers."""

    name: str
    param_dtype: torch.dtype = torch.float32
    compute_dtype: torch.dtype = torch.float32
    param_quant: Quantizer | None = None
    grad_quant: Quantizer | None = None
    post_step_quant: Quantizer | None = None

    def required_dtypes(self) -> frozenset[torch.dtype]:
        return frozenset({self.param_dtype, self.compute_dtype})


def _sr_bf16(x: Tensor, gen: torch.Generator) -> Tensor:
    return float_stochastic_round(x, torch.bfloat16, gen)


def _sr_fp16(x: Tensor, gen: torch.Generator) -> Tensor:
    return float_stochastic_round(x, torch.float16, gen)


def _q_fp8_e4m3(x: Tensor, gen: torch.Generator) -> Tensor:
    return fp8_quantize(x, fmt="e4m3", stochastic=False, gen=gen)


def _q_fp8_e5m2(x: Tensor, gen: torch.Generator) -> Tensor:
    return fp8_quantize(x, fmt="e5m2", stochastic=False, gen=gen)


def _q_int8(x: Tensor, gen: torch.Generator) -> Tensor:
    return uniform_quantize(x, bits=8, stochastic=False, gen=gen)


def _q_int8_sr(x: Tensor, gen: torch.Generator) -> Tensor:
    return uniform_quantize(x, bits=8, stochastic=True, gen=gen)


def _q_int4(x: Tensor, gen: torch.Generator) -> Tensor:
    return uniform_quantize(x, bits=4, stochastic=False, gen=gen)


def _q_int4_sr(x: Tensor, gen: torch.Generator) -> Tensor:
    return uniform_quantize(x, bits=4, stochastic=True, gen=gen)


_PRESETS: dict[str, PrecisionSpec] = {
    "float64": PrecisionSpec("float64", torch.float64, torch.float64),
    "float32": PrecisionSpec("float32", torch.float32, torch.float32),
    "bfloat16": PrecisionSpec("bfloat16", torch.bfloat16, torch.bfloat16),
    "float16": PrecisionSpec("float16", torch.float16, torch.float16),
    "amp_bf16": PrecisionSpec("amp_bf16", torch.float32, torch.bfloat16),
    "amp_fp16": PrecisionSpec("amp_fp16", torch.float32, torch.float16),
    "bf16_sr": PrecisionSpec("bf16_sr", torch.float32, torch.bfloat16, post_step_quant=_sr_bf16),
    "fp16_sr": PrecisionSpec("fp16_sr", torch.float32, torch.float16, post_step_quant=_sr_fp16),
    "grad_fp8_e4m3": PrecisionSpec("grad_fp8_e4m3", torch.float32, torch.float32, grad_quant=_q_fp8_e4m3),
    "grad_fp8_e5m2": PrecisionSpec("grad_fp8_e5m2", torch.float32, torch.float32, grad_quant=_q_fp8_e5m2),
    "grad_int8": PrecisionSpec("grad_int8", torch.float32, torch.float32, grad_quant=_q_int8),
    "grad_int8_sr": PrecisionSpec("grad_int8_sr", torch.float32, torch.float32, grad_quant=_q_int8_sr),
    "grad_int4": PrecisionSpec("grad_int4", torch.float32, torch.float32, grad_quant=_q_int4),
    "grad_int4_sr": PrecisionSpec("grad_int4_sr", torch.float32, torch.float32, grad_quant=_q_int4_sr),
    "weight_fp8_e4m3": PrecisionSpec("weight_fp8_e4m3", torch.float32, torch.float32, param_quant=_q_fp8_e4m3),
    "weight_int8": PrecisionSpec("weight_int8", torch.float32, torch.float32, param_quant=_q_int8),
    "weight_int4": PrecisionSpec("weight_int4", torch.float32, torch.float32, param_quant=_q_int4),
}


def available_precisions() -> list[str]:
    """Return sorted names of all built-in precision/quantization presets."""
    return sorted(_PRESETS)


def resolve_precision(spec: str | torch.dtype | PrecisionSpec) -> PrecisionSpec:
    """Normalize a preset name, dtype alias, ``torch.dtype``, or ``PrecisionSpec``."""
    if isinstance(spec, PrecisionSpec):
        return spec
    if isinstance(spec, torch.dtype):
        return _PRESETS[dtype_name(spec)]
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in _PRESETS:
            return _PRESETS[key]
        dt = resolve_dtype(key)
        if dt is not None:
            return _PRESETS[dtype_name(dt)]
        raise ValueError(f"Unknown precision '{spec}'. Available: {sorted(_PRESETS)}")
    raise TypeError(f"Unsupported precision specification: {type(spec)!r}")
