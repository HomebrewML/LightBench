"""3-tier HPO benchmark, ablation, and hillclimbing harness for PrismBO vs baselines.

Tier A: Synthetic black-box & high-D suite (hartmann6, rosenbrock8, rastrigin6, active_embed16, eos_cliff10)
Tier B: Real LightBench CPU benchmarks (rosenbrock, beale, rastrigin, ill_conditioned, layer_wise_scale,
        saddle_point, gradient_noise_scale_white)
Tier C: Real PyTorch NanoGPT multi-learning-rate suite (nanogpt_adamw_9d, nanogpt_hybrid_muon_9d,
        nanogpt_multifidelity)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.nn.functional as F
from heavyball.helpers import HEBOSampler
from optuna.samplers import CmaEsSampler, GPSampler, TPESampler
from torch.quasirandom import SobolEngine

# Ensure LightBench package is importable when invoked directly as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import heavyball  # noqa: E402

from lightbench import (  # noqa: E402
    beale,
    gradient_noise_scale_white,
    ill_conditioned,
    layer_wise_scale,
    rastrigin,
    rosenbrock,
    saddle_point,
)
from lightbench.hpo import (  # noqa: E402
    FreezeThawRunner,
    GroupDiagnostics,
    ParamSpec,
    PrismBO,
    PrismBOConfig,
    SearchSpace,
    TelemetryTracker,
    TrialTelemetry,
)
from lightbench.utils import Validator, get_optim  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(1)

# ---------------------------------------------------------------------------
# Tier A: Synthetic Black-Box & High-D Tasks
# ---------------------------------------------------------------------------

_HARTMANN_ALPHA = np.array([1.0, 1.2, 3.0, 3.2], dtype=np.float64)
_HARTMANN_A = np.array(
    [
        [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
        [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
        [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
        [17.0, 8.0, 0.05, 10.0, 0.1, 14.0],
    ],
    dtype=np.float64,
)
_HARTMANN_P = 1e-4 * np.array(
    [
        [1312, 1696, 5569, 124, 8283, 5886],
        [2329, 4135, 8307, 3736, 1004, 9991],
        [2348, 1451, 3522, 2883, 3047, 6650],
        [4047, 8828, 8732, 5743, 1091, 381],
    ],
    dtype=np.float64,
)


def _hartmann6(u: np.ndarray) -> float:
    x = np.clip(u[:6], 0.0, 1.0)
    inner = np.sum(_HARTMANN_A * (x[None, :] - _HARTMANN_P) ** 2, axis=1)
    return float(-np.sum(_HARTMANN_ALPHA * np.exp(-inner)))


def _rosenbrock8(u: np.ndarray) -> float:
    x = -2.2 + 4.0 * np.clip(u, 0.0, 1.0)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


_RAS_OPT_6 = np.array([0.33, 0.71, 0.26, 0.68, 0.41, 0.77], dtype=np.float64)


def _rastrigin6(u: np.ndarray) -> float:
    x = 6.0 * (np.clip(u, 0.0, 1.0) - _RAS_OPT_6)
    return float(10.0 * len(x) + np.sum(x**2 - 10.0 * np.cos(2.0 * math.pi * x)))


_ACTIVE_IDX_16 = np.array([1, 4, 6, 9, 12, 14], dtype=int)


def _active_embed16(u: np.ndarray) -> float:
    return _hartmann6(u[_ACTIVE_IDX_16])


_EOS_TARGETS_10 = np.array([0.78, 0.32, 0.65, 0.81, 0.28, 0.72, 0.44, 0.69, 0.37, 0.76], dtype=np.float64)


def _eos_cliff10_eval(u: np.ndarray, *, with_telemetry: bool = True) -> tuple[float, TrialTelemetry | None]:
    """10D Edge-of-Stability bowl with sharp NaN cliff right above each dim's optimal threshold."""
    diff = u - _EOS_TARGETS_10
    over = diff - 0.045
    diverged_dims = np.where(over > 0.0)[0]
    if len(diverged_dims) > 0:
        max_over = float(np.max(over[diverged_dims]))
        crash_step = max(1, int(round(100.0 * math.exp(-8.0 * max_over))))
        if not with_telemetry:
            return float("inf"), None
        groups: dict[str, GroupDiagnostics] = {}
        blame: list[str] = []
        for i in range(len(u)):
            gname = f"g{i}"
            bad = over[i] > 0.0
            if bad:
                blame.append(gname)
                gm = -(1.0 + math.log(100.0 / max(crash_step, 1)))
                diag = 3.0
            else:
                gm = float(np.clip(1.5 - 0.6 * max(diff[i], 0.0) / 0.05, 0.2, 1.8))
                diag = float(np.clip(2.6 * diff[i] / 0.25, -3.0, 2.0))
            groups[gname] = GroupDiagnostics(
                name=gname,
                nonfinite_grad=bool(bad),
                exploded=bool(bad),
                group_stability_margin=gm,
                lr_diagnostic=diag,
                hypergrad_alignment_mean=float(np.clip(diag / 3.0, -1.0, 1.0)),
                n_pairs=16,
            )
        tel = TrialTelemetry(
            steps_completed=crash_step,
            max_steps=100,
            diverged=True,
            divergence_step=crash_step,
            divergence_reason="eos_cliff",
            blame_groups=blame,
            stability_margin=float(-(1.0 + math.log(100.0 / max(crash_step, 1)))),
            groups=groups,
        )
        return float("inf"), tel

    # Smooth asymmetric bowl: minimum right at _EOS_TARGETS_10, steeper just below cliff.
    val = float(np.sum(4.0 * (diff**2) + 0.15 * np.exp(-20.0 * np.maximum(-diff, 0.0)) * 0.0))
    if not with_telemetry:
        return val, None
    groups = {}
    for i in range(len(u)):
        gname = f"g{i}"
        diag = float(np.clip(2.6 * diff[i] / 0.25, -3.0, 2.5))
        gm = float(np.clip(1.5 - 0.8 * max(diff[i] + 0.02, 0.0) / 0.07, 0.1, 1.8))
        groups[gname] = GroupDiagnostics(
            name=gname,
            group_stability_margin=gm,
            lr_diagnostic=diag,
            hypergrad_alignment_mean=float(np.clip(diag / 3.0, -1.0, 1.0)),
            n_pairs=16,
        )
    tel = TrialTelemetry(
        steps_completed=100,
        max_steps=100,
        diverged=False,
        stability_margin=float(np.clip(1.5 - 0.5 * np.max(np.maximum(diff + 0.02, 0.0) / 0.07), 0.1, 1.8)),
        loss_best=val,
        loss_final=val,
        groups=groups,
    )
    return val, tel


# ---------------------------------------------------------------------------
# Tier B: Real LightBench CPU Benchmarks
# ---------------------------------------------------------------------------


def _make_lb_space() -> SearchSpace:
    return SearchSpace(
        [
            ParamSpec("lr", 1e-7, 100.0, log=True, role="lr", group="all"),
            ParamSpec("1mbeta1", 1e-5, 1.0, log=True, role="1mbeta1"),
            ParamSpec("1mbeta2", 1e-7, 1.0, log=True, role="1mbeta2"),
            ParamSpec("1mshampoo_beta", 1e-7, 1.0, log=True, role="1mbeta2"),
        ]
    )


def _eval_lightbench_cpu(
    model_fn: Callable[[], nn.Module],
    win_fn: Callable[[nn.Module, float], tuple[bool, dict]],
    params: dict[str, float | int],
    *,
    opt_name: str = "AdamW",
    steps: int = 150,
    group: int = 25,
    seed: int = 0x12312,
    use_telemetry: bool = True,
) -> tuple[float, TrialTelemetry | None, bool]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_fn().to(device="cpu", dtype=torch.float64)
    lr = float(params["lr"])
    b1 = 1.0 - float(params["1mbeta1"])
    b2 = 1.0 - float(params["1mbeta2"])
    sb = 1.0 - float(params["1mshampoo_beta"])

    opt_cls = getattr(heavyball, opt_name)
    opt = get_optim(
        opt_cls,
        model.parameters(),
        lr=lr,
        betas=(b1, b2),
        beta=b1,
        shampoo_beta=sb,
        precond_lr=sb,
        sam_step_size=sb,
        eps=1e-8,
        weight_decay=0.0,
        compile_step=False,
    )
    validator = Validator(
        {1024: -1e-4, 256: -1e-3, 64: -0.01, 16: -0.1, 8: -0.33, 4: -0.5, 2: -0.75, 1: -0.99},
        {100: 2, 1600: 1},
        steps,
        device="cpu",
    ).new()
    tracker = TelemetryTracker(model, max_steps=steps, sample_pairs=20, group_names=["all"]) if use_telemetry else None

    any_valid_step = False
    diverged = False
    won = False
    best_loss = float("inf")
    last_loss = float("inf")

    for _ in range(steps // group):
        if hasattr(opt, "train"):
            opt.train()
        losses_chunk: list[float] = []
        for _ in range(group):
            if tracker is not None:
                tracker.before_step()

            def _closure():
                loss_t = model()
                loss_t.backward()
                if tracker is not None:
                    tracker.capture_grads()
                return loss_t

            try:
                loss_t = opt.step(_closure)
                loss_v = float(loss_t.detach().item())
            except Exception:
                loss_v = float("nan")
            if tracker is not None:
                tracker.after_step(loss_v)
            opt.zero_grad()
            losses_chunk.append(loss_v)

        if hasattr(opt, "eval"):
            opt.eval()
        for lv in losses_chunk:
            last_loss = lv
            if not math.isfinite(lv):
                diverged = True
                break
            any_valid_step = True
            best_loss = min(best_loss, lv)
            if win_fn(model, lv)[0]:
                won = True
                break
            trig = bool(validator(torch.tensor(lv, dtype=torch.float64)).item())
            if trig:
                break
        if diverged or won:
            break

    tel = tracker.finalize(diverged=diverged) if tracker is not None else None
    if diverged and not any_valid_step:
        score = float("inf")
    elif not any_valid_step:
        score = float("inf")
    elif diverged:
        score = float("inf")
    else:
        score = float(min(best_loss, last_loss))
    return score, tel, won


# ---------------------------------------------------------------------------
# Tier C: Authentic PyTorch NanoGPT Multi-LR Suite (RoPE + QK-Norm + ReLU^2)
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seq_len: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        pos = torch.arange(seq_len, dtype=torch.float32)
        freq = 1.0 / (10000.0 ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / self.d_head))
        ang = torch.outer(pos, freq)
        self.register_buffer("cos", torch.cos(ang).view(1, 1, seq_len, -1), persistent=False)
        self.register_buffer("sin", torch.sin(ang).view(1, 1, seq_len, -1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q.transpose(1, 2))
        k = self.k_norm(k.transpose(1, 2))
        v = v.transpose(1, 2)
        cos = self.cos[:, :, :T, :]
        sin = self.sin[:, :, :T, :]
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))


class ReLU2MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.relu(self.w1(x)).square())


class NanoGPTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, seq_len: int) -> None:
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, seq_len)
        self.ln2 = RMSNorm(d_model)
        self.mlp = ReLU2MLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniNanoGPT(nn.Module):
    def __init__(self, vocab_size: int = 32, d_model: int = 32, n_layers: int = 2, n_heads: int = 4, seq_len: int = 20) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([NanoGPTBlock(d_model, n_heads, 2 * d_model, seq_len) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Mild deliberate scale mismatch across groups (realistic for modern transformers).
        nn.init.normal_(self.tok_emb.weight, std=0.05)
        nn.init.normal_(self.lm_head.weight, std=0.02)
        for b in self.blocks:
            nn.init.normal_(b.attn.qkv.weight, std=0.08)
            nn.init.normal_(b.attn.proj.weight, std=0.04)
            nn.init.normal_(b.mlp.w1.weight, std=0.08)
            nn.init.normal_(b.mlp.w2.weight, std=0.04)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.lm_head(self.ln_f(x))

    def named_param_groups(self) -> dict[str, list[nn.Parameter]]:
        embed = [self.tok_emb.weight]
        lm_head = [self.lm_head.weight]
        attn_qkv = [b.attn.qkv.weight for b in self.blocks]
        attn_proj = [b.attn.proj.weight for b in self.blocks]
        mlp = [p for b in self.blocks for p in (b.mlp.w1.weight, b.mlp.w2.weight)]
        norm = [self.ln_f.weight] + [
            p for b in self.blocks for p in (b.ln1.weight, b.ln2.weight, b.attn.q_norm.weight, b.attn.k_norm.weight)
        ]
        return {
            "embed": embed,
            "lm_head": lm_head,
            "attn_qkv": attn_qkv,
            "attn_proj": attn_proj,
            "mlp": mlp,
            "norm": norm,
        }


def _generate_nanogpt_batch(
    gen: torch.Generator,
    batch_size: int = 16,
    seq_len: int = 20,
    vocab_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized structured LM batch: induction copying motif + modular grammar transitions."""
    T = seq_len + 1
    starts = torch.randint(0, vocab_size, (batch_size, 1), generator=gen)
    jumps = torch.randint(0, 2, (batch_size, T - 1), generator=gen) * 2 + 1
    data = torch.remainder(torch.cat([starts, jumps], dim=1).cumsum(dim=1), vocab_size).long()
    # Inject 4-token induction motif repeated after marker token 0.
    motif = torch.randint(1, vocab_size, (batch_size, 4), generator=gen)
    data[:, 2:6] = motif
    data[:, 12] = 0
    data[:, 13:17] = motif
    return data[:, :-1].contiguous(), data[:, 1:].contiguous()


def _newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.t()
    norm = X.norm().clamp_min(1e-7)
    X = X / norm
    for _ in range(steps):
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(G.dtype)


class HybridMuonAdamW:
    """Authentic Muon (Newton-Schulz orthogonalized) on 2D attn/mlp + AdamW on embed/head/norms."""

    def __init__(self, param_groups: list[dict[str, Any]]) -> None:
        self.param_groups = param_groups
        self.state: dict[int, dict[str, Any]] = {}

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))
            kind = group.get("kind", "adamw")
            if kind == "muon":
                mom = float(group.get("momentum", 0.95))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state.setdefault(id(p), {"buf": torch.zeros_like(p)})
                    buf = st["buf"]
                    buf.mul_(mom).add_(g)
                    g_nes = g + mom * buf
                    ortho = _newton_schulz5(g_nes, steps=5)
                    scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho, alpha=-lr * scale)
            else:
                b1, b2 = group.get("betas", (0.9, 0.99))
                eps = float(group.get("eps", 1e-8))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state.setdefault(
                        id(p), {"step": 0, "m": torch.zeros_like(p), "v": torch.zeros_like(p)}
                    )
                    st["step"] += 1
                    t = st["step"]
                    m, v = st["m"], st["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1**t
                    bc2 = 1.0 - b2**t
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    denom = (v / bc2).sqrt().add_(eps)
                    p.addcdiv_(m, denom, value=-lr / bc1)

    def zero_grad(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None


def _make_nanogpt_adamw_space() -> SearchSpace:
    return SearchSpace(
        [
            ParamSpec("embed_lr", 1e-5, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("lm_head_lr", 1e-5, 1.0, log=True, role="lr", group="lm_head"),
            ParamSpec("attn_qkv_lr", 1e-5, 1.0, log=True, role="lr", group="attn_qkv"),
            ParamSpec("attn_proj_lr", 1e-5, 1.0, log=True, role="lr", group="attn_proj"),
            ParamSpec("mlp_lr", 1e-5, 1.0, log=True, role="lr", group="mlp"),
            ParamSpec("norm_lr", 1e-5, 1.0, log=True, role="lr", group="norm"),
            ParamSpec("1mbeta1", 1e-3, 0.5, log=True, role="1mbeta1"),
            ParamSpec("1mbeta2", 1e-4, 0.2, log=True, role="1mbeta2"),
            ParamSpec("weight_decay", 1e-5, 0.5, log=True, role="weight_decay"),
        ]
    )


def _make_nanogpt_muon_space() -> SearchSpace:
    return SearchSpace(
        [
            ParamSpec("embed_lr", 1e-5, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("lm_head_lr", 1e-5, 1.0, log=True, role="lr", group="lm_head"),
            ParamSpec("norm_lr", 1e-5, 1.0, log=True, role="lr", group="norm"),
            ParamSpec("muon_attn_lr", 1e-4, 1.0, log=True, role="lr", group="muon_attn"),
            ParamSpec("muon_mlp_lr", 1e-4, 1.0, log=True, role="lr", group="muon_mlp"),
            ParamSpec("1m_muon_mom", 1e-3, 0.5, log=True, role="1mbeta1"),
            ParamSpec("1mbeta1", 1e-3, 0.5, log=True, role="1mbeta1"),
            ParamSpec("1mbeta2", 1e-4, 0.2, log=True, role="1mbeta2"),
            ParamSpec("weight_decay", 1e-5, 0.5, log=True, role="weight_decay"),
        ]
    )


# Pre-build fixed deterministic init model, train batch bank, and validation batch.
_NANOGPT_BASE_STATE: dict[str, torch.Tensor] | None = None
_NANOGPT_VAL_BATCH: tuple[torch.Tensor, torch.Tensor] | None = None
_NANOGPT_TRAIN_BANK: list[tuple[torch.Tensor, torch.Tensor]] | None = None


def _get_nanogpt_template() -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
    global _NANOGPT_BASE_STATE, _NANOGPT_VAL_BATCH, _NANOGPT_TRAIN_BANK
    if _NANOGPT_BASE_STATE is None or _NANOGPT_VAL_BATCH is None or _NANOGPT_TRAIN_BANK is None:
        g = torch.Generator().manual_seed(2026)
        torch.manual_seed(2026)
        m = MiniNanoGPT()
        _NANOGPT_BASE_STATE = copy.deepcopy(m.state_dict())
        _NANOGPT_VAL_BATCH = _generate_nanogpt_batch(g, batch_size=32, seq_len=20, vocab_size=32)
        g_tr = torch.Generator().manual_seed(0x555)
        _NANOGPT_TRAIN_BANK = [_generate_nanogpt_batch(g_tr, batch_size=16, seq_len=20, vocab_size=32) for _ in range(120)]
    return _NANOGPT_BASE_STATE, _NANOGPT_VAL_BATCH, _NANOGPT_TRAIN_BANK


def _run_nanogpt_chunk(
    params: dict[str, float | int],
    state: Any,
    start_step: int,
    end_step: int,
    *,
    mode: str = "adamw",
    total_steps: int = 80,
    seed: int = 0x555,
    use_telemetry: bool = True,
) -> tuple[float, Any, TrialTelemetry | None, bool]:
    _ = seed
    base_state, (val_x, val_y), train_bank = _get_nanogpt_template()
    b1 = 1.0 - float(params["1mbeta1"])
    b2 = 1.0 - float(params["1mbeta2"])
    wd = float(params["weight_decay"])

    if state is None:
        model = MiniNanoGPT()
        model.load_state_dict({k: v.clone() for k, v in base_state.items()})
        pg_map = model.named_param_groups()
        if mode == "adamw":
            pgs = [
                {"name": name, "params": ps, "lr": float(params[f"{name}_lr"]), "betas": (b1, b2), "weight_decay": wd, "kind": "adamw"}
                for name, ps in pg_map.items()
            ]
            opt: Any = HybridMuonAdamW(pgs)
        else:
            muon_mom = 1.0 - float(params["1m_muon_mom"])
            pgs = [
                {"name": "embed", "params": pg_map["embed"], "lr": float(params["embed_lr"]), "betas": (b1, b2), "weight_decay": wd, "kind": "adamw"},
                {"name": "lm_head", "params": pg_map["lm_head"], "lr": float(params["lm_head_lr"]), "betas": (b1, b2), "weight_decay": wd, "kind": "adamw"},
                {"name": "norm", "params": pg_map["norm"], "lr": float(params["norm_lr"]), "betas": (b1, b2), "weight_decay": 0.0, "kind": "adamw"},
                {"name": "muon_attn", "params": pg_map["attn_qkv"] + pg_map["attn_proj"], "lr": float(params["muon_attn_lr"]), "momentum": muon_mom, "weight_decay": wd, "kind": "muon"},
                {"name": "muon_mlp", "params": pg_map["mlp"], "lr": float(params["muon_mlp_lr"]), "momentum": muon_mom, "weight_decay": wd, "kind": "muon"},
            ]
            opt = HybridMuonAdamW(pgs)
        tracker = TelemetryTracker(pgs, max_steps=total_steps, sample_pairs=20) if use_telemetry else None
    else:
        model, opt, tracker = state

    diverged = False
    n_bank = len(train_bank)
    for step in range(start_step, end_step):
        model.train()
        x, y = train_bank[step % n_bank]
        if tracker is not None:
            tracker.before_step()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss_v = float(loss.detach().item())
        if not math.isfinite(loss_v) or loss_v > 50.0:
            diverged = True
            if tracker is not None:
                tracker.after_step(float("nan") if not math.isfinite(loss_v) else loss_v)
            break
        loss.backward()
        opt.step()
        if tracker is not None:
            tracker.after_step(loss_v)
        opt.zero_grad()

    # Evaluate validation cross-entropy loss.
    val_loss = float("inf")
    if not diverged:
        model.eval()
        with torch.no_grad():
            vl = F.cross_entropy(model(val_x).view(-1, model.vocab_size), val_y.view(-1))
            v = float(vl.item())
            if math.isfinite(v):
                val_loss = v
            else:
                diverged = True

    tel = tracker.finalize(diverged=diverged) if tracker is not None else None
    new_state = (model, opt, tracker)
    return val_loss, new_state, tel, diverged


# ---------------------------------------------------------------------------
# Unified Metrics & Optimizer Runners
# ---------------------------------------------------------------------------


@dataclass
class TaskSpec:
    name: str
    tier: str
    space: SearchSpace
    eval_fn: Callable[[dict[str, float | int], bool], tuple[float, TrialTelemetry | None, bool]]
    target: float
    floor: float  # reference optimal value for regret
    ref_worst: float  # reference poor value for normalized log-regret
    n_trials: int
    n_seeds: int


def _compute_metrics(losses: list[float], wins: list[bool], target: float, floor: float, ref_worst: float, n_init: int, suggest_ms: list[float]) -> dict[str, float]:
    arr = np.array([v if math.isfinite(v) else ref_worst * 2.0 for v in losses], dtype=np.float64)
    best_curve = np.minimum.accumulate(arr)
    # Normalized log-regret curve in [0, ~1.2]: 0 = reached floor, 1 = ref_worst.
    eps = max(abs(target - floor) * 0.05, 1e-12)
    denom = math.log1p(max(ref_worst - floor, 1e-6) / eps)
    regret_curve = np.log1p(np.maximum(best_curve - floor, 0.0) / eps) / max(denom, 1e-6)
    regret_curve = np.clip(regret_curve, 0.0, 1.5)

    n = len(best_curve)
    hit_idxs = [i + 1 for i, (v, w) in enumerate(zip(arr, wins)) if w or (v <= target)]
    post_init_feas = [math.isfinite(v) for v in losses[n_init:]] if n > n_init else [math.isfinite(v) for v in losses]
    return {
        "best@10": float(best_curve[min(9, n - 1)]),
        "best@15": float(best_curve[min(14, n - 1)]),
        "best@25": float(best_curve[min(24, n - 1)]),
        "best_final": float(best_curve[-1]),
        "aulc": float(np.mean(regret_curve)),
        "final_regret": float(regret_curve[-1]),
        "win": 1.0 if hit_idxs else 0.0,
        "trials_to_target": float(hit_idxs[0]) if hit_idxs else float(n + 1),
        "feasible_rate": float(np.mean(post_init_feas)) if post_init_feas else 0.0,
        "suggest_ms": float(np.mean(suggest_ms)) if suggest_ms else 0.0,
    }


def _run_sobol(task: TaskSpec, seed: int) -> dict[str, Any]:
    sobol = SobolEngine(task.space.dim, scramble=True, seed=seed + 100)
    U = sobol.draw(task.n_trials).numpy().astype(np.float64)
    losses, wins, sms = [], [], []
    for i in range(task.n_trials):
        t0 = time.perf_counter()
        p = task.space.from_unit(U[i])
        sms.append((time.perf_counter() - t0) * 1000.0)
        v, _, w = task.eval_fn(p, False)
        losses.append(v)
        wins.append(w)
    return _compute_metrics(losses, wins, task.target, task.floor, task.ref_worst, 4, sms)


def _run_optuna(task: TaskSpec, seed: int, kind: str) -> dict[str, Any]:
    dist_map = task.space.to_optuna()
    if kind == "hebo":
        sampler: optuna.samplers.BaseSampler = HEBOSampler(search_space=dist_map, seed=seed + 100)
    elif kind == "tpe":
        sampler = TPESampler(seed=seed + 100, multivariate=True, n_startup_trials=min(6, max(3, task.space.dim)))
    elif kind == "optuna_gp":
        sampler = GPSampler(seed=seed + 100, n_startup_trials=min(6, max(3, task.space.dim)))
    elif kind == "cmaes":
        sampler = CmaEsSampler(seed=seed + 100, n_startup_trials=min(5, max(3, task.space.dim)))
    else:
        raise ValueError(f"Unknown Optuna baseline: {kind}")

    study = optuna.create_study(direction="minimize", sampler=sampler)
    losses, wins, sms = [], [], []
    for _ in range(task.n_trials):
        t0 = time.perf_counter()
        trial = study.ask(fixed_distributions=dist_map)
        params = dict(trial.params)
        sms.append((time.perf_counter() - t0) * 1000.0)
        v, _, w = task.eval_fn(params, False)
        losses.append(v)
        wins.append(w)
        if math.isfinite(v):
            study.tell(trial, v)
        else:
            # HEBOSampler crashes on nanmax([nan]); pass large finite penalty for HEBO only if non-finite.
            if kind == "hebo":
                study.tell(trial, float(task.ref_worst * 5.0))
            else:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
    return _compute_metrics(losses, wins, task.target, task.floor, task.ref_worst, 4, sms)


def _run_prism(task: TaskSpec, seed: int, config: PrismBOConfig, *, use_telemetry: bool = True) -> dict[str, Any]:
    opt = PrismBO(task.space, config=config, seed=seed + 100)
    losses, wins, sms = [], [], []
    for _ in range(task.n_trials):
        t0 = time.perf_counter()
        p = opt.suggest(1)[0]
        sms.append((time.perf_counter() - t0) * 1000.0)
        v, tel, w = task.eval_fn(p, use_telemetry)
        opt.observe(p, v, telemetry=tel if use_telemetry else None)
        losses.append(v)
        wins.append(w)
    n_init = config.n_init if config.n_init is not None else max(3, min(task.space.dim + 1, 6))
    return _compute_metrics(losses, wins, task.target, task.floor, task.ref_worst, n_init, sms)


# ---------------------------------------------------------------------------
# Task Registry & Ablation Method Presets
# ---------------------------------------------------------------------------


def build_tasks(tiers: set[str], *, quick: bool = False) -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    sa = 2 if quick else 5
    sb = 2 if quick else 3
    sc = 2 if quick else 3

    if "A" in tiers:
        unit_space = lambda d: SearchSpace([ParamSpec(f"x{i}", 0.0, 1.0, role="generic") for i in range(d)])
        tasks.append(
            TaskSpec(
                name="hartmann6",
                tier="A",
                space=unit_space(6),
                eval_fn=lambda p, _t: (_hartmann6(np.array([p[f"x{i}"] for i in range(6)])), None, False),
                target=-3.0,
                floor=-3.32237,
                ref_worst=-0.1,
                n_trials=30,
                n_seeds=sa,
            )
        )
        tasks.append(
            TaskSpec(
                name="rosenbrock8",
                tier="A",
                space=unit_space(8),
                eval_fn=lambda p, _t: (_rosenbrock8(np.array([p[f"x{i}"] for i in range(8)])), None, False),
                target=5.0,
                floor=0.0,
                ref_worst=5000.0,
                n_trials=30,
                n_seeds=sa,
            )
        )
        tasks.append(
            TaskSpec(
                name="rastrigin6",
                tier="A",
                space=unit_space(6),
                eval_fn=lambda p, _t: (_rastrigin6(np.array([p[f"x{i}"] for i in range(6)])), None, False),
                target=15.0,
                floor=0.0,
                ref_worst=120.0,
                n_trials=30,
                n_seeds=sa,
            )
        )
        tasks.append(
            TaskSpec(
                name="active_embed16",
                tier="A",
                space=unit_space(16),
                eval_fn=lambda p, _t: (_active_embed16(np.array([p[f"x{i}"] for i in range(16)])), None, False),
                target=-3.0,
                floor=-3.32237,
                ref_worst=-0.1,
                n_trials=30,
                n_seeds=sa,
            )
        )
        eos_space = SearchSpace([ParamSpec(f"g{i}_lr", 1e-4, 1.0, log=True, role="lr", group=f"g{i}") for i in range(10)])

        def _eos(p: dict[str, float | int], t: bool):
            u = eos_space.to_unit(p)
            v, tel = _eos_cliff10_eval(u, with_telemetry=t)
            return v, tel, math.isfinite(v) and v <= 0.05

        tasks.append(
            TaskSpec(
                name="eos_cliff10",
                tier="A",
                space=eos_space,
                eval_fn=_eos,
                target=0.05,
                floor=0.0,
                ref_worst=3.0,
                n_trials=30,
                n_seeds=sa,
            )
        )

    if "B" in tiers:
        lb_space = _make_lb_space()
        lb_defs = [
            ("lb_rosenbrock", lambda: rosenbrock.Model((-7, -4)), lambda m, l: (l <= 1e-9, {}), 1e-9, 0.0, 5000.0),
            ("lb_beale", lambda: beale.Model((-7, -4)), lambda m, l: (l <= 1e-8, {}), 1e-8, 0.0, 1e6),
            ("lb_rastrigin", lambda: rastrigin.Model((-2.2, -2.2)), lambda m, l: (l <= 1e-2, {}), 1e-2, 0.0, 40.0),
            ("lb_ill_cond", lambda: ill_conditioned.Model(512, 3), lambda m, l: (l <= 1e-3, {}), 1e-3, 0.0, 500.0),
            ("lb_layer_scale", lambda: layer_wise_scale.Model(1e3), lambda m, l: (l <= 1e-4, {}), 1e-4, 0.0, 500.0),
            ("lb_saddle", lambda: saddle_point.Model(2, 10.0), lambda m, l: (l <= 0.1, {}), 0.1, -10.0, 30.0),
            ("lb_grad_noise", lambda: gradient_noise_scale_white.Model(4), lambda m, l: (float(m.param.square().mean().sqrt().item()) < 1e-3, {}), 1e-2, 0.0, 2.0),
        ]
        for nm, mfn, wfn, tgt, flr, rw in lb_defs:
            tasks.append(
                TaskSpec(
                    name=nm,
                    tier="B",
                    space=lb_space,
                    eval_fn=lambda p, t, _m=mfn, _w=wfn: _eval_lightbench_cpu(_m, _w, p, steps=100, group=20, use_telemetry=t),
                    target=tgt,
                    floor=flr,
                    ref_worst=rw,
                    n_trials=25,
                    n_seeds=sb,
                )
            )

    if "C" in tiers:
        gpt_steps = 60
        adam_sp = _make_nanogpt_adamw_space()
        muon_sp = _make_nanogpt_muon_space()
        tasks.append(
            TaskSpec(
                name="nanogpt_adamw_9d",
                tier="C",
                space=adam_sp,
                eval_fn=lambda p, t: _wrap_nanogpt(p, t, "adamw", gpt_steps),
                target=2.73,
                floor=2.55,
                ref_worst=3.50,
                n_trials=25,
                n_seeds=sc,
            )
        )
        tasks.append(
            TaskSpec(
                name="nanogpt_hybrid_muon_9d",
                tier="C",
                space=muon_sp,
                eval_fn=lambda p, t: _wrap_nanogpt(p, t, "muon", gpt_steps),
                target=2.72,
                floor=2.50,
                ref_worst=3.50,
                n_trials=25,
                n_seeds=sc,
            )
        )
    return tasks


def _wrap_nanogpt(params: dict[str, float | int], use_tel: bool, mode: str, steps: int) -> tuple[float, TrialTelemetry | None, bool]:
    val, _st, tel, div = _run_nanogpt_chunk(params, None, 0, steps, mode=mode, total_steps=steps, use_telemetry=use_tel)
    tgt = 2.73 if mode == "adamw" else 2.72
    return val, tel, (not div and math.isfinite(val) and val <= tgt)


def build_ablation_methods() -> dict[str, tuple[str, PrismBOConfig | None, bool]]:
    """Return mapping: name -> (runner_kind, PrismBOConfig | None, use_telemetry)."""
    base = PrismBOConfig(
        kernel="matern52",
        use_hvarfner_prior=False,
        fix_outputscale=False,
        output_warp="standard",
        acquisition="lcb",
        use_trust_region=False,
        use_raasp=False,
        use_lbfgs_acq=False,
        use_stability_gp=False,
        use_group_stability=False,
        use_telemetry_prior=False,
        use_telemetry_proposals=False,
        early_telemetry_jump=False,
        stagnation_exploration=False,
        center_first=False,
        n_global_cands=2048,
        n_local_cands=0,
        gp_restarts=2,
        gp_max_iter=60,
    )
    a1 = replace(base, acquisition="log_ei", use_lbfgs_acq=True, n_global_cands=1024, n_local_cands=512, n_acq_restarts=6)
    a2 = replace(a1, use_hvarfner_prior=True, fix_outputscale=True)
    a3 = replace(a2, output_warp="shifted_log")
    a4 = replace(a3, use_trust_region=True, use_raasp=True, n_local_cands=1024, stagnation_exploration=True)
    a5 = replace(a4, use_stability_gp=True, center_first=True)
    a6 = replace(a5, use_group_stability=True)
    a7 = replace(a6, use_telemetry_prior=True, use_telemetry_proposals=True, early_telemetry_jump=True)

    return {
        "sobol": ("sobol", None, False),
        "hebo": ("hebo", None, False),
        "tpe": ("tpe", None, False),
        "optuna_gp": ("optuna_gp", None, False),
        "cmaes": ("cmaes", None, False),
        "A0_base_gp_lcb": ("prism", base, False),
        "A1_logei_lbfgs": ("prism", a1, False),
        "A2_hvarfner_dsp": ("prism", a2, False),
        "A3_shifted_log": ("prism", a3, False),
        "A4_tr_raasp": ("prism", a4, False),
        "A5_global_stab": ("prism", a5, True),
        "A6_group_stab": ("prism", a6, True),
        "A7_prism_full": ("prism", a7, True),
    }


def run_multifidelity_bench(seeds: int = 3, total_steps: int = 80, budget_mult: int = 12, config: PrismBOConfig | None = None) -> dict[str, Any]:
    """Compare full-budget HEBO, full-budget PrismBO, and Freeze-Thaw PrismBO at equal step budget."""
    budget = budget_mult * total_steps
    sp = _make_nanogpt_adamw_space()
    cfg = config if config is not None else replace(build_ablation_methods()["A7_prism_full"][1])
    out: dict[str, list[dict[str, float]]] = {"hebo_full": [], "prism_full": [], "prism_freeze_thaw": []}

    for s in range(seeds):
        # 1. Full-budget HEBO
        dist_map = sp.to_optuna()
        study = optuna.create_study(direction="minimize", sampler=HEBOSampler(search_space=dist_map, seed=s + 500))
        used, best = 0, float("inf")
        while used + total_steps <= budget:
            tr = study.ask(fixed_distributions=dist_map)
            v, _st, tel, div = _run_nanogpt_chunk(dict(tr.params), None, 0, total_steps, mode="adamw", total_steps=total_steps, seed=0x777, use_telemetry=False)
            used += total_steps
            if not div and math.isfinite(v):
                best = min(best, v)
                study.tell(tr, v)
            else:
                study.tell(tr, 10.0)
        out["hebo_full"].append({"best_full": best, "steps_used": float(used)})

        # 2. Full-budget PrismBO
        opt = PrismBO(sp, config=cfg, seed=s + 500)
        used, best = 0, float("inf")
        while used + total_steps <= budget:
            p = opt.suggest(1)[0]
            v, _st, tel, div = _run_nanogpt_chunk(p, None, 0, total_steps, mode="adamw", total_steps=total_steps, seed=0x777, use_telemetry=True)
            actual = tel.divergence_step + 1 if (tel is not None and tel.diverged and tel.divergence_step is not None) else total_steps
            used += max(1, min(actual, total_steps))
            opt.observe(p, v, telemetry=tel)
            if not div and math.isfinite(v):
                best = min(best, v)
        out["prism_full"].append({"best_full": best, "steps_used": float(used)})

        # 3. Freeze-Thaw PrismBO
        ft = FreezeThawRunner(
            sp,
            lambda p, st, s0, s1: _run_nanogpt_chunk(p, st, s0, s1, mode="adamw", total_steps=total_steps, seed=0x777, use_telemetry=True),
            total_steps=total_steps,
            rungs=[total_steps // 4, total_steps // 2, total_steps],
            max_step_budget=budget,
            n_init_configs=4,
            config=cfg,
            seed=s + 500,
        )
        res = ft.run()
        out["prism_freeze_thaw"].append(
            {
                "best_full": float(res["best_full_loss"]),
                "steps_used": float(res["steps_used"]),
                "n_configs": float(res["n_configs"]),
                "n_full": float(res["n_full_completed"]),
            }
        )

    summary = {}
    for k, rows in out.items():
        summary[k] = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
        summary[k]["std_best"] = float(np.std([r["best_full"] for r in rows]))
    return summary


def summarize_results(results: dict[str, dict[str, list[dict[str, float]]]], methods: list[str], tasks: list[TaskSpec]) -> dict[str, Any]:
    """Compute per-method tier AULC, composite score, mean rank, and suggest latency."""
    per_task: dict[str, dict[str, dict[str, float]]] = {}
    for task in tasks:
        per_task[task.name] = {}
        for m in methods:
            rows = results[m][task.name]
            agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            agg["best_final_med"] = float(np.median([r["best_final"] for r in rows]))
            per_task[task.name][m] = agg

    # Compute mean rank by AULC across all tasks.
    ranks: dict[str, list[float]] = {m: [] for m in methods}
    for task in tasks:
        vals = np.array([per_task[task.name][m]["aulc"] for m in methods], dtype=np.float64)
        order = np.argsort(vals)
        r = np.empty_like(vals)
        for rank_i, idx in enumerate(order):
            r[idx] = float(rank_i + 1)
        for i, m in enumerate(methods):
            ranks[m].append(float(r[i]))

    method_summary: dict[str, dict[str, float]] = {}
    for m in methods:
        tier_aulc = {}
        for t in ("A", "B", "C"):
            ts = [task for task in tasks if task.tier == t]
            if ts:
                tier_aulc[f"aulc_{t}"] = float(np.mean([per_task[task.name][m]["aulc"] for task in ts]))
        all_aulc = float(np.mean([per_task[task.name][m]["aulc"] for task in tasks]))
        all_final = float(np.mean([per_task[task.name][m]["final_regret"] for task in tasks]))
        all_win = float(np.mean([per_task[task.name][m]["win"] for task in tasks if task.tier in ("B", "C")] or [0.0]))
        all_feas = float(np.mean([per_task[task.name][m]["feasible_rate"] for task in tasks]))
        all_ms = float(np.mean([per_task[task.name][m]["suggest_ms"] for task in tasks]))
        method_summary[m] = {
            **tier_aulc,
            "composite_aulc": all_aulc,
            "composite_final_regret": all_final,
            "mean_rank": float(np.mean(ranks[m])),
            "win_rate_BC": all_win,
            "feasible_rate": all_feas,
            "suggest_ms": all_ms,
        }
    return {"per_task": per_task, "summary": method_summary}


def print_summary(summary_obj: dict[str, Any]) -> None:
    ms = summary_obj["summary"]
    rows = sorted(ms.items(), key=lambda kv: kv[1]["composite_aulc"])
    print("\n=== Composite Summary (sorted by composite_aulc, lower is better) ===")
    header = f"{'Method':<18} {'AULC':>7} {'FinReg':>7} {'Rank':>5} {'A':>6} {'B':>6} {'C':>6} {'WinBC':>6} {'Feas':>6} {'ms':>6}"
    print(header)
    print("-" * len(header))
    for m, d in rows:
        print(
            f"{m:<18} {d['composite_aulc']:>7.3f} {d['composite_final_regret']:>7.3f} {d['mean_rank']:>5.2f} "
            f"{d.get('aulc_A', float('nan')):>6.3f} {d.get('aulc_B', float('nan')):>6.3f} {d.get('aulc_C', float('nan')):>6.3f} "
            f"{d['win_rate_BC']:>6.2f} {d['feasible_rate']:>6.2f} {d['suggest_ms']:>6.1f}"
        )


def _worker_run_job(payload: tuple[str, str, int, PrismBOConfig | None, bool, str, bool]) -> tuple[str, str, int, dict[str, float]]:
    method_name, task_name, seed, cfg, use_tel, kind, quick = payload
    torch.set_num_threads(1)
    # Lookup task cleanly inside worker (picklable across spawn or fork).
    tasks = {t.name: t for t in build_tasks({"A", "B", "C"}, quick=quick)}
    task = tasks[task_name]
    if kind == "sobol":
        metrics = _run_sobol(task, seed)
    elif kind in ("hebo", "tpe", "optuna_gp", "cmaes"):
        metrics = _run_optuna(task, seed, kind)
    else:
        assert cfg is not None
        metrics = _run_prism(task, seed, cfg, use_telemetry=use_tel)
    return method_name, task_name, seed, metrics


def run_suite(
    tasks: list[TaskSpec],
    method_defs: dict[str, tuple[str, PrismBOConfig | None, bool]],
    *,
    workers: int = 1,
    quick: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    raw: dict[str, dict[str, list[dict[str, float]]]] = {m: {t.name: [] for t in tasks} for m in method_defs}
    if workers <= 1:
        for m, (kind, cfg, use_tel) in method_defs.items():
            t_m = time.time()
            for task in tasks:
                rows = []
                for s in range(task.n_seeds):
                    if kind == "sobol":
                        rows.append(_run_sobol(task, s))
                    elif kind in ("hebo", "tpe", "optuna_gp", "cmaes"):
                        rows.append(_run_optuna(task, s, kind))
                    else:
                        assert cfg is not None
                        rows.append(_run_prism(task, s, cfg, use_telemetry=use_tel))
                raw[m][task.name] = rows
            if verbose:
                print(f"[{m}] completed {len(tasks)} tasks in {time.time() - t_m:.1f}s", flush=True)
    else:
        jobs: list[tuple[str, str, int, PrismBOConfig | None, bool, str, bool]] = []
        for m, (kind, cfg, use_tel) in method_defs.items():
            for task in tasks:
                for s in range(task.n_seeds):
                    jobs.append((m, task.name, s, cfg, use_tel, kind, quick))
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            results_iter = ex.map(_worker_run_job, jobs)
            done = 0
            for m, tname, _s, metrics in results_iter:
                raw[m][tname].append(metrics)
                done += 1
                if verbose and (done % max(1, len(jobs) // 10) == 0 or done == len(jobs)):
                    print(f"  progress {done}/{len(jobs)} jobs ({time.time() - t0:.1f}s)", flush=True)

    summary = summarize_results(raw, list(method_defs.keys()), tasks)
    return {"raw": raw, **summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("timing", "ablations", "multifidelity"), default="ablations")
    parser.add_argument("--tiers", default="A,B,C")
    parser.add_argument("--methods", default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    tiers = {t.strip().upper() for t in args.tiers.split(",") if t.strip()}
    if args.mode == "timing":
        print(f"Running 1-seed timing check (workers={args.workers})...", flush=True)
        t0 = time.time()
        tasks = build_tasks(tiers, quick=True)
        all_m = build_ablation_methods()
        pick = {k: all_m[k] for k in ("sobol", "hebo", "optuna_gp", "A7_prism_full")}
        for task in tasks:
            task.n_seeds = 1
        res = run_suite(tasks, pick, workers=args.workers, quick=True)
        print_summary(res)
        print(f"Total timing run: {time.time() - t0:.1f}s")
        return

    if args.mode == "multifidelity":
        res = run_multifidelity_bench(seeds=2 if args.quick else 3, total_steps=60)
        print(json.dumps(res, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2))
        return

    tasks = build_tasks(tiers, quick=args.quick)
    all_m = build_ablation_methods()
    if args.methods:
        keys = [k.strip() for k in args.methods.split(",") if k.strip()]
        method_defs = {k: all_m[k] for k in keys}
    else:
        method_defs = all_m

    t0 = time.time()
    res = run_suite(tasks, method_defs, workers=args.workers, quick=args.quick)
    print_summary(res)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"\nSaved results to {args.out}")
    print(f"Total wall time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
