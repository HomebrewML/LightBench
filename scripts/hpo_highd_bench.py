"""High-dimensional (12D-16D) multi-optimizer & extreme-low-budget HPO benchmark suite.

Includes:
- speedrun_hybrid_12d: 12D Hybrid Muon + AdamW on 3-layer MiniNanoGPT with WSD LR schedule
- speedrun_triple_opt_14d: STRICTLY HELD-OUT 14D Triple-Optimizer (AdamW + Muon + Lion-style MLP)
- eos_multiopt_16d: 16D synthetic coupled multi-group Edge-of-Stability cliff (>90% blind crash rate)
- Transfer suites: cheap small proxy -> 12D, sibling AdamW-12D -> Hybrid-12D, adversarial inverted prior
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
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import optuna
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lightbench.hpo import (  # noqa: E402
    FreezeThawRunner,
    GroupDiagnostics,
    OnlinePruner,
    ParamSpec,
    PrismBO,
    PrismBOConfig,
    SearchSpace,
    TelemetryTracker,
    TrialTelemetry,
)
from scripts.hpo_benchmark import (  # noqa: E402
    MiniNanoGPT,
    TaskSpec,
    _newton_schulz5,
    _run_optuna,
    _run_sobol,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Structured LM Data & WSD Schedule
# ---------------------------------------------------------------------------


def _generate_structured_lm_batch(
    gen: torch.Generator,
    batch_size: int = 16,
    seq_len: int = 24,
    vocab_size: int = 48,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-pattern LM batch: bigram Markov chain + induction-head copy motif + skip-trigram."""
    T = seq_len + 1
    data = torch.empty((batch_size, T), dtype=torch.long)
    # Markov drift with two regimes so both embeddings and MLP transitions matter.
    cur = torch.randint(1, vocab_size, (batch_size,), generator=gen)
    data[:, 0] = cur
    for t in range(1, T):
        delta = torch.randint(0, 4, (batch_size,), generator=gen)
        step = torch.where(delta == 0, 1, torch.where(delta == 1, 3, torch.where(delta == 2, 5, -2)))
        nxt = torch.remainder(cur + step, vocab_size - 1) + 1
        data[:, t] = nxt
        cur = nxt
    # Induction-head copy motif triggered by marker token 0 (rewards attention heads!).
    motif_len = min(4, max(2, seq_len // 6))
    motif = torch.randint(1, vocab_size, (batch_size, motif_len), generator=gen)
    p1 = 2
    p2 = max(p1 + motif_len + 2, seq_len // 2)
    if p2 + 1 + motif_len <= T:
        data[:, p1 : p1 + motif_len] = motif
        data[:, p2] = 0
        data[:, p2 + 1 : p2 + 1 + motif_len] = motif
    # Position-dependent parity offset in final 3 tokens (rewards longer-range mixing & norms).
    if T >= 6:
        data[:, -1] = torch.remainder(data[:, 1] + data[:, -3], vocab_size - 1) + 1
    return data[:, :-1].contiguous(), data[:, 1:].contiguous()


def _wsd_multiplier(step: int, total_steps: int, warmup_frac: float, cooldown_frac: float) -> float:
    """Warmup-Stable-Decay LR multiplier in [0.05, 1.0]."""
    t = float(step + 1) / float(max(total_steps, 1))
    wf = float(np.clip(warmup_frac, 0.0, 0.5))
    cf = float(np.clip(cooldown_frac, 0.0, 0.6))
    if wf > 1e-6 and t < wf:
        return max(0.05, t / wf)
    if cf > 1e-6 and t > (1.0 - cf):
        rem = max(0.0, (1.0 - t) / cf)
        return 0.05 + 0.95 * (0.5 * (1.0 - math.cos(math.pi * rem)))
    return 1.0


# ---------------------------------------------------------------------------
# Multi-Optimizer (AdamW + Muon + Lion-Style Sign-Momentum)
# ---------------------------------------------------------------------------


class MultiOptEngine:
    """Supports per-group AdamW, Muon (Newton-Schulz5), and Lion (sign-momentum) with dynamic LR scaling."""

    def __init__(self, param_groups: list[dict[str, Any]], *, grad_clip: float = 0.0) -> None:
        self.param_groups = param_groups
        self.grad_clip = float(grad_clip)
        self.state: dict[int, dict[str, Any]] = {}
        for g in self.param_groups:
            g.setdefault("base_lr", float(g["lr"]))

    def set_lr_mult(self, mult: float) -> None:
        for g in self.param_groups:
            g["lr"] = float(g["base_lr"]) * mult

    @torch.no_grad()
    def step(self) -> None:
        if self.grad_clip > 0.0:
            all_params = [p for g in self.param_groups for p in g["params"] if p.grad is not None]
            if all_params:
                torch.nn.utils.clip_grad_norm_(all_params, self.grad_clip)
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
                        p.mul_(max(0.0, 1.0 - lr * wd))
                    p.add_(ortho, alpha=-lr * scale)
            elif kind == "lion":
                b1, b2 = group.get("betas", (0.9, 0.99))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state.setdefault(id(p), {"m": torch.zeros_like(p)})
                    m = st["m"]
                    if wd > 0.0:
                        p.mul_(max(0.0, 1.0 - lr * wd))
                    upd = m.mul(b1).add(g, alpha=1.0 - b1).sign_()
                    p.add_(upd, alpha=-lr)
                    m.mul_(b2).add_(g, alpha=1.0 - b2)
            else:
                b1, b2 = group.get("betas", (0.9, 0.99))
                eps = float(group.get("eps", 1e-8))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state.setdefault(id(p), {"step": 0, "m": torch.zeros_like(p), "v": torch.zeros_like(p)})
                    st["step"] += 1
                    t = st["step"]
                    m, v = st["m"], st["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - b1**t
                    bc2 = 1.0 - b2**t
                    if wd > 0.0:
                        p.mul_(max(0.0, 1.0 - lr * wd))
                    denom = (v / bc2).sqrt().add_(eps)
                    p.addcdiv_(m, denom, value=-lr / bc1)

    def zero_grad(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None


# ---------------------------------------------------------------------------
# Search Spaces (12D, Held-Out 14D, Sibling AdamW 12D, 16D EoS Cliff)
# ---------------------------------------------------------------------------


def make_speedrun_hybrid_12d_space() -> SearchSpace:
    return SearchSpace(
        [
            ParamSpec("embed_lr", 1e-4, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("lm_head_lr", 1e-4, 1.0, log=True, role="lr", group="lm_head"),
            ParamSpec("norm_lr", 1e-4, 1.0, log=True, role="lr", group="norm"),
            ParamSpec("muon_attn_lr", 1e-3, 1.0, log=True, role="lr", group="muon_attn"),
            ParamSpec("muon_mlp_lr", 1e-3, 1.0, log=True, role="lr", group="muon_mlp"),
            ParamSpec("adam_1mbeta1", 1e-3, 0.5, log=True, role="1mbeta1", group="adam"),
            ParamSpec("adam_1mbeta2", 1e-4, 0.25, log=True, role="1mbeta2", group="adam"),
            ParamSpec("muon_1m_mom", 1e-3, 0.5, log=True, role="1mbeta1", group="muon"),
            ParamSpec("adam_wd", 1e-5, 0.5, log=True, role="weight_decay", group="adam"),
            ParamSpec("muon_wd", 1e-5, 0.5, log=True, role="weight_decay", group="muon"),
            ParamSpec("warmup_frac", 0.0, 0.35, log=False, role="schedule"),
            ParamSpec("cooldown_frac", 0.0, 0.50, log=False, role="schedule"),
        ]
    )


def make_speedrun_adamw_sibling_12d_space() -> SearchSpace:
    """Sibling 12D all-AdamW space sharing 8 parameter names with speedrun_hybrid_12d."""
    return SearchSpace(
        [
            ParamSpec("embed_lr", 1e-4, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("lm_head_lr", 1e-4, 1.0, log=True, role="lr", group="lm_head"),
            ParamSpec("norm_lr", 1e-4, 1.0, log=True, role="lr", group="norm"),
            ParamSpec("attn_qkv_lr", 1e-4, 1.0, log=True, role="lr", group="attn_qkv"),
            ParamSpec("attn_proj_lr", 1e-4, 1.0, log=True, role="lr", group="attn_proj"),
            ParamSpec("mlp_w1_lr", 1e-4, 1.0, log=True, role="lr", group="mlp_w1"),
            ParamSpec("mlp_w2_lr", 1e-4, 1.0, log=True, role="lr", group="mlp_w2"),
            ParamSpec("adam_1mbeta1", 1e-3, 0.5, log=True, role="1mbeta1", group="adam"),
            ParamSpec("adam_1mbeta2", 1e-4, 0.25, log=True, role="1mbeta2", group="adam"),
            ParamSpec("adam_wd", 1e-5, 0.5, log=True, role="weight_decay", group="adam"),
            ParamSpec("warmup_frac", 0.0, 0.35, log=False, role="schedule"),
            ParamSpec("cooldown_frac", 0.0, 0.50, log=False, role="schedule"),
        ]
    )


def make_speedrun_triple_opt_14d_space() -> SearchSpace:
    """STRICTLY HELD-OUT 14D Triple-Optimizer space (AdamW + Muon + Lion)."""
    return SearchSpace(
        [
            ParamSpec("embed_lr", 1e-4, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("lm_head_lr", 1e-4, 1.0, log=True, role="lr", group="lm_head"),
            ParamSpec("norm_lr", 1e-4, 1.0, log=True, role="lr", group="norm"),
            ParamSpec("muon_attn_lr", 1e-3, 1.0, log=True, role="lr", group="muon_attn"),
            ParamSpec("lion_mlp_lr", 1e-5, 0.1, log=True, role="lr", group="lion_mlp"),
            ParamSpec("adam_1mbeta1", 1e-3, 0.5, log=True, role="1mbeta1", group="adam"),
            ParamSpec("adam_1mbeta2", 1e-4, 0.25, log=True, role="1mbeta2", group="adam"),
            ParamSpec("muon_1m_mom", 1e-3, 0.5, log=True, role="1mbeta1", group="muon"),
            ParamSpec("lion_1mbeta1", 1e-3, 0.4, log=True, role="1mbeta1", group="lion"),
            ParamSpec("lion_1mbeta2", 1e-4, 0.2, log=True, role="1mbeta2", group="lion"),
            ParamSpec("adam_wd", 1e-5, 0.5, log=True, role="weight_decay", group="adam"),
            ParamSpec("muon_wd", 1e-5, 0.5, log=True, role="weight_decay", group="muon"),
            ParamSpec("warmup_frac", 0.0, 0.35, log=False, role="schedule"),
            ParamSpec("grad_clip", 0.2, 20.0, log=True, role="clip"),
        ]
    )


def make_eos_multiopt_16d_space() -> SearchSpace:
    specs: list[ParamSpec] = []
    for i in range(8):
        specs.append(ParamSpec(f"g{i}_lr", 1e-4, 1.0, log=True, role="lr", group=f"g{i}"))
    for i in range(4):
        specs.append(ParamSpec(f"g{i}_1m_mom", 1e-3, 0.5, log=True, role="1mbeta1", group=f"g{i}"))
    for i in range(4):
        specs.append(ParamSpec(f"g{i}_wd", 1e-5, 0.5, log=True, role="weight_decay", group=f"g{i}"))
    return SearchSpace(specs)


# ---------------------------------------------------------------------------
# Template Cache & Chunk Runners
# ---------------------------------------------------------------------------

_TEMPLATES: dict[
    tuple[int, int, int, int, int],
    tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]],
] = {}


def _get_template(
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    seq_len: int,
    batch_size: int = 12,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]:
    key = (vocab_size, d_model, n_layers, n_heads, seq_len, batch_size)
    if key not in _TEMPLATES:
        g_m = torch.Generator().manual_seed(2026 + d_model + 17 * n_layers)
        torch.manual_seed(2026 + d_model + 17 * n_layers)
        m = MiniNanoGPT(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, seq_len=seq_len)
        base_state = copy.deepcopy(m.state_dict())
        val_batch = _generate_structured_lm_batch(g_m, batch_size=32, seq_len=seq_len, vocab_size=vocab_size)
        g_tr = torch.Generator().manual_seed(0x777 + d_model)
        train_bank = [
            _generate_structured_lm_batch(g_tr, batch_size=batch_size, seq_len=seq_len, vocab_size=vocab_size)
            for _ in range(120)
        ]
        _TEMPLATES[key] = (base_state, val_batch, train_bank)
    return _TEMPLATES[key]


def run_speedrun_chunk(
    params: dict[str, float | int],
    state: Any,
    start_step: int,
    end_step: int,
    *,
    mode: str = "hybrid_12d",
    total_steps: int = 80,
    proxy: bool = False,
    use_telemetry: bool = True,
    pruner: OnlinePruner | None = None,
) -> tuple[float, Any, TrialTelemetry | None, bool]:
    if proxy:
        vocab_size, d_model, n_layers, n_heads, seq_len, batch_size = 32, 24, 2, 4, 20, 12
    else:
        vocab_size, d_model, n_layers, n_heads, seq_len, batch_size = 32, 32, 3, 4, 20, 12
    base_state, (val_x, val_y), train_bank = _get_template(vocab_size, d_model, n_layers, n_heads, seq_len, batch_size)

    warmup_frac = float(params.get("warmup_frac", 0.05))
    cooldown_frac = float(params.get("cooldown_frac", 0.25))
    grad_clip = float(params.get("grad_clip", 0.0))

    if state is None:
        model = MiniNanoGPT(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, seq_len=seq_len)
        model.load_state_dict({k: v.clone() for k, v in base_state.items()})
        pg_map = model.named_param_groups()
        b1 = 1.0 - float(params["adam_1mbeta1"])
        b2 = 1.0 - float(params["adam_1mbeta2"])
        adam_wd = float(params["adam_wd"])
        if mode == "hybrid_12d":
            muon_mom = 1.0 - float(params["muon_1m_mom"])
            muon_wd = float(params["muon_wd"])
            pgs = [
                {
                    "name": "embed",
                    "params": pg_map["embed"],
                    "lr": float(params["embed_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
                {
                    "name": "lm_head",
                    "params": pg_map["lm_head"],
                    "lr": float(params["lm_head_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
                {
                    "name": "norm",
                    "params": pg_map["norm"],
                    "lr": float(params["norm_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": 0.0,
                    "kind": "adamw",
                },
                {
                    "name": "muon_attn",
                    "params": pg_map["attn_qkv"] + pg_map["attn_proj"],
                    "lr": float(params["muon_attn_lr"]),
                    "momentum": muon_mom,
                    "weight_decay": muon_wd,
                    "kind": "muon",
                },
                {
                    "name": "muon_mlp",
                    "params": pg_map["mlp"],
                    "lr": float(params["muon_mlp_lr"]),
                    "momentum": muon_mom,
                    "weight_decay": muon_wd,
                    "kind": "muon",
                },
            ]
        elif mode == "adamw_sibling_12d":
            pgs = [
                {
                    "name": "embed",
                    "params": pg_map["embed"],
                    "lr": float(params["embed_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
                {
                    "name": "lm_head",
                    "params": pg_map["lm_head"],
                    "lr": float(params["lm_head_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
                {
                    "name": "norm",
                    "params": pg_map["norm"],
                    "lr": float(params["norm_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": 0.0,
                    "kind": "adamw",
                },
                {
                    "name": "attn_qkv",
                    "params": pg_map["attn_qkv"],
                    "lr": float(params["attn_qkv_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
                {
                    "name": "attn_proj",
                    "params": pg_map["attn_proj"],
                    "lr": float(params["attn_proj_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
                {
                    "name": "mlp_w1",
                    "params": [b.mlp.w1.weight for b in model.blocks],
                    "lr": float(params["mlp_w1_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
                {
                    "name": "mlp_w2",
                    "params": [b.mlp.w2.weight for b in model.blocks],
                    "lr": float(params["mlp_w2_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
            ]
        elif mode == "triple_opt_14d":
            muon_mom = 1.0 - float(params["muon_1m_mom"])
            muon_wd = float(params["muon_wd"])
            lb1 = 1.0 - float(params["lion_1mbeta1"])
            lb2 = 1.0 - float(params["lion_1mbeta2"])
            pgs = [
                {
                    "name": "embed",
                    "params": pg_map["embed"],
                    "lr": float(params["embed_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
                {
                    "name": "lm_head",
                    "params": pg_map["lm_head"],
                    "lr": float(params["lm_head_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": adam_wd,
                    "kind": "adamw",
                },
                {
                    "name": "norm",
                    "params": pg_map["norm"],
                    "lr": float(params["norm_lr"]),
                    "betas": (b1, b2),
                    "weight_decay": 0.0,
                    "kind": "adamw",
                },
                {
                    "name": "muon_attn",
                    "params": pg_map["attn_qkv"] + pg_map["attn_proj"],
                    "lr": float(params["muon_attn_lr"]),
                    "momentum": muon_mom,
                    "weight_decay": muon_wd,
                    "kind": "muon",
                },
                {
                    "name": "lion_mlp",
                    "params": pg_map["mlp"],
                    "lr": float(params["lion_mlp_lr"]),
                    "betas": (lb1, lb2),
                    "weight_decay": muon_wd,
                    "kind": "lion",
                },
            ]
        else:
            raise ValueError(f"Unknown mode: {mode}")
        opt = MultiOptEngine(pgs, grad_clip=grad_clip)
        tracker = TelemetryTracker(pgs, max_steps=total_steps, sample_pairs=20, n_windows=6) if use_telemetry else None
        if pruner is not None:
            pruner.reset_trial()
    else:
        model, opt, tracker = state

    diverged = False
    early_pruned = False
    prune_reason: str | None = None
    n_bank = len(train_bank)
    for step in range(start_step, end_step):
        model.train()
        opt.set_lr_mult(_wsd_multiplier(step, total_steps, warmup_frac, cooldown_frac))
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
            prune_reason = "nonfinite_loss"
            break
        loss.backward()
        opt.step()
        if tracker is not None:
            tracker.after_step(loss_v)
        opt.zero_grad()
        if pruner is not None:
            should_prune, p_reason = pruner.check(step, loss_v)
            if should_prune:
                early_pruned = True
                prune_reason = p_reason
                if p_reason in ("nonfinite", "sustained_explosion"):
                    diverged = True
                break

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

    tel = (
        tracker.finalize(diverged=diverged, divergence_reason=prune_reason, early_pruned=early_pruned)
        if tracker is not None
        else None
    )
    new_state = (model, opt, tracker)
    return val_loss, new_state, tel, diverged


# ---------------------------------------------------------------------------
# 16D Synthetic Coupled Multi-Group EoS Cliff (>90% blind crash rate)
# ---------------------------------------------------------------------------

_EOS16_LR_OPT = np.array([0.74, 0.31, 0.63, 0.80, 0.27, 0.71, 0.45, 0.68], dtype=np.float64)
_EOS16_MOM_OPT = np.array([0.32, 0.54, 0.28, 0.61], dtype=np.float64)
_EOS16_WD_OPT = np.array([0.48, 0.62, 0.35, 0.57], dtype=np.float64)


def eos_multiopt_16d_eval(u: np.ndarray, *, with_telemetry: bool = True) -> tuple[float, TrialTelemetry | None]:
    """16D coupled multi-optimizer cliff: 8 LR groups + 4 momentums + 4 WDs."""
    lr_u = u[:8]
    mom_u = u[8:12]
    wd_u = u[12:16]
    diff_lr = lr_u - _EOS16_LR_OPT
    # Lower 1m_mom (higher momentum) slightly tightens the EoS cliff on coupled groups 0..3.
    cliff_margin = np.full(8, 0.042, dtype=np.float64)
    cliff_margin[:4] -= 0.015 * (0.5 - mom_u)
    over = diff_lr - cliff_margin
    div_dims = np.where(over > 0.0)[0]

    if len(div_dims) > 0:
        max_over = float(np.max(over[div_dims]))
        crash_step = max(1, int(round(100.0 * math.exp(-7.5 * max_over))))
        if not with_telemetry:
            return float("inf"), None
        groups: dict[str, GroupDiagnostics] = {}
        blame: list[str] = []
        for i in range(8):
            gname = f"g{i}"
            bad = bool(over[i] > 0.0)
            if bad:
                blame.append(gname)
                gm = -(1.0 + math.log(100.0 / max(crash_step, 1)))
                diag = 3.0
            else:
                gm = float(np.clip(1.5 - 0.6 * max(diff_lr[i], 0.0) / 0.05, 0.2, 1.8))
                diag = float(np.clip(2.6 * diff_lr[i] / 0.25, -3.0, 2.0))
            rho = float(np.exp(np.clip(4.0 * diff_lr[i], -8.0, 4.0))) if not bad else 0.0
            groups[gname] = GroupDiagnostics(
                name=gname,
                nonfinite_grad=bad,
                exploded=bad,
                group_stability_margin=gm,
                lr_diagnostic=diag,
                hypergrad_alignment_mean=float(np.clip(diag / 3.0, -1.0, 1.0)),
                overshoot_ratio_median=rho,
                window_overshoot_rho=rho,
                path_efficiency_mean=float(np.clip(1.0 - max(diff_lr[i], 0.0) * 5.0, 0.1, 0.95)),
                n_pairs=16,
            )
        tel = TrialTelemetry(
            steps_completed=crash_step,
            max_steps=100,
            diverged=True,
            divergence_step=crash_step,
            divergence_reason="eos_multiopt_cliff",
            blame_groups=blame,
            stability_margin=float(-(1.0 + math.log(100.0 / max(crash_step, 1)))),
            groups=groups,
        )
        return float("inf"), tel

    d_mom = mom_u - _EOS16_MOM_OPT
    d_wd = wd_u - _EOS16_WD_OPT
    val = float(np.sum(4.0 * diff_lr**2) + 0.6 * np.sum(d_mom**2) + 0.35 * np.sum(d_wd**2))
    if not with_telemetry:
        return val, None
    groups = {}
    for i in range(8):
        gname = f"g{i}"
        diag = float(np.clip(2.6 * diff_lr[i] / 0.25, -3.0, 2.5))
        gm = float(np.clip(1.5 - 0.8 * max(diff_lr[i] + 0.02, 0.0) / 0.07, 0.1, 1.8))
        rho = float(np.exp(np.clip(4.0 * diff_lr[i], -8.0, 4.0)))
        rad_cos = float(np.clip(-0.4 * d_wd[i], -0.9, 0.9)) if i < 4 else 0.0
        groups[gname] = GroupDiagnostics(
            name=gname,
            group_stability_margin=gm,
            lr_diagnostic=diag,
            hypergrad_alignment_mean=float(np.clip(diag / 3.0, -1.0, 1.0)),
            overshoot_ratio_median=rho,
            window_overshoot_rho=rho,
            radial_update_cos_mean=rad_cos,
            path_efficiency_mean=float(np.clip(1.0 - abs(diff_lr[i]) * 2.0, 0.1, 0.98)),
            n_pairs=16,
        )
    tel = TrialTelemetry(
        steps_completed=100,
        max_steps=100,
        diverged=False,
        stability_margin=float(np.clip(1.5 - 0.5 * np.max(np.maximum(diff_lr + 0.02, 0.0) / 0.07), 0.1, 1.8)),
        loss_best=val,
        loss_final=val,
        groups=groups,
    )
    return val, tel


# ---------------------------------------------------------------------------
# Phase 1.4 Empirical Rich-Telemetry Signal Probe
# ---------------------------------------------------------------------------


def _loocv_ridge_r2(
    X: np.ndarray, y: np.ndarray, lambdas: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0, 128.0)
) -> tuple[float, np.ndarray]:
    n, p = X.shape
    mu_x = X.mean(axis=0)
    sd_x = np.maximum(X.std(axis=0), 1e-8)
    Xs = np.clip((X - mu_x) / sd_x, -5.0, 5.0)
    y_mu = float(np.mean(y))
    yc = y - y_mu
    var_y = float(np.sum(yc * yc))
    if var_y < 1e-12 or n < 5:
        return 0.0, np.full(n, y_mu, dtype=np.float64)
    best_r2 = -1e9
    best_pred = np.full(n, y_mu, dtype=np.float64)
    I_p = np.eye(p, dtype=np.float64)
    for lam in lambdas:
        A = Xs.T @ Xs + lam * I_p
        w = np.linalg.solve(A, Xs.T @ yc)
        y_hat = Xs @ w
        H_diag = np.sum((Xs @ np.linalg.inv(A)) * Xs, axis=1)
        denom = np.maximum(1.0 - H_diag, 1e-6)
        loo_err = (yc - y_hat) / denom
        r2 = 1.0 - float(np.sum(loo_err * loo_err)) / var_y
        if r2 > best_r2:
            best_r2 = r2
            best_pred = y_mu + yc - loo_err
    return best_r2, best_pred


def _probe_worker(payload: tuple[list[float], dict[str, float | int]]) -> dict[str, Any]:
    torch.set_num_threads(1)
    u_list, params = payload
    rungs = (12, 28, 52, 80)
    state = None
    prev = 0
    rec: dict[str, Any] = {"unit": u_list, "params": params, "rungs": {}, "diverged": False}
    for rk in rungs:
        val, state, tel, div = run_speedrun_chunk(
            params, state, prev, rk, mode="hybrid_12d", total_steps=80, use_telemetry=True
        )
        prev = rk
        if div or not math.isfinite(val) or tel is None:
            rec["diverged"] = True
            break
        fnames, fvec = tel.feature_vector()
        rec["rungs"][str(rk)] = {
            "val": float(val),
            "projected_loss": float(tel.projected_loss) if math.isfinite(tel.projected_loss) else float("nan"),
            "features": dict(zip(fnames, fvec.tolist())),
            "groups": {k: g.to_dict() for k, g in tel.groups.items()},
            "is_stochastic": tel.is_stochastic,
        }
    return rec


def run_signal_probe(out_path: str, n_configs: int = 48) -> dict[str, Any]:
    from torch.quasirandom import SobolEngine

    from lightbench import ill_conditioned, rosenbrock
    from scripts.hpo_benchmark import _eval_lightbench_cpu, _make_lb_space

    t0 = time.time()
    space = make_speedrun_hybrid_12d_space()
    U = SobolEngine(space.dim, scramble=True, seed=2026).draw(n_configs).numpy().astype(np.float64)
    payloads = [(U[i].tolist(), space.from_unit(U[i])) for i in range(n_configs)]
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        records = list(ex.map(_probe_worker, payloads))
    n_crashed = sum(1 for r in records if r["diverged"])

    elapsed = time.time() - t0
    full_recs = [r for r in records if not r["diverged"] and "80" in r["rungs"]]
    print(
        f"\n[Probe] speedrun_hybrid_12d: {len(full_recs)}/{n_configs} finite (crash rate={n_crashed / n_configs:.1%}), {elapsed:.1f}s wall ({elapsed / max(n_configs, 1):.2f}s/cfg eff)"
    )

    y80 = np.array([r["rungs"]["80"]["val"] for r in full_recs], dtype=np.float64)
    y12 = np.array([r["rungs"]["12"]["val"] for r in full_recs], dtype=np.float64)
    ydrop = y80 - y12
    top5_80 = set(np.argsort(y80)[:5].tolist())

    summary: dict[str, Any] = {
        "n_configs": n_configs,
        "n_finite": len(full_recs),
        "crash_rate_12d": n_crashed / max(n_configs, 1),
        "wall_sec": elapsed,
        "rung_correlations": {},
        "top5_recall": {},
        "param_scaling": {},
    }

    if len(full_recs) >= 8:
        feat_names = list(full_recs[0]["rungs"]["12"]["features"].keys())
        for rk_s in ("12", "28", "80"):
            corrs: dict[str, dict[str, float]] = {}
            F_mat = np.array(
                [[r["rungs"][rk_s]["features"][k] for k in feat_names] for r in full_recs], dtype=np.float64
            )
            v_rk = np.array([r["rungs"][rk_s]["val"] for r in full_recs], dtype=np.float64)
            p_rk = np.array([r["rungs"][rk_s]["projected_loss"] for r in full_recs], dtype=np.float64)
            corrs["raw_val"] = {
                "r_y80": float(spearmanr(v_rk, y80).statistic),
                "r_drop": float(spearmanr(v_rk, ydrop).statistic),
            }
            p_clean = np.where(np.isfinite(p_rk), p_rk, v_rk)
            corrs["projected_loss"] = {
                "r_y80": float(spearmanr(p_clean, y80).statistic),
                "r_drop": float(spearmanr(p_clean, ydrop).statistic),
            }
            for j, fn in enumerate(feat_names):
                col = F_mat[:, j]
                if np.std(col) < 1e-10:
                    continue
                r1 = float(spearmanr(col, y80).statistic)
                r2 = float(spearmanr(col, ydrop).statistic)
                corrs[fn] = {"r_y80": r1 if math.isfinite(r1) else 0.0, "r_drop": r2 if math.isfinite(r2) else 0.0}
            summary["rung_correlations"][rk_s] = corrs

            print(f"\n--- Rung {rk_s} Top Signals vs val_loss(80) (n={len(full_recs)}) ---")
            ranked = sorted(corrs.items(), key=lambda kv: abs(kv[1]["r_y80"]), reverse=True)
            for k, v in ranked[:12]:
                print(f"  {k:24s}  r(y80)={v['r_y80']:+.3f}  r(y80-y12)={v['r_drop']:+.3f}")

            if rk_s in ("12", "28"):
                raw_t5 = set(np.argsort(v_rk)[:5].tolist())
                proj_t5 = set(np.argsort(p_clean)[:5].tolist())
                F_aug = np.hstack([v_rk[:, None], F_mat])
                r2_loo, y_loo = _loocv_ridge_r2(F_aug, y80)
                ridge_t5 = set(np.argsort(y_loo)[:5].tolist())
                rec_dict = {
                    "raw_val": len(raw_t5 & top5_80),
                    "projected_loss": len(proj_t5 & top5_80),
                    "loocv_ridge": len(ridge_t5 & top5_80),
                    "loocv_r2": r2_loo,
                }
                summary["top5_recall"][rk_s] = rec_dict
                print(
                    f"  Top-5 recall@{rk_s}: raw={rec_dict['raw_val']}/5  proj={rec_dict['projected_loss']}/5  LOOCV-Ridge={rec_dict['loocv_ridge']}/5 (R2_loo={r2_loo:+.3f})"
                )

        # Monotonic scaling checks vs log(lr_g), log(wd), log(1mbeta1)
        print("\n--- Parameter Scaling Checks at Rung 80 ---")
        for g_name in ("embed", "lm_head", "norm", "muon_attn", "muon_mlp"):
            lrs = np.array([math.log(float(r["params"][f"{g_name}_lr"])) for r in full_recs], dtype=np.float64)
            gs = [r["rungs"]["80"]["groups"][g_name] for r in full_recs]
            rho1 = np.array([g["overshoot_ratio_median"] for g in gs], dtype=np.float64)
            rhow = np.array([g["window_overshoot_rho"] for g in gs], dtype=np.float64)
            wh = np.array([g["window_hypergrad_mean"] for g in gs], dtype=np.float64)
            pe = np.array([g["path_efficiency_mean"] for g in gs], dtype=np.float64)
            u2w = np.array([math.log(max(g["update_to_weight_median"], 1e-12)) for g in gs], dtype=np.float64)
            entry: dict[str, float] = {}
            for tag, arr, is_log in (
                ("rho1", rho1, True),
                ("rhoW", rhow, True),
                ("win_h", wh, False),
                ("path_eff", pe, False),
                ("log_u2w", u2w, False),
            ):
                if is_log:
                    m = arr > 1e-6
                    if int(np.sum(m)) >= 5:
                        la = np.log(arr[m])
                        lx = lrs[m]
                        slp = float(np.polyfit(lx, la, 1)[0])
                        rr = float(spearmanr(lx, la).statistic)
                        entry[f"{tag}_r"] = rr
                        entry[f"{tag}_slope"] = slp
                else:
                    rr = float(spearmanr(lrs, arr).statistic) if np.std(arr) > 1e-10 else 0.0
                    entry[f"{tag}_r"] = rr
            summary["param_scaling"][g_name] = entry
            print(
                f"  {g_name:10s}: rho1(r={entry.get('rho1_r', 0):+.2f},s={entry.get('rho1_slope', 0):+.2f}) "
                f"rhoW(r={entry.get('rhoW_r', 0):+.2f},s={entry.get('rhoW_slope', 0):+.2f}) "
                f"win_h={entry['win_h_r']:+.2f} path_eff={entry['path_eff_r']:+.2f} log_u2w={entry['log_u2w_r']:+.2f}"
            )
        awd = np.array([math.log(float(r["params"]["adam_wd"])) for r in full_recs])
        mwd = np.array([math.log(float(r["params"]["muon_wd"])) for r in full_recs])
        rad_a = np.array([r["rungs"]["80"]["groups"]["embed"]["radial_update_cos_mean"] for r in full_recs])
        pg_m = np.array([r["rungs"]["80"]["groups"]["muon_mlp"]["param_growth_ratio"] for r in full_recs])
        m1mb = np.array([math.log(float(r["params"]["muon_1m_mom"])) for r in full_recs])
        ugc_m = np.array([r["rungs"]["80"]["groups"]["muon_mlp"]["update_grad_cos_mean"] for r in full_recs])
        snr_m = np.array([r["rungs"]["80"]["groups"]["muon_mlp"]["grad_snr_mean"] for r in full_recs])
        print(
            f"  WD/Mom    : r(adam_wd,rad_cos_emb)={float(spearmanr(awd, rad_a).statistic):+.2f} "
            f"r(muon_wd,pg_mlp)={float(spearmanr(mwd, pg_m).statistic):+.2f} "
            f"r(1m_mom,ug_cos_mlp)={float(spearmanr(m1mb, ugc_m).statistic):+.2f} "
            f"r(1m_mom,snr_mlp)={float(spearmanr(m1mb, snr_m).statistic):+.2f}"
        )

    # Tier B quick probe: lb_ill_cond & lb_rosenbrock
    lb_space = _make_lb_space()
    U_lb = SobolEngine(lb_space.dim, scramble=True, seed=99).draw(24).numpy().astype(np.float64)
    summary["tier_b_probe"] = {}
    for nm, mfn, wfn in (
        ("lb_ill_cond", lambda: ill_conditioned.Model(512, 3), lambda m, l: (l <= 1e-3, {})),
        ("lb_rosenbrock", lambda: rosenbrock.Model((-7, -4)), lambda m, l: (l <= 1e-9, {})),
    ):
        pts = []
        for i in range(24):
            p = lb_space.from_unit(U_lb[i])
            val, tel, _won = _eval_lightbench_cpu(mfn, wfn, p, steps=100, group=20, use_telemetry=True)
            if math.isfinite(val) and val > 0 and tel is not None and "all" in tel.groups:
                g = tel.groups["all"]
                pts.append(
                    (
                        math.log(float(p["lr"])),
                        math.log(max(val, 1e-30)),
                        g.overshoot_ratio_median,
                        g.window_overshoot_rho,
                        g.path_efficiency_mean,
                        g.window_hypergrad_mean,
                    )
                )
        if len(pts) >= 5:
            arr = np.asarray(pts)
            m1 = arr[:, 2] > 1e-6
            mw = arr[:, 3] > 1e-6
            s1 = float(np.polyfit(arr[m1, 0], np.log(arr[m1, 2]), 1)[0]) if int(np.sum(m1)) >= 3 else 0.0
            sw = float(np.polyfit(arr[mw, 0], np.log(arr[mw, 3]), 1)[0]) if int(np.sum(mw)) >= 3 else 0.0
            summary["tier_b_probe"][nm] = {
                "n": len(pts),
                "rho1_slope": s1,
                "rhoW_slope": sw,
                "r_path_eff_loss": float(spearmanr(arr[:, 4], arr[:, 1]).statistic)
                if np.std(arr[:, 4]) > 1e-8
                else 0.0,
                "r_win_h_loss": float(spearmanr(arr[:, 5], arr[:, 1]).statistic) if np.std(arr[:, 5]) > 1e-8 else 0.0,
            }
            print(
                f"  {nm:14s}: n={len(pts)} rho1_s={s1:+.2f} rhoW_s={sw:+.2f} r(pe,loss)={summary['tier_b_probe'][nm]['r_path_eff_loss']:+.2f} r(wh,loss)={summary['tier_b_probe'][nm]['r_win_h_loss']:+.2f}"
            )

    # Blind Sobol crash rate on eos_multiopt_16d
    eos_sp = make_eos_multiopt_16d_space()
    U_e = SobolEngine(eos_sp.dim, scramble=True, seed=42).draw(200).numpy().astype(np.float64)
    crashes_e = sum(1 for u in U_e if not math.isfinite(eos_multiopt_16d_eval(u, with_telemetry=False)[0]))
    summary["crash_rate_eos16"] = crashes_e / len(U_e)
    print(
        f"\n[Probe] eos_multiopt_16d blind Sobol crash rate: {crashes_e}/{len(U_e)} ({summary['crash_rate_eos16']:.1%})"
    )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Probe] Saved summary to {out_path}")
    return summary


# ---------------------------------------------------------------------------
# Benchmark Runners (Fixed-Budget, Multi-Fidelity, Transfer)
# ---------------------------------------------------------------------------


def _eval_speedrun_fixed(
    params: dict[str, float | int], use_tel: bool, mode: str, steps: int = 80
) -> tuple[float, TrialTelemetry | None, bool]:
    val, _st, tel, div = run_speedrun_chunk(params, None, 0, steps, mode=mode, total_steps=steps, use_telemetry=use_tel)
    tgt = 2.65
    return val, tel, (not div and math.isfinite(val) and val <= tgt)


def build_highd_tasks(include_heldout: bool = False) -> list[TaskSpec]:
    tasks: list[TaskSpec] = [
        TaskSpec(
            name="speedrun_hybrid_12d",
            tier="D",
            space=make_speedrun_hybrid_12d_space(),
            eval_fn=lambda p, t: _eval_speedrun_fixed(p, t, "hybrid_12d", 80),
            target=2.65,
            floor=1.80,
            ref_worst=3.60,
            n_trials=15,
            n_seeds=3,
        ),
        TaskSpec(
            name="eos_multiopt_16d",
            tier="D",
            space=make_eos_multiopt_16d_space(),
            eval_fn=lambda p, t: (lambda res: (res[0], res[1], math.isfinite(res[0]) and res[0] <= 0.08))(
                eos_multiopt_16d_eval(make_eos_multiopt_16d_space().to_unit(p), with_telemetry=t)
            ),
            target=0.08,
            floor=0.0,
            ref_worst=3.5,
            n_trials=25,
            n_seeds=3,
        ),
    ]
    if include_heldout:
        tasks.append(
            TaskSpec(
                name="speedrun_triple_opt_14d",
                tier="D_HELDOUT",
                space=make_speedrun_triple_opt_14d_space(),
                eval_fn=lambda p, t: _eval_speedrun_fixed(p, t, "triple_opt_14d", 80),
                target=2.65,
                floor=1.80,
                ref_worst=3.60,
                n_trials=15,
                n_seeds=5,
            )
        )
    return tasks


def _run_fixed_job(
    payload: tuple[str, str, int, str, PrismBOConfig | None, bool],
) -> tuple[str, str, int, dict[str, float]]:
    torch.set_num_threads(1)
    method_name, task_name, seed, kind, cfg, use_tel = payload
    from scripts.hpo_benchmark import _compute_metrics, build_tasks

    if task_name == "nanogpt_hybrid_muon_9d":
        task = [t for t in build_tasks({"C"}) if t.name == "nanogpt_hybrid_muon_9d"][0]
    else:
        task = [t for t in build_highd_tasks(include_heldout=True) if t.name == task_name][0]

    if kind == "hebo":
        res = _run_optuna(task, seed, "hebo")
    elif kind == "tpe":
        res = _run_optuna(task, seed, "tpe")
    elif kind == "sobol":
        res = _run_sobol(task, seed)
    else:
        assert cfg is not None
        opt = PrismBO(task.space, config=cfg, seed=seed)
        losses: list[float] = []
        wins: list[bool] = []
        ms_list: list[float] = []
        for _ in range(task.n_trials):
            t0 = time.perf_counter()
            params = opt.suggest(n=1)[0]
            ms_list.append((time.perf_counter() - t0) * 1000.0)
            val, tel, won = task.eval_fn(params, use_tel)
            opt.observe(params, val, telemetry=tel)
            losses.append(float(val))
            wins.append(bool(won))
        res = _compute_metrics(losses, wins, task.target, task.floor, task.ref_worst, opt._n_init, ms_list)
    return method_name, task_name, seed, res


def _run_mf_job(payload: tuple[str, str, int, dict[str, Any]]) -> tuple[str, str, int, dict[str, float]]:
    torch.set_num_threads(1)
    method_name, mode, seed, opts = payload
    if mode == "hybrid_12d":
        space = make_speedrun_hybrid_12d_space()
    elif mode == "triple_opt_14d":
        space = make_speedrun_triple_opt_14d_space()
    else:
        raise ValueError(mode)
    total_steps = 80
    budget = 640  # 8 full-run equivalents!
    rungs = (12, 28, 52, 80)

    kind = opts.get("kind", "mf")
    t0 = time.perf_counter()
    if kind == "hebo_full":
        from heavyball.helpers import HEBOSampler

        study = optuna.create_study(direction="minimize", sampler=HEBOSampler(space.to_optuna(), seed=seed))
        best = float("inf")
        n_full = budget // total_steps
        for _ in range(n_full):
            tr = study.ask()
            p = {
                k: (
                    tr.suggest_float(k, sp.low, sp.high, log=sp.log)
                    if not sp.is_int
                    else tr.suggest_int(k, int(sp.low), int(sp.high), log=sp.log)
                )
                for k, sp in zip(space.names, space.params)
            }
            val, _st, _tel, div = run_speedrun_chunk(
                p, None, 0, total_steps, mode=mode, total_steps=total_steps, use_telemetry=False
            )
            lv = float(val) if (not div and math.isfinite(val)) else 1e6
            best = min(best, lv)
            study.tell(tr, lv)
        return (
            method_name,
            mode,
            seed,
            {"best": best, "n_configs": float(n_full), "n_full": float(n_full), "sec": time.perf_counter() - t0},
        )
    if kind == "prism_full":
        cfg: PrismBOConfig = opts["config"]
        opt = PrismBO(space, config=cfg, seed=seed)
        best = float("inf")
        n_full = budget // total_steps
        ms_list: list[float] = []
        for _ in range(n_full):
            ts = time.perf_counter()
            p = opt.suggest(n=1)[0]
            ms_list.append((time.perf_counter() - ts) * 1000.0)
            val, _st, tel, div = run_speedrun_chunk(
                p, None, 0, total_steps, mode=mode, total_steps=total_steps, use_telemetry=True
            )
            if not div and math.isfinite(val):
                best = min(best, float(val))
            opt.observe(p, float(val) if not div else float("inf"), telemetry=tel)
        return (
            method_name,
            mode,
            seed,
            {
                "best": best,
                "n_configs": float(n_full),
                "n_full": float(n_full),
                "suggest_ms": float(np.mean(ms_list)),
                "sec": time.perf_counter() - t0,
            },
        )

    cfg = opts["config"]

    def _chunk(params: dict[str, float | int], state: Any, s0: int, s1: int, pruner: OnlinePruner | None = None):
        return run_speedrun_chunk(
            params, state, s0, s1, mode=mode, total_steps=total_steps, use_telemetry=True, pruner=pruner
        )

    mf_kwargs: dict[str, Any] = {}
    for k in (
        "use_dense_curve",
        "use_projected_ranking",
        "use_early_diag_ranking",
        "use_structured_gp",
        "use_mf_trust_region",
        "use_trajectory_predictor",
        "use_safe_doe",
        "use_endgame_alloc",
        "promo_divisor",
        "n_dense_anchors",
        "anchor_extra_noise",
        "use_online_pruner",
    ):
        if k in opts:
            mf_kwargs[k] = opts[k]

    runner = FreezeThawRunner(
        space,
        _chunk,
        total_steps=total_steps,
        rungs=rungs,
        max_step_budget=budget,
        n_init_configs=int(opts.get("n_init_configs", 4)),
        config=cfg,
        seed=seed,
        **mf_kwargs,
    )
    out = runner.run()
    return (
        method_name,
        mode,
        seed,
        {
            "best": float(out["best_full_loss"]),
            "n_configs": float(out["n_configs"]),
            "n_full": float(out["n_full_completed"]),
            "steps_used": float(out["steps_used"]),
            "sec": time.perf_counter() - t0,
        },
    )


def _v3_cfg() -> PrismBOConfig:
    return PrismBOConfig(
        use_safe_doe=False,
        use_group_focused_dims=False,
        prefer_window_rho_on_stochastic=False,
        curvature_flat_slope_gate=False,
        use_telemetry_ensemble_prior=False,
        use_transfer_prior=False,
    )


def _v4_cfg(**overrides: Any) -> PrismBOConfig:
    from dataclasses import replace

    base = _v3_cfg()
    return replace(base, **overrides)


def run_ablate_fixed(out_path: str, seeds: int = 3, only_methods: list[str] | None = None) -> dict[str, Any]:
    methods = {
        "hebo": ("hebo", None, False),
        "tpe": ("tpe", None, False),
        "v3_base": ("prism", _v3_cfg(), True),
        "v4_1_safedoe": ("prism", _v4_cfg(use_safe_doe=True), True),
        "v4_2_rho_gfocus": (
            "prism",
            _v4_cfg(
                use_safe_doe=True,
                prefer_window_rho_on_stochastic=True,
                curvature_flat_slope_gate=True,
                use_group_focused_dims=True,
            ),
            True,
        ),
        "v4_2a_rho_gate": (
            "prism",
            _v4_cfg(use_safe_doe=True, prefer_window_rho_on_stochastic=True, curvature_flat_slope_gate=True),
            True,
        ),
        "v4_2b_gfocus": ("prism", _v4_cfg(use_safe_doe=True, use_group_focused_dims=True), True),
        "v4_3_ensemble": (
            "prism",
            _v4_cfg(
                use_safe_doe=True,
                prefer_window_rho_on_stochastic=True,
                curvature_flat_slope_gate=True,
                use_group_focused_dims=True,
                use_telemetry_ensemble_prior=True,
            ),
            True,
        ),
        "v4_3a_ens_only": ("prism", _v4_cfg(use_telemetry_ensemble_prior=True), True),
    }
    if only_methods:
        methods = {k: v for k, v in methods.items() if k in only_methods}
    else:
        for drop in ("v4_2a_rho_gate", "v4_2b_gfocus", "v4_3a_ens_only"):
            methods.pop(drop, None)
    task_names = ["speedrun_hybrid_12d", "eos_multiopt_16d", "nanogpt_hybrid_muon_9d"]
    jobs = [(mn, tn, s, k, cfg, ut) for mn, (k, cfg, ut) in methods.items() for tn in task_names for s in range(seeds)]
    t0 = time.time()
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        rows = list(ex.map(_run_fixed_job, jobs))
    data: dict[str, dict[str, list[dict[str, float]]]] = {m: {t: [] for t in task_names} for m in methods}
    for mn, tn, _s, res in rows:
        data[mn][tn].append(res)

    print(f"\n=== Phase 3 Fixed-Budget Ablation ({seeds} seeds, {time.time() - t0:.1f}s) ===")
    print(
        f"{'Method':18s} | {'AllAULC':>7s} | {'12D_best':>8s} {'12D_ms':>6s} | {'EOS16_b':>7s} {'feas':>5s} | {'Muon9_b':>7s}"
    )
    summary: dict[str, Any] = {"raw": data, "table": {}}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    for mn in methods:
        aulcs = [r["aulc"] for tn in task_names for r in data[mn][tn]]
        b12 = float(np.mean([r["best_final"] for r in data[mn]["speedrun_hybrid_12d"]]))
        ms12 = float(np.mean([r["suggest_ms"] for r in data[mn]["speedrun_hybrid_12d"]]))
        beos = float(np.mean([r["best_final"] for r in data[mn]["eos_multiopt_16d"]]))
        feos = float(np.mean([r["feasible_rate"] for r in data[mn]["eos_multiopt_16d"]]))
        b9 = float(np.mean([r["best_final"] for r in data[mn]["nanogpt_hybrid_muon_9d"]]))
        row_s = {
            "all_aulc": float(np.mean(aulcs)),
            "h12_best": b12,
            "h12_ms": ms12,
            "eos16_best": beos,
            "eos16_feas": feos,
            "muon9_best": b9,
        }
        summary["table"][mn] = row_s
        print(f"{mn:18s} | {row_s['all_aulc']:7.3f} | {b12:8.4f} {ms12:6.1f} | {beos:7.3f} {feos:5.2f} | {b9:7.4f}")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_ablate_mf(
    out_path: str, seeds: int = 3, mode: str = "hybrid_12d", only_methods: list[str] | None = None
) -> dict[str, Any]:
    v3c = _v3_cfg()
    v4c = _v4_cfg(
        use_safe_doe=True,
        prefer_window_rho_on_stochastic=True,
        curvature_flat_slope_gate=True,
        use_group_focused_dims=True,
        use_telemetry_ensemble_prior=True,
    )
    variants: dict[str, dict[str, Any]] = {
        "hebo_8full": {"kind": "hebo_full"},
        "v3_8full": {"kind": "prism_full", "config": v3c},
        "v3_mf_8T": {"config": v3c, "n_dense_anchors": 2},
        "mf_1_ftgp": {"config": v3c, "use_structured_gp": True, "n_dense_anchors": 5},
        "mf_2_tr_safedoe": {
            "config": v4c,
            "use_structured_gp": True,
            "n_dense_anchors": 5,
            "use_mf_trust_region": True,
            "use_safe_doe": True,
        },
        "mf_3_traj_eta3": {
            "config": v4c,
            "use_structured_gp": True,
            "n_dense_anchors": 5,
            "use_mf_trust_region": True,
            "use_safe_doe": True,
            "use_trajectory_predictor": True,
            "promo_divisor": 3,
            "use_endgame_alloc": True,
        },
        "mf_4_pruner": {
            "config": v4c,
            "use_structured_gp": True,
            "n_dense_anchors": 5,
            "use_mf_trust_region": True,
            "use_safe_doe": True,
            "use_trajectory_predictor": True,
            "promo_divisor": 3,
            "use_endgame_alloc": True,
            "use_online_pruner": True,
        },
    }
    if only_methods:
        variants = {k: v for k, v in variants.items() if k in only_methods}
    jobs = [(mn, mode, s, opts) for mn, opts in variants.items() for s in range(seeds)]
    t0 = time.time()
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        rows = list(ex.map(_run_mf_job, jobs))
    data: dict[str, list[dict[str, float]]] = {m: [] for m in variants}
    for mn, _md, _s, res in rows:
        data[mn].append(res)
    print(f"\n=== Multi-Fidelity 8T Ablation on {mode} ({seeds} seeds, {time.time() - t0:.1f}s) ===")
    print(f"{'Method':18s} | {'mean±std':>17s} | {'median':>7s} | {'n_cfg':>5s} {'n_full':>6s}")
    summary: dict[str, Any] = {"mode": mode, "raw": data, "table": {}}
    for mn in variants:
        vals = np.array([r["best"] for r in data[mn]], dtype=np.float64)
        nc = float(np.mean([r["n_configs"] for r in data[mn]]))
        nf = float(np.mean([r["n_full"] for r in data[mn]]))
        summary["table"][mn] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "n_cfg": nc,
            "n_full": nf,
        }
        print(f"{mn:18s} | {np.mean(vals):.4f} ± {np.std(vals):.4f} | {np.median(vals):7.4f} | {nc:5.1f} {nf:6.1f}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_ablate_mf_factors(
    out_path: str, seeds: int = 3, mode: str = "hybrid_12d", only_methods: list[str] | None = None
) -> dict[str, Any]:
    """Confound-free 1-factor-at-a-time MF split around mf_1_ftgp (promo_divisor=2)."""
    v3c = _v3_cfg()
    v4c = _v4_cfg(
        use_safe_doe=True,
        prefer_window_rho_on_stochastic=True,
        curvature_flat_slope_gate=True,
        use_group_focused_dims=True,
    )
    variants: dict[str, dict[str, Any]] = {
        "mf_1_ftgp": {"config": v3c, "use_structured_gp": True, "n_dense_anchors": 5, "promo_divisor": 2},
        "mf_f_v4cfg": {"config": v4c, "use_structured_gp": True, "n_dense_anchors": 5, "promo_divisor": 2},
        "mf_f_tr": {
            "config": v3c,
            "use_structured_gp": True,
            "n_dense_anchors": 5,
            "promo_divisor": 2,
            "use_mf_trust_region": True,
        },
        "mf_f_safedoe": {
            "config": v3c,
            "use_structured_gp": True,
            "n_dense_anchors": 5,
            "promo_divisor": 2,
            "use_safe_doe": True,
        },
        "mf_f_traj": {
            "config": v3c,
            "use_structured_gp": True,
            "n_dense_anchors": 5,
            "promo_divisor": 2,
            "use_trajectory_predictor": True,
        },
        "mf_f_endgame": {
            "config": v3c,
            "use_structured_gp": True,
            "n_dense_anchors": 5,
            "promo_divisor": 2,
            "use_endgame_alloc": True,
        },
        "mf_f_pruner": {
            "config": v3c,
            "use_structured_gp": True,
            "n_dense_anchors": 5,
            "promo_divisor": 2,
            "use_online_pruner": True,
        },
    }
    if only_methods:
        variants = {k: v for k, v in variants.items() if k in only_methods}
    jobs = [(mn, mode, s, opts) for mn, opts in variants.items() for s in range(seeds)]
    t0 = time.time()
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        rows = list(ex.map(_run_mf_job, jobs))
    data: dict[str, list[dict[str, float]]] = {m: [] for m in variants}
    for mn, _md, _s, res in rows:
        data[mn].append(res)
    print(f"\n=== Confound-Free MF Factor Split on {mode} ({seeds} seeds, {time.time() - t0:.1f}s) ===")
    print(f"{'Method':18s} | {'mean±std':>17s} | {'median':>7s} | {'n_cfg':>5s} {'n_full':>6s}")
    summary: dict[str, Any] = {"mode": mode, "raw": data, "table": {}}
    for mn in variants:
        vals = np.array([r["best"] for r in data[mn]], dtype=np.float64)
        nc = float(np.mean([r["n_configs"] for r in data[mn]]))
        nf = float(np.mean([r["n_full"] for r in data[mn]]))
        summary["table"][mn] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "n_cfg": nc,
            "n_full": nf,
        }
        print(f"{mn:18s} | {np.mean(vals):.4f} ± {np.std(vals):.4f} | {np.median(vals):7.4f} | {nc:5.1f} {nf:6.1f}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_ablate_transfer(out_path: str, seeds: int = 3) -> dict[str, Any]:
    from torch.quasirandom import SobolEngine

    from lightbench.hpo import PriorStudy

    t0 = time.time()
    target_space = make_speedrun_hybrid_12d_space()
    sib_space = make_speedrun_adamw_sibling_12d_space()

    # Collect 20 cheap proxy runs (d=24, L=2, steps=40) and 20 sibling AdamW-12D runs (steps=60).
    def _collect(space: SearchSpace, mode: str, steps: int, proxy: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
        U = SobolEngine(space.dim, scramble=True, seed=seed).draw(20).numpy().astype(np.float64)
        ys = []
        for u in U:
            p = space.from_unit(u)
            val, _st, _tel, div = run_speedrun_chunk(
                p, None, 0, steps, mode=mode, total_steps=steps, proxy=proxy, use_telemetry=False
            )
            ys.append(float(val) if (not div and math.isfinite(val)) else float("inf"))
        return U, np.asarray(ys, dtype=np.float64)

    U_px, y_px = _collect(target_space, "hybrid_12d", 40, True, 701)
    U_sb, y_sb = _collect(sib_space, "adamw_sibling_12d", 60, False, 702)
    fin_px = np.isfinite(y_px)
    y_inv = np.where(fin_px, -y_px, float("inf"))

    priors_map: dict[str, list[PriorStudy] | None] = {
        "no_prior": None,
        "proxy_to_12d": [PriorStudy(names=target_space.names, X_unit=U_px, y=y_px, name="proxy_d24")],
        "sibling_adamw_to_12d": [PriorStudy(names=sib_space.names, X_unit=U_sb, y=y_sb, name="adamw_12d")],
        "adversarial_inverted": [PriorStudy(names=target_space.names, X_unit=U_px, y=y_inv, name="inverted")],
    }
    print(f"\n=== Phase 3 Transfer Evaluation on speedrun_hybrid_12d (12 full trials, {seeds} seeds) ===")
    summary: dict[str, Any] = {"raw": {}, "table": {}}
    base_cfg = _v4_cfg(
        use_safe_doe=True,
        prefer_window_rho_on_stochastic=True,
        curvature_flat_slope_gate=True,
        use_group_focused_dims=True,
        use_telemetry_ensemble_prior=True,
    )
    for label, p_list in priors_map.items():
        cfg = (
            _v4_cfg(
                use_safe_doe=True,
                prefer_window_rho_on_stochastic=True,
                curvature_flat_slope_gate=True,
                use_group_focused_dims=True,
                use_telemetry_ensemble_prior=True,
                use_transfer_prior=(p_list is not None),
            )
            if p_list is not None
            else base_cfg
        )
        bests = []
        w_logs = []
        for s in range(seeds):
            opt = PrismBO(target_space, config=cfg, seed=s, prior_studies=p_list)
            best = float("inf")
            for _ in range(12):
                p = opt.suggest(n=1)[0]
                val, _st, tel, div = run_speedrun_chunk(
                    p, None, 0, 80, mode="hybrid_12d", total_steps=80, use_telemetry=True
                )
                if not div and math.isfinite(val):
                    best = min(best, float(val))
                opt.observe(p, float(val) if not div else float("inf"), telemetry=tel)
            bests.append(best)
            if opt.transfer_prior is not None:
                w_logs.append({"weights": opt.transfer_prior.weights, "losses": opt.transfer_prior.losses})
        summary["raw"][label] = {"bests": bests, "rgpe": w_logs}
        summary["table"][label] = {
            "mean": float(np.mean(bests)),
            "std": float(np.std(bests)),
            "median": float(np.median(bests)),
        }
        w_str = f"  last_w={w_logs[-1]['weights'][0]:.2f} L_m={w_logs[-1]['losses'][0]:.2f}" if w_logs else ""
        print(f"  {label:22s}: {np.mean(bests):.4f} ± {np.std(bests):.4f} (med {np.median(bests):.4f}){w_str}")
    print(f"[Transfer] Done in {time.time() - t0:.1f}s")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_confirm_v4(out_path: str, seeds: int = 5) -> dict[str, Any]:
    """Phase 4 strict 5-seed held-out 14D + 12D + 16D confirmation using shipped defaults."""
    v3c = _v3_cfg()
    v4c = PrismBOConfig()
    methods_fixed = {
        "hebo": ("hebo", None, False),
        "prism_v3": ("prism", v3c, True),
        "prism_v4": ("prism", v4c, True),
    }
    task_names = ["speedrun_triple_opt_14d", "speedrun_hybrid_12d", "eos_multiopt_16d"]
    jobs_f = [
        (mn, tn, s, k, cfg, ut) for mn, (k, cfg, ut) in methods_fixed.items() for tn in task_names for s in range(seeds)
    ]
    t0 = time.time()
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        rows_f = list(ex.map(_run_fixed_job, jobs_f))
    fixed_data: dict[str, dict[str, list[dict[str, float]]]] = {m: {t: [] for t in task_names} for m in methods_fixed}
    for mn, tn, _s, res in rows_f:
        fixed_data[mn][tn].append(res)

    mf_variants = {
        "hebo_8full": {"kind": "hebo_full"},
        "v3_mf_8T": {"config": v3c, "use_structured_gp": False, "use_safe_doe": False, "n_dense_anchors": 2},
        "v4_mf_8T": {"config": v4c},
    }
    jobs_mf = [
        (mn, md, s, opts)
        for md in ("triple_opt_14d", "hybrid_12d")
        for mn, opts in mf_variants.items()
        for s in range(seeds)
    ]
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        rows_mf = list(ex.map(_run_mf_job, jobs_mf))
    mf_data: dict[str, dict[str, list[dict[str, float]]]] = {
        md: {m: [] for m in mf_variants} for md in ("triple_opt_14d", "hybrid_12d")
    }
    for mn, md, _s, res in rows_mf:
        mf_data[md][mn].append(res)

    out = {"fixed": fixed_data, "mf": mf_data}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== Phase 4 Held-Out 14D + 12D + 16D Confirmation ({seeds} seeds, {time.time() - t0:.1f}s) ===")
    for tn in task_names:
        print(f"\n[Fixed] {tn}:")
        for mn in methods_fixed:
            rs = fixed_data[mn][tn]
            print(
                f"  {mn:10s}: AULC={np.mean([r['aulc'] for r in rs]):.3f} best={np.mean([r['best_final'] for r in rs]):.4f} feas={np.mean([r['feasible_rate'] for r in rs]):.2f} ms={np.mean([r['suggest_ms'] for r in rs]):.1f}"
            )
    for md in ("triple_opt_14d", "hybrid_12d"):
        print(f"\n[MF 8T] {md}:")
        for mn in mf_variants:
            rs = mf_data[md][mn]
            vs = np.array([r["best"] for r in rs], dtype=np.float64)
            print(
                f"  {mn:10s}: {np.mean(vs):.4f} ± {np.std(vs):.4f} (med {np.median(vs):.4f}, n_cfg={np.mean([r['n_configs'] for r in rs]):.1f}, n_full={np.mean([r['n_full'] for r in rs]):.1f})"
            )
    return out


def _run_9d_mf_job(payload: tuple[str, str, int, bool]) -> tuple[str, str, int, dict[str, float]]:
    torch.set_num_threads(1)
    label, mode, seed, is_v4 = payload
    from scripts.hpo_benchmark import _make_nanogpt_adamw_space, _make_nanogpt_muon_space, _run_nanogpt_chunk

    sp = _make_nanogpt_adamw_space() if mode == "adamw" else _make_nanogpt_muon_space()
    total_steps = 60
    budget = 720
    if is_v4:
        runner = FreezeThawRunner(
            sp,
            lambda p, st, s0, s1: _run_nanogpt_chunk(
                p, st, s0, s1, mode=mode, total_steps=total_steps, seed=0x777, use_telemetry=True
            ),
            total_steps=total_steps,
            rungs=(15, 30, 60),
            max_step_budget=budget,
            n_init_configs=4,
            seed=seed + 500,
        )
    else:
        runner = FreezeThawRunner(
            sp,
            lambda p, st, s0, s1: _run_nanogpt_chunk(
                p, st, s0, s1, mode=mode, total_steps=total_steps, seed=0x777, use_telemetry=True
            ),
            total_steps=total_steps,
            rungs=(15, 30, 60),
            max_step_budget=budget,
            n_init_configs=4,
            config=_v3_cfg(),
            seed=seed + 500,
            use_structured_gp=False,
            use_mf_trust_region=False,
            use_trajectory_predictor=False,
            use_safe_doe=False,
            use_endgame_alloc=False,
            promo_divisor=2,
            n_dense_anchors=2,
            use_transfer_prior=False,
            use_online_pruner=False,
        )
    res = runner.run()
    return (
        label,
        mode,
        seed,
        {
            "best_full": float(res["best_full_loss"]),
            "n_configs": float(res["n_configs"]),
            "n_full": float(res["n_full_completed"]),
            "steps_used": float(res["steps_used"]),
        },
    )


def run_regress_abc(out_path: str, mf_seeds: int = 3) -> dict[str, Any]:
    """Compare shipped PrismBO v4 defaults against explicit PrismBO v3 on Tier A/B/C and 9D Freeze-Thaw."""
    from scripts.hpo_benchmark import build_tasks, run_suite

    t0 = time.time()
    tasks = build_tasks({"A", "B", "C"}, quick=False)
    method_defs = {
        "prism_v3": ("prism", _v3_cfg(), True),
        "prism_v4": ("prism", PrismBOConfig(), True),
    }
    abc = run_suite(tasks, method_defs, workers=4, verbose=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"abc": abc, "mf_9d": {}}, f, indent=2)

    mf_jobs = [
        (lbl, md, s, is_v4)
        for md in ("adamw", "hybrid_muon")
        for lbl, is_v4 in (("v3_mf", False), ("v4_mf", True))
        for s in range(mf_seeds)
    ]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        rows = list(ex.map(_run_9d_mf_job, mf_jobs))
    mf_9d: dict[str, dict[str, list[dict[str, float]]]] = {
        md: {"v3_mf": [], "v4_mf": []} for md in ("adamw", "hybrid_muon")
    }
    for lbl, md, _s, res in rows:
        mf_9d[md][lbl].append(res)

    out = {"abc": abc, "mf_9d": mf_9d}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== Tier A/B/C & 9D MF Regression Check ({time.time() - t0:.1f}s) ===")
    for m in ("prism_v3", "prism_v4"):
        ov = abc["summary"][m]
        print(
            f"  {m:10s}: AULC={ov['composite_aulc']:.3f} FinReg={ov['composite_final_regret']:.3f} Feas={ov['feasible_rate']:.2f} ms={ov['suggest_ms']:.1f}  A={ov['aulc_A']:.3f} B={ov['aulc_B']:.3f} C={ov['aulc_C']:.3f}"
        )
    for md in ("adamw", "hybrid_muon"):
        print(f"  [9D MF {md}]")
        for lbl in ("v3_mf", "v4_mf"):
            vs = np.array([r["best_full"] for r in mf_9d[md][lbl]], dtype=np.float64)
            print(
                f"    {lbl:6s}: {np.mean(vs):.4f} ± {np.std(vs):.4f} (med {np.median(vs):.4f}, n_cfg={np.mean([r['n_configs'] for r in mf_9d[md][lbl]]):.1f}, n_full={np.mean([r['n_full'] for r in mf_9d[md][lbl]]):.1f})"
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="Run Phase 1.4 signal probe")
    parser.add_argument("--ablate-fixed", action="store_true")
    parser.add_argument("--ablate-mf", action="store_true")
    parser.add_argument("--ablate-mf-factors", action="store_true")
    parser.add_argument("--ablate-transfer", action="store_true")
    parser.add_argument("--confirm-v4", action="store_true")
    parser.add_argument("--regress-abc", action="store_true")
    parser.add_argument("--only", type=str, default="", help="Comma-separated subset of method names")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--n-probe", type=int, default=48)
    parser.add_argument("--mf-mode", type=str, default="hybrid_12d")
    parser.add_argument("--out", type=str, default="v4_out.json")
    args = parser.parse_args()
    only = [x.strip() for x in args.only.split(",") if x.strip()] or None
    if args.probe:
        run_signal_probe(args.out, n_configs=args.n_probe)
    elif args.ablate_fixed:
        run_ablate_fixed(args.out, seeds=args.seeds, only_methods=only)
    elif args.ablate_mf:
        run_ablate_mf(args.out, seeds=args.seeds, mode=args.mf_mode, only_methods=only)
    elif args.ablate_mf_factors:
        run_ablate_mf_factors(args.out, seeds=args.seeds, mode=args.mf_mode, only_methods=only)
    elif args.ablate_transfer:
        run_ablate_transfer(args.out, seeds=args.seeds)
    elif args.confirm_v4:
        run_confirm_v4(args.out, seeds=args.seeds)
    elif args.regress_abc:
        run_regress_abc(args.out, mf_seeds=args.seeds)


if __name__ == "__main__":
    main()
