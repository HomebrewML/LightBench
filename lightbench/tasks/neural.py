"""Batched neural network capability tasks: depth, GRU memory, attention recall, plasticity, Transformer induction, Zipf scale."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.types import TaskMeta


@register
class DeepChain(Task):
    meta = TaskMeta(
        name="deep_chain",
        family="neural",
        summary="Deep linear matrix factorization chain (2 to 14 layers) fitting an orthogonal teacher.",
        tags=frozenset({"non_convex", "stochastic", "neural", "matrix"}),
        default_steps=1536,
        cost_hint=3.0,
        stochastic=True,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"depth={round(2.0 + 12.0 * d)}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.depth = round(2.0 + 12.0 * difficulty)
        self.dim, self.batch_size = 32, 64
        gen = make_cpu_generator(seed, salt=60)
        std = 1.0 / math.sqrt(self.dim)
        weights = tuple(
            torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64) * std for _ in range(self.depth)
        )
        w_teacher, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        self.w_teacher_cpu = w_teacher.to(dtype=torch.float32)
        x_val = torch.randn(256, self.dim, generator=gen, dtype=torch.float64)
        self.x_val = x_val.to(device=device, dtype=dtype)
        self.y_val = (x_val @ w_teacher).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, weights, target_metric=0.05)

    def _forward(self, stacked: tuple[Tensor, ...], x: Tensor) -> Tensor:
        h = x.unsqueeze(0).expand(stacked[0].shape[0], -1, -1)
        for w in stacked:
            h = torch.bmm(h, w)
        return h

    def sample_batch(self, step: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        x = torch.randn(self.batch_size, self.dim, generator=gen, dtype=torch.float32)
        return x.to(device=self.device, dtype=self.dtype), (x @ self.w_teacher_cpu).to(
            device=self.device, dtype=self.dtype
        )

    def loss_batch(
        self, stacked: tuple[Tensor, ...], batch: tuple[Tensor, Tensor], step: int, state: TaskState
    ) -> Tensor:
        return (self._forward(stacked, batch[0]) - batch[1].unsqueeze(0)).square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return (self._forward(stacked, self.x_val) - self.y_val.unsqueeze(0)).square().mean(dim=(-1, -2))


def _sample_xor_spot(
    n: int, length: int, gen: torch.Generator, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor]:
    bits = torch.randint(0, 2, (n, length), generator=gen, dtype=torch.int64)
    markers = torch.zeros((n, length), dtype=torch.int64)
    rows = torch.arange(n)
    pos1 = torch.randint(0, length, (n,), generator=gen)
    pos2 = (pos1 + torch.randint(1, length, (n,), generator=gen)) % length
    markers[rows, pos1] = 1
    markers[rows, pos2] = 1
    target = (bits[rows, pos1] ^ bits[rows, pos2]).to(device=device, dtype=dtype)
    feats = torch.stack([bits.to(torch.float32) * 2.0 - 1.0, markers.to(torch.float32)], dim=-1)
    return feats.transpose(0, 1).to(device=device, dtype=dtype), target


@register
class XorMemory(Task):
    meta = TaskMeta(
        name="xor_memory",
        family="neural",
        summary="Batched pure-PyTorch GRU solving selective 2-spot XOR over length 4 to 64 (exponential).",
        tags=frozenset({"non_convex", "stochastic", "neural", "matrix", "sequence"}),
        default_steps=1024,
        cost_hint=5.0,
        stochastic=True,
        max_d=1.5,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"T={round(4.0 * (2.0 ** (4.0 * d)))}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.length = round(4.0 * (2.0 ** (4.0 * difficulty)))
        self.hidden, self.batch_size = 16, 32
        gen = make_cpu_generator(seed, salt=61)
        scale_in, scale_hh = 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(self.hidden)
        w_ih = (torch.rand(2, 3 * self.hidden, generator=gen, dtype=torch.float64) * 2.0 - 1.0) * scale_in
        w_hh = (torch.rand(self.hidden, 3 * self.hidden, generator=gen, dtype=torch.float64) * 2.0 - 1.0) * scale_hh
        b_ih = torch.zeros(3 * self.hidden, dtype=torch.float64)
        w_out = torch.randn(self.hidden, 1, generator=gen, dtype=torch.float64) * scale_hh
        b_out = torch.zeros(1, dtype=torch.float64)
        self.x_val, self.y_val = _sample_xor_spot(128, self.length, gen, device, dtype)
        super().__init__(difficulty, device, dtype, seed, (w_ih, w_hh, b_ih, w_out, b_out), target_metric=0.05)

    def _forward(self, stacked: tuple[Tensor, ...], x: Tensor) -> Tensor:
        w_ih, w_hh, b_h, w_out, b_out = stacked
        x_proj = torch.einsum("tnf,bfk->tbnk", x, w_ih)
        b_row = b_h.unsqueeze(1)
        h = torch.zeros((w_ih.shape[0], x.shape[1], self.hidden), device=x.device, dtype=x.dtype)
        for t in range(x.shape[0]):
            i_r, i_z, i_n = (x_proj[t] + b_row).split(self.hidden, dim=-1)
            h_r, h_z, h_n = torch.bmm(h, w_hh).split(self.hidden, dim=-1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            h = (1.0 - z) * torch.tanh(i_n + r * h_n) + z * h
        return torch.bmm(h, w_out).squeeze(-1) + b_out

    def sample_batch(self, step: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        return _sample_xor_spot(self.batch_size, self.length, gen, self.device, self.dtype)

    def loss_batch(
        self, stacked: tuple[Tensor, ...], batch: tuple[Tensor, Tensor], step: int, state: TaskState
    ) -> Tensor:
        logits = self._forward(stacked, batch[0])
        return F.binary_cross_entropy_with_logits(
            logits, batch[1].unsqueeze(0).expand_as(logits), reduction="none"
        ).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        logits = self._forward(stacked, self.x_val)
        return F.binary_cross_entropy_with_logits(
            logits, self.y_val.unsqueeze(0).expand_as(logits), reduction="none"
        ).mean(dim=-1)


def _sample_assoc_recall(
    n: int,
    k_pairs: int,
    dim: int,
    key_transform: Tensor,
    gen: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    raw_keys = F.normalize(torch.randn((n, k_pairs, dim), generator=gen, dtype=torch.float32), dim=-1)
    keys = raw_keys @ key_transform
    vals = F.normalize(torch.randn((n, k_pairs, dim), generator=gen, dtype=torch.float32), dim=-1) * math.sqrt(dim)
    idx = torch.randint(0, k_pairs, (n,), generator=gen)
    rows = torch.arange(n)
    q_key = keys[rows, idx]
    target = vals[rows, idx]
    kv = torch.cat([keys, vals], dim=-1)
    q_tok = torch.cat([q_key, torch.zeros_like(q_key)], dim=-1)
    return (
        kv.to(device=device, dtype=dtype),
        q_tok.to(device=device, dtype=dtype),
        target.to(device=device, dtype=dtype),
    )


@register
class AttentionRecall(Task):
    meta = TaskMeta(
        name="attention_recall",
        family="neural",
        summary="Batched 1-layer RMSNorm+Attention associative recall (K=4 to 64 pairs, rotated key anisotropy κ=1..1000).",
        tags=frozenset({"non_convex", "stochastic", "neural", "matrix", "attention"}),
        default_steps=1024,
        cost_hint=2.5,
        stochastic=True,
        max_d=1.5,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"K={round(4.0 * (2.0 ** (4.0 * d)))},κ=1e{3.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.k_pairs = round(4.0 * (2.0 ** (4.0 * difficulty)))
        self.dim, self.batch_size = 16, 32
        self.in_dim = 2 * self.dim
        self.inv_sqrt_d = 1.0 / math.sqrt(self.dim)
        gen = make_cpu_generator(seed, salt=64)
        q_key, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        key_eigs = torch.logspace(0.0, -3.0 * difficulty, self.dim, dtype=torch.float64)
        self.key_transform = (q_key @ torch.diag(key_eigs) @ q_key.T).to(dtype=torch.float32)
        s_in = 1.0 / math.sqrt(self.in_dim)
        s_d = 1.0 / math.sqrt(self.dim)
        w_q = torch.randn(self.in_dim, self.dim, generator=gen, dtype=torch.float64) * s_in
        w_k = torch.randn(self.in_dim, self.dim, generator=gen, dtype=torch.float64) * s_in
        w_v = torch.randn(self.in_dim, self.dim, generator=gen, dtype=torch.float64) * s_in
        w_o = torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64) * s_d
        ln_w = torch.ones(self.in_dim, dtype=torch.float64)
        self.kv_val, self.q_val, self.y_val = _sample_assoc_recall(
            128, self.k_pairs, self.dim, self.key_transform, gen, device, dtype
        )
        super().__init__(difficulty, device, dtype, seed, (w_q, w_k, w_v, w_o, ln_w), target_metric=0.05)

    def _rmsnorm(self, x: Tensor, gain: Tensor) -> Tensor:
        eps = 1e-3 if x.dtype == torch.float16 else 1e-5
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gain

    def _forward(self, stacked: tuple[Tensor, ...], kv: Tensor, q_tok: Tensor) -> Tensor:
        w_q, w_k, w_v, w_o, ln_w = stacked
        bsz = w_q.shape[0]
        kv_n = self._rmsnorm(kv.unsqueeze(0).expand(bsz, -1, -1, -1), ln_w.view(bsz, 1, 1, -1))
        q_n = self._rmsnorm(q_tok.unsqueeze(0).expand(bsz, -1, -1), ln_w.unsqueeze(1))
        q = torch.bmm(q_n, w_q)  # (B, N, D)
        k = torch.einsum("bnkf,bfd->bnkd", kv_n, w_k)
        v = torch.einsum("bnkf,bfd->bnkd", kv_n, w_v)
        scores = torch.einsum("bnd,bnkd->bnk", q, k) * self.inv_sqrt_d
        attn = F.softmax(scores, dim=-1)
        ctx = torch.einsum("bnk,bnkd->bnd", attn, v)
        return torch.bmm(ctx, w_o)

    def sample_batch(self, step: int, gen: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        return _sample_assoc_recall(
            self.batch_size, self.k_pairs, self.dim, self.key_transform, gen, self.device, self.dtype
        )

    def loss_batch(
        self, stacked: tuple[Tensor, ...], batch: tuple[Tensor, Tensor, Tensor], step: int, state: TaskState
    ) -> Tensor:
        pred = self._forward(stacked, batch[0], batch[1])
        return (pred - batch[2].unsqueeze(0)).square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        pred = self._forward(stacked, self.kv_val, self.q_val)
        return (pred - self.y_val.unsqueeze(0)).square().mean(dim=(-1, -2))


@register
class ContinualPlasticity(Task):
    meta = TaskMeta(
        name="continual_plasticity",
        family="neural",
        summary="3-layer ReLU MLP adapting across 2 to 16 sequential realizable ReLU teacher tasks.",
        tags=frozenset({"non_convex", "non_stationary", "neural", "matrix", "plasticity"}),
        default_steps=1024,
        cost_hint=3.0,
        stagnation_pruning=False,
        stochastic=True,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"phases={round(2.0 + 14.0 * d)}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.phases = round(2.0 + 14.0 * difficulty)
        self.in_dim, self.hid_dim, self.t_hid, self.batch_size = 16, 32, 12, 64
        self.phase_len = max(1, self.meta.default_steps // self.phases)
        gen = make_cpu_generator(seed, salt=63)
        w1 = torch.randn(self.in_dim, self.hid_dim, generator=gen, dtype=torch.float64) * math.sqrt(2.0 / self.in_dim)
        b1 = torch.zeros(self.hid_dim, dtype=torch.float64)
        w2 = torch.randn(self.hid_dim, self.hid_dim, generator=gen, dtype=torch.float64) * math.sqrt(2.0 / self.hid_dim)
        b2 = torch.zeros(self.hid_dim, dtype=torch.float64)
        w3 = torch.randn(self.hid_dim, self.in_dim, generator=gen, dtype=torch.float64) * (
            1.0 / math.sqrt(self.hid_dim)
        )
        b3 = torch.zeros(self.in_dim, dtype=torch.float64)
        x_val = torch.randn(256, self.in_dim, generator=gen, dtype=torch.float64)
        teachers: list[tuple[Tensor, Tensor, Tensor]] = []
        y_vals: list[Tensor] = []
        for _ in range(self.phases):
            t1 = torch.randn(self.in_dim, self.t_hid, generator=gen, dtype=torch.float64) * math.sqrt(2.0 / self.in_dim)
            tb1 = torch.randn(self.t_hid, generator=gen, dtype=torch.float64) * 0.5
            t2 = torch.randn(self.t_hid, self.in_dim, generator=gen, dtype=torch.float64) * (
                1.0 / math.sqrt(self.t_hid)
            )
            y0 = F.relu(x_val @ t1 + tb1) @ t2
            rms = max(float(y0.square().mean().sqrt().item()), 1e-6)
            t2 = t2 / rms
            teachers.append(
                (
                    t1.to(device=device, dtype=dtype),
                    tb1.to(device=device, dtype=dtype),
                    t2.to(device=device, dtype=dtype),
                )
            )
            y_vals.append((y0 / rms).to(device=device, dtype=dtype))
        self.teachers = tuple(teachers)
        self.x_val = x_val.to(device=device, dtype=dtype)
        self.y_vals = tuple(y_vals)
        super().__init__(difficulty, device, dtype, seed, (w1, b1, w2, b2, w3, b3), target_metric=0.06)

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        return TaskState(shared={"phase_len": max(1, (steps or self.meta.default_steps) // self.phases)})

    def _phase(self, step: int, state: TaskState) -> int:
        return min(step // state.shared.get("phase_len", self.phase_len), self.phases - 1)

    def _forward(self, stacked: tuple[Tensor, ...], x: Tensor) -> Tensor:
        w1, b1, w2, b2, w3, b3 = stacked
        xb = x.unsqueeze(0).expand(w1.shape[0], -1, -1)
        h = F.relu(torch.bmm(xb, w1) + b1.unsqueeze(1))
        h = F.relu(torch.bmm(h, w2) + b2.unsqueeze(1))
        return torch.bmm(h, w3) + b3.unsqueeze(1)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        return torch.randn(self.batch_size, self.in_dim, generator=gen, dtype=torch.float32).to(
            device=self.device, dtype=self.dtype
        )

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        t1, tb1, t2 = self.teachers[self._phase(step, state)]
        y = F.relu(batch @ t1 + tb1) @ t2
        return (self._forward(stacked, batch) - y.unsqueeze(0)).square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        phase = self._phase(step, state)
        mse = (self._forward(stacked, self.x_val) - self.y_vals[phase].unsqueeze(0)).square().mean(dim=(-1, -2))
        return mse + float(self.phases - 1 - phase)


def _sample_fixed_q_induction(
    n: int, k_pairs: int, q_num: int, vocab: int, gen: torch.Generator, device: torch.device
) -> tuple[Tensor, Tensor]:
    keys = torch.rand(n, vocab, generator=gen).argsort(dim=-1)[:, :k_pairs]
    vals = vocab + torch.randint(0, vocab, (n, k_pairs), generator=gen)
    q_sel = torch.rand(n, k_pairs, generator=gen).argsort(dim=-1)[:, :q_num]
    q_keys = keys.gather(1, q_sel)
    q_vals = vals.gather(1, q_sel)
    prefix = torch.stack([keys, vals], dim=-1).reshape(n, 2 * k_pairs)
    qblock = torch.stack([q_keys, q_vals], dim=-1).reshape(n, 2 * q_num)[:, :-1]
    seq = torch.cat([prefix, qblock], dim=1)
    return seq.to(device=device), (q_vals - vocab).to(device=device)


@register
class TransformerInduction(Task):
    meta = TaskMeta(
        name="transformer_induction",
        family="neural",
        summary="2-layer Pre-Norm Causal Transformer (RMSNorm+MHA+SwiGLU) solving fixed-query induction (K=2..12+, dynamic vocab).",
        tags=frozenset({"non_convex", "stochastic", "neural", "matrix", "attention", "transformer"}),
        default_steps=1024,
        cost_hint=3.5,
        stochastic=True,
        max_d=1.5,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        k = round(2.0 + 10.0 * d)
        return f"K={k},V={max(12, k + 2)},T={2 * k + 3}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.k_pairs = round(2.0 + 10.0 * difficulty)
        self.q_num = 2
        self.vocab = max(12, self.k_pairs + 2)
        self.seq_len = 2 * self.k_pairs + 2 * self.q_num - 1
        self.d_model, self.n_heads, self.d_ff = 24, 2, 32
        self.head_dim = self.d_model // self.n_heads
        self.inv_sqrt_hd = 1.0 / math.sqrt(self.head_dim)
        self.batch_size = 32
        gen = make_cpu_generator(seed, salt=66)

        sd = 1.0 / math.sqrt(self.d_model)
        sff = 1.0 / math.sqrt(self.d_ff)
        params: list[Tensor] = [
            torch.randn(2 * self.vocab, self.d_model, generator=gen, dtype=torch.float64) * 0.2,
            torch.randn(self.seq_len, self.d_model, generator=gen, dtype=torch.float64) * 0.2,
        ]
        for _ in range(2):
            params.extend(
                [
                    torch.ones(self.d_model, dtype=torch.float64),
                    torch.randn(self.d_model, 3 * self.d_model, generator=gen, dtype=torch.float64) * sd,
                    torch.randn(self.d_model, self.d_model, generator=gen, dtype=torch.float64) * (sd / math.sqrt(2.0)),
                    torch.ones(self.d_model, dtype=torch.float64),
                    torch.randn(self.d_model, 2 * self.d_ff, generator=gen, dtype=torch.float64) * sd,
                    torch.randn(self.d_ff, self.d_model, generator=gen, dtype=torch.float64) * (sff / math.sqrt(2.0)),
                ]
            )
        params.extend(
            [
                torch.ones(self.d_model, dtype=torch.float64),
                torch.randn(self.d_model, self.vocab, generator=gen, dtype=torch.float64) * sd,
            ]
        )
        self.causal_mask = torch.triu(
            torch.ones(self.seq_len, self.seq_len, device=device, dtype=torch.bool), diagonal=1
        )
        self.q_idx = torch.arange(2 * self.k_pairs, self.seq_len, 2, device=device, dtype=torch.long)
        self.x_val, self.y_val = _sample_fixed_q_induction(128, self.k_pairs, self.q_num, self.vocab, gen, device)
        super().__init__(difficulty, device, dtype, seed, tuple(params), target_metric=0.15)

    def _rmsnorm(self, x: Tensor, gain: Tensor) -> Tensor:
        eps = 1e-3 if x.dtype == torch.float16 else 1e-5
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gain.view(gain.shape[0], 1, 1, -1)

    def _forward_query_logits(self, stacked: tuple[Tensor, ...], tokens: Tensor) -> Tensor:
        tok_e, pos_e = stacked[0], stacked[1]
        bsz = tok_e.shape[0]
        n, t = tokens.shape
        x = tok_e[:, tokens, :] + pos_e.unsqueeze(1)
        idx = 2
        for _ in range(2):
            ln1, wqkv, wo, ln2, w12, w3 = stacked[idx : idx + 6]
            idx += 6
            h = self._rmsnorm(x, ln1)
            qkv = torch.einsum("bntd,bdk->bntk", h, wqkv).view(bsz, n, t, 3, self.n_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=3)
            scores = torch.einsum("bnthd,bnshd->bnhts", q, k) * self.inv_sqrt_hd
            scores = scores.masked_fill(self.causal_mask, -1e4 if x.dtype == torch.float16 else -1e9)
            attn = F.softmax(scores, dim=-1)
            ctx = torch.einsum("bnhts,bnshd->bnthd", attn, v).reshape(bsz, n, t, self.d_model)
            x = x + torch.einsum("bntd,bdk->bntk", ctx, wo)

            h2 = self._rmsnorm(x, ln2)
            gate, up = torch.einsum("bntd,bdk->bntk", h2, w12).chunk(2, dim=-1)
            x = x + torch.einsum("bntf,bfd->bntd", F.silu(gate) * up, w3)

        ln_f, lm_head = stacked[idx], stacked[idx + 1]
        qh = self._rmsnorm(x[:, :, self.q_idx, :], ln_f)
        return torch.einsum("bnkd,bdv->bnkv", qh, lm_head)

    def sample_batch(self, step: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        return _sample_fixed_q_induction(self.batch_size, self.k_pairs, self.q_num, self.vocab, gen, self.device)

    def loss_batch(
        self, stacked: tuple[Tensor, ...], batch: tuple[Tensor, Tensor], step: int, state: TaskState
    ) -> Tensor:
        logits = self._forward_query_logits(stacked, batch[0])
        bsz, n, k, v = logits.shape
        targets = batch[1].unsqueeze(0).expand(bsz, n, k)
        return (
            F.cross_entropy(logits.reshape(bsz * n * k, v), targets.reshape(bsz * n * k), reduction="none")
            .view(bsz, n * k)
            .mean(dim=-1)
        )

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        logits = self._forward_query_logits(stacked, self.x_val)
        bsz, n, k, v = logits.shape
        targets = self.y_val.unsqueeze(0).expand(bsz, n, k)
        return (
            F.cross_entropy(logits.reshape(bsz * n * k, v), targets.reshape(bsz * n * k), reduction="none")
            .view(bsz, n * k)
            .mean(dim=-1)
        )


@register
class ZipfTransformer(Task):
    meta = TaskMeta(
        name="zipf_transformer",
        family="neural",
        summary="Zipf-skewed embeddings (V=48, α=0..1.5) + Causal Attention+SwiGLU block evaluated uniformly across tail tokens.",
        tags=frozenset({"non_convex", "stochastic", "neural", "matrix", "attention", "transformer", "sparse", "scale"}),
        default_steps=1024,
        cost_hint=3.0,
        stochastic=True,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"α={1.5 * d:.2f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.vocab = 48
        self.alpha = 1.5 * difficulty
        self.seq_len = 8
        self.d_model, self.n_heads, self.d_ff = 24, 2, 32
        self.head_dim = self.d_model // self.n_heads
        self.inv_sqrt_hd = 1.0 / math.sqrt(self.head_dim)
        self.batch_size = 32
        self.n_classes = 12
        gen = make_cpu_generator(seed, salt=74)

        ranks = torch.arange(1, self.vocab + 1, dtype=torch.float64)
        probs = ranks.pow(-self.alpha)
        self.probs = (probs / probs.sum()).to(dtype=torch.float32)

        e_true = F.normalize(torch.randn(self.vocab, 12, generator=gen, dtype=torch.float64), dim=-1)
        w_cls = torch.randn(24, self.n_classes, generator=gen, dtype=torch.float64) * 1.5
        self.e_true = e_true.to(dtype=torch.float32)
        self.w_cls = w_cls.to(dtype=torch.float32)

        sd = 1.0 / math.sqrt(self.d_model)
        sff = 1.0 / math.sqrt(self.d_ff)
        params = (
            torch.randn(self.vocab, self.d_model, generator=gen, dtype=torch.float64) * 0.2,
            torch.randn(self.seq_len, self.d_model, generator=gen, dtype=torch.float64) * 0.2,
            torch.ones(self.d_model, dtype=torch.float64),
            torch.randn(self.d_model, 3 * self.d_model, generator=gen, dtype=torch.float64) * sd,
            torch.randn(self.d_model, self.d_model, generator=gen, dtype=torch.float64) * sd,
            torch.ones(self.d_model, dtype=torch.float64),
            torch.randn(self.d_model, 2 * self.d_ff, generator=gen, dtype=torch.float64) * sd,
            torch.randn(self.d_ff, self.d_model, generator=gen, dtype=torch.float64) * sff,
            torch.ones(self.d_model, dtype=torch.float64),
            torch.randn(self.d_model, self.n_classes, generator=gen, dtype=torch.float64) * sd,
        )
        self.causal_mask = torch.triu(
            torch.ones(self.seq_len, self.seq_len, device=device, dtype=torch.bool), diagonal=1
        )
        val_toks = torch.randint(0, self.vocab, (192, self.seq_len), generator=gen)
        val_toks[: self.vocab, -1] = torch.arange(self.vocab)
        val_toks[self.vocab : 2 * self.vocab, 0] = torch.arange(self.vocab)
        self.x_val = val_toks.to(device=device)
        self.y_val = self._label(val_toks).to(device=device)
        super().__init__(difficulty, device, dtype, seed, params, target_metric=0.45)

    def _label(self, toks: Tensor) -> Tensor:
        feat = torch.cat([self.e_true[toks[:, 0]], self.e_true[toks[:, -1]]], dim=-1)
        return (feat @ self.w_cls).argmax(dim=-1)

    def _rmsnorm(self, x: Tensor, gain: Tensor) -> Tensor:
        eps = 1e-3 if x.dtype == torch.float16 else 1e-5
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * gain.view(gain.shape[0], 1, 1, -1)

    def _forward_logits(self, stacked: tuple[Tensor, ...], tokens: Tensor) -> Tensor:
        tok_e, pos_e, ln1, wqkv, wo, ln2, w12, w3, ln_f, lm_head = stacked
        bsz = tok_e.shape[0]
        n, t = tokens.shape
        x = tok_e[:, tokens, :] + pos_e.unsqueeze(1)
        h = self._rmsnorm(x, ln1)
        qkv = torch.einsum("bntd,bdk->bntk", h, wqkv).view(bsz, n, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=3)
        scores = torch.einsum("bnthd,bnshd->bnhts", q, k) * self.inv_sqrt_hd
        scores = scores.masked_fill(self.causal_mask, -1e4 if x.dtype == torch.float16 else -1e9)
        ctx = torch.einsum("bnhts,bnshd->bnthd", F.softmax(scores, dim=-1), v).reshape(bsz, n, t, self.d_model)
        x = x + torch.einsum("bntd,bdk->bntk", ctx, wo)
        h2 = self._rmsnorm(x, ln2)
        gate, up = torch.einsum("bntd,bdk->bntk", h2, w12).chunk(2, dim=-1)
        x = x + torch.einsum("bntf,bfd->bntd", F.silu(gate) * up, w3)
        last = self._rmsnorm(x[:, :, -1:, :], ln_f).squeeze(2)
        return torch.bmm(last, lm_head)

    def sample_batch(self, step: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        toks = torch.multinomial(self.probs, self.batch_size * self.seq_len, replacement=True, generator=gen).view(
            self.batch_size, self.seq_len
        )
        return toks.to(device=self.device), self._label(toks).to(device=self.device)

    def loss_batch(
        self, stacked: tuple[Tensor, ...], batch: tuple[Tensor, Tensor], step: int, state: TaskState
    ) -> Tensor:
        logits = self._forward_logits(stacked, batch[0])
        bsz, n, c = logits.shape
        targets = batch[1].unsqueeze(0).expand(bsz, n)
        return (
            F.cross_entropy(logits.reshape(bsz * n, c), targets.reshape(bsz * n), reduction="none")
            .view(bsz, n)
            .mean(dim=-1)
        )

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        logits = self._forward_logits(stacked, self.x_val)
        bsz, n, c = logits.shape
        targets = self.y_val.unsqueeze(0).expand(bsz, n)
        return (
            F.cross_entropy(logits.reshape(bsz * n, c), targets.reshape(bsz * n), reduction="none")
            .view(bsz, n)
            .mean(dim=-1)
        )
