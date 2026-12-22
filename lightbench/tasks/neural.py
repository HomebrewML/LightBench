"""Batched neural network capability tasks: depth, sequence memory, generalization, plasticity."""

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
        summary="Batched pure-PyTorch GRU solving selective 2-spot XOR over length 4 to 20.",
        tags=frozenset({"non_convex", "stochastic", "neural", "matrix", "sequence"}),
        default_steps=1024,
        cost_hint=5.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"T={round(4.0 + 16.0 * d)}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.length = round(4.0 + 16.0 * difficulty)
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


@register
class ModularGeneralization(Task):
    meta = TaskMeta(
        name="modular_generalization",
        family="neural",
        summary="Modular addition (a+b mod 47) generalization with shrinking disjoint training split.",
        tags=frozenset({"non_convex", "stochastic", "neural", "matrix", "generalization"}),
        default_steps=2048,
        cost_hint=3.5,
        stagnation_pruning=False,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"train={100.0 * (0.85 - 0.50 * d):.0f}%"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.p = 47
        self.train_frac = 0.85 - 0.50 * difficulty
        gen = make_cpu_generator(seed, salt=62)
        perm = torch.randperm(self.p * self.p, generator=gen)
        self.n_train = max(64, round(self.p * self.p * self.train_frac))

        def _split(idx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            a, b = idx // self.p, idx % self.p
            return a.to(device), b.to(device), ((a + b) % self.p).to(device)

        self.train_a, self.train_b, self.train_y = _split(perm[: self.n_train])
        self.val_a, self.val_b, self.val_y = _split(perm[self.n_train :])
        emb_dim, hid = 16, 64
        emb = torch.randn(self.p, emb_dim, generator=gen, dtype=torch.float64) * 0.5
        w1 = torch.randn(2 * emb_dim, hid, generator=gen, dtype=torch.float64) * math.sqrt(2.0 / (2 * emb_dim))
        b1 = torch.zeros(hid, dtype=torch.float64)
        w2 = torch.randn(hid, self.p, generator=gen, dtype=torch.float64) * (1.0 / math.sqrt(hid))
        b2 = torch.zeros(self.p, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (emb, w1, b1, w2, b2), target_metric=0.05)

    def _forward(self, stacked: tuple[Tensor, ...], a: Tensor, b: Tensor) -> Tensor:
        emb, w1, b1, w2, b2 = stacked
        h = F.relu(torch.bmm(torch.cat([emb[:, a, :], emb[:, b, :]], dim=-1), w1) + b1.unsqueeze(1))
        return torch.bmm(h, w2) + b2.unsqueeze(1)

    def sample_batch(self, step: int, gen: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
        if self.n_train <= 256:
            return self.train_a, self.train_b, self.train_y
        idx = torch.randint(0, self.n_train, (256,), generator=gen, device="cpu").to(self.device)
        return self.train_a[idx], self.train_b[idx], self.train_y[idx]

    def loss_batch(
        self, stacked: tuple[Tensor, ...], batch: tuple[Tensor, Tensor, Tensor], step: int, state: TaskState
    ) -> Tensor:
        a, b, y = batch
        logits = self._forward(stacked, a, b)
        bsz, n_s, n_c = logits.shape
        tgt = y.unsqueeze(0).expand(bsz, n_s)
        return (
            F.cross_entropy(logits.reshape(bsz * n_s, n_c), tgt.reshape(bsz * n_s), reduction="none")
            .view(bsz, n_s)
            .mean(dim=-1)
        )

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return (
            (self._forward(stacked, self.val_a, self.val_b).argmax(dim=-1) != self.val_y.unsqueeze(0))
            .float()
            .mean(dim=-1)
        )


@register
class ContinualPlasticity(Task):
    meta = TaskMeta(
        name="continual_plasticity",
        family="neural",
        summary="2-layer ReLU MLP adapting across 2 to 8 sequential orthogonal teacher tasks.",
        tags=frozenset({"non_convex", "non_stationary", "neural", "matrix", "plasticity"}),
        default_steps=2048,
        cost_hint=3.5,
        stagnation_pruning=False,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"phases={round(2.0 + 6.0 * d)}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.phases = round(2.0 + 6.0 * difficulty)
        self.in_dim, self.hid_dim, self.batch_size = 16, 48, 64
        self.phase_len = max(1, self.meta.default_steps // self.phases)
        gen = make_cpu_generator(seed, salt=63)
        w1 = torch.randn(self.in_dim, self.hid_dim, generator=gen, dtype=torch.float64) * math.sqrt(2.0 / self.in_dim)
        b1 = torch.zeros(self.hid_dim, dtype=torch.float64)
        w2 = torch.randn(self.hid_dim, self.in_dim, generator=gen, dtype=torch.float64) * (
            1.0 / math.sqrt(self.hid_dim)
        )
        b2 = torch.zeros(self.in_dim, dtype=torch.float64)
        self.teachers = tuple(
            torch.linalg.qr(torch.randn(self.in_dim, self.in_dim, generator=gen, dtype=torch.float64))[0].to(
                device=device, dtype=dtype
            )
            for _ in range(self.phases)
        )
        self.x_val = torch.randn(256, self.in_dim, generator=gen, dtype=torch.float64).to(device=device, dtype=dtype)
        self.y_vals = tuple(torch.tanh(self.x_val @ q) for q in self.teachers)
        super().__init__(difficulty, device, dtype, seed, (w1, b1, w2, b2), target_metric=0.05)

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        return TaskState(shared={"phase_len": max(1, (steps or self.meta.default_steps) // self.phases)})

    def _phase(self, step: int, state: TaskState) -> int:
        return min(step // state.shared.get("phase_len", self.phase_len), self.phases - 1)

    def _forward(self, stacked: tuple[Tensor, ...], x: Tensor) -> Tensor:
        w1, b1, w2, b2 = stacked
        xb = x.unsqueeze(0).expand(w1.shape[0], -1, -1)
        return torch.bmm(F.relu(torch.bmm(xb, w1) + b1.unsqueeze(1)), w2) + b2.unsqueeze(1)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        return torch.randn(self.batch_size, self.in_dim, generator=gen, dtype=torch.float32).to(
            device=self.device, dtype=self.dtype
        )

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        y = torch.tanh(batch @ self.teachers[self._phase(step, state)])
        return (self._forward(stacked, batch) - y.unsqueeze(0)).square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        phase = self._phase(step, state)
        mse = (self._forward(stacked, self.x_val) - self.y_vals[phase].unsqueeze(0)).square().mean(dim=(-1, -2))
        return mse + float(self.phases - 1 - phase)
