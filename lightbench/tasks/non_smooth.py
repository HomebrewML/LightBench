"""Non-smooth, row-sparse, and quantized-gradient optimization tasks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.types import TaskMeta


def _rms(x: Tensor) -> Tensor:
    return x.flatten(1).square().mean(dim=-1).sqrt()


@register
class SharpConstraint(Task):
    meta = TaskMeta(
        name="sharp_constraint",
        family="non_smooth",
        summary="Rotated 16x16 matrix exact ReLU penalty constraint min (Z-1)^2 + λ·relu(Z) with sharp kink.",
        tags=frozenset({"convex", "deterministic", "non_smooth", "matrix"}),
        default_steps=1536,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"λ={2.0 + 10.0 ** (0.5 + 3.5 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.lam = 2.0 + 10.0 ** (0.5 + 3.5 * difficulty)
        gen = make_cpu_generator(seed, salt=30)
        ql, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        qr, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        self.ql = ql.to(device=device, dtype=dtype)
        self.qr = qr.to(device=device, dtype=dtype)
        z0 = -(0.5 + 1.5 * torch.rand(self.dim, self.dim, generator=gen, dtype=torch.float64))
        w0 = ql @ z0 @ qr.T
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=2e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        z = torch.einsum("ij,bjk,kl->bil", self.ql.T, stacked[0], self.qr)
        return ((z - 1.0).square() + self.lam * F.relu(z)).mean(dim=(-1, -2)) - 1.0

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class SparseUpdates(Task):
    meta = TaskMeta(
        name="sparse_updates",
        family="non_smooth",
        summary="Anisotropic Zipf-skewed row-sparse 64x8 embedding quadratic (κ=1..100).",
        tags=frozenset({"convex", "stochastic", "sparse", "matrix"}),
        default_steps=2048,
        cost_hint=0.8,
        stochastic=True,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        p_base = 2.0 ** (-1.0 - 4.0 * d)
        return f"p_base={p_base:.3f},κ=1e{2.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.rows, self.cols = 64, 8
        p_base = 2.0 ** (-1.0 - 4.0 * difficulty)
        row_probs = p_base * (torch.arange(1, self.rows + 1, dtype=torch.float64) ** (-0.5 * difficulty))
        self.row_probs = row_probs.to(device=device, dtype=torch.float32)
        self.p_mean = float(row_probs.mean().item())
        self.col_curv = (10.0 ** torch.linspace(0.0, -2.0 * difficulty, self.cols, dtype=torch.float64)).to(
            device=device, dtype=dtype
        )
        w0 = torch.randn(self.rows, self.cols, generator=make_cpu_generator(seed, salt=31), dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        draws = torch.rand(self.rows, generator=gen, dtype=torch.float32).to(device=self.device)
        row_mask = (draws < self.row_probs).to(dtype=self.dtype)
        return row_mask.unsqueeze(-1)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        return ((stacked[0] * batch.unsqueeze(0)).square() * self.col_curv).mean(dim=(-1, -2)) / self.p_mean

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class QuantizedGrad(Task):
    meta = TaskMeta(
        name="quantized_grad",
        family="non_smooth",
        summary="Rotated ill-conditioned 16x16 matrix quadratic with b-bit uniformly quantized gradients (10-bit to 2-bit).",
        tags=frozenset({"convex", "non_smooth", "matrix"}),
        default_steps=1536,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"bits={10.0 - 8.0 * d:.1f},κ=1e{1.0 + 3.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.bits = 10.0 - 8.0 * difficulty
        self.levels = max(2, round(2.0 ** (self.bits - 1.0)))
        gen = make_cpu_generator(seed, salt=42)
        ql, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        qr, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        self.ql = ql.to(device=device, dtype=dtype)
        self.qr = qr.to(device=device, dtype=dtype)
        w0 = torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        c = 10.0 ** torch.linspace(-1.0 - 3.0 * difficulty, 0.0, self.dim * self.dim, dtype=torch.float64)
        self.c = c.view(self.dim, self.dim).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.02)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        w = stacked[0]
        with torch.no_grad():
            z = torch.einsum("ij,bjk,kl->bil", self.ql.T, w.detach(), self.qr)
            gz = (2.0 / float(self.dim * self.dim)) * self.c.unsqueeze(0) * z
            g = torch.einsum("ij,bjk,kl->bil", self.ql, gz, self.qr.T)
            absmax = g.flatten(1).abs().amax(dim=-1).clamp_min(1e-12).view(-1, 1, 1)
            g_q = ((g / absmax) * float(self.levels)).round() / float(self.levels) * absmax
        return (w * g_q).sum(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])
