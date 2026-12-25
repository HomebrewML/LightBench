"""Shifted non-smooth, row-sparse, and quantized-gradient optimization tasks."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.tasks._utils import nonzero_optimum, rms
from lightbench.types import TaskMeta


@register
class SharpConstraint(Task):
    meta = TaskMeta(
        name="sharp_constraint",
        family="non_smooth",
        summary="Shifted rotated 16x16 matrix exact ReLU penalty constraint with sharp kink and coupled anisotropy.",
        tags=frozenset({"convex", "deterministic", "non_smooth", "matrix"}),
        default_steps=1536,
        cost_hint=0.7,
        max_d=4.0,
    )

    @classmethod
    def _lam_kexp(cls, d: float) -> tuple[float, float]:
        lam = 2.0 + (10.0 ** (0.5 + 3.5 * d) if d <= 1.0 else 10.0 ** (4.0 + 1.5 * math.tanh(d - 1.0)))
        return lam, 1.0 + 2.5 * d

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        lam, kexp = cls._lam_kexp(d)
        return f"λ={lam:.1e},κ=1e{kexp:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.lam, kexp = self._lam_kexp(difficulty)
        gen = make_cpu_generator(seed, salt=30)
        ql, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        qr, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        self.ql = ql.to(device=device, dtype=dtype)
        self.qr = qr.to(device=device, dtype=dtype)
        w_star = nonzero_optimum((self.dim, self.dim), gen)
        self.w_star = w_star.to(device=device, dtype=dtype)
        c = torch.logspace(0.0, -kexp, self.dim * self.dim, dtype=torch.float64).view(self.dim, self.dim)
        self.c = c.to(device=device, dtype=dtype)
        self.c_mean = float(c.mean().item())
        z0 = -(0.5 + 1.5 * torch.rand(self.dim, self.dim, generator=gen, dtype=torch.float64))
        w0 = w_star + ql @ z0 @ qr.T
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=2e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        diff = stacked[0] - self.w_star.unsqueeze(0)
        z = torch.einsum("ij,bjk,kl->bil", self.ql.T, diff, self.qr)
        return (self.c * (z - 1.0).square() + self.lam * F.relu(z)).mean(dim=(-1, -2)) - self.c_mean

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))


@register
class SparseUpdates(Task):
    meta = TaskMeta(
        name="sparse_updates",
        family="non_smooth",
        summary="Shifted anisotropic Zipf-skewed row-sparse 64x8 embedding quadratic (κ=1..3.2e4).",
        tags=frozenset({"convex", "stochastic", "sparse", "matrix"}),
        default_steps=2048,
        cost_hint=0.8,
        stochastic=True,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        p_base = 2.0 ** (-1.0 - 4.5 * d)
        return f"p_base={p_base:.3f},κ=1e{4.5 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.rows, self.cols = 64, 8
        gen = make_cpu_generator(seed, salt=31)
        p_base = 2.0 ** (-1.0 - 4.5 * difficulty)
        row_probs = p_base * (torch.arange(1, self.rows + 1, dtype=torch.float64) ** (-0.6 * difficulty))
        self.row_probs = row_probs.to(device=device, dtype=torch.float32)
        self.p_mean = max(float(row_probs.mean().item()), 1e-12)
        self.col_curv = (10.0 ** torch.linspace(0.0, -4.5 * difficulty, self.cols, dtype=torch.float64)).to(
            device=device, dtype=dtype
        )
        w_star = nonzero_optimum((self.rows, self.cols), gen)
        self.w_star = w_star.to(device=device, dtype=dtype)
        w0 = w_star + torch.randn(self.rows, self.cols, generator=gen, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        draws = torch.rand(self.rows, generator=gen, dtype=torch.float32).to(device=self.device)
        row_mask = (draws < self.row_probs).to(dtype=self.dtype)
        return row_mask.unsqueeze(-1)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        diff = stacked[0] - self.w_star.unsqueeze(0)
        return ((diff * batch.unsqueeze(0)).square() * self.col_curv).mean(dim=(-1, -2)) / self.p_mean

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))


@register
class QuantizedGrad(Task):
    meta = TaskMeta(
        name="quantized_grad",
        family="non_smooth",
        summary="Shifted rotated ill-conditioned 16x16 matrix quadratic (κ=1e1..3.2e6) with b-bit uniformly quantized gradients (10-bit to 1-bit).",
        tags=frozenset({"convex", "non_smooth", "matrix"}),
        default_steps=1536,
        cost_hint=0.7,
        max_d=5.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"bits={max(1.0, 10.0 - 9.0 * d):.1f},κ=1e{1.0 + 5.5 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.bits = max(1.0, 10.0 - 9.0 * difficulty)
        self.levels = max(1, round(2.0 ** (self.bits - 1.0)))
        gen = make_cpu_generator(seed, salt=42)
        ql, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        qr, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        self.ql = ql.to(device=device, dtype=dtype)
        self.qr = qr.to(device=device, dtype=dtype)
        w_star = nonzero_optimum((self.dim, self.dim), gen)
        self.w_star = w_star.to(device=device, dtype=dtype)
        w0 = w_star + torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        c = 10.0 ** torch.linspace(-1.0 - 5.5 * difficulty, 0.0, self.dim * self.dim, dtype=torch.float64)
        self.c = c.view(self.dim, self.dim).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.02)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        w = stacked[0]
        with torch.no_grad():
            diff = w.detach() - self.w_star.unsqueeze(0)
            z = torch.einsum("ij,bjk,kl->bil", self.ql.T, diff, self.qr)
            gz = (2.0 / float(self.dim * self.dim)) * self.c.unsqueeze(0) * z
            g = torch.einsum("ij,bjk,kl->bil", self.ql, gz, self.qr.T)
            absmax = g.flatten(1).abs().amax(dim=-1).clamp_min(1e-12).view(-1, 1, 1)
            g_q = ((g / absmax) * float(self.levels)).round() / float(self.levels) * absmax
        return (w * g_q).sum(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))
