"""Non-smooth, sparse, and quantized-gradient optimization tasks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.types import TaskMeta


def _rms(x: Tensor) -> Tensor:
    return x.square().mean(dim=-1).sqrt()


@register
class SharpConstraint(Task):
    meta = TaskMeta(
        name="sharp_constraint",
        family="non_smooth",
        summary="Exact ReLU penalty constraint min (x-1)^2 + λ·relu(x) with sharp kink at x=0.",
        tags=frozenset({"convex", "deterministic", "non_smooth", "vector"}),
        default_steps=1536,
        cost_hint=0.6,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"λ={2.0 + 10.0 ** (0.5 + 3.5 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.lam = 2.0 + 10.0 ** (0.5 + 3.5 * difficulty)
        x0 = -(0.5 + 1.5 * torch.rand(128, generator=make_cpu_generator(seed, salt=30), dtype=torch.float64))
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        x = stacked[0]
        return ((x - 1.0).square() + self.lam * F.relu(x)).mean(dim=-1) - 1.0

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class SparseUpdates(Task):
    meta = TaskMeta(
        name="sparse_updates",
        family="non_smooth",
        summary="Quadratic where each coordinate receives a gradient with probability p; unmasked RMS.",
        tags=frozenset({"convex", "stochastic", "sparse", "vector"}),
        default_steps=2048,
        cost_hint=0.8,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"p={2.0 ** (-1.0 - 6.0 * d):.4f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.prob = 2.0 ** (-1.0 - 6.0 * difficulty)
        x0 = torch.randn(512, generator=make_cpu_generator(seed, salt=31), dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=0.05)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        return (torch.rand(512, generator=gen) < self.prob).to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        return (stacked[0] * batch).square().mean(dim=-1) / self.prob

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class QuantizedGrad(Task):
    meta = TaskMeta(
        name="quantized_grad",
        family="non_smooth",
        summary="Ill-conditioned quadratic with b-bit uniformly quantized gradients (12-bit to 2-bit, κ=1e1..1e5).",
        tags=frozenset({"convex", "non_smooth", "vector"}),
        default_steps=1536,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"bits={12.0 - 10.0 * d:.1f},κ=1e{1.0 + 4.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.bits = 12.0 - 10.0 * difficulty
        self.levels = max(2, round(2.0 ** (self.bits - 1.0)))
        x0 = torch.randn(256, generator=make_cpu_generator(seed, salt=42), dtype=torch.float64)
        self.c = (10.0 ** torch.linspace(-1.0 - 4.0 * difficulty, 0.0, 256, dtype=torch.float64)).to(
            device=device, dtype=dtype
        )
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=0.02)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        x = stacked[0]
        with torch.no_grad():
            g = (2.0 / 256.0) * self.c * x.detach()
            absmax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
            g_q = ((g / absmax) * float(self.levels)).round() / float(self.levels) * absmax
        return (x * g_q).sum(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])
