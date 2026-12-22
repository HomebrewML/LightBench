"""Stochastic gradient noise and outlier robustness tasks."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.types import TaskMeta


def _rms(x: Tensor) -> Tensor:
    return x.square().mean(dim=-1).sqrt()


@register
class GaussianNoise(Task):
    meta = TaskMeta(
        name="gaussian_noise",
        family="stochastic",
        summary="Quadratic objective with additive i.i.d. Gaussian gradient noise; noiseless RMS score.",
        tags=frozenset({"convex", "stochastic", "vector"}),
        default_steps=1536,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"σ={10.0 ** (-1.5 + 2.5 * d):.2g}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.sigma = 10.0 ** (-1.5 + 2.5 * difficulty)
        x0 = torch.randn(512, generator=make_cpu_generator(seed, salt=20), dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=0.05)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        return torch.randn(512, generator=gen, dtype=torch.float32).to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        x = stacked[0]
        return x.square().mean(dim=-1) + 2.0 * (x * (self.sigma * batch)).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class HeavyTailNoise(Task):
    meta = TaskMeta(
        name="heavy_tail_noise",
        family="stochastic",
        summary="Quadratic objective with heavy-tailed Cauchy gradient noise testing outlier resilience.",
        tags=frozenset({"convex", "stochastic", "vector", "outliers"}),
        default_steps=1536,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"σ={10.0 ** (-2.5 + 2.5 * d):.2g}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.sigma = 10.0 ** (-2.5 + 2.5 * difficulty)
        self.clamp = 200.0 if dtype == torch.float16 else 1e4
        x0 = torch.randn(512, generator=make_cpu_generator(seed, salt=21), dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=0.05)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        u = torch.rand(512, generator=gen, dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5)
        return torch.tan(math.pi * (u - 0.5)).clamp(-self.clamp, self.clamp).to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        x = stacked[0]
        return x.square().mean(dim=-1) + 2.0 * (x * (self.sigma * batch)).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class GradientSpikes(Task):
    meta = TaskMeta(
        name="gradient_spikes",
        family="stochastic",
        summary="Quadratic with rare 2% multiplicative curvature spikes up to 3162x.",
        tags=frozenset({"convex", "stochastic", "vector", "outliers"}),
        default_steps=1536,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"spike={10.0 ** (0.5 + 3.0 * d):.1e}x"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.spike = 10.0 ** (0.5 + 3.0 * difficulty)
        self.prob = 0.02
        x0 = torch.randn(256, generator=make_cpu_generator(seed, salt=22), dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=1e-2)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        mask = (torch.rand(256, generator=gen) < self.prob).to(torch.float32)
        return (1.0 + (self.spike - 1.0) * mask).to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        return (stacked[0].square() * batch).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class CorrelatedNoise(Task):
    meta = TaskMeta(
        name="correlated_noise",
        family="stochastic",
        summary="Quadratic with stationary AR(1) temporally correlated noise of correlation time τ.",
        tags=frozenset({"convex", "stochastic", "vector"}),
        default_steps=1536,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"τ={2.0 ** (6.0 * d):.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.tau = 2.0 ** (6.0 * difficulty)
        self.rho = 1.0 - 1.0 / self.tau
        self.scale_new = math.sqrt(max(0.0, 1.0 - self.rho * self.rho))
        self.sigma = 0.35
        x0 = torch.randn(512, generator=make_cpu_generator(seed, salt=23), dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=0.05)

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        return TaskState(shared={"xi": torch.zeros(512, device=self.device, dtype=self.dtype), "last_step": -1})

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        return torch.randn(512, generator=gen, dtype=torch.float32).to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        if state.shared["last_step"] != step:
            state.shared["xi"] = self.rho * state.shared["xi"] + self.scale_new * batch
            state.shared["last_step"] = step
        x = stacked[0]
        return x.square().mean(dim=-1) + 2.0 * (x * (self.sigma * state.shared["xi"])).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])
