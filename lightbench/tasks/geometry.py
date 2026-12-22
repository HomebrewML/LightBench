"""Non-convex geometry tasks: curved valleys, flat plateaus, saddles, and multimodality."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.types import TaskMeta


@register
class Rosenbrock(Task):
    meta = TaskMeta(
        name="rosenbrock",
        family="geometry",
        summary="Shifted 16D Rosenbrock curved valley centered at zero for fair low-precision testing.",
        tags=frozenset({"non_convex", "deterministic", "vector", "valley"}),
        default_steps=1536,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"b={10.0 ** (0.5 + 3.0 * d):.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.b = 10.0 ** (0.5 + 3.0 * difficulty)
        u0 = torch.zeros(16, dtype=torch.float64)
        u0[0::2] = -1.5
        super().__init__(difficulty, device, dtype, seed, (u0,), target_metric=2e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        u = stacked[0]
        u_i, u_j = u[:, :-1], u[:, 1:]
        return (u_i.square() + self.b * (u_j - 2.0 * u_i - u_i.square()).square()).mean(dim=-1) / (1.0 + self.b)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return stacked[0].square().mean(dim=-1).sqrt()


@register
class Spiral(Task):
    meta = TaskMeta(
        name="spiral",
        family="geometry",
        summary="Eight parallel 2D spiral valleys requiring persistent curvature-following updates.",
        tags=frozenset({"non_convex", "deterministic", "vector", "valley"}),
        default_steps=1536,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"α={10.0 ** (1.0 + 3.0 * d):.1e},turns={0.75 + 2.25 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.a, self.c = 0.5, 0.25
        self.alpha = 10.0 ** (1.0 + 3.0 * difficulty)
        turns = 0.75 + 2.25 * difficulty
        angles = 2.0 * math.pi * turns + 0.15 * torch.randn(
            8, generator=make_cpu_generator(seed, salt=10), dtype=torch.float64
        )
        radii = self.a + self.c * angles
        xy0 = torch.stack([radii * torch.cos(angles), radii * torch.sin(angles)], dim=-1)
        super().__init__(difficulty, device, dtype, seed, (xy0,), target_metric=0.05)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        xy = stacked[0]
        x, y = xy[..., 0], xy[..., 1]
        r, theta = torch.hypot(x, y), torch.atan2(y, x)
        spacing = 2.0 * math.pi * self.c
        theta_u = theta + 2.0 * math.pi * torch.round((r - self.a - self.c * theta) / spacing)
        return (self.alpha * (r - (self.a + self.c * theta_u)).square() + theta_u.square()).mean(dim=-1) / (
            1.0 + self.alpha
        )

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        xy = stacked[0]
        return torch.hypot(xy[..., 0] - self.a, xy[..., 1]).mean(dim=-1)


@register
class Plateau(Task):
    meta = TaskMeta(
        name="plateau",
        family="geometry",
        summary="Exponentially flat sigmoid plateau outside the unit sphere with tiny initial gradients.",
        tags=frozenset({"non_convex", "deterministic", "vector", "flat"}),
        default_steps=1536,
        cost_hint=0.6,
        stagnation_pruning=False,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"s={1.0 + 17.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.s = 1.0 + 17.0 * difficulty
        super().__init__(
            difficulty, device, dtype, seed, (torch.full((16,), 1.5 / 4.0, dtype=torch.float64),), target_metric=0.05
        )

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        r2 = stacked[0].square().sum(dim=-1)
        return torch.sigmoid(self.s * (r2 - 1.0)) - 1.0 / (1.0 + math.exp(self.s))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return stacked[0].square().sum(dim=-1).sqrt()


@register
class Saddle(Task):
    meta = TaskMeta(
        name="saddle",
        family="geometry",
        summary="Strict saddle with strong positive curvature and weakly negative escape directions.",
        tags=frozenset({"non_convex", "deterministic", "vector", "saddle"}),
        default_steps=1536,
        cost_hint=0.6,
        stagnation_pruning=False,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"α={10.0 ** (-0.5 - 3.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.alpha = 10.0 ** (-0.5 - 3.0 * difficulty)
        eps = 10.0 ** (-1.0 - 3.0 * difficulty)
        gen = make_cpu_generator(seed, salt=11)
        u0 = torch.randn(16, generator=gen, dtype=torch.float64)
        v0 = eps * torch.where(torch.randn(16, generator=gen) >= 0, 1.0, -1.0).to(torch.float64)
        super().__init__(difficulty, device, dtype, seed, (torch.cat([u0, v0]),), target_metric=0.05)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        u, v = stacked[0].split(16, dim=-1)
        return u.square().mean(dim=-1) + self.alpha * (v.square() - 1.0).square().mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        u, v = stacked[0].split(16, dim=-1)
        return (u.square().mean(dim=-1) + (v.abs() - 1.0).square().mean(dim=-1)).sqrt()


@register
class Rastrigin(Task):
    meta = TaskMeta(
        name="rastrigin",
        family="geometry",
        summary="Asymmetric 16D Rastrigin landscape with tunable periodic local minima barriers.",
        tags=frozenset({"non_convex", "deterministic", "vector", "multimodal"}),
        default_steps=1536,
        cost_hint=0.6,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"A={0.1 + 14.9 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.amp = 0.1 + 14.9 * difficulty
        super().__init__(
            difficulty, device, dtype, seed, (torch.linspace(-3.2, 2.8, 16, dtype=torch.float64),), target_metric=0.15
        )

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        x = stacked[0]
        return (x.square() + self.amp * (1.0 - torch.cos(2.0 * math.pi * x))).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return stacked[0].square().mean(dim=-1).sqrt()
