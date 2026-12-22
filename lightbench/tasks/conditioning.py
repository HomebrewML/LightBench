"""Conditioning, curvature spectrum, multi-scale, and low-precision swamping tasks."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.types import TaskMeta


def _rms(x: Tensor) -> Tensor:
    return x.square().mean(dim=-1).sqrt()


@register
class IllConditioned(Task):
    meta = TaskMeta(
        name="ill_conditioned",
        family="conditioning",
        summary="Diagonal quadratic with log-spaced Hessian spectrum and unmasked RMS error.",
        tags=frozenset({"convex", "deterministic", "vector"}),
        default_steps=1024,
        cost_hint=0.5,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (1.0 + 7.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.kappa = 10.0 ** (1.0 + 7.0 * difficulty)
        x0 = torch.randn(256, generator=make_cpu_generator(seed, salt=1), dtype=torch.float64)
        self.lam = (self.kappa ** (-torch.linspace(0.0, 1.0, 256, dtype=torch.float64))).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        return (stacked[0].square() * self.lam).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class RotatedQuadratic(Task):
    meta = TaskMeta(
        name="rotated_quadratic",
        family="conditioning",
        summary="Kronecker-coupled rotated matrix quadratic testing full/Kronecker preconditioning.",
        tags=frozenset({"convex", "deterministic", "matrix", "second_order"}),
        default_steps=1024,
        cost_hint=1.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (1.0 + 5.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        dim = 32
        self.kappa = 10.0 ** (1.0 + 5.0 * difficulty)
        gen = make_cpu_generator(seed, salt=2)
        w0 = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
        q_l, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
        q_r, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
        sig = 10.0 ** torch.linspace(0.0, -0.25 * math.log10(self.kappa), dim, dtype=torch.float64)
        self.a_mat = (q_l @ torch.diag(sig) @ q_l.T).to(device=device, dtype=dtype)
        self.b_mat = (q_r @ torch.diag(sig) @ q_r.T).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        return torch.einsum("ij,bjk,kl->bil", self.a_mat, stacked[0], self.b_mat).square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return stacked[0].square().mean(dim=(-1, -2)).sqrt()


@register
class LayerScale(Task):
    meta = TaskMeta(
        name="layer_scale",
        family="conditioning",
        summary="Four parameter tensors with multi-decade curvature differences; scored by worst layer.",
        tags=frozenset({"convex", "deterministic", "multi_layer", "vector"}),
        default_steps=1024,
        cost_hint=0.6,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"ratio=1e{1.0 + 7.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        exp = 1.0 + 7.0 * difficulty
        gen = make_cpu_generator(seed, salt=3)
        params = tuple(torch.randn(128, generator=gen, dtype=torch.float64) for _ in range(4))
        self.scales = tuple(10.0 ** (-exp * k / 3.0) for k in range(4))
        super().__init__(difficulty, device, dtype, seed, params, target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        losses = [s * p.square().mean(dim=-1) for s, p in zip(self.scales, stacked)]
        return 0.25 * sum(losses[1:], losses[0])

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return torch.stack([_rms(p) for p in stacked], dim=-1).max(dim=-1).values


@register
class InitScale(Task):
    meta = TaskMeta(
        name="init_scale",
        family="conditioning",
        summary="Three layers with equal curvature and multi-decade initial radii; worst relative RMS.",
        tags=frozenset({"convex", "deterministic", "multi_layer", "vector"}),
        default_steps=1024,
        cost_hint=0.6,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"ratio=1e{0.5 + 3.5 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        exp = 0.5 + 3.5 * difficulty
        gen = make_cpu_generator(seed, salt=4)
        params = tuple(
            torch.randn(128, generator=gen, dtype=torch.float64) * 10.0 ** (-exp * k / 2.0) for k in range(3)
        )
        self.init_rms = tuple(max(float(_rms(p.to(device=device, dtype=dtype)).item()), 1e-12) for p in params)
        super().__init__(difficulty, device, dtype, seed, params, target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        return (
            stacked[0].square().mean(dim=-1) + stacked[1].square().mean(dim=-1) + stacked[2].square().mean(dim=-1)
        ) / 3.0

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return torch.stack([_rms(p) / r0 for p, r0 in zip(stacked, self.init_rms)], dim=-1).max(dim=-1).values


@register
class CauchyScale(Task):
    meta = TaskMeta(
        name="cauchy_scale",
        family="conditioning",
        summary="Non-convex log(1 + x^2) with multi-decade initial scales and vanishing far gradients.",
        tags=frozenset({"non_convex", "deterministic", "vector"}),
        default_steps=1024,
        cost_hint=0.6,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"span=1e{0.5 + 3.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        exp = 0.5 + 3.0 * difficulty
        gen = make_cpu_generator(seed, salt=5)
        signs = torch.where(torch.randn(256, generator=gen) >= 0, 1.0, -1.0).to(torch.float64)
        x0 = (10.0 ** torch.linspace(0.0, exp, 256, dtype=torch.float64)) * signs
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=1e-3)

    def _loss(self, x: Tensor) -> Tensor:
        return 2.0 * torch.hypot(torch.ones_like(x), x).log().mean(dim=-1)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        return self._loss(stacked[0])

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return self._loss(stacked[0])


@register
class PrecisionSwamping(Task):
    meta = TaskMeta(
        name="precision_swamping",
        family="conditioning",
        summary="Ill-conditioned quadratic shifted to x*=1 exposing bf16/fp16 rounding swamping.",
        tags=frozenset({"convex", "deterministic", "precision", "vector"}),
        default_steps=1536,
        cost_hint=0.6,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (0.5 + 3.5 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.kappa = 10.0 ** (0.5 + 3.5 * difficulty)
        x0 = 1.0 + 0.5 * torch.randn(256, generator=make_cpu_generator(seed, salt=50), dtype=torch.float64)
        self.lam = (self.kappa ** (-torch.linspace(0.0, 1.0, 256, dtype=torch.float64))).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        return ((stacked[0] - 1.0).square() * self.lam).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0] - 1.0)
