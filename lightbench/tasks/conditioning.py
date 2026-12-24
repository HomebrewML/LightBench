"""Conditioning, Kronecker/Sylvester matrix curvature, multi-scale, and swamping tasks."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.types import TaskMeta


def _rms(x: Tensor) -> Tensor:
    return x.flatten(1).square().mean(dim=-1).sqrt()


@register
class IllConditioned(Task):
    meta = TaskMeta(
        name="ill_conditioned",
        family="conditioning",
        summary="Diagonal quadratic with log-spaced Hessian spectrum and unmasked RMS error.",
        tags=frozenset({"convex", "deterministic", "vector"}),
        default_steps=1024,
        cost_hint=0.5,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (1.0 + 12.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.kappa = 10.0 ** (1.0 + 12.0 * difficulty)
        x0 = torch.randn(256, generator=make_cpu_generator(seed, salt=1), dtype=torch.float64)
        self.lam = (self.kappa ** (-torch.linspace(0.0, 1.0, 256, dtype=torch.float64))).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        return (stacked[0].square() * self.lam).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class KroneckerQuadratic(Task):
    meta = TaskMeta(
        name="kronecker_quadratic",
        family="conditioning",
        summary="Rotated Kronecker-product matrix quadratic (factorable inverse; favors SOAP/Shampoo).",
        tags=frozenset({"convex", "deterministic", "matrix", "second_order"}),
        default_steps=1024,
        cost_hint=1.0,
        max_d=8.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (1.0 + 7.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        dim = 32
        self.kappa = 10.0 ** (1.0 + 7.0 * difficulty)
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
        return _rms(stacked[0])


@register
class SylvesterQuadratic(Task):
    meta = TaskMeta(
        name="sylvester_quadratic",
        family="conditioning",
        summary="Rotated Kronecker-sum Sylvester equation 0.5||AW+WB-C||^2 (non-factorable inverse).",
        tags=frozenset({"convex", "deterministic", "matrix", "second_order"}),
        default_steps=1024,
        cost_hint=1.0,
        max_d=8.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (0.5 + 4.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        dim = 24
        self.kappa = 10.0 ** (0.5 + 4.0 * difficulty)
        gen = make_cpu_generator(seed, salt=6)
        u, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
        v, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
        eigs = torch.logspace(0.0, -math.log10(self.kappa), dim, dtype=torch.float64)
        a_mat = u @ torch.diag(eigs) @ u.T
        b_mat = v @ torch.diag(eigs) @ v.T
        w_star = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
        c_mat = a_mat @ w_star + w_star @ b_mat
        self.a_mat = a_mat.to(device=device, dtype=dtype)
        self.b_mat = b_mat.to(device=device, dtype=dtype)
        self.w_star = w_star.to(device=device, dtype=dtype)
        self.c_mat = c_mat.to(device=device, dtype=dtype)
        self.star_rms = max(float(self.w_star.square().mean().sqrt().item()), 1e-12)
        w0 = torch.zeros(dim, dim, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        w = stacked[0]
        res = torch.matmul(self.a_mat, w) + torch.matmul(w, self.b_mat) - self.c_mat.unsqueeze(0)
        return 0.5 * res.square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0] - self.w_star.unsqueeze(0)) / self.star_rms


@register
class LayerScale(Task):
    meta = TaskMeta(
        name="layer_scale",
        family="conditioning",
        summary="Four mixed 2D/1D parameter tensors with multi-decade curvature differences; worst-layer RMS.",
        tags=frozenset({"convex", "deterministic", "multi_layer", "matrix"}),
        default_steps=1024,
        cost_hint=0.7,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"ratio=1e{1.0 + 12.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        exp = 1.0 + 12.0 * difficulty
        gen = make_cpu_generator(seed, salt=3)
        shapes = ((32, 32), (64, 16), (16, 64), (64,))
        params = tuple(torch.randn(s, generator=gen, dtype=torch.float64) for s in shapes)
        self.scales = tuple(10.0 ** (-exp * k / 3.0) for k in range(4))
        super().__init__(difficulty, device, dtype, seed, params, target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        losses = [s * p.flatten(1).square().mean(dim=-1) for s, p in zip(self.scales, stacked)]
        return 0.25 * sum(losses[1:], losses[0])

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return torch.stack([_rms(p) for p in stacked], dim=-1).max(dim=-1).values


@register
class InitScale(Task):
    meta = TaskMeta(
        name="init_scale",
        family="conditioning",
        summary="Three mixed-shape matrix layers with rotated κ=1e2..1e5 curvature and multi-decade initial radii; worst relative RMS.",
        tags=frozenset({"convex", "deterministic", "multi_layer", "matrix"}),
        default_steps=1024,
        cost_hint=0.7,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"ratio=1e{1.0 + 4.5 * d:.1f},κ=1e{2.0 + 3.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        exp = 1.0 + 4.5 * difficulty
        gen = make_cpu_generator(seed, salt=4)
        shapes = ((48, 8), (8, 48), (24, 24))
        radii = (10.0 ** (0.30 * exp), 1.0, 10.0 ** (-0.70 * exp))
        params = tuple(torch.randn(s, generator=gen, dtype=torch.float64) * r for s, r in zip(shapes, radii))
        self.init_rms = tuple(max(float(p.square().mean().sqrt().item()), 1e-12) for p in params)
        mats: list[Tensor] = []
        for d0, _ in shapes:
            q, _ = torch.linalg.qr(torch.randn(d0, d0, generator=gen, dtype=torch.float64))
            eigs = torch.logspace(0.0, -(1.0 + 1.5 * difficulty), d0, dtype=torch.float64)
            mats.append((q @ torch.diag(eigs) @ q.T).to(device=device, dtype=dtype))
        self.a_mats = tuple(mats)
        super().__init__(difficulty, device, dtype, seed, params, target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        losses = [torch.matmul(a, w).square().mean(dim=(-1, -2)) for a, w in zip(self.a_mats, stacked)]
        return (losses[0] + losses[1] + losses[2]) * 16.0

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return torch.stack([_rms(p.float()) / r0 for p, r0 in zip(stacked, self.init_rms)], dim=-1).max(dim=-1).values


@register
class PrecisionSwamping(Task):
    meta = TaskMeta(
        name="precision_swamping",
        family="conditioning",
        summary="Rotated 64D quadratic shifted to bf16-exact x*∈[8,12] exposing RTN rounding swamping.",
        tags=frozenset({"convex", "deterministic", "precision", "vector"}),
        default_steps=1536,
        cost_hint=0.6,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (1.0 + 7.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        dim = 64
        self.kappa = 10.0 ** (1.0 + 7.0 * difficulty)
        gen = make_cpu_generator(seed, salt=50)
        q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
        self.q_mat = q.to(device=device, dtype=dtype)
        self.lam = (self.kappa ** (-torch.linspace(0.0, 1.0, dim, dtype=torch.float64))).to(device=device, dtype=dtype)
        x_star = (8.0 + 4.0 * torch.rand(dim, generator=gen, dtype=torch.float64)).to(torch.bfloat16).to(torch.float64)
        self.x_star = x_star.to(device=device, dtype=dtype)
        x0 = x_star + torch.randn(dim, generator=gen, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=0.05)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        diff = (stacked[0] - self.x_star) @ self.q_mat
        return (diff.square() * self.lam).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0] - self.x_star)
