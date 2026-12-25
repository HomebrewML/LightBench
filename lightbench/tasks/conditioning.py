"""Conditioning, Kronecker vs dense non-separable curvature, multi-scale, and swamping tasks."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.tasks._utils import nonzero_optimum, rms
from lightbench.types import TaskMeta


@register
class IllConditioned(Task):
    meta = TaskMeta(
        name="ill_conditioned",
        family="conditioning",
        summary="Shifted diagonal quadratic with log-spaced Hessian spectrum and unmasked RMS error.",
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
        gen = make_cpu_generator(seed, salt=1)
        x_star = nonzero_optimum((256,), gen)
        x0 = x_star + torch.randn(256, generator=gen, dtype=torch.float64)
        self.x_star = x_star.to(device=device, dtype=dtype)
        self.lam = (self.kappa ** (-torch.linspace(0.0, 1.0, 256, dtype=torch.float64))).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        return ((stacked[0] - self.x_star).square() * self.lam).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.x_star)


@register
class KroneckerQuadratic(Task):
    meta = TaskMeta(
        name="kronecker_quadratic",
        family="conditioning",
        summary="Shifted rotated Kronecker-product matrix quadratic (factorable inverse; favors SOAP/Shampoo).",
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
        w_star = nonzero_optimum((dim, dim), gen)
        w0 = w_star + torch.randn(dim, dim, generator=gen, dtype=torch.float64)
        q_l, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
        q_r, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
        sig = 10.0 ** torch.linspace(0.0, -0.25 * math.log10(self.kappa), dim, dtype=torch.float64)
        self.a_mat = (q_l @ torch.diag(sig) @ q_l.T).to(device=device, dtype=dtype)
        self.b_mat = (q_r @ torch.diag(sig) @ q_r.T).to(device=device, dtype=dtype)
        self.w_star = w_star.to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        diff = stacked[0] - self.w_star.unsqueeze(0)
        return torch.einsum("ij,bjk,kl->bil", self.a_mat, diff, self.b_mat).square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))


@register
class DenseQuadratic(Task):
    meta = TaskMeta(
        name="dense_quadratic",
        family="conditioning",
        summary="Shifted 16x16 matrix quadratic with a full non-separable 256x256 rotated Hessian.",
        tags=frozenset({"convex", "deterministic", "matrix", "second_order"}),
        default_steps=1024,
        cost_hint=1.0,
        max_d=6.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (1.0 + 5.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        dim = 16
        n = dim * dim
        self.kappa = 10.0 ** (1.0 + 5.0 * difficulty)
        gen = make_cpu_generator(seed, salt=6)
        q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
        sig = 10.0 ** torch.linspace(0.0, -0.5 * math.log10(self.kappa), n, dtype=torch.float64)
        self.s_q = (sig.unsqueeze(-1) * q.T).to(device=device, dtype=dtype)
        w_star = nonzero_optimum((dim, dim), gen)
        w0 = w_star + torch.randn(dim, dim, generator=gen, dtype=torch.float64)
        self.w_star = w_star.to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        diff = (stacked[0] - self.w_star.unsqueeze(0)).flatten(1)
        return (diff @ self.s_q.T).square().mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))


@register
class LayerScale(Task):
    meta = TaskMeta(
        name="layer_scale",
        family="conditioning",
        summary="Four shifted mixed-shape 2D matrix layers with cross-layer scale ratios (1e1..1e9) and growing rotated within-layer curvature (κ=1e1..1e4); worst-layer RMS.",
        tags=frozenset({"convex", "deterministic", "multi_layer", "matrix"}),
        default_steps=1024,
        cost_hint=0.7,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"ratio=1e{1.0 + 8.0 * d:.1f},κ_in=1e{1.0 + 3.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        exp = 1.0 + 8.0 * difficulty
        k_in_half = 0.5 + 1.5 * difficulty
        gen = make_cpu_generator(seed, salt=3)
        shapes = ((32, 32), (48, 8), (8, 48), (16, 16))
        stars = tuple(nonzero_optimum(s, gen) for s in shapes)
        params = tuple(st + torch.randn(s, generator=gen, dtype=torch.float64) for st, s in zip(stars, shapes))
        self.stars = tuple(st.to(device=device, dtype=dtype) for st in stars)
        self.scales = tuple(10.0 ** (-exp * k / 3.0) for k in range(4))
        mats: list[Tensor] = []
        for s in shapes:
            d0 = s[0]
            q, _ = torch.linalg.qr(torch.randn(d0, d0, generator=gen, dtype=torch.float64))
            eigs = torch.logspace(0.0, -k_in_half, d0, dtype=torch.float64)
            mats.append((q @ torch.diag(eigs) @ q.T).to(device=device, dtype=dtype))
        self.a_mats = tuple(mats)
        super().__init__(difficulty, device, dtype, seed, params, target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        losses = [
            s * torch.matmul(a, p - st.unsqueeze(0)).square().mean(dim=(-1, -2))
            for s, a, p, st in zip(self.scales, self.a_mats, stacked, self.stars)
        ]
        return 0.25 * sum(losses[1:], losses[0])

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return torch.stack([rms(p - st.unsqueeze(0)) for p, st in zip(stacked, self.stars)], dim=-1).max(dim=-1).values


@register
class InitScale(Task):
    meta = TaskMeta(
        name="init_scale",
        family="conditioning",
        summary="Three shifted mixed-shape matrix layers with rotated κ=1e2..1e5 curvature and multi-decade radii; worst relative RMS.",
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
        stars = tuple(nonzero_optimum(s, gen, scale=r) for s, r in zip(shapes, radii))
        params = tuple(
            st + torch.randn(s, generator=gen, dtype=torch.float64) * r for st, s, r in zip(stars, shapes, radii)
        )
        self.stars = tuple(st.to(device=device, dtype=dtype) for st in stars)
        self.init_rms = tuple(max(float((p - st).square().mean().sqrt().item()), 1e-12) for p, st in zip(params, stars))
        mats: list[Tensor] = []
        for d0, _ in shapes:
            q, _ = torch.linalg.qr(torch.randn(d0, d0, generator=gen, dtype=torch.float64))
            eigs = torch.logspace(0.0, -(1.0 + 1.5 * difficulty), d0, dtype=torch.float64)
            mats.append((q @ torch.diag(eigs) @ q.T).to(device=device, dtype=dtype))
        self.a_mats = tuple(mats)
        super().__init__(difficulty, device, dtype, seed, params, target_metric=1e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        losses = [
            torch.matmul(a, w - st.unsqueeze(0)).square().mean(dim=(-1, -2))
            for a, w, st in zip(self.a_mats, stacked, self.stars)
        ]
        return (losses[0] + losses[1] + losses[2]) * 16.0

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return (
            torch.stack(
                [rms((p - st.unsqueeze(0)).float()) / r0 for p, st, r0 in zip(stacked, self.stars, self.init_rms)],
                dim=-1,
            )
            .max(dim=-1)
            .values
        )


@register
class PrecisionSwamping(Task):
    meta = TaskMeta(
        name="precision_swamping",
        family="conditioning",
        summary="Rotated 8x8 matrix quartic flat-basin shifted to bf16-exact w*∈[8,12] exposing RTN rounding swamping.",
        tags=frozenset({"convex", "deterministic", "precision", "matrix"}),
        default_steps=1536,
        cost_hint=0.6,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (6.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 8
        n = self.dim * self.dim
        self.kappa = 10.0 ** (6.0 * difficulty)
        gen = make_cpu_generator(seed, salt=50)
        q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
        self.q_mat = q.to(device=device, dtype=dtype)
        self.lam = (self.kappa ** (-torch.linspace(0.0, 1.0, n, dtype=torch.float64))).to(device=device, dtype=dtype)
        w_star = (
            (8.0 + 4.0 * torch.rand((self.dim, self.dim), generator=gen, dtype=torch.float64))
            .to(torch.bfloat16)
            .to(torch.float64)
        )
        self.w_star = w_star.to(device=device, dtype=dtype)
        w0 = w_star + torch.randn((self.dim, self.dim), generator=gen, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        diff = (stacked[0] - self.w_star.unsqueeze(0)).flatten(1) @ self.q_mat
        sq = diff.square()
        return (0.25 * (sq * sq) * self.lam).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))
