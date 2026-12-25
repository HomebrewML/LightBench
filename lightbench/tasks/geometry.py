"""Non-convex geometry tasks: shifted curved valley, matrix congruence, shifted strict saddle."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.tasks._utils import nonzero_optimum, rms
from lightbench.types import TaskMeta


@register
class Rosenbrock(Task):
    meta = TaskMeta(
        name="rosenbrock",
        family="geometry",
        summary="Rotated 16D Rosenbrock curved valley shifted to a bf16/fp16-exact nonzero optimum x*.",
        tags=frozenset({"non_convex", "deterministic", "vector", "valley"}),
        default_steps=1536,
        cost_hint=0.7,
        stagnation_pruning=False,
        max_d=2.5,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"b={10.0 ** (0.5 + 2.5 * d):.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.b = 10.0 ** (0.5 + 2.5 * difficulty)
        self.inv = 1.0 / (1.0 + self.b)
        self.b_inv = self.b * self.inv
        gen = make_cpu_generator(seed, salt=10)
        q, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        self.q = q.to(device=device, dtype=dtype)
        x_star = nonzero_optimum((self.dim,), gen)
        self.x_star = x_star.to(device=device, dtype=dtype)
        u0 = torch.zeros(self.dim, dtype=torch.float64)
        u0[0::2] = -1.5
        x0 = x_star + u0 @ q.T
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=2e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        u = (stacked[0] - self.x_star) @ self.q
        u_i, u_j = u[:, :-1], u[:, 1:]
        return (self.inv * u_i.square() + self.b_inv * (u_j - 2.0 * u_i - u_i.square()).square()).mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.x_star)


@register
class MatrixCongruence(Task):
    meta = TaskMeta(
        name="matrix_congruence",
        family="geometry",
        summary="Non-convex quartic congruence 0.5||W^T A W - I||_F^2 tracking moving curvature.",
        tags=frozenset({"non_convex", "deterministic", "matrix", "second_order"}),
        default_steps=1536,
        cost_hint=1.0,
        max_d=6.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"κ={10.0 ** (1.0 + 6.0 * d):.1e}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        dim = 16
        self.kappa = 10.0 ** (1.0 + 6.0 * difficulty)
        self.norm_scale = math.sqrt(1.0 + self.kappa)
        gen = make_cpu_generator(seed, salt=12)
        q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float64))
        half_exp = 0.5 * math.log10(self.kappa)
        eigs = torch.logspace(-half_exp, half_exp, dim, dtype=torch.float64)
        a_mat = q.T @ torch.diag(eigs) @ q
        eye = torch.eye(dim, dtype=torch.float64)
        self.a_scaled = (a_mat / self.norm_scale).to(device=device, dtype=dtype)
        self.eye_scaled = (eye / self.norm_scale).to(device=device, dtype=dtype)
        self.a_f64 = a_mat.to(device=device, dtype=torch.float64)
        self.eye_f64 = eye.to(device=device, dtype=torch.float64)
        w0 = torch.eye(dim, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=2e-2)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        w = stacked[0]
        res = torch.matmul(torch.matmul(w.transpose(-1, -2), self.a_scaled), w) - self.eye_scaled.unsqueeze(0)
        return 0.5 * res.square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        w = stacked[0].double()
        res = torch.matmul(torch.matmul(w.transpose(-1, -2), self.a_f64), w) - self.eye_f64.unsqueeze(0)
        return res.square().mean(dim=(-1, -2)).sqrt()


@register
class Saddle(Task):
    meta = TaskMeta(
        name="saddle",
        family="geometry",
        summary="Shifted rotated 16x16 matrix strict saddle coupling ill-conditioned positive curvature and weak escape directions.",
        tags=frozenset({"non_convex", "deterministic", "matrix", "saddle"}),
        default_steps=768,
        cost_hint=0.7,
        stagnation_pruning=False,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"α={10.0 ** (-0.5 - 6.0 * d):.1e},κ=1e{1.0 + 6.5 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.alpha = 10.0 ** (-0.5 - 6.0 * difficulty)
        gen = make_cpu_generator(seed, salt=11)
        ql, _ = torch.linalg.qr(torch.randn(16, 16, generator=gen, dtype=torch.float64))
        qr, _ = torch.linalg.qr(torch.randn(16, 16, generator=gen, dtype=torch.float64))
        self.ql = ql.to(device=device, dtype=dtype)
        self.qr = qr.to(device=device, dtype=dtype)
        w_star = nonzero_optimum((16, 16), gen)
        self.w_star = w_star.to(device=device, dtype=dtype)
        self.c_u = (
            (10.0 ** torch.linspace(0.0, -(1.0 + 6.5 * difficulty), 8 * 16, dtype=torch.float64))
            .view(8, 16)
            .to(device=device, dtype=dtype)
        )
        u0 = torch.randn(8, 16, generator=gen, dtype=torch.float64)
        v_scale = 10.0 ** (-2.0 - 2.0 * difficulty)
        v0 = v_scale * torch.where(torch.randn(8, 16, generator=gen) >= 0, 1.0, -1.0).to(torch.float64)
        w0 = w_star + ql @ torch.cat([u0, v0], dim=0) @ qr.T
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        diff = stacked[0] - self.w_star.unsqueeze(0)
        z = torch.einsum("ij,bjk,kl->bil", self.ql.T, diff, self.qr)
        u, v = z[:, :8, :], z[:, 8:, :]
        return (u.square() * self.c_u).mean(dim=(-1, -2)) + self.alpha * (v.square() - 1.0).square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        diff = stacked[0] - self.w_star.unsqueeze(0)
        z = torch.einsum("ij,bjk,kl->bil", self.ql.T, diff, self.qr)
        u, v = z[:, :8, :], z[:, 8:, :]
        return (u.square().mean(dim=(-1, -2)) + (v.abs() - 1.0).square().mean(dim=(-1, -2))).sqrt()
