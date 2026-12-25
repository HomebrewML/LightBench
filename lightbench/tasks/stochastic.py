"""Shifted stochastic gradient noise, exact Student-t heavy tails, outliers, and batch-size scaling tasks."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.tasks._utils import nonzero_optimum, rms, sample_student_t
from lightbench.types import TaskMeta


@register
class NoisyQuadratic(Task):
    meta = TaskMeta(
        name="noisy_quadratic",
        family="stochastic",
        summary="Shifted coupled 16x16 matrix quadratic pairing rotated stiff-noisy (κ=10) and flat-clean rows.",
        tags=frozenset({"convex", "stochastic", "matrix"}),
        default_steps=1536,
        cost_hint=0.7,
        stochastic=True,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"σ={0.02 * (10.0 ** (1.5 * d)):.2g},κ=1e{1.0 + 3.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.sigma = 0.02 * (10.0 ** (1.5 * difficulty))
        gen = make_cpu_generator(seed, salt=20)
        q_s, _ = torch.linalg.qr(torch.randn(8, 8, generator=gen, dtype=torch.float64))
        q_f, _ = torch.linalg.qr(torch.randn(8, 8, generator=gen, dtype=torch.float64))
        e_s = torch.logspace(0.0, -0.5, 8, dtype=torch.float64)
        e_f = torch.logspace(-(0.5 + 1.5 * difficulty), -(1.0 + 1.5 * difficulty), 8, dtype=torch.float64)
        self.a_stiff = (q_s @ torch.diag(e_s) @ q_s.T).to(device=device, dtype=dtype)
        self.a_flat = (q_f @ torch.diag(e_f) @ q_f.T).to(device=device, dtype=dtype)
        w_star = nonzero_optimum((self.dim, self.dim), gen)
        self.w_star = w_star.to(device=device, dtype=dtype)
        w0 = w_star + torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        return torch.randn((8, self.dim), generator=gen, dtype=torch.float32).to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        diff = stacked[0] - self.w_star.unsqueeze(0)
        d_s, d_f = diff[:, :8, :], diff[:, 8:, :]
        l_s = torch.matmul(self.a_stiff, d_s).square().mean(dim=(-1, -2)) + 2.0 * (
            d_s * (self.sigma * batch.unsqueeze(0))
        ).mean(dim=(-1, -2))
        l_f = torch.matmul(self.a_flat, d_f).square().mean(dim=(-1, -2))
        return 0.5 * (l_s + l_f)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))


@register
class HeavyTailNoise(Task):
    meta = TaskMeta(
        name="heavy_tail_noise",
        family="stochastic",
        summary="Shifted rotated 16x16 matrix quadratic (κ=10) with exact Student-t heavy-tailed noise (ν=8 down to 1 Cauchy).",
        tags=frozenset({"convex", "stochastic", "matrix", "outliers"}),
        default_steps=1536,
        cost_hint=0.7,
        stochastic=True,
        max_d=8.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"ν={max(1.0, 8.0 ** (1.0 - d)):.2f},σ={0.01 * (10.0 ** (1.2 * d)):.2g}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.df = max(1.0, 8.0 ** (1.0 - difficulty))
        self.sigma = 0.01 * (10.0 ** (1.2 * difficulty))
        self.clamp = 200.0
        gen = make_cpu_generator(seed, salt=21)
        q, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        eigs = torch.logspace(0.0, -0.5, self.dim, dtype=torch.float64)
        self.a_mat = (q @ torch.diag(eigs) @ q.T).to(device=device, dtype=dtype)
        w_star = nonzero_optimum((self.dim, self.dim), gen)
        self.w_star = w_star.to(device=device, dtype=dtype)
        w0 = w_star + torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        draws = sample_student_t((self.dim, self.dim), self.df, gen).clamp(-self.clamp, self.clamp)
        return draws.to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        diff = stacked[0] - self.w_star.unsqueeze(0)
        return torch.matmul(self.a_mat, diff).square().mean(dim=(-1, -2)) + 2.0 * (
            diff * (self.sigma * batch.unsqueeze(0))
        ).mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))


@register
class GradientSpikes(Task):
    meta = TaskMeta(
        name="gradient_spikes",
        family="stochastic",
        summary="Shifted rotated 16x16 matrix quadratic (κ=10..316) with per-step random-row multiplicative curvature spikes up to 2.0e4x.",
        tags=frozenset({"convex", "stochastic", "matrix", "outliers"}),
        default_steps=1536,
        cost_hint=0.7,
        stochastic=True,
        max_d=6.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"spike={10.0 ** (0.5 + 3.8 * d):.1e}x,κ=1e{1.0 + 1.5 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.spike = 10.0 ** (0.5 + 3.8 * difficulty)
        gen = make_cpu_generator(seed, salt=22)
        q, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        eigs = torch.logspace(0.0, -(0.5 + 0.75 * difficulty), self.dim, dtype=torch.float64)
        self.a_mat = (q @ torch.diag(eigs) @ q.T).to(device=device, dtype=dtype)
        w_star = nonzero_optimum((self.dim, self.dim), gen)
        self.w_star = w_star.to(device=device, dtype=dtype)
        w0 = w_star + torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=1e-2)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        idx = int(torch.randint(0, self.dim, (1,), generator=gen).item())
        w = torch.ones((self.dim,), dtype=torch.float32)
        w[idx] = float(self.spike)
        return (w / float(self.dim)).to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        diff = stacked[0] - self.w_star.unsqueeze(0)
        row_err = torch.matmul(self.a_mat, diff).square().mean(dim=-1)
        return (row_err * batch.unsqueeze(0)).sum(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))


@register
class CorrelatedNoise(Task):
    meta = TaskMeta(
        name="correlated_noise",
        family="stochastic",
        summary="Shifted 16x16 matrix quadratic with stationary AR(1) temporally correlated noise of correlation time τ.",
        tags=frozenset({"convex", "stochastic", "matrix"}),
        default_steps=1536,
        cost_hint=0.7,
        stochastic=True,
        max_d=4.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"τ={2.0 ** (6.0 * d):.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.tau = 2.0 ** (6.0 * difficulty)
        self.rho = 1.0 - 1.0 / self.tau
        self.scale_new = math.sqrt(max(0.0, 1.0 - self.rho * self.rho))
        self.sigma = 0.20
        gen = make_cpu_generator(seed, salt=23)
        w_star = nonzero_optimum((self.dim, self.dim), gen)
        self.w_star = w_star.to(device=device, dtype=dtype)
        w0 = w_star + torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        self.xi0 = torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        return TaskState(shared={"xi": self.xi0.clone(), "last_step": -1})

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        return torch.randn((self.dim, self.dim), generator=gen, dtype=torch.float32).to(
            device=self.device, dtype=self.dtype
        )

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        if state.shared["last_step"] != step:
            state.shared["xi"] = self.rho * state.shared["xi"] + self.scale_new * batch
            state.shared["last_step"] = step
        diff = stacked[0] - self.w_star.unsqueeze(0)
        return diff.square().mean(dim=(-1, -2)) + 2.0 * (diff * (self.sigma * state.shared["xi"].unsqueeze(0))).mean(
            dim=(-1, -2)
        )

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))


@register
class BatchSizeScaling(Task):
    meta = TaskMeta(
        name="batch_size_scaling",
        family="stochastic",
        summary="Fixed-sample-budget (32k) shifted rotated 16x16 quadratic (κ=100) scaling batch size B=32..1024 (1024..32 steps).",
        tags=frozenset({"convex", "stochastic", "matrix", "scale"}),
        default_steps=1024,
        cost_hint=0.7,
        stochastic=True,
        max_d=2.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        b = round(32.0 * (2.0 ** (5.0 * d)))
        s = max(1, round(1024.0 * (2.0 ** (-5.0 * d))))
        return f"B={b},steps={s}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.batch_size = round(32.0 * (2.0 ** (5.0 * difficulty)))
        self.eff_steps = max(1, round(1024.0 * (2.0 ** (-5.0 * difficulty))))
        self.sigma_eff = 0.06 / math.sqrt(self.batch_size)
        gen = make_cpu_generator(seed, salt=71)
        q, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        eigs = torch.logspace(0.0, -1.0, self.dim, dtype=torch.float64)
        self.a_mat = (q @ torch.diag(eigs) @ q.T).to(device=device, dtype=dtype)
        w_star = nonzero_optimum((self.dim, self.dim), gen)
        w0 = w_star + torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        self.w_star = w_star.to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def effective_steps(self, steps: int) -> int:
        return max(1, round(self.eff_steps * (float(steps) / float(self.meta.default_steps))))

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        return torch.randn((self.dim, self.dim), generator=gen, dtype=torch.float32).to(
            device=self.device, dtype=self.dtype
        )

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        diff = stacked[0] - self.w_star.unsqueeze(0)
        return torch.matmul(self.a_mat, diff).square().mean(dim=(-1, -2)) + 2.0 * (
            diff * (self.sigma_eff * batch.unsqueeze(0))
        ).mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))
