"""Stochastic gradient noise, outlier robustness, and batch-size scaling tasks."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.types import TaskMeta


def _rms(x: Tensor) -> Tensor:
    return x.flatten(1).square().mean(dim=-1).sqrt()


@register
class NoisyQuadratic(Task):
    meta = TaskMeta(
        name="noisy_quadratic",
        family="stochastic",
        summary="Rotated 16x16 quadratic (κ=10) with additive i.i.d. Gaussian gradient noise.",
        tags=frozenset({"convex", "stochastic", "matrix"}),
        default_steps=1536,
        cost_hint=0.7,
        stochastic=True,
        max_d=8.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"σ={10.0 ** (-2.2 + 1.0 * d):.2g}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.sigma = 10.0 ** (-2.2 + 1.0 * difficulty)
        gen = make_cpu_generator(seed, salt=20)
        q, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        eigs = torch.logspace(0.0, -1.0, self.dim, dtype=torch.float64)
        self.a_mat = (q @ torch.diag(eigs) @ q.T).to(device=device, dtype=dtype)
        w0 = torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        return torch.randn((self.dim, self.dim), generator=gen, dtype=torch.float32).to(
            device=self.device, dtype=self.dtype
        )

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        w = stacked[0]
        return torch.matmul(self.a_mat, w).square().mean(dim=(-1, -2)) + 2.0 * (
            w * (self.sigma * batch.unsqueeze(0))
        ).mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class HeavyTailNoise(Task):
    meta = TaskMeta(
        name="heavy_tail_noise",
        family="stochastic",
        summary="Rotated 16x16 matrix quadratic (κ=10) with Student-t heavy-tailed noise (ν=8 down to 1 Cauchy).",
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
        w0 = torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        z = torch.randn((self.dim, self.dim), generator=gen, dtype=torch.float32)
        df_lo = max(1, int(math.floor(self.df)))
        df_hi = df_lo + 1
        frac = self.df - float(df_lo)
        chi_draws = torch.randn((df_hi, self.dim, self.dim), generator=gen, dtype=torch.float32).square()
        chi_lo = chi_draws[:df_lo].sum(dim=0) / float(df_lo)
        chi_hi = chi_draws.sum(dim=0) / float(df_hi)
        denom = ((1.0 - frac) * chi_lo + frac * chi_hi).clamp_min(1e-6).sqrt()
        return (z / denom).clamp(-self.clamp, self.clamp).to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        w = stacked[0]
        return torch.matmul(self.a_mat, w).square().mean(dim=(-1, -2)) + 2.0 * (
            w * (self.sigma * batch.unsqueeze(0))
        ).mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class GradientSpikes(Task):
    meta = TaskMeta(
        name="gradient_spikes",
        family="stochastic",
        summary="Rotated 16x16 matrix quadratic (κ=10..316) with per-row 8% multiplicative curvature spikes up to 2.0e4x.",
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
        self.prob = 0.08
        gen = make_cpu_generator(seed, salt=22)
        q, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        eigs = torch.logspace(0.0, -(0.5 + 0.75 * difficulty), self.dim, dtype=torch.float64)
        self.a_mat = (q @ torch.diag(eigs) @ q.T).to(device=device, dtype=dtype)
        w0 = torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=1e-2)

    def sample_batch(self, step: int, gen: torch.Generator) -> Tensor:
        mask = (torch.rand((self.dim,), generator=gen) < self.prob).to(torch.float32)
        return ((1.0 + (self.spike - 1.0) * mask) / float(self.dim)).to(device=self.device, dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: Tensor, step: int, state: TaskState) -> Tensor:
        row_err = torch.matmul(self.a_mat, stacked[0]).square().mean(dim=-1)
        return (row_err * batch.unsqueeze(0)).sum(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class CorrelatedNoise(Task):
    meta = TaskMeta(
        name="correlated_noise",
        family="stochastic",
        summary="16x16 matrix quadratic with stationary AR(1) temporally correlated noise of correlation time τ.",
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
        w0 = torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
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
        w = stacked[0]
        return w.square().mean(dim=(-1, -2)) + 2.0 * (w * (self.sigma * state.shared["xi"].unsqueeze(0))).mean(
            dim=(-1, -2)
        )

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])


@register
class BatchSizeScaling(Task):
    meta = TaskMeta(
        name="batch_size_scaling",
        family="stochastic",
        summary="Fixed-sample-budget (32k) rotated 16x16 quadratic (κ=100) scaling batch size B=32..1024 (1024..32 steps).",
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
        w_star = torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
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
        return _rms(stacked[0] - self.w_star.unsqueeze(0))
