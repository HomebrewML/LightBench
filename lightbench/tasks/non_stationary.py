"""Non-stationary tracking and shifted exact delayed-gradient tasks."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.tasks._utils import nonzero_optimum, rms
from lightbench.types import TaskMeta


@register
class MovingTarget(Task):
    meta = TaskMeta(
        name="moving_target",
        family="non_stationary",
        summary="Track a rotating 16x16 sinusoidal target under rotated κ=31.6 curvature; closure-safe EMA RMS.",
        tags=frozenset({"convex", "non_stationary", "matrix"}),
        default_steps=1024,
        cost_hint=0.8,
        max_d=6.0,
    )

    @classmethod
    def _omega_amp(cls, d: float) -> tuple[float, float]:
        if d <= 1.0:
            return 10.0 ** (-2.5 + 2.4 * d), 1.0
        return (10.0**-0.1) * (1.0 + 0.5 * math.tanh(d - 1.0)), 10.0 ** (2.4 * (d - 1.0))

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        om, amp = cls._omega_amp(d)
        return f"ω={om:.3g}" if amp == 1.0 else f"ω={om:.3g},A={amp:.2g}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.omega, self.amp = self._omega_amp(difficulty)
        gen = make_cpu_generator(seed, salt=40)
        q, _ = torch.linalg.qr(torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64))
        eigs = torch.logspace(0.0, -0.75, self.dim, dtype=torch.float64)
        self.a_mat = (q @ torch.diag(eigs) @ q.T).to(device=device, dtype=dtype)
        w0 = torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        self.phi0 = torch.linspace(0.0, 2.0 * math.pi, self.dim * self.dim, device=device, dtype=torch.float32).view(
            self.dim, self.dim
        )
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.05)

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        with torch.no_grad():
            err0 = (self.init_params[0].float() - self._target(0).float()).square().mean().sqrt()
        return TaskState(
            tensors={
                "ema_err": err0.repeat(n).clone(),
                "last_step": torch.full((n,), -1, dtype=torch.long, device=self.device),
            }
        )

    def _target(self, step: int) -> Tensor:
        return (self.amp * torch.sin(self.phi0 + self.omega * float(step))).to(dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        w = stacked[0]
        diff = w - self._target(step).unsqueeze(0)
        with torch.no_grad():
            if (
                "ema_err" in state.tensors
                and "last_step" in state.tensors
                and state.tensors["ema_err"].shape[0] == w.shape[0]
            ):
                ls = state.tensors["last_step"]
                mask = ls != step
                if bool(mask.any()):
                    new_ema = 0.85 * state.tensors["ema_err"] + 0.15 * rms(diff.detach().float())
                    state.tensors["ema_err"] = torch.where(mask, new_ema, state.tensors["ema_err"])
                    ls.masked_fill_(mask, step)
        return torch.matmul(self.a_mat, diff).square().mean(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        if "ema_err" in state.tensors and state.tensors["ema_err"].shape[0] == stacked[0].shape[0]:
            return state.tensors["ema_err"].clone()
        return rms((stacked[0] - self._target(step).unsqueeze(0)).float())


@register
class StaleGradients(Task):
    meta = TaskMeta(
        name="stale_gradients",
        family="non_stationary",
        summary="Shifted ill-conditioned 16x16 matrix quadratic (κ=10..1000) driven by exact τ-step delayed gradients (0..511).",
        tags=frozenset({"convex", "non_stationary", "matrix"}),
        default_steps=2048,
        cost_hint=0.8,
        max_d=6.0,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"delay={round(2.0 ** (9.0 * d) - 1.0)},κ=1e{1.0 + 2.0 * d:.1f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.dim = 16
        self.delay = round(2.0 ** (9.0 * difficulty) - 1.0)
        gen = make_cpu_generator(seed, salt=41)
        w_star = nonzero_optimum((self.dim, self.dim), gen)
        self.w_star = w_star.to(device=device, dtype=dtype)
        w0 = w_star + torch.randn(self.dim, self.dim, generator=gen, dtype=torch.float64)
        c = 10.0 ** torch.linspace(-1.0 - 2.0 * difficulty, 0.0, self.dim * self.dim, dtype=torch.float64)
        self.c = c.view(self.dim, self.dim).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (w0,), target_metric=0.02)

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        eff_steps = steps if steps is not None else self.meta.default_steps
        ls = torch.full((n,), -1, dtype=torch.long, device=self.device)
        if self.delay >= eff_steps:
            ring = self.init_params[0].view(1, 1, self.dim, self.dim).expand(n, 1, self.dim, self.dim).clone()
            return TaskState(tensors={"ring": ring, "last_step": ls}, shared={"frozen": True})
        ring = self.init_params[0].view(1, 1, self.dim, self.dim).expand(n, self.delay + 1, self.dim, self.dim).clone()
        return TaskState(tensors={"ring": ring, "last_step": ls}, shared={"frozen": False})

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        w = stacked[0]
        buf_len = self.delay + 1
        ring = state.tensors["ring"]
        with torch.no_grad():
            if state.shared.get("frozen", False):
                prev_w = ring[:, 0]
            else:
                ls = state.tensors["last_step"]
                mask = ls != step
                if bool(mask.any()):
                    ring[mask, step % buf_len] = w.detach()[mask]
                    ls.masked_fill_(mask, step)
                prev_w = ring[:, (step - self.delay) % buf_len]
            g_stale = (2.0 / float(self.dim * self.dim)) * self.c.unsqueeze(0) * (prev_w - self.w_star.unsqueeze(0))
        return (w * g_stale).sum(dim=(-1, -2))

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return rms(stacked[0] - self.w_star.unsqueeze(0))
