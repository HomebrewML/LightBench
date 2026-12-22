"""Non-stationary tracking and exact delayed-gradient tasks."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lightbench.task import Task, TaskState, make_cpu_generator, register
from lightbench.types import TaskMeta


def _rms(x: Tensor) -> Tensor:
    return x.square().mean(dim=-1).sqrt()


@register
class MovingTarget(Task):
    meta = TaskMeta(
        name="moving_target",
        family="non_stationary",
        summary="Track a rotating sinusoidal target; scored by smoothed EMA tracking RMS.",
        tags=frozenset({"convex", "non_stationary", "vector"}),
        default_steps=1024,
        cost_hint=0.7,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"ω={10.0 ** (-3.0 + 2.2 * d):.3g}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.omega = 10.0 ** (-3.0 + 2.2 * difficulty)
        x0 = torch.randn(256, generator=make_cpu_generator(seed, salt=40), dtype=torch.float64)
        self.phi0 = torch.linspace(0.0, 2.0 * math.pi, 256, device=device, dtype=torch.float32)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=0.05)

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        with torch.no_grad():
            err0 = _rms(self.init_params[0] - torch.sin(self.phi0).to(dtype=self.dtype))
        return TaskState(tensors={"ema_err": err0.repeat(n).clone()})

    def _target(self, step: int) -> Tensor:
        return torch.sin(self.phi0 + self.omega * float(step)).to(dtype=self.dtype)

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        x = stacked[0]
        diff = x - self._target(step)
        with torch.no_grad():
            if "ema_err" in state.tensors and state.tensors["ema_err"].shape[0] == x.shape[0]:
                state.tensors["ema_err"] = 0.85 * state.tensors["ema_err"] + 0.15 * _rms(diff.detach())
        return diff.square().mean(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        if "ema_err" in state.tensors and state.tensors["ema_err"].shape[0] == stacked[0].shape[0]:
            return state.tensors["ema_err"].clone()
        return _rms(stacked[0] - self._target(step))


@register
class StaleGradients(Task):
    meta = TaskMeta(
        name="stale_gradients",
        family="non_stationary",
        summary="Mildly ill-conditioned quadratic driven by exact τ-step delayed gradients.",
        tags=frozenset({"convex", "non_stationary", "vector"}),
        default_steps=2048,
        cost_hint=0.8,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"delay={round(2.0 ** (6.0 * d) - 1.0)}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        self.delay = round(2.0 ** (6.0 * difficulty) - 1.0)
        x0 = torch.randn(256, generator=make_cpu_generator(seed, salt=41), dtype=torch.float64)
        self.c = (10.0 ** torch.linspace(-1.0, 0.0, 256, dtype=torch.float64)).to(device=device, dtype=dtype)
        super().__init__(difficulty, device, dtype, seed, (x0,), target_metric=0.02)

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        ring = self.init_params[0].view(1, 1, -1).expand(n, self.delay + 1, -1).clone()
        return TaskState(tensors={"ring": ring})

    def loss_batch(self, stacked: tuple[Tensor, ...], batch: object, step: int, state: TaskState) -> Tensor:
        x = stacked[0]
        buf_len = self.delay + 1
        ring = state.tensors["ring"]
        with torch.no_grad():
            ring[:, step % buf_len, :] = x.detach()
            g_stale = (2.0 / 256.0) * self.c * ring[:, (step - self.delay) % buf_len, :]
        return (x * g_stale).sum(dim=-1)

    def metric_batch(self, stacked: tuple[Tensor, ...], step: int, state: TaskState) -> Tensor:
        return _rms(stacked[0])
