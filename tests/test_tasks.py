"""Verify all 24 LightBench 2.0 tasks across dtypes, gradients, isolation, and compaction."""

from __future__ import annotations

import math

import pytest
import torch

import lightbench
from lightbench.task import get_template
from lightbench.types import ALL_DTYPES, dtype_name

TASKS = lightbench.available()
DTYPES = (torch.float64, torch.float32, torch.bfloat16, torch.float16)


def test_task_count_and_families() -> None:
    assert len(TASKS) == 24
    s = lightbench.suite()
    assert set(s.families) == {
        "conditioning",
        "geometry",
        "neural",
        "non_smooth",
        "non_stationary",
        "stochastic",
    }


def test_suite_filtering() -> None:
    cond = lightbench.suite(families=["conditioning"])
    assert len(cond) == 6
    prec = lightbench.suite(tags=["precision"])
    assert prec.names == ("precision_swamping",)
    convex = lightbench.suite(tags=["convex"])
    assert len(convex) > 0
    assert all("convex" in t.meta.tags for t in convex)
    no_neural = lightbench.suite(exclude_families=["neural"])
    assert len(no_neural) == 20
    bf16 = lightbench.suite(dtypes=["bf16"])
    assert len(bf16) == 24


@pytest.mark.parametrize("task_name", TASKS)
@pytest.mark.parametrize("difficulty", (0.0, 0.5, 1.0))
def test_task_init_and_grad_float32(task_name: str, difficulty: float) -> None:
    task = lightbench.get_task(task_name)
    assert isinstance(task.describe_difficulty(difficulty), str)
    tpl = task.build_template(difficulty, torch.device("cpu"), torch.float32, seed=0)
    assert math.isfinite(tpl.init_metric)
    assert tpl.init_metric > tpl.target_metric, (
        f"{task_name} d={difficulty}: init={tpl.init_metric} <= target={tpl.target_metric}"
    )

    replicas = tpl.spawn_replicas(3)
    state = tpl.new_state(3)
    gen = torch.Generator(device="cpu").manual_seed(42)
    batch = tpl.sample_batch(0, gen)
    stacked = tuple(torch.stack([r[k] for r in replicas], dim=0) for k in range(len(replicas[0])))
    losses = tpl.loss_batch(stacked, batch, 0, state)
    assert losses.shape == (3,)
    assert torch.isfinite(losses).all(), f"{task_name} d={difficulty}: non-finite loss {losses}"
    losses.sum().backward()
    for r in replicas:
        for p in r:
            assert p.grad is not None
            assert p.dtype == torch.float32
            assert torch.isfinite(p.grad).all(), f"{task_name} d={difficulty}: non-finite grad"


@pytest.mark.parametrize("task_name", TASKS)
@pytest.mark.parametrize("dt", DTYPES)
def test_task_multi_dtype_finite(task_name: str, dt: torch.dtype) -> None:
    task = lightbench.get_task(task_name)
    if dt not in ALL_DTYPES or dt not in task.meta.supported_dtypes:
        pytest.skip(f"{dtype_name(dt)} unsupported")
    tpl = task.build_template(0.5, torch.device("cpu"), dt, seed=1)
    assert math.isfinite(tpl.init_metric)
    replicas = tpl.spawn_replicas(2)
    state = tpl.new_state(2)
    gen = torch.Generator(device="cpu").manual_seed(7)
    batch = tpl.sample_batch(0, gen)
    stacked = tuple(torch.stack([r[k] for r in replicas], dim=0) for k in range(len(replicas[0])))
    losses = tpl.loss_batch(stacked, batch, 0, state)
    assert losses.dtype == dt
    assert torch.isfinite(losses).all(), f"{task_name} {dtype_name(dt)}: non-finite loss {losses}"
    losses.sum().backward()
    for r in replicas:
        for p in r:
            assert p.dtype == dt
            assert p.grad is not None and p.grad.dtype == dt
            assert torch.isfinite(p.grad).all(), f"{task_name} {dtype_name(dt)}: non-finite grad"


@pytest.mark.parametrize("task_name", TASKS)
def test_batched_replica_isolation_and_nan_safety(task_name: str) -> None:
    tpl = get_template(task_name, 0.5, "cpu", torch.float32, seed=3)
    replicas = tpl.spawn_replicas(3)
    with torch.no_grad():
        replicas[0][0].add_(0.13)
        replicas[2][0].fill_(float("nan"))
    state = tpl.new_state(3)
    gen = torch.Generator(device="cpu").manual_seed(11)
    batch = tpl.sample_batch(0, gen)
    stacked = tuple(torch.stack([r[k] for r in replicas], dim=0) for k in range(len(replicas[0])))
    losses = tpl.loss_batch(stacked, batch, 0, state)
    losses.sum().backward()

    # Replica 0 gradient must match standalone single-replica gradient bit-for-bit (within fp32 reduction tol).
    solo = [torch.nn.Parameter(p.detach().clone()) for p in replicas[0]]
    solo_state = tpl.new_state(1)
    solo_loss = tpl.loss_batch(tuple(p.unsqueeze(0) for p in solo), batch, 0, solo_state)[0]
    solo_loss.backward()
    for p_b, p_s in zip(replicas[0], solo):
        assert p_b.grad is not None and p_s.grad is not None
        assert torch.allclose(p_b.grad, p_s.grad, rtol=1e-5, atol=1e-6)

    # Test TaskState.compact works cleanly when dropping replica 2.
    if state.tensors:
        state.compact(torch.tensor([0, 1], dtype=torch.long))
        for k, v in state.tensors.items():
            assert v.shape[state.batch_dims.get(k, 0)] == 2


def test_continual_plasticity_respects_steps() -> None:
    tpl = get_template("continual_plasticity", 0.0, "cpu", torch.float32, seed=0)
    state = tpl.new_state(2, steps=200)
    assert state.shared["phase_len"] == 100
    assert tpl._phase(50, state) == 0
    assert tpl._phase(150, state) == 1
    stacked = tuple(torch.stack([p, p], dim=0) for p in tpl.init_params)
    assert tpl.metric_batch(stacked, 50, state)[0].item() >= 1.0
    m150 = tpl.metric_batch(stacked, 150, state)[0].item()
    with torch.no_grad():
        pred = tpl._forward(stacked, tpl.x_val)
        mse1 = (pred - tpl.y_vals[1].unsqueeze(0)).square().mean(dim=(-1, -2))[0].item()
    assert abs(m150 - mse1) < 1e-5


def test_template_lru_cache() -> None:
    a = get_template("ill_conditioned", 0.5, "cpu", torch.float32, seed=0)
    b = get_template("ill_conditioned", 0.5, "cpu", torch.float32, seed=0)
    assert a is b
