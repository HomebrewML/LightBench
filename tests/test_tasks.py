"""Verify all 25 LightBench 2.0 tasks across dtypes, nonzero gradients, isolation, and closure safety."""

from __future__ import annotations

import math

import pytest
import torch

import lightbench
from lightbench.task import get_template
from lightbench.types import ALL_DTYPES, dtype_name

TASKS = lightbench.available()
DTYPES = (torch.float64, torch.float32, torch.bfloat16, torch.float16)


def test_task_count_families_and_matrix_balance() -> None:
    assert len(TASKS) == 25
    assert "transformer_induction" in TASKS
    assert "batch_size_scaling" in TASKS
    assert "zipf_transformer" in TASKS
    s = lightbench.suite()
    assert set(s.families) == {
        "conditioning",
        "geometry",
        "neural",
        "non_smooth",
        "non_stationary",
        "stochastic",
    }
    matrix_tasks = s.filter(tags=["matrix"])
    assert len(matrix_tasks) >= 20


def test_suite_filtering() -> None:
    assert len(lightbench.suite(families=["conditioning"])) == 6
    assert lightbench.suite(tags=["precision"]).names == ("precision_swamping",)
    assert len(lightbench.suite(tags=["second_order"])) == 3
    assert len(lightbench.suite(exclude_families=["neural"])) == 19
    assert len(lightbench.suite(dtypes=["bf16"])) == 25
    assert len(lightbench.suite(tags=["scale"])) == 2
    convex = lightbench.suite(tags=["convex"])
    assert convex and all("convex" in t.meta.tags for t in convex)


@pytest.mark.parametrize("task_name", TASKS)
@pytest.mark.parametrize("difficulty", (0.0, 0.5, 1.0))
def test_task_init_and_nonzero_grad_float32(task_name: str, difficulty: float) -> None:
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
    max_draws = 32 if "sparse" in task.meta.tags else 1
    total_grad_norm = 0.0
    for draw in range(max_draws):
        for r in replicas:
            for p in r:
                p.grad = None
        batch = tpl.sample_batch(draw, gen)
        stacked = tuple(torch.stack([r[k] for r in replicas], dim=0) for k in range(len(replicas[0])))
        losses = tpl.loss_batch(stacked, batch, draw, state)
        assert losses.shape == (3,)
        assert torch.isfinite(losses).all(), f"{task_name} d={difficulty}: non-finite loss {losses}"
        losses.sum().backward()
        total_grad_norm = 0.0
        for r in replicas:
            for p in r:
                assert p.grad is not None and p.dtype == torch.float32
                assert torch.isfinite(p.grad).all(), f"{task_name} d={difficulty}: non-finite grad"
                total_grad_norm += float(p.grad.float().norm().item())
        if total_grad_norm > 0.0:
            break
    assert total_grad_norm > 0.0, f"{task_name} d={difficulty}: zero total gradient norm in fp32"


@pytest.mark.parametrize("task_name", TASKS)
@pytest.mark.parametrize("dt", DTYPES)
def test_task_multi_dtype_finite_and_nonzero_grad(task_name: str, dt: torch.dtype) -> None:
    task = lightbench.get_task(task_name)
    if dt not in ALL_DTYPES or dt not in task.meta.supported_dtypes:
        pytest.skip(f"{dtype_name(dt)} unsupported")
    for diff in (0.0, 1.0):
        tpl = task.build_template(diff, torch.device("cpu"), dt, seed=1)
        assert math.isfinite(tpl.init_metric)
        replicas = tpl.spawn_replicas(2)
        state = tpl.new_state(2)
        gen = torch.Generator(device="cpu").manual_seed(7)
        max_draws = 32 if "sparse" in task.meta.tags else 1
        total_gn = 0.0
        for draw in range(max_draws):
            for r in replicas:
                for p in r:
                    p.grad = None
            batch = tpl.sample_batch(draw, gen)
            stacked = tuple(torch.stack([r[k] for r in replicas], dim=0) for k in range(len(replicas[0])))
            losses = tpl.loss_batch(stacked, batch, draw, state)
            assert losses.dtype == dt
            assert torch.isfinite(losses).all(), f"{task_name} d={diff} {dtype_name(dt)}: non-finite loss {losses}"
            losses.sum().backward()
            total_gn = 0.0
            for r in replicas:
                for p in r:
                    assert p.dtype == dt
                    assert p.grad is not None and p.grad.dtype == dt
                    assert torch.isfinite(p.grad).all(), f"{task_name} d={diff} {dtype_name(dt)}: non-finite grad"
                    total_gn += float(p.grad.float().norm().item())
            if total_gn > 0.0:
                break
        assert total_gn > 0.0, f"{task_name} d={diff} {dtype_name(dt)}: zero gradient (underflow)"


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

    solo = [torch.nn.Parameter(p.detach().clone()) for p in replicas[0]]
    solo_state = tpl.new_state(1)
    solo_loss = tpl.loss_batch(tuple(p.unsqueeze(0) for p in solo), batch, 0, solo_state)[0]
    solo_loss.backward()
    for p_b, p_s in zip(replicas[0], solo):
        assert p_b.grad is not None and p_s.grad is not None
        assert torch.allclose(p_b.grad, p_s.grad, rtol=1e-5, atol=1e-6)

    if state.tensors:
        state.compact(torch.tensor([0, 1], dtype=torch.long))
        for k, v in state.tensors.items():
            assert v.shape[state.batch_dims.get(k, 0)] == 2


@pytest.mark.parametrize("task_name", ("correlated_noise", "moving_target", "stale_gradients"))
def test_stateful_tasks_closure_double_call_idempotent(task_name: str) -> None:
    tpl = get_template(task_name, 0.5, "cpu", torch.float32, seed=2)
    replicas = tpl.spawn_replicas(2)
    state = tpl.new_state(2)
    gen = torch.Generator(device="cpu").manual_seed(99)
    batch = tpl.sample_batch(0, gen)
    stacked = tuple(torch.stack([r[k] for r in replicas], dim=0) for k in range(len(replicas[0])))
    l1 = tpl.loss_batch(stacked, batch, 0, state).detach().clone()
    l2 = tpl.loss_batch(stacked, batch, 0, state).detach().clone()
    assert torch.allclose(l1, l2, rtol=1e-6, atol=1e-7)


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


def test_batch_size_scaling_effective_steps() -> None:
    tpl0 = get_template("batch_size_scaling", 0.0, "cpu", torch.float32, seed=0)
    tpl1 = get_template("batch_size_scaling", 1.0, "cpu", torch.float32, seed=0)
    assert tpl0.effective_steps(1024) == 1024
    assert tpl1.effective_steps(1024) == 32
    rec = lightbench.evaluate_probe(
        lightbench.resolve_optimizer("AdamW"),
        tpl1,
        steps=1024,
        hpo=lightbench.FixedHPO({"lr": 0.05, "1mbeta1": 0.1, "1mbeta2": 0.01}),
        check_every=32,
        seed=0,
    )
    assert rec.steps_budget == 32
    assert rec.steps_used <= 32
