"""Tests for global-efficiency racing runner, dominance pruning, monotonicity, and caching."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from lightbench.runner import RunConfig, run
from lightbench.task import suite
from lightbench.types import ProbeRecord


def _synthetic_probe_fn(thresholds: dict[str, dict[str, float]], call_log: list[tuple[str, str, float]]):
    def _fn(opt_spec, template, *, steps, hpo, warm_starts, weight_decay, seed):
        tname = template.task.meta.name
        d = template.difficulty
        call_log.append((opt_spec.name, tname, d))
        thr = thresholds[opt_spec.name][tname]
        solved = d <= thr
        return ProbeRecord(
            optimizer=opt_spec.name,
            task=tname,
            family=template.task.meta.family,
            tags=tuple(sorted(template.task.meta.tags)),
            dtype="float32",
            seed=template.seed,
            difficulty=d,
            difficulty_desc=f"d={d:.2f}",
            solved=solved,
            progress=1.0 if solved else 0.1,
            best_metric=0.001 if solved else 0.5,
            init_metric=1.0,
            target_metric=0.01,
            steps_used=steps // 2 if solved else steps,
            steps_budget=steps,
            wall_seconds=0.01,
            hparams={"lr": 0.1},
        )

    return _fn


def test_dominance_pruning_stops_weak_optimizer() -> None:
    tasks = suite(tasks=["ill_conditioned", "layer_scale", "rosenbrock", "plateau"])
    # Weak optimizer always fails around 0.2; Strong always solves up to 0.85.
    thresholds = {
        "SGD": {t.meta.name: 0.2 for t in tasks},
        "AdamW": {t.meta.name: 0.85 for t in tasks},
    }
    calls: list[tuple[str, str, float]] = []
    res = run(
        ["SGD", "AdamW"],
        tasks=tasks,
        config=RunConfig(mode="rank", tol=0.05, max_eval_width=0.04, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls),
    )
    assert res.statuses["SGD"] == "pruned_separated"
    assert res.statuses["AdamW"] == "settled"
    # Weak SGD stopped much earlier than full bisection (4 tasks * 5 probes = 20).
    sgd_probes = [c for c in calls if c[0] == "SGD"]
    assert len(sgd_probes) <= 10


def test_monotone_bisection_invariant() -> None:
    tasks = suite(tasks=["ill_conditioned", "rosenbrock"])
    thresholds = {"SGD": {"ill_conditioned": 0.37, "rosenbrock": 0.63}}
    calls: list[tuple[str, str, float]] = []
    res = run(
        ["SGD"],
        tasks=tasks,
        config=RunConfig(mode="full", tol=0.05, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls),
    )
    by_task: dict[str, list[ProbeRecord]] = defaultdict(list)
    for p in res.probes:
        by_task[p.task].append(p)
    for tname, plist in by_task.items():
        pass_max = -1.0
        fail_min = 2.0
        for p in plist:
            # Every new probe must lie strictly inside the previous (pass_max, fail_min) bracket.
            assert pass_max < p.difficulty < fail_min, (
                f"{tname}: violated bracket ({pass_max}, {fail_min}) with {p.difficulty}"
            )
            if p.solved:
                pass_max = max(pass_max, p.difficulty)
            else:
                fail_min = min(fail_min, p.difficulty)


def test_best_mode_top_k_pruning() -> None:
    tasks = suite(tasks=["ill_conditioned", "layer_scale"])
    thresholds = {
        "SGD": {t.meta.name: 0.1 for t in tasks},
        "SGDM": {t.meta.name: 0.8 for t in tasks},
        "AdamW": {t.meta.name: 0.82 for t in tasks},
    }
    calls: list[tuple[str, str, float]] = []
    res = run(
        ["SGD", "SGDM", "AdamW"],
        tasks=tasks,
        config=RunConfig(mode="best", top_k=2, tol=0.05, max_eval_width=0.04, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls),
    )
    assert res.statuses["SGD"] == "pruned_dominated"


def test_cache_reuse_zero_new_probes(tmp_path: Path) -> None:
    tasks = suite(tasks=["ill_conditioned", "layer_scale"])
    cache = tmp_path / "cache.jsonl"
    thresholds = {"SGD": {t.meta.name: 0.55 for t in tasks}}
    calls1: list[tuple[str, str, float]] = []
    run(
        ["SGD"],
        tasks=tasks,
        config=RunConfig(mode="full", tol=0.1, cache_path=cache, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls1),
    )
    assert len(calls1) > 0
    assert cache.exists()

    calls2: list[tuple[str, str, float]] = []
    run(
        ["SGD"],
        tasks=tasks,
        config=RunConfig(mode="full", tol=0.1, cache_path=cache, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls2),
    )
    assert len(calls2) == 0
