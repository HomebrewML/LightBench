"""Tests for global-efficiency racing runner, inversion safety, caching, transfer, and workers."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import torch

from lightbench.runner import RunConfig, grid, run
from lightbench.scoring import SCHEMA_VERSION, BenchmarkResult
from lightbench.task import suite
from lightbench.types import ProbeRecord


def _synthetic_probe_fn(thresholds: dict[str, dict[str, float]], call_log: list[tuple[str, str, float]]):
    def _fn(candidate, template, *, steps, hpo, warm_starts, weight_decay, seed):
        tname = template.meta.name
        d = template.difficulty
        call_log.append((candidate.name, tname, d))
        thr = thresholds[candidate.name][tname]
        solved = d <= thr
        return ProbeRecord(
            candidate=candidate.name,
            axes=dict(candidate.axes),
            task=tname,
            family=template.meta.family,
            tags=tuple(sorted(template.meta.tags)),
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
            step_evals=steps,
            configs_tried=1,
            wall_seconds=0.01,
            hparams={"lr": 0.1},
            weight_decay=weight_decay,
        )

    return _fn


def test_dominance_pruning_stops_weak_optimizer() -> None:
    tasks = suite(tasks=["ill_conditioned", "layer_scale", "rosenbrock", "saddle"])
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
    assert len([c for c in calls if c[0] == "SGD"]) <= 10


def test_monotone_bisection_invariant() -> None:
    tasks = suite(tasks=["ill_conditioned", "rosenbrock"])
    thresholds = {"SGD": {"ill_conditioned": 0.37, "rosenbrock": 2.4}}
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
        fail_min = math.inf
        for p in plist:
            assert pass_max < p.difficulty < fail_min, (
                f"{tname}: violated bracket ({pass_max}, {fail_min}) with {p.difficulty}"
            )
            if p.solved:
                pass_max = max(pass_max, p.difficulty)
            else:
                fail_min = min(fail_min, p.difficulty)


def test_unbounded_exponential_bracketing_and_max_d_guard(tmp_path: Path) -> None:
    tasks = suite(tasks=["ill_conditioned"])
    max_d = tasks.tasks[0].meta.max_d
    assert max_d == 4.0
    thresholds = {
        "AdamW": {"ill_conditioned": 2.4},
        "RMSprop": {"ill_conditioned": math.inf},
        "SGD": {"ill_conditioned": 0.2},
    }
    # 1. Full mode: AdamW brackets 2.4 via powers of 2 and stops at relative tolerance; RMSprop caps at max_d.
    calls_full: list[tuple[str, str, float]] = []
    res_full = run(
        ["AdamW", "RMSprop"],
        tasks=tasks,
        config=RunConfig(mode="full", tol=0.05, max_eval_width=0.04, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls_full),
    )
    adam_ds = [d for c, _t, d in calls_full if c == "AdamW"]
    assert adam_ds[:4] == [0.5, 1.0, 2.0, 4.0]
    summaries = {s.candidate: s for s in res_full.cell_summaries()}
    assert summaries["AdamW"].lo <= 2.4 <= summaries["AdamW"].hi
    assert (summaries["AdamW"].hi - summaries["AdamW"].lo) <= 0.05 * max(1.0, summaries["AdamW"].lo)
    assert summaries["RMSprop"].lo == max_d and summaries["RMSprop"].hi == max_d
    assert res_full.statuses["AdamW"] == "settled"
    assert res_full.statuses["RMSprop"] == "settled"

    # 2. Rank mode: weaker bounded candidates prune cleanly once leader climbs past them.
    calls: list[tuple[str, str, float]] = []
    res = run(
        ["AdamW", "RMSprop", "SGD"],
        tasks=tasks,
        config=RunConfig(mode="rank", tol=0.05, max_eval_width=0.04, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls),
    )
    assert res.statuses["SGD"] == "pruned_separated"
    assert res.statuses["AdamW"] == "pruned_separated"
    assert res.statuses["RMSprop"] == "settled"

    # Incompatible schema cache file is ignored rather than silently polluting a run.
    stale_schema = tmp_path / "stale_schema.jsonl"
    old_p = _synthetic_probe_fn({"SGD": {"ill_conditioned": 0.9}}, [])(
        grid(["SGD"])[0],
        tasks.tasks[0].build_template(0.9, torch.device("cpu"), torch.float32, 0),
        steps=100,
        hpo=None,
        warm_starts=(),
        weight_decay=0.0,
        seed=0,
    )
    stale_schema.write_text(
        json.dumps({"__lightbench__": "0", "task_meta": {"ill_conditioned": {"family": "conditioning"}}})
        + "\n"
        + json.dumps(old_p.to_dict())
        + "\n",
        encoding="utf-8",
    )
    calls_fresh: list[tuple[str, str, float]] = []
    run(
        ["SGD"],
        tasks=tasks,
        config=RunConfig(mode="full", tol=0.2, cache_path=stale_schema, verbose=False),
        probe_fn=_synthetic_probe_fn({"SGD": {"ill_conditioned": 0.2}}, calls_fresh),
    )
    assert len(calls_fresh) > 0
    loaded_fresh = BenchmarkResult.load(stale_schema)
    assert loaded_fresh.schema_version == SCHEMA_VERSION
    assert loaded_fresh.env["torch"] == torch.__version__


def test_non_monotone_inversion_terminates_without_loop() -> None:
    tasks = suite(tasks=["ill_conditioned"])
    # Return True above 0.5 and False at or below 0.5 (inverted!).
    seen_calls: list[float] = []

    def _inverted_probe(candidate, template, *, steps, hpo, warm_starts, weight_decay, seed):
        d = template.difficulty
        seen_calls.append(round(d, 6))
        solved = d >= 0.5
        return ProbeRecord(
            candidate=candidate.name,
            axes=dict(candidate.axes),
            task=template.meta.name,
            family=template.meta.family,
            tags=tuple(sorted(template.meta.tags)),
            seed=template.seed,
            difficulty=d,
            difficulty_desc=f"d={d:.2f}",
            solved=solved,
            progress=1.0 if solved else 0.1,
            best_metric=0.001 if solved else 0.5,
            init_metric=1.0,
            target_metric=0.01,
            steps_used=steps,
            steps_budget=steps,
            step_evals=steps,
            configs_tried=1,
            wall_seconds=0.01,
            hparams={"lr": 0.1},
        )

    res = run(
        ["SGD"],
        tasks=tasks,
        config=RunConfig(mode="full", tol=0.05, max_cell_probes=8, verbose=False),
        probe_fn=_inverted_probe,
    )
    assert res.statuses["SGD"] == "settled"
    assert len(seen_calls) <= 8
    assert len(seen_calls) == len(set(seen_calls))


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


def test_cache_reuse_and_status_persistence(tmp_path: Path) -> None:
    tasks = suite(tasks=["ill_conditioned", "layer_scale"])
    cache = tmp_path / "cache.jsonl"
    thresholds = {"SGD": {t.meta.name: 0.55 for t in tasks}}
    calls1: list[tuple[str, str, float]] = []
    res1 = run(
        ["SGD"],
        tasks=tasks,
        config=RunConfig(mode="full", tol=0.1, cache_path=cache, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls1),
    )
    assert len(calls1) > 0
    assert res1.statuses["SGD"] == "settled"

    loaded = BenchmarkResult.load(cache)
    assert loaded.statuses["SGD"] == "settled"

    calls2: list[tuple[str, str, float]] = []
    run(
        ["SGD"],
        tasks=tasks,
        config=RunConfig(mode="full", tol=0.1, cache_path=cache, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls2),
    )
    assert len(calls2) == 0

    # Mismatched run_fingerprint (e.g. lr_only=True vs False) ignores incompatible cache cleanly.
    calls3: list[tuple[str, str, float]] = []
    res3 = run(
        ["SGD"],
        tasks=tasks,
        config=RunConfig(mode="full", tol=0.1, lr_only=True, cache_path=cache, verbose=False),
        probe_fn=_synthetic_probe_fn(thresholds, calls3),
    )
    assert len(calls3) > 0
    assert res3.run_fingerprint is not None and res3.run_fingerprint["lr_only"] is True


def test_transfer_hpo_and_parallel_workers() -> None:
    src_cand = grid(["AdamW"])[0]
    dst_cand = grid(["AdamW"], hpos=[f"transfer:{src_cand.name}"])[0]
    assert dst_cand.hpo.source == src_cand.name

    res = run(
        [src_cand, dst_cand],
        tasks=["ill_conditioned"],
        device="cpu",
        config=RunConfig(mode="full", tol=0.35, step_scale=0.125, workers=1, verbose=False),
    )
    assert len(res.probes) >= 2
    assert any(p.candidate == dst_cand.name for p in res.probes)

    res_par = run(
        ["SGD", "AdamW"],
        tasks=["ill_conditioned", "rosenbrock"],
        device="cpu",
        config=RunConfig(mode="full", tol=0.4, step_scale=0.125, workers=2, verbose=False),
    )
    assert res_par.statuses["SGD"] == "settled"
    assert res_par.statuses["AdamW"] == "settled"
    assert len(res_par.probes) >= 4


def test_grid_and_run_schedules() -> None:
    cands = grid(["AdamW"], schedules=["constant", "cosine"])
    assert [c.name for c in cands] == ["AdamW@constant", "AdamW@cosine"]
    assert [c.axes["schedule"] for c in cands] == ["constant", "cosine"]

    res = run(
        cands,
        tasks=["ill_conditioned"],
        device="cpu",
        config=RunConfig(mode="full", tol=0.45, step_scale=0.125, verbose=False),
    )
    assert res.schedules == ("constant", "cosine")
    assert len(res.filter(schedules=["cosine"]).probes) >= 1
    assert {r.group for r in res.aggregate(group_by="schedule", n_boot=0)} == {"constant", "cosine"}


def test_grid_and_run_modifiers() -> None:
    cands = grid(["AdamW"], clips=["none", "norm1"], emas=["none", "ema99"])
    assert len(cands) == 4
    assert cands[0].name == "AdamW[clip:none,ema:none]"
    assert cands[-1].name == "AdamW[clip:norm1,ema:ema99]"
    assert cands[-1].axes["clip"] == "norm1"
    assert cands[-1].axes["ema"] == "ema99"

    res = run(
        [cands[0], cands[-1]],
        tasks=["ill_conditioned"],
        device="cpu",
        config=RunConfig(mode="full", tol=0.45, step_scale=0.125, verbose=False),
    )
    assert res.clips == ("none", "norm1")
    assert res.emas == ("ema99", "none")
    assert len(res.filter(clips=["norm1"]).probes) >= 1
    assert len(res.filter(emas=["ema99"]).probes) >= 1
