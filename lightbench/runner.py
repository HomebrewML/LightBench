"""Global-efficiency racing runner with interval bisection and dominance pruning."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from lightbench.hpo import HPOConfig, evaluate_probe
from lightbench.optim import OptimizerSpec, resolve_optimizer
from lightbench.scoring import BenchmarkResult, cell_bracket
from lightbench.task import Task, TaskSuite, get_template
from lightbench.task import suite as default_suite
from lightbench.types import CellKey, ProbeRecord, dtype_name, resolve_dtype


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Configuration for the global-efficiency racing scheduler."""

    mode: str = "rank"  # "rank" | "best" | "full"
    top_k: int = 1
    tol: float = 0.05
    max_eval_width: float = 0.04  # on 0..1 scale (4.0 points on 0..100)
    weight_by: str = "family"
    agg: str = "mean"
    p: float = 0.5
    seeds: int = 1
    step_scale: float = 1.0
    weight_decay: float = 0.0
    max_probes: int | None = None
    timeout_seconds: float | None = None
    hpo: HPOConfig = field(default_factory=HPOConfig)
    cache_path: str | Path | None = None
    verbose: bool = True


def next_difficulty(lo: float, hi: float, last_probe: ProbeRecord | None) -> float:
    """Choose the next continuous difficulty in ``[lo, hi]`` with boundary shortcuts."""
    if last_probe is None and lo <= 0.0 and hi >= 1.0:
        return 0.5
    # Boundary shortcut: hopeless near 0 -> test exact floor 0.0 immediately.
    if lo <= 0.0 and hi <= 0.25 and last_probe is not None and not last_probe.solved and last_probe.progress < 0.05:
        return 0.0
    # Boundary shortcut: effortlessly solved near 1 -> test exact ceiling 1.0 immediately.
    if (
        hi >= 1.0
        and lo >= 0.75
        and last_probe is not None
        and last_probe.solved
        and last_probe.steps_used <= 0.25 * max(last_probe.steps_budget, 1)
    ):
        return 1.0
    return 0.5 * (lo + hi)


def _cell_weights(expected_cells: Sequence[CellKey], task_map: dict[str, Task], weight_by: str) -> dict[CellKey, float]:
    by_opt: dict[str, list[CellKey]] = defaultdict(list)
    for c in expected_cells:
        by_opt[c[0]].append(c)

    weights: dict[CellKey, float] = {}
    for cells in by_opt.values():
        if weight_by == "task":
            w = 1.0 / len(cells)
            for c in cells:
                weights[c] = w
        else:
            fam_counts: dict[str, int] = defaultdict(int)
            for c in cells:
                fam_counts[task_map[c[1]].meta.family] += 1
            n_fam = len(fam_counts)
            for c in cells:
                fam = task_map[c[1]].meta.family
                weights[c] = 1.0 / (n_fam * fam_counts[fam])
    return weights


def _update_statuses(
    opt_names: Sequence[str],
    brackets_100: dict[str, tuple[float, float, float]],
    active_refinable: dict[str, bool],
    statuses: dict[str, str],
    cfg: RunConfig,
) -> None:
    """Update settled / pruned statuses using exact deterministic evaluation intervals."""
    max_width_100 = cfg.max_eval_width * 100.0
    for name in opt_names:
        if statuses[name] != "active":
            continue
        lo, _mid, hi = brackets_100[name]
        if (hi - lo) <= max_width_100 or not active_refinable[name]:
            statuses[name] = "settled"

    if cfg.mode == "full" or len(opt_names) < 2:
        return

    lows = {n: brackets_100[n][0] for n in opt_names}
    highs = {n: brackets_100[n][2] for n in opt_names}

    if cfg.mode == "best":
        k = max(1, min(cfg.top_k, len(opt_names)))
        l_k = sorted(lows.values(), reverse=True)[k - 1]
        for name in opt_names:
            if statuses[name] == "active" and highs[name] < l_k:
                statuses[name] = "pruned_dominated"
        return

    if cfg.mode == "rank":
        l_max = max(lows.values())
        for name in opt_names:
            if statuses[name] != "active":
                continue
            lo, hi = lows[name], highs[name]
            disjoint_from_all = all(hi < lows[other] or lo > highs[other] for other in opt_names if other != name)
            if disjoint_from_all and hi < l_max:
                statuses[name] = "pruned_separated"
        return

    raise ValueError(f"Unknown mode='{cfg.mode}'. Expected 'rank', 'best', or 'full'.")


def _warm_anchors(probes: Sequence[ProbeRecord], target_d: float) -> list[dict[str, float]]:
    if not probes:
        return []
    ordered = sorted(
        (p for p in probes if p.hparams),
        key=lambda p: (not p.solved, abs(p.difficulty - target_d)),
    )
    return [p.hparams for p in ordered[:3]]


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@contextmanager
def _cpu_single_thread(device: torch.device):
    """Avoid OpenMP barrier overhead on small batched CPU tensors (up to 40x speedup)."""
    if device.type != "cpu":
        yield
        return
    prev = torch.get_num_threads()
    if prev == 1:
        yield
        return
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _append_cache(path: Path, header: dict[str, Any], probe: ProbeRecord, wrote_header: bool) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if wrote_header else "w"
    with path.open(mode, encoding="utf-8") as f:
        if not wrote_header:
            f.write(json.dumps(header) + "\n")
        f.write(json.dumps(probe.to_dict()) + "\n")
    return True


def run(
    optimizers: Sequence[str | type[torch.optim.Optimizer] | Callable[..., torch.optim.Optimizer] | OptimizerSpec],
    tasks: TaskSuite | Iterable[Task | str] | None = None,
    *,
    dtypes: Sequence[str | torch.dtype] = ("float32",),
    device: str | torch.device = "auto",
    config: RunConfig | None = None,
    probe_fn: Callable[..., ProbeRecord] | None = None,
) -> BenchmarkResult:
    """Run LightBench 2.0 with global interval racing, batching, caching, and pruning."""
    cfg = config if config is not None else RunConfig()
    if cfg.mode not in ("rank", "best", "full"):
        raise ValueError(f"Unknown mode='{cfg.mode}'. Expected 'rank', 'best', or 'full'.")

    dev = _resolve_device(device)
    resolved_dtypes = tuple(resolve_dtype(d) or torch.float32 for d in dtypes)
    if not resolved_dtypes:
        raise ValueError("At least one dtype must be provided.")

    opt_specs = [resolve_optimizer(o, weight_decay=cfg.weight_decay) for o in optimizers]
    if not opt_specs:
        raise ValueError("At least one optimizer must be provided.")
    opt_map = {s.name: s for s in opt_specs}
    opt_names = [s.name for s in opt_specs]
    if len(opt_map) != len(opt_specs):
        raise ValueError(f"Duplicate optimizer names: {opt_names}")

    if tasks is None:
        task_suite = default_suite()
    elif isinstance(tasks, TaskSuite):
        task_suite = tasks
    else:
        from lightbench.task import get_task

        task_suite = TaskSuite(get_task(t) if isinstance(t, str) else t for t in tasks)

    # Filter each (task, dtype) pair by declared dtype support.
    task_map = {t.meta.name: t for t in task_suite.tasks}
    task_meta = {t.meta.name: t.meta.to_dict() for t in task_suite.tasks}
    expected_cells: list[CellKey] = []
    for opt_name in opt_names:
        for t in task_suite.tasks:
            for dt in resolved_dtypes:
                if dt in t.meta.supported_dtypes:
                    for seed in range(cfg.seeds):
                        expected_cells.append((opt_name, t.meta.name, dtype_name(dt), seed))

    if not expected_cells:
        raise ValueError("No compatible (optimizer, task, dtype) cells to run.")

    expected_set = set(expected_cells)
    probes: list[ProbeRecord] = []
    cell_probes: dict[CellKey, list[ProbeRecord]] = defaultdict(list)
    statuses: dict[str, str] = {n: "active" for n in opt_names}
    cost_est: dict[str, float] = {t.meta.name: float(t.meta.cost_hint) for t in task_suite.tasks}

    # Optional cache loading: reuse any matching probes from previous runs.
    cache_path = Path(cfg.cache_path) if cfg.cache_path is not None else None
    wrote_header = False
    if cache_path is not None and cache_path.exists():
        loaded = BenchmarkResult.load(cache_path)
        for p in loaded.probes:
            key = (p.optimizer, p.task, p.dtype, p.seed)
            if key in expected_set and abs(p.weight_decay - cfg.weight_decay) <= 1e-12:
                probes.append(p)
                cell_probes[key].append(p)
        wrote_header = True
        if cfg.verbose and probes:
            print(f"[lightbench] Reused {len(probes)} cached probes from {cache_path}")

    cell_w = _cell_weights(expected_cells, task_map, cfg.weight_by)
    by_opt_cells: dict[str, list[CellKey]] = defaultdict(list)
    for c in expected_cells:
        by_opt_cells[c[0]].append(c)

    exec_probe = probe_fn if probe_fn is not None else evaluate_probe
    t_start = time.perf_counter()
    new_probes = 0

    header = {
        "__lightbench__": "2.0",
        "expected_cells": [list(c) for c in expected_cells],
        "task_meta": task_meta,
        "statuses": statuses,
    }

    with _cpu_single_thread(dev):
        while True:
            # Compute deterministic brackets quickly from current cell intervals.
            brackets_cell: dict[CellKey, tuple[float, float]] = {
                c: cell_bracket(cell_probes[c]) for c in expected_cells
            }
            result_view = BenchmarkResult(probes, expected_cells, task_meta, statuses)
            brackets_100 = result_view.eval_brackets(weight_by=cfg.weight_by, agg=cfg.agg, p=cfg.p)

            refinable: dict[str, list[CellKey]] = {}
            active_refinable: dict[str, bool] = {}
            for name in opt_names:
                cells_o = [c for c in by_opt_cells[name] if (brackets_cell[c][1] - brackets_cell[c][0]) > cfg.tol]
                refinable[name] = cells_o
                active_refinable[name] = bool(cells_o)

            _update_statuses(opt_names, brackets_100, active_refinable, statuses, cfg)

            active_opts = [n for n in opt_names if statuses[n] == "active" and refinable[n]]
            if not active_opts:
                break
            if cfg.max_probes is not None and new_probes >= cfg.max_probes:
                break
            if cfg.timeout_seconds is not None and (time.perf_counter() - t_start) >= cfg.timeout_seconds:
                break

            # Compute urgency per active optimizer (LUCB overlap bonus).
            lows = {n: brackets_100[n][0] for n in opt_names}
            highs = {n: brackets_100[n][2] for n in opt_names}
            leader = max(active_opts, key=lambda n: (highs[n], lows[n]))
            overlap_count: dict[str, int] = {}
            for n in active_opts:
                ov = sum(
                    1 for other in opt_names if other != n and not (highs[n] < lows[other] or lows[n] > highs[other])
                )
                overlap_count[n] = ov

            # Pick highest-value cell per unit estimated wall-clock cost.
            best_cell: CellKey | None = None
            best_priority = -1.0
            for n in active_opts:
                urgency = 1.0 + float(overlap_count[n])
                if n == leader or (n != leader and not (highs[n] < lows[leader] or lows[n] > highs[leader])):
                    urgency += 2.0
                for c in refinable[n]:
                    lo, hi = brackets_cell[c]
                    gain = cell_w[c] * (hi - lo) * 0.5
                    priority = urgency * gain / max(cost_est[c[1]], 1e-3)
                    if priority > best_priority:
                        best_priority = priority
                        best_cell = c

            assert best_cell is not None
            opt_name, task_name, dt_str, seed = best_cell
            lo, hi = brackets_cell[best_cell]
            plist = cell_probes[best_cell]
            last_probe = plist[-1] if plist else None
            d_next = next_difficulty(lo, hi, last_probe)
            dt = resolve_dtype(dt_str) or torch.float32
            task = task_map[task_name]
            steps = max(cfg.hpo.check_every, round(task.meta.default_steps * cfg.step_scale))

            template = get_template(task, d_next, dev, dt, seed)
            warm = _warm_anchors(plist, d_next)
            rec = exec_probe(
                opt_map[opt_name],
                template,
                steps=steps,
                hpo=cfg.hpo,
                warm_starts=warm,
                weight_decay=cfg.weight_decay,
                seed=seed * 10_000 + len(plist) * 31,
            )

            probes.append(rec)
            cell_probes[best_cell].append(rec)
            new_probes += 1
            # Update EMA wall-clock cost estimate for this task.
            prev_cost = cost_est[task_name]
            obs_cost = max(rec.wall_seconds, 1e-3)
            cost_est[task_name] = 0.7 * prev_cost + 0.3 * obs_cost if len(probes) > 1 else obs_cost

            if cache_path is not None:
                header["statuses"] = statuses
                wrote_header = _append_cache(cache_path, header, rec, wrote_header)

            if cfg.verbose:
                mark = "✓" if rec.solved else "✗"
                print(
                    f"[{new_probes:3d}] {opt_name} | {task_name} ({dt_str}) d={rec.difficulty:.3f} "
                    f"({rec.difficulty_desc}) {mark} prog={rec.progress:.2f} {rec.wall_seconds:.2f}s"
                )

    final_result = BenchmarkResult(probes, expected_cells, task_meta, statuses)
    if cache_path is not None and not wrote_header:
        final_result.save(cache_path)
    return final_result
