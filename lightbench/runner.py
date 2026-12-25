"""Global-efficiency racing runner, Candidate grid builder, caching, transfer, and parallelism."""

from __future__ import annotations

import importlib.metadata as _md
import itertools
import json
import math
import multiprocessing as mp
import platform
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from lightbench.hpo import HPO, HPOConfig, TransferHPO, evaluate_probe, resolve_hpo
from lightbench.modifiers import ClipSpec, EMASpec, resolve_clip, resolve_ema
from lightbench.optim import OptimizerSpec, normalize_storage, resolve_optimizer
from lightbench.precision import PrecisionSpec, resolve_precision
from lightbench.schedule import ScheduleSpec, resolve_schedule
from lightbench.scoring import SCHEMA_VERSION, BenchmarkResult, cell_bracket
from lightbench.task import Task, TaskSuite, get_template
from lightbench.task import suite as default_suite
from lightbench.types import Candidate, CellKey, ProbeRecord


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Configuration for the global-efficiency racing scheduler."""

    mode: str = "rank"  # "rank" | "best" | "full"
    top_k: int = 1
    tol: float = 0.05
    max_eval_width: float = 0.04  # relative raw-d width: (hi - lo) <= max_eval_width * max(1, lo)
    max_cell_probes: int = 12
    weight_by: str = "family"
    agg: str = "geomean"
    p: float = 0.5
    seeds: int = 1
    step_scale: float = 1.0
    weight_decay: float = 0.0
    tune_weight_decay: bool = False
    lr_only: bool = False
    confirm_stochastic: bool = True
    max_trial_seconds: float | None = None
    workers: int = 1
    max_probes: int | None = None
    timeout_seconds: float | None = None
    hpo: HPOConfig = field(default_factory=HPOConfig)
    cache_path: str | Path | None = None
    verbose: bool = True


def grid(
    optimizers: Sequence[str | type[torch.optim.Optimizer] | Callable[..., torch.optim.Optimizer] | OptimizerSpec],
    *,
    hpos: Sequence[str | HPO | HPOConfig] = ("zoom_sha",),
    precisions: Sequence[str | torch.dtype | PrecisionSpec] = ("float32",),
    storages: Sequence[str] = ("float32",),
    schedules: Sequence[str | ScheduleSpec] = ("constant",),
    clips: Sequence[str | ClipSpec] = ("none",),
    emas: Sequence[str | EMASpec] = ("none",),
    weight_decay: float = 0.0,
    tune_weight_decay: bool = False,
    lr_only: bool = False,
    hpo_cfg: HPOConfig | None = None,
    budget: float | None = None,
    extra_axes: dict[str, str] | None = None,
) -> list[Candidate]:
    """Expand a Cartesian product of optimizers, HPOs, precisions, storages, schedules, clips, and EMAs."""
    hpo_objs = [resolve_hpo(h, budget=budget, hpo_cfg=hpo_cfg) for h in hpos]
    prec_objs = [resolve_precision(p) for p in precisions]
    norm_storages = [normalize_storage(s) for s in storages]
    sched_objs = [resolve_schedule(s) for s in schedules]
    clip_objs = [resolve_clip(c) for c in clips]
    ema_objs = [resolve_ema(e) for e in emas]

    vary_hpo = len(hpo_objs) > 1 or any(h.name != "zoom_sha" for h in hpo_objs)
    vary_prec = len(prec_objs) > 1 or any(p.name != "float32" for p in prec_objs)
    vary_storage = len(norm_storages) > 1 or any(s != "float32" for s in norm_storages)
    vary_sched = len(sched_objs) > 1 or any(s.name != "constant" for s in sched_objs)
    vary_clip = len(clip_objs) > 1 or any(c.name != "none" for c in clip_objs)
    vary_ema = len(ema_objs) > 1 or any(e.name != "none" for e in ema_objs)

    def _format_name(
        opt_name: str,
        hpo_name: str,
        prec_name: str,
        stor_name: str,
        sched_name: str,
        clip_name: str,
        ema_name: str,
        force_all: bool = False,
    ) -> str:
        label = opt_name
        tags: list[str] = []
        if force_all or vary_prec:
            tags.append(prec_name)
        if force_all or vary_storage:
            tags.append(f"s:{stor_name}" if (force_all or vary_prec) else stor_name)
        if force_all or vary_clip:
            tags.append(f"clip:{clip_name}")
        if force_all or vary_ema:
            tags.append(f"ema:{ema_name}")
        if tags:
            label = f"{label}[{','.join(tags)}]"
        if force_all or vary_sched:
            label = f"{label}@{sched_name}"
        if force_all or vary_hpo:
            label = f"{label}/{hpo_name}"
        return label

    raw_items: list[tuple[OptimizerSpec, HPO, PrecisionSpec, str, ScheduleSpec, ClipSpec, EMASpec, str]] = []
    seen_names: set[str] = set()
    collisions = False
    for opt_in, hpo_obj, prec_obj, stor, sched_obj, clip_obj, ema_obj in itertools.product(
        optimizers, hpo_objs, prec_objs, norm_storages, sched_objs, clip_objs, ema_objs
    ):
        opt_spec = resolve_optimizer(
            opt_in,
            weight_decay=weight_decay,
            storage=stor,
            tune_weight_decay=tune_weight_decay,
            lr_only=lr_only,
        )
        name = _format_name(
            opt_spec.name,
            hpo_obj.name,
            prec_obj.name,
            stor,
            sched_obj.name,
            clip_obj.name,
            ema_obj.name,
        )
        if name in seen_names:
            collisions = True
        seen_names.add(name)
        raw_items.append((opt_spec, hpo_obj, prec_obj, stor, sched_obj, clip_obj, ema_obj, name))

    out: list[Candidate] = []
    for opt_spec, hpo_obj, prec_obj, stor, sched_obj, clip_obj, ema_obj, name in raw_items:
        final_name = (
            _format_name(
                opt_spec.name,
                hpo_obj.name,
                prec_obj.name,
                stor,
                sched_obj.name,
                clip_obj.name,
                ema_obj.name,
                force_all=True,
            )
            if collisions
            else name
        )
        axes = {
            "optimizer": opt_spec.name,
            "hpo": hpo_obj.name,
            "precision": prec_obj.name,
            "storage": stor,
            "schedule": sched_obj.name,
            "clip": clip_obj.name,
            "ema": ema_obj.name,
            **(extra_axes or {}),
        }
        out.append(
            Candidate(
                name=final_name,
                optimizer=opt_spec,
                hpo=hpo_obj,
                precision=prec_obj,
                schedule=sched_obj,
                clip=clip_obj,
                ema=ema_obj,
                axes=axes,
            )
        )
    return out


def next_difficulty(lo: float, hi: float, probes: Sequence[ProbeRecord], *, max_d: float | None = None) -> float | None:
    """Choose the next unseen continuous difficulty in ``[0, max_d]`` with exponential upper bracketing."""
    seen = {round(p.difficulty, 6) for p in probes}
    last_probe = probes[-1] if probes else None
    if last_probe is None:
        return min(0.5, max_d) if max_d is not None else 0.5
    if not math.isfinite(hi):
        if max_d is not None and lo >= max_d - 1e-9:
            return None
        cand = max(1.0, lo * 2.0)
        if max_d is not None:
            cand = min(cand, max_d)
        if round(cand, 6) in seen:
            return None
        return cand
    if lo <= 0.0 and hi <= 0.25 and not last_probe.solved and last_probe.progress < 0.05 and 0.0 not in seen:
        return 0.0
    mid = round(0.5 * (lo + hi), 6)
    if mid in seen:
        return None
    return 0.5 * (lo + hi)


def _cell_weights(expected_cells: Sequence[CellKey], task_map: dict[str, Task], weight_by: str) -> dict[CellKey, float]:
    by_cand: dict[str, list[CellKey]] = defaultdict(list)
    for c in expected_cells:
        by_cand[c[0]].append(c)

    weights: dict[CellKey, float] = {}
    for cells in by_cand.values():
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
    cand_names: Sequence[str],
    brackets: dict[str, tuple[float, float, float]],
    active_refinable: dict[str, bool],
    statuses: dict[str, str],
    cfg: RunConfig,
) -> bool:
    """Update settled / pruned statuses using exact deterministic evaluation intervals in raw ``d``."""
    before = dict(statuses)
    for name in cand_names:
        if statuses[name] != "active":
            continue
        lo, _mid, hi = brackets[name]
        settled_width = (cfg.mode != "full") and math.isfinite(hi) and (hi - lo) <= cfg.max_eval_width * max(1.0, lo)
        if settled_width or not active_refinable[name]:
            statuses[name] = "settled"

    if cfg.mode != "full" and len(cand_names) >= 2:
        lows = {n: brackets[n][0] for n in cand_names}
        highs = {n: brackets[n][2] for n in cand_names}
        if cfg.mode == "best":
            k = max(1, min(cfg.top_k, len(cand_names)))
            l_k = sorted(lows.values(), reverse=True)[k - 1]
            for name in cand_names:
                if statuses[name] == "active" and highs[name] < l_k:
                    statuses[name] = "pruned_dominated"
        elif cfg.mode == "rank":
            l_max = max(lows.values())
            for name in cand_names:
                if statuses[name] != "active":
                    continue
                lo, hi = lows[name], highs[name]
                disjoint = all(hi < lows[other] or lo > highs[other] for other in cand_names if other != name)
                if disjoint and hi < l_max:
                    statuses[name] = "pruned_separated"
        else:
            raise ValueError(f"Unknown mode='{cfg.mode}'. Expected 'rank', 'best', or 'full'.")

    return statuses != before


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


def _append_status(path: Path, statuses: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"__lightbench_status__": dict(statuses)}) + "\n")


def _worker_eval_probe(args: tuple[Any, ...]) -> ProbeRecord:
    (
        candidate,
        task_name,
        d_next,
        dev_str,
        compute_dtype,
        seed,
        steps,
        warm,
        weight_decay,
        check_every,
        probe_seed,
        confirm_stochastic,
        max_trial_seconds,
    ) = args
    dev = torch.device(dev_str)
    if dev.type == "cuda":
        torch.cuda.set_device(dev.index if dev.index is not None else 0)
    with _cpu_single_thread(dev):
        template = get_template(task_name, d_next, dev, compute_dtype, seed)
        return evaluate_probe(
            candidate,
            template,
            steps=steps,
            warm_starts=warm,
            weight_decay=weight_decay,
            check_every=check_every,
            seed=probe_seed,
            confirm_stochastic=confirm_stochastic,
            max_trial_seconds=max_trial_seconds,
        )


def _coerce_candidates(
    items: Sequence[Any],
    *,
    hpos: Sequence[str | HPO | HPOConfig] | None,
    precisions: Sequence[str | torch.dtype | PrecisionSpec] | None,
    dtypes: Sequence[str | torch.dtype] | None,
    storages: Sequence[str] | None,
    schedules: Sequence[str | ScheduleSpec] | None,
    clips: Sequence[str | ClipSpec] | None,
    emas: Sequence[str | EMASpec] | None,
    cfg: RunConfig,
) -> list[Candidate]:
    if not items:
        raise ValueError("At least one candidate or optimizer must be provided.")
    if all(isinstance(x, Candidate) for x in items):
        if any(v is not None for v in (hpos, precisions, dtypes, storages, schedules, clips, emas)):
            raise ValueError(
                "Do not pass hpos/precisions/dtypes/storages/schedules/clips/emas when providing explicit Candidate objects."
            )
        return list(items)
    if any(isinstance(x, Candidate) for x in items):
        raise TypeError("Cannot mix Candidate objects with raw optimizer specs in the same sequence.")

    eff_precs = precisions if precisions is not None else (dtypes if dtypes is not None else ("float32",))
    eff_hpos = hpos if hpos is not None else (cfg.hpo,)
    eff_stor = storages if storages is not None else ("float32",)
    eff_sched = schedules if schedules is not None else ("constant",)
    eff_clips = clips if clips is not None else ("none",)
    eff_emas = emas if emas is not None else ("none",)
    return grid(
        items,
        hpos=eff_hpos,
        precisions=eff_precs,
        storages=eff_stor,
        schedules=eff_sched,
        clips=eff_clips,
        emas=eff_emas,
        weight_decay=cfg.weight_decay,
        tune_weight_decay=cfg.tune_weight_decay,
        lr_only=cfg.lr_only,
        hpo_cfg=cfg.hpo,
    )


def _runtime_env(device: torch.device) -> dict[str, str | None]:
    def _pkg_ver(pkg: str) -> str | None:
        try:
            return _md.version(pkg)
        except _md.PackageNotFoundError:
            return None

    return {
        "lightbench": _pkg_ver("lightbench") or "1.0.0",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": _pkg_ver("numpy"),
        "heavyball": _pkg_ver("heavyball"),
        "optuna": _pkg_ver("optuna"),
        "scipy": _pkg_ver("scipy"),
        "device": str(device),
    }


def run(
    candidates: Sequence[
        Candidate | str | type[torch.optim.Optimizer] | Callable[..., torch.optim.Optimizer] | OptimizerSpec
    ],
    tasks: TaskSuite | Iterable[Task | str] | None = None,
    *,
    hpos: Sequence[str | HPO | HPOConfig] | None = None,
    precisions: Sequence[str | torch.dtype | PrecisionSpec] | None = None,
    dtypes: Sequence[str | torch.dtype] | None = None,
    storages: Sequence[str] | None = None,
    schedules: Sequence[str | ScheduleSpec] | None = None,
    clips: Sequence[str | ClipSpec] | None = None,
    emas: Sequence[str | EMASpec] | None = None,
    device: str | torch.device = "auto",
    config: RunConfig | None = None,
    probe_fn: Callable[..., ProbeRecord] | None = None,
) -> BenchmarkResult:
    """Run LightBench with global interval racing, batching, caching, transfer, and parallelism."""
    cfg = config if config is not None else RunConfig()
    if cfg.mode not in ("rank", "best", "full"):
        raise ValueError(f"Unknown mode='{cfg.mode}'. Expected 'rank', 'best', or 'full'.")

    dev = _resolve_device(device)
    cand_list = _coerce_candidates(
        candidates,
        hpos=hpos,
        precisions=precisions,
        dtypes=dtypes,
        storages=storages,
        schedules=schedules,
        clips=clips,
        emas=emas,
        cfg=cfg,
    )
    cand_map = {c.name: c for c in cand_list}
    cand_names = [c.name for c in cand_list]
    if len(cand_map) != len(cand_list):
        raise ValueError(f"Duplicate candidate names: {cand_names}")

    if tasks is None:
        task_suite = default_suite()
    elif isinstance(tasks, TaskSuite):
        task_suite = tasks
    else:
        from lightbench.task import get_task

        task_suite = TaskSuite(get_task(t) if isinstance(t, str) else t for t in tasks)

    task_map = {t.meta.name: t for t in task_suite.tasks}
    task_meta = {t.meta.name: t.meta.to_dict() for t in task_suite.tasks}
    candidate_axes = {c.name: dict(c.axes) for c in cand_list}

    expected_cells: list[CellKey] = []
    for c in cand_list:
        req = c.precision.required_dtypes()
        for t in task_suite.tasks:
            if req.issubset(t.meta.supported_dtypes):
                for seed in range(cfg.seeds):
                    expected_cells.append((c.name, t.meta.name, seed))

    if not expected_cells:
        raise ValueError("No compatible (candidate, task) cells to run.")

    expected_set = set(expected_cells)
    probes: list[ProbeRecord] = []
    cell_probes: dict[CellKey, list[ProbeRecord]] = defaultdict(list)
    statuses: dict[str, str] = {n: "active" for n in cand_names}

    # Map TransferHPO sources so dependents wait until source has probed the matching (task, seed).
    transfer_sources: dict[str, str] = {
        c.name: c.hpo.source for c in cand_list if isinstance(c.hpo, TransferHPO) and c.hpo.source in cand_map
    }
    needed_by_transfer: set[str] = set(transfer_sources.values())

    run_fingerprint = {
        "step_scale": float(cfg.step_scale),
        "weight_decay": float(cfg.weight_decay),
        "tune_weight_decay": bool(cfg.tune_weight_decay),
        "lr_only": bool(cfg.lr_only),
        "confirm_stochastic": bool(cfg.confirm_stochastic),
        "max_trial_seconds": None if cfg.max_trial_seconds is None else float(cfg.max_trial_seconds),
    }

    # Optional cache loading.
    cache_path = Path(cfg.cache_path) if cfg.cache_path is not None else None
    wrote_header = False
    if cache_path is not None and cache_path.exists():
        loaded = BenchmarkResult.load(cache_path)
        fp_ok = loaded.run_fingerprint is None or loaded.run_fingerprint == run_fingerprint
        if loaded.schema_version == SCHEMA_VERSION and fp_ok:
            for p in loaded.probes:
                key = (p.candidate, p.task, p.seed)
                if key in expected_set and abs(p.weight_decay - cfg.weight_decay) <= 1e-12:
                    probes.append(p)
                    cell_probes[key].append(p)
            wrote_header = True
            if cfg.verbose and probes:
                print(f"[lightbench] Reused {len(probes)} cached probes from {cache_path}")
        elif cfg.verbose:
            reason = (
                f"schema {loaded.schema_version} (expected {SCHEMA_VERSION})"
                if loaded.schema_version != SCHEMA_VERSION
                else "incompatible run_fingerprint"
            )
            print(f"[lightbench] Ignoring incompatible cache ({reason}) in {cache_path}; starting fresh.")

    cell_w = _cell_weights(expected_cells, task_map, cfg.weight_by)
    by_cand_cells: dict[str, list[CellKey]] = defaultdict(list)
    for c in expected_cells:
        by_cand_cells[c[0]].append(c)

    cost_est: dict[str, float] = {t.meta.name: float(t.meta.cost_hint) for t in task_suite.tasks}
    task_obs_count: dict[str, int] = defaultdict(int)
    cost_ratios: list[float] = []

    def _effective_cost(task_name: str) -> float:
        if task_obs_count[task_name] > 0:
            return max(cost_est[task_name], 1e-3)
        scale = statistics.median(cost_ratios) if cost_ratios else 1.0
        return max(float(task_map[task_name].meta.cost_hint) * scale, 1e-3)

    t_start = time.perf_counter()
    new_probes = 0
    env_info = _runtime_env(dev)
    header = {
        "__lightbench__": SCHEMA_VERSION,
        "env": env_info,
        "run_fingerprint": run_fingerprint,
        "expected_cells": [list(c) for c in expected_cells],
        "candidate_axes": candidate_axes,
        "task_meta": task_meta,
        "statuses": statuses,
    }

    def _record_probe(rec: ProbeRecord) -> None:
        nonlocal new_probes, wrote_header
        probes.append(rec)
        key = (rec.candidate, rec.task, rec.seed)
        cell_probes[key].append(rec)
        new_probes += 1

        obs = max(rec.wall_seconds, 1e-3)
        cnt = task_obs_count[rec.task]
        cost_est[rec.task] = obs if cnt == 0 else (0.7 * cost_est[rec.task] + 0.3 * obs)
        task_obs_count[rec.task] = cnt + 1
        hint = max(float(task_map[rec.task].meta.cost_hint), 1e-3)
        cost_ratios.append(obs / hint)

        if cache_path is not None:
            header["statuses"] = statuses
            wrote_header = _append_cache(cache_path, header, rec, wrote_header)

        if cfg.verbose:
            mark = "✓" if rec.solved else "✗"
            print(
                f"[{new_probes:3d}] {rec.candidate} | {rec.task} d={rec.difficulty:.3f} "
                f"({rec.difficulty_desc}) {mark} prog={rec.progress:.2f} evals={rec.step_evals} {rec.wall_seconds:.2f}s"
            )

    def _warm_for_cell(cell: CellKey, d_next: float) -> list[dict[str, float]]:
        cand_name, task_name, seed = cell
        if cand_name in transfer_sources:
            src_probes = cell_probes.get((transfer_sources[cand_name], task_name, seed), [])
            return _warm_anchors(src_probes, d_next)
        return _warm_anchors(cell_probes[cell], d_next)

    def _cell_ready(cell: CellKey) -> bool:
        cand_name, task_name, seed = cell
        if cand_name not in transfer_sources:
            return True
        src_key = (transfer_sources[cand_name], task_name, seed)
        return bool(cell_probes.get(src_key))

    use_pool = cfg.workers > 1 and probe_fn is None and dev.type in ("cpu", "cuda")
    if dev.type == "cuda":
        if dev.index is not None:
            free_devs = [str(dev)] * cfg.workers
        else:
            n_gpus = max(1, torch.cuda.device_count())
            free_devs = [f"cuda:{i % n_gpus}" for i in range(cfg.workers)]
    else:
        free_devs = [str(dev)] * cfg.workers
    if dev.type == "cuda" and (not use_pool or dev.index is not None):
        torch.cuda.set_device(dev.index if dev.index is not None else 0)
    executor: ProcessPoolExecutor | None = (
        ProcessPoolExecutor(max_workers=cfg.workers, mp_context=mp.get_context("spawn")) if use_pool else None
    )
    in_flight: dict[Future[ProbeRecord], tuple[CellKey, str]] = {}
    in_flight_cells: set[CellKey] = set()

    def _harvest(done_futs: Iterable[Future[ProbeRecord]]) -> None:
        for fut in done_futs:
            cell, dev_slot = in_flight.pop(fut)
            in_flight_cells.discard(cell)
            free_devs.append(dev_slot)
            _record_probe(fut.result())

    try:
        with _cpu_single_thread(dev):
            while True:
                brackets_cell: dict[CellKey, tuple[float, float, float]] = {
                    c: cell_bracket(cell_probes[c], max_d=task_map[c[1]].meta.max_d) for c in expected_cells
                }
                result_view = BenchmarkResult(probes, expected_cells, task_meta, statuses, candidate_axes)
                brackets = result_view.eval_brackets(weight_by=cfg.weight_by, agg=cfg.agg, p=cfg.p)

                next_d_map: dict[CellKey, float] = {}
                refinable: dict[str, list[CellKey]] = {}
                active_refinable: dict[str, bool] = {}
                for name in cand_names:
                    cells_c: list[CellKey] = []
                    for c in by_cand_cells[name]:
                        lo, hi, _pt = brackets_cell[c]
                        plist = cell_probes[c]
                        settled_cell = math.isfinite(hi) and (hi - lo) <= cfg.tol * max(1.0, lo)
                        if settled_cell or len(plist) >= cfg.max_cell_probes:
                            continue
                        d_next = next_difficulty(lo, hi, plist, max_d=task_map[c[1]].meta.max_d)
                        if d_next is None:
                            continue
                        next_d_map[c] = d_next
                        cells_c.append(c)
                    refinable[name] = cells_c
                    active_refinable[name] = bool(cells_c) or any(c[0] == name for c in in_flight_cells)

                changed = _update_statuses(cand_names, brackets, active_refinable, statuses, cfg)
                if changed and cache_path is not None and wrote_header:
                    _append_status(cache_path, statuses)

                timed_out = cfg.timeout_seconds is not None and (time.perf_counter() - t_start) >= cfg.timeout_seconds
                hit_cap = cfg.max_probes is not None and (new_probes + len(in_flight)) >= cfg.max_probes

                # Build 2-tier prioritized dispatchable queue: bracket unbracketed (hi=inf) cells first.
                ready_candidates: list[tuple[tuple[int, float], CellKey]] = []
                lows = {n: brackets[n][0] for n in cand_names}
                highs = {n: brackets[n][2] for n in cand_names}
                active_cands = [n for n in cand_names if statuses[n] == "active" and refinable[n]]
                if active_cands and not timed_out and not hit_cap:
                    leader = max(active_cands, key=lambda n: (lows[n], highs[n]))
                    for n in active_cands:
                        ov = sum(
                            1
                            for other in cand_names
                            if other != n and not (highs[n] < lows[other] or lows[n] > highs[other])
                        )
                        urgency = 1.0 + float(ov)
                        if n == leader or (n != leader and not (highs[n] < lows[leader] or lows[n] > highs[leader])):
                            urgency += 2.0
                        if n in needed_by_transfer:
                            urgency += 1.0
                        for c in refinable[n]:
                            if c in in_flight_cells or not _cell_ready(c):
                                continue
                            lo, hi, _pt = brackets_cell[c]
                            if not math.isfinite(hi):
                                prio = (1, urgency * cell_w[c] / _effective_cost(c[1]))
                            else:
                                span = (math.log1p(hi) - math.log1p(lo)) if cfg.agg == "geomean" else (hi - lo)
                                gain = cell_w[c] * span * 0.5
                                prio = (0, urgency * gain / _effective_cost(c[1]))
                            ready_candidates.append((prio, c))

                ready_candidates.sort(key=lambda item: item[0], reverse=True)

                if use_pool and executor is not None:
                    slots = cfg.workers - len(in_flight)
                    if cfg.max_probes is not None:
                        slots = min(slots, max(0, cfg.max_probes - new_probes - len(in_flight)))
                    for _prio, cell in ready_candidates[: max(0, slots)]:
                        cand_name, task_name, seed = cell
                        cand = cand_map[cand_name]
                        d_next = next_d_map[cell]
                        task = task_map[task_name]
                        steps = max(cfg.hpo.check_every, round(task.meta.default_steps * cfg.step_scale))
                        warm = _warm_for_cell(cell, d_next)
                        p_seed = seed * 10_000 + len(cell_probes[cell]) * 31
                        dev_slot = free_devs.pop(0)
                        fut = executor.submit(
                            _worker_eval_probe,
                            (
                                cand,
                                task_name,
                                d_next,
                                dev_slot,
                                cand.precision.compute_dtype,
                                seed,
                                steps,
                                warm,
                                cfg.weight_decay,
                                cfg.hpo.check_every,
                                p_seed,
                                cfg.confirm_stochastic,
                                cfg.max_trial_seconds,
                            ),
                        )
                        in_flight[fut] = (cell, dev_slot)
                        in_flight_cells.add(cell)

                    if not in_flight:
                        break
                    rem_timeout = None
                    if cfg.timeout_seconds is not None:
                        rem_timeout = max(0.0, cfg.timeout_seconds - (time.perf_counter() - t_start))
                    done, _ = wait(list(in_flight.keys()), timeout=rem_timeout, return_when=FIRST_COMPLETED)
                    if not done:
                        break
                    _harvest(done)
                else:
                    if not ready_candidates:
                        break
                    cell = ready_candidates[0][1]
                    cand_name, task_name, seed = cell
                    cand = cand_map[cand_name]
                    d_next = next_d_map[cell]
                    task = task_map[task_name]
                    steps = max(cfg.hpo.check_every, round(task.meta.default_steps * cfg.step_scale))
                    warm = _warm_for_cell(cell, d_next)
                    template = get_template(task, d_next, dev, cand.precision.compute_dtype, seed)
                    p_seed = seed * 10_000 + len(cell_probes[cell]) * 31
                    if probe_fn is not None:
                        rec = probe_fn(
                            cand,
                            template,
                            steps=steps,
                            hpo=cfg.hpo,
                            warm_starts=warm,
                            weight_decay=cfg.weight_decay,
                            seed=p_seed,
                        )
                    else:
                        rec = evaluate_probe(
                            cand,
                            template,
                            steps=steps,
                            warm_starts=warm,
                            weight_decay=cfg.weight_decay,
                            check_every=cfg.hpo.check_every,
                            seed=p_seed,
                            confirm_stochastic=cfg.confirm_stochastic,
                            max_trial_seconds=cfg.max_trial_seconds,
                        )
                    _record_probe(rec)
    finally:
        if executor is not None:
            for fut in list(in_flight.keys()):
                fut.cancel()
            executor.shutdown(wait=True)

    final_result = BenchmarkResult(
        probes,
        expected_cells,
        task_meta,
        statuses,
        candidate_axes,
        env=env_info,
        run_fingerprint=run_fingerprint,
    )
    if cache_path is not None:
        if not wrote_header:
            final_result.save(cache_path)
        else:
            _append_status(cache_path, statuses)
    return final_result
