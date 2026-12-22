"""Batched multi-fidelity hyperparameter search with Successive Halving."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from lightbench.optim import OptimizerSpec
from lightbench.task import BatchedTemplate, make_cpu_generator
from lightbench.types import ProbeRecord, SpaceDim, dtype_name


@dataclass(frozen=True, slots=True)
class HPOConfig:
    """Budget and pruning settings for batched Successive Halving."""

    explore_configs: int = 16
    warm_configs: int = 6
    zoom_configs: int = 8
    check_every: int = 32
    min_zoom_progress: float = 0.15


def _progress(init_metric: float, best_metric: float, target_metric: float) -> float:
    if not math.isfinite(best_metric):
        return 0.0
    if best_metric <= target_metric:
        return 1.0
    lo = max(target_metric, 1e-12)
    hi = max(init_metric, lo * 1.0001)
    cur = max(best_metric, lo)
    val = (math.log(hi) - math.log(cur)) / (math.log(hi) - math.log(lo))
    return float(min(1.0, max(0.0, val)))


def _decode_configs(unit: Tensor, space: tuple[SpaceDim, ...]) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for row in unit.tolist():
        out.append({dim.name: dim.decode(u) for dim, u in zip(space, row)})
    return out


def _encode_config(cfg: dict[str, float], space: tuple[SpaceDim, ...]) -> list[float]:
    return [dim.encode(cfg.get(dim.name, dim.decode(0.5))) for dim in space]


def _sample_global(n: int, space: tuple[SpaceDim, ...], seed: int) -> list[dict[str, float]]:
    if n <= 0:
        return []
    dim = len(space)
    if dim == 1:
        if n == 1:
            unit = torch.tensor([[0.5]], dtype=torch.float64)
        else:
            unit = torch.linspace(0.0, 1.0, n, dtype=torch.float64).unsqueeze(-1)
    else:
        engine = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed & 0x7FFF_FFFF)
        unit = engine.draw(n, dtype=torch.float64)
    return _decode_configs(unit, space)


def _sample_warm(
    anchors: Sequence[dict[str, float]], n: int, space: tuple[SpaceDim, ...], seed: int
) -> list[dict[str, float]]:
    if not anchors or n <= 0:
        return []
    gen = make_cpu_generator(seed, salt=701)
    configs: list[dict[str, float]] = []
    best = anchors[0]
    configs.append({dim.name: best.get(dim.name, dim.decode(0.5)) for dim in space})

    # Structured lr log-shifts around the best previous anchor.
    lr_dim = next((d for d in space if d.name == "lr"), None)
    if lr_dim is not None:
        base_lr = best.get("lr", lr_dim.decode(0.5))
        for shift in (-0.5, -0.2, 0.2, 0.5):
            if len(configs) >= n:
                break
            cand = {dim.name: best.get(dim.name, dim.decode(0.5)) for dim in space}
            cand["lr"] = min(lr_dim.high, max(lr_dim.low, base_lr * (10.0**shift)))
            configs.append(cand)

    # Fill remaining slots with jittered draws around anchors.
    while len(configs) < n:
        anchor = anchors[len(configs) % len(anchors)]
        u = _encode_config(anchor, space)
        jitter = (torch.rand(len(space), generator=gen, dtype=torch.float64) * 2.0 - 1.0) * 0.1
        u_j = [min(1.0, max(0.0, ui + float(ji))) for ui, ji in zip(u, jitter)]
        configs.append({dim.name: dim.decode(val) for dim, val in zip(space, u_j)})
    return configs[:n]


def _sample_zoom(
    anchors: Sequence[dict[str, float]], n: int, space: tuple[SpaceDim, ...], seed: int
) -> list[dict[str, float]]:
    if not anchors or n <= 0:
        return []
    top = anchors[:2]
    dim = len(space)
    configs: list[dict[str, float]] = []
    per = math.ceil(n / len(top))
    radius = 0.2
    for idx, anchor in enumerate(top):
        k = min(per, n - len(configs))
        if k <= 0:
            break
        center = _encode_config(anchor, space)
        if dim == 1:
            offsets = torch.linspace(-radius, radius, k, dtype=torch.float64).unsqueeze(-1)
        else:
            engine = torch.quasirandom.SobolEngine(dim, scramble=True, seed=(seed + 17 * (idx + 1)) & 0x7FFF_FFFF)
            offsets = (engine.draw(k, dtype=torch.float64) * 2.0 - 1.0) * radius
        for row in offsets.tolist():
            configs.append({d.name: d.decode(min(1.0, max(0.0, c + off))) for d, c, off in zip(space, center, row)})
    return configs[:n]


def _make_rungs(steps: int, check_every: int) -> list[int]:
    ce = max(1, min(check_every, steps))
    raw = [steps // 16, steps // 4, steps // 2, steps]
    rungs: list[int] = []
    for r in raw:
        snapped = max(ce, (r // ce) * ce)
        snapped = min(snapped, steps)
        if not rungs or snapped > rungs[-1]:
            rungs.append(snapped)
    if rungs[-1] != steps:
        rungs.append(steps)
    return rungs


def _toggle_opt_mode(opt: torch.optim.Optimizer, mode: str) -> None:
    fn = getattr(opt, mode, None)
    if callable(fn):
        fn()


def _prune_opt_group_params(opt: torch.optim.Optimizer, params: Sequence[nn.Parameter]) -> None:
    for p in params:
        opt.state.pop(p, None)


def _is_precond_init_error(exc: BaseException) -> bool:
    return type(exc).__name__ == "PrecondInitError"


def _run_batched_halving(
    opt_spec: OptimizerSpec,
    template: BatchedTemplate,
    configs: list[dict[str, float]],
    steps: int,
    hpo: HPOConfig,
    weight_decay: float,
    data_seed: int,
) -> tuple[bool, float, dict[str, float], int, list[tuple[float, dict[str, float]]]]:
    """Run Successive Halving over ``configs`` simultaneously."""
    n_cfg = len(configs)
    if n_cfg == 0:
        return False, math.inf, {}, 0, []

    rungs = _make_rungs(steps, hpo.check_every)
    rung_set = set(rungs)
    target = template.target_metric
    init_m = max(template.init_metric, 1e-12)
    diverge_cap = max(init_m * 1e4, 1e6)
    stagnation_ok = template.task.meta.stagnation_pruning

    replicas = template.spawn_replicas(n_cfg)
    active_ids = list(range(n_cfg))
    best_metrics = [math.inf] * n_cfg
    prev_rung_best = [init_m] * n_cfg
    state = template.new_state(n_cfg, steps=steps)
    data_gen = make_cpu_generator(data_seed, salt=999)

    multi = opt_spec.supports_multi_group and not opt_spec.needs_closure
    opt_single: torch.optim.Optimizer | None = None
    opts_list: list[torch.optim.Optimizer | None] | None = None

    if multi:
        groups = [
            {"params": replicas[i], **opt_spec.to_group_kwargs(configs[i], weight_decay=weight_decay)}
            for i in range(n_cfg)
        ]
        opt_single = opt_spec.build(groups)
        _toggle_opt_mode(opt_single, "train")
    else:
        opts_list = []
        for i in range(n_cfg):
            kw = opt_spec.to_group_kwargs(configs[i], weight_decay=weight_decay)
            try:
                opts_list.append(opt_spec.build(replicas[i], **kw))
            except (ValueError, RuntimeError, ArithmeticError):
                opts_list.append(None)

    def _compact(keep_positions: list[int]) -> None:
        nonlocal active_ids
        keep_set = set(keep_positions)
        if opt_single is not None:
            new_groups = []
            for pos, g in enumerate(opt_single.param_groups):
                if pos in keep_set:
                    new_groups.append(g)
                else:
                    _prune_opt_group_params(opt_single, g["params"])
            opt_single.param_groups = new_groups
        elif opts_list is not None:
            for pos in range(len(active_ids)):
                if pos not in keep_set:
                    opts_list[active_ids[pos]] = None
        keep_idx = torch.tensor(keep_positions, dtype=torch.long, device=template.device)
        state.compact(keep_idx)
        active_ids = [active_ids[p] for p in keep_positions]

    def _step_multi(batch: Any, step: int) -> None:
        assert opt_single is not None
        n_params = len(replicas[active_ids[0]])
        stacked = tuple(torch.stack([replicas[idx][k] for idx in active_ids], dim=0) for k in range(n_params))
        losses = template.loss_batch(stacked, batch, step, state)
        opt_single.zero_grad(set_to_none=True)
        losses.sum().backward()
        opt_single.step()

    def _step_individual(batch: Any, step: int) -> list[bool]:
        assert opts_list is not None
        alive = [True] * len(active_ids)
        for pos, idx in enumerate(active_ids):
            opt = opts_list[idx]
            if opt is None:
                alive[pos] = False
                continue
            params = replicas[idx]
            # Build single-replica view of state tensors when batch dim matches active count.
            local_state = type(state)(
                tensors={
                    k: v.index_select(state.batch_dims.get(k, 0), torch.tensor([pos], device=v.device))
                    for k, v in state.tensors.items()
                },
                batch_dims=dict(state.batch_dims),
                shared=state.shared,
            )

            def _closure(_opt=opt, _params=params, _ls=local_state, _batch=batch, _step=step) -> Tensor:
                _opt.zero_grad(set_to_none=True)
                stk = tuple(p.unsqueeze(0) for p in _params)
                loss = template.loss_batch(stk, _batch, _step, _ls)[0]
                if torch.isfinite(loss):
                    loss.backward()
                return loss

            _toggle_opt_mode(opt, "train")
            try:
                if opt_spec.needs_closure:
                    loss_val = opt.step(_closure)
                else:
                    loss_val = _closure()
                    if not torch.isfinite(loss_val):
                        alive[pos] = False
                        continue
                    opt.step()
                if loss_val is not None and not torch.isfinite(loss_val):
                    alive[pos] = False
                # Write back updated local state tensors into the batch state.
                for k, lv in local_state.tensors.items():
                    dim = state.batch_dims.get(k, 0)
                    state.tensors[k].select(dim, pos).copy_(lv.select(dim, 0))
            except (ValueError, RuntimeError, ArithmeticError) as exc:
                if _is_precond_init_error(exc):
                    try:
                        kw = opt_spec.to_group_kwargs(configs[idx], weight_decay=weight_decay)
                        kw["precond_init_scale"] = 0.1
                        new_opt = opt_spec.build(params, **kw)
                        opts_list[idx] = new_opt
                        new_opt.step(lambda _o=new_opt: _closure(_o))
                    except (ValueError, RuntimeError, ArithmeticError):
                        alive[pos] = False
                else:
                    alive[pos] = False
        return alive

    def _evaluate(step: int) -> tuple[bool, list[bool]]:
        if opt_single is not None:
            _toggle_opt_mode(opt_single, "eval")
        elif opts_list is not None:
            for idx in active_ids:
                o = opts_list[idx]
                if o is not None:
                    _toggle_opt_mode(o, "eval")

        n_params = len(replicas[active_ids[0]])
        with torch.no_grad():
            stacked = tuple(torch.stack([replicas[idx][k] for idx in active_ids], dim=0) for k in range(n_params))
            metrics = template.metric_batch(stacked, step, state).detach().to(dtype=torch.float64, device="cpu")
        alive = [True] * len(active_ids)
        solved_now = False
        for pos, idx in enumerate(active_ids):
            m = float(metrics[pos].item())
            if not math.isfinite(m) or m > diverge_cap:
                alive[pos] = False
                continue
            best_metrics[idx] = min(best_metrics[idx], m)
            if best_metrics[idx] <= target:
                solved_now = True
        if opt_single is not None:
            _toggle_opt_mode(opt_single, "train")
        return solved_now, alive

    steps_used = 0
    solved = False
    for step in range(steps):
        if not active_ids:
            break
        steps_used = step + 1
        batch = template.sample_batch(step, data_gen)
        if multi:
            _step_multi(batch, step)
            step_alive = [True] * len(active_ids)
        else:
            step_alive = _step_individual(batch, step)

        # Compact immediately if individual stepping dropped a replica.
        if not all(step_alive):
            keep = [p for p, ok in enumerate(step_alive) if ok]
            if not keep:
                break
            _compact(keep)

        is_check = (steps_used % hpo.check_every == 0) or (steps_used in rung_set)
        if not is_check:
            continue

        solved_now, eval_alive = _evaluate(steps_used)
        if solved_now:
            solved = True
            break

        keep = [p for p, ok in enumerate(eval_alive) if ok]
        if not keep:
            break
        if len(keep) < len(active_ids):
            _compact(keep)

        if steps_used in rung_set and steps_used < steps and len(active_ids) > 2:
            candidates = list(range(len(active_ids)))
            if stagnation_ok and steps_used >= hpo.check_every * 2:
                # Keep replicas making >= 1% progress, always keeping at least top-2.
                improving = [
                    p for p in candidates if best_metrics[active_ids[p]] < prev_rung_best[active_ids[p]] * 0.99
                ]
                if len(improving) >= 2:
                    candidates = improving
                else:
                    candidates = sorted(candidates, key=lambda p: best_metrics[active_ids[p]])[
                        : max(2, len(candidates))
                    ]
            for idx in active_ids:
                prev_rung_best[idx] = best_metrics[idx]

            target_k = max(2, math.ceil(len(candidates) / 2))
            candidates.sort(key=lambda p: best_metrics[active_ids[p]])
            keep_rung = sorted(candidates[:target_k])
            if len(keep_rung) < len(active_ids):
                _compact(keep_rung)

    ranked = sorted(((best_metrics[i], configs[i]) for i in range(n_cfg)), key=lambda item: item[0])
    best_m, best_cfg = ranked[0]
    return solved, best_m, best_cfg, steps_used, ranked


def evaluate_probe(
    opt_spec: OptimizerSpec,
    template: BatchedTemplate,
    *,
    steps: int,
    hpo: HPOConfig = HPOConfig(),
    warm_starts: Sequence[dict[str, float]] = (),
    weight_decay: float = 0.0,
    seed: int = 0,
) -> ProbeRecord:
    """Evaluate ``opt_spec`` on ``template`` using phased batched Successive Halving."""
    t0 = time.perf_counter()
    best_metric = math.inf
    best_cfg: dict[str, float] = {}
    solved = False
    total_steps = 0
    anchors: list[tuple[float, dict[str, float]]] = []

    def _absorb(
        res_solved: bool,
        res_m: float,
        res_cfg: dict[str, float],
        res_steps: int,
        ranked: list[tuple[float, dict[str, float]]],
    ) -> None:
        nonlocal solved, best_metric, best_cfg, total_steps
        total_steps += res_steps
        if res_m < best_metric:
            best_metric = res_m
            best_cfg = dict(res_cfg)
        if res_solved:
            solved = True
        anchors.extend(ranked[:4])

    # Phase 0: warm-start neighborhood from closest previously probed difficulty.
    if warm_starts and hpo.warm_configs > 0:
        warm_cfgs = _sample_warm(warm_starts, hpo.warm_configs, opt_spec.space, seed + 101)
        res = _run_batched_halving(opt_spec, template, warm_cfgs, steps, hpo, weight_decay, data_seed=seed)
        _absorb(*res)

    # Phase 1: global Sobol/grid exploration.
    if not solved and hpo.explore_configs > 0:
        global_cfgs = _sample_global(hpo.explore_configs, opt_spec.space, seed + 202)
        res = _run_batched_halving(opt_spec, template, global_cfgs, steps, hpo, weight_decay, data_seed=seed)
        _absorb(*res)

    # Phase 2: local zoom around top Phase-0/1 anchors if progress warrants refining.
    prog = _progress(template.init_metric, best_metric, template.target_metric)
    if not solved and prog >= hpo.min_zoom_progress and hpo.zoom_configs > 0 and anchors:
        anchors.sort(key=lambda item: item[0])
        top_cfgs = [cfg for m, cfg in anchors if math.isfinite(m)][:2]
        if top_cfgs:
            zoom_cfgs = _sample_zoom(top_cfgs, hpo.zoom_configs, opt_spec.space, seed + 303)
            res = _run_batched_halving(opt_spec, template, zoom_cfgs, steps, hpo, weight_decay, data_seed=seed)
            _absorb(*res)
            prog = _progress(template.init_metric, best_metric, template.target_metric)

    wall = time.perf_counter() - t0
    meta = template.task.meta
    return ProbeRecord(
        optimizer=opt_spec.name,
        task=meta.name,
        family=meta.family,
        tags=tuple(sorted(meta.tags)),
        dtype=dtype_name(template.dtype),
        seed=int(template.seed),
        difficulty=template.difficulty,
        difficulty_desc=template.difficulty_desc,
        solved=solved,
        progress=1.0 if solved else prog,
        best_metric=best_metric,
        init_metric=template.init_metric,
        target_metric=template.target_metric,
        steps_used=total_steps,
        steps_budget=steps,
        wall_seconds=wall,
        hparams=best_cfg,
        weight_decay=weight_decay,
    )
