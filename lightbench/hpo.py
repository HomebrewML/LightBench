"""Unified precision-aware TrialEvaluator and pluggable HPO algorithms."""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from lightbench.modifiers import ClipSpec, EMASpec, resolve_clip, resolve_ema
from lightbench.optim import OptimizerSpec
from lightbench.precision import PrecisionSpec, resolve_precision
from lightbench.schedule import ScheduleSpec, resolve_schedule
from lightbench.task import Task, make_cpu_generator
from lightbench.types import Candidate, ProbeRecord, SpaceDim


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
    return [{dim.name: dim.decode(u) for dim, u in zip(space, row)} for row in unit.tolist()]


def _encode_config(cfg: dict[str, float], space: tuple[SpaceDim, ...]) -> list[float]:
    return [dim.encode(cfg.get(dim.name, dim.decode(0.5))) for dim in space]


def _sample_sobol(n: int, space: tuple[SpaceDim, ...], seed: int) -> list[dict[str, float]]:
    if n <= 0 or not space:
        return []
    dim = len(space)
    if dim == 1:
        unit = (
            torch.tensor([[0.5]], dtype=torch.float64)
            if n == 1
            else torch.linspace(0.0, 1.0, n, dtype=torch.float64).unsqueeze(-1)
        )
    else:
        engine = torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed & 0x7FFF_FFFF)
        unit = engine.draw(n, dtype=torch.float64)
    return _decode_configs(unit, space)


def _sample_random(n: int, space: tuple[SpaceDim, ...], seed: int) -> list[dict[str, float]]:
    if n <= 0 or not space:
        return []
    gen = make_cpu_generator(seed, salt=509)
    unit = torch.rand(n, len(space), generator=gen, dtype=torch.float64)
    return _decode_configs(unit, space)


def _sample_warm(
    anchors: Sequence[dict[str, float]], n: int, space: tuple[SpaceDim, ...], seed: int
) -> list[dict[str, float]]:
    if not anchors or n <= 0 or not space:
        return []
    gen = make_cpu_generator(seed, salt=701)
    best = anchors[0]
    configs: list[dict[str, float]] = [{dim.name: best.get(dim.name, dim.decode(0.5)) for dim in space}]

    lr_dim = next((d for d in space if d.name == "lr"), None)
    if lr_dim is not None:
        base_lr = best.get("lr", lr_dim.decode(0.5))
        for shift in (-0.5, -0.2, 0.2, 0.5):
            if len(configs) >= n:
                break
            cand = {dim.name: best.get(dim.name, dim.decode(0.5)) for dim in space}
            cand["lr"] = min(lr_dim.high, max(lr_dim.low, base_lr * (10.0**shift)))
            configs.append(cand)

    while len(configs) < n:
        anchor = anchors[len(configs) % len(anchors)]
        u = _encode_config(anchor, space)
        jitter = (torch.rand(len(space), generator=gen, dtype=torch.float64) * 2.0 - 1.0) * 0.1
        configs.append(
            {dim.name: dim.decode(min(1.0, max(0.0, ui + float(ji)))) for dim, ui, ji in zip(space, u, jitter)}
        )
    return configs[:n]


def _sample_zoom(
    anchors: Sequence[dict[str, float]], n: int, space: tuple[SpaceDim, ...], seed: int, radius: float = 0.2
) -> list[dict[str, float]]:
    if not anchors or n <= 0 or not space:
        return []
    top = anchors[:2]
    dim = len(space)
    configs: list[dict[str, float]] = []
    per = math.ceil(n / len(top))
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


def _make_rungs(steps: int, check_every: int, fracs: Sequence[float] = (1 / 16, 1 / 4, 1 / 2, 1.0)) -> list[int]:
    ce = max(1, min(check_every, steps))
    rungs: list[int] = []
    for f in fracs:
        r = max(1, round(steps * f))
        snapped = max(ce, (r // ce) * ce)
        snapped = min(snapped, steps)
        if not rungs or snapped > rungs[-1]:
            rungs.append(snapped)
    if not rungs or rungs[-1] != steps:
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


def _expected_sha_cost_factor(fracs: Sequence[float], keep_min: int = 2, n_ref: int = 16) -> float:
    """Approximate average fraction of ``steps`` spent per initial config under halving."""
    alive = n_ref
    total = 0.0
    prev = 0.0
    for f in fracs:
        total += alive * (f - prev)
        prev = f
        if f < 1.0:
            alive = max(keep_min, math.ceil(alive / 2))
    return max(0.05, total / max(n_ref, 1))


@dataclass(frozen=True, slots=True)
class TrialResult:
    """Result of evaluating one hyperparameter configuration on a task."""

    config: dict[str, float]
    best_metric: float
    progress: float
    solved: bool
    steps_run: int


class TrialEvaluator:
    """Precision-aware batched execution engine with exact step-evaluation accounting."""

    def __init__(
        self,
        opt_spec: OptimizerSpec,
        template: Task,
        precision: PrecisionSpec,
        *,
        schedule: ScheduleSpec | None = None,
        clip: ClipSpec | str | None = None,
        ema: EMASpec | str | None = None,
        steps: int,
        weight_decay: float = 0.0,
        data_seed: int = 0,
        check_every: int = 32,
        max_step_evals: int | None = None,
        confirm_stochastic: bool = True,
        max_trial_seconds: float | None = None,
    ) -> None:
        self.opt_spec = opt_spec
        self.template = template
        self.precision = precision
        self.schedule = resolve_schedule(schedule) if schedule is not None else resolve_schedule("constant")
        self.clip = resolve_clip(clip) if clip is not None else resolve_clip("none")
        self.ema = resolve_ema(ema) if ema is not None else resolve_ema("none")
        self._raw_steps = int(steps)
        self.steps = max(1, int(template.effective_steps(int(steps))))
        self.weight_decay = float(weight_decay)
        self.data_seed = int(data_seed)
        eff_ce = int(check_every)
        if self.template.meta.stochastic and self.steps >= 2:
            eff_ce = min(eff_ce, max(1, self.steps // 4))
        self.check_every = max(1, min(eff_ce, self.steps))
        self.max_step_evals = int(max_step_evals) if max_step_evals is not None else None
        self.confirm_stochastic = bool(confirm_stochastic)
        self.max_trial_seconds = float(max_trial_seconds) if max_trial_seconds is not None else None

        self.total_step_evals = 0
        self.configs_tried = 0
        self.configs_solved = 0
        self.solved = False
        self.best_metric = math.inf
        self.best_hparams: dict[str, float] = {}
        self.history: list[TrialResult] = []
        self._run_counter = 0
        self._start_time = time.perf_counter()

    @property
    def remaining_step_evals(self) -> int | None:
        if self.max_step_evals is None:
            return None
        return max(0, self.max_step_evals - self.total_step_evals)

    @property
    def best_progress(self) -> float:
        if self.solved:
            return 1.0
        return min(0.99, _progress(self.template.init_metric, self.best_metric, self.template.target_metric))

    def _prepare_forward_params(self, stacked: tuple[Tensor, ...], qgen: torch.Generator) -> tuple[Tensor, ...]:
        cdtype = self.precision.compute_dtype
        pquant = self.precision.param_quant
        out = []
        for p in stacked:
            t = p.to(dtype=cdtype) if p.dtype != cdtype else p
            if pquant is not None:
                q = torch.stack([pquant(t[i], qgen) for i in range(t.shape[0])], dim=0)
                t = t + (q - t).detach()
            out.append(t)
        return tuple(out)

    def _quantize_grads(self, params: Sequence[nn.Parameter], qgen: torch.Generator) -> None:
        gquant = self.precision.grad_quant
        if gquant is None:
            return
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.grad.copy_(gquant(p.grad, qgen))

    def _post_step_quant(self, params: Sequence[nn.Parameter], qgen: torch.Generator) -> None:
        psquant = self.precision.post_step_quant
        if psquant is None:
            return
        with torch.no_grad():
            for p in params:
                p.data.copy_(psquant(p.data, qgen))

    def _spawn_precision_replicas(self, n: int) -> list[list[nn.Parameter]]:
        pdtype = self.precision.param_dtype
        return [
            [
                nn.Parameter(p.detach().to(device=self.template.device, dtype=pdtype).clone())
                for p in self.template.init_params
            ]
            for _ in range(n)
        ]

    def evaluate(
        self,
        configs: Sequence[dict[str, float]],
        *,
        max_steps: int | None = None,
        check_every: int | None = None,
    ) -> list[TrialResult]:
        """Run ``configs`` in parallel to ``max_steps`` without Successive Halving."""
        steps = self.steps if max_steps is None else max(1, min(int(max_steps), self.steps))
        ce = self.check_every if check_every is None else max(1, min(int(check_every), steps))
        return self._execute(configs, steps=steps, check_every=ce, rungs=(steps,))

    def run_halving(
        self,
        configs: Sequence[dict[str, float]],
        *,
        rungs: Sequence[int] | None = None,
        rung_fracs: Sequence[float] = (1 / 16, 1 / 4, 1 / 2, 1.0),
    ) -> list[TrialResult]:
        """Run batched Successive Halving over ``configs`` simultaneously."""
        eff_rungs = list(rungs) if rungs is not None else _make_rungs(self.steps, self.check_every, rung_fracs)
        return self._execute(configs, steps=self.steps, check_every=self.check_every, rungs=eff_rungs)

    def _execute(
        self,
        configs: Sequence[dict[str, float]],
        *,
        steps: int,
        check_every: int,
        rungs: Sequence[int],
    ) -> list[TrialResult]:
        # Scope eager execution to each trial rather than mutating global TORCHDYNAMO_DISABLE.
        with torch.compiler.set_stance("force_eager"):
            return self._execute_eager(configs, steps=steps, check_every=check_every, rungs=rungs)

    def _execute_eager(
        self,
        configs: Sequence[dict[str, float]],
        *,
        steps: int,
        check_every: int,
        rungs: Sequence[int],
    ) -> list[TrialResult]:
        n_cfg = len(configs)
        if n_cfg == 0 or (self.max_step_evals is not None and self.total_step_evals >= self.max_step_evals):
            return []
        if self.max_trial_seconds is not None and (time.perf_counter() - self._start_time) >= self.max_trial_seconds:
            return []

        self._run_counter += 1
        rung_set = set(rungs)
        target = self.template.target_metric
        init_m = max(self.template.init_metric, 1e-12)
        diverge_cap = max(init_m * 1e4, 1e6)
        stagnation_ok = self.template.meta.stagnation_pruning
        eff_check = min(check_every, max(1, steps // 2)) if steps < check_every * 2 else check_every
        confirm_needed = 2 if self.template.meta.stochastic else 1
        confirm_needed = min(confirm_needed, max(1, steps // max(1, eff_check)))

        replicas = self._spawn_precision_replicas(n_cfg)
        active_ids = list(range(n_cfg))
        best_metrics = [math.inf] * n_cfg
        prev_rung_best = [init_m] * n_cfg
        steps_per_cfg = [0] * n_cfg
        streak = [0] * n_cfg
        confirmed_solved_ids: set[int] = set()
        rejected_confirm_ids: set[int] = set()
        confirm_attempts = 0

        use_ema = self.ema.name != "none"
        swa_start = int(steps * self.ema.swa_start_frac) if self.ema.swa_start_frac is not None else 0
        ema_shadow: list[list[Tensor]] | None = (
            [[torch.zeros_like(p, dtype=torch.float32) for p in replicas[i]] for i in range(n_cfg)] if use_ema else None
        )
        ema_counts: list[int] | None = [0] * n_cfg if use_ema else None

        state = self.template.new_state(n_cfg, steps=steps)
        data_gen = make_cpu_generator(self.data_seed, salt=999)
        qgen = make_cpu_generator(self.data_seed + self._run_counter * 131, salt=443)

        multi = (
            self.opt_spec.supports_multi_group and not self.opt_spec.needs_closure and not self.opt_spec.is_heavyball
        )
        opt_single: torch.optim.Optimizer | None = None
        opts_list: list[torch.optim.Optimizer | None] | None = None

        if multi:
            groups = [
                {"params": replicas[i], **self.opt_spec.to_group_kwargs(configs[i], weight_decay=self.weight_decay)}
                for i in range(n_cfg)
            ]
            try:
                opt_single = self.opt_spec.build(groups)
                _toggle_opt_mode(opt_single, "train")
            except (ValueError, RuntimeError, ArithmeticError):
                multi = False
                opt_single = None

        if not multi:
            opts_list = []
            for i in range(n_cfg):
                kw = self.opt_spec.to_group_kwargs(configs[i], weight_decay=self.weight_decay)
                try:
                    o = self.opt_spec.build(replicas[i], **kw)
                    _toggle_opt_mode(o, "train")
                    opts_list.append(o)
                except (ValueError, RuntimeError, ArithmeticError):
                    opts_list.append(None)

        use_sched = self.schedule.name != "constant"
        multi_base_lrs: list[float] = (
            [float(g["lr"]) for g in opt_single.param_groups] if (use_sched and opt_single is not None) else []
        )
        replica_base_lrs: list[list[float]] = (
            [[float(g["lr"]) for g in o.param_groups] if o is not None else [] for o in opts_list]
            if (use_sched and opts_list is not None)
            else []
        )

        def _apply_schedule(mult: float) -> None:
            if not use_sched:
                return
            if opt_single is not None:
                for g, base_lr in zip(opt_single.param_groups, multi_base_lrs):
                    g["lr"] = base_lr * mult
            elif opts_list is not None:
                for idx in active_ids:
                    o = opts_list[idx]
                    if o is not None:
                        for g, base_lr in zip(o.param_groups, replica_base_lrs[idx]):
                            g["lr"] = base_lr * mult

        def _compact(keep_positions: list[int]) -> None:
            nonlocal active_ids, multi_base_lrs
            keep_set = set(keep_positions)
            if opt_single is not None:
                new_groups = []
                for pos, g in enumerate(opt_single.param_groups):
                    if pos in keep_set:
                        new_groups.append(g)
                    else:
                        _prune_opt_group_params(opt_single, g["params"])
                opt_single.param_groups = new_groups
                if use_sched:
                    multi_base_lrs = [multi_base_lrs[p] for p in keep_positions]
            elif opts_list is not None:
                for pos in range(len(active_ids)):
                    if pos not in keep_set:
                        opts_list[active_ids[pos]] = None
            if ema_shadow is not None:
                for pos in range(len(active_ids)):
                    if pos not in keep_set:
                        ema_shadow[active_ids[pos]] = []
            keep_idx = torch.tensor(keep_positions, dtype=torch.long, device=self.template.device)
            state.compact(keep_idx)
            active_ids = [active_ids[p] for p in keep_positions]

        def _update_ema(step: int) -> None:
            if ema_shadow is None or ema_counts is None:
                return
            beta = self.ema.beta
            with torch.no_grad():
                if beta > 0.0:
                    one_m = 1.0 - beta
                    for idx in active_ids:
                        ema_counts[idx] += 1
                        for s_t, p in zip(ema_shadow[idx], replicas[idx]):
                            s_t.mul_(beta).add_(p.detach().float(), alpha=one_m)
                elif self.ema.swa_start_frac is not None and step >= swa_start:
                    for idx in active_ids:
                        ema_counts[idx] += 1
                        inv_n = 1.0 / float(ema_counts[idx])
                        for s_t, p in zip(ema_shadow[idx], replicas[idx]):
                            s_t.add_(p.detach().float() - s_t, alpha=inv_n)

        def _step_multi(batch: Any, step: int) -> None:
            assert opt_single is not None
            n_params = len(replicas[active_ids[0]])
            stacked = tuple(torch.stack([replicas[idx][k] for idx in active_ids], dim=0) for k in range(n_params))
            fwd_params = self._prepare_forward_params(stacked, qgen)
            losses = self.template.loss_batch(fwd_params, batch, step, state)
            opt_single.zero_grad()
            losses.sum().backward()
            if self.clip.fn is not None:
                for idx in active_ids:
                    self.clip.fn(replicas[idx])
            if self.precision.grad_quant is not None:
                for idx in active_ids:
                    self._quantize_grads(replicas[idx], qgen)
            opt_single.step()
            if self.precision.post_step_quant is not None:
                for idx in active_ids:
                    self._post_step_quant(replicas[idx], qgen)

        def _step_per_replica_non_closure(batch: Any, step: int) -> list[bool]:
            assert opts_list is not None
            alive = [True] * len(active_ids)
            n_params = len(replicas[active_ids[0]])
            stacked = tuple(torch.stack([replicas[idx][k] for idx in active_ids], dim=0) for k in range(n_params))
            fwd_params = self._prepare_forward_params(stacked, qgen)
            losses = self.template.loss_batch(fwd_params, batch, step, state)
            for idx in active_ids:
                o = opts_list[idx]
                if o is not None:
                    o.zero_grad()
            losses.sum().backward()
            losses_cpu = losses.detach().to(dtype=torch.float64, device="cpu")

            for pos, idx in enumerate(active_ids):
                o = opts_list[idx]
                if o is None or not math.isfinite(float(losses_cpu[pos].item())):
                    alive[pos] = False
                    continue
                if self.clip.fn is not None:
                    self.clip.fn(replicas[idx])
                if self.precision.grad_quant is not None:
                    self._quantize_grads(replicas[idx], qgen)
                _toggle_opt_mode(o, "train")
                try:
                    o.step()
                except (ValueError, RuntimeError, ArithmeticError) as exc:
                    if _is_precond_init_error(exc):
                        try:
                            kw = self.opt_spec.to_group_kwargs(configs[idx], weight_decay=self.weight_decay)
                            kw["precond_init_scale"] = 0.1
                            new_o = self.opt_spec.build(replicas[idx], **kw)
                            if use_sched:
                                mult_now = float(self.schedule.fn(step, steps))
                                replica_base_lrs[idx] = [float(g["lr"]) for g in new_o.param_groups]
                                for g, base_lr in zip(new_o.param_groups, replica_base_lrs[idx]):
                                    g["lr"] = base_lr * mult_now
                            opts_list[idx] = new_o
                            new_o.step()
                        except (ValueError, RuntimeError, ArithmeticError):
                            alive[pos] = False
                            continue
                    else:
                        alive[pos] = False
                        continue
                if self.precision.post_step_quant is not None:
                    self._post_step_quant(replicas[idx], qgen)
            return alive

        def _step_closure(batch: Any, step: int) -> list[bool]:
            assert opts_list is not None
            alive = [True] * len(active_ids)
            for pos, idx in enumerate(active_ids):
                opt = opts_list[idx]
                if opt is None:
                    alive[pos] = False
                    continue
                params = replicas[idx]
                local_state = type(state)(
                    tensors={
                        k: v.index_select(state.batch_dims.get(k, 0), torch.tensor([pos], device=v.device))
                        for k, v in state.tensors.items()
                    },
                    batch_dims=dict(state.batch_dims),
                    shared=state.shared,
                )

                def _closure(_opt=opt, _params=params, _ls=local_state, _batch=batch, _step=step) -> Tensor:
                    _opt.zero_grad()
                    stk = tuple(p.unsqueeze(0) for p in _params)
                    fwd = self._prepare_forward_params(stk, qgen)
                    loss = self.template.loss_batch(fwd, _batch, _step, _ls)[0]
                    if torch.isfinite(loss):
                        loss.backward()
                        if self.clip.fn is not None:
                            self.clip.fn(_params)
                        if self.precision.grad_quant is not None:
                            self._quantize_grads(_params, qgen)
                    return loss

                _toggle_opt_mode(opt, "train")
                try:
                    loss_val = opt.step(_closure)
                    if loss_val is not None and not torch.isfinite(loss_val):
                        alive[pos] = False
                        continue
                    if self.precision.post_step_quant is not None:
                        self._post_step_quant(params, qgen)
                    for k, lv in local_state.tensors.items():
                        dim = state.batch_dims.get(k, 0)
                        state.tensors[k].select(dim, pos).copy_(lv.select(dim, 0))
                except (ValueError, RuntimeError, ArithmeticError) as exc:
                    if _is_precond_init_error(exc):
                        try:
                            kw = self.opt_spec.to_group_kwargs(configs[idx], weight_decay=self.weight_decay)
                            kw["precond_init_scale"] = 0.1
                            new_opt = self.opt_spec.build(params, **kw)
                            if use_sched:
                                mult_now = float(self.schedule.fn(step, steps))
                                replica_base_lrs[idx] = [float(g["lr"]) for g in new_opt.param_groups]
                                for g, base_lr in zip(new_opt.param_groups, replica_base_lrs[idx]):
                                    g["lr"] = base_lr * mult_now
                            opts_list[idx] = new_opt
                            new_opt.step(lambda _o=new_opt, _p=params, _ls=local_state: _closure(_o, _p, _ls))
                        except (ValueError, RuntimeError, ArithmeticError):
                            alive[pos] = False
                    else:
                        alive[pos] = False
            return alive

        def _eval_tensor(idx: int, k: int) -> Tensor:
            p = replicas[idx][k]
            if ema_shadow is None or ema_counts is None or ema_counts[idx] == 0:
                return p
            s_t = ema_shadow[idx][k]
            if self.ema.beta > 0.0:
                bias_corr = 1.0 - (self.ema.beta ** ema_counts[idx])
                return s_t.div(bias_corr).to(dtype=p.dtype)
            return s_t.to(dtype=p.dtype)

        def _evaluate(step_num: int) -> tuple[list[int], list[bool]]:
            if opt_single is not None:
                _toggle_opt_mode(opt_single, "eval")
            elif opts_list is not None:
                for idx in active_ids:
                    o = opts_list[idx]
                    if o is not None:
                        _toggle_opt_mode(o, "eval")

            n_params = len(replicas[active_ids[0]])
            try:
                with torch.no_grad():
                    stacked = tuple(
                        torch.stack([_eval_tensor(idx, k) for idx in active_ids], dim=0) for k in range(n_params)
                    )
                    fwd = self._prepare_forward_params(stacked, qgen)
                    metrics = (
                        self.template.metric_batch(fwd, step_num, state).detach().to(dtype=torch.float64, device="cpu")
                    )
            finally:
                if opt_single is not None:
                    _toggle_opt_mode(opt_single, "train")
                elif opts_list is not None:
                    for idx in active_ids:
                        o = opts_list[idx]
                        if o is not None:
                            _toggle_opt_mode(o, "train")

            alive = [True] * len(active_ids)
            passed: list[tuple[float, int]] = []
            for pos, idx in enumerate(active_ids):
                m = float(metrics[pos].item())
                if not math.isfinite(m) or m > diverge_cap:
                    alive[pos] = False
                    streak[idx] = 0
                    continue
                if m <= target:
                    streak[idx] += 1
                    if streak[idx] >= confirm_needed:
                        best_metrics[idx] = min(best_metrics[idx], m)
                        passed.append((m, idx))
                else:
                    streak[idx] = 0
                best_metrics[idx] = min(best_metrics[idx], m)

            passed.sort(key=lambda item: item[0])
            return [idx for _m, idx in passed], alive

        solved_here = False
        for step in range(steps):
            if not active_ids:
                break
            n_active = len(active_ids)
            if (
                self.max_step_evals is not None
                and self.total_step_evals > 0
                and self.total_step_evals + n_active > self.max_step_evals
            ):
                break
            if (
                self.max_trial_seconds is not None
                and self.total_step_evals > 0
                and (time.perf_counter() - self._start_time) >= self.max_trial_seconds
            ):
                break
            step_num = step + 1
            batch = self.template.sample_batch(step, data_gen)
            self.total_step_evals += n_active
            for idx in active_ids:
                steps_per_cfg[idx] = step_num
            if use_sched:
                _apply_schedule(float(self.schedule.fn(step, steps)))

            if multi:
                _step_multi(batch, step)
                step_alive = [True] * n_active
            elif self.opt_spec.needs_closure:
                step_alive = _step_closure(batch, step)
            else:
                step_alive = _step_per_replica_non_closure(batch, step)

            if not all(step_alive):
                keep = [p for p, ok in enumerate(step_alive) if ok]
                if not keep:
                    break
                _compact(keep)

            if use_ema:
                _update_ema(step)

            is_check = (step_num % eff_check == 0) or (step_num in rung_set) or (step_num == steps)
            if not is_check:
                continue

            passed_ids, eval_alive = _evaluate(step_num)
            if passed_ids:
                if not (self.confirm_stochastic and self.template.meta.stochastic):
                    solved_here = True
                    break
                for idx in passed_ids:
                    if idx in rejected_confirm_ids or confirm_attempts >= 4:
                        continue
                    confirm_attempts += 1
                    rem_sec = (
                        max(0.0, self.max_trial_seconds - (time.perf_counter() - self._start_time))
                        if self.max_trial_seconds is not None
                        else None
                    )
                    confirm_ev = TrialEvaluator(
                        self.opt_spec,
                        self.template,
                        self.precision,
                        schedule=self.schedule,
                        clip=self.clip,
                        ema=self.ema,
                        steps=self._raw_steps,
                        weight_decay=self.weight_decay,
                        data_seed=self.data_seed + 100_003,
                        check_every=self.check_every,
                        max_step_evals=None,
                        confirm_stochastic=False,
                        max_trial_seconds=rem_sec,
                    )
                    confirm_ev.evaluate([configs[idx]], max_steps=steps)
                    self.total_step_evals += confirm_ev.total_step_evals
                    if confirm_ev.solved:
                        confirmed_solved_ids.add(idx)
                        best_metrics[idx] = confirm_ev.best_metric
                        solved_here = True
                        break
                    rejected_confirm_ids.add(idx)
                    streak[idx] = 0
                if solved_here:
                    break

            keep = [p for p, ok in enumerate(eval_alive) if ok]
            if not keep:
                break
            if len(keep) < len(active_ids):
                _compact(keep)

            if step_num in rung_set and step_num < steps and len(active_ids) > 2:
                candidates = list(range(len(active_ids)))
                if stagnation_ok and step_num >= eff_check * 2:
                    improving = [
                        p for p in candidates if best_metrics[active_ids[p]] < prev_rung_best[active_ids[p]] * 0.99
                    ]
                    if len(improving) >= 2:
                        candidates = improving
                for idx in active_ids:
                    prev_rung_best[idx] = best_metrics[idx]

                target_k = max(2, math.ceil(len(candidates) / 2))
                candidates.sort(key=lambda p: best_metrics[active_ids[p]])
                keep_rung = sorted(candidates[:target_k])
                if len(keep_rung) < len(active_ids):
                    _compact(keep_rung)

        results: list[TrialResult] = []
        require_confirm = self.confirm_stochastic and self.template.meta.stochastic
        for i in range(n_cfg):
            bm = best_metrics[i]
            prog = _progress(self.template.init_metric, bm, target)
            is_sol = (
                (i in confirmed_solved_ids)
                if require_confirm
                else (math.isfinite(bm) and bm <= target and streak[i] >= confirm_needed)
            )
            if is_sol:
                self.configs_solved += 1
            tr = TrialResult(
                config=dict(configs[i]),
                best_metric=bm,
                progress=1.0 if is_sol else min(0.99, prog),
                solved=is_sol,
                steps_run=steps_per_cfg[i],
            )
            results.append(tr)
            self.history.append(tr)
            if bm < self.best_metric or (is_sol and not self.solved):
                if is_sol and not self.solved:
                    self.best_metric = bm
                    self.best_hparams = dict(configs[i])
                    self.solved = True
                elif (not self.solved or is_sol) and bm < self.best_metric:
                    self.best_metric = bm
                    self.best_hparams = dict(configs[i])
                    if is_sol:
                        self.solved = True
        if solved_here:
            self.solved = True
        self.configs_tried += n_cfg
        results.sort(key=lambda r: (not r.solved, r.best_metric))
        return results


class HPO(ABC):
    """Base protocol for pluggable hyperparameter search algorithms."""

    name: str
    budget: float | None = None

    @abstractmethod
    def search(
        self,
        evaluator: TrialEvaluator,
        space: tuple[SpaceDim, ...],
        *,
        warm_starts: Sequence[dict[str, float]] = (),
        seed: int = 0,
    ) -> None:
        """Search ``space`` using ``evaluator`` until solved or budget exhausted."""


def _sample_lr_backoff(
    anchor: dict[str, float],
    space: tuple[SpaceDim, ...],
    factors: Sequence[float] = (0.5, 0.25, 2.0),
) -> list[dict[str, float]]:
    """Build step-size backoff/step-up variants around ``anchor`` to catch SHA crossover."""
    lr_dim = next((d for d in space if d.name == "lr"), None)
    if lr_dim is None:
        return []
    base = {d.name: anchor.get(d.name, d.decode(0.5)) for d in space}
    base_lr = base["lr"]
    out: list[dict[str, float]] = []
    seen_lrs = {round(base_lr, 12)}
    for mult in factors:
        cand_lr = min(lr_dim.high, max(lr_dim.low, base_lr * float(mult)))
        key = round(cand_lr, 12)
        if key in seen_lrs:
            continue
        seen_lrs.add(key)
        cand = dict(base)
        cand["lr"] = cand_lr
        out.append(cand)
    return out


class ZoomedSHAHPO(HPO):
    """Two-bracket crossover-safe Hyperband + local zoom SHA (dimension-fair default).

    Phase 0 screens warm starts conservatively ``(1/4, 1.0)``; Phase 1 screens a broad
    scrambled Sobol batch aggressively ``(1/16, 1/4, 1/2, 1.0)``; Phase 2 runs only if
    still unsolved at conservative ``(1/2, 1.0)`` combining LR backoff, local zoom, and a
    fresh Sobol safety net so late-blooming trajectories (e.g. Rosenbrock valleys or
    lower-LR constant-step optima) are not prematurely killed by early rungs.
    """

    def __init__(
        self,
        *,
        budget: float | None = None,
        explore_configs: int | None = None,
        warm_configs: int = 6,
        zoom_configs: int | None = None,
        min_zoom_progress: float = 0.15,
        name: str = "zoom_sha",
    ) -> None:
        self.name = name
        self.budget = budget
        self.explore_configs = explore_configs
        self.warm_configs = warm_configs
        self.zoom_configs = zoom_configs
        self.min_zoom_progress = min_zoom_progress

    def search(
        self,
        evaluator: TrialEvaluator,
        space: tuple[SpaceDim, ...],
        *,
        warm_starts: Sequence[dict[str, float]] = (),
        seed: int = 0,
    ) -> None:
        dim = max(1, len(space))
        warm_fracs = (1 / 4, 1.0)
        explore_fracs = (1 / 16, 1 / 4, 1 / 2, 1.0)
        cons_fracs = (1 / 2, 1.0)

        if self.budget is not None:
            c_warm = _expected_sha_cost_factor(warm_fracs, keep_min=2, n_ref=6)
            c_exp = _expected_sha_cost_factor(explore_fracs, keep_min=2, n_ref=16)
            c_cons = _expected_sha_cost_factor(cons_fracs, keep_min=2, n_ref=8)
            warm_n = (
                min(self.warm_configs, max(2, round(min(self.budget * 0.25, self.warm_configs * c_warm) / c_warm)))
                if (warm_starts and self.budget >= 3.0 and self.warm_configs > 0)
                else 0
            )
            rem_b = max(1.0, self.budget - warm_n * c_warm)
            cons_b = rem_b * 0.45 if (rem_b >= 3.0 and self.zoom_configs != 0) else 0.0
            exp_b = rem_b - cons_b
            explore_n = max(4, round(exp_b / c_exp))
            phase2_n = max(4, round(cons_b / c_cons)) if cons_b > 0 else 0
        else:
            warm_n = self.warm_configs if warm_starts else 0
            explore_n = self.explore_configs if self.explore_configs is not None else min(32, 12 + 4 * dim)
            phase2_n = max(0, int(self.zoom_configs)) if self.zoom_configs is not None else min(18, 6 + 3 * dim)

        anchors: list[TrialResult] = []
        if warm_n > 0:
            res = evaluator.run_halving(_sample_warm(warm_starts, warm_n, space, seed + 101), rung_fracs=warm_fracs)
            anchors.extend(res[:4])
        if (
            not evaluator.solved
            and explore_n > 0
            and (evaluator.remaining_step_evals is None or evaluator.remaining_step_evals > 0)
        ):
            res = evaluator.run_halving(_sample_sobol(explore_n, space, seed + 202), rung_fracs=explore_fracs)
            anchors.extend(res[:4])
        if (
            not evaluator.solved
            and phase2_n > 0
            and (evaluator.remaining_step_evals is None or evaluator.remaining_step_evals > 0)
        ):
            anchors.sort(key=lambda r: (not r.solved, r.best_metric))
            top_cfgs = [r.config for r in anchors if math.isfinite(r.best_metric)][:2]

            p2_cfgs: list[dict[str, float]] = []
            if top_cfgs:
                max_backoff = min(3, max(1, phase2_n // 3))
                p2_cfgs.extend(_sample_lr_backoff(top_cfgs[0], space)[:max_backoff])

            rem_p2 = max(0, phase2_n - len(p2_cfgs))
            safety_n = max(1, math.ceil(rem_p2 * 0.5)) if rem_p2 > 0 else 0
            local_n = max(0, rem_p2 - safety_n)
            if top_cfgs and local_n > 0 and evaluator.best_progress >= self.min_zoom_progress:
                p2_cfgs.extend(_sample_zoom(top_cfgs, local_n, space, seed + 303, radius=0.18))
            else:
                safety_n += local_n
            if safety_n > 0:
                p2_cfgs.extend(_sample_sobol(safety_n, space, seed + 409))
            if p2_cfgs:
                evaluator.run_halving(p2_cfgs[:phase2_n], rung_fracs=cons_fracs)


class SuccessiveHalvingHPO(HPO):
    """Single-bracket scrambled-Sobol Successive Halving."""

    def __init__(self, *, budget: float = 12.0, n_configs: int | None = None, name: str = "sha") -> None:
        self.name = name
        self.budget = budget
        self.n_configs = n_configs

    def search(
        self,
        evaluator: TrialEvaluator,
        space: tuple[SpaceDim, ...],
        *,
        warm_starts: Sequence[dict[str, float]] = (),
        seed: int = 0,
    ) -> None:
        fracs = (1 / 16, 1 / 4, 1 / 2, 1.0)
        n = self.n_configs
        if n is None:
            cost_f = _expected_sha_cost_factor(fracs, keep_min=2, n_ref=24)
            n = max(4, round(self.budget / cost_f))
        evaluator.run_halving(_sample_sobol(n, space, seed + 202), rung_fracs=fracs)


class HyperbandHPO(HPO):
    """Multi-bracket batched Hyperband splitting budget across aggressive/medium/conservative brackets."""

    def __init__(self, *, budget: float = 12.0, name: str = "hyperband") -> None:
        self.name = name
        self.budget = budget

    def search(
        self,
        evaluator: TrialEvaluator,
        space: tuple[SpaceDim, ...],
        *,
        warm_starts: Sequence[dict[str, float]] = (),
        seed: int = 0,
    ) -> None:
        brackets = (
            (1 / 16, 1 / 4, 1 / 2, 1.0),
            (1 / 4, 1 / 2, 1.0),
            (1 / 2, 1.0),
        )
        per_budget = self.budget / len(brackets)
        for idx, fracs in enumerate(brackets):
            if evaluator.solved:
                break
            if evaluator.remaining_step_evals is not None and evaluator.remaining_step_evals <= 0:
                break
            cost_f = _expected_sha_cost_factor(fracs, keep_min=2, n_ref=12)
            n = max(2, round(per_budget / cost_f))
            evaluator.run_halving(_sample_sobol(n, space, seed + 401 * (idx + 1)), rung_fracs=fracs)


class SobolHPO(HPO):
    """Full-fidelity scrambled Sobol quasi-random search."""

    def __init__(self, *, budget: float = 12.0, name: str = "sobol") -> None:
        self.name = name
        self.budget = budget

    def search(
        self,
        evaluator: TrialEvaluator,
        space: tuple[SpaceDim, ...],
        *,
        warm_starts: Sequence[dict[str, float]] = (),
        seed: int = 0,
    ) -> None:
        n = max(1, round(self.budget))
        evaluator.evaluate(_sample_sobol(n, space, seed + 202))


class RandomHPO(HPO):
    """Full-fidelity uniform random search."""

    def __init__(self, *, budget: float = 12.0, name: str = "random") -> None:
        self.name = name
        self.budget = budget

    def search(
        self,
        evaluator: TrialEvaluator,
        space: tuple[SpaceDim, ...],
        *,
        warm_starts: Sequence[dict[str, float]] = (),
        seed: int = 0,
    ) -> None:
        n = max(1, round(self.budget))
        evaluator.evaluate(_sample_random(n, space, seed + 307))


class OptunaHPO(HPO):
    """Sequential Optuna sampler wrapper (``tpe``, ``cmaes``, or ``gp``), lazily importing optuna."""

    def __init__(self, sampler: str = "tpe", *, budget: float = 12.0, name: str | None = None) -> None:
        self.sampler = sampler.lower()
        self.name = name or self.sampler
        self.budget = budget

    def _make_sampler(self, dim: int, seed: int, n_trials: int) -> Any:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        n_startup = max(2, min(10, n_trials // 3))
        if self.sampler == "tpe":
            return optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=n_startup)
        if self.sampler == "cmaes":
            if dim < 2:
                return optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup)
            return optuna.samplers.CmaEsSampler(seed=seed)
        if self.sampler == "gp":
            return optuna.samplers.GPSampler(seed=seed, n_startup_trials=n_startup)
        raise ValueError(f"Unknown Optuna sampler '{self.sampler}'. Expected 'tpe', 'cmaes', or 'gp'.")

    def search(
        self,
        evaluator: TrialEvaluator,
        space: tuple[SpaceDim, ...],
        *,
        warm_starts: Sequence[dict[str, float]] = (),
        seed: int = 0,
    ) -> None:
        import optuna

        n_trials = max(1, round(self.budget))
        study = optuna.create_study(
            direction="minimize", sampler=self._make_sampler(len(space), seed & 0x7FFF_FFFF, n_trials)
        )
        if warm_starts:
            best = warm_starts[0]
            enq = {d.name: d.encode(best.get(d.name, d.decode(0.5))) for d in space}
            study.enqueue_trial(enq)

        cap = max(evaluator.template.init_metric * 1e4, 1e6)
        div_val = math.log(cap) + 2.0
        for _ in range(n_trials):
            if evaluator.solved:
                break
            if evaluator.remaining_step_evals is not None and evaluator.remaining_step_evals <= 0:
                break
            trial = study.ask()
            cfg = {d.name: d.decode(trial.suggest_float(d.name, 0.0, 1.0)) for d in space}
            res = evaluator.evaluate([cfg])
            if not res:
                break
            m = res[0].best_metric
            val = math.log(max(min(float(m), cap), 1e-12)) if math.isfinite(m) else div_val
            study.tell(trial, val)


class FixedHPO(HPO):
    """Evaluate a single fixed hyperparameter configuration (zero search overhead)."""

    def __init__(self, hparams: dict[str, float], *, name: str = "fixed") -> None:
        self.name = name
        self.hparams = dict(hparams)
        self.budget = 1.0

    def search(
        self,
        evaluator: TrialEvaluator,
        space: tuple[SpaceDim, ...],
        *,
        warm_starts: Sequence[dict[str, float]] = (),
        seed: int = 0,
    ) -> None:
        evaluator.evaluate([self.hparams])


class TransferHPO(HPO):
    """Sentinel HPO transferring frozen winning hyperparameters from another candidate."""

    def __init__(self, source: str, *, name: str | None = None) -> None:
        self.source = source
        self.name = name or f"transfer:{source}"
        self.budget = 1.0

    def search(
        self,
        evaluator: TrialEvaluator,
        space: tuple[SpaceDim, ...],
        *,
        warm_starts: Sequence[dict[str, float]] = (),
        seed: int = 0,
    ) -> None:
        if warm_starts:
            evaluator.evaluate([warm_starts[0]])
        else:
            evaluator.evaluate([{d.name: d.decode(0.5) for d in space}])


@dataclass(frozen=True, slots=True)
class HPOConfig:
    """Compact convenience config passed to ``RunConfig`` when constructing default HPOs."""

    explore_configs: int | None = None
    warm_configs: int = 6
    zoom_configs: int | None = None
    check_every: int = 32
    min_zoom_progress: float = 0.15
    budget: float | None = None


def resolve_hpo(spec: str | HPO | HPOConfig, *, budget: float | None = None, hpo_cfg: HPOConfig | None = None) -> HPO:
    """Resolve a preset string, ``HPO`` instance, or ``HPOConfig`` into an ``HPO`` searcher."""
    if isinstance(spec, HPO):
        return spec
    if isinstance(spec, HPOConfig):
        return ZoomedSHAHPO(
            budget=budget if budget is not None else spec.budget,
            explore_configs=spec.explore_configs,
            warm_configs=spec.warm_configs,
            zoom_configs=spec.zoom_configs,
            min_zoom_progress=spec.min_zoom_progress,
        )
    if not isinstance(spec, str):
        raise TypeError(f"Unsupported HPO specification: {type(spec)!r}")

    key = spec.strip().lower()
    if key.startswith("transfer:"):
        return TransferHPO(spec.strip().split(":", 1)[1])

    eff_budget = budget if budget is not None else (hpo_cfg.budget if hpo_cfg is not None else None)
    if key in ("zoom_sha", "sha_zoom", "default"):
        cfg = hpo_cfg or HPOConfig()
        return ZoomedSHAHPO(
            budget=eff_budget,
            explore_configs=cfg.explore_configs,
            warm_configs=cfg.warm_configs,
            zoom_configs=cfg.zoom_configs,
            min_zoom_progress=cfg.min_zoom_progress,
        )
    if key == "sha":
        return SuccessiveHalvingHPO(budget=eff_budget if eff_budget is not None else 12.0)
    if key == "hyperband":
        return HyperbandHPO(budget=eff_budget if eff_budget is not None else 12.0)
    if key == "sobol":
        return SobolHPO(budget=eff_budget if eff_budget is not None else 12.0)
    if key == "random":
        return RandomHPO(budget=eff_budget if eff_budget is not None else 12.0)
    if key in ("tpe", "cmaes", "gp"):
        return OptunaHPO(key, budget=eff_budget if eff_budget is not None else 12.0)
    raise ValueError(
        f"Unknown HPO '{spec}'. Expected one of: zoom_sha, sha, hyperband, sobol, random, tpe, cmaes, gp, transfer:<name>."
    )


def evaluate_probe(
    candidate: Candidate | OptimizerSpec,
    template: Task,
    *,
    steps: int,
    hpo: HPO | HPOConfig | str | None = None,
    precision: PrecisionSpec | str | torch.dtype | None = None,
    schedule: ScheduleSpec | str | None = None,
    clip: ClipSpec | str | None = None,
    ema: EMASpec | str | None = None,
    warm_starts: Sequence[dict[str, float]] = (),
    weight_decay: float = 0.0,
    check_every: int = 32,
    seed: int = 0,
    confirm_stochastic: bool = True,
    max_trial_seconds: float | None = None,
) -> ProbeRecord:
    """Evaluate ``candidate`` (or ``OptimizerSpec``) on ``template`` via ``TrialEvaluator``."""
    if isinstance(candidate, Candidate):
        opt_spec = candidate.optimizer
        hpo_obj = resolve_hpo(hpo) if hpo is not None else candidate.hpo
        prec_obj = resolve_precision(precision) if precision is not None else candidate.precision
        sched_obj = resolve_schedule(schedule) if schedule is not None else resolve_schedule(candidate.schedule)
        clip_obj = resolve_clip(clip) if clip is not None else resolve_clip(candidate.clip)
        ema_obj = resolve_ema(ema) if ema is not None else resolve_ema(candidate.ema)
        cand_name = candidate.name
        axes = dict(candidate.axes)
    else:
        opt_spec = candidate
        hpo_obj = resolve_hpo(hpo if hpo is not None else HPOConfig())
        prec_obj = resolve_precision(precision if precision is not None else template.dtype)
        sched_obj = resolve_schedule(schedule) if schedule is not None else resolve_schedule("constant")
        clip_obj = resolve_clip(clip) if clip is not None else resolve_clip("none")
        ema_obj = resolve_ema(ema) if ema is not None else resolve_ema("none")
        cand_name = opt_spec.name
        axes = {
            "optimizer": opt_spec.name,
            "hpo": hpo_obj.name,
            "precision": prec_obj.name,
            "storage": opt_spec.storage,
            "schedule": sched_obj.name,
            "clip": clip_obj.name,
            "ema": ema_obj.name,
        }

    eff_steps = max(1, int(template.effective_steps(int(steps))))
    eff_check = hpo.check_every if isinstance(hpo, HPOConfig) else check_every
    max_evals = round(hpo_obj.budget * eff_steps) if hpo_obj.budget is not None else None
    space = opt_spec.active_space(template.init_params)

    if not math.isfinite(template.init_metric) or any(not torch.isfinite(p).all() for p in template.init_params):
        meta = template.task.meta
        return ProbeRecord(
            candidate=cand_name,
            axes=axes,
            task=meta.name,
            family=meta.family,
            tags=tuple(sorted(meta.tags)),
            seed=int(template.seed),
            difficulty=template.difficulty,
            difficulty_desc=template.difficulty_desc,
            solved=False,
            progress=0.0,
            best_metric=math.inf,
            init_metric=template.init_metric,
            target_metric=template.target_metric,
            steps_used=0,
            steps_budget=eff_steps,
            step_evals=0,
            configs_tried=0,
            wall_seconds=0.0,
            hparams={},
            weight_decay=weight_decay,
            configs_solved=0,
        )

    t0 = time.perf_counter()
    evaluator = TrialEvaluator(
        opt_spec,
        template,
        prec_obj,
        schedule=sched_obj,
        clip=clip_obj,
        ema=ema_obj,
        steps=steps,
        weight_decay=weight_decay,
        data_seed=seed,
        check_every=eff_check,
        max_step_evals=max_evals,
        confirm_stochastic=confirm_stochastic,
        max_trial_seconds=max_trial_seconds,
    )
    hpo_obj.search(evaluator, space, warm_starts=warm_starts, seed=seed)
    wall = time.perf_counter() - t0

    meta = template.task.meta
    steps_used = max((r.steps_run for r in evaluator.history), default=0)
    return ProbeRecord(
        candidate=cand_name,
        axes=axes,
        task=meta.name,
        family=meta.family,
        tags=tuple(sorted(meta.tags)),
        seed=int(template.seed),
        difficulty=template.difficulty,
        difficulty_desc=template.difficulty_desc,
        solved=evaluator.solved,
        progress=evaluator.best_progress,
        best_metric=evaluator.best_metric,
        init_metric=template.init_metric,
        target_metric=template.target_metric,
        steps_used=steps_used,
        steps_budget=eff_steps,
        step_evals=evaluator.total_step_evals,
        configs_tried=evaluator.configs_tried,
        wall_seconds=wall,
        hparams=dict(evaluator.best_hparams),
        weight_decay=weight_decay,
        configs_solved=evaluator.configs_solved,
    )
