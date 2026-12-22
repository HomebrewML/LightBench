"""Multi-fidelity Freeze-Thaw runner combining MultiFidelityGP, power-law extrapolation, and Telemetry."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from torch.quasirandom import SobolEngine

from .acquisition import log_ei_min_and_grad_np, log_ei_min_np, optimize_acquisition
from .optimizer import PrismBOConfig
from .space import SearchSpace
from .surrogate import MultiFidelityGP, TelemetrySurrogateSuite
from .telemetry import TrialTelemetry


@dataclass
class FrozenConfig:
    """State of a resumable multi-fidelity configuration."""

    config_id: int
    unit: np.ndarray
    params: dict[str, float | int]
    current_step: int = 0
    history: list[tuple[int, float]] = field(default_factory=list)
    last_loss: float = float("inf")
    best_loss: float = float("inf")
    diverged: bool = False
    state: Any = None
    telemetry: TrialTelemetry | None = None
    completed: bool = False


ChunkFn = Callable[[dict[str, float | int], Any, int, int], tuple[float, Any, TrialTelemetry | None, bool]]


class FreezeThawRunner:
    """Dynamic Freeze-Thaw multi-fidelity HPO scheduler with cost-normalized LogEI.

    Probes new configs cheaply at rungs[0] (getting full per-group telemetry!) and
    resumes the highest-utility frozen checkpoint toward total_steps.
    """

    def __init__(
        self,
        space: SearchSpace,
        train_chunk_fn: ChunkFn,
        total_steps: int,
        *,
        rungs: Sequence[int] | None = None,
        max_step_budget: int | None = None,
        max_kept_checkpoints: int = 12,
        n_init_configs: int = 4,
        config: PrismBOConfig | None = None,
        seed: int = 0,
        use_dense_curve: bool = True,
        use_projected_ranking: bool = True,
        use_early_diag_ranking: bool = True,
    ) -> None:
        self.space = space
        self.train_chunk_fn = train_chunk_fn
        self.total_steps = max(int(total_steps), 2)
        if rungs is None:
            raw_rungs = [
                max(2, self.total_steps // 8),
                max(4, self.total_steps // 4),
                max(6, self.total_steps // 2),
                self.total_steps,
            ]
        else:
            raw_rungs = [max(1, min(int(r), self.total_steps)) for r in rungs]
            if raw_rungs[-1] != self.total_steps:
                raw_rungs.append(self.total_steps)
        self.rungs: list[int] = sorted(set(raw_rungs))
        self.max_step_budget = int(max_step_budget) if max_step_budget is not None else 12 * self.total_steps
        self.max_kept_checkpoints = max(2, int(max_kept_checkpoints))
        self.n_init_configs = max(2, int(n_init_configs))
        self.config = config if config is not None else PrismBOConfig()
        self.seed = int(seed)
        self.use_dense_curve = bool(use_dense_curve)
        self.use_projected_ranking = bool(use_projected_ranking)
        self.use_early_diag_ranking = bool(use_early_diag_ranking)
        self._sobol = SobolEngine(space.dim, scramble=True, seed=self.seed + 37)
        self._rng = np.random.default_rng(self.seed)

        self.configs: list[FrozenConfig] = []
        self._dense_curves: dict[int, list[tuple[int, float]]] = {}
        self.steps_used: int = 0
        self.best_full_loss: float = float("inf")
        self.best_full_params: dict[str, float | int] | None = None
        self.best_any_loss: float = float("inf")
        self.trace: list[dict[str, float | int | str]] = []

    def _next_rung(self, current_step: int) -> int | None:
        for r in self.rungs:
            if r > current_step:
                return r
        return None

    def _prune_checkpoints(self) -> None:
        active = [c for c in self.configs if c.state is not None and not c.completed and not c.diverged]
        if len(active) <= self.max_kept_checkpoints:
            return
        # Keep the best-performing configs and highest-progress ones.
        active.sort(key=lambda c: (c.last_loss, -c.current_step))
        for drop in active[self.max_kept_checkpoints :]:
            drop.state = None

    def _fit_models(self) -> tuple[MultiFidelityGP | None, TelemetrySurrogateSuite | None, float]:
        xs, ts, ys = [], [], []
        latest_x, latest_l, latest_t = [], [], []
        for c in self.configs:
            latest_x.append(c.unit)
            latest_l.append(float("inf") if c.diverged else float(c.last_loss))
            latest_t.append(c.telemetry)
            if not c.diverged:
                if self.use_dense_curve and c.config_id in self._dense_curves:
                    for step_k, loss_k in self._dense_curves[c.config_id]:
                        if math.isfinite(loss_k):
                            xs.append(c.unit)
                            ts.append(float(step_k))
                            ys.append(float(loss_k))
                for step_k, loss_k in c.history:
                    if math.isfinite(loss_k):
                        xs.append(c.unit)
                        ts.append(float(step_k))
                        ys.append(float(loss_k))

        mf_gp: MultiFidelityGP | None = None
        best_f = 0.0
        if len(ys) >= 3:
            mf_gp = MultiFidelityGP(
                self.total_steps,
                use_hvarfner_prior=self.config.use_hvarfner_prior,
                seed=self.seed + self.steps_used,
            )
            mf_gp.fit(np.asarray(xs), np.asarray(ts), np.asarray(ys))
            # Incumbent is best observed at full fidelity, else best warped observation overall.
            full_obs = [c.best_loss for c in self.configs if c.completed and not c.diverged and math.isfinite(c.best_loss)]
            if full_obs:
                best_full = min(full_obs)
                y_arr = np.asarray(ys, dtype=np.float64)
                y_w = mf_gp.warper.fit_transform(y_arr)
                full_mask = np.asarray(ts) >= self.total_steps
                best_f = float(np.min(y_w[full_mask])) if np.any(full_mask) else float(np.min(y_w))
                _ = best_full
            else:
                y_w = mf_gp.warper.fit_transform(np.asarray(ys, dtype=np.float64))
                best_f = float(np.min(y_w))

        tel_suite: TelemetrySurrogateSuite | None = None
        if len(latest_x) >= 2:
            tel_suite = TelemetrySurrogateSuite(
                self.space,
                use_stability_gp=self.config.use_stability_gp,
                use_group_stability=self.config.use_group_stability,
                use_telemetry_prior=self.config.use_telemetry_prior,
                use_curvature_prior=self.config.use_curvature_prior,
                telemetry_prior_weight=self.config.telemetry_prior_weight,
                telemetry_prior_n0=self.config.telemetry_prior_n0,
                curvature_prior_weight=self.config.curvature_prior_weight,
                curvature_prior_n0=self.config.curvature_prior_n0,
                curvature_prior_tau=self.config.curvature_prior_tau,
                curvature_prior_slope_sd=self.config.curvature_prior_slope_sd,
                curvature_prior_min_obs=self.config.curvature_prior_min_obs,
                stability_weight=self.config.stability_weight,
                group_stability_scale=self.config.group_stability_scale,
                use_hvarfner_prior=self.config.use_hvarfner_prior,
                seed=self.seed + self.steps_used,
            )
            tel_suite.fit(np.asarray(latest_x), np.asarray(latest_l), latest_t)

        return mf_gp, tel_suite, best_f

    def _early_ranking_bonus(self, c: FrozenConfig) -> float:
        """Uncertainty-damped power-law projection + early h_diff/u2w ranking bonus."""
        if c.telemetry is None:
            return 0.0
        bonus = 0.0
        if (
            self.use_projected_ranking
            and math.isfinite(c.telemetry.projected_loss)
            and math.isfinite(c.telemetry.loss_final)
        ):
            drop = c.telemetry.loss_final - c.telemetry.projected_loss
            scale = max(abs(c.telemetry.loss_final) * 0.1, 0.05)
            unc = c.telemetry.projected_uncertainty if math.isfinite(c.telemetry.projected_uncertainty) else 10.0
            conf = 1.0 / (1.0 + unc / max(abs(c.telemetry.projected_loss), 0.1))
            bonus += float(np.clip(drop / scale, -1.5, 2.0)) * conf * 0.75
        if self.use_early_diag_ranking and c.telemetry.groups:
            h_diff = float(
                np.mean([g.hypergrad_alignment_late - g.hypergrad_alignment_early for g in c.telemetry.groups.values()])
            )
            u2w_med = float(np.median([g.update_to_weight_median for g in c.telemetry.groups.values()]))
            bonus += float(np.clip(-h_diff * 0.8, -0.5, 0.5))
            if u2w_med > 1e-6:
                bonus += float(np.clip((math.log10(u2w_med) + 2.5) * 0.25, -0.4, 0.4))
        return bonus

    def _propose_new_unit(
        self,
        mf_gp: MultiFidelityGP | None,
        tel_suite: TelemetrySurrogateSuite | None,
        best_f: float,
    ) -> tuple[np.ndarray, float]:
        n_cfg = len(self.configs)
        if n_cfg == 0 and self.config.center_first:
            return self.space.center(), 1e6
        if n_cfg == 1 and self.config.early_telemetry_jump and self.configs[0].telemetry is not None:
            tmp_suite = TelemetrySurrogateSuite(self.space, seed=self.seed)
            cands = tmp_suite.propose_diagnostic_candidates(
                self.configs[0].unit, self.configs[0].telemetry, n_cands=1, rng=self._rng
            )
            if len(cands) > 0 and np.linalg.norm(cands[0] - self.configs[0].unit) > 0.04:
                return np.clip(cands[0], 0.0, 1.0), 1e5
        if n_cfg < self.n_init_configs or mf_gp is None:
            return np.clip(self._sobol.draw(1).numpy().reshape(-1).astype(np.float64), 0.0, 1.0), 1e4

        X_seen = np.asarray([c.unit for c in self.configs], dtype=np.float64)
        finite_cfgs = [c for c in self.configs if not c.diverged and math.isfinite(c.last_loss)]
        if finite_cfgs:
            best_cfg = min(finite_cfgs, key=lambda c: c.last_loss)
            center = best_cfg.unit.copy()
            best_tel = best_cfg.telemetry
        else:
            center = self.space.center()
            best_tel = None

        extra = np.zeros((0, self.space.dim), dtype=np.float64)
        if tel_suite is not None and self.config.use_telemetry_proposals and self.space.lr_group_indices():
            extra = tel_suite.propose_diagnostic_candidates(
                center, best_tel, n_cands=self.config.n_diag_proposals, rng=self._rng
            )

        use_prior_now = self.config.use_telemetry_prior or self.config.use_curvature_prior

        def _acq_batch_np(X_np: np.ndarray) -> np.ndarray:
            mu, sd = mf_gp.predict_np(X_np, steps=float(self.total_steps))
            base = log_ei_min_np(mu, sd, best_f)
            if tel_suite is not None:
                base = base + tel_suite.log_prob_stable_np(X_np)
                if use_prior_now:
                    base = base + tel_suite.log_telemetry_prior_np(X_np, n_cfg)
            return base

        def _acq_vg_np(x_np: np.ndarray) -> tuple[float, np.ndarray]:
            mu, sd, dmu, dsd = mf_gp.predict_and_grad_np(x_np, steps=float(self.total_steps))
            val, grad = log_ei_min_and_grad_np(mu, sd, dmu, dsd, best_f)
            if tel_suite is not None:
                sv, sg = tel_suite.log_prob_stable_and_grad_np(x_np)
                val += sv
                grad = grad + sg
                if use_prior_now:
                    pv, pg = tel_suite.log_telemetry_prior_and_grad_np(x_np, n_cfg)
                    val += pv
                    grad = grad + pg
            return val, grad

        u_new = optimize_acquisition(
            acq_batch_np=_acq_batch_np,
            acq_val_and_grad_np=_acq_vg_np,
            dim=self.space.dim,
            X_seen=X_seen,
            center=center,
            lengthscales=None,
            tr_state=None,
            use_raasp=self.config.use_raasp,
            use_lbfgs=self.config.use_lbfgs_acq,
            n_global=max(512, self.config.n_global_cands // 2),
            n_local=max(512, self.config.n_local_cands // 2),
            n_restarts=max(4, self.config.n_acq_restarts // 2),
            lbfgs_maxiter=30,
            extra_candidates=extra,
            dedup_tol=self.config.dedup_tol,
            seed=self.seed + 97 * (n_cfg + 1),
        )
        score_new = float(_acq_batch_np(u_new.reshape(1, -1))[0])
        return u_new, score_new

    def _run_chunk(self, cfg: FrozenConfig, target_step: int) -> None:
        start = cfg.current_step
        delta = target_step - start
        loss, new_state, telemetry, diverged = self.train_chunk_fn(cfg.params, cfg.state, start, target_step)
        actual_steps = delta
        if telemetry is not None and telemetry.diverged and telemetry.divergence_step is not None:
            actual_steps = max(1, min(delta, int(telemetry.divergence_step) - start + 1))
        self.steps_used += actual_steps
        cfg.current_step = target_step
        cfg.state = None if (diverged or target_step >= self.total_steps) else new_state
        cfg.telemetry = telemetry
        cfg.diverged = bool(diverged or not math.isfinite(loss) or (telemetry is not None and telemetry.diverged))
        if not cfg.diverged and math.isfinite(loss):
            cfg.last_loss = float(loss)
            cfg.best_loss = min(cfg.best_loss, float(loss))
            cfg.history.append((target_step, float(loss)))
            self.best_any_loss = min(self.best_any_loss, float(loss))
            # Record validation-aligned smoothed interior per-step curve anchors for MultiFidelityGP.
            if self.use_dense_curve and telemetry is not None and telemetry.loss_curve:
                pts = [(int(s), float(v)) for s, v in telemetry.loss_curve if math.isfinite(v) and v > 0.0]
                if len(pts) >= 6:
                    cur_lc_end = float(np.mean([v for _, v in pts[-3:]]))
                    offset = cfg.last_loss - cur_lc_end if math.isfinite(cur_lc_end) else 0.0
                    anchors = self._dense_curves.setdefault(cfg.config_id, [])
                    existing_t = {t for t, _ in anchors}
                    for frac in (0.33, 0.67):
                        idx = int(round(frac * (len(pts) - 1)))
                        lo, hi = max(0, idx - 1), min(len(pts), idx + 2)
                        t_mid = int(round(np.mean([p[0] for p in pts[lo:hi]]))) + 1
                        if 1 <= t_mid < target_step and t_mid not in existing_t:
                            v_sm = float(np.mean([p[1] for p in pts[lo:hi]])) + offset
                            if math.isfinite(v_sm) and v_sm > 0.0:
                                anchors.append((t_mid, v_sm))
                                existing_t.add(t_mid)
        else:
            cfg.last_loss = float("inf")
        if target_step >= self.total_steps and not cfg.diverged:
            cfg.completed = True
            if cfg.best_loss < self.best_full_loss:
                self.best_full_loss = cfg.best_loss
                self.best_full_params = dict(cfg.params)

        self.trace.append(
            {
                "config_id": cfg.config_id,
                "action": "start" if start == 0 else "thaw",
                "from_step": start,
                "to_step": target_step,
                "steps_used": self.steps_used,
                "loss": cfg.last_loss,
                "diverged": int(cfg.diverged),
                "best_full_loss": self.best_full_loss,
            }
        )
        self._prune_checkpoints()

    def run(self) -> dict[str, Any]:
        """Execute Freeze-Thaw HPO until max_step_budget is exhausted."""
        r0 = self.rungs[0]
        while self.steps_used + min(r0, 1) <= self.max_step_budget:
            remaining = self.max_step_budget - self.steps_used
            mf_gp, tel_suite, best_f = self._fit_models()

            # Candidate: start new config at r0 (if budget allows).
            can_start = remaining >= r0
            u_new: np.ndarray | None = None
            new_utility = -1e30
            if can_start:
                u_new, raw_score_new = self._propose_new_unit(mf_gp, tel_suite, best_f)
                new_utility = raw_score_new - math.log(float(r0))

            # Candidates: thaw existing resumable configs.
            best_thaw_cfg: FrozenConfig | None = None
            best_thaw_target = 0
            best_thaw_utility = -1e30
            n_full = sum(1 for c in self.configs if c.completed)

            if len(self.configs) >= self.n_init_configs and mf_gp is not None:
                for c in self.configs:
                    if c.diverged or c.completed or c.state is None:
                        continue
                    nxt = self._next_rung(c.current_step)
                    if nxt is None:
                        continue
                    delta = nxt - c.current_step
                    if delta > remaining:
                        continue
                    mu, sd = mf_gp.predict_np(c.unit.reshape(1, -1), steps=float(self.total_steps))
                    sc = float(log_ei_min_np(mu, sd, best_f)[0])
                    if tel_suite is not None:
                        sc += 0.5 * float(tel_suite.log_prob_stable_np(c.unit.reshape(1, -1))[0])
                    # Encourage promoting top partial configs when no full-budget trial exists yet.
                    bonus = 2.5 if (n_full == 0 and c.last_loss <= self.best_any_loss * 1.15) else 0.0
                    bonus += self._early_ranking_bonus(c)
                    # Small discount for power-law stalled curves.
                    if c.telemetry is not None and c.telemetry.stalled:
                        bonus -= 1.0
                    util = sc + bonus - math.log(float(delta))
                    if util > best_thaw_utility:
                        best_thaw_utility = util
                        best_thaw_cfg = c
                        best_thaw_target = nxt

            # Always run initial configs first.
            if len(self.configs) < self.n_init_configs and can_start and u_new is not None:
                cid = len(self.configs)
                cfg = FrozenConfig(config_id=cid, unit=u_new, params=self.space.from_unit(u_new))
                self.configs.append(cfg)
                self._run_chunk(cfg, r0)
                continue

            # Promotion equilibrium (Successive-Halving style): prevent endless shallow probing
            # whenever enough configs sit waiting at a rung without promoting the best half.
            forced_thaw_cfg: FrozenConfig | None = None
            forced_thaw_target = 0
            for r_idx in range(len(self.rungs) - 2, -1, -1):
                rk = self.rungs[r_idx]
                rnxt = self.rungs[r_idx + 1]
                delta = rnxt - rk
                if delta > remaining:
                    continue
                reached_rk = [c for c in self.configs if c.current_step >= rk and not c.diverged]
                promoted_rk = [c for c in self.configs if c.current_step >= rnxt]
                waiting_rk = [c for c in self.configs if c.current_step == rk and not c.diverged and c.state is not None]
                target_promos = max(1, len(reached_rk) // 2)
                if waiting_rk and len(promoted_rk) < target_promos:
                    # Pick best waiting config by MF-GP predicted full-fidelity loss (blended with early telemetry).
                    if mf_gp is not None:
                        def _score_wait(c: FrozenConfig) -> float:
                            mu, _ = mf_gp.predict_np(c.unit.reshape(1, -1), steps=float(self.total_steps))
                            st = 0.0
                            if tel_suite is not None:
                                st = -0.25 * float(tel_suite.log_prob_stable_np(c.unit.reshape(1, -1))[0])
                            return float(mu[0]) + st - 0.35 * self._early_ranking_bonus(c)
                        forced_thaw_cfg = min(waiting_rk, key=_score_wait)
                    else:
                        forced_thaw_cfg = min(waiting_rk, key=lambda c: c.last_loss)
                    forced_thaw_target = rnxt
                    break

            if forced_thaw_cfg is not None:
                self._run_chunk(forced_thaw_cfg, forced_thaw_target)
            elif best_thaw_cfg is not None and (not can_start or best_thaw_utility >= new_utility):
                self._run_chunk(best_thaw_cfg, best_thaw_target)
            elif can_start and u_new is not None:
                cid = len(self.configs)
                cfg = FrozenConfig(config_id=cid, unit=u_new, params=self.space.from_unit(u_new))
                self.configs.append(cfg)
                self._run_chunk(cfg, r0)
            else:
                break

        # If budget ended before any full-budget config completed, promote the best remaining partial estimate.
        if self.best_full_params is None:
            valid = [c for c in self.configs if not c.diverged and math.isfinite(c.best_loss)]
            if valid:
                best_c = max(valid, key=lambda c: (c.current_step, -c.best_loss))
                self.best_full_params = dict(best_c.params)
                self.best_full_loss = best_c.best_loss

        return {
            "best_full_loss": self.best_full_loss,
            "best_full_params": self.best_full_params,
            "best_any_loss": self.best_any_loss,
            "steps_used": self.steps_used,
            "n_configs": len(self.configs),
            "n_full_completed": sum(1 for c in self.configs if c.completed),
            "trace": self.trace,
        }
