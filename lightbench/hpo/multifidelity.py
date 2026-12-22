"""Multi-fidelity Freeze-Thaw runner & async event-driven scheduler combining FreezeThawGP, TrajectoryPredictor, TuRBO-RAASP, RGPE transfer, and Telemetry."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import erfc, log_ndtr
from torch.quasirandom import SobolEngine

from .acquisition import TrustRegionState, log_ei_min_and_grad_np, log_ei_min_np, optimize_acquisition
from .optimizer import PrismBOConfig, _build_group_dims
from .space import SearchSpace
from .surrogate import (
    FreezeThawGP,
    MultiFidelityGP,
    PriorStudy,
    RGPETransferPrior,
    TelemetrySurrogateSuite,
    TrajectoryPredictor,
)
from .telemetry import OnlinePruner, TrialTelemetry


@dataclass
class FrozenConfig:
    """State of a resumable multi-fidelity configuration."""

    config_id: int
    unit: np.ndarray
    params: dict[str, float | int]
    current_step: int = 0
    history: list[tuple[int, float]] = field(default_factory=list)
    rung_snapshots: dict[int, tuple[float, TrialTelemetry | None]] = field(default_factory=dict)
    last_loss: float = float("inf")
    best_loss: float = float("inf")
    diverged: bool = False
    state: Any = None
    telemetry: TrialTelemetry | None = None
    completed: bool = False
    in_flight: bool = False


@dataclass
class StartAction:
    """Action requesting a new config run from step 0 to target_step."""

    config_id: int
    params: dict[str, float | int]
    target_step: int
    from_step: int = 0
    kind: str = "start"


@dataclass
class ThawAction:
    """Action requesting resuming a frozen config from from_step to target_step."""

    config_id: int
    params: dict[str, float | int]
    from_step: int
    target_step: int
    kind: str = "thaw"


SchedulerAction = StartAction | ThawAction
ChunkFn = Callable[..., tuple[float, Any, TrialTelemetry | None, bool]]


def _mf_mes_scores_np(
    mu_l: np.ndarray,
    sd_l: np.ndarray,
    mu_h: np.ndarray,
    sd_h: np.ndarray,
    rho: np.ndarray,
    y_stars: np.ndarray,
) -> np.ndarray:
    """Takeno et al. (ICML 2020) closed-form log MF-MES score averaged over y_stars samples."""
    _ = (mu_l, sd_l)
    sd_h_s = np.maximum(sd_h, 1e-9)
    rho2 = np.clip(rho * rho, 0.0, 0.9999)
    mi_sum = np.zeros_like(mu_h, dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    inv_r2p = 1.0 / math.sqrt(2.0 * math.pi)
    for ys in y_stars:
        gam = (mu_h - float(ys)) / sd_h_s
        phi = inv_r2p * np.exp(-0.5 * np.minimum(gam * gam, 700.0))
        Phi = np.maximum(0.5 * erfc(-gam * inv_s2), 1e-12)
        v = phi / Phi
        # Truncated variance factor: clip(gamma * v + v^2, 0, 0.999)
        frac = np.clip(gam * v + v * v, 0.0, 0.999)
        mi_sum += -0.5 * np.log(np.maximum(1.0 - rho2 * frac, 1e-6))
    return np.log(np.maximum(mi_sum / float(max(len(y_stars), 1)), 1e-9))


class FreezeThawScheduler:
    """Event-driven Freeze-Thaw multi-fidelity HPO scheduler supporting async/parallel q > 1 workers.

    Exposes ``ask_action(n=1)`` and ``tell_result(...)`` cleanly decoupled from execution.
    All v4/v5 features can be toggled independently so v4 defaults stay preserved.
    """

    def __init__(
        self,
        space: SearchSpace,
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
        use_structured_gp: bool = True,
        use_mf_trust_region: bool = False,
        use_trajectory_predictor: bool = False,
        use_safe_doe: bool = True,
        use_endgame_alloc: bool = False,
        endgame_mult: float = 1.25,
        use_group_additive: bool = True,
        fidelity_kernel: str = "matern32",
        mf_acquisition: str = "log_ei",
        promo_divisor: int = 2,
        n_dense_anchors: int = 5,
        anchor_extra_noise: float = 0.03,
        prior_studies: Sequence[PriorStudy] | None = None,
        use_transfer_prior: bool = True,
        use_telemetry_aligned_transfer: bool | None = None,
        use_online_pruner: bool = False,
    ) -> None:
        if mf_acquisition not in ("log_ei", "mf_mes", "mfpi_random"):
            raise ValueError(f"Unknown mf_acquisition: {mf_acquisition}")
        self.space = space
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
        self._group_dims = _build_group_dims(space)

        self.use_dense_curve = bool(use_dense_curve)
        self.use_projected_ranking = bool(use_projected_ranking)
        self.use_early_diag_ranking = bool(use_early_diag_ranking)
        self.use_structured_gp = bool(use_structured_gp)
        self.use_mf_trust_region = bool(use_mf_trust_region)
        self.use_trajectory_predictor = bool(use_trajectory_predictor)
        self.use_safe_doe = bool(use_safe_doe)
        self.use_endgame_alloc = bool(use_endgame_alloc)
        self.endgame_mult = float(endgame_mult)
        self.use_group_additive = bool(use_group_additive)
        self.fidelity_kernel = str(fidelity_kernel)
        self.mf_acquisition = str(mf_acquisition)
        self.promo_divisor = max(2, int(promo_divisor))
        self.n_dense_anchors = max(0, int(n_dense_anchors))
        self.anchor_extra_noise = float(anchor_extra_noise)
        self.use_telemetry_aligned_transfer = (
            self.config.use_telemetry_aligned_transfer
            if use_telemetry_aligned_transfer is None
            else bool(use_telemetry_aligned_transfer)
        )
        self.use_online_pruner = bool(use_online_pruner)

        self._sobol = SobolEngine(space.dim, scramble=True, seed=self.seed + 37)
        self._rng = np.random.default_rng(self.seed)

        self.tr_state: TrustRegionState | None = (
            TrustRegionState(
                dim=space.dim,
                length_init=self.config.tr_length_init,
                length_min=self.config.tr_length_min,
                expand_factor=self.config.tr_expand,
                shrink_factor=self.config.tr_shrink,
                success_tol=self.config.tr_success_tol,
                failure_tol=self.config.tr_failure_tol,
            )
            if self.use_mf_trust_region
            else None
        )

        self.transfer_prior: RGPETransferPrior | None = None
        if prior_studies and (use_transfer_prior or self.config.use_transfer_prior):
            tp = RGPETransferPrior(
                space,
                prior_studies,
                weight=self.config.transfer_prior_weight,
                n0=self.config.transfer_prior_n0,
                reject_loss=self.config.transfer_reject_loss,
                use_hvarfner_prior=self.config.use_hvarfner_prior,
                use_telemetry_aligned_transfer=self.use_telemetry_aligned_transfer,
                seed=self.seed,
            )
            if tp.has_sources:
                self.transfer_prior = tp

        self.pruner: OnlinePruner | None = OnlinePruner(self.total_steps) if self.use_online_pruner else None
        self.traj_predictor = TrajectoryPredictor(min_pairs=4)

        self.configs: list[FrozenConfig] = []
        self._dense_curves: dict[int, list[tuple[int, float]]] = {}
        self.steps_used: int = 0
        self.steps_reserved: int = 0
        self.best_full_loss: float = float("inf")
        self.best_full_params: dict[str, float | int] | None = None
        self.best_any_loss: float = float("inf")
        self.best_loss_by_rung: dict[int, float] = {}
        self.trace: list[dict[str, float | int | str]] = []

    def _next_rung(self, current_step: int) -> int | None:
        for r in self.rungs:
            if r > current_step:
                return r
        return None

    def _prune_checkpoints(self) -> None:
        active = [
            c for c in self.configs if c.state is not None and not c.completed and not c.diverged and not c.in_flight
        ]
        if len(active) <= self.max_kept_checkpoints:
            return
        active.sort(key=lambda c: (c.last_loss, -c.current_step))
        for drop in active[self.max_kept_checkpoints :]:
            drop.state = None

    def _build_promoted_pairs(self) -> list[tuple[float, TrialTelemetry, float]]:
        pairs: list[tuple[float, TrialTelemetry, float]] = []
        for c in self.configs:
            if c.diverged or len(c.rung_snapshots) < 2:
                continue
            r_sorted = sorted(c.rung_snapshots.keys())
            for i in range(len(r_sorted) - 1):
                r_e, r_l = r_sorted[i], r_sorted[i + 1]
                le, te = c.rung_snapshots[r_e]
                ll, _tl = c.rung_snapshots[r_l]
                if te is not None and math.isfinite(le) and math.isfinite(ll):
                    pairs.append((float(le), te, float(ll)))
        return pairs

    def _fit_models(
        self,
    ) -> tuple[MultiFidelityGP | FreezeThawGP | None, TelemetrySurrogateSuite | None, float]:
        xs, ts, ys, cids, ens = [], [], [], [], []
        latest_x, latest_l, latest_t = [], [], []
        for c in self.configs:
            if c.in_flight and c.current_step == 0:
                continue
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
                            cids.append(c.config_id)
                            ens.append(self.anchor_extra_noise if self.use_structured_gp else 0.0)
                for step_k, loss_k in c.history:
                    if math.isfinite(loss_k):
                        xs.append(c.unit)
                        ts.append(float(step_k))
                        ys.append(float(loss_k))
                        cids.append(c.config_id)
                        ens.append(0.0)

        mf_gp: MultiFidelityGP | FreezeThawGP | None = None
        best_f = 0.0
        if len(ys) >= 3:
            if self.use_structured_gp:
                mf_gp = FreezeThawGP(
                    self.total_steps,
                    use_hvarfner_prior=self.config.use_hvarfner_prior,
                    use_group_additive=self.use_group_additive,
                    group_dims=self._group_dims if self.use_group_additive else None,
                    fidelity_kernel=self.fidelity_kernel,
                    seed=self.seed + self.steps_used,
                )
                mf_gp.fit(
                    np.asarray(xs, dtype=np.float64),
                    np.asarray(ts, dtype=np.float64),
                    np.asarray(ys, dtype=np.float64),
                    config_ids=np.asarray(cids, dtype=np.int64),
                    extra_noise=np.asarray(ens, dtype=np.float64),
                )
            else:
                mf_gp = MultiFidelityGP(
                    self.total_steps,
                    use_hvarfner_prior=self.config.use_hvarfner_prior,
                    seed=self.seed + self.steps_used,
                )
                mf_gp.fit(np.asarray(xs), np.asarray(ts), np.asarray(ys))

            full_obs = [
                c.best_loss for c in self.configs if c.completed and not c.diverged and math.isfinite(c.best_loss)
            ]
            if isinstance(mf_gp, FreezeThawGP) and mf_gp._yw_np is not None and mf_gp._steps_np is not None:
                y_w = mf_gp._yw_np
                s_w = mf_gp._steps_np
            else:
                y_w = mf_gp.warper.fit_transform(np.asarray(ys, dtype=np.float64))
                s_w = np.asarray(ts, dtype=np.float64)
            if full_obs:
                full_mask = s_w >= self.total_steps
                best_f = float(np.min(y_w[full_mask])) if np.any(full_mask) else float(np.min(y_w))
            else:
                best_f = float(np.min(y_w))

        if self.use_trajectory_predictor:
            self.traj_predictor.fit(self._build_promoted_pairs())

        if self.transfer_prior is not None and len(latest_x) >= 2:
            self.transfer_prior.update_weights(
                np.asarray(latest_x, dtype=np.float64),
                np.asarray(latest_l, dtype=np.float64),
                telemetries_target=latest_t,
            )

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
                prefer_window_rho_on_stochastic=self.config.prefer_window_rho_on_stochastic,
                curvature_flat_slope_gate=self.config.curvature_flat_slope_gate,
                use_winh_root_fallback=self.config.use_winh_root_fallback,
                use_group_focused_dims=self.config.use_group_focused_dims,
                stability_weight=self.config.stability_weight,
                group_stability_scale=self.config.group_stability_scale,
                use_hvarfner_prior=self.config.use_hvarfner_prior,
                seed=self.seed + self.steps_used,
            )
            tel_suite.fit(np.asarray(latest_x), np.asarray(latest_l), latest_t)

        return mf_gp, tel_suite, best_f

    def _sample_mf_mes_ystars(self, mf_gp: FreezeThawGP, best_f: float, k: int = 8) -> np.ndarray:
        grid = (
            SobolEngine(self.space.dim, scramble=True, seed=self.seed + 701 + self.steps_used)
            .draw(128)
            .numpy()
            .astype(np.float64)
        )
        mu_g, sd_g = mf_gp.predict_np(grid, steps=float(self.total_steps))
        z = self._rng.standard_normal((k, len(grid)))
        samples = mu_g[None, :] + sd_g[None, :] * z
        y_stars = np.min(samples, axis=1)
        return np.minimum(y_stars, best_f - 1e-4)

    def _early_ranking_bonus(self, c: FrozenConfig) -> float:
        """Uncertainty-damped power-law projection + early dynamics ranking bonus (or online TrajectoryPredictor)."""
        if c.telemetry is None:
            return 0.0
        if self.use_trajectory_predictor:
            return self.traj_predictor.score_bonus(c.last_loss, c.telemetry)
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
        mf_gp: MultiFidelityGP | FreezeThawGP | None,
        tel_suite: TelemetrySurrogateSuite | None,
        best_f: float,
        *,
        y_stars: np.ndarray | None = None,
        mfpi_h: float | None = None,
        mfpi_thresh: float | None = None,
    ) -> tuple[np.ndarray, float]:
        n_cfg = len(self.configs)
        if n_cfg == 0 and self.config.center_first:
            if self.transfer_prior is not None:
                wc = self.transfer_prior.warm_candidates(n=1, anchor=self.space.center())
                if len(wc) > 0:
                    return np.clip(wc[0], 0.0, 1.0), 1e6
            return self.space.center(), 1e6
        if n_cfg == 1 and self.config.early_telemetry_jump and self.configs[0].telemetry is not None:
            tmp_suite = TelemetrySurrogateSuite(
                self.space,
                prefer_window_rho_on_stochastic=self.config.prefer_window_rho_on_stochastic,
                curvature_flat_slope_gate=self.config.curvature_flat_slope_gate,
                use_winh_root_fallback=self.config.use_winh_root_fallback,
                use_group_focused_dims=self.config.use_group_focused_dims,
                seed=self.seed,
            )
            cands = tmp_suite.propose_diagnostic_candidates(
                self.configs[0].unit, self.configs[0].telemetry, n_cands=1, rng=self._rng
            )
            if len(cands) > 0 and np.linalg.norm(cands[0] - self.configs[0].unit) > 0.04:
                return np.clip(cands[0], 0.0, 1.0), 1e5

        if n_cfg < self.n_init_configs or mf_gp is None:
            if (
                self.use_safe_doe
                and tel_suite is not None
                and (tel_suite._has_any_divergence or tel_suite.curvature_model is not None or tel_suite.group_stab_gps)
            ):
                pool = (
                    SobolEngine(self.space.dim, scramble=True, seed=self.seed + 313 + n_cfg * 19)
                    .draw(512)
                    .numpy()
                    .astype(np.float64)
                )
                X_obs = np.asarray([c.unit for c in self.configs], dtype=np.float64)
                diffs = pool[:, None, :] - X_obs[None, :, :]
                min_d = np.min(np.sqrt(np.sum(diffs * diffs, axis=-1)), axis=1)
                score = 0.5 * np.log(np.maximum(min_d, 1e-4)) + tel_suite.log_prob_stable_np(pool)
                score = score + 0.5 * tel_suite.log_telemetry_prior_np(pool, n_cfg)
                if self.transfer_prior is not None and sum(self.transfer_prior.weights) > 1e-6:
                    score = score + 0.5 * self.transfer_prior.log_transfer_prior_np(pool, n_cfg)
                return np.clip(pool[int(np.argmax(score))], 0.0, 1.0), 1e4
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

        extra_parts: list[np.ndarray] = []
        if tel_suite is not None and self.config.use_telemetry_proposals and self.space.lr_group_indices():
            ex_d = tel_suite.propose_diagnostic_candidates(
                center, best_tel, n_cands=self.config.n_diag_proposals, rng=self._rng
            )
            if len(ex_d) > 0:
                extra_parts.append(ex_d)
        if self.transfer_prior is not None and sum(self.transfer_prior.weights) > 1e-6:
            ex_t = self.transfer_prior.warm_candidates(n=2, anchor=center)
            if len(ex_t) > 0:
                extra_parts.append(ex_t)
        extra = np.vstack(extra_parts) if extra_parts else np.zeros((0, self.space.dim), dtype=np.float64)

        use_prior_now = self.config.use_telemetry_prior or self.config.use_curvature_prior
        tr_prior = (
            self.transfer_prior
            if (self.transfer_prior is not None and sum(self.transfer_prior.weights) > 1e-6)
            else None
        )
        r0 = float(self.rungs[0])
        use_mes = self.mf_acquisition == "mf_mes" and isinstance(mf_gp, FreezeThawGP) and y_stars is not None
        use_mfpi = self.mf_acquisition == "mfpi_random" and mfpi_h is not None and mfpi_thresh is not None

        def _acq_batch_np(X_np: np.ndarray) -> np.ndarray:
            if use_mes and isinstance(mf_gp, FreezeThawGP) and y_stars is not None:
                ml, sl, mh, sh, rho = mf_gp.predict_joint_np(X_np, r0, float(self.total_steps))
                base = _mf_mes_scores_np(ml, sl, mh, sh, rho, y_stars)
            elif use_mfpi and mfpi_h is not None and mfpi_thresh is not None:
                mu, sd = mf_gp.predict_np(X_np, steps=mfpi_h)
                base = log_ndtr(np.clip((mfpi_thresh - mu) / np.maximum(sd, 1e-9), -12.0, 12.0))
            else:
                mu, sd = mf_gp.predict_np(X_np, steps=float(self.total_steps))
                base = log_ei_min_np(mu, sd, best_f)
            if tel_suite is not None:
                base = base + tel_suite.log_prob_stable_np(X_np)
                if use_prior_now:
                    base = base + tel_suite.log_telemetry_prior_np(X_np, n_cfg)
            if tr_prior is not None:
                base = base + tr_prior.log_transfer_prior_np(X_np, n_cfg)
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
            if tr_prior is not None:
                tv, tg = tr_prior.log_transfer_prior_and_grad_np(x_np, n_cfg)
                val += tv
                grad = grad + tg
            return val, grad

        ls = (
            mf_gp.lengthscales
            if (self.use_structured_gp and isinstance(mf_gp, FreezeThawGP) and len(finite_cfgs) >= 4)
            else None
        )
        active_tr = self.tr_state if (self.tr_state is not None and len(finite_cfgs) >= 3) else None

        u_new = optimize_acquisition(
            acq_batch_np=_acq_batch_np,
            acq_val_and_grad_np=_acq_vg_np if not (use_mes or use_mfpi) else None,
            dim=self.space.dim,
            X_seen=X_seen,
            center=center,
            lengthscales=ls,
            tr_state=active_tr,
            use_raasp=self.config.use_raasp,
            multiscale_raasp=self.config.multiscale_raasp,
            group_dims=self._group_dims if self.config.multiscale_raasp else None,
            use_lbfgs=self.config.use_lbfgs_acq and not (use_mes or use_mfpi),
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

    def _pick_one_action(self) -> SchedulerAction | None:
        r0 = self.rungs[0]
        remaining = self.max_step_budget - self.steps_used - self.steps_reserved
        if remaining < min(r0, 1):
            return None

        mf_gp, tel_suite, best_f = self._fit_models()

        y_stars: np.ndarray | None = None
        mfpi_h: float | None = None
        mfpi_thresh: float | None = None
        if mf_gp is not None:
            if self.mf_acquisition == "mf_mes" and isinstance(mf_gp, FreezeThawGP):
                y_stars = self._sample_mf_mes_ystars(mf_gp, best_f, k=8)
            elif self.mf_acquisition == "mfpi_random":
                mfpi_h = float(self._rng.uniform(float(r0), float(self.total_steps)))
                mfpi_thresh = float(best_f - math.exp(float(self._rng.normal(-2.0, 1.0))))

        # Endgame allocation: endgame_mult > 0 overrides default 1.5x threshold.
        eff_endgame = self.endgame_mult > 0.0 or self.use_endgame_alloc
        eg_mult = self.endgame_mult if self.endgame_mult > 0.0 else 1.5
        endgame = eff_endgame and remaining < eg_mult * float(self.total_steps)
        has_resumable = any(
            not c.diverged
            and not c.completed
            and not c.in_flight
            and c.state is not None
            and (self._next_rung(c.current_step) is not None)
            and ((self._next_rung(c.current_step) or 0) - c.current_step <= remaining)
            for c in self.configs
        )
        can_start = (remaining >= r0) and (not (endgame and has_resumable))

        u_new: np.ndarray | None = None
        new_utility = -1e30
        if can_start:
            u_new, raw_score_new = self._propose_new_unit(
                mf_gp,
                tel_suite,
                best_f,
                y_stars=y_stars,
                mfpi_h=mfpi_h,
                mfpi_thresh=mfpi_thresh,
            )
            new_utility = raw_score_new - math.log(float(r0))

        # Always run initial configs first.
        if len(self.configs) < self.n_init_configs and can_start and u_new is not None:
            cid = len(self.configs)
            cfg = FrozenConfig(config_id=cid, unit=u_new, params=self.space.from_unit(u_new), in_flight=True)
            self.configs.append(cfg)
            self.steps_reserved += r0
            return StartAction(config_id=cid, params=dict(cfg.params), target_step=r0)

        best_thaw_cfg: FrozenConfig | None = None
        best_thaw_target = 0
        best_thaw_utility = -1e30
        n_full = sum(1 for c in self.configs if c.completed)

        if len(self.configs) >= self.n_init_configs and mf_gp is not None:
            for c in self.configs:
                if c.diverged or c.completed or c.in_flight or c.state is None:
                    continue
                nxt = self._next_rung(c.current_step)
                if nxt is None:
                    continue
                delta = nxt - c.current_step
                if delta > remaining:
                    continue
                if self.mf_acquisition == "mf_mes" and isinstance(mf_gp, FreezeThawGP) and y_stars is not None:
                    ml, sl, mh, sh, rho = mf_gp.predict_joint_np(
                        c.unit.reshape(1, -1), float(nxt), float(self.total_steps), config_id=c.config_id
                    )
                    sc = float(_mf_mes_scores_np(ml, sl, mh, sh, rho, y_stars)[0])
                elif self.mf_acquisition == "mfpi_random" and mfpi_thresh is not None:
                    h_c = max(float(nxt), mfpi_h if mfpi_h is not None else float(self.total_steps))
                    if isinstance(mf_gp, FreezeThawGP):
                        mu, sd = mf_gp.predict_np(c.unit.reshape(1, -1), steps=h_c, config_id=c.config_id)
                    else:
                        mu, sd = mf_gp.predict_np(c.unit.reshape(1, -1), steps=h_c)
                    sc = float(log_ndtr(np.clip((mfpi_thresh - mu) / np.maximum(sd, 1e-9), -12.0, 12.0))[0])
                else:
                    if isinstance(mf_gp, FreezeThawGP):
                        mu, sd = mf_gp.predict_np(
                            c.unit.reshape(1, -1), steps=float(self.total_steps), config_id=c.config_id
                        )
                    else:
                        mu, sd = mf_gp.predict_np(c.unit.reshape(1, -1), steps=float(self.total_steps))
                    sc = float(log_ei_min_np(mu, sd, best_f)[0])
                if tel_suite is not None:
                    sc += 0.5 * float(tel_suite.log_prob_stable_np(c.unit.reshape(1, -1))[0])
                bonus = 2.5 if (n_full == 0 and c.last_loss <= self.best_any_loss * 1.15) else 0.0
                bonus += self._early_ranking_bonus(c)
                if c.telemetry is not None and c.telemetry.stalled:
                    bonus -= 1.0
                util = sc + bonus - math.log(float(delta))
                if util > best_thaw_utility:
                    best_thaw_utility = util
                    best_thaw_cfg = c
                    best_thaw_target = nxt

        # Promotion equilibrium (Successive-Halving style with configurable divisor / eta).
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
            waiting_rk = [
                c
                for c in self.configs
                if c.current_step == rk and not c.diverged and not c.in_flight and c.state is not None
            ]
            target_promos = max(1, len(reached_rk) // self.promo_divisor)
            if waiting_rk and len(promoted_rk) < target_promos:
                if mf_gp is not None:

                    def _score_wait(c: FrozenConfig) -> float:
                        if isinstance(mf_gp, FreezeThawGP):
                            mu, _ = mf_gp.predict_np(
                                c.unit.reshape(1, -1), steps=float(self.total_steps), config_id=c.config_id
                            )
                        else:
                            mu, _ = mf_gp.predict_np(c.unit.reshape(1, -1), steps=float(self.total_steps))
                        st = (
                            -0.25 * float(tel_suite.log_prob_stable_np(c.unit.reshape(1, -1))[0])
                            if tel_suite is not None
                            else 0.0
                        )
                        return float(mu[0]) + st - 0.35 * self._early_ranking_bonus(c)

                    forced_thaw_cfg = min(waiting_rk, key=_score_wait)
                else:
                    forced_thaw_cfg = min(waiting_rk, key=lambda c: c.last_loss)
                forced_thaw_target = rnxt
                break

        if forced_thaw_cfg is not None:
            forced_thaw_cfg.in_flight = True
            delta = forced_thaw_target - forced_thaw_cfg.current_step
            self.steps_reserved += delta
            return ThawAction(
                config_id=forced_thaw_cfg.config_id,
                params=dict(forced_thaw_cfg.params),
                from_step=forced_thaw_cfg.current_step,
                target_step=forced_thaw_target,
            )
        if best_thaw_cfg is not None and (not can_start or best_thaw_utility >= new_utility):
            best_thaw_cfg.in_flight = True
            delta = best_thaw_target - best_thaw_cfg.current_step
            self.steps_reserved += delta
            return ThawAction(
                config_id=best_thaw_cfg.config_id,
                params=dict(best_thaw_cfg.params),
                from_step=best_thaw_cfg.current_step,
                target_step=best_thaw_target,
            )
        if can_start and u_new is not None:
            cid = len(self.configs)
            cfg = FrozenConfig(config_id=cid, unit=u_new, params=self.space.from_unit(u_new), in_flight=True)
            self.configs.append(cfg)
            self.steps_reserved += r0
            return StartAction(config_id=cid, params=dict(cfg.params), target_step=r0)
        return None

    def ask_action(self, n: int = 1) -> list[SchedulerAction]:
        """Request up to n concurrent StartAction / ThawAction work items."""
        actions: list[SchedulerAction] = []
        for _ in range(max(0, int(n))):
            act = self._pick_one_action()
            if act is None:
                break
            actions.append(act)
        return actions

    def tell_result(
        self,
        config_id: int,
        target_step: int,
        loss: float,
        telemetry: TrialTelemetry | None = None,
        diverged: bool = False,
        state: Any = None,
    ) -> None:
        """Record completion of a StartAction or ThawAction."""
        cfg = self.configs[int(config_id)]
        start = cfg.current_step
        delta = max(0, int(target_step) - start)
        self.steps_reserved = max(0, self.steps_reserved - delta)
        cfg.in_flight = False

        actual_steps = delta
        if telemetry is not None and (telemetry.diverged or telemetry.early_pruned):
            if telemetry.divergence_step is not None:
                actual_steps = max(1, min(delta, int(telemetry.divergence_step) - start + 1))
            elif telemetry.steps_completed > start:
                actual_steps = max(1, min(delta, int(telemetry.steps_completed) - start))
        self.steps_used += actual_steps
        cfg.current_step = int(target_step)
        cfg.diverged = bool(
            diverged
            or not math.isfinite(loss)
            or (telemetry is not None and (telemetry.diverged or telemetry.early_pruned))
        )
        cfg.state = None if (cfg.diverged or int(target_step) >= self.total_steps) else state
        cfg.telemetry = telemetry

        improved_rung = False
        rk = int(target_step)
        if not cfg.diverged and math.isfinite(loss):
            lf = float(loss)
            cfg.last_loss = lf
            cfg.best_loss = min(cfg.best_loss, lf)
            cfg.history.append((rk, lf))
            cfg.rung_snapshots[rk] = (lf, telemetry)
            prev_rung_best = self.best_loss_by_rung.get(rk, float("inf"))
            if lf < prev_rung_best:
                self.best_loss_by_rung[rk] = lf
                improved_rung = True
            if lf < self.best_any_loss:
                self.best_any_loss = lf
            if (
                self.pruner is not None
                and int(target_step) >= self.total_steps
                and telemetry is not None
                and telemetry.loss_curve
            ):
                self.pruner.add_reference_curve(telemetry.loss_curve)
            # Record validation-aligned smoothed interior per-step curve anchors.
            if self.use_dense_curve and self.n_dense_anchors > 0 and telemetry is not None and telemetry.loss_curve:
                pts = [(int(s), float(v)) for s, v in telemetry.loss_curve if math.isfinite(v) and v > 0.0]
                if len(pts) >= 6:
                    cur_lc_end = float(np.mean([v for _, v in pts[-3:]]))
                    offset = cfg.last_loss - cur_lc_end if math.isfinite(cur_lc_end) else 0.0
                    anchors = self._dense_curves.setdefault(cfg.config_id, [])
                    existing_t = {t for t, _ in anchors}
                    fracs = (0.33, 0.67) if self.n_dense_anchors == 2 else np.linspace(0.2, 0.85, self.n_dense_anchors)
                    for frac in fracs:
                        idx = int(round(float(frac) * (len(pts) - 1)))
                        lo, hi = max(0, idx - 1), min(len(pts), idx + 2)
                        t_mid = int(round(np.mean([p[0] for p in pts[lo:hi]]))) + 1
                        if 1 <= t_mid < int(target_step) and t_mid not in existing_t:
                            v_sm = float(np.mean([p[1] for p in pts[lo:hi]])) + offset
                            if math.isfinite(v_sm) and v_sm > 0.0:
                                anchors.append((t_mid, v_sm))
                                existing_t.add(t_mid)
        else:
            cfg.last_loss = float("inf")

        if int(target_step) >= self.total_steps and not cfg.diverged:
            cfg.completed = True
            if cfg.best_loss < self.best_full_loss:
                self.best_full_loss = cfg.best_loss
                self.best_full_params = dict(cfg.params)
                improved_rung = True

        if self.tr_state is not None and len(self.configs) >= self.n_init_configs:
            self.tr_state.update(improved_rung)

        self.trace.append(
            {
                "config_id": cfg.config_id,
                "action": "start" if start == 0 else "thaw",
                "from_step": start,
                "to_step": int(target_step),
                "steps_used": self.steps_used,
                "loss": cfg.last_loss,
                "diverged": int(cfg.diverged),
                "best_full_loss": self.best_full_loss,
            }
        )
        self._prune_checkpoints()

    def summary(self) -> dict[str, Any]:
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


class FreezeThawRunner(FreezeThawScheduler):
    """Synchronous Freeze-Thaw runner built on FreezeThawScheduler with optional OnlinePruner forwarding."""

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
        use_structured_gp: bool = True,
        use_mf_trust_region: bool = False,
        use_trajectory_predictor: bool = False,
        use_safe_doe: bool = True,
        use_endgame_alloc: bool = False,
        endgame_mult: float = 1.25,
        use_group_additive: bool = True,
        fidelity_kernel: str = "matern32",
        mf_acquisition: str = "log_ei",
        promo_divisor: int = 2,
        n_dense_anchors: int = 5,
        anchor_extra_noise: float = 0.03,
        prior_studies: Sequence[PriorStudy] | None = None,
        use_transfer_prior: bool = True,
        use_telemetry_aligned_transfer: bool | None = None,
        use_online_pruner: bool = False,
    ) -> None:
        super().__init__(
            space,
            total_steps,
            rungs=rungs,
            max_step_budget=max_step_budget,
            max_kept_checkpoints=max_kept_checkpoints,
            n_init_configs=n_init_configs,
            config=config,
            seed=seed,
            use_dense_curve=use_dense_curve,
            use_projected_ranking=use_projected_ranking,
            use_early_diag_ranking=use_early_diag_ranking,
            use_structured_gp=use_structured_gp,
            use_mf_trust_region=use_mf_trust_region,
            use_trajectory_predictor=use_trajectory_predictor,
            use_safe_doe=use_safe_doe,
            use_endgame_alloc=use_endgame_alloc,
            endgame_mult=endgame_mult,
            use_group_additive=use_group_additive,
            fidelity_kernel=fidelity_kernel,
            mf_acquisition=mf_acquisition,
            promo_divisor=promo_divisor,
            n_dense_anchors=n_dense_anchors,
            anchor_extra_noise=anchor_extra_noise,
            prior_studies=prior_studies,
            use_transfer_prior=use_transfer_prior,
            use_telemetry_aligned_transfer=use_telemetry_aligned_transfer,
            use_online_pruner=use_online_pruner,
        )
        self.train_chunk_fn = train_chunk_fn
        try:
            self._accepts_pruner = "pruner" in inspect.signature(train_chunk_fn).parameters
        except (TypeError, ValueError):
            self._accepts_pruner = False

    def run(self) -> dict[str, Any]:
        """Execute Freeze-Thaw HPO until max_step_budget is exhausted."""
        while True:
            actions = self.ask_action(n=1)
            if not actions:
                break
            act = actions[0]
            cfg = self.configs[act.config_id]
            if self._accepts_pruner and self.pruner is not None:
                loss, new_state, telemetry, diverged = self.train_chunk_fn(
                    act.params, cfg.state, act.from_step, act.target_step, pruner=self.pruner
                )
            else:
                loss, new_state, telemetry, diverged = self.train_chunk_fn(
                    act.params, cfg.state, act.from_step, act.target_step
                )
            self.tell_result(
                act.config_id,
                act.target_step,
                loss,
                telemetry=telemetry,
                diverged=diverged,
                state=new_state,
            )
        return self.summary()
