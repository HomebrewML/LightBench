"""PrismBO: Unified telemetry-aware, stability-bounded Bayesian hyperparameter optimizer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from torch.quasirandom import SobolEngine

from .acquisition import (
    TrustRegionState,
    lcb_score_for_max_np,
    log_ei_min_and_grad_np,
    log_ei_min_np,
    optimize_acquisition,
)
from .space import SearchSpace
from .surrogate import (
    CalibratedGradGP,
    ExactGPModel,
    PriorStudy,
    RGPETransferPrior,
    TargetWarper,
    TelemetrySurrogateSuite,
    fit_hdiff_prior,
    fit_telemetry_ensemble_prior,
)
from .telemetry import TrialTelemetry


def _build_group_dims(space: SearchSpace) -> list[list[int]]:
    """Build semantic parameter-group index lists from SearchSpace (returns [] if <2 groups)."""
    groups: list[list[int]] = []
    covered: set[int] = set()
    for _dim_idx, g_name in space.lr_group_indices():
        gdims = space.group_param_indices(g_name, max_dims=4)
        if gdims:
            groups.append(gdims)
            covered.update(gdims)
    by_role: dict[str, list[int]] = {}
    for i, p in enumerate(space.params):
        if i in covered:
            continue
        if p.role != "generic":
            by_role.setdefault(p.role, []).append(i)
    for r_dims in by_role.values():
        if r_dims:
            groups.append(r_dims)
    return groups if len(groups) >= 2 else []


@dataclass
class PrismBOConfig:
    """Configuration for PrismBO with explicit toggles for every SOTA component."""

    # Surrogate model
    kernel: str = "matern32"
    use_hvarfner_prior: bool = True
    fix_outputscale: bool = True
    output_warp: str = "power_auto"
    iso_small_n_threshold: int = 0
    gp_restarts: int = 3
    gp_max_iter: int = 80
    noise_min: float = 1e-6
    noise_max: float = 0.5

    # Acquisition & search
    acquisition: str = "log_ei"  # "log_ei", "log_nei", "ei_lcb", "lcb"
    lcb_kappa: float = 2.0
    use_trust_region: bool = True
    tr_length_init: float = 0.55
    tr_length_min: float = 0.02
    tr_expand: float = 1.6
    tr_shrink: float = 1.6
    tr_success_tol: int = 3
    tr_failure_tol: int | None = None
    use_raasp: bool = True
    use_lbfgs_acq: bool = True
    n_global_cands: int = 1024
    n_local_cands: int = 1024
    n_acq_restarts: int = 4
    lbfgs_maxiter: int = 20
    dedup_tol: float = 1e-4

    # Stability & telemetry
    use_stability_gp: bool = True
    use_group_stability: bool = True
    use_telemetry_prior: bool = True
    use_curvature_prior: bool = True
    use_telemetry_proposals: bool = True
    telemetry_prior_weight: float = 2.0
    telemetry_prior_n0: float = 4.0
    curvature_prior_weight: float = 1.5
    curvature_prior_n0: float = 6.0
    curvature_prior_tau: float = 0.85
    curvature_prior_slope_sd: float = 0.35
    curvature_prior_min_obs: int = 2
    use_hdiff_prior: bool = True
    hdiff_prior_weight: float = 1.2
    hdiff_prior_n0: float = 6.0
    hdiff_multigroup_only: bool = True
    stability_weight: float = 1.0
    group_stability_scale: str = "sqrt"
    n_diag_proposals: int = 8

    # v4 high-D, stochastic-curvature, safe-DoE, and transfer toggles
    use_safe_doe: bool = True
    use_group_focused_dims: bool = True
    prefer_window_rho_on_stochastic: bool = True
    curvature_flat_slope_gate: bool = True
    use_telemetry_ensemble_prior: bool = False  # pruned: regressed v4_2 even post-LOOCV fix
    ensemble_r2_min: float = 0.25
    use_transfer_prior: bool = True  # no-op unless prior_studies is supplied
    transfer_prior_weight: float = 1.5
    transfer_prior_n0: float = 6.0
    transfer_reject_loss: float = 0.45

    # v5 breakthroughs (locked defaults from Phase 3 Dev ablations; remaining flags opt-in)
    multiscale_raasp: bool = False
    use_winh_root_fallback: bool = True
    use_grad_enhanced_gp: bool = True
    spherical_warp: bool = False
    use_msr_init: bool = False
    use_telemetry_aligned_transfer: bool = True

    # DoE & exploration schedule
    n_init: int | None = None
    center_first: bool = True
    early_telemetry_jump: bool = True
    early_jump_mode: str = "always"  # "always", "multigroup_or_div", "off"
    stagnation_exploration: bool = True
    stagnation_patience: int = 3
    force_global_prob: float = 0.0

    # Internal metadata
    extra: dict[str, Any] = field(default_factory=dict)


class PrismBO:
    """Unified Bayesian optimizer combining Hvarfner DSP, LogEI, TuRBO+RAASP, Stability GP, and white-box Telemetry."""

    def __init__(
        self,
        space: SearchSpace,
        config: PrismBOConfig | None = None,
        seed: int = 0,
        prior_studies: Sequence[PriorStudy] | None = None,
    ) -> None:
        self.space = space
        self.config = config if config is not None else PrismBOConfig()
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._group_dims = _build_group_dims(space)

        if self.config.n_init is None:
            self._n_init = max(3, min(space.dim + 1, 6))
        else:
            self._n_init = max(1, int(self.config.n_init))

        self._sobol = SobolEngine(space.dim, scramble=True, seed=self.seed + 11)
        self._X: list[np.ndarray] = []
        self._losses: list[float] = []
        self._telemetries: list[TrialTelemetry | None] = []
        self._fidelities: list[float] = []

        self._best_idx: int | None = None
        self._best_loss: float = float("inf")
        self._stagnation_count: int = 0
        self._n_suggested: int = 0
        self._early_jump_done: bool = False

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
            if self.config.use_trust_region
            else None
        )

        self.transfer_prior: RGPETransferPrior | None = None
        if prior_studies and self.config.use_transfer_prior:
            tp = RGPETransferPrior(
                space,
                prior_studies,
                weight=self.config.transfer_prior_weight,
                n0=self.config.transfer_prior_n0,
                reject_loss=self.config.transfer_reject_loss,
                use_hvarfner_prior=self.config.use_hvarfner_prior,
                use_telemetry_aligned_transfer=self.config.use_telemetry_aligned_transfer,
                seed=self.seed,
            )
            if tp.has_sources:
                self.transfer_prior = tp

        self.last_obj_gp: ExactGPModel | None = None
        self.last_grad_gp: CalibratedGradGP | None = None
        self.last_tel_suite: TelemetrySurrogateSuite | None = None

    @property
    def n_observed(self) -> int:
        return len(self._losses)

    @property
    def best_loss(self) -> float:
        return self._best_loss

    @property
    def best_params(self) -> dict[str, float | int] | None:
        if self._best_idx is None:
            return None
        return self.space.from_unit(self._X[self._best_idx])

    @property
    def best_unit(self) -> np.ndarray | None:
        if self._best_idx is None:
            return None
        return self._X[self._best_idx].copy()

    @property
    def best_telemetry(self) -> TrialTelemetry | None:
        if self._best_idx is None:
            return None
        return self._telemetries[self._best_idx]

    def observe(
        self,
        params: Mapping[str, Any] | np.ndarray,
        loss: float,
        telemetry: TrialTelemetry | None = None,
        fidelity: float = 1.0,
        *,
        is_unit: bool = False,
    ) -> None:
        """Record a completed or diverged trial evaluation."""
        u = np.asarray(params, dtype=np.float64).reshape(-1) if is_unit else self.space.to_unit(params)
        u = np.clip(u, 0.0, 1.0)
        y = float(loss)
        if not math.isfinite(y):
            y = float("inf")

        idx = len(self._losses)
        self._X.append(u)
        self._losses.append(y)
        self._telemetries.append(telemetry)
        self._fidelities.append(float(fidelity))

        finite = math.isfinite(y)
        improved = finite and (y < self._best_loss)
        if improved:
            self._best_loss = y
            self._best_idx = idx
            self._stagnation_count = 0
        elif idx >= self._n_init:
            self._stagnation_count += 1

        if self.tr_state is not None and idx >= self._n_init:
            self.tr_state.update(improved)

    def tell(
        self,
        params: Mapping[str, Any] | np.ndarray,
        loss: float,
        telemetry: TrialTelemetry | None = None,
        fidelity: float = 1.0,
        *,
        is_unit: bool = False,
    ) -> None:
        """Alias for observe()."""
        self.observe(params, loss, telemetry=telemetry, fidelity=fidelity, is_unit=is_unit)

    def _draw_init_unit(self, pending: Sequence[np.ndarray]) -> np.ndarray:
        idx = self.n_observed + len(pending)
        if idx == 0 and self.config.center_first:
            if self.transfer_prior is not None and not self.config.use_telemetry_aligned_transfer:
                wc = self.transfer_prior.warm_candidates(n=1, anchor=self.space.center())
                if len(wc) > 0:
                    return np.clip(wc[0], 0.0, 1.0)
            return self.space.center()
        # Early 1-step telemetry jump right after center trial if telemetry reports clear LR miscalibration.
        ej_mode = "off" if not self.config.early_telemetry_jump else self.config.early_jump_mode
        lr_groups = self.space.lr_group_indices()
        if (
            idx == 1
            and not self._early_jump_done
            and ej_mode != "off"
            and self.config.use_telemetry_proposals
            and self._telemetries
            and self._telemetries[0] is not None
            and lr_groups
            and (
                ej_mode == "always"
                or (ej_mode == "multigroup_or_div" and (self._telemetries[0].diverged or len(lr_groups) >= 2))
            )
        ):
            suite = TelemetrySurrogateSuite(
                self.space,
                use_stability_gp=self.config.use_stability_gp,
                use_group_stability=self.config.use_group_stability,
                use_telemetry_prior=self.config.use_telemetry_prior,
                use_curvature_prior=self.config.use_curvature_prior,
                telemetry_prior_weight=self.config.telemetry_prior_weight,
                telemetry_prior_n0=self.config.telemetry_prior_n0,
                prefer_window_rho_on_stochastic=self.config.prefer_window_rho_on_stochastic,
                curvature_flat_slope_gate=self.config.curvature_flat_slope_gate,
                use_winh_root_fallback=self.config.use_winh_root_fallback,
                use_group_focused_dims=self.config.use_group_focused_dims,
                stability_weight=self.config.stability_weight,
                group_stability_scale=self.config.group_stability_scale,
                use_hvarfner_prior=self.config.use_hvarfner_prior,
                seed=self.seed,
            )
            cands = suite.propose_diagnostic_candidates(self._X[0], self._telemetries[0], n_cands=1, rng=self._rng)
            if len(cands) > 0 and np.linalg.norm(cands[0] - self._X[0]) > 0.04:
                self._early_jump_done = True
                return np.clip(cands[0], 0.0, 1.0)

        # Safe telemetry-guided DoE: only activates when crashes or active stability/curvature telemetry exist.
        if self.config.use_safe_doe and self.n_observed >= 2:
            has_crash_or_tel = any(
                (not math.isfinite(loss_i)) or (t is not None and (t.diverged or bool(t.groups)))
                for loss_i, t in zip(self._losses, self._telemetries)
            )
            if has_crash_or_tel and (
                self.config.use_stability_gp or self.config.use_group_stability or self.config.use_curvature_prior
            ):
                X_obs = np.asarray(self._X, dtype=np.float64)
                y_obs = np.asarray(self._losses, dtype=np.float64)
                suite = TelemetrySurrogateSuite(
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
                    seed=self.seed + 53 * (idx + 1),
                ).fit(X_obs, y_obs, self._telemetries)
                if suite._has_any_divergence or suite.curvature_model is not None or suite.group_stab_gps:
                    pool = (
                        SobolEngine(self.space.dim, scramble=True, seed=self.seed + 313 + idx * 17)
                        .draw(512)
                        .numpy()
                        .astype(np.float64)
                    )
                    X_seen = np.vstack([X_obs] + [p.reshape(1, -1) for p in pending]) if pending else X_obs
                    diffs = pool[:, None, :] - X_seen[None, :, :]
                    min_d = np.min(np.sqrt(np.sum(diffs * diffs, axis=-1)), axis=1)
                    score = 0.5 * np.log(np.maximum(min_d, 1e-4)) + suite.log_prob_stable_np(pool)
                    score = score + 0.5 * suite.log_telemetry_prior_np(pool, len(X_obs))
                    if self.transfer_prior is not None:
                        self.transfer_prior.update_weights(X_obs, y_obs, telemetries_target=self._telemetries)
                        score = score + 0.5 * self.transfer_prior.log_transfer_prior_np(pool, len(X_obs))
                    return np.clip(pool[int(np.argmax(score))], 0.0, 1.0)

        return np.clip(self._sobol.draw(1).numpy().reshape(-1).astype(np.float64), 0.0, 1.0)

    def _suggest_one_unit(
        self,
        X_all: np.ndarray,
        losses_all: np.ndarray,
        tels_all: list[TrialTelemetry | None],
        call_seed: int,
        *,
        is_batch_followup: bool = False,
        pending_x: Sequence[np.ndarray] | None = None,
        hallucinated_x: list[np.ndarray] | None = None,
        hallucinated_y_warped: list[float] | None = None,
        fit_surrogates: bool = True,
    ) -> np.ndarray:
        cfg = self.config
        n_total = len(losses_all)
        finite_mask = np.isfinite(losses_all)
        n_feas = int(np.sum(finite_mask))
        X_seen_all = np.vstack([X_all] + [p.reshape(1, -1) for p in pending_x]) if pending_x else X_all

        # Still inside initial DoE?
        if n_total < self._n_init and not is_batch_followup:
            return self._draw_init_unit(list(pending_x) if pending_x else [])

        # Fit telemetry/stability surrogate suite on ALL trials (including diverged!).
        use_any_tel = (
            cfg.use_stability_gp or cfg.use_group_stability or cfg.use_telemetry_prior or cfg.use_curvature_prior
        )
        tel_suite = TelemetrySurrogateSuite(
            self.space,
            use_stability_gp=cfg.use_stability_gp,
            use_group_stability=cfg.use_group_stability,
            use_telemetry_prior=cfg.use_telemetry_prior,
            use_curvature_prior=cfg.use_curvature_prior,
            telemetry_prior_weight=cfg.telemetry_prior_weight,
            telemetry_prior_n0=cfg.telemetry_prior_n0,
            curvature_prior_weight=cfg.curvature_prior_weight,
            curvature_prior_n0=cfg.curvature_prior_n0,
            curvature_prior_tau=cfg.curvature_prior_tau,
            curvature_prior_slope_sd=cfg.curvature_prior_slope_sd,
            curvature_prior_min_obs=cfg.curvature_prior_min_obs,
            prefer_window_rho_on_stochastic=cfg.prefer_window_rho_on_stochastic,
            curvature_flat_slope_gate=cfg.curvature_flat_slope_gate,
            use_winh_root_fallback=cfg.use_winh_root_fallback,
            use_group_focused_dims=cfg.use_group_focused_dims,
            stability_weight=cfg.stability_weight,
            group_stability_scale=cfg.group_stability_scale,
            use_hvarfner_prior=cfg.use_hvarfner_prior,
            seed=call_seed,
        )
        if fit_surrogates and use_any_tel and n_total >= 2:
            tel_suite.fit(X_all, losses_all, tels_all)
            self.last_tel_suite = tel_suite
        elif not fit_surrogates and self.last_tel_suite is not None:
            tel_suite = self.last_tel_suite

        # All-diverged regime: optimize stability probability + telemetry diagnostic escape + diversity!
        if n_feas == 0:
            extra = np.zeros((0, self.space.dim), dtype=np.float64)
            if cfg.use_telemetry_proposals and len(X_all) > 0 and len(tels_all) > 0:
                best_surv = max(
                    range(min(len(X_all), len(tels_all))),
                    key=lambda i: tels_all[i].steps_completed if tels_all[i] is not None else 0,
                )
                extra = tel_suite.propose_diagnostic_candidates(
                    X_all[best_surv], tels_all[best_surv], n_cands=cfg.n_diag_proposals, rng=self._rng
                )

            def _escape_batch_np(X_np: np.ndarray) -> np.ndarray:
                log_p = tel_suite.log_prob_stable_np(X_np)
                diffs = X_np[:, None, :] - X_seen_all[None, :, :]
                min_d = np.min(np.sqrt(np.sum(diffs * diffs, axis=-1)), axis=1)
                return log_p + 0.5 * np.log(np.maximum(min_d, 1e-4))

            def _escape_vg_np(x_np: np.ndarray) -> tuple[float, np.ndarray]:
                lp, lg = tel_suite.log_prob_stable_and_grad_np(x_np)
                diffs = x_np[None, :] - X_seen_all
                dists = np.sqrt(np.sum(diffs * diffs, axis=1))
                j = int(np.argmin(dists))
                md = max(float(dists[j]), 1e-4)
                val = lp + 0.5 * math.log(md)
                grad = lg + (0.5 / (md * md)) * diffs[j]
                return val, grad

            return optimize_acquisition(
                acq_batch_np=_escape_batch_np,
                acq_val_and_grad_np=_escape_vg_np,
                dim=self.space.dim,
                X_seen=X_seen_all,
                center=X_all[-1] if len(X_all) else self.space.center(),
                lengthscales=None,
                tr_state=None,
                use_raasp=cfg.use_raasp,
                multiscale_raasp=cfg.multiscale_raasp,
                group_dims=self._group_dims if cfg.multiscale_raasp else None,
                use_lbfgs=cfg.use_lbfgs_acq,
                n_global=cfg.n_global_cands,
                n_local=cfg.n_local_cands // 2,
                n_restarts=max(4, cfg.n_acq_restarts // 2),
                lbfgs_maxiter=cfg.lbfgs_maxiter,
                extra_candidates=extra,
                dedup_tol=cfg.dedup_tol,
                seed=call_seed,
            )

        # Normal regime: fit objective GP on finite observations (plus optional Kriging Believer hallucinations).
        X_feas = X_all[finite_mask]
        y_feas = losses_all[finite_mask]
        warper = TargetWarper(cfg.output_warp)
        y_warped = warper.fit_transform(y_feas)

        if hallucinated_x and hallucinated_y_warped:
            X_fit = np.vstack([X_feas, np.asarray(hallucinated_x, dtype=np.float64)])
            y_fit = np.concatenate([y_warped, np.asarray(hallucinated_y_warped, dtype=np.float64)])
        else:
            X_fit = X_feas
            y_fit = y_warped

        eff_kernel = cfg.kernel
        if cfg.iso_small_n_threshold > 0 and n_feas < cfg.iso_small_n_threshold:
            eff_kernel = "iso_matern52"

        obj_gp = ExactGPModel(
            kernel=eff_kernel,
            group_dims=self._group_dims if eff_kernel == "group_additive_matern32" else None,
            use_hvarfner_prior=cfg.use_hvarfner_prior,
            use_msr_init=cfg.use_msr_init,
            spherical_warp=cfg.spherical_warp,
            fix_outputscale=cfg.fix_outputscale,
            noise_min=cfg.noise_min,
            noise_max=cfg.noise_max,
            n_restarts=cfg.gp_restarts,
            max_iter=cfg.gp_max_iter,
            seed=call_seed,
        )
        obj_gp.fit(X_fit, y_fit, standardize_y=False)
        self.last_obj_gp = obj_gp

        active_gp: ExactGPModel | CalibratedGradGP = obj_gp
        self.last_grad_gp = None
        lr_groups = self.space.lr_group_indices()
        if (
            cfg.use_grad_enhanced_gp
            and not cfg.spherical_warp
            and not hallucinated_x
            and lr_groups
            and n_feas >= 4
            and len(tels_all) >= len(losses_all)
        ):
            tels_feas_g = [tels_all[int(i)] for i in np.where(finite_mask)[0]]
            ggp = CalibratedGradGP(
                use_hvarfner_prior=cfg.use_hvarfner_prior,
                seed=call_seed + 613,
            ).fit(
                X_fit,
                y_fit,
                tels_feas_g,
                lr_groups,
                base_gp=obj_gp if obj_gp._eff_kernel == "matern52" else None,
            )
            self.last_grad_gp = ggp
            if ggp.use_grads:
                active_gp = ggp

        best_feas_local = int(np.argmin(y_feas))
        center = X_feas[best_feas_local].copy()
        best_global_idx = int(np.where(finite_mask)[0][best_feas_local])
        best_tel = tels_all[best_global_idx]

        # Incumbent value in warped space.
        if cfg.acquisition == "log_nei" and obj_gp.noise > 0.05:
            mu_obs, _ = active_gp.predict_np(X_feas)
            best_f = float(np.min(mu_obs))
        else:
            best_f = float(np.min(y_warped))

        # Update RGPE / TAT-RGPE transfer weights on target observations (zeroes out mismatched sources).
        if self.transfer_prior is not None and fit_surrogates:
            self.transfer_prior.update_weights(X_all[: len(losses_all)], losses_all, telemetries_target=tels_all)

        # Stagnation-aware global exploration trigger.
        force_global_p = float(cfg.force_global_prob)
        lcb_kappa = float(cfg.lcb_kappa)
        if cfg.stagnation_exploration and self._stagnation_count >= cfg.stagnation_patience:
            if (self._stagnation_count - cfg.stagnation_patience) % 3 == 0:
                force_global_p = 1.0
                lcb_kappa = max(lcb_kappa, 3.0)

        extra_parts: list[np.ndarray] = []
        if cfg.use_telemetry_proposals and lr_groups:
            ex_diag = tel_suite.propose_diagnostic_candidates(
                center, best_tel, n_cands=cfg.n_diag_proposals, rng=self._rng
            )
            if len(ex_diag) > 0:
                extra_parts.append(ex_diag)
        if self.transfer_prior is not None and sum(self.transfer_prior.weights) > 1e-6:
            ex_tr = self.transfer_prior.warm_candidates(n=2, anchor=center)
            if len(ex_tr) > 0:
                extra_parts.append(ex_tr)
        extra = np.vstack(extra_parts) if extra_parts else np.zeros((0, self.space.dim), dtype=np.float64)

        if cfg.acquisition == "lcb":
            use_lcb = True
        elif cfg.acquisition == "ei_lcb":
            use_lcb = ((n_total - self._n_init) % 3 == 1) or (force_global_p >= 0.99)
        else:
            use_lcb = False
        kappa_eff = lcb_kappa * math.sqrt(max(1.0, math.log(max(n_total, 2) * self.space.dim) / 2.0))
        use_tel_now = use_any_tel and n_total >= 2
        use_prior_now = use_tel_now and (cfg.use_telemetry_prior or cfg.use_curvature_prior)

        aux_prior: tuple[ExactGPModel, float] | None = None
        if (not cfg.hdiff_multigroup_only or len(lr_groups) >= 2) and n_feas >= 5 and len(tels_all) >= len(losses_all):
            tels_feas = [tels_all[int(i)] for i in np.where(finite_mask)[0]]
            if cfg.use_telemetry_ensemble_prior:
                ens = fit_telemetry_ensemble_prior(
                    X_feas,
                    y_warped,
                    tels_feas,
                    weight=cfg.hdiff_prior_weight,
                    n0=cfg.hdiff_prior_n0,
                    r2_min=cfg.ensemble_r2_min,
                    fallback_hdiff=cfg.use_hdiff_prior,
                    use_hvarfner_prior=cfg.use_hvarfner_prior,
                    seed=call_seed,
                )
                if ens is not None:
                    aux_prior = (ens[0], ens[1])
            elif cfg.use_hdiff_prior:
                aux_prior = fit_hdiff_prior(
                    X_feas,
                    y_warped,
                    tels_feas,
                    weight=cfg.hdiff_prior_weight,
                    n0=cfg.hdiff_prior_n0,
                    use_hvarfner_prior=cfg.use_hvarfner_prior,
                    seed=call_seed,
                )

        tr_prior = (
            self.transfer_prior
            if (self.transfer_prior is not None and sum(self.transfer_prior.weights) > 1e-6)
            else None
        )

        def _acq_batch_np(X_np: np.ndarray) -> np.ndarray:
            mu, sd = active_gp.predict_np(X_np)
            base = lcb_score_for_max_np(mu, sd, kappa_eff) if use_lcb else log_ei_min_np(mu, sd, best_f)
            if use_tel_now:
                base = base + tel_suite.log_prob_stable_np(X_np)
                if use_prior_now:
                    base = base + tel_suite.log_telemetry_prior_np(X_np, n_total)
            if aux_prior is not None:
                gp_h, dec_h = aux_prior
                mu_h, _ = gp_h.predict_np(X_np)
                base = base - dec_h * mu_h
            if tr_prior is not None:
                base = base + tr_prior.log_transfer_prior_np(X_np, n_total)
            return base

        def _acq_vg_np(x_np: np.ndarray) -> tuple[float, np.ndarray]:
            mu, sd, dmu, dsd = active_gp.predict_and_grad_np(x_np)
            if use_lcb:
                val = -(mu - kappa_eff * sd)
                grad = -(dmu - kappa_eff * dsd)
            else:
                val, grad = log_ei_min_and_grad_np(mu, sd, dmu, dsd, best_f)
            if use_tel_now:
                sv, sg = tel_suite.log_prob_stable_and_grad_np(x_np)
                val += sv
                grad = grad + sg
                if use_prior_now:
                    pv, pg = tel_suite.log_telemetry_prior_and_grad_np(x_np, n_total)
                    val += pv
                    grad = grad + pg
            if aux_prior is not None:
                gp_h, dec_h = aux_prior
                mu_h, _, dmu_h, _ = gp_h.predict_and_grad_np(x_np)
                val -= dec_h * mu_h
                grad = grad - dec_h * dmu_h
            if tr_prior is not None:
                tv, tg = tr_prior.log_transfer_prior_and_grad_np(x_np, n_total)
                val += tv
                grad = grad + tg
            return val, grad

        active_tr = self.tr_state if (self.tr_state is not None and n_feas >= 3) else None

        return optimize_acquisition(
            acq_batch_np=_acq_batch_np,
            acq_val_and_grad_np=_acq_vg_np,
            dim=self.space.dim,
            X_seen=X_seen_all,
            center=center,
            lengthscales=active_gp.lengthscales if n_feas >= max(4, self.space.dim) else None,
            tr_state=active_tr,
            use_raasp=cfg.use_raasp,
            multiscale_raasp=cfg.multiscale_raasp,
            group_dims=self._group_dims if cfg.multiscale_raasp else None,
            use_lbfgs=cfg.use_lbfgs_acq,
            n_global=cfg.n_global_cands,
            n_local=cfg.n_local_cands,
            n_restarts=cfg.n_acq_restarts,
            lbfgs_maxiter=cfg.lbfgs_maxiter,
            extra_candidates=extra,
            dedup_tol=cfg.dedup_tol,
            seed=call_seed,
            force_global_prob=force_global_p,
        )

    def suggest_unit(self, n: int = 1) -> np.ndarray:
        """Suggest n candidate vectors in [0, 1]^D (batch q > 1 via Kriging Believer)."""
        if n <= 0:
            return np.zeros((0, self.space.dim), dtype=np.float64)

        chosen: list[np.ndarray] = []
        if self.n_observed == 0 and n == 1:
            u = self._draw_init_unit([])
            self._n_suggested += 1
            return u.reshape(1, -1)

        if self.n_observed < self._n_init:
            n_doe = min(n, self._n_init - self.n_observed)
            for _ in range(n_doe):
                chosen.append(self._draw_init_unit(chosen))
            if len(chosen) >= n:
                self._n_suggested += len(chosen)
                return np.asarray(chosen[:n], dtype=np.float64)
            if self.n_observed < 2:
                while len(chosen) < n:
                    chosen.append(self._draw_init_unit(chosen))
                self._n_suggested += len(chosen)
                return np.asarray(chosen[:n], dtype=np.float64)

        X_all = np.asarray(self._X, dtype=np.float64) if self._X else np.zeros((0, self.space.dim), dtype=np.float64)
        losses_all = np.asarray(self._losses, dtype=np.float64)
        tels_all = list(self._telemetries)
        hall_x: list[np.ndarray] = []
        hall_y: list[float] = []

        n_rem = n - len(chosen)
        for k in range(n_rem):
            call_seed = self.seed + 1009 * (self._n_suggested + k + 1)
            u_next = self._suggest_one_unit(
                X_all,
                losses_all,
                tels_all,
                call_seed,
                is_batch_followup=(len(chosen) > 0),
                pending_x=chosen if chosen else None,
                hallucinated_x=hall_x if hall_x else None,
                hallucinated_y_warped=hall_y if hall_y else None,
                fit_surrogates=(k == 0),
            )
            chosen.append(u_next)
            if k + 1 < n_rem and self.last_obj_gp is not None:
                mu_h, _ = self.last_obj_gp.predict_np(u_next.reshape(1, -1))
                hall_x.append(u_next)
                hall_y.append(float(mu_h[0]))

        self._n_suggested += len(chosen)
        return np.asarray(chosen[:n], dtype=np.float64)

    def suggest(self, n: int = 1) -> list[dict[str, float | int]]:
        """Suggest n hyperparameter configurations as raw dicts."""
        U = self.suggest_unit(n=n)
        return self.space.from_unit_batch(U)

    def ask(self, n: int = 1) -> dict[str, float | int] | list[dict[str, float | int]]:
        """Convenience alias for suggest(); returns a dict when n=1 else a list."""
        res = self.suggest(n=n)
        return res[0] if n == 1 else res
