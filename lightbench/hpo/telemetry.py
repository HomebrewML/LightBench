"""White-box per-group and per-step training telemetry for PrismBO."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

_EPS = 1e-12


def _safe_float(val: float, default: float = 0.0) -> float:
    return float(val) if math.isfinite(val) else default


def _compute_group_diagnostic(
    *,
    hypergrad_alignment_mean: float,
    overshoot_ratio_median: float,
    update_to_weight_median: float,
    grad_growth_ratio: float,
    param_growth_ratio: float,
    nonfinite_grad: bool,
    nonfinite_param: bool,
    nonfinite_update: bool,
    exploded: bool,
    n_pairs: int,
    w_hypergrad: float = 1.6,
    w_overshoot: float = 0.55,
    w_u2w_low: float = 0.35,
    w_u2w_high: float = 0.35,
) -> float:
    """Compute signed LR diagnostic d_g in [-3, 3]: >0 means LR too high, <0 means LR too low."""
    if nonfinite_grad or nonfinite_param or nonfinite_update:
        return 3.0
    if exploded:
        return 2.5

    diag = 0.0
    if n_pairs > 0:
        # Unbiased 1-step hypergradient alignment: >0 = overshot minimum, <0 = undershot minimum.
        diag += w_hypergrad * float(np.clip(hypergrad_alignment_mean, -1.0, 1.0))

        # Curvature/overshoot ratio rho = <(g_{t+1}-g_t), dw> / <-g_t, dw>: ~1 ideal, >1.5 overshoot.
        if math.isfinite(overshoot_ratio_median) and overshoot_ratio_median > 0.0:
            if overshoot_ratio_median > 1.3:
                diag += w_overshoot * float(np.clip(np.log(overshoot_ratio_median / 1.0), 0.0, 2.0))
            elif overshoot_ratio_median < 0.35:
                diag -= w_overshoot * 0.5 * float(np.clip(np.log(0.7 / max(overshoot_ratio_median, 1e-3)), 0.0, 2.0))

    # Scale-mild drift check: only nudge strongly at clear extremes so it generalizes across optimizers.
    if update_to_weight_median > 0.0:
        if update_to_weight_median > 0.25:
            diag += w_u2w_high * float(np.clip(np.log10(update_to_weight_median / 0.1), 0.0, 2.0))
        elif update_to_weight_median < 1e-5:
            diag -= w_u2w_low * float(np.clip(np.log10(1e-4 / max(update_to_weight_median, 1e-12)), 0.0, 2.5))

    if grad_growth_ratio > 20.0:
        diag += float(np.clip(0.4 * np.log10(grad_growth_ratio / 10.0), 0.0, 1.2))
    if param_growth_ratio > 5.0:
        diag += float(np.clip(0.4 * np.log10(param_growth_ratio / 3.0), 0.0, 1.0))

    return float(np.clip(diag, -3.0, 3.0))


@dataclass
class GroupDiagnostics:
    """Per-parameter-group training dynamics and stability summary."""

    name: str
    grad_norm_init: float = 0.0
    grad_norm_mid: float = 0.0
    grad_norm_final: float = 0.0
    grad_norm_max: float = 0.0
    grad_growth_ratio: float = 1.0
    param_norm_init: float = 0.0
    param_norm_final: float = 0.0
    param_growth_ratio: float = 1.0
    update_norm_mean: float = 0.0
    update_to_weight_median: float = 0.0
    update_to_weight_max: float = 0.0
    hypergrad_alignment_mean: float = 0.0
    hypergrad_alignment_early: float = 0.0
    hypergrad_alignment_late: float = 0.0
    overshoot_ratio_median: float = 0.0
    grad_snr_mean: float = 0.0
    step_loss_correlation: float = 0.0
    nonfinite_grad: bool = False
    nonfinite_param: bool = False
    nonfinite_update: bool = False
    exploded: bool = False
    group_stability_margin: float = 1.5
    lr_diagnostic: float = 0.0
    n_pairs: int = 0
    # v4 rich parameter stats
    param_rms_init: float = 0.0
    param_rms_final: float = 0.0
    param_std_final: float = 0.0
    param_mean_abs_final: float = 0.0
    param_rms_spread: float = 1.0
    # v4 rich gradient stats
    grad_rms_mean: float = 0.0
    grad_std_mean: float = 0.0
    grad_norm_cv: float = 0.0
    grad_snr_lag2: float = 0.0
    # v4 update & geometry stats
    update_to_weight_early: float = 0.0
    update_to_weight_late: float = 0.0
    radial_update_cos_mean: float = 0.0
    radial_update_cos_late: float = 0.0
    update_grad_cos_mean: float = 0.0
    # v4 multi-step windowed trajectory stats
    path_efficiency_mean: float = 0.0
    path_efficiency_early: float = 0.0
    path_efficiency_late: float = 0.0
    window_hypergrad_mean: float = 0.0
    window_hypergrad_early: float = 0.0
    window_hypergrad_late: float = 0.0
    window_overshoot_rho: float = 0.0
    progress_share: float = 0.0
    # v5 multi-role hypergradient & scale-invariant update-RMS stats
    lr_hypergrad_raw: float = 0.0
    window_lr_hypergrad_raw: float = 0.0
    wd_hypergrad_cos: float = 0.0  # sign matches dL/d(log wd): <0 => increase WD
    mom_hypergrad_cos: float = 0.0  # sign matches dL/d(1mbeta1): <0 => increase 1mbeta1 (less mom)
    u2w_rms_median: float = 0.0  # median per-tensor rms(dw) / (rms(w) + eps)

    def recompute_diagnostic(
        self,
        *,
        w_hypergrad: float = 1.6,
        w_overshoot: float = 0.55,
        w_u2w_low: float = 0.35,
        w_u2w_high: float = 0.35,
    ) -> float:
        self.lr_diagnostic = _compute_group_diagnostic(
            hypergrad_alignment_mean=self.hypergrad_alignment_mean,
            overshoot_ratio_median=self.overshoot_ratio_median,
            update_to_weight_median=self.update_to_weight_median,
            grad_growth_ratio=self.grad_growth_ratio,
            param_growth_ratio=self.param_growth_ratio,
            nonfinite_grad=self.nonfinite_grad,
            nonfinite_param=self.nonfinite_param,
            nonfinite_update=self.nonfinite_update,
            exploded=self.exploded,
            n_pairs=self.n_pairs,
            w_hypergrad=w_hypergrad,
            w_overshoot=w_overshoot,
            w_u2w_low=w_u2w_low,
            w_u2w_high=w_u2w_high,
        )
        return self.lr_diagnostic

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GroupDiagnostics":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


TELEMETRY_FEATURE_NAMES: tuple[str, ...] = (
    "loss_slope_log",
    "loss_slope_early",
    "loss_slope_late",
    "loss_curvature",
    "loss_auc_norm",
    "oscillation_rate",
    "total_variation_excess",
    "instability_index",
    "proj_drop_norm",
    "h_mean",
    "h_early",
    "h_late",
    "h_diff",
    "win_h_mean",
    "win_h_diff",
    "path_eff_mean",
    "path_eff_late",
    "log_u2w_med",
    "u2w_log_spread",
    "grad_snr_mean",
    "grad_norm_cv",
    "radial_update_cos_mean",
    "update_grad_cos_mean",
    "log_param_growth",
    "log_grad_growth",
    "progress_entropy",
)


@dataclass
class TrialTelemetry:
    """Full trajectory, stability, and per-group diagnostic summary of one trial."""

    steps_completed: int = 0
    max_steps: int = 1
    diverged: bool = False
    divergence_step: int | None = None
    divergence_reason: str | None = None
    blame_groups: list[str] = field(default_factory=list)
    stability_margin: float = 1.5
    loss_curve: list[tuple[int, float]] = field(default_factory=list)
    loss_init: float = float("nan")
    loss_best: float = float("nan")
    loss_final: float = float("nan")
    loss_slope_log: float = 0.0
    oscillation_rate: float = 0.0
    total_variation_excess: float = 0.0
    instability_index: float = 0.0
    projected_loss: float = float("nan")
    projected_uncertainty: float = float("nan")
    stalled: bool = False
    groups: dict[str, GroupDiagnostics] = field(default_factory=dict)
    global_diagnostic: float = 0.0
    # v4 trajectory & cross-group summary fields
    loss_tail_mean: float = float("nan")
    loss_slope_early: float = 0.0
    loss_slope_late: float = 0.0
    loss_curvature: float = 0.0
    loss_auc_norm: float = 1.0
    u2w_log_spread: float = 0.0
    progress_entropy: float = 1.0
    is_stochastic: bool = False
    early_pruned: bool = False

    def feature_vector(self) -> tuple[list[str], np.ndarray]:
        """Return a fixed-order, finite feature vector summarizing trajectory and group dynamics."""
        if math.isfinite(self.loss_final) and math.isfinite(self.projected_loss) and abs(self.loss_final) > 1e-12:
            drop = self.loss_final - self.projected_loss
            scale = max(abs(self.loss_final) * 0.1, 0.05)
            unc = self.projected_uncertainty if math.isfinite(self.projected_uncertainty) else 10.0
            conf = 1.0 / (1.0 + unc / max(abs(self.projected_loss), 0.1))
            proj_drop = float(np.clip((drop / scale) * conf, -5.0, 5.0))
        else:
            proj_drop = 0.0

        gs = list(self.groups.values())
        if gs:
            h_mean = float(np.mean([g.hypergrad_alignment_mean for g in gs]))
            h_early = float(np.mean([g.hypergrad_alignment_early for g in gs]))
            h_late = float(np.mean([g.hypergrad_alignment_late for g in gs]))
            h_diff = h_late - h_early
            win_h_vals = [g.window_hypergrad_mean for g in gs]
            win_h_mean = float(np.mean(win_h_vals))
            win_h_diff = float(np.mean([g.window_hypergrad_late - g.window_hypergrad_early for g in gs]))
            pe_mean = float(np.mean([g.path_efficiency_mean for g in gs]))
            pe_late = float(np.mean([g.path_efficiency_late for g in gs]))
            u2ws = [g.update_to_weight_median for g in gs if g.update_to_weight_median > 1e-12]
            log_u2w = float(np.clip(math.log10(float(np.median(u2ws))), -10.0, 2.0)) if u2ws else -10.0
            grad_snr = float(np.mean([g.grad_snr_mean for g in gs]))
            grad_cv = float(np.mean([g.grad_norm_cv for g in gs]))
            rad_cos = float(np.mean([g.radial_update_cos_mean for g in gs]))
            ug_cos = float(np.mean([g.update_grad_cos_mean for g in gs]))
            pgs = [max(g.param_growth_ratio, 1e-6) for g in gs]
            ggs = [max(g.grad_growth_ratio, 1e-6) for g in gs]
            log_pg = float(np.clip(math.log10(float(np.median(pgs))), -4.0, 4.0))
            log_gg = float(np.clip(math.log10(float(np.median(ggs))), -4.0, 4.0))
        else:
            h_mean = h_early = h_late = h_diff = 0.0
            win_h_mean = win_h_diff = 0.0
            pe_mean = pe_late = 0.0
            log_u2w = -10.0
            grad_snr = grad_cv = rad_cos = ug_cos = 0.0
            log_pg = log_gg = 0.0

        vals = np.array(
            [
                _safe_float(self.loss_slope_log),
                _safe_float(self.loss_slope_early),
                _safe_float(self.loss_slope_late),
                _safe_float(self.loss_curvature),
                _safe_float(self.loss_auc_norm, 1.0),
                _safe_float(self.oscillation_rate),
                _safe_float(self.total_variation_excess),
                _safe_float(self.instability_index),
                _safe_float(proj_drop),
                _safe_float(h_mean),
                _safe_float(h_early),
                _safe_float(h_late),
                _safe_float(h_diff),
                _safe_float(win_h_mean),
                _safe_float(win_h_diff),
                _safe_float(pe_mean),
                _safe_float(pe_late),
                _safe_float(log_u2w, -10.0),
                _safe_float(self.u2w_log_spread),
                _safe_float(grad_snr),
                _safe_float(grad_cv),
                _safe_float(rad_cos),
                _safe_float(ug_cos),
                _safe_float(log_pg),
                _safe_float(log_gg),
                _safe_float(self.progress_entropy, 1.0),
            ],
            dtype=np.float64,
        )
        vals = np.where(np.isfinite(vals), vals, 0.0)
        return list(TELEMETRY_FEATURE_NAMES), vals

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["loss_curve"] = [[int(s), _safe_float(v, 0.0)] for s, v in self.loss_curve if math.isfinite(v)]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrialTelemetry":
        groups_raw = data.get("groups", {})
        groups = {
            k: (v if isinstance(v, GroupDiagnostics) else GroupDiagnostics.from_dict(v)) for k, v in groups_raw.items()
        }
        loss_curve = [(int(s), float(v)) for s, v in data.get("loss_curve", [])]
        kwargs = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k not in ("groups", "loss_curve")}
        return cls(**kwargs, groups=groups, loss_curve=loss_curve)


def extrapolate_learning_curve(
    loss_curve: Sequence[tuple[int, float]],
    max_steps: int,
) -> tuple[float, float, float, bool]:
    """Regularized weighted log-log power-law extrapolation of a positive loss curve.

    Returns (projected_loss, projected_uncertainty, log_slope, stalled).
    """
    pts = [(int(s), float(v)) for s, v in loss_curve if math.isfinite(v) and v > 0.0 and s >= 0]
    if len(pts) < 3:
        last = pts[-1][1] if pts else float("nan")
        return last, float("inf"), 0.0, False

    steps = np.array([p[0] + 1.0 for p in pts], dtype=np.float64)
    vals = np.array([p[1] for p in pts], dtype=np.float64)
    # Use tail 70% of points if curve is long enough to avoid early warmup distortion.
    if len(pts) >= 12:
        start = int(0.25 * len(pts))
        steps = steps[start:]
        vals = vals[start:]

    log_t = np.log(steps)
    # Shift relative to min-asymptote proxy using simple power-law in log(loss) vs log(step).
    log_y = np.log(np.maximum(vals, 1e-18))
    weights = np.linspace(0.5, 1.5, len(log_t))
    weights /= weights.sum()

    t_bar = float(weights @ log_t)
    y_bar = float(weights @ log_y)
    dt = log_t - t_bar
    dy = log_y - y_bar
    denom = float(weights @ (dt * dt)) + 1e-4
    slope = float((weights @ (dt * dy)) / denom)
    # Damp positive slopes gently so noisy flat curves don't blow up to +inf.
    slope = float(np.clip(slope, -4.0, 0.25))
    intercept = y_bar - slope * t_bar

    target_lt = math.log(max(max_steps, 1) + 1.0)
    pred_ly = intercept + slope * target_lt
    residuals = log_y - (intercept + slope * log_t)
    dof = max(len(log_t) - 2, 1)
    resid_var = float(np.sum(weights * residuals * residuals) * len(log_t) / dof)
    extrap_dist = max(0.0, target_lt - float(log_t[-1]))
    se_pred = math.sqrt(max(resid_var, 1e-6) * (1.0 / len(log_t) + extrap_dist**2 / denom))

    # Clamp predicted log loss to reasonable range around observed min/max.
    y_last = float(log_y[-1])
    pred_ly = float(np.clip(pred_ly, y_last - 8.0, y_last + 2.0))
    projected = float(np.exp(np.clip(pred_ly, -40.0, 40.0)))
    uncertainty = float(projected * min(math.expm1(min(se_pred, 3.0)), 20.0))

    # Detect stalled curve: tiny improvement in the last 30% of steps.
    stalled = False
    if len(pts) >= 6:
        k = max(2, len(pts) // 3)
        early_tail = min(p[1] for p in pts[-2 * k : -k])
        late_tail = min(p[1] for p in pts[-k:])
        rel_imp = (early_tail - late_tail) / max(abs(early_tail), 1e-12)
        stalled = rel_imp < 1e-3 and slope > -0.05

    return projected, uncertainty, slope, stalled


def _build_pair_starts(max_steps: int, sample_pairs: int) -> set[int]:
    """Choose step indices t where we measure pair (t, t+1): dense early + spread across budget."""
    if max_steps <= 2:
        return {0}
    starts: set[int] = set()
    early_end = min(max_steps - 1, 8)
    for t in range(early_end):
        starts.add(t)
    remaining = max(0, sample_pairs - len(starts))
    if remaining > 0 and max_steps - 2 > early_end:
        for t in np.linspace(early_end, max_steps - 2, remaining):
            starts.add(int(round(t)))
    return starts


def _build_windows(max_steps: int, n_windows: int = 8) -> tuple[int, set[int]]:
    """Choose non-overlapping trajectory window start steps and window width W."""
    win_len = max(3, min(5, max_steps // 12)) if max_steps >= 8 else max(2, max_steps - 1)
    if max_steps <= win_len:
        return max(1, win_len), set()
    max_start = max_steps - 1 - win_len
    if max_start <= 0:
        return win_len, {0}
    stride = max(win_len, max_start // max(n_windows - 1, 1))
    starts: list[int] = []
    t = 0
    while t <= max_start and len(starts) < n_windows:
        starts.append(t)
        t += stride
    if max_start not in starts and (not starts or max_start - starts[-1] >= win_len):
        starts.append(max_start)
    return win_len, set(starts)


def _log_slope(steps_arr: np.ndarray, vals_arr: np.ndarray) -> float:
    if len(vals_arr) < 2:
        return 0.0
    pos = vals_arr > 0.0
    if int(np.sum(pos)) < 2:
        return 0.0
    lt = np.log(steps_arr[pos] + 1.0)
    ly = np.log(np.maximum(vals_arr[pos], 1e-18))
    dt = lt - float(np.mean(lt))
    denom = float(np.dot(dt, dt))
    if denom < 1e-12:
        return 0.0
    return float(np.clip(float(np.dot(dt, ly - float(np.mean(ly)))) / denom, -4.0, 2.0))


class _GroupAccumulator:
    __slots__ = (
        "name",
        "params",
        "grad_norms",
        "param_norms",
        "update_norms",
        "u2w_ratios",
        "hypergrad_aligns",
        "hypergrad_steps",
        "overshoots",
        "grad_snrs",
        "grad_snrs_lag2",
        "param_rms_init",
        "param_rms_final",
        "param_std_final",
        "param_mean_abs_final",
        "param_rms_spread",
        "grad_rms_vals",
        "grad_std_vals",
        "radial_update_cos",
        "update_grad_cos",
        "path_effs",
        "win_hypergrads",
        "win_overshoots",
        "win_active",
        "win_start_step",
        "win_start_weights",
        "win_after_start_weights",
        "win_start_grad",
        "win_path_len",
        "win_prev_grad",
        "win_prev_grad_step",
        "descent_sum",
        "nonfinite_grad",
        "nonfinite_param",
        "nonfinite_update",
        "exploded",
        "prev_weights",
        "prev_delta",
        "prev_grad",
        "prev_step",
        "prev_loss",
        "pair_losses",
        "prev2_grad",
        "prev2_delta",
        "prev2_step",
        "lr_hg_raws",
        "win_lr_hg_raws",
        "wd_hypergrads",
        "mom_hypergrads",
        "u2w_rms_ratios",
    )

    def __init__(self, name: str, params: list[nn.Parameter]) -> None:
        self.name = name
        self.params = params
        self.grad_norms: list[float] = []
        self.param_norms: list[float] = []
        self.update_norms: list[float] = []
        self.u2w_ratios: list[float] = []
        self.hypergrad_aligns: list[float] = []
        self.hypergrad_steps: list[int] = []
        self.overshoots: list[float] = []
        self.grad_snrs: list[float] = []
        self.grad_snrs_lag2: list[float] = []
        self.param_rms_init = 0.0
        self.param_rms_final = 0.0
        self.param_std_final = 0.0
        self.param_mean_abs_final = 0.0
        self.param_rms_spread = 1.0
        self.grad_rms_vals: list[float] = []
        self.grad_std_vals: list[float] = []
        self.radial_update_cos: list[float] = []
        self.update_grad_cos: list[float] = []
        self.path_effs: list[float] = []
        self.win_hypergrads: list[float] = []
        self.win_overshoots: list[float] = []
        self.win_active = False
        self.win_start_step: int | None = None
        self.win_start_weights: list[torch.Tensor] | None = None
        self.win_after_start_weights: list[torch.Tensor] | None = None
        self.win_start_grad: list[torch.Tensor | None] | None = None
        self.win_path_len = 0.0
        self.win_prev_grad: list[torch.Tensor | None] | None = None
        self.win_prev_grad_step: int | None = None
        self.descent_sum = 0.0
        self.nonfinite_grad = False
        self.nonfinite_param = False
        self.nonfinite_update = False
        self.exploded = False
        self.prev_weights: list[torch.Tensor] | None = None
        self.prev_delta: list[torch.Tensor] | None = None
        self.prev_grad: list[torch.Tensor] | None = None
        self.prev_step: int | None = None
        self.prev_loss: float | None = None
        self.pair_losses: list[float] = []
        self.prev2_grad: list[torch.Tensor | None] | None = None
        self.prev2_delta: list[torch.Tensor] | None = None
        self.prev2_step: int | None = None
        self.lr_hg_raws: list[float] = []
        self.win_lr_hg_raws: list[float] = []
        self.wd_hypergrads: list[float] = []
        self.mom_hypergrads: list[float] = []
        self.u2w_rms_ratios: list[float] = []


class TelemetryTracker:
    """Zero-extra-backward per-group and per-step telemetry recorder.

    Usage around an optimizer step:
        tracker.before_step()
        loss = optimizer.step(closure)  # or loss.backward(); optimizer.step()
        tracker.after_step(loss_val)    # BEFORE optimizer.zero_grad()!
        optimizer.zero_grad()
    """

    def __init__(
        self,
        model_or_param_groups: nn.Module | Sequence[Mapping[str, Any]],
        max_steps: int,
        sample_pairs: int = 24,
        group_names: Sequence[str] | None = None,
        max_curve_points: int = 128,
        capture_every_step_norms: bool = False,
        n_windows: int = 6,
    ) -> None:
        self.max_steps = max(int(max_steps), 1)
        self.sample_pairs = int(sample_pairs)
        self.max_curve_points = int(max_curve_points)
        self.capture_every_step_norms = bool(capture_every_step_norms)
        self._pair_starts = _build_pair_starts(self.max_steps, self.sample_pairs)
        self._win_len, self._win_starts = _build_windows(self.max_steps, n_windows=n_windows)
        self._step = 0
        self._loss_all: list[tuple[int, float]] = []
        self._curve_stride = max(1, self.max_steps // max(self.max_curve_points, 1))
        self._diverged = False
        self._divergence_step: int | None = None
        self._divergence_reason: str | None = None
        self._snapshot_active = False
        self._win_step_snapshot = False
        self._captured_grads: dict[int, list[torch.Tensor | None]] = {}

        self._groups: list[_GroupAccumulator] = []
        if isinstance(model_or_param_groups, nn.Module):
            params = [p for p in model_or_param_groups.parameters() if p.requires_grad]
            name = group_names[0] if group_names else "all"
            if params:
                self._groups.append(_GroupAccumulator(name, params))
        else:
            groups_iter = (
                model_or_param_groups.param_groups
                if hasattr(model_or_param_groups, "param_groups")
                else model_or_param_groups
            )
            for idx, group in enumerate(groups_iter):
                params = [p for p in group.get("params", []) if isinstance(p, torch.Tensor) and p.requires_grad]
                if not params:
                    continue
                if group_names is not None and idx < len(group_names):
                    name = str(group_names[idx])
                elif "name" in group and group["name"]:
                    name = str(group["name"])
                elif len(groups_iter) == 1:
                    name = "all"
                else:
                    name = f"group_{idx}"
                self._groups.append(_GroupAccumulator(name, params))

    def _should_snapshot(self, step: int) -> bool:
        return step in self._pair_starts or step == 0 or step == self.max_steps - 1

    def _should_follow(self, step: int) -> bool:
        return (step - 1) in self._pair_starts

    def _in_any_window(self, step: int) -> bool:
        return any(ws <= step < ws + self._win_len for ws in self._win_starts)

    @torch.no_grad()
    def before_step(self) -> None:
        """Snapshot detached parameters when the current step starts a telemetry pair or window."""
        self._captured_grads.clear()
        want_pair = self._should_snapshot(self._step)
        want_win_start = self._step in self._win_starts
        want_win_mid = any(acc.win_active for acc in self._groups)
        self._snapshot_active = want_pair
        self._win_step_snapshot = want_win_start or want_win_mid
        if not (want_pair or self._win_step_snapshot):
            return
        for acc in self._groups:
            snaps = [p.detach().clone() for p in acc.params]
            if want_pair or self._win_step_snapshot:
                acc.prev_weights = snaps
            if want_win_start:
                acc.win_active = True
                acc.win_start_step = self._step
                acc.win_start_weights = snaps
                acc.win_after_start_weights = None
                acc.win_start_grad = None
                acc.win_path_len = 0.0

    @torch.no_grad()
    def capture_grads(self) -> None:
        """Snapshot current p.grad inside closure() right after backward() for optimizers that clear grads inside step()."""
        need_win_end = any(
            acc.win_active and acc.win_start_step is not None and self._step == acc.win_start_step + self._win_len
            for acc in self._groups
        )
        if not (
            self._snapshot_active
            or self._should_follow(self._step)
            or self._win_step_snapshot
            or need_win_end
            or self.capture_every_step_norms
        ):
            return
        self._captured_grads.clear()
        for g_idx, acc in enumerate(self._groups):
            self._captured_grads[g_idx] = [p.grad.detach().clone() if p.grad is not None else None for p in acc.params]

    @torch.no_grad()
    def after_step(self, loss_val: float | torch.Tensor) -> None:
        """Record loss, per-group norms, unbiased hypergradient alignment, windowed trajectory, and crash flags."""
        step = self._step
        self._step += 1

        if isinstance(loss_val, torch.Tensor):
            loss_f = float(loss_val.detach().item())
        else:
            loss_f = float(loss_val)

        if not math.isfinite(loss_f):
            if not self._diverged:
                self._diverged = True
                self._divergence_step = step
                self._divergence_reason = "nonfinite_loss"
        else:
            self._loss_all.append((step, loss_f))

        want_follow = self._should_follow(step)
        want_snapshot = self._snapshot_active
        want_win_step = self._win_step_snapshot
        self._snapshot_active = False
        self._win_step_snapshot = False
        need_win_end = any(
            acc.win_active and acc.win_start_step is not None and step == acc.win_start_step + self._win_len
            for acc in self._groups
        )

        if not (
            want_snapshot
            or want_follow
            or want_win_step
            or need_win_end
            or self.capture_every_step_norms
            or self._diverged
        ):
            self._captured_grads.clear()
            return

        for g_idx, acc in enumerate(self._groups):
            cap_g = self._captured_grads.get(g_idx)
            p_sq = 0.0
            pw_sq = 0.0
            g_sq = 0.0
            u_sq = 0.0
            p_numel = 0
            g_numel = 0
            p_sum = 0.0
            p_abs_sum = 0.0
            g_sum = 0.0
            tensor_rms_list: list[float] = []
            dot_dw_w = 0.0
            dot_dw_neg_g = 0.0
            has_grad = False
            has_update = (want_snapshot or want_win_step) and acc.prev_weights is not None

            cur_grads: list[torch.Tensor | None] = []
            cur_deltas: list[torch.Tensor] | None = [] if want_snapshot else None

            dot_g_next_dw = 0.0
            dot_g_next_g_prev = 0.0
            dot_g_prev_dw = 0.0
            prev_g_sq = 0.0
            prev_dw_sq = 0.0
            dot_g_lag2 = 0.0
            prev2_g_sq = 0.0
            dot_g_prev2_dw = 0.0
            prev2_dw_sq = 0.0
            dot_g_w = 0.0
            tensor_u2w_rms: list[float] = []
            can_pair = (
                want_follow and acc.prev_step == step - 1 and acc.prev_delta is not None and acc.prev_grad is not None
            )
            can_lag2 = acc.prev2_step == step - 2 and acc.prev2_grad is not None
            win_is_start = acc.win_active and acc.win_start_step == step
            win_is_end = (
                acc.win_active
                and acc.win_start_step is not None
                and step == acc.win_start_step + self._win_len
                and acc.win_start_weights is not None
            )

            win_dW_sq = 0.0
            win_dot_g_dW = 0.0
            win_dot_g_dWc = 0.0
            win_dot_g0_dWc = 0.0
            win_g_sq = 0.0
            # Track fast path: keep fp32 tensors in fp32 for speed, keep fp64 tensors in fp64 for precision.
            for i, p in enumerate(acc.params):
                pf = p.detach()
                pw: torch.Tensor | None = None
                pw_sq_i = 0.0
                if not torch.isfinite(pf).all():
                    acc.nonfinite_param = True
                else:
                    pn = float((pf * pf).sum().item())
                    p_sq += pn
                    nt = int(pf.numel())
                    if nt > 0:
                        p_numel += nt
                        p_sum += float(pf.sum().item())
                        p_abs_sum += float(pf.abs().sum().item())
                        tensor_rms_list.append(math.sqrt(max(pn / nt, 0.0)))

                if has_update:
                    pw = acc.prev_weights[i]  # type: ignore[index]
                    if torch.isfinite(pw).all():
                        pw_sq_i = float((pw * pw).sum().item())
                        pw_sq += pw_sq_i
                    dw = pf - pw
                    if not torch.isfinite(dw).all():
                        acc.nonfinite_update = True
                    else:
                        u_sq_i = float((dw * dw).sum().item())
                        u_sq += u_sq_i
                        if not acc.nonfinite_param:
                            dot_dw_w += float((dw * pw).sum().item())
                            if want_snapshot and pw_sq_i > 1e-24:
                                tensor_u2w_rms.append(math.sqrt(max(u_sq_i, 0.0) / pw_sq_i))
                    if cur_deltas is not None:
                        cur_deltas.append(dw)
                else:
                    dw = None

                # Window endpoint weight is prev_weights (w_{t0+W}) — the exact point where g_{t0+W} was evaluated.
                dW = None
                dWc = None
                if win_is_end and acc.win_start_weights is not None:
                    w_end = acc.prev_weights[i] if acc.prev_weights is not None else pf
                    dW = w_end - acc.win_start_weights[i]
                    win_dW_sq += float((dW * dW).sum().item())
                    if acc.win_after_start_weights is not None and i < len(acc.win_after_start_weights):
                        dWc = w_end - acc.win_after_start_weights[i]

                g = p.grad
                if g is None and cap_g is not None and i < len(cap_g):
                    g = cap_g[i]
                if g is not None:
                    gf = g.detach()
                    has_grad = True
                    if not torch.isfinite(gf).all():
                        acc.nonfinite_grad = True
                        cur_grads.append(None)
                    else:
                        gn_i = float((gf * gf).sum().item())
                        g_sq += gn_i
                        nt_g = int(gf.numel())
                        if nt_g > 0:
                            g_numel += nt_g
                            g_sum += float(gf.sum().item())
                        if not acc.nonfinite_param:
                            w_ref = pw if (has_update and pw is not None) else pf
                            if torch.isfinite(w_ref).all():
                                dot_g_w += float((gf * w_ref).sum().item())
                        if has_update and dw is not None and not acc.nonfinite_update:
                            dot_dw_neg_g += float((-(gf) * dw).sum().item())
                        if can_pair:
                            pdw = acc.prev_delta[i]  # type: ignore[index]
                            pg = acc.prev_grad[i]  # type: ignore[index]
                            if (
                                pg is not None
                                and pdw is not None
                                and torch.isfinite(pdw).all()
                                and torch.isfinite(pg).all()
                            ):
                                dot_g_next_dw += float((gf * pdw).sum().item())
                                dot_g_next_g_prev += float((gf * pg).sum().item())
                                dot_g_prev_dw += float((pg * pdw).sum().item())
                                prev_g_sq += float((pg * pg).sum().item())
                                prev_dw_sq += float((pdw * pdw).sum().item())
                        if can_lag2 and acc.prev2_grad is not None:
                            p2g = acc.prev2_grad[i]
                            if p2g is not None and torch.isfinite(p2g).all():
                                dot_g_lag2 += float((gf * p2g).sum().item())
                                prev2_g_sq += float((p2g * p2g).sum().item())
                            if acc.prev2_delta is not None and i < len(acc.prev2_delta):
                                p2dw = acc.prev2_delta[i]
                                if p2dw is not None and torch.isfinite(p2dw).all():
                                    dot_g_prev2_dw += float((gf * p2dw).sum().item())
                                    prev2_dw_sq += float((p2dw * p2dw).sum().item())
                        if win_is_end and dW is not None:
                            win_dot_g_dW += float((gf * dW).sum().item())
                            win_g_sq += gn_i
                            if dWc is not None and acc.win_start_grad is not None and i < len(acc.win_start_grad):
                                g0 = acc.win_start_grad[i]
                                if g0 is not None and torch.isfinite(g0).all():
                                    win_dot_g_dWc += float((gf * dWc).sum().item())
                                    win_dot_g0_dWc += float((g0 * dWc).sum().item())
                        keep_g = want_snapshot or win_is_start or (step in self._pair_starts)
                        cur_grads.append(gf.clone() if keep_g else None)
                else:
                    cur_grads.append(None)

            p_norm = math.sqrt(max(p_sq, 0.0))
            if math.isfinite(p_norm) and not acc.nonfinite_param:
                acc.param_norms.append(p_norm)
                if p_numel > 0:
                    p_rms = math.sqrt(max(p_sq / p_numel, 0.0))
                    p_mean = p_sum / p_numel
                    p_var = max(p_sq / p_numel - p_mean * p_mean, 0.0)
                    if acc.param_rms_init == 0.0:
                        acc.param_rms_init = p_rms
                    acc.param_rms_final = p_rms
                    acc.param_std_final = math.sqrt(p_var)
                    acc.param_mean_abs_final = p_abs_sum / p_numel
                    pos_rms = [r for r in tensor_rms_list if r > 1e-12]
                    if len(pos_rms) >= 2:
                        acc.param_rms_spread = float(max(pos_rms) / min(pos_rms))
                if len(acc.param_norms) >= 2 and acc.param_norms[0] > _EPS:
                    if p_norm > 10.0 * acc.param_norms[0]:
                        acc.exploded = True

            if has_grad and not acc.nonfinite_grad:
                g_norm = math.sqrt(max(g_sq, 0.0))
                acc.grad_norms.append(g_norm)
                if g_numel > 0:
                    g_rms = math.sqrt(max(g_sq / g_numel, 0.0))
                    g_mean = g_sum / g_numel
                    g_var = max(g_sq / g_numel - g_mean * g_mean, 0.0)
                    acc.grad_rms_vals.append(g_rms)
                    acc.grad_std_vals.append(math.sqrt(g_var))
                pw_norm = math.sqrt(max(pw_sq, 0.0)) if has_update else p_norm
                if want_snapshot and not acc.nonfinite_param and g_norm > _EPS and pw_norm > _EPS:
                    # dL/d(log wd) = <g_t, -lr*wd*w_t> -> sign matches -<g_t, w_t> (pre-step weight)
                    acc.wd_hypergrads.append(float(np.clip(-dot_g_w / (g_norm * pw_norm), -1.0, 1.0)))
                if len(acc.grad_norms) >= 2 and acc.grad_norms[0] > _EPS:
                    if g_norm > 1e3 * max(acc.grad_norms[0], 1e-6):
                        acc.exploded = True

            if has_update and not acc.nonfinite_update:
                u_norm = math.sqrt(max(u_sq, 0.0))
                if want_snapshot:
                    acc.update_norms.append(u_norm)
                    ratio = u_norm / (p_norm + _EPS)
                    acc.u2w_ratios.append(ratio)
                    if tensor_u2w_rms:
                        acc.u2w_rms_ratios.append(float(np.median(tensor_u2w_rms)))
                    if ratio > 1.0 and p_norm > 1e-6:
                        acc.exploded = True
                    if u_norm > _EPS and p_norm > _EPS:
                        acc.radial_update_cos.append(float(np.clip(dot_dw_w / (u_norm * p_norm), -1.0, 1.0)))
                    if has_grad and not acc.nonfinite_grad:
                        g_norm = math.sqrt(max(g_sq, 0.0))
                        if u_norm > _EPS and g_norm > _EPS:
                            acc.update_grad_cos.append(float(np.clip(dot_dw_neg_g / (u_norm * g_norm), -1.0, 1.0)))
                        acc.descent_sum += max(dot_dw_neg_g, 0.0)
                if (
                    acc.win_active
                    and acc.win_start_step is not None
                    and acc.win_start_step <= step < acc.win_start_step + self._win_len
                ):
                    acc.win_path_len += u_norm

            if can_pair and not acc.nonfinite_grad:
                denom_align = math.sqrt(max(g_sq, 0.0) * max(prev_dw_sq, 0.0))
                if denom_align > _EPS:
                    align = float(np.clip(dot_g_next_dw / denom_align, -1.0, 1.0))
                    acc.hypergrad_aligns.append(align)
                    acc.hypergrad_steps.append(step - 1)
                    acc.lr_hg_raws.append(float(dot_g_next_dw))
                    if math.isfinite(loss_f) and acc.prev_loss is not None:
                        acc.pair_losses.append(loss_f - acc.prev_loss)

                denom_snr = math.sqrt(max(g_sq, 0.0) * max(prev_g_sq, 0.0))
                if denom_snr > _EPS:
                    acc.grad_snrs.append(float(np.clip(dot_g_next_g_prev / denom_snr, -1.0, 1.0)))

                denom_ov = -dot_g_prev_dw
                if denom_ov > 1e-18:
                    # rho = <(g_{t+1} - g_t), dw_t> / <-g_t, dw_t>
                    rho = (dot_g_next_dw - dot_g_prev_dw) / denom_ov
                    acc.overshoots.append(float(np.clip(rho, -5.0, 20.0)))

            if can_lag2 and not acc.nonfinite_grad:
                denom_l2 = math.sqrt(max(g_sq, 0.0) * max(prev2_g_sq, 0.0))
                if denom_l2 > _EPS:
                    acc.grad_snrs_lag2.append(float(np.clip(dot_g_lag2 / denom_l2, -1.0, 1.0)))
                denom_mom = math.sqrt(max(g_sq, 0.0) * max(prev2_dw_sq, 0.0))
                if denom_mom > _EPS:
                    # Sign matches dL/d(1mbeta1): if <g_{t+1}, dw_{t-1}> > 0 (overshoot), larger 1mbeta1 helps (<0).
                    acc.mom_hypergrads.append(float(np.clip(-dot_g_prev2_dw / denom_mom, -1.0, 1.0)))

            # Window start captures g_{t0} and w_{t0+1} (current p after opt.step());
            # window end computes path efficiency and unbiased window hypergrad on dW = w_{t0+W} - w_{t0},
            # and noise-decoupled rho_W on dW_clean = w_{t0+W} - w_{t0+1}, then frees buffers immediately.
            if win_is_start and not acc.nonfinite_grad:
                acc.win_start_grad = [g.clone() if g is not None else None for g in cur_grads]
                acc.win_after_start_weights = [p.detach().clone() for p in acc.params]
            if win_is_end:
                dW_norm = math.sqrt(max(win_dW_sq, 0.0))
                if acc.win_path_len > _EPS:
                    acc.path_effs.append(float(np.clip(dW_norm / acc.win_path_len, 0.0, 1.0)))
                denom_wh = math.sqrt(max(win_g_sq, 0.0) * max(win_dW_sq, 0.0))
                if denom_wh > _EPS and not acc.nonfinite_grad:
                    acc.win_hypergrads.append(float(np.clip(win_dot_g_dW / denom_wh, -1.0, 1.0)))
                    acc.win_lr_hg_raws.append(
                        float(win_dot_g_dWc if acc.win_after_start_weights is not None else win_dot_g_dW)
                    )
                denom_wov = -win_dot_g0_dWc
                if denom_wov > 1e-18 and not acc.nonfinite_grad:
                    rho_w = (win_dot_g_dWc - win_dot_g0_dWc) / denom_wov
                    acc.win_overshoots.append(float(np.clip(rho_w, -5.0, 20.0)))
                acc.win_active = False
                acc.win_start_step = None
                acc.win_start_weights = None
                acc.win_after_start_weights = None
                acc.win_start_grad = None
                acc.win_path_len = 0.0

            # Rotate lag-2 buffers from previous pair snapshot.
            if acc.prev_step == step - 1 and acc.prev_grad is not None:
                acc.prev2_grad = acc.prev_grad
                acc.prev2_delta = acc.prev_delta
                acc.prev2_step = acc.prev_step
            elif acc.prev2_step is not None and step - acc.prev2_step > 2:
                acc.prev2_grad = None
                acc.prev2_delta = None
                acc.prev2_step = None

            # Rotate transient buffers.
            if want_snapshot and has_update and not acc.nonfinite_update and cur_deltas is not None:
                acc.prev_delta = cur_deltas
                acc.prev_grad = [g if g is not None else torch.zeros_like(p) for g, p in zip(cur_grads, acc.params)]
                acc.prev_step = step
                acc.prev_loss = loss_f if math.isfinite(loss_f) else None
            elif not want_snapshot:
                acc.prev_delta = None
                acc.prev_grad = None
                acc.prev_step = None
            acc.prev_weights = None

            if (acc.nonfinite_grad or acc.nonfinite_param or acc.nonfinite_update) and not self._diverged:
                self._diverged = True
                self._divergence_step = step
                self._divergence_reason = f"nonfinite_group:{acc.name}"

    def finalize(
        self,
        diverged: bool | None = None,
        divergence_reason: str | None = None,
        *,
        early_pruned: bool = False,
    ) -> TrialTelemetry:
        """Compute summary telemetry, per-group stability margins, and rich diagnostics."""
        is_div = bool(self._diverged or (diverged is True))
        div_step = self._divergence_step
        if is_div and div_step is None:
            div_step = self._step
        div_reason = divergence_reason or self._divergence_reason

        # Subsample loss curve for compact storage.
        loss_curve: list[tuple[int, float]] = []
        if self._loss_all:
            if len(self._loss_all) <= self.max_curve_points:
                loss_curve = list(self._loss_all)
            else:
                idxs = np.linspace(0, len(self._loss_all) - 1, self.max_curve_points).round().astype(int)
                loss_curve = [self._loss_all[i] for i in sorted(set(idxs.tolist()))]

        steps_arr = np.array([s for s, _ in self._loss_all], dtype=np.float64)
        vals = np.array([v for _, v in self._loss_all], dtype=np.float64)
        loss_init = float(vals[0]) if len(vals) > 0 else float("nan")
        loss_best = float(np.min(vals)) if len(vals) > 0 else float("nan")
        loss_final = float(vals[-1]) if len(vals) > 0 else float("nan")
        if len(vals) > 0:
            tail_n = max(1, int(math.ceil(0.15 * len(vals))))
            loss_tail_mean = float(np.mean(vals[-tail_n:]))
        else:
            loss_tail_mean = float("nan")

        loss_slope_early = 0.0
        loss_slope_late = 0.0
        loss_curvature = 0.0
        loss_auc_norm = 1.0
        if len(vals) >= 4:
            mid = len(vals) // 2
            loss_slope_early = _log_slope(steps_arr[:mid], vals[:mid])
            loss_slope_late = _log_slope(steps_arr[mid:], vals[mid:])
            loss_curvature = loss_slope_late - loss_slope_early
        if len(vals) >= 2 and math.isfinite(loss_init) and abs(loss_init) > 1e-12:
            if loss_init > 0.0:
                loss_auc_norm = float(np.clip(float(np.mean(vals)) / loss_init, 0.0, 5.0))
            else:
                loss_auc_norm = float(
                    np.clip(float(np.mean(vals) - loss_init) / max(abs(loss_init), 1e-12) + 1.0, 0.0, 5.0)
                )

        osc_rate = 0.0
        tv_excess = 0.0
        if len(vals) >= 3:
            diffs = np.diff(vals)
            osc_rate = float(np.mean(diffs > 0.0))
            net_drop = max(vals[0] - vals[-1], 0.0)
            denom = max(net_drop, abs(vals[0]) * 0.1, 1e-12)
            tv_excess = float(np.clip((np.sum(np.abs(diffs)) - net_drop) / denom, 0.0, 20.0))

        # Check huge loss spike relative to initial loss.
        loss_spike = 0.0
        if len(vals) >= 2 and math.isfinite(loss_init) and abs(loss_init) > 1e-12:
            ratio = float(np.max(vals)) / max(abs(loss_init), 1e-12)
            if ratio > 10.0:
                loss_spike = float(np.clip(np.log10(ratio / 5.0), 0.0, 3.0))
                if ratio > 1e6 and (
                    not math.isfinite(loss_final)
                    or (
                        loss_final > 1e3 * max(abs(loss_init), 1e-12)
                        and (not math.isfinite(loss_best) or loss_best > 0.5 * abs(loss_init))
                    )
                ):
                    is_div = True
                    div_step = div_step if div_step is not None else self._step
                    div_reason = div_reason or "loss_explosion"

        projected_loss, projected_unc, log_slope, stalled = extrapolate_learning_curve(loss_curve, self.max_steps)

        made_progress = (
            (not is_div)
            and math.isfinite(loss_init)
            and math.isfinite(loss_best)
            and (loss_best < loss_init - 0.05 * max(abs(loss_init), 1e-12))
        )
        loss_grew = is_div or (
            math.isfinite(loss_init)
            and math.isfinite(loss_best)
            and (loss_best > loss_init + 0.05 * max(abs(loss_init), 1e-12))
        )

        total_descent = sum(max(acc.descent_sum, 0.0) for acc in self._groups)
        groups_out: dict[str, GroupDiagnostics] = {}
        blame_groups: list[str] = []
        max_group_instab = 0.0
        active_log_u2w: list[float] = []
        prog_shares: list[float] = []
        snr_means: list[float] = []

        for acc in self._groups:
            g_init = acc.grad_norms[0] if acc.grad_norms else 0.0
            g_mid = acc.grad_norms[len(acc.grad_norms) // 2] if acc.grad_norms else 0.0
            g_final = acc.grad_norms[-1] if acc.grad_norms else 0.0
            g_max = max(acc.grad_norms) if acc.grad_norms else 0.0
            g_growth = g_max / max(g_init, 1e-8) if g_init > 0.0 else 1.0
            g_norm_mean = float(np.mean(acc.grad_norms)) if acc.grad_norms else 0.0
            g_norm_cv = float(np.std(acc.grad_norms) / max(g_norm_mean, 1e-12)) if len(acc.grad_norms) >= 2 else 0.0

            p_init = acc.param_norms[0] if acc.param_norms else 0.0
            p_final = acc.param_norms[-1] if acc.param_norms else 0.0
            p_growth = p_final / max(p_init, 1e-8) if p_init > 0.0 else 1.0

            u_mean = float(np.mean(acc.update_norms)) if acc.update_norms else 0.0
            u2w_med = float(np.median(acc.u2w_ratios)) if acc.u2w_ratios else 0.0
            u2w_max = float(np.max(acc.u2w_ratios)) if acc.u2w_ratios else 0.0
            if acc.u2w_ratios:
                hu = max(1, len(acc.u2w_ratios) // 2)
                u2w_early = float(np.median(acc.u2w_ratios[:hu]))
                u2w_late = float(np.median(acc.u2w_ratios[hu:])) if len(acc.u2w_ratios) > 1 else u2w_early
            else:
                u2w_early = u2w_late = 0.0
            if u2w_med > 1e-12:
                active_log_u2w.append(math.log(u2w_med))

            n_pairs = len(acc.hypergrad_aligns)
            if n_pairs > 0:
                aligns = np.asarray(acc.hypergrad_aligns, dtype=np.float64)
                h_mean = float(np.mean(aligns))
                half = max(1, n_pairs // 2)
                h_early = float(np.mean(aligns[:half]))
                h_late = float(np.mean(aligns[half:])) if n_pairs > 1 else h_early
            else:
                h_mean = h_early = h_late = 0.0

            ov_med = float(np.median(acc.overshoots)) if acc.overshoots else 0.0
            snr_mean = float(np.mean(acc.grad_snrs)) if acc.grad_snrs else 0.0
            snr_lag2 = float(np.mean(acc.grad_snrs_lag2)) if acc.grad_snrs_lag2 else 0.0
            if acc.grad_snrs:
                snr_means.append(snr_mean)

            rad_mean = float(np.mean(acc.radial_update_cos)) if acc.radial_update_cos else 0.0
            if acc.radial_update_cos:
                hr = max(1, len(acc.radial_update_cos) // 2)
                rad_late = float(np.mean(acc.radial_update_cos[hr:])) if len(acc.radial_update_cos) > 1 else rad_mean
            else:
                rad_late = 0.0
            ug_mean = float(np.mean(acc.update_grad_cos)) if acc.update_grad_cos else 0.0

            if acc.path_effs:
                pe_mean = float(np.mean(acc.path_effs))
                hp = max(1, len(acc.path_effs) // 2)
                pe_early = float(np.mean(acc.path_effs[:hp]))
                pe_late = float(np.mean(acc.path_effs[hp:])) if len(acc.path_effs) > 1 else pe_early
            else:
                pe_mean = pe_early = pe_late = 0.0

            if acc.win_hypergrads:
                wh_mean = float(np.mean(acc.win_hypergrads))
                hw = max(1, len(acc.win_hypergrads) // 2)
                wh_early = float(np.mean(acc.win_hypergrads[:hw]))
                wh_late = float(np.mean(acc.win_hypergrads[hw:])) if len(acc.win_hypergrads) > 1 else wh_early
            else:
                wh_mean = wh_early = wh_late = 0.0

            wov_med = float(np.median(acc.win_overshoots)) if acc.win_overshoots else 0.0
            prog_share = (
                max(acc.descent_sum, 0.0) / total_descent
                if total_descent > 1e-18
                else (1.0 / float(max(len(self._groups), 1)))
            )
            prog_shares.append(prog_share)

            corr = 0.0
            if len(acc.pair_losses) >= 3 and len(acc.pair_losses) == len(acc.hypergrad_aligns):
                a_arr = np.asarray(acc.hypergrad_aligns, dtype=np.float64)
                l_arr = np.asarray(acc.pair_losses, dtype=np.float64)
                if np.std(a_arr) > 1e-8 and np.std(l_arr) > 1e-12:
                    corr = float(np.corrcoef(a_arr, l_arr)[0, 1])

            g_nonfinite = acc.nonfinite_grad or acc.nonfinite_param or acc.nonfinite_update
            group_exploded = bool(acc.exploded and loss_grew)
            g_instab = 0.0
            if g_growth > 10.0:
                g_instab += float(np.clip(0.35 * np.log10(g_growth / 5.0), 0.0, 1.0))
            if p_growth > 3.0:
                g_instab += float(np.clip(0.35 * np.log10(p_growth / 2.0), 0.0, 0.8))
            if u2w_max > 0.3:
                g_instab += float(np.clip(0.35 * np.log10(u2w_max / 0.2), 0.0, 0.8))
            if h_mean > 0.25:
                g_instab += float(np.clip(0.4 * h_mean, 0.0, 0.5))

            if g_nonfinite:
                t_c = max(div_step if div_step is not None else self._step, 1)
                g_margin = -(1.0 + math.log(self.max_steps / min(t_c, self.max_steps)))
                blame_groups.append(acc.name)
            elif group_exploded:
                t_c = max(div_step if div_step is not None else self._step, 1)
                g_margin = -(0.6 + 0.5 * math.log(self.max_steps / min(t_c, self.max_steps)))
                blame_groups.append(acc.name)
            elif made_progress:
                g_margin = float(np.clip(1.5 - g_instab, 0.25, 2.0))
            else:
                g_margin = float(np.clip(1.5 - g_instab, 0.15, 2.0))

            max_group_instab = max(max_group_instab, g_instab)

            loss_scale = (
                max(abs(loss_init - loss_best), 1e-4)
                if (math.isfinite(loss_init) and math.isfinite(loss_best))
                else 1.0
            )
            lr_hg_raw = (
                float(np.clip(float(np.median(acc.lr_hg_raws)) / loss_scale, -50.0, 50.0)) if acc.lr_hg_raws else 0.0
            )
            win_lr_hg_raw = (
                float(np.clip(float(np.median(acc.win_lr_hg_raws)) / loss_scale, -50.0, 50.0))
                if acc.win_lr_hg_raws
                else 0.0
            )
            wd_hg = float(np.mean(acc.wd_hypergrads)) if acc.wd_hypergrads else 0.0
            mom_hg = float(np.mean(acc.mom_hypergrads)) if acc.mom_hypergrads else 0.0
            u2w_rms_med = float(np.median(acc.u2w_rms_ratios)) if acc.u2w_rms_ratios else u2w_med

            gd = GroupDiagnostics(
                name=acc.name,
                grad_norm_init=_safe_float(g_init),
                grad_norm_mid=_safe_float(g_mid),
                grad_norm_final=_safe_float(g_final),
                grad_norm_max=_safe_float(g_max),
                grad_growth_ratio=_safe_float(g_growth, 1.0),
                param_norm_init=_safe_float(p_init),
                param_norm_final=_safe_float(p_final),
                param_growth_ratio=_safe_float(p_growth, 1.0),
                update_norm_mean=_safe_float(u_mean),
                update_to_weight_median=_safe_float(u2w_med),
                update_to_weight_max=_safe_float(u2w_max),
                hypergrad_alignment_mean=_safe_float(h_mean),
                hypergrad_alignment_early=_safe_float(h_early),
                hypergrad_alignment_late=_safe_float(h_late),
                overshoot_ratio_median=_safe_float(ov_med),
                grad_snr_mean=_safe_float(snr_mean),
                step_loss_correlation=_safe_float(corr),
                nonfinite_grad=acc.nonfinite_grad,
                nonfinite_param=acc.nonfinite_param,
                nonfinite_update=acc.nonfinite_update,
                exploded=group_exploded,
                group_stability_margin=_safe_float(g_margin, 1.5),
                n_pairs=n_pairs,
                param_rms_init=_safe_float(acc.param_rms_init),
                param_rms_final=_safe_float(acc.param_rms_final),
                param_std_final=_safe_float(acc.param_std_final),
                param_mean_abs_final=_safe_float(acc.param_mean_abs_final),
                param_rms_spread=_safe_float(acc.param_rms_spread, 1.0),
                grad_rms_mean=_safe_float(float(np.mean(acc.grad_rms_vals)) if acc.grad_rms_vals else 0.0),
                grad_std_mean=_safe_float(float(np.mean(acc.grad_std_vals)) if acc.grad_std_vals else 0.0),
                grad_norm_cv=_safe_float(g_norm_cv),
                grad_snr_lag2=_safe_float(snr_lag2),
                update_to_weight_early=_safe_float(u2w_early),
                update_to_weight_late=_safe_float(u2w_late),
                radial_update_cos_mean=_safe_float(rad_mean),
                radial_update_cos_late=_safe_float(rad_late),
                update_grad_cos_mean=_safe_float(ug_mean),
                path_efficiency_mean=_safe_float(pe_mean),
                path_efficiency_early=_safe_float(pe_early),
                path_efficiency_late=_safe_float(pe_late),
                window_hypergrad_mean=_safe_float(wh_mean),
                window_hypergrad_early=_safe_float(wh_early),
                window_hypergrad_late=_safe_float(wh_late),
                window_overshoot_rho=_safe_float(wov_med),
                progress_share=_safe_float(prog_share),
                lr_hypergrad_raw=_safe_float(lr_hg_raw),
                window_lr_hypergrad_raw=_safe_float(win_lr_hg_raw),
                wd_hypergrad_cos=_safe_float(wd_hg),
                mom_hypergrad_cos=_safe_float(mom_hg),
                u2w_rms_median=_safe_float(u2w_rms_med),
            )
            gd.recompute_diagnostic()
            groups_out[acc.name] = gd

        u2w_log_spread = float(max(active_log_u2w) - min(active_log_u2w)) if len(active_log_u2w) >= 2 else 0.0
        if len(prog_shares) >= 2 and total_descent > 1e-18:
            ps_arr = np.asarray(prog_shares, dtype=np.float64)
            ps_arr = ps_arr / max(float(ps_arr.sum()), 1e-12)
            ent = -float(np.sum(np.where(ps_arr > 1e-12, ps_arr * np.log(np.maximum(ps_arr, 1e-12)), 0.0)))
            progress_entropy = float(np.clip(ent / math.log(float(len(prog_shares))), 0.0, 1.0))
        else:
            progress_entropy = 1.0
        avg_snr = float(np.mean(snr_means)) if snr_means else 1.0
        is_stochastic = bool((snr_means and avg_snr < 0.75) or osc_rate > 0.15)

        instability_index = float(
            np.clip(0.45 * osc_rate + 0.15 * tv_excess + 0.5 * loss_spike + 0.5 * max_group_instab, 0.0, 4.0)
        )

        if is_div:
            t_c = max(div_step if div_step is not None else 1, 1)
            stability_margin = float(-(1.0 + math.log(max(self.max_steps, 1) / min(t_c, max(self.max_steps, 1)))))
            if not blame_groups and groups_out:
                worst = max(
                    groups_out.values(),
                    key=lambda g: (
                        g.nonfinite_grad or g.nonfinite_param or g.nonfinite_update,
                        g.exploded,
                        g.update_to_weight_max,
                        g.grad_growth_ratio,
                    ),
                )
                if (
                    worst.update_to_weight_max > 0.1
                    or worst.grad_growth_ratio > 5.0
                    or worst.hypergrad_alignment_mean > 0.1
                ):
                    blame_groups.append(worst.name)
        elif made_progress:
            stability_margin = float(np.clip(1.5 - instability_index, 0.25, 2.0))
        else:
            stability_margin = float(np.clip(1.5 - instability_index, 0.15, 2.0))

        if groups_out:
            global_diag = float(np.mean([g.lr_diagnostic for g in groups_out.values()]))
        else:
            global_diag = 3.0 if is_div else 0.0

        return TrialTelemetry(
            steps_completed=self._step,
            max_steps=self.max_steps,
            diverged=is_div,
            divergence_step=div_step if is_div else None,
            divergence_reason=div_reason,
            blame_groups=blame_groups,
            stability_margin=stability_margin,
            loss_curve=loss_curve,
            loss_init=loss_init,
            loss_best=loss_best,
            loss_final=loss_final,
            loss_slope_log=log_slope,
            oscillation_rate=osc_rate,
            total_variation_excess=tv_excess,
            instability_index=instability_index,
            projected_loss=projected_loss,
            projected_uncertainty=projected_unc,
            stalled=stalled,
            groups=groups_out,
            global_diagnostic=global_diag,
            loss_tail_mean=loss_tail_mean,
            loss_slope_early=loss_slope_early,
            loss_slope_late=loss_slope_late,
            loss_curvature=loss_curvature,
            loss_auc_norm=loss_auc_norm,
            u2w_log_spread=u2w_log_spread,
            progress_entropy=progress_entropy,
            is_stochastic=is_stochastic,
            early_pruned=bool(early_pruned),
        )


class OnlinePruner:
    """In-flight early-abort controller for catastrophic blowups and dominated flat trajectories."""

    def __init__(
        self,
        max_steps: int,
        reference_curves: Sequence[Sequence[tuple[int, float]]] | None = None,
        *,
        explosion_ratio: float = 3.0,
        explosion_patience: int = 3,
        iqr_mult: float = 3.5,
        min_ref_curves: int = 6,
    ) -> None:
        self.max_steps = max(int(max_steps), 1)
        self.explosion_ratio = float(explosion_ratio)
        self.explosion_patience = max(1, int(explosion_patience))
        self.iqr_mult = float(iqr_mult)
        self.min_ref_curves = max(2, int(min_ref_curves))
        self.ref_curves: list[list[tuple[int, float]]] = [
            [(int(s), float(v)) for s, v in c if math.isfinite(v)] for c in (reference_curves or []) if c
        ]
        self._loss_init: float | None = None
        self._history: list[tuple[int, float]] = []
        self._consec_exploded = 0
        self.reason: str | None = None

    def reset_trial(self) -> None:
        self._loss_init = None
        self._history = []
        self._consec_exploded = 0
        self.reason = None

    def add_reference_curve(self, curve: Sequence[tuple[int, float]]) -> None:
        clean = [(int(s), float(v)) for s, v in curve if math.isfinite(v)]
        if len(clean) >= 3:
            self.ref_curves.append(clean)

    def _ref_losses_at(self, step: int) -> list[float]:
        out: list[float] = []
        for curve in self.ref_curves:
            # Interpolate or take nearest point up to step.
            le = [v for s, v in curve if s <= step]
            if le:
                out.append(float(le[-1]))
        return out

    def check(self, step: int, loss_val: float, *, has_nonfinite: bool = False) -> tuple[bool, str | None]:
        """Return (should_prune, reason) at the current training step."""
        if has_nonfinite or not math.isfinite(loss_val):
            self.reason = "nonfinite"
            return True, self.reason

        lf = float(loss_val)
        if self._loss_init is None:
            self._loss_init = lf
        self._history.append((int(step), lf))

        smooth_n = min(3, len(self._history))
        smooth_loss = float(np.median([v for _, v in self._history[-smooth_n:]]))

        # Guarded sustained explosion check (protects single-step transient spikes like Rosenbrock).
        min_exp_step = max(3, int(round(0.05 * self.max_steps)))
        if (
            self._loss_init is not None
            and self._loss_init > 0.0
            and step >= min_exp_step
            and smooth_loss > self.explosion_ratio * max(abs(self._loss_init), 1e-12)
        ):
            self._consec_exploded += 1
            if self._consec_exploded >= self.explosion_patience:
                self.reason = "sustained_explosion"
                return True, self.reason
        else:
            self._consec_exploded = 0

        # Statistical dominance pruning when enough completed reference curves exist.
        min_dom_step = max(8, int(round(0.15 * self.max_steps)))
        if step >= min_dom_step and len(self.ref_curves) >= self.min_ref_curves and len(self._history) >= 6:
            ref_vals = self._ref_losses_at(step)
            if len(ref_vals) >= self.min_ref_curves:
                q25, q50, q75 = np.percentile(ref_vals, [25.0, 50.0, 75.0])
                iqr = max(float(q75 - q25), abs(float(q50)) * 0.05, 1e-6)
                if smooth_loss > float(q50) + self.iqr_mult * iqr:
                    tail = self._history[-max(4, len(self._history) // 2) :]
                    s_arr = np.array([p[0] for p in tail], dtype=np.float64)
                    v_arr = np.array([p[1] for p in tail], dtype=np.float64)
                    slope_late = _log_slope(s_arr, v_arr)
                    if slope_late >= -0.01:
                        self.reason = "dominated_stalled"
                        return True, self.reason

        return False, None
