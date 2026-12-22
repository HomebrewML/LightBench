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

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["loss_curve"] = [[int(s), _safe_float(v, 0.0)] for s, v in self.loss_curve if math.isfinite(v)]
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrialTelemetry":
        groups_raw = data.get("groups", {})
        groups = {
            k: (v if isinstance(v, GroupDiagnostics) else GroupDiagnostics.from_dict(v))
            for k, v in groups_raw.items()
        }
        loss_curve = [(int(s), float(v)) for s, v in data.get("loss_curve", [])]
        kwargs = {
            k: v
            for k, v in data.items()
            if k in cls.__dataclass_fields__ and k not in ("groups", "loss_curve")
        }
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
    ) -> None:
        self.max_steps = max(int(max_steps), 1)
        self.sample_pairs = int(sample_pairs)
        self.max_curve_points = int(max_curve_points)
        self.capture_every_step_norms = bool(capture_every_step_norms)
        self._pair_starts = _build_pair_starts(self.max_steps, self.sample_pairs)
        self._step = 0
        self._loss_all: list[tuple[int, float]] = []
        self._curve_stride = max(1, self.max_steps // max(self.max_curve_points, 1))
        self._diverged = False
        self._divergence_step: int | None = None
        self._divergence_reason: str | None = None
        self._snapshot_active = False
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

    @torch.no_grad()
    def before_step(self) -> None:
        """Snapshot detached parameters when the current step starts a telemetry pair."""
        self._captured_grads.clear()
        if not self._should_snapshot(self._step):
            self._snapshot_active = False
            return
        self._snapshot_active = True
        for acc in self._groups:
            acc.prev_weights = [p.detach().clone() for p in acc.params]

    @torch.no_grad()
    def capture_grads(self) -> None:
        """Snapshot current p.grad inside closure() right after backward() for optimizers that clear grads inside step()."""
        if not (self._snapshot_active or self._should_follow(self._step) or self.capture_every_step_norms):
            return
        self._captured_grads.clear()
        for g_idx, acc in enumerate(self._groups):
            self._captured_grads[g_idx] = [
                p.grad.detach().clone() if p.grad is not None else None for p in acc.params
            ]

    @torch.no_grad()
    def after_step(self, loss_val: float | torch.Tensor) -> None:
        """Record loss, per-group norms, unbiased hypergradient alignment, and crash flags."""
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
        self._snapshot_active = False

        if not (want_snapshot or want_follow or self.capture_every_step_norms or self._diverged):
            self._captured_grads.clear()
            return

        for g_idx, acc in enumerate(self._groups):
            cap_g = self._captured_grads.get(g_idx)
            p_sq = 0.0
            g_sq = 0.0
            u_sq = 0.0
            has_grad = False
            has_update = want_snapshot and acc.prev_weights is not None

            cur_grads: list[torch.Tensor | None] = []
            cur_deltas: list[torch.Tensor] | None = [] if want_snapshot else None

            # Accumulate dot products for step-pair metrics (pair t -> t+1).
            dot_g_next_dw = 0.0
            dot_g_next_g_prev = 0.0
            dot_g_prev_dw = 0.0
            prev_g_sq = 0.0
            prev_dw_sq = 0.0
            can_pair = (
                want_follow
                and acc.prev_step == step - 1
                and acc.prev_delta is not None
                and acc.prev_grad is not None
            )

            for i, p in enumerate(acc.params):
                pf = p.detach()
                if not torch.isfinite(pf).all():
                    acc.nonfinite_param = True
                else:
                    pn = float(pf.double().square().sum().item())
                    p_sq += pn

                if has_update:
                    dw = pf - acc.prev_weights[i]  # type: ignore[index]
                    if not torch.isfinite(dw).all():
                        acc.nonfinite_update = True
                    else:
                        u_sq += float(dw.double().square().sum().item())
                    if cur_deltas is not None:
                        cur_deltas.append(dw)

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
                        g_sq += float(gf.double().square().sum().item())
                        if can_pair:
                            pdw = acc.prev_delta[i]  # type: ignore[index]
                            pg = acc.prev_grad[i]  # type: ignore[index]
                            if pg is not None and pdw is not None and torch.isfinite(pdw).all() and torch.isfinite(pg).all():
                                gfd = gf.double()
                                pdwd = pdw.double()
                                pgd = pg.double()
                                dot_g_next_dw += float((gfd * pdwd).sum().item())
                                dot_g_next_g_prev += float((gfd * pgd).sum().item())
                                dot_g_prev_dw += float((pgd * pdwd).sum().item())
                                prev_g_sq += float(pgd.square().sum().item())
                                prev_dw_sq += float(pdwd.square().sum().item())
                        cur_grads.append(gf.clone() if want_snapshot else None)
                else:
                    cur_grads.append(None)

            p_norm = math.sqrt(max(p_sq, 0.0))
            if math.isfinite(p_norm) and not acc.nonfinite_param:
                acc.param_norms.append(p_norm)
                if len(acc.param_norms) >= 2 and acc.param_norms[0] > _EPS:
                    if p_norm > 10.0 * acc.param_norms[0]:
                        acc.exploded = True

            if has_grad and not acc.nonfinite_grad:
                g_norm = math.sqrt(max(g_sq, 0.0))
                acc.grad_norms.append(g_norm)
                if len(acc.grad_norms) >= 2 and acc.grad_norms[0] > _EPS:
                    if g_norm > 1e3 * max(acc.grad_norms[0], 1e-6):
                        acc.exploded = True

            if has_update and not acc.nonfinite_update:
                u_norm = math.sqrt(max(u_sq, 0.0))
                acc.update_norms.append(u_norm)
                ratio = u_norm / (p_norm + _EPS)
                acc.u2w_ratios.append(ratio)
                if ratio > 1.0 and p_norm > 1e-6:
                    acc.exploded = True

            if can_pair and not acc.nonfinite_grad:
                denom_align = math.sqrt(max(g_sq, 0.0) * max(prev_dw_sq, 0.0))
                if denom_align > _EPS:
                    align = float(np.clip(dot_g_next_dw / denom_align, -1.0, 1.0))
                    acc.hypergrad_aligns.append(align)
                    acc.hypergrad_steps.append(step - 1)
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
    ) -> TrialTelemetry:
        """Compute summary telemetry, per-group stability margins, and diagnostics."""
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

        vals = np.array([v for _, v in self._loss_all], dtype=np.float64)
        loss_init = float(vals[0]) if len(vals) > 0 else float("nan")
        loss_best = float(np.min(vals)) if len(vals) > 0 else float("nan")
        loss_final = float(vals[-1]) if len(vals) > 0 else float("nan")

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

        groups_out: dict[str, GroupDiagnostics] = {}
        blame_groups: list[str] = []
        max_group_instab = 0.0

        for acc in self._groups:
            g_init = acc.grad_norms[0] if acc.grad_norms else 0.0
            g_mid = acc.grad_norms[len(acc.grad_norms) // 2] if acc.grad_norms else 0.0
            g_final = acc.grad_norms[-1] if acc.grad_norms else 0.0
            g_max = max(acc.grad_norms) if acc.grad_norms else 0.0
            g_growth = g_max / max(g_init, 1e-8) if g_init > 0.0 else 1.0

            p_init = acc.param_norms[0] if acc.param_norms else 0.0
            p_final = acc.param_norms[-1] if acc.param_norms else 0.0
            p_growth = p_final / max(p_init, 1e-8) if p_init > 0.0 else 1.0

            u_mean = float(np.mean(acc.update_norms)) if acc.update_norms else 0.0
            u2w_med = float(np.median(acc.u2w_ratios)) if acc.u2w_ratios else 0.0
            u2w_max = float(np.max(acc.u2w_ratios)) if acc.u2w_ratios else 0.0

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

            corr = 0.0
            if len(acc.pair_losses) >= 3 and len(acc.pair_losses) == len(acc.hypergrad_aligns):
                a_arr = np.asarray(acc.hypergrad_aligns, dtype=np.float64)
                l_arr = np.asarray(acc.pair_losses, dtype=np.float64)
                if np.std(a_arr) > 1e-8 and np.std(l_arr) > 1e-12:
                    corr = float(np.corrcoef(a_arr, l_arr)[0, 1])

            # Continuous per-group stability margin: negative iff this group genuinely misbehaved.
            # Gate norm/step explosion heuristics on actual loss growth or divergence so large
            # productive moves (e.g., Rosenbrock moving across the valley) are not falsely blamed.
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
            )
            gd.recompute_diagnostic()
            groups_out[acc.name] = gd

        instability_index = float(np.clip(0.45 * osc_rate + 0.15 * tv_excess + 0.5 * loss_spike + 0.5 * max_group_instab, 0.0, 4.0))

        if is_div:
            t_c = max(div_step if div_step is not None else 1, 1)
            stability_margin = float(-(1.0 + math.log(max(self.max_steps, 1) / min(t_c, max(self.max_steps, 1)))))
            # If loss blew up without attributing to a specific group, blame highest-growth group.
            if not blame_groups and groups_out:
                worst = max(
                    groups_out.values(),
                    key=lambda g: (g.nonfinite_grad or g.nonfinite_param or g.nonfinite_update, g.exploded, g.update_to_weight_max, g.grad_growth_ratio),
                )
                if worst.update_to_weight_max > 0.1 or worst.grad_growth_ratio > 5.0 or worst.hypergrad_alignment_mean > 0.1:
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
        )
