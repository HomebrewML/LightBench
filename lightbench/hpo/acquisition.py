"""Numerically exact LogEI / LogNEI acquisitions (PyTorch & fast NumPy), Trust Region + RAASP, and hybrid L-BFGS-B."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import erfc, log_ndtr
from torch.quasirandom import SobolEngine

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Compute log(1 - exp(x)) stably for x < 0."""
    xc = x.clamp(max=-1e-15)
    mid = -0.6931471805599453
    safe_hi = xc.clamp(min=mid - 1.0, max=-1e-15)
    safe_lo = xc.clamp(max=mid + 1.0)
    return torch.where(xc > mid, torch.log((-torch.expm1(safe_hi)).clamp_min(1e-300)), torch.log1p(-torch.exp(safe_lo)))


def _log1mexp_np(x: np.ndarray) -> np.ndarray:
    xc = np.minimum(x, -1e-15)
    mid = -0.6931471805599453
    out = np.empty_like(xc)
    hi = xc > mid
    if np.any(hi):
        out[hi] = np.log(np.maximum(-np.expm1(xc[hi]), 1e-300))
    if np.any(~hi):
        out[~hi] = np.log1p(-np.exp(xc[~hi]))
    return out


def _log_h(z: torch.Tensor) -> torch.Tensor:
    """Numerically exact 3-branch log(phi(z) + z * Phi(z)) for float64 tensors without NaN gradients."""
    z1 = z.clamp(min=-1.5, max=1e6)
    phi1 = torch.exp(-0.5 * z1 * z1 - _LOG_SQRT_2PI)
    Phi1 = 0.5 * torch.special.erfc(-z1 * _INV_SQRT2)
    out1 = torch.log((phi1 + z1 * Phi1).clamp_min(1e-300))

    z2 = z.clamp(min=-22.0, max=-0.5)
    log_phi2 = -0.5 * z2 * z2 - _LOG_SQRT_2PI
    log_Phi2 = torch.special.log_ndtr(z2)
    ratio_log = torch.log(-z2) + log_Phi2 - log_phi2
    out2 = log_phi2 + _log1mexp(ratio_log.clamp(max=-1e-15))

    z3 = z.clamp(max=-15.0)
    log_phi3 = -0.5 * z3 * z3 - _LOG_SQRT_2PI
    inv_z2 = 1.0 / (z3 * z3)
    series = inv_z2 * (1.0 - inv_z2 * (3.0 - inv_z2 * (15.0 - 105.0 * inv_z2)))
    out3 = log_phi3 + torch.log(series.clamp_min(1e-300))

    return torch.where(z > -1.0, out1, torch.where(z > -20.0, out2, out3))


def _log_h_np(z: np.ndarray) -> np.ndarray:
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr)
    m1 = z_arr > -1.0
    m2 = (~m1) & (z_arr > -20.0)
    m3 = (~m1) & (~m2)
    if np.any(m1):
        z1 = z_arr[m1]
        phi1 = np.exp(-0.5 * z1 * z1 - _LOG_SQRT_2PI)
        Phi1 = 0.5 * erfc(-z1 * _INV_SQRT2)
        out[m1] = np.log(np.maximum(phi1 + z1 * Phi1, 1e-300))
    if np.any(m2):
        z2 = z_arr[m2]
        log_phi2 = -0.5 * z2 * z2 - _LOG_SQRT_2PI
        log_Phi2 = log_ndtr(z2)
        ratio_log = np.log(-z2) + log_Phi2 - log_phi2
        out[m2] = log_phi2 + _log1mexp_np(np.minimum(ratio_log, -1e-15))
    if np.any(m3):
        z3 = z_arr[m3]
        log_phi3 = -0.5 * z3 * z3 - _LOG_SQRT_2PI
        inv_z2 = 1.0 / (z3 * z3)
        series = inv_z2 * (1.0 - inv_z2 * (3.0 - inv_z2 * (15.0 - 105.0 * inv_z2)))
        out[m3] = log_phi3 + np.log(np.maximum(series, 1e-300))
    return out


def _log_h_and_deriv_scalar(z: float) -> tuple[float, float, float]:
    """Return (log_h(z), d(log_h)/dz = Phi(z)/h(z), phi(z)/h(z)) stably for scalar z."""
    if z > -1.0:
        if z > 40.0:
            return math.log(z), 1.0 / z, 0.0
        log_phi = -0.5 * z * z - _LOG_SQRT_2PI
        phi = math.exp(log_phi)
        Phi = 0.5 * float(erfc(-z * _INV_SQRT2))
        h = max(phi + z * Phi, 1e-300)
        return math.log(h), Phi / h, phi / h
    log_phi = -0.5 * z * z - _LOG_SQRT_2PI
    if z > -20.0:
        log_Phi = float(log_ndtr(z))
        ratio_log = min(math.log(-z) + log_Phi - log_phi, -1e-15)
        log1m = (
            math.log(max(-math.expm1(ratio_log), 1e-300))
            if ratio_log > -0.6931471805599453
            else math.log1p(-math.exp(ratio_log))
        )
        lh = log_phi + log1m
        return lh, math.exp(min(log_Phi - lh, 40.0)), math.exp(min(log_phi - lh, 40.0))
    inv_z2 = 1.0 / (z * z)
    series = max(inv_z2 * (1.0 - inv_z2 * (3.0 - inv_z2 * (15.0 - 105.0 * inv_z2))), 1e-300)
    lh = log_phi + math.log(series)
    # Asymptotic: Phi(z)/h(z) ~ -z * (1 + 2/z^2); phi(z)/h(z) ~ 1/series
    r = -z * (1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2) / max(1.0 - 3.0 * inv_z2 + 15.0 * inv_z2 * inv_z2, 0.1)
    return lh, r, 1.0 / series


def log_ei_max(mu: torch.Tensor, sigma: torch.Tensor, best_f: float | torch.Tensor) -> torch.Tensor:
    """Exact log Expected Improvement for maximization: log E[max(0, Y - best_f)]."""
    sig = sigma.clamp_min(1e-12)
    z = (mu - best_f) / sig
    return torch.log(sig) + _log_h(z)


def log_ei_min(mu: torch.Tensor, sigma: torch.Tensor, best_f: float | torch.Tensor) -> torch.Tensor:
    """Exact log Expected Improvement for minimization: log E[max(0, best_f - Y)]."""
    return log_ei_max(-mu, sigma, -best_f)


def log_ei_min_np(mu: np.ndarray, sigma: np.ndarray, best_f: float) -> np.ndarray:
    """Vectorized exact NumPy log Expected Improvement for minimization."""
    sig = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    z = (float(best_f) - np.asarray(mu, dtype=np.float64)) / sig
    return np.log(sig) + _log_h_np(z)


def log_ei_min_and_grad_np(
    mu: float,
    sigma: float,
    dmu_dx: np.ndarray,
    dsd_dx: np.ndarray,
    best_f: float,
) -> tuple[float, np.ndarray]:
    """Exact scalar LogEI for minimization and its analytical gradient wrt x."""
    sig = max(float(sigma), 1e-12)
    z = (float(best_f) - float(mu)) / sig
    lh, r_z, phi_over_h = _log_h_and_deriv_scalar(z)
    val = math.log(sig) + lh
    dval_dmu = -r_z / sig
    dval_dsig = phi_over_h / sig
    return val, dval_dmu * dmu_dx + dval_dsig * dsd_dx


def lcb_score_for_max(mu: torch.Tensor, sigma: torch.Tensor, kappa: float) -> torch.Tensor:
    return -(mu - kappa * sigma)


def lcb_score_for_max_np(mu: np.ndarray, sigma: np.ndarray, kappa: float) -> np.ndarray:
    return -(mu - kappa * sigma)


@dataclass
class TrustRegionState:
    """TuRBO-1 style anisotropic trust region state centered at incumbent."""

    dim: int
    length_init: float = 0.8
    length_min: float = 0.02
    length_max: float = 1.0
    expand_factor: float = 1.6
    shrink_factor: float = 1.6
    success_tol: int = 3
    failure_tol: int | None = None
    length: float = 0.8
    success_count: int = 0
    failure_count: int = 0
    restarts: int = 0

    def __post_init__(self) -> None:
        self.length = float(self.length_init)
        if self.failure_tol is None:
            self.failure_tol = max(4, math.ceil(self.dim / 2.0))

    def update(self, improved: bool) -> bool:
        if improved:
            self.success_count += 1
            self.failure_count = 0
        else:
            self.success_count = 0
            self.failure_count += 1

        if self.success_count >= self.success_tol:
            self.length = min(self.length * self.expand_factor, self.length_max)
            self.success_count = 0
        elif self.failure_count >= (self.failure_tol or 4):
            self.length = self.length / self.shrink_factor
            self.failure_count = 0

        if self.length < self.length_min:
            self.length = float(self.length_init)
            self.success_count = 0
            self.failure_count = 0
            self.restarts += 1
            return True
        return False

    def bounds(self, center: np.ndarray, lengthscales: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        c = np.asarray(center, dtype=np.float64).reshape(-1)
        if lengthscales is not None and len(lengthscales) == self.dim:
            ls = np.maximum(np.asarray(lengthscales, dtype=np.float64), 1e-6)
            geom = float(np.exp(np.mean(np.log(ls))))
            weights = np.clip(ls / geom, 0.25, 4.0)
        else:
            weights = np.ones(self.dim, dtype=np.float64)
        half = 0.5 * self.length * weights
        return np.clip(c - half, 0.0, 1.0), np.clip(c + half, 0.0, 1.0)


def generate_raasp_candidates(
    center: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    n_cands: int,
    seed: int,
    prob_perturb: float | None = None,
    *,
    multiscale: bool = False,
    group_dims: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """Random Axis-Aligned Subspace Perturbations (Papenmeier et al., ICML 2025 / TuRBO).

    When multiscale=True, mixes 35% 1-2 group-block perturbations, 35% sparse RAASP
    (p = min(0.35, max(2/d, 0.2))), and 30% full TR Sobol.
    """
    d = len(center)
    if n_cands <= 0:
        return np.zeros((0, d), dtype=np.float64)
    rng = np.random.default_rng(seed)
    pert = SobolEngine(d, scramble=True, seed=seed).draw(n_cands).numpy().astype(np.float64)
    pert = lb + (ub - lb) * pert
    out = np.tile(center.reshape(1, -1), (n_cands, 1))

    if not multiscale:
        p = min(20.0 / float(max(d, 1)), 1.0) if prob_perturb is None else float(prob_perturb)
        mask = rng.random((n_cands, d)) < p
        none_active = ~np.any(mask, axis=1)
        if np.any(none_active):
            mask[none_active, rng.integers(0, d, size=int(np.sum(none_active)))] = True
        out[mask] = pert[mask]
        return np.clip(out, 0.0, 1.0)

    n_blk = int(round(0.35 * n_cands))
    n_spr = int(round(0.35 * n_cands))
    n_ful = max(0, n_cands - n_blk - n_spr)
    valid_groups = [
        [int(i) for i in g if 0 <= int(i) < d] for g in (group_dims or ()) if any(0 <= int(i) < d for i in g)
    ]
    mask = np.zeros((n_cands, d), dtype=bool)
    # 35% 1-2 group-block perturbations (or 1-2 random dims when <2 groups)
    for row in range(n_blk):
        if len(valid_groups) >= 2:
            k_g = 1 if rng.random() < 0.6 else 2
            pick_gs = rng.choice(len(valid_groups), size=k_g, replace=False)
            for gi in pick_gs:
                for di in valid_groups[int(gi)]:
                    mask[row, di] = True
        else:
            k_d = min(d, 1 if rng.random() < 0.5 else 2)
            mask[row, rng.choice(d, size=k_d, replace=False)] = True
    # 35% sparse RAASP (fixes v4's p = min(20/d, 1.0) == 1.0 for d <= 20)
    if n_spr > 0:
        p_sp = min(0.35, max(2.0 / float(max(d, 1)), 0.2)) if prob_perturb is None else float(prob_perturb)
        sp_mask = rng.random((n_spr, d)) < p_sp
        none_sp = ~np.any(sp_mask, axis=1)
        if np.any(none_sp):
            sp_mask[none_sp, rng.integers(0, d, size=int(np.sum(none_sp)))] = True
        mask[n_blk : n_blk + n_spr] = sp_mask
    # 30% full TR Sobol
    if n_ful > 0:
        mask[n_blk + n_spr :] = True

    out[mask] = pert[mask]
    return np.clip(out, 0.0, 1.0)


def _min_dist(x: np.ndarray, X_seen: np.ndarray) -> float:
    if len(X_seen) == 0:
        return float("inf")
    return float(np.min(np.linalg.norm(X_seen - x.reshape(1, -1), axis=1)))


def optimize_acquisition(
    acq_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    *,
    acq_batch_np: Callable[[np.ndarray], np.ndarray] | None = None,
    acq_val_and_grad_np: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
    dim: int,
    X_seen: np.ndarray,
    center: np.ndarray | None,
    lengthscales: np.ndarray | None,
    tr_state: TrustRegionState | None,
    use_raasp: bool = True,
    multiscale_raasp: bool = False,
    group_dims: Sequence[Sequence[int]] | None = None,
    use_lbfgs: bool = True,
    n_global: int = 1024,
    n_local: int = 1024,
    n_restarts: int = 6,
    lbfgs_maxiter: int = 30,
    extra_candidates: np.ndarray | None = None,
    dedup_tol: float = 1e-4,
    seed: int = 0,
    force_global_prob: float = 0.0,
) -> np.ndarray:
    """Hybrid global Sobol + TR-RAASP + multi-scale local + diagnostic + analytical L-BFGS-B acquisition optimizer."""
    if acq_batch_np is None and acq_fn is None:
        raise ValueError("Provide either acq_batch_np or acq_fn.")

    rng = np.random.default_rng(seed)
    c_global = SobolEngine(dim, scramble=True, seed=seed).draw(max(n_global, 64)).numpy().astype(np.float64)
    n_global_pool = len(c_global)
    parts: list[np.ndarray] = [c_global]

    local_lb = np.zeros(dim, dtype=np.float64)
    local_ub = np.ones(dim, dtype=np.float64)
    use_local = center is not None and (rng.random() >= force_global_prob)
    if use_local and center is not None and n_local > 0:
        if tr_state is not None:
            local_lb, local_ub = tr_state.bounds(center, lengthscales)
        else:
            local_lb = np.clip(center - 0.3, 0.0, 1.0)
            local_ub = np.clip(center + 0.3, 0.0, 1.0)

        if use_raasp:
            parts.append(
                generate_raasp_candidates(
                    center,
                    local_lb,
                    local_ub,
                    n_local // 2,
                    seed + 17,
                    multiscale=multiscale_raasp,
                    group_dims=group_dims,
                )
            )
            c_box = (
                SobolEngine(dim, scramble=True, seed=seed + 31).draw(max(n_local // 4, 16)).numpy().astype(np.float64)
            )
            parts.append(local_lb + (local_ub - local_lb) * c_box)
        else:
            c_box = SobolEngine(dim, scramble=True, seed=seed + 17).draw(n_local).numpy().astype(np.float64)
            parts.append(local_lb + (local_ub - local_lb) * c_box)

        n_tight = max(n_local // 4, 32)
        half = n_tight // 2
        parts.append(np.clip(center + rng.normal(0.0, 0.08, size=(half, dim)), 0.0, 1.0))
        parts.append(np.clip(center + rng.normal(0.0, 0.015, size=(n_tight - half, dim)), 0.0, 1.0))

    n_extra = len(extra_candidates) if (extra_candidates is not None and len(extra_candidates) > 0) else 0
    if n_extra > 0 and extra_candidates is not None:
        parts.append(np.clip(np.asarray(extra_candidates, dtype=np.float64), 0.0, 1.0))

    pool = np.vstack(parts)

    if acq_batch_np is not None:
        scores = np.asarray(acq_batch_np(pool), dtype=np.float64).reshape(-1)
    else:
        assert acq_fn is not None
        with torch.no_grad():
            scores = acq_fn(torch.tensor(pool, dtype=torch.float64)).detach().cpu().numpy().reshape(-1)
    scores = np.where(np.isfinite(scores), scores, -1e30)

    order = np.argsort(-scores)
    best_x = pool[int(order[0])].copy()
    best_s = float(scores[int(order[0])])

    if use_lbfgs and n_restarts > 0:
        starts: list[tuple[np.ndarray, bool]] = [(pool[int(np.argmax(scores[:n_global_pool]))].copy(), False)]
        if n_extra > 0:
            ex_start = len(pool) - n_extra
            starts.append((pool[ex_start + int(np.argmax(scores[ex_start:]))].copy(), False))
        for idx in order:
            if len(starts) >= n_restarts:
                break
            idx_i = int(idx)
            cand = pool[idx_i]
            if all(np.linalg.norm(cand - s) > 0.05 for s, _ in starts):
                is_local_start = n_global_pool <= idx_i < len(pool) - n_extra
                starts.append((cand.copy(), is_local_start))

        global_bounds = [(0.0, 1.0)] * dim

        if acq_val_and_grad_np is not None:

            def _obj_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
                xc = np.clip(x_np, 0.0, 1.0)
                val, grad = acq_val_and_grad_np(xc)
                if not math.isfinite(val) or not np.all(np.isfinite(grad)):
                    return 1e30, np.zeros_like(x_np)
                return -float(val), -np.asarray(grad, dtype=np.float64)
        else:
            assert acq_fn is not None

            def _obj_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
                xt = torch.tensor(np.clip(x_np, 0.0, 1.0), dtype=torch.float64, requires_grad=True)
                val = acq_fn(xt.unsqueeze(0)).squeeze()
                if not torch.isfinite(val):
                    return 1e30, np.zeros_like(x_np)
                (-val).backward()
                grad = xt.grad
                if grad is None or not torch.isfinite(grad).all():
                    return 1e30, np.zeros_like(x_np)
                return float((-val).detach().item()), grad.detach().numpy().astype(np.float64)

        best_valid_x: np.ndarray | None = best_x if _min_dist(best_x, X_seen) >= dedup_tol else None
        best_valid_s = best_s if best_valid_x is not None else -1e30

        for x0, is_local_start in starts:
            if is_local_start and use_local and tr_state is not None:
                opt_bounds = [(float(local_lb[d]), float(local_ub[d])) for d in range(dim)]
                x0_init = np.clip(x0, local_lb, local_ub)
            else:
                opt_bounds = global_bounds
                x0_init = np.clip(x0, 0.0, 1.0)
            res = minimize(
                _obj_and_grad,
                x0_init,
                method="L-BFGS-B",
                jac=True,
                bounds=opt_bounds,
                options={"maxiter": lbfgs_maxiter, "ftol": 1e-10},
            )
            xc = np.clip(res.x, 0.0, 1.0)
            sc = -float(res.fun) if math.isfinite(res.fun) else -1e30
            if sc > best_valid_s and _min_dist(xc, X_seen) >= dedup_tol:
                best_valid_s = sc
                best_valid_x = xc.copy()

        if best_valid_x is not None:
            return best_valid_x

    for idx in order:
        cand = pool[int(idx)]
        if _min_dist(cand, X_seen) >= dedup_tol:
            return cand.copy()

    probes = rng.random((64, dim))
    return max(probes, key=lambda p: _min_dist(p, X_seen)).copy()
