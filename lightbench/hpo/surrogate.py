"""Fast pure-NumPy/SciPy float64 Exact GP surrogates (with PyTorch autograd API), focused 2-LS kernels, and Telemetry suite."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtri
from scipy.stats import rankdata, spearmanr
from sklearn.preprocessing import power_transform

from .space import SearchSpace
from .telemetry import GroupDiagnostics, TrialTelemetry

_JITTER_LADDER = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2)
_SQRT2 = math.sqrt(2.0)
_SQRT3 = math.sqrt(3.0)
_SQRT5 = math.sqrt(5.0)
_LOG_2PI = math.log(2.0 * math.pi)
_LOG_SQRT_2PI = 0.5 * _LOG_2PI


class TargetWarper:
    """Monotone robust target transformer mapping raw losses to well-behaved GP targets."""

    def __init__(self, mode: str = "shifted_log") -> None:
        if mode not in (
            "shifted_log",
            "rank_gauss",
            "bilog_rank",
            "yeo_johnson",
            "power_auto",
            "standard",
            "log_auto",
            "log_rank",
        ):
            raise ValueError(f"Unknown output warp mode: {mode}")
        self.mode = mode
        self._y_min = 0.0
        self._scale = 1.0
        self._thr = float("inf")
        self._z_mean = 0.0
        self._z_std = 1.0

    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return arr.copy()
        if arr.size == 1 or np.ptp(arr) <= 1e-15:
            self._z_mean = float(arr[0])
            self._z_std = 1.0
            return np.zeros_like(arr)

        if self.mode == "standard":
            self._z_mean = float(np.mean(arr))
            self._z_std = max(float(np.std(arr)), 1e-12)
            return (arr - self._z_mean) / self._z_std

        if self.mode == "log_auto":
            z = self._log_auto(arr)
            self._z_mean = float(np.mean(z))
            self._z_std = max(float(np.std(z)), 1e-12)
            return (z - self._z_mean) / self._z_std

        if self.mode == "log_rank":
            z_log = self._log_auto(arr)
            z_log = (z_log - float(np.mean(z_log))) / max(float(np.std(z_log)), 1e-12)
            ranks = rankdata(arr, method="average")
            probs = np.clip((ranks - 0.5) / float(len(arr)), 1e-4, 1.0 - 1e-4)
            z_rank = ndtri(probs)
            z_rank = (z_rank - float(np.mean(z_rank))) / max(float(np.std(z_rank)), 1e-12)
            z = 0.5 * z_log + 0.5 * z_rank
            self._z_mean = float(np.mean(z))
            self._z_std = max(float(np.std(z)), 1e-12)
            return (z - self._z_mean) / self._z_std

        if self.mode == "shifted_log":
            z = self._shifted_log(arr)
            self._z_mean = float(np.mean(z))
            self._z_std = max(float(np.std(z)), 1e-12)
            return (z - self._z_mean) / self._z_std

        if self.mode == "rank_gauss":
            ranks = rankdata(arr, method="average")
            probs = np.clip((ranks - 0.5) / float(len(arr)), 1e-4, 1.0 - 1e-4)
            z = ndtri(probs)
            self._z_mean = float(np.mean(z))
            self._z_std = max(float(np.std(z)), 1e-12)
            return (z - self._z_mean) / self._z_std

        if self.mode == "bilog_rank":
            z_log = self._shifted_log(arr)
            z_log = (z_log - float(np.mean(z_log))) / max(float(np.std(z_log)), 1e-12)
            ranks = rankdata(arr, method="average")
            probs = np.clip((ranks - 0.5) / float(len(arr)), 1e-4, 1.0 - 1e-4)
            z_rank = ndtri(probs)
            z_rank = (z_rank - float(np.mean(z_rank))) / max(float(np.std(z_rank)), 1e-12)
            z = 0.5 * z_log + 0.5 * z_rank
            self._z_mean = float(np.mean(z))
            self._z_std = max(float(np.std(z)), 1e-12)
            return (z - self._z_mean) / self._z_std

        if self.mode == "power_auto":
            is_pos = float(np.min(arr)) > 0.0
            scale = max(float(np.std(arr)), 1e-12)
            try:
                if is_pos:
                    ys = np.maximum(arr / scale, 1e-300)
                    zt = power_transform(ys.reshape(-1, 1), method="box-cox").reshape(-1)
                    if not np.all(np.isfinite(zt)) or float(np.std(zt)) < 0.25:
                        zt = np.log(np.maximum(arr, 1e-300))
                else:
                    ys = arr / scale
                    zt = power_transform(ys.reshape(-1, 1), method="yeo-johnson").reshape(-1)
                    if not np.all(np.isfinite(zt)) or float(np.std(zt)) < 0.25:
                        zt = self._log_auto(arr)
            except (ValueError, RuntimeError):
                zt = np.log(np.maximum(arr, 1e-300)) if is_pos else self._log_auto(arr)
            self._z_mean = float(np.mean(zt))
            self._z_std = max(float(np.std(zt)), 1e-12)
            return (zt - self._z_mean) / self._z_std

        try:
            ys = arr / max(float(np.std(arr)), 1e-12)
            zt = power_transform(ys.reshape(-1, 1), method="yeo-johnson").reshape(-1)
            if not np.all(np.isfinite(zt)) or float(np.std(zt)) < 0.25:
                raise ValueError("degenerate power_transform")
            return (zt - float(np.mean(zt))) / max(float(np.std(zt)), 1e-12)
        except (ValueError, RuntimeError):
            z = self._log_auto(arr)
            return (z - float(np.mean(z))) / max(float(np.std(z)), 1e-12)

    def _log_auto(self, arr: np.ndarray) -> np.ndarray:
        """Pure log(y) when strictly positive and multi-decade (preserves 1e-9 vs 1e-3!), else shifted_log."""
        y_min = float(np.min(arr))
        y_max = float(np.max(arr))
        if y_min > 0.0 and (y_max / y_min) > 20.0:
            z = np.log(np.maximum(arr, 1e-300))
            z50, z85 = np.percentile(z, [50.0, 85.0])
            spread = max(float(z85 - z50), 0.5)
            thr = float(z85 + 2.5 * spread)
            above = z > thr
            if np.any(above):
                z = np.where(above, thr + np.log1p(np.maximum(z - thr, 0.0)), z)
            return z
        return self._shifted_log(arr)

    def _shifted_log(self, arr: np.ndarray) -> np.ndarray:
        self._y_min = float(np.min(arr))
        q25, q50, q75, q85 = np.percentile(arr, [25.0, 50.0, 75.0, 85.0])
        iqr = float(q75 - q25)
        self._scale = max(iqr, float(q50 - self._y_min), 1e-12)
        diff = np.maximum(arr - self._y_min, 0.0)
        z = np.log1p(diff / self._scale)
        z50, z85 = np.percentile(z, [50.0, 85.0])
        spread = max(float(z85 - z50), 0.25)
        self._thr = float(z85 + 2.5 * spread)
        above = z > self._thr
        if np.any(above):
            z = np.where(above, self._thr + np.log1p(np.maximum(z - self._thr, 0.0)), z)
        return z


def _matern_kernel_torch(X1: torch.Tensor, X2: torch.Tensor, ell: torch.Tensor, nu: str) -> torch.Tensor:
    diff = (X1.unsqueeze(1) - X2.unsqueeze(0)) / ell.view(1, 1, -1)
    d2 = (diff * diff).sum(dim=-1)
    r = torch.sqrt(d2.clamp_min(1e-18))
    if nu == "matern32":
        sr = _SQRT3 * r
        return (1.0 + sr) * torch.exp(-sr)
    sr = _SQRT5 * r
    return (1.0 + sr + (5.0 / 3.0) * d2) * torch.exp(-sr)


def _linear_kernel_torch(X1: torch.Tensor, X2: torch.Tensor, dim: int) -> torch.Tensor:
    scale = max(float(dim) / 12.0, 1.0)
    return ((X1 - 0.5) @ (X2 - 0.5).transpose(-1, -2)) / scale


def _matern_from_d2_np(d2: np.ndarray, kernel: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (k(d2), dk/d(d2)) smoothly for Matérn-5/2 or Matérn-3/2."""
    d2c = np.maximum(d2, 0.0)
    r = np.sqrt(d2c)
    if kernel == "matern32":
        sr = _SQRT3 * r
        e = np.exp(-sr)
        return (1.0 + sr) * e, -1.5 * e
    sr = _SQRT5 * r
    e = np.exp(-sr)
    return (1.0 + sr + (5.0 / 3.0) * d2c) * e, -(5.0 / 6.0) * (1.0 + sr) * e


def _safe_cho_np(K: np.ndarray) -> tuple[tuple[np.ndarray, bool], float]:
    n = K.shape[0]
    for jitter in _JITTER_LADDER:
        try:
            Kj = K.copy()
            Kj.flat[:: n + 1] += jitter
            return cho_factor(Kj, lower=True, check_finite=False), jitter
        except np.linalg.LinAlgError:
            continue
    eigvals, eigvecs = np.linalg.eigh(0.5 * (K + K.T))
    eigvals = np.maximum(eigvals, 1e-4)
    K_psd = (eigvecs * eigvals) @ eigvecs.T
    return cho_factor(K_psd, lower=True, check_finite=False), 1e-2


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    pc = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def _stereo_project_batch_np(U: np.ndarray) -> np.ndarray:
    Z = 2.0 * (U - 0.5)
    r2 = np.sum(Z * Z, axis=1, keepdims=True)
    inv = 1.0 / (r2 + 1.0)
    return np.hstack([2.0 * Z * inv, (r2 - 1.0) * inv])


def _stereo_project_and_jac_np(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = 2.0 * (u - 0.5)
    r2 = float(np.dot(z, z))
    inv = 1.0 / (r2 + 1.0)
    d = len(u)
    s = np.empty(d + 1, dtype=np.float64)
    s[:d] = 2.0 * z * inv
    s[d] = (r2 - 1.0) * inv
    J = np.empty((d + 1, d), dtype=np.float64)
    J[:d, :] = 4.0 * inv * np.eye(d, dtype=np.float64) - 8.0 * (inv * inv) * np.outer(z, z)
    J[d, :] = 8.0 * (inv * inv) * z
    return s, J


def _stereo_project_torch(X: torch.Tensor) -> torch.Tensor:
    Z = 2.0 * (X - 0.5)
    r2 = (Z * Z).sum(dim=-1, keepdim=True)
    inv = 1.0 / (r2 + 1.0)
    return torch.cat([2.0 * Z * inv, (r2 - 1.0) * inv], dim=-1)


class ExactGPModel:
    """Pure-NumPy/SciPy float64 Exact GP with analytical MLL gradients, K_inv caching, and PyTorch autograd predict()."""

    def __init__(
        self,
        *,
        kernel: str = "matern52",
        focus_dim: int | None = None,
        focus_dims: Sequence[int] | None = None,
        group_dims: Sequence[Sequence[int]] | None = None,
        use_hvarfner_prior: bool = True,
        use_msr_init: bool = False,
        spherical_warp: bool = False,
        fix_outputscale: bool = True,
        prior_loc_offset: np.ndarray | None = None,
        noise_min: float = 1e-6,
        noise_max: float = 0.5,
        n_restarts: int = 3,
        max_iter: int = 80,
        seed: int = 0,
    ) -> None:
        if kernel not in (
            "matern52",
            "matern32",
            "iso_matern52",
            "matern52_linear",
            "focused_matern52",
            "group_focused_matern52",
            "group_additive_matern32",
        ):
            raise ValueError(f"Unknown kernel: {kernel}")
        if kernel == "focused_matern52" and focus_dim is None:
            raise ValueError("focused_matern52 requires focus_dim.")
        if kernel == "group_focused_matern52":
            fdims = tuple(sorted(set(int(i) for i in (focus_dims or ([focus_dim] if focus_dim is not None else [])))))
            if not fdims:
                raise ValueError("group_focused_matern52 requires focus_dims.")
        else:
            fdims = (int(focus_dim),) if focus_dim is not None else ()
        self._raw_group_dims: tuple[tuple[int, ...], ...] = tuple(
            tuple(sorted(set(int(i) for i in g))) for g in (group_dims or ()) if len(g) > 0
        )
        self.kernel = kernel
        self._eff_kernel = kernel
        self.focus_dim = focus_dim
        self.focus_dims: tuple[int, ...] = fdims
        self.use_hvarfner_prior = use_hvarfner_prior
        self.use_msr_init = bool(use_msr_init)
        self.spherical_warp = bool(spherical_warp)
        self.fix_outputscale = fix_outputscale
        self.prior_loc_offset = prior_loc_offset
        self.noise_min = float(noise_min)
        self.noise_max = float(noise_max)
        self.n_restarts = int(n_restarts)
        self.max_iter = int(max_iter)
        self.seed = int(seed)

        self._X_np: np.ndarray | None = None
        self._X_raw_np: np.ndarray | None = None
        self._y_np: np.ndarray | None = None
        self._diff2_np: np.ndarray | None = None
        self._other_mask: np.ndarray | None = None
        self._has_other_dims: bool = False
        self._eff_groups: list[list[int]] = []
        self._K_inv_np: np.ndarray | None = None
        self._alpha_np: np.ndarray | None = None
        self._ell_np: np.ndarray | None = None
        self._ell_full_np: np.ndarray | None = None
        self._inv_ell2_np: np.ndarray | None = None
        self._lin_scale: float = 1.0

        self.X_train: torch.Tensor | None = None
        self.y_train: torch.Tensor | None = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.dim: int = 0
        self._kernel_dim: int = 0
        self.mean_c: float = 0.0
        self.ell: torch.Tensor | None = None
        self.outputscale: float = 1.0
        self.noise: float = 1e-3
        self.mix_alpha: float = 1.0
        self.w_add: float = 0.35
        self.mll: float = float("-inf")
        self._K_inv_t: torch.Tensor | None = None
        self._alpha_t: torch.Tensor | None = None
        self._fitted = False

    def _n_ell(self, dim: int) -> int:
        if self._eff_kernel == "iso_matern52":
            return 1
        if self._eff_kernel == "focused_matern52":
            return 2 if dim > 1 else 1
        if self._eff_kernel == "group_focused_matern52":
            n_f = len([i for i in self.focus_dims if 0 <= i < dim])
            return n_f + (1 if n_f < dim else 0)
        return dim

    def _effective_ell_prior_np(self, dim: int) -> tuple[np.ndarray, float]:
        n_ell = self._n_ell(dim)
        if self.use_msr_init:
            # Papenmeier et al. (ICML 2025): weak MLE prior, init at 0.1 * sqrt(D).
            sigma = 5.0
            base_loc = math.log(max(0.1 * math.sqrt(max(dim, 1)), 0.05))
            return np.full(n_ell, base_loc, dtype=np.float64), sigma
        if self._eff_kernel == "focused_matern52":
            if n_ell == 2:
                loc = np.array([math.log(0.35) + 3.0, _SQRT2 + 0.5 * math.log(max(dim - 1, 1)) + 0.8], dtype=np.float64)
            else:
                loc = np.array([math.log(0.35) + 3.0], dtype=np.float64)
            return loc, _SQRT3
        if self._eff_kernel == "group_focused_matern52":
            fdims = [i for i in self.focus_dims if 0 <= i < dim]
            n_f = len(fdims)
            n_other = max(dim - n_f, 1)
            if n_f < dim:
                loc_f = [math.log(0.35) + 3.0] * n_f
                loc_o = [_SQRT2 + 0.5 * math.log(n_other) + 0.8]
                loc = np.array(loc_f + loc_o, dtype=np.float64)
            else:
                loc = np.full(n_f, math.log(0.35) + 3.0, dtype=np.float64)
            return loc, _SQRT3
        if self.use_hvarfner_prior:
            base_loc = _SQRT2 + 0.5 * math.log(max(dim, 1))
            sigma = _SQRT3
        else:
            sigma = 1.5
            base_loc = math.log(0.35) + sigma * sigma
        loc = np.full(n_ell, base_loc, dtype=np.float64)
        if self.prior_loc_offset is not None and n_ell == dim:
            loc = loc + np.asarray(self.prior_loc_offset, dtype=np.float64)
        return loc, sigma

    def _expand_ell(self, ell: np.ndarray) -> np.ndarray:
        kd = self._kernel_dim
        if self._eff_kernel == "iso_matern52":
            return np.full(kd, float(ell[0]), dtype=np.float64)
        if self._eff_kernel == "focused_matern52":
            full = np.full(kd, float(ell[1] if len(ell) > 1 else ell[0]), dtype=np.float64)
            assert self.focus_dim is not None
            full[self.focus_dim] = float(ell[0])
            return full
        if self._eff_kernel == "group_focused_matern52":
            fdims = [i for i in self.focus_dims if 0 <= i < kd]
            has_other = len(fdims) < kd
            other_val = float(ell[len(fdims)]) if has_other else float(ell[0])
            full = np.full(kd, other_val, dtype=np.float64)
            for k, di in enumerate(fdims):
                full[di] = float(ell[k])
            return full
        return ell

    def fit(self, X: np.ndarray, y: np.ndarray, standardize_y: bool = False) -> "ExactGPModel":
        X_raw = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(-1, 1)
        n, d_raw = X_raw.shape
        self.dim = d_raw
        self._X_raw_np = X_raw.copy()
        if self.spherical_warp:
            X_arr = _stereo_project_batch_np(X_raw)
        else:
            X_arr = X_raw
        d = X_arr.shape[1]
        self._kernel_dim = d
        self._lin_scale = max(float(d) / 12.0, 1.0)

        # Resolve effective kernel (group_additive_matern32 falls back to matern32 if <2 groups or spherical_warp).
        self._eff_kernel = self.kernel
        self._eff_groups = []
        if self.kernel == "group_additive_matern32":
            if self.spherical_warp:
                self._eff_kernel = "matern32"
            else:
                gs = [[i for i in g if 0 <= i < d] for g in self._raw_group_dims]
                gs = [g for g in gs if len(g) > 0]
                if len(gs) >= 2:
                    self._eff_groups = gs
                else:
                    self._eff_kernel = "matern32"

        if standardize_y:
            self.y_mean = float(np.mean(y_arr))
            self.y_std = max(float(np.std(y_arr)), 1e-8)
            ys = (y_arr - self.y_mean) / self.y_std
        else:
            self.y_mean = 0.0
            self.y_std = 1.0
            ys = y_arr.copy()

        self._X_np = X_arr.copy()
        self._y_np = ys.copy()
        self.X_train = torch.tensor(self._X_raw_np if self.spherical_warp else self._X_np, dtype=torch.float64)
        self.y_train = torch.tensor(self._y_np, dtype=torch.float64)

        n_ell = self._n_ell(d)
        prior_loc, prior_sigma = self._effective_ell_prior_np(d)
        inv_ps2 = 1.0 / (prior_sigma * prior_sigma)

        diff = X_arr[:, None, :] - X_arr[None, :, :]
        diff2 = diff * diff
        self._diff2_np = diff2
        fdims_eff = [i for i in self.focus_dims if 0 <= i < d]
        d2_focus_list: list[np.ndarray] | None = None
        if self._eff_kernel == "focused_matern52":
            assert self.focus_dim is not None
            d2_self = diff2[:, :, self.focus_dim]
            mask = np.ones(d, dtype=bool)
            mask[self.focus_dim] = False
            self._other_mask = mask
            self._has_other_dims = d > 1
            d2_other_sum = diff2[:, :, mask].sum(axis=-1) if d > 1 else None
        elif self._eff_kernel == "group_focused_matern52":
            d2_self = None
            d2_focus_list = [diff2[:, :, fi] for fi in fdims_eff]
            mask = np.ones(d, dtype=bool)
            for fi in fdims_eff:
                mask[fi] = False
            self._other_mask = mask
            self._has_other_dims = bool(np.any(mask))
            d2_other_sum = diff2[:, :, mask].sum(axis=-1) if self._has_other_dims else None
        else:
            d2_self = None
            d2_other_sum = None
        if self._eff_kernel == "matern52_linear":
            xc = X_arr - 0.5
            K_lin = (xc @ xc.T) / self._lin_scale
        else:
            K_lin = None
        if self._eff_kernel == "iso_matern52":
            d2_iso_sum = diff2.sum(axis=-1)
        else:
            d2_iso_sum = None

        if n <= 1 or float(np.std(ys)) <= 1e-12:
            self.mean_c = float(np.mean(ys)) if n > 0 else 0.0
            self._ell_np = np.exp(np.clip(prior_loc, -2.5, 3.0))
            self._ell_full_np = self._expand_ell(self._ell_np)
            self._inv_ell2_np = 1.0 / (self._ell_full_np * self._ell_full_np)
            self.ell = torch.tensor(self._ell_full_np, dtype=torch.float64)
            self.outputscale = 1.0
            self.noise = max(self.noise_min, 1e-3)
            self.mix_alpha = 0.85 if self._eff_kernel == "matern52_linear" else 1.0
            self.w_add = 0.35
            if n > 0:
                K = self._build_K_np(
                    self._ell_np,
                    self.outputscale,
                    self.mix_alpha,
                    diff2,
                    d2_iso_sum,
                    d2_self,
                    d2_other_sum,
                    K_lin,
                    d2_focus_list,
                    self.w_add,
                )
                K.flat[:: n + 1] += self.noise
                cf, _ = _safe_cho_np(K)
                self._alpha_np = cho_solve(cf, ys - self.mean_c, check_finite=False)
                self._K_inv_np = cho_solve(cf, np.eye(n, dtype=np.float64), check_finite=False)
                self._alpha_t = torch.tensor(self._alpha_np, dtype=torch.float64)
                self._K_inv_t = torch.tensor(self._K_inv_np, dtype=torch.float64)
                resid = ys - self.mean_c
                log_det = float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1e-300))))
                self.mll = -(0.5 * float(resid @ self._alpha_np) + log_det + 0.5 * n * _LOG_2PI)
            self._fitted = True
            return self

        idx_ell = slice(0, n_ell)
        idx_noise = n_ell
        idx_mean = n_ell + 1
        cur = n_ell + 2
        idx_sf2: int | None = None
        idx_mix: int | None = None
        idx_wadd: int | None = None
        if not self.fix_outputscale:
            idx_sf2 = cur
            cur += 1
        if self._eff_kernel == "matern52_linear":
            idx_mix = cur
            cur += 1
        if self._eff_kernel == "group_additive_matern32":
            idx_wadd = cur
            cur += 1
        n_params = cur

        bounds: list[tuple[float, float]] = [(-4.0, 4.5)] * n_ell
        bounds.append((math.log(self.noise_min), math.log(self.noise_max)))
        y_span = max(float(np.ptp(ys)), 1.0)
        bounds.append((float(np.min(ys)) - y_span, float(np.max(ys)) + y_span))
        if idx_sf2 is not None:
            bounds.append((-4.0, 3.0))
        if idx_mix is not None:
            bounds.append((-3.0, 4.0))
        if idx_wadd is not None:
            bounds.append((-4.0, 4.0))

        eye_n = np.eye(n, dtype=np.float64)
        noise_prior_loc = math.log(max(self.noise_min * 50.0, 1e-3))
        inv_ns2 = 1.0 / (1.8 * 1.8)
        m_kind = "matern32" if self._eff_kernel in ("matern32", "group_additive_matern32") else "matern52"
        n_groups = len(self._eff_groups)
        wadd_prior_loc = _logit(0.35)
        inv_wadd_s2 = 1.0 / (1.2 * 1.2)

        def _neg_log_post_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            log_ell = theta[idx_ell]
            ell = np.exp(log_ell)
            inv_ell2 = 1.0 / (ell * ell)
            log_noise = float(theta[idx_noise])
            noise = math.exp(log_noise)
            mean_c = float(theta[idx_mean])
            sf2 = math.exp(float(theta[idx_sf2])) if idx_sf2 is not None else 1.0
            mix = _sigmoid(float(theta[idx_mix])) if idx_mix is not None else 1.0
            w_add = _sigmoid(float(theta[idx_wadd])) if idx_wadd is not None else 0.0

            Km_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            if self._eff_kernel == "iso_matern52":
                d2 = d2_iso_sum * inv_ell2[0]  # type: ignore[operator]
            elif self._eff_kernel == "focused_matern52":
                d2 = d2_self * inv_ell2[0]  # type: ignore[operator]
                if d2_other_sum is not None:
                    d2 = d2 + d2_other_sum * inv_ell2[1]
            elif self._eff_kernel == "group_focused_matern52" and d2_focus_list is not None:
                d2 = np.zeros((n, n), dtype=np.float64)
                for k, d2k in enumerate(d2_focus_list):
                    d2 = d2 + d2k * inv_ell2[k]
                if d2_other_sum is not None:
                    d2 = d2 + d2_other_sum * inv_ell2[len(d2_focus_list)]
            else:
                d2 = np.tensordot(diff2, inv_ell2, axes=([2], [0]))

            Km, dKm = _matern_from_d2_np(d2, m_kind)
            if self._eff_kernel == "matern52_linear":
                K_base = mix * Km + (1.0 - mix) * K_lin  # type: ignore[operator]
                K_add = None
            elif self._eff_kernel == "group_additive_matern32":
                K_add = np.zeros((n, n), dtype=np.float64)
                for g_idx in self._eff_groups:
                    d2_g = np.tensordot(diff2[:, :, g_idx], inv_ell2[g_idx], axes=([2], [0]))
                    kg, dkg = _matern_from_d2_np(d2_g, "matern32")
                    K_add = K_add + kg
                    Km_groups.append((np.asarray(g_idx, dtype=int), kg, dkg))
                K_add = K_add / float(n_groups)
                K_base = (1.0 - w_add) * Km + w_add * K_add
            else:
                K_base = Km
                K_add = None
            K = sf2 * K_base + (noise + 1e-6) * eye_n

            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e10, np.zeros_like(theta)

            resid = ys - mean_c
            cf = (L, True)
            alpha = cho_solve(cf, resid, check_finite=False)
            log_det = float(np.sum(np.log(np.diag(L))))
            nll = 0.5 * float(resid @ alpha) + log_det + 0.5 * n * _LOG_2PI

            if self.use_msr_init:
                dl_ell = np.zeros_like(log_ell)
                lp_ell = 0.0
                dl_noise = 0.0
                lp_noise = 0.0
            else:
                # LogNormalPrior on ell (not log_ell): -log p(ell) = (log_ell - mu)^2/(2*sigma^2) + log_ell + const.
                dl_ell = (log_ell - prior_loc) * inv_ps2 + 1.0
                lp_ell = 0.5 * float(np.sum(((log_ell - prior_loc) ** 2) * inv_ps2)) + float(np.sum(log_ell))
                dl_noise = (log_noise - noise_prior_loc) * inv_ns2 + 1.0
                lp_noise = 0.5 * ((log_noise - noise_prior_loc) ** 2) * inv_ns2 + log_noise
            total = nll + lp_ell + lp_noise

            if idx_sf2 is not None:
                lsf = float(theta[idx_sf2])
                total += 0.5 * lsf * lsf
            if idx_mix is not None:
                lmx = float(theta[idx_mix])
                total += 0.25 * (lmx - 0.8) ** 2
            if idx_wadd is not None:
                lwa = float(theta[idx_wadd])
                total += 0.5 * ((lwa - wadd_prior_loc) ** 2) * inv_wadd_s2

            if not math.isfinite(total):
                return 1e10, np.zeros_like(theta)

            K_inv = cho_solve(cf, eye_n, check_finite=False)
            W = K_inv - np.outer(alpha, alpha)
            grad = np.zeros_like(theta)

            if self._eff_kernel == "group_additive_matern32":
                G_full = W * (sf2 * (1.0 - w_add) * dKm)
                g_ell = -np.tensordot(G_full, diff2, axes=([0, 1], [0, 1])) * inv_ell2
                inv_ng = 1.0 / float(n_groups)
                for g_arr, _kg, dkg in Km_groups:
                    Gg = W * (sf2 * w_add * inv_ng * dkg)
                    g_ell[g_arr] -= np.tensordot(Gg, diff2[:, :, g_arr], axes=([0, 1], [0, 1])) * inv_ell2[g_arr]
                grad[idx_ell] = g_ell + dl_ell
            else:
                G = W * (sf2 * mix * dKm)
                if self._eff_kernel == "iso_matern52":
                    grad[0] = -float(np.sum(G * d2)) + float(dl_ell[0])
                elif self._eff_kernel == "focused_matern52":
                    grad[0] = -float(np.sum(G * (d2_self * inv_ell2[0]))) + float(dl_ell[0])  # type: ignore[operator]
                    if d2_other_sum is not None:
                        grad[1] = -float(np.sum(G * (d2_other_sum * inv_ell2[1]))) + float(dl_ell[1])
                elif self._eff_kernel == "group_focused_matern52" and d2_focus_list is not None:
                    for k, d2k in enumerate(d2_focus_list):
                        grad[k] = -float(np.sum(G * (d2k * inv_ell2[k]))) + float(dl_ell[k])
                    if d2_other_sum is not None:
                        ko = len(d2_focus_list)
                        grad[ko] = -float(np.sum(G * (d2_other_sum * inv_ell2[ko]))) + float(dl_ell[ko])
                else:
                    g_ell = -np.tensordot(G, diff2, axes=([0, 1], [0, 1])) * inv_ell2
                    grad[idx_ell] = g_ell + dl_ell

            grad[idx_noise] = 0.5 * noise * float(np.trace(W)) + dl_noise
            grad[idx_mean] = -float(np.sum(alpha))
            if idx_sf2 is not None:
                grad[idx_sf2] = 0.5 * sf2 * float(np.sum(W * K_base)) + float(theta[idx_sf2])
            if idx_mix is not None:
                grad[idx_mix] = (
                    0.5 * sf2 * mix * (1.0 - mix) * float(np.sum(W * (Km - K_lin)))  # type: ignore[operator]
                    + 0.5 * (float(theta[idx_mix]) - 0.8)
                )
            if idx_wadd is not None and K_add is not None:
                grad[idx_wadd] = (
                    0.5 * sf2 * w_add * (1.0 - w_add) * float(np.sum(W * (K_add - Km)))
                    + (float(theta[idx_wadd]) - wadd_prior_loc) * inv_wadd_s2
                )
            if not np.all(np.isfinite(grad)):
                return 1e10, np.zeros_like(theta)
            return float(total), grad

        rng = np.random.default_rng(self.seed + n * 17)
        best_val = float("inf")
        best_theta: np.ndarray | None = None
        n_starts = max(1, self.n_restarts)

        prior_mode = np.clip(prior_loc if self.use_msr_init else (prior_loc - prior_sigma * prior_sigma), -2.5, 2.5)
        for r in range(n_starts):
            x0 = np.zeros(n_params, dtype=np.float64)
            if r == 0:
                x0[idx_ell] = prior_mode
                x0[idx_noise] = math.log(max(self.noise_min * 10.0, 5e-4))
            elif r == 1:
                x0[idx_ell] = np.clip(prior_mode + 0.6, -2.5, 3.0)
                x0[idx_noise] = math.log(max(self.noise_min * 100.0, 1e-2))
            else:
                x0[idx_ell] = np.clip(prior_mode + rng.normal(0.0, 0.7, size=n_ell), -3.0, 3.5)
                x0[idx_noise] = np.clip(
                    math.log(1e-2) + rng.normal(0.0, 1.0), bounds[idx_noise][0], bounds[idx_noise][1]
                )
            x0[idx_mean] = float(np.mean(ys))
            if idx_sf2 is not None:
                x0[idx_sf2] = 0.0
            if idx_mix is not None:
                x0[idx_mix] = 1.0 if r == 0 else rng.normal(0.5, 1.0)
            if idx_wadd is not None:
                x0[idx_wadd] = (
                    wadd_prior_loc if r == 0 else float(np.clip(wadd_prior_loc + rng.normal(0.0, 0.8), -3.0, 3.0))
                )

            res = minimize(
                _neg_log_post_and_grad,
                x0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": self.max_iter, "ftol": 1e-9},
            )
            if math.isfinite(res.fun) and res.fun < best_val:
                best_val = float(res.fun)
                best_theta = res.x.copy()

        if best_theta is None:
            best_theta = np.zeros(n_params, dtype=np.float64)
            best_theta[idx_ell] = np.clip(prior_loc, -2.0, 3.0)
            best_theta[idx_noise] = math.log(max(self.noise_min * 10.0, 1e-2))
            best_theta[idx_mean] = float(np.mean(ys))
            if idx_mix is not None:
                best_theta[idx_mix] = 1.0
            if idx_wadd is not None:
                best_theta[idx_wadd] = wadd_prior_loc

        self._ell_np = np.exp(best_theta[idx_ell])
        self._ell_full_np = self._expand_ell(self._ell_np)
        self._inv_ell2_np = 1.0 / (self._ell_full_np * self._ell_full_np)
        self.noise = math.exp(float(best_theta[idx_noise]))
        self.mean_c = float(best_theta[idx_mean])
        self.outputscale = math.exp(float(best_theta[idx_sf2])) if idx_sf2 is not None else 1.0
        self.mix_alpha = _sigmoid(float(best_theta[idx_mix])) if idx_mix is not None else 1.0
        self.w_add = _sigmoid(float(best_theta[idx_wadd])) if idx_wadd is not None else 0.0
        self.ell = torch.tensor(self._ell_full_np, dtype=torch.float64)

        K = self._build_K_np(
            self._ell_np,
            self.outputscale,
            self.mix_alpha,
            diff2,
            d2_iso_sum,
            d2_self,
            d2_other_sum,
            K_lin,
            d2_focus_list,
            self.w_add,
        )
        K.flat[:: n + 1] += self.noise
        cf, _ = _safe_cho_np(K)
        resid = ys - self.mean_c
        self._alpha_np = cho_solve(cf, resid, check_finite=False)
        self._K_inv_np = cho_solve(cf, eye_n, check_finite=False)
        log_det = float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1e-300))))
        self.mll = -(0.5 * float(resid @ self._alpha_np) + log_det + 0.5 * n * _LOG_2PI)
        self._alpha_t = torch.tensor(self._alpha_np, dtype=torch.float64)
        self._K_inv_t = torch.tensor(self._K_inv_np, dtype=torch.float64)
        self._fitted = True
        return self

    def _build_K_np(
        self,
        ell: np.ndarray,
        sf2: float,
        mix: float,
        diff2: np.ndarray,
        d2_iso_sum: np.ndarray | None,
        d2_self: np.ndarray | None,
        d2_other_sum: np.ndarray | None,
        K_lin: np.ndarray | None,
        d2_focus_list: list[np.ndarray] | None = None,
        w_add: float = 0.0,
    ) -> np.ndarray:
        inv_ell2 = 1.0 / (ell * ell)
        if self._eff_kernel == "iso_matern52":
            d2 = d2_iso_sum * inv_ell2[0]  # type: ignore[operator]
        elif self._eff_kernel == "focused_matern52":
            d2 = d2_self * inv_ell2[0]  # type: ignore[operator]
            if d2_other_sum is not None:
                d2 = d2 + d2_other_sum * inv_ell2[1]
        elif self._eff_kernel == "group_focused_matern52" and d2_focus_list is not None:
            d2 = np.zeros(diff2.shape[:2], dtype=np.float64)
            for k, d2k in enumerate(d2_focus_list):
                d2 = d2 + d2k * inv_ell2[k]
            if d2_other_sum is not None:
                d2 = d2 + d2_other_sum * inv_ell2[len(d2_focus_list)]
        else:
            d2 = np.tensordot(diff2, inv_ell2, axes=([2], [0]))
        m_kind = "matern32" if self._eff_kernel in ("matern32", "group_additive_matern32") else "matern52"
        Km, _ = _matern_from_d2_np(d2, m_kind)
        if self._eff_kernel == "matern52_linear":
            return sf2 * (mix * Km + (1.0 - mix) * K_lin)  # type: ignore[operator]
        if self._eff_kernel == "group_additive_matern32" and self._eff_groups:
            K_add = np.zeros_like(Km)
            for g_idx in self._eff_groups:
                d2_g = np.tensordot(diff2[:, :, g_idx], inv_ell2[g_idx], axes=([2], [0]))
                kg, _ = _matern_from_d2_np(d2_g, "matern32")
                K_add = K_add + kg
            K_add /= float(len(self._eff_groups))
            return sf2 * ((1.0 - w_add) * Km + w_add * K_add)
        return sf2 * Km

    @property
    def lengthscales(self) -> np.ndarray:
        if self._ell_full_np is None:
            return np.ones(max(self.dim, 1), dtype=np.float64)
        return self._ell_full_np[: self.dim].copy()

    def predict_np(self, X: np.ndarray, *, include_noise: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Fast vectorized NumPy posterior (mean, std) using precomputed K_inv."""
        if not self._fitted or self._X_np is None or self._inv_ell2_np is None:
            raise RuntimeError("ExactGPModel must be fitted before predict_np().")
        X_raw = np.asarray(X, dtype=np.float64)
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(1, -1)
        m = X_raw.shape[0]
        if self._X_np.shape[0] == 0 or self._K_inv_np is None or self._alpha_np is None:
            mu = np.full(m, self.mean_c * self.y_std + self.y_mean, dtype=np.float64)
            sd = np.full(m, math.sqrt(self.outputscale) * self.y_std, dtype=np.float64)
            return mu, sd

        X_arr = _stereo_project_batch_np(X_raw) if self.spherical_warp else X_raw
        inv_l2 = self._inv_ell2_np
        inv_l = np.sqrt(inv_l2)
        Xs = X_arr * inv_l
        Ts = self._X_np * inv_l
        d2 = np.sum(Xs * Xs, axis=1, keepdims=True) + np.sum(Ts * Ts, axis=1)[None, :] - 2.0 * (Xs @ Ts.T)
        m_kind = "matern32" if self._eff_kernel in ("matern32", "group_additive_matern32") else "matern52"
        Km, _ = _matern_from_d2_np(d2, m_kind)
        if self._eff_kernel == "matern52_linear":
            xc = X_arr - 0.5
            tc = self._X_np - 0.5
            Kl = (xc @ tc.T) / self._lin_scale
            K_xs = self.outputscale * (self.mix_alpha * Km + (1.0 - self.mix_alpha) * Kl)
            k_ss = self.outputscale * (
                self.mix_alpha + (1.0 - self.mix_alpha) * np.sum(xc * xc, axis=1) / self._lin_scale
            )
        elif self._eff_kernel == "group_additive_matern32" and self._eff_groups:
            K_add = np.zeros_like(Km)
            for g_idx in self._eff_groups:
                Xg = Xs[:, g_idx]
                Tg = Ts[:, g_idx]
                d2_g = np.sum(Xg * Xg, axis=1, keepdims=True) + np.sum(Tg * Tg, axis=1)[None, :] - 2.0 * (Xg @ Tg.T)
                kg, _ = _matern_from_d2_np(d2_g, "matern32")
                K_add = K_add + kg
            K_add /= float(len(self._eff_groups))
            K_xs = self.outputscale * ((1.0 - self.w_add) * Km + self.w_add * K_add)
            k_ss = self.outputscale
        else:
            K_xs = self.outputscale * Km
            k_ss = self.outputscale

        mu = self.mean_c + K_xs @ self._alpha_np
        var = k_ss - np.sum((K_xs @ self._K_inv_np) * K_xs, axis=1)
        if include_noise:
            var = var + self.noise
        sd = np.sqrt(np.maximum(var, 1e-12))

        if self.y_std != 1.0 or self.y_mean != 0.0:
            mu = mu * self.y_std + self.y_mean
            sd = sd * self.y_std
        return mu, sd

    def predict_and_grad_np(
        self, x: np.ndarray, *, include_noise: bool = False
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Exact analytical single-point posterior (mu, sd, dmu_dx, dsd_dx)."""
        if not self._fitted or self._X_np is None or self._inv_ell2_np is None:
            raise RuntimeError("ExactGPModel must be fitted before predict_and_grad_np().")
        x_raw = np.asarray(x, dtype=np.float64).reshape(-1)
        d_raw = self.dim
        if self._X_np.shape[0] == 0 or self._K_inv_np is None or self._alpha_np is None:
            z = np.zeros(d_raw, dtype=np.float64)
            return self.mean_c * self.y_std + self.y_mean, math.sqrt(self.outputscale) * self.y_std, z, z

        if self.spherical_warp:
            x_arr, J_sp = _stereo_project_and_jac_np(x_raw)
        else:
            x_arr = x_raw
            J_sp = None
        d = self._kernel_dim
        diff = x_arr[None, :] - self._X_np  # (n, d)
        inv_l2 = self._inv_ell2_np
        d2 = np.sum((diff * diff) * inv_l2[None, :], axis=1)  # (n,)
        m_kind = "matern32" if self._eff_kernel in ("matern32", "group_additive_matern32") else "matern52"
        km, dkm = _matern_from_d2_np(d2, m_kind)

        sf2 = self.outputscale
        mix = self.mix_alpha
        if self._eff_kernel == "matern52_linear":
            xc = x_arr - 0.5
            tc = self._X_np - 0.5
            kl = (tc @ xc) / self._lin_scale
            k = sf2 * (mix * km + (1.0 - mix) * kl)
            k_ss = sf2 * (mix + (1.0 - mix) * float(np.dot(xc, xc)) / self._lin_scale)
            J_k = (2.0 * sf2 * mix * dkm)[:, None] * (diff * inv_l2[None, :]) + (
                sf2 * (1.0 - mix) / self._lin_scale
            ) * tc
            dk_ss = (2.0 * sf2 * (1.0 - mix) / self._lin_scale) * xc
        elif self._eff_kernel == "group_additive_matern32" and self._eff_groups:
            wa = self.w_add
            inv_ng = 1.0 / float(len(self._eff_groups))
            k = sf2 * (1.0 - wa) * km
            J_k = (2.0 * sf2 * (1.0 - wa) * dkm)[:, None] * (diff * inv_l2[None, :])
            for g_idx in self._eff_groups:
                diff_g = diff[:, g_idx]
                il2_g = inv_l2[g_idx]
                d2_g = np.sum((diff_g * diff_g) * il2_g[None, :], axis=1)
                kg, dkg = _matern_from_d2_np(d2_g, "matern32")
                k = k + (sf2 * wa * inv_ng) * kg
                J_k[:, g_idx] += (2.0 * sf2 * wa * inv_ng * dkg)[:, None] * (diff_g * il2_g[None, :])
            k_ss = sf2
            dk_ss = np.zeros(d, dtype=np.float64)
        else:
            k = sf2 * km
            k_ss = sf2
            J_k = (2.0 * sf2 * mix * dkm)[:, None] * (diff * inv_l2[None, :])
            dk_ss = np.zeros(d, dtype=np.float64)

        mu = self.mean_c + float(k @ self._alpha_np)
        dmu = J_k.T @ self._alpha_np
        v = self._K_inv_np @ k
        var = k_ss - float(k @ v)
        if include_noise:
            var += self.noise
        if var > 1e-12:
            sd = math.sqrt(var)
            dvar = dk_ss - 2.0 * (J_k.T @ v)
            dsd = dvar / (2.0 * sd)
        else:
            sd = 1e-6
            dsd = np.zeros(d, dtype=np.float64)

        if J_sp is not None:
            dmu = J_sp.T @ dmu
            dsd = J_sp.T @ dsd

        if self.y_std != 1.0 or self.y_mean != 0.0:
            mu = mu * self.y_std + self.y_mean
            sd = sd * self.y_std
            dmu = dmu * self.y_std
            dsd = dsd * self.y_std
        return mu, sd, dmu, dsd

    def _cov_torch(self, X1: torch.Tensor, X2: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        Z1 = _stereo_project_torch(X1) if self.spherical_warp else X1
        Z2 = _stereo_project_torch(X2) if self.spherical_warp else X2
        if self._eff_kernel == "matern32":
            k = _matern_kernel_torch(Z1, Z2, ell, "matern32")
        elif self._eff_kernel == "group_additive_matern32" and self._eff_groups:
            kf = _matern_kernel_torch(Z1, Z2, ell, "matern32")
            ka = torch.zeros_like(kf)
            for g_idx in self._eff_groups:
                ka = ka + _matern_kernel_torch(Z1[:, g_idx], Z2[:, g_idx], ell[g_idx], "matern32")
            ka = ka / float(len(self._eff_groups))
            k = (1.0 - self.w_add) * kf + self.w_add * ka
        elif self._eff_kernel == "matern52_linear":
            km = _matern_kernel_torch(Z1, Z2, ell, "matern52")
            kl = _linear_kernel_torch(Z1, Z2, self._kernel_dim)
            k = self.mix_alpha * km + (1.0 - self.mix_alpha) * kl
        else:
            k = _matern_kernel_torch(Z1, Z2, ell, "matern52")
        return self.outputscale * k

    def predict(
        self,
        X: torch.Tensor | np.ndarray,
        *,
        include_noise: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean, std) tensors; preserves PyTorch autograd wrt tensor input X."""
        if not self._fitted or self.X_train is None or self.ell is None:
            raise RuntimeError("ExactGPModel must be fitted before predict().")
        if not isinstance(X, torch.Tensor):
            mu_np, sd_np = self.predict_np(X, include_noise=include_noise)
            return torch.tensor(mu_np, dtype=torch.float64), torch.tensor(sd_np, dtype=torch.float64)
        X_t = X.unsqueeze(0) if X.ndim == 1 else X
        if self.X_train.shape[0] == 0 or self._K_inv_t is None or self._alpha_t is None:
            mu = torch.full((X_t.shape[0],), self.mean_c * self.y_std + self.y_mean, dtype=X_t.dtype, device=X_t.device)
            sd = torch.full(
                (X_t.shape[0],), math.sqrt(self.outputscale) * self.y_std, dtype=X_t.dtype, device=X_t.device
            )
            return mu, sd

        K_xs = self._cov_torch(X_t, self.X_train, self.ell)
        mu = self.mean_c + K_xs @ self._alpha_t
        k_ss: float | torch.Tensor = self.outputscale
        if self._eff_kernel == "matern52_linear":
            Zt = _stereo_project_torch(X_t) if self.spherical_warp else X_t
            k_lin_diag = ((Zt - 0.5).square().sum(dim=-1)) / self._lin_scale
            k_ss = self.outputscale * (self.mix_alpha + (1.0 - self.mix_alpha) * k_lin_diag)
        var = k_ss - ((K_xs @ self._K_inv_t) * K_xs).sum(dim=-1)
        if include_noise:
            var = var + self.noise
        sd = torch.sqrt(var.clamp_min(1e-12))

        if self.y_std != 1.0 or self.y_mean != 0.0:
            mu = mu * self.y_std + self.y_mean
            sd = sd * self.y_std
        return mu, sd


class MultiFidelityGP:
    """Joint (x, tau) GP using product-like ARD Matérn-5/2 over [x, tau]."""

    def __init__(self, total_steps: int, *, use_hvarfner_prior: bool = True, seed: int = 0) -> None:
        self.total_steps = max(int(total_steps), 2)
        self.use_hvarfner_prior = use_hvarfner_prior
        self.seed = seed
        self._gp: ExactGPModel | None = None
        self.warper = TargetWarper("power_auto")

    def to_tau(self, steps: np.ndarray | float) -> np.ndarray | float:
        denom = math.log(1.0 / float(self.total_steps))
        if isinstance(steps, (int, float)):
            t = max(float(steps), 1.0)
            return float(np.clip(math.log(t / float(self.total_steps)) / denom, 0.0, 1.0))
        arr = np.maximum(np.asarray(steps, dtype=np.float64), 1.0)
        return np.clip(np.log(arr / float(self.total_steps)) / denom, 0.0, 1.0)

    def fit(self, X: np.ndarray, steps: np.ndarray, y: np.ndarray) -> "MultiFidelityGP":
        X_arr = np.asarray(X, dtype=np.float64)
        tau = np.asarray(self.to_tau(steps), dtype=np.float64).reshape(-1, 1)
        Xt = np.hstack([X_arr, tau])
        yw = self.warper.fit_transform(np.asarray(y, dtype=np.float64))
        d = X_arr.shape[1]
        off = np.zeros(d + 1, dtype=np.float64)
        off[-1] = -0.8
        self._gp = ExactGPModel(
            kernel="matern52",
            use_hvarfner_prior=self.use_hvarfner_prior,
            fix_outputscale=True,
            prior_loc_offset=off,
            n_restarts=2,
            max_iter=50,
            seed=self.seed,
        )
        self._gp.fit(Xt, yw, standardize_y=False)
        return self

    def predict_np(self, X: np.ndarray, steps: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self._gp is None:
            raise RuntimeError("MultiFidelityGP must be fitted before predict_np().")
        target_steps = float(self.total_steps if steps is None else steps)
        tau_val = float(self.to_tau(target_steps))
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        Xt = np.hstack([X_arr, np.full((X_arr.shape[0], 1), tau_val, dtype=np.float64)])
        return self._gp.predict_np(Xt)

    def predict_and_grad_np(
        self, x: np.ndarray, steps: float | None = None
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        if self._gp is None:
            raise RuntimeError("MultiFidelityGP must be fitted before predict_and_grad_np().")
        target_steps = float(self.total_steps if steps is None else steps)
        tau_val = float(self.to_tau(target_steps))
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        xt = np.concatenate([x_arr, [tau_val]])
        mu, sd, dmu, dsd = self._gp.predict_and_grad_np(xt)
        return mu, sd, dmu[:-1], dsd[:-1]

    def predict(self, X: torch.Tensor | np.ndarray, steps: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self._gp is None:
            raise RuntimeError("MultiFidelityGP must be fitted before predict().")
        target_steps = float(self.total_steps if steps is None else steps)
        tau_val = float(self.to_tau(target_steps))
        X_t = X if isinstance(X, torch.Tensor) else torch.tensor(X, dtype=torch.float64)
        if X_t.ndim == 1:
            X_t = X_t.unsqueeze(0)
        tau_col = torch.full((X_t.shape[0], 1), tau_val, dtype=X_t.dtype, device=X_t.device)
        return self._gp.predict(torch.cat([X_t, tau_col], dim=-1))


def _match_group_to_diag(group_name: str, groups: Mapping[str, GroupDiagnostics]) -> GroupDiagnostics | None:
    if not groups:
        return None
    if group_name in groups:
        return groups[group_name]
    low = group_name.lower()
    for k, v in groups.items():
        if k.lower() == low:
            return v
    for k, v in groups.items():
        kl = k.lower()
        if low in kl or kl in low:
            return v
    if len(groups) == 1:
        return next(iter(groups.values()))
    return None


@dataclass
class TelemetryCalibrator:
    """Online empirical reliability gating and Bayesian target center per LR group."""

    reliability: dict[int, float]
    target_center: dict[int, float]
    target_var: dict[int, float]
    global_reliability: float

    @classmethod
    def estimate(
        cls,
        X: np.ndarray,
        losses: np.ndarray,
        telemetries: Sequence[TrialTelemetry | None],
        lr_groups: Sequence[tuple[int, str]],
    ) -> "TelemetryCalibrator":
        reliability: dict[int, float] = {}
        target_center: dict[int, float] = {}
        target_var: dict[int, float] = {}
        n = len(X)

        finite_mask = np.isfinite(losses)
        finite_losses = losses[finite_mask]
        finite_idxs = np.where(finite_mask)[0]
        top_idxs: list[int] = []
        if len(finite_idxs) > 0:
            order = np.argsort(finite_losses)
            k_top = min(max(1, len(finite_idxs) // 3), 4)
            top_idxs = [int(finite_idxs[i]) for i in order[:k_top]]

        global_hits = 2.0
        global_total = 3.0

        for dim_idx, g_name in lr_groups:
            hits = 1.5
            total = 2.5
            for i in range(n):
                ti = telemetries[i]
                if ti is None:
                    continue
                di_obj = _match_group_to_diag(g_name, ti.groups)
                if di_obj is None:
                    continue
                di = di_obj.lr_diagnostic
                if abs(di) < 0.25:
                    continue
                for j in range(n):
                    if i == j:
                        continue
                    dx = float(X[j, dim_idx] - X[i, dim_idx])
                    if abs(dx) < 0.05:
                        continue
                    aligned_with_fix = (dx * (-di)) > 0.0
                    dist_other = float(np.linalg.norm(np.delete(X[j] - X[i], dim_idx)))
                    if dist_other > max(2.5 * abs(dx), 0.35):
                        continue
                    li, lj = float(losses[i]), float(losses[j])
                    if math.isfinite(li) and math.isfinite(lj):
                        if abs(lj - li) <= 1e-12 * max(abs(li), 1.0):
                            continue
                        improved = lj < li
                    elif not math.isfinite(li) and math.isfinite(lj):
                        improved = True
                    elif math.isfinite(li) and not math.isfinite(lj):
                        improved = False
                    else:
                        continue
                    weight = 1.0 / (1.0 + dist_other)
                    total += weight
                    global_total += weight
                    if (aligned_with_fix and improved) or ((not aligned_with_fix) and (not improved)):
                        hits += weight
                        global_hits += weight

            rel_g = float(np.clip((hits / total - 0.35) / 0.5, 0.0, 1.0)) if total > 2.5 else 0.7
            reliability[dim_idx] = rel_g

            top_ds: list[float] = []
            for idx in top_idxs:
                t = telemetries[idx]
                if t is None or t.diverged:
                    continue
                gd = _match_group_to_diag(g_name, t.groups)
                if gd is not None and not (
                    gd.nonfinite_grad or gd.nonfinite_param or gd.nonfinite_update or gd.exploded
                ):
                    top_ds.append(float(gd.lr_diagnostic))
            prior_n = 3.0
            if top_ds:
                c_star = float(np.clip(np.sum(top_ds) / (len(top_ds) + prior_n), -0.8, 0.8))
                spread = float(np.var(top_ds)) if len(top_ds) > 1 else 0.0
                tau_var = float(np.clip(0.35 + spread, 0.25, 1.5))
            else:
                c_star = 0.0
                tau_var = 0.5
            target_center[dim_idx] = c_star
            target_var[dim_idx] = tau_var

        g_rel = float(np.clip((global_hits / global_total - 0.35) / 0.5, 0.0, 1.0)) if global_total > 3.0 else 0.7
        return cls(
            reliability=reliability, target_center=target_center, target_var=target_var, global_reliability=g_rel
        )


class LogRhoLinearModel:
    """Bayesian physics-informed log-linear curvature model per LR group.

    Models log(rho_g) ~ a_g * ln(lr_g / lo_g) + b_g with Gaussian slope prior
    a_g ~ N(1.0, slope_sd^2) reflecting exact 1D Newton scaling (rho proportional to lr).
    Uses a heavy-tailed log-Cauchy well around log(rho_g) = 0 (rho_g = 1) so
    non-quadratic or coupled groups relax gracefully as residual variance grows.
    """

    def __init__(
        self,
        space: SearchSpace,
        *,
        weight: float = 1.5,
        n0: float = 6.0,
        tau_v: float = 0.85,
        prior_slope_sd: float = 0.35,
        min_obs: int = 2,
        prefer_window_rho_on_stochastic: bool = False,
        flat_slope_gate: bool = False,
        min_ols_slope: float = 0.15,
        use_winh_root_fallback: bool = False,
    ) -> None:
        self.space = space
        self.lr_groups = space.lr_group_indices()
        self.weight = float(weight)
        self.n0 = float(n0)
        self.tau_v = float(tau_v)
        self.prior_slope_sd = float(prior_slope_sd)
        self.min_obs = max(1, int(min_obs))
        self.prefer_window_rho_on_stochastic = bool(prefer_window_rho_on_stochastic)
        self.flat_slope_gate = bool(flat_slope_gate)
        self.min_ols_slope = float(min_ols_slope)
        self.use_winh_root_fallback = bool(use_winh_root_fallback)
        # dim_idx -> (a, b, var_a, var_b, z_mean, sigma2_resid, ln_span)
        self.models: dict[int, tuple[float, float, float, float, float, float, float]] = {}
        self.winh_models: dict[int, tuple[float, float, float, float, float, float, float]] = {}

    def _fit_winh_fallback(
        self,
        dim_idx: int,
        g_name: str,
        ln_span: float,
        X: np.ndarray,
        telemetries: Sequence[TrialTelemetry | None],
    ) -> tuple[float, float, float, float, float, float, float] | None:
        us_w: list[float] = []
        ys_w: list[float] = []
        us_h: list[float] = []
        ys_h: list[float] = []
        for i, t in enumerate(telemetries):
            if t is None or i >= len(X):
                continue
            gd = _match_group_to_diag(g_name, t.groups)
            if gd is None or gd.n_pairs < 2:
                continue
            if gd.nonfinite_grad or gd.nonfinite_param or gd.nonfinite_update or gd.exploded:
                continue
            wh = float(gd.window_hypergrad_mean)
            if math.isfinite(wh):
                us_w.append(float(X[i, dim_idx]))
                ys_w.append(float(np.clip(wh, -1.0, 1.0)))
            ha = float(gd.hypergrad_alignment_mean)
            if math.isfinite(ha):
                us_h.append(float(X[i, dim_idx]))
                ys_h.append(float(np.clip(ha, -1.0, 1.0)))
        if len(ys_w) >= 4 and float(np.std(ys_w)) >= 1e-4:
            us, ys = us_w, ys_w
        elif len(ys_h) >= 4 and float(np.std(ys_h)) >= 1e-4:
            us, ys = us_h, ys_h
        else:
            return None
        z = np.asarray(us, dtype=np.float64) * ln_span
        y = np.asarray(ys, dtype=np.float64)
        if float(np.ptp(z)) < 0.5:
            return None
        zc = z - float(np.mean(z))
        denom = float(np.dot(zc, zc))
        if denom <= 1e-8:
            return None
        s_ols = float(np.dot(zc, y - float(np.mean(y)))) / denom
        if s_ols <= 0.05:
            return None
        r_sp = float(spearmanr(z, y).statistic)
        if not math.isfinite(r_sp) or r_sp <= 0.35:
            return None
        noise_var = 0.08
        inv_sa2 = 1.0 / (0.25 * 0.25)
        r = y - 0.15 * z
        z_mean = float(np.mean(z))
        prec = np.array(
            [
                [inv_sa2 + float(np.sum(zc * zc)) / noise_var, 0.0],
                [0.0, 0.05 + float(len(y)) / noise_var],
            ],
            dtype=np.float64,
        )
        rhs = np.array([float(np.sum(zc * r)) / noise_var, float(np.sum(r)) / noise_var], dtype=np.float64)
        cov = np.linalg.inv(prec)
        theta = cov @ rhs
        da, b_c = float(theta[0]), float(theta[1])
        a = float(np.clip(0.15 + da, 0.03, 1.0))
        b = float(b_c - da * z_mean)
        resid = y - (a * z + b)
        sigma2 = float(np.clip((float(np.sum(resid * resid)) + 2.0 * noise_var) / (len(y) + 2.0), 0.02, 1.0))
        return (a, b, float(cov[0, 0]), float(cov[1, 1]), z_mean, sigma2, ln_span)

    def fit(self, X: np.ndarray, telemetries: Sequence[TrialTelemetry | None]) -> "LogRhoLinearModel":
        self.models = {}
        self.winh_models = {}
        if not self.lr_groups or len(X) == 0:
            return self
        noise_var = 0.25
        inv_sa2 = 1.0 / max(self.prior_slope_sd * self.prior_slope_sd, 1e-6)
        a_lo = 0.08 if self.prior_slope_sd > 0.5 else 0.2
        any_stoch = any(t is not None and t.is_stochastic for t in telemetries)
        for dim_idx, g_name in self.lr_groups:
            spec = self.space.params[dim_idx]
            if not spec.log or spec.is_single:
                continue
            ln_span = math.log(spec.high / spec.low)
            us_1: list[float] = []
            ys_1: list[float] = []
            us_w: list[float] = []
            ys_w: list[float] = []
            for i, t in enumerate(telemetries):
                if t is None or i >= len(X):
                    continue
                gd = _match_group_to_diag(g_name, t.groups)
                if gd is None or gd.n_pairs < 2:
                    continue
                if gd.nonfinite_grad or gd.nonfinite_param or gd.nonfinite_update or gd.exploded:
                    continue
                rho1 = float(gd.overshoot_ratio_median)
                if math.isfinite(rho1) and rho1 > 1e-6:
                    us_1.append(float(X[i, dim_idx]))
                    ys_1.append(float(np.clip(math.log(rho1), -14.0, 6.0)))
                rhow = float(gd.window_overshoot_rho)
                if math.isfinite(rhow) and rhow > 1e-6:
                    us_w.append(float(X[i, dim_idx]))
                    ys_w.append(float(np.clip(math.log(rhow), -14.0, 6.0)))
            if self.prefer_window_rho_on_stochastic and any_stoch and len(ys_w) >= self.min_obs:
                us, ys = us_w, ys_w
            else:
                us, ys = us_1, ys_1
            rho_ok = len(ys) >= self.min_obs
            if rho_ok:
                z = np.asarray(us, dtype=np.float64) * ln_span
                y = np.asarray(ys, dtype=np.float64)
                if self.flat_slope_gate and len(y) >= 4:
                    z_span = float(np.ptp(z))
                    if z_span >= 1.5:
                        zc_ols = z - float(np.mean(z))
                        denom_ols = float(np.dot(zc_ols, zc_ols))
                        if denom_ols > 1e-8:
                            s_ols = float(np.dot(zc_ols, y - float(np.mean(y)))) / denom_ols
                            if s_ols <= self.min_ols_slope:
                                rho_ok = False
            if not rho_ok:
                if self.use_winh_root_fallback:
                    wm = self._fit_winh_fallback(dim_idx, g_name, ln_span, X, telemetries)
                    if wm is not None:
                        self.winh_models[dim_idx] = wm
                continue
            r = y - z
            z_mean = float(np.mean(z))
            zc = z - z_mean
            prec = np.array(
                [
                    [inv_sa2 + float(np.sum(zc * zc)) / noise_var, 0.0],
                    [0.0, 0.01 + float(len(y)) / noise_var],
                ],
                dtype=np.float64,
            )
            rhs = np.array([float(np.sum(zc * r)) / noise_var, float(np.sum(r)) / noise_var], dtype=np.float64)
            cov = np.linalg.inv(prec)
            theta = cov @ rhs
            da, b_c = float(theta[0]), float(theta[1])
            a = float(np.clip(1.0 + da, a_lo, 2.0))
            b = float(b_c - da * z_mean)
            if len(y) >= 3:
                resid = y - (a * z + b)
                sigma2 = float(np.clip((float(np.sum(resid * resid)) + 2.0 * noise_var) / (len(y) + 2.0), 0.1, 4.0))
            else:
                sigma2 = noise_var
            self.models[dim_idx] = (a, b, float(cov[0, 0]), float(cov[1, 1]), z_mean, sigma2, ln_span)
        return self

    def log_prior_np(self, X: np.ndarray, n_obs: int) -> np.ndarray:
        n = X.shape[0]
        if (not self.models and not self.winh_models) or self.weight <= 0.0:
            return np.zeros(n, dtype=np.float64)
        decay = self.weight / (float(max(n_obs, 1)) + self.n0)
        if decay <= 1e-5:
            return np.zeros(n, dtype=np.float64)
        pen = np.zeros(n, dtype=np.float64)
        for dim_idx, (a, b, va, vb, zm, sig2, ln_span) in self.models.items():
            z = X[:, dim_idx] * ln_span
            mu = a * z + b
            var = sig2 + vb + va * ((z - zm) ** 2)
            pen -= 2.0 * np.log1p((mu * mu) / (var + self.tau_v))
        for dim_idx, (a, b, va, vb, zm, sig2, ln_span) in self.winh_models.items():
            z = X[:, dim_idx] * ln_span
            mu = a * z + b
            var = sig2 + vb + va * ((z - zm) ** 2)
            pen -= 1.25 * np.log1p((mu * mu) / (var + 0.25))
        return decay * pen

    def log_prior_and_grad_np(self, x: np.ndarray, n_obs: int) -> tuple[float, np.ndarray]:
        d = self.space.dim
        if (not self.models and not self.winh_models) or self.weight <= 0.0:
            return 0.0, np.zeros(d, dtype=np.float64)
        decay = self.weight / (float(max(n_obs, 1)) + self.n0)
        if decay <= 1e-5:
            return 0.0, np.zeros(d, dtype=np.float64)
        pv = 0.0
        pg = np.zeros(d, dtype=np.float64)
        for dim_idx, (a, b, va, vb, zm, sig2, ln_span) in self.models.items():
            z = float(x[dim_idx]) * ln_span
            mu = a * z + b
            dz_c = z - zm
            denom = sig2 + vb + va * dz_c * dz_c + self.tau_v
            q = (mu * mu) / denom
            pv -= 2.0 * math.log1p(q)
            dmu_du = a * ln_span
            ddenom_du = 2.0 * va * dz_c * ln_span
            dq_du = (2.0 * mu * dmu_du * denom - (mu * mu) * ddenom_du) / (denom * denom)
            pg[dim_idx] -= 2.0 * dq_du / (1.0 + q)
        for dim_idx, (a, b, va, vb, zm, sig2, ln_span) in self.winh_models.items():
            z = float(x[dim_idx]) * ln_span
            mu = a * z + b
            dz_c = z - zm
            denom = sig2 + vb + va * dz_c * dz_c + 0.25
            q = (mu * mu) / denom
            pv -= 1.25 * math.log1p(q)
            dmu_du = a * ln_span
            ddenom_du = 2.0 * va * dz_c * ln_span
            dq_du = (2.0 * mu * dmu_du * denom - (mu * mu) * ddenom_du) / (denom * denom)
            pg[dim_idx] -= 1.25 * dq_du / (1.0 + q)
        return decay * pv, decay * pg

    def log_prior(self, X_t: torch.Tensor, n_obs: int) -> torch.Tensor:
        n = X_t.shape[0]
        if (not self.models and not self.winh_models) or self.weight <= 0.0:
            return torch.zeros(n, dtype=X_t.dtype, device=X_t.device)
        decay = self.weight / (float(max(n_obs, 1)) + self.n0)
        if decay <= 1e-5:
            return torch.zeros(n, dtype=X_t.dtype, device=X_t.device)
        pen = torch.zeros(n, dtype=X_t.dtype, device=X_t.device)
        for dim_idx, (a, b, va, vb, zm, sig2, ln_span) in self.models.items():
            z = X_t[:, dim_idx] * ln_span
            mu = a * z + b
            var = sig2 + vb + va * ((z - zm) ** 2)
            pen = pen - 2.0 * torch.log1p((mu * mu) / (var + self.tau_v))
        for dim_idx, (a, b, va, vb, zm, sig2, ln_span) in self.winh_models.items():
            z = X_t[:, dim_idx] * ln_span
            mu = a * z + b
            var = sig2 + vb + va * ((z - zm) ** 2)
            pen = pen - 1.25 * torch.log1p((mu * mu) / (var + 0.25))
        return decay * pen

    def root_proposal(self, x_anchor: np.ndarray) -> np.ndarray | None:
        if not self.models and not self.winh_models:
            return None
        cand = np.asarray(x_anchor, dtype=np.float64).copy()
        moved = False
        for dim_idx, (a, b, _va, _vb, _zm, _sig2, ln_span) in self.models.items():
            if a <= 0.15:
                continue
            u_opt = float(np.clip((-b / a) / ln_span, 0.01, 0.99))
            if abs(u_opt - cand[dim_idx]) > 0.02:
                cand[dim_idx] = u_opt
                moved = True
        for dim_idx, (a, b, _va, _vb, _zm, _sig2, ln_span) in self.winh_models.items():
            if a <= 0.03:
                continue
            u_opt = float(np.clip((-b / a) / ln_span, 0.01, 0.99))
            if abs(u_opt - cand[dim_idx]) > 0.02:
                cand[dim_idx] = u_opt
                moved = True
        return cand if moved else None


class CalibratedGradGP:
    """Matérn-5/2 GP enhanced with empirically-gated LR window_hypergrad_mean derivative observations.

    Strict two-stage gate per LR group:
      1. Pairwise directional sign agreement >= min_sign_agree (0.70) over finite pairs.
      2. Joint marginal log-likelihood beats function-only + independent-noise null by >= mll_margin (0.5).
    Falls back cleanly to base ExactGPModel if no group passes.
    """

    def __init__(
        self,
        *,
        use_hvarfner_prior: bool = True,
        min_sign_agree: float = 0.70,
        mll_margin: float = 0.5,
        seed: int = 0,
    ) -> None:
        self.use_hvarfner_prior = bool(use_hvarfner_prior)
        self.min_sign_agree = float(min_sign_agree)
        self.mll_margin = float(mll_margin)
        self.seed = int(seed)

        self.base_gp: ExactGPModel | None = None
        self.use_grads: bool = False
        self.gated_dims: list[int] = []
        self.scales: dict[int, float] = {}
        self.noise_g: float = 0.1
        self.mll_joint: float = float("-inf")
        self.mll_null: float = float("-inf")
        self.dim: int = 0

        self._X_np: np.ndarray | None = None
        self._g_rows: np.ndarray | None = None
        self._g_dims: np.ndarray | None = None
        self._g_gidx: np.ndarray | None = None
        self._g_vals: np.ndarray | None = None
        self._ell_np: np.ndarray | None = None
        self._inv_l2: np.ndarray | None = None
        self._alpha_np: np.ndarray | None = None
        self._K_inv_np: np.ndarray | None = None
        self._fitted = False

    @property
    def lengthscales(self) -> np.ndarray:
        if self.base_gp is not None:
            return self.base_gp.lengthscales
        return np.ones(max(self.dim, 1), dtype=np.float64)

    @property
    def noise(self) -> float:
        return self.base_gp.noise if self.base_gp is not None else 1e-3

    def _build_grad_blocks(
        self,
        X: np.ndarray,
        inv_l2: np.ndarray,
        g_rows: np.ndarray,
        g_dims: np.ndarray,
        g_scales: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return unscaled (K_fg_raw, K_gg_raw) derivative matrices scaled by g_scales."""
        m = len(g_rows)
        # K_fg[r, p] = c_p * (5/3) * (1 + sr) * e * (x_{r, j_p} - x_{i_p, j_p}) * inv_l2[j_p]
        Xg = X[g_rows]
        diff_fg = X[:, None, :] - Xg[None, :, :]  # (n, m, d)
        d2_fg = np.sum((diff_fg * diff_fg) * inv_l2[None, None, :], axis=-1)
        sr_fg = _SQRT5 * np.sqrt(np.maximum(d2_fg, 0.0))
        e_fg = np.exp(-sr_fg)
        idx_p = np.arange(m)
        dx_j = diff_fg[:, idx_p, g_dims]
        K_fg = (5.0 / 3.0) * (1.0 + sr_fg) * e_fg * dx_j * inv_l2[g_dims][None, :] * g_scales[None, :]

        # K_gg[p, q] = c_p * c_q * (5/3) * e * (delta_{jl}*(1+sr)*inv_l2_j - 5*(dx_j*inv_l2_j)*(dx_l*inv_l2_l))
        diff_gg = Xg[:, None, :] - Xg[None, :, :]  # (m, m, d)
        d2_gg = np.sum((diff_gg * diff_gg) * inv_l2[None, None, :], axis=-1)
        sr_gg = _SQRT5 * np.sqrt(np.maximum(d2_gg, 0.0))
        e_gg = np.exp(-sr_gg)
        delta_jl = (g_dims[:, None] == g_dims[None, :]).astype(np.float64)
        dx_p = diff_gg[idx_p[:, None], idx_p[None, :], g_dims[:, None]] * inv_l2[g_dims][:, None]
        dx_q = diff_gg[idx_p[:, None], idx_p[None, :], g_dims[None, :]] * inv_l2[g_dims][None, :]
        K_gg = (
            (5.0 / 3.0)
            * e_gg
            * (delta_jl * (1.0 + sr_gg) * inv_l2[g_dims][:, None] - 5.0 * dx_p * dx_q)
            * (g_scales[:, None] * g_scales[None, :])
        )
        return K_fg, K_gg

    def fit(
        self,
        X: np.ndarray,
        y_warped: np.ndarray,
        telemetries: Sequence[TrialTelemetry | None],
        lr_groups: Sequence[tuple[int, str]],
        *,
        base_gp: ExactGPModel | None = None,
    ) -> "CalibratedGradGP":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_warped, dtype=np.float64).reshape(-1)
        n, d = X_arr.shape
        self.dim = d
        self.use_grads = False
        self.gated_dims = []
        self.scales = {}

        if base_gp is not None and base_gp._fitted and base_gp._eff_kernel == "matern52" and not base_gp.spherical_warp:
            self.base_gp = base_gp
        else:
            self.base_gp = ExactGPModel(
                kernel="matern52",
                use_hvarfner_prior=self.use_hvarfner_prior,
                fix_outputscale=True,
                n_restarts=2,
                max_iter=40,
                seed=self.seed,
            ).fit(X_arr, y_arr, standardize_y=False)

        self._X_np = X_arr.copy()
        self._ell_np = self.base_gp.lengthscales.copy()
        self._inv_l2 = 1.0 / (self._ell_np * self._ell_np)
        self._fitted = True

        if n < 4 or not lr_groups:
            return self

        # Gate LR groups on pairwise sign agreement using ONLY window_hypergrad_mean (fallback hypergrad_alignment_mean).
        obs_rows: list[int] = []
        obs_dims: list[int] = []
        obs_gidx: list[int] = []
        obs_vals: list[float] = []
        gated_dims: list[int] = []
        for dim_idx, g_name in lr_groups:
            w_pts: list[tuple[int, float]] = []
            h_pts: list[tuple[int, float]] = []
            for i, t in enumerate(telemetries):
                if t is None or i >= n:
                    continue
                gd = _match_group_to_diag(g_name, t.groups)
                if gd is None or gd.n_pairs < 2:
                    continue
                if gd.nonfinite_grad or gd.nonfinite_param or gd.nonfinite_update or gd.exploded:
                    continue
                wh = float(gd.window_hypergrad_mean)
                if math.isfinite(wh):
                    w_pts.append((i, float(np.clip(wh, -1.0, 1.0))))
                ha = float(gd.hypergrad_alignment_mean)
                if math.isfinite(ha):
                    h_pts.append((i, float(np.clip(ha, -1.0, 1.0))))
            pts = w_pts if (len(w_pts) >= 4 and float(np.std([v for _, v in w_pts])) >= 1e-4) else h_pts
            if len(pts) < 4 or float(np.std([v for _, v in pts])) < 1e-4:
                continue
            agree = 0
            total = 0
            for i_p, h_i in pts:
                if abs(h_i) < 0.08:
                    continue
                for k_p, _ in pts:
                    if i_p == k_p:
                        continue
                    du = float(X_arr[k_p, dim_idx] - X_arr[i_p, dim_idx])
                    dy = float(y_arr[k_p] - y_arr[i_p])
                    if abs(du) < 0.05 or abs(dy) < 1e-6:
                        continue
                    total += 1
                    if du * h_i * dy > 0.0:
                        agree += 1
            if total < 4 or (agree / float(total)) < self.min_sign_agree:
                continue
            g_idx = len(gated_dims)
            gated_dims.append(dim_idx)
            for i_p, h_i in pts:
                obs_rows.append(i_p)
                obs_dims.append(dim_idx)
                obs_gidx.append(g_idx)
                obs_vals.append(h_i)

        if not gated_dims:
            return self

        g_rows = np.asarray(obs_rows, dtype=np.int64)
        g_dims = np.asarray(obs_dims, dtype=np.int64)
        g_gidx = np.asarray(obs_gidx, dtype=np.int64)
        g_vals = np.asarray(obs_vals, dtype=np.float64)
        m = len(g_vals)
        n_g = len(gated_dims)

        # Base K_ff fixed from base_gp.
        diff = X_arr[:, None, :] - X_arr[None, :, :]
        d2_ff = np.tensordot(diff * diff, self._inv_l2, axes=([2], [0]))
        K_ff, _ = _matern_from_d2_np(d2_ff, "matern52")
        K_ff = self.base_gp.outputscale * K_ff
        K_ff.flat[:: n + 1] += self.base_gp.noise + 1e-6
        resid_f = y_arr - self.base_gp.mean_c
        y_joint = np.concatenate([resid_f, g_vals])

        # Independent-noise null MLL for fair empirical-Bayes comparison.
        sig0_2 = max(float(np.mean(g_vals * g_vals)), 1e-4)
        mll_null = self.base_gp.mll - 0.5 * (
            float(np.sum(g_vals * g_vals)) / sig0_2 + m * (math.log(sig0_2) + _LOG_2PI)
        )

        # Precompute unit-scale K_fg_1, K_gg_1 once for fast O(m^3) hyperparameter opt!
        ones = np.ones(m, dtype=np.float64)
        K_fg_1, K_gg_1 = self._build_grad_blocks(X_arr, self._inv_l2, g_rows, g_dims, ones)
        K_fg_1 = self.base_gp.outputscale * K_fg_1
        K_gg_1 = self.base_gp.outputscale * K_gg_1
        eye_nm = np.eye(n + m, dtype=np.float64)

        def _nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            log_c = theta[:n_g]
            log_ng = float(theta[n_g])
            c_g = np.exp(log_c)
            ng = math.exp(log_ng)
            sc = c_g[g_gidx]
            K_fg = K_fg_1 * sc[None, :]
            K_gg = K_gg_1 * (sc[:, None] * sc[None, :])
            K_gg.flat[:: m + 1] += ng + 1e-5
            K = np.block([[K_ff, K_fg], [K_fg.T, K_gg]])
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e10, np.zeros_like(theta)
            cf = (L, True)
            alpha = cho_solve(cf, y_joint, check_finite=False)
            nll = 0.5 * float(y_joint @ alpha) + float(np.sum(np.log(np.diag(L)))) + 0.5 * (n + m) * _LOG_2PI
            if not math.isfinite(nll):
                return 1e10, np.zeros_like(theta)
            K_inv = cho_solve(cf, eye_nm, check_finite=False)
            W = K_inv - np.outer(alpha, alpha)
            W_fg = W[:n, n:]
            W_gg = W[n:, n:]
            grad = np.zeros_like(theta)
            for gi in range(n_g):
                mask_p = g_gidx == gi
                if np.any(mask_p):
                    grad[gi] = float(np.sum(W_fg[:, mask_p] * K_fg[:, mask_p])) + float(
                        np.sum(W_gg[mask_p, :] * K_gg[mask_p, :])
                    )
            grad[n_g] = 0.5 * ng * float(np.trace(W_gg))
            # Gentle regularizer on log_c so scale stays well-conditioned.
            nll += 0.25 * float(np.sum((log_c + 1.0) ** 2))
            grad[:n_g] += 0.5 * (log_c + 1.0)
            return float(nll), grad

        bounds = [(-4.0, 2.5)] * n_g + [(math.log(1e-3), math.log(2.0))]
        x0 = np.array([-1.0] * n_g + [math.log(max(sig0_2 * 0.5, 1e-2))], dtype=np.float64)
        res = minimize(_nll_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 30})
        th = res.x if math.isfinite(res.fun) else x0
        c_opt = np.exp(th[:n_g])
        ng_opt = math.exp(float(th[n_g]))
        sc_opt = c_opt[g_gidx]
        K_fg = K_fg_1 * sc_opt[None, :]
        K_gg = K_gg_1 * (sc_opt[:, None] * sc_opt[None, :])
        K_gg.flat[:: m + 1] += ng_opt + 1e-5
        K = np.block([[K_ff, K_fg], [K_fg.T, K_gg]])
        cf, _ = _safe_cho_np(K)
        alpha = cho_solve(cf, y_joint, check_finite=False)
        log_det = float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1e-300))))
        mll_joint = -(0.5 * float(y_joint @ alpha) + log_det + 0.5 * (n + m) * _LOG_2PI)

        self.mll_joint = float(mll_joint)
        self.mll_null = float(mll_null)
        if not math.isfinite(mll_joint) or mll_joint <= mll_null + self.mll_margin:
            return self

        self._g_rows = g_rows
        self._g_dims = g_dims
        self._g_gidx = g_gidx
        self._g_vals = g_vals
        self.gated_dims = gated_dims
        self.scales = {gated_dims[i]: float(c_opt[i]) for i in range(n_g)}
        self.noise_g = float(ng_opt)
        self._alpha_np = alpha
        self._K_inv_np = cho_solve(cf, eye_nm, check_finite=False)
        self.use_grads = True
        return self

    def predict_np(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted or self.base_gp is None:
            raise RuntimeError("CalibratedGradGP must be fitted before predict_np().")
        if (
            not self.use_grads
            or self._X_np is None
            or self._inv_l2 is None
            or self._g_rows is None
            or self._g_dims is None
            or self._alpha_np is None
            or self._K_inv_np is None
        ):
            return self.base_gp.predict_np(X)
        X_q = np.asarray(X, dtype=np.float64)
        if X_q.ndim == 1:
            X_q = X_q.reshape(1, -1)
        inv_l2 = self._inv_l2
        inv_l = np.sqrt(inv_l2)
        sf2 = self.base_gp.outputscale

        Xs = X_q * inv_l
        Ts = self._X_np * inv_l
        d2_f = np.sum(Xs * Xs, axis=1, keepdims=True) + np.sum(Ts * Ts, axis=1)[None, :] - 2.0 * (Xs @ Ts.T)
        K_qf, _ = _matern_from_d2_np(d2_f, "matern52")
        K_qf = sf2 * K_qf

        Xg = self._X_np[self._g_rows]
        g_scales = np.array([self.scales[int(di)] for di in self._g_dims], dtype=np.float64)
        # Vectorized K_qg without allocating huge (nq, m, d) when nq is large: chunk rows.
        nq = X_q.shape[0]
        m = len(self._g_rows)
        K_qg = np.empty((nq, m), dtype=np.float64)
        Gs = Xg * inv_l
        Gs2 = np.sum(Gs * Gs, axis=1)[None, :]
        inv_l2_g = inv_l2[self._g_dims]
        for s0 in range(0, nq, 256):
            s1 = min(nq, s0 + 256)
            Xc = Xs[s0:s1]
            d2_g = np.sum(Xc * Xc, axis=1, keepdims=True) + Gs2 - 2.0 * (Xc @ Gs.T)
            sr_g = _SQRT5 * np.sqrt(np.maximum(d2_g, 0.0))
            e_g = np.exp(-sr_g)
            dx_g = X_q[s0:s1][:, self._g_dims] - Xg[np.arange(m), self._g_dims][None, :]
            K_qg[s0:s1] = sf2 * (5.0 / 3.0) * (1.0 + sr_g) * e_g * dx_g * inv_l2_g[None, :] * g_scales[None, :]

        K_q = np.hstack([K_qf, K_qg])
        mu = self.base_gp.mean_c + K_q @ self._alpha_np
        var = sf2 - np.sum((K_q @ self._K_inv_np) * K_q, axis=1)
        sd = np.sqrt(np.maximum(var, 1e-12))
        return mu, sd

    def predict_and_grad_np(self, x: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
        if not self._fitted or self.base_gp is None:
            raise RuntimeError("CalibratedGradGP must be fitted before predict_and_grad_np().")
        if (
            not self.use_grads
            or self._X_np is None
            or self._inv_l2 is None
            or self._g_rows is None
            or self._g_dims is None
            or self._alpha_np is None
            or self._K_inv_np is None
        ):
            return self.base_gp.predict_and_grad_np(x)
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        d = self.dim
        inv_l2 = self._inv_l2
        sf2 = self.base_gp.outputscale

        diff_f = x_arr[None, :] - self._X_np
        d2_f = np.sum((diff_f * diff_f) * inv_l2[None, :], axis=1)
        kf, dkf = _matern_from_d2_np(d2_f, "matern52")
        k_f = sf2 * kf
        J_kf = (2.0 * sf2 * dkf)[:, None] * (diff_f * inv_l2[None, :])

        Xg = self._X_np[self._g_rows]
        m = len(self._g_rows)
        g_scales = np.array([self.scales[int(di)] for di in self._g_dims], dtype=np.float64)
        idx_p = np.arange(m)
        diff_g = x_arr[None, :] - Xg
        d2_g = np.sum((diff_g * diff_g) * inv_l2[None, :], axis=1)
        sr_g = _SQRT5 * np.sqrt(np.maximum(d2_g, 0.0))
        e_g = np.exp(-sr_g)
        dx_j = diff_g[idx_p, self._g_dims]
        il2_j = inv_l2[self._g_dims]
        k_g = sf2 * (5.0 / 3.0) * (1.0 + sr_g) * e_g * dx_j * il2_j * g_scales

        # dk_g[p, r] = c_p * sf2 * (5/3) * e * (delta_{r, j_p}*(1+sr)*il2_j - 5*(dx_j*il2_j)*(diff_g[p,r]*il2_r))
        J_kg = -5.0 * (sf2 * (5.0 / 3.0) * e_g * dx_j * il2_j * g_scales)[:, None] * (diff_g * inv_l2[None, :])
        J_kg[idx_p, self._g_dims] += sf2 * (5.0 / 3.0) * (1.0 + sr_g) * e_g * il2_j * g_scales

        k = np.concatenate([k_f, k_g])
        J_k = np.vstack([J_kf, J_kg])
        mu = self.base_gp.mean_c + float(k @ self._alpha_np)
        dmu = J_k.T @ self._alpha_np
        v = self._K_inv_np @ k
        var = sf2 - float(k @ v)
        if var > 1e-12:
            sd = math.sqrt(var)
            dsd = -(J_k.T @ v) / sd
        else:
            sd = 1e-6
            dsd = np.zeros(d, dtype=np.float64)
        return mu, sd, dmu, dsd


def fit_hdiff_prior(
    X_feas: np.ndarray,
    y_warped: np.ndarray,
    telemetries_feas: Sequence[TrialTelemetry | None],
    *,
    weight: float = 1.2,
    n0: float = 6.0,
    min_corr: float = 0.54,
    use_hvarfner_prior: bool = True,
    seed: int = 0,
) -> tuple[ExactGPModel, float] | None:
    """Fit a decaying, online-correlation-gated GP over h_diff = h_late - h_early.

    Returns (gp_aux, decay) where lower predicted gp_aux means better expected outcome
    (acquisition adds -decay * mu_aux), or None if insufficient signal/correlation exists.
    """
    n = len(X_feas)
    if n < 5 or weight <= 0.0:
        return None
    raw = np.array(
        [
            float(np.mean([g.hypergrad_alignment_late - g.hypergrad_alignment_early for g in t.groups.values()]))
            if (t is not None and t.groups)
            else float("nan")
            for t in telemetries_feas
        ],
        dtype=np.float64,
    )
    finite = np.isfinite(raw)
    if int(np.sum(finite)) < 3:
        return None
    med = float(np.median(raw[finite]))
    vals = np.where(finite, raw, med)
    sd = float(np.std(vals))
    if sd < 1e-8 or not math.isfinite(sd):
        return None
    if float(np.std(y_warped)) < 1e-8:
        return None
    z = np.clip((vals - float(np.mean(vals))) / sd, -4.0, 4.0)
    r = float(spearmanr(z, y_warped).statistic)
    if not math.isfinite(r) or abs(r) <= min_corr:
        return None
    # Align sign so lower target = better expected objective (matches ExactGP minimization convention).
    signed_z = z if r > 0.0 else -z
    sd2 = float(np.std(signed_z))
    if sd2 < 1e-8:
        return None
    zs = np.clip((signed_z - float(np.mean(signed_z))) / sd2, -4.0, 4.0)
    gp_aux = ExactGPModel(
        kernel="matern32",
        use_hvarfner_prior=use_hvarfner_prior,
        fix_outputscale=True,
        n_restarts=2,
        max_iter=40,
        seed=seed + 777,
    )
    gp_aux.fit(X_feas, zs, standardize_y=False)
    decay = float(weight) / (float(n) + float(n0))
    return gp_aux, decay


def _fit_loocv_ridge(
    X: np.ndarray,
    y: np.ndarray,
    lambdas: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0, 128.0),
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Closed-form hat-matrix LOOCV Ridge regression.

    Returns (best_r2_loo, y_hat_loo, w, mu_x, sd_x, y_mu).
    """
    n, p = X.shape
    y_mu = float(np.mean(y)) if n > 0 else 0.0
    if n < 5 or p == 0:
        return (
            -1.0,
            np.full(n, y_mu, dtype=np.float64),
            np.zeros(p, dtype=np.float64),
            np.zeros(p, dtype=np.float64),
            np.ones(p, dtype=np.float64),
            y_mu,
        )
    mu_x = np.mean(X, axis=0)
    sd_raw = np.std(X, axis=0)
    active = sd_raw > 1e-8
    if not np.any(active):
        return (
            -1.0,
            np.full(n, y_mu, dtype=np.float64),
            np.zeros(p, dtype=np.float64),
            mu_x,
            np.ones(p, dtype=np.float64),
            y_mu,
        )
    sd_x = np.where(active, sd_raw, 1.0)
    Xs = np.where(active[None, :], np.clip((X - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0), 0.0)
    yc = y - y_mu
    var_y = float(np.sum(yc * yc))
    if var_y < 1e-12:
        return -1.0, np.full(n, y_mu, dtype=np.float64), np.zeros(p, dtype=np.float64), mu_x, sd_x, y_mu
    Xa = Xs[:, active]
    pa = Xa.shape[1]
    I_pa = np.eye(pa, dtype=np.float64)
    XtX = Xa.T @ Xa
    Xty = Xa.T @ yc
    best_r2 = -1e9
    best_loo = np.full(n, y_mu, dtype=np.float64)
    best_wa = np.zeros(pa, dtype=np.float64)
    for lam in lambdas:
        A = XtX + lam * I_pa
        try:
            A_inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            continue
        wa = A_inv @ Xty
        y_hat = Xa @ wa
        H_diag = np.sum((Xa @ A_inv) * Xa, axis=1)
        denom = np.maximum(1.0 - H_diag, 1e-6)
        loo_err = (yc - y_hat) / denom
        r2 = 1.0 - float(np.sum(loo_err * loo_err)) / var_y
        if math.isfinite(r2) and r2 > best_r2:
            best_r2 = r2
            best_loo = y_mu + yc - loo_err
            best_wa = wa
    w_full = np.zeros(p, dtype=np.float64)
    w_full[active] = best_wa
    return float(best_r2), best_loo, w_full, mu_x, sd_x, y_mu


def fit_telemetry_ensemble_prior(
    X_feas: np.ndarray,
    y_warped: np.ndarray,
    telemetries_feas: Sequence[TrialTelemetry | None],
    *,
    weight: float = 1.2,
    n0: float = 6.0,
    r2_min: float = 0.25,
    min_obs: int = 6,
    fallback_hdiff: bool = True,
    hdiff_min_corr: float = 0.54,
    use_hvarfner_prior: bool = True,
    seed: int = 0,
) -> tuple[ExactGPModel, float, float] | None:
    """LOOCV-Ridge ensemble prior across all telemetry features (zero in-sample leakage).

    Returns (gp_aux, decay, r2_loo) where lower predicted gp_aux means better expected outcome
    (acquisition adds -decay * mu_aux). Falls back to fit_hdiff_prior when R2_loo < r2_min.
    """
    n = len(X_feas)
    if weight <= 0.0:
        return None
    if n >= min_obs:
        f_rows: list[np.ndarray] = []
        valid_mask = np.zeros(n, dtype=bool)
        for i, t in enumerate(telemetries_feas):
            if t is not None:
                _, vec = t.feature_vector()
                f_rows.append(vec)
                valid_mask[i] = True
            else:
                f_rows.append(np.zeros(1, dtype=np.float64))
        n_valid = int(np.sum(valid_mask))
        if n_valid >= min_obs:
            p = len(f_rows[int(np.where(valid_mask)[0][0])])
            F = np.zeros((n, p), dtype=np.float64)
            for i in range(n):
                if valid_mask[i]:
                    F[i] = f_rows[i]
            if n_valid < n:
                med = np.median(F[valid_mask], axis=0)
                F[~valid_mask] = med
            r2_loo, y_hat_loo, _w, _mu, _sd, _ymu = _fit_loocv_ridge(F, y_warped)
            if math.isfinite(r2_loo) and r2_loo >= r2_min:
                sd_loo = float(np.std(y_hat_loo))
                if sd_loo > 1e-8 and math.isfinite(sd_loo):
                    z = np.clip((y_hat_loo - float(np.mean(y_hat_loo))) / sd_loo, -4.0, 4.0)
                    gp_aux = ExactGPModel(
                        kernel="matern32",
                        use_hvarfner_prior=use_hvarfner_prior,
                        fix_outputscale=True,
                        n_restarts=2,
                        max_iter=35,
                        seed=seed + 911,
                    )
                    gp_aux.fit(X_feas, z, standardize_y=False)
                    eff_w = float(weight) * min(1.0, float(r2_loo))
                    decay = eff_w / (float(n) + float(n0))
                    return gp_aux, decay, float(r2_loo)
    if fallback_hdiff:
        hd = fit_hdiff_prior(
            X_feas,
            y_warped,
            telemetries_feas,
            weight=weight,
            n0=n0,
            min_corr=hdiff_min_corr,
            use_hvarfner_prior=use_hvarfner_prior,
            seed=seed,
        )
        if hd is not None:
            return hd[0], hd[1], -1.0
    return None


class TrajectoryPredictor:
    """Online LOOCV-Ridge cross-rung final-loss drop predictor with dimensionless physics cold-start."""

    def __init__(self, min_pairs: int = 4) -> None:
        self.min_pairs = max(3, int(min_pairs))
        self.r2_loo: float = 0.0
        self._w: np.ndarray | None = None
        self._mu_x: np.ndarray | None = None
        self._sd_x: np.ndarray | None = None
        self._y_mu: float = 0.0

    def _snapshot_features(self, loss_now: float, tel: TrialTelemetry) -> np.ndarray:
        _, fvec = tel.feature_vector()
        lf = float(loss_now) if math.isfinite(loss_now) else 0.0
        return np.concatenate([[lf], fvec])

    def fit(self, pairs: Sequence[tuple[float, TrialTelemetry, float]]) -> "TrajectoryPredictor":
        """Fit on observed promoted pairs: (loss_early, tel_early, loss_later)."""
        self._w = None
        self.r2_loo = 0.0
        if len(pairs) < self.min_pairs:
            return self
        X = np.vstack([self._snapshot_features(le, te) for le, te, _ll in pairs])
        y = np.array([float(ll - le) for le, _te, ll in pairs], dtype=np.float64)
        if not np.all(np.isfinite(y)) or float(np.std(y)) < 1e-8:
            return self
        r2, _loo, w, mu_x, sd_x, y_mu = _fit_loocv_ridge(X, y)
        if math.isfinite(r2) and r2 > 0.0:
            self.r2_loo = float(r2)
            self._w = w
            self._mu_x = mu_x
            self._sd_x = sd_x
            self._y_mu = y_mu
        return self

    def cold_start_bonus(self, tel: TrialTelemetry | None) -> float:
        """Dimensionless, optimizer-agnostic physics score (higher = more promising)."""
        if tel is None:
            return 0.0
        bonus = 0.0
        if math.isfinite(tel.projected_loss) and math.isfinite(tel.loss_final):
            drop = tel.loss_final - tel.projected_loss
            scale = max(abs(tel.loss_final) * 0.1, 0.05)
            unc = tel.projected_uncertainty if math.isfinite(tel.projected_uncertainty) else 10.0
            conf = 1.0 / (1.0 + unc / max(abs(tel.projected_loss), 0.1))
            bonus += float(np.clip(drop / scale, -1.5, 2.0)) * conf * 0.75
        if tel.groups:
            h_diff = float(
                np.mean([g.hypergrad_alignment_late - g.hypergrad_alignment_early for g in tel.groups.values()])
            )
            bonus += float(np.clip(-h_diff * 0.8, -0.5, 0.5))
            pe_vals = [g.path_efficiency_mean for g in tel.groups.values() if g.path_efficiency_mean > 0.0]
            if pe_vals:
                bonus += float(np.clip((float(np.mean(pe_vals)) - 0.5) * 0.6, -0.3, 0.3))
        if math.isfinite(tel.loss_slope_late):
            bonus += float(np.clip(-tel.loss_slope_late * 0.4, -0.3, 0.4))
        return bonus

    def score_bonus(self, loss_now: float, tel: TrialTelemetry | None) -> float:
        """Return ranking bonus (higher = expected larger further loss drop / better final loss)."""
        if tel is None:
            return 0.0
        cold = self.cold_start_bonus(tel)
        if self._w is None or self._mu_x is None or self._sd_x is None or self.r2_loo <= 0.0:
            return cold
        feat = self._snapshot_features(loss_now, tel)
        xs = np.clip((feat - self._mu_x) / self._sd_x, -5.0, 5.0)
        pred_drop = self._y_mu + float(xs @ self._w)  # negative = loss expected to drop more
        scale = max(abs(loss_now) * 0.1, 0.05)
        warm = float(np.clip(-pred_drop / scale, -2.0, 2.5))
        gate = float(np.clip(self.r2_loo, 0.0, 1.0))
        return (1.0 - gate) * cold + gate * warm


class FreezeThawGP:
    """Structured multi-fidelity GP with monotone learning-curve mean, factorized spatial*tau + per-config residual kernel, and heteroscedastic anchor noise."""

    def __init__(
        self,
        total_steps: int,
        *,
        use_hvarfner_prior: bool = True,
        use_group_additive: bool = False,
        group_dims: Sequence[Sequence[int]] | None = None,
        fidelity_kernel: str = "matern32",
        max_points: int = 120,
        seed: int = 0,
    ) -> None:
        if fidelity_kernel not in ("matern32", "swersky_decay"):
            raise ValueError(f"Unknown fidelity_kernel: {fidelity_kernel}")
        self.total_steps = max(int(total_steps), 2)
        self.use_hvarfner_prior = use_hvarfner_prior
        self.use_group_additive = bool(use_group_additive)
        self._raw_group_dims: tuple[tuple[int, ...], ...] = tuple(
            tuple(sorted(set(int(i) for i in g))) for g in (group_dims or ()) if len(g) > 0
        )
        self._eff_groups: list[list[int]] = []
        self._eff_group_add: bool = False
        self.fidelity_kernel = fidelity_kernel
        self.max_points = max(20, int(max_points))
        self.seed = int(seed)
        self.warper = TargetWarper("power_auto")

        self.dim = 0
        self.b0 = 0.0
        self.b1 = 0.0  # >= 0 so higher remaining-step tau predicts higher (worse) loss
        self._ell_x = np.ones(1, dtype=np.float64)
        self._ell_tau = 0.5
        self._sw_alpha = 1.0
        self._sw_beta = 0.6
        self._ell_c = 0.4
        self._w_tau = 0.5
        self._w_add = 0.35
        self._sf2 = 1.0
        self._sc2 = 0.15
        self._noise = 1e-2
        self._X_np: np.ndarray | None = None
        self._tau_np: np.ndarray | None = None
        self._steps_np: np.ndarray | None = None
        self._yw_np: np.ndarray | None = None
        self._cid_np: np.ndarray | None = None
        self._K_inv_np: np.ndarray | None = None
        self._alpha_np: np.ndarray | None = None
        self._fitted = False

    def to_tau(self, steps: np.ndarray | float) -> np.ndarray | float:
        denom = math.log(1.0 / float(self.total_steps))
        if isinstance(steps, (int, float)):
            t = max(float(steps), 1.0)
            return float(np.clip(math.log(t / float(self.total_steps)) / denom, 0.0, 1.0))
        arr = np.maximum(np.asarray(steps, dtype=np.float64), 1.0)
        return np.clip(np.log(arr / float(self.total_steps)) / denom, 0.0, 1.0)

    @property
    def lengthscales(self) -> np.ndarray:
        return self._ell_x.copy()

    def _k_tau_pair(self, tau1: np.ndarray | float, tau2: np.ndarray | float) -> np.ndarray:
        if self.fidelity_kernel == "swersky_decay":
            s = np.maximum(
                self._sw_beta + np.asarray(tau1, dtype=np.float64) + np.asarray(tau2, dtype=np.float64), 1e-9
            )
            q = np.clip(self._sw_beta / s, 1e-12, 1.0)
            return np.power(q, self._sw_alpha)
        d2 = (np.asarray(tau1, dtype=np.float64) - np.asarray(tau2, dtype=np.float64)) ** 2
        Kt, _ = _matern_from_d2_np(d2 / (self._ell_tau * self._ell_tau), "matern32")
        return Kt

    def _kx_batch(self, Xs: np.ndarray, Ts: np.ndarray) -> np.ndarray:
        d2_x = np.sum(Xs * Xs, axis=1, keepdims=True) + np.sum(Ts * Ts, axis=1)[None, :] - 2.0 * (Xs @ Ts.T)
        Kx, _ = _matern_from_d2_np(d2_x, "matern32")
        if self._eff_group_add and self._eff_groups:
            Ka = np.zeros_like(Kx)
            for g_idx in self._eff_groups:
                Xg = Xs[:, g_idx]
                Tg = Ts[:, g_idx]
                d2_g = np.sum(Xg * Xg, axis=1, keepdims=True) + np.sum(Tg * Tg, axis=1)[None, :] - 2.0 * (Xg @ Tg.T)
                kg, _ = _matern_from_d2_np(d2_g, "matern32")
                Ka = Ka + kg
            Ka /= float(len(self._eff_groups))
            return (1.0 - self._w_add) * Kx + self._w_add * Ka
        return Kx

    def fit(
        self,
        X: np.ndarray,
        steps: np.ndarray,
        y: np.ndarray,
        config_ids: np.ndarray | None = None,
        extra_noise: np.ndarray | None = None,
    ) -> "FreezeThawGP":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        s_arr = np.asarray(steps, dtype=np.float64).reshape(-1)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        n = len(y_arr)
        d = X_arr.shape[1]
        cid_arr = (
            np.arange(n, dtype=np.int64) if config_ids is None else np.asarray(config_ids, dtype=np.int64).reshape(-1)
        )
        en_arr = (
            np.zeros(n, dtype=np.float64)
            if extra_noise is None
            else np.asarray(extra_noise, dtype=np.float64).reshape(-1)
        )

        if n > self.max_points:
            exact_idx = np.where(en_arr <= 1e-12)[0]
            anchor_idx = np.where(en_arr > 1e-12)[0]
            if len(exact_idx) >= self.max_points:
                keep = exact_idx[np.linspace(0, len(exact_idx) - 1, self.max_points).round().astype(int)]
            else:
                n_anc = self.max_points - len(exact_idx)
                pick = anchor_idx[np.linspace(0, len(anchor_idx) - 1, n_anc).round().astype(int)]
                keep = np.sort(np.concatenate([exact_idx, pick]))
            X_arr, s_arr, y_arr, cid_arr, en_arr = X_arr[keep], s_arr[keep], y_arr[keep], cid_arr[keep], en_arr[keep]
            n = len(y_arr)

        self.dim = d
        gs = [[i for i in g if 0 <= i < d] for g in self._raw_group_dims]
        gs = [g for g in gs if len(g) > 0]
        self._eff_groups = gs if (self.use_group_additive and len(gs) >= 2) else []
        self._eff_group_add = bool(self._eff_groups)

        tau = np.asarray(self.to_tau(s_arr), dtype=np.float64)
        yw = self.warper.fit_transform(y_arr)

        if n >= 2 and float(np.std(tau)) > 1e-6:
            num = 0.0
            den = 0.0
            for cid_u in np.unique(cid_arr):
                m_c = cid_arr == cid_u
                if int(np.sum(m_c)) >= 2:
                    tc = tau[m_c]
                    if float(np.ptp(tc)) > 1e-6:
                        dtc = tc - float(np.mean(tc))
                        dyc = yw[m_c] - float(np.mean(yw[m_c]))
                        num += float(np.dot(dtc, dyc))
                        den += float(np.dot(dtc, dtc))
            if den > 1e-6:
                slope = num / den
            else:
                t_mu = float(np.mean(tau))
                dt = tau - t_mu
                slope = float(np.dot(dt, yw - float(np.mean(yw)))) / max(float(np.dot(dt, dt)), 1e-8)
            self.b1 = float(np.clip(slope, 0.0, 6.0))
            self.b0 = float(np.mean(yw - self.b1 * tau))
        else:
            self.b1 = 0.0
            self.b0 = float(np.mean(yw)) if n > 0 else 0.0

        resid = yw - (self.b0 + self.b1 * tau)
        sf2 = float(np.clip(np.var(resid), 0.08, 1.0)) if n >= 2 else 1.0
        self._sf2 = sf2
        self._X_np = X_arr.copy()
        self._tau_np = tau.copy()
        self._steps_np = s_arr.copy()
        self._yw_np = yw.copy()
        self._cid_np = cid_arr.copy()

        prior_loc = _SQRT2 + 0.5 * math.log(max(d, 1)) if self.use_hvarfner_prior else math.log(0.35) + 2.25
        prior_sig = _SQRT3 if self.use_hvarfner_prior else 1.5
        inv_ps2 = 1.0 / (prior_sig * prior_sig)

        if n <= 2 or float(np.std(resid)) <= 1e-12:
            self._ell_x = np.full(d, math.exp(min(prior_loc - prior_sig * prior_sig, 1.0)), dtype=np.float64)
            self._ell_tau = 0.5
            self._sw_alpha = 1.0
            self._sw_beta = 0.6
            self._ell_c = 0.4
            self._w_tau = 0.5
            self._w_add = 0.35
            self._sc2 = max(0.1 * sf2, 1e-3)
            self._noise = 1e-2
            K = self._build_K(self._X_np, self._tau_np, self._cid_np) + np.diag(self._noise + en_arr)
            cf, _ = _safe_cho_np(K)
            self._alpha_np = cho_solve(cf, resid, check_finite=False)
            self._K_inv_np = cho_solve(cf, np.eye(n, dtype=np.float64), check_finite=False)
            self._fitted = True
            return self

        diff_x = X_arr[:, None, :] - X_arr[None, :, :]
        diff2_x = diff_x * diff_x
        diff2_tau = (tau[:, None] - tau[None, :]) ** 2
        tau_sum = tau[:, None] + tau[None, :]
        same_cid = (cid_arr[:, None] == cid_arr[None, :]).astype(np.float64)
        eye_n = np.eye(n, dtype=np.float64)
        sc2_loc = math.log(max(0.15 * sf2, 1e-3))
        wadd_prior_loc = _logit(0.35)
        inv_wadd_s2 = 1.0 / (1.2 * 1.2)
        n_groups = len(self._eff_groups)
        is_swersky = self.fidelity_kernel == "swersky_decay"

        # Parameter layout:
        # [log_ell_x (d), tau_params (1 or 2), log_ell_c, logit_w_tau, log_sc2, log_noise, optional logit_w_add]
        idx_lx = slice(0, d)
        cur = d
        if is_swersky:
            idx_la = cur
            idx_lb = cur + 1
            idx_lt = -1
            cur += 2
            tau_bounds = [(-2.5, 2.5), (-3.0, 2.5)]
        else:
            idx_la = -1
            idx_lb = -1
            idx_lt = cur
            cur += 1
            tau_bounds = [(-2.5, 2.5)]
        idx_lc = cur
        idx_wt = cur + 1
        idx_sc2 = cur + 2
        idx_ln = cur + 3
        cur += 4
        idx_wadd = cur if self._eff_group_add else -1
        if self._eff_group_add:
            cur += 1
        bounds = (
            [(-3.5, 4.0)] * d
            + tau_bounds
            + [(-2.5, 2.0), (-3.0, 3.0), (math.log(1e-4), 1.5), (math.log(1e-4), math.log(0.5))]
        )
        if self._eff_group_add:
            bounds.append((-4.0, 4.0))

        def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            lx = theta[idx_lx]
            ell_x = np.exp(lx)
            inv_lx2 = 1.0 / (ell_x * ell_x)
            lc = float(theta[idx_lc])
            inv_lc2 = math.exp(-2.0 * lc)
            wt = _sigmoid(float(theta[idx_wt]))
            sc2 = math.exp(float(theta[idx_sc2]))
            noise = math.exp(float(theta[idx_ln]))
            w_add = _sigmoid(float(theta[idx_wadd])) if idx_wadd >= 0 else 0.0

            d2_x = np.tensordot(diff2_x, inv_lx2, axes=([2], [0]))
            Kx_full, dKx_full = _matern_from_d2_np(d2_x, "matern32")
            g_comps: list[tuple[np.ndarray, np.ndarray]] = []
            if idx_wadd >= 0:
                Ka = np.zeros((n, n), dtype=np.float64)
                for g_idx in self._eff_groups:
                    g_arr = np.asarray(g_idx, dtype=int)
                    d2_g = np.tensordot(diff2_x[:, :, g_arr], inv_lx2[g_arr], axes=([2], [0]))
                    kg, dkg = _matern_from_d2_np(d2_g, "matern32")
                    Ka = Ka + kg
                    g_comps.append((g_arr, dkg))
                Ka = Ka / float(n_groups)
                Kx = (1.0 - w_add) * Kx_full + w_add * Ka
            else:
                Ka = None
                Kx = Kx_full

            if is_swersky:
                la = float(theta[idx_la])
                lb = float(theta[idx_lb])
                alpha_s = math.exp(la)
                beta_s = math.exp(lb)
                s_mat = np.maximum(beta_s + tau_sum, 1e-9)
                q_mat = np.clip(beta_s / s_mat, 1e-12, 1.0)
                Kt = np.power(q_mat, alpha_s)
                dKt_dla = alpha_s * Kt * np.log(q_mat)
                dKt_dlb = alpha_s * Kt * (1.0 - q_mat)
                lt = 0.0
                dKt = None
            else:
                lt = float(theta[idx_lt])
                inv_lt2 = math.exp(-2.0 * lt)
                Kt, dKt = _matern_from_d2_np(diff2_tau * inv_lt2, "matern32")
                la = lb = 0.0
                dKt_dla = dKt_dlb = None

            Kc, dKc = _matern_from_d2_np(diff2_tau * inv_lc2, "matern32")
            F_tau = (1.0 - wt) + wt * Kt
            K = sf2 * Kx * F_tau + sc2 * same_cid * Kc + np.diag(noise + en_arr + 1e-6)

            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e10, np.zeros_like(theta)
            cf = (L, True)
            alpha = cho_solve(cf, resid, check_finite=False)
            log_det = float(np.sum(np.log(np.diag(L))))
            nll = 0.5 * float(resid @ alpha) + log_det + 0.5 * n * _LOG_2PI

            dl_lx = (lx - prior_loc) * inv_ps2 + 1.0
            lp = 0.5 * float(np.sum(((lx - prior_loc) ** 2) * inv_ps2)) + float(np.sum(lx))
            if is_swersky:
                lp += 0.5 * (la * la) + 0.5 * ((lb + 0.5) ** 2) / 1.44
            else:
                lp += 0.5 * ((lt + 0.5) ** 2)
            lp += 0.5 * ((lc + 0.8) ** 2) + 0.25 * (float(theta[idx_wt]) ** 2)
            lp += 0.5 * ((float(theta[idx_sc2]) - sc2_loc) ** 2)
            ln_prior_loc = math.log(1e-2)
            lp += 0.5 * ((float(theta[idx_ln]) - ln_prior_loc) ** 2) / 3.24 + float(theta[idx_ln])
            if idx_wadd >= 0:
                lp += 0.5 * ((float(theta[idx_wadd]) - wadd_prior_loc) ** 2) * inv_wadd_s2
            total = nll + lp
            if not math.isfinite(total):
                return 1e10, np.zeros_like(theta)

            K_inv = cho_solve(cf, eye_n, check_finite=False)
            W = K_inv - np.outer(alpha, alpha)
            grad = np.zeros_like(theta)
            WF = W * (sf2 * F_tau)
            if idx_wadd >= 0 and Ka is not None:
                Gx_full = WF * ((1.0 - w_add) * dKx_full)
                g_lx = -np.tensordot(Gx_full, diff2_x, axes=([0, 1], [0, 1])) * inv_lx2
                inv_ng = 1.0 / float(n_groups)
                for g_arr, dkg in g_comps:
                    Gg = WF * (w_add * inv_ng * dkg)
                    g_lx[g_arr] -= np.tensordot(Gg, diff2_x[:, :, g_arr], axes=([0, 1], [0, 1])) * inv_lx2[g_arr]
                grad[idx_lx] = g_lx + dl_lx
                grad[idx_wadd] = (
                    0.5 * w_add * (1.0 - w_add) * float(np.sum(WF * (Ka - Kx_full)))
                    + (float(theta[idx_wadd]) - wadd_prior_loc) * inv_wadd_s2
                )
            else:
                Gx = WF * dKx_full
                grad[idx_lx] = -np.tensordot(Gx, diff2_x, axes=([0, 1], [0, 1])) * inv_lx2 + dl_lx

            if is_swersky and dKt_dla is not None and dKt_dlb is not None:
                WKx = W * (sf2 * Kx * wt)
                grad[idx_la] = 0.5 * float(np.sum(WKx * dKt_dla)) + la
                grad[idx_lb] = 0.5 * float(np.sum(WKx * dKt_dlb)) + (lb + 0.5) / 1.44
            elif dKt is not None:
                inv_lt2 = math.exp(-2.0 * lt)
                grad[idx_lt] = -float(np.sum(W * (sf2 * Kx * wt * dKt * (diff2_tau * inv_lt2)))) + (lt + 0.5)

            grad[idx_lc] = -float(np.sum(W * (sc2 * same_cid * dKc * (diff2_tau * inv_lc2)))) + (lc + 0.8)
            grad[idx_wt] = 0.5 * wt * (1.0 - wt) * float(np.sum(W * (sf2 * Kx * (Kt - 1.0)))) + 0.5 * float(
                theta[idx_wt]
            )
            grad[idx_sc2] = 0.5 * sc2 * float(np.sum(W * (same_cid * Kc))) + (float(theta[idx_sc2]) - sc2_loc)
            grad[idx_ln] = 0.5 * noise * float(np.trace(W)) + (float(theta[idx_ln]) - ln_prior_loc) / 3.24 + 1.0
            if not np.all(np.isfinite(grad)):
                return 1e10, np.zeros_like(theta)
            return float(total), grad

        prior_mode = float(np.clip(prior_loc - prior_sig * prior_sig, -2.5, 2.5))
        x0 = np.zeros(len(bounds), dtype=np.float64)
        x0[idx_lx] = prior_mode
        if is_swersky:
            x0[idx_la] = 0.0
            x0[idx_lb] = -0.5
        else:
            x0[idx_lt] = -0.5
        x0[idx_lc] = -0.8
        x0[idx_wt] = 0.0
        x0[idx_sc2] = float(np.clip(sc2_loc, math.log(1e-4), 1.5))
        x0[idx_ln] = math.log(1e-2)
        if idx_wadd >= 0:
            x0[idx_wadd] = wadd_prior_loc
        res = minimize(
            _obj_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 40, "ftol": 1e-8}
        )
        th = res.x if math.isfinite(res.fun) else x0
        self._ell_x = np.exp(th[idx_lx])
        if is_swersky:
            self._sw_alpha = math.exp(float(th[idx_la]))
            self._sw_beta = math.exp(float(th[idx_lb]))
        else:
            self._ell_tau = math.exp(float(th[idx_lt]))
        self._ell_c = math.exp(float(th[idx_lc]))
        self._w_tau = _sigmoid(float(th[idx_wt]))
        self._sc2 = math.exp(float(th[idx_sc2]))
        self._noise = math.exp(float(th[idx_ln]))
        self._w_add = _sigmoid(float(th[idx_wadd])) if idx_wadd >= 0 else 0.0

        K = self._build_K(self._X_np, self._tau_np, self._cid_np) + np.diag(self._noise + en_arr)
        cf, _ = _safe_cho_np(K)
        self._alpha_np = cho_solve(cf, resid, check_finite=False)
        self._K_inv_np = cho_solve(cf, eye_n, check_finite=False)
        self._fitted = True
        return self

    def _build_K(self, X: np.ndarray, tau: np.ndarray, cids: np.ndarray) -> np.ndarray:
        inv_l = 1.0 / self._ell_x
        Xs = X * inv_l
        Kx = self._kx_batch(Xs, Xs)
        Kt = self._k_tau_pair(tau[:, None], tau[None, :])
        d2_t = (tau[:, None] - tau[None, :]) ** 2
        Kc, _ = _matern_from_d2_np(d2_t / (self._ell_c * self._ell_c), "matern32")
        same = (cids[:, None] == cids[None, :]).astype(np.float64)
        return self._sf2 * Kx * ((1.0 - self._w_tau) + self._w_tau * Kt) + self._sc2 * same * Kc

    def predict_np(
        self,
        X: np.ndarray,
        steps: float | None = None,
        *,
        config_id: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if (
            not self._fitted
            or self._X_np is None
            or self._tau_np is None
            or self._cid_np is None
            or self._alpha_np is None
            or self._K_inv_np is None
        ):
            raise RuntimeError("FreezeThawGP must be fitted before predict_np().")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        target_steps = float(self.total_steps if steps is None else steps)
        tau_q = float(self.to_tau(target_steps))

        inv_l = 1.0 / self._ell_x
        Kx = self._kx_batch(X_arr * inv_l, self._X_np * inv_l)
        Kt = self._k_tau_pair(tau_q, self._tau_np)
        F_tau = (1.0 - self._w_tau) + self._w_tau * Kt
        K_xs = self._sf2 * Kx * F_tau[None, :]
        k_ss = self._sf2 * ((1.0 - self._w_tau) + self._w_tau * float(self._k_tau_pair(tau_q, tau_q)))
        if config_id is not None:
            same = (self._cid_np == int(config_id)).astype(np.float64)
            if np.any(same > 0.0):
                d2_t = (tau_q - self._tau_np) ** 2
                Kc, _ = _matern_from_d2_np(d2_t / (self._ell_c * self._ell_c), "matern32")
                K_xs = K_xs + (self._sc2 * same * Kc)[None, :]
                k_ss += self._sc2
        mean_q = self.b0 + self.b1 * tau_q
        mu = mean_q + K_xs @ self._alpha_np
        var = k_ss - np.sum((K_xs @ self._K_inv_np) * K_xs, axis=1)
        sd = np.sqrt(np.maximum(var, 1e-12))
        return mu, sd

    def predict_joint_np(
        self,
        X: np.ndarray,
        t_low: float,
        t_high: float | None = None,
        *,
        config_id: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (mu_low, sd_low, mu_high, sd_high, rho_corr) joint posterior between two fidelities."""
        if (
            not self._fitted
            or self._X_np is None
            or self._tau_np is None
            or self._cid_np is None
            or self._alpha_np is None
            or self._K_inv_np is None
        ):
            raise RuntimeError("FreezeThawGP must be fitted before predict_joint_np().")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        tau_l = float(self.to_tau(float(t_low)))
        tau_h = float(self.to_tau(float(self.total_steps if t_high is None else t_high)))

        inv_l = 1.0 / self._ell_x
        Kx = self._kx_batch(X_arr * inv_l, self._X_np * inv_l)
        Ft_l = (1.0 - self._w_tau) + self._w_tau * self._k_tau_pair(tau_l, self._tau_np)
        Ft_h = (1.0 - self._w_tau) + self._w_tau * self._k_tau_pair(tau_h, self._tau_np)
        K_l = self._sf2 * Kx * Ft_l[None, :]
        K_h = self._sf2 * Kx * Ft_h[None, :]
        k_ll = self._sf2 * ((1.0 - self._w_tau) + self._w_tau * float(self._k_tau_pair(tau_l, tau_l)))
        k_hh = self._sf2 * ((1.0 - self._w_tau) + self._w_tau * float(self._k_tau_pair(tau_h, tau_h)))
        k_lh = self._sf2 * ((1.0 - self._w_tau) + self._w_tau * float(self._k_tau_pair(tau_l, tau_h)))

        if config_id is not None:
            same = (self._cid_np == int(config_id)).astype(np.float64)
            if np.any(same > 0.0):
                Kc_l, _ = _matern_from_d2_np(((tau_l - self._tau_np) ** 2) / (self._ell_c * self._ell_c), "matern32")
                Kc_h, _ = _matern_from_d2_np(((tau_h - self._tau_np) ** 2) / (self._ell_c * self._ell_c), "matern32")
                kc_lh, _ = _matern_from_d2_np(
                    np.array(((tau_l - tau_h) ** 2) / (self._ell_c * self._ell_c)), "matern32"
                )
                K_l = K_l + (self._sc2 * same * Kc_l)[None, :]
                K_h = K_h + (self._sc2 * same * Kc_h)[None, :]
                k_ll += self._sc2
                k_hh += self._sc2
                k_lh += self._sc2 * float(kc_lh)

        mu_l = (self.b0 + self.b1 * tau_l) + K_l @ self._alpha_np
        mu_h = (self.b0 + self.b1 * tau_h) + K_h @ self._alpha_np
        Kl_inv = K_l @ self._K_inv_np
        var_l = np.maximum(k_ll - np.sum(Kl_inv * K_l, axis=1), 1e-12)
        var_h = np.maximum(k_hh - np.sum((K_h @ self._K_inv_np) * K_h, axis=1), 1e-12)
        cov_lh = k_lh - np.sum(Kl_inv * K_h, axis=1)
        sd_l = np.sqrt(var_l)
        sd_h = np.sqrt(var_h)
        rho = np.clip(cov_lh / np.maximum(sd_l * sd_h, 1e-12), -0.9999, 0.9999)
        return mu_l, sd_l, mu_h, sd_h, rho

    def predict_and_grad_np(
        self,
        x: np.ndarray,
        steps: float | None = None,
        *,
        config_id: int | None = None,
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        if (
            not self._fitted
            or self._X_np is None
            or self._tau_np is None
            or self._cid_np is None
            or self._alpha_np is None
            or self._K_inv_np is None
        ):
            raise RuntimeError("FreezeThawGP must be fitted before predict_and_grad_np().")
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        target_steps = float(self.total_steps if steps is None else steps)
        tau_q = float(self.to_tau(target_steps))

        diff = x_arr[None, :] - self._X_np
        inv_l2 = 1.0 / (self._ell_x * self._ell_x)
        d2_x = np.sum((diff * diff) * inv_l2[None, :], axis=1)
        Kx_full, dKx_full = _matern_from_d2_np(d2_x, "matern32")
        Kt = self._k_tau_pair(tau_q, self._tau_np)
        F_tau = (1.0 - self._w_tau) + self._w_tau * Kt
        if self._eff_group_add and self._eff_groups:
            wa = self._w_add
            inv_ng = 1.0 / float(len(self._eff_groups))
            Kx = (1.0 - wa) * Kx_full
            J_kx = (2.0 * (1.0 - wa) * dKx_full)[:, None] * (diff * inv_l2[None, :])
            for g_idx in self._eff_groups:
                diff_g = diff[:, g_idx]
                il2_g = inv_l2[g_idx]
                d2_g = np.sum((diff_g * diff_g) * il2_g[None, :], axis=1)
                kg, dkg = _matern_from_d2_np(d2_g, "matern32")
                Kx = Kx + (wa * inv_ng) * kg
                J_kx[:, g_idx] += (2.0 * wa * inv_ng * dkg)[:, None] * (diff_g * il2_g[None, :])
            k = self._sf2 * Kx * F_tau
            J_k = (self._sf2 * F_tau)[:, None] * J_kx
        else:
            k = self._sf2 * Kx_full * F_tau
            J_k = (2.0 * self._sf2 * dKx_full * F_tau)[:, None] * (diff * inv_l2[None, :])
        k_ss = self._sf2 * ((1.0 - self._w_tau) + self._w_tau * float(self._k_tau_pair(tau_q, tau_q)))
        if config_id is not None:
            same = (self._cid_np == int(config_id)).astype(np.float64)
            if np.any(same > 0.0):
                d2_t = (tau_q - self._tau_np) ** 2
                Kc, _ = _matern_from_d2_np(d2_t / (self._ell_c * self._ell_c), "matern32")
                k = k + self._sc2 * same * Kc
                k_ss += self._sc2

        mean_q = self.b0 + self.b1 * tau_q
        mu = mean_q + float(k @ self._alpha_np)
        dmu = J_k.T @ self._alpha_np
        v = self._K_inv_np @ k
        var = k_ss - float(k @ v)
        if var > 1e-12:
            sd = math.sqrt(var)
            dsd = -(J_k.T @ v) / sd
        else:
            sd = 1e-6
            dsd = np.zeros(self.dim, dtype=np.float64)
        return mu, sd, dmu, dsd


def _canonical_group(name: str | None) -> str | None:
    """Map optimizer-specific group names to canonical architectural roles for cross-optimizer transfer."""
    if not name:
        return None
    low = name.lower().strip()
    for pfx in ("adamw_", "adam_", "muon_", "soap_", "lion_", "psgd_", "heavysoap_", "laprop_", "sgd_"):
        if low.startswith(pfx):
            low = low[len(pfx) :]
            break
    if low in ("tok_emb", "token_emb", "embed", "embed0", "embed1", "embedding"):
        return "embed"
    if low in ("lm_head", "head", "proj", "output", "classifier"):
        return "head"
    if low in ("norm", "ln", "rmsnorm", "bn", "layernorm", "batchnorm"):
        return "norm"
    if low.startswith("attn") or "qkv" in low or low in ("q", "k", "v", "self_attn"):
        return "attn"
    if low.startswith("mlp") or low.startswith("ffn") or low in ("w1", "w2", "fc"):
        return "mlp"
    if low.startswith("conv"):
        return "conv"
    return low or None


@dataclass
class PriorStudy:
    """Completed source HPO study used for RGPE / TAT-RGPE cross-model & cross-optimizer transfer."""

    names: list[str]
    X_unit: np.ndarray
    y: np.ndarray
    name: str = ""
    telemetries: list[TrialTelemetry | None] | None = None
    roles: list[str] | None = None
    groups: list[str | None] | None = None
    log_bounds: dict[str, tuple[float, float]] | None = None


class RGPETransferPrior:
    """Rank-weighted Gaussian Process Ensemble transfer prior (with optional Dual-View TAT-RGPE)."""

    def __init__(
        self,
        space: SearchSpace,
        prior_studies: Sequence[PriorStudy],
        *,
        weight: float = 1.5,
        n0: float = 6.0,
        reject_loss: float = 0.45,
        use_hvarfner_prior: bool = True,
        use_telemetry_aligned_transfer: bool = False,
        seed: int = 0,
    ) -> None:
        self.space = space
        self.weight = float(weight)
        self.n0 = float(n0)
        self.reject_loss = float(reject_loss)
        self.use_hvarfner_prior = use_hvarfner_prior
        self.use_telemetry_aligned_transfer = bool(use_telemetry_aligned_transfer)
        self.seed = int(seed)
        # Each entry: dict describing View A ("raw") or View B ("u2w")
        self._sources: list[dict[str, Any]] = []
        self.weights: list[float] = []
        self.losses: list[float] = []
        self._tgt_log_gains: dict[int, float] = {}

        cur_idx = {name: i for i, name in enumerate(space.names)}
        cur_role_canon: dict[tuple[str, str], int] = {}
        for i, p in enumerate(space.params):
            cg = _canonical_group(p.group)
            if p.role != "generic" and cg is not None:
                cur_role_canon.setdefault((p.role, cg), i)

        for k, study in enumerate(prior_studies):
            shared_cur: list[int] = []
            shared_src: list[int] = []
            used_cur: set[int] = set()
            # Pass 1: exact parameter name match
            for j, nm in enumerate(study.names):
                if nm in cur_idx and cur_idx[nm] not in used_cur:
                    ci = cur_idx[nm]
                    shared_cur.append(ci)
                    shared_src.append(j)
                    used_cur.add(ci)
            # Pass 2: semantic (role, canonical_group) match when TAT-RGPE is enabled
            if self.use_telemetry_aligned_transfer:
                s_roles = study.roles if study.roles and len(study.roles) == len(study.names) else None
                s_groups = study.groups if study.groups and len(study.groups) == len(study.names) else None
                for j, nm in enumerate(study.names):
                    if j in shared_src:
                        continue
                    if s_roles is not None and s_groups is not None:
                        rl, grp = s_roles[j], s_groups[j]
                    else:
                        from .space import infer_role_and_group

                        rl, grp = infer_role_and_group(nm)
                    cg = _canonical_group(grp)
                    if rl == "generic" or cg is None:
                        continue
                    ci = cur_role_canon.get((rl, cg))
                    if ci is not None and ci not in used_cur:
                        shared_cur.append(ci)
                        shared_src.append(j)
                        used_cur.add(ci)

            if len(shared_cur) < 2:
                continue
            X_src = np.asarray(study.X_unit, dtype=np.float64)
            y_src = np.asarray(study.y, dtype=np.float64).reshape(-1)
            fin = np.isfinite(y_src)
            if int(np.sum(fin)) < 4:
                continue
            Xs = np.clip(X_src[fin][:, shared_src], 0.0, 1.0)
            ys = TargetWarper("power_auto").fit_transform(y_src[fin])
            gp = ExactGPModel(
                kernel="matern32",
                use_hvarfner_prior=use_hvarfner_prior,
                fix_outputscale=True,
                n_restarts=2,
                max_iter=35,
                seed=seed + 500 + 31 * k,
            )
            gp.fit(Xs, ys, standardize_y=False)
            src_name = study.name or f"prior_{k}"
            self._sources.append(
                {
                    "kind": "raw",
                    "shared_cur": shared_cur,
                    "shared_src": shared_src,
                    "gp": gp,
                    "Xs": Xs,
                    "ys": ys,
                    "name": src_name,
                    "u2w_meta": None,
                }
            )

            # View B: telemetry-aligned u2w_rms view (only when both source telemetries and log_bounds exist).
            if self.use_telemetry_aligned_transfer and study.telemetries and study.log_bounds:
                u2w_meta: dict[int, tuple[float, float, float, float, float]] = {}
                # local_pos -> (log_gain_src, lo_src, span_src, lo_tgt, span_tgt)
                fin_indices = np.where(fin)[0]
                for pos, (ci, sj) in enumerate(zip(shared_cur, shared_src)):
                    spec_cur = space.params[ci]
                    nm_src = study.names[sj]
                    if spec_cur.role != "lr" or not spec_cur.log or spec_cur.is_single:
                        continue
                    if nm_src not in study.log_bounds:
                        continue
                    lo_src, hi_src = study.log_bounds[nm_src]
                    span_src = hi_src - lo_src
                    lo_tgt = spec_cur._opt_low
                    span_tgt = spec_cur._opt_high - lo_tgt
                    if span_src <= 1e-8 or span_tgt <= 1e-8:
                        continue
                    s_grp = study.groups[sj] if (study.groups and sj < len(study.groups)) else None
                    g_key = s_grp or _canonical_group(nm_src.replace("_lr", "")) or "all"
                    gains: list[float] = []
                    for fi in fin_indices:
                        ti = study.telemetries[int(fi)] if int(fi) < len(study.telemetries) else None
                        if ti is None or ti.diverged:
                            continue
                        gd = _match_group_to_diag(g_key, ti.groups)
                        if gd is None and s_grp:
                            gd = _match_group_to_diag(_canonical_group(s_grp) or g_key, ti.groups)
                        if gd is None:
                            for gn_cand, gd_cand in ti.groups.items():
                                if _canonical_group(gn_cand) == _canonical_group(g_key):
                                    gd = gd_cand
                                    break
                        if gd is not None and gd.u2w_rms_median > 1e-10 and math.isfinite(gd.u2w_rms_median):
                            log_lr_s = lo_src + float(X_src[int(fi), sj]) * span_src
                            gains.append(math.log(gd.u2w_rms_median) - log_lr_s)
                    if len(gains) >= 2:
                        u2w_meta[pos] = (float(np.median(gains)), lo_src, span_src, lo_tgt, span_tgt)
                if u2w_meta:
                    self._sources.append(
                        {
                            "kind": "u2w",
                            "shared_cur": shared_cur,
                            "shared_src": shared_src,
                            "gp": gp,
                            "Xs": Xs,
                            "ys": ys,
                            "name": f"{src_name}[u2w]",
                            "u2w_meta": u2w_meta,
                        }
                    )

        self.weights = [0.0] * len(self._sources)
        self.losses = [0.5] * len(self._sources)
        self._updated: bool = False

    @property
    def has_sources(self) -> bool:
        return bool(self._sources)

    def _update_target_log_gains(
        self,
        X_target: np.ndarray,
        telemetries_target: Sequence[TrialTelemetry | None] | None,
    ) -> None:
        if not telemetries_target:
            return
        self._tgt_log_gains = {}
        for dim_idx, g_name in self.space.lr_group_indices():
            spec = self.space.params[dim_idx]
            if not spec.log or spec.is_single:
                continue
            lo_t = spec._opt_low
            span_t = spec._opt_high - lo_t
            gains: list[float] = []
            for i, ti in enumerate(telemetries_target):
                if ti is None or ti.diverged or i >= len(X_target):
                    continue
                gd = _match_group_to_diag(g_name, ti.groups)
                if gd is not None and gd.u2w_rms_median > 1e-10 and math.isfinite(gd.u2w_rms_median):
                    log_lr_t = lo_t + float(X_target[i, dim_idx]) * span_t
                    gains.append(math.log(gd.u2w_rms_median) - log_lr_t)
            if gains:
                self._tgt_log_gains[dim_idx] = float(np.median(gains))

    def _map_target_to_src(self, X_sub: np.ndarray, src: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Map matched target coords X_sub (m, k) into source coords and return (X_mapped, jac_scale (k,))."""
        k = X_sub.shape[1]
        if src["kind"] != "u2w" or not src["u2w_meta"]:
            return X_sub, np.ones(k, dtype=np.float64)
        out = X_sub.copy()
        jac = np.ones(k, dtype=np.float64)
        shared_cur = src["shared_cur"]
        for pos, (lg_src, lo_src, span_src, lo_tgt, span_tgt) in src["u2w_meta"].items():
            ci = shared_cur[pos]
            if ci not in self._tgt_log_gains:
                continue
            lg_tgt = self._tgt_log_gains[ci]
            log_lr_t = lo_tgt + X_sub[:, pos] * span_tgt
            log_lr_s = log_lr_t + (lg_tgt - lg_src)
            u_s = (log_lr_s - lo_src) / span_src
            out[:, pos] = np.clip(u_s, 0.0, 1.0)
            jac[pos] = span_tgt / span_src
        return out, jac

    def update_weights(
        self,
        X_target: np.ndarray,
        y_target: np.ndarray,
        telemetries_target: Sequence[TrialTelemetry | None] | None = None,
    ) -> list[float]:
        """Compute exact pairwise ranking mismatch loss per source/view; zero out any with L_m >= reject_loss."""
        n_src = len(self._sources)
        if n_src == 0:
            return []
        self._updated = True
        if self.use_telemetry_aligned_transfer and telemetries_target is not None:
            self._update_target_log_gains(X_target, telemetries_target)
        fin = np.isfinite(y_target)
        Xt = X_target[fin]
        yt = y_target[fin]
        n = len(yt)
        if n < 3:
            self.losses = [0.4] * n_src
            self.weights = [0.5 / n_src] * n_src
            return list(self.weights)
        raw_scores: list[float] = []
        losses: list[float] = []
        for src in self._sources:
            if src["kind"] == "u2w":
                shared_cur = src["shared_cur"]
                has_any_gain = any(shared_cur[pos] in self._tgt_log_gains for pos in src["u2w_meta"])
                if not has_any_gain:
                    losses.append(self.reject_loss)
                    raw_scores.append(0.0)
                    continue
            Xq, _ = self._map_target_to_src(Xt[:, src["shared_cur"]], src)
            mu, _ = src["gp"].predict_np(Xq)
            bad = 0.0
            total = 0
            for i in range(n):
                for j in range(i + 1, n):
                    dy = float(yt[i] - yt[j])
                    if abs(dy) <= 1e-12:
                        continue
                    total += 1
                    dm = float(mu[i] - mu[j])
                    if dm * dy < 0.0:
                        bad += 1.0
                    elif dm == 0.0:
                        bad += 0.5
            lm = float(bad) / float(total) if total > 0 else 0.5
            losses.append(lm)
            if lm >= self.reject_loss:
                raw_scores.append(0.0)
            else:
                raw_scores.append(max(0.0, 1.0 - lm / self.reject_loss) ** 2)
        s = sum(raw_scores)
        self.losses = losses
        self.weights = [rs / s for rs in raw_scores] if s > 1e-12 else [0.0] * n_src
        return list(self.weights)

    def warm_candidates(self, n: int = 2, anchor: np.ndarray | None = None) -> np.ndarray:
        """Map top prior configs onto overlapping target dimensions (inverting u2w_rms shift for View B)."""
        if not self._sources or n <= 0:
            return np.zeros((0, self.space.dim), dtype=np.float64)
        base = self.space.center() if anchor is None else np.asarray(anchor, dtype=np.float64).copy()
        cands: list[np.ndarray] = []
        order_src = sorted(range(len(self._sources)), key=lambda idx: self.weights[idx], reverse=True)
        for s_idx in order_src:
            if self._updated and self.weights[s_idx] <= 1e-6:
                continue
            src = self._sources[s_idx]
            shared_cur = src["shared_cur"]
            Xs, ys = src["Xs"], src["ys"]
            order = np.argsort(ys)
            for idx in order[:n]:
                c = base.copy()
                u_row = Xs[int(idx)].copy()
                if src["kind"] == "u2w" and src["u2w_meta"]:
                    for pos, (lg_src, lo_src, span_src, lo_tgt, span_tgt) in src["u2w_meta"].items():
                        ci = shared_cur[pos]
                        if ci not in self._tgt_log_gains:
                            continue
                        lg_tgt = self._tgt_log_gains[ci]
                        log_lr_s = lo_src + float(u_row[pos]) * span_src
                        log_lr_t = log_lr_s - (lg_tgt - lg_src)
                        u_row[pos] = float(np.clip((log_lr_t - lo_tgt) / span_tgt, 0.0, 1.0))
                c[shared_cur] = u_row
                cands.append(np.clip(c, 0.0, 1.0))
                if len(cands) >= n:
                    return np.asarray(cands, dtype=np.float64)
        return np.asarray(cands, dtype=np.float64) if cands else np.zeros((0, self.space.dim), dtype=np.float64)

    def log_transfer_prior_np(self, X: np.ndarray, n_obs: int) -> np.ndarray:
        m = X.shape[0]
        if not self._sources or self.weight <= 0.0 or sum(self.weights) <= 1e-12:
            return np.zeros(m, dtype=np.float64)
        decay = self.weight / (float(max(n_obs, 1)) + self.n0)
        if decay <= 1e-5:
            return np.zeros(m, dtype=np.float64)
        mu_mix = np.zeros(m, dtype=np.float64)
        for src, wm in zip(self._sources, self.weights):
            if wm <= 1e-8:
                continue
            Xq, _ = self._map_target_to_src(X[:, src["shared_cur"]], src)
            mu, _ = src["gp"].predict_np(Xq)
            mu_mix += wm * mu
        return -decay * mu_mix

    def log_transfer_prior_and_grad_np(self, x: np.ndarray, n_obs: int) -> tuple[float, np.ndarray]:
        d = self.space.dim
        if not self._sources or self.weight <= 0.0 or sum(self.weights) <= 1e-12:
            return 0.0, np.zeros(d, dtype=np.float64)
        decay = self.weight / (float(max(n_obs, 1)) + self.n0)
        if decay <= 1e-5:
            return 0.0, np.zeros(d, dtype=np.float64)
        val = 0.0
        grad = np.zeros(d, dtype=np.float64)
        for src, wm in zip(self._sources, self.weights):
            if wm <= 1e-8:
                continue
            shared_cur = src["shared_cur"]
            x_sub = x[shared_cur]
            Xq, jac = self._map_target_to_src(x_sub.reshape(1, -1), src)
            xq_1d = Xq[0]
            mu, _sd, dmu, _dsd = src["gp"].predict_and_grad_np(xq_1d)
            val -= decay * wm * mu
            for k, ci in enumerate(shared_cur):
                if src["kind"] == "u2w" and src["u2w_meta"] and k in src["u2w_meta"] and ci in self._tgt_log_gains:
                    if xq_1d[k] <= 0.0 or xq_1d[k] >= 1.0:
                        continue
                grad[ci] -= decay * wm * float(dmu[k]) * float(jac[k])
        return val, grad


class TelemetrySurrogateSuite:
    """Unified stability + focused diagnostic + log(rho) curvature surrogates + direct root proposals."""

    def __init__(
        self,
        space: SearchSpace,
        *,
        use_stability_gp: bool = True,
        use_group_stability: bool = True,
        use_telemetry_prior: bool = True,
        use_curvature_prior: bool = True,
        telemetry_prior_weight: float = 2.0,
        telemetry_prior_n0: float = 4.0,
        curvature_prior_weight: float = 1.5,
        curvature_prior_n0: float = 6.0,
        curvature_prior_tau: float = 0.85,
        curvature_prior_slope_sd: float = 0.35,
        curvature_prior_min_obs: int = 2,
        prefer_window_rho_on_stochastic: bool = False,
        curvature_flat_slope_gate: bool = False,
        use_winh_root_fallback: bool = False,
        use_group_focused_dims: bool = False,
        stability_weight: float = 1.0,
        group_stability_scale: str = "sqrt",
        use_hvarfner_prior: bool = True,
        seed: int = 0,
    ) -> None:
        self.space = space
        self.lr_groups = space.lr_group_indices()
        self.use_stability_gp = use_stability_gp
        self.use_group_stability = use_group_stability
        self.use_telemetry_prior = use_telemetry_prior
        self.use_curvature_prior = use_curvature_prior
        self.telemetry_prior_weight = float(telemetry_prior_weight)
        self.telemetry_prior_n0 = float(telemetry_prior_n0)
        self.curvature_prior_weight = float(curvature_prior_weight)
        self.curvature_prior_n0 = float(curvature_prior_n0)
        self.curvature_prior_tau = float(curvature_prior_tau)
        self.curvature_prior_slope_sd = float(curvature_prior_slope_sd)
        self.curvature_prior_min_obs = int(curvature_prior_min_obs)
        self.prefer_window_rho_on_stochastic = bool(prefer_window_rho_on_stochastic)
        self.curvature_flat_slope_gate = bool(curvature_flat_slope_gate)
        self.use_winh_root_fallback = bool(use_winh_root_fallback)
        self.use_group_focused_dims = bool(use_group_focused_dims)
        self.stability_weight = float(stability_weight)
        self.group_stability_scale = group_stability_scale
        self.use_hvarfner_prior = use_hvarfner_prior
        self.seed = int(seed)

        self.global_stab_gp: ExactGPModel | None = None
        self.group_stab_gps: dict[int, ExactGPModel] = {}
        self.group_diag_gps: dict[int, ExactGPModel] = {}
        self.calibrator: TelemetryCalibrator | None = None
        self.curvature_model: LogRhoLinearModel | None = None
        self._has_any_divergence = False
        self._X: np.ndarray | None = None
        self._losses: np.ndarray | None = None
        self._telemetries: list[TrialTelemetry | None] = []

    def fit(
        self,
        X: np.ndarray,
        losses: np.ndarray,
        telemetries: Sequence[TrialTelemetry | None],
    ) -> "TelemetrySurrogateSuite":
        self._X = np.asarray(X, dtype=np.float64)
        self._losses = np.asarray(losses, dtype=np.float64).reshape(-1)
        self._telemetries = list(telemetries)
        n = len(self._X)

        self.global_stab_gp = None
        self.group_stab_gps = {}
        self.group_diag_gps = {}
        self.curvature_model = None
        if n < 2:
            return self

        margins = np.empty(n, dtype=np.float64)
        has_div = False
        for i in range(n):
            t = self._telemetries[i]
            finite = math.isfinite(float(self._losses[i]))
            if t is not None:
                margins[i] = float(t.stability_margin)
                if t.diverged or margins[i] <= 0.0:
                    has_div = True
            else:
                if finite:
                    margins[i] = 1.5
                else:
                    margins[i] = -1.5
                    has_div = True
        self._has_any_divergence = has_div

        if self.use_stability_gp and has_div:
            gp = ExactGPModel(
                kernel="matern52",
                use_hvarfner_prior=self.use_hvarfner_prior,
                fix_outputscale=True,
                noise_min=1e-3,
                noise_max=0.5,
                n_restarts=2,
                max_iter=40,
                seed=self.seed + 101,
            )
            gp.fit(self._X, margins, standardize_y=False)
            self.global_stab_gp = gp

        if self.lr_groups:
            self.calibrator = TelemetryCalibrator.estimate(self._X, self._losses, self._telemetries, self.lr_groups)
            for dim_idx, g_name in self.lr_groups:
                xs_stab, ys_stab = [], []
                xs_diag, ys_diag = [], []
                g_has_neg = False
                for i in range(n):
                    t = self._telemetries[i]
                    if t is None:
                        continue
                    gd = _match_group_to_diag(g_name, t.groups)
                    if gd is None:
                        continue
                    gm = float(gd.group_stability_margin)
                    xs_stab.append(self._X[i])
                    ys_stab.append(gm)
                    if gm <= 0.0:
                        g_has_neg = True
                    d_val = float(gd.lr_diagnostic)
                    if math.isfinite(d_val):
                        xs_diag.append(self._X[i])
                        ys_diag.append(d_val)

                fdims = self.space.group_param_indices(g_name, max_dims=4) if self.use_group_focused_dims else [dim_idx]
                use_multi = len(fdims) > 1
                g_kern = "group_focused_matern52" if use_multi else "focused_matern52"

                if self.use_group_stability and len(ys_stab) >= 2 and g_has_neg:
                    gs_gp = ExactGPModel(
                        kernel=g_kern,
                        focus_dim=dim_idx,
                        focus_dims=fdims if use_multi else None,
                        use_hvarfner_prior=self.use_hvarfner_prior,
                        fix_outputscale=True,
                        noise_min=5e-3,
                        noise_max=0.5,
                        n_restarts=1,
                        max_iter=20,
                        seed=self.seed + 200 + dim_idx,
                    )
                    gs_gp.fit(np.asarray(xs_stab), np.asarray(ys_stab), standardize_y=False)
                    self.group_stab_gps[dim_idx] = gs_gp

                if self.use_telemetry_prior and len(ys_diag) >= 2 and float(np.std(ys_diag)) > 0.05:
                    gd_gp = ExactGPModel(
                        kernel=g_kern,
                        focus_dim=dim_idx,
                        focus_dims=fdims if use_multi else None,
                        use_hvarfner_prior=self.use_hvarfner_prior,
                        fix_outputscale=False,
                        noise_min=1e-2,
                        noise_max=0.6,
                        n_restarts=1,
                        max_iter=20,
                        seed=self.seed + 300 + dim_idx,
                    )
                    gd_gp.fit(np.asarray(xs_diag), np.asarray(ys_diag), standardize_y=False)
                    self.group_diag_gps[dim_idx] = gd_gp

            if self.use_curvature_prior:
                cm = LogRhoLinearModel(
                    self.space,
                    weight=self.curvature_prior_weight,
                    n0=self.curvature_prior_n0,
                    tau_v=self.curvature_prior_tau,
                    prior_slope_sd=self.curvature_prior_slope_sd,
                    min_obs=self.curvature_prior_min_obs,
                    prefer_window_rho_on_stochastic=self.prefer_window_rho_on_stochastic,
                    flat_slope_gate=self.curvature_flat_slope_gate,
                    use_winh_root_fallback=self.use_winh_root_fallback,
                ).fit(self._X, self._telemetries)
                if cm.models or cm.winh_models:
                    self.curvature_model = cm

        return self

    def log_prob_stable_np(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if not self.use_stability_gp and not self.use_group_stability:
            return np.zeros(n, dtype=np.float64)

        total = np.zeros(n, dtype=np.float64)
        if self.use_stability_gp and self.global_stab_gp is not None:
            mu, sd = self.global_stab_gp.predict_np(X)
            total = total + log_ndtr(np.clip(mu / np.maximum(sd, 1e-6), -12.0, 12.0))

        if self.use_group_stability and self.group_stab_gps:
            g_sum = np.zeros(n, dtype=np.float64)
            for gp in self.group_stab_gps.values():
                mu, sd = gp.predict_np(X)
                g_sum = g_sum + log_ndtr(np.clip(mu / np.maximum(sd, 1e-6), -12.0, 12.0))
            if self.group_stability_scale == "sqrt":
                g_sum /= math.sqrt(float(len(self.group_stab_gps)))
            elif self.group_stability_scale == "mean":
                g_sum /= float(len(self.group_stab_gps))
            if self.global_stab_gp is not None:
                total = 0.5 * total + 0.75 * g_sum
            else:
                total = g_sum

        return self.stability_weight * total

    def log_prob_stable_and_grad_np(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        d = self.space.dim
        grad = np.zeros(d, dtype=np.float64)
        if not self.use_stability_gp and not self.use_group_stability:
            return 0.0, grad

        def _term(gp: ExactGPModel) -> tuple[float, np.ndarray]:
            mu, sd, dmu, dsd = gp.predict_and_grad_np(x)
            sd_c = max(sd, 1e-6)
            raw_u = mu / sd_c
            u = float(np.clip(raw_u, -12.0, 12.0))
            val = float(log_ndtr(u))
            if raw_u <= -12.0 or raw_u >= 12.0:
                return val, np.zeros(d, dtype=np.float64)
            log_phi = -0.5 * u * u - _LOG_SQRT_2PI
            mills = math.exp(min(log_phi - val, 40.0))
            du = (dmu - raw_u * dsd) / sd_c
            return val, mills * du

        total_v = 0.0
        total_g = np.zeros(d, dtype=np.float64)
        if self.use_stability_gp and self.global_stab_gp is not None:
            v, g = _term(self.global_stab_gp)
            total_v += v
            total_g += g

        if self.use_group_stability and self.group_stab_gps:
            gv = 0.0
            gg = np.zeros(d, dtype=np.float64)
            for gp in self.group_stab_gps.values():
                v, g = _term(gp)
                gv += v
                gg += g
            if self.group_stability_scale == "sqrt":
                scale = 1.0 / math.sqrt(float(len(self.group_stab_gps)))
            elif self.group_stability_scale == "mean":
                scale = 1.0 / float(len(self.group_stab_gps))
            else:
                scale = 1.0
            gv *= scale
            gg *= scale
            if self.global_stab_gp is not None:
                total_v = 0.5 * total_v + 0.75 * gv
                total_g = 0.5 * total_g + 0.75 * gg
            else:
                total_v = gv
                total_g = gg

        return self.stability_weight * total_v, self.stability_weight * total_g

    def log_telemetry_prior_np(self, X: np.ndarray, n_obs: int) -> np.ndarray:
        n = X.shape[0]
        out = np.zeros(n, dtype=np.float64)
        if self.use_telemetry_prior and self.group_diag_gps and self.calibrator is not None:
            decay = self.telemetry_prior_weight / (float(max(n_obs, 1)) + self.telemetry_prior_n0)
            if decay > 1e-4:
                pen = np.zeros(n, dtype=np.float64)
                for dim_idx, gp in self.group_diag_gps.items():
                    rel = self.calibrator.reliability.get(dim_idx, self.calibrator.global_reliability)
                    if rel <= 0.05:
                        continue
                    c_star = self.calibrator.target_center.get(dim_idx, 0.0)
                    tau_v = self.calibrator.target_var.get(dim_idx, 0.5)
                    mu, sd = gp.predict_np(X)
                    pen -= 0.5 * rel * ((mu - c_star) ** 2) / (sd * sd + tau_v)
                out = out + decay * pen
        if self.use_curvature_prior and self.curvature_model is not None:
            out = out + self.curvature_model.log_prior_np(X, n_obs)
        return out

    def log_telemetry_prior_and_grad_np(self, x: np.ndarray, n_obs: int) -> tuple[float, np.ndarray]:
        d = self.space.dim
        out_v = 0.0
        out_g = np.zeros(d, dtype=np.float64)
        if self.use_telemetry_prior and self.group_diag_gps and self.calibrator is not None:
            decay = self.telemetry_prior_weight / (float(max(n_obs, 1)) + self.telemetry_prior_n0)
            if decay > 1e-4:
                pen_v = 0.0
                pen_g = np.zeros(d, dtype=np.float64)
                for dim_idx, gp in self.group_diag_gps.items():
                    rel = self.calibrator.reliability.get(dim_idx, self.calibrator.global_reliability)
                    if rel <= 0.05:
                        continue
                    c_star = self.calibrator.target_center.get(dim_idx, 0.0)
                    tau_v = self.calibrator.target_var.get(dim_idx, 0.5)
                    mu, sd, dmu, dsd = gp.predict_and_grad_np(x)
                    diff = mu - c_star
                    denom = sd * sd + tau_v
                    pen_v -= 0.5 * rel * (diff * diff) / denom
                    dquad = (2.0 * diff * dmu * denom - diff * diff * 2.0 * sd * dsd) / (denom * denom)
                    pen_g -= 0.5 * rel * dquad
                out_v += decay * pen_v
                out_g = out_g + decay * pen_g
        if self.use_curvature_prior and self.curvature_model is not None:
            cv, cg = self.curvature_model.log_prior_and_grad_np(x, n_obs)
            out_v += cv
            out_g = out_g + cg
        return out_v, out_g

    def log_prob_stable(self, X_t: torch.Tensor) -> torch.Tensor:
        """Differentiable PyTorch API for log stability probability."""
        n = X_t.shape[0]
        if not self.use_stability_gp and not self.use_group_stability:
            return torch.zeros(n, dtype=X_t.dtype, device=X_t.device)
        total = torch.zeros(n, dtype=X_t.dtype, device=X_t.device)
        if self.use_stability_gp and self.global_stab_gp is not None:
            mu, sd = self.global_stab_gp.predict(X_t)
            total = total + torch.special.log_ndtr((mu / sd.clamp_min(1e-6)).clamp(-12.0, 12.0))
        if self.use_group_stability and self.group_stab_gps:
            g_sum = torch.zeros(n, dtype=X_t.dtype, device=X_t.device)
            for gp in self.group_stab_gps.values():
                mu, sd = gp.predict(X_t)
                g_sum = g_sum + torch.special.log_ndtr((mu / sd.clamp_min(1e-6)).clamp(-12.0, 12.0))
            if self.group_stability_scale == "sqrt":
                g_sum = g_sum / math.sqrt(float(len(self.group_stab_gps)))
            elif self.group_stability_scale == "mean":
                g_sum = g_sum / float(len(self.group_stab_gps))
            total = (0.5 * total + 0.75 * g_sum) if self.global_stab_gp is not None else g_sum
        return self.stability_weight * total

    def log_telemetry_prior(self, X_t: torch.Tensor, n_obs: int) -> torch.Tensor:
        """Differentiable PyTorch API for decaying reliability-gated PiBO + curvature telemetry belief."""
        n = X_t.shape[0]
        out = torch.zeros(n, dtype=X_t.dtype, device=X_t.device)
        if self.use_telemetry_prior and self.group_diag_gps and self.calibrator is not None:
            decay = self.telemetry_prior_weight / (float(max(n_obs, 1)) + self.telemetry_prior_n0)
            if decay > 1e-4:
                pen = torch.zeros(n, dtype=X_t.dtype, device=X_t.device)
                for dim_idx, gp in self.group_diag_gps.items():
                    rel = self.calibrator.reliability.get(dim_idx, self.calibrator.global_reliability)
                    if rel <= 0.05:
                        continue
                    c_star = self.calibrator.target_center.get(dim_idx, 0.0)
                    tau_v = self.calibrator.target_var.get(dim_idx, 0.5)
                    mu, sd = gp.predict(X_t)
                    pen = pen - 0.5 * rel * ((mu - c_star) ** 2) / (sd * sd + tau_v)
                out = out + decay * pen
        if self.use_curvature_prior and self.curvature_model is not None:
            out = out + self.curvature_model.log_prior(X_t, n_obs)
        return out

    def propose_diagnostic_candidates(
        self,
        x_anchor: np.ndarray,
        anchor_telemetry: TrialTelemetry | None,
        n_cands: int = 8,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Generate direct multi-group secant / diagnostic-root candidates around x_anchor."""
        if not self.lr_groups or n_cands <= 0:
            return np.zeros((0, self.space.dim), dtype=np.float64)

        rng = rng or np.random.default_rng(self.seed)
        cands: list[np.ndarray] = []
        if self.use_curvature_prior and self.curvature_model is not None:
            root_cand = self.curvature_model.root_proposal(x_anchor)
            if root_cand is not None:
                cands.append(root_cand)
        step_vec = np.zeros(self.space.dim, dtype=np.float64)
        active_dims: list[tuple[int, float]] = []

        for dim_idx, g_name in self.lr_groups:
            d_val = 0.0
            c_star = self.calibrator.target_center.get(dim_idx, 0.0) if self.calibrator is not None else 0.0
            if anchor_telemetry is not None:
                gd = _match_group_to_diag(g_name, anchor_telemetry.groups)
                if gd is not None and math.isfinite(gd.lr_diagnostic):
                    d_val = float(gd.lr_diagnostic)
            elif dim_idx in self.group_diag_gps:
                mu, _ = self.group_diag_gps[dim_idx].predict_np(x_anchor)
                d_val = float(mu[0])

            err = d_val - c_star
            if abs(err) < 0.08:
                continue

            gain = 0.11
            if self._X is not None and len(self._X) >= 2 and self._telemetries:
                slopes: list[float] = []
                for i in range(len(self._X)):
                    ti = self._telemetries[i]
                    if ti is None:
                        continue
                    gi = _match_group_to_diag(g_name, ti.groups)
                    if gi is None or not math.isfinite(gi.lr_diagnostic):
                        continue
                    for j in range(i + 1, len(self._X)):
                        tj = self._telemetries[j]
                        if tj is None:
                            continue
                        gj = _match_group_to_diag(g_name, tj.groups)
                        if gj is None or not math.isfinite(gj.lr_diagnostic):
                            continue
                        dx = float(self._X[j, dim_idx] - self._X[i, dim_idx])
                        dd = float(gj.lr_diagnostic - gi.lr_diagnostic)
                        if abs(dx) >= 0.06 and abs(dd) >= 0.1:
                            s = dd / dx
                            if s > 0.5:
                                slopes.append(s)
                if slopes:
                    gain = float(np.clip(1.0 / float(np.median(slopes)), 0.04, 0.22))

            delta = float(np.clip(-gain * err, -0.32, 0.32))
            step_vec[dim_idx] = delta
            active_dims.append((dim_idx, delta))

        if active_dims:
            for scale in (1.0, 0.6, 1.4, 0.35):
                cands.append(np.clip(x_anchor + scale * step_vec, 0.01, 0.99))
            active_dims.sort(key=lambda item: abs(item[1]), reverse=True)
            for dim_idx, delta in active_dims[:3]:
                x_one = x_anchor.copy()
                x_one[dim_idx] = float(np.clip(x_one[dim_idx] + delta, 0.01, 0.99))
                cands.append(x_one)

        if self.group_diag_gps and self.calibrator is not None and len(cands) < n_cands:
            n_pool = 128
            pool = np.clip(x_anchor + rng.normal(0.0, 0.18, size=(n_pool, self.space.dim)), 0.0, 1.0)
            score = np.zeros(n_pool, dtype=np.float64)
            for dim_idx, gp in self.group_diag_gps.items():
                c_star = self.calibrator.target_center.get(dim_idx, 0.0)
                mu, sd = gp.predict_np(pool)
                score -= ((mu - c_star) ** 2) / (sd * sd + 0.25)
            if self.use_stability_gp or self.use_group_stability:
                score += 0.8 * self.log_prob_stable_np(pool)
            cands.append(pool[int(np.argmax(score))])

        if not cands:
            return np.zeros((0, self.space.dim), dtype=np.float64)
        return np.asarray(cands[:n_cands], dtype=np.float64)
