"""Fast pure-NumPy/SciPy float64 Exact GP surrogates (with PyTorch autograd API), focused 2-LS kernels, and Telemetry suite."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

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


class ExactGPModel:
    """Pure-NumPy/SciPy float64 Exact GP with analytical MLL gradients, K_inv caching, and PyTorch autograd predict()."""

    def __init__(
        self,
        *,
        kernel: str = "matern52",
        focus_dim: int | None = None,
        use_hvarfner_prior: bool = True,
        fix_outputscale: bool = True,
        prior_loc_offset: np.ndarray | None = None,
        noise_min: float = 1e-6,
        noise_max: float = 0.5,
        n_restarts: int = 3,
        max_iter: int = 80,
        seed: int = 0,
    ) -> None:
        if kernel not in ("matern52", "matern32", "iso_matern52", "matern52_linear", "focused_matern52"):
            raise ValueError(f"Unknown kernel: {kernel}")
        if kernel == "focused_matern52" and focus_dim is None:
            raise ValueError("focused_matern52 requires focus_dim.")
        self.kernel = kernel
        self.focus_dim = focus_dim
        self.use_hvarfner_prior = use_hvarfner_prior
        self.fix_outputscale = fix_outputscale
        self.prior_loc_offset = prior_loc_offset
        self.noise_min = float(noise_min)
        self.noise_max = float(noise_max)
        self.n_restarts = int(n_restarts)
        self.max_iter = int(max_iter)
        self.seed = int(seed)

        self._X_np: np.ndarray | None = None
        self._y_np: np.ndarray | None = None
        self._diff2_np: np.ndarray | None = None
        self._other_mask: np.ndarray | None = None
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
        self.mean_c: float = 0.0
        self.ell: torch.Tensor | None = None
        self.outputscale: float = 1.0
        self.noise: float = 1e-3
        self.mix_alpha: float = 1.0
        self._K_inv_t: torch.Tensor | None = None
        self._alpha_t: torch.Tensor | None = None
        self._fitted = False

    def _n_ell(self, dim: int) -> int:
        if self.kernel == "iso_matern52":
            return 1
        if self.kernel == "focused_matern52":
            return 2 if dim > 1 else 1
        return dim

    def _effective_ell_prior_np(self, dim: int) -> tuple[np.ndarray, float]:
        n_ell = self._n_ell(dim)
        if self.kernel == "focused_matern52":
            # LogNormalPrior on ell has mode exp(loc - sigma^2); self ~0.35, other ~1.1*sqrt(max(D-1,1)/6).
            if n_ell == 2:
                loc = np.array([math.log(0.35) + 3.0, _SQRT2 + 0.5 * math.log(max(dim - 1, 1)) + 0.8], dtype=np.float64)
            else:
                loc = np.array([math.log(0.35) + 3.0], dtype=np.float64)
            return loc, _SQRT3
        if self.use_hvarfner_prior:
            base_loc = _SQRT2 + 0.5 * math.log(max(dim, 1))
            sigma = _SQRT3
        else:
            # Dimension-agnostic broad prior with mode ~0.35 under LogNormal Jacobian.
            sigma = 1.5
            base_loc = math.log(0.35) + sigma * sigma
        loc = np.full(n_ell, base_loc, dtype=np.float64)
        if self.prior_loc_offset is not None and n_ell == dim:
            loc = loc + np.asarray(self.prior_loc_offset, dtype=np.float64)
        return loc, sigma

    def _expand_ell(self, ell: np.ndarray) -> np.ndarray:
        if self.kernel == "iso_matern52":
            return np.full(self.dim, float(ell[0]), dtype=np.float64)
        if self.kernel == "focused_matern52":
            full = np.full(self.dim, float(ell[1] if len(ell) > 1 else ell[0]), dtype=np.float64)
            assert self.focus_dim is not None
            full[self.focus_dim] = float(ell[0])
            return full
        return ell

    def fit(self, X: np.ndarray, y: np.ndarray, standardize_y: bool = False) -> "ExactGPModel":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        n, d = X_arr.shape
        self.dim = d
        self._lin_scale = max(float(d) / 12.0, 1.0)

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
        self.X_train = torch.tensor(self._X_np, dtype=torch.float64)
        self.y_train = torch.tensor(self._y_np, dtype=torch.float64)

        n_ell = self._n_ell(d)
        prior_loc, prior_sigma = self._effective_ell_prior_np(d)
        inv_ps2 = 1.0 / (prior_sigma * prior_sigma)

        # Precompute squared pairwise diffs once: (n, n, d).
        diff = X_arr[:, None, :] - X_arr[None, :, :]
        diff2 = diff * diff
        self._diff2_np = diff2
        if self.kernel == "focused_matern52":
            assert self.focus_dim is not None
            d2_self = diff2[:, :, self.focus_dim]
            mask = np.ones(d, dtype=bool)
            mask[self.focus_dim] = False
            self._other_mask = mask
            d2_other_sum = diff2[:, :, mask].sum(axis=-1) if d > 1 else None
        else:
            d2_self = None
            d2_other_sum = None
        if self.kernel == "matern52_linear":
            xc = X_arr - 0.5
            K_lin = (xc @ xc.T) / self._lin_scale
        else:
            K_lin = None
        if self.kernel == "iso_matern52":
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
            self.mix_alpha = 0.85 if self.kernel == "matern52_linear" else 1.0
            if n > 0:
                K = self._build_K_np(self._ell_np, self.outputscale, self.mix_alpha, diff2, d2_iso_sum, d2_self, d2_other_sum, K_lin)
                K.flat[:: n + 1] += self.noise
                cf, _ = _safe_cho_np(K)
                self._alpha_np = cho_solve(cf, ys - self.mean_c, check_finite=False)
                self._K_inv_np = cho_solve(cf, np.eye(n, dtype=np.float64), check_finite=False)
                self._alpha_t = torch.tensor(self._alpha_np, dtype=torch.float64)
                self._K_inv_t = torch.tensor(self._K_inv_np, dtype=torch.float64)
            self._fitted = True
            return self

        idx_ell = slice(0, n_ell)
        idx_noise = n_ell
        idx_mean = n_ell + 1
        cur = n_ell + 2
        idx_sf2: int | None = None
        idx_mix: int | None = None
        if not self.fix_outputscale:
            idx_sf2 = cur
            cur += 1
        if self.kernel == "matern52_linear":
            idx_mix = cur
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

        eye_n = np.eye(n, dtype=np.float64)
        noise_prior_loc = math.log(max(self.noise_min * 50.0, 1e-3))
        inv_ns2 = 1.0 / (1.8 * 1.8)
        m_kind = "matern32" if self.kernel == "matern32" else "matern52"

        def _neg_log_post_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            log_ell = theta[idx_ell]
            ell = np.exp(log_ell)
            inv_ell2 = 1.0 / (ell * ell)
            log_noise = float(theta[idx_noise])
            noise = math.exp(log_noise)
            mean_c = float(theta[idx_mean])
            sf2 = math.exp(float(theta[idx_sf2])) if idx_sf2 is not None else 1.0
            mix = _sigmoid(float(theta[idx_mix])) if idx_mix is not None else 1.0

            if self.kernel == "iso_matern52":
                d2 = d2_iso_sum * inv_ell2[0]  # type: ignore[operator]
            elif self.kernel == "focused_matern52":
                d2 = d2_self * inv_ell2[0]  # type: ignore[operator]
                if d2_other_sum is not None:
                    d2 = d2 + d2_other_sum * inv_ell2[1]
            else:
                d2 = np.tensordot(diff2, inv_ell2, axes=([2], [0]))

            Km, dKm = _matern_from_d2_np(d2, m_kind)
            if self.kernel == "matern52_linear":
                K_base = mix * Km + (1.0 - mix) * K_lin  # type: ignore[operator]
            else:
                K_base = Km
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

            # LogNormalPrior on ell (not log_ell): -log p(ell) = (log_ell - mu)^2/(2*sigma^2) + log_ell + const.
            # Without the +log_ell Jacobian, Hvarfner's mode shifts by exp(sigma^2) = 20.1x (10.07 instead of 0.50 at D=6)!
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

            if not math.isfinite(total):
                return 1e10, np.zeros_like(theta)

            K_inv = cho_solve(cf, eye_n, check_finite=False)
            W = K_inv - np.outer(alpha, alpha)
            G = W * (sf2 * mix * dKm)

            grad = np.zeros_like(theta)
            if self.kernel == "iso_matern52":
                grad[0] = -float(np.sum(G * d2)) + float(dl_ell[0])
            elif self.kernel == "focused_matern52":
                grad[0] = -float(np.sum(G * (d2_self * inv_ell2[0]))) + float(dl_ell[0])  # type: ignore[operator]
                if d2_other_sum is not None:
                    grad[1] = -float(np.sum(G * (d2_other_sum * inv_ell2[1]))) + float(dl_ell[1])
            else:
                # Vectorized contraction over (i, j) for all D lengthscales at once.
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
            if not np.all(np.isfinite(grad)):
                return 1e10, np.zeros_like(theta)
            return float(total), grad

        rng = np.random.default_rng(self.seed + n * 17)
        best_val = float("inf")
        best_theta: np.ndarray | None = None
        n_starts = max(1, self.n_restarts)

        prior_mode = np.clip(prior_loc - prior_sigma * prior_sigma, -2.5, 2.5)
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
                x0[idx_noise] = np.clip(math.log(1e-2) + rng.normal(0.0, 1.0), bounds[idx_noise][0], bounds[idx_noise][1])
            x0[idx_mean] = float(np.mean(ys))
            if idx_sf2 is not None:
                x0[idx_sf2] = 0.0
            if idx_mix is not None:
                x0[idx_mix] = 1.0 if r == 0 else rng.normal(0.5, 1.0)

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

        self._ell_np = np.exp(best_theta[idx_ell])
        self._ell_full_np = self._expand_ell(self._ell_np)
        self._inv_ell2_np = 1.0 / (self._ell_full_np * self._ell_full_np)
        self.noise = math.exp(float(best_theta[idx_noise]))
        self.mean_c = float(best_theta[idx_mean])
        self.outputscale = math.exp(float(best_theta[idx_sf2])) if idx_sf2 is not None else 1.0
        self.mix_alpha = _sigmoid(float(best_theta[idx_mix])) if idx_mix is not None else 1.0
        self.ell = torch.tensor(self._ell_full_np, dtype=torch.float64)

        K = self._build_K_np(self._ell_np, self.outputscale, self.mix_alpha, diff2, d2_iso_sum, d2_self, d2_other_sum, K_lin)
        K.flat[:: n + 1] += self.noise
        cf, _ = _safe_cho_np(K)
        self._alpha_np = cho_solve(cf, ys - self.mean_c, check_finite=False)
        self._K_inv_np = cho_solve(cf, eye_n, check_finite=False)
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
    ) -> np.ndarray:
        inv_ell2 = 1.0 / (ell * ell)
        if self.kernel == "iso_matern52":
            d2 = d2_iso_sum * inv_ell2[0]  # type: ignore[operator]
        elif self.kernel == "focused_matern52":
            d2 = d2_self * inv_ell2[0]  # type: ignore[operator]
            if d2_other_sum is not None:
                d2 = d2 + d2_other_sum * inv_ell2[1]
        else:
            d2 = np.tensordot(diff2, inv_ell2, axes=([2], [0]))
        m_kind = "matern32" if self.kernel == "matern32" else "matern52"
        Km, _ = _matern_from_d2_np(d2, m_kind)
        if self.kernel == "matern52_linear":
            return sf2 * (mix * Km + (1.0 - mix) * K_lin)  # type: ignore[operator]
        return sf2 * Km

    @property
    def lengthscales(self) -> np.ndarray:
        if self._ell_full_np is None:
            return np.ones(max(self.dim, 1), dtype=np.float64)
        return self._ell_full_np.copy()

    def predict_np(self, X: np.ndarray, *, include_noise: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Fast vectorized NumPy posterior (mean, std) using precomputed K_inv."""
        if not self._fitted or self._X_np is None or self._inv_ell2_np is None:
            raise RuntimeError("ExactGPModel must be fitted before predict_np().")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        m = X_arr.shape[0]
        if self._X_np.shape[0] == 0 or self._K_inv_np is None or self._alpha_np is None:
            mu = np.full(m, self.mean_c * self.y_std + self.y_mean, dtype=np.float64)
            sd = np.full(m, math.sqrt(self.outputscale) * self.y_std, dtype=np.float64)
            return mu, sd

        # Vectorized squared distance: ||x/ell||^2 + ||X/ell||^2 - 2 (x/ell^2) @ X^T (no 3D allocation!)
        inv_l2 = self._inv_ell2_np
        inv_l = np.sqrt(inv_l2)
        Xs = X_arr * inv_l
        Ts = self._X_np * inv_l
        d2 = (
            np.sum(Xs * Xs, axis=1, keepdims=True)
            + np.sum(Ts * Ts, axis=1)[None, :]
            - 2.0 * (Xs @ Ts.T)
        )
        m_kind = "matern32" if self.kernel == "matern32" else "matern52"
        Km, _ = _matern_from_d2_np(d2, m_kind)
        if self.kernel == "matern52_linear":
            xc = X_arr - 0.5
            tc = self._X_np - 0.5
            Kl = (xc @ tc.T) / self._lin_scale
            K_xs = self.outputscale * (self.mix_alpha * Km + (1.0 - self.mix_alpha) * Kl)
            k_ss = self.outputscale * (self.mix_alpha + (1.0 - self.mix_alpha) * np.sum(xc * xc, axis=1) / self._lin_scale)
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

    def predict_and_grad_np(self, x: np.ndarray, *, include_noise: bool = False) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Exact analytical single-point posterior (mu, sd, dmu_dx, dsd_dx)."""
        if not self._fitted or self._X_np is None or self._inv_ell2_np is None:
            raise RuntimeError("ExactGPModel must be fitted before predict_and_grad_np().")
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        d = self.dim
        if self._X_np.shape[0] == 0 or self._K_inv_np is None or self._alpha_np is None:
            z = np.zeros(d, dtype=np.float64)
            return self.mean_c * self.y_std + self.y_mean, math.sqrt(self.outputscale) * self.y_std, z, z

        diff = x_arr[None, :] - self._X_np  # (n, d)
        inv_l2 = self._inv_ell2_np
        d2 = np.sum((diff * diff) * inv_l2[None, :], axis=1)  # (n,)
        m_kind = "matern32" if self.kernel == "matern32" else "matern52"
        km, dkm = _matern_from_d2_np(d2, m_kind)

        sf2 = self.outputscale
        mix = self.mix_alpha
        J_k = (2.0 * sf2 * mix * dkm)[:, None] * (diff * inv_l2[None, :])  # (n, d)
        if self.kernel == "matern52_linear":
            xc = x_arr - 0.5
            tc = self._X_np - 0.5
            kl = (tc @ xc) / self._lin_scale
            k = sf2 * (mix * km + (1.0 - mix) * kl)
            k_ss = sf2 * (mix + (1.0 - mix) * float(np.dot(xc, xc)) / self._lin_scale)
            J_k = J_k + (sf2 * (1.0 - mix) / self._lin_scale) * tc
            dk_ss = (2.0 * sf2 * (1.0 - mix) / self._lin_scale) * xc
        else:
            k = sf2 * km
            k_ss = sf2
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

        if self.y_std != 1.0 or self.y_mean != 0.0:
            mu = mu * self.y_std + self.y_mean
            sd = sd * self.y_std
            dmu = dmu * self.y_std
            dsd = dsd * self.y_std
        return mu, sd, dmu, dsd

    def _cov_torch(self, X1: torch.Tensor, X2: torch.Tensor, ell: torch.Tensor) -> torch.Tensor:
        if self.kernel == "matern32":
            k = _matern_kernel_torch(X1, X2, ell, "matern32")
        elif self.kernel == "matern52_linear":
            km = _matern_kernel_torch(X1, X2, ell, "matern52")
            kl = _linear_kernel_torch(X1, X2, self.dim)
            k = self.mix_alpha * km + (1.0 - self.mix_alpha) * kl
        else:
            k = _matern_kernel_torch(X1, X2, ell, "matern52")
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
            sd = torch.full((X_t.shape[0],), math.sqrt(self.outputscale) * self.y_std, dtype=X_t.dtype, device=X_t.device)
            return mu, sd

        K_xs = self._cov_torch(X_t, self.X_train, self.ell)
        mu = self.mean_c + K_xs @ self._alpha_t
        k_ss: float | torch.Tensor = self.outputscale
        if self.kernel == "matern52_linear":
            k_lin_diag = ((X_t - 0.5).square().sum(dim=-1)) / self._lin_scale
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

    def predict_and_grad_np(self, x: np.ndarray, steps: float | None = None) -> tuple[float, float, np.ndarray, np.ndarray]:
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
                if gd is not None and not (gd.nonfinite_grad or gd.nonfinite_param or gd.nonfinite_update or gd.exploded):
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
        return cls(reliability=reliability, target_center=target_center, target_var=target_var, global_reliability=g_rel)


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
    ) -> None:
        self.space = space
        self.lr_groups = space.lr_group_indices()
        self.weight = float(weight)
        self.n0 = float(n0)
        self.tau_v = float(tau_v)
        self.prior_slope_sd = float(prior_slope_sd)
        self.min_obs = max(1, int(min_obs))
        # dim_idx -> (a, b, var_a, var_b, z_mean, sigma2_resid, ln_span)
        self.models: dict[int, tuple[float, float, float, float, float, float, float]] = {}

    def fit(self, X: np.ndarray, telemetries: Sequence[TrialTelemetry | None]) -> "LogRhoLinearModel":
        self.models = {}
        if not self.lr_groups or len(X) == 0:
            return self
        noise_var = 0.25
        inv_sa2 = 1.0 / max(self.prior_slope_sd * self.prior_slope_sd, 1e-6)
        a_lo = 0.08 if self.prior_slope_sd > 0.5 else 0.2
        for dim_idx, g_name in self.lr_groups:
            spec = self.space.params[dim_idx]
            if not spec.log or spec.is_single:
                continue
            ln_span = math.log(spec.high / spec.low)
            us: list[float] = []
            ys: list[float] = []
            for i, t in enumerate(telemetries):
                if t is None or i >= len(X):
                    continue
                gd = _match_group_to_diag(g_name, t.groups)
                if gd is None or gd.n_pairs < 2:
                    continue
                if gd.nonfinite_grad or gd.nonfinite_param or gd.nonfinite_update or gd.exploded:
                    continue
                rho = float(gd.overshoot_ratio_median)
                if math.isfinite(rho) and rho > 1e-6:
                    us.append(float(X[i, dim_idx]))
                    ys.append(float(np.clip(math.log(rho), -14.0, 6.0)))
            if len(ys) < self.min_obs:
                continue
            z = np.asarray(us, dtype=np.float64) * ln_span
            y = np.asarray(ys, dtype=np.float64)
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
        if not self.models or self.weight <= 0.0:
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
        return decay * pen

    def log_prior_and_grad_np(self, x: np.ndarray, n_obs: int) -> tuple[float, np.ndarray]:
        d = self.space.dim
        if not self.models or self.weight <= 0.0:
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
        return decay * pv, decay * pg

    def log_prior(self, X_t: torch.Tensor, n_obs: int) -> torch.Tensor:
        n = X_t.shape[0]
        if not self.models or self.weight <= 0.0:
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
        return decay * pen

    def root_proposal(self, x_anchor: np.ndarray) -> np.ndarray | None:
        if not self.models:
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
        return cand if moved else None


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


class TelemetrySurrogateSuite:
    """Unified stability + focused 2-LS diagnostic + log(rho) curvature surrogates + direct root proposals."""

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

                # Fast 2-lengthscale focused_matern52 kernel: sharper at small N and ~10x faster than D-dim ARD.
                if self.use_group_stability and len(ys_stab) >= 2 and g_has_neg:
                    gs_gp = ExactGPModel(
                        kernel="focused_matern52",
                        focus_dim=dim_idx,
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
                        kernel="focused_matern52",
                        focus_dim=dim_idx,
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
                ).fit(self._X, self._telemetries)
                if cm.models:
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
