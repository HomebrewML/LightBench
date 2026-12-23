"""Comprehensive external-SOTA & PrismBO v5 benchmark, ablation, and transfer harness.

Strictly enforces Dev vs Held-Out separation:
  - Phases 1-3 use ONLY Dev tasks (--mode probe_v5 | ablate_fixed | ablate_mf | ablate_transfer).
  - The 7 Held-Out tasks (ho_*) are defined here but refuse to execute unless --allow-heldout is passed.

Always run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
Uses multiprocessing spawn context for worker pools to avoid fork+BLAS spinlocks.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np  # noqa: E402
import optuna  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.linalg import cho_solve  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402
from torch.quasirandom import SobolEngine  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import heavyball  # noqa: E402

from lightbench import (  # noqa: E402
    ill_conditioned,
    layer_wise_scale,
    rastrigin,
    rosenbrock,
    xor_sequence_rnn,
)
from lightbench.hpo import (  # noqa: E402
    FreezeThawRunner,
    GroupDiagnostics,
    ParamSpec,
    PriorStudy,
    PrismBO,
    PrismBOConfig,
    SearchSpace,
    TelemetryTracker,
    TrialTelemetry,
)
from lightbench.hpo.acquisition import (  # noqa: E402
    TrustRegionState,
    log_ei_min_and_grad_np,
    log_ei_min_np,
    optimize_acquisition,
)
from lightbench.hpo.surrogate import TargetWarper, _matern_from_d2_np, _safe_cho_np  # noqa: E402
from scripts.hpo_benchmark import (  # noqa: E402
    MiniNanoGPT,
    TaskSpec,
    _active_embed16,
    _eval_lightbench_cpu,
    _hartmann6,
    _make_lb_space,
    _make_nanogpt_muon_space,
    _rosenbrock8,
    _run_nanogpt_chunk,
    _run_optuna,
    _run_sobol,
    _wrap_nanogpt,
)
from scripts.hpo_highd_bench import (  # noqa: E402
    MultiOptEngine,
    _get_template,
    _wsd_multiplier,
    eos_multiopt_16d_eval,
    make_eos_multiopt_16d_space,
    make_speedrun_adamw_sibling_12d_space,
    make_speedrun_hybrid_12d_space,
    make_speedrun_triple_opt_14d_space,
    run_speedrun_chunk,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Helpers: Metrics, PrismBOConfig filtering, Statistics
# ---------------------------------------------------------------------------


def make_prism_cfg(**kwargs: Any) -> PrismBOConfig:
    """Build PrismBOConfig safely, raising loudly if an unknown key is supplied."""
    valid = set(PrismBOConfig.__dataclass_fields__.keys())
    unknown = sorted(set(kwargs.keys()) - valid)
    if unknown:
        raise TypeError(f"Unknown PrismBOConfig fields: {unknown}")
    return PrismBOConfig(**kwargs)


def _compute_sota_metrics(
    losses: list[float],
    wins: list[bool],
    target: float,
    floor: float,
    ref_worst: float,
    n_init: int,
    suggest_ms: list[float],
) -> dict[str, float]:
    arr = np.array([v if math.isfinite(v) else ref_worst * 2.0 for v in losses], dtype=np.float64)
    best_curve = np.minimum.accumulate(arr)
    eps = max(abs(target - floor) * 0.05, 1e-12)
    denom = math.log1p(max(ref_worst - floor, 1e-6) / eps)
    regret_curve = np.clip(np.log1p(np.maximum(best_curve - floor, 0.0) / eps) / max(denom, 1e-6), 0.0, 1.5)
    feas_all = np.array([math.isfinite(v) for v in losses], dtype=np.float64)
    # Cumulative Safety / Feasibility-weighted efficiency (higher is better, in [0, 1]).
    csf_vals = feas_all * np.clip(1.0 - regret_curve, 0.0, 1.0)
    n = len(best_curve)
    hit_idxs = [i + 1 for i, (v, w) in enumerate(zip(arr, wins)) if w or (v <= target)]
    post_init_feas = feas_all[n_init:] if n > n_init else feas_all
    return {
        "best_final": float(best_curve[-1]),
        "aulc": float(np.mean(regret_curve)),
        "final_regret": float(regret_curve[-1]),
        "csf": float(np.mean(csf_vals)),
        "win": 1.0 if hit_idxs else 0.0,
        "trials_to_target": float(hit_idxs[0]) if hit_idxs else float(n + 1),
        "feasible_rate": float(np.mean(post_init_feas)) if len(post_init_feas) else 0.0,
        "suggest_ms": float(np.mean(suggest_ms)) if suggest_ms else 0.0,
        "best_curve": [float(x) for x in best_curve],
    }


def _safe_wilcoxon(a: list[float], b: list[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value (returns 1.0 on ties/insufficient pairs)."""
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if len(diffs) < 2 or np.all(np.abs(diffs) < 1e-12):
        return 1.0
    try:
        res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        p = float(res.pvalue)
        return p if math.isfinite(p) else 1.0
    except ValueError:
        return 1.0


def _summarize_fixed_results(
    rows: list[dict[str, Any]],
    methods: list[str],
    tasks: list[str],
    ref_method: str | None = None,
) -> dict[str, Any]:
    by_mt: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_mt.setdefault((r["method"], r["task"]), []).append(r)

    per_task: dict[str, dict[str, dict[str, float]]] = {}
    for t in tasks:
        per_task[t] = {}
        for m in methods:
            rs = by_mt.get((m, t), [])
            if not rs:
                continue
            per_task[t][m] = {
                "aulc_mean": float(np.mean([x["aulc"] for x in rs])),
                "aulc_std": float(np.std([x["aulc"] for x in rs])),
                "final_regret_mean": float(np.mean([x["final_regret"] for x in rs])),
                "best_final_mean": float(np.mean([x["best_final"] for x in rs if math.isfinite(x["best_final"])]))
                if any(math.isfinite(x["best_final"]) for x in rs)
                else float("inf"),
                "best_final_med": float(np.median([x["best_final"] for x in rs])),
                "csf_mean": float(np.mean([x["csf"] for x in rs])),
                "feasible_rate": float(np.mean([x["feasible_rate"] for x in rs])),
                "win_rate": float(np.mean([x["win"] for x in rs])),
                "suggest_ms": float(np.mean([x["suggest_ms"] for x in rs])),
            }

    ranks_by_m: dict[str, list[float]] = {m: [] for m in methods}
    for t in tasks:
        avail = [(m, per_task[t][m]["aulc_mean"]) for m in methods if m in per_task[t]]
        avail.sort(key=lambda kv: kv[1])
        for idx, (m, val) in enumerate(avail):
            # Average tie handling
            tied = [j + 1 for j, (_, v) in enumerate(avail) if abs(v - val) <= 1e-9]
            ranks_by_m[m].append(float(np.mean(tied)))

    summary: dict[str, dict[str, float]] = {}
    for m in methods:
        ms_tasks = [per_task[t][m] for t in tasks if m in per_task[t]]
        if not ms_tasks:
            continue
        rec: dict[str, float] = {
            "aulc": float(np.mean([d["aulc_mean"] for d in ms_tasks])),
            "final_regret": float(np.mean([d["final_regret_mean"] for d in ms_tasks])),
            "csf": float(np.mean([d["csf_mean"] for d in ms_tasks])),
            "feasible_rate": float(np.mean([d["feasible_rate"] for d in ms_tasks])),
            "win_rate": float(np.mean([d["win_rate"] for d in ms_tasks])),
            "mean_rank": float(np.mean(ranks_by_m[m])) if ranks_by_m[m] else float("nan"),
            "suggest_ms": float(np.mean([d["suggest_ms"] for d in ms_tasks])),
        }
        if ref_method and ref_method in methods and m != ref_method:
            a_vec, b_vec = [], []
            for t in tasks:
                rm = {x["seed"]: x["aulc"] for x in by_mt.get((m, t), [])}
                rr = {x["seed"]: x["aulc"] for x in by_mt.get((ref_method, t), [])}
                for sd in sorted(set(rm) & set(rr)):
                    a_vec.append(rm[sd])
                    b_vec.append(rr[sd])
            rec["wilcoxon_p_vs_ref"] = _safe_wilcoxon(a_vec, b_vec)
        summary[m] = rec

    return {"summary": summary, "per_task": per_task}


# ---------------------------------------------------------------------------
# External SOTA Fixed-Budget Baselines
# ---------------------------------------------------------------------------


def run_botorch_dsp(task: TaskSpec, seed: int) -> dict[str, Any]:
    """BoTorch 0.18.1 SingleTaskGP + Hvarfner DSP + analytic LogExpectedImprovement."""
    from botorch.acquisition.analytic import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.priors import LogNormalPrior

    d = task.space.dim
    n_init = max(3, min(d + 1, 6))
    sobol = SobolEngine(d, scramble=True, seed=seed + 100)
    mu0 = math.sqrt(2.0) + 0.5 * math.log(max(d, 1))
    sig0 = math.sqrt(3.0)
    bounds = torch.stack([torch.zeros(d, dtype=torch.float64), torch.ones(d, dtype=torch.float64)])
    torch.manual_seed(seed + 100)

    X_all: list[np.ndarray] = []
    losses: list[float] = []
    wins: list[bool] = []
    sms: list[float] = []

    for i in range(task.n_trials):
        t0 = time.perf_counter()
        fin_idx = [k for k, v in enumerate(losses) if math.isfinite(v)]
        if i < n_init or len(fin_idx) < 3:
            u = sobol.draw(1).numpy().reshape(-1).astype(np.float64)
        else:
            try:
                Xf = torch.tensor(np.asarray([X_all[k] for k in fin_idx], dtype=np.float64), dtype=torch.float64)
                yf_raw = np.asarray([losses[k] for k in fin_idx], dtype=np.float64)
                yw = TargetWarper("power_auto").fit_transform(yf_raw)
                # BoTorch maximizes; negate warped minimization target.
                Yf = torch.tensor(-yw.reshape(-1, 1), dtype=torch.float64)
                covar = ScaleKernel(
                    MaternKernel(
                        nu=2.5,
                        ard_num_dims=d,
                        lengthscale_prior=LogNormalPrior(mu0, sig0),
                    )
                )
                gp = SingleTaskGP(Xf, Yf, covar_module=covar, outcome_transform=Standardize(m=1))
                mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
                fit_gpytorch_mll(mll)
                acqf = LogExpectedImprovement(model=gp, best_f=float(Yf.max().item()))
                cand, _ = optimize_acqf(
                    acqf,
                    bounds=bounds,
                    q=1,
                    num_restarts=8,
                    raw_samples=256,
                    options={"maxiter": 60},
                )
                u = np.clip(cand.detach().numpy().reshape(-1).astype(np.float64), 0.0, 1.0)
            except Exception:
                u = sobol.draw(1).numpy().reshape(-1).astype(np.float64)
        sms.append((time.perf_counter() - t0) * 1000.0)
        p = task.space.from_unit(u)
        v, _tel, w = task.eval_fn(p, False)
        X_all.append(u)
        losses.append(v)
        wins.append(w)

    return _compute_sota_metrics(losses, wins, task.target, task.floor, task.ref_worst, n_init, sms)


def run_smac_hpo(task: TaskSpec, seed: int) -> dict[str, Any]:
    """SMAC3 2.4.1 HyperparameterOptimizationFacade over unit hypercube [0, 1]^D."""
    from ConfigSpace import ConfigurationSpace, Float
    from smac import HyperparameterOptimizationFacade, Scenario

    d = task.space.dim
    n_init = max(3, min(d + 1, 6))
    cs = ConfigurationSpace(seed=seed + 100)
    cs.add([Float(f"u{i}", (0.0, 1.0)) for i in range(d)])

    losses: list[float] = []
    wins: list[bool] = []
    eval_time = 0.0
    t_start = time.perf_counter()

    def _obj(cfg: Any, seed: int = 0) -> float:
        nonlocal eval_time
        _ = seed
        u = np.array([float(cfg[f"u{i}"]) for i in range(d)], dtype=np.float64)
        p = task.space.from_unit(u)
        te = time.perf_counter()
        v, _tel, w = task.eval_fn(p, False)
        eval_time += time.perf_counter() - te
        losses.append(v)
        wins.append(w)
        return float(v) if math.isfinite(v) else float(task.ref_worst * 5.0)

    with tempfile.TemporaryDirectory() as tmp:
        sc = Scenario(cs, deterministic=True, n_trials=task.n_trials, output_directory=tmp, seed=seed + 100)
        smac = HyperparameterOptimizationFacade(
            sc,
            _obj,
            initial_design=HyperparameterOptimizationFacade.get_initial_design(sc, n_configs=n_init),
            overwrite=True,
            logging_level=50,
        )
        smac.optimize()

    total_ms = max(0.0, (time.perf_counter() - t_start - eval_time) * 1000.0)
    sms = [total_ms / max(len(losses), 1)] * max(len(losses), 1)
    return _compute_sota_metrics(losses, wins, task.target, task.floor, task.ref_worst, n_init, sms)


def _fit_msr_gp(
    X: np.ndarray, y: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Papenmeier et al. (ICML 2025) MSR: ARD Matérn-5/2 MLE initialized at 0.1*sqrt(D), weak prior."""
    n, d = X.shape
    diff = X[:, None, :] - X[None, :, :]
    diff2 = diff * diff
    eye_n = np.eye(n, dtype=np.float64)
    init_log_ell = math.log(0.1 * math.sqrt(max(d, 1)))
    bounds = [(-4.0, 4.0)] * d + [(math.log(1e-6), math.log(0.5)), (float(y.min()) - 2.0, float(y.max()) + 2.0)]

    def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
        log_ell = theta[:d]
        inv_l2 = np.exp(-2.0 * log_ell)
        ln = float(theta[d])
        noise = math.exp(ln)
        mc = float(theta[d + 1])
        d2 = np.tensordot(diff2, inv_l2, axes=([2], [0]))
        Km, dKm = _matern_from_d2_np(d2, "matern52")
        K = Km + (noise + 1e-6) * eye_n
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(theta)
        cf = (L, True)
        resid = y - mc
        alpha = cho_solve(cf, resid, check_finite=False)
        nll = 0.5 * float(resid @ alpha) + float(np.sum(np.log(np.diag(L))))
        if not math.isfinite(nll):
            return 1e10, np.zeros_like(theta)
        K_inv = cho_solve(cf, eye_n, check_finite=False)
        W = K_inv - np.outer(alpha, alpha)
        G = W * dKm
        g = np.zeros_like(theta)
        g[:d] = -np.tensordot(G, diff2, axes=([0, 1], [0, 1])) * inv_l2
        g[d] = 0.5 * noise * float(np.trace(W))
        g[d + 1] = -float(np.sum(alpha))
        return nll, g

    rng = np.random.default_rng(seed)
    best_v, best_th = float("inf"), None
    for r in range(2):
        x0 = np.zeros(d + 2, dtype=np.float64)
        x0[:d] = init_log_ell if r == 0 else np.clip(init_log_ell + rng.normal(0.0, 0.5, size=d), -3.5, 3.5)
        x0[d] = math.log(1e-3 if r == 0 else 1e-2)
        x0[d + 1] = float(np.mean(y))
        res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 60})
        if math.isfinite(res.fun) and res.fun < best_v:
            best_v, best_th = float(res.fun), res.x.copy()
    th = best_th if best_th is not None else np.array([init_log_ell] * d + [math.log(1e-3), float(np.mean(y))])
    ell = np.exp(th[:d])
    noise = math.exp(float(th[d]))
    mc = float(th[d + 1])
    inv_l2 = 1.0 / (ell * ell)
    d2 = np.tensordot(diff2, inv_l2, axes=([2], [0]))
    Km, _ = _matern_from_d2_np(d2, "matern52")
    Km.flat[:: n + 1] += noise
    cf, _ = _safe_cho_np(Km)
    alpha = cho_solve(cf, y - mc, check_finite=False)
    K_inv = cho_solve(cf, eye_n, check_finite=False)
    return ell, alpha, K_inv, mc, X


def run_msr_2025(task: TaskSpec, seed: int) -> dict[str, Any]:
    """Papenmeier et al. (ICML 2025): MLE ARD Matérn-5/2 (init 0.1*sqrt(D)) + LogEI + RAASP."""
    d = task.space.dim
    n_init = max(3, min(d + 1, 6))
    sobol = SobolEngine(d, scramble=True, seed=seed + 100)
    tr = TrustRegionState(dim=d, length_init=0.8)
    X_all: list[np.ndarray] = []
    losses: list[float] = []
    wins: list[bool] = []
    sms: list[float] = []
    best_loss = float("inf")

    for i in range(task.n_trials):
        t0 = time.perf_counter()
        fin_idx = [k for k, v in enumerate(losses) if math.isfinite(v)]
        if i < n_init or len(fin_idx) < 3:
            u = sobol.draw(1).numpy().reshape(-1).astype(np.float64)
        else:
            Xf = np.asarray([X_all[k] for k in fin_idx], dtype=np.float64)
            yf_raw = np.asarray([losses[k] for k in fin_idx], dtype=np.float64)
            yw = TargetWarper("power_auto").fit_transform(yf_raw)
            ell, alpha, K_inv, mc, Xt = _fit_msr_gp(Xf, yw, seed + 1009 * (i + 1))
            inv_l2 = 1.0 / (ell * ell)
            inv_l = 1.0 / ell
            best_f = float(np.min(yw))
            center = Xf[int(np.argmin(yf_raw))].copy()

            def _batch(X_np: np.ndarray) -> np.ndarray:
                Xs = X_np * inv_l
                Ts = Xt * inv_l
                d2 = np.sum(Xs * Xs, axis=1, keepdims=True) + np.sum(Ts * Ts, axis=1)[None, :] - 2.0 * (Xs @ Ts.T)
                K_xs, _ = _matern_from_d2_np(d2, "matern52")
                mu = mc + K_xs @ alpha
                var = 1.0 - np.sum((K_xs @ K_inv) * K_xs, axis=1)
                return log_ei_min_np(mu, np.sqrt(np.maximum(var, 1e-12)), best_f)

            def _vg(x_np: np.ndarray) -> tuple[float, np.ndarray]:
                diff = x_np[None, :] - Xt
                d2 = np.sum((diff * diff) * inv_l2[None, :], axis=1)
                k, dk = _matern_from_d2_np(d2, "matern52")
                J_k = (2.0 * dk)[:, None] * (diff * inv_l2[None, :])
                mu = mc + float(k @ alpha)
                dmu = J_k.T @ alpha
                v = K_inv @ k
                var = 1.0 - float(k @ v)
                if var > 1e-12:
                    sd = math.sqrt(var)
                    dsd = -(J_k.T @ v) / sd
                else:
                    sd = 1e-6
                    dsd = np.zeros(d, dtype=np.float64)
                return log_ei_min_and_grad_np(mu, sd, dmu, dsd, best_f)

            u = optimize_acquisition(
                acq_batch_np=_batch,
                acq_val_and_grad_np=_vg,
                dim=d,
                X_seen=np.asarray(X_all, dtype=np.float64),
                center=center,
                lengthscales=ell,
                tr_state=tr,
                use_raasp=True,
                use_lbfgs=True,
                n_global=1024,
                n_local=1024,
                n_restarts=4,
                lbfgs_maxiter=20,
                seed=seed + 1009 * (i + 1),
            )
        sms.append((time.perf_counter() - t0) * 1000.0)
        p = task.space.from_unit(u)
        v, _tel, w = task.eval_fn(p, False)
        improved = math.isfinite(v) and v < best_loss
        if improved:
            best_loss = v
        if i >= n_init:
            tr.update(improved)
        X_all.append(u)
        losses.append(v)
        wins.append(w)

    return _compute_sota_metrics(losses, wins, task.target, task.floor, task.ref_worst, n_init, sms)


def _stereo_project_and_jac(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-stereographic projection u in [0,1]^D -> s in S^D and exact Jacobian ds/du."""
    z = 2.0 * (u - 0.5)
    r2 = float(np.dot(z, z))
    inv = 1.0 / (r2 + 1.0)
    d = len(u)
    s = np.empty(d + 1, dtype=np.float64)
    s[:d] = 2.0 * z * inv
    s[d] = (r2 - 1.0) * inv
    # ds/dz = [[2*inv*I - 4*inv^2*z z^T], [4*inv^2*z^T]]; dz/du = 2.
    J = np.zeros((d + 1, d), dtype=np.float64)
    J[:d, :] = 4.0 * inv * np.eye(d, dtype=np.float64) - 8.0 * (inv * inv) * np.outer(z, z)
    J[d, :] = 8.0 * (inv * inv) * z
    return s, J


def _stereo_project_batch(U: np.ndarray) -> np.ndarray:
    Z = 2.0 * (U - 0.5)
    r2 = np.sum(Z * Z, axis=1, keepdims=True)
    inv = 1.0 / (r2 + 1.0)
    return np.hstack([2.0 * Z * inv, (r2 - 1.0) * inv])


def run_spherical_lin_2025(task: TaskSpec, seed: int) -> dict[str, Any]:
    """Doumont et al. (2025/2026): inverse-stereographic projection onto S^D + Bayesian Linear Regression + LogEI."""
    d = task.space.dim
    n_init = max(3, min(d + 1, 6))
    sobol = SobolEngine(d, scramble=True, seed=seed + 100)
    X_all: list[np.ndarray] = []
    losses: list[float] = []
    wins: list[bool] = []
    sms: list[float] = []

    for i in range(task.n_trials):
        t0 = time.perf_counter()
        fin_idx = [k for k, v in enumerate(losses) if math.isfinite(v)]
        if i < n_init or len(fin_idx) < 3:
            u = sobol.draw(1).numpy().reshape(-1).astype(np.float64)
        else:
            Xf = np.asarray([X_all[k] for k in fin_idx], dtype=np.float64)
            yf_raw = np.asarray([losses[k] for k in fin_idx], dtype=np.float64)
            yw = TargetWarper("power_auto").fit_transform(yf_raw)
            S = _stereo_project_batch(Xf)
            Phi = np.hstack([np.ones((len(S), 1), dtype=np.float64), S])
            p_dim = Phi.shape[1]
            # Tune (alpha, beta) via exact marginal log-likelihood grid search.
            best_mll = -1e30
            best_ab = (1.0, 10.0)
            PtP = Phi.T @ Phi
            Pty = Phi.T @ yw
            for alpha_p in (0.05, 0.25, 1.0, 4.0, 16.0):
                for beta_n in (1.0, 5.0, 25.0, 100.0):
                    A = alpha_p * np.eye(p_dim, dtype=np.float64) + beta_n * PtP
                    try:
                        L = np.linalg.cholesky(A)
                    except np.linalg.LinAlgError:
                        continue
                    cf = (L, True)
                    m_w = beta_n * cho_solve(cf, Pty, check_finite=False)
                    resid = yw - Phi @ m_w
                    mll = (
                        0.5 * p_dim * math.log(alpha_p)
                        + 0.5 * len(yw) * math.log(beta_n)
                        - 0.5 * (beta_n * float(np.dot(resid, resid)) + alpha_p * float(np.dot(m_w, m_w)))
                        - float(np.sum(np.log(np.diag(L))))
                    )
                    if math.isfinite(mll) and mll > best_mll:
                        best_mll = mll
                        best_ab = (alpha_p, beta_n)
            alpha_p, beta_n = best_ab
            A = alpha_p * np.eye(p_dim, dtype=np.float64) + beta_n * PtP
            cf, _ = _safe_cho_np(A)
            m_w = beta_n * cho_solve(cf, Pty, check_finite=False)
            S_inv = cho_solve(cf, np.eye(p_dim, dtype=np.float64), check_finite=False)
            best_f = float(np.min(yw))
            center = Xf[int(np.argmin(yf_raw))].copy()

            def _batch(X_np: np.ndarray) -> np.ndarray:
                Pq = np.hstack([np.ones((len(X_np), 1), dtype=np.float64), _stereo_project_batch(X_np)])
                mu = Pq @ m_w
                var = np.sum((Pq @ S_inv) * Pq, axis=1)
                return log_ei_min_np(mu, np.sqrt(np.maximum(var, 1e-12)), best_f)

            def _vg(x_np: np.ndarray) -> tuple[float, np.ndarray]:
                s, J = _stereo_project_and_jac(x_np)
                phi = np.concatenate([[1.0], s])
                mu = float(phi @ m_w)
                dmu_ds = m_w[1:]
                v = S_inv @ phi
                var = float(phi @ v)
                if var > 1e-12:
                    sd = math.sqrt(var)
                    dsd_ds = v[1:] / sd
                else:
                    sd = 1e-6
                    dsd_ds = np.zeros(d + 1, dtype=np.float64)
                return log_ei_min_and_grad_np(mu, sd, J.T @ dmu_ds, J.T @ dsd_ds, best_f)

            u = optimize_acquisition(
                acq_batch_np=_batch,
                acq_val_and_grad_np=_vg,
                dim=d,
                X_seen=np.asarray(X_all, dtype=np.float64),
                center=center,
                lengthscales=None,
                tr_state=None,
                use_raasp=True,
                use_lbfgs=True,
                n_global=2048,
                n_local=512,
                n_restarts=4,
                lbfgs_maxiter=20,
                seed=seed + 1009 * (i + 1),
            )
        sms.append((time.perf_counter() - t0) * 1000.0)
        p = task.space.from_unit(u)
        v, _tel, w = task.eval_fn(p, False)
        X_all.append(u)
        losses.append(v)
        wins.append(w)

    return _compute_sota_metrics(losses, wins, task.target, task.floor, task.ref_worst, n_init, sms)


def run_fixed_method(
    task: TaskSpec, method: str, seed: int, prism_cfgs: dict[str, tuple[PrismBOConfig, bool]]
) -> dict[str, Any]:
    if method == "sobol":
        r = _run_sobol(task, seed)
        r["csf"] = r["feasible_rate"] * max(0.0, 1.0 - r["aulc"])
        return r
    if method in ("hebo", "tpe", "cmaes", "optuna_gp"):
        r = _run_optuna(task, seed, method)
        r["csf"] = r["feasible_rate"] * max(0.0, 1.0 - r["aulc"])
        return r
    if method == "botorch_dsp":
        return run_botorch_dsp(task, seed)
    if method == "smac_hpo":
        return run_smac_hpo(task, seed)
    if method == "msr_2025":
        return run_msr_2025(task, seed)
    if method == "spherical_lin_2025":
        return run_spherical_lin_2025(task, seed)
    if method in prism_cfgs:
        cfg, use_tel = prism_cfgs[method]
        opt = PrismBO(task.space, config=cfg, seed=seed + 100)
        losses, wins, sms = [], [], []
        for _ in range(task.n_trials):
            t0 = time.perf_counter()
            p = opt.suggest(1)[0]
            sms.append((time.perf_counter() - t0) * 1000.0)
            v, tel, w = task.eval_fn(p, use_tel)
            opt.observe(p, v, telemetry=tel if use_tel else None)
            losses.append(v)
            wins.append(w)
        n_init = cfg.n_init if cfg.n_init is not None else max(3, min(task.space.dim + 1, 6))
        return _compute_sota_metrics(losses, wins, task.target, task.floor, task.ref_worst, n_init, sms)
    raise ValueError(f"Unknown fixed method: {method}")


# ---------------------------------------------------------------------------
# External SOTA Multi-Fidelity Baselines (Strict Equal Step Budget)
# ---------------------------------------------------------------------------


def _cfg_key(u: np.ndarray) -> tuple[float, ...]:
    return tuple(round(float(x), 8) for x in u)


def run_smac_mf(
    space: SearchSpace,
    train_chunk_fn: Callable[..., tuple[float, Any, TrialTelemetry | None, bool]],
    total_steps: int,
    rungs: tuple[int, ...],
    max_step_budget: int,
    seed: int,
) -> dict[str, Any]:
    """SMAC3 MultiFidelityFacade with resumable checkpoints and exact step-budget cap."""
    from ConfigSpace import ConfigurationSpace, Float
    from smac import MultiFidelityFacade, Scenario

    d = space.dim
    cs = ConfigurationSpace(seed=seed + 100)
    cs.add([Float(f"u{i}", (0.0, 1.0)) for i in range(d)])
    ckpt_cache: dict[tuple[float, ...], tuple[int, Any, float, bool]] = {}
    steps_used = 0
    best_full = float("inf")
    n_full = 0
    trace: list[dict[str, Any]] = []
    min_b = int(rungs[0])

    def _obj(cfg: Any, seed: int = 0, budget: float = float(total_steps)) -> float:
        nonlocal steps_used, best_full, n_full
        _ = seed
        b = max(min_b, min(int(round(budget)), int(total_steps)))
        u = np.array([float(cfg[f"u{i}"]) for i in range(d)], dtype=np.float64)
        key = _cfg_key(u)
        prev_step, prev_state, prev_loss, prev_div = ckpt_cache.get(key, (0, None, float("inf"), False))
        if prev_div:
            return 100.0
        if prev_step >= b:
            return float(prev_loss) if math.isfinite(prev_loss) else 100.0
        delta = b - prev_step
        if steps_used + delta > max_step_budget:
            if max_step_budget - steps_used < min_b:
                return 100.0
            b = prev_step + (max_step_budget - steps_used)
            delta = b - prev_step
        p = space.from_unit(u)
        loss, new_st, tel, div = train_chunk_fn(p, prev_state, prev_step, b)
        actual = delta
        if tel is not None and tel.diverged and tel.divergence_step is not None:
            actual = max(1, min(delta, int(tel.divergence_step) - prev_step + 1))
        steps_used += actual
        ckpt_cache[key] = (b, None if div or b >= total_steps else new_st, float(loss), bool(div))
        if b >= total_steps and not div and math.isfinite(loss):
            n_full += 1
            best_full = min(best_full, float(loss))
        trace.append({"steps_used": steps_used, "to_step": b, "loss": float(loss), "best_full_loss": best_full})
        return float(loss) if (not div and math.isfinite(loss)) else 100.0

    with tempfile.TemporaryDirectory() as tmp:
        sc = Scenario(
            cs,
            deterministic=True,
            n_trials=max(10, (max_step_budget // min_b) + 4),
            min_budget=min_b,
            max_budget=total_steps,
            output_directory=tmp,
            seed=seed + 100,
        )
        smac = MultiFidelityFacade(sc, _obj, overwrite=True, logging_level=50)
        smac.optimize()

    return {
        "best_full_loss": best_full,
        "steps_used": steps_used,
        "n_configs": len(ckpt_cache),
        "n_full_completed": n_full,
        "trace": trace,
    }


def run_dehb(
    space: SearchSpace,
    train_chunk_fn: Callable[..., tuple[float, Any, TrialTelemetry | None, bool]],
    total_steps: int,
    rungs: tuple[int, ...],
    max_step_budget: int,
    seed: int,
) -> dict[str, Any]:
    """DEHB 0.1.2 ask/tell loop with resumable checkpoints and strict equal step budget."""
    from ConfigSpace import ConfigurationSpace, Float
    from dehb import DEHB

    d = space.dim
    cs = ConfigurationSpace(seed=seed + 100)
    cs.add([Float(f"u{i}", (0.0, 1.0)) for i in range(d)])
    ckpt_cache: dict[tuple[float, ...], tuple[int, Any, float, bool]] = {}
    steps_used = 0
    best_full = float("inf")
    n_full = 0
    trace: list[dict[str, Any]] = []
    min_b = int(rungs[0])

    def _dummy_f(cfg: Any, fidelity: float, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Should not be called in ask/tell loop.")

    with tempfile.TemporaryDirectory() as tmp:
        dehb = DEHB(
            f=_dummy_f,
            cs=cs,
            min_fidelity=min_b,
            max_fidelity=total_steps,
            eta=2,
            n_workers=1,
            output_path=tmp,
            seed=seed + 100,
            log_level="ERROR",
        )
        while max_step_budget - steps_used >= min_b:
            job = dehb.ask()
            b = max(min_b, min(int(round(float(job["fidelity"]))), int(total_steps)))
            cfg = job["config"]
            u = np.array([float(cfg[f"u{i}"]) for i in range(d)], dtype=np.float64)
            key = _cfg_key(u)
            prev_step, prev_state, prev_loss, prev_div = ckpt_cache.get(key, (0, None, float("inf"), False))
            if prev_div:
                dehb.tell(job, {"fitness": 100.0, "cost": 0.0})
                continue
            if prev_step >= b:
                dehb.tell(job, {"fitness": float(prev_loss) if math.isfinite(prev_loss) else 100.0, "cost": 0.0})
                continue
            delta = b - prev_step
            if steps_used + delta > max_step_budget:
                break
            p = space.from_unit(u)
            loss, new_st, tel, div = train_chunk_fn(p, prev_state, prev_step, b)
            actual = delta
            if tel is not None and tel.diverged and tel.divergence_step is not None:
                actual = max(1, min(delta, int(tel.divergence_step) - prev_step + 1))
            steps_used += actual
            ckpt_cache[key] = (b, None if div or b >= total_steps else new_st, float(loss), bool(div))
            if b >= total_steps and not div and math.isfinite(loss):
                n_full += 1
                best_full = min(best_full, float(loss))
            trace.append({"steps_used": steps_used, "to_step": b, "loss": float(loss), "best_full_loss": best_full})
            dehb.tell(
                job, {"fitness": float(loss) if (not div and math.isfinite(loss)) else 100.0, "cost": float(actual)}
            )

    return {
        "best_full_loss": best_full,
        "steps_used": steps_used,
        "n_configs": len(ckpt_cache),
        "n_full_completed": n_full,
        "trace": trace,
    }


def run_asha_tpe(
    space: SearchSpace,
    train_chunk_fn: Callable[..., tuple[float, Any, TrialTelemetry | None, bool]],
    total_steps: int,
    rungs: tuple[int, ...],
    max_step_budget: int,
    seed: int,
) -> dict[str, Any]:
    """Optuna TPESampler(multivariate=True) + SuccessiveHalvingPruner (ASHA-style) with exact step budget."""
    dist_map = space.to_optuna()
    sampler = optuna.samplers.TPESampler(seed=seed + 100, multivariate=True, n_startup_trials=max(3, min(space.dim, 6)))
    pruner = optuna.pruners.SuccessiveHalvingPruner(
        min_resource=int(rungs[0]), reduction_factor=2, min_early_stopping_rate=0
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    steps_used = 0
    best_full = float("inf")
    n_configs = 0
    n_full = 0
    trace: list[dict[str, Any]] = []
    min_b = int(rungs[0])

    while max_step_budget - steps_used >= min_b:
        trial = study.ask(fixed_distributions=dist_map)
        params = dict(trial.params)
        n_configs += 1
        state: Any = None
        prev_step = 0
        pruned = False
        div = False
        last_loss = float("inf")
        for r in rungs:
            delta = int(r) - prev_step
            if steps_used + delta > max_step_budget:
                pruned = True
                break
            loss, state, tel, div = train_chunk_fn(params, state, prev_step, int(r))
            actual = delta
            if tel is not None and tel.diverged and tel.divergence_step is not None:
                actual = max(1, min(delta, int(tel.divergence_step) - prev_step + 1))
            steps_used += actual
            prev_step = int(r)
            last_loss = float(loss)
            trace.append({"steps_used": steps_used, "to_step": int(r), "loss": last_loss, "best_full_loss": best_full})
            if div or not math.isfinite(last_loss):
                div = True
                break
            if int(r) >= total_steps:
                n_full += 1
                best_full = min(best_full, last_loss)
                break
            trial.report(last_loss, step=int(r))
            if trial.should_prune():
                pruned = True
                break
        if div:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
        elif pruned:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
        else:
            study.tell(trial, last_loss)

    return {
        "best_full_loss": best_full,
        "steps_used": steps_used,
        "n_configs": n_configs,
        "n_full_completed": n_full,
        "trace": trace,
    }


def run_ifbo_optional(
    space: SearchSpace,
    train_chunk_fn: Callable[..., tuple[float, Any, TrialTelemetry | None, bool]],
    total_steps: int,
    rungs: tuple[int, ...],
    max_step_budget: int,
    seed: int,
) -> dict[str, Any]:
    """Optional FT-PFN + MFPI-random wrapper; skips gracefully if Figshare weights are unavailable (HTTP 403)."""
    _ = (space, train_chunk_fn, total_steps, rungs, max_step_budget, seed)
    cache_path = (
        Path(os.getenv("IFBO_CACHE_DIR", str(Path.cwd() / ".model"))) / "bopfn_broken_unisep_1000curves_10params_2M.pt"
    )
    if not os.getenv("IFBO_SURROGATE_URL") and not cache_path.exists():
        return {
            "status": "skipped_weights_unavailable_http_403",
            "best_full_loss": float("nan"),
            "steps_used": 0,
            "n_configs": 0,
            "n_full_completed": 0,
            "trace": [],
        }
    from ifbo import Curve
    from ifbo.surrogate import FTPFN

    model = FTPFN(target_path=cache_path.parent, device=torch.device("cpu"))
    # Basic MFPI-random Freeze-Thaw loop over rungs when weights are present.
    sobol = SobolEngine(space.dim, scramble=True, seed=seed + 100)
    rng = np.random.default_rng(seed + 100)
    steps_used = 0
    best_full = float("inf")
    n_full = 0
    configs: list[dict[str, Any]] = []
    min_b = int(rungs[0])
    while max_step_budget - steps_used >= min_b:
        if len(configs) < 4:
            u = sobol.draw(1).numpy().reshape(-1).astype(np.float64)
            p = space.from_unit(u)
            loss, st, tel, div = train_chunk_fn(p, None, 0, min_b)
            steps_used += min_b
            configs.append(
                {"u": u, "p": p, "st": st, "step": min_b, "hist": [(min_b, loss)], "div": div, "done": False}
            )
            continue
        ctx = [
            Curve(
                hyperparameters=torch.tensor(c["u"], dtype=torch.float32),
                t=torch.tensor([h[0] / total_steps for h in c["hist"] if math.isfinite(h[1])], dtype=torch.float32),
                y=torch.tensor([h[1] for h in c["hist"] if math.isfinite(h[1])], dtype=torch.float32),
            )
            for c in configs
            if any(math.isfinite(h[1]) for h in c["hist"])
        ]
        # Candidate pool: waiting configs + 16 new random configs
        wait = [i for i, c in enumerate(configs) if not c["div"] and not c["done"] and c["step"] < total_steps]
        u_new = sobol.draw(16).numpy().astype(np.float64)
        h_rand = float(rng.uniform(0.25, 1.0))
        q_curves = [
            Curve(hyperparameters=torch.tensor(configs[i]["u"], dtype=torch.float32), t=torch.tensor([1.0]))
            for i in wait
        ]
        q_curves += [
            Curve(hyperparameters=torch.tensor(u_new[j], dtype=torch.float32), t=torch.tensor([h_rand]))
            for j in range(len(u_new))
        ]
        preds = model.predict(context=ctx, query=q_curves)
        y_best = torch.tensor(
            best_full
            if math.isfinite(best_full)
            else min(h[1] for c in configs for h in c["hist"] if math.isfinite(h[1]))
        )
        scores = [float(pr.pi(y_best).item()) for pr in preds]
        best_q = int(np.argmax(scores))
        if best_q < len(wait):
            c = configs[wait[best_q]]
            nxt = next(r for r in rungs if r > c["step"])
            delta = nxt - c["step"]
            if steps_used + delta > max_step_budget:
                break
            loss, st, _tel, div = train_chunk_fn(c["p"], c["st"], c["step"], nxt)
            steps_used += delta
            c["step"] = nxt
            c["st"] = None if (div or nxt >= total_steps) else st
            c["div"] = div
            c["hist"].append((nxt, loss))
            if nxt >= total_steps and not div and math.isfinite(loss):
                c["done"] = True
                n_full += 1
                best_full = min(best_full, float(loss))
        else:
            u = u_new[best_q - len(wait)]
            p = space.from_unit(u)
            loss, st, _tel, div = train_chunk_fn(p, None, 0, min_b)
            steps_used += min_b
            configs.append(
                {"u": u, "p": p, "st": st, "step": min_b, "hist": [(min_b, loss)], "div": div, "done": False}
            )
    return {
        "best_full_loss": best_full,
        "steps_used": steps_used,
        "n_configs": len(configs),
        "n_full_completed": n_full,
        "trace": [],
    }


# ---------------------------------------------------------------------------
# Held-Out Task Definitions (DEFINED ONLY — gated behind --allow-heldout!)
# ---------------------------------------------------------------------------


def make_ho_nanogpt_soap_muon_12d_space() -> SearchSpace:
    return SearchSpace(
        [
            ParamSpec("embed_lr", 1e-4, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("lm_head_lr", 1e-4, 1.0, log=True, role="lr", group="lm_head"),
            ParamSpec("norm_lr", 1e-4, 1.0, log=True, role="lr", group="norm"),
            ParamSpec("soap_attn_lr", 1e-4, 0.5, log=True, role="lr", group="soap_attn"),
            ParamSpec("soap_mlp_lr", 1e-4, 0.5, log=True, role="lr", group="soap_mlp"),
            ParamSpec("adam_1mbeta1", 1e-3, 0.5, log=True, role="1mbeta1", group="adam"),
            ParamSpec("adam_1mbeta2", 1e-4, 0.25, log=True, role="1mbeta2", group="adam"),
            ParamSpec("soap_1mbeta1", 1e-3, 0.5, log=True, role="1mbeta1", group="soap"),
            ParamSpec("soap_1m_precond_lr", 1e-3, 0.5, log=True, role="1mbeta2", group="soap"),
            ParamSpec("adam_wd", 1e-5, 0.5, log=True, role="weight_decay", group="adam"),
            ParamSpec("soap_wd", 1e-5, 0.5, log=True, role="weight_decay", group="soap"),
            ParamSpec("warmup_frac", 0.0, 0.35, log=False, role="schedule"),
        ]
    )


def run_ho_soap_chunk(
    params: dict[str, float | int],
    state: Any,
    start_step: int,
    end_step: int,
    *,
    total_steps: int = 60,
    use_telemetry: bool = True,
) -> tuple[float, Any, TrialTelemetry | None, bool]:
    vocab_size, d_model, n_layers, n_heads, seq_len, batch_size = 32, 32, 2, 4, 20, 12
    base_state, (val_x, val_y), train_bank = _get_template(vocab_size, d_model, n_layers, n_heads, seq_len, batch_size)
    wf = float(params.get("warmup_frac", 0.05))
    if state is None:
        model = MiniNanoGPT(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, seq_len=seq_len)
        model.load_state_dict({k: v.clone() for k, v in base_state.items()})
        pg_map = model.named_param_groups()
        ab1 = 1.0 - float(params["adam_1mbeta1"])
        ab2 = 1.0 - float(params["adam_1mbeta2"])
        sb1 = 1.0 - float(params["soap_1mbeta1"])
        splr = 1.0 - float(params["soap_1m_precond_lr"])
        awd = float(params["adam_wd"])
        swd = float(params["soap_wd"])
        adam_pgs = [
            {
                "name": "embed",
                "params": pg_map["embed"],
                "lr": float(params["embed_lr"]),
                "betas": (ab1, ab2),
                "weight_decay": awd,
                "kind": "adamw",
            },
            {
                "name": "lm_head",
                "params": pg_map["lm_head"],
                "lr": float(params["lm_head_lr"]),
                "betas": (ab1, ab2),
                "weight_decay": awd,
                "kind": "adamw",
            },
            {
                "name": "norm",
                "params": pg_map["norm"],
                "lr": float(params["norm_lr"]),
                "betas": (ab1, ab2),
                "weight_decay": 0.0,
                "kind": "adamw",
            },
        ]
        soap_pgs = [
            {
                "name": "soap_attn",
                "params": pg_map["attn_qkv"] + pg_map["attn_proj"],
                "lr": float(params["soap_attn_lr"]),
            },
            {"name": "soap_mlp", "params": pg_map["mlp"], "lr": float(params["soap_mlp_lr"])},
        ]
        opt_adam = MultiOptEngine(adam_pgs)
        heavyball.utils.compile_mode = None
        opt_soap = heavyball.SOAP(
            soap_pgs,
            lr=1e-3,
            betas=(sb1, 0.99),
            shampoo_beta=splr,
            weight_decay=swd,
            precondition_frequency=4,
            compile_step=False,
        )
        for g in opt_soap.param_groups:
            g["base_lr"] = float(g["lr"])
        all_pgs = adam_pgs + soap_pgs
        tracker = (
            TelemetryTracker(all_pgs, max_steps=total_steps, sample_pairs=20, n_windows=6) if use_telemetry else None
        )
    else:
        model, opt_adam, opt_soap, tracker = state

    diverged = False
    n_bank = len(train_bank)
    for step in range(start_step, end_step):
        model.train()
        mult = _wsd_multiplier(step, total_steps, wf, 0.2)
        opt_adam.set_lr_mult(mult)
        for g in opt_soap.param_groups:
            g["lr"] = float(g["base_lr"]) * mult
        x, y = train_bank[step % n_bank]
        if tracker is not None:
            tracker.before_step()
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss_v = float(loss.detach().item())
        if not math.isfinite(loss_v) or loss_v > 50.0:
            diverged = True
            if tracker is not None:
                tracker.after_step(float("nan") if not math.isfinite(loss_v) else loss_v)
            break
        loss.backward()
        if tracker is not None:
            tracker.capture_grads()
        opt_adam.step()
        opt_soap.step()
        if tracker is not None:
            tracker.after_step(loss_v)
        opt_adam.zero_grad()
        opt_soap.zero_grad(set_to_none=True)

    val_loss = float("inf")
    if not diverged:
        model.eval()
        with torch.no_grad():
            vl = F.cross_entropy(model(val_x).view(-1, model.vocab_size), val_y.view(-1))
            v = float(vl.item())
            if math.isfinite(v):
                val_loss = v
            else:
                diverged = True
    tel = tracker.finalize(diverged=diverged) if tracker is not None else None
    return val_loss, (model, opt_adam, opt_soap, tracker), tel, diverged


class _TinyConvNet(nn.Module):
    def __init__(self, n_classes: int = 4) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(1, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.c2 = nn.Conv2d(8, 16, 3, padding=1, stride=2)
        self.bn2 = nn.BatchNorm2d(16)
        self.c3 = nn.Conv2d(16, 16, 3, padding=1, stride=2)
        self.head = nn.Linear(16 * 4 * 4, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.c1(x)))
        h = F.relu(self.bn2(self.c2(h)))
        h = F.relu(self.c3(h))
        return self.head(h.flatten(1))


def make_ho_cnn_vision_10d_space() -> SearchSpace:
    return SearchSpace(
        [
            ParamSpec("conv1_lr", 1e-4, 1.0, log=True, role="lr", group="conv1"),
            ParamSpec("conv2_lr", 1e-4, 1.0, log=True, role="lr", group="conv2"),
            ParamSpec("bn_lr", 1e-4, 1.0, log=True, role="lr", group="bn"),
            ParamSpec("head_lr", 1e-4, 1.0, log=True, role="lr", group="head"),
            ParamSpec("1mbeta1", 1e-3, 0.5, log=True, role="1mbeta1"),
            ParamSpec("1mbeta2", 1e-4, 0.25, log=True, role="1mbeta2"),
            ParamSpec("conv_wd", 1e-5, 0.5, log=True, role="weight_decay", group="conv"),
            ParamSpec("head_wd", 1e-5, 0.5, log=True, role="weight_decay", group="head"),
            ParamSpec("warmup_frac", 0.0, 0.35, log=False, role="schedule"),
            ParamSpec("grad_clip", 0.2, 20.0, log=True, role="clip"),
        ]
    )


def run_ho_cnn_eval(
    params: dict[str, float | int], use_telemetry: bool = True, total_steps: int = 50
) -> tuple[float, TrialTelemetry | None, bool]:
    g = torch.Generator().manual_seed(9001)
    torch.manual_seed(9001)
    model = _TinyConvNet(4)

    # Deterministic synthetic 16x16 4-class pattern dataset.
    def _mk(n: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        ys = torch.randint(0, 4, (n,), generator=gen)
        xs = torch.randn((n, 1, 16, 16), generator=gen) * 1.1
        grid = torch.arange(16).view(1, 16)
        r = grid.t()
        for k in range(n):
            c = int(ys[k].item())
            if c == 0:
                pat = ((r % 4) < 2).float() - 0.5
            elif c == 1:
                pat = ((grid % 4) < 2).float() - 0.5
            elif c == 2:
                pat = (((r + grid) % 4) < 2).float() - 0.5
            else:
                pat = (((r // 2 + grid // 2) % 2) == 0).float() - 0.5
            shifts = torch.randint(-3, 4, (2,), generator=gen)
            xs[k, 0] += torch.roll(pat, shifts=(int(shifts[0].item()), int(shifts[1].item())), dims=(0, 1))
        return xs, ys

    train_batches = [_mk(24, g) for _ in range(total_steps)]
    val_x, val_y = _mk(96, g)
    b1 = 1.0 - float(params["1mbeta1"])
    b2 = 1.0 - float(params["1mbeta2"])
    pgs = [
        {
            "name": "conv1",
            "params": list(model.c1.parameters()),
            "lr": float(params["conv1_lr"]),
            "betas": (b1, b2),
            "weight_decay": float(params["conv_wd"]),
            "kind": "adamw",
        },
        {
            "name": "conv2",
            "params": list(model.c2.parameters()) + list(model.c3.parameters()),
            "lr": float(params["conv2_lr"]),
            "betas": (b1, b2),
            "weight_decay": float(params["conv_wd"]),
            "kind": "adamw",
        },
        {
            "name": "bn",
            "params": list(model.bn1.parameters()) + list(model.bn2.parameters()),
            "lr": float(params["bn_lr"]),
            "betas": (b1, b2),
            "weight_decay": 0.0,
            "kind": "adamw",
        },
        {
            "name": "head",
            "params": list(model.head.parameters()),
            "lr": float(params["head_lr"]),
            "betas": (b1, b2),
            "weight_decay": float(params["head_wd"]),
            "kind": "adamw",
        },
    ]
    opt = MultiOptEngine(pgs, grad_clip=float(params["grad_clip"]))
    tracker = TelemetryTracker(pgs, max_steps=total_steps, sample_pairs=20, n_windows=5) if use_telemetry else None
    wf = float(params["warmup_frac"])
    div = False
    for step, (x, y) in enumerate(train_batches):
        model.train()
        opt.set_lr_mult(_wsd_multiplier(step, total_steps, wf, 0.2))
        if tracker is not None:
            tracker.before_step()
        loss = F.cross_entropy(model(x), y)
        lv = float(loss.detach().item())
        if not math.isfinite(lv) or lv > 50.0:
            div = True
            if tracker is not None:
                tracker.after_step(float("nan") if not math.isfinite(lv) else lv)
            break
        loss.backward()
        opt.step()
        if tracker is not None:
            tracker.after_step(lv)
        opt.zero_grad()
    val_loss = float("inf")
    if not div:
        model.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(model(val_x), val_y).item())
            if math.isfinite(vl):
                val_loss = vl
            else:
                div = True
    tel = tracker.finalize(diverged=div) if tracker is not None else None
    return val_loss, tel, (not div and val_loss <= 0.55)


def make_ho_rnn_seq_8d_space() -> SearchSpace:
    return SearchSpace(
        [
            ParamSpec("embed_lr", 1e-4, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("enc_lr", 1e-4, 1.0, log=True, role="lr", group="enc"),
            ParamSpec("dec_lr", 1e-4, 1.0, log=True, role="lr", group="dec"),
            ParamSpec("proj_lr", 1e-4, 1.0, log=True, role="lr", group="proj"),
            ParamSpec("1mbeta1", 1e-3, 0.5, log=True, role="1mbeta1"),
            ParamSpec("1mbeta2", 1e-4, 0.25, log=True, role="1mbeta2"),
            ParamSpec("weight_decay", 1e-5, 0.5, log=True, role="weight_decay"),
            ParamSpec("grad_clip", 0.2, 20.0, log=True, role="clip"),
        ]
    )


def run_ho_rnn_eval(
    params: dict[str, float | int], use_telemetry: bool = True, total_steps: int = 60
) -> tuple[float, TrialTelemetry | None, bool]:
    g = torch.Generator().manual_seed(0x1239121)
    torch.manual_seed(0x1239121)
    model = xor_sequence_rnn.Model(size=16, depth=1)
    length = 6

    def _batch(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.randn((n, 2 * length, 1), generator=g) > 0
        i0, i1 = inp.chunk(2, 1)
        xored = torch.logical_xor(i0, i1).float()
        return inp.long().squeeze(-1), xored

    train_batches = [_batch(64) for _ in range(total_steps)]
    val_x, val_y = _batch(128)
    b1 = 1.0 - float(params["1mbeta1"])
    b2 = 1.0 - float(params["1mbeta2"])
    wd = float(params["weight_decay"])
    pgs = [
        {
            "name": "embed",
            "params": list(model.embed0.parameters()) + list(model.embed1.parameters()),
            "lr": float(params["embed_lr"]),
            "betas": (b1, b2),
            "weight_decay": wd,
            "kind": "adamw",
        },
        {
            "name": "enc",
            "params": list(model.enc.parameters()),
            "lr": float(params["enc_lr"]),
            "betas": (b1, b2),
            "weight_decay": wd,
            "kind": "adamw",
        },
        {
            "name": "dec",
            "params": list(model.dec.parameters()),
            "lr": float(params["dec_lr"]),
            "betas": (b1, b2),
            "weight_decay": wd,
            "kind": "adamw",
        },
        {
            "name": "proj",
            "params": list(model.proj.parameters()),
            "lr": float(params["proj_lr"]),
            "betas": (b1, b2),
            "weight_decay": 0.0,
            "kind": "adamw",
        },
    ]
    opt = MultiOptEngine(pgs, grad_clip=float(params["grad_clip"]))
    tracker = TelemetryTracker(pgs, max_steps=total_steps, sample_pairs=20, n_windows=5) if use_telemetry else None
    div = False
    for x, y in train_batches:
        model.train()
        if tracker is not None:
            tracker.before_step()
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        lv = float(loss.detach().item())
        if not math.isfinite(lv) or lv > 50.0:
            div = True
            if tracker is not None:
                tracker.after_step(float("nan") if not math.isfinite(lv) else lv)
            break
        loss.backward()
        opt.step()
        if tracker is not None:
            tracker.after_step(lv)
        opt.zero_grad()
    val_loss = float("inf")
    if not div:
        model.eval()
        with torch.no_grad():
            vl = float(F.binary_cross_entropy_with_logits(model(val_x), val_y).item())
            if math.isfinite(vl):
                val_loss = vl
            else:
                div = True
    tel = tracker.finalize(diverged=div) if tracker is not None else None
    return val_loss, tel, (not div and val_loss <= 0.15)


_EOS24_LR_OPT = np.array([0.74, 0.31, 0.63, 0.80, 0.27, 0.71, 0.45, 0.68, 0.35, 0.77, 0.42, 0.61], dtype=np.float64)
_EOS24_MOM_OPT = np.array([0.32, 0.54, 0.28, 0.61, 0.38, 0.49], dtype=np.float64)
_EOS24_WD_OPT = np.array([0.48, 0.62, 0.35, 0.57, 0.41, 0.66], dtype=np.float64)


def make_ho_eos_coupled_24d_space() -> SearchSpace:
    specs: list[ParamSpec] = []
    for i in range(12):
        specs.append(ParamSpec(f"g{i}_lr", 1e-4, 1.0, log=True, role="lr", group=f"g{i}"))
    for i in range(6):
        specs.append(ParamSpec(f"g{i}_1m_mom", 1e-3, 0.5, log=True, role="1mbeta1", group=f"g{i}"))
    for i in range(6):
        specs.append(ParamSpec(f"g{i}_wd", 1e-5, 0.5, log=True, role="weight_decay", group=f"g{i}"))
    return SearchSpace(specs)


def ho_eos_coupled_24d_eval(u: np.ndarray, *, with_telemetry: bool = True) -> tuple[float, TrialTelemetry | None]:
    """24D coupled cliff: 12 LR groups + 6 moms + 6 WDs (>99.5% blind Sobol crash rate)."""
    lr_u, mom_u, wd_u = u[:12], u[12:18], u[18:24]
    diff_lr = lr_u - _EOS24_LR_OPT
    cliff = np.full(12, 0.036, dtype=np.float64)
    cliff[:6] -= 0.015 * (0.5 - mom_u)
    over = diff_lr - cliff
    div_dims = np.where(over > 0.0)[0]
    if len(div_dims) > 0:
        max_over = float(np.max(over[div_dims]))
        crash_step = max(1, int(round(100.0 * math.exp(-7.5 * max_over))))
        if not with_telemetry:
            return float("inf"), None
        groups: dict[str, GroupDiagnostics] = {}
        blame: list[str] = []
        for i in range(12):
            bad = bool(over[i] > 0.0)
            if bad:
                blame.append(f"g{i}")
                gm = -(1.0 + math.log(100.0 / max(crash_step, 1)))
                diag = 3.0
            else:
                gm = float(np.clip(1.5 - 0.6 * max(diff_lr[i], 0.0) / 0.05, 0.2, 1.8))
                diag = float(np.clip(2.6 * diff_lr[i] / 0.25, -3.0, 2.0))
            rho = float(np.exp(np.clip(4.0 * diff_lr[i], -8.0, 4.0))) if not bad else 0.0
            groups[f"g{i}"] = GroupDiagnostics(
                name=f"g{i}",
                nonfinite_grad=bad,
                exploded=bad,
                group_stability_margin=gm,
                lr_diagnostic=diag,
                hypergrad_alignment_mean=float(np.clip(diag / 3.0, -1.0, 1.0)),
                overshoot_ratio_median=rho,
                window_overshoot_rho=rho,
                n_pairs=16,
            )
        return float("inf"), TrialTelemetry(
            steps_completed=crash_step,
            max_steps=100,
            diverged=True,
            divergence_step=crash_step,
            divergence_reason="eos_coupled_24d",
            blame_groups=blame,
            stability_margin=float(-(1.0 + math.log(100.0 / max(crash_step, 1)))),
            groups=groups,
        )
    d_mom = mom_u - _EOS24_MOM_OPT
    d_wd = wd_u - _EOS24_WD_OPT
    val = float(np.sum(4.0 * diff_lr**2) + 0.6 * np.sum(d_mom**2) + 0.35 * np.sum(d_wd**2))
    if not with_telemetry:
        return val, None
    groups = {}
    for i in range(12):
        diag = float(np.clip(2.6 * diff_lr[i] / 0.25, -3.0, 2.5))
        gm = float(np.clip(1.5 - 0.8 * max(diff_lr[i] + 0.02, 0.0) / 0.07, 0.1, 1.8))
        rho = float(np.exp(np.clip(4.0 * diff_lr[i], -8.0, 4.0)))
        groups[f"g{i}"] = GroupDiagnostics(
            name=f"g{i}",
            group_stability_margin=gm,
            lr_diagnostic=diag,
            hypergrad_alignment_mean=float(np.clip(diag / 3.0, -1.0, 1.0)),
            overshoot_ratio_median=rho,
            window_overshoot_rho=rho,
            n_pairs=16,
        )
    return val, TrialTelemetry(
        steps_completed=100,
        max_steps=100,
        diverged=False,
        stability_margin=float(np.clip(1.5 - 0.5 * np.max(np.maximum(diff_lr + 0.02, 0.0) / 0.07), 0.1, 1.8)),
        loss_best=val,
        loss_final=val,
        groups=groups,
    )


def run_scaled_hybrid_chunk(
    params: dict[str, float | int],
    *,
    d_model: int,
    n_layers: int,
    total_steps: int,
    use_telemetry: bool = True,
    non_mup_init_scale: float = 1.0,
) -> tuple[float, TrialTelemetry | None, bool]:
    """Non-muP variable-width hybrid Muon+AdamW NanoGPT (for scale transfer tests)."""
    vocab_size, n_heads, seq_len, batch_size = 32, 4, 20, 12
    base_state, (val_x, val_y), train_bank = _get_template(vocab_size, d_model, n_layers, n_heads, seq_len, batch_size)
    model = MiniNanoGPT(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, seq_len=seq_len)
    sd = {k: v.clone() for k, v in base_state.items()}
    if non_mup_init_scale != 1.0:
        for k, v in sd.items():
            if v.ndim >= 2 and "emb" not in k:
                sd[k] = v * float(non_mup_init_scale)
    model.load_state_dict(sd)
    pg_map = model.named_param_groups()
    b1 = 1.0 - float(params["adam_1mbeta1"])
    b2 = 1.0 - float(params["adam_1mbeta2"])
    mm = 1.0 - float(params["muon_1m_mom"])
    awd = float(params["adam_wd"])
    mwd = float(params["muon_wd"])
    pgs = [
        {
            "name": "embed",
            "params": pg_map["embed"],
            "lr": float(params["embed_lr"]),
            "betas": (b1, b2),
            "weight_decay": awd,
            "kind": "adamw",
        },
        {
            "name": "lm_head",
            "params": pg_map["lm_head"],
            "lr": float(params["lm_head_lr"]),
            "betas": (b1, b2),
            "weight_decay": awd,
            "kind": "adamw",
        },
        {
            "name": "norm",
            "params": pg_map["norm"],
            "lr": float(params["norm_lr"]),
            "betas": (b1, b2),
            "weight_decay": 0.0,
            "kind": "adamw",
        },
        {
            "name": "muon_attn",
            "params": pg_map["attn_qkv"] + pg_map["attn_proj"],
            "lr": float(params["muon_attn_lr"]),
            "momentum": mm,
            "weight_decay": mwd,
            "kind": "muon",
        },
        {
            "name": "muon_mlp",
            "params": pg_map["mlp"],
            "lr": float(params["muon_mlp_lr"]),
            "momentum": mm,
            "weight_decay": mwd,
            "kind": "muon",
        },
    ]
    opt = MultiOptEngine(pgs)
    tracker = TelemetryTracker(pgs, max_steps=total_steps, sample_pairs=20, n_windows=6) if use_telemetry else None
    wf = float(params.get("warmup_frac", 0.05))
    cf = float(params.get("cooldown_frac", 0.25))
    div = False
    for step in range(total_steps):
        model.train()
        opt.set_lr_mult(_wsd_multiplier(step, total_steps, wf, cf))
        x, y = train_bank[step % len(train_bank)]
        if tracker is not None:
            tracker.before_step()
        loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))
        lv = float(loss.detach().item())
        if not math.isfinite(lv) or lv > 50.0:
            div = True
            if tracker is not None:
                tracker.after_step(float("nan") if not math.isfinite(lv) else lv)
            break
        loss.backward()
        opt.step()
        if tracker is not None:
            tracker.after_step(lv)
        opt.zero_grad()
    val_loss = float("inf")
    if not div:
        model.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(model(val_x).view(-1, vocab_size), val_y.view(-1)).item())
            if math.isfinite(vl):
                val_loss = vl
            else:
                div = True
    tel = tracker.finalize(diverged=div) if tracker is not None else None
    return val_loss, tel, div


# ---------------------------------------------------------------------------
# Dev Suite (10 tasks) & Held-Out Suite (7 tasks)
# ---------------------------------------------------------------------------


def build_dev_tasks(names: set[str] | None = None) -> list[TaskSpec]:
    sp_hyb = make_speedrun_hybrid_12d_space()
    sp_muon = _make_nanogpt_muon_space()
    sp_eos16 = make_eos_multiopt_16d_space()
    sp_lb = _make_lb_space()

    def unit_sp(d: int) -> SearchSpace:
        return SearchSpace([ParamSpec(f"x{i}", 0.0, 1.0, role="generic") for i in range(d)])

    def _ev_hyb(p: dict[str, float | int], t: bool):
        v, _st, tel, d = run_speedrun_chunk(p, None, 0, 80, mode="hybrid_12d", total_steps=80, use_telemetry=t)
        return v, tel, (not d and math.isfinite(v) and v <= 2.95)

    def _ev_eos16(p: dict[str, float | int], t: bool):
        v, tel = eos_multiopt_16d_eval(sp_eos16.to_unit(p), with_telemetry=t)
        return v, tel, math.isfinite(v) and v <= 0.08

    all_tasks = [
        TaskSpec("dev_speedrun_hybrid_12d", "dev", sp_hyb, _ev_hyb, 2.95, 2.75, 3.60, 15, 3),
        TaskSpec("dev_eos_multiopt_16d", "dev", sp_eos16, _ev_eos16, 0.08, 0.0, 3.0, 25, 3),
        TaskSpec(
            "dev_nanogpt_muon_9d", "dev", sp_muon, lambda p, t: _wrap_nanogpt(p, t, "muon", 60), 2.72, 2.50, 3.50, 25, 3
        ),
        TaskSpec(
            "dev_lb_ill_cond",
            "dev",
            sp_lb,
            lambda p, t: _eval_lightbench_cpu(
                lambda: ill_conditioned.Model(512, 3),
                lambda m, l: (l <= 1e-3, {}),
                p,
                steps=100,
                group=20,
                use_telemetry=t,
            ),
            1e-3,
            0.0,
            500.0,
            25,
            3,
        ),
        TaskSpec(
            "dev_lb_rosenbrock",
            "dev",
            sp_lb,
            lambda p, t: _eval_lightbench_cpu(
                lambda: rosenbrock.Model((-7, -4)),
                lambda m, l: (l <= 1e-9, {}),
                p,
                steps=100,
                group=20,
                use_telemetry=t,
            ),
            1e-9,
            0.0,
            5000.0,
            25,
            3,
        ),
        TaskSpec(
            "dev_lb_layer_scale",
            "dev",
            sp_lb,
            lambda p, t: _eval_lightbench_cpu(
                lambda: layer_wise_scale.Model(1e3),
                lambda m, l: (l <= 1e-4, {}),
                p,
                steps=100,
                group=20,
                use_telemetry=t,
            ),
            1e-4,
            0.0,
            500.0,
            25,
            3,
        ),
        TaskSpec(
            "dev_lb_rastrigin",
            "dev",
            sp_lb,
            lambda p, t: _eval_lightbench_cpu(
                lambda: rastrigin.Model((-2.2, -2.2)),
                lambda m, l: (l <= 1e-2, {}),
                p,
                steps=100,
                group=20,
                use_telemetry=t,
            ),
            1e-2,
            0.0,
            40.0,
            25,
            3,
        ),
        TaskSpec(
            "dev_hartmann6",
            "dev",
            unit_sp(6),
            lambda p, _t: (_hartmann6(np.array([p[f"x{i}"] for i in range(6)])), None, False),
            -3.0,
            -3.32237,
            -0.1,
            30,
            3,
        ),
        TaskSpec(
            "dev_rosenbrock8",
            "dev",
            unit_sp(8),
            lambda p, _t: (_rosenbrock8(np.array([p[f"x{i}"] for i in range(8)])), None, False),
            5.0,
            0.0,
            5000.0,
            30,
            3,
        ),
        TaskSpec(
            "dev_active_embed16",
            "dev",
            unit_sp(16),
            lambda p, _t: (_active_embed16(np.array([p[f"x{i}"] for i in range(16)])), None, False),
            -3.0,
            -3.32237,
            -0.1,
            30,
            3,
        ),
    ]
    if names is not None:
        return [t for t in all_tasks if t.name in names]
    return all_tasks


def build_heldout_tasks(allow_heldout: bool = False) -> list[TaskSpec]:
    """STRICTLY HELD-OUT 7-task registry (refuses execution unless allow_heldout=True)."""
    if not allow_heldout:
        raise PermissionError("Held-out tasks are locked during Phases 1-3! Pass --allow-heldout only in Phase 4.")
    sp_t14 = make_speedrun_triple_opt_14d_space()
    sp_soap = make_ho_nanogpt_soap_muon_12d_space()
    sp_cnn = make_ho_cnn_vision_10d_space()
    sp_rnn = make_ho_rnn_seq_8d_space()
    sp_eos24 = make_ho_eos_coupled_24d_space()

    def _ev_t14(p: dict[str, float | int], t: bool):
        v, _st, tel, d = run_speedrun_chunk(p, None, 0, 80, mode="triple_opt_14d", total_steps=80, use_telemetry=t)
        return v, tel, (not d and math.isfinite(v) and v <= 2.95)

    def _ev_soap(p: dict[str, float | int], t: bool):
        v, _st, tel, d = run_ho_soap_chunk(p, None, 0, 60, total_steps=60, use_telemetry=t)
        return v, tel, (not d and math.isfinite(v) and v <= 2.75)

    def _ev_eos24(p: dict[str, float | int], t: bool):
        v, tel = ho_eos_coupled_24d_eval(sp_eos24.to_unit(p), with_telemetry=t)
        return v, tel, math.isfinite(v) and v <= 0.12

    return [
        TaskSpec("ho_speedrun_triple_14d", "heldout", sp_t14, _ev_t14, 2.95, 2.70, 3.60, 15, 5),
        TaskSpec("ho_nanogpt_soap_muon_12d", "heldout", sp_soap, _ev_soap, 2.75, 2.50, 3.60, 20, 5),
        TaskSpec(
            "ho_cnn_vision_10d",
            "heldout",
            sp_cnn,
            lambda p, t: run_ho_cnn_eval(p, use_telemetry=t, total_steps=50),
            0.55,
            0.10,
            1.50,
            20,
            5,
        ),
        TaskSpec(
            "ho_rnn_seq_8d",
            "heldout",
            sp_rnn,
            lambda p, t: run_ho_rnn_eval(p, use_telemetry=t, total_steps=60),
            0.15,
            0.0,
            0.80,
            20,
            5,
        ),
        TaskSpec("ho_eos_coupled_24d", "heldout", sp_eos24, _ev_eos24, 0.12, 0.0, 3.0, 30, 5),
    ]


# ---------------------------------------------------------------------------
# Phase 1.3: Dev-Only Signal Probe v5
# ---------------------------------------------------------------------------


def _corr_pair(a: list[float], b: list[float]) -> float:
    if len(a) < 5:
        return float("nan")
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(aa) & np.isfinite(bb)
    if int(np.sum(ok)) < 5 or float(np.std(aa[ok])) < 1e-12 or float(np.std(bb[ok])) < 1e-12:
        return float("nan")
    r = float(spearmanr(aa[ok], bb[ok]).statistic)
    return r if math.isfinite(r) else float("nan")


def run_signal_probe_v5(out_path: Path) -> dict[str, Any]:
    sp_hyb = make_speedrun_hybrid_12d_space()
    sp_lb = _make_lb_space()
    results: dict[str, Any] = {}

    # 1. dev_speedrun_hybrid_12d (36 Sobol configs)
    U12 = SobolEngine(sp_hyb.dim, scramble=True, seed=501).draw(36).numpy().astype(np.float64)
    lr_rows: dict[str, dict[str, list[float]]] = {}
    wd_rows: dict[str, dict[str, list[float]]] = {}
    mom_rows: dict[str, dict[str, list[float]]] = {}
    u2w_by_kind: dict[str, list[float]] = {"adamw": [], "muon": []}
    losses_12: list[float] = []
    for u in U12:
        p = sp_hyb.from_unit(u)
        v, _st, tel, div = run_speedrun_chunk(p, None, 0, 80, mode="hybrid_12d", total_steps=80, use_telemetry=True)
        losses_12.append(v)
        if div or tel is None or not math.isfinite(v):
            continue
        for gname, gd in tel.groups.items():
            lr_key = f"{gname}_lr"
            if lr_key in p:
                d_rec = lr_rows.setdefault(
                    gname,
                    {"log_lr": [], "hg_raw": [], "win_hg_raw": [], "win_hg": [], "rho": [], "win_rho": [], "loss": []},
                )
                d_rec["log_lr"].append(math.log(float(p[lr_key])))
                d_rec["hg_raw"].append(gd.lr_hypergrad_raw)
                d_rec["win_hg_raw"].append(gd.window_lr_hypergrad_raw)
                d_rec["win_hg"].append(gd.window_hypergrad_mean)
                d_rec["rho"].append(
                    math.log(max(gd.overshoot_ratio_median, 1e-8)) if gd.overshoot_ratio_median > 1e-6 else float("nan")
                )
                d_rec["win_rho"].append(
                    math.log(max(gd.window_overshoot_rho, 1e-8)) if gd.window_overshoot_rho > 1e-6 else float("nan")
                )
                d_rec["loss"].append(v)
            if gd.u2w_rms_median > 1e-10:
                u2w_by_kind["muon" if "muon" in gname else "adamw"].append(math.log10(gd.u2w_rms_median))
            if gname in ("embed", "lm_head"):
                w_rec = wd_rows.setdefault(gname, {"log_wd": [], "wd_cos": [], "loss": []})
                w_rec["log_wd"].append(math.log(float(p["adam_wd"])))
                w_rec["wd_cos"].append(gd.wd_hypergrad_cos)
                w_rec["loss"].append(v)
                m_rec = mom_rows.setdefault(gname, {"log_1mb1": [], "mom_cos": [], "loss": []})
                m_rec["log_1mb1"].append(math.log(float(p["adam_1mbeta1"])))
                m_rec["mom_cos"].append(gd.mom_hypergrad_cos)
                m_rec["loss"].append(v)
            elif "muon" in gname:
                w_rec = wd_rows.setdefault(gname, {"log_wd": [], "wd_cos": [], "loss": []})
                w_rec["log_wd"].append(math.log(float(p["muon_wd"])))
                w_rec["wd_cos"].append(gd.wd_hypergrad_cos)
                w_rec["loss"].append(v)
                m_rec = mom_rows.setdefault(gname, {"log_1mb1": [], "mom_cos": [], "loss": []})
                m_rec["log_1mb1"].append(math.log(float(p["muon_1m_mom"])))
                m_rec["mom_cos"].append(gd.mom_hypergrad_cos)
                m_rec["loss"].append(v)

    results["dev_speedrun_hybrid_12d"] = {
        "n_finite": int(sum(math.isfinite(x) for x in losses_12)),
        "lr_signals": {
            g: {
                "n": len(d["log_lr"]),
                "spearman_hg_raw_vs_loglr": _corr_pair(d["hg_raw"], d["log_lr"]),
                "spearman_win_hg_raw_vs_loglr": _corr_pair(d["win_hg_raw"], d["log_lr"]),
                "spearman_win_hg_vs_loglr": _corr_pair(d["win_hg"], d["log_lr"]),
                "spearman_logrho_vs_loglr": _corr_pair(d["rho"], d["log_lr"]),
                "spearman_logwinrho_vs_loglr": _corr_pair(d["win_rho"], d["log_lr"]),
                "mean_win_hg": float(np.mean(d["win_hg"])),
            }
            for g, d in lr_rows.items()
        },
        "wd_signals": {
            g: {
                "n": len(d["log_wd"]),
                "spearman_wd_cos_vs_logwd": _corr_pair(d["wd_cos"], d["log_wd"]),
                "spearman_wd_cos_vs_loss": _corr_pair(d["wd_cos"], d["loss"]),
                "mean_wd_cos": float(np.mean(d["wd_cos"])),
                "std_wd_cos": float(np.std(d["wd_cos"])),
            }
            for g, d in wd_rows.items()
        },
        "mom_signals": {
            g: {
                "n": len(d["log_1mb1"]),
                "spearman_mom_cos_vs_log1mb1": _corr_pair(d["mom_cos"], d["log_1mb1"]),
                "spearman_mom_cos_vs_loss": _corr_pair(d["mom_cos"], d["loss"]),
                "mean_mom_cos": float(np.mean(d["mom_cos"])),
                "std_mom_cos": float(np.std(d["mom_cos"])),
            }
            for g, d in mom_rows.items()
        },
    }

    # 2. Non-muP width shift pair: (d=24, L=2, steps=40, scale=1.0) vs (d=48, L=3, steps=60, scale=2.0)
    U24 = SobolEngine(sp_hyb.dim, scramble=True, seed=509).draw(24).numpy().astype(np.float64)
    small_runs, large_runs = [], []
    for u in U24:
        p = sp_hyb.from_unit(u)
        vs, ts, ds = run_scaled_hybrid_chunk(p, d_model=24, n_layers=2, total_steps=40, non_mup_init_scale=1.0)
        vl, tl, dl = run_scaled_hybrid_chunk(p, d_model=48, n_layers=3, total_steps=60, non_mup_init_scale=2.0)
        if not ds and ts is not None and math.isfinite(vs):
            small_runs.append((vs, p, ts))
        if not dl and tl is not None and math.isfinite(vl):
            large_runs.append((vl, p, tl))
    small_runs.sort(key=lambda x: x[0])
    large_runs.sort(key=lambda x: x[0])
    top_s = small_runs[: max(1, min(6, len(small_runs)))]
    top_l = large_runs[: max(1, min(6, len(large_runs)))]
    invariance: dict[str, Any] = {}
    for gname in ("embed", "lm_head", "norm", "muon_attn", "muon_mlp"):
        lr_k = f"{gname}_lr"
        s_lrs = [math.log(r[1][lr_k]) for r in top_s]
        l_lrs = [math.log(r[1][lr_k]) for r in top_l]
        s_u2w = [
            math.log(r[2].groups[gname].u2w_rms_median)
            for r in top_s
            if gname in r[2].groups and r[2].groups[gname].u2w_rms_median > 1e-10
        ]
        l_u2w = [
            math.log(r[2].groups[gname].u2w_rms_median)
            for r in top_l
            if gname in r[2].groups and r[2].groups[gname].u2w_rms_median > 1e-10
        ]
        invariance[gname] = {
            "med_log_lr_small": float(np.median(s_lrs)) if s_lrs else float("nan"),
            "med_log_lr_large": float(np.median(l_lrs)) if l_lrs else float("nan"),
            "abs_shift_log_lr": abs(float(np.median(s_lrs) - np.median(l_lrs))) if (s_lrs and l_lrs) else float("nan"),
            "med_log_u2w_rms_small": float(np.median(s_u2w)) if s_u2w else float("nan"),
            "med_log_u2w_rms_large": float(np.median(l_u2w)) if l_u2w else float("nan"),
            "abs_shift_log_u2w_rms": abs(float(np.median(s_u2w) - np.median(l_u2w)))
            if (s_u2w and l_u2w)
            else float("nan"),
        }
    results["width_shift_d24_to_d48"] = {
        "n_small_finite": len(small_runs),
        "n_large_finite": len(large_runs),
        "invariance": invariance,
        "adamw_vs_muon_top_u2w_rms": {
            "small_adamw_med": float(
                np.median(
                    [
                        math.log(r[2].groups[g].u2w_rms_median)
                        for r in top_s
                        for g in ("embed", "lm_head")
                        if g in r[2].groups and r[2].groups[g].u2w_rms_median > 1e-10
                    ]
                )
            )
            if top_s
            else float("nan"),
            "small_muon_med": float(
                np.median(
                    [
                        math.log(r[2].groups[g].u2w_rms_median)
                        for r in top_s
                        for g in ("muon_attn", "muon_mlp")
                        if g in r[2].groups and r[2].groups[g].u2w_rms_median > 1e-10
                    ]
                )
            )
            if top_s
            else float("nan"),
        },
    }

    # 3. dev_lb_ill_cond (24 Sobol configs)
    U4 = SobolEngine(sp_lb.dim, scramble=True, seed=521).draw(24).numpy().astype(np.float64)
    lb_d: dict[str, list[float]] = {
        "log_lr": [],
        "log_1mb1": [],
        "hg_raw": [],
        "win_hg_raw": [],
        "win_hg": [],
        "log_rho": [],
        "mom_cos": [],
        "loss": [],
    }
    for u in U4:
        p = sp_lb.from_unit(u)
        v, tel, _w = _eval_lightbench_cpu(
            lambda: ill_conditioned.Model(512, 3),
            lambda m, l: (l <= 1e-3, {}),
            p,
            steps=100,
            group=20,
            use_telemetry=True,
        )
        if tel is None or not math.isfinite(v) or "all" not in tel.groups:
            continue
        gd = tel.groups["all"]
        lb_d["log_lr"].append(math.log(float(p["lr"])))
        lb_d["log_1mb1"].append(math.log(float(p["1mbeta1"])))
        lb_d["hg_raw"].append(gd.lr_hypergrad_raw)
        lb_d["win_hg_raw"].append(gd.window_lr_hypergrad_raw)
        lb_d["win_hg"].append(gd.window_hypergrad_mean)
        lb_d["log_rho"].append(
            math.log(max(gd.overshoot_ratio_median, 1e-8)) if gd.overshoot_ratio_median > 1e-6 else float("nan")
        )
        lb_d["mom_cos"].append(gd.mom_hypergrad_cos)
        lb_d["loss"].append(math.log(max(v, 1e-18)))
    results["dev_lb_ill_cond"] = {
        "n_finite": len(lb_d["log_lr"]),
        "spearman_hg_raw_vs_loglr": _corr_pair(lb_d["hg_raw"], lb_d["log_lr"]),
        "spearman_win_hg_raw_vs_loglr": _corr_pair(lb_d["win_hg_raw"], lb_d["log_lr"]),
        "spearman_win_hg_vs_loglr": _corr_pair(lb_d["win_hg"], lb_d["log_lr"]),
        "spearman_logrho_vs_loglr": _corr_pair(lb_d["log_rho"], lb_d["log_lr"]),
        "spearman_mom_cos_vs_log1mb1": _corr_pair(lb_d["mom_cos"], lb_d["log_1mb1"]),
        "spearman_mom_cos_vs_logloss": _corr_pair(lb_d["mom_cos"], lb_d["loss"]),
        "mean_mom_cos": float(np.mean(lb_d["mom_cos"])) if lb_d["mom_cos"] else float("nan"),
        "std_mom_cos": float(np.std(lb_d["mom_cos"])) if lb_d["mom_cos"] else float("nan"),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    return results


# ---------------------------------------------------------------------------
# Phase 3 Worker Functions (Dev-only Ablations)
# ---------------------------------------------------------------------------


def build_dev_fixed_presets() -> dict[str, tuple[PrismBOConfig, bool]]:
    v4 = make_prism_cfg(use_grad_enhanced_gp=False, use_winh_root_fallback=False, use_telemetry_aligned_transfer=False)
    return {
        "v4_base": (v4, True),
        "v5_group_add": (replace(v4, kernel="group_additive_matern32"), True),
        "v5_multiscale_raasp": (replace(v4, multiscale_raasp=True), True),
        "v5_winh_root": (replace(v4, use_winh_root_fallback=True), True),
        "v5_grad_gp": (replace(v4, use_grad_enhanced_gp=True), True),
        "v5_spherical": (replace(v4, spherical_warp=True), True),
        "v5_msr": (replace(v4, use_msr_init=True), True),
        "v5_gadd_msraasp": (replace(v4, kernel="group_additive_matern32", multiscale_raasp=True), True),
        "v5_gadd_winh": (replace(v4, kernel="group_additive_matern32", use_winh_root_fallback=True), True),
        "v5_gadd_msraasp_winh": (
            replace(v4, kernel="group_additive_matern32", multiscale_raasp=True, use_winh_root_fallback=True),
            True,
        ),
        "v5_gadd_msraasp_grad": (
            replace(v4, kernel="group_additive_matern32", multiscale_raasp=True, use_grad_enhanced_gp=True),
            True,
        ),
        "v5_grad_winh": (replace(v4, use_grad_enhanced_gp=True, use_winh_root_fallback=True), True),
        "v5_gadd_grad_winh": (
            replace(v4, kernel="group_additive_matern32", use_grad_enhanced_gp=True, use_winh_root_fallback=True),
            True,
        ),
        "v5_gadd_msraasp_grad_winh": (
            replace(
                v4,
                kernel="group_additive_matern32",
                multiscale_raasp=True,
                use_grad_enhanced_gp=True,
                use_winh_root_fallback=True,
            ),
            True,
        ),
    }


def _worker_fixed_job(job: tuple[str, str, int]) -> dict[str, Any]:
    task_name, method, seed = job
    task = build_dev_tasks({task_name})[0]
    presets = build_dev_fixed_presets()
    rec = run_fixed_method(task, method, seed, presets)
    rec.pop("best_curve", None)
    return {"task": task_name, "method": method, "seed": seed, **rec}


def _worker_mf_job(job: tuple[str, str, int]) -> dict[str, Any]:
    task_name, method, seed = job
    if task_name == "dev_speedrun_hybrid_12d_8T":
        space = make_speedrun_hybrid_12d_space()
        total_steps = 80
        rungs = (10, 20, 40, 80)
        budget = 8 * total_steps

        def cfn(p, st, s0, s1, pruner=None):
            return run_speedrun_chunk(
                p,
                st,
                s0,
                s1,
                mode="hybrid_12d",
                total_steps=total_steps,
                use_telemetry=(method != "ftgp_mfpi_bb"),
                pruner=pruner,
            )
    elif task_name == "dev_nanogpt_muon_9d_12T":
        space = _make_nanogpt_muon_space()
        total_steps = 60
        rungs = (15, 30, 60)
        budget = 12 * total_steps

        def cfn(p, st, s0, s1, pruner=None):
            return _run_nanogpt_chunk(
                p, st, s0, s1, mode="muon", total_steps=total_steps, use_telemetry=(method != "ftgp_mfpi_bb")
            )
    else:
        raise ValueError(f"Unknown dev MF task: {task_name}")

    t0 = time.perf_counter()
    if method == "smac_mf":
        res = run_smac_mf(space, cfn, total_steps, rungs, budget, seed)
    elif method == "dehb":
        res = run_dehb(space, cfn, total_steps, rungs, budget, seed)
    elif method == "asha_tpe":
        res = run_asha_tpe(space, cfn, total_steps, rungs, budget, seed)
    elif method == "ifbo":
        res = run_ifbo_optional(space, cfn, total_steps, rungs, budget, seed)
    else:
        v4_cfg = make_prism_cfg(
            use_grad_enhanced_gp=False, use_winh_root_fallback=False, use_telemetry_aligned_transfer=False
        )
        kw: dict[str, Any] = {
            "rungs": rungs,
            "max_step_budget": budget,
            "n_init_configs": 4,
            "seed": seed + 100,
            "config": v4_cfg,
            "use_structured_gp": True,
            "use_safe_doe": True,
            "promo_divisor": 2,
            "n_dense_anchors": 5,
            "use_group_additive": False,
            "endgame_mult": 0.0,
            "use_telemetry_aligned_transfer": False,
        }
        if method == "v4_mf":
            pass
        elif method == "mf_group_add":
            kw["use_group_additive"] = True
        elif method == "mf_swersky":
            kw["fidelity_kernel"] = "swersky_decay"
        elif method == "mf_mes":
            kw["mf_acquisition"] = "mf_mes"
        elif method == "mf_mfpi_random":
            kw["mf_acquisition"] = "mfpi_random"
        elif method == "mf_endgame125":
            kw["endgame_mult"] = 1.25
        elif method == "mf_v5_fixed_cfg":
            kw["config"] = replace(
                v4_cfg, kernel="group_additive_matern32", multiscale_raasp=True, use_winh_root_fallback=True
            )
        elif method == "mf_swersky_mes":
            kw["fidelity_kernel"] = "swersky_decay"
            kw["mf_acquisition"] = "mf_mes"
        elif method == "mf_gadd_swersky_mes":
            kw["use_group_additive"] = True
            kw["fidelity_kernel"] = "swersky_decay"
            kw["mf_acquisition"] = "mf_mes"
        elif method == "mf_gadd_mfpi":
            kw["use_group_additive"] = True
            kw["mf_acquisition"] = "mfpi_random"
        elif method == "mf_gadd_endgame125":
            kw["use_group_additive"] = True
            kw["endgame_mult"] = 1.25
        elif method == "mf_grad_winh":
            kw["config"] = replace(v4_cfg, use_grad_enhanced_gp=True, use_winh_root_fallback=True)
        elif method == "mf_gadd_endgame125_grad":
            kw["use_group_additive"] = True
            kw["endgame_mult"] = 1.25
            kw["config"] = replace(v4_cfg, use_grad_enhanced_gp=True, use_winh_root_fallback=True)
        elif method == "mf_mes_endgame125_grad":
            kw["mf_acquisition"] = "mf_mes"
            kw["endgame_mult"] = 1.25
            kw["config"] = replace(v4_cfg, use_grad_enhanced_gp=True, use_winh_root_fallback=True)
        elif method == "ftgp_mfpi_bb":
            bb_cfg = make_prism_cfg(
                use_stability_gp=False,
                use_group_stability=False,
                use_telemetry_prior=False,
                use_curvature_prior=False,
                use_telemetry_proposals=False,
                use_hdiff_prior=False,
                use_safe_doe=False,
                early_telemetry_jump=False,
            )
            kw["config"] = bb_cfg
            kw["use_safe_doe"] = False
            kw["use_projected_ranking"] = False
            kw["use_early_diag_ranking"] = False
            kw["mf_acquisition"] = "mfpi_random"
        else:
            raise ValueError(f"Unknown MF method: {method}")
        runner = FreezeThawRunner(space, cfn, total_steps, **kw)
        res = runner.run()
    elapsed = time.perf_counter() - t0
    return {
        "task": task_name,
        "method": method,
        "seed": seed,
        "best_full_loss": float(res["best_full_loss"]),
        "steps_used": int(res["steps_used"]),
        "n_configs": int(res["n_configs"]),
        "n_full_completed": int(res["n_full_completed"]),
        "elapsed_s": float(elapsed),
    }


def _collect_prior_study(
    name: str,
    space: SearchSpace,
    eval_fn: Callable[[dict[str, float | int]], tuple[float, TrialTelemetry | None, bool]],
    n_pts: int,
    seed: int,
    *,
    invert: bool = False,
) -> PriorStudy:
    U = SobolEngine(space.dim, scramble=True, seed=seed).draw(n_pts).numpy().astype(np.float64)
    ys: list[float] = []
    tels: list[TrialTelemetry | None] = []
    for u in U:
        v, tel, _d = eval_fn(space.from_unit(u))
        ys.append(v)
        tels.append(tel)
    y_arr = np.asarray(ys, dtype=np.float64)
    if invert:
        fin = np.isfinite(y_arr)
        if np.any(fin):
            y_arr = np.where(fin, -y_arr, float(np.nanmin(y_arr[fin])) - 1.0)
    # Keep telemetries even when invert=True so adversarial_inverted tests rejection of BOTH raw and u2w_rms views.
    tels_out: list[TrialTelemetry | None] = tels
    log_bounds = {p.name: (math.log(p.low), math.log(p.high)) for p in space.params if p.log and p.high > p.low}
    return PriorStudy(
        names=list(space.names),
        X_unit=U,
        y=y_arr,
        name=name,
        telemetries=tels_out,
        roles=list(space.roles),
        groups=list(space.groups),
        log_bounds=log_bounds,
    )


def _build_transfer_prior(scenario: str) -> PriorStudy:
    sp_hyb = make_speedrun_hybrid_12d_space()
    sp_adam = make_speedrun_adamw_sibling_12d_space()
    if scenario == "d24_to_d48_nonmup":
        return _collect_prior_study(
            "d24_src",
            sp_hyb,
            lambda p: run_scaled_hybrid_chunk(p, d_model=24, n_layers=2, total_steps=40, non_mup_init_scale=1.0),
            n_pts=14,
            seed=901,
        )
    if scenario == "adamw_to_muon":
        return _collect_prior_study(
            "adamw_12d_src",
            sp_adam,
            lambda p: (lambda r: (r[0], r[2], r[3]))(
                run_speedrun_chunk(p, None, 0, 60, mode="adamw_sibling_12d", total_steps=60, use_telemetry=True)
            ),
            n_pts=14,
            seed=911,
        )
    if scenario == "adversarial_inverted":
        return _collect_prior_study(
            "adv_inv_src",
            sp_hyb,
            lambda p: (lambda r: (r[0], r[2], r[3]))(
                run_speedrun_chunk(p, None, 0, 40, mode="hybrid_12d", total_steps=40, proxy=True, use_telemetry=True)
            ),
            n_pts=14,
            seed=921,
            invert=True,
        )
    raise ValueError(f"Unknown transfer scenario: {scenario}")


def _worker_transfer_job(job: tuple[str, str, int, PriorStudy | None]) -> dict[str, Any]:
    scenario, method, seed, src = job
    sp_hyb = make_speedrun_hybrid_12d_space()
    sp_muon = _make_nanogpt_muon_space()
    if src is None:
        src = _build_transfer_prior(scenario)

    if scenario == "d24_to_d48_nonmup":
        target_space = sp_hyb

        def target_eval(p):
            return run_scaled_hybrid_chunk(p, d_model=48, n_layers=3, total_steps=60, non_mup_init_scale=2.0)

        n_trials = 14
        priors = [src]
    elif scenario == "adamw_to_muon":
        target_space = sp_muon

        def target_eval(p):
            r = _run_nanogpt_chunk(p, None, 0, 60, mode="muon", total_steps=60, use_telemetry=True)
            return r[0], r[2], r[3]

        n_trials = 14
        priors = [src]
    elif scenario == "adversarial_inverted":
        target_space = sp_hyb

        def target_eval(p):
            r = run_speedrun_chunk(p, None, 0, 80, mode="hybrid_12d", total_steps=80, use_telemetry=True)
            return r[0], r[2], r[3]

        n_trials = 14
        priors = [src]
    else:
        raise ValueError(f"Unknown transfer scenario: {scenario}")

    if method == "no_prior":
        cfg = make_prism_cfg(use_transfer_prior=False)
        opt = PrismBO(target_space, config=cfg, seed=seed + 100)
    elif method == "raw_RGPE":
        cfg = make_prism_cfg(use_transfer_prior=True, use_telemetry_aligned_transfer=False)
        opt = PrismBO(target_space, config=cfg, seed=seed + 100, prior_studies=priors)
    elif method == "TAT-RGPE":
        cfg = make_prism_cfg(use_transfer_prior=True, use_telemetry_aligned_transfer=True)
        opt = PrismBO(target_space, config=cfg, seed=seed + 100, prior_studies=priors)
    else:
        raise ValueError(f"Unknown transfer method: {method}")

    losses, wins, sms = [], [], []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        p = opt.suggest(1)[0]
        sms.append((time.perf_counter() - t0) * 1000.0)
        v, tel, _d = target_eval(p)
        opt.observe(p, v, telemetry=tel)
        losses.append(v)
        wins.append(math.isfinite(v) and v <= 2.95)
    weights = list(opt.transfer_prior.weights) if opt.transfer_prior is not None else []
    l_m = list(opt.transfer_prior.losses) if opt.transfer_prior is not None else []
    m = _compute_sota_metrics(losses, wins, 2.90, 2.55, 3.60, 5, sms)
    m.pop("best_curve", None)
    return {
        "scenario": scenario,
        "method": method,
        "seed": seed,
        "weights": weights,
        "losses_rgpe": l_m,
        **m,
    }


def _run_pool(worker_fn: Callable[[Any], Any], jobs: list[Any], workers: int) -> list[Any]:
    if workers <= 1:
        return [worker_fn(j) for j in jobs]
    ctx = multiprocessing.get_context("spawn")
    out: list[Any] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for res in ex.map(worker_fn, jobs):
            out.append(res)
    return out


# ---------------------------------------------------------------------------
# Phase 4: Strictly Held-Out Workers (gated behind --allow-heldout)
# ---------------------------------------------------------------------------


def build_ho_fixed_presets() -> dict[str, tuple[PrismBOConfig, bool]]:
    return {
        "prism_v5": (PrismBOConfig(), True),
        "prism_v4": (
            make_prism_cfg(
                use_grad_enhanced_gp=False,
                use_winh_root_fallback=False,
                use_telemetry_aligned_transfer=False,
            ),
            True,
        ),
        "prism_v5_bb": (
            make_prism_cfg(
                use_stability_gp=False,
                use_group_stability=False,
                use_telemetry_prior=False,
                use_curvature_prior=False,
                use_telemetry_proposals=False,
                use_hdiff_prior=False,
                use_safe_doe=False,
                early_telemetry_jump=False,
                use_winh_root_fallback=False,
                use_grad_enhanced_gp=False,
                use_telemetry_aligned_transfer=False,
            ),
            False,
        ),
    }


def _worker_ho_fixed_job(job: tuple[str, str, int]) -> dict[str, Any]:
    task_name, method, seed = job
    tasks = [t for t in build_heldout_tasks(allow_heldout=True) if t.name == task_name]
    if not tasks:
        raise ValueError(f"Unknown held-out task: {task_name}")
    rec = run_fixed_method(tasks[0], method, seed, build_ho_fixed_presets())
    rec.pop("best_curve", None)
    return {"task": task_name, "method": method, "seed": seed, **rec}


def _worker_ho_mf_job(job: tuple[str, str, int]) -> dict[str, Any]:
    task_name, method, seed = job
    if task_name == "ho_speedrun_triple_14d_8T":
        space = make_speedrun_triple_opt_14d_space()
        total_steps = 80
        rungs = (10, 20, 40, 80)
        budget = 8 * total_steps

        def cfn(p, st, s0, s1, pruner=None):
            return run_speedrun_chunk(
                p,
                st,
                s0,
                s1,
                mode="triple_opt_14d",
                total_steps=total_steps,
                use_telemetry=(method != "ftgp_mfpi_bb"),
                pruner=pruner,
            )
    elif task_name == "ho_nanogpt_soap_muon_12d_8T":
        space = make_ho_nanogpt_soap_muon_12d_space()
        total_steps = 60
        rungs = (15, 30, 60)
        budget = 8 * total_steps

        def cfn(p, st, s0, s1, pruner=None):
            return run_ho_soap_chunk(p, st, s0, s1, total_steps=total_steps, use_telemetry=(method != "ftgp_mfpi_bb"))
    else:
        raise ValueError(f"Unknown held-out MF task: {task_name}")

    t0 = time.perf_counter()
    if method == "smac_mf":
        res = run_smac_mf(space, cfn, total_steps, rungs, budget, seed)
    elif method == "dehb":
        res = run_dehb(space, cfn, total_steps, rungs, budget, seed)
    elif method == "asha_tpe":
        res = run_asha_tpe(space, cfn, total_steps, rungs, budget, seed)
    elif method == "prism_v5_full":
        n_full = budget // total_steps
        opt = PrismBO(space, seed=seed + 100)
        best_full = float("inf")
        n_comp = 0
        for _ in range(n_full):
            p = opt.suggest(1)[0]
            v, _st, tel, div = cfn(p, None, 0, total_steps)
            opt.observe(p, v, telemetry=tel)
            if not div and math.isfinite(v):
                n_comp += 1
                best_full = min(best_full, float(v))
        res = {
            "best_full_loss": best_full,
            "steps_used": n_full * total_steps,
            "n_configs": n_full,
            "n_full_completed": n_comp,
        }
    elif method == "prism_v5_mf":
        res = FreezeThawRunner(
            space,
            cfn,
            total_steps,
            rungs=rungs,
            max_step_budget=budget,
            n_init_configs=4,
            seed=seed + 100,
        ).run()
    elif method == "prism_v4_mf":
        v4_cfg = make_prism_cfg(
            use_grad_enhanced_gp=False,
            use_winh_root_fallback=False,
            use_telemetry_aligned_transfer=False,
        )
        res = FreezeThawRunner(
            space,
            cfn,
            total_steps,
            rungs=rungs,
            max_step_budget=budget,
            n_init_configs=4,
            seed=seed + 100,
            config=v4_cfg,
            use_group_additive=False,
            endgame_mult=0.0,
            use_telemetry_aligned_transfer=False,
        ).run()
    elif method == "ftgp_mfpi_bb":
        bb_cfg = make_prism_cfg(
            use_stability_gp=False,
            use_group_stability=False,
            use_telemetry_prior=False,
            use_curvature_prior=False,
            use_telemetry_proposals=False,
            use_hdiff_prior=False,
            use_safe_doe=False,
            early_telemetry_jump=False,
            use_winh_root_fallback=False,
            use_grad_enhanced_gp=False,
            use_telemetry_aligned_transfer=False,
        )
        res = FreezeThawRunner(
            space,
            cfn,
            total_steps,
            rungs=rungs,
            max_step_budget=budget,
            n_init_configs=4,
            seed=seed + 100,
            config=bb_cfg,
            use_group_additive=False,
            endgame_mult=0.0,
            use_safe_doe=False,
            use_projected_ranking=False,
            use_early_diag_ranking=False,
            mf_acquisition="mfpi_random",
            use_telemetry_aligned_transfer=False,
        ).run()
    else:
        raise ValueError(f"Unknown held-out MF method: {method}")
    return {
        "task": task_name,
        "method": method,
        "seed": seed,
        "best_full_loss": float(res["best_full_loss"]),
        "steps_used": int(res["steps_used"]),
        "n_configs": int(res["n_configs"]),
        "n_full_completed": int(res["n_full_completed"]),
        "elapsed_s": float(time.perf_counter() - t0),
    }


def _build_ho_transfer_prior(scenario: str) -> PriorStudy:
    if scenario == "ho_transfer_scale_d32_to_d64":
        return _collect_prior_study(
            "d32_src",
            make_speedrun_hybrid_12d_space(),
            lambda p: run_scaled_hybrid_chunk(p, d_model=32, n_layers=2, total_steps=40, non_mup_init_scale=1.0),
            n_pts=14,
            seed=951,
        )
    if scenario == "ho_transfer_opt_muon_to_soap":
        return _collect_prior_study(
            "muon_9d_src",
            _make_nanogpt_muon_space(),
            lambda p: (lambda r: (r[0], r[2], r[3]))(
                _run_nanogpt_chunk(p, None, 0, 60, mode="muon", total_steps=60, use_telemetry=True)
            ),
            n_pts=14,
            seed=961,
        )
    raise ValueError(f"Unknown held-out transfer scenario: {scenario}")


def _worker_ho_transfer_job(job: tuple[str, str, int, PriorStudy | None]) -> dict[str, Any]:
    scenario, method, seed, src = job
    if src is None:
        src = _build_ho_transfer_prior(scenario)
    if scenario == "ho_transfer_scale_d32_to_d64":
        target_space = make_speedrun_hybrid_12d_space()

        def target_eval(p):
            return run_scaled_hybrid_chunk(p, d_model=64, n_layers=3, total_steps=60, non_mup_init_scale=2.0)

        n_trials = 14
        target, floor, ref_worst = 2.90, 2.55, 3.60
    elif scenario == "ho_transfer_opt_muon_to_soap":
        target_space = make_ho_nanogpt_soap_muon_12d_space()

        def target_eval(p):
            r = run_ho_soap_chunk(p, None, 0, 60, total_steps=60, use_telemetry=True)
            return r[0], r[2], r[3]

        n_trials = 14
        target, floor, ref_worst = 2.75, 2.50, 3.60
    else:
        raise ValueError(f"Unknown held-out transfer scenario: {scenario}")

    if method == "no_prior":
        cfg = make_prism_cfg(use_transfer_prior=False)
        opt = PrismBO(target_space, config=cfg, seed=seed + 100)
    elif method == "raw_RGPE":
        cfg = make_prism_cfg(use_transfer_prior=True, use_telemetry_aligned_transfer=False)
        opt = PrismBO(target_space, config=cfg, seed=seed + 100, prior_studies=[src])
    elif method == "TAT-RGPE":
        cfg = make_prism_cfg(use_transfer_prior=True, use_telemetry_aligned_transfer=True)
        opt = PrismBO(target_space, config=cfg, seed=seed + 100, prior_studies=[src])
    else:
        raise ValueError(f"Unknown transfer method: {method}")

    losses, wins, sms = [], [], []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        p = opt.suggest(1)[0]
        sms.append((time.perf_counter() - t0) * 1000.0)
        v, tel, _d = target_eval(p)
        opt.observe(p, v, telemetry=tel)
        losses.append(v)
        wins.append(math.isfinite(v) and v <= target)
    weights = list(opt.transfer_prior.weights) if opt.transfer_prior is not None else []
    l_m = list(opt.transfer_prior.losses) if opt.transfer_prior is not None else []
    m = _compute_sota_metrics(losses, wins, target, floor, ref_worst, 5, sms)
    m.pop("best_curve", None)
    return {"scenario": scenario, "method": method, "seed": seed, "weights": weights, "losses_rgpe": l_m, **m}


def _summarize_mf_rows(
    rows: list[dict[str, Any]], tasks: list[str], methods: list[str], ref_method: str | None = None
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for t in tasks:
        summary[t] = {}
        ref_by_seed = (
            {r["seed"]: r["best_full_loss"] for r in rows if r["task"] == t and r["method"] == ref_method}
            if ref_method
            else {}
        )
        for m in methods:
            rs = [r for r in rows if r["task"] == t and r["method"] == m]
            vals = [r["best_full_loss"] for r in rs if math.isfinite(r["best_full_loss"])]
            p_val = float("nan")
            if ref_method and m != ref_method and ref_by_seed:
                pairs_a, pairs_b = [], []
                for r in rs:
                    if (
                        r["seed"] in ref_by_seed
                        and math.isfinite(r["best_full_loss"])
                        and math.isfinite(ref_by_seed[r["seed"]])
                    ):
                        pairs_a.append(float(r["best_full_loss"]))
                        pairs_b.append(float(ref_by_seed[r["seed"]]))
                if pairs_a:
                    p_val = _safe_wilcoxon(pairs_a, pairs_b)
            summary[t][m] = {
                "mean": float(np.mean(vals)) if vals else float("inf"),
                "std": float(np.std(vals)) if vals else float("nan"),
                "med": float(np.median(vals)) if vals else float("inf"),
                "n_finite": len(vals),
                "n_configs": float(np.mean([r["n_configs"] for r in rs])) if rs else 0.0,
                "n_full": float(np.mean([r["n_full_completed"] for r in rs])) if rs else 0.0,
                "steps_used": float(np.mean([r["steps_used"] for r in rs])) if rs else 0.0,
                "wilcoxon_p_vs_ref": p_val,
            }
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="PrismBO v5 SOTA benchmark & ablation harness")
    parser.add_argument(
        "--mode", required=True, choices=["probe_v5", "ablate_fixed", "ablate_mf", "ablate_transfer", "heldout"]
    )
    parser.add_argument("--submode", default="fixed", choices=["fixed", "mf", "transfer"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--methods", type=str, default="")
    parser.add_argument("--tasks", type=str, default="")
    parser.add_argument("--allow-heldout", action="store_true")
    args = parser.parse_args()

    if args.mode == "probe_v5":
        res = run_signal_probe_v5(args.out)
        print(json.dumps(res, indent=2))
        return

    if args.mode == "heldout":
        if not args.allow_heldout:
            raise PermissionError("Refusing to run held-out suite without --allow-heldout.")
        t0 = time.perf_counter()
        if args.submode == "fixed":
            default_tasks = [t.name for t in build_heldout_tasks(allow_heldout=True)]
            default_methods = [
                "prism_v5",
                "prism_v4",
                "prism_v5_bb",
                "botorch_dsp",
                "smac_hpo",
                "msr_2025",
                "spherical_lin_2025",
                "hebo",
                "tpe",
                "sobol",
            ]
            tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or default_tasks
            methods = [m.strip() for m in args.methods.split(",") if m.strip()] or default_methods
            jobs = [(t, m, s) for t in tasks for m in methods for s in range(args.seeds)]
            rows = _run_pool(_worker_ho_fixed_job, jobs, args.workers)
            agg = _summarize_fixed_results(
                rows, methods, tasks, ref_method="prism_v5" if "prism_v5" in methods else None
            )
            payload = {
                "mode": args.mode,
                "submode": args.submode,
                "seeds": args.seeds,
                "tasks": tasks,
                "methods": methods,
                "elapsed_s": time.perf_counter() - t0,
                **agg,
                "rows": rows,
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2))
            print(f"Saved {args.out} ({payload['elapsed_s']:.1f}s)")
            for m, st in agg["summary"].items():
                print(
                    f"  {m:20s} AULC={st['aulc']:.4f} FinReg={st['final_regret']:.4f} CSF={st['csf']:.4f} Feas={st['feasible_rate']:.3f} Rank={st['mean_rank']:.2f} ms={st['suggest_ms']:.1f} p={st.get('wilcoxon_p_vs_ref', float('nan')):.4f}"
                )
            return
        if args.submode == "mf":
            default_tasks = ["ho_speedrun_triple_14d_8T", "ho_nanogpt_soap_muon_12d_8T"]
            default_methods = [
                "prism_v5_mf",
                "prism_v4_mf",
                "prism_v5_full",
                "ftgp_mfpi_bb",
                "smac_mf",
                "dehb",
                "asha_tpe",
            ]
            tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or default_tasks
            methods = [m.strip() for m in args.methods.split(",") if m.strip()] or default_methods
            jobs = [(t, m, s) for t in tasks for m in methods for s in range(args.seeds)]
            rows = _run_pool(_worker_ho_mf_job, jobs, args.workers)
            summary = _summarize_mf_rows(
                rows, tasks, methods, ref_method="prism_v5_mf" if "prism_v5_mf" in methods else None
            )
            payload = {
                "mode": args.mode,
                "submode": args.submode,
                "seeds": args.seeds,
                "tasks": tasks,
                "methods": methods,
                "elapsed_s": time.perf_counter() - t0,
                "summary": summary,
                "rows": rows,
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2))
            print(f"Saved {args.out} ({payload['elapsed_s']:.1f}s)")
            for t in tasks:
                print(f"Task: {t}")
                for m, st in summary[t].items():
                    print(
                        f"  {m:16s} mean={st['mean']:.4f} ± {st['std']:.4f} med={st['med']:.4f} cfg={st['n_configs']:.1f} full={st['n_full']:.1f} steps={st['steps_used']:.0f} p={st['wilcoxon_p_vs_ref']:.4f}"
                    )
            return
        if args.submode == "transfer":
            default_sc = ["ho_transfer_scale_d32_to_d64", "ho_transfer_opt_muon_to_soap"]
            default_methods = ["no_prior", "raw_RGPE", "TAT-RGPE"]
            scenarios = [t.strip() for t in args.tasks.split(",") if t.strip()] or default_sc
            methods = [m.strip() for m in args.methods.split(",") if m.strip()] or default_methods
            prior_list = _run_pool(_build_ho_transfer_prior, scenarios, min(args.workers, len(scenarios)))
            priors_by_sc = dict(zip(scenarios, prior_list))
            jobs = [(sc, m, s, priors_by_sc[sc]) for sc in scenarios for m in methods for s in range(args.seeds)]
            rows = _run_pool(_worker_ho_transfer_job, jobs, args.workers)
            summary = {}
            for sc in scenarios:
                summary[sc] = {}
                base_vals = [
                    r["best_final"]
                    for r in rows
                    if r["scenario"] == sc and r["method"] == "no_prior" and math.isfinite(r["best_final"])
                ]
                base_mean = float(np.mean(base_vals)) if base_vals else float("inf")
                for m in methods:
                    rs = [r for r in rows if r["scenario"] == sc and r["method"] == m]
                    vals = [r["best_final"] for r in rs if math.isfinite(r["best_final"])]
                    mean_v = float(np.mean(vals)) if vals else float("inf")
                    summary[sc][m] = {
                        "best_final_mean": mean_v,
                        "best_final_std": float(np.std(vals)) if vals else float("nan"),
                        "aulc_mean": float(np.mean([r["aulc"] for r in rs])),
                        "transfer_gain": base_mean - mean_v
                        if (math.isfinite(base_mean) and math.isfinite(mean_v))
                        else 0.0,
                        "avg_weights": [
                            float(np.mean([r["weights"][k] for r in rs if len(r["weights"]) > k]))
                            for k in range(max((len(r["weights"]) for r in rs), default=0))
                        ],
                    }
            payload = {
                "mode": args.mode,
                "submode": args.submode,
                "seeds": args.seeds,
                "scenarios": scenarios,
                "methods": methods,
                "elapsed_s": time.perf_counter() - t0,
                "summary": summary,
                "rows": rows,
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2))
            print(f"Saved {args.out} ({payload['elapsed_s']:.1f}s)")
            for sc in scenarios:
                print(f"Scenario: {sc}")
                for m, st in summary[sc].items():
                    print(
                        f"  {m:12s} best={st['best_final_mean']:.4f} ± {st['best_final_std']:.4f} AULC={st['aulc_mean']:.4f} gain={st['transfer_gain']:+.4f} w={[round(x, 2) for x in st['avg_weights']]}"
                    )
            return

    if args.mode == "ablate_fixed":
        default_tasks = [
            "dev_speedrun_hybrid_12d",
            "dev_eos_multiopt_16d",
            "dev_nanogpt_muon_9d",
            "dev_lb_ill_cond",
            "dev_lb_rosenbrock",
            "dev_hartmann6",
            "dev_active_embed16",
        ]
        default_methods = [
            "v4_base",
            "v5_group_add",
            "v5_multiscale_raasp",
            "v5_winh_root",
            "v5_grad_gp",
            "v5_spherical",
            "v5_msr",
            "botorch_dsp",
            "hebo",
            "v5_gadd_msraasp",
            "v5_gadd_winh",
            "v5_gadd_msraasp_winh",
        ]
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or default_tasks
        methods = [m.strip() for m in args.methods.split(",") if m.strip()] or default_methods
        jobs = [(t, m, s) for t in tasks for m in methods for s in range(args.seeds)]
        t0 = time.perf_counter()
        rows = _run_pool(_worker_fixed_job, jobs, args.workers)
        agg = _summarize_fixed_results(rows, methods, tasks, ref_method="v4_base" if "v4_base" in methods else None)
        payload = {
            "mode": args.mode,
            "seeds": args.seeds,
            "tasks": tasks,
            "methods": methods,
            "elapsed_s": time.perf_counter() - t0,
            **agg,
            "rows": rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))
        print(f"Saved {args.out} ({payload['elapsed_s']:.1f}s)")
        for m, st in agg["summary"].items():
            print(
                f"  {m:24s} AULC={st['aulc']:.4f} FinReg={st['final_regret']:.4f} CSF={st['csf']:.4f} Feas={st['feasible_rate']:.3f} Rank={st['mean_rank']:.2f} ms={st['suggest_ms']:.1f} p={st.get('wilcoxon_p_vs_ref', float('nan')):.4f}"
            )
        return

    if args.mode == "ablate_mf":
        default_tasks = ["dev_speedrun_hybrid_12d_8T", "dev_nanogpt_muon_9d_12T"]
        default_methods = [
            "v4_mf",
            "mf_group_add",
            "mf_swersky",
            "mf_mes",
            "mf_mfpi_random",
            "mf_endgame125",
            "mf_v5_fixed_cfg",
            "ftgp_mfpi_bb",
            "dehb",
            "smac_mf",
            "asha_tpe",
        ]
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or default_tasks
        methods = [m.strip() for m in args.methods.split(",") if m.strip()] or default_methods
        jobs = [(t, m, s) for t in tasks for m in methods for s in range(args.seeds)]
        t0 = time.perf_counter()
        rows = _run_pool(_worker_mf_job, jobs, args.workers)
        summary: dict[str, Any] = {}
        for t in tasks:
            summary[t] = {}
            for m in methods:
                rs = [r for r in rows if r["task"] == t and r["method"] == m]
                vals = [r["best_full_loss"] for r in rs if math.isfinite(r["best_full_loss"])]
                summary[t][m] = {
                    "mean": float(np.mean(vals)) if vals else float("inf"),
                    "std": float(np.std(vals)) if vals else float("nan"),
                    "med": float(np.median(vals)) if vals else float("inf"),
                    "n_finite": len(vals),
                    "n_configs": float(np.mean([r["n_configs"] for r in rs])) if rs else 0.0,
                    "n_full": float(np.mean([r["n_full_completed"] for r in rs])) if rs else 0.0,
                    "steps_used": float(np.mean([r["steps_used"] for r in rs])) if rs else 0.0,
                }
        payload = {
            "mode": args.mode,
            "seeds": args.seeds,
            "tasks": tasks,
            "methods": methods,
            "elapsed_s": time.perf_counter() - t0,
            "summary": summary,
            "rows": rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))
        print(f"Saved {args.out} ({payload['elapsed_s']:.1f}s)")
        for t in tasks:
            print(f"Task: {t}")
            for m, st in summary[t].items():
                print(
                    f"  {m:20s} mean={st['mean']:.4f} ± {st['std']:.4f} med={st['med']:.4f} cfg={st['n_configs']:.1f} full={st['n_full']:.1f} steps={st['steps_used']:.0f}"
                )
        return

    if args.mode == "ablate_transfer":
        scenarios = ["d24_to_d48_nonmup", "adamw_to_muon", "adversarial_inverted"]
        methods = ["no_prior", "raw_RGPE", "TAT-RGPE"]
        t0 = time.perf_counter()
        prior_list = _run_pool(_build_transfer_prior, scenarios, min(args.workers, len(scenarios)))
        priors_by_sc = dict(zip(scenarios, prior_list))
        jobs = [(sc, m, s, priors_by_sc[sc]) for sc in scenarios for m in methods for s in range(args.seeds)]
        rows = _run_pool(_worker_transfer_job, jobs, args.workers)
        summary = {}
        for sc in scenarios:
            summary[sc] = {}
            base_vals = [
                r["best_final"]
                for r in rows
                if r["scenario"] == sc and r["method"] == "no_prior" and math.isfinite(r["best_final"])
            ]
            base_mean = float(np.mean(base_vals)) if base_vals else float("inf")
            for m in methods:
                rs = [r for r in rows if r["scenario"] == sc and r["method"] == m]
                vals = [r["best_final"] for r in rs if math.isfinite(r["best_final"])]
                mean_v = float(np.mean(vals)) if vals else float("inf")
                summary[sc][m] = {
                    "best_final_mean": mean_v,
                    "best_final_std": float(np.std(vals)) if vals else float("nan"),
                    "aulc_mean": float(np.mean([r["aulc"] for r in rs])),
                    "transfer_gain": base_mean - mean_v
                    if (math.isfinite(base_mean) and math.isfinite(mean_v))
                    else 0.0,
                    "avg_weights": [
                        float(np.mean([r["weights"][k] for r in rs if len(r["weights"]) > k]))
                        for k in range(max((len(r["weights"]) for r in rs), default=0))
                    ],
                }
        payload = {
            "mode": args.mode,
            "seeds": args.seeds,
            "elapsed_s": time.perf_counter() - t0,
            "summary": summary,
            "rows": rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))
        print(f"Saved {args.out} ({payload['elapsed_s']:.1f}s)")
        for sc in scenarios:
            print(f"Scenario: {sc}")
            for m, st in summary[sc].items():
                print(
                    f"  {m:12s} best={st['best_final_mean']:.4f} ± {st['best_final_std']:.4f} AULC={st['aulc_mean']:.4f} gain={st['transfer_gain']:+.4f} w={[round(x, 2) for x in st['avg_weights']]}"
                )


if __name__ == "__main__":
    main()
