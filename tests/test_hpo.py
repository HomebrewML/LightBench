"""Comprehensive unit and end-to-end integration tests for PrismBO and LightBench HPO."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import heavyball
import numpy as np
import optuna
import pytest
import torch
from scipy.optimize import check_grad
from scipy.stats import norm
from torch import nn

import lightbench
from lightbench import beale, ill_conditioned, layer_wise_scale, rosenbrock
from lightbench.hpo import (
    ExactGPModel,
    FreezeThawRunner,
    ParamSpec,
    PrismBO,
    PrismBOConfig,
    PrismBOSampler,
    SearchSpace,
    TargetWarper,
    TelemetryTracker,
    infer_role_and_group,
    log_ei_max,
    log_ei_min,
)
from lightbench.hpo.acquisition import log_ei_min_and_grad_np, log_ei_min_np
from lightbench.utils import Objective, _active_hparam_names, get_optim, loss_win_condition, trial

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Registry safety & SearchSpace
# ---------------------------------------------------------------------------


def test_hpo_subpackage_not_in_available():
    assert "hpo" not in lightbench.available()


def test_search_space_roundtrip_and_optuna():
    sp = SearchSpace(
        [
            ParamSpec("embed_lr", 1e-5, 1e-1, log=True, role="lr", group="embed"),
            ParamSpec("attn_lr", 1e-4, 1.0, log=True, role="lr", group="attn"),
            ParamSpec("alpha", -2.0, 3.0, log=False, role="generic"),
            ParamSpec("layers", 2, 10, is_int=True, step=2, role="generic"),
            ParamSpec("fixed", 0.5, 0.5, role="generic"),
        ]
    )
    rng = np.random.default_rng(7)
    for _ in range(25):
        u = rng.random(sp.dim)
        raw = sp.from_unit(u)
        assert raw["layers"] in (2, 4, 6, 8, 10)
        assert raw["fixed"] == 0.5
        u2 = sp.to_unit(raw)
        assert np.allclose(u[:3], u2[:3], atol=1e-10)
        assert u2[4] == 0.5

    opt_dists = sp.to_optuna()
    sp_back = SearchSpace.from_optuna(opt_dists)
    assert sp_back.names == sp.names
    assert sp_back.lr_group_indices() == [(0, "embed"), (1, "attn")]

    assert infer_role_and_group("lr") == ("lr", "all")
    assert infer_role_and_group("mlp_lr") == ("lr", "mlp")
    assert infer_role_and_group("1mbeta1") == ("1mbeta1", None)
    assert infer_role_and_group("1mshampoo_beta") == ("1mbeta2", None)
    assert infer_role_and_group("weight_decay") == ("weight_decay", None)


# ---------------------------------------------------------------------------
# 2. Numerically exact LogEI (PyTorch & NumPy) + gradients
# ---------------------------------------------------------------------------


def test_log_ei_accuracy_and_gradients():
    zs = np.array([-100.0, -35.0, -20.5, -19.5, -5.0, -1.1, -0.9, 0.0, 1.5, 5.0, 10.0], dtype=np.float64)
    sigma = 0.7
    best_f = 0.0
    mu = best_f - zs * sigma  # so (best_f - mu) / sigma == z

    # Reference via scipy.stats.norm (for moderate z where float64 EI > 0).
    ei_ref = sigma * (norm.pdf(zs) + zs * norm.cdf(zs))
    log_ei_torch = log_ei_min(
        torch.tensor(mu, dtype=torch.float64),
        torch.full_like(torch.tensor(mu), sigma),
        best_f,
    ).numpy()
    log_ei_np = log_ei_min_np(mu, np.full_like(mu, sigma), best_f)

    assert np.all(np.isfinite(log_ei_torch))
    assert np.all(np.isfinite(log_ei_np))
    assert np.allclose(log_ei_torch, log_ei_np, atol=1e-6, rtol=1e-6)
    mod = zs >= -10.0
    assert np.allclose(log_ei_np[mod], np.log(ei_ref[mod]), atol=1e-7)

    # Check strictly monotone increasing in z across extreme negative tail.
    assert np.all(np.diff(log_ei_np) > 0.0)

    # Verify log_ei_max symmetry.
    log_max = log_ei_max(
        torch.tensor(-mu, dtype=torch.float64),
        torch.full_like(torch.tensor(mu), sigma),
        -best_f,
    ).numpy()
    assert np.allclose(log_max, log_ei_np, atol=1e-10)

    # Verify PyTorch autograd finite and non-NaN even at z = -100.
    mu_t = torch.tensor(mu, dtype=torch.float64, requires_grad=True)
    sd_t = torch.full_like(mu_t, sigma, requires_grad=True)
    loss = log_ei_min(mu_t, sd_t, best_f).sum()
    loss.backward()
    assert mu_t.grad is not None and torch.all(torch.isfinite(mu_t.grad))
    assert sd_t.grad is not None and torch.all(torch.isfinite(sd_t.grad))

    # Verify analytical NumPy gradient vs central finite differences.
    eps = 1e-6
    for z in (-35.0, -10.0, -1.0, 0.2, 3.0):
        m = best_f - z * sigma
        dmu = np.array([1.3, -0.7])
        dsd = np.array([-0.4, 0.9])
        val, grad = log_ei_min_and_grad_np(m, sigma, dmu, dsd, best_f)
        assert math.isfinite(val) and np.all(np.isfinite(grad))
        fd = np.zeros(2)
        for k in range(2):
            v_p = float(log_ei_min_np(np.array([m + eps * dmu[k]]), np.array([sigma + eps * dsd[k]]), best_f)[0])
            v_m = float(log_ei_min_np(np.array([m - eps * dmu[k]]), np.array([sigma - eps * dsd[k]]), best_f)[0])
            fd[k] = (v_p - v_m) / (2.0 * eps)
        assert np.allclose(grad, fd, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. TargetWarper
# ---------------------------------------------------------------------------


def test_target_warper_power_auto_and_modes():
    pos_decades = np.array([2872.0, 4.69, 9.25e-5, 8.78e-10], dtype=np.float64)
    z_pa = TargetWarper("power_auto").fit_transform(pos_decades)
    assert np.all(np.isfinite(z_pa))
    assert np.all(np.diff(z_pa) < -0.5)  # strictly preserves multi-decade separation

    signed = np.array([-3.3, -1.0, 0.2, 5.0], dtype=np.float64)
    for mode in ("power_auto", "log_auto", "shifted_log", "yeo_johnson", "rank_gauss"):
        z = TargetWarper(mode).fit_transform(signed)
        assert z.shape == signed.shape
        assert np.all(np.isfinite(z))
        assert np.all(np.diff(z) > 0.0)


# ---------------------------------------------------------------------------
# 4. ExactGPModel: all 5 kernels, gradients, Hvarfner mode, jitter recovery
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kernel",
    ["matern52", "matern32", "iso_matern52", "matern52_linear", "focused_matern52"],
)
def test_exact_gp_predictive_gradients_all_kernels(kernel: str):
    rng = np.random.default_rng(42)
    X = rng.random((12, 4))
    y = np.sin(3.0 * X[:, 0]) + 0.5 * X[:, 1] ** 2 - 0.2 * X[:, 2]
    gp = ExactGPModel(
        kernel=kernel,
        focus_dim=0 if kernel == "focused_matern52" else None,
        n_restarts=1,
        max_iter=20,
        seed=0,
    ).fit(X, y, standardize_y=True)

    x0 = np.array([0.37, 0.61, 0.23, 0.82], dtype=np.float64)
    mu, sd, _dmu, _dsd = gp.predict_and_grad_np(x0)
    assert math.isfinite(mu) and math.isfinite(sd) and sd > 0.0

    def f_mu(x):
        return float(gp.predict_np(x.reshape(1, -1))[0][0])

    def g_mu(x):
        return gp.predict_and_grad_np(x)[2]

    def f_sd(x):
        return float(gp.predict_np(x.reshape(1, -1))[1][0])

    def g_sd(x):
        return gp.predict_and_grad_np(x)[3]

    assert check_grad(f_mu, g_mu, x0) < 1e-5
    assert check_grad(f_sd, g_sd, x0) < 1e-5


def test_exact_gp_hvarfner_mode_and_jitter_recovery():
    gp = ExactGPModel(kernel="matern52", use_hvarfner_prior=True, fix_outputscale=True)
    loc, sigma = gp._effective_ell_prior_np(6)
    mode = math.exp(float(loc[0]) - sigma * sigma)
    # At D=6, BoTorch Hvarfner mode exp(sqrt(2) + 0.5*log(6) - 3) ~ 0.50.
    assert 0.45 <= mode <= 0.55

    # Duplicate rows must recover cleanly via jitter ladder without crashing.
    X_dup = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.2, 0.8]])
    y_dup = np.array([1.0, 1.0, 1.0, 0.5])
    gp.fit(X_dup, y_dup, standardize_y=True)
    mu, sd = gp.predict_np(np.array([[0.5, 0.5], [0.9, 0.1]]))
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(sd))


# ---------------------------------------------------------------------------
# 5. TelemetryTracker: HeavyBall closure, NanoGPT hypergrad, Rosenbrock spike, blame
# ---------------------------------------------------------------------------


def test_telemetry_heavyball_closure_and_rosenbrock_spike():
    # Verify capture_grads() works inside HeavyBall closure (which clears p.grad inside step()).
    model = rosenbrock.Model((-7, -4)).double()
    opt = get_optim("AdamW", model.parameters(), lr=74.35, betas=(1 - 0.608, 1 - 0.0006))
    tracker = TelemetryTracker(opt, max_steps=100)
    best_loss = float("inf")
    for _ in range(100):
        tracker.before_step()

        def _closure():
            loss = model()
            loss.backward()
            tracker.capture_grads()
            return loss

        loss = opt.step(_closure)
        lv = float(loss.detach().item())
        best_loss = min(best_loss, lv)
        tracker.after_step(lv)
        opt.zero_grad()

    tel = tracker.finalize(diverged=False)
    assert best_loss < 1e-8
    assert not tel.diverged
    assert tel.stability_margin > 0.0
    gd = next(iter(tel.groups.values()))
    assert gd.n_pairs > 0
    assert not gd.exploded
    assert gd.group_stability_margin > 0.0
    assert gd.hypergrad_alignment_mean < 0.0


def test_telemetry_nanogpt_hypergrad_sign_and_crash_blame():
    from scripts import hpo_benchmark as hb

    # Low vs high uniform LR on MiniNanoGPT AdamW.
    space = hb._make_nanogpt_adamw_space()
    low_p = {n: (1e-5 if n.endswith("_lr") else 0.1 if n == "1mbeta1" else 0.05 if n == "1mbeta2" else 0.01) for n in space.names}
    high_p = {n: (0.5 if n.endswith("_lr") else 0.1 if n == "1mbeta1" else 0.05 if n == "1mbeta2" else 0.01) for n in space.names}

    _, _, tel_low, div_low = hb._run_nanogpt_chunk(low_p, None, 0, 20, mode="adamw", total_steps=20, use_telemetry=True)
    _, _, tel_high, div_high = hb._run_nanogpt_chunk(high_p, None, 0, 20, mode="adamw", total_steps=20, use_telemetry=True)
    assert not div_low and tel_low is not None
    assert tel_high is not None
    assert tel_low.global_diagnostic < 0.0
    assert tel_high.global_diagnostic > tel_low.global_diagnostic
    if div_high:
        assert tel_high.stability_margin < 0.0

    # Multi-group crash blame attribution: inject NaN grad in group "bad".
    p_ok = nn.Parameter(torch.ones(4))
    p_bad = nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW([{"params": [p_ok], "lr": 1e-3, "name": "ok"}, {"params": [p_bad], "lr": 1.0, "name": "bad"}])
    tracker = TelemetryTracker(opt, max_steps=10)
    tracker.before_step()
    p_ok.grad = torch.ones(4) * 0.01
    p_bad.grad = torch.tensor([float("nan"), 1.0, 1.0, 1.0])
    tracker.capture_grads()
    tracker.after_step(float("nan"))
    tel_crash = tracker.finalize(diverged=True)
    assert tel_crash.diverged
    assert tel_crash.blame_groups == ["bad"]
    assert tel_crash.groups["bad"].lr_diagnostic == 3.0
    assert tel_crash.groups["bad"].group_stability_margin < 0.0


# ---------------------------------------------------------------------------
# 6. PrismBO, PrismBOSampler, FreezeThawRunner
# ---------------------------------------------------------------------------


def test_prismbo_determinism_nan_escape_and_batch():
    sp = SearchSpace([ParamSpec("x0", 0.0, 1.0), ParamSpec("x1", 0.0, 1.0), ParamSpec("x2", 0.0, 1.0)])
    cfg = PrismBOConfig(gp_restarts=1, gp_max_iter=20, n_acq_restarts=2, n_global_cands=256, n_local_cands=128)

    o1 = PrismBO(sp, config=cfg, seed=123)
    o2 = PrismBO(sp, config=cfg, seed=123)
    for _ in range(6):
        p1, p2 = o1.suggest(1)[0], o2.suggest(1)[0]
        assert p1 == p2
        y = float((p1["x0"] - 0.3) ** 2 + (p1["x1"] - 0.7) ** 2 + (p1["x2"] - 0.2) ** 2)
        o1.observe(p1, y)
        o2.observe(p2, y)

    # All-diverged escape must still return finite diverse candidates.
    o_nan = PrismBO(sp, config=cfg, seed=5)
    for _ in range(5):
        p = o_nan.ask()
        o_nan.tell(p, float("nan"))
    batch = o_nan.suggest(3)
    assert len(batch) == 3
    U = sp.to_unit_batch(batch)
    assert np.all(np.isfinite(U))
    assert np.linalg.norm(U[0] - U[1]) > 1e-3
    assert np.linalg.norm(U[1] - U[2]) > 1e-3


def test_prismbo_beats_hebo_on_eos_cliff10():
    from scripts import hpo_benchmark as hb

    tasks = {t.name: t for t in hb.build_tasks({"A"}, quick=True)}
    cliff = tasks["eos_cliff10"]
    prism_res = hb._run_prism(cliff, 0, PrismBOConfig(), use_telemetry=True)
    hebo_res = hb._run_optuna(cliff, 0, "hebo")
    assert math.isfinite(prism_res["best_final"])
    assert prism_res["best_final"] < 0.05
    assert prism_res["best_final"] < hebo_res["best_final"]


def test_prismbo_sampler_optuna_integration():
    sp = SearchSpace([ParamSpec("lr", 1e-4, 1.0, log=True, role="lr", group="all"), ParamSpec("x", 0.0, 1.0)])
    dists = sp.to_optuna()
    sampler = PrismBOSampler(search_space=dists, config=PrismBOConfig(gp_restarts=1, gp_max_iter=20), seed=9)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(
        lambda tr: (tr.suggest_float("lr", 1e-4, 1.0, log=True) - 0.05) ** 2 + (tr.suggest_float("x", 0.0, 1.0) - 0.4) ** 2,
        n_trials=8,
    )
    assert len(study.trials) == 8
    assert math.isfinite(study.best_value)


def test_freezethaw_completes_multiple_full_configs():
    from scripts import hpo_benchmark as hb

    sp = hb._make_nanogpt_adamw_space()

    def _eval_chunk(params, state, start_step, end_step):
        val, new_state, tel, div = hb._run_nanogpt_chunk(
            params, state, start_step, end_step, mode="adamw", total_steps=60, use_telemetry=True
        )
        return val, new_state, tel, div

    runner = FreezeThawRunner(
        sp,
        _eval_chunk,
        total_steps=60,
        rungs=(15, 30, 60),
        max_step_budget=360,
        n_init_configs=4,
        seed=0,
    )
    res = runner.run()
    assert res["n_full_completed"] >= 2
    assert math.isfinite(res["best_full_loss"])
    assert res["best_full_loss"] < 3.2


# ---------------------------------------------------------------------------
# 7. End-to-end LightBench lightbench.utils.trial() & step-0 NaN fix
# ---------------------------------------------------------------------------


def test_active_hparam_names_signature_filtering():
    assert _active_hparam_names(heavyball.AdamW) == {"lr", "1mbeta1", "1mbeta2"}
    assert _active_hparam_names(heavyball.SGD) == {"lr", "1mbeta1"}
    assert _active_hparam_names(heavyball.SOAP) == {"lr", "1mbeta1", "1mbeta2", "1mshampoo_beta"}


def test_step0_nan_returns_inf_not_zero():
    class _ExplodeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.param = nn.Parameter(torch.tensor([1.0, 2.0]))

        def forward(self):
            return self.param.sum() * float("nan")

    obj = Objective(
        _ExplodeModel(),
        heavyball.AdamW,
        steps=10,
        group=5,
        data=lambda: (None, None),
        loss_fn=None,
        win_condition=loss_win_condition(1e-3),
        weight_decay=0.0,
        warmup_trials=5,
        eval_callback=None,
        device="cpu",
    )
    target, _, last_loss = obj._inner((1e-2, 0.1, 1e-3, 0.05))
    assert math.isinf(target) and target > 0.0
    assert not math.isfinite(last_loss)
    assert obj.last_telemetry is not None and obj.last_telemetry.diverged


@pytest.mark.parametrize(
    ("name", "model_fn", "win_fn", "expect_win"),
    [
        ("rosenbrock", lambda: rosenbrock.Model((-7, -4)), loss_win_condition(1e-9), False),
        ("beale", lambda: beale.Model((-7, -4)), loss_win_condition(1e-8), False),
        ("ill_conditioned", lambda: ill_conditioned.Model(256, 2), loss_win_condition(1e-2), True),
        ("layer_wise_scale", lambda: layer_wise_scale.Model(1e3), loss_win_condition(1e-4), False),
    ],
)
def test_lightbench_trial_end_to_end_cpu(capsys, name: str, model_fn, win_fn, expect_win: bool):
    torch.manual_seed(0)
    trial(
        model_fn(),
        None,
        None,
        win_fn,
        steps=100,
        opt="AdamW",
        weight_decay=0.0,
        trials=30 if expect_win else 12,
        group=20,
        device="cpu",
        dtype="float64",
    )
    out = capsys.readouterr().out
    assert "[AdamW]" in out
    assert "Best Loss:" in out
    assert "Best Loss: nan" not in out.lower()
    if expect_win:
        assert "Win: Yes" in out


def test_lightbench_trial_hebo_fallback(capsys):
    trial(
        ill_conditioned.Model(256, 2),
        None,
        None,
        loss_win_condition(1e-2),
        steps=60,
        opt="AdamW",
        weight_decay=0.0,
        trials=6,
        group=20,
        device="cpu",
        dtype="float64",
        sampler="hebo",
    )
    out = capsys.readouterr().out
    assert "[AdamW]" in out and "Best Loss:" in out


def test_log_rho_linear_model_grad_parity_and_root():
    from lightbench.hpo import GroupDiagnostics, LogRhoLinearModel, TelemetrySurrogateSuite, TrialTelemetry

    sp = SearchSpace(
        [
            ParamSpec("lr", 1e-7, 100.0, log=True, role="lr", group="all"),
            ParamSpec("1mbeta1", 1e-5, 1.0, log=True, role="1mbeta1"),
        ]
    )
    lr_opt = 5.0
    lrs = [1e-4, 1e-2, 1.0, 20.0]
    X = np.array([sp.to_unit({"lr": lr, "1mbeta1": 0.1}) for lr in lrs], dtype=np.float64)
    tels = [
        TrialTelemetry(
            steps_completed=50,
            max_steps=50,
            groups={"all": GroupDiagnostics(name="all", overshoot_ratio_median=lr / lr_opt, n_pairs=10)},
        )
        for lr in lrs
    ]

    model = LogRhoLinearModel(sp, weight=1.5, n0=6.0, tau_v=0.85, prior_slope_sd=0.35, min_obs=2).fit(X, tels)
    assert 0 in model.models

    root = model.root_proposal(np.array([0.5, 0.5], dtype=np.float64))
    assert root is not None
    lr_hat = float(sp.from_unit(root)["lr"])
    assert 0.8 * lr_opt <= lr_hat <= 1.25 * lr_opt

    # Check exact analytical gradient vs finite differences and PyTorch parity.
    x_probe = np.array([0.62, 0.43], dtype=np.float64)
    assert check_grad(
        lambda x: float(model.log_prior_np(x.reshape(1, -1), 6)[0]),
        lambda x: model.log_prior_and_grad_np(x, 6)[1],
        x_probe,
    ) < 1e-5
    val_np = float(model.log_prior_np(x_probe.reshape(1, -1), 6)[0])
    val_t = float(model.log_prior(torch.tensor(x_probe[None, :], dtype=torch.float64), 6)[0].item())
    assert abs(val_np - val_t) < 1e-10

    # Zero-rho telemetry (e.g. synthetic cliffs) must leave curvature_model inactive.
    zero_tels = [
        TrialTelemetry(
            steps_completed=50,
            max_steps=50,
            groups={"all": GroupDiagnostics(name="all", overshoot_ratio_median=0.0, n_pairs=10)},
        )
        for _ in lrs
    ]
    suite_zero = TelemetrySurrogateSuite(sp, use_curvature_prior=True).fit(X, np.ones(len(lrs)), zero_tels)
    assert suite_zero.curvature_model is None

    suite_on = TelemetrySurrogateSuite(sp, use_curvature_prior=True, use_telemetry_prior=False).fit(
        X, np.ones(len(lrs)), tels
    )
    assert suite_on.curvature_model is not None
    assert abs(float(suite_on.log_telemetry_prior_np(x_probe.reshape(1, -1), 6)[0]) - val_np) < 1e-10


def test_fit_hdiff_prior_and_gating():
    from lightbench.hpo import GroupDiagnostics, TrialTelemetry, fit_hdiff_prior

    rng = np.random.default_rng(123)
    X = rng.random((8, 3))
    y = np.array([0.0, 0.2, 0.5, 0.8, 1.1, 1.5, 1.9, 2.3], dtype=np.float64)
    # Strong negative correlation: lower h_diff => higher y (so flipped sign means higher h_diff => higher target).
    tels_strong = [
        TrialTelemetry(
            steps_completed=50,
            max_steps=50,
            groups={"g0": GroupDiagnostics(name="g0", hypergrad_alignment_early=0.1, hypergrad_alignment_late=0.1 - 0.1 * i, n_pairs=10)},
        )
        for i in range(8)
    ]
    res = fit_hdiff_prior(X, y, tels_strong, weight=1.2, n0=6.0, seed=0)
    assert res is not None
    gp_aux, decay = res
    assert abs(decay - 1.2 / 14.0) < 1e-12
    # Fitted predictions must align with y (lower y_idx -> lower predicted aux target).
    mu, _ = gp_aux.predict_np(X)
    assert float(mu[0]) < float(mu[-1])

    # Uncorrelated / flat h_diff must gate cleanly to None.
    tels_flat = [
        TrialTelemetry(
            steps_completed=50,
            max_steps=50,
            groups={"g0": GroupDiagnostics(name="g0", hypergrad_alignment_early=0.1, hypergrad_alignment_late=0.1, n_pairs=10)},
        )
        for _ in range(8)
    ]
    assert fit_hdiff_prior(X, y, tels_flat) is None
    assert fit_hdiff_prior(X[:4], y[:4], tels_strong[:4]) is None


def test_freeze_thaw_dense_curve_and_early_ranking():
    from lightbench.hpo import FrozenConfig, GroupDiagnostics, TrialTelemetry

    sp = SearchSpace(
        [
            ParamSpec("embed_lr", 1e-4, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("mlp_lr", 1e-4, 1.0, log=True, role="lr", group="mlp"),
        ]
    )

    def _chunk(params, state, s0, s1):
        step = 0 if state is None else state
        # Synthetic train curve shifted by +0.5 relative to val loss so offset alignment is exercised.
        curve = [(t, 3.5 - 0.02 * t) for t in range(s0, s1)]
        val = 3.0 - 0.02 * (s1 - 1)
        tel = TrialTelemetry(
            steps_completed=s1,
            max_steps=30,
            loss_curve=curve,
            loss_final=curve[-1][1],
            projected_loss=curve[-1][1] - 0.3,
            projected_uncertainty=0.05,
            groups={
                "embed": GroupDiagnostics(
                    name="embed",
                    hypergrad_alignment_early=0.2,
                    hypergrad_alignment_late=-0.2,
                    update_to_weight_median=1e-2,
                    overshoot_ratio_median=0.8,
                    n_pairs=6,
                ),
                "mlp": GroupDiagnostics(
                    name="mlp",
                    hypergrad_alignment_early=0.1,
                    hypergrad_alignment_late=-0.1,
                    update_to_weight_median=1e-2,
                    overshoot_ratio_median=0.9,
                    n_pairs=6,
                ),
            },
        )
        return val, step + (s1 - s0), tel, False

    runner = FreezeThawRunner(sp, _chunk, total_steps=30, rungs=(10, 20, 30), max_step_budget=90, n_init_configs=2, seed=0)
    res = runner.run()
    assert res["n_full_completed"] >= 1
    assert runner._dense_curves
    for cid, anchors in runner._dense_curves.items():
        cfg = runner.configs[cid]
        assert all(1 <= t < cfg.current_step for t, _ in anchors)
        assert all(math.isfinite(v) and v > 0.0 for _, v in anchors)

    good = FrozenConfig(config_id=0, unit=np.array([0.5, 0.5]), params={}, telemetry=runner.configs[0].telemetry)
    bad_tel = TrialTelemetry(
        steps_completed=10,
        max_steps=30,
        loss_final=3.0,
        projected_loss=3.2,
        projected_uncertainty=0.05,
        groups={
            "embed": GroupDiagnostics(
                name="embed",
                hypergrad_alignment_early=-0.2,
                hypergrad_alignment_late=0.3,
                update_to_weight_median=1e-5,
                n_pairs=6,
            )
        },
    )
    bad = FrozenConfig(config_id=1, unit=np.array([0.5, 0.5]), params={}, telemetry=bad_tel)
    assert runner._early_ranking_bonus(good) > runner._early_ranking_bonus(bad)


