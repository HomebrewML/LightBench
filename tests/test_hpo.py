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
    low_p = {
        n: (1e-5 if n.endswith("_lr") else 0.1 if n == "1mbeta1" else 0.05 if n == "1mbeta2" else 0.01)
        for n in space.names
    }
    high_p = {
        n: (0.5 if n.endswith("_lr") else 0.1 if n == "1mbeta1" else 0.05 if n == "1mbeta2" else 0.01)
        for n in space.names
    }

    _, _, tel_low, div_low = hb._run_nanogpt_chunk(low_p, None, 0, 20, mode="adamw", total_steps=20, use_telemetry=True)
    _, _, tel_high, div_high = hb._run_nanogpt_chunk(
        high_p, None, 0, 20, mode="adamw", total_steps=20, use_telemetry=True
    )
    assert not div_low and tel_low is not None
    assert tel_high is not None
    assert tel_low.global_diagnostic < 0.0
    assert tel_high.global_diagnostic > tel_low.global_diagnostic
    if div_high:
        assert tel_high.stability_margin < 0.0

    # Multi-group crash blame attribution: inject NaN grad in group "bad".
    p_ok = nn.Parameter(torch.ones(4))
    p_bad = nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW(
        [{"params": [p_ok], "lr": 1e-3, "name": "ok"}, {"params": [p_bad], "lr": 1.0, "name": "bad"}]
    )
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
        lambda tr: (
            (tr.suggest_float("lr", 1e-4, 1.0, log=True) - 0.05) ** 2 + (tr.suggest_float("x", 0.0, 1.0) - 0.4) ** 2
        ),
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
    assert (
        check_grad(
            lambda x: float(model.log_prior_np(x.reshape(1, -1), 6)[0]),
            lambda x: model.log_prior_and_grad_np(x, 6)[1],
            x_probe,
        )
        < 1e-5
    )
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
            groups={
                "g0": GroupDiagnostics(
                    name="g0", hypergrad_alignment_early=0.1, hypergrad_alignment_late=0.1 - 0.1 * i, n_pairs=10
                )
            },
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
            groups={
                "g0": GroupDiagnostics(
                    name="g0", hypergrad_alignment_early=0.1, hypergrad_alignment_late=0.1, n_pairs=10
                )
            },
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

    runner = FreezeThawRunner(
        sp, _chunk, total_steps=30, rungs=(10, 20, 30), max_step_budget=90, n_init_configs=2, seed=0
    )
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


# ---------------------------------------------------------------------------
# 10. PrismBO v4: Rich Telemetry, Pruner, FreezeThawGP, LOOCV, RGPE, Safe DoE, Batch & Async Scheduler
# ---------------------------------------------------------------------------


def test_v4_rich_telemetry_window_endpoints_and_roundtrip():
    from lightbench.hpo import TELEMETRY_FEATURE_NAMES, TrialTelemetry

    # Exact 1D quadratic f(x) = 0.5 * h * x^2 with constant GD step x_{t+1} = (1 - lr * h) x_t.
    # For any window [t0, t0+W], dW = w_{t0+W} - w_{t0} and g_{t0+W} - g_{t0} = h * dW,
    # so window_overshoot_rho = <(g_{t0+W} - g_{t0}), dW> / <-g_{t0}, dW> = h * dW / (-h * x_{t0}).
    # On exact GD with lr=0.2, h=1.0, W=3: rho1 = 0.2, path_efficiency = 1.0 (monotone straight line).
    x = torch.tensor([10.0, -5.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.SGD([x], lr=0.2)
    tracker = TelemetryTracker(opt, max_steps=30, n_windows=4)
    for _ in range(30):
        tracker.before_step()
        opt.zero_grad()
        loss = 0.5 * (x * x).sum()
        loss.backward()
        tracker.capture_grads()
        opt.step()
        tracker.after_step(float(loss.detach().item()))
    tel = tracker.finalize(diverged=False)
    gd = tel.groups["all"]
    assert gd.param_rms_init > gd.param_rms_final > 0.0
    assert math.isfinite(gd.param_std_final)
    assert math.isfinite(gd.param_mean_abs_final)
    assert gd.grad_snr_lag2 > 0.99
    assert abs(gd.overshoot_ratio_median - 0.2) < 1e-6
    assert abs(gd.path_efficiency_mean - 1.0) < 1e-6
    assert math.isfinite(gd.window_hypergrad_mean) and gd.window_hypergrad_mean < 0.0
    # Verify exact windowed rhoW endpoint formula for GD:
    # dW = ((1 - lr)^W - 1) * w0, g_end - g0 = dW, -g0 = -w0 -> rhoW = 1 - (1 - lr)^W.
    # On W=3 (max_steps=30 -> win_len=3), 1 - 0.8^3 = 0.488.
    assert abs(gd.window_overshoot_rho - (1.0 - 0.8**3)) < 1e-5
    assert math.isfinite(tel.loss_tail_mean)
    assert math.isfinite(tel.loss_slope_early)
    assert math.isfinite(tel.loss_slope_late)
    assert math.isfinite(tel.loss_auc_norm)

    fnames, fvec = tel.feature_vector()
    assert fnames == list(TELEMETRY_FEATURE_NAMES)
    assert len(fvec) == 26
    assert np.all(np.isfinite(fvec))

    # Serialization round-trip preserves all rich fields.
    tel_rt = TrialTelemetry.from_dict(tel.to_dict())
    assert abs(tel_rt.groups["all"].window_overshoot_rho - gd.window_overshoot_rho) < 1e-12
    assert abs(tel_rt.loss_auc_norm - tel.loss_auc_norm) < 1e-12
    assert np.allclose(tel_rt.feature_vector()[1], fvec, atol=1e-12)


def test_v4_online_pruner_modes():
    from lightbench.hpo import OnlinePruner

    # 1. Nonfinite immediate abort.
    pr = OnlinePruner(max_steps=60)
    assert pr.check(0, float("nan")) == (True, "nonfinite")

    # 2. Transient single-step spike must NOT prune; sustained explosion MUST prune after patience.
    pr.reset_trial()
    assert pr.check(0, 1.0) == (False, None)
    assert pr.check(1, 1.0) == (False, None)
    assert pr.check(2, 1.0) == (False, None)
    assert pr.check(3, 20.0) == (False, None)  # spike step 1
    assert pr.check(4, 1.0) == (False, None)  # recovers cleanly
    assert pr.check(5, 0.9) == (False, None)
    reasons = [pr.check(t, 50.0) for t in range(6, 11)]
    assert any(flag and r == "sustained_explosion" for flag, r in reasons)

    # 3. Statistical dominance stalling check when >= min_ref_curves exist.
    refs = [[(t, 1.0 - 0.01 * t) for t in range(40)] for _ in range(6)]
    pr_dom = OnlinePruner(max_steps=40, reference_curves=refs, min_ref_curves=6)
    pruned = False
    reason = None
    for t in range(25):
        flag, r = pr_dom.check(t, 5.0)
        if flag:
            pruned, reason = True, r
            break
    assert pruned and reason == "dominated_stalled"

    # A clearly improving bad curve (slope_late < -0.01) must NOT be dominance-pruned.
    pr_dom.reset_trial()
    for t in range(15):
        flag, _r = pr_dom.check(t, 5.0 * math.exp(-0.1 * t))
        assert not flag


def test_v4_group_focused_kernel_and_freeze_thaw_gp_gradients():
    from lightbench.hpo import FreezeThawGP

    rng = np.random.default_rng(7)
    X = rng.random((16, 6))
    y = np.sin(3.0 * X[:, 0]) + 0.8 * X[:, 1] ** 2 - 0.2 * X[:, 3]
    gp = ExactGPModel(
        kernel="group_focused_matern52",
        focus_dims=[0, 1],
        n_restarts=1,
        max_iter=20,
        seed=0,
    ).fit(X, y, standardize_y=True)
    x0 = np.array([0.31, 0.62, 0.22, 0.77, 0.45, 0.55], dtype=np.float64)
    mu, sd, dmu, dsd = gp.predict_and_grad_np(x0)
    assert math.isfinite(mu) and math.isfinite(sd) and sd > 0.0
    assert (
        check_grad(lambda x: float(gp.predict_np(x.reshape(1, -1))[0][0]), lambda x: gp.predict_and_grad_np(x)[2], x0)
        < 1e-5
    )
    assert (
        check_grad(lambda x: float(gp.predict_np(x.reshape(1, -1))[1][0]), lambda x: gp.predict_and_grad_np(x)[3], x0)
        < 1e-4
    )
    # group_focused_matern52 gives each focus dim its own lengthscale and shares one across non-focus dims.
    assert gp.lengthscales[0] > 0.0 and gp.lengthscales[1] > 0.0
    assert gp.lengthscales[2] == gp.lengthscales[3] == gp.lengthscales[4] == gp.lengthscales[5]

    # FreezeThawGP gradient check, monotone extrapolation, and max_points capping.
    xs, ts, ys, cids, ens = [], [], [], [], []
    for cid in range(10):
        u = rng.random(4)
        base = 2.0 + float(np.sum((u - 0.4) ** 2))
        for st in (10, 20, 40, 80):
            xs.append(u)
            ts.append(float(st))
            ys.append(base + 1.5 / math.sqrt(st))
            cids.append(cid)
            ens.append(0.03 if st in (20, 40) else 0.0)
    ft = FreezeThawGP(total_steps=80, max_points=25, seed=0).fit(
        np.asarray(xs), np.asarray(ts), np.asarray(ys), config_ids=np.asarray(cids), extra_noise=np.asarray(ens)
    )
    assert len(ft._tau_np) == 25  # capped cleanly
    q = np.array([0.35, 0.55, 0.25, 0.65], dtype=np.float64)
    m_early, _ = ft.predict_np(q.reshape(1, -1), steps=12.0)
    m_full, _ = ft.predict_np(q.reshape(1, -1), steps=80.0)
    assert ft.b1 >= 0.0 and float(m_early[0]) > float(m_full[0])
    assert (
        check_grad(
            lambda x: float(ft.predict_np(x.reshape(1, -1), steps=80.0)[0][0]),
            lambda x: ft.predict_and_grad_np(x, steps=80.0)[2],
            q,
        )
        < 1e-5
    )
    assert (
        check_grad(
            lambda x: float(ft.predict_np(x.reshape(1, -1), steps=80.0)[1][0]),
            lambda x: ft.predict_and_grad_np(x, steps=80.0)[3],
            q,
        )
        < 1e-4
    )


def test_v4_loocv_ridge_exact_and_gating():
    from lightbench.hpo import (
        GroupDiagnostics,
        TrajectoryPredictor,
        TrialTelemetry,
        fit_telemetry_ensemble_prior,
    )
    from lightbench.hpo.surrogate import _fit_loocv_ridge

    rng = np.random.default_rng(11)
    X = rng.normal(size=(12, 4))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 2] + 0.1 * rng.normal(size=12)
    r2, y_loo, _w, _mx, _sx, _ym = _fit_loocv_ridge(X, y, lambdas=(2.0,))
    mu, sd = X.mean(0), X.std(0)
    Xs = np.clip((X - mu) / sd, -5.0, 5.0)
    yc = y - y.mean()
    bf = np.zeros(12)
    for i in range(12):
        mask = np.arange(12) != i
        wi = np.linalg.solve(Xs[mask].T @ Xs[mask] + 2.0 * np.eye(4), Xs[mask].T @ yc[mask])
        bf[i] = y.mean() + Xs[i] @ wi
    assert np.max(np.abs(y_loo - bf)) < 1e-10
    assert r2 > 0.8

    # Ensemble prior activates on clean signal and gates off on pure noise.
    U = rng.random((10, 3))
    y_sig = np.linspace(0.0, 2.0, 10)
    tels_sig = [
        TrialTelemetry(
            steps_completed=50,
            max_steps=50,
            loss_auc_norm=float(y_sig[i]),
            loss_slope_early=float(y_sig[i] * 0.5),
            groups={
                "g0": GroupDiagnostics(
                    name="g0", hypergrad_alignment_early=0.1, hypergrad_alignment_late=0.1 + 0.1 * i, n_pairs=8
                )
            },
        )
        for i in range(10)
    ]
    res_sig = fit_telemetry_ensemble_prior(U, y_sig, tels_sig, fallback_hdiff=False, seed=0)
    assert res_sig is not None and res_sig[2] >= 0.25

    tels_noise = [
        TrialTelemetry(
            steps_completed=50,
            max_steps=50,
            loss_auc_norm=float((i % 2) * 2 - 1),
            loss_slope_early=float(((i // 2) % 2) * 2 - 1),
            groups={
                "g0": GroupDiagnostics(
                    name="g0", hypergrad_alignment_early=0.0, hypergrad_alignment_late=0.0, n_pairs=8
                )
            },
        )
        for i in range(10)
    ]
    y_noise = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0]) * np.array(
        [1, -1, 1, -1, -1, 1, -1, 1, 1, -1]
    )
    assert fit_telemetry_ensemble_prior(U, y_noise, tels_noise, fallback_hdiff=False, seed=0) is None

    # TrajectoryPredictor warms up on strong signal and stays cold on noise.
    pairs_sig = [
        (
            3.0,
            TrialTelemetry(
                steps_completed=12,
                max_steps=60,
                loss_final=3.0,
                projected_loss=2.5 + 0.05 * i,
                projected_uncertainty=0.05,
                loss_slope_late=-0.1 * (10 - i),
            ),
            3.0 - 0.1 * (10 - i),
        )
        for i in range(10)
    ]
    tp_sig = TrajectoryPredictor(min_pairs=4).fit(pairs_sig)
    assert tp_sig.r2_loo > 0.5
    assert tp_sig.score_bonus(3.0, pairs_sig[0][1]) > tp_sig.score_bonus(3.0, pairs_sig[-1][1])


def test_v4_rgpe_transfer_warm_start_rejection_and_grad():
    from lightbench.hpo import PriorStudy, RGPETransferPrior

    sp = SearchSpace([ParamSpec(f"x{i}", 0.0, 1.0) for i in range(4)])
    rng = np.random.default_rng(19)
    U = rng.random((12, 4))
    y_good = np.sum((U - 0.25) ** 2, axis=1)
    y_bad = -y_good

    tp = RGPETransferPrior(
        sp,
        [PriorStudy(sp.names, U, y_bad, "inverted"), PriorStudy(sp.names, U, y_good, "good")],
        seed=0,
    )
    # Trial-0 warm_candidates works before update_weights().
    w0 = tp.warm_candidates(n=2)
    assert len(w0) == 2

    # After update_weights(), rejected source is zeroed and excluded from warm_candidates.
    ws = tp.update_weights(U[:7], y_good[:7])
    assert ws[0] == 0.0 and ws[1] > 0.99
    assert tp.losses[0] >= tp.reject_loss
    w1 = tp.warm_candidates(n=2)
    assert np.allclose(w1[0], U[int(np.argmin(y_good))])

    # Exact analytical gradient check.
    x0 = np.array([0.4, 0.5, 0.3, 0.7], dtype=np.float64)
    assert (
        check_grad(
            lambda x: float(tp.log_transfer_prior_np(x.reshape(1, -1), 5)[0]),
            lambda x: tp.log_transfer_prior_and_grad_np(x, 5)[1],
            x0,
        )
        < 1e-6
    )


def test_v4_safe_doe_and_batch_and_async_scheduler():
    from lightbench.hpo import FreezeThawScheduler, GroupDiagnostics, StartAction, ThawAction, TrialTelemetry

    # 1. Telemetry-free space preserves pure Sobol DoE identically.
    sp_plain = SearchSpace([ParamSpec(f"x{i}", 0.0, 1.0) for i in range(4)])
    o_off = PrismBO(sp_plain, config=PrismBOConfig(n_init=4, use_safe_doe=False), seed=5)
    o_on = PrismBO(sp_plain, config=PrismBOConfig(n_init=4, use_safe_doe=True), seed=5)
    for _ in range(4):
        u1, u2 = o_off.suggest_unit(1)[0], o_on.suggest_unit(1)[0]
        assert np.allclose(u1, u2, atol=1e-12)
        o_off.observe(u1, float(np.sum(u1**2)), is_unit=True)
        o_on.observe(u2, float(np.sum(u2**2)), is_unit=True)

    # 2. Crashing space with telemetry: Safe DoE steers away from high-LR crash region.
    sp_lr = SearchSpace(
        [
            ParamSpec("g0_lr", 1e-4, 1.0, log=True, role="lr", group="g0"),
            ParamSpec("g1_lr", 1e-4, 1.0, log=True, role="lr", group="g1"),
        ]
    )
    opt_s = PrismBO(sp_lr, config=PrismBOConfig(n_init=5, use_safe_doe=True, early_telemetry_jump=False), seed=0)
    u0 = opt_s.suggest_unit(1)[0]
    opt_s.observe(
        u0,
        1.0,
        telemetry=TrialTelemetry(
            steps_completed=10,
            max_steps=10,
            stability_margin=1.0,
            groups={
                "g0": GroupDiagnostics("g0", group_stability_margin=1.0),
                "g1": GroupDiagnostics("g1", group_stability_margin=1.0),
            },
        ),
        is_unit=True,
    )
    opt_s.observe(
        np.array([0.95, 0.95]),
        float("inf"),
        telemetry=TrialTelemetry(
            steps_completed=1,
            max_steps=10,
            diverged=True,
            stability_margin=-1.5,
            groups={
                "g0": GroupDiagnostics("g0", group_stability_margin=-1.5, nonfinite_grad=True),
                "g1": GroupDiagnostics("g1", group_stability_margin=-1.5, nonfinite_grad=True),
            },
        ),
        is_unit=True,
    )
    u_safe = opt_s.suggest_unit(1)[0]
    assert np.max(u_safe) < 0.9

    # 3. PrismBO.suggest(n=4) works both pre-n_init (0 and 2 obs) and post-n_init.
    opt_b = PrismBO(sp_plain, config=PrismBOConfig(n_init=3), seed=2)
    b_init = opt_b.suggest(n=4)
    assert len(b_init) == 4
    for p in b_init[:2]:
        opt_b.observe(p, float(sum(p.values())))
    b_mid = opt_b.suggest(n=4)
    assert len(b_mid) == 4
    for p in b_init[2:]:
        opt_b.observe(p, float(sum(p.values())))
    b_post = opt_b.suggest(n=4)
    assert len(b_post) == 4
    # Post-n_init batch points should be distinct.
    U_post = np.asarray([sp_plain.to_unit(p) for p in b_post])
    assert np.linalg.norm(U_post[0] - U_post[1]) > 1e-4

    # 4. FreezeThawScheduler parallel q=2 ask_action/tell_result and per-rung TR updates.
    sched = FreezeThawScheduler(
        sp_lr,
        total_steps=40,
        rungs=(10, 20, 40),
        max_step_budget=160,
        n_init_configs=2,
        use_structured_gp=True,
        use_mf_trust_region=True,
        seed=0,
    )
    acts = sched.ask_action(n=2)
    assert len(acts) == 2 and all(isinstance(a, StartAction) for a in acts)
    assert sched.steps_reserved == 20
    # Feed rung-10 losses of 3.2 and 3.0; then a rung-40 loss of 2.5; then a NEW rung-10 loss of 2.9 must count as improved at rung 10!
    sched.tell_result(acts[0].config_id, 10, 3.2, state="s0")
    sched.tell_result(acts[1].config_id, 10, 3.0, state="s1")
    assert sched.best_loss_by_rung[10] == 3.0
    acts2 = sched.ask_action(n=2)
    assert len(acts2) >= 1
    assert any(isinstance(a, (StartAction, ThawAction)) for a in acts2)
    for a in acts2:
        sched.tell_result(a.config_id, a.target_step, 2.5 if a.target_step >= 20 else 2.9, state="sx")
    # Explicitly test per-rung improvement even after best_any_loss is 2.5 (< 2.9).
    if sched.best_loss_by_rung[10] > 2.9:
        from lightbench.hpo import FrozenConfig

        cid_new = len(sched.configs)
        sched.configs.append(
            FrozenConfig(config_id=cid_new, unit=np.array([0.4, 0.4]), params=sp_lr.from_unit(np.array([0.4, 0.4])))
        )
        sched.tr_state.failure_count = 2
        sched.tell_result(cid_new, 10, 2.9, state="sn")
        assert sched.best_loss_by_rung[10] == 2.9
        assert sched.tr_state.failure_count == 0
    summary = sched.summary()
    assert summary["steps_used"] > 0 and summary["n_configs"] >= 2


def test_v5_group_additive_and_spherical_and_msr_and_grads():
    import torch

    from lightbench.hpo import ExactGPModel

    rng = np.random.default_rng(77)
    X = rng.random((12, 6))
    y = np.sin(3.0 * X[:, 0]) + 0.5 * (X[:, 1] - 0.5) ** 2 + np.cos(2.5 * X[:, 3])
    gdims = [[0, 1, 2], [3, 4], [5]]

    # 1. group_additive_matern32: predict_and_grad_np + torch autograd parity
    gp_ga = ExactGPModel(kernel="group_additive_matern32", group_dims=gdims, fix_outputscale=False, seed=0).fit(X, y)
    assert gp_ga._eff_kernel == "group_additive_matern32"
    x0 = np.array([0.33, 0.48, 0.61, 0.27, 0.72, 0.55], dtype=np.float64)
    assert check_grad(lambda x: gp_ga.predict_and_grad_np(x)[0], lambda x: gp_ga.predict_and_grad_np(x)[2], x0) < 1e-5
    assert check_grad(lambda x: gp_ga.predict_and_grad_np(x)[1], lambda x: gp_ga.predict_and_grad_np(x)[3], x0) < 1e-5
    mu_np, sd_np = gp_ga.predict_np(x0.reshape(1, -1))
    xt = torch.tensor(x0.reshape(1, -1), dtype=torch.float64, requires_grad=True)
    mu_t, sd_t = gp_ga.predict(xt)
    assert abs(float(mu_t.item()) - float(mu_np[0])) < 1e-9
    assert abs(float(sd_t.item()) - float(sd_np[0])) < 1e-9
    mu_t.backward()
    assert np.allclose(xt.grad.numpy().reshape(-1), gp_ga.predict_and_grad_np(x0)[2], atol=1e-7)

    # 2. spherical_warp: predict_and_grad_np + torch autograd parity
    gp_sp = ExactGPModel(kernel="matern52", spherical_warp=True, seed=0).fit(X, y)
    assert check_grad(lambda x: gp_sp.predict_and_grad_np(x)[0], lambda x: gp_sp.predict_and_grad_np(x)[2], x0) < 1e-5
    assert check_grad(lambda x: gp_sp.predict_and_grad_np(x)[1], lambda x: gp_sp.predict_and_grad_np(x)[3], x0) < 1e-5
    mu_s, sd_s = gp_sp.predict_np(x0.reshape(1, -1))
    xt2 = torch.tensor(x0.reshape(1, -1), dtype=torch.float64, requires_grad=True)
    mt2, st2 = gp_sp.predict(xt2)
    assert abs(float(mt2.item()) - float(mu_s[0])) < 1e-9
    assert abs(float(st2.item()) - float(sd_s[0])) < 1e-9

    # 3. use_msr_init runs cleanly
    gp_msr = ExactGPModel(kernel="matern52", use_msr_init=True, seed=0).fit(X, y)
    assert np.all(np.isfinite(gp_msr.lengthscales))

    # 4. multiscale RAASP mixes group blocks, sparse, and full perturbations
    from lightbench.hpo import generate_raasp_candidates

    center = np.full(6, 0.5)
    cands = generate_raasp_candidates(center, np.zeros(6), np.ones(6), 100, seed=3, multiscale=True, group_dims=gdims)
    changed_counts = np.sum(np.abs(cands - center[None, :]) > 1e-12, axis=1)
    assert cands.shape == (100, 6)
    assert np.any(changed_counts <= 3)  # group-block / sparse rows present
    assert np.any(changed_counts == 6)  # full TR Sobol rows present


def test_v5_winh_fallback_and_calibrated_grad_gp():
    import torch

    from lightbench.hpo import CalibratedGradGP, GroupDiagnostics, LogRhoLinearModel, TrialTelemetry

    sp = SearchSpace(
        [
            ParamSpec("g0_lr", 1e-4, 1.0, log=True, role="lr", group="g0"),
            ParamSpec("g1_lr", 1e-4, 1.0, log=True, role="lr", group="g1"),
        ]
    )
    rng = np.random.default_rng(42)
    U = rng.random((12, 2))
    # Flat rho so log(rho) gate rejects, while window_hypergrad_mean cleanly tracks (u - 0.55)
    tels = [
        TrialTelemetry(
            steps_completed=40,
            max_steps=40,
            groups={
                "g0": GroupDiagnostics(
                    "g0",
                    overshoot_ratio_median=0.0,
                    window_hypergrad_mean=float(np.clip(1.6 * (U[i, 0] - 0.55), -1.0, 1.0)),
                    n_pairs=10,
                ),
                "g1": GroupDiagnostics(
                    "g1",
                    overshoot_ratio_median=0.0,
                    window_hypergrad_mean=float(np.clip(1.6 * (U[i, 1] - 0.40), -1.0, 1.0)),
                    n_pairs=10,
                ),
            },
        )
        for i in range(12)
    ]
    lm = LogRhoLinearModel(sp, flat_slope_gate=True, use_winh_root_fallback=True).fit(U, tels)
    assert 0 in lm.winh_models and 1 in lm.winh_models
    x0 = np.array([0.3, 0.7], dtype=np.float64)
    assert (
        check_grad(
            lambda x: float(lm.log_prior_np(x.reshape(1, -1), 4)[0]), lambda x: lm.log_prior_and_grad_np(x, 4)[1], x0
        )
        < 1e-5
    )
    lp_np = float(lm.log_prior_np(x0.reshape(1, -1), 4)[0])
    lp_t = float(lm.log_prior(torch.tensor(x0.reshape(1, -1), dtype=torch.float64), 4).item())
    assert abs(lp_np - lp_t) < 1e-9
    rp = lm.root_proposal(np.array([0.1, 0.9]))
    assert rp is not None and 0.35 < rp[0] < 0.75

    # CalibratedGradGP accepts true gradient observations and checks analytical grads + PSD
    y = 2.0 * (U[:, 0] - 0.55) ** 2 + 2.0 * (U[:, 1] - 0.40) ** 2
    ggp = CalibratedGradGP(seed=0).fit(U, y, tels, sp.lr_group_indices())
    assert ggp.use_grads is True
    assert check_grad(lambda x: ggp.predict_and_grad_np(x)[0], lambda x: ggp.predict_and_grad_np(x)[2], x0) < 1e-5
    # Verify sd gradient with central FD (h=1e-5) because forward-diff eps=1.49e-8 amplifies 1 - k^T K^-1 k rounding noise.
    _, _, _, dsd_an = ggp.predict_and_grad_np(x0)
    h_fd = 1e-5
    fd_sd = np.array(
        [
            (
                ggp.predict_and_grad_np(x0 + h_fd * np.eye(2)[j])[1]
                - ggp.predict_and_grad_np(x0 - h_fd * np.eye(2)[j])[1]
            )
            / (2.0 * h_fd)
            for j in range(2)
        ],
        dtype=np.float64,
    )
    assert float(np.linalg.norm(dsd_an - fd_sd)) < 1e-5
    # PSD check on joint covariance K_gg
    assert ggp._g_rows is not None and ggp._g_dims is not None and ggp._inv_l2 is not None
    sc = np.array([ggp.scales[int(di)] for di in ggp._g_dims], dtype=np.float64)
    _, K_gg = ggp._build_grad_blocks(U, ggp._inv_l2, ggp._g_rows, ggp._g_dims, sc)
    min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (K_gg + K_gg.T))))
    assert min_eig >= -1e-8

    # Anti-sign corrupted telemetry MUST be rejected by the empirical-Bayes gate
    tels_bad = [
        TrialTelemetry(
            steps_completed=40,
            max_steps=40,
            groups={
                "g0": GroupDiagnostics(
                    "g0", window_hypergrad_mean=float(-np.clip(1.6 * (U[i, 0] - 0.55), -1.0, 1.0)), n_pairs=10
                ),
                "g1": GroupDiagnostics(
                    "g1", window_hypergrad_mean=float(-np.clip(1.6 * (U[i, 1] - 0.40), -1.0, 1.0)), n_pairs=10
                ),
            },
        )
        for i in range(12)
    ]
    ggp_bad = CalibratedGradGP(seed=0).fit(U, y, tels_bad, sp.lr_group_indices())
    assert ggp_bad.use_grads is False


def test_v5_freeze_thaw_swersky_group_add_and_joint_corr():
    from lightbench.hpo import FreezeThawGP

    rng = np.random.default_rng(13)
    X_base = rng.random((8, 6))
    xs, ts, ys, cids = [], [], [], []
    for i in range(8):
        for t in (15.0, 30.0, 60.0):
            xs.append(X_base[i])
            ts.append(t)
            ys.append(float((X_base[i, 0] - 0.3) ** 2 + (X_base[i, 3] - 0.7) ** 2 + 10.0 / t))
            cids.append(i)
    ft = FreezeThawGP(
        60, use_group_additive=True, group_dims=[[0, 1, 2], [3, 4, 5]], fidelity_kernel="swersky_decay", seed=0
    ).fit(np.asarray(xs), np.asarray(ts), np.asarray(ys), config_ids=np.asarray(cids))
    x0 = np.array([0.4, 0.5, 0.6, 0.3, 0.2, 0.8], dtype=np.float64)
    assert (
        check_grad(
            lambda x: ft.predict_and_grad_np(x, steps=60.0)[0], lambda x: ft.predict_and_grad_np(x, steps=60.0)[2], x0
        )
        < 1e-5
    )
    assert (
        check_grad(
            lambda x: ft.predict_and_grad_np(x, steps=60.0)[1], lambda x: ft.predict_and_grad_np(x, steps=60.0)[3], x0
        )
        < 1e-5
    )
    ml, sl, mh, sh, rho = ft.predict_joint_np(X_base[:3], 15.0, 60.0, config_id=0)
    assert np.all(np.isfinite(ml)) and np.all(np.isfinite(mh))
    assert np.all(sl > 0.0) and np.all(sh > 0.0)
    assert np.all(np.abs(rho) <= 1.0)
    assert rho[0] > 0.0


def test_v5_tat_rgpe_canonical_u2w_shift_and_rejection():
    from lightbench.hpo import GroupDiagnostics, PriorStudy, RGPETransferPrior, TrialTelemetry

    sp_src = SearchSpace(
        [
            ParamSpec("embed_lr", 1e-4, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("adamw_mlp_lr", 1e-4, 1.0, log=True, role="lr", group="adamw_mlp"),
            ParamSpec("adamw_attn_lr", 1e-4, 1.0, log=True, role="lr", group="adamw_attn"),
        ]
    )
    sp_tgt = SearchSpace(
        [
            ParamSpec("embed_lr", 1e-4, 1.0, log=True, role="lr", group="embed"),
            ParamSpec("muon_mlp_lr", 1e-3, 1.0, log=True, role="lr", group="muon_mlp"),
            ParamSpec("muon_attn_lr", 1e-3, 1.0, log=True, role="lr", group="muon_attn"),
        ]
    )
    rng = np.random.default_rng(101)
    U_src = rng.random((28, 3))
    # True optimum at u_src = [0.5, 0.5, 0.5]; target LR is shifted down by 1.5 nats (log_gain_tgt = log_gain_src + 1.5)
    y_src = np.sum((U_src - 0.5) ** 2, axis=1)
    gain_s = -2.0
    gain_t = -0.5
    log_bounds_s = {p.name: (math.log(p.low), math.log(p.high)) for p in sp_src.params}
    tels_src = [
        TrialTelemetry(
            steps_completed=20,
            max_steps=20,
            groups={
                "embed": GroupDiagnostics(
                    "embed", u2w_rms_median=float(math.exp(gain_s + math.log(sp_src.from_unit(U_src[i])["embed_lr"])))
                ),
                "adamw_mlp": GroupDiagnostics(
                    "adamw_mlp",
                    u2w_rms_median=float(math.exp(gain_s + math.log(sp_src.from_unit(U_src[i])["adamw_mlp_lr"]))),
                ),
                "adamw_attn": GroupDiagnostics(
                    "adamw_attn",
                    u2w_rms_median=float(math.exp(gain_s + math.log(sp_src.from_unit(U_src[i])["adamw_attn_lr"]))),
                ),
            },
        )
        for i in range(28)
    ]
    study = PriorStudy(
        names=list(sp_src.names),
        X_unit=U_src,
        y=y_src,
        name="src",
        telemetries=tels_src,
        roles=list(sp_src.roles),
        groups=list(sp_src.groups),
        log_bounds=log_bounds_s,
    )
    tp = RGPETransferPrior(sp_tgt, [study], use_telemetry_aligned_transfer=True, seed=0)
    assert len(tp._sources) == 2  # View A (raw) + View B (u2w)
    assert len(tp._sources[0]["shared_cur"]) == 3  # canonical matching caught mlp & attn!

    U_tgt = rng.random((10, 3))
    y_tgt = np.empty(10, dtype=np.float64)
    tels_tgt = []
    for i in range(10):
        p_t = sp_tgt.from_unit(U_tgt[i])
        # Compute matched source coordinate via gain shift
        u_s_equiv = np.array(
            [
                sp_src.params[0].to_unit(math.exp(math.log(p_t["embed_lr"]) + (gain_t - gain_s))),
                sp_src.params[1].to_unit(math.exp(math.log(p_t["muon_mlp_lr"]) + (gain_t - gain_s))),
                sp_src.params[2].to_unit(math.exp(math.log(p_t["muon_attn_lr"]) + (gain_t - gain_s))),
            ]
        )
        y_tgt[i] = float(np.sum((u_s_equiv - 0.5) ** 2))
        tels_tgt.append(
            TrialTelemetry(
                steps_completed=20,
                max_steps=20,
                groups={
                    "embed": GroupDiagnostics(
                        "embed", u2w_rms_median=float(math.exp(gain_t + math.log(p_t["embed_lr"])))
                    ),
                    "muon_mlp": GroupDiagnostics(
                        "muon_mlp", u2w_rms_median=float(math.exp(gain_t + math.log(p_t["muon_mlp_lr"])))
                    ),
                    "muon_attn": GroupDiagnostics(
                        "muon_attn", u2w_rms_median=float(math.exp(gain_t + math.log(p_t["muon_attn_lr"])))
                    ),
                },
            )
        )
    ws = tp.update_weights(U_tgt, y_tgt, telemetries_target=tels_tgt)
    assert ws[1] >= ws[0] and ws[1] > 0.5  # View B (u2w) beats Raw View A under gain shift!
    x_int = np.array([0.35, 0.30, 0.32], dtype=np.float64)
    assert (
        check_grad(
            lambda x: float(tp.log_transfer_prior_np(x.reshape(1, -1), 5)[0]),
            lambda x: tp.log_transfer_prior_and_grad_np(x, 5)[1],
            x_int,
        )
        < 1e-5
    )
    # Adversarial inverted target rejects BOTH View A and View B.
    ws_adv = tp.update_weights(U_tgt, -y_tgt, telemetries_target=tels_tgt)
    assert all(w == 0.0 for w in ws_adv)


def test_v5_locked_defaults_and_safe_tat_trial0():
    from lightbench.hpo import FreezeThawScheduler, PriorStudy

    cfg = PrismBOConfig()
    assert cfg.use_grad_enhanced_gp is True
    assert cfg.use_winh_root_fallback is True
    assert cfg.use_telemetry_aligned_transfer is True
    assert cfg.kernel == "matern32"
    assert cfg.multiscale_raasp is False
    assert cfg.spherical_warp is False
    assert cfg.use_msr_init is False

    sp = SearchSpace([ParamSpec(f"x{i}", 0.0, 1.0) for i in range(4)])
    sched = FreezeThawScheduler(sp, total_steps=40, rungs=(10, 20, 40), seed=0)
    assert sched.use_group_additive is True
    assert sched.endgame_mult == 1.25
    assert sched.use_telemetry_aligned_transfer is True
    assert sched.fidelity_kernel == "matern32"
    assert sched.mf_acquisition == "log_ei"
    sched_off = FreezeThawScheduler(
        sp, total_steps=40, rungs=(10, 20, 40), use_telemetry_aligned_transfer=False, seed=0
    )
    assert sched_off.use_telemetry_aligned_transfer is False

    rng = np.random.default_rng(7)
    U = rng.random((12, 4))
    y_adv = -np.sum((U - 0.1) ** 2, axis=1)
    adv_study = PriorStudy(names=list(sp.names), X_unit=U, y=y_adv, name="adv")
    opt = PrismBO(sp, prior_studies=[adv_study], seed=0)
    u0 = opt.suggest_unit(1)[0]
    assert np.allclose(u0, sp.center(), atol=1e-12)
