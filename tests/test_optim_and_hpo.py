"""Tests for optimizer resolution (PyTorch + HeavyBall 4.0 + custom), PrecisionSpec, and HPOs."""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch

import lightbench
from lightbench.hpo import (
    FixedHPO,
    HPOConfig,
    HyperbandHPO,
    OptunaHPO,
    RandomHPO,
    SobolHPO,
    SuccessiveHalvingHPO,
    ZoomedSHAHPO,
    evaluate_probe,
)
from lightbench.modifiers import available_clips, available_emas, resolve_clip, resolve_ema
from lightbench.optim import OptimizerSpec, resolve_optimizer
from lightbench.precision import PrecisionSpec, available_precisions, float_stochastic_round, resolve_precision
from lightbench.schedule import available_schedules, resolve_schedule
from lightbench.task import Task, TaskState, get_template
from lightbench.types import SpaceDim, TaskMeta


def test_compact_search_spaces_torch_and_custom() -> None:
    sgd = resolve_optimizer("SGD")
    assert [d.name for d in sgd.space] == ["lr"]
    assert sgd.supports_multi_group and not sgd.needs_closure and not sgd.is_heavyball

    sgdm = resolve_optimizer("SGDM")
    assert [d.name for d in sgdm.space] == ["lr", "1mbeta1"]

    adamw = resolve_optimizer("AdamW")
    assert [d.name for d in adamw.space] == ["lr", "1mbeta1", "1mbeta2"]

    rmsprop = resolve_optimizer("RMSprop")
    assert [d.name for d in rmsprop.space] == ["lr", "1mbeta1", "1mbeta2"]
    assert rmsprop.to_group_kwargs({"lr": 1e-2, "1mbeta2": 0.01})["alpha"] == pytest.approx(0.99)

    lbfgs = resolve_optimizer("LBFGS")
    assert [d.name for d in lbfgs.space] == ["lr"]
    assert lbfgs.needs_closure and not lbfgs.supports_multi_group

    custom = resolve_optimizer(torch.optim.Adagrad, space=(SpaceDim("lr", 1e-4, 1.0, log=True),))
    assert isinstance(custom, OptimizerSpec)
    assert [d.name for d in custom.space] == ["lr"]

    with pytest.raises(ValueError, match="storage="):
        resolve_optimizer("torch:AdamW", storage="bf16+8")


def test_heavyball_4_resolution_and_active_spaces() -> None:
    pytest.importorskip("heavyball")
    tpl_mat = get_template("kronecker_quadratic", 0.2, "cpu", torch.float32, seed=0)
    tpl_vec = get_template("ill_conditioned", 0.2, "cpu", torch.float32, seed=0)

    soap = resolve_optimizer("SOAP")
    assert soap.is_heavyball and not soap.supports_multi_group
    soap_mat_dims = [d.name for d in soap.active_space(tpl_mat.init_params)]
    assert set(soap_mat_dims) == {"lr", "1mbeta1", "1mbeta2", "1mshampoo_beta"}
    soap_vec_dims = [d.name for d in soap.active_space(tpl_vec.init_params)]
    assert set(soap_vec_dims) == {"lr", "1mbeta1", "1mbeta2"}

    muon = resolve_optimizer("Muon")
    assert muon.is_heavyball
    assert [d.name for d in muon.active_space(tpl_mat.init_params)] == ["lr", "1mbeta1"]
    assert [d.name for d in muon.active_space(tpl_vec.init_params)] == ["lr", "1mbeta1"]
    if hasattr(torch.optim, "Muon"):
        t_muon = resolve_optimizer("torch:Muon")
        assert not t_muon.is_heavyball

    normuon = resolve_optimizer("NorMuon")
    assert {d.name for d in normuon.active_space(tpl_mat.init_params)} == {"lr", "1mbeta1", "1mbeta2"}
    assert [d.name for d in normuon.active_space(tpl_vec.init_params)] == ["lr", "1mbeta1"]

    kron = resolve_optimizer("PSGDKron")
    assert {d.name for d in kron.active_space(tpl_mat.init_params)} == {"lr", "1mbeta1", "precond_lr"}
    assert {d.name for d in kron.active_space(tpl_vec.init_params)} == {"lr", "1mbeta1", "precond_lr"}

    ademamix = resolve_optimizer("AdEMAMix")
    assert {"alpha", "1mbeta1", "1mbeta2", "1mbeta3"}.issubset({d.name for d in ademamix.space})
    kw_ad = ademamix.to_group_kwargs({"lr": 1e-3, "1mbeta1": 0.1, "1mbeta2": 0.01, "1mbeta3": 0.001, "alpha": 3.0})
    assert kw_ad["alpha"] == pytest.approx(3.0)
    assert len(kw_ad["betas"]) == 3

    cautious = resolve_optimizer("cautious-AdamW")
    assert cautious.is_heavyball and cautious.fixed_kwargs.get("caution") is True
    mars = resolve_optimizer("mars-AdamW")
    assert mars.is_heavyball and mars.fixed_kwargs.get("mars") is True
    assert "mars_gamma" in [d.name for d in mars.space]

    for storage, expected_sd in (
        ("float32", "float32"),
        ("bfloat16", "bfloat16"),
        ("float16", "float16"),
        ("bf16+8", "bfloat16+8"),
        ("bf16+16", "bfloat16+16"),
    ):
        spec = resolve_optimizer("hb:AdamW", storage=storage)
        assert spec.storage == expected_sd
        assert spec.is_heavyball


def test_heavyball_optimizers_and_storage_run_cleanly() -> None:
    pytest.importorskip("heavyball")
    tpl = get_template("kronecker_quadratic", 0.0, "cpu", torch.float32, seed=0)
    hpo = ZoomedSHAHPO(explore_configs=4, warm_configs=0, zoom_configs=2)
    for name in ("hb:AdamW", "SOAP", "PSGDKron", "Muon", "mars-AdamW", "cautious-AdamW", "AdEMAMix", "hb:SFAdamW"):
        rec = evaluate_probe(resolve_optimizer(name), tpl, steps=64, hpo=hpo, check_every=16, seed=0)
        assert math.isfinite(rec.best_metric), f"{name} produced non-finite best_metric"
        assert rec.step_evals > 0

    for storage in ("float32", "bfloat16", "float16", "bfloat16+8", "bfloat16+16"):
        spec = resolve_optimizer("hb:AdamW", storage=storage)
        rec = evaluate_probe(
            spec, tpl, steps=64, hpo=FixedHPO({"lr": 0.05, "1mbeta1": 0.1, "1mbeta2": 0.01}), check_every=16
        )
        assert rec.storage == storage
        assert math.isfinite(rec.best_metric)

    # Confirm bfloat16+8 really allocates int8 ECC buffers (not silently running float32).
    w = torch.nn.Parameter(torch.randn(8, 8))
    opt_ecc = resolve_optimizer("hb:AdamW", storage="bfloat16+8").build([w], lr=0.01)
    with torch.compiler.set_stance("force_eager"):
        w.square().sum().backward()
        opt_ecc.step()
    assert any(k.endswith(".ecc") and v.dtype == torch.int8 for k, v in opt_ecc.state[w].items())

    # Confirm mars-AdamW really allocates mars_old_grad state.
    w2 = torch.nn.Parameter(torch.randn(8, 8))
    opt_mars = resolve_optimizer("mars-AdamW").build([w2], lr=0.01)
    with torch.compiler.set_stance("force_eager"):
        w2.square().sum().backward()
        opt_mars.step()
    assert "mars_old_grad" in opt_mars.state[w2]

    # Confirm SFAdamW space never hits invalid betas[0] == 0 on eval().
    sf_spec = resolve_optimizer("hb:SFAdamW")
    sf_cfg = {d.name: d.decode(1.0) for d in sf_spec.space}
    sf_cfg["lr"] = 1e-3
    rec_sf = evaluate_probe(sf_spec, tpl, steps=8, hpo=FixedHPO(sf_cfg), check_every=4, seed=0)
    assert math.isfinite(rec_sf.best_metric)


def test_precision_presets_and_stochastic_rounding() -> None:
    assert lightbench.resolve_dtype("bf16") is torch.bfloat16
    assert lightbench.resolve_dtype("fp16") is torch.float16
    assert lightbench.resolve_dtype("fp32") is torch.float32
    assert lightbench.resolve_dtype("fp64") is torch.float64
    with pytest.raises(ValueError):
        lightbench.resolve_dtype("int999")
    with pytest.raises(TypeError):
        lightbench.resolve_dtype(object())

    # Stochastic rounding produces values strictly on the bfloat16 grid and is unbiased in expectation.
    x = torch.full((4096,), 1.001, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(0)
    sr = float_stochastic_round(x, torch.bfloat16, gen)
    assert torch.equal(sr, sr.to(torch.bfloat16).to(torch.float32))
    assert abs(sr.mean().item() - 1.001) < 1e-3

    # Verify non-finite values survive fp8 / sr.
    x_nf = torch.tensor([0.0, float("inf"), float("-inf"), float("nan")])
    out_sr = float_stochastic_round(x_nf, torch.bfloat16, gen)
    assert torch.isposinf(out_sr[1]) and torch.isneginf(out_sr[2]) and torch.isnan(out_sr[3])

    tpl_f32 = get_template("ill_conditioned", 0.0, "cpu", torch.float32, seed=0)
    fixed = FixedHPO({"lr": 0.1, "1mbeta1": 0.1, "1mbeta2": 0.01})
    opt = resolve_optimizer("AdamW")
    for pname in available_precisions():
        prec = resolve_precision(pname)
        tpl = get_template("ill_conditioned", 0.0, "cpu", prec.compute_dtype, seed=0)
        rec = evaluate_probe(opt, tpl, steps=32, hpo=fixed, precision=prec, check_every=16, seed=0)
        assert rec.precision == prec.name
        if pname == "float16":
            # torch.optim.AdamW(eps=1e-8) underflows eps -> 0 in native fp16; verify clean failure, not crash,
            # and verify eps=1e-4 succeeds cleanly.
            opt_fp16 = resolve_optimizer("AdamW", fixed_kwargs={"eps": 1e-4})
            rec_safe = evaluate_probe(opt_fp16, tpl, steps=32, hpo=fixed, precision=prec, check_every=16, seed=0)
            assert math.isfinite(rec_safe.best_metric), "float16 with eps=1e-4 failed"
        else:
            assert math.isfinite(rec.best_metric), f"precision {pname} failed"

    # Custom PrecisionSpec hook executes cleanly.
    called = {"n": 0}

    def _custom_g(g: torch.Tensor, _gen: torch.Generator) -> torch.Tensor:
        called["n"] += 1
        return g.clamp(-1.0, 1.0)

    cprec = PrecisionSpec("clipped_g", grad_quant=_custom_g)
    evaluate_probe(opt, tpl_f32, steps=16, hpo=fixed, precision=cprec, check_every=16, seed=0)
    assert called["n"] > 0


def test_all_hpos_respect_budget_and_solve_easy() -> None:
    tpl = get_template("ill_conditioned", 0.0, "cpu", torch.float32, seed=0)
    spec = resolve_optimizer("AdamW")
    steps = 128
    budget = 6.0
    max_evals = round(budget * steps)

    hpos = [
        RandomHPO(budget=budget),
        SobolHPO(budget=budget),
        SuccessiveHalvingHPO(budget=budget),
        ZoomedSHAHPO(budget=budget, warm_configs=2),
        HyperbandHPO(budget=budget),
    ]
    optuna = pytest.importorskip("optuna")
    assert optuna is not None
    hpos.extend([OptunaHPO("tpe", budget=budget), OptunaHPO("cmaes", budget=budget), OptunaHPO("gp", budget=budget)])

    for hpo in hpos:
        rec = evaluate_probe(spec, tpl, steps=steps, hpo=hpo, check_every=16, seed=0)
        assert rec.step_evals <= max_evals, f"{hpo.name}: {rec.step_evals} > {max_evals}"
        assert math.isfinite(rec.best_metric)
        assert rec.progress > 0.2, f"{hpo.name}: weak progress {rec.progress}"


def test_hpo_closure_fallback_lbfgs_and_warm_start() -> None:
    tpl = get_template("ill_conditioned", 0.0, "cpu", torch.float32, seed=0)
    spec = resolve_optimizer("LBFGS")
    rec = evaluate_probe(
        spec, tpl, steps=64, hpo=ZoomedSHAHPO(explore_configs=4, warm_configs=0, zoom_configs=2), check_every=8, seed=0
    )
    assert rec.solved is True

    adamw = resolve_optimizer("AdamW")
    rec_a = evaluate_probe(
        adamw, tpl, steps=256, hpo=HPOConfig(explore_configs=12, warm_configs=4, zoom_configs=6, check_every=16), seed=0
    )
    assert rec_a.solved is True
    tpl2 = get_template("ill_conditioned", 0.1, "cpu", torch.float32, seed=0)
    rec_b = evaluate_probe(
        adamw,
        tpl2,
        steps=256,
        hpo=HPOConfig(explore_configs=12, warm_configs=4, zoom_configs=6, check_every=16),
        warm_starts=[rec_a.hparams],
        seed=1,
    )
    assert rec_b.solved is True


def test_schedule_presets_and_execution() -> None:
    presets = available_schedules()
    for name in ("constant", "warmup_constant", "cosine", "cosine_zero", "wsd", "linear", "inv_sqrt"):
        assert name in presets

    assert resolve_schedule("constant").fn(0, 100) == pytest.approx(1.0)
    assert resolve_schedule("constant").fn(99, 100) == pytest.approx(1.0)
    cos = resolve_schedule("cosine")
    assert 0.0 < cos.fn(0, 100) < 0.3
    assert cos.fn(4, 100) == pytest.approx(1.0)
    assert cos.fn(99, 100) == pytest.approx(0.01, abs=1e-6)
    cos0 = resolve_schedule("cosine_zero")
    assert cos0.fn(99, 100) == pytest.approx(0.0, abs=1e-6)
    wsd = resolve_schedule("wsd")
    assert wsd.fn(50, 100) == pytest.approx(1.0)
    assert wsd.fn(79, 100) == pytest.approx(1.0)
    assert wsd.fn(99, 100) == pytest.approx(0.01, abs=1e-6)
    lin = resolve_schedule("linear")
    assert lin.fn(99, 100) == pytest.approx(0.01, abs=1e-6)
    assert resolve_schedule("inv_sqrt").fn(99, 100) < 0.5
    with pytest.raises(ValueError, match="Unknown schedule"):
        resolve_schedule("does_not_exist")

    tpl = get_template("ill_conditioned", 0.0, "cpu", torch.float32, seed=0)
    opt_names = ("AdamW", "hb:SOAP") if importlib.util.find_spec("heavyball") is not None else ("AdamW",)
    for opt_name in opt_names:
        opt = resolve_optimizer(opt_name)
        for sched_name in ("cosine", "wsd"):
            rec = evaluate_probe(
                opt,
                tpl,
                schedule=sched_name,
                steps=256,
                hpo=HPOConfig(explore_configs=12, warm_configs=0, zoom_configs=6, check_every=16),
                seed=0,
            )
            assert rec.schedule == sched_name
            assert rec.solved is True


def test_modifiers_clip_and_ema_execution() -> None:
    for name in ("none", "norm0.5", "norm1", "norm5", "agc", "value1"):
        assert name in available_clips()
        assert resolve_clip(name).name == name
    for name in ("none", "ema99", "ema995", "swa"):
        assert name in available_emas()
        assert resolve_ema(name).name == name
    with pytest.raises(ValueError, match="Unknown clip"):
        resolve_clip("bad_clip")
    with pytest.raises(ValueError, match="Unknown ema"):
        resolve_ema("bad_ema")

    tpl = get_template("heavy_tail_noise", 0.25, "cpu", torch.float32, seed=0)
    fixed_adam = FixedHPO({"lr": 0.05, "1mbeta1": 0.1, "1mbeta2": 0.01})
    base = evaluate_probe(
        resolve_optimizer("AdamW"), tpl, steps=96, hpo=fixed_adam, check_every=16, seed=0, confirm_stochastic=False
    )
    for cname in ("norm1", "agc", "value1"):
        rec = evaluate_probe(
            resolve_optimizer("AdamW"),
            tpl,
            steps=96,
            hpo=fixed_adam,
            clip=cname,
            check_every=16,
            seed=0,
            confirm_stochastic=False,
        )
        assert rec.clip == cname
        assert math.isfinite(rec.best_metric)

    rec_ema = evaluate_probe(
        resolve_optimizer("AdamW"),
        tpl,
        steps=96,
        hpo=fixed_adam,
        ema="ema99",
        check_every=16,
        seed=0,
        confirm_stochastic=False,
    )
    rec_swa = evaluate_probe(
        resolve_optimizer("AdamW"),
        tpl,
        steps=96,
        hpo=fixed_adam,
        ema="swa",
        check_every=16,
        seed=0,
        confirm_stochastic=False,
    )
    assert rec_ema.ema == "ema99" and math.isfinite(rec_ema.best_metric)
    assert rec_swa.ema == "swa" and math.isfinite(rec_swa.best_metric)
    assert rec_ema.best_metric != base.best_metric or rec_swa.best_metric != base.best_metric

    # Verify slab optimizer compatibility (HeavyBall SOAP) with clipping + EMA.
    pytest.importorskip("heavyball")
    tpl_mat = get_template("kronecker_quadratic", 0.0, "cpu", torch.float32, seed=0)
    rec_slab = evaluate_probe(
        resolve_optimizer("hb:SOAP"),
        tpl_mat,
        steps=64,
        hpo=ZoomedSHAHPO(explore_configs=4, warm_configs=0, zoom_configs=0),
        clip="norm1",
        ema="ema99",
        check_every=16,
        seed=0,
    )
    assert rec_slab.clip == "norm1" and rec_slab.ema == "ema99"
    assert math.isfinite(rec_slab.best_metric)


def test_tune_weight_decay_and_configs_solved() -> None:
    for name in ("SGD", "SGDM", "AdamW"):
        spec = resolve_optimizer(name, tune_weight_decay=True)
        assert "weight_decay" in [d.name for d in spec.space]
        assert spec.to_group_kwargs({"lr": 0.01, "weight_decay": 1e-3})["weight_decay"] == pytest.approx(1e-3)

    if pytest.importorskip("heavyball"):
        soap = resolve_optimizer("hb:SOAP", tune_weight_decay=True)
        assert "weight_decay" in [d.name for d in soap.space]

    tpl = get_template("ill_conditioned", 0.0, "cpu", torch.float32, seed=0)
    rec_wd = evaluate_probe(
        resolve_optimizer("AdamW", tune_weight_decay=True),
        tpl,
        steps=128,
        hpo=ZoomedSHAHPO(explore_configs=6, warm_configs=0, zoom_configs=0),
        check_every=16,
        seed=0,
    )
    assert math.isfinite(rec_wd.best_metric)
    assert "weight_decay" in rec_wd.hparams

    rec_ok = evaluate_probe(
        resolve_optimizer("AdamW"),
        tpl,
        steps=256,
        hpo=FixedHPO({"lr": 0.1, "1mbeta1": 0.1, "1mbeta2": 0.01}),
        check_every=16,
        seed=0,
    )
    assert rec_ok.solved is True
    assert rec_ok.configs_solved >= 1
    assert 0.0 < rec_ok.solve_rate <= 1.0

    rec_fail = evaluate_probe(
        resolve_optimizer("SGD"),
        tpl,
        steps=16,
        hpo=FixedHPO({"lr": 1e-8}),
        check_every=16,
        seed=0,
    )
    assert rec_fail.solved is False
    assert rec_fail.configs_solved == 0
    assert rec_fail.solve_rate == pytest.approx(0.0)


class _SeedLuckyTask(Task):
    meta = TaskMeta(
        name="_seed_lucky_test",
        family="stochastic",
        summary="Synthetic task that passes only on lucky data_seed stream to test held-out confirmation.",
        default_steps=32,
        stochastic=True,
    )

    @classmethod
    def describe_difficulty(cls, d: float) -> str:
        return f"d={d:.2f}"

    def __init__(self, difficulty: float, device: torch.device, dtype: torch.dtype, seed: int) -> None:
        super().__init__(
            difficulty, device, dtype, seed, (torch.tensor([1.0], dtype=torch.float64),), target_metric=0.5
        )

    def sample_batch(self, step: int, gen: torch.Generator) -> float:
        # Unseen confirmation data_seed (seed + 100_003) produces a large penalty on the SAME template.
        return 0.0 if float(torch.rand((), generator=gen).item()) < 0.5 else 5.0

    def loss_batch(self, stacked, batch, step, state: TaskState):
        return stacked[0].squeeze(-1).square()

    def metric_batch(self, stacked, step, state: TaskState):
        penalty = 0.0 if state.shared.get("lucky", False) else 5.0
        return stacked[0].squeeze(-1).abs() + penalty

    def new_state(self, n: int, steps: int | None = None) -> TaskState:
        return TaskState(shared={"lucky": False})


def test_confirm_stochastic_and_max_trial_seconds() -> None:
    # Make confirmation fail strictly when called with a different data_seed on the SAME template.
    class _DataStreamLuckyTask(_SeedLuckyTask):
        def loss_batch(self, stacked, batch, step, state: TaskState):
            if step == 0:
                state.shared["lucky"] = batch == 0.0
            return super().loss_batch(stacked, batch, step, state)

    tpl = _DataStreamLuckyTask.build_template(0.0, torch.device("cpu"), torch.float32, seed=0)
    opt = resolve_optimizer("SGD")
    fixed = FixedHPO({"lr": 0.5})
    # Find a seed where lucky_seed < 0.5 and lucky_seed + 100_003 >= 0.5.
    lucky_seed = next(
        s
        for s in range(500)
        if float(torch.rand((), generator=lightbench.task.make_cpu_generator(s, salt=999))) < 0.5
        and float(torch.rand((), generator=lightbench.task.make_cpu_generator(s + 100_003, salt=999))) >= 0.5
    )

    unconfirmed = evaluate_probe(
        opt, tpl, steps=32, hpo=fixed, check_every=8, seed=lucky_seed, confirm_stochastic=False
    )
    assert unconfirmed.solved is True

    confirmed = evaluate_probe(opt, tpl, steps=32, hpo=fixed, check_every=8, seed=lucky_seed, confirm_stochastic=True)
    assert confirmed.solved is False
    assert confirmed.configs_solved == 0
    assert confirmed.step_evals > unconfirmed.step_evals

    # Genuinely solvable stochastic task passes confirmation.
    tpl_real = get_template("noisy_quadratic", 0.0, "cpu", torch.float32, seed=0)
    rec_real = evaluate_probe(
        resolve_optimizer("AdamW"),
        tpl_real,
        steps=256,
        hpo=FixedHPO({"lr": 0.1, "1mbeta1": 0.1, "1mbeta2": 0.01}),
        check_every=32,
        seed=0,
        confirm_stochastic=True,
    )
    assert rec_real.solved is True
    assert rec_real.configs_solved == 1

    # Tiny wall-time cap terminates cleanly.
    rec_cap = evaluate_probe(
        resolve_optimizer("AdamW"),
        tpl_real,
        steps=512,
        hpo=ZoomedSHAHPO(explore_configs=12, warm_configs=0, zoom_configs=0),
        check_every=16,
        seed=0,
        max_trial_seconds=0.001,
    )
    assert rec_cap.step_evals >= 0


def test_batch_size_scaling_confirmation_preserves_effective_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    from lightbench import hpo as hpo_mod

    seen: list[tuple[int, int, object]] = []
    orig_init = hpo_mod.TrialEvaluator.__init__

    def _spy_init(self, opt_spec, template, precision, **kwargs):
        orig_init(self, opt_spec, template, precision, **kwargs)
        seen.append((self.steps, self.data_seed, self.template))

    monkeypatch.setattr(hpo_mod.TrialEvaluator, "__init__", _spy_init)
    tpl = get_template("batch_size_scaling", 0.5, "cpu", torch.float32, seed=0)
    rec = evaluate_probe(
        resolve_optimizer("AdamW"),
        tpl,
        steps=1024,
        hpo=FixedHPO({"lr": 0.1, "1mbeta1": 0.1, "1mbeta2": 0.01}),
        check_every=32,
        seed=0,
        confirm_stochastic=True,
    )
    assert rec.solved is True
    assert len(seen) == 2
    assert seen[0][0] == 181 and seen[1][0] == 181
    assert seen[1][1] == seen[0][1] + 100_003
    assert seen[1][2] is seen[0][2]


def test_lbfgs_batched_matches_single_on_stateful_tasks() -> None:
    opt = resolve_optimizer("LBFGS")
    cfgs = [{"lr": 0.01}, {"lr": 0.5}, {"lr": 1.0}]
    for tname in ("moving_target", "stale_gradients"):
        tpl = get_template(tname, 0.2, "cpu", torch.float32, seed=0)
        ev_b = lightbench.TrialEvaluator(opt, tpl, resolve_precision("float32"), steps=64, check_every=32)
        res_b = {r.config["lr"]: r for r in ev_b.evaluate(cfgs)}
        for cfg in cfgs:
            ev_s = lightbench.TrialEvaluator(opt, tpl, resolve_precision("float32"), steps=64, check_every=32)
            r_s = ev_s.evaluate([cfg])[0]
            rb = res_b[cfg["lr"]]
            if rb.steps_run != r_s.steps_run:
                # Another replica solved early and halted the batch; verify matched solved replicas directly.
                assert any(r.solved and r.steps_run == rb.steps_run for r in res_b.values())
                continue
            if math.isfinite(r_s.best_metric):
                assert math.isclose(rb.best_metric, r_s.best_metric, rel_tol=1e-4, abs_tol=1e-4), (
                    f"{tname} lr={cfg['lr']}: batched={rb.best_metric} vs single={r_s.best_metric}"
                )
            else:
                assert not math.isfinite(rb.best_metric)


def test_param_quant_replica_isolation_and_nan_safety() -> None:
    from lightbench.precision import uniform_quantize

    x = torch.stack([torch.ones(4, 4), torch.full((4, 4), float("nan"))])
    q_int8 = uniform_quantize(x, 8)
    assert torch.isfinite(q_int8[0]).all() and torch.allclose(q_int8[0], torch.ones(4, 4), atol=0.02)
    q_blk = uniform_quantize(x.reshape(-1), 8, block_size=8)
    assert torch.isfinite(q_blk[:16]).all()

    tpl = get_template("dense_quadratic", 0.4, "cpu", torch.float32, seed=0)
    opt = resolve_optimizer("AdamW")
    cfg_good = {"lr": 0.05, "1mbeta1": 0.1, "1mbeta2": 0.01}
    cfg_bad = {"lr": 100.0, "1mbeta1": 0.1, "1mbeta2": 0.01}
    for pname in ("weight_fp8_e4m3", "weight_int8", "weight_int4"):
        prec = resolve_precision(pname)
        ev_ref = lightbench.TrialEvaluator(opt, tpl, prec, steps=128, check_every=32)
        r_ref = ev_ref.evaluate([cfg_good, cfg_good])[0]
        ev_bad = lightbench.TrialEvaluator(opt, tpl, prec, steps=128, check_every=32)
        r_batch = {r.config["lr"]: r.best_metric for r in ev_bad.evaluate([cfg_good, cfg_bad])}
        assert math.isclose(r_ref.best_metric, r_batch[0.05], rel_tol=1e-5, abs_tol=1e-6), (
            f"{pname}: ref={r_ref.best_metric} vs w/bad_sibling={r_batch[0.05]}"
        )


def test_sfadamw_train_mode_restored_after_evaluate() -> None:
    pytest.importorskip("heavyball")
    tpl = get_template("kronecker_quadratic", 0.0, "cpu", torch.float32, seed=0)
    spec = resolve_optimizer("hb:SFAdamW")
    cfg = {"lr": 0.05, "1mbeta1": 0.1, "1mbeta2": 0.01}
    ev_dense = lightbench.TrialEvaluator(spec, tpl, resolve_precision("float32"), steps=32, check_every=4)
    ev_end = lightbench.TrialEvaluator(spec, tpl, resolve_precision("float32"), steps=32, check_every=32)
    r_dense = ev_dense.evaluate([cfg])[0]
    r_end = ev_end.evaluate([cfg])[0]
    assert math.isfinite(r_dense.best_metric) and math.isfinite(r_end.best_metric)
    # Verify final step matches when mode restoration keeps train() active between eval checks.
    assert r_dense.best_metric <= r_end.best_metric + 1e-5

    # Explicitly assert train() is called after every eval() inside _evaluate().
    calls: list[str] = []
    orig_build = OptimizerSpec.build

    def _spy_build(self, params_or_groups, **extra):
        opt = orig_build(self, params_or_groups, **extra)
        orig_train, orig_eval = opt.train, opt.eval

        def _t(mode: bool = True):
            calls.append("train" if mode else "eval")
            return orig_train(mode)

        def _e():
            return orig_eval()

        opt.train, opt.eval = _t, _e
        return opt

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(OptimizerSpec, "build", _spy_build)
        ev = lightbench.TrialEvaluator(spec, tpl, resolve_precision("float32"), steps=16, check_every=4)
        ev.evaluate([cfg])
    assert calls.count("eval") >= 3
    assert calls[-1] == "train"


def test_optuna_gp_tpe_handle_diverged_trials() -> None:
    pytest.importorskip("optuna")
    tpl = get_template("ill_conditioned", 0.0, "cpu", torch.float32, seed=0)
    spec = resolve_optimizer("AdamW")
    for sampler_name in ("gp", "tpe"):
        hpo = OptunaHPO(sampler_name, budget=12.0)
        sampler = hpo._make_sampler(len(spec.space), seed=0, n_trials=12)
        n_start = getattr(sampler, "_n_startup_trials", getattr(sampler, "n_startup_trials", None))
        assert n_start is not None and n_start < 12
        rec = evaluate_probe(spec, tpl, steps=128, hpo=hpo, check_every=16, seed=0)
        assert math.isfinite(rec.best_metric) and rec.progress > 0.2


def test_lr_only_preserves_native_defaults_and_sgdm_momentum() -> None:
    adam_lr = resolve_optimizer("AdamW", lr_only=True)
    assert [d.name for d in adam_lr.space] == ["lr"]
    kw = adam_lr.to_group_kwargs({"lr": 1e-3})
    assert kw["lr"] == pytest.approx(1e-3)
    # Must NOT overwrite AdamW's native betas=(0.9, 0.999) when 1mbeta1/1mbeta2 are absent.
    assert "betas" not in kw

    sgdm_lr = resolve_optimizer("SGDM", lr_only=True)
    assert [d.name for d in sgdm_lr.space] == ["lr"]
    assert sgdm_lr.to_group_kwargs({"lr": 0.1})["momentum"] == pytest.approx(0.9)

    adam_lr_wd = resolve_optimizer("AdamW", lr_only=True, tune_weight_decay=True)
    assert [d.name for d in adam_lr_wd.space] == ["lr", "weight_decay"]

    # Coercing an existing full-space OptimizerSpec down to lr_only works cleanly.
    trimmed = resolve_optimizer(resolve_optimizer("AdamW"), lr_only=True)
    assert [d.name for d in trimmed.space] == ["lr"]

    pytest.importorskip("heavyball")
    soap_lr = resolve_optimizer("hb:SOAP", lr_only=True)
    assert [d.name for d in soap_lr.space] == ["lr"]
    assert "betas" not in soap_lr.to_group_kwargs({"lr": 1e-2})


def test_zoom_sha_v2_crossover_rescue_rosenbrock_and_lion() -> None:
    # Exact regression tests for the early-rung SHA crossover bug fixed by 2-bracket ZoomedSHAHPO.
    tpl_ros = get_template("rosenbrock", 0.5, "cpu", torch.float32, seed=1)
    assert tpl_ros.task.meta.stagnation_pruning is False
    rec_ros = evaluate_probe(
        resolve_optimizer("AdamW"),
        tpl_ros,
        steps=tpl_ros.task.meta.default_steps,
        hpo=ZoomedSHAHPO(),
        check_every=32,
        seed=1,
    )
    assert rec_ros.solved is True, f"ZoomedSHAHPO v2 failed Rosenbrock crossover rescue: best={rec_ros.best_metric}"

    pytest.importorskip("heavyball")
    tpl_ill = get_template("ill_conditioned", 0.5, "cpu", torch.float32, seed=0)
    rec_lion = evaluate_probe(
        resolve_optimizer("hb:Lion"),
        tpl_ill,
        steps=tpl_ill.task.meta.default_steps,
        hpo=ZoomedSHAHPO(),
        check_every=32,
        seed=0,
    )
    assert rec_lion.solved is True, f"ZoomedSHAHPO v2 failed Lion crossover rescue: best={rec_lion.best_metric}"
