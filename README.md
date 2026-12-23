# LightBench 2.0

A minimal, general capability benchmark for PyTorch optimizers and adjacent training axes: hyperparameter tuning algorithms, data types, mixed precision, stochastic rounding, weight/gradient quantizations, learning-rate schedules, gradient clipping, weight averaging (EMA/SWA), weight-decay tuning, and optimizer-state storage/ECC.

LightBench 2.0 is built on four composable primitives:

1. **`Task`** — a continuous difficulty curve `d ∈ [0, 1]` (score `0..100`) with exact finite minimizers, batched replica execution, held-out stochastic confirmation (`confirm_stochastic=True`), and multi-dtype support (`float64`, `float32`, `bfloat16`, `float16`).
2. **`Candidate = OptimizerSpec × HPO × PrecisionSpec × ScheduleSpec × ClipSpec × EMASpec`** — decouples the optimizer (including state `storage`/ECC and optional `--tune-wd`), hyperparameter search algorithm, numeric/quantization format, LR schedule, gradient clipping, and weight averaging so any axis can be swept cleanly at fixed settings, step budget, or wall-time cap (`--max-trial-seconds`).
3. **`Runner`** — global-efficiency adaptive bisection across `(candidate, task, seed)` cells with `ProcessPoolExecutor(spawn)` dynamic `FIRST_COMPLETED` scheduling (CPU and multi-GPU `cuda:{i}` dispatch), dominance pruning (`rank` / `best` / `full`), `TransferHPO` dependency gating, and resumable JSONL v2.1 caching.
4. **`BenchmarkResult`** — separates deterministic *evaluation uncertainty* (`Eval [lo, hi]`, shrinking to `0` as bisection converges) from *task-sampling uncertainty* (`95% CI [lo, hi]`, paired bootstrap), tracks hyperparameter basin width (`HP%`, `configs_solved / configs_tried`), and provides tie-symmetric pairwise comparisons (`P(A>B) + P(B>A) = 1`) and post-hoc filtering/grouping across every axis.

## Installation

```bash
pip install -e .
pip install -e ".[heavyball]"   # HeavyBall 4.0 optimizers, state storage & ECC
pip install -e ".[optuna]"      # Optuna TPE, CMA-ES, and GP HPO samplers
pip install -e ".[dev]"         # pytest and ruff
```

Core dependencies: `torch>=2.2`, `numpy>=1.26`, `typer>=0.12`. Zero dataset downloads. Runs on CPU and CUDA across `float64`, `float32`, `bfloat16`, and `float16`. `lightbench` sets `TORCHDYNAMO_DISABLE=1` before importing PyTorch/HeavyBall so eager execution avoids inductor compilation overhead on compact tasks.

## Quick Start (CLI)

```bash
# Inspect all 25 tasks, 17 precision/quantization presets, 7 LR schedules, and 10 stabilizer presets
lightbench tasks
lightbench precisions
lightbench schedules
lightbench modifiers

# 1. Race optimizers
lightbench run \
  --opt SGD --opt SGDM --opt AdamW --opt hb:SOAP --opt hb:MARSAdamW \
  --mode rank --tol 0.05 --workers 8 --output opts.jsonl --matrix

# 2. Compare HPO algorithms at an equal step-eval budget (12 full-run equivalents)
lightbench run \
  --opt AdamW --opt hb:SOAP \
  --hpo random --hpo sobol --hpo sha --hpo zoom_sha --hpo hyperband --hpo tpe --hpo cmaes \
  --budget 12 --workers 8 --output hpo.jsonl --matrix

# 3. Compare dtypes, mixed precision, stochastic rounding, and quantizations
lightbench run \
  --opt AdamW \
  --precision float32 --precision amp_bf16 --precision bf16_sr --precision bfloat16 \
  --precision grad_fp8_e4m3 --precision grad_int4 --precision weight_int8 \
  --workers 8 --output prec.jsonl --matrix

# 4. Compare LR schedules across optimizers
lightbench run \
  --opt AdamW --opt hb:SOAP \
  --schedule constant --schedule warmup_constant --schedule cosine --schedule wsd --schedule linear \
  --workers 8 --output sched.jsonl --matrix

# 5. Sweep gradient clipping, weight averaging (EMA/SWA), and tuned weight decay
lightbench run \
  --opt SGD --opt SGDM --opt AdamW --opt hb:Muon \
  --clip none --clip norm1 --clip agc --clip value1 \
  --ema none --ema ema995 --ema swa --tune-wd \
  --workers 8 --output mods.jsonl --matrix

# 6. Isolate HeavyBall 4.0 optimizer-state storage & ECC via TransferHPO
lightbench run \
  --opt hb:AdamW --storage float32 --storage bfloat16 --storage bf16+8 --storage bf16+16 \
  --hpo zoom_sha --hpo "transfer:hb:AdamW[float32]" \
  --workers 8 --output storage.jsonl

# Slice, group, and compare saved JSONL logs without re-running
lightbench report opts.jsonl --group-by family --markdown
lightbench report opts.jsonl --compare hb:SOAP,AdamW
lightbench report prec.jsonl --group-by precision --matrix
lightbench report sched.jsonl --group-by schedule --matrix
lightbench report mods.jsonl --group-by clip --matrix
```

## Quick Start (Python API)

```python
import lightbench

tasks = lightbench.suite(families=["conditioning", "geometry", "neural"])

# Build any Cartesian product over optimizers × HPOs × precisions × storages × schedules × clips × EMAs
cands = lightbench.grid(
    ["AdamW", "hb:SOAP"],
    hpos=["zoom_sha", "hyperband", "cmaes"],
    precisions=["float32", "amp_bf16", "bf16_sr"],
    schedules=["constant", "wsd"],
    clips=["none", "agc"],
    emas=["none", "ema995"],
    budget=12.0,
)
result = lightbench.run(
    cands,
    tasks=tasks,
    config=lightbench.RunConfig(
        mode="rank",
        tol=0.05,
        workers=8,
        confirm_stochastic=True,
        tune_weight_decay=False,
        max_trial_seconds=None,
        cache_path="run.jsonl",
    ),
)

print(result.format_table(result.aggregate(group_by="schedule"), markdown=True))
print(
    result.filter(optimizers=["AdamW"], clips=["none"], emas=["none"]).compare(
        "AdamW[amp_bf16,clip:none,ema:none]@wsd/zoom_sha",
        "AdamW[float32,clip:none,ema:none]@wsd/zoom_sha",
    )
)

# HeavyBall 4.0 state storage/ECC transfer from float32
src = lightbench.grid(["hb:AdamW"], storages=["float32"])[0]
dst = lightbench.grid(["hb:AdamW"], storages=["bfloat16", "bf16+8", "bf16+16"], hpos=[f"transfer:{src.name}"])
ecc_res = lightbench.run([src, *dst], tasks=tasks, config=lightbench.RunConfig(mode="full", tol=0.08, workers=8))
```

## Task Suite (6 Families, 25 Tasks)

All 25 tasks support `float64`, `float32`, `bfloat16`, and `float16` with finite minimizers and nonzero gradients at `d ∈ {0, 0.5, 1}`. 22 of 25 tasks include 2D matrix parameters (21 matrix + 1 mixed 2D/1D `layer_scale`), exercising matrix-aware optimizers (`Muon`, `NorMuon`, `SOAP`, `PSGDKron`) across every family:

| Family | Tasks | What It Measures |
|---|---|---|
| `conditioning` (6) | `ill_conditioned`, `kronecker_quadratic`, `sylvester_quadratic`, `layer_scale`, `init_scale`, `precision_swamping` | Diagonal, factorable Kronecker, and non-factorable Sylvester curvature; mixed 2D/1D layer-scale mismatch; mixed-shape rotated `κ=100` init-radius mismatch; rotated `bf16`-exact shifted quadratic exposing RTN rounding swamping |
| `geometry` (3) | `rosenbrock`, `matrix_congruence`, `saddle` | Shifted curved valley, quartic congruence `0.5‖WᵀAW − I‖²`, rotated 16×16 matrix strict saddle coupling ill-conditioned positive curvature and weak escape |
| `stochastic` (5) | `noisy_quadratic`, `heavy_tail_noise`, `gradient_spikes`, `correlated_noise`, `batch_size_scaling` | Rotated 16×16 Gaussian noise, rotated 16×16 Student-`t` noise (`ν=8 -> 1` Cauchy, `κ=10`), 2% multiplicative curvature spikes up to `3.2e3×`, 16×16 AR(1) temporally correlated noise, fixed-sample-budget (`32k`) batch-size scaling (`B=32 -> 1024`, `1024 -> 32` steps, non-zero optimum) |
| `non_smooth` (3) | `sharp_constraint`, `sparse_updates`, `quantized_grad` | Rotated 16×16 exact ReLU penalty kinks, Zipf-skewed anisotropic row-sparse updates, rotated 16×16 10-bit to 2-bit uniformly quantized gradients |
| `non_stationary` (2) | `moving_target`, `stale_gradients` | Rotated 16×16 sinusoidal target tracking (`κ=31.6`), exact ring-buffer delayed gradients (`0 -> 63` steps) |
| `neural` (6) | `deep_chain`, `xor_memory`, `attention_recall`, `continual_plasticity`, `transformer_induction`, `zipf_transformer` | Deep linear factorization (`2 -> 14` layers), selective 2-spot XOR GRU (`T=4 -> 20`), RMSNorm+Attention recall (`K=4 -> 32`, anisotropic keys), 3-layer ReLU MLP adapting across `2 -> 16` realizable ReLU teacher shifts, 2-layer Pre-Norm Causal Transformer (RMSNorm+MHA+SwiGLU) solving fixed-query induction (`K=2 -> 8`), Zipf-skewed embeddings (`V=48`, `α=0 -> 1.5`) + Causal Attention+SwiGLU evaluated uniformly across rare tail tokens |

## Precision, Schedule, Stabilizers, HPO, Racing & Uncertainty

- **17 precision presets** (`lightbench precisions`): native `float64`/`float32`/`bfloat16`/`float16`; mixed-precision `amp_bf16`/`amp_fp16`; bit-level unbiased stochastic rounding `bf16_sr`/`fp16_sr`; simulated OCP FP8 and uniform INT8/INT4 quantizers (`grad_fp8_e4m3`, `grad_fp8_e5m2`, `grad_int8[_sr]`, `grad_int4[_sr]`, `weight_fp8_e4m3`, `weight_int8`, `weight_int4`).
- **7 LR schedule presets** (`lightbench schedules`): `constant`, `warmup_constant`, `cosine`, `cosine_zero`, `wsd` (5% warmup, 75% stable, 20% linear decay), `linear`, and `inv_sqrt`.
- **Gradient clipping & weight averaging presets** (`lightbench modifiers`):
  - `ClipSpec` (`--clip`): `none`, `norm0.5`, `norm1`, `norm5`, `agc` (NFNet Adaptive Gradient Clipping, `factor=0.05`, `eps=1e-3`), and `value1` (applied independently per replica before optimizer steps).
  - `EMASpec` (`--ema`): `none`, `ema99` (bias-corrected `β=0.99`), `ema995` (`β=0.995`), and `swa` (running average over the final 25% of steps), accumulated in `float32` shadow buffers and cast back to `p.dtype` for evaluation.
- **Evaluation rigor & scaling**:
  - **Held-out stochastic confirmation** (`--confirm-stochastic`, on by default): passing stochastic configs are re-run on an unseen seed (`seed + 100_003`) to reject best-of-`N` winner's-curse lucky draws before marking a difficulty solved.
  - **Basin-width tracking (`HP%`)**: `ProbeRecord.configs_solved / configs_tried` aggregates to `Rating.hp_solve_rate` (`HP%` column in `format_table`).
  - **Weight-decay tuning (`--tune-wd`)** & **per-probe wall-time budget (`--max-trial-seconds`)**: optionally append `weight_decay ∈ [1e-5, 1e-1]` (log) to HPO search spaces or cap individual probes for GPU quality-at-wall-time sweeps.
  - **Multi-GPU worker dispatch**: with `--device cuda --workers N`, `Runner` dispatches parallel spawn workers round-robin across `cuda:{i % device_count()}`.
- **Built-in HPOs**: `zoom_sha` (default: warm-start + Sobol SHA + local zoom SHA, scaling budget with active hyperparameter dimension), `sha`, `hyperband`, `sobol`, `random`, `tpe`, `cmaes`, `gp`, `fixed`, and `transfer:<source>` (reuses hyperparameters tuned by `<source>` at matching/nearest difficulty).
- **Racing modes**: `rank` (prunes candidates whose deterministic `[lo, hi]` interval is strictly separated and below the leader), `best` (retains candidates competing for top-`k` with `--top-k`), `full` (bisects every cell to `--tol`).
- **Dual uncertainty**: `Eval [lo, hi]` tracks remaining bisection uncertainty; `95% CI [lo, hi]` tracks paired bootstrap task-sampling uncertainty. `format_table` reports both alongside probe count, `HP%`, `step_evals`, and wall time.
- **Active search spaces**: `OptimizerSpec.active_space()` inspects HeavyBall 4.0 `Route.when(ParamInfo(p))` so phantom dimensions (e.g. `1mbeta2` on pure-2D `Muon`/`NorMuon`, or preconditioner params on 1D vector tasks) are dropped automatically.

## Custom Optimizers, HPOs, Precisions & Schedules

```python
import torch
from lightbench import (
    HPO,
    OptimizerSpec,
    PrecisionSpec,
    ScheduleSpec,
    SpaceDim,
    TrialEvaluator,
    float_stochastic_round,
)

# Custom optimizer with an explicit search space (also accepts "module.path:Class" or callables)
opt = OptimizerSpec(
    name="my_adamw",
    factory=torch.optim.AdamW,
    space=(SpaceDim("lr", 1e-4, 1.0, log=True), SpaceDim("1mbeta1", 1e-3, 1.0, log=True)),
    fixed_kwargs={"betas": (0.9, 0.999)},
    explicit_space=True,
)

# Custom precision preset using post-step stochastic rounding
def sr_bf16(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    return float_stochastic_round(x, torch.bfloat16, gen)

prec = PrecisionSpec("custom_bf16_sr", param_dtype=torch.float32, compute_dtype=torch.bfloat16, post_step_quant=sr_bf16)

# Custom LR schedule
def half_decay(step: int, total_steps: int) -> float:
    return 1.0 - 0.5 * (step / max(1, total_steps - 1))

sched = ScheduleSpec("half_decay", fn=half_decay)

# Custom HPO algorithm
class MyHPO(HPO):
    name = "my_hpo"
    def search(self, evaluator: TrialEvaluator, space: tuple[SpaceDim, ...], *, warm_starts=(), seed: int = 0) -> None:
        evaluator.run_halving([{d.name: d.decode(0.5) for d in space}])
```

Note: Bare `"Muon"` resolves to `heavyball.Muon` (routes 2D→Muon, 1D→AdamW); use `"torch:Muon"` for PyTorch's 2D-only `Muon`. Prefix modifiers `cautious-` and `mars-` resolve through HeavyBall. Passing non-default `--storage` (`bfloat16`, `bf16+8`, `bf16+16`) to an optimizer without `storage_dtype`/`ecc` raises `ValueError`.

## Empirical Highlights

### Definitive 25-Task, 3-Seed, 12-Optimizer Frontier (`tol=0.05`, `confirm_stochastic=True`, `4,096` probes)

Verified on both CPU and live **`4× RTX 4090`** CUDA hardware (`PyTorch 2.5.1+cu124`, `236 passed, 0 failed`; note that HeavyBall 4.0 declares `torch>=2.13`, and on `torch 2.5.1` `heavyball/kron.py:49` required a 1-line `(1 - beta).to(compute_dtype)` lerp cast shim for `PSGDKron` while the other 8 HeavyBall optimizers ran unmodified).

| Candidate | Family-Weighted | Eval [lo, hi] | 95% CI [lo, hi] | Task-Weighted | HP% |
|---|---:|---|---|---:|---:|
| `hb:SOAP` | **70.7** | [69.0, 72.4] | [57.8, 83.0] | **71.8** | 3% |
| `hb:MARSAdamW` | **69.8** | [68.1, 71.6] | [58.0, 80.0] | **67.8** | 3% |
| `hb:LaProp` | **68.1** | [66.4, 69.8] | [56.0, 79.7] | **66.3** | 3% |
| `hb:AdEMAMix` | **65.0** | [63.1, 66.8] | [52.7, 76.3] | **62.8** | 2% |
| `AdamW` | **63.8** | [61.9, 65.6] | [51.9, 74.2] | **62.6** | 3% |
| `SGDM` | **60.7** | [58.8, 62.7] | [48.3, 72.2] | **56.8** | 4% |
| `hb:PSGDKron` | **57.7** | [56.1, 59.4] | [46.1, 69.8] | **58.0** | 3% |
| `hb:NorMuon` | **54.5** | [52.9, 56.1] | [40.3, 68.0] | **56.1** | 3% |
| `hb:Muon` | **54.2** | [52.6, 55.8] | [41.0, 68.0] | **55.2** | 3% |
| `hb:ADOPT` | **51.4** | [49.7, 53.0] | [36.5, 66.5] | **49.5** | 2% |
| `SGD` | **42.4** | [40.4, 44.4] | [28.5, 56.8] | **40.2** | 4% |
| `hb:Lion` | **41.9** | [40.2, 43.6] | [30.5, 53.2] | **41.5** | 2% |

- **Zero flagged tasks** (`NONE` DEAD/SATURATED/LOW_VAR across all 25 tasks; `Std` spans `6.6` on `noisy_quadratic` to `39.4` on `init_scale` and `34.5` on `transformer_induction`).
- **Per-family winners**: `conditioning`=`hb:SOAP` (`92.3`), `geometry`=`hb:LaProp`/`hb:MARSAdamW` (`93.8`), `neural`=`hb:SOAP` (`77.8`, ahead of `hb:Muon` `69.1` and `hb:NorMuon` `67.8`), `non_smooth`=`hb:LaProp` (`74.0`), `non_stationary`=`SGDM` (`73.4`), `stochastic`=`SGDM` (`56.5`, ahead of `SGD` `53.9` and `hb:PSGDKron` `51.5`).
- **Deterministic pairwise separations** (family-weighted): `hb:SOAP` > `AdamW` (`+6.93`, `P=0.993`), `hb:SOAP` > `hb:PSGDKron` (`+12.95`, `P=0.981`), `hb:SOAP` > `hb:Muon` (`+16.49`, `95% CI=[+5.79, +28.42]`, `P=1.000`), `hb:LaProp` > `AdamW` (`+4.33`, `P=0.999`), `AdamW` > `hb:Muon` (`+9.56`, `P=0.982`), `SGDM` > `SGD` (`+18.37`, `95% CI=[+7.21, +29.42]`, `P=1.000`). True ties bracketed honestly: `hb:SOAP` vs `hb:MARSAdamW` (`+0.87`, `P=0.584`), `hb:Muon` vs `hb:NorMuon` (`-0.29`, `P=0.456`).

### External Scale Validation — Real `10.75M`-Parameter GPT LM (`4× RTX 4090`, `amp_bf16`)

All 12 optimizers were trained on TinyShakespeare (`1.12M` chars, 90/10 split, 6-layer Pre-Norm Causal GPT with RMSNorm + SDPA + SwiGLU + tied LM head, `batch_size=32`, `seq_len=256`, `600` steps, cosine schedule, grad clip `1.0`, `wd=0.01`) with a 5-point log-spaced LR sweep per optimizer (`hb:Muon`/`hb:NorMuon` extended to `0.03, 0.1`, peaking cleanly at `0.01`):

| Optimizer | Best Val Loss (nats) | BPC | Best LR |
|---|---:|---:|---:|
| `hb:SOAP` | **1.5320** | 2.210 | `0.003` |
| `hb:Muon` | **1.5398** | 2.221 | `0.01` |
| `hb:NorMuon` | **1.5466** | 2.231 | `0.01` |
| `hb:MARSAdamW` | **1.5749** | 2.272 | `0.001` |
| `hb:AdEMAMix` | **1.5774** | 2.276 | `0.001` |
| `AdamW` | **1.5833** | 2.284 | `0.001` |
| `hb:LaProp` | **1.6076** | 2.319 | `0.001` |
| `hb:PSGDKron` | **1.6403** | 2.366 | `0.003` |
| `hb:ADOPT` | **1.9065** | 2.750 | `0.0003` |
| `hb:Lion` | **1.9736** | 2.847 | `0.0003` |
| `SGD` | **2.5132** | 3.626 | `0.1` |
| `SGDM` | **2.5242** | 3.642 | `0.01` |

- **Rank correlation vs `-gpt_val_loss` (`n=12`)**:
  - `neural_6tasks`: **Spearman `ρ = +0.9371` (`p = 6.99e-6`), Kendall `τ = +0.8182` (`p = 4.41e-5`)**
  - `transformer_2tasks` (`transformer_induction` + `zipf_transformer`): **Spearman `ρ = +0.8322` (`p = 7.85e-4`), Kendall `τ = +0.6364` (`p = 3.18e-3`)**
  - Top individual task predictors: `attention_recall` (`+0.9226`), `transformer_induction` (`+0.8410`), `saddle` (`+0.8366`), `deep_chain` (`+0.8021`), `precision_swamping` (`+0.7905`), `sylvester_quadratic` (`+0.7754`), `continual_plasticity` (`+0.7622`), `ill_conditioned` (`+0.7527`), `zipf_transformer` (`+0.7321`), `kronecker_quadratic` (`+0.7183`).
  - `overall_family` (`+0.5175`, `p=0.085`) and `overall_task` (`+0.5524`, `p=0.063`) reflect the intentionally orthogonal `stochastic`/`non_stationary` capabilities where `SGD`/`SGDM` remain competitive.

### Stability & Adjacent Axes

- **Training-length & tuning-budget invariance (8 tasks, 12 optimizers)**:
  - Baseline vs `2× steps`: **Spearman `ρ = 0.8671` (`p = 2.60e-4`), Kendall `τ = 0.6970` (`p = 9.74e-4`)**.
  - Baseline vs `2× HPO` (`explore=40, zoom=20`): **Spearman `ρ = 0.8581` (`p = 3.55e-4`), Kendall `τ = 0.7176` (`p = 1.24e-3`)**.
- **Live CUDA precision & wall-time (`4× RTX 4090`)**:
  - `AdamW` across 9 presets (`precision_swamping`, `transformer_induction`, `zipf_transformer`): `amp_fp16`/`float32` `58.9` ≈ `amp_bf16`/`grad_fp8_e4m3`/`grad_int4` `57.8` > `weight_int8`/`bfloat16` `47.9` > `bf16_sr` `41.7` > `weight_int4` `2.1` (`weight_int8` drops `zipf_transformer` from `[44, 47]` to `[16, 19]`; `weight_int4` collapses to `[0, 6]`).
  - Quality-at-wall-time (`max_trial_seconds=8.0` vs uncapped, 3 neural tasks): uncapped `hb:SOAP` `76.0` > `hb:Muon`/`hb:NorMuon`/`hb:PSGDKron` `61.5` > `hb:MARSAdamW` `44.8` > `AdamW` `38.5`; under a strict 8s eager-CUDA cap, `AdamW[8s]` retains `21.9` while HeavyBall eager Python overhead stops before finishing 1,024 steps (`0.0`).
- **Throughput note**: For compact LightBench tasks in eager mode (`TORCHDYNAMO_DISABLE=1`), multi-core CPU is faster per worker than CUDA due to Python/kernel-launch overhead (128-step `transformer_induction` on EPYC 7542 vs RTX 4090: `hb:SOAP` `3.88s` vs `8.87s`, `hb:Muon` `4.85s` vs `11.95s`, identical metrics). Use CPU workers for compact suites and GPUs for large neural scale validations.
- **LR schedules (5 tasks, 400 probes, CPU)**: Decay beats `constant` by `+7.5` to `+13.7` pts on every optimizer (`AdamW@wsd` `55.6` vs `41.9`, lifting `transformer_induction` `[38, 44]` → `[75, 81]`; `hb:SOAP@linear` `63.1` vs `50.6`; `hb:Muon@cosine` `58.1` vs `45.6`; `SGD@cosine`/`@linear` `39.4` vs `31.9`).
- **Gradient clipping, weight averaging & weight decay (`confirm_stochastic=True`, CPU)**:
  - `SGDM[clip:agc]` deterministically beats `SGDM[clip:none]` (`60.4` vs `54.2`, `+6.2`, `eval=[+2.1, +10.4]`, lifting `heavy_tail_noise` `[56, 62]` → `[75, 81]`); `SGD[clip:agc]` hits `60.4` vs `56.2` (`+4.2`); naive `norm1` slightly hurts `SGDM` (`-5.2`) and `SGD` (`-3.1`); `hb:Muon` is invariant (`65.6`).
  - Weight averaging vs `cosine` (`AdamW`, 4 tasks): every variant deterministically beats `ema:none` (`37.5`) — `AdamW@cosine` `64.1` (`+26.6`), `AdamW[ema:ema995]` `60.9` (`+23.4`, `correlated_noise` `[12, 19]` → `[62, 69]`), `AdamW[ema:swa]` `57.8` (`+20.3`), `AdamW[ema:ema99]` `50.0` (`+12.5`).
  - Tuned weight decay (4 tasks): `AdamW[wd:tuned]` `37.5` vs `32.8` (`+4.7`), `hb:Muon[wd:tuned]` `51.6` vs `46.9` (`+4.7`), `hb:SOAP[wd:tuned]` `60.9` vs `60.9` (`+0.0`); paired CIs overlap zero at 4 tasks.
- **HPO at equal budget (`budget=12`, 6 tasks), state ECC & racing**:
  - `AdamW`: `cmaes`/`zoom_sha` `65.6` > `hyperband` `64.6` > `tpe` `62.5` > `random` `59.4` > `sha` `58.3` > `sobol` `57.3`. `hb:SOAP`: `zoom_sha` `75.0` > `hyperband` `74.0` > `cmaes` `72.9` > `sha`/`tpe` `69.8` > `random` `66.7` > `sobol` `64.6`.
  - `precision_swamping`: `AdamW[float64/float32/amp_bf16]` `100.0` vs `AdamW[bfloat16]` `71.9` (`+28.1`); `SGD[float32/amp_bf16]` `59.4` and `SGD[bf16_sr]` `46.9` (`+37.5`) vs `SGD[bfloat16]` `9.4`.
  - HeavyBall 4.0 state ECC (5 tasks): tuned `bf16+16` == `bf16+8` == `float32` (`76.9`) ≥ `bfloat16` (`74.4`); `TransferHPO` from `float32` matches `74.4` at 7.5–8× fewer `step_evals` with zero precision inversions.
  - Racing (10 tasks): `full`, `rank`, and `best` yield identical orderings (`rank`: `-6.7%` probes; `best`: `-20.1%` probes).

## License

BSD 3-Clause License.
