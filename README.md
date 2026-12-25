# LightBench 3.1

A minimal, principled capability benchmark for PyTorch optimizers and adjacent training axes: hyperparameter tuning algorithms, data types, mixed precision, stochastic rounding, weight/gradient quantizations, learning-rate schedules, gradient clipping, weight averaging (EMA/SWA), weight-decay tuning, and HeavyBall 4.0 optimizer-state storage/ECC.

LightBench is built on four composable primitives:

1. **`Task`** — an unbounded continuous difficulty curve `d ∈ [0, ∞)` (raw `d`, no `100×` percentage scale) calibrated so `d = 0 -> 1` spans a principled baseline capability unit while `d > 1` continues scaling monotonically up to a per-task physical guard `TaskMeta.max_d`, with exact finite **nonzero** `bfloat16`/`float16`/`float32`/`float64`-exact minimizers (zero `0.0` shortcuts), batched replica execution, held-out unseen-data-stream confirmation (`confirm_stochastic=True`), and multi-dtype support (`float64`, `float32`, `bfloat16`, `float16`).
2. **`Candidate = OptimizerSpec × HPO × PrecisionSpec × ScheduleSpec × ClipSpec × EMASpec`** — decouples the optimizer (including HeavyBall 4.0 `storage_dtype` ECC, composable `cautious-`/`mars-` modifiers, and optional `--tune-wd`), hyperparameter search algorithm, numeric/quantization format, LR schedule, gradient clipping, and weight averaging so any axis can be swept cleanly at fixed settings, step budget, or wall-time cap (`--max-trial-seconds`).
3. **`Runner`** — global-efficiency adaptive bracketing across `(candidate, task, seed)` cells using powers-of-2 exponential expansion (`0.5 -> 1 -> 2 -> 4 -> ...`) and relative bisection stopping `(hi - lo) <= tol * max(1.0, lo)`, 2-tier priority dispatch, `ProcessPoolExecutor(spawn)` dynamic `FIRST_COMPLETED` scheduling (CPU and multi-GPU `cuda:{i}` dispatch), dominance pruning (`rank` / `best` / `full`), `TransferHPO` dependency gating, and resumable JSONL schema `"3.1"` caching with runtime `env` provenance and `run_fingerprint` validation.
4. **`BenchmarkResult`** — aggregates raw `d` with the **shifted geometric mean** by default (`agg="geomean"` = `exp(Σ w_i ln(1 + d_i)) - 1`), separates deterministic *evaluation uncertainty* (`Eval [lo, hi]`) from *task-sampling uncertainty* (`95% CI [lo, hi]`, paired bootstrap), tracks hyperparameter basin width (`HP%`), provides tie-symmetric pairwise comparisons (`P(A>B) + P(B>A) = 1`), and includes first-class **self-auditing** (`result.audit()` / `lightbench audit`).

## Installation

```bash
pip install -e .
pip install -e ".[heavyball]"   # PyPI HeavyBall 4.0 optimizers, storage_dtype ECC & modifiers
pip install -e ".[optuna]"      # Optuna 5.x TPE, CMA-ES, and GP samplers (incl. scipy)
pip install -e ".[dev]"         # pytest, ruff, build, and twine
```

Requirements: **Python `>= 3.12`**, **`torch >= 2.16, < 3.0`**, `numpy >= 2.3.4`, `typer >= 0.20` (`optuna` extra adds `optuna >= 5.0`, `cmaes >= 0.13`, `scipy >= 1.15`). Zero dataset downloads. Runs on CPU and CUDA across `float64`, `float32`, `bfloat16`, and `float16` with zero shims. `TrialEvaluator._execute` scopes `torch.compiler.set_stance("force_eager")` per trial without mutating global `TORCHDYNAMO_DISABLE`.

> **PyTorch 2.16 tip**: On hosts with GPUs, run high-worker `--device cpu` sweeps with `CUDA_VISIBLE_DEVICES=""` so PyTorch's `Optimizer.step()` graph-capture check does not allocate one CUDA primary context per CPU worker process.

## Quick Start (CLI)

```bash
# Inspect version, tasks, precision presets, schedules, and stabilizers
lightbench --version
lightbench tasks --markdown
lightbench precisions --markdown
lightbench schedules --markdown
lightbench modifiers --markdown

# 1. Race optimizers (unbounded raw d, default --agg geomean)
lightbench run \
  --opt SGD --opt SGDM --opt AdamW --opt cautious-AdamW --opt mars-AdamW --opt hb:SOAP --opt hb:SFAdamW \
  --mode rank --tol 0.05 --agg geomean --workers 8 --output opts.jsonl --matrix

# 1b. Fair 1D LR-only drop-in baseline (keeps native optimizer defaults)
lightbench run \
  --opt SGD --opt SGDM --opt RMSprop --opt AdamW --opt hb:SOAP --opt hb:Muon \
  --lr-only --budget 12 --workers 8 --output lr_only.jsonl

# 2. Compare all 8 HPO algorithms at an equal step-eval budget
lightbench run \
  --opt AdamW --opt hb:SOAP --opt hb:Lion \
  --hpo random --hpo sobol --hpo sha --hpo zoom_sha --hpo hyperband --hpo tpe --hpo cmaes --hpo gp \
  --budget 12 --workers 8 --output hpo.jsonl --matrix

# 3. Compare dtypes, mixed precision, stochastic rounding, and quantizations
lightbench run \
  --opt AdamW \
  --precision float32 --precision amp_bf16 --precision bf16_sr --precision bfloat16 \
  --precision grad_fp8_e4m3 --precision grad_int4_sr --precision weight_fp8_e4m3 --precision weight_int4 \
  --workers 8 --output prec.jsonl --matrix

# 4. Compare LR schedules, clipping, EMA/SWA, and tuned weight decay
lightbench run \
  --opt AdamW --opt hb:SOAP \
  --schedule constant --schedule warmup_constant --schedule cosine --schedule cosine_zero --schedule wsd --schedule linear --schedule inv_sqrt \
  --clip none --clip norm0.5 --clip norm1 --clip norm5 --clip agc --clip value1 \
  --ema none --ema ema99 --ema ema995 --ema swa --tune-wd \
  --workers 8 --output mods.jsonl --matrix

# 5. Isolate HeavyBall 4.0 optimizer-state storage_dtype & ECC via TransferHPO
lightbench run \
  --opt hb:AdamW \
  --storage float32 --storage bfloat16 --storage float16 --storage bfloat16+8 --storage bfloat16+16 \
  --hpo zoom_sha --hpo "transfer:hb:AdamW[float32]" \
  --workers 8 --output storage.jsonl

# Slice, group, compare, and self-audit saved LightBench 3.1 JSONL logs
lightbench report opts.jsonl --group-by family --agg geomean --markdown
lightbench report opts.jsonl --compare cautious-AdamW,hb:SOAP --agg pmean --p 0.5
lightbench audit opts.jsonl --agg geomean --markdown
```

## Quick Start (Python API)

```python
import lightbench

tasks = lightbench.suite(families=["conditioning", "geometry", "neural"])
cands = lightbench.grid(
    ["AdamW", "cautious-AdamW", "hb:SOAP"],
    hpos=["zoom_sha", "cmaes", "gp"],
    precisions=["float32", "amp_bf16", "bf16_sr"],
    schedules=["constant", "cosine_zero", "wsd"],
    clips=["none", "norm5"],
    emas=["none", "ema995"],
    budget=12.0,
)
result = lightbench.run(
    cands,
    tasks=tasks,
    config=lightbench.RunConfig(mode="rank", tol=0.05, agg="geomean", workers=8, cache_path="run.jsonl"),
)
print(result.format_table(result.aggregate(group_by="schedule", agg="geomean"), markdown=True))
print(result.audit(agg="geomean").format_report(markdown=True))
print(result.env)  # runtime provenance recorded in JSONL header
```

Bare `"Muon"` resolves to `heavyball.Muon` (handles mixed 2D/1D params); use `"torch:Muon"` for PyTorch's 2D-only `Muon`. Prefix modifiers `cautious-` and `mars-` compose onto any HeavyBall 4.0 optimizer (`caution=True` / `mars=True`). `storage` accepts `float32`, `bfloat16`, `float16`, `bfloat16+8` (`bf16+8`), and `bfloat16+16` (`bf16+16`) via HeavyBall 4.0 `storage_dtype`. `OptimizerSpec.active_space()` introspects HeavyBall 4.0 `route()`/`chains`/`hyper()` dynamically, and `OptimizerSpec.build()` merges `fixed_kwargs`.

## Task Suite (6 Families, 25 Tasks)

All 25 tasks support `float64`, `float32`, `bfloat16`, and `float16` with finite nonzero gradients at `d ∈ {0, 0.5, 1}`, and remain finite in `float32` at `d = 1.5`. All 17 non-neural optimum tasks are shifted to nonzero `bfloat16`/`float16`/`float32`/`float64`-exact minimizers (zero `0.0` shortcuts). **23 of 25** tasks include 2D matrix parameters (only `ill_conditioned` and `rosenbrock` are 1D vectors).

| Family | Task | `d = 0 -> d = 1` Range | `max_d` | Steps | Summary |
|---|---|---|---:|---:|---|
| `conditioning` | `dense_quadratic` | `κ=1.0e+01 -> κ=1.0e+06` | `6` | `1024` | Shifted 16×16 matrix quadratic with a full non-separable 256×256 rotated Hessian. |
| `conditioning` | `ill_conditioned` | `κ=1.0e+01 -> κ=1.0e+13` | `4` | `1024` | Shifted diagonal quadratic with log-spaced Hessian spectrum and unmasked RMS error. |
| `conditioning` | `init_scale` | `ratio=1e1.0,κ=1e2.0 -> ratio=1e5.5,κ=1e5.0` | `4` | `1024` | Three shifted mixed-shape matrix layers with rotated `κ=1e2..1e5` curvature and multi-decade radii. |
| `conditioning` | `kronecker_quadratic` | `κ=1.0e+01 -> κ=1.0e+08` | `8` | `1024` | Shifted rotated Kronecker-product matrix quadratic (factorable inverse; favors SOAP/Shampoo). |
| `conditioning` | `layer_scale` | `ratio=1e1.0,κ_in=1e1.0 -> ratio=1e9.0,κ_in=1e4.0` | `4` | `1024` | Four shifted mixed-shape 2D matrix layers with cross-layer scale ratios and growing rotated within-layer curvature. |
| `conditioning` | `precision_swamping` | `κ=1.0e+00 -> κ=1.0e+06` | `4` | `1536` | Rotated 8×8 matrix quartic flat-basin shifted to `bf16`-exact `w*∈[8,12]` exposing RTN rounding swamping. |
| `geometry` | `matrix_congruence` | `κ=1.0e+01 -> κ=1.0e+07` | `6` | `1536` | Non-convex quartic congruence `0.5‖WᵀAW − I‖_F²` tracking moving curvature. |
| `geometry` | `rosenbrock` | `b=3.2 -> b=1000.0` | `2.5` | `1536` | Rotated 16D Rosenbrock curved valley shifted to a `bf16`/`fp16`-exact nonzero optimum `x*`. |
| `geometry` | `saddle` | `α=3.2e-01,κ=1e1.0 -> α=3.2e-07,κ=1e7.5` | `4` | `768` | Shifted rotated 16×16 matrix strict saddle coupling ill-conditioned positive curvature and weak escape. |
| `neural` | `attention_recall` | `K=4,κ=1e0.0 -> K=64,κ=1e3.0` | `1.5` | `1024` | Batched 1-layer `F.rms_norm`+Attention associative recall (`K=4..64`, rotated key anisotropy `κ=1..1000`). |
| `neural` | `continual_plasticity` | `phases=2 -> phases=16` | `4` | `1024` | 3-layer ReLU MLP adapting across 2 to 16 sequential realizable ReLU teacher tasks. |
| `neural` | `deep_chain` | `depth=2 -> depth=14` | `4` | `1536` | Deep linear matrix factorization chain (2 to 14 layers) fitting an orthogonal teacher. |
| `neural` | `transformer_induction` | `K=2,V=12,T=7 -> K=12,V=14,T=27` | `1.5` | `1024` | 2-layer Pre-Norm Causal Transformer (`F.rms_norm`+SDPA+SwiGLU) solving fixed-query induction. |
| `neural` | `xor_memory` | `T=4 -> T=64` | `1.5` | `1024` | Batched pure-PyTorch GRU solving selective 2-spot XOR over length 4 to 64 (exponential). |
| `neural` | `zipf_transformer` | `α=0.00 -> α=1.50` | `4` | `1024` | Zipf-skewed embeddings (`V=48`) + Causal Attention (SDPA)+SwiGLU evaluated uniformly on tail tokens. |
| `non_smooth` | `quantized_grad` | `bits=10.0,κ=1e1.0 -> bits=1.0,κ=1e6.5` | `5` | `1536` | Shifted rotated 16×16 matrix quadratic with `b`-bit uniformly quantized gradients (10-bit to 1-bit). |
| `non_smooth` | `sharp_constraint` | `λ=3.6e+00,κ=1e0.5 -> λ=1.0e+02,κ=1e2.0` | `4` | `1536` | Shifted rotated 16×16 matrix exact ReLU penalty constraint with sharp kink and coupled anisotropy. |
| `non_smooth` | `sparse_updates` | `p_base=0.500,κ=1e0.0 -> p_base=0.022,κ=1e4.5` | `4` | `2048` | Shifted anisotropic Zipf-skewed row-sparse 64×8 embedding quadratic (`κ=1..3.2e4`). |
| `non_stationary` | `moving_target` | `ω=0.00316 -> ω=0.794` | `6` | `1024` | Track a rotating 16×16 sinusoidal target under rotated `κ=31.6` curvature; per-replica closure-safe EMA RMS. |
| `non_stationary` | `stale_gradients` | `delay=0,κ=1e1.0 -> delay=511,κ=1e3.0` | `6` | `2048` | Shifted ill-conditioned 16×16 matrix quadratic driven by exact per-replica `τ`-step delayed gradients. |
| `stochastic` | `batch_size_scaling` | `B=32,steps=1024 -> B=1024,steps=32` | `2` | `1024` | Fixed-sample-budget (32k) shifted rotated 16×16 quadratic (`κ=100`) scaling batch size `B=32..1024`. |
| `stochastic` | `correlated_noise` | `τ=1.0 -> τ=64.0` | `4` | `1536` | Shifted 16×16 matrix quadratic with stationary AR(1) temporally correlated noise of correlation time `τ`. |
| `stochastic` | `gradient_spikes` | `spike=3.2e+00x,κ=1e1.0 -> spike=2.0e+04x,κ=1e2.5` | `6` | `1536` | Shifted rotated 16×16 matrix quadratic with per-step random-row multiplicative curvature spikes up to `2.0e4×`. |
| `stochastic` | `heavy_tail_noise` | `ν=8.00,σ=0.01 -> ν=1.00,σ=0.16` | `8` | `1536` | Shifted rotated 16×16 matrix quadratic with exact Student-`t` noise (Marsaglia–Tsang Gamma). |
| `stochastic` | `noisy_quadratic` | `σ=0.02,κ=1e1.0 -> σ=0.63,κ=1e4.0` | `4` | `1536` | Shifted coupled 16×16 matrix quadratic pairing rotated stiff-noisy (`κ=10`) and flat-clean rows. |

## Empirical Results (LightBench 3.1.0 — Raw `d`, `geomean`)

All **`21,801` native LightBench 3.1.0 probes** (`7,578` core + `14,223` across 23 sub-tracks) ran cleanly with **zero shims** on **`torch 2.16.0+cu132`**, **CUDA `13.2`**, **PyPI `heavyball 4.0.0`**, **`numpy 2.5.5`**, **`optuna 5.1.0`**, **`scipy 1.18.1`**, and **`python 3.12.3`** (`2× RTX 4090`, `120` CPU workers with `CUDA_VISIBLE_DEVICES=""` for CPU tracks, `workers=2` GPUs for CUDA wall-time). Test suites pass locally (`272 passed, 1 skipped` on `torch 2.16.0+cpu`) and on live CUDA (`273 passed, 0 failed, 0 skipped` on `2× RTX 4090`, `47.25s`).

### Core 18-Optimizer × 25-Task × 3-Seed Audit (`ZoomedSHAHPO` v2, `tol=0.05`, `confirm_stochastic=True`, `7,578` probes)

| Candidate | `geomean` | Eval [lo, hi] | 95% CI [lo, hi] | Cond | Geom | Neural | NonSm | NonSt | Stoch | HP% |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cautious-AdamW` | **0.71** | [0.69, 0.73] | [0.59, 0.85] | 0.77 | **0.98** | 0.54 | **0.72** | 0.57 | 0.71 | 1.7% |
| `RMSprop` | **0.70** | [0.68, 0.71] | [0.58, 0.82] | 0.69 | 0.85 | 0.49 | 0.70 | **0.78** | 0.69 | 1.9% |
| `hb:SOAP` | **0.67** | [0.66, 0.69] | [0.56, 0.79] | **0.81** | 0.95 | **0.72** | 0.54 | 0.53 | 0.52 | 1.5% |
| `mars-AdamW` | **0.67** | [0.65, 0.68] | [0.56, 0.79] | 0.77 | 0.86 | 0.47 | 0.64 | 0.59 | 0.71 | 1.4% |
| `hb:AdEMAMix` | **0.66** | [0.65, 0.68] | [0.56, 0.78] | 0.72 | 0.90 | 0.49 | 0.65 | 0.59 | 0.67 | 1.3% |
| `hb:LaProp` | **0.66** | [0.64, 0.68] | [0.56, 0.78] | 0.73 | 0.89 | 0.49 | 0.63 | 0.58 | 0.68 | 1.7% |
| `hb:SFAdamW` | **0.65** | [0.64, 0.67] | [0.53, 0.79] | 0.52 | 0.80 | 0.38 | 0.69 | 0.72 | **0.86** | 1.9% |
| `hb:PSGDKron` | **0.64** | [0.62, 0.66] | [0.54, 0.75] | 0.72 | 0.75 | **0.72** | 0.48 | 0.52 | 0.67 | 2.1% |
| `AdamW` | **0.63** | [0.61, 0.64] | [0.53, 0.73] | 0.71 | 0.74 | 0.46 | 0.61 | 0.59 | 0.65 | 1.6% |
| `hb:NorMuon` | **0.60** | [0.58, 0.61] | [0.47, 0.72] | 0.49 | 0.90 | 0.63 | 0.58 | 0.40 | 0.61 | 1.7% |
| `hb:Muon` | **0.54** | [0.52, 0.55] | [0.44, 0.63] | 0.40 | 0.55 | 0.68 | 0.57 | 0.43 | 0.61 | 1.9% |
| `hb:Lion` | **0.51** | [0.50, 0.53] | [0.40, 0.69] | 0.72 | 0.50 | 0.41 | 0.48 | 0.43 | 0.55 | 1.8% |
| `NAdam` | **0.51** | [0.50, 0.53] | [0.42, 0.60] | 0.46 | 0.43 | 0.51 | 0.57 | 0.47 | 0.64 | 1.8% |
| `SGDM` | **0.48** | [0.47, 0.50] | [0.38, 0.59] | 0.47 | 0.60 | 0.26 | 0.52 | 0.45 | 0.62 | 2.5% |
| `Adagrad` | **0.45** | [0.44, 0.47] | [0.34, 0.57] | 0.39 | 0.30 | 0.31 | 0.58 | 0.53 | 0.64 | 3.2% |
| `hb:ADOPT` | **0.43** | [0.41, 0.44] | [0.30, 0.58] | 0.56 | 0.81 | 0.20 | 0.16 | 0.52 | 0.43 | 1.3% |
| `LBFGS` | **0.38** | [0.36, 0.39] | [0.26, 0.50] | 0.47 | 0.64 | 0.12 | 0.35 | 0.30 | 0.45 | 2.6% |
| `SGD` | **0.29** | [0.28, 0.31] | [0.21, 0.38] | 0.15 | 0.25 | 0.24 | 0.37 | 0.26 | 0.54 | 2.7% |

- **Self-audit (`lightbench audit --agg geomean`)**: **`25 / 25` tasks `OK` (`Flagged tasks: NONE`)**, **`Cap% = 0%`**, **`mean_Inv = 0.00%`**, **`mean_ICC = 0.864`** (min `0.64`), **`mean_SNR = 3.55`**, **`effective_rank = 5.83 / 18`** (`PC1=32.8%, PC2=61.8%, PC3=77.1%, PC4=86.2%, PC5=91.1%, PC6=93.5%`), **`single_seed_rho = 0.9821`**.
- **Decorrelation**: `kronecker_quadratic <-> dense_quadratic` ρ = **`+0.3585`** (down from `+0.962` with `sylvester_quadratic`). All three previous v3.0 redundant pairs (`ill_conditioned <-> layer_scale`, `dense_quadratic <-> precision_swamping`, `attention_recall <-> continual_plasticity`) dropped below `0.80`. One conceptually distinct pair sits right on the `0.90` threshold (`kronecker_quadratic <-> saddle`, `ρ = +0.900`, where both use rotated matrix curvature while contrasting convex factorable preconditioning against non-convex saddle escape: e.g., `hb:Muon 0.724` vs `0.516`, `LBFGS 0.401` vs `0.589`, `SGD 0.141` vs `0.307`).

### Adjacent-Axis Tracks (`14,223` probes, 0 omitted presets)

- **Track 0 — Offline Pareto (`seeds × tol` vs 3-seed `tol=0.05`)**: `2 seeds, tol=0.10` gives **`1.80×` speedup**, `ρ = 0.9938`, `MAE = 0.0053`; `1 seed, tol=0.10` gives **`3.62×` speedup**, `ρ = 0.9814`, `MAE = 0.0093`; `3 seeds, tol=0.10` gives `1.20×`, `ρ = 0.9979`, `Top-3 = 1.00`.
- **Track 1 — Tuning ladder (`18 opts × 25 tasks × 1 seed`)**:
  - **Untuned defaults (`FixedHPO`, `2,143` probes)**: `ρ = 0.4427` (`LBFGS` `0.318` > `RMSprop` `0.308` > `hb:NorMuon` `0.286` > `cautious-AdamW` `0.207`; `hb:Lion` `0.004`, `SGDM`/`SGD` `0.002`).
  - **1D `--lr-only` (`budget=12`, `2,475` probes)**: `ρ = 0.7131` (`hb:SOAP` `0.637` > `mars-AdamW` `0.547` > `cautious-AdamW` `0.543` > `AdamW` `0.541` > `hb:LaProp` `0.536` > `hb:SFAdamW` `0.501`).
- **Track 2 — All 8 HPOs (`budget=12`, `tol=0.08`, 3 opts × 6 tasks × 2 seeds, `1,370` probes)**: **`gp` `0.601`** (`#1` on `hb:Lion` `0.534`) > `cmaes` `0.596` > `zoom_sha` `0.586` > `sha` `0.554` > `random` `0.522` > `tpe` `0.512` > `hyperband` `0.503` > `sobol` `0.452`.
- **Track 3a — All 17 Precision & Quantization presets (`AdamW`, 6 tasks, `587` probes)**: `float32` == `float64` (**`0.727`**) > `grad_fp8_e4m3` `0.705` > `grad_int8` `0.701` > `grad_int8_sr` `0.688` > `grad_fp8_e5m2` `0.671` > `grad_int4_sr` `0.668` ≈ `grad_int4` `0.667` > `amp_bf16` `0.623` > `weight_int8` `0.593` > `bfloat16` `0.578` > `bf16_sr` `0.562` > `fp16_sr` `0.544` > `amp_fp16` `0.535` > `weight_fp8_e4m3` `0.123` > `float16` `0.121` > `weight_int4` **`0.026`**.
- **Track 3b — RTN swamping vs SR (`precision_swamping`, `90` probes)**:
  - `SGD`: `amp_bf16` == `bf16_sr` (**`0.203`**, **`12.7×` RTN**) > `float32` == `amp_fp16` == `fp16_sr` `0.172` > `bfloat16` == `float16` `0.016`.
  - `AdamW`: `float32` (**`1.281`**) > `amp_bf16` `0.797` > `amp_fp16` == `fp16_sr` `0.703` > `bfloat16` `0.672` > `bf16_sr` `0.609` > `float16` `0.000`.
- **Track 3c — All 5 HeavyBall 4.0 `storage_dtype` ECC modes + `TransferHPO` (`667` probes)**:
  - `hb:SOAP`: `bfloat16+8` **`0.763`** ≥ `bfloat16` `0.752` ≥ `bfloat16+16` == `float32` `0.746` ≥ `float16` `0.730`.
  - `hb:AdamW`: `bfloat16+8` **`0.749`** ≥ `bfloat16+16` == `float32` `0.744` ≥ `bfloat16` `0.728` ≥ `float16` `0.712`.
  - `TransferHPO` cuts `step_evals` by **`16×`** (`40k–41k` vs `577k–692k`).
- **Track 4a — All 7 LR schedules (`986` probes)**: `wsd` **`0.594`** ≈ `cosine_zero` **`0.592`** > `linear` == `cosine` `0.587` > `inv_sqrt` `0.571` ≈ `warmup_constant` `0.570` > `constant` `0.563`.
- **Track 4b — All 6 gradient clips (`564` probes)**: `norm0.5` **`0.596`** ≈ `none` == `norm5` `0.595` > `norm1` `0.592` > `agc` == `value1` `0.581`.
- **Track 4c — All 4 EMAs vs cosine (`AdamW`, `123` probes)**: `AdamW@cosine` **`0.709`** > `ema995` `0.693` > `swa` `0.685` > `ema99` `0.651` > `none` `0.578`.
- **Track 4d — Tuned weight decay on shifted off-origin optima (`220` probes)**: `hb:SOAP` `0.746 → 0.775` (`+0.03`), `AdamW` `0.739 → 0.696` (`-0.04`), `hb:Muon` `0.460 → 0.482` (`+0.02`).
- **Track 5a — Held-out stochastic confirmation (`832` probes)**: disabling confirmation inflates scores by **`+0.0169 d`** (`11.1% > 0.05 d`, `5.6% > 0.10 d`, `+0.0443` on `zipf_transformer`, `+0.0391` on `gradient_spikes`, `+0.0026` on `batch_size_scaling`) for **`+2.00%`** `step_evals`.
- **Track 5b — Step-scale & HPO-budget invariance (`1,307` probes)**: `2× steps` `ρ = 0.9510` (`τ = 0.8485`, `Top-3 = 1.00`); `2× HPO` `ρ = 0.9930` (`τ = 0.9697`, `Top-3 = 1.00`, `Top-5 = 1.00`).
- **Track 5c — Live racing vs `mode="full"` (`2,412` probes)**: `rank` `ρ = 1.0000` (`τ = 1.0000`, `1.3%` saved); `best(k=1)` pruned `16/18`, saving **`16.1%` `step_evals`** (`15.6%` probes), `ρ = 0.9897`, exact winner `mars-AdamW`; `best(k=3)` pruned `10/18`, saving `10.9%` `step_evals`, `ρ = 0.9979`.
- **Track 5d — Quality-at-wall-time (`max_trial_seconds=2.0` vs uncapped, 3 neural tasks, `447` probes)**:
  - **CPU uncapped**: `hb:PSGDKron` **`0.693`** > `hb:Muon` `0.599` > `hb:SOAP` `0.584` > `cautious-AdamW` `0.431` > `AdamW` `0.398` > `RMSprop` `0.388` > `SGDM` `0.247`.
  - **CPU `2.0s` cap**: `AdamW` **`0.224`** > `RMSprop` `0.175` > `hb:Muon` `0.167` > `hb:SOAP` `0.151` > `SGDM` == `cautious-AdamW` `0.147` > `hb:PSGDKron` `0.035`.
  - **RTX 4090 CUDA uncapped**: `hb:SOAP` **`0.582`** > `hb:Muon` `0.574` > `hb:PSGDKron` `0.571` > `cautious-AdamW` `0.420` > `AdamW` `0.409` > `RMSprop` `0.388` > `SGDM` `0.303`.
  - **RTX 4090 CUDA `2.0s` cap**: `RMSprop` **`0.147`** > `SGDM` `0.096` > `AdamW` `0.086` > `hb:Muon` `0.078` > `cautious-AdamW` `0.041` > `hb:PSGDKron` == `hb:SOAP` `0.000`.

*Note: `LBFGS` uses `max_iter=1, history_size=10, line_search_fn=None` for fair 1-update-per-step parity (verified stronger than `line_search_fn="strong_wolfe"` at `max_iter=1` on `ill_conditioned`, `kronecker_quadratic`, and `rosenbrock`).*

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
