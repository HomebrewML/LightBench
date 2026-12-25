# LightBench 3.0

A minimal, general capability benchmark for PyTorch optimizers and adjacent training axes: hyperparameter tuning algorithms, data types, mixed precision, stochastic rounding, weight/gradient quantizations, learning-rate schedules, gradient clipping, weight averaging (EMA/SWA), weight-decay tuning, and HeavyBall 4.0 optimizer-state storage/ECC.

LightBench 3.0 is built on four composable primitives:

1. **`Task`** — an unbounded continuous difficulty curve `d ∈ [0, ∞)` (raw `d`, no `100×` percentage scale) calibrated so `d = 0 -> 1` spans a principled baseline capability unit while `d > 1` continues scaling monotonically up to a per-task physical safety guard `TaskMeta.max_d`, with exact finite **nonzero** `bfloat16`/`float16`/`float32`/`float64`-exact minimizers (eliminating zero-origin shortcuts), batched replica execution, held-out stochastic confirmation (`confirm_stochastic=True`), and multi-dtype support (`float64`, `float32`, `bfloat16`, `float16`).
2. **`Candidate = OptimizerSpec × HPO × PrecisionSpec × ScheduleSpec × ClipSpec × EMASpec`** — decouples the optimizer (including HeavyBall 4.0 `storage_dtype` ECC, composable `cautious-`/`mars-` modifiers, and optional `--tune-wd`), hyperparameter search algorithm, numeric/quantization format, LR schedule, gradient clipping, and weight averaging so any axis can be swept cleanly at fixed settings, step budget, or wall-time cap (`--max-trial-seconds`).
3. **`Runner`** — global-efficiency adaptive bracketing across `(candidate, task, seed)` cells using powers-of-2 exponential expansion (`0.5 -> 1 -> 2 -> 4 -> ...`) and relative bisection stopping `(hi - lo) <= tol * max(1.0, lo)`, 2-tier priority dispatch (bracketing unbracketed cells before refining bounded ones), `ProcessPoolExecutor(spawn)` dynamic `FIRST_COMPLETED` scheduling (CPU and multi-GPU `cuda:{i}` dispatch), dominance pruning (`rank` / `best` / `full`), `TransferHPO` dependency gating, and resumable JSONL schema `"3.0"` caching with full runtime `env` provenance.
4. **`BenchmarkResult`** — aggregates raw `d` with the **shifted geometric mean** by default (`agg="geomean"` = `exp(Σ w_i ln(1 + d_i)) - 1`, preserving IIA, exact interval propagation, bounded derivative at `d = 0`, and `O(ln d)` outlier resistance; `agg="mean"` and unclipped `agg="pmean"` with `--p` remain selectable), separates deterministic *evaluation uncertainty* (`Eval [lo, hi]`) from *task-sampling uncertainty* (`95% CI [lo, hi]`, paired bootstrap), tracks hyperparameter basin width (`HP%`), provides tie-symmetric pairwise comparisons (`P(A>B) + P(B>A) = 1`), and includes first-class **self-auditing** (`result.audit()` / `lightbench audit --agg ...`).

## Installation

```bash
pip install -e .
pip install -e ".[heavyball]"   # PyPI HeavyBall 4.0 optimizers, storage_dtype ECC & modifiers
pip install -e ".[optuna]"      # Optuna 5.x TPE, CMA-ES, and GP samplers (incl. scipy)
pip install -e ".[dev]"         # pytest, ruff, build, and twine
```

Requirements: **Python `>= 3.12`**, **`torch >= 2.16, < 3.0`**, `numpy >= 2.3.4`, `typer >= 0.20` (`optuna` extra adds `optuna >= 5.0`, `cmaes >= 0.13`, `scipy >= 1.15`). Zero dataset downloads. Runs on CPU and CUDA across `float64`, `float32`, `bfloat16`, and `float16` with zero shims. Ships with PEP 561 typing (`py.typed`), `lightbench.__version__`, `lightbench --version`, [LICENSE](LICENSE), and [CHANGELOG.md](CHANGELOG.md). `TrialEvaluator._execute` scopes `torch.compiler.set_stance("force_eager")` per trial so compact tasks avoid inductor compilation overhead without mutating global `TORCHDYNAMO_DISABLE`.

## Quick Start (CLI)

```bash
# Check version and inspect all 25 tasks, 17 precision presets, 7 schedules, and 10 stabilizers
lightbench --version
lightbench tasks
lightbench precisions
lightbench schedules
lightbench modifiers

# 1. Race optimizers (unbounded raw d, default --agg geomean; add --lr-only for 1D LR-only drop-in)
lightbench run \
  --opt SGD --opt SGDM --opt AdamW --opt cautious-AdamW --opt mars-AdamW --opt hb:SOAP --opt hb:SFAdamW \
  --mode rank --tol 0.05 --agg geomean --workers 8 --output opts.jsonl --matrix

# 1b. Fair 1D LR-only baseline (keeps native optimizer betas/momentum/preconditioner defaults)
lightbench run \
  --opt SGD --opt SGDM --opt RMSprop --opt AdamW --opt hb:SOAP --opt hb:Muon \
  --lr-only --budget 12 --workers 8 --output lr_only.jsonl

# 2. Compare all 8 HPO algorithms at an equal step-eval budget (12 full-run equivalents)
lightbench run \
  --opt AdamW --opt hb:SOAP \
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

# Slice, group, compare, and self-audit saved LightBench 3.0 JSONL logs without re-running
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

Note: Bare `"Muon"` resolves to `heavyball.Muon` (handles mixed 2D/1D params); use `"torch:Muon"` for PyTorch's 2D-only `Muon`. Prefix modifiers `cautious-` and `mars-` compose onto any HeavyBall 4.0 optimizer (`caution=True` / `mars=True`). `storage` accepts `float32`, `bfloat16`, `float16`, `bfloat16+8` (`bf16+8`), and `bfloat16+16` (`bf16+16`) via HeavyBall 4.0's `storage_dtype`; passing non-default `storage` to a PyTorch optimizer raises `ValueError`. `OptimizerSpec.active_space()` dynamically introspects HeavyBall 4.0 `route()`/`chains`/`hyper()` so inactive dimensions are dropped automatically. `OptimizerSpec.build()` merges `fixed_kwargs` cleanly.

## Task Suite (6 Families, 25 Tasks)

All 25 tasks support `float64`, `float32`, `bfloat16`, and `float16` with finite nonzero gradients at `d ∈ {0, 0.5, 1}`, and remain finite in `float32` at `d = 1.5` (non-finite `fp16` overflows at extreme `d > 1` return `solved=False` cleanly). Every single one of the 17 non-neural optimum tasks is shifted to a nonzero `bfloat16`/`float16`/`float32`/`float64`-exact minimizer (zero `0.0` shortcut anywhere). 22 of 25 tasks include 2D matrix parameters (21 matrix + 1 mixed 2D/1D `layer_scale`).

| Family | Task | `d = 0 -> d = 1` Range | `max_d` | Steps | Summary |
|---|---|---|---:|---:|---|
| `conditioning` | `dense_quadratic` | `κ=1.0e+01 -> κ=1.0e+06` | `6.0` | `1024` | Shifted `16×16` matrix quadratic with a full non-separable `256×256` rotated Hessian. |
| `conditioning` | `ill_conditioned` | `κ=1.0e+01 -> κ=1.0e+13` | `4.0` | `1024` | Shifted diagonal quadratic with log-spaced Hessian spectrum and unmasked RMS error. |
| `conditioning` | `init_scale` | `ratio=1e1.0,κ=1e2.0 -> ratio=1e5.5,κ=1e5.0` | `4.0` | `1024` | Three shifted mixed-shape matrix layers with rotated `κ=1e2..1e5` curvature and multi-decade radii. |
| `conditioning` | `kronecker_quadratic` | `κ=1.0e+01 -> κ=1.0e+08` | `8.0` | `1024` | Shifted rotated Kronecker-product matrix quadratic (factorable inverse; favors SOAP/Shampoo). |
| `conditioning` | `layer_scale` | `ratio=1e1.0 -> ratio=1e13.0` | `4.0` | `1024` | Four shifted mixed 2D/1D parameter tensors with multi-decade curvature differences; worst-layer RMS. |
| `conditioning` | `precision_swamping` | `κ=1.0e+01 -> κ=1.0e+08` | `4.0` | `1536` | Rotated 64D quadratic shifted to `bf16`-exact `x*∈[8,12]` exposing RTN rounding swamping. |
| `geometry` | `matrix_congruence` | `κ=1.0e+01 -> κ=1.0e+07` | `6.0` | `1536` | Non-convex quartic congruence `0.5‖WᵀAW − I‖_F²` tracking moving curvature. |
| `geometry` | `rosenbrock` | `b=3.2 -> b=1000.0` | `2.5` | `1536` | Rotated 16D Rosenbrock curved valley shifted to a `bf16`/`fp16`-exact nonzero optimum `x*`. |
| `geometry` | `saddle` | `α=3.2e-01,κ=1e1.0 -> α=3.2e-07,κ=1e7.5` | `4.0` | `768` | Shifted rotated `16×16` matrix strict saddle coupling ill-conditioned curvature and weak escape. |
| `neural` | `attention_recall` | `K=4,κ=1e0.0 -> K=64,κ=1e3.0` | `1.5` | `1024` | Batched 1-layer `F.rms_norm`+Attention associative recall (`K=4..64`, key anisotropy `κ=1..1000`). |
| `neural` | `continual_plasticity` | `phases=2 -> phases=16` | `4.0` | `1024` | 3-layer ReLU MLP adapting across 2 to 16 sequential realizable ReLU teacher tasks. |
| `neural` | `deep_chain` | `depth=2 -> depth=14` | `4.0` | `1536` | Deep linear matrix factorization chain (2 to 14 layers) fitting an orthogonal teacher. |
| `neural` | `transformer_induction` | `K=2,V=12,T=7 -> K=12,V=14,T=27` | `1.5` | `1024` | 2-layer Pre-Norm Causal Transformer (`F.rms_norm`+SDPA+SwiGLU) solving fixed-query induction. |
| `neural` | `xor_memory` | `T=4 -> T=64` | `1.5` | `1024` | Batched pure-PyTorch GRU solving selective 2-spot XOR over length 4 to 64 (exponential). |
| `neural` | `zipf_transformer` | `α=0.00 -> α=1.50` | `4.0` | `1024` | Zipf-skewed embeddings (`V=48`) + Causal Attention(`SDPA`)+SwiGLU evaluated uniformly on tail tokens. |
| `non_smooth` | `quantized_grad` | `bits=10.0,κ=1e1.0 -> bits=1.0,κ=1e6.5` | `5.0` | `1536` | Shifted rotated `16×16` matrix quadratic with `b`-bit uniformly quantized gradients (10-bit to 1-bit). |
| `non_smooth` | `sharp_constraint` | `λ=5.2e+00,κ=1e1.0 -> λ=1.0e+04,κ=1e3.5` | `4.0` | `1536` | Shifted rotated `16×16` matrix exact ReLU penalty constraint with sharp kink and anisotropy. |
| `non_smooth` | `sparse_updates` | `p_base=0.500,κ=1e0.0 -> p_base=0.022,κ=1e4.5` | `4.0` | `2048` | Shifted anisotropic Zipf-skewed row-sparse `64×8` embedding quadratic (`κ=1..3.2e4`). |
| `non_stationary` | `moving_target` | `ω=0.00316 -> ω=0.794` | `6.0` | `1024` | Track a rotating `16×16` sinusoidal target under rotated `κ=31.6` curvature; closure-safe EMA RMS. |
| `non_stationary` | `stale_gradients` | `delay=0,κ=1e1.0 -> delay=511,κ=1e3.0` | `6.0` | `2048` | Shifted ill-conditioned `16×16` matrix quadratic driven by exact `τ`-step delayed gradients. |
| `stochastic` | `batch_size_scaling` | `B=32,steps=1024 -> B=1024,steps=32` | `2.0` | `1024` | Fixed-sample-budget (32k) shifted rotated `16×16` quadratic scaling batch size `B=32..1024`. |
| `stochastic` | `correlated_noise` | `τ=1.0 -> τ=64.0` | `4.0` | `1536` | Shifted `16×16` matrix quadratic with stationary AR(1) temporally correlated noise. |
| `stochastic` | `gradient_spikes` | `spike=3.2e+00x,κ=1e1.0 -> spike=2.0e+04x,κ=1e2.5` | `6.0` | `1536` | Shifted rotated `16×16` matrix quadratic with per-row 8% multiplicative spikes up to `2.0e4×`. |
| `stochastic` | `heavy_tail_noise` | `ν=8.00,σ=0.01 -> ν=1.00,σ=0.16` | `8.0` | `1536` | Shifted rotated `16×16` matrix quadratic with exact Student-`t` noise (Marsaglia–Tsang Gamma). |
| `stochastic` | `noisy_quadratic` | `σ=0.0063 -> σ=0.063` | `8.0` | `1536` | Shifted rotated `16×16` quadratic (`κ=10`) with additive i.i.d. Gaussian gradient noise. |

## Empirical Results (LightBench 3.0.0 — Raw `d`, `geomean`)

All **`21,346` native LightBench 3.0.0 probes** (`7,462` core + `13,884` across 23 sub-tracks) ran cleanly with **zero shims** on **`torch 2.16.0+cu132`**, **CUDA `13.2`**, **PyPI `heavyball 4.0.0`**, **`numpy 2.5.5`**, **`optuna 5.1.0`**, **`scipy 1.18.1`**, and **`python 3.12.3`** (`2× RTX 3090`, `46` CPU workers for CPU tracks, `workers=2` GPUs for CUDA wall-time). Test suites pass cleanly locally (`267 passed, 1 skipped` on `torch 2.16.0+cpu`, `10.83s`) and on live CUDA (`268 passed, 0 failed, 0 skipped` on `2× RTX 3090`, `72.90s`).

### Core 18-Optimizer × 25-Task × 3-Seed Audit (`ZoomedSHAHPO` v2, `tol=0.05`, `confirm_stochastic=True`, `7,462` probes)

| Candidate | `geomean` | Eval [lo, hi] | 95% CI [lo, hi] | Cond | Geom | Neural | NonSm | NonSt | Stoch | HP% |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cautious-AdamW` | **0.65** | [0.63, 0.66] | [0.52, 0.80] | 0.67 | **0.98** | 0.53 | 0.53 | 0.57 | 0.64 | 1.6% |
| `RMSprop` | **0.63** | [0.61, 0.65] | [0.51, 0.76] | 0.61 | 0.85 | 0.46 | **0.57** | **0.78** | 0.55 | 1.7% |
| `hb:SOAP` | **0.61** | [0.59, 0.62] | [0.48, 0.73] | 0.72 | 0.95 | **0.72** | 0.39 | 0.53 | 0.41 | 1.4% |
| `hb:SFAdamW` | **0.60** | [0.58, 0.62] | [0.47, 0.74] | 0.49 | 0.78 | 0.37 | 0.53 | 0.74 | **0.73** | 2.0% |
| `hb:AdEMAMix` | **0.60** | [0.58, 0.61] | [0.48, 0.72] | 0.64 | 0.90 | 0.46 | 0.50 | 0.59 | 0.53 | 1.3% |
| `hb:LaProp` | **0.60** | [0.58, 0.61] | [0.49, 0.72] | 0.65 | 0.89 | 0.48 | 0.49 | 0.58 | 0.53 | 1.7% |
| `mars-AdamW` | **0.59** | [0.58, 0.61] | [0.49, 0.71] | 0.67 | 0.86 | 0.45 | 0.51 | 0.59 | 0.52 | 1.4% |
| `hb:PSGDKron` | **0.57** | [0.55, 0.58] | [0.48, 0.66] | 0.60 | 0.75 | 0.68 | 0.36 | 0.52 | 0.54 | 1.7% |
| `AdamW` | **0.57** | [0.55, 0.58] | [0.47, 0.67] | 0.61 | 0.74 | 0.49 | 0.48 | 0.59 | 0.51 | 1.5% |
| `hb:NorMuon` | **0.52** | [0.50, 0.53] | [0.39, 0.64] | 0.27 | 0.90 | 0.57 | 0.45 | 0.40 | 0.57 | 1.7% |
| `hb:Lion` | **0.50** | [0.49, 0.52] | [0.35, 0.74] | **0.95** | 0.50 | 0.40 | 0.36 | 0.43 | 0.44 | 1.8% |
| `SGDM` | **0.47** | [0.46, 0.49] | [0.37, 0.58] | 0.53 | 0.60 | 0.27 | 0.39 | 0.45 | 0.63 | 2.5% |
| `hb:Muon` | **0.47** | [0.46, 0.49] | [0.36, 0.58] | 0.22 | 0.55 | 0.63 | 0.44 | 0.43 | 0.60 | 1.8% |
| `NAdam` | **0.44** | [0.43, 0.46] | [0.36, 0.53] | 0.37 | 0.43 | 0.43 | 0.43 | 0.47 | 0.55 | 1.7% |
| `Adagrad` | **0.43** | [0.41, 0.44] | [0.32, 0.55] | 0.48 | 0.30 | 0.31 | 0.44 | 0.53 | 0.54 | 3.5% |
| `hb:ADOPT` | **0.39** | [0.38, 0.41] | [0.26, 0.54] | 0.51 | 0.81 | 0.20 | 0.06 | 0.52 | 0.39 | 1.2% |
| `LBFGS` | **0.31** | [0.30, 0.32] | [0.20, 0.44] | 0.51 | 0.64 | 0.11 | 0.22 | 0.04 | 0.45 | 2.0% |
| `SGD` | **0.29** | [0.27, 0.31] | [0.20, 0.39] | 0.18 | 0.25 | 0.24 | 0.26 | 0.26 | 0.59 | 2.9% |

- **Self-audit (`lightbench audit --agg geomean`)**: **`Cap% = 0%`** across all 25 tasks, **`mean_Inv = 0.00%`**, **`mean_ICC = 0.838`**, **`mean_SNR = 3.74`**, **`effective_rank = 4.60 / 18`** (`PC1=51.4%, PC2=70.0%, PC3=82.3%, PC4=90.1%, PC5=93.3%, PC6=95.7%`), **`single_seed_rho = 0.9725`**.
- **`kronecker_quadratic <-> dense_quadratic` ρ = `+0.3607`** (down from `+0.962` with `sylvester_quadratic`).
- **Flagged diagnostics (reported transparently)**: `gradient_spikes` (`ICC=0.44`, `SeedRho=0.650`) and `noisy_quadratic` (`ICC=0.49`, `SeedRho=0.270`) sit just below `ICC=0.50` under shifted off-origin stochastic variance; 3 distinct conceptual task pairs correlate near threshold (`ill_conditioned<->layer_scale +0.922`, `dense_quadratic<->precision_swamping +0.912`, `attention_recall<->continual_plasticity +0.909`).

### Complete Native v3.0.0 Adjacent-Axis Tracks (`13,884` probes, 0 omitted presets)

- **Track 0 — Offline Pareto (`seeds × tol` vs 3-seed `tol=0.05` `geomean`)**: `2 seeds, tol=0.10` gives **`1.82×` speedup**, `ρ = 0.9876`, `Top-3 = 1.00`, `MAE = 0.0064`; `1 seed, tol=0.10` gives **`3.62×` speedup**, `ρ = 0.9628`, `MAE = 0.0098`.
- **Track 1 — Tuning ladder (18 opts × 25 tasks × 1 seed)**:
  - **Untuned defaults (`FixedHPO`, `2,106` probes)**: `ρ = 0.3746` (`LBFGS` `0.307` > `RMSprop` `0.280` > `hb:NorMuon` `0.215` > `cautious-AdamW` `0.202`; `AdamW` `0.027`, `SGD`/`SGDM` `0.002`).
  - **1D `--lr-only` (`budget=12`, `2,426` probes)**: `ρ = 0.6636` (`hb:SOAP` `0.576` > `mars-AdamW` `0.476` ≈ `cautious-AdamW` `0.475` ≈ `AdamW` `0.474` ≈ `hb:LaProp` `0.474` > `hb:SFAdamW` `0.457`).
- **Track 2 — All 8 HPOs (`budget=12`, `tol=0.08`, 3 opts × 6 tasks × 2 seeds)**: `cmaes` **`0.586`** > `zoom_sha` **`0.552`** (`#1` on `hb:Lion` `0.43`) > `sha` `0.506` > `hyperband` `0.486` > `random` `0.476` > `gp` `0.474` > `tpe` `0.470` > `sobol` `0.423`.
- **Track 3a — All 17 Precision & Quantization presets (`AdamW`, 6 shifted/neural tasks)**: `float32` **`0.630`** > `float64` `0.612` > `grad_int8` `0.600` ≈ `grad_int8_sr` `0.599` ≈ `grad_fp8_e4m3` `0.597` > `grad_fp8_e5m2` `0.577` > `amp_bf16` `0.572` > `grad_int4_sr` `0.562` > `grad_int4` `0.557` > `bfloat16` `0.525` > `fp16_sr` `0.515` > `amp_fp16` `0.510` > `bf16_sr` `0.501` > `weight_int8` `0.494` > `float16` `0.121` > `weight_fp8_e4m3` `0.118` > **`weight_int4` `0.016`** (zero-origin shortcut completely eliminated: `0.02` across all 6 tasks).
- **Track 3b — RTN swamping vs SR (`SGD`, `precision_swamping`)**: `float32` `0.359` == `amp_fp16` `0.359` > `amp_bf16` `0.328` == `fp16_sr` `0.328` > **`bf16_sr` `0.203` (`12.7×` RTN)** > `float16` `0.109` > `bfloat16` `0.016`.
- **Track 3c — All 5 HeavyBall 4.0 `storage_dtype` ECC modes + `TransferHPO`**:
  - `hb:SOAP`: `bfloat16+8` **`0.763`** ≥ `bfloat16` `0.757` ≥ `bfloat16+16` **`0.746`** == `float32` **`0.746`** ≥ `float16` `0.730`.
  - `hb:AdamW`: `bfloat16+8` **`0.737`** ≥ `bfloat16+16` **`0.732`** == `float32` **`0.732`** ≥ `bfloat16` `0.722` ≥ `float16` `0.700`.
  - `TransferHPO` cut `step_evals` by **`16×`** (`37k–41k` vs `518k–690k`).
- **Track 4a — All 7 LR schedules**: `cosine_zero` **`0.606`** ≈ `wsd` **`0.605`** > `cosine` `0.600` > `linear` `0.598` > `inv_sqrt` `0.581` > `warmup_constant` `0.578` > `constant` `0.571`.
- **Track 4b — All 6 gradient clips**: `norm5` **`0.562`** > `norm1` `0.553` > `none` `0.549` > `norm0.5` `0.541` > `agc` `0.536` > `value1` `0.505`.
- **Track 4c — All 4 EMAs vs cosine (`AdamW`)**: `AdamW@cosine` **`0.694`** > `ema995` **`0.679`** > `swa` `0.655` > `ema99` `0.623` > `none` `0.558`.
- **Track 4d — Tuned weight decay on shifted off-origin optima (`--tune-wd` vs `wd=0`)**: `hb:SOAP` `0.746 → 0.786` (`+0.04`), `AdamW` `0.726 → 0.679` (`-0.05`), `hb:Muon` `0.460 → 0.477` (`+0.02`) — zero artificial `0.0`-shrinkage inflation.
- **Track 5a — Held-out stochastic confirmation**: disabling confirmation inflated scores by **`+0.0998 d`** (`41.7% > 0.05 d`, `22.2% > 0.10 d`, `+0.4245` on `batch_size_scaling`) for only **`+3.59%`** `step_evals`.
- **Track 5b — Step-scale & HPO-budget invariance**: `2× steps` `ρ = 0.9510` (`τ = 0.8788`); `2× HPO` `ρ = 0.9930` (`τ = 0.9697`, `Top-3 = 1.00`, `Top-5 = 1.00`).
- **Track 5c — Live racing vs `mode="full"`**: `best(k=1)` pruned `16/18`, saving **`21.5%` `step_evals`** (`23.1%` probes), exact winner match (`mars-AdamW`), `ρ = 0.9856`, `Top-3 = 1.00`; `best(k=3)` `ρ = 0.9876` (`16.6%` saved); `rank` `ρ = 0.9979` (`Top-3 = 1.00`).
- **Track 5d — Quality-at-wall-time (`max_trial_seconds=2.0` vs uncapped, 3 neural tasks)**:
  - **CPU uncapped**: `hb:Muon` `0.602` > `hb:SOAP` `0.584` > `hb:PSGDKron` `0.571` > `cautious-AdamW` `0.420` > `AdamW` `0.399` > `RMSprop` `0.388` > `SGDM` `0.281`.
  - **CPU `2.0s` cap**: `AdamW` `0.214` ≈ `RMSprop` `0.211` > `SGDM` `0.202` > `hb:Muon` `0.172` > `cautious-AdamW` `0.111` > `hb:SOAP` `0.073` > `hb:PSGDKron` `0.035`.
  - **RTX 3090 CUDA uncapped**: `hb:PSGDKron` **`0.571`** > `hb:Muon` `0.562` > `hb:SOAP` `0.551` > `cautious-AdamW` `0.420` > `RMSprop` `0.396` > `AdamW` `0.368` > `SGDM` `0.259`.
  - **RTX 3090 CUDA `2.0s` cap**: `AdamW` `0.147` == `RMSprop` `0.147` > `SGDM` `0.107` > `hb:Muon` `0.096` > `cautious-AdamW`/`hb:PSGDKron`/`hb:SOAP` `0.000`.

*Note: `LBFGS` uses `max_iter=1, history_size=10, line_search_fn=None` for fair 1-update-per-step parity (verified stronger than `line_search_fn="strong_wolfe"` at `max_iter=1` on `ill_conditioned`, `kronecker_quadratic`, and `rosenbrock`).*

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
