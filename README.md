# LightBench 2.2

A minimal, general capability benchmark for PyTorch optimizers and adjacent training axes: hyperparameter tuning algorithms, data types, mixed precision, stochastic rounding, weight/gradient quantizations, learning-rate schedules, gradient clipping, weight averaging (EMA/SWA), weight-decay tuning, and optimizer-state storage/ECC.

LightBench 2.2 is built on four composable primitives:

1. **`Task`** — an unbounded continuous difficulty curve `d ∈ [0, ∞)` (raw `d`, no `100×` percentage scale) calibrated so `d = 0 -> 1` spans a principled baseline capability unit while `d > 1` continues scaling monotonically up to a per-task physical safety guard `TaskMeta.max_d`, with exact finite minimizers, batched replica execution, held-out stochastic confirmation (`confirm_stochastic=True`), and multi-dtype support (`float64`, `float32`, `bfloat16`, `float16`).
2. **`Candidate = OptimizerSpec × HPO × PrecisionSpec × ScheduleSpec × ClipSpec × EMASpec`** — decouples the optimizer (including state `storage`/ECC and optional `--tune-wd`), hyperparameter search algorithm, numeric/quantization format, LR schedule, gradient clipping, and weight averaging so any axis can be swept cleanly at fixed settings, step budget, or wall-time cap (`--max-trial-seconds`).
3. **`Runner`** — global-efficiency adaptive bracketing across `(candidate, task, seed)` cells using powers-of-2 exponential expansion (`0.5 -> 1 -> 2 -> 4 -> ...`) and relative bisection stopping `(hi - lo) <= tol * max(1.0, lo)`, 2-tier priority dispatch (bracketing unbracketed cells before refining bounded ones), `ProcessPoolExecutor(spawn)` dynamic `FIRST_COMPLETED` scheduling (CPU and multi-GPU `cuda:{i}` dispatch), dominance pruning (`rank` / `best` / `full`), `TransferHPO` dependency gating, and resumable JSONL v2.2 caching (reads v2.0/v2.1/v2.2 logs; ignores incompatible `< 2.2` caches on resume).
4. **`BenchmarkResult`** — aggregates raw `d` with the **shifted geometric mean** by default (`agg="geomean"` = `exp(Σ w_i ln(1 + d_i)) - 1`, preserving IIA, exact interval propagation, bounded derivative at `d = 0`, and `O(ln d)` outlier resistance; `agg="mean"` and unclipped `agg="pmean"` remain selectable), separates deterministic *evaluation uncertainty* (`Eval [lo, hi]`) from *task-sampling uncertainty* (`95% CI [lo, hi]`, paired bootstrap), tracks hyperparameter basin width (`HP%`), provides tie-symmetric pairwise comparisons (`P(A>B) + P(B>A) = 1`) and post-hoc filtering/grouping across every axis, and includes first-class **self-auditing** (`result.audit()` / `lightbench audit`) for per-task reliability (`ICC`, `SeedSD`, `SNR`), `Cap%` vs `0.95 * max_d`, inversion rate, task redundancy, and effective rank.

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
# Inspect all 25 tasks (d=0 -> d=1 ranges and max_d), 17 precision presets, 7 schedules, and 10 stabilizers
lightbench tasks
lightbench precisions
lightbench schedules
lightbench modifiers

# 1. Race optimizers (unbounded raw d, default --agg geomean; add --lr-only for 1D LR-only drop-in)
lightbench run \
  --opt SGD --opt SGDM --opt AdamW --opt hb:SOAP --opt hb:CautiousAdamW \
  --mode rank --tol 0.05 --agg geomean --workers 8 --output opts.jsonl --matrix

# 1b. Fair 1D LR-only baseline (keeps native optimizer betas/momentum/preconditioner defaults)
lightbench run \
  --opt SGD --opt SGDM --opt RMSprop --opt AdamW --opt hb:SOAP --opt hb:Muon \
  --lr-only --budget 12 --workers 8 --output lr_only.jsonl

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

# Slice, group, compare, and self-audit saved JSONL logs (v2.0 / v2.1 / v2.2) without re-running
lightbench report opts.jsonl --group-by family --agg geomean --markdown
lightbench report opts.jsonl --compare hb:SOAP,AdamW --agg geomean
lightbench audit opts.jsonl --markdown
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
        agg="geomean",
        workers=8,
        confirm_stochastic=True,
        tune_weight_decay=False,
        max_trial_seconds=None,
        cache_path="run.jsonl",
    ),
)

print(result.format_table(result.aggregate(group_by="schedule", agg="geomean"), markdown=True))
print(result.audit().format_report(markdown=True))
print(
    result.filter(optimizers=["AdamW"], clips=["none"], emas=["none"]).compare(
        "AdamW[amp_bf16,clip:none,ema:none]@wsd/zoom_sha",
        "AdamW[float32,clip:none,ema:none]@wsd/zoom_sha",
        agg="geomean",
    )
)

# HeavyBall 4.0 state storage/ECC transfer from float32
src = lightbench.grid(["hb:AdamW"], storages=["float32"])[0]
dst = lightbench.grid(["hb:AdamW"], storages=["bfloat16", "bf16+8", "bf16+16"], hpos=[f"transfer:{src.name}"])
ecc_res = lightbench.run([src, *dst], tasks=tasks, config=lightbench.RunConfig(mode="full", tol=0.08, workers=8))
```

## Task Suite (6 Families, 25 Tasks)

All 25 tasks support `float64`, `float32`, `bfloat16`, and `float16` with finite minimizers and nonzero gradients at `d ∈ {0, 0.5, 1}`, and remain finite in `float32` at `d = 1.5` (non-finite `fp16` overflows at extreme `d > 1` return `solved=False` cleanly). 22 of 25 tasks include 2D matrix parameters (21 matrix + 1 mixed 2D/1D `layer_scale`), exercising matrix-aware optimizers (`Muon`, `NorMuon`, `SOAP`, `PSGDKron`) across every family:

| Family | Task | `d = 0 -> d = 1` Range | `max_d` | Steps | Summary |
|---|---|---|---:|---:|---|
| `conditioning` | `ill_conditioned` | `κ=1.0e+01 -> κ=1.0e+13` | `4.0` | `1024` | Diagonal quadratic with log-spaced Hessian spectrum and unmasked RMS error. |
| `conditioning` | `init_scale` | `ratio=1e1.0,κ=1e2.0 -> ratio=1e5.5,κ=1e5.0` | `4.0` | `1024` | Three mixed-shape matrix layers with rotated `κ=1e2..1e5` curvature and multi-decade initial radii; worst relative RMS. |
| `conditioning` | `kronecker_quadratic` | `κ=1.0e+01 -> κ=1.0e+08` | `8.0` | `1024` | Rotated Kronecker-product matrix quadratic (factorable inverse; favors SOAP/Shampoo). |
| `conditioning` | `layer_scale` | `ratio=1e1.0 -> ratio=1e13.0` | `4.0` | `1024` | Four mixed 2D/1D parameter tensors with multi-decade curvature differences; worst-layer RMS. |
| `conditioning` | `precision_swamping` | `κ=1.0e+01 -> κ=1.0e+08` | `4.0` | `1536` | Rotated 64D quadratic shifted to `bf16`-exact `x*∈[8,12]` exposing RTN rounding swamping. |
| `conditioning` | `sylvester_quadratic` | `κ=3.2e+00 -> κ=3.2e+04` | `8.0` | `1024` | Rotated Kronecker-sum Sylvester equation `0.5‖AW+WB−C‖²` (non-factorable inverse). |
| `geometry` | `matrix_congruence` | `κ=1.0e+01 -> κ=1.0e+07` | `6.0` | `1536` | Non-convex quartic congruence `0.5‖WᵀAW − I‖_F²` tracking moving curvature. |
| `geometry` | `rosenbrock` | `b=3.2 -> b=1000.0` | `2.5` | `1536` | Rotated shifted 16D Rosenbrock curved valley centered at zero for fair low-precision testing. |
| `geometry` | `saddle` | `α=3.2e-01,κ=1e1.0 -> α=3.2e-07,κ=1e7.5` | `4.0` | `768` | Rotated 16×16 matrix strict saddle coupling ill-conditioned positive curvature and weak escape directions. |
| `neural` | `attention_recall` | `K=4,κ=1e0.0 -> K=64,κ=1e3.0` | `1.5` | `1024` | Batched 1-layer RMSNorm+Attention associative recall (`K=4..64`, rotated key anisotropy `κ=1..1000`). |
| `neural` | `continual_plasticity` | `phases=2 -> phases=16` | `4.0` | `1024` | 3-layer ReLU MLP adapting across 2 to 16 sequential realizable ReLU teacher tasks. |
| `neural` | `deep_chain` | `depth=2 -> depth=14` | `4.0` | `1536` | Deep linear matrix factorization chain (2 to 14 layers) fitting an orthogonal teacher. |
| `neural` | `transformer_induction` | `K=2,V=12,T=7 -> K=12,V=14,T=27` | `1.5` | `1024` | 2-layer Pre-Norm Causal Transformer (RMSNorm+MHA+SwiGLU) solving fixed-query induction (`K=2..12+`, dynamic vocab). |
| `neural` | `xor_memory` | `T=4 -> T=64` | `1.5` | `1024` | Batched pure-PyTorch GRU solving selective 2-spot XOR over length 4 to 64 (exponential). |
| `neural` | `zipf_transformer` | `α=0.00 -> α=1.50` | `4.0` | `1024` | Zipf-skewed embeddings (`V=48`, `α=0..1.5`) + Causal Attention+SwiGLU block evaluated uniformly across tail tokens. |
| `non_smooth` | `quantized_grad` | `bits=10.0,κ=1e1.0 -> bits=1.0,κ=1e6.5` | `5.0` | `1536` | Rotated ill-conditioned 16×16 matrix quadratic (`κ=1e1..3.2e6`) with b-bit uniformly quantized gradients (10-bit to 1-bit). |
| `non_smooth` | `sharp_constraint` | `λ=5.2e+00,κ=1e1.0 -> λ=1.0e+04,κ=1e3.5` | `4.0` | `1536` | Rotated 16×16 matrix exact ReLU penalty constraint `min c*(Z-1)² + λ·relu(Z)` with sharp kink and coupled anisotropy. |
| `non_smooth` | `sparse_updates` | `p_base=0.500,κ=1e0.0 -> p_base=0.022,κ=1e4.5` | `4.0` | `2048` | Anisotropic Zipf-skewed row-sparse 64×8 embedding quadratic (`κ=1..3.2e4`). |
| `non_stationary` | `moving_target` | `ω=0.00316 -> ω=0.794` | `6.0` | `1024` | Track a rotating 16×16 sinusoidal target under rotated `κ=31.6` curvature; closure-safe EMA RMS. |
| `non_stationary` | `stale_gradients` | `delay=0,κ=1e1.0 -> delay=511,κ=1e3.0` | `6.0` | `2048` | Ill-conditioned 16×16 matrix quadratic (`κ=10..1000`) driven by exact `τ`-step delayed gradients (`0..511`). |
| `stochastic` | `batch_size_scaling` | `B=32,steps=1024 -> B=1024,steps=32` | `2.0` | `1024` | Fixed-sample-budget (32k) rotated 16×16 quadratic (`κ=100`) scaling batch size `B=32..1024` (`1024..32` steps). |
| `stochastic` | `correlated_noise` | `τ=1.0 -> τ=64.0` | `4.0` | `1536` | 16×16 matrix quadratic with stationary AR(1) temporally correlated noise of correlation time `τ`. |
| `stochastic` | `gradient_spikes` | `spike=3.2e+00x,κ=1e1.0 -> spike=2.0e+04x,κ=1e2.5` | `6.0` | `1536` | Rotated 16×16 matrix quadratic (`κ=10..316`) with per-row 8% multiplicative curvature spikes up to `2.0e4×`. |
| `stochastic` | `heavy_tail_noise` | `ν=8.00,σ=0.01 -> ν=1.00,σ=0.16` | `8.0` | `1536` | Rotated 16×16 matrix quadratic (`κ=10`) with Student-`t` heavy-tailed noise (`ν=8` down to 1 Cauchy). |
| `stochastic` | `noisy_quadratic` | `σ=0.0063 -> σ=0.063` | `8.0` | `1536` | Rotated 16×16 quadratic (`κ=10`) with additive i.i.d. Gaussian gradient noise. |

## Scoring, Precision, Schedule, Stabilizers, HPO & Racing

- **Unbounded raw `d` & shifted geometric mean (`agg="geomean"`)**:
  - `geomean` = `exp(Σ w_i ln(1 + d_i)) - 1` (default) satisfies Independence of Irrelevant Alternatives (IIA), exact `[lo, hi]` interval propagation, bounded slope `1` at `d = 0`, and `O(ln d)` outlier damping so extreme axis-aligned breakthroughs (e.g. `hb:Lion` reaching `d = 3.46` on diagonal `ill_conditioned` and `d = 3.33` on `layer_scale`) stay visible in their family score without inflating unrelated ranks.
  - `mean` (arithmetic) and unclipped `pmean` (`p = 0.5` default) remain available via `--agg` / `RunConfig(agg=...)`.
- **17 precision presets** (`lightbench precisions`): native `float64`/`float32`/`bfloat16`/`float16`; mixed-precision `amp_bf16`/`amp_fp16`; bit-level unbiased stochastic rounding `bf16_sr`/`fp16_sr`; simulated OCP FP8 and uniform INT8/INT4 quantizers (`grad_fp8_e4m3`, `grad_fp8_e5m2`, `grad_int8[_sr]`, `grad_int4[_sr]`, `weight_fp8_e4m3`, `weight_int8`, `weight_int4`).
- **7 LR schedule presets** (`lightbench schedules`): `constant`, `warmup_constant`, `cosine`, `cosine_zero`, `wsd` (5% warmup, 75% stable, 20% linear decay), `linear`, and `inv_sqrt`.
- **Gradient clipping & weight averaging presets** (`lightbench modifiers`):
  - `ClipSpec` (`--clip`): `none`, `norm0.5`, `norm1`, `norm5`, `agc` (NFNet Adaptive Gradient Clipping, `factor=0.05`, `eps=1e-3`), and `value1`.
  - `EMASpec` (`--ema`): `none`, `ema99` (bias-corrected `β=0.99`), `ema995` (`β=0.995`), and `swa` (final 25% of steps), accumulated in `float32` shadow buffers and cast back to `p.dtype` for evaluation.
- **Evaluation rigor & scaling**:
  - **Held-out stochastic confirmation** (`--confirm-stochastic`, on by default): passing stochastic configs are re-run on an unseen seed (`seed + 100_003`) to reject winner's-curse lucky draws before marking a difficulty solved.
  - **Basin-width tracking (`HP%`)**: `ProbeRecord.configs_solved / configs_tried` aggregates to `Rating.hp_solve_rate`.
  - **Fair tuning axes (`--lr-only`, `--tune-wd`) & wall-time budget (`--max-trial-seconds`)**: `--lr-only` sweeps only `lr` with native defaults (and `momentum=0.9` for `SGDM`); `--tune-wd` adds `weight_decay ∈ [1e-5, 1e-1]` (log); `--max-trial-seconds` caps individual probes for wall-time-constrained sweeps.
  - **Self-auditing (`lightbench audit`)**: computes per-task `OptSD`, `SeedSD`, `SNR`, `ICC(1,k)`, `SeedRho`, `Cap%` (fraction of optimizer means `>= 0.95 * max_d`), `Flr%` (`<= 0.05`), monotonicity inversion rate (`Inv%`), pairwise task redundancy (`|ρ| ≥ 0.90`), spectral effective rank, and single-seed vs multi-seed rank stability (`single_seed_rho`).
  - **Multi-GPU worker dispatch**: with `--device cuda --workers N`, `Runner` dispatches parallel spawn workers round-robin across `cuda:{i % device_count()}`.
- **Built-in HPOs**: `zoom_sha` (default: 2-bracket crossover-safe Hyperband + local zoom), `sha`, `hyperband`, `sobol`, `random`, `tpe`, `cmaes`, `gp`, `fixed`, and `transfer:<source>`.
- **Racing modes**: `rank` (prunes strictly separated dominated candidates), `best` (retains top-`k` contenders via `--top-k`), `full` (bisects every cell to relative `--tol`, never settling early on aggregate width).
- **Active search spaces**: `OptimizerSpec.active_space()` inspects HeavyBall 4.0 `Route.when(ParamInfo(p))` so phantom dimensions are dropped automatically.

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

### LightBench 2.2 Unbounded 18-Optimizer × 25-Task × 3-Seed Audit (`ZoomedSHAHPO` v2, `tol=0.05`, `confirm_stochastic=True`, `7,476` probes)

Verified locally on CPU (`265 passed, 1 skipped`) and live on **`4× RTX 4090`** CUDA (`PyTorch 2.5.1+cu124`, `266 passed, 0 failed`). Note that HeavyBall 4.0 declares `torch>=2.13`; on the remote `torch 2.5.1` container, `heavyball/kron.py:49` required a 1-line remote-only dtype cast shim (`smoothed = lower_bound.lerp(ell, (1 - beta).to(lower_bound.dtype))`) so `hb:PSGDKron` completes past its step-49 preconditioner refresh without raising a `double`/`float` lerp mismatch. All other HeavyBall optimizers ran unmodified, and the local HeavyBall checkout was untouched.

| Candidate | `geomean` | Eval [lo, hi] | 95% CI [lo, hi] | `mean` | `pmean(0.5)` | Cond | Geom | Neural | NonSm | NonSt | Stoch | HP% |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hb:SOAP` | **0.65** | [0.64, 0.67] | [0.54, 0.76] | 0.67 | **0.65** | 0.67 | 0.91 | **0.70** | 0.50 | 0.59 | 0.59 | 1.4% |
| `hb:CautiousAdamW` | **0.64** | [0.63, 0.66] | [0.52, 0.80] | **0.68** | 0.64 | 0.65 | **1.02** | 0.50 | 0.54 | 0.58 | 0.62 | 1.7% |
| `RMSprop` | **0.62** | [0.61, 0.64] | [0.51, 0.75] | 0.65 | 0.62 | 0.57 | 0.86 | 0.46 | **0.55** | **0.78** | 0.56 | 1.7% |
| `hb:ScheduleFree` | **0.61** | [0.59, 0.62] | [0.48, 0.75] | 0.64 | 0.60 | 0.53 | 0.85 | 0.36 | 0.53 | 0.72 | **0.72** | 1.7% |
| `hb:AdEMAMix` | **0.59** | [0.58, 0.61] | [0.48, 0.71] | 0.62 | 0.59 | 0.59 | 0.90 | 0.46 | 0.49 | 0.60 | 0.56 | 1.4% |
| `hb:MARSAdamW` | **0.59** | [0.57, 0.61] | [0.49, 0.70] | 0.61 | 0.58 | 0.62 | 0.87 | 0.45 | 0.51 | 0.58 | 0.54 | 1.5% |
| `hb:LaProp` | **0.58** | [0.56, 0.60] | [0.47, 0.69] | 0.60 | 0.57 | 0.58 | 0.85 | 0.48 | 0.48 | 0.58 | 0.54 | 1.7% |
| `AdamW` | **0.56** | [0.54, 0.57] | [0.46, 0.66] | 0.57 | 0.55 | 0.56 | 0.73 | 0.47 | 0.47 | 0.61 | 0.53 | 1.6% |
| `hb:NorMuon` | **0.56** | [0.54, 0.57] | [0.44, 0.67] | 0.58 | 0.54 | 0.53 | 0.84 | 0.62 | 0.45 | 0.39 | 0.55 | 1.8% |
| `hb:Muon` | **0.55** | [0.54, 0.57] | [0.44, 0.67] | 0.57 | 0.54 | 0.53 | 0.81 | 0.60 | 0.44 | 0.40 | 0.58 | 1.7% |
| `hb:PSGDKron` | **0.51** | [0.49, 0.52] | [0.40, 0.61] | 0.52 | 0.49 | 0.47 | 0.68 | 0.60 | 0.34 | 0.42 | 0.54 | 1.7% |
| `hb:Lion` | **0.50** | [0.48, 0.51] | [0.34, 0.73] | 0.58 | 0.48 | **0.92** | 0.50 | 0.39 | 0.36 | 0.43 | 0.44 | 1.8% |
| `SGDM` | **0.47** | [0.45, 0.48] | [0.37, 0.57] | 0.48 | 0.45 | 0.48 | 0.60 | 0.26 | 0.40 | 0.46 | 0.64 | 2.6% |
| `NAdam` | **0.45** | [0.43, 0.47] | [0.37, 0.54] | 0.46 | 0.44 | 0.35 | 0.42 | 0.47 | 0.43 | 0.49 | 0.54 | 1.6% |
| `Adagrad` | **0.43** | [0.41, 0.44] | [0.32, 0.55] | 0.45 | 0.41 | 0.46 | 0.29 | 0.31 | 0.44 | 0.53 | 0.56 | 3.1% |
| `hb:ADOPT` | **0.42** | [0.40, 0.43] | [0.29, 0.56] | 0.45 | 0.38 | 0.51 | 0.85 | 0.22 | 0.08 | 0.57 | 0.41 | 1.2% |
| `LBFGS` | **0.30** | [0.29, 0.32] | [0.19, 0.42] | 0.33 | 0.25 | 0.48 | 0.63 | 0.11 | 0.23 | 0.04 | 0.44 | 2.0% |
| `SGD` | **0.29** | [0.27, 0.31] | [0.20, 0.39] | 0.30 | 0.27 | 0.17 | 0.24 | 0.24 | 0.26 | 0.26 | 0.60 | 3.0% |

- **Benchmark self-audit (`lightbench audit`, schema `v2.2`)**:
  - **25 / 25 tasks `OK`** — **`Flagged tasks: NONE`**, **`Cap% = 0%`** on all 25 tasks, **`mean_Inv = 0.00%`** across all 1,350 cells (`0` unbracketed, `0` open).
  - **`mean_ICC = 0.844`**, **`mean_SNR = 4.10`**, **`effective_rank = 4.61 / 18`** (`PC1=50.3%, PC2=70.3%, PC3=83.2%, PC4=90.1%, PC5=93.4%, PC6=95.6%`).
  - **`single_seed_rho = 0.9780`** under `geomean` (vs `0.9649` under arithmetic `mean`).
  - **Only 1 redundant pair (`|ρ| ≥ 0.90`)**: `kronecker_quadratic <-> sylvester_quadratic (+0.962)`.
- **Why unbounded `d` + `geomean` matters**:
  - On axis-aligned `ill_conditioned` (`d = 3.46`, `[3.375, 3.5, 3.5]`) and `layer_scale` (`d = 3.33`, `[3.375, 3.25, 3.375]`), `hb:Lion` solves past `d = 3.3` via sign updates before hitting genuine `float32` underflow. Arithmetic `mean` lets those two tasks lift `hb:Lion` to `#8` (`0.58`), whereas `geomean` reports `#12` (`0.50`) while preserving its `#1` `conditioning` family score (`0.92`).
  - Beyond `d = 1.0`, `hb:CautiousAdamW` reaches `d = 2.17` on rotated `rosenbrock` (`[2.0, 2.5, 2.0]`; 1 seed reached `max_d=2.5`), `hb:NorMuon` reaches `d = 1.09` on `transformer_induction` (`[1.0, 1.312, 0.969]`), and `hb:Muon` reaches `d = 1.02` on `gradient_spikes` (`[1.0, 1.562, 0.5]`).
  - Every family has a distinct capability leader: `hb:Lion` (`conditioning 0.92`), `hb:CautiousAdamW` (`geometry 1.02`), `hb:SOAP` (`neural 0.70`), `RMSprop` (`non_smooth 0.55`, `non_stationary 0.78`), and `hb:ScheduleFree` (`stochastic 0.72`).
  - Note: All 18 optimizers were evaluated in full (`mode="full"`, `tol=0.05`); `hb:PSGDKron` completed `25/25` tasks cleanly with zero step-49 failures (`transformer_induction = 0.92`, `ill_conditioned = 0.80`, `saddle = 0.76`).

### Methodological Ablations & Adjacent Axes *(prior bounded `v2.0`/`v2.1` `[0, 1]` scale, `0..100` units)*

The ablations below were measured on the earlier bounded `v2.0`/`v2.1` scale (`score = 100 × d`, `d ∈ [0, 1]`) and are retained solely to document framework behavior across non-optimizer axes; do not compare their numerical magnitudes directly to v2.2 raw `d`:

- **Held-out stochastic confirmation (`confirm_stochastic` True vs False, 6 stochastic tasks × 8 opts × 3 seeds = 144 cells)**: Disabling confirmation inflated stochastic-task scores by `+8.55` pts on average (`+43.2` pts on `batch_size_scaling`, `+5.3` pts on `zipf_transformer`), with `27.8%` of cells inflated by >5 pts (`21.5%` by >10 pts), while confirmation added only `+3.9%` total `step_evals`.
- **Tuning-regime ladder (18 optimizers × 25 tasks)**: Untuned textbook defaults (`FixedHPO`) collapsed most adaptive optimizers (`AdamW 3.7`, `RMSprop 5.7`, `hb:SOAP 23.2` vs `LBFGS 44.8`, `hb:Muon 42.3`); full-space equal-budget (`budget=12`) correlated with unbounded `ZoomedSHAHPO` v2 at `ρ = 0.9463` (`τ = 0.8170`).
- **Equal-budget 7-HPO comparison (`budget=12`, 6 tasks × 3 optimizers `AdamW`, `hb:SOAP`, `hb:Lion`)**: `zoom_sha` v2 led (`74.3`) > `cmaes` (`72.9`) > `hyperband` (`68.7`) ≈ `tpe` (`68.7`) > `sha` (`63.7`) > `sobol` (`60.4`) > `random` (`57.5`), outperforming single-bracket `sha` by `+26.6` pts on crossover-prone `hb:Lion` (`60.7` vs `34.1`).
- **Training-length & HPO-budget stability (8 tasks, 12 optimizers)**: Baseline vs `2× steps`: `ρ = 0.8671` (`τ = 0.6970`); baseline vs `2× HPO`: `ρ = 0.8581` (`τ = 0.7176`).
- **Cost–accuracy Pareto frontier (`tol × seeds`, 18 optimizers × 25 tasks)**: Fast screening (`seeds=1, tol=0.125`, `4.8×` fewer `step_evals`) reached `ρ = 0.9814` (`1.00` Top-3 recall); `mode="best"` (`top_k=1`) pruned `12/18` dominated candidates saving `19.1%` `step_evals` (`ρ = 0.9917`).
- **Live CUDA precision & wall-time (`4× RTX 4090`, `AdamW` across 9 presets)**: `amp_fp16`/`float32` `58.9` ≈ `amp_bf16`/`grad_fp8_e4m3`/`grad_int4` `57.8` > `weight_int8`/`bfloat16` `47.9` > `bf16_sr` `41.7` > `weight_int4` `2.1`. Under a strict `max_trial_seconds=8.0` eager-CUDA cap on 3 neural tasks, `AdamW[8s]` retained `21.9` while HeavyBall eager Python overhead timed out before 1,024 steps.
- **Throughput note**: For compact LightBench tasks in eager mode (`TORCHDYNAMO_DISABLE=1`), multi-core CPU is faster per worker than CUDA due to Python/kernel-launch overhead (128-step `transformer_induction` on EPYC 7542 vs RTX 4090: `hb:SOAP` `3.88s` vs `8.87s`, `hb:Muon` `4.85s` vs `11.95s`, identical metrics).
- **LR schedules, clipping, weight averaging & ECC**: Decay (`wsd`/`cosine`/`linear`) beat `constant` by `+7.5` to `+13.7` pts; `SGDM[clip:agc]` beat `SGDM[clip:none]` (`60.4` vs `54.2`, lifting `heavy_tail_noise`); `ema995` (`60.9`) and `swa` (`57.8`) beat `ema:none` (`37.5`); `precision_swamping` exposed `AdamW[float32/amp_bf16]` `100.0` vs `AdamW[bfloat16]` `71.9` and `SGD[bf16_sr]` `46.9` vs `SGD[bfloat16]` `9.4`; HeavyBall 4.0 `bf16+16` == `bf16+8` == `float32` (`76.9`) with `TransferHPO` matching `74.4` at 7.5–8× fewer `step_evals`.

## License

BSD 3-Clause License.
