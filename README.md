# LightBench 2.2

A minimal, general capability benchmark for PyTorch optimizers and adjacent training axes: hyperparameter tuning algorithms, data types, mixed precision, stochastic rounding, weight/gradient quantizations, learning-rate schedules, gradient clipping, weight averaging (EMA/SWA), weight-decay tuning, and optimizer-state storage/ECC.

LightBench 2.2 is built on four composable primitives:

1. **`Task`** — an unbounded continuous difficulty curve `d ∈ [0, ∞)` (raw `d`, no `100×` percentage scale) calibrated so `d = 0 -> 1` spans a principled baseline capability unit while `d > 1` continues scaling monotonically up to a per-task physical safety guard `TaskMeta.max_d`, with exact finite minimizers, batched replica execution, held-out stochastic confirmation (`confirm_stochastic=True`), and multi-dtype support (`float64`, `float32`, `bfloat16`, `float16`).
2. **`Candidate = OptimizerSpec × HPO × PrecisionSpec × ScheduleSpec × ClipSpec × EMASpec`** — decouples the optimizer (including state `storage`/ECC and optional `--tune-wd`), hyperparameter search algorithm, numeric/quantization format, LR schedule, gradient clipping, and weight averaging so any axis can be swept cleanly at fixed settings, step budget, or wall-time cap (`--max-trial-seconds`).
3. **`Runner`** — global-efficiency adaptive bracketing across `(candidate, task, seed)` cells using powers-of-2 exponential expansion (`0.5 -> 1 -> 2 -> 4 -> ...`) and relative bisection stopping `(hi - lo) <= tol * max(1.0, lo)`, 2-tier priority dispatch (bracketing unbracketed cells before refining bounded ones), `ProcessPoolExecutor(spawn)` dynamic `FIRST_COMPLETED` scheduling (CPU and multi-GPU `cuda:{i}` dispatch), dominance pruning (`rank` / `best` / `full`), `TransferHPO` dependency gating, and resumable JSONL v2.2 caching (reads v2.0/v2.1/v2.2 logs; ignores incompatible `< 2.2` caches on resume).
4. **`BenchmarkResult`** — aggregates raw `d` with the **shifted geometric mean** by default (`agg="geomean"` = `exp(Σ w_i ln(1 + d_i)) - 1`, preserving IIA, exact interval propagation, bounded derivative at `d = 0`, and `O(ln d)` outlier resistance; `agg="mean"` and unclipped `agg="pmean"` with `--p` remain selectable), separates deterministic *evaluation uncertainty* (`Eval [lo, hi]`) from *task-sampling uncertainty* (`95% CI [lo, hi]`, paired bootstrap), tracks hyperparameter basin width (`HP%`), provides tie-symmetric pairwise comparisons (`P(A>B) + P(B>A) = 1`) and post-hoc filtering/grouping across every axis, and includes first-class **self-auditing** (`result.audit()` / `lightbench audit --agg ...`) for per-task reliability (`ICC`, `SeedSD`, `SNR`), `Cap%` vs `0.95 * max_d`, inversion rate, task redundancy, and effective rank.

## Installation

```bash
pip install -e .
pip install -e ".[heavyball]"   # HeavyBall 4.0 optimizers, state storage & ECC
pip install -e ".[optuna]"      # Optuna TPE, CMA-ES, and GP HPO samplers
pip install -e ".[dev]"         # pytest, ruff, build, and twine
```

Core dependencies: `torch>=2.2`, `numpy>=1.26`, `typer>=0.12`. Zero dataset downloads. Runs on CPU and CUDA across `float64`, `float32`, `bfloat16`, and `float16`. Ships with PEP 561 typing (`py.typed`), `lightbench.__version__`, `lightbench --version`, [LICENSE](LICENSE), and [CHANGELOG.md](CHANGELOG.md). `lightbench` sets `TORCHDYNAMO_DISABLE=1` before importing PyTorch/HeavyBall so eager execution avoids inductor compilation overhead on compact tasks.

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
lightbench report opts.jsonl --compare hb:SOAP,AdamW --agg pmean --p 0.5
lightbench audit opts.jsonl --agg geomean --markdown
lightbench report prec.jsonl --group-by precision --matrix
lightbench report sched.jsonl --group-by schedule --matrix
lightbench report mods.jsonl --group-by clip --matrix
```

## Quick Start (Python API)

```python
import lightbench

print(lightbench.__version__)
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
print(result.audit(agg="geomean").format_report(markdown=True))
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
  - `mean` (arithmetic) and unclipped `pmean` (`--p`, default `0.5`) remain available via `--agg` / `RunConfig(agg=..., p=...)`.
- **17 precision presets** (`lightbench precisions`): native `float64`/`float32`/`bfloat16`/`float16`; mixed-precision `amp_bf16`/`amp_fp16`; bit-level unbiased stochastic rounding `bf16_sr`/`fp16_sr`; simulated OCP FP8 and uniform INT8/INT4 quantizers (`grad_fp8_e4m3`, `grad_fp8_e5m2`, `grad_int8[_sr]`, `grad_int4[_sr]`, `weight_fp8_e4m3`, `weight_int8`, `weight_int4`).
- **7 LR schedule presets** (`lightbench schedules`): `constant`, `warmup_constant`, `cosine`, `cosine_zero`, `wsd` (5% warmup, 75% stable, 20% linear decay), `linear`, and `inv_sqrt`.
- **Gradient clipping & weight averaging presets** (`lightbench modifiers`):
  - `ClipSpec` (`--clip`): `none`, `norm0.5`, `norm1`, `norm5`, `agc` (NFNet Adaptive Gradient Clipping, `factor=0.05`, `eps=1e-3`), and `value1`.
  - `EMASpec` (`--ema`): `none`, `ema99` (bias-corrected `β=0.99`), `ema995` (`β=0.995`), and `swa` (final 25% of steps), accumulated in `float32` shadow buffers and cast back to `p.dtype` for evaluation.
- **Evaluation rigor & scaling**:
  - **Held-out stochastic confirmation** (`--confirm-stochastic`, on by default): passing stochastic configs are re-run on an unseen seed (`seed + 100_003`) to reject winner's-curse lucky draws before marking a difficulty solved.
  - **Basin-width tracking (`HP%`)**: `ProbeRecord.configs_solved / configs_tried` aggregates to `Rating.hp_solve_rate`.
  - **Fair tuning axes (`--lr-only`, `--tune-wd`) & wall-time budget (`--max-trial-seconds`)**: `--lr-only` sweeps only `lr` with native defaults (and `momentum=0.9` for `SGDM`); `--tune-wd` adds `weight_decay ∈ [1e-5, 1e-1]` (log); `--max-trial-seconds` caps individual probes for wall-time-constrained sweeps.
  - **Self-auditing (`lightbench audit --agg ...`)**: computes per-task `OptSD`, `SeedSD`, `SNR`, `ICC(1,k)`, `SeedRho`, `Cap%` (fraction of optimizer means `>= 0.95 * max_d`), `Flr%` (`<= 0.05`), monotonicity inversion rate (`Inv%`), pairwise task redundancy (`|ρ| ≥ 0.90`), spectral effective rank, and single-seed vs multi-seed rank stability (`single_seed_rho`).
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

## Empirical Results (LightBench 2.2.0 — Raw `d`, `geomean`)

All results below (**`20,220` total v2.2 probes**: `7,476` core + `12,744` tracks/ablations) were measured natively on the unbounded LightBench 2.2 raw `d` scale (`agg="geomean"`). Verified locally on `torch 2.14.0+cpu` (`266 passed, 1 skipped`, `hb:PSGDKron` ran unmodified) and live on **`4× RTX 4090`** CUDA (`PyTorch 2.5.1+cu124`, `266 passed, 0 failed`). Note that HeavyBall 4.0 declares `torch>=2.13`; on remote `torch 2.5.1` containers, `heavyball/kron.py:49` required a 1-line remote-only dtype cast shim (`smoothed = lower_bound.lerp(ell, (1 - beta).to(lower_bound.dtype))`) so `hb:PSGDKron` clears its step-49 preconditioner refresh without a `double`/`float` lerp mismatch. All other HeavyBall optimizers ran unmodified, and the local HeavyBall checkout was untouched.

### Core 18-Optimizer × 25-Task × 3-Seed Audit (`ZoomedSHAHPO` v2, `tol=0.05`, `confirm_stochastic=True`, `7,476` probes)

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

- **Self-audit (`lightbench audit`, schema `v2.2`)**: **25 / 25 tasks `OK`** (`Flagged tasks: NONE`), **`Cap% = 0%`** across all 25 tasks (1 single seed of `hb:CautiousAdamW` reached `rosenbrock max_d=2.5`; mean `2.17 < 0.95 × 2.5`), **`mean_Inv = 0.00%`** (`0` unbracketed, `0` open), **`mean_ICC = 0.844`**, **`mean_SNR = 4.10`**, **`effective_rank = 4.61 / 18`** (`PC1=50.3%, PC2=70.3%, PC3=83.2%, PC4=90.1%, PC5=93.4%, PC6=95.6%`), **`single_seed_rho = 0.9780`** (`geomean`) vs `0.9649` (`mean`), and only **1 redundant pair (`|ρ| ≥ 0.90`)**: `kronecker_quadratic <-> sylvester_quadratic (+0.962)`.
- **Unbounded `d > 1` highlights**: `hb:Lion` solves diagonal `ill_conditioned = 3.46` (`[3.375, 3.5, 3.5]`) and `layer_scale = 3.33` (`[3.375, 3.25, 3.375]`) before hitting genuine `float32` underflow (arithmetic `mean` jumps it to `#8` at `0.58`; `geomean` reports `#12` at `0.50` while keeping `#1` `conditioning = 0.92`). `hb:CautiousAdamW` hits `rosenbrock = 2.17`, `hb:NorMuon` hits `transformer_induction = 1.09`, and `hb:Muon` hits `gradient_spikes = 1.02`.

### Native v2.2 Adjacent-Axis Tracks (`12,744` additional probes, `geomean` raw `d`)

#### Track 1 — Drop-In Tuning Ladder (18 optimizers × 25 tasks × 1 seed, `tol=0.05`)
- **Untuned textbook defaults (`FixedHPO`, `2,134` probes)**: `ρ = 0.3622` (`τ = 0.2680`, `Top-3 = 0.00`) vs full-space 3-seed. Defaults collapse `AdamW` (`0.03`), `hb:ScheduleFree` (`0.03`), `hb:AdEMAMix` (`0.03`), `Adagrad` (`0.02`), and `SGD`/`SGDM`/`hb:Lion` (`0.00`), leaving `hb:NorMuon`/`hb:Muon` (`0.33`), `LBFGS` (`0.31`), and `RMSprop` (`0.28`) on top.
- **1D `--lr-only` (`budget=12`, `2,430` probes)**: `ρ = 0.6367` (`τ = 0.5033`) vs full-space 3-seed. `hb:SOAP` (`0.57`) > `hb:NorMuon` (`0.50`) > `hb:Muon` (`0.49`) > `hb:CautiousAdamW` (`0.48`) ≈ `hb:MARSAdamW` (`0.48`) > `hb:PSGDKron` (`0.47`) > `hb:LaProp` (`0.46`) ≈ `hb:ScheduleFree` (`0.46`) ≈ `AdamW` (`0.46`) > `Adagrad` (`0.42`) ≈ `hb:AdEMAMix` (`0.42`) > `SGDM` (`0.41`) > `hb:Lion` (`0.39`) > `NAdam` (`0.37`) ≈ `RMSprop` (`0.37`) > `hb:ADOPT` (`0.34`) > `LBFGS` (`0.31`) > `SGD` (`0.28`). Unlocking `momentum`/`alpha` lifts `RMSprop` by **`+0.25 d`** (`0.37 → 0.62`, `#15 → #3`).

#### Track 2 — Equal-Budget 7-HPO Comparison (`budget=12`, `tol=0.08`, 3 opts × 6 tasks × 2 seeds, `1,159` probes)
| HPO | Mean `geomean` | `hb:SOAP` | `AdamW` | `hb:Lion` |
|---|---:|---:|---:|---:|
| `cmaes` | **0.60** | **0.73** | **0.68** | 0.42 |
| `zoom_sha` | **0.59** | **0.73** | 0.57 | **0.47** |
| `sha` | 0.50 | 0.67 | 0.55 | 0.29 |
| `tpe` | 0.48 | 0.63 | 0.51 | 0.30 |
| `hyperband` | 0.48 | 0.62 | 0.57 | 0.27 |
| `sobol` | 0.45 | 0.64 | 0.53 | 0.23 |
| `random` | 0.44 | 0.56 | 0.56 | 0.24 |

2-bracket `zoom_sha` outperforms single-bracket `sha` by **`+0.18 d`** on crossover-prone `hb:Lion` (`0.47` vs `0.29`).

#### Track 3 — Precision, Quantization, Swamping & HeavyBall 4.0 State ECC (`970` probes)
- **Precision & quantization (`AdamW`, 6 tasks, `454` probes)**: `float64`/`float32` (`0.62`) ≈ `amp_bf16` (`0.61`) ≈ `grad_fp8_e4m3`/`grad_int8`/`grad_fp8_e5m2` (`0.60`) > `grad_int4` (`0.57`) > `bfloat16`/`bf16_sr` (`0.56`) > `weight_int8`/`amp_fp16` (`0.54`) > `fp16_sr` (`0.49`) > `float16` (`0.12`; `0.00` on 5/6 tasks).
- **RTN swamping vs stochastic rounding (`SGD`, `precision_swamping`)**: `float32` (`0.36`) ≈ `amp_bf16` (`0.33`) > **`bf16_sr` (`0.20`, `10×` RTN)** > `bfloat16` (`0.02`).
- **HeavyBall 4.0 state storage/ECC + `TransferHPO` (6 tasks, `496` probes)**:
  - `hb:SOAP`: `float32` `0.80` == **`bf16+16` `0.80`** ≥ `bf16+8` `0.77` ≥ `bfloat16` `0.76`.
  - `hb:AdamW`: `float32` `0.68` == **`bf16+16` `0.68`** == **`bf16+8` `0.68`** ≥ `bfloat16` `0.65`.
  - `TransferHPO` cut `step_evals` by **`14–15×`** (`~39k–42k` vs `~538k–656k`) while matching the precision ordering (`bf16+16`/`bf16+8` ≥ `bfloat16`).

#### Track 4 — LR Schedules, Gradient Clipping, EMA/SWA & Weight Decay (`1,515` probes)
- **LR schedules (`6` schedules × `4` opts × `6` tasks, `838` probes)**: **`wsd` (`0.66`)** > `cosine` (`0.65`) > `linear` (`0.63`) > `warmup_constant` (`0.62`) > `inv_sqrt` (`0.61`) > `constant` (`0.61`).
- **Gradient clipping (`4` clips × `4` opts × `4` outlier/non-smooth tasks, `358` probes)**: **`agc` (`0.61`)** > `norm1` (`0.56`) > `none` (`0.53`) > `value1` (`0.52`). On `gradient_spikes`, `agc` lifts `hb:Muon` **`0.98 → 1.84`** and `SGD`/`SGDM` **`0.73 → 0.95`**.
- **EMA/SWA vs cosine (`AdamW`, 4 tasks, `117` probes)**: `AdamW@cosine` (`0.68`) ≈ **`swa` (`0.66`)** ≈ **`ema995` (`0.66`)** > `ema99` (`0.61`) > `ema:none` (`0.55`).
- **Known zero-origin shortcut caveat (`weight_int4` & `--tune-wd`)**: Symmetric `weight_int4` snaps tiny coordinates directly to exact `0.0`, collapsing on shifted/neural tasks (`precision_swamping`/`attention_recall`/`zipf_transformer = 0.016`) while artificially solving zero-centered `kronecker_quadratic` (`8.0`), `ill_conditioned` (`2.69`), and `rosenbrock` (`2.5`). Similarly, `--tune-wd` (`track4d_wd_tuned`, `hb:SOAP 2.13`, `AdamW 2.08` vs `wd=0` `0.80`/`0.68`) shrinks weights directly toward `0` on zero-centered quadratics while staying neutral/slightly negative on `attention_recall`, `heavy_tail_noise`, and `moving_target`. Interpret `weight_int4` and `--tune-wd` on shifted/neural tasks until off-origin shifts are expanded in a future release.

#### Track 5 — Cost–Accuracy Pareto, Confirmation, Invariance, Racing & Wall-Time
- **Track 0 — Offline cost–accuracy Pareto (`seeds × tol` vs 3-seed `tol=0.05` `geomean`)**:
  - `1 seed, tol=0.125`: **`4.61×` cheaper** (`1,595` probes, `24.9M` `step_evals`), **`ρ = 0.9876`**, `τ = 0.9346`, `Top-3 = 1.00`, `MAE = 0.0169`.
  - `1 seed, tol=0.05`: **`3.01×` cheaper**, **`ρ = 0.9938`**, `τ = 0.9608`, `Top-3 = 1.00`, `MAE = 0.0088`.
  - `2 seeds, tol=0.125`: **`2.30×` cheaper**, **`ρ = 0.9814`**, `Top-3 = 1.00`, `MAE = 0.0122`.
- **Track 5a — Held-out stochastic confirmation (`confirm_stochastic` True vs False, 6 tasks × 6 opts × 2 seeds)**: Disabling confirmation inflated scores by **`+0.1163 d`** on average (`+0.5052` on `batch_size_scaling`, `+0.0938` on `zipf_transformer`, `+0.0469` on `gradient_spikes`, `+0.0339` on `noisy_quadratic`, `41.7%` inflated `>0.05 d`, `25.0%` `>0.10 d`) for only **`+7.41%`** `step_evals` overhead.
- **Track 5b — Step-scale & HPO-budget invariance (12 opts × 6 tasks)**: `2× steps` **`ρ = 0.9930`** (`τ = 0.9697`, `Top-3 = 1.00`, `Top-5 = 1.00`); `2× HPO` (`explore=40, zoom=20`) **`ρ = 0.9650`** (`τ = 0.8788`, `Top-3 = 1.00`, `MAE = 0.0236`).
- **Track 5c — Live racing (18 opts × 6 tasks vs `mode="full"`)**: `best(k=1)` pruned `12/18` candidates saving **`17.4%` `step_evals`** (`17.8%` probes) with exact winner match (`hb:CautiousAdamW`), `ρ = 0.9917`, `Top-3 = 1.00`; `best(k=3)` pruned `9/18` saving `14.5%` `step_evals` (`ρ = 0.9876`); `rank` achieved `ρ = 1.0000`.
- **Track 5d — Quality-at-wall-time (`max_trial_seconds=2.0` vs uncapped, 3 neural tasks, eager CPU)**: Uncapped `hb:SOAP` (`0.62`) > `hb:PSGDKron` (`0.55`) > `hb:Muon` (`0.49`) > `hb:CautiousAdamW` (`0.44`) > `RMSprop` (`0.42`) > `AdamW` (`0.38`) > `SGDM` (`0.26`); under a `2.0s` per-probe cap, `RMSprop` (`0.24`) > `AdamW` (`0.21`) > `SGDM` (`0.15`) while HeavyBall eager Python overhead stopped at `0.00`.

## License

BSD 3-Clause License. See [LICENSE](LICENSE).
