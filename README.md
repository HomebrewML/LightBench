# LightBench 2.0

A minimal, general capability benchmark for PyTorch optimizers and adjacent training axes: hyperparameter tuning algorithms, data types, mixed precision, stochastic rounding, weight/gradient quantizations, learning-rate schedules, gradient clipping, weight averaging (EMA/SWA), weight-decay tuning, and optimizer-state storage/ECC.

LightBench 2.0 is built on four composable primitives:

1. **`Task`** — a continuous difficulty curve `d ∈ [0, 1]` (score `0..100`) with exact finite minimizers, batched replica execution, held-out stochastic confirmation (`confirm_stochastic=True`), and multi-dtype support (`float64`, `float32`, `bfloat16`, `float16`).
2. **`Candidate = OptimizerSpec × HPO × PrecisionSpec × ScheduleSpec × ClipSpec × EMASpec`** — decouples the optimizer (including state `storage`/ECC and optional `--tune-wd`), hyperparameter search algorithm, numeric/quantization format, LR schedule, gradient clipping, and weight averaging so any axis can be swept cleanly at fixed settings, step budget, or wall-time cap (`--max-trial-seconds`).
3. **`Runner`** — global-efficiency adaptive bisection across `(candidate, task, seed)` cells with `ProcessPoolExecutor(spawn)` dynamic `FIRST_COMPLETED` scheduling (CPU and multi-GPU `cuda:{i}` dispatch), dominance pruning (`rank` / `best` / `full`), `TransferHPO` dependency gating, and resumable JSONL v2.1 caching.
4. **`BenchmarkResult`** — separates deterministic *evaluation uncertainty* (`Eval [lo, hi]`, shrinking to `0` as bisection converges) from *task-sampling uncertainty* (`95% CI [lo, hi]`, paired bootstrap), tracks hyperparameter basin width (`HP%`, `configs_solved / configs_tried`), provides tie-symmetric pairwise comparisons (`P(A>B) + P(B>A) = 1`) and post-hoc filtering/grouping across every axis, and includes first-class **self-auditing** (`result.audit()` / `lightbench audit`) for per-task reliability (`ICC`, `SeedSD`, `SNR`), saturation, inversion rate, task redundancy, and effective rank.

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

# 1. Race optimizers (full active HP space, or add --lr-only for 1D LR-only drop-in evaluation)
lightbench run \
  --opt SGD --opt SGDM --opt AdamW --opt hb:SOAP --opt hb:CautiousAdamW \
  --mode rank --tol 0.05 --workers 8 --output opts.jsonl --matrix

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

# Slice, group, compare, and self-audit saved JSONL logs without re-running
lightbench report opts.jsonl --group-by family --markdown
lightbench report opts.jsonl --compare hb:SOAP,AdamW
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
        workers=8,
        confirm_stochastic=True,
        tune_weight_decay=False,
        max_trial_seconds=None,
        cache_path="run.jsonl",
    ),
)

print(result.format_table(result.aggregate(group_by="schedule"), markdown=True))
print(result.audit().format_report(markdown=True))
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
  - **Fair tuning axes (`--lr-only`, `--tune-wd`) & wall-time budget (`--max-trial-seconds`)**: `--lr-only` restricts every optimizer to a 1D `lr` sweep while preserving native `betas`/preconditioner defaults (and `momentum=0.9` for `SGDM`); `--tune-wd` appends `weight_decay ∈ [1e-5, 1e-1]` (log); `--max-trial-seconds` caps individual probes for explicit wall-time-constrained sweeps (leave unset for step-budget capability evaluations).
  - **Self-auditing (`lightbench audit` / `BenchmarkResult.audit()`)**: computes per-task `OptSD`, `SeedSD`, `SNR`, `ICC(1,k)`, `SeedRho`, ceiling/floor saturation, monotonicity inversion rate, pairwise task redundancy (`|ρ| ≥ 0.90`), spectral effective rank, and single-seed vs multi-seed rank stability.
  - **Multi-GPU worker dispatch**: with `--device cuda --workers N`, `Runner` dispatches parallel spawn workers round-robin across `cuda:{i % device_count()}`.
- **Built-in HPOs**: `zoom_sha` (default: 2-bracket crossover-safe Hyperband + local zoom — warm starts at `(1/4, 1.0)`, broad Sobol at `(1/16, 1/4, 1/2, 1.0)`, and only if unsolved a conservative `(1/2, 1.0)` rescue bracket combining LR backoff `0.5×/0.25×/2×`, local zoom, and a fresh Sobol safety net so late-blooming trajectories like `rosenbrock` valleys or lower-LR constant-step optima are not killed at early rungs), `sha`, `hyperband`, `sobol`, `random`, `tpe`, `cmaes`, `gp`, `fixed`, and `transfer:<source>`.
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

### Definitive 18-Optimizer × 25-Task × 3-Seed Frontier (`ZoomedSHAHPO` v2, `tol=0.05`, `confirm_stochastic=True`, `5,964` probes)

Verified locally on CPU (`238 passed, 1 skipped`) and live on **`4× RTX 4090`** CUDA (`PyTorch 2.5.1+cu124`, `239 passed, 0 failed`; note that HeavyBall 4.0 declares `torch>=2.13`, and on `torch 2.5.1` `heavyball/kron.py:49` required a 1-line `(1 - beta).to(compute_dtype)` lerp cast shim for `PSGDKron` while all other HeavyBall optimizers ran unmodified).

| Candidate | Overall (Family) | Eval [lo, hi] | 95% CI [lo, hi] | Cond | Geom | Neural | NonSm | NonSt | Stoch | HP% |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `hb:SOAP` | **78.6** | [76.9, 80.3] | [67.8, 88.0] | **93.0** | 95.3 | **79.9** | 75.0 | 72.4 | 55.9 | 3% |
| `RMSprop` | **77.8** | [75.8, 79.7] | [65.0, 88.5] | 85.7 | 94.6 | 58.6 | **83.5** | **84.6** | 59.5 | 4% |
| `hb:CautiousAdamW` | **77.0** | [75.0, 78.9] | [65.9, 86.8] | 88.2 | 93.4 | 63.0 | 83.2 | 75.0 | 59.2 | 3% |
| `hb:ScheduleFree` | **75.5** | [74.0, 77.1] | [63.4, 85.5] | 80.3 | 83.5 | 48.5 | **83.5** | 81.5 | **75.9** | 4% |
| `hb:LaProp` | **74.9** | [73.1, 76.8] | [63.2, 85.3] | 86.2 | 95.1 | 60.6 | 76.4 | 72.9 | 58.4 | 3% |
| `hb:MARSAdamW` | **74.3** | [72.5, 76.2] | [63.6, 84.3] | 87.6 | 93.1 | 57.8 | 79.0 | 75.0 | 53.6 | 3% |
| `hb:AdEMAMix` | **73.9** | [72.1, 75.7] | [63.0, 83.5] | 84.6 | 91.7 | 61.3 | 79.2 | 75.0 | 51.8 | 3% |
| `AdamW` | **71.6** | [69.6, 73.5] | [60.1, 81.6] | 83.8 | 84.5 | 58.0 | 77.4 | 69.8 | 55.8 | 3% |
| `hb:Muon` | **69.6** | [67.9, 71.3] | [57.7, 81.4] | 75.3 | **96.5** | 70.7 | 76.2 | 46.9 | 52.2 | 3% |
| `hb:NorMuon` | **69.4** | [67.7, 71.1] | [57.0, 80.9] | 75.6 | 96.2 | 70.7 | 74.8 | 46.9 | 52.2 | 3% |
| `hb:PSGDKron` | **69.2** | [67.5, 70.9] | [57.1, 80.5] | 81.9 | 82.1 | 71.7 | 58.5 | 66.4 | 54.6 | 3% |
| `SGDM` | **64.3** | [62.3, 66.3] | [51.9, 76.3] | 64.8 | 77.3 | 33.9 | 73.1 | 74.5 | 62.4 | 4% |
| `NAdam` | **60.1** | [58.1, 62.1] | [48.3, 71.8] | 57.7 | 56.8 | 56.2 | 72.4 | 64.1 | 53.5 | 2% |
| `hb:ADOPT` | **58.0** | [56.4, 59.7] | [42.5, 72.2] | 75.8 | 95.0 | 36.8 | 21.0 | 78.9 | 40.7 | 2% |
| `Adagrad` | **57.5** | [55.7, 59.3] | [43.9, 71.3] | 72.7 | 36.6 | 44.3 | 72.6 | 61.7 | 57.2 | 5% |
| `hb:Lion` | **56.7** | [55.1, 58.4] | [45.2, 68.0] | 62.8 | 57.8 | 52.3 | 55.4 | 57.8 | 54.3 | 2% |
| `SGD` | **45.0** | [43.2, 46.8] | [31.1, 58.4] | 38.4 | 32.1 | 28.7 | 56.8 | 54.9 | 59.2 | 4% |
| `LBFGS` | **44.0** | [42.5, 45.6] | [30.2, 57.8] | 66.9 | 80.0 | 14.8 | 49.0 | 9.6 | 44.0 | 4% |

- **Benchmark self-audit (`lightbench audit`)**: **`mean_ICC = 0.821`**, **`mean_SNR = 3.84`** (`4.33` on shared 12 optimizers, up `+77%` from `2.45` on single-bracket SHA), **`mean_Inv = 0.00%`** (zero monotonicity inversions across all 1,350 cells), **`effective_rank = 5.97 / 18`** (`PC1=38.6%, PC2=57.4%, PC3=73.2%, PC4=85.1%, PC5=90.0%, PC6=93.8%`), **`single_seed_rho = 0.9752`**.
- **2-bracket crossover fix (`ZoomedSHAHPO` v1 → v2, shared 12 opts × 3 seeds)**: `rosenbrock` ICC jumped **`0.11 → 0.85`** (`0.90` on 18 opts; `SeedSD 26.70 → 8.41`), `layer_scale` **`0.65 → 0.94`** (`SeedSD 20.90 → 7.62`), `ill_conditioned` **`0.87 → 1.00`** (`SeedSD 10.07 → 0.26`), `kronecker_quadratic` **`0.79 → 0.89`** (`0.91` on 18 opts), and `deep_chain` **`0.54 → 0.76`**.
- **Per-family capability differentiation**: No single optimizer wins every axis — `hb:SOAP` wins `conditioning` (`93.0`) and `neural` (`79.9`), `hb:Muon`/`hb:NorMuon` win `geometry` (`96.5`/`96.2`), `hb:ScheduleFree` dominates `stochastic` (`75.9`, `+13.5` over `SGDM` `62.4`), and `RMSprop` (when its `momentum`/`alpha` are tuned) leads `non_stationary` (`84.6`) and ties `hb:ScheduleFree` on `non_smooth` (`83.5`).

### Cross-Architecture Real-World GPU Scale Validation (`n=17` Optimizers, `4× RTX 4090`, `amp_bf16`)

All 17 stochastic optimizers (all except `LBFGS`) were trained with interior-verified 5-point LR sweeps (zero edge-clipped optima) on two distinct real-world architectures:
1. **`10.75M`-parameter Causal GPT LM** (TinyShakespeare `1.12M` chars, 6-layer RMSNorm + SDPA + SwiGLU + tied head, `bs=32`, `seq_len=256`, `600` steps, `wd=0.01`, cosine LR).
2. **`11.17M`-parameter Pre-Act ResNet-18** (CIFAR-10 50k/10k, random crop + horizontal flip, `bs=1024`, `16` epochs / `768` steps, `wd=5e-4`, 1-epoch warmup + cosine LR).

| Optimizer | 10.75M GPT Val Loss (BPC) | GPT Rank | 11.17M ResNet-18 Test Acc (Loss) | ResNet Rank | LightBench `neural` | LightBench `--lr-only` |
|---|---:|---:|---:|---:|---:|---:|
| `hb:SOAP` | **1.5320** (2.210) | 1 | **92.00%** (0.2938) | 1 | **79.9** | **68.2** |
| `hb:Muon` | **1.5398** (2.221) | 2 | **91.20%** (0.2774) | 4 | 70.7 | 63.2 |
| `hb:NorMuon` | **1.5466** (2.231) | 3 | **91.12%** (0.2813) | 5 | 70.7 | 64.4 |
| `hb:CautiousAdamW` | **1.5492** (2.235) | 4 | **91.53%** (**0.2695**) | 3 | 63.0 | 65.9 |
| `hb:MARSAdamW` | **1.5749** (2.272) | 5 | 91.04% (0.2833) | 7 | 57.8 | 63.5 |
| `hb:AdEMAMix` | **1.5774** (2.276) | 6 | 90.74% (0.2836) | 12 | 61.3 | 57.6 |
| `AdamW` | **1.5833** (2.284) | 7 | 90.94% (0.2789) | 8 | 58.0 | 62.0 |
| `hb:LaProp` | **1.6076** (2.319) | 8 | 90.77% (0.2795) | 11 | 60.6 | 64.1 |
| `hb:PSGDKron` | **1.6403** (2.366) | 9 | **91.73%** (0.2827) | 2 | 71.7 | 62.2 |
| `hb:ScheduleFree` | 1.8028 (2.601) | 10 | 89.74% (0.3352) | 13 | 48.5 | 62.6 |
| `hb:ADOPT` | 1.9065 (2.750) | 11 | 91.10% (0.2878) | 6 | 36.8 | 48.8 |
| `hb:Lion` | 1.9736 (2.847) | 12 | 87.82% (0.3847) | 15 | 52.3 | 45.6 |
| `NAdam` | 2.4068 (3.472) | 13 | 90.85% (0.2841) | 10 | 56.2 | 52.3 |
| `RMSprop` | 2.4273 (3.502) | 14 | 88.53% (0.3463) | 14 | 58.6 | 49.8 |
| `Adagrad` | 2.4389 (3.519) | 15 | 87.36% (0.3744) | 17 | 44.3 | 57.4 |
| `SGD` | 2.5132 (3.626) | 16 | 87.48% (0.3731) | 16 | 28.7 | 44.9 |
| `SGDM` | 2.5242 (3.642) | 17 | 90.88% (0.2766) | 9 | 33.9 | 58.1 |

- **Inter-architecture ceiling (`10.75M` GPT vs `11.17M` ResNet-18 CIFAR-10, `n=17`)**: Spearman **`ρ = +0.7206` (`p = 1.10e-3`), Kendall `τ = +0.5588`** (reflecting real domain differences such as `SGDM` jumping from `#17` on GPT to `#9` `90.88%` on ResNet-18).
- **LightBench 2.0 predictive power across BOTH real architectures (`n=17`)**:
  - `family_neural` (6 tasks): **`ρ = +0.8155` (`p = 6.63e-5`, `τ = +0.6421`)** vs 10.75M GPT, and **`ρ = +0.6879` (`p = 2.27e-3`)** vs 11.17M ResNet-18 Acc.
  - `--lr-only` (`budget=12`, all 25 tasks): **`ρ = +0.7966` (`p = 1.30e-4`)** vs 10.75M GPT, **`ρ = +0.6887` (`p = 2.23e-3`)** vs ResNet-18 Acc, and **`ρ = +0.6005` (`p = 1.08e-2`)** vs ResNet-18 Loss.
  - `transformer_2tasks`: **`ρ = +0.7922` (`p = 1.50e-4`)** vs GPT, **`ρ = +0.6769` (`p = 2.84e-3`)** vs ResNet-18 Acc.
  - `family_geometry`: **`ρ = +0.7623` (`p = 3.75e-4`)** vs GPT, **`ρ = +0.6152` (`p = 8.58e-3`)** vs ResNet-18 Acc.
  - Top individual task predictors across BOTH architectures: `kronecker_quadratic` (`+0.8663` GPT / `+0.7448` ResNet-18), `sylvester_quadratic` (`+0.8403` / `+0.7334`), `precision_swamping` (`+0.8265` / `+0.7202`), `transformer_induction` (`+0.8111` / `+0.7383`), `attention_recall` (`+0.7914` / `+0.6548`), `deep_chain` (`+0.7215` / `+0.5632`), `rosenbrock` (`+0.6490` / `+0.6009`).
  - `non_smooth`, `non_stationary`, and `stochastic` families remain intentionally orthogonal to clean deterministic/low-noise neural training (`ρ ∈ [-0.42, +0.38]`), motivating per-family profiles over a single scalar.

### Methodological Ablations, Baseline Ladder & Scalability

- **Held-out stochastic confirmation (`confirm_stochastic` True vs False, 6 stochastic tasks × 8 opts × 3 seeds = 144 cells)**:
  - Disabling confirmation inflates stochastic-task scores by **`+8.55` pts** on average (`+43.2` pts on `batch_size_scaling`, `+5.3` pts on `zipf_transformer`), with **`27.8%`** of cells inflated by >5 pts (`21.5%` by >10 pts), while held-out confirmation adds only **`+3.9%`** total `step_evals`.
- **Fair Baseline Ladder (18 optimizers × 25 tasks)**:
  - **Untuned textbook defaults (`FixedHPO`)** collapse almost all adaptive optimizers (`AdamW 3.7`, `RMSprop 5.7`, `hb:CautiousAdamW 5.7`, `hb:SOAP 23.2` vs `LBFGS 44.8`, `hb:Muon 42.3`) and have **zero correlation** with tuned capability (`ρ = +0.0227, p = 0.929`).
  - **1D `--lr-only` (`budget=12`)** adds `+41` to `+60` pts across optimizers (`hb:SOAP 68.2`, `hb:CautiousAdamW 65.9`, `hb:NorMuon 64.4`, `hb:LaProp 64.1`, `AdamW 62.0`, `RMSprop 49.8`) and closely mirrors out-of-the-box real-world LR sweeps (`ρ = +0.7966` GPT, `+0.6887` ResNet-18).
  - **Full-space equal-budget (`budget=12`)** vs unbounded **`ZoomedSHAHPO` v2 (3-seed)** correlate at **`ρ = +0.9463` (`p = 2.92e-9`, `τ = +0.8170`)**, confirming budget invariance (`RMSprop` gains `+27.9` pts when unlocking tunable `momentum` + `alpha`).
- **Scalability Cost–Accuracy Pareto Frontier (`tol × seeds`, 18 optimizers × 25 tasks)**:
  - Fast screening (`seeds=1, tol=0.125`): **`1,357` probes** (`4.8×` fewer `step_evals` than 3-seed `tol=0.05`) achieves **`ρ = 0.9814`**, **`τ = 0.9085`**, **`1.00` Top-3 recall**, and `1.46`-pt MAE.
  - Balanced (`seeds=2, tol=0.125`): **`2.4×` cheaper**, **`ρ = 0.9938`**, **`1.00` Top-3 & `1.00` Top-5 recall**.
  - Live racing (`seed=0, tol=0.05`): `mode="best"` (`top_k=1`) prunes `12/18` dominated candidates saving **`19.1%` `step_evals`** (`18.0%` probes) with exact winner (`hb:SOAP`), `1.00` Top-3 recall, and `ρ = 0.9917`; `top_k=3` saves **`17.9%` `step_evals`** (`ρ = 0.9938`).
- **Equal-budget 7-HPO comparison (`budget=12`, 6 tasks × 3 optimizers `AdamW`, `hb:SOAP`, `hb:Lion`)**:
  - **`zoom_sha` v2** leads overall (`74.3` mean: `hb:SOAP 82.3`, `AdamW 80.0`, `hb:Lion 60.7`) > `cmaes` (`72.9`) > `hyperband` (`68.7`) ≈ `tpe` (`68.7`) > `sha` (`63.7`) > `sobol` (`60.4`) > `random` (`57.5`), beating single-bracket `sha` by **`+26.6` pts** on crossover-prone `hb:Lion` (`60.7` vs `34.1`).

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
- **Precision swamping & state ECC**:
  - `precision_swamping`: `AdamW[float64/float32/amp_bf16]` `100.0` vs `AdamW[bfloat16]` `71.9` (`+28.1`); `SGD[float32/amp_bf16]` `59.4` and `SGD[bf16_sr]` `46.9` (`+37.5`) vs `SGD[bfloat16]` `9.4`.
  - HeavyBall 4.0 state ECC (5 tasks): tuned `bf16+16` == `bf16+8` == `float32` (`76.9`) ≥ `bfloat16` (`74.4`); `TransferHPO` from `float32` matches `74.4` at 7.5–8× fewer `step_evals` with zero precision inversions.

## License

BSD 3-Clause License.
