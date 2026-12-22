# LightBench 2.0

A minimal, general capability benchmark for PyTorch optimizers and adjacent training axes: hyperparameter tuning algorithms, data types, mixed precision, stochastic rounding, weight/gradient quantizations, learning-rate schedules, and optimizer-state storage/ECC.

LightBench 2.0 is built on four composable primitives:

1. **`Task`** — a continuous difficulty curve `d ∈ [0, 1]` (score `0..100`) with exact finite minimizers, batched replica execution, and multi-dtype support (`float64`, `float32`, `bfloat16`, `float16`).
2. **`Candidate = OptimizerSpec × HPO × PrecisionSpec × ScheduleSpec`** — decouples the optimizer (including state `storage`/ECC), hyperparameter search algorithm, numeric/quantization format, and LR schedule so any axis can be swept cleanly at fixed settings or fixed step budget.
3. **`Runner`** — global-efficiency adaptive bisection across `(candidate, task, seed)` cells with `ProcessPoolExecutor(spawn)` dynamic `FIRST_COMPLETED` scheduling, dominance pruning (`rank` / `best` / `full`), `TransferHPO` dependency gating, and resumable JSONL v2.1 caching.
4. **`BenchmarkResult`** — separates deterministic *evaluation uncertainty* (`Eval [lo, hi]`, shrinking to `0` as bisection converges) from *task-sampling uncertainty* (`95% CI [lo, hi]`, paired bootstrap), with tie-symmetric pairwise comparisons (`P(A>B) + P(B>A) = 1`) and post-hoc filtering/grouping across every axis.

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
# Inspect all 23 tasks, 17 precision/quantization presets, and 7 LR schedule presets
lightbench tasks
lightbench precisions
lightbench schedules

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

# 5. Isolate HeavyBall 4.0 optimizer-state storage & ECC via TransferHPO
lightbench run \
  --opt hb:AdamW --storage float32 --storage bfloat16 --storage bf16+8 --storage bf16+16 \
  --hpo zoom_sha --hpo "transfer:hb:AdamW[float32]" \
  --workers 8 --output storage.jsonl

# Slice, group, and compare saved JSONL logs without re-running
lightbench report opts.jsonl --group-by family --markdown
lightbench report opts.jsonl --compare hb:SOAP,AdamW
lightbench report prec.jsonl --group-by precision --matrix
lightbench report sched.jsonl --group-by schedule --matrix
```

## Quick Start (Python API)

```python
import lightbench

tasks = lightbench.suite(families=["conditioning", "geometry", "neural"])

# Build any Cartesian product over optimizers × HPOs × precisions × storages × schedules
cands = lightbench.grid(
    ["AdamW", "hb:SOAP"],
    hpos=["zoom_sha", "hyperband", "cmaes"],
    precisions=["float32", "amp_bf16", "bf16_sr"],
    schedules=["constant", "wsd"],
    budget=12.0,
)
result = lightbench.run(
    cands,
    tasks=tasks,
    config=lightbench.RunConfig(mode="rank", tol=0.05, workers=8, cache_path="run.jsonl"),
)

print(result.format_table(result.aggregate(group_by="schedule"), markdown=True))
print(result.filter(optimizers=["AdamW"]).compare("AdamW[amp_bf16]@wsd/zoom_sha", "AdamW[float32]@wsd/zoom_sha"))

# HeavyBall 4.0 state storage/ECC transfer from float32
src = lightbench.grid(["hb:AdamW"], storages=["float32"])[0]
dst = lightbench.grid(["hb:AdamW"], storages=["bfloat16", "bf16+8", "bf16+16"], hpos=[f"transfer:{src.name}"])
ecc_res = lightbench.run([src, *dst], tasks=tasks, config=lightbench.RunConfig(mode="full", tol=0.08, workers=8))
```

## Task Suite (6 Families, 23 Tasks)

All 23 tasks support `float64`, `float32`, `bfloat16`, and `float16` with finite minimizers and nonzero gradients at `d ∈ {0, 0.5, 1}`. 20 of 23 tasks include 2D matrix parameters (19 matrix + 1 mixed 2D/1D `layer_scale`), exercising matrix-aware optimizers (`Muon`, `SOAP`, `PSGDKron`) across every family:

| Family | Tasks | What It Measures |
|---|---|---|
| `conditioning` (6) | `ill_conditioned`, `kronecker_quadratic`, `sylvester_quadratic`, `layer_scale`, `init_scale`, `precision_swamping` | Diagonal, factorable Kronecker, and non-factorable Sylvester curvature; mixed 2D/1D layer-scale mismatch; mixed-shape rotated `κ=100` init-radius mismatch; rotated `bf16`-exact shifted quadratic exposing RTN rounding swamping |
| `geometry` (3) | `rosenbrock`, `matrix_congruence`, `saddle` | Shifted curved valley, quartic congruence `0.5‖WᵀAW − I‖²`, rotated 16×16 matrix strict saddle coupling ill-conditioned positive curvature and weak escape |
| `stochastic` (4) | `noisy_quadratic`, `heavy_tail_noise`, `gradient_spikes`, `correlated_noise` | Rotated 16×16 Gaussian noise, rotated 16×16 Student-`t` noise (`ν=8 -> 1` Cauchy, `κ=10`), 2% multiplicative curvature spikes up to `3.2e3×`, 16×16 AR(1) temporally correlated noise |
| `non_smooth` (3) | `sharp_constraint`, `sparse_updates`, `quantized_grad` | Rotated 16×16 exact ReLU penalty kinks, Zipf-skewed anisotropic row-sparse updates, rotated 16×16 10-bit to 2-bit uniformly quantized gradients |
| `non_stationary` (2) | `moving_target`, `stale_gradients` | Rotated 16×16 sinusoidal target tracking (`κ=31.6`), exact ring-buffer delayed gradients (`0 -> 63` steps) |
| `neural` (5) | `deep_chain`, `xor_memory`, `attention_recall`, `continual_plasticity`, `transformer_induction` | Deep linear factorization (`2 -> 14` layers), selective 2-spot XOR GRU (`T=4 -> 20`), RMSNorm+Attention recall (`K=4 -> 32`, anisotropic keys), 3-layer ReLU MLP adapting across `2 -> 16` realizable ReLU teacher shifts, 2-layer Pre-Norm Causal Transformer (RMSNorm+MHA+SwiGLU) solving fixed-query induction (`K=2 -> 8`) |

## Precision, Schedule, HPO, Racing & Uncertainty

- **17 precision presets** (`lightbench precisions`): native `float64`/`float32`/`bfloat16`/`float16`; mixed-precision `amp_bf16`/`amp_fp16`; bit-level unbiased stochastic rounding `bf16_sr`/`fp16_sr`; simulated OCP FP8 and uniform INT8/INT4 quantizers (`grad_fp8_e4m3`, `grad_fp8_e5m2`, `grad_int8[_sr]`, `grad_int4[_sr]`, `weight_fp8_e4m3`, `weight_int8`, `weight_int4`).
- **7 LR schedule presets** (`lightbench schedules`): `constant`, `warmup_constant`, `cosine`, `cosine_zero`, `wsd` (5% warmup, 75% stable, 20% linear decay), `linear`, and `inv_sqrt`.
- **Built-in HPOs**: `zoom_sha` (default: warm-start + Sobol SHA + local zoom SHA, scaling budget with active hyperparameter dimension), `sha`, `hyperband`, `sobol`, `random`, `tpe`, `cmaes`, `gp`, `fixed`, and `transfer:<source>` (reuses hyperparameters tuned by `<source>` at matching/nearest difficulty).
- **Racing modes**: `rank` (prunes candidates whose deterministic `[lo, hi]` interval is strictly separated and below the leader), `best` (retains candidates competing for top-`k` with `--top-k`), `full` (bisects every cell to `--tol`).
- **Dual uncertainty**: `Eval [lo, hi]` tracks remaining bisection uncertainty; `95% CI [lo, hi]` tracks paired bootstrap task-sampling uncertainty. `format_table` reports both alongside probe count, `step_evals`, and wall time.
- **Active search spaces**: `OptimizerSpec.active_space()` inspects HeavyBall 4.0 `Route.when(ParamInfo(p))` so phantom dimensions (e.g. `1mbeta2` on pure-2D `Muon`, or preconditioner params on 1D vector tasks) are dropped automatically.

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

## Empirical Highlights (CPU, `tol=0.08`, `workers=12`)

- **Unified 23-task optimizer matrix (family-weighted, 625 probes, zero dead/saturated/low-var flags)**:

| Candidate | Score | Eval [lo, hi] | 95% CI [lo, hi] |
|---|---:|---|---|
| `hb:SOAP` | **74.9** | [72.2, 77.6] | [60.6, 88.0] |
| `hb:MARSAdamW` | **73.9** | [71.4, 76.5] | [62.0, 85.1] |
| `AdamW` | **68.2** | [65.3, 71.1] | [55.2, 80.4] |
| `hb:PSGDKron` | **60.8** | [58.0, 63.5] | [46.7, 73.6] |
| `SGDM` | **60.6** | [57.8, 63.5] | [47.3, 73.9] |
| `hb:Muon` | **56.6** | [53.7, 59.6] | [39.7, 73.1] |
| `SGD` | **44.6** | [41.8, 47.3] | [29.3, 59.8] |

  Family winners: `conditioning`=`hb:SOAP` (`91.7`), `geometry`=`hb:MARSAdamW` (`95.8`), `neural`=`hb:SOAP` (`86.2`, `hb:Muon` #2 at `75.6`; on `transformer_induction`, `hb:Muon` and `hb:SOAP` hit `[94, 100]` vs `AdamW` `[38, 44]` and `SGD` `[0, 6]`), `non_smooth`=`hb:SOAP` (`76.0`), `non_stationary`=`SGDM` (`75.0`), `stochastic`=`SGD` (`61.7`). Per-task spread ranges from `std=6.7` (`heavy_tail_noise`) to `std=40.1` (`layer_scale`), with `init_scale` and `transformer_induction` at `std=34.5`.

- **LR schedules (5 tasks, 400 probes)**: Decay schedules improve every optimizer over `constant` by `+7.5` to `+13.7` pts:
  - `AdamW`: `wsd` `55.6` > `linear`/`warmup_constant` `50.6` > `cosine` `49.4` > `constant` `41.9` (`warmup`/`wsd` lift `AdamW` on `transformer_induction` from `[38, 44]` to `[75, 81]`).
  - `hb:SOAP`: `linear` `63.1` > `cosine` `58.1` > `wsd` `51.9` > `constant` `50.6` > `warmup_constant` `43.1`.
  - `hb:Muon`: `cosine` `58.1` > `linear` `56.9` > `wsd` `54.4` > `constant` `45.6` > `warmup_constant` `40.6`.
  - `SGD`: `cosine`/`linear` `39.4` > `wsd` `36.9` > `constant` `31.9` > `warmup_constant` `28.1`.
  - Trade-off captured cleanly: decay boosts stochastic noise tasks (`heavy_tail_noise`: `[44, 50]` → `[88, 94]` for `hb:SOAP`), while hurting `continual_plasticity` (`[81, 88]` → `[12, 19]` on `cosine`).

- **HPO at equal budget (`budget=12`, 6 tasks, 336 probes)**: On `AdamW`, `cmaes` (`65.6`) == `zoom_sha` (`65.6`) > `hyperband` (`64.6`) > `tpe` (`62.5`) > `random` (`59.4`) > `sha` (`58.3`) > `sobol` (`57.3`). On `hb:SOAP`, `zoom_sha` (`75.0`) > `hyperband` (`74.0`) > `cmaes` (`72.9`) > `sha`/`tpe` (`69.8`) > `random` (`66.7`) > `sobol` (`64.6`). Doubling `hb:SOAP`'s default `zoom_sha` budget matched exactly (`71.9` vs `71.9`, `delta=+0.00`, `P=0.489`).

- **Precisions, quantizations & HeavyBall 4.0 state ECC**:
  - `precision_swamping`: `AdamW[float64]`/`[float32]`/`[amp_bf16]` (`100.0`) beat `AdamW[bfloat16]` (`71.9`, `+28.1`); `SGD[float32]`/`[amp_bf16]` (`59.4`) and `SGD[bf16_sr]` (`46.9`, `+37.5`) beat `SGD[bfloat16]` (`9.4`).
  - `transformer_induction`: `AdamW[amp_bf16]`/`[float32]`/`[grad_fp8_e4m3]`/`[grad_int4]` hold `[38, 44]` while `AdamW[weight_int8]` drops to `[25, 31]`.
  - HeavyBall 4.0 state storage/ECC (5 tasks): tuned `bf16+16` == `bf16+8` == `float32` (`76.9`) ≥ `bfloat16` (`74.4`); `TransferHPO` from `float32` matched `74.4` across `bf16+16`/`bf16+8`/`bfloat16` at 7.5–8× fewer `step_evals` (`13.3k–13.6k` vs `102.2k–109.8k`) with zero precision inversions.

- **Racing (10 tasks)**: `full`, `rank`, and `best` produced identical optimizer orderings; `rank` saved `6.7%` probes (`6.2%` evals) and `best` saved `20.1%` probes (`18.1%` evals).

## License

BSD 3-Clause License.
