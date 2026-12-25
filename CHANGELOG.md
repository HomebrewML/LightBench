# Changelog

All notable changes to LightBench are documented in this file.

## [3.1.0] - 2026-12-25

### Fixed
- **Same-template confirmation & `BatchSizeScaling` step bug (`lightbench/hpo.py`)**: `confirm_stochastic` now re-runs passing configs on the **same problem template** with an unseen `data_seed + 100_003` (instead of constructing a second random model initialization), passes `_raw_steps` so `BatchSizeScaling.effective_steps()` is applied once instead of squared (`181 -> 32`), carries remaining `max_trial_seconds` into confirmation, and scopes `confirm_attempts` per `_execute_eager` phase.
- **Closure-based stateful batching (`lightbench/tasks/non_stationary.py`)**: moved `last_step` from `state.shared` into per-replica `state.tensors["last_step"]` in both `MovingTarget` and `StaleGradients`, restoring exact batched-vs-solo parity for `LBFGS` (`moving_target` `LBFGS`: `0.000 -> 0.484`).
- **Optimizer `.train()` mode restoration (`lightbench/hpo.py`)**: `_evaluate()` now restores `.train()` via `try`/`finally` for **both** `opt_single` and every optimizer in `opts_list` (fixing `hb:SFAdamW` staying stuck in `.eval()` mode after the first check).
- **Cross-replica quantization isolation & `NaN`/`Inf` safety (`lightbench/hpo.py`, `lightbench/precision.py`)**: `_prepare_forward_params()` now quantizes `param_quant` per replica along dim 0 (preventing divergent siblings from poisoning global `absmax` scales), and `uniform_quantize()` masks non-finite elements identically to `fp8_quantize()` on both per-tensor and blockwise paths.
- **`OptunaHPO` startup trials & log-scale divergence handling (`lightbench/hpo.py`)**: `TPESampler` and `GPSampler` now use `n_startup_trials = max(2, min(10, n_trials // 3))` instead of starving `budget=12` runs, and diverged trials report bounded log-scale values instead of `1e30` (`gp` rises from `#6` `0.474` to **`#1` `0.601`**).
- **`storage` alias filtering, cache fingerprinting, CLI parity, and OSI `LICENSE`**: `BenchmarkResult.filter()` now normalizes `storage` via `normalize_storage()` (fixing `storages=["bf16+8"]`); schema `"3.1"` headers store and validate `run_fingerprint`; `cli.py` adds `--markdown` to `precisions`/`schedules`/`modifiers` and full filter + `--p` flags to `audit`; `optim.py` removes unused imports and misleading error text; `LICENSE` now contains the verbatim SPDX BSD 3-Clause text.

### Changed
- **5 task calibrations & `XorMemory` op fusion**:
  - `noisy_quadratic`: coupled block-rotated stiff-noisy / flat-clean `16×16` quadratic (`ICC`: `0.49 -> 0.98`, `SNR`: `1.1 -> 6.1`).
  - `gradient_spikes`: exact-1-random-row-per-step stratified spikes (`ICC`: `0.44 -> 0.77`).
  - `sharp_constraint`: recalibrated `λ`/`κ` range (`Mean`: `0.15 -> 0.51`, `ICC = 0.76`).
  - `layer_scale`: four all-2D mixed-shape matrix layers with growing rotated within-layer curvature (`κ_in=1e1..1e4`), breaking `ill_conditioned <-> layer_scale` (`+0.922 -> < 0.80`).
  - `precision_swamping`: rotated `8×8` matrix quartic flat-basin shifted to `bf16`-exact `w*∈[8,12]`, breaking `dense_quadratic <-> precision_swamping` (`+0.912 -> < 0.80`).
  - `xor_memory`: hoisted bias addition out of the recurrence loop and fused `r`/`z` sigmoid (`2.1×` faster in the full audit).

### Verified
- `272 passed, 1 skipped` locally (`torch 2.16.0+cpu`), `ruff check` and `ruff format --check` clean.
- `273 passed, 0 failed, 0 skipped` live on `2× RTX 4090` (`torch 2.16.0+cu132`, CUDA `13.2`, unmodified PyPI `heavyball 4.0.0`, `optuna 5.1.0`, `scipy 1.18.1`, `numpy 2.5.5`, zero shims).
- **21,801 native v3.1.0 probes** (`7,578` core `18×25×3` + `14,223` across all 23 sub-tracks): **`25/25` tasks `OK` (`Flagged tasks: NONE`)**, `Cap% = 0%`, `mean_Inv = 0.00%`, `mean_ICC = 0.864`, `effective_rank = 5.83/18` (`PC1 = 32.8%`), `single_seed_rho = 0.9821`.

## [3.0.0] - 2026-12-25

### Breaking Changes
- **Latest runtime & ecosystem baseline**: `requires-python = ">=3.12"`, `torch>=2.16,<3.0`, `numpy>=2.3.4`, `typer>=0.20`, `heavyball>=4.0` (PyPI `4.0.0`), `optuna>=5.0`, `cmaes>=0.13`, `scipy>=1.15` (required by `optuna.samplers.GPSampler`), `pytest>=9.0`, `ruff>=0.17`, `build>=1.5`, `twine>=6.0`.
- **PyPI HeavyBall 4.0.0 alignment**: updated `lightbench.optim` to match PyPI `heavyball 4.0.0` (`heavyball.Optimizer` base class renamed `is_heavyball`, `storage_dtype` supporting `"float32"`, `"bfloat16"`, `"float16"`, `"bfloat16+8"`, `"bfloat16+16"` instead of legacy `ecc=`, composable `caution=True`/`mars=True` prefixes, 3-tuple `betas` for `AdEMAMix`, `SFAdamW`, and dynamic `route`/`hyper` active-space introspection; `SFAdamW` search bound `1mbeta1 <= 0.999` prevents invalid `betas[0] == 0` on `.eval()`).
- **Zero-origin shortcuts eliminated across all 17 non-neural optimum tasks**: shifted optima to random-sign `bfloat16`/`float16`/`float32`/`float64`-exact nonzero coordinates (`±[0.5, 2.0]`, scaled by layer radius on `init_scale`), eliminating symmetric `weight_int4` zero-snapping and `--tune-wd` zero-shrinkage artifacts.
- **Replaced redundant `sylvester_quadratic` with `dense_quadratic`**: `16×16` matrix quadratic with a full non-separable rotated `256×256` Hessian (`kronecker_quadratic <-> dense_quadratic` Spearman `ρ = +0.3607`, down from `+0.962`).
- **Removed legacy compat cruft**: dropped v2.0/v2.1 JSONL back-compat parsing and `BatchedTemplate` alias; single clean JSONL schema `"3.0"` with full runtime `env` provenance (`lightbench`, `python`, `torch`, `cuda`, `numpy`, `heavyball`, `optuna`, `scipy`, `device`).

### Changed
- **Scoped eager execution**: removed global `os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")` mutation from `lightbench/__init__.py`; `TrialEvaluator._execute` now scopes `with torch.compiler.set_stance("force_eager"):` cleanly per trial (verified faster than `torch.compile` on both CPU and RTX 3090 CUDA, cold and warm).
- **Native PyTorch ops**: `fp8_quantize(..., stochastic=False)` uses native `torch.float8_e4m3fn` / `torch.float8_e5m2` with finite-masked absmax scaling (fixing non-finite scale poisoning); neural `_rmsnorm` uses `F.rms_norm`; `TransformerInduction` and `ZipfTransformer` use `F.scaled_dot_product_attention(..., is_causal=True)`.
- **Exact Student-`t` sampling**: `HeavyTailNoise` uses deterministic Marsaglia–Tsang Gamma/Chi-squared sampling with the task's CPU `torch.Generator` instead of integer-df linear interpolation.
- **`OptimizerSpec.build()`** now merges `fixed_kwargs` cleanly so direct `.build()` calls honor `storage`, `caution`, `mars`, and `LBFGS` options.
- **CI & packaging**: upgraded GitHub Actions to `actions/checkout@v7`, `actions/setup-python@v7`, Python `3.12`/`3.13`, plus a `test-extras` job testing real PyPI `heavyball 4.0.0` + `optuna 5.1.0` + `scipy 1.18.1`; hardened `build.sh` with `set -euo pipefail` and `twine check`; bumped CUDA HeavyBall test to `steps=64` so `hb:PSGDKron` exercises its step-49 preconditioner refresh.

### Verified
- `267 passed, 1 skipped` locally (`torch 2.16.0+cpu`, zero `TORCHDYNAMO_DISABLE` env var, `10.83s`).
- `268 passed, 0 failed, 0 skipped` live on `2× RTX 3090` (`torch 2.16.0+cu132`, CUDA `13.2`, unmodified PyPI `heavyball 4.0.0`, `optuna 5.1.0`, `scipy 1.18.1`, `numpy 2.5.5`, zero shims).
- **21,346 total native v3.0.0 probes** (`7,462` core `18×25×3` + `13,884` across all 23 sub-tracks including all 8 HPOs, all 17 precisions, all 7 schedules, all 6 clips, all 4 EMAs, all 5 HeavyBall `storage_dtype` ECC modes, shifted `--tune-wd`, confirmation, invariance, racing, and CPU + RTX 3090 CUDA wall-time).

## [2.2.0] - 2026-12-24
- Unbounded raw continuous difficulty scale `d ∈ [0, ∞)`, `TaskMeta.max_d`, shifted geometric mean default aggregator `agg="geomean"`, powers-of-2 exponential bracketing, relative stopping, 2-tier priority queue, PEP 561 `py.typed`, `lightbench --version`, and initial 25-task audit.

## [2.1.0] - 2026-12-23
- Self-auditing (`lightbench audit`), 2-bracket crossover-safe `ZoomedSHAHPO` v2, and `--lr-only`.

## [2.0.0] - 2026-12-22
- Rebuilt LightBench around four composable primitives (`Task`, `Candidate`, `Runner`, `BenchmarkResult`).
