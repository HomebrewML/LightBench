# Changelog

All notable changes to LightBench are documented in this file.

## [2.2.0] - 2026-12-24

### Added
- Unbounded raw continuous difficulty scale `d ∈ [0, ∞)` across all 25 tasks (removing the `100×` percentage multiplier and `min(1.0, ...)` clamp).
- Per-task physical safety guard `TaskMeta.max_d` serialized in JSONL metadata.
- Shifted geometric mean default aggregator `agg="geomean"` = `exp(Σ w_i ln(1 + d_i)) - 1` (preserving IIA, exact interval propagation, bounded slope at `d = 0`, and `O(ln d)` outlier resistance), alongside `mean` and unclipped `pmean`.
- Powers-of-2 exponential bracketing (`0.5 -> 1 -> 2 -> 4 -> ...`), relative bisection stopping `(hi - lo) <= tol * max(1.0, lo)`, and 2-tier priority dispatch (unbracketed cells before bounded ones).
- `lightbench.__version__`, `lightbench --version` / `-V`, `--p` on `run`/`report`, `--agg` on `audit`, PEP 561 `lightbench/py.typed`, and `LICENSE`.
- Graceful `solved=False` short-circuit in HPO for non-finite `init_metric`/`init_params` (e.g., `float16` overflow at extreme `d > 1`).

### Changed
- Recalibrated `d = 0 -> 1` ranges and asymptotic `d > 1` scaling across all 25 tasks, including rotated 16D `Rosenbrock` (`b = 10^(0.5 + 2.5d)`, `max_d=2.5`), coupled-anisotropy bounded-`λ` `SharpConstraint` (`max_d=4.0`), `max_d=1.5` bounds on `XorMemory`/`AttentionRecall`/`TransformerInduction`, and tuned `NoisyQuadratic` / `HeavyTailNoise` slopes.
- Guarded `settled_width` with `cfg.mode != "full"` in `Runner._update_statuses` so `mode="full"` never stops cells early on aggregate width.
- Updated `audit.py` for raw `d`, `Cap%` vs `0.95 * max_d`, tightened `CEILING_HEAVY >= 0.40`, `DEAD < 0.15`, `LOW_VAR < 0.05`, and `single_seed_rho` under `agg`.
- Bumped JSONL cache schema to `2.2` while preserving read compatibility with `2.0`/`2.1` logs (older caches are ignored on resume).
- Updated GitHub Actions CI to test Python 3.10 and 3.12 on `master` and `v2-rebuild`, run `ruff`, `pytest`, `python -m build`, `twine check`, and wheel smoke install.

### Verified
- `18 × 25 × 3` full-space evaluation (`7,476` probes): `25 / 25` tasks `OK`, `0` flagged, `Cap% = 0%`, `mean_Inv = 0.00%`, `mean_ICC = 0.844`, `mean_SNR = 4.10`, `single_seed_rho = 0.9780`.
- Complete native v2.2 adjacent-axis tracks and methodological ablations (1D `--lr-only`, untuned defaults, 7-HPO comparison, precision/quantization/ECC, LR schedules, clipping, EMA/SWA, weight decay, stochastic confirmation, step/HPO invariance, racing, wall-time budget).

## [2.1.0] - 2026-12-23

### Added
- Self-auditing (`lightbench audit` / `BenchmarkResult.audit()`) with `ICC`, `SeedSD`, `SNR`, saturation, monotonicity inversions, task redundancy, and effective rank.
- 2-bracket crossover-safe `ZoomedSHAHPO` v2.
- `--lr-only` drop-in evaluation mode preserving native optimizer defaults.

## [2.0.0] - 2026-12-22

### Added
- Rebuilt LightBench from scratch around four composable primitives: `Task`, `Candidate`, `Runner`, and `BenchmarkResult`.
- 25 batched multi-dtype (`float64`/`float32`/`bfloat16`/`float16`) tasks across 6 families (`conditioning`, `geometry`, `neural`, `non_smooth`, `non_stationary`, `stochastic`).
- First-class axes for HPOs, 17 precision/quantization presets, 7 LR schedules, gradient clipping (`ClipSpec`), weight averaging (`EMASpec`), HeavyBall 4.0 state storage/ECC with `TransferHPO`, and held-out stochastic confirmation.
- Global-efficiency interval racing (`rank`, `best`, `full`), paired bootstrap CIs, basin-width tracking (`HP%`), and CPU/multi-GPU `spawn` worker pools.
