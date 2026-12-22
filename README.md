# LightBench 2.0

A minimal, principled, and fast capability benchmark suite for PyTorch optimizers.

Instead of dozens of ad-hoc pass/fail scripts across coarse `trivial..nightmare` buckets, LightBench 2.0 models every task as a **continuous capability curve** over difficulty `d ∈ [0, 1]` (score `0..100`), evaluated with:

- **Batched multi-fidelity HPO** — a single optimizer instance steps all candidate configs simultaneously across stacked parameter replicas using Successive Halving, warm-starting from neighboring difficulties, and exiting immediately on solve or divergence.
- **Global-efficiency racing** — an adaptive scheduler bisects the exact `[lo, hi]` difficulty bracket of the highest information-gain-per-second cell, stopping dominated optimizers as soon as their deterministic evaluation interval falls below a competitor (no wasted probes on SGD when its interval is `[10, 30]` and another optimizer is `[50, 100]`).
- **Dual uncertainty** — every rating separates *evaluation uncertainty* (`Eval [lo, hi]`, shrinking to `0` as bisection converges) from *task-sampling uncertainty* (`95% CI [lo, hi]`, computed via paired/weighted bootstrap across tasks).
- **Dtype- & metadata-aware filtering/grouping** — every run logs structured JSONL records tagged with `dtype`, `family`, and `tags` so you can filter (e.g., `bfloat16` only) and group (`family`, `dtype`, `task`) after the fact without re-running.

## Installation

```bash
pip install -e .
# optional: HeavyBall optimizer support
pip install -e ".[heavyball]"
# development tools
pip install -e ".[dev]"
```

Core dependencies: `torch`, `numpy`, `typer`. Zero external dataset downloads. Works identically on CPU and CUDA across `float64`, `float32`, `bfloat16`, and `float16`.

## CLI Quick Start

```bash
# Inspect all 24 tasks, difficulty ranges, dtypes, and tags
lightbench tasks

# Race optimizers with global interval bisection & dominance pruning
lightbench run --opt SGD --opt SGDM --opt AdamW --dtype float32 --dtype bfloat16 --output results.jsonl --matrix

# Slice and aggregate saved logs (e.g., bf16 only, grouped by family)
lightbench report results.jsonl --dtype bf16 --group-by family

# Paired task-level comparison
lightbench report results.jsonl --dtype fp32 --compare AdamW,SGDM
```

## Python API

```python
import lightbench

tasks = lightbench.suite(families=["conditioning", "geometry"], dtypes=["bfloat16"])
result = lightbench.run(
    ["SGD", "SGDM", "AdamW"],
    tasks=tasks,
    dtypes=("float32", "bfloat16"),
    config=lightbench.RunConfig(mode="rank", tol=0.05, cache_path="run.jsonl"),
)

# Filter to bf16 and group by family
bf16_ratings = result.filter(dtypes=["bf16"]).aggregate(group_by="family")
print(result.format_table(bf16_ratings, markdown=True))

# Paired comparison
cmp = result.filter(dtypes=["float32"]).compare("AdamW", "SGDM")
print(cmp)
```

## Task Families (24 Tasks)

| Family | Tasks | What It Measures |
|---|---|---|
| `conditioning` | `ill_conditioned`, `rotated_quadratic`, `layer_scale`, `init_scale`, `cauchy_scale`, `precision_swamping` | Diagonal & Kronecker-coupled curvature, multi-layer scale mismatch, vanishing gradients, `bf16`/`fp16` swamping (`--tag precision`) |
| `geometry` | `rosenbrock`, `spiral`, `plateau`, `saddle`, `rastrigin` | Curved valleys, exponentially flat plateaus, strict saddles, multimodal barriers |
| `stochastic` | `gaussian_noise`, `heavy_tail_noise`, `gradient_spikes`, `correlated_noise` | Gaussian, Cauchy heavy-tailed, rare multiplicative spike, and AR(1) temporally correlated noise |
| `non_smooth` | `sharp_constraint`, `sparse_updates`, `quantized_grad` | Exact penalty kinks, Bernoulli-sparse gradients, 12-bit to 2-bit uniformly quantized gradients |
| `non_stationary` | `moving_target`, `stale_gradients` | Sinusoidal target tracking, exact ring-buffer delayed gradients |
| `neural` | `deep_chain`, `xor_memory`, `modular_generalization`, `continual_plasticity` | Deep linear matrix chains, selective 2-spot XOR GRU, mod-47 generalization, continual teacher shifts |

## Racing Modes

- `rank` (default): prunes any optimizer whose deterministic `[lo, hi]` interval is strictly disjoint from all others and strictly below the current leader's lower bound; refines the leader until settled.
- `best`: keeps refining until the top-`k` optimizers are separated from the rest (prunes any optimizer with `hi < L_k`).
- `full`: bisects every `(optimizer, task, dtype)` cell to `--tol`.

## Custom Optimizers

Pass any `torch.optim` class/name, HeavyBall optimizer name (with optional `cautious-` / `mars-` prefix), `"module.path:Class"` string, custom callable, or explicit `OptimizerSpec` — search-space dimensions are inferred strictly from the optimizer's signature.

## License

BSD 3-Clause License.
