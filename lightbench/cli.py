"""Command-line interface for LightBench 3.1."""

from __future__ import annotations

from pathlib import Path

import typer

from lightbench import __version__
from lightbench.hpo import HPOConfig
from lightbench.modifiers import available_clips, available_emas, resolve_clip, resolve_ema
from lightbench.precision import available_precisions, resolve_precision
from lightbench.runner import RunConfig
from lightbench.runner import run as run_benchmark
from lightbench.schedule import available_schedules, resolve_schedule
from lightbench.scoring import BenchmarkResult, _format_markdown_or_text
from lightbench.task import suite as get_suite
from lightbench.types import dtype_name

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"lightbench {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the LightBench version and exit.",
    ),
) -> None:
    """LightBench 3.1 CLI."""


@app.command()
def tasks(
    family: list[str] = typer.Option([], "--family", help="Filter to family name(s)."),
    tag: list[str] = typer.Option([], "--tag", help="Require tag(s)."),
    dtype: list[str] = typer.Option([], "--dtype", help="Require support for dtype(s)."),
    markdown: bool = typer.Option(False, "--markdown", help="Format output as Markdown."),
) -> None:
    """List available LightBench 3.1 capability tasks."""
    s = get_suite(
        families=family or None,
        tags=tag or None,
        dtypes=dtype or None,
    )
    headers = ["Family", "Task", "Steps", "Range (d=0 -> d=1; max_d)", "Dtypes", "Tags"]
    rows = []
    for t in s.tasks:
        m = t.meta
        d0, d1 = t.describe_difficulty(0.0), t.describe_difficulty(1.0)
        dts = ",".join(sorted(dtype_name(d) for d in m.supported_dtypes))
        rows.append(
            [m.family, m.name, str(m.default_steps), f"{d0} -> {d1} (max_d={m.max_d:g})", dts, ",".join(sorted(m.tags))]
        )
    typer.echo(_format_markdown_or_text(headers, rows, markdown))


@app.command()
def precisions(
    markdown: bool = typer.Option(False, "--markdown", help="Format output as Markdown."),
) -> None:
    """List built-in precision, mixed-precision, stochastic-rounding, and quantization presets."""
    headers = ["Preset", "Param Dtype", "Compute Dtype", "Param Quant", "Grad Quant", "Post-Step Quant"]
    rows = []
    for name in available_precisions():
        p = resolve_precision(name)
        rows.append(
            [
                p.name,
                dtype_name(p.param_dtype),
                dtype_name(p.compute_dtype),
                "yes" if p.param_quant else "-",
                "yes" if p.grad_quant else "-",
                "yes" if p.post_step_quant else "-",
            ]
        )
    typer.echo(_format_markdown_or_text(headers, rows, markdown))


@app.command()
def schedules(
    markdown: bool = typer.Option(False, "--markdown", help="Format output as Markdown."),
) -> None:
    """List built-in learning-rate schedule presets."""
    headers = ["Preset", "Warmup", "mult@0%", "mult@50%", "mult@100%"]
    rows = []
    ref_steps = 100
    for name in available_schedules():
        s = resolve_schedule(name)
        rows.append(
            [
                s.name,
                f"{s.warmup_frac * 100:.0f}%",
                f"{s.fn(0, ref_steps):.3f}",
                f"{s.fn(ref_steps // 2, ref_steps):.3f}",
                f"{s.fn(ref_steps - 1, ref_steps):.3f}",
            ]
        )
    typer.echo(_format_markdown_or_text(headers, rows, markdown))


@app.command()
def modifiers(
    markdown: bool = typer.Option(False, "--markdown", help="Format output as Markdown."),
) -> None:
    """List built-in gradient clipping and weight-averaging (EMA/SWA) presets."""
    headers = ["Axis", "Preset", "Description"]
    rows = []
    for name in available_clips():
        c = resolve_clip(name)
        rows.append(["clip", c.name, c.description])
    for name in available_emas():
        e = resolve_ema(name)
        rows.append(["ema", e.name, e.description])
    typer.echo(_format_markdown_or_text(headers, rows, markdown))


@app.command()
def run(
    opt: list[str] = typer.Option(..., "--opt", help="Optimizer name(s), e.g. SGD, AdamW, hb:SOAP, hb:Muon."),
    hpo: list[str] = typer.Option(
        ["zoom_sha"],
        "--hpo",
        help="HPO preset(s): zoom_sha, sha, hyperband, sobol, random, tpe, cmaes, gp, transfer:<name>.",
    ),
    precision: list[str] = typer.Option(
        [], "--precision", help="Precision/quantization preset(s), e.g. float32, amp_bf16, bf16_sr, grad_fp8_e4m3."
    ),
    dtype: list[str] = typer.Option(
        [], "--dtype", help="Alias for --precision (e.g. float32, bfloat16, float16, float64)."
    ),
    storage: list[str] = typer.Option(
        ["float32"],
        "--storage",
        help="HeavyBall 4.0 optimizer-state storage: float32, bfloat16, float16, bfloat16+8, bfloat16+16.",
    ),
    schedule: list[str] = typer.Option(
        ["constant"],
        "--schedule",
        help="LR schedule preset(s): constant, warmup_constant, cosine, cosine_zero, wsd, linear, inv_sqrt.",
    ),
    clip: list[str] = typer.Option(
        ["none"],
        "--clip",
        help="Gradient clipping preset(s): none, norm0.5, norm1, norm5, agc, value1.",
    ),
    ema: list[str] = typer.Option(
        ["none"],
        "--ema",
        help="Weight averaging preset(s): none, ema99, ema995, swa.",
    ),
    budget: float | None = typer.Option(None, "--budget", help="Optional fixed HPO budget in full-run equivalents."),
    family: list[str] = typer.Option([], "--family", help="Restrict to task family/families."),
    tag: list[str] = typer.Option([], "--tag", help="Require task tag(s)."),
    task: list[str] = typer.Option([], "--task", help="Restrict to specific task name(s)."),
    mode: str = typer.Option("rank", "--mode", help="Racing mode: rank | best | full."),
    top_k: int = typer.Option(1, "--top-k", help="Keep top-k candidates in --mode best."),
    tol: float = typer.Option(0.05, "--tol", help="Per-cell difficulty bracket width target."),
    max_eval_width: float = typer.Option(0.04, "--max-eval-width", help="Aggregate eval bracket width target."),
    weight_by: str = typer.Option("family", "--weight-by", help="Weighting: family | task."),
    agg: str = typer.Option("geomean", "--agg", help="Aggregation: geomean | mean | pmean."),
    p: float = typer.Option(0.5, "--p", help="Power exponent when --agg pmean."),
    seeds: int = typer.Option(1, "--seeds", help="Number of random seeds per task."),
    step_scale: float = typer.Option(1.0, "--steps-scale", help="Multiply each task's default steps."),
    weight_decay: float = typer.Option(0.0, "--weight-decay", help="Weight decay passed to optimizers."),
    tune_wd: bool = typer.Option(False, "--tune-wd", help="Include weight_decay in optimizer HPO search space."),
    lr_only: bool = typer.Option(
        False,
        "--lr-only",
        help="Tune only learning rate (keeping each optimizer's default betas/preconditioner params).",
    ),
    confirm_stochastic: bool = typer.Option(
        True,
        "--confirm-stochastic/--no-confirm-stochastic",
        help="Re-run passing stochastic configs on an unseen confirmation seed.",
    ),
    max_trial_seconds: float | None = typer.Option(
        None, "--max-trial-seconds", help="Optional per-probe wall-time budget in seconds."
    ),
    workers: int = typer.Option(1, "--workers", help="Parallel worker processes (CPU or multi-GPU CUDA)."),
    explore_configs: int | None = typer.Option(
        None, "--explore-configs", help="Override zoom_sha Sobol explore configs."
    ),
    warm_configs: int = typer.Option(6, "--warm-configs", help="Warm-start configs per probe."),
    zoom_configs: int | None = typer.Option(None, "--zoom-configs", help="Override zoom_sha local zoom configs."),
    max_probes: int | None = typer.Option(None, "--max-probes", help="Optional cap on new probes."),
    timeout: float | None = typer.Option(None, "--timeout", help="Optional wall-clock timeout in seconds."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cpu | cuda."),
    output: Path | None = typer.Option(None, "--output", help="JSONL log/cache path."),
    matrix: bool = typer.Option(False, "--matrix", help="Print per-task matrix after summary."),
    markdown: bool = typer.Option(False, "--markdown", help="Format tables as Markdown."),
    quiet: bool = typer.Option(False, "--quiet", help="Suppress per-probe progress lines."),
) -> None:
    """Run LightBench 3.1 across optimizers, HPO algorithms, precisions, and storage modes."""
    eff_precisions = precision or dtype or ["float32"]
    req_dtypes = set()
    for prec in eff_precisions:
        req_dtypes.update(resolve_precision(prec).required_dtypes())

    s = get_suite(
        tasks=task or None,
        families=family or None,
        tags=tag or None,
        dtypes=req_dtypes,
    )
    if len(s) == 0:
        raise typer.BadParameter("No tasks matched the requested filters.")

    cfg = RunConfig(
        mode=mode,
        top_k=top_k,
        tol=tol,
        max_eval_width=max_eval_width,
        weight_by=weight_by,
        agg=agg,
        p=p,
        seeds=seeds,
        step_scale=step_scale,
        weight_decay=weight_decay,
        tune_weight_decay=tune_wd,
        lr_only=lr_only,
        confirm_stochastic=confirm_stochastic,
        max_trial_seconds=max_trial_seconds,
        workers=workers,
        max_probes=max_probes,
        timeout_seconds=timeout,
        hpo=HPOConfig(
            explore_configs=explore_configs,
            warm_configs=warm_configs,
            zoom_configs=zoom_configs,
            budget=budget,
        ),
        cache_path=output,
        verbose=not quiet,
    )
    res = run_benchmark(
        opt,
        s,
        hpos=hpo,
        precisions=eff_precisions,
        storages=storage,
        schedules=schedule,
        clips=clip,
        emas=ema,
        device=device,
        config=cfg,
    )
    ratings = res.aggregate(group_by="none", weight_by=weight_by, agg=agg, p=p)
    typer.echo("\n" + res.format_table(ratings, markdown=markdown))
    if matrix:
        typer.echo("\n" + res.format_matrix(markdown=markdown))


@app.command()
def report(
    files: list[Path] = typer.Argument(..., help="One or more LightBench 3.1 JSONL files."),
    candidate: list[str] = typer.Option([], "--candidate", help="Filter to candidate label(s)."),
    opt: list[str] = typer.Option([], "--opt", help="Filter to optimizer name(s)."),
    hpo: list[str] = typer.Option([], "--hpo", help="Filter to HPO name(s)."),
    precision: list[str] = typer.Option([], "--precision", help="Filter to precision preset(s)."),
    dtype: list[str] = typer.Option([], "--dtype", help="Alias for --precision."),
    storage: list[str] = typer.Option([], "--storage", help="Filter to storage mode(s)."),
    schedule: list[str] = typer.Option([], "--schedule", help="Filter to LR schedule preset(s)."),
    clip: list[str] = typer.Option([], "--clip", help="Filter to gradient clipping preset(s)."),
    ema: list[str] = typer.Option([], "--ema", help="Filter to weight-averaging preset(s)."),
    family: list[str] = typer.Option([], "--family", help="Filter to family/families."),
    tag: list[str] = typer.Option([], "--tag", help="Require tag(s)."),
    group_by: str = typer.Option(
        "none",
        "--group-by",
        help="Group by: none | family | task | optimizer | hpo | precision | storage | schedule | clip | ema.",
    ),
    weight_by: str = typer.Option("family", "--weight-by", help="Weighting: family | task."),
    agg: str = typer.Option("geomean", "--agg", help="Aggregation: geomean | mean | pmean."),
    p: float = typer.Option(0.5, "--p", help="Power exponent when --agg pmean."),
    compare: str | None = typer.Option(None, "--compare", help="Pairwise comparison formatted as A,B."),
    matrix: bool = typer.Option(False, "--matrix", help="Print per-task matrix."),
    markdown: bool = typer.Option(False, "--markdown", help="Format tables as Markdown."),
) -> None:
    """Filter, group, aggregate, and compare saved LightBench JSONL logs."""
    eff_prec = precision or dtype or None
    res = BenchmarkResult.load(*files).filter(
        candidates=candidate or None,
        optimizers=opt or None,
        hpos=hpo or None,
        precisions=eff_prec,
        storages=storage or None,
        schedules=schedule or None,
        clips=clip or None,
        emas=ema or None,
        families=family or None,
        tags=tag or None,
    )
    if compare is not None:
        parts = [p.strip() for p in compare.split(",")]
        if len(parts) != 2:
            raise typer.BadParameter("--compare must be formatted as 'CAND_A,CAND_B'.")
        cmp = res.compare(parts[0], parts[1], weight_by=weight_by, agg=agg, p=p)
        typer.echo(
            f"{cmp.a} - {cmp.b}: delta={cmp.delta:+.2f} "
            f"eval=[{cmp.eval_lo:+.2f}, {cmp.eval_hi:+.2f}] "
            f"95%CI=[{cmp.ci_lo:+.2f}, {cmp.ci_hi:+.2f}] "
            f"P({cmp.a}>{cmp.b})={cmp.prob_a_beats_b:.3f} "
            f"deterministic={cmp.deterministic_winner}"
        )
        return

    ratings = res.aggregate(group_by=group_by, weight_by=weight_by, agg=agg, p=p)
    typer.echo(res.format_table(ratings, markdown=markdown))
    if matrix:
        typer.echo("\n" + res.format_matrix(markdown=markdown))


@app.command()
def audit(
    files: list[Path] = typer.Argument(..., help="One or more LightBench 3.1 JSONL files."),
    candidate: list[str] = typer.Option([], "--candidate", help="Filter to candidate label(s)."),
    opt: list[str] = typer.Option([], "--opt", help="Filter to optimizer name(s)."),
    hpo: list[str] = typer.Option([], "--hpo", help="Filter to HPO name(s)."),
    precision: list[str] = typer.Option([], "--precision", help="Filter to precision preset(s)."),
    dtype: list[str] = typer.Option([], "--dtype", help="Alias for --precision."),
    storage: list[str] = typer.Option([], "--storage", help="Filter to storage mode(s)."),
    schedule: list[str] = typer.Option([], "--schedule", help="Filter to LR schedule preset(s)."),
    clip: list[str] = typer.Option([], "--clip", help="Filter to gradient clipping preset(s)."),
    ema: list[str] = typer.Option([], "--ema", help="Filter to weight-averaging preset(s)."),
    family: list[str] = typer.Option([], "--family", help="Filter to family/families."),
    tag: list[str] = typer.Option([], "--tag", help="Require tag(s)."),
    redundancy_threshold: float = typer.Option(
        0.90, "--redundancy-threshold", help="Absolute Spearman |rho| threshold for flagging redundant task pairs."
    ),
    agg: str = typer.Option(
        "geomean", "--agg", help="Aggregation for single-seed rank stability: geomean | mean | pmean."
    ),
    p: float = typer.Option(0.5, "--p", help="Power exponent when --agg pmean."),
    markdown: bool = typer.Option(False, "--markdown", help="Format audit table as Markdown."),
) -> None:
    """Audit benchmark reliability (ICC, SNR), saturation, redundancy, and effective rank."""
    eff_prec = precision or dtype or None
    res = BenchmarkResult.load(*files).filter(
        candidates=candidate or None,
        optimizers=opt or None,
        hpos=hpo or None,
        precisions=eff_prec,
        storages=storage or None,
        schedules=schedule or None,
        clips=clip or None,
        emas=ema or None,
        families=family or None,
        tags=tag or None,
    )
    report_obj = res.audit(redundancy_threshold=redundancy_threshold, agg=agg, p=p)
    typer.echo(report_obj.format_report(markdown=markdown))
