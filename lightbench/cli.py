"""Command-line interface for LightBench 2.0."""

from __future__ import annotations

from pathlib import Path

import typer

from lightbench.hpo import HPOConfig
from lightbench.runner import RunConfig
from lightbench.runner import run as run_benchmark
from lightbench.scoring import BenchmarkResult
from lightbench.task import suite as get_suite
from lightbench.types import dtype_name

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


@app.command()
def tasks(
    family: list[str] = typer.Option([], "--family", help="Filter to family name(s)."),
    tag: list[str] = typer.Option([], "--tag", help="Require tag(s)."),
    dtype: list[str] = typer.Option([], "--dtype", help="Require support for dtype(s)."),
    markdown: bool = typer.Option(False, "--markdown", help="Format output as Markdown."),
) -> None:
    """List available LightBench 2.0 capability tasks."""
    s = get_suite(
        families=family or None,
        tags=tag or None,
        dtypes=dtype or None,
    )
    headers = ["Family", "Task", "Steps", "Range (d=0 -> d=1)", "Dtypes", "Tags"]
    rows = []
    for t in s.tasks:
        m = t.meta
        d0, d1 = t.describe_difficulty(0.0), t.describe_difficulty(1.0)
        dts = ",".join(sorted(dtype_name(d) for d in m.supported_dtypes))
        rows.append([m.family, m.name, str(m.default_steps), f"{d0} -> {d1}", dts, ",".join(sorted(m.tags))])

    from lightbench.scoring import _format_markdown_or_text

    typer.echo(_format_markdown_or_text(headers, rows, markdown))


@app.command()
def run(
    opt: list[str] = typer.Option(..., "--opt", help="Optimizer name(s), e.g. SGD, SGDM, AdamW, SOAP."),
    dtype: list[str] = typer.Option(["float32"], "--dtype", help="Dtype(s), e.g. float32, bfloat16, float16, float64."),
    family: list[str] = typer.Option([], "--family", help="Restrict to task family/families."),
    tag: list[str] = typer.Option([], "--tag", help="Require task tag(s)."),
    task: list[str] = typer.Option([], "--task", help="Restrict to specific task name(s)."),
    mode: str = typer.Option("rank", "--mode", help="Racing mode: rank | best | full."),
    top_k: int = typer.Option(1, "--top-k", help="Keep top-k optimizers in --mode best."),
    tol: float = typer.Option(0.05, "--tol", help="Per-cell difficulty bracket width target."),
    max_eval_width: float = typer.Option(0.04, "--max-eval-width", help="Aggregate eval bracket width target."),
    weight_by: str = typer.Option("family", "--weight-by", help="Weighting: family | task."),
    agg: str = typer.Option("mean", "--agg", help="Aggregation: mean | pmean."),
    seeds: int = typer.Option(1, "--seeds", help="Number of random seeds per task."),
    step_scale: float = typer.Option(1.0, "--steps-scale", help="Multiply each task's default steps."),
    weight_decay: float = typer.Option(0.0, "--weight-decay", help="Weight decay passed to optimizers."),
    explore_configs: int = typer.Option(16, "--explore-configs", help="Global Sobol configs per probe."),
    warm_configs: int = typer.Option(6, "--warm-configs", help="Warm-start configs per probe."),
    zoom_configs: int = typer.Option(8, "--zoom-configs", help="Local zoom configs per probe."),
    max_probes: int | None = typer.Option(None, "--max-probes", help="Optional cap on new probes."),
    timeout: float | None = typer.Option(None, "--timeout", help="Optional wall-clock timeout in seconds."),
    device: str = typer.Option("auto", "--device", help="Device: auto | cpu | cuda."),
    output: Path | None = typer.Option(None, "--output", help="JSONL log/cache path."),
    matrix: bool = typer.Option(False, "--matrix", help="Print per-task matrix after summary."),
    markdown: bool = typer.Option(False, "--markdown", help="Format tables as Markdown."),
    quiet: bool = typer.Option(False, "--quiet", help="Suppress per-probe progress lines."),
) -> None:
    """Run LightBench 2.0 with global-efficiency racing and interval bisection."""
    s = get_suite(
        tasks=task or None,
        families=family or None,
        tags=tag or None,
        dtypes=dtype,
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
        seeds=seeds,
        step_scale=step_scale,
        weight_decay=weight_decay,
        max_probes=max_probes,
        timeout_seconds=timeout,
        hpo=HPOConfig(
            explore_configs=explore_configs,
            warm_configs=warm_configs,
            zoom_configs=zoom_configs,
        ),
        cache_path=output,
        verbose=not quiet,
    )
    res = run_benchmark(opt, s, dtypes=dtype, device=device, config=cfg)
    ratings = res.aggregate(group_by="none", weight_by=weight_by, agg=agg)
    typer.echo("\n" + res.format_table(ratings, markdown=markdown))
    if matrix:
        typer.echo("\n" + res.format_matrix(markdown=markdown))


@app.command()
def report(
    files: list[Path] = typer.Argument(..., help="One or more LightBench 2.0 JSONL files."),
    opt: list[str] = typer.Option([], "--opt", help="Filter to optimizer(s)."),
    dtype: list[str] = typer.Option([], "--dtype", help="Filter to dtype(s), e.g. bf16."),
    family: list[str] = typer.Option([], "--family", help="Filter to family/families."),
    tag: list[str] = typer.Option([], "--tag", help="Require tag(s)."),
    group_by: str = typer.Option("none", "--group-by", help="Group by: none | family | dtype | task."),
    weight_by: str = typer.Option("family", "--weight-by", help="Weighting: family | task."),
    agg: str = typer.Option("mean", "--agg", help="Aggregation: mean | pmean."),
    compare: str | None = typer.Option(None, "--compare", help="Pairwise comparison formatted as A,B."),
    matrix: bool = typer.Option(False, "--matrix", help="Print per-task matrix."),
    markdown: bool = typer.Option(False, "--markdown", help="Format tables as Markdown."),
) -> None:
    """Filter, group, aggregate, and compare saved LightBench 2.0 JSONL logs."""
    res = BenchmarkResult.load(*files).filter(
        optimizers=opt or None,
        dtypes=dtype or None,
        families=family or None,
        tags=tag or None,
    )
    if compare is not None:
        parts = [p.strip() for p in compare.split(",")]
        if len(parts) != 2:
            raise typer.BadParameter("--compare must be formatted as 'OPT_A,OPT_B'.")
        cmp = res.compare(parts[0], parts[1], weight_by=weight_by, agg=agg)
        typer.echo(
            f"{cmp.a} - {cmp.b}: delta={cmp.delta:+.2f} "
            f"eval=[{cmp.eval_lo:+.2f}, {cmp.eval_hi:+.2f}] "
            f"95%CI=[{cmp.ci_lo:+.2f}, {cmp.ci_hi:+.2f}] "
            f"P({cmp.a}>{cmp.b})={cmp.prob_a_beats_b:.3f} "
            f"deterministic={cmp.deterministic_winner}"
        )
        return

    ratings = res.aggregate(group_by=group_by, weight_by=weight_by, agg=agg)
    typer.echo(res.format_table(ratings, markdown=markdown))
    if matrix:
        typer.echo("\n" + res.format_matrix(markdown=markdown))
