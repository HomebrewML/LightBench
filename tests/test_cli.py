"""CLI smoke tests using Typer's CliRunner."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

import lightbench
from lightbench.cli import app

runner = CliRunner()


def test_cli_version() -> None:
    assert lightbench.__version__ == "1.0.0"
    res = runner.invoke(app, ["--version"])
    assert res.exit_code == 0, res.stdout
    assert lightbench.__version__ in res.stdout


def test_cli_tasks_and_precisions() -> None:
    res = runner.invoke(app, ["tasks", "--family", "conditioning"])
    assert res.exit_code == 0, res.stdout
    assert "ill_conditioned" in res.stdout
    assert "dense_quadratic" in res.stdout
    assert "rosenbrock" not in res.stdout

    pres = runner.invoke(app, ["precisions", "--markdown"])
    assert pres.exit_code == 0, pres.stdout
    assert "amp_bf16" in pres.stdout and "|" in pres.stdout
    assert "grad_fp8_e4m3" in pres.stdout

    scheds = runner.invoke(app, ["schedules", "--markdown"])
    assert scheds.exit_code == 0, scheds.stdout
    assert "cosine" in scheds.stdout and "|" in scheds.stdout
    assert "wsd" in scheds.stdout

    mods = runner.invoke(app, ["modifiers", "--markdown"])
    assert mods.exit_code == 0, mods.stdout
    assert "norm1" in mods.stdout and "|" in mods.stdout
    assert "agc" in mods.stdout
    assert "ema99" in mods.stdout
    assert "swa" in mods.stdout


def test_cli_run_and_report_multi_axis(tmp_path: Path) -> None:
    out = tmp_path / "bench.jsonl"
    res = runner.invoke(
        app,
        [
            "run",
            "--opt",
            "SGD",
            "--opt",
            "AdamW",
            "--hpo",
            "sobol",
            "--budget",
            "4",
            "--task",
            "ill_conditioned",
            "--precision",
            "float32",
            "--precision",
            "amp_bf16",
            "--tol",
            "0.3",
            "--steps-scale",
            "0.125",
            "--device",
            "cpu",
            "--output",
            str(out),
            "--matrix",
            "--quiet",
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert out.exists()
    assert "AdamW" in res.stdout

    rep = runner.invoke(app, ["report", str(out), "--precision", "amp_bf16", "--group-by", "family"])
    assert rep.exit_code == 0, rep.stdout
    assert "conditioning" in rep.stdout

    cmp = runner.invoke(
        app, ["report", str(out), "--precision", "fp32", "--compare", "AdamW[float32]/sobol,SGD[float32]/sobol"]
    )
    assert cmp.exit_code == 0, cmp.stdout
    assert "AdamW[float32]/sobol - SGD[float32]/sobol" in cmp.stdout

    out_mod = tmp_path / "bench_mod.jsonl"
    res_mod = runner.invoke(
        app,
        [
            "run",
            "--opt",
            "AdamW",
            "--hpo",
            "sobol",
            "--budget",
            "4",
            "--task",
            "ill_conditioned",
            "--clip",
            "norm1",
            "--ema",
            "ema99",
            "--tune-wd",
            "--no-confirm-stochastic",
            "--tol",
            "0.45",
            "--steps-scale",
            "0.125",
            "--device",
            "cpu",
            "--output",
            str(out_mod),
            "--quiet",
        ],
    )
    assert res_mod.exit_code == 0, res_mod.stdout
    assert "HP%" in res_mod.stdout
    rep_mod = runner.invoke(app, ["report", str(out_mod), "--clip", "norm1", "--ema", "ema99", "--group-by", "clip"])
    assert rep_mod.exit_code == 0, rep_mod.stdout
    assert "norm1" in rep_mod.stdout

    out_lr = tmp_path / "bench_lr.jsonl"
    res_lr = runner.invoke(
        app,
        [
            "run",
            "--opt",
            "SGDM",
            "--opt",
            "AdamW",
            "--hpo",
            "sobol",
            "--budget",
            "4",
            "--lr-only",
            "--task",
            "ill_conditioned",
            "--seeds",
            "2",
            "--tol",
            "0.45",
            "--steps-scale",
            "0.125",
            "--device",
            "cpu",
            "--output",
            str(out_lr),
            "--quiet",
        ],
    )
    assert res_lr.exit_code == 0, res_lr.stdout
    aud = runner.invoke(
        app,
        ["audit", str(out_lr), "--storage", "fp32", "--hpo", "sobol", "--agg", "pmean", "--p", "0.5", "--markdown"],
    )
    assert aud.exit_code == 0, aud.stdout
    assert "ill_conditioned" in aud.stdout and "Suite Summary" in aud.stdout

    rep_pm = runner.invoke(app, ["report", str(out_lr), "--agg", "pmean", "--p", "0.5"])
    assert rep_pm.exit_code == 0, rep_pm.stdout
    assert "AdamW" in rep_pm.stdout
