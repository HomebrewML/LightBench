"""CLI smoke tests using Typer's CliRunner."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from lightbench.cli import app

runner = CliRunner()


def test_cli_tasks() -> None:
    res = runner.invoke(app, ["tasks", "--family", "conditioning"])
    assert res.exit_code == 0
    assert "ill_conditioned" in res.stdout
    assert "rotated_quadratic" in res.stdout
    assert "rosenbrock" not in res.stdout


def test_cli_run_and_report(tmp_path: Path) -> None:
    out = tmp_path / "bench.jsonl"
    res = runner.invoke(
        app,
        [
            "run",
            "--opt",
            "SGD",
            "--opt",
            "AdamW",
            "--task",
            "ill_conditioned",
            "--dtype",
            "float32",
            "--dtype",
            "bfloat16",
            "--tol",
            "0.25",
            "--explore-configs",
            "6",
            "--warm-configs",
            "2",
            "--zoom-configs",
            "2",
            "--steps-scale",
            "0.25",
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

    rep = runner.invoke(app, ["report", str(out), "--dtype", "bf16", "--group-by", "family"])
    assert rep.exit_code == 0, rep.stdout
    assert "conditioning" in rep.stdout

    cmp = runner.invoke(app, ["report", str(out), "--dtype", "fp32", "--compare", "AdamW,SGD"])
    assert cmp.exit_code == 0, cmp.stdout
    assert "AdamW - SGD" in cmp.stdout
