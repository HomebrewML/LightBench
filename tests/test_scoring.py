"""Tests for uncertainty-aware bracket scoring, bootstrap CIs, filtering, grouping, and JSONL I/O."""

from __future__ import annotations

from pathlib import Path

import pytest

from lightbench.scoring import BenchmarkResult, cell_bracket
from lightbench.types import ProbeRecord


def _probe(
    opt: str, task: str, family: str, dtype: str, d: float, solved: bool, tags: tuple[str, ...] = ("convex",)
) -> ProbeRecord:
    return ProbeRecord(
        optimizer=opt,
        task=task,
        family=family,
        tags=tags,
        dtype=dtype,
        seed=0,
        difficulty=d,
        difficulty_desc=f"d={d:.2f}",
        solved=solved,
        progress=1.0 if solved else 0.3,
        best_metric=0.005 if solved else float("inf"),
        init_metric=1.0,
        target_metric=0.01,
        steps_used=100,
        steps_budget=200,
        wall_seconds=0.1,
        hparams={"lr": 0.01},
    )


def test_cell_bracket_exact_and_overlap() -> None:
    assert cell_bracket([]) == (0.0, 1.0)
    assert cell_bracket([_probe("A", "t", "f", "float32", 0.0, False)]) == (0.0, 0.0)
    assert cell_bracket([_probe("A", "t", "f", "float32", 1.0, True)]) == (1.0, 1.0)
    assert cell_bracket(
        [
            _probe("A", "t", "f", "float32", 0.25, True),
            _probe("A", "t", "f", "float32", 0.5, False),
        ]
    ) == (0.25, 0.5)
    # Overlap widens honestly rather than crashing.
    assert cell_bracket(
        [
            _probe("A", "t", "f", "float32", 0.6, True),
            _probe("A", "t", "f", "float32", 0.4, False),
        ]
    ) == (0.4, 0.6)


def test_dual_uncertainty_and_weighting() -> None:
    # Exact task brackets (eval_lo == eval_hi), yet non-zero cross-task bootstrap CI.
    probes = [
        _probe("A", "t1", "f1", "float32", 0.0, False),
        _probe("A", "t2", "f1", "float32", 1.0, True),
        _probe("A", "t3", "f2", "float32", 1.0, True),
    ]
    res = BenchmarkResult(probes)
    r_fam = res.aggregate(weight_by="family", n_boot=1000)[0]
    r_task = res.aggregate(weight_by="task", n_boot=1000)[0]

    assert r_fam.eval_lo == pytest.approx(r_fam.eval_hi)
    # Family f1 avg = 50, f2 avg = 100 -> macro family mean = 75.
    assert r_fam.score == pytest.approx(75.0)
    # Task mean = (0 + 100 + 100)/3 = 66.67.
    assert r_task.score == pytest.approx(200.0 / 3.0)
    assert r_fam.stat_se > 0.0
    assert r_fam.ci_lo < r_fam.eval_lo or r_fam.ci_hi > r_fam.eval_hi

    # Identical scores across all tasks -> zero bootstrap variance.
    same = [
        _probe("B", "t1", "f1", "float32", 1.0, True),
        _probe("B", "t2", "f2", "float32", 1.0, True),
    ]
    r_same = BenchmarkResult(same).aggregate(n_boot=500)[0]
    assert r_same.stat_se == pytest.approx(0.0)
    assert r_same.ci_lo == pytest.approx(100.0)
    assert r_same.ci_hi == pytest.approx(100.0)


def test_pmean_favors_generalist() -> None:
    # Specialist: 100, 0 -> mean=50, pmean(0.5)=25
    # Generalist: 50, 50 -> mean=50, pmean(0.5)=50
    probes = [
        _probe("spec", "t1", "f1", "float32", 1.0, True),
        _probe("spec", "t2", "f2", "float32", 0.0, False),
        _probe("gen", "t1", "f1", "float32", 0.5, True),
        _probe("gen", "t1", "f1", "float32", 0.5, False),
        _probe("gen", "t2", "f2", "float32", 0.5, True),
        _probe("gen", "t2", "f2", "float32", 0.5, False),
    ]
    res = BenchmarkResult(probes)
    ratings = {r.optimizer: r.score for r in res.aggregate(agg="pmean", p=0.5, n_boot=0)}
    assert ratings["gen"] > ratings["spec"]


def test_filter_group_compare_and_jsonl_roundtrip(tmp_path: Path) -> None:
    probes = [
        _probe("A", "t1", "f1", "float32", 1.0, True),
        _probe("A", "t1", "f1", "bfloat16", 0.0, False),
        _probe("B", "t1", "f1", "float32", 0.0, False),
        _probe("B", "t1", "f1", "bfloat16", 1.0, True),
    ]
    expected = [
        ("A", "t1", "float32", 0),
        ("A", "t1", "bfloat16", 0),
        ("B", "t1", "float32", 0),
        ("B", "t1", "bfloat16", 0),
        ("A", "t_unprobed", "bfloat16", 0),
    ]
    res = BenchmarkResult(
        probes,
        expected_cells=expected,
        task_meta={"t1": {"family": "f1", "tags": ["convex"]}, "t_unprobed": {"family": "f2", "tags": ["neural"]}},
    )

    path = tmp_path / "run.jsonl"
    res.save(path)
    loaded = BenchmarkResult.load(path)
    assert len(loaded.probes) == 4
    assert ("A", "t_unprobed", "bfloat16", 0) in loaded.expected_cells

    # Filtering by bf16 alias keeps both probes and expected unprobed cell.
    bf16 = loaded.filter(dtypes=["bf16"])
    assert bf16.dtypes == ("bfloat16",)
    assert len(bf16.probes) == 2
    assert any(c[1] == "t_unprobed" for c in bf16.expected_cells)

    # Comparing on fp32: A beats B deterministically.
    cmp = loaded.filter(dtypes=["fp32"]).compare("A", "B")
    assert cmp.deterministic_winner == "A"
    assert cmp.delta == pytest.approx(100.0)

    # Grouping by dtype produces separate rows for float32 and bfloat16.
    by_dt = loaded.aggregate(group_by="dtype", n_boot=0)
    assert {r.group for r in by_dt} == {"float32", "bfloat16"}
    # Table and matrix render cleanly.
    assert "float32" in loaded.format_table(by_dt, markdown=True)
    assert "t1" in loaded.format_matrix(markdown=True)


def test_merge_multiple_jsonl(tmp_path: Path) -> None:
    p1 = tmp_path / "a.jsonl"
    p2 = tmp_path / "b.jsonl"
    BenchmarkResult([_probe("A", "t1", "f1", "float32", 0.5, True)]).save(p1)
    BenchmarkResult([_probe("B", "t1", "f1", "float32", 0.5, False)]).save(p2)
    merged = BenchmarkResult.load(p1, p2)
    assert set(merged.optimizers) == {"A", "B"}
    assert len(merged.probes) == 2
