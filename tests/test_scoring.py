"""Tests for isotonic bracket scoring, dual uncertainty, multi-axis slicing, ties, and JSONL I/O."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from lightbench.scoring import BenchmarkResult, cell_bracket
from lightbench.types import ProbeRecord


def _probe(
    candidate: str,
    task: str,
    family: str,
    precision: str,
    d: float,
    solved: bool,
    *,
    optimizer: str | None = None,
    hpo: str = "zoom_sha",
    storage: str = "float32",
    schedule: str = "constant",
    clip: str = "none",
    ema: str = "none",
    configs_tried: int = 4,
    configs_solved: int = 1,
    tags: tuple[str, ...] = ("convex",),
) -> ProbeRecord:
    return ProbeRecord(
        candidate=candidate,
        axes={
            "optimizer": optimizer or candidate,
            "hpo": hpo,
            "precision": precision,
            "storage": storage,
            "schedule": schedule,
            "clip": clip,
            "ema": ema,
        },
        task=task,
        family=family,
        tags=tags,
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
        step_evals=500,
        configs_tried=configs_tried,
        wall_seconds=0.1,
        hparams={"lr": 0.01},
        configs_solved=configs_solved if solved else 0,
    )


def test_cell_bracket_exact_and_mle_overlap() -> None:
    assert cell_bracket([]) == (0.0, math.inf, 0.0)
    assert cell_bracket([_probe("A", "t", "f", "float32", 0.0, False)]) == (0.0, 0.0, 0.0)
    assert cell_bracket([_probe("A", "t", "f", "float32", 1.0, True)]) == (1.0, math.inf, 1.0)
    assert cell_bracket([_probe("A", "t", "f", "float32", 1.0, True)], max_d=1.0) == (1.0, 1.0, 1.0)
    assert cell_bracket(
        [
            _probe("A", "t", "f", "float32", 0.25, True),
            _probe("A", "t", "f", "float32", 0.5, False),
        ]
    ) == (0.25, 0.5, 0.375)

    # Overlapping probes: honest [min_fail, max_pass] with MLE point minimizing misclassifications.
    lo, hi, pt = cell_bracket(
        [
            _probe("A", "t", "f", "float32", 0.1, True),
            _probe("A", "t", "f", "float32", 0.2, True),
            _probe("A", "t", "f", "float32", 0.3, False),
            _probe("A", "t", "f", "float32", 0.8, True),
            _probe("A", "t", "f", "float32", 0.9, False),
        ]
    )
    assert lo == pytest.approx(0.3)
    assert hi == pytest.approx(0.8)
    assert lo <= pt <= hi

    # Inversion with no failure above max pass keeps hi = inf.
    lo2, hi2, pt2 = cell_bracket(
        [
            _probe("A", "t", "f", "float32", 0.3, False),
            _probe("A", "t", "f", "float32", 0.8, True),
        ]
    )
    assert lo2 == pytest.approx(0.3)
    assert math.isinf(hi2)
    assert pt2 == pytest.approx(0.8)


def test_dual_uncertainty_weighting_and_geomean_properties() -> None:
    probes = [
        _probe("A", "t1", "f1", "float32", 0.0, False),
        _probe("A", "t2", "f1", "float32", 1.0, True),
        _probe("A", "t3", "f2", "float32", 1.0, True),
    ]
    meta = {
        "t1": {"family": "f1", "max_d": 1.0},
        "t2": {"family": "f1", "max_d": 1.0},
        "t3": {"family": "f2", "max_d": 1.0},
    }
    res = BenchmarkResult(probes, task_meta=meta)
    r_fam = res.aggregate(weight_by="family", agg="mean", n_boot=1000)[0]
    r_task = res.aggregate(weight_by="task", agg="mean", n_boot=1000)[0]

    assert r_fam.eval_lo == pytest.approx(r_fam.eval_hi)
    assert r_fam.score == pytest.approx(0.75)
    assert r_task.score == pytest.approx(2.0 / 3.0)
    assert r_fam.step_evals == 1500
    assert r_fam.stat_se > 0.0
    assert r_fam.ci_lo < r_fam.eval_lo or r_fam.ci_hi > r_fam.eval_hi

    # Default geomean is scale-faithful and outlier-resistant vs arithmetic mean.
    p_unif = [
        _probe("U", "t1", "f1", "float32", 1.5, True),
        _probe("U", "t2", "f2", "float32", 1.5, True),
    ]
    r_unif = BenchmarkResult(p_unif).aggregate(n_boot=0)[0]
    assert r_unif.score == pytest.approx(1.5)
    assert math.isinf(r_unif.eval_hi) and math.isinf(r_unif.ci_hi)

    p_out = [
        _probe("O", "t1", "f1", "float32", 4.0, True),
        _probe("O", "t2", "f2", "float32", 0.5, True),
        _probe("O", "t3", "f3", "float32", 0.5, True),
        _probe("O", "t4", "f4", "float32", 0.5, True),
    ]
    meta_out = {f"t{i}": {"family": f"f{i}", "max_d": 5.0} for i in range(1, 5)}
    res_out = BenchmarkResult(p_out, task_meta=meta_out)
    g_out = res_out.aggregate(agg="geomean", n_boot=0)[0].score
    m_out = res_out.aggregate(agg="mean", n_boot=0)[0].score
    p_out_s = res_out.aggregate(agg="pmean", p=0.5, n_boot=0)[0].score
    assert g_out < m_out
    assert p_out_s > 1.0  # unclipped pmean!

    # Compare with unbracketed candidate stays finite-NaN-free: [2.0, inf] - [0.0, 0.5] = [1.5, inf].
    p_cmp = [_probe("A", "t1", "f1", "float32", 2.0, True), _probe("B", "t1", "f1", "float32", 0.5, False)]
    cmp_inf = BenchmarkResult(p_cmp).compare("A", "B", n_boot=100)
    assert cmp_inf.eval_lo == pytest.approx(1.5) and math.isinf(cmp_inf.eval_hi)
    assert cmp_inf.deterministic_winner == "A"

    with pytest.raises(ValueError, match="p must be > 0"):
        res.aggregate(agg="pmean", p=0.0)


def test_compare_tie_symmetry() -> None:
    probes = [
        _probe("A", "t1", "f1", "float32", 1.0, True),
        _probe("B", "t1", "f1", "float32", 1.0, True),
        _probe("A", "t2", "f2", "float32", 0.0, False),
        _probe("B", "t2", "f2", "float32", 0.0, False),
    ]
    res = BenchmarkResult(probes)
    c_ab = res.compare("A", "B")
    c_ba = res.compare("B", "A")
    assert c_ab.prob_a_beats_b == pytest.approx(0.5)
    assert c_ab.prob_a_beats_b + c_ba.prob_a_beats_b == pytest.approx(1.0)
    assert res.compare("A", "A").prob_a_beats_b == pytest.approx(0.5)


def test_multi_axis_filter_group_compare_and_jsonl_roundtrip(tmp_path: Path) -> None:
    probes = [
        _probe("A[fp32]", "t1", "f1", "float32", 1.0, True, optimizer="A", hpo="tpe"),
        _probe("A[bf16]", "t1", "f1", "bfloat16", 0.0, False, optimizer="A", hpo="tpe"),
        _probe("B[fp32]", "t1", "f1", "float32", 0.0, False, optimizer="B", hpo="cmaes"),
        _probe("B[bf16]", "t1", "f1", "bfloat16", 1.0, True, optimizer="B", hpo="cmaes"),
    ]
    expected = [
        ("A[fp32]", "t1", 0),
        ("A[bf16]", "t1", 0),
        ("B[fp32]", "t1", 0),
        ("B[bf16]", "t1", 0),
        ("A[bf16]", "t_unprobed", 0),
    ]
    res = BenchmarkResult(
        probes,
        expected_cells=expected,
        task_meta={
            "t1": {"family": "f1", "tags": ["convex"], "max_d": 1.0},
            "t_unprobed": {"family": "f2", "tags": ["neural"], "max_d": 1.0},
        },
        statuses={"A[fp32]": "settled", "B[bf16]": "pruned_separated"},
    )

    path = tmp_path / "run.jsonl"
    res.save(path)
    header = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert header["__lightbench__"] == "2.2"
    loaded = BenchmarkResult.load(path)
    assert loaded.schema_version == "2.2"
    assert len(loaded.probes) == 4
    assert ("A[bf16]", "t_unprobed", 0) in loaded.expected_cells
    assert loaded.statuses["B[bf16]"] == "pruned_separated"

    bf16 = loaded.filter(dtypes=["bf16"])
    assert bf16.precisions == ("bfloat16",)
    assert len(bf16.probes) == 2
    assert any(c[1] == "t_unprobed" for c in bf16.expected_cells)

    cmp = loaded.filter(precisions=["fp32"]).compare("A[fp32]", "B[fp32]")
    assert cmp.deterministic_winner == "A[fp32]"
    assert cmp.delta == pytest.approx(1.0)

    # Legacy v2.1 JSONL without max_d keeps [0, 1] bracket closure.
    legacy_path = tmp_path / "legacy_v21.jsonl"
    legacy_header = {"__lightbench__": "2.1", "task_meta": {"t1": {"family": "f1", "tags": ["convex"]}}}
    legacy_path.write_text(
        json.dumps(legacy_header) + "\n" + json.dumps(_probe("A", "t1", "f1", "float32", 1.0, True).to_dict()) + "\n",
        encoding="utf-8",
    )
    legacy = BenchmarkResult.load(legacy_path)
    assert legacy.schema_version == "2.1"
    s0 = legacy.cell_summaries()[0]
    assert s0.lo == pytest.approx(1.0) and s0.hi == pytest.approx(1.0)

    by_hpo = loaded.aggregate(group_by="hpo", n_boot=0)
    assert {r.group for r in by_hpo} == {"tpe", "cmaes"}
    assert "tpe" in loaded.format_table(by_hpo, markdown=True)
    assert "t1" in loaded.format_matrix(markdown=True)


def test_merge_multiple_jsonl(tmp_path: Path) -> None:
    p1 = tmp_path / "a.jsonl"
    p2 = tmp_path / "b.jsonl"
    BenchmarkResult([_probe("A", "t1", "f1", "float32", 0.5, True)]).save(p1)
    BenchmarkResult([_probe("B", "t1", "f1", "float32", 0.5, False)]).save(p2)
    merged = BenchmarkResult.load(p1, p2)
    assert set(merged.candidates) == {"A", "B"}
    assert len(merged.probes) == 2


def test_schedule_axis_filter_group_and_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "sched.jsonl"
    res = BenchmarkResult(
        [
            _probe("AdamW@constant", "t1", "f1", "float32", 0.4, True, optimizer="AdamW", schedule="constant"),
            _probe("AdamW@cosine", "t1", "f1", "float32", 0.8, True, optimizer="AdamW", schedule="cosine"),
        ]
    )
    res.save(p)
    loaded = BenchmarkResult.load(p)
    assert loaded.schedules == ("constant", "cosine")
    assert loaded.filter(schedules=["cosine"]).candidates == ("AdamW@cosine",)
    by_sched = loaded.aggregate(group_by="schedule", n_boot=0)
    assert {r.group for r in by_sched} == {"constant", "cosine"}


def test_clip_ema_axes_hp_solve_rate_and_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "mods.jsonl"
    res = BenchmarkResult(
        [
            _probe(
                "AdamW[clip:none,ema:none]",
                "t1",
                "f1",
                "float32",
                0.3,
                True,
                clip="none",
                ema="none",
                configs_tried=4,
                configs_solved=1,
            ),
            _probe(
                "AdamW[clip:norm1,ema:ema99]",
                "t1",
                "f1",
                "float32",
                0.8,
                True,
                clip="norm1",
                ema="ema99",
                configs_tried=4,
                configs_solved=2,
            ),
        ]
    )
    res.save(p)
    loaded = BenchmarkResult.load(p)
    assert loaded.clips == ("none", "norm1")
    assert loaded.emas == ("ema99", "none")
    assert loaded.filter(clips=["norm1"]).candidates == ("AdamW[clip:norm1,ema:ema99]",)
    assert loaded.filter(emas=["ema99"]).candidates == ("AdamW[clip:norm1,ema:ema99]",)
    by_clip = loaded.aggregate(group_by="clip", n_boot=0)
    assert {r.group for r in by_clip} == {"none", "norm1"}
    rating_norm1 = next(r for r in by_clip if r.group == "norm1")
    assert rating_norm1.hp_solve_rate == pytest.approx(0.5)
    assert "HP%" in loaded.format_table(by_clip)


def test_benchmark_audit_reliability_redundancy_and_flags() -> None:
    def _p_seed(cand: str, task: str, fam: str, seed: int, d: float, solved: bool) -> ProbeRecord:
        base = _probe(cand, task, fam, "float32", d, solved)
        return ProbeRecord(**{**base.to_dict(), "seed": seed, "tags": tuple(base.tags)})

    probes: list[ProbeRecord] = []
    # t_good: strong reliable separation across 4 candidates & 2 seeds (A=100, B=75, C=25, D=0).
    for s in (0, 1):
        probes.extend(
            [
                _p_seed("A", "t_good", "f1", s, 1.0, True),
                _p_seed("B", "t_good", "f1", s, 0.75, True),
                _p_seed("B", "t_good", "f1", s, 0.75, False),
                _p_seed("C", "t_good", "f1", s, 0.25, True),
                _p_seed("C", "t_good", "f1", s, 0.25, False),
                _p_seed("D", "t_good", "f1", s, 0.0, False),
            ]
        )
        # t_dup: identical ranking to t_good -> triggers redundant_pairs!
        probes.extend(
            [
                _p_seed("A", "t_dup", "f1", s, 1.0, True),
                _p_seed("B", "t_dup", "f1", s, 0.75, True),
                _p_seed("B", "t_dup", "f1", s, 0.75, False),
                _p_seed("C", "t_dup", "f1", s, 0.25, True),
                _p_seed("C", "t_dup", "f1", s, 0.25, False),
                _p_seed("D", "t_dup", "f1", s, 0.0, False),
            ]
        )
        # t_sat: everyone solves 1.0 -> SATURATED + LOW_VAR.
        for c in ("A", "B", "C", "D"):
            probes.append(_p_seed(c, "t_sat", "f2", s, 1.0, True))
        # t_ceil: 2/4 = 50% hit max_d -> triggers tightened CEILING_HEAVY (>= 40%).
        probes.extend(
            [
                _p_seed("A", "t_ceil", "f2", s, 1.0, True),
                _p_seed("B", "t_ceil", "f2", s, 1.0, True),
                _p_seed("C", "t_ceil", "f2", s, 0.5, True),
                _p_seed("C", "t_ceil", "f2", s, 0.5, False),
                _p_seed("D", "t_ceil", "f2", s, 0.0, False),
            ]
        )

    # t_noisy: flipped rankings between seed 0 and seed 1 -> LOW_ICC.
    probes.extend(
        [
            _p_seed("A", "t_noisy", "f2", 0, 1.0, True),
            _p_seed("A", "t_noisy", "f2", 1, 0.0, False),
            _p_seed("B", "t_noisy", "f2", 0, 0.0, False),
            _p_seed("B", "t_noisy", "f2", 1, 1.0, True),
            _p_seed("C", "t_noisy", "f2", 0, 1.0, True),
            _p_seed("C", "t_noisy", "f2", 1, 0.0, False),
            _p_seed("D", "t_noisy", "f2", 0, 0.0, False),
            _p_seed("D", "t_noisy", "f2", 1, 1.0, True),
        ]
    )

    meta = {
        "t_good": {"family": "f1", "max_d": 1.0},
        "t_dup": {"family": "f1", "max_d": 1.0},
        "t_sat": {"family": "f2", "max_d": 1.0},
        "t_ceil": {"family": "f2", "max_d": 1.0},
        "t_noisy": {"family": "f2", "max_d": 1.0},
    }
    res = BenchmarkResult(probes, task_meta=meta)
    aud = res.audit(redundancy_threshold=0.90)
    by_task = {t.task: t for t in aud.tasks}
    assert by_task["t_good"].icc is not None and by_task["t_good"].icc > 0.95
    assert by_task["t_good"].flags == ()
    assert "SATURATED" in by_task["t_sat"].flags
    assert "LOW_VAR" in by_task["t_sat"].flags
    assert "CEILING_HEAVY" in by_task["t_ceil"].flags
    assert "LOW_ICC" in by_task["t_noisy"].flags
    assert any({a, b} == {"t_good", "t_dup"} and r > 0.99 for a, b, r in aud.redundant_pairs)
    assert aud.effective_rank > 0.0
    assert aud.single_seed_rho is not None
    txt = aud.format_report(markdown=True)
    assert "Suite Summary" in txt and "t_good" in txt and "LOW_ICC" in txt and "Cap%" in txt
