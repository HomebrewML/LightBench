"""Uncertainty-aware bracket scoring, multi-axis filtering/grouping, bootstrap CIs, and JSONL I/O."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lightbench.types import (
    CellKey,
    CellSummary,
    PairwiseComparison,
    ProbeRecord,
    Rating,
    make_meta_filter,
    normalize_precision_alias,
)


def _mle_step_point(passes: Sequence[float], fails: Sequence[float], lo: float, hi: float) -> float:
    """Compute the 1D MLE step threshold in ``[lo, hi]`` minimizing pass/fail misclassifications."""
    xs = sorted(set([lo, hi, *(d for d in passes if lo <= d <= hi), *(d for d in fails if lo <= d <= hi)]))
    cands: list[float] = [lo, hi]
    for a, b in zip(xs, xs[1:]):
        cands.append(0.5 * (a + b))
    best_err = None
    good: list[float] = []
    for t in cands:
        err = sum(1 for d in passes if d > t) + sum(1 for d in fails if d <= t)
        if best_err is None or err < best_err:
            best_err = err
            good = [t]
        elif err == best_err:
            good.append(t)
    return float(0.5 * (min(good) + max(good)))


def cell_bracket(probes: Sequence[ProbeRecord]) -> tuple[float, float, float]:
    """Return ``(lo, hi, point)`` difficulty bracket in ``[0, 1]`` for one cell's probes.

    When probes overlap (a pass at higher difficulty than a fail), the bracket widens honestly to
    ``[min_fail, max_pass]`` and ``point`` is the 1D MLE step threshold inside that interval.
    """
    if not probes:
        return (0.0, 1.0, 0.5)
    passes = [p.difficulty for p in probes if p.solved]
    fails = [p.difficulty for p in probes if not p.solved]
    lo = max(passes) if passes else 0.0
    hi = min(fails) if fails else 1.0
    if lo > hi:
        lo, hi = hi, lo
        point = _mle_step_point(passes, fails, lo, hi)
        return (lo, hi, point)
    return (lo, hi, 0.5 * (lo + hi))


def _normalize_weights(items: Sequence[tuple[str, str]], weight_by: str) -> np.ndarray:
    """Compute non-negative weights summing to 1 over ``(task, family)`` items."""
    n = len(items)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if weight_by == "task":
        return np.full(n, 1.0 / n, dtype=np.float64)
    if weight_by == "family":
        counts: dict[str, int] = defaultdict(int)
        for _task, fam in items:
            counts[fam] += 1
        n_fam = len(counts)
        return np.array([1.0 / (n_fam * counts[fam]) for _task, fam in items], dtype=np.float64)
    raise ValueError(f"Unknown weight_by='{weight_by}'. Expected 'family' or 'task'.")


def _validate_agg(agg: str, p: float) -> None:
    if agg not in ("mean", "pmean"):
        raise ValueError(f"Unknown agg='{agg}'. Expected 'mean' or 'pmean'.")
    if agg == "pmean" and p <= 0.0:
        raise ValueError(f"pmean exponent p must be > 0, got {p}")


def _agg_values(vals: np.ndarray, weights: np.ndarray, agg: str, p: float = 0.5) -> np.ndarray:
    _validate_agg(agg, p)
    if vals.shape[-1] == 0:
        return np.zeros(vals.shape[:-1], dtype=np.float64)
    if agg == "mean":
        return vals @ weights
    safe = np.clip(vals, 0.0, 1.0)
    return np.power(np.power(safe, p) @ weights, 1.0 / p)


def _boot_agg(vals: np.ndarray, idx: np.ndarray, agg: str, p: float = 0.5) -> np.ndarray:
    _validate_agg(agg, p)
    sample = vals[idx]
    if agg == "mean":
        return np.mean(sample, axis=1) * 100.0
    return np.power(np.mean(np.power(np.clip(sample, 0.0, 1.0), p), axis=1), 1.0 / p) * 100.0


def _fmt_steps(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _format_markdown_or_text(headers: Sequence[str], rows: Sequence[Sequence[str]], markdown: bool) -> str:
    if not rows:
        return "(no data)"
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    if markdown:
        lines = [
            "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |",
            "| " + " | ".join("-" * w for w in widths) + " |",
        ]
        for r in rows:
            lines.append("| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |")
        return "\n".join(lines)
    sep = "  "
    lines = [sep.join(h.ljust(w) for h, w in zip(headers, widths))]
    lines.append(sep.join("-" * w for w in widths))
    for r in rows:
        lines.append(sep.join(c.ljust(w) for c, w in zip(r, widths)))
    return "\n".join(lines)


def _norm_axis_key(key: str) -> str:
    if key == "dtype":
        return "precision"
    if key == "schedules":
        return "schedule"
    if key == "clips":
        return "clip"
    if key == "emas":
        return "ema"
    return key


class BenchmarkResult:
    """Immutable-style container holding probe logs, candidate axes, and expected cell universe."""

    def __init__(
        self,
        probes: Sequence[ProbeRecord] = (),
        expected_cells: Sequence[CellKey] = (),
        task_meta: dict[str, dict[str, Any]] | None = None,
        statuses: dict[str, str] | None = None,
        candidate_axes: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.probes: list[ProbeRecord] = list(probes)
        seen_cells = set(expected_cells)
        self.candidate_axes: dict[str, dict[str, str]] = {k: dict(v) for k, v in (candidate_axes or {}).items()}
        for p in self.probes:
            seen_cells.add((p.candidate, p.task, p.seed))
            if p.candidate not in self.candidate_axes:
                self.candidate_axes[p.candidate] = dict(p.axes)
        self.expected_cells: tuple[CellKey, ...] = tuple(sorted(seen_cells))
        for cand, _task, _seed in self.expected_cells:
            self.candidate_axes.setdefault(cand, {"optimizer": cand})

        self.task_meta: dict[str, dict[str, Any]] = dict(task_meta or {})
        for p in self.probes:
            if p.task not in self.task_meta:
                self.task_meta[p.task] = {
                    "name": p.task,
                    "family": p.family,
                    "tags": list(p.tags),
                }
        self.statuses: dict[str, str] = dict(statuses or {})

    @property
    def candidates(self) -> tuple[str, ...]:
        return tuple(sorted({c[0] for c in self.expected_cells}))

    @property
    def optimizers(self) -> tuple[str, ...]:
        return tuple(sorted({self.candidate_axes.get(c, {}).get("optimizer", c) for c in self.candidates}))

    @property
    def precisions(self) -> tuple[str, ...]:
        return tuple(sorted({self.candidate_axes.get(c, {}).get("precision", "float32") for c in self.candidates}))

    @property
    def dtypes(self) -> tuple[str, ...]:
        return self.precisions

    @property
    def hpos(self) -> tuple[str, ...]:
        return tuple(sorted({self.candidate_axes.get(c, {}).get("hpo", "unknown") for c in self.candidates}))

    @property
    def storages(self) -> tuple[str, ...]:
        return tuple(sorted({self.candidate_axes.get(c, {}).get("storage", "float32") for c in self.candidates}))

    @property
    def schedules(self) -> tuple[str, ...]:
        return tuple(sorted({self.candidate_axes.get(c, {}).get("schedule", "constant") for c in self.candidates}))

    @property
    def clips(self) -> tuple[str, ...]:
        return tuple(sorted({self.candidate_axes.get(c, {}).get("clip", "none") for c in self.candidates}))

    @property
    def emas(self) -> tuple[str, ...]:
        return tuple(sorted({self.candidate_axes.get(c, {}).get("ema", "none") for c in self.candidates}))

    @property
    def families(self) -> tuple[str, ...]:
        fams = {self.task_meta.get(c[1], {}).get("family", "") for c in self.expected_cells}
        return tuple(sorted(f for f in fams if f))

    def _meta_for(self, task_name: str) -> tuple[str, tuple[str, ...]]:
        info = self.task_meta.get(task_name, {})
        fam = str(info.get("family", "unknown"))
        tags = tuple(str(t) for t in info.get("tags", ()))
        return fam, tags

    def filter(
        self,
        *,
        candidates: Iterable[str] | None = None,
        optimizers: Iterable[str] | None = None,
        hpos: Iterable[str] | None = None,
        precisions: Iterable[str | torch.dtype] | None = None,
        dtypes: Iterable[str | torch.dtype] | None = None,
        storages: Iterable[str] | None = None,
        schedules: Iterable[str] | None = None,
        clips: Iterable[str] | None = None,
        emas: Iterable[str] | None = None,
        axes: dict[str, Iterable[str]] | None = None,
        tasks: Iterable[str] | None = None,
        families: Iterable[str] | None = None,
        exclude_families: Iterable[str] | None = None,
        tags: Iterable[str] | None = None,
        exclude_tags: Iterable[str] | None = None,
        predicate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> BenchmarkResult:
        """Filter BOTH probes and expected cells consistently across tasks and candidate axes."""
        want_cands = set(candidates) if candidates is not None else None
        want_axes: dict[str, set[str]] = {}
        if optimizers is not None:
            want_axes["optimizer"] = set(optimizers)
        if hpos is not None:
            want_axes["hpo"] = set(hpos)
        raw_precs = precisions if precisions is not None else dtypes
        if raw_precs is not None:
            want_axes["precision"] = {normalize_precision_alias(p) for p in raw_precs}
        if storages is not None:
            want_axes["storage"] = {normalize_precision_alias(s) for s in storages}
        if schedules is not None:
            want_axes["schedule"] = {str(s).strip().lower() for s in schedules}
        if clips is not None:
            want_axes["clip"] = {str(c).strip().lower() for c in clips}
        if emas is not None:
            want_axes["ema"] = {str(e).strip().lower() for e in emas}
        if axes is not None:
            for k, vals in axes.items():
                nk = _norm_axis_key(k)
                want_axes[nk] = {normalize_precision_alias(v) if nk == "precision" else str(v) for v in vals}

        match = make_meta_filter(
            tasks=tasks,
            families=families,
            exclude_families=exclude_families,
            tags=tags,
            exclude_tags=exclude_tags,
        )

        def _keep(cand: str, task: str, cand_axes: dict[str, str]) -> bool:
            if want_cands is not None and cand not in want_cands:
                return False
            for ak, allowed in want_axes.items():
                default_val = "none" if ak in ("clip", "ema") else ""
                val = cand_axes.get(ak, default_val)
                if ak in ("precision", "storage"):
                    val = normalize_precision_alias(val) if val else ""
                if val not in allowed:
                    return False
            fam, ttags = self._meta_for(task)
            if not match(task, fam, ttags):
                return False
            if predicate is not None:
                info = dict(self.task_meta.get(task, {"name": task, "family": fam, "tags": list(ttags)}))
                info["candidate"] = cand
                info["axes"] = dict(cand_axes)
                info.update(cand_axes)
                if not predicate(info):
                    return False
            return True

        kept_cells = [c for c in self.expected_cells if _keep(c[0], c[1], self.candidate_axes.get(c[0], {}))]
        kept_probes = [p for p in self.probes if _keep(p.candidate, p.task, p.axes)]
        kept_cands = {c[0] for c in kept_cells}
        kept_axes = {k: v for k, v in self.candidate_axes.items() if k in kept_cands}
        kept_statuses = {k: v for k, v in self.statuses.items() if k in kept_cands}
        return BenchmarkResult(kept_probes, kept_cells, self.task_meta, kept_statuses, kept_axes)

    def _grouped_probes(self) -> dict[CellKey, list[ProbeRecord]]:
        grouped: dict[CellKey, list[ProbeRecord]] = defaultdict(list)
        for p in self.probes:
            grouped[(p.candidate, p.task, p.seed)].append(p)
        return grouped

    def cell_summaries(self) -> list[CellSummary]:
        """Aggregate per-seed brackets into ``(candidate, task)`` summaries on ``0..100`` scale."""
        by_seed = self._grouped_probes()
        by_ct: dict[tuple[str, str], list[CellKey]] = defaultdict(list)
        for key in self.expected_cells:
            by_ct[(key[0], key[1])].append(key)

        summaries: list[CellSummary] = []
        for (cand, task), keys in sorted(by_ct.items()):
            fam, tags = self._meta_for(task)
            axes = dict(self.candidate_axes.get(cand, {"optimizer": cand}))
            los, his, pts = [], [], []
            probes_all: list[ProbeRecord] = []
            for key in keys:
                plist = by_seed.get(key, [])
                lo, hi, pt = cell_bracket(plist)
                los.append(lo)
                his.append(hi)
                pts.append(pt)
                probes_all.extend(plist)
            lo_m = float(np.mean(los)) * 100.0
            hi_m = float(np.mean(his)) * 100.0
            pt_m = float(np.mean(pts)) * 100.0
            best_p = max(
                (p for p in probes_all if p.solved),
                key=lambda p: p.difficulty,
                default=max(probes_all, key=lambda p: p.progress, default=None),
            )
            summaries.append(
                CellSummary(
                    candidate=cand,
                    axes=axes,
                    task=task,
                    family=fam,
                    tags=tags,
                    lo=lo_m,
                    hi=hi_m,
                    score=pt_m,
                    probes=len(probes_all),
                    step_evals=sum(p.step_evals for p in probes_all),
                    wall_seconds=sum(p.wall_seconds for p in probes_all),
                    best_hparams=dict(best_p.hparams) if best_p is not None else {},
                    difficulty_desc=best_p.difficulty_desc if best_p is not None else "",
                    configs_tried=sum(p.configs_tried for p in probes_all),
                    configs_solved=sum(p.configs_solved for p in probes_all),
                )
            )
        return summaries

    def eval_brackets(
        self,
        *,
        weight_by: str = "family",
        agg: str = "mean",
        p: float = 0.5,
    ) -> dict[str, tuple[float, float, float]]:
        """Fast deterministic ``(eval_lo, mid, eval_hi)`` on ``0..100`` scale per candidate."""
        summaries = self.cell_summaries()
        by_cand: dict[str, list[CellSummary]] = defaultdict(list)
        for s in summaries:
            by_cand[s.candidate].append(s)

        out: dict[str, tuple[float, float, float]] = {}
        for cand, slist in sorted(by_cand.items()):
            items = [(s.task, s.family) for s in slist]
            w = _normalize_weights(items, weight_by)
            los = np.array([s.lo / 100.0 for s in slist], dtype=np.float64)
            his = np.array([s.hi / 100.0 for s in slist], dtype=np.float64)
            pts = np.array([s.score / 100.0 for s in slist], dtype=np.float64)
            l_val = float(_agg_values(los, w, agg, p)) * 100.0
            m_val = float(_agg_values(pts, w, agg, p)) * 100.0
            h_val = float(_agg_values(his, w, agg, p)) * 100.0
            out[cand] = (l_val, m_val, h_val)
        return out

    def aggregate(
        self,
        *,
        group_by: str = "none",
        weight_by: str = "family",
        agg: str = "mean",
        p: float = 0.5,
        ci_level: float = 0.95,
        n_boot: int = 2000,
    ) -> list[Rating]:
        """Compute deterministic evaluation brackets plus cross-task bootstrap CIs."""
        _validate_agg(agg, p)
        summaries = self.cell_summaries()
        if not summaries:
            return []

        gb = _norm_axis_key(group_by)
        groups: dict[tuple[str, str], list[CellSummary]] = defaultdict(list)
        for s in summaries:
            if gb == "none":
                g = "all"
            elif gb == "family":
                g = s.family
            elif gb == "task":
                g = s.task
            elif gb in s.axes:
                g = s.axes[gb]
            elif gb in ("clip", "ema"):
                g = "none"
            else:
                raise ValueError(
                    f"Unknown group_by='{group_by}'. Expected 'none', 'family', 'task', or an axis key "
                    f"({sorted(s.axes)})."
                )
            groups[(s.candidate, g)].append(s)

        alpha = 1.0 - ci_level
        rng = np.random.default_rng(0)
        ratings: list[Rating] = []

        for (cand, grp), slist in sorted(groups.items()):
            items = [(s.task, s.family) for s in slist]
            eff_weight_by = "task" if gb in ("family", "task") else weight_by
            w = _normalize_weights(items, eff_weight_by)
            los = np.array([s.lo / 100.0 for s in slist], dtype=np.float64)
            his = np.array([s.hi / 100.0 for s in slist], dtype=np.float64)
            pts = np.array([s.score / 100.0 for s in slist], dtype=np.float64)

            eval_lo = float(_agg_values(los, w, agg, p)) * 100.0
            score = float(_agg_values(pts, w, agg, p)) * 100.0
            eval_hi = float(_agg_values(his, w, agg, p)) * 100.0

            n_items = len(slist)
            if n_items <= 1 or n_boot <= 0:
                stat_se = 0.0
                ci_lo = eval_lo
                ci_hi = eval_hi
            else:
                idx = rng.choice(n_items, size=(n_boot, n_items), p=w)
                lo_boot = _boot_agg(los, idx, agg, p)
                mid_boot = _boot_agg(pts, idx, agg, p)
                hi_boot = _boot_agg(his, idx, agg, p)
                stat_se = float(np.std(mid_boot))
                ci_lo = float(max(0.0, min(eval_lo, np.quantile(lo_boot, alpha / 2.0))))
                ci_hi = float(min(100.0, max(eval_hi, np.quantile(hi_boot, 1.0 - alpha / 2.0))))

            ratings.append(
                Rating(
                    candidate=cand,
                    axes=dict(slist[0].axes),
                    group=grp,
                    score=score,
                    eval_lo=eval_lo,
                    eval_hi=eval_hi,
                    ci_lo=ci_lo,
                    ci_hi=ci_hi,
                    stat_se=stat_se,
                    n_tasks=n_items,
                    n_probed_tasks=sum(1 for s in slist if s.probes > 0),
                    n_probes=sum(s.probes for s in slist),
                    step_evals=sum(s.step_evals for s in slist),
                    wall_seconds=sum(s.wall_seconds for s in slist),
                    status=self.statuses.get(cand, "active"),
                    hp_solve_rate=sum(s.configs_solved for s in slist) / max(1, sum(s.configs_tried for s in slist)),
                )
            )

        ratings.sort(key=lambda r: (r.group, -r.score, r.candidate))
        return ratings

    def compare(
        self,
        cand_a: str,
        cand_b: str,
        *,
        weight_by: str = "family",
        agg: str = "mean",
        p: float = 0.5,
        ci_level: float = 0.95,
        n_boot: int = 2000,
    ) -> PairwiseComparison:
        """Paired comparison of ``cand_a`` vs ``cand_b`` over common tasks (``P(A>B)+P(B>A)==1``)."""
        _validate_agg(agg, p)
        by_task: dict[str, dict[str, CellSummary]] = defaultdict(dict)
        for s in self.cell_summaries():
            if s.candidate in (cand_a, cand_b):
                by_task[s.task][s.candidate] = s

        common = [
            (by_task[t][cand_a], by_task[t][cand_b])
            for t in sorted(by_task)
            if cand_a in by_task[t] and cand_b in by_task[t]
        ]
        if not common:
            raise ValueError(f"No common tasks for '{cand_a}' and '{cand_b}'.")

        items = [(a.task, a.family) for a, _ in common]
        w = _normalize_weights(items, weight_by)
        a_lo = np.array([a.lo / 100.0 for a, _ in common], dtype=np.float64)
        a_hi = np.array([a.hi / 100.0 for a, _ in common], dtype=np.float64)
        b_lo = np.array([b.lo / 100.0 for _, b in common], dtype=np.float64)
        b_hi = np.array([b.hi / 100.0 for _, b in common], dtype=np.float64)
        a_mid = np.array([a.score / 100.0 for a, _ in common], dtype=np.float64)
        b_mid = np.array([b.score / 100.0 for _, b in common], dtype=np.float64)

        eval_lo = (float(_agg_values(a_lo, w, agg, p)) - float(_agg_values(b_hi, w, agg, p))) * 100.0
        eval_hi = (float(_agg_values(a_hi, w, agg, p)) - float(_agg_values(b_lo, w, agg, p))) * 100.0
        delta = (float(_agg_values(a_mid, w, agg, p)) - float(_agg_values(b_mid, w, agg, p))) * 100.0

        winner: str | None = None
        if eval_lo > 0.0:
            winner = cand_a
        elif eval_hi < 0.0:
            winner = cand_b

        alpha = 1.0 - ci_level
        n_items = len(common)
        if n_items <= 1 or n_boot <= 0:
            ci_lo, ci_hi = eval_lo, eval_hi
            prob = 1.0 if delta > 0 else (0.0 if delta < 0 else 0.5)
        else:
            rng = np.random.default_rng(0)
            idx = rng.choice(n_items, size=(n_boot, n_items), p=w)
            d_lo = _boot_agg(a_lo, idx, agg, p) - _boot_agg(b_hi, idx, agg, p)
            d_mid = _boot_agg(a_mid, idx, agg, p) - _boot_agg(b_mid, idx, agg, p)
            d_hi = _boot_agg(a_hi, idx, agg, p) - _boot_agg(b_lo, idx, agg, p)
            ci_lo = float(min(eval_lo, np.quantile(d_lo, alpha / 2.0)))
            ci_hi = float(max(eval_hi, np.quantile(d_hi, 1.0 - alpha / 2.0)))
            prob = float(np.mean(d_mid > 0.0) + 0.5 * np.mean(d_mid == 0.0))

        return PairwiseComparison(
            a=cand_a,
            b=cand_b,
            delta=delta,
            eval_lo=eval_lo,
            eval_hi=eval_hi,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            prob_a_beats_b=prob,
            deterministic_winner=winner,
        )

    def save(self, path: str | Path) -> None:
        """Write header metadata, probe records, and final statuses as JSONL."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "__lightbench__": "2.1",
            "expected_cells": [list(c) for c in self.expected_cells],
            "candidate_axes": self.candidate_axes,
            "task_meta": self.task_meta,
            "statuses": self.statuses,
        }
        with target.open("w", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
            for p in self.probes:
                f.write(json.dumps(p.to_dict()) + "\n")
            if self.statuses:
                f.write(json.dumps({"__lightbench_status__": self.statuses}) + "\n")

    @classmethod
    def load(cls, *paths: str | Path) -> BenchmarkResult:
        """Load and merge one or more LightBench 2.0/2.1 JSONL result files."""
        probes: list[ProbeRecord] = []
        expected_cells: set[CellKey] = set()
        task_meta: dict[str, dict[str, Any]] = {}
        statuses: dict[str, str] = {}
        candidate_axes: dict[str, dict[str, str]] = {}
        for raw_path in paths:
            with Path(raw_path).open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if not isinstance(obj, dict):
                        continue
                    if "__lightbench_status__" in obj:
                        statuses.update({str(k): str(v) for k, v in obj["__lightbench_status__"].items()})
                    elif obj.get("__lightbench__"):
                        for c in obj.get("expected_cells", ()):
                            if len(c) == 3:
                                expected_cells.add((str(c[0]), str(c[1]), int(c[2])))
                            elif len(c) >= 4:
                                # Back-compat for v2.0 (optimizer, task, dtype, seed) headers.
                                opt_s, task_s, dt_s, seed_i = (
                                    str(c[0]),
                                    str(c[1]),
                                    normalize_precision_alias(c[2]),
                                    int(c[3]),
                                )
                                expected_cells.add((opt_s, task_s, seed_i))
                                candidate_axes.setdefault(
                                    opt_s,
                                    {"optimizer": opt_s, "precision": dt_s, "hpo": "unknown", "storage": "float32"},
                                )
                        candidate_axes.update(
                            {
                                str(k): {str(ak): str(av) for ak, av in v.items()}
                                for k, v in obj.get("candidate_axes", {}).items()
                            }
                        )
                        task_meta.update(obj.get("task_meta", {}))
                        statuses.update({str(k): str(v) for k, v in obj.get("statuses", {}).items()})
                    else:
                        rec = ProbeRecord.from_dict(obj)
                        probes.append(rec)
                        expected_cells.add((rec.candidate, rec.task, rec.seed))
                        candidate_axes.setdefault(rec.candidate, dict(rec.axes))
        return cls(probes, sorted(expected_cells), task_meta, statuses, candidate_axes)

    def format_table(self, ratings: Sequence[Rating], *, markdown: bool = False) -> str:
        """Format aggregated ratings as a compact readable table."""
        headers = [
            "Group",
            "Candidate",
            "Score",
            "Eval [lo, hi]",
            "95% CI [lo, hi]",
            "Tasks",
            "Probes",
            "HP%",
            "Steps",
            "Time",
            "Status",
        ]
        rows = [
            [
                r.group,
                r.candidate,
                f"{r.score:5.1f}",
                f"[{r.eval_lo:4.1f}, {r.eval_hi:4.1f}]",
                f"[{r.ci_lo:4.1f}, {r.ci_hi:4.1f}]",
                f"{r.n_probed_tasks}/{r.n_tasks}",
                str(r.n_probes),
                f"{r.hp_solve_rate * 100:4.0f}%",
                _fmt_steps(r.step_evals),
                f"{r.wall_seconds:.1f}s",
                r.status,
            ]
            for r in ratings
        ]
        return _format_markdown_or_text(headers, rows, markdown)

    def format_matrix(self, *, markdown: bool = False) -> str:
        """Format per-task difficulty brackets across all candidates."""
        summaries = self.cell_summaries()
        if not summaries:
            return "(no data)"
        cands = sorted({s.candidate for s in summaries})
        row_keys = sorted({(s.family, s.task) for s in summaries})
        lookup = {(s.task, s.candidate): s for s in summaries}
        headers = ["Family", "Task", *cands]
        rows: list[list[str]] = []
        for fam, task in row_keys:
            row = [fam, task]
            for cand in cands:
                s = lookup.get((task, cand))
                if s is None or s.probes == 0:
                    row.append("-")
                elif abs(s.hi - s.lo) < 0.05:
                    row.append(f"{s.score:4.1f}")
                else:
                    row.append(f"[{s.lo:3.0f},{s.hi:3.0f}]")
            rows.append(row)
        return _format_markdown_or_text(headers, rows, markdown)

    def audit(self, *, redundancy_threshold: float = 0.90) -> Any:
        """Run self-auditing diagnostics (ICC, SNR, saturation, redundancy, effective rank)."""
        from lightbench.audit import audit_result

        return audit_result(self, redundancy_threshold=redundancy_threshold)
