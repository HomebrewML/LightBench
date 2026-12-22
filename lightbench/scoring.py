"""Uncertainty-aware bracket scoring, filtering, grouping, bootstrap CIs, and I/O."""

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
    dtype_name,
    make_meta_filter,
    resolve_dtype,
)


def cell_bracket(probes: Sequence[ProbeRecord]) -> tuple[float, float]:
    """Return the ``[lo, hi]`` difficulty bracket in ``[0, 1]`` for one cell's probes.

    When cross-seed or merged logs overlap (a pass at higher difficulty than a fail),
    the interval widens honestly to ``[min_fail, max_pass]``.
    """
    if not probes:
        return (0.0, 1.0)
    passes = [p.difficulty for p in probes if p.solved]
    fails = [p.difficulty for p in probes if not p.solved]
    lo = max(passes) if passes else 0.0
    hi = min(fails) if fails else 1.0
    if lo > hi:
        return (hi, lo)
    return (lo, hi)


def _normalize_weights(items: Sequence[tuple[str, str, str]], weight_by: str) -> np.ndarray:
    """Compute non-negative weights summing to 1 over ``(task, dtype, family)`` items."""
    n = len(items)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if weight_by == "task":
        return np.full(n, 1.0 / n, dtype=np.float64)
    if weight_by == "family":
        counts: dict[str, int] = defaultdict(int)
        for _task, _dt, fam in items:
            counts[fam] += 1
        n_fam = len(counts)
        return np.array([1.0 / (n_fam * counts[fam]) for _task, _dt, fam in items], dtype=np.float64)
    raise ValueError(f"Unknown weight_by='{weight_by}'. Expected 'family' or 'task'.")


def _agg_values(vals: np.ndarray, weights: np.ndarray, agg: str, p: float = 0.5) -> np.ndarray:
    """Aggregate along axis=-1 with weights summing to 1."""
    if vals.shape[-1] == 0:
        return np.zeros(vals.shape[:-1], dtype=np.float64)
    if agg == "mean":
        return vals @ weights
    if agg == "pmean":
        safe = np.clip(vals, 0.0, 1.0)
        return np.power(np.power(safe, p) @ weights, 1.0 / p)
    raise ValueError(f"Unknown agg='{agg}'. Expected 'mean' or 'pmean'.")


def _boot_agg(vals: np.ndarray, idx: np.ndarray, agg: str, p: float = 0.5) -> np.ndarray:
    """Aggregate bootstrap resamples ``vals[idx]`` along axis=1 onto the 0..100 scale."""
    sample = vals[idx]
    if agg == "mean":
        return np.mean(sample, axis=1) * 100.0
    if agg == "pmean":
        return np.power(np.mean(np.power(np.clip(sample, 0.0, 1.0), p), axis=1), 1.0 / p) * 100.0
    raise ValueError(f"Unknown agg='{agg}'. Expected 'mean' or 'pmean'.")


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


class BenchmarkResult:
    """Immutable-style container holding probe logs and expected cell universe."""

    def __init__(
        self,
        probes: Sequence[ProbeRecord] = (),
        expected_cells: Sequence[CellKey] = (),
        task_meta: dict[str, dict[str, Any]] | None = None,
        statuses: dict[str, str] | None = None,
    ) -> None:
        self.probes: list[ProbeRecord] = list(probes)
        seen_cells = set(expected_cells)
        for p in self.probes:
            seen_cells.add((p.optimizer, p.task, p.dtype, p.seed))
        self.expected_cells: tuple[CellKey, ...] = tuple(sorted(seen_cells))
        self.task_meta: dict[str, dict[str, Any]] = dict(task_meta or {})
        # Backfill minimal task metadata from probes when absent.
        for p in self.probes:
            if p.task not in self.task_meta:
                self.task_meta[p.task] = {
                    "name": p.task,
                    "family": p.family,
                    "tags": list(p.tags),
                }
        self.statuses: dict[str, str] = dict(statuses or {})

    @property
    def optimizers(self) -> tuple[str, ...]:
        return tuple(sorted({c[0] for c in self.expected_cells}))

    @property
    def dtypes(self) -> tuple[str, ...]:
        return tuple(sorted({c[2] for c in self.expected_cells}))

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
        optimizers: Iterable[str] | None = None,
        tasks: Iterable[str] | None = None,
        families: Iterable[str] | None = None,
        exclude_families: Iterable[str] | None = None,
        tags: Iterable[str] | None = None,
        exclude_tags: Iterable[str] | None = None,
        dtypes: Iterable[str | torch.dtype] | None = None,
        predicate: Callable[[dict[str, Any]], bool] | None = None,
    ) -> BenchmarkResult:
        """Filter BOTH probes and expected cells consistently."""
        want_opts = set(optimizers) if optimizers is not None else None
        match = make_meta_filter(
            tasks=tasks,
            families=families,
            exclude_families=exclude_families,
            tags=tags,
            exclude_tags=exclude_tags,
            dtypes=dtypes,
        )

        def _keep(opt: str, task: str, dt: str) -> bool:
            if want_opts is not None and opt not in want_opts:
                return False
            fam, ttags = self._meta_for(task)
            if not match(task, fam, ttags, dt):
                return False
            if predicate is not None:
                info = dict(self.task_meta.get(task, {"name": task, "family": fam, "tags": list(ttags)}))
                info["optimizer"] = opt
                info["dtype"] = dt
                if not predicate(info):
                    return False
            return True

        kept_cells = [c for c in self.expected_cells if _keep(c[0], c[1], c[2])]
        kept_probes = [p for p in self.probes if _keep(p.optimizer, p.task, p.dtype)]
        kept_opts = {c[0] for c in kept_cells}
        kept_statuses = {k: v for k, v in self.statuses.items() if k in kept_opts}
        return BenchmarkResult(kept_probes, kept_cells, self.task_meta, kept_statuses)

    def _grouped_probes(self) -> dict[CellKey, list[ProbeRecord]]:
        grouped: dict[CellKey, list[ProbeRecord]] = defaultdict(list)
        for p in self.probes:
            grouped[(p.optimizer, p.task, p.dtype, p.seed)].append(p)
        return grouped

    def cell_summaries(self) -> list[CellSummary]:
        """Aggregate per-seed brackets into ``(optimizer, task, dtype)`` summaries (0..100 scale)."""
        by_seed = self._grouped_probes()
        by_otd: dict[tuple[str, str, str], list[CellKey]] = defaultdict(list)
        for key in self.expected_cells:
            by_otd[(key[0], key[1], key[2])].append(key)

        summaries: list[CellSummary] = []
        for (opt, task, dt), keys in sorted(by_otd.items()):
            fam, tags = self._meta_for(task)
            los, his = [], []
            probes_all: list[ProbeRecord] = []
            for key in keys:
                plist = by_seed.get(key, [])
                lo, hi = cell_bracket(plist)
                los.append(lo)
                his.append(hi)
                probes_all.extend(plist)
            lo_m = float(np.mean(los)) * 100.0
            hi_m = float(np.mean(his)) * 100.0
            best_p = max(
                (p for p in probes_all if p.solved),
                key=lambda p: p.difficulty,
                default=max(probes_all, key=lambda p: p.progress, default=None),
            )
            summaries.append(
                CellSummary(
                    optimizer=opt,
                    task=task,
                    family=fam,
                    tags=tags,
                    dtype=dt,
                    lo=lo_m,
                    hi=hi_m,
                    score=0.5 * (lo_m + hi_m),
                    probes=len(probes_all),
                    wall_seconds=sum(p.wall_seconds for p in probes_all),
                    best_hparams=dict(best_p.hparams) if best_p is not None else {},
                    difficulty_desc=best_p.difficulty_desc if best_p is not None else "",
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
        """Fast deterministic ``(eval_lo, mid, eval_hi)`` on ``0..100`` scale per optimizer."""
        summaries = self.cell_summaries()
        by_opt: dict[str, list[CellSummary]] = defaultdict(list)
        for s in summaries:
            by_opt[s.optimizer].append(s)

        out: dict[str, tuple[float, float, float]] = {}
        for opt, slist in sorted(by_opt.items()):
            items = [(s.task, s.dtype, s.family) for s in slist]
            w = _normalize_weights(items, weight_by)
            los = np.array([s.lo / 100.0 for s in slist], dtype=np.float64)
            his = np.array([s.hi / 100.0 for s in slist], dtype=np.float64)
            mids = 0.5 * (los + his)
            l_val = float(_agg_values(los, w, agg, p)) * 100.0
            m_val = float(_agg_values(mids, w, agg, p)) * 100.0
            h_val = float(_agg_values(his, w, agg, p)) * 100.0
            out[opt] = (l_val, m_val, h_val)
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
        summaries = self.cell_summaries()
        if not summaries:
            return []

        groups: dict[tuple[str, str], list[CellSummary]] = defaultdict(list)
        for s in summaries:
            if group_by == "none":
                g = "all"
            elif group_by == "family":
                g = s.family
            elif group_by == "dtype":
                g = s.dtype
            elif group_by == "task":
                g = s.task
            else:
                raise ValueError(f"Unknown group_by='{group_by}'. Expected 'none', 'family', 'dtype', or 'task'.")
            groups[(s.optimizer, g)].append(s)

        alpha = 1.0 - ci_level
        rng = np.random.default_rng(0)
        ratings: list[Rating] = []

        for (opt, grp), slist in sorted(groups.items()):
            items = [(s.task, s.dtype, s.family) for s in slist]
            eff_weight_by = "task" if group_by in ("family", "task") else weight_by
            w = _normalize_weights(items, eff_weight_by)
            los = np.array([s.lo / 100.0 for s in slist], dtype=np.float64)
            his = np.array([s.hi / 100.0 for s in slist], dtype=np.float64)
            mids = 0.5 * (los + his)

            eval_lo = float(_agg_values(los, w, agg, p)) * 100.0
            score = float(_agg_values(mids, w, agg, p)) * 100.0
            eval_hi = float(_agg_values(his, w, agg, p)) * 100.0

            n_items = len(slist)
            if n_items <= 1 or n_boot <= 0:
                stat_se = 0.0
                ci_lo = eval_lo
                ci_hi = eval_hi
            else:
                idx = rng.choice(n_items, size=(n_boot, n_items), p=w)
                lo_boot = _boot_agg(los, idx, agg, p)
                mid_boot = _boot_agg(mids, idx, agg, p)
                hi_boot = _boot_agg(his, idx, agg, p)
                stat_se = float(np.std(mid_boot))
                ci_lo = float(max(0.0, min(eval_lo, np.quantile(lo_boot, alpha / 2.0))))
                ci_hi = float(min(100.0, max(eval_hi, np.quantile(hi_boot, 1.0 - alpha / 2.0))))

            ratings.append(
                Rating(
                    optimizer=opt,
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
                    wall_seconds=sum(s.wall_seconds for s in slist),
                    status=self.statuses.get(opt, "active"),
                )
            )

        ratings.sort(key=lambda r: (r.group, -r.score, r.optimizer))
        return ratings

    def compare(
        self,
        opt_a: str,
        opt_b: str,
        *,
        weight_by: str = "family",
        agg: str = "mean",
        p: float = 0.5,
        ci_level: float = 0.95,
        n_boot: int = 2000,
    ) -> PairwiseComparison:
        """Paired comparison of ``opt_a`` vs ``opt_b`` over common ``(task, dtype)`` cells."""
        by_key: dict[tuple[str, str], dict[str, CellSummary]] = defaultdict(dict)
        for s in self.cell_summaries():
            if s.optimizer in (opt_a, opt_b):
                by_key[(s.task, s.dtype)][s.optimizer] = s

        common = [
            (by_key[k][opt_a], by_key[k][opt_b]) for k in sorted(by_key) if opt_a in by_key[k] and opt_b in by_key[k]
        ]
        if not common:
            raise ValueError(f"No common (task, dtype) cells for '{opt_a}' and '{opt_b}'.")

        items = [(a.task, a.dtype, a.family) for a, _ in common]
        w = _normalize_weights(items, weight_by)
        a_lo = np.array([a.lo / 100.0 for a, _ in common], dtype=np.float64)
        a_hi = np.array([a.hi / 100.0 for a, _ in common], dtype=np.float64)
        b_lo = np.array([b.lo / 100.0 for _, b in common], dtype=np.float64)
        b_hi = np.array([b.hi / 100.0 for _, b in common], dtype=np.float64)
        a_mid = 0.5 * (a_lo + a_hi)
        b_mid = 0.5 * (b_lo + b_hi)

        eval_lo = (float(_agg_values(a_lo, w, agg, p)) - float(_agg_values(b_hi, w, agg, p))) * 100.0
        eval_hi = (float(_agg_values(a_hi, w, agg, p)) - float(_agg_values(b_lo, w, agg, p))) * 100.0
        delta = (float(_agg_values(a_mid, w, agg, p)) - float(_agg_values(b_mid, w, agg, p))) * 100.0

        winner: str | None = None
        if eval_lo > 0.0:
            winner = opt_a
        elif eval_hi < 0.0:
            winner = opt_b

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
            prob = float(np.mean(d_mid > 0.0))

        return PairwiseComparison(
            a=opt_a,
            b=opt_b,
            delta=delta,
            eval_lo=eval_lo,
            eval_hi=eval_hi,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            prob_a_beats_b=prob,
            deterministic_winner=winner,
        )

    def save(self, path: str | Path) -> None:
        """Write header metadata and all probe records as standard JSONL."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "__lightbench__": "2.0",
            "expected_cells": [list(c) for c in self.expected_cells],
            "task_meta": self.task_meta,
            "statuses": self.statuses,
        }
        with target.open("w", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
            for p in self.probes:
                f.write(json.dumps(p.to_dict()) + "\n")

    @classmethod
    def load(cls, *paths: str | Path) -> BenchmarkResult:
        """Load and merge one or more LightBench 2.0 JSONL result files."""
        probes: list[ProbeRecord] = []
        expected_cells: set[CellKey] = set()
        task_meta: dict[str, dict[str, Any]] = {}
        statuses: dict[str, str] = {}
        for raw_path in paths:
            with Path(raw_path).open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict) and obj.get("__lightbench__"):
                        for c in obj.get("expected_cells", ()):
                            expected_cells.add(
                                (str(c[0]), str(c[1]), dtype_name(resolve_dtype(c[2]) or torch.float32), int(c[3]))
                            )
                        task_meta.update(obj.get("task_meta", {}))
                        statuses.update(obj.get("statuses", {}))
                    else:
                        rec = ProbeRecord.from_dict(obj)
                        probes.append(rec)
                        expected_cells.add((rec.optimizer, rec.task, rec.dtype, rec.seed))
        return cls(probes, sorted(expected_cells), task_meta, statuses)

    def format_table(self, ratings: Sequence[Rating], *, markdown: bool = False) -> str:
        """Format aggregated ratings as a compact readable table."""
        headers = [
            "Group",
            "Optimizer",
            "Score",
            "Eval [lo, hi]",
            "95% CI [lo, hi]",
            "Tasks",
            "Probes",
            "Time",
            "Status",
        ]
        rows = []
        for r in ratings:
            rows.append(
                [
                    r.group,
                    r.optimizer,
                    f"{r.score:5.1f}",
                    f"[{r.eval_lo:4.1f}, {r.eval_hi:4.1f}]",
                    f"[{r.ci_lo:4.1f}, {r.ci_hi:4.1f}]",
                    f"{r.n_probed_tasks}/{r.n_tasks}",
                    str(r.n_probes),
                    f"{r.wall_seconds:.1f}s",
                    r.status,
                ]
            )
        return _format_markdown_or_text(headers, rows, markdown)

    def format_matrix(self, *, markdown: bool = False) -> str:
        """Format per-(task, dtype) difficulty brackets across all optimizers."""
        summaries = self.cell_summaries()
        if not summaries:
            return "(no data)"
        opts = sorted({s.optimizer for s in summaries})
        row_keys = sorted({(s.family, s.task, s.dtype) for s in summaries})
        lookup = {(s.task, s.dtype, s.optimizer): s for s in summaries}
        headers = ["Family", "Task", "Dtype", *opts]
        rows: list[list[str]] = []
        for fam, task, dt in row_keys:
            row = [fam, task, dt]
            for opt in opts:
                s = lookup.get((task, dt, opt))
                if s is None or s.probes == 0:
                    row.append("-")
                elif abs(s.hi - s.lo) < 0.05:
                    row.append(f"{s.score:4.1f}")
                else:
                    row.append(f"[{s.lo:3.0f},{s.hi:3.0f}]")
            rows.append(row)
        return _format_markdown_or_text(headers, rows, markdown)
