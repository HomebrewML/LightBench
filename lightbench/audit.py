"""First-class benchmark self-auditing: reliability (ICC/SNR), saturation, redundancy, and effective rank."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from lightbench.scoring import _format_markdown_or_text, cell_bracket

if TYPE_CHECKING:
    from lightbench.scoring import BenchmarkResult
    from lightbench.types import ProbeRecord


def _average_ranks(vals: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks (handling ties) using pure NumPy."""
    n = len(vals)
    order = np.argsort(vals, kind="mergesort")
    sorted_v = vals[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rho(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation (returns ``0.0`` when either vector is constant)."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 2 or ay.size != ax.size:
        return 0.0
    rx = _average_ranks(ax)
    ry = _average_ranks(ay)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


@dataclass(frozen=True, slots=True)
class TaskAudit:
    """Per-task reliability, discrimination, saturation, and efficiency diagnostics."""

    task: str
    family: str
    n_candidates: int
    n_seeds: int
    min_score: float
    max_score: float
    mean: float
    opt_sd: float
    seed_sd: float
    snr: float
    icc: float | None
    seed_rho: float | None
    ceil_frac: float
    floor_frac: float
    inversion_rate: float
    mean_wall_seconds: float
    flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BenchmarkAudit:
    """Suite-wide benchmark quality metrics: reliability, redundancy, effective rank, and seed stability."""

    tasks: tuple[TaskAudit, ...]
    redundant_pairs: tuple[tuple[str, str, float], ...]
    effective_rank: float
    pca_cum_var: tuple[float, ...]
    single_seed_rho: float | None
    mean_icc: float | None
    mean_snr: float
    mean_inversion_rate: float
    n_candidates: int
    n_seeds: int

    def format_report(self, *, markdown: bool = False) -> str:
        """Render per-task diagnostics and suite-wide meta-metrics."""
        headers = [
            "Task",
            "Family",
            "Mean",
            "OptSD",
            "SeedSD",
            "SNR",
            "ICC",
            "SeedRho",
            "Cap%",
            "Flr%",
            "Inv%",
            "Sec/cell",
            "Flags",
        ]
        rows: list[list[str]] = []
        for t in self.tasks:
            rows.append(
                [
                    t.task,
                    t.family,
                    f"{t.mean:5.2f}",
                    f"{t.opt_sd:5.2f}",
                    f"{t.seed_sd:5.3f}" if t.n_seeds >= 2 else "-",
                    f"{t.snr:4.1f}" if t.n_seeds >= 2 else "-",
                    f"{t.icc:5.2f}" if t.icc is not None else "-",
                    f"{t.seed_rho:6.3f}" if t.seed_rho is not None else "-",
                    f"{t.ceil_frac * 100:4.0f}%",
                    f"{t.floor_frac * 100:4.0f}%",
                    f"{t.inversion_rate * 100:4.1f}%",
                    f"{t.mean_wall_seconds:6.1f}s",
                    ",".join(t.flags) if t.flags else "OK",
                ]
            )

        parts = [_format_markdown_or_text(headers, rows, markdown)]
        icc_s = f"{self.mean_icc:.3f}" if self.mean_icc is not None else "n/a (1 seed)"
        snr_s = f"{self.mean_snr:.2f}" if self.n_seeds >= 2 else "n/a (1 seed)"
        s1_s = f"{self.single_seed_rho:.4f}" if self.single_seed_rho is not None else "n/a"
        pca_s = ", ".join(f"PC{i + 1}={v * 100:.1f}%" for i, v in enumerate(self.pca_cum_var))
        flagged = [f"{t.task}({','.join(t.flags)})" for t in self.tasks if t.flags]
        parts.append("")
        parts.append(
            f"Suite Summary ({len(self.tasks)} tasks, {self.n_candidates} candidates, {self.n_seeds} seed(s)): "
            f"mean_ICC={icc_s}, mean_SNR={snr_s}, mean_Inv={self.mean_inversion_rate * 100:.2f}%, "
            f"effective_rank={self.effective_rank:.2f}/{min(self.n_candidates, len(self.tasks))}, "
            f"single_seed_rho={s1_s}"
        )
        if pca_s:
            parts.append(f"Cumulative PCA variance: {pca_s}")
        parts.append(f"Flagged tasks: {', '.join(flagged) if flagged else 'NONE'}")
        if self.redundant_pairs:
            red_s = ", ".join(f"{a}<->{b} ({r:+.3f})" for a, b, r in self.redundant_pairs)
            parts.append(f"Redundant pairs (|rho|>=threshold): {red_s}")
        else:
            parts.append("Redundant pairs (|rho|>=threshold): NONE")
        return "\n".join(parts)


def audit_result(
    result: BenchmarkResult, *, redundancy_threshold: float = 0.90, agg: str = "geomean", p: float = 0.5
) -> BenchmarkAudit:
    """Compute principled reliability, discrimination, saturation, redundancy, and effective-rank metrics."""
    from lightbench.scoring import BenchmarkResult as _BR

    by_cell: dict[tuple[str, str, int], list[ProbeRecord]] = defaultdict(list)
    for pr in result.probes:
        by_cell[(pr.candidate, pr.task, pr.seed)].append(pr)

    cands = sorted({c[0] for c in result.expected_cells})
    tasks = sorted({c[1] for c in result.expected_cells})
    seeds = sorted({c[2] for c in result.expected_cells})
    expected_set = set(result.expected_cells)
    n_c, n_s = len(cands), len(seeds)

    task_audits: list[TaskAudit] = []
    task_vecs: dict[str, np.ndarray] = {}

    for t in tasks:
        fam = str(result.task_meta.get(t, {}).get("family", "unknown"))
        task_max_d = result._task_max_d(t)
        cap_ref = task_max_d if task_max_d is not None else 1.0
        mat = np.full((n_c, n_s), np.nan, dtype=np.float64)
        inv_cnt = 0
        cell_cnt = 0
        wall_sum = 0.0
        for i, c in enumerate(cands):
            for j, s in enumerate(seeds):
                if (c, t, s) not in expected_set:
                    continue
                cell_cnt += 1
                plist = by_cell.get((c, t, s), [])
                _lo, _hi, pt = cell_bracket(plist, max_d=task_max_d)
                mat[i, j] = pt
                wall_sum += sum(x.wall_seconds for x in plist)
                passes = [x.difficulty for x in plist if x.solved]
                fails = [x.difficulty for x in plist if not x.solved]
                if passes and fails and max(passes) > min(fails):
                    inv_cnt += 1

        row_counts = np.sum(~np.isnan(mat), axis=1)
        valid_c = row_counts > 0
        opt_means = np.full(n_c, np.nan, dtype=np.float64)
        if np.any(valid_c):
            opt_means[valid_c] = np.nanmean(mat[valid_c], axis=1)
        task_vecs[t] = opt_means
        finite_means = opt_means[valid_c]
        n_vc = int(finite_means.size)
        min_s = float(finite_means.min()) if n_vc > 0 else 0.0
        max_s = float(finite_means.max()) if n_vc > 0 else 0.0
        mean_s = float(finite_means.mean()) if n_vc > 0 else 0.0
        opt_sd = float(np.std(finite_means)) if n_vc > 0 else 0.0

        icc: float | None = None
        seed_rho: float | None = None
        seed_sd = 0.0
        snr = 0.0
        complete_rows = row_counts == n_s
        if n_s >= 2 and int(np.sum(complete_rows)) >= 2:
            sub = mat[complete_rows]
            sub_means = sub.mean(axis=1)
            seed_var_within = float(np.mean(np.var(sub, axis=1, ddof=1)))
            seed_sd = math.sqrt(max(0.0, seed_var_within))
            ms_between = float(np.var(sub_means, ddof=1)) * float(n_s)
            denom = ms_between + (n_s - 1) * seed_var_within
            icc = float((ms_between - seed_var_within) / denom) if denom > 1e-12 else 0.0
            rhos = [spearman_rho(sub[:, a], sub[:, b]) for a in range(n_s) for b in range(a + 1, n_s)]
            seed_rho = float(np.mean(rhos)) if rhos else 0.0
            snr = opt_sd / max(seed_sd, 0.005)

        ceil_frac = float(np.mean(finite_means >= 0.95 * cap_ref)) if (n_vc > 0 and task_max_d is not None) else 0.0
        floor_frac = float(np.mean(finite_means <= 0.05)) if n_vc > 0 else 0.0
        inv_rate = inv_cnt / max(1, cell_cnt)
        mean_wall = wall_sum / max(1, cell_cnt)

        flags: list[str] = []
        if max_s < 0.15:
            flags.append("DEAD")
        if task_max_d is not None and min_s > 0.85 * task_max_d:
            flags.append("SATURATED")
        elif task_max_d is not None and n_vc >= 4 and ceil_frac >= 0.40:
            flags.append("CEILING_HEAVY")
        if n_vc >= 2 and opt_sd < 0.05:
            flags.append("LOW_VAR")
        if icc is not None and icc < 0.50:
            flags.append("LOW_ICC")
        if inv_rate > 0.05:
            flags.append("INVERTED")

        task_audits.append(
            TaskAudit(
                task=t,
                family=fam,
                n_candidates=n_vc,
                n_seeds=n_s,
                min_score=min_s,
                max_score=max_s,
                mean=mean_s,
                opt_sd=opt_sd,
                seed_sd=seed_sd,
                snr=snr,
                icc=icc,
                seed_rho=seed_rho,
                ceil_frac=ceil_frac,
                floor_frac=floor_frac,
                inversion_rate=inv_rate,
                mean_wall_seconds=mean_wall,
                flags=tuple(flags),
            )
        )

    redundant: list[tuple[str, str, float]] = []
    if n_c >= 3:
        for i, t1 in enumerate(tasks):
            for j in range(i + 1, len(tasks)):
                t2 = tasks[j]
                v1, v2 = task_vecs[t1], task_vecs[t2]
                mask = (~np.isnan(v1)) & (~np.isnan(v2))
                if int(np.sum(mask)) < 3:
                    continue
                r = spearman_rho(v1[mask], v2[mask])
                if abs(r) >= redundancy_threshold:
                    redundant.append((t1, t2, r))
        redundant.sort(key=lambda item: -abs(item[2]))

    eff_rank = 0.0
    pca_cum: tuple[float, ...] = ()
    if n_c >= 2 and len(tasks) >= 2:
        mat_all = np.column_stack([task_vecs[t] for t in tasks])
        col_means = np.nanmean(mat_all, axis=0, keepdims=True)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        filled = np.where(np.isnan(mat_all), col_means, mat_all)
        centered = filled - col_means
        _, svals, _ = np.linalg.svd(centered, full_matrices=False)
        sq = svals**2
        tot = float(sq.sum())
        if tot > 1e-12:
            var = sq / tot
            nz = var[var > 1e-12]
            eff_rank = float(math.exp(-float(np.sum(nz * np.log(nz)))))
            pca_cum = tuple(float(v) for v in np.cumsum(var)[:6])

    single_seed_rho: float | None = None
    if n_s >= 2 and n_c >= 2:
        gt = {
            r.candidate: r.score for r in result.aggregate(group_by="none", weight_by="family", agg=agg, p=p, n_boot=0)
        }
        gt_vec = [gt[c] for c in cands]
        s_rhos: list[float] = []
        for s in seeds:
            s_probes = [p_rec for p_rec in result.probes if p_rec.seed == s]
            s_cells = [c for c in result.expected_cells if c[2] == s]
            r_s = _BR(
                s_probes,
                s_cells,
                result.task_meta,
                result.statuses,
                result.candidate_axes,
                schema_version=result.schema_version,
                env=result.env,
                run_fingerprint=result.run_fingerprint,
            )
            sc = {
                r.candidate: r.score for r in r_s.aggregate(group_by="none", weight_by="family", agg=agg, p=p, n_boot=0)
            }
            s_rhos.append(spearman_rho(gt_vec, [sc[c] for c in cands]))
        single_seed_rho = float(np.mean(s_rhos))

    iccs = [t.icc for t in task_audits if t.icc is not None]
    mean_icc = float(np.mean(iccs)) if iccs else None
    mean_snr = float(np.mean([t.snr for t in task_audits])) if task_audits else 0.0
    mean_inv = float(np.mean([t.inversion_rate for t in task_audits])) if task_audits else 0.0

    return BenchmarkAudit(
        tasks=tuple(task_audits),
        redundant_pairs=tuple(redundant),
        effective_rank=eff_rank,
        pca_cum_var=pca_cum,
        single_seed_rho=single_seed_rho,
        mean_icc=mean_icc,
        mean_snr=mean_snr,
        mean_inversion_rate=mean_inv,
        n_candidates=n_c,
        n_seeds=n_s,
    )
