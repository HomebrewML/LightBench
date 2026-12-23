"""Fixed-bounds search space definitions and Optuna conversions for PrismBO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from optuna.distributions import BaseDistribution, FloatDistribution, IntDistribution

VALID_ROLES = ("lr", "1mbeta1", "1mbeta2", "weight_decay", "schedule", "clip", "generic")


def _extract_group_prefix(low: str, suffixes: tuple[str, ...]) -> str | None:
    for suf in suffixes:
        if low.endswith(suf):
            prefix = low[: -len(suf)].rstrip("_")
            return prefix or None
    return None


def infer_role_and_group(name: str) -> tuple[str, str | None]:
    """Infer hyperparameter semantic role and group name from parameter name."""
    low = name.lower()
    if low == "lr" or low == "learning_rate":
        return "lr", "all"
    if low.endswith("_lr"):
        group = name[:-3]
        return "lr", group or "all"
    if low.startswith("lr_"):
        group = name[3:]
        return "lr", group or "all"
    if low.endswith("_learning_rate"):
        group = name[: -len("_learning_rate")]
        return "lr", group or "all"
    if low in ("1mbeta1", "one_minus_beta1", "1m_beta1", "1m_muon_mom", "1m_momentum", "1mmomentum"):
        if "muon" in low:
            return "1mbeta1", "muon"
        return "1mbeta1", None
    if low.endswith(("_1mbeta1", "_1m_beta1", "_one_minus_beta1", "_1m_mom", "_1mmom", "_1m_momentum", "_1mmomentum")):
        grp = _extract_group_prefix(
            low,
            ("_1mbeta1", "_1m_beta1", "_one_minus_beta1", "_1m_mom", "_1mmom", "_1m_momentum", "_1mmomentum"),
        )
        return "1mbeta1", grp
    if low in ("1mbeta2", "one_minus_beta2", "1m_beta2", "1mshampoo_beta", "1m_shampoo_beta"):
        return "1mbeta2", None
    if low.endswith(("_1mbeta2", "_1m_beta2", "_one_minus_beta2", "_1mshampoo_beta", "_1m_shampoo_beta")):
        grp = _extract_group_prefix(
            low,
            ("_1mbeta2", "_1m_beta2", "_one_minus_beta2", "_1mshampoo_beta", "_1m_shampoo_beta"),
        )
        return "1mbeta2", grp
    if low in ("weight_decay", "wd"):
        return "weight_decay", None
    if low.endswith(("_wd", "_weight_decay")):
        grp = _extract_group_prefix(low, ("_weight_decay", "_wd"))
        return "weight_decay", grp
    if any(tok in low for tok in ("warmup", "cooldown", "schedule")):
        return "schedule", None
    if any(tok in low for tok in ("clip", "eps")) and not low.startswith("step"):
        grp = _extract_group_prefix(low, ("_grad_clip", "_clip", "_eps"))
        return "clip", grp
    return "generic", None


@dataclass(frozen=True)
class ParamSpec:
    """Single continuous or integer hyperparameter specification."""

    name: str
    low: float
    high: float
    log: bool = False
    is_int: bool = False
    step: float | None = None
    role: str = "generic"
    group: str | None = None

    def __post_init__(self) -> None:
        if self.high < self.low:
            raise ValueError(f"ParamSpec '{self.name}': high ({self.high}) < low ({self.low}).")
        if self.log and self.low <= 0:
            raise ValueError(f"ParamSpec '{self.name}': log=True requires low > 0, got {self.low}.")
        if self.role not in VALID_ROLES:
            raise ValueError(f"ParamSpec '{self.name}': unknown role '{self.role}'.")

    @property
    def is_single(self) -> bool:
        return self.high == self.low

    @property
    def _opt_low(self) -> float:
        return float(np.log(self.low)) if self.log else float(self.low)

    @property
    def _opt_high(self) -> float:
        return float(np.log(self.high)) if self.log else float(self.high)

    def to_unit(self, value: float) -> float:
        """Map a raw parameter value into [0, 1] using fixed bounds."""
        if self.is_single:
            return 0.5
        v = float(value)
        if self.log:
            v = float(np.log(max(v, np.finfo(np.float64).tiny)))
        span = self._opt_high - self._opt_low
        return float(np.clip((v - self._opt_low) / span, 0.0, 1.0))

    def from_unit(self, u: float) -> float | int:
        """Map a normalized coordinate u in [0, 1] back to raw parameter space."""
        u_clipped = float(np.clip(u, 0.0, 1.0))
        if self.is_single:
            val = float(self.low)
            return int(round(val)) if self.is_int else val
        opt_val = self._opt_low + u_clipped * (self._opt_high - self._opt_low)
        val = float(np.exp(opt_val)) if self.log else float(opt_val)
        val = float(np.clip(val, self.low, self.high))
        if self.step is not None and not self.log:
            val = float(self.low + np.round((val - self.low) / self.step) * self.step)
            val = float(np.clip(val, self.low, self.high))
        if self.is_int:
            return int(np.clip(np.round(val), int(np.ceil(self.low)), int(np.floor(self.high))))
        return val


class SearchSpace:
    """Fixed-bounds bijective hyperparameter space between raw dicts and [0, 1]^D."""

    def __init__(self, params: Sequence[ParamSpec]) -> None:
        if not params:
            raise ValueError("SearchSpace requires at least one parameter.")
        names = [p.name for p in params]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate parameter names in SearchSpace: {names}")
        self.params: list[ParamSpec] = list(params)
        self._index: dict[str, int] = {p.name: i for i, p in enumerate(self.params)}

    @property
    def dim(self) -> int:
        return len(self.params)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    @property
    def roles(self) -> list[str]:
        return [p.role for p in self.params]

    @property
    def groups(self) -> list[str | None]:
        return [p.group for p in self.params]

    def index_of(self, name: str) -> int:
        return self._index[name]

    def lr_group_indices(self) -> list[tuple[int, str]]:
        """Return (dimension_index, group_name) for all learning-rate parameters."""
        out: list[tuple[int, str]] = []
        for idx, p in enumerate(self.params):
            if p.role == "lr":
                out.append((idx, p.group or "all"))
        return out

    def group_param_indices(self, group_name: str, max_dims: int = 4) -> list[int]:
        """Return dimension indices associated with group_name, with the group's lr dim first."""
        target = group_name.lower()
        lr_dims: list[int] = []
        exact_other: list[int] = []
        fuzzy_other: list[int] = []
        for idx, p in enumerate(self.params):
            pg = (p.group or "").lower()
            pname = p.name.lower()
            if p.role == "lr":
                if pg == target or (target != "all" and pg and (pg in target or target in pg)):
                    lr_dims.append(idx)
                continue
            if pg and pg == target:
                exact_other.append(idx)
            elif pg and target != "all" and (pg in target or target in pg):
                fuzzy_other.append(idx)
            elif not pg and target == "all" and p.role in ("1mbeta1", "1mbeta2", "weight_decay", "clip"):
                fuzzy_other.append(idx)
            elif (
                not pg
                and target != "all"
                and target in pname
                and p.role in ("1mbeta1", "1mbeta2", "weight_decay", "clip")
            ):
                fuzzy_other.append(idx)
        ordered: list[int] = []
        for idx in lr_dims + exact_other + fuzzy_other:
            if idx not in ordered:
                ordered.append(idx)
            if len(ordered) >= max(1, int(max_dims)):
                break
        return ordered

    def to_unit(self, params_dict: Mapping[str, Any]) -> np.ndarray:
        """Convert a single raw parameter dict to a [0, 1]^D float64 vector."""
        u = np.empty(self.dim, dtype=np.float64)
        for i, spec in enumerate(self.params):
            if spec.name not in params_dict:
                raise KeyError(f"Missing parameter '{spec.name}' in params_dict.")
            u[i] = spec.to_unit(params_dict[spec.name])
        return u

    def from_unit(self, u: np.ndarray | Sequence[float]) -> dict[str, float | int]:
        """Convert a single [0, 1]^D vector back to a raw parameter dict."""
        arr = np.asarray(u, dtype=np.float64).reshape(-1)
        if arr.shape[0] != self.dim:
            raise ValueError(f"Expected vector of length {self.dim}, got {arr.shape[0]}.")
        return {spec.name: spec.from_unit(arr[i]) for i, spec in enumerate(self.params)}

    def to_unit_batch(self, params_list: Sequence[Mapping[str, Any]]) -> np.ndarray:
        if not params_list:
            return np.zeros((0, self.dim), dtype=np.float64)
        return np.vstack([self.to_unit(p) for p in params_list])

    def from_unit_batch(self, U: np.ndarray) -> list[dict[str, float | int]]:
        arr = np.asarray(U, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return [self.from_unit(row) for row in arr]

    def center(self) -> np.ndarray:
        return np.full(self.dim, 0.5, dtype=np.float64)

    @classmethod
    def from_optuna(cls, search_space: Mapping[str, BaseDistribution]) -> "SearchSpace":
        """Construct a SearchSpace from an Optuna distribution dictionary."""
        specs: list[ParamSpec] = []
        for name, dist in search_space.items():
            role, group = infer_role_and_group(name)
            if isinstance(dist, FloatDistribution):
                specs.append(
                    ParamSpec(
                        name=name,
                        low=float(dist.low),
                        high=float(dist.high),
                        log=bool(dist.log),
                        is_int=False,
                        step=None if dist.step is None else float(dist.step),
                        role=role,
                        group=group,
                    )
                )
            elif isinstance(dist, IntDistribution):
                specs.append(
                    ParamSpec(
                        name=name,
                        low=float(dist.low),
                        high=float(dist.high),
                        log=bool(dist.log),
                        is_int=True,
                        step=None if dist.step is None else float(dist.step),
                        role=role,
                        group=group,
                    )
                )
            else:
                raise NotImplementedError(f"Unsupported Optuna distribution for '{name}': {type(dist).__name__}")
        return cls(specs)

    def to_optuna(self) -> dict[str, BaseDistribution]:
        """Convert this SearchSpace back to an Optuna distribution dictionary."""
        out: dict[str, BaseDistribution] = {}
        for p in self.params:
            if p.is_int:
                step = 1 if p.step is None or p.log else int(round(p.step))
                out[p.name] = IntDistribution(int(round(p.low)), int(round(p.high)), log=p.log, step=step)
            else:
                out[p.name] = FloatDistribution(p.low, p.high, log=p.log, step=None if p.log else p.step)
        return out
