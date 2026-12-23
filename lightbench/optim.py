"""Optimizer resolution, HeavyBall 4.0 compatibility, storage specs, and active HPO spaces."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from lightbench.types import SpaceDim, dtype_name, resolve_dtype

_STORAGE_ALIASES: dict[str, str] = {
    "fp32": "float32",
    "float32": "float32",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "bf16+8": "bf16+8",
    "bf16+16": "bf16+16",
}


def normalize_storage(storage: str | None) -> str:
    """Normalize a HeavyBall optimizer-state storage specification."""
    if storage is None:
        return "float32"
    key = str(storage).strip().lower()
    if key in _STORAGE_ALIASES:
        return _STORAGE_ALIASES[key]
    raise ValueError(f"Unknown storage '{storage}'. Expected one of {sorted(set(_STORAGE_ALIASES.values()))}.")


def storage_kwargs(storage: str | None) -> dict[str, Any]:
    """Map a storage-precision spec to HeavyBall 4.0 optimizer constructor kwargs."""
    norm = normalize_storage(storage)
    return {
        "float32": {},
        "bfloat16": {"storage_dtype": "bfloat16"},
        "bf16+8": {"ecc": 8},
        "bf16+16": {"ecc": 16},
    }[norm]


def _is_slab_optimizer(factory: Callable[..., Any]) -> bool:
    return isinstance(factory, type) and any(base.__name__ == "HeavyBallOptimizer" for base in factory.__mro__)


def _signature_info(factory: Callable[..., Any]) -> tuple[frozenset[str], dict[str, Any], bool]:
    """Inspect a class/callable signature directly (preserving HeavyBall 4.0 facade signatures)."""
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        sig = inspect.signature(factory.__init__)
    names: set[str] = set()
    defaults: dict[str, Any] = {}
    has_var_kw = False
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_kw = True
            continue
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            names.add(name)
            if param.default is not inspect.Parameter.empty:
                defaults[name] = param.default
    return frozenset(names), defaults, has_var_kw


def _alpha_is_smoothing(defaults: dict[str, Any]) -> bool:
    """Distinguish RMSprop-style smoothing factor ``alpha in (0, 1)`` from AdEMAMix mixing weight ``alpha >= 1``."""
    val = defaults.get("alpha")
    return isinstance(val, (int, float)) and 0.0 < float(val) < 1.0


def _infer_space(
    name: str,
    param_names: frozenset[str],
    defaults: dict[str, Any],
    fixed_kwargs: dict[str, Any],
    *,
    tune_weight_decay: bool = False,
    lr_only: bool = False,
) -> tuple[SpaceDim, ...]:
    dims: list[SpaceDim] = []
    if "lr" in param_names and "lr" not in fixed_kwargs:
        if name.lower().endswith("lbfgs"):
            dims.append(SpaceDim("lr", 1e-3, 1e1, log=True))
        else:
            dims.append(SpaceDim("lr", 1e-5, 1e2, log=True))

    if lr_only:
        if tune_weight_decay and "weight_decay" in param_names and "weight_decay" not in fixed_kwargs:
            dims.append(SpaceDim("weight_decay", 1e-5, 1e-1, log=True))
        if not dims:
            dims.append(SpaceDim("lr", 1e-5, 1e2, log=True))
        return tuple(dims)

    if "betas" in param_names and "betas" not in fixed_kwargs:
        dims.append(SpaceDim("1mbeta1", 1e-3, 1.0, log=True))
        dims.append(SpaceDim("1mbeta2", 1e-5, 1.0, log=True))
    else:
        if any(k in param_names and k not in fixed_kwargs for k in ("beta1", "beta", "momentum")):
            dims.append(SpaceDim("1mbeta1", 1e-3, 1.0, log=True))
        if "beta2" in param_names and "beta2" not in fixed_kwargs:
            dims.append(SpaceDim("1mbeta2", 1e-5, 1.0, log=True))
        elif "alpha" in param_names and "alpha" not in fixed_kwargs and _alpha_is_smoothing(defaults):
            dims.append(SpaceDim("1mbeta2", 1e-5, 1.0, log=True))

    if "beta3" in param_names and "beta3" not in fixed_kwargs:
        dims.append(SpaceDim("1mbeta3", 1e-5, 1.0, log=True))
    if "alpha" in param_names and "alpha" not in fixed_kwargs and not _alpha_is_smoothing(defaults):
        dims.append(SpaceDim("alpha", 0.1, 10.0, log=True))
    if "shampoo_beta" in param_names and "shampoo_beta" not in fixed_kwargs:
        dims.append(SpaceDim("1mshampoo_beta", 1e-4, 1.0, log=True))
    if "precond_lr" in param_names and "precond_lr" not in fixed_kwargs:
        dims.append(SpaceDim("precond_lr", 1e-3, 1.0, log=True))
    if "preconditioner_update_probability" in param_names and "preconditioner_update_probability" not in fixed_kwargs:
        dims.append(SpaceDim("precond_prob", 0.02, 1.0, log=True))
    if "mars_gamma" in param_names and "mars_gamma" not in fixed_kwargs:
        dims.append(SpaceDim("mars_gamma", 1e-4, 1e-1, log=True))
    if "sam_step_size" in param_names and "sam_step_size" not in fixed_kwargs:
        dims.append(SpaceDim("sam_step_size", 1e-4, 1.0, log=True))
    if tune_weight_decay and "weight_decay" in param_names and "weight_decay" not in fixed_kwargs:
        dims.append(SpaceDim("weight_decay", 1e-5, 1e-1, log=True))

    if not dims:
        dims.append(SpaceDim("lr", 1e-5, 1e2, log=True))
    return tuple(dims)


def _detect_closure(factory: Callable[..., Any], name: str, defaults: dict[str, Any]) -> bool:
    lname = name.lower()
    if lname.endswith("lbfgs") or "msam" in lname or lname == "sam" or lname.endswith(":sam"):
        return True
    if defaults.get("hessian_approx") is True:
        return True
    return getattr(factory, "hessian_approx", None) is True


def _space_dim_to_param_names(dim_name: str, alpha_smoothing: bool) -> tuple[str, ...]:
    if dim_name == "lr":
        return ("lr",)
    if dim_name == "1mbeta1":
        return ("betas", "beta1", "beta", "momentum")
    if dim_name == "1mbeta2":
        return ("betas", "beta2", "alpha") if alpha_smoothing else ("betas", "beta2")
    if dim_name == "1mbeta3":
        return ("beta3",)
    if dim_name == "alpha":
        return ("alpha",)
    if dim_name == "1mshampoo_beta":
        return ("shampoo_beta",)
    if dim_name == "precond_lr":
        return ("precond_lr",)
    if dim_name == "precond_prob":
        return ("preconditioner_update_probability",)
    if dim_name == "mars_gamma":
        return ("mars_gamma",)
    if dim_name == "sam_step_size":
        return ("sam_step_size",)
    return (dim_name,)


def _clamp_beta(val: float) -> float:
    return max(0.0, min(1.0 - 1e-7, float(val)))


@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    """Normalized specification of an optimizer, its storage mode, and compact search space."""

    name: str
    factory: Callable[..., torch.optim.Optimizer]
    space: tuple[SpaceDim, ...]
    fixed_kwargs: dict[str, Any] = field(default_factory=dict)
    needs_closure: bool = False
    supports_multi_group: bool = True
    is_slab: bool = False
    storage: str = "float32"
    param_names: frozenset[str] = field(default_factory=frozenset)
    defaults: dict[str, Any] = field(default_factory=dict)
    has_var_kw: bool = False
    explicit_space: bool = False

    def active_space(self, init_params: tuple[Tensor, ...]) -> tuple[SpaceDim, ...]:
        """Return only hyperparameters active for the given parameter shapes (drops phantom dims)."""
        if self.explicit_space or not init_params:
            return self.space

        recipe = getattr(self.factory, "recipe", None)
        alpha_smoothing = _alpha_is_smoothing(self.defaults)
        active_keys: set[str] | None = None

        if recipe is not None and hasattr(recipe, "when") and hasattr(recipe, "then") and hasattr(recipe, "otherwise"):
            try:
                hb = _import_heavyball()
                param_info_cls = getattr(hb, "ParamInfo", None) if hb is not None else None
                then_hit = False
                else_hit = False
                for p in init_params:
                    matched = bool(recipe.when(param_info_cls(p))) if param_info_cls is not None else (p.ndim >= 2)
                    if matched:
                        then_hit = True
                    else:
                        else_hit = True
                active_keys = set()
                if then_hit and hasattr(recipe.then, "defaults"):
                    active_keys.update(recipe.then.defaults.keys())
                if else_hit and hasattr(recipe.otherwise, "defaults"):
                    active_keys.update(recipe.otherwise.defaults.keys())
            except Exception:
                active_keys = None

        out: list[SpaceDim] = []
        base_name = getattr(self.factory, "__name__", self.name).lower()
        all_2d = all(p.ndim == 2 for p in init_params)
        for dim in self.space:
            if active_keys is not None:
                candidates = _space_dim_to_param_names(dim.name, alpha_smoothing)
                if not any(c in active_keys for c in candidates):
                    continue
            # Muon's 2D Newton-Schulz path ignores beta2 even though Route.then lists it in defaults.
            if all_2d and base_name in ("muon", "normuon") and dim.name == "1mbeta2":
                continue
            out.append(dim)

        return tuple(out) if out else self.space[:1]

    def to_group_kwargs(self, raw: dict[str, float], weight_decay: float = 0.0) -> dict[str, Any]:
        """Convert canonical search-space values into optimizer constructor/param_group kwargs."""
        kw: dict[str, Any] = dict(self.fixed_kwargs)

        if "lr" in raw and ("lr" in self.param_names or not self.param_names or self.has_var_kw):
            kw["lr"] = float(raw["lr"])

        if "betas" in self.param_names and "betas" not in kw:
            if "1mbeta1" in raw or "1mbeta2" in raw:
                def_betas = self.defaults.get("betas")
                def_b1 = float(def_betas[0]) if isinstance(def_betas, (tuple, list)) and len(def_betas) >= 2 else 0.9
                def_b2 = float(def_betas[1]) if isinstance(def_betas, (tuple, list)) and len(def_betas) >= 2 else 0.99
                b1 = _clamp_beta(1.0 - float(raw["1mbeta1"])) if "1mbeta1" in raw else _clamp_beta(def_b1)
                b2 = _clamp_beta(1.0 - float(raw["1mbeta2"])) if "1mbeta2" in raw else _clamp_beta(def_b2)
                kw["betas"] = (b1, b2)
        else:
            if "1mbeta1" in raw:
                b1 = _clamp_beta(1.0 - float(raw["1mbeta1"]))
                for key in ("beta1", "beta", "momentum"):
                    if key in self.param_names and key not in kw:
                        kw[key] = b1
                        break
            if "1mbeta2" in raw:
                b2 = _clamp_beta(1.0 - float(raw["1mbeta2"]))
                if "beta2" in self.param_names and "beta2" not in kw:
                    kw["beta2"] = b2
                elif "alpha" in self.param_names and "alpha" not in kw and _alpha_is_smoothing(self.defaults):
                    kw["alpha"] = b2

        if "1mbeta3" in raw and "beta3" in self.param_names and "beta3" not in kw:
            kw["beta3"] = _clamp_beta(1.0 - float(raw["1mbeta3"]))
        if (
            "alpha" in raw
            and "alpha" in self.param_names
            and "alpha" not in kw
            and not _alpha_is_smoothing(self.defaults)
        ):
            kw["alpha"] = float(raw["alpha"])
        if "1mshampoo_beta" in raw and "shampoo_beta" in self.param_names and "shampoo_beta" not in kw:
            kw["shampoo_beta"] = _clamp_beta(1.0 - float(raw["1mshampoo_beta"]))
        if "precond_lr" in raw and "precond_lr" in self.param_names and "precond_lr" not in kw:
            kw["precond_lr"] = float(raw["precond_lr"])
        if (
            "precond_prob" in raw
            and "preconditioner_update_probability" in self.param_names
            and "preconditioner_update_probability" not in kw
        ):
            kw["preconditioner_update_probability"] = float(min(1.0, max(1e-4, raw["precond_prob"])))
        if "mars_gamma" in raw and "mars_gamma" in self.param_names and "mars_gamma" not in kw:
            kw["mars_gamma"] = float(raw["mars_gamma"])
        if "sam_step_size" in raw and "sam_step_size" in self.param_names and "sam_step_size" not in kw:
            kw["sam_step_size"] = float(raw["sam_step_size"])

        # Pass through explicit custom SpaceDim keys matching optimizer signature directly.
        for key, val in raw.items():
            if key not in kw and key in self.param_names and key != "betas":
                kw[key] = float(val)

        if "weight_decay" in self.param_names and "weight_decay" not in kw:
            kw["weight_decay"] = float(weight_decay)

        if self.param_names and not self.has_var_kw:
            kw = {k: v for k, v in kw.items() if k in self.param_names}
        return kw

    def build(self, params_or_groups: Any, **extra: Any) -> torch.optim.Optimizer:
        """Instantiate the underlying PyTorch/HeavyBall optimizer."""
        if extra:
            allowed = (
                extra
                if (self.has_var_kw or not self.param_names)
                else {k: v for k, v in extra.items() if k in self.param_names}
            )
            return self.factory(params_or_groups, **allowed)
        return self.factory(params_or_groups)


def _find_torch_optim(name: str) -> type[torch.optim.Optimizer] | None:
    target = name.lower()
    for attr in dir(torch.optim):
        if attr.lower() == target:
            obj = getattr(torch.optim, attr)
            if inspect.isclass(obj) and issubclass(obj, torch.optim.Optimizer):
                return obj
    return None


def _import_heavyball() -> Any | None:
    try:
        return importlib.import_module("heavyball")
    except ImportError:
        return None


def _find_heavyball_optim(name: str) -> type[torch.optim.Optimizer] | None:
    hb = _import_heavyball()
    if hb is None:
        return None
    target = name.lower()
    for attr in dir(hb):
        if attr.lower() == target:
            obj = getattr(hb, attr)
            if inspect.isclass(obj) and issubclass(obj, torch.optim.Optimizer):
                return obj
    return None


def _spec_from_factory(
    name: str,
    factory: Callable[..., torch.optim.Optimizer],
    *,
    fixed_kwargs: dict[str, Any] | None = None,
    space: tuple[SpaceDim, ...] | None = None,
    needs_closure: bool | None = None,
    supports_multi_group: bool | None = None,
    storage: str | None = None,
    tune_weight_decay: bool = False,
    lr_only: bool = False,
) -> OptimizerSpec:
    param_names, defaults, has_var_kw = _signature_info(factory)
    fixed = dict(fixed_kwargs or {})
    norm_storage = normalize_storage(storage)
    st_kw = storage_kwargs(norm_storage)
    if st_kw:
        missing = [k for k in st_kw if k not in param_names and not has_var_kw]
        if missing:
            raise ValueError(
                f"Optimizer '{name}' does not support storage='{norm_storage}' "
                f"(missing parameter(s): {missing}). Use a HeavyBall optimizer such as 'hb:AdamW' or 'SOAP'."
            )
        fixed.update(st_kw)

    is_slab = _is_slab_optimizer(factory)

    # HeavyBall 2.x/3.x defaulted warmup_steps=100; disable when exposed.
    if "warmup_steps" in param_names and "warmup_steps" not in fixed and factory.__module__.startswith("heavyball"):
        fixed["warmup_steps"] = 0

    if name.lower().endswith("lbfgs"):
        fixed.setdefault("max_iter", 1)
        fixed.setdefault("history_size", 10)
        fixed.setdefault("line_search_fn", None)

    if not has_var_kw:
        fixed = {k: v for k, v in fixed.items() if k in param_names}

    inferred_space = (
        space
        if space is not None
        else _infer_space(name, param_names, defaults, fixed, tune_weight_decay=tune_weight_decay, lr_only=lr_only)
    )
    closure = _detect_closure(factory, name, defaults) if needs_closure is None else needs_closure
    multi_group = ((not closure) and (not is_slab)) if supports_multi_group is None else supports_multi_group

    return OptimizerSpec(
        name=name,
        factory=factory,
        space=inferred_space,
        fixed_kwargs=fixed,
        needs_closure=closure,
        supports_multi_group=multi_group,
        is_slab=is_slab,
        storage=norm_storage,
        param_names=param_names,
        defaults=defaults,
        has_var_kw=has_var_kw,
        explicit_space=space is not None,
    )


def resolve_optimizer(
    opt: str | type[torch.optim.Optimizer] | Callable[..., torch.optim.Optimizer] | OptimizerSpec,
    *,
    weight_decay: float = 0.0,
    storage: str | None = None,
    space: tuple[SpaceDim, ...] | None = None,
    fixed_kwargs: dict[str, Any] | None = None,
    tune_weight_decay: bool = False,
    lr_only: bool = False,
) -> OptimizerSpec:
    """Resolve a name, class, callable, or ``OptimizerSpec`` into a normalized spec."""
    norm_storage = normalize_storage(storage)
    extra_fixed = dict(fixed_kwargs or {})
    if weight_decay:
        extra_fixed.setdefault("weight_decay", weight_decay)

    if isinstance(opt, OptimizerSpec):
        needs_wd_dim = (
            tune_weight_decay
            and space is None
            and "weight_decay" in opt.param_names
            and "weight_decay" not in opt.fixed_kwargs
            and "weight_decay" not in extra_fixed
            and not any(d.name == "weight_decay" for d in opt.space)
        )
        needs_lr_trim = lr_only and space is None and any(d.name not in ("lr", "weight_decay") for d in opt.space)
        if norm_storage == opt.storage and not extra_fixed and space is None and not needs_wd_dim and not needs_lr_trim:
            return opt
        merged_fixed = dict(opt.fixed_kwargs)
        merged_fixed.update(extra_fixed)
        if lr_only and opt.name.lower() in ("sgdm", "momentum"):
            merged_fixed.setdefault("momentum", 0.9)
        eff_space = space
        if eff_space is None and opt.explicit_space and not lr_only:
            eff_space = (*opt.space, SpaceDim("weight_decay", 1e-5, 1e-1, log=True)) if needs_wd_dim else opt.space
        return _spec_from_factory(
            opt.name,
            opt.factory,
            fixed_kwargs=merged_fixed,
            space=eff_space,
            needs_closure=opt.needs_closure,
            supports_multi_group=opt.supports_multi_group,
            storage=norm_storage if storage is not None else opt.storage,
            tune_weight_decay=tune_weight_decay,
            lr_only=lr_only,
        )

    if callable(opt):
        name = getattr(opt, "__name__", repr(opt))
        return _spec_from_factory(
            name,
            opt,
            fixed_kwargs=extra_fixed,
            space=space,
            storage=norm_storage,
            tune_weight_decay=tune_weight_decay,
            lr_only=lr_only,
        )

    if not isinstance(opt, str):
        raise TypeError(f"Unsupported optimizer specification: {type(opt)!r}")

    label = opt.strip()
    raw_name = label

    # Explicit namespace prefix: torch:AdamW, hb:AdamW, heavyball:SOAP, pkg.mod:Class
    if ":" in raw_name:
        mod_name, attr_name = raw_name.split(":", 1)
        mlow = mod_name.lower()
        if mlow == "torch":
            factory = _find_torch_optim(attr_name)
            if factory is None:
                raise ValueError(f"Unknown torch.optim optimizer '{attr_name}'.")
            return _spec_from_factory(
                label,
                factory,
                fixed_kwargs=extra_fixed,
                space=space,
                storage=norm_storage,
                tune_weight_decay=tune_weight_decay,
                lr_only=lr_only,
            )
        if mlow in ("hb", "heavyball"):
            factory = _find_heavyball_optim(attr_name)
            if factory is None:
                raise ImportError(f"Optimizer '{label}' requires HeavyBall to be installed and define '{attr_name}'.")
            return _spec_from_factory(
                label,
                factory,
                fixed_kwargs=extra_fixed,
                space=space,
                storage=norm_storage,
                tune_weight_decay=tune_weight_decay,
                lr_only=lr_only,
            )
        mod = importlib.import_module(mod_name)
        factory = getattr(mod, attr_name)
        return _spec_from_factory(
            label,
            factory,
            fixed_kwargs=extra_fixed,
            space=space,
            storage=norm_storage,
            tune_weight_decay=tune_weight_decay,
            lr_only=lr_only,
        )

    # Prefix modifiers (e.g. cautious-AdamW, mars-AdamW)
    modifiers: set[str] = set()
    changed = True
    while changed:
        changed = False
        for prefix, tag in (("cautious-", "caution"), ("mars-", "mars")):
            if raw_name.lower().startswith(prefix):
                raw_name = raw_name[len(prefix) :]
                modifiers.add(tag)
                changed = True

    if modifiers:
        # HeavyBall 4.0 exposes dedicated facade classes (e.g. CautiousAdamW, MARSAdamW).
        if modifiers == {"caution"}:
            cls = _find_heavyball_optim(f"Cautious{raw_name}")
            if cls is not None:
                return _spec_from_factory(
                    label,
                    cls,
                    fixed_kwargs=extra_fixed,
                    space=space,
                    storage=norm_storage,
                    tune_weight_decay=tune_weight_decay,
                    lr_only=lr_only,
                )
            extra_fixed["caution"] = True
        elif modifiers == {"mars"}:
            cls = _find_heavyball_optim(f"MARS{raw_name}")
            if cls is not None:
                return _spec_from_factory(
                    label,
                    cls,
                    fixed_kwargs=extra_fixed,
                    space=space,
                    storage=norm_storage,
                    tune_weight_decay=tune_weight_decay,
                    lr_only=lr_only,
                )
            extra_fixed["mars"] = True
        else:
            if "caution" in modifiers:
                extra_fixed["caution"] = True
            if "mars" in modifiers:
                extra_fixed["mars"] = True

    low = raw_name.lower()
    if norm_storage == "float32" and not modifiers:
        wd_dim = (
            (SpaceDim("weight_decay", 1e-5, 1e-1, log=True),)
            if (tune_weight_decay and "weight_decay" not in extra_fixed)
            else ()
        )
        if low == "sgd":
            extra_fixed.setdefault("momentum", 0.0)
            return _spec_from_factory(
                label,
                torch.optim.SGD,
                fixed_kwargs=extra_fixed,
                space=space if space is not None else (SpaceDim("lr", 1e-5, 1e2, log=True), *wd_dim),
                storage=norm_storage,
                tune_weight_decay=tune_weight_decay,
                lr_only=lr_only,
            )
        if low in ("sgdm", "momentum"):
            if lr_only:
                extra_fixed.setdefault("momentum", 0.9)
            default_sgdm_space = (
                (SpaceDim("lr", 1e-5, 1e2, log=True), *wd_dim)
                if lr_only
                else (
                    SpaceDim("lr", 1e-5, 1e2, log=True),
                    SpaceDim("1mbeta1", 1e-3, 1.0, log=True),
                    *wd_dim,
                )
            )
            return _spec_from_factory(
                label,
                torch.optim.SGD,
                fixed_kwargs=extra_fixed,
                space=space if space is not None else default_sgdm_space,
                storage=norm_storage,
                tune_weight_decay=tune_weight_decay,
                lr_only=lr_only,
            )

    # Prefer HeavyBall when storage != float32, modifier prefixes are used, or for bare "Muon"
    # (torch.optim.Muon rejects 1D parameters whereas HeavyBall Muon routes 2D->Muon and 1D->AdamW).
    prefer_hb = norm_storage != "float32" or bool(modifiers) or low == "muon"
    if prefer_hb:
        hb_cls = _find_heavyball_optim(raw_name)
        if hb_cls is not None:
            return _spec_from_factory(
                label,
                hb_cls,
                fixed_kwargs=extra_fixed,
                space=space,
                storage=norm_storage,
                tune_weight_decay=tune_weight_decay,
                lr_only=lr_only,
            )
        torch_cls = _find_torch_optim(raw_name)
        if torch_cls is not None:
            return _spec_from_factory(
                label,
                torch_cls,
                fixed_kwargs=extra_fixed,
                space=space,
                storage=norm_storage,
                tune_weight_decay=tune_weight_decay,
                lr_only=lr_only,
            )
    else:
        torch_cls = _find_torch_optim(raw_name)
        if torch_cls is not None:
            return _spec_from_factory(
                label,
                torch_cls,
                fixed_kwargs=extra_fixed,
                space=space,
                storage=norm_storage,
                tune_weight_decay=tune_weight_decay,
                lr_only=lr_only,
            )
        hb_cls = _find_heavyball_optim(raw_name)
        if hb_cls is not None:
            return _spec_from_factory(
                label,
                hb_cls,
                fixed_kwargs=extra_fixed,
                space=space,
                storage=norm_storage,
                tune_weight_decay=tune_weight_decay,
                lr_only=lr_only,
            )

    # Check if dtype alias accidentally passed as optimizer? No, raise helpful error.
    raise ValueError(
        f"Unknown optimizer '{label}'. Provide a torch.optim name, HeavyBall name, "
        f"'torch:Class' / 'hb:Class' / 'module:Class' path, or OptimizerSpec "
        f"(available dtypes: {dtype_name(resolve_dtype('fp32'))} etc.)."
    )
