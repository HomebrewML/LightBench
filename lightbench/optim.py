"""Optimizer resolution and compact hyperparameter search-space inference."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from lightbench.types import SpaceDim

_PREFIX_FLAGS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("cautious-", {"caution": True}),
    ("mars-", {"mars": True}),
)


def _signature_info(factory: Callable[..., Any]) -> tuple[frozenset[str], dict[str, Any], bool]:
    target = factory.__init__ if inspect.isclass(factory) else factory
    sig = inspect.signature(target)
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


def _infer_space(
    name: str,
    param_names: frozenset[str],
    defaults: dict[str, Any],
    fixed_kwargs: dict[str, Any],
) -> tuple[SpaceDim, ...]:
    dims: list[SpaceDim] = []
    if "lr" in param_names and "lr" not in fixed_kwargs:
        if name.lower() == "lbfgs":
            dims.append(SpaceDim("lr", 1e-3, 1e1, log=True))
        else:
            dims.append(SpaceDim("lr", 1e-5, 1e2, log=True))

    if "betas" in param_names and "betas" not in fixed_kwargs:
        dims.append(SpaceDim("1mbeta1", 1e-3, 1.0, log=True))
        dims.append(SpaceDim("1mbeta2", 1e-5, 1.0, log=True))
    else:
        if (
            "beta" in param_names
            and "beta" not in fixed_kwargs
            or "momentum" in param_names
            and "momentum" not in fixed_kwargs
        ):
            dims.append(SpaceDim("1mbeta1", 1e-3, 1.0, log=True))
        if "alpha" in param_names and "alpha" not in fixed_kwargs:
            dims.append(SpaceDim("1mbeta2", 1e-5, 1.0, log=True))

    if "shampoo_beta" in param_names and "shampoo_beta" not in fixed_kwargs:
        dims.append(SpaceDim("1mshampoo_beta", 1e-4, 1.0, log=True))
    if "precond_lr" in param_names and "precond_lr" not in fixed_kwargs:
        dims.append(SpaceDim("precond_lr", 1e-3, 1.0, log=True))

    if not dims:
        dims.append(SpaceDim("lr", 1e-5, 1e2, log=True))
    return tuple(dims)


def _detect_closure(factory: Callable[..., Any], name: str, defaults: dict[str, Any]) -> bool:
    lname = name.lower()
    if lname == "lbfgs" or "sam" in lname:
        return True
    if defaults.get("hessian_approx") is True:
        return True
    cls_attr = getattr(factory, "hessian_approx", None)
    return cls_attr is True


@dataclass(frozen=True, slots=True)
class OptimizerSpec:
    """Normalized specification of an optimizer and its compact search space."""

    name: str
    factory: Callable[..., torch.optim.Optimizer]
    space: tuple[SpaceDim, ...]
    fixed_kwargs: dict[str, Any] = field(default_factory=dict)
    needs_closure: bool = False
    supports_multi_group: bool = True
    param_names: frozenset[str] = field(default_factory=frozenset)
    has_var_kw: bool = False

    def to_group_kwargs(self, raw: dict[str, float], weight_decay: float = 0.0) -> dict[str, Any]:
        """Convert canonical search-space values into optimizer constructor/param_group kwargs."""
        kw: dict[str, Any] = dict(self.fixed_kwargs)

        if "lr" in raw and ("lr" in self.param_names or not self.param_names):
            kw["lr"] = float(raw["lr"])

        if "betas" in self.param_names and "betas" not in kw:
            b1 = 1.0 - float(raw.get("1mbeta1", 0.1))
            b2 = 1.0 - float(raw.get("1mbeta2", 0.01))
            kw["betas"] = (max(0.0, min(1.0 - 1e-7, b1)), max(0.0, min(1.0 - 1e-7, b2)))
        else:
            if "1mbeta1" in raw:
                b1 = max(0.0, min(1.0 - 1e-7, 1.0 - float(raw["1mbeta1"])))
                if "beta" in self.param_names and "beta" not in kw:
                    kw["beta"] = b1
                elif "momentum" in self.param_names and "momentum" not in kw:
                    kw["momentum"] = b1
            if "1mbeta2" in raw and "alpha" in self.param_names and "alpha" not in kw:
                kw["alpha"] = max(0.0, min(1.0 - 1e-7, 1.0 - float(raw["1mbeta2"])))

        if "1mshampoo_beta" in raw and "shampoo_beta" in self.param_names and "shampoo_beta" not in kw:
            kw["shampoo_beta"] = max(0.0, min(1.0 - 1e-7, 1.0 - float(raw["1mshampoo_beta"])))

        if "precond_lr" in raw and "precond_lr" in self.param_names and "precond_lr" not in kw:
            kw["precond_lr"] = float(raw["precond_lr"])

        if "weight_decay" in self.param_names and "weight_decay" not in kw:
            kw["weight_decay"] = float(weight_decay)

        if self.param_names and not self.has_var_kw:
            kw = {k: v for k, v in kw.items() if k in self.param_names}
        return kw

    def build(self, params_or_groups: Any, **extra: Any) -> torch.optim.Optimizer:
        """Instantiate the underlying PyTorch optimizer."""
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


def _spec_from_factory(
    name: str,
    factory: Callable[..., torch.optim.Optimizer],
    *,
    fixed_kwargs: dict[str, Any] | None = None,
    space: tuple[SpaceDim, ...] | None = None,
    needs_closure: bool | None = None,
    supports_multi_group: bool | None = None,
) -> OptimizerSpec:
    param_names, defaults, has_var_kw = _signature_info(factory)
    fixed = dict(fixed_kwargs or {})

    # HeavyBall defaults warmup_steps=100 on several optimizers; disable for short benchmarks.
    if "warmup_steps" in param_names and "warmup_steps" not in fixed and factory.__module__.startswith("heavyball"):
        fixed["warmup_steps"] = 0

    if name.lower() == "lbfgs":
        fixed.setdefault("max_iter", 1)
        fixed.setdefault("history_size", 10)
        fixed.setdefault("line_search_fn", None)

    # Filter fixed kwargs to accepted params unless **kwargs exists.
    if not has_var_kw:
        fixed = {k: v for k, v in fixed.items() if k in param_names}

    inferred_space = space if space is not None else _infer_space(name, param_names, defaults, fixed)
    closure = _detect_closure(factory, name, defaults) if needs_closure is None else needs_closure
    multi_group = (not closure) if supports_multi_group is None else supports_multi_group

    return OptimizerSpec(
        name=name,
        factory=factory,
        space=inferred_space,
        fixed_kwargs=fixed,
        needs_closure=closure,
        supports_multi_group=multi_group,
        param_names=param_names,
        has_var_kw=has_var_kw,
    )


def resolve_optimizer(
    opt: str | type[torch.optim.Optimizer] | Callable[..., torch.optim.Optimizer] | OptimizerSpec,
    *,
    weight_decay: float = 0.0,
) -> OptimizerSpec:
    """Resolve a name, class, callable, or ``OptimizerSpec`` into a normalized spec."""
    if isinstance(opt, OptimizerSpec):
        return opt

    if callable(opt):
        name = getattr(opt, "__name__", repr(opt))
        fixed = {"weight_decay": weight_decay} if weight_decay else {}
        return _spec_from_factory(name, opt, fixed_kwargs=fixed)

    if not isinstance(opt, str):
        raise TypeError(f"Unsupported optimizer specification: {type(opt)!r}")

    label = opt.strip()
    raw_name = label
    extra_fixed: dict[str, Any] = {}
    if weight_decay:
        extra_fixed["weight_decay"] = weight_decay

    # Prefix modifiers (e.g., cautious-AdamW, mars-SOAP)
    changed = True
    while changed:
        changed = False
        for prefix, flags in _PREFIX_FLAGS:
            if raw_name.lower().startswith(prefix):
                raw_name = raw_name[len(prefix) :]
                extra_fixed.update(flags)
                changed = True

    # Explicit dotted import path: module.sub:Class
    if ":" in raw_name:
        mod_name, attr_name = raw_name.split(":", 1)
        if mod_name.lower() in ("hb", "heavyball"):
            hb = _import_heavyball()
            if hb is None:
                raise ImportError(f"Optimizer '{label}' requires HeavyBall to be installed.")
            factory = getattr(hb, attr_name)
            return _spec_from_factory(label, factory, fixed_kwargs=extra_fixed)
        mod = importlib.import_module(mod_name)
        factory = getattr(mod, attr_name)
        return _spec_from_factory(label, factory, fixed_kwargs=extra_fixed)

    low = raw_name.lower()
    if low == "sgd" and not extra_fixed.get("caution") and not extra_fixed.get("mars"):
        extra_fixed["momentum"] = 0.0
        return _spec_from_factory(
            label,
            torch.optim.SGD,
            fixed_kwargs=extra_fixed,
            space=(SpaceDim("lr", 1e-5, 1e2, log=True),),
        )
    if low in ("sgdm", "momentum"):
        return _spec_from_factory(
            label,
            torch.optim.SGD,
            fixed_kwargs=extra_fixed,
            space=(
                SpaceDim("lr", 1e-5, 1e2, log=True),
                SpaceDim("1mbeta1", 1e-3, 1.0, log=True),
            ),
        )

    # Prefer torch.optim for standard built-ins unless prefixed with HeavyBall modifiers.
    if not any(k in extra_fixed for k in ("caution", "mars")):
        torch_cls = _find_torch_optim(raw_name)
        if torch_cls is not None:
            return _spec_from_factory(label, torch_cls, fixed_kwargs=extra_fixed)

    hb = _import_heavyball()
    if hb is not None:
        for attr in dir(hb):
            if attr.lower() == low:
                obj = getattr(hb, attr)
                if inspect.isclass(obj) and issubclass(obj, torch.optim.Optimizer):
                    return _spec_from_factory(label, obj, fixed_kwargs=extra_fixed)

    # Fallback to torch.optim even with flags? Raise clear error instead.
    raise ValueError(
        f"Unknown optimizer '{label}'. Provide a torch.optim name, HeavyBall name, "
        f"'module:Class' path, or OptimizerSpec."
    )
