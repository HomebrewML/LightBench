"""Tests for optimizer resolution, compact search spaces, and batched HPO engine."""

from __future__ import annotations

import pytest
import torch

import lightbench
from lightbench.hpo import HPOConfig, evaluate_probe
from lightbench.optim import resolve_optimizer
from lightbench.task import get_template


def test_compact_search_spaces() -> None:
    sgd = resolve_optimizer("SGD")
    assert [d.name for d in sgd.space] == ["lr"]
    assert sgd.supports_multi_group and not sgd.needs_closure

    sgdm = resolve_optimizer("SGDM")
    assert [d.name for d in sgdm.space] == ["lr", "1mbeta1"]

    adamw = resolve_optimizer("AdamW")
    assert [d.name for d in adamw.space] == ["lr", "1mbeta1", "1mbeta2"]

    lbfgs = resolve_optimizer("LBFGS")
    assert [d.name for d in lbfgs.space] == ["lr"]
    assert lbfgs.needs_closure and not lbfgs.supports_multi_group

    # Custom optimizer class inferred directly from __init__ signature.
    custom = resolve_optimizer(torch.optim.Adagrad)
    assert [d.name for d in custom.space] == ["lr"]


def test_heavyball_resolution() -> None:
    pytest.importorskip("heavyball")
    soap = resolve_optimizer("SOAP")
    assert soap.fixed_kwargs.get("warmup_steps") == 0
    assert "1mshampoo_beta" in [d.name for d in soap.space]

    cautious = resolve_optimizer("cautious-AdamW")
    assert cautious.fixed_kwargs.get("caution") is True


def test_resolve_dtype_aliases() -> None:
    assert lightbench.resolve_dtype("bf16") is torch.bfloat16
    assert lightbench.resolve_dtype("bfloat16") is torch.bfloat16
    assert lightbench.resolve_dtype("fp16") is torch.float16
    assert lightbench.resolve_dtype("fp32") is torch.float32
    assert lightbench.resolve_dtype("fp64") is torch.float64
    assert lightbench.resolve_dtype(torch.float16) is torch.float16
    assert lightbench.resolve_dtype(None) is None
    with pytest.raises(ValueError):
        lightbench.resolve_dtype("int999")
    with pytest.raises(TypeError):
        lightbench.resolve_dtype(object())


def test_hpo_instant_win_and_warm_start() -> None:
    tpl = get_template("ill_conditioned", 0.0, "cpu", torch.float32, seed=0)
    spec = resolve_optimizer("AdamW")
    hpo = HPOConfig(explore_configs=12, warm_configs=4, zoom_configs=6, check_every=16)
    rec = evaluate_probe(spec, tpl, steps=256, hpo=hpo, seed=0)
    assert rec.solved is True
    assert rec.progress == 1.0
    assert rec.best_metric <= tpl.target_metric
    assert rec.hparams

    # Warm-start should solve quickly on nearby difficulty.
    tpl2 = get_template("ill_conditioned", 0.1, "cpu", torch.float32, seed=0)
    rec2 = evaluate_probe(spec, tpl2, steps=256, hpo=hpo, warm_starts=[rec.hparams], seed=1)
    assert rec2.solved is True


def test_hpo_closure_fallback_lbfgs() -> None:
    tpl = get_template("ill_conditioned", 0.0, "cpu", torch.float32, seed=0)
    spec = resolve_optimizer("LBFGS")
    hpo = HPOConfig(explore_configs=4, warm_configs=0, zoom_configs=2, check_every=8)
    rec = evaluate_probe(spec, tpl, steps=64, hpo=hpo, seed=0)
    assert rec.solved is True


def test_hpo_heavyball_soap() -> None:
    pytest.importorskip("heavyball")
    tpl = get_template("rotated_quadratic", 0.2, "cpu", torch.float32, seed=0)
    spec = resolve_optimizer("SOAP")
    hpo = HPOConfig(explore_configs=8, warm_configs=0, zoom_configs=4, check_every=16)
    rec = evaluate_probe(spec, tpl, steps=256, hpo=hpo, seed=0)
    assert rec.progress > 0.2
