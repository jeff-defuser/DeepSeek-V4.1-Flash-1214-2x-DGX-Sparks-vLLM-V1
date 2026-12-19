"""
Surgical V3-DSV41 — Milestone M4 Directives (M4-1..M4-3) & Dynamic-K Gearbox Unit / Z3 Tests
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import z3

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "vllm_ext"))
sys.path.insert(0, str(PROJECT_ROOT / "hooks"))

import dspark_dynamic_k as ddk
import dsv41_odirect_loader as odl


def test_z3_dynamic_k_gearbox_hybrid_verify_cap() -> None:
    """Formal Z3 proof that every active Dynamic-K schedule tier stays within M <= 24 hybrid cap."""
    c = z3.Int("c")
    k = z3.If(
        z3.And(c >= 1, c <= 2),
        5,
        z3.If(z3.And(c >= 3, c <= 4), 3, 0),
    )
    verify_m = c * (1 + k)

    # Whenever k > 0 (speculative verification active), total verify tokens MUST satisfy 1 <= M <= 24
    s = z3.Solver()
    s.add(c >= 1, c <= 256, k > 0)
    s.add(z3.Or(verify_m < 1, verify_m > ddk.HYBRID_VERIFY_TOKEN_CAP))
    assert s.check() == z3.unsat, f"Counterexample violating hybrid M<=24 cap: {s.model()}"

    # Whenever c >= 5, k MUST be 0 (speculation bypassed)
    s2 = z3.Solver()
    s2.add(c >= 5, c <= 256, k != 0)
    assert s2.check() == z3.unsat


def test_dynamic_k_schedule_and_builder() -> None:
    assert ddk.dynamic_k_for_concurrency(1) == 5
    assert ddk.dynamic_k_for_concurrency(2) == 5
    assert ddk.dynamic_k_for_concurrency(3) == 3
    assert ddk.dynamic_k_for_concurrency(4) == 3
    assert ddk.dynamic_k_for_concurrency(5) == 0
    assert ddk.dynamic_k_for_concurrency(16) == 0

    cfg = ddk.build_dspark_speculative_config_dict()
    assert cfg["method"] == "dspark"
    assert cfg["num_speculative_tokens"] == 5
    assert cfg["kv_cache_dtype"] == "bfloat16"
    assert cfg["num_speculative_tokens_per_batch_size"] == [[1, 2, 5], [3, 4, 3], [5, 256, 0]]

    # Over-budget schedule (e.g., c=4 with k=6 -> M=28 > 24) must fail loud!
    with pytest.raises(ValueError, match="HYBRID_VERIFY_TOKEN_CAP"):
        ddk.build_dspark_speculative_config_dict(schedule=[(1, 4, 6)])


def test_directive_m4_3_tensor_name_mappings() -> None:
    # Layer 20 compressor wkv -> fused_wkv_wgate
    assert (
        odl.map_dsv41_tensor_name("layers.20.attn.compressor.wkv.weight", is_vl=True, is_dspark=False)
        == "language_model.model.layers.20.attn.compressor.fused_wkv_wgate.weight"
    )
    # Engram resident projections
    assert (
        odl.map_dsv41_tensor_name("layers.1.engram.wkv.weight", is_vl=True, is_dspark=False)
        == "language_model.model.layers.1.engram.wkv.weight"
    )
    assert (
        odl.map_dsv41_tensor_name("layers.14.engram.wkv.scale", is_vl=True, is_dspark=False)
        == "language_model.model.layers.14.engram.wkv.weight_scale_inv"
    )
    # Backbone & DSpark experts and heads
    assert (
        odl.map_dsv41_tensor_name("embed.weight", is_vl=True, is_dspark=False)
        == "language_model.model.embed_tokens.weight"
    )
    assert (
        odl.map_dsv41_tensor_name("head.weight", is_vl=True, is_dspark=False)
        == "language_model.lm_head.weight"
    )
    assert (
        odl.map_dsv41_tensor_name("mtp.2.confidence_head.proj.weight", is_vl=False, is_dspark=True)
        == "model.confidence_head.proj.weight"
    )
    assert (
        odl.map_dsv41_tensor_name("mtp.0.ffn.experts.w13_weight", is_vl=False, is_dspark=True)
        == "model.layers.0.ffn.experts.w13_weight"
    )
    # Vision & image tokens stay top-level for VL
    assert odl.map_dsv41_tensor_name("image_start", is_vl=True, is_dspark=False) == "image_start"
    assert (
        odl.map_dsv41_tensor_name("vision.blocks.0.attn.wqkv.weight", is_vl=True, is_dspark=False)
        == "vision.blocks.0.attn.wqkv.weight"
    )


def test_directive_m4_1_no_shared_experts_call_in_apply_source() -> None:
    """Static regression guard ensuring Directive M4-1 never regresses."""
    src = (PROJECT_ROOT / "vllm_ext" / "surgical_moe_quant.py").read_text()
    assert "def topk_indices_dtype(self)" in src
    assert "return torch.int32" in src
    assert "shared_experts(sx_in)" not in src
    assert "override_quantization_method" in src


def test_directive_m4_2_nvme_engram_zero_vram_source_contract() -> None:
    """Static contract verification for NVMeEngramEmbedding & fail-loud capture guard."""
    src = (PROJECT_ROOT / "vllm_ext" / "engram_nvme_layer.py").read_text()
    assert "class NVMeEngramEmbedding" in src
    assert "def install_nvme_engram_patch" in src
    assert "def collapse_huge_pages(self) -> None:" in src
    assert "is_current_stream_capturing()" in src
    assert "eager_break_during_capture" in src
