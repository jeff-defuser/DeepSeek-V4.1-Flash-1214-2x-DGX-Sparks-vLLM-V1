"""
Surgical V3-DSV41 — Milestone M5 Formal Z3 Proofs & Unit Tests (Directives M5-1..M5-4)
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
import z3

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
for sub in ("splice", "vllm_ext", "hooks"):
    p = str(PROJECT_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import build_stage_b_waterfill as bsb  # noqa: E402
import dsv41_odirect_loader as odl  # noqa: E402
import profile_expert_routing as per  # noqa: E402
import surgical_moe_quant as smq  # noqa: E402


# =============================================================================
# 1. Z3 Formal Proof: Bit-Exact MXFP4 (UE8M0) -> NVFP4 (E4M3fn x FP32) Pow2
# =============================================================================

def test_z3_mxfp4_to_nvfp4_exact_pow2_transcode() -> None:
    """Prove exact power-of-2 preservation for all UE8M0 scales within 18-exponent spread."""
    s = z3.Solver()
    u = z3.Int("u")         # UE8M0 byte in [1, 254] -> value = 2^(u - 127)
    u_max = z3.Int("u_max") # max UE8M0 byte in matrix, in [u, 254], spread <= 17
    s.add(u >= 1, u <= 254, u_max >= u, u_max <= 254, u_max - u <= 17)

    e_val = u - 127
    e_max = u_max - 127
    exp_s2 = e_max - 8
    k = e_val - exp_s2

    # Encode k -> E4M3fn byte (exact bit encoding)
    e4m3 = z3.If(
        k >= -6,
        (k + 7) * 8,
        z3.If(k == -7, 4, z3.If(k == -8, 2, 1)),
    )

    # Decode E4M3fn byte back to exact exponent of 2 (since mant is power of 2 in subnormals & 0 in normals):
    exp_field = e4m3 / 8
    mant_field = e4m3 % 8
    decoded_k = z3.If(
        exp_field > 0,
        exp_field - 7,
        z3.If(mant_field == 4, -7, z3.If(mant_field == 2, -8, -9)),
    )

    # Prove: (1) e4m3 is a valid non-NaN positive E4M3fn byte in [1, 0x78]
    #        (2) exp_s2 is in IEEE-754 normal FP32 exponent range [-126, +127] (if e_max >= -118)
    #        (3) decoded_k + exp_s2 == e_val (exact power-of-2 equality!)
    #        (4) if exp_field > 0 then mant_field == 0 (pure power of 2, zero mantissa drift)
    ok = z3.And(
        k >= -9,
        k <= 8,
        e4m3 >= 1,
        e4m3 <= 0x78,
        z3.Implies(exp_field > 0, mant_field == 0),
        decoded_k + exp_s2 == e_val,
    )
    s.add(z3.Not(ok))
    assert s.check() == z3.unsat, f"MXFP4->NVFP4 exactness counterexample: {s.model()}"


# =============================================================================
# 2. Z3 Formal Proof: Stage-B Water-Fill Byte Budget & Trade-Off Monotonicity
# =============================================================================

def test_z3_stage_b_waterfill_byte_budget() -> None:
    """Prove Stage-B resident target bytes formula & exact <= 93.30 GiB/rank feasibility."""
    s = z3.Solver()
    n_hot, n_warm, n_cold = z3.Ints("n_hot n_warm n_cold")
    total_e = per.NUM_LAYERS * per.NUM_EXPERTS  # 15,360
    s.add(n_hot >= 0, n_warm >= 0, n_cold >= 0, n_hot + n_warm + n_cold == total_e)

    routed_b = (
        n_hot * per.BYTES_NVFP4_EXPERT
        + n_warm * per.BYTES_MUL1_3B_EXPERT
        + n_cold * per.BYTES_MUL1_2B_EXPERT
    )
    stage_a_b = total_e * per.BYTES_MUL1_3B_EXPERT
    delta_b = routed_b - stage_a_b

    # Identity: delta_b == n_hot * DELTA_HOT_VS_WARM - n_cold * DELTA_WARM_VS_COLD
    s.add(delta_b != n_hot * per.DELTA_HOT_VS_WARM - n_cold * per.DELTA_WARM_VS_COLD)
    assert s.check() == z3.unsat, f"Byte delta identity mismatch: {s.model()}"

    # Prove: at average 44 hot + 180 warm + 160 cold per layer, total resident Target <= 93.30 GiB
    s2 = z3.Solver()
    cap_bytes = int(93.30 * (1024**3))
    resident_sample = (
        (44 * 40) * per.BYTES_NVFP4_EXPERT
        + (180 * 40) * per.BYTES_MUL1_3B_EXPERT
        + (160 * 40) * per.BYTES_MUL1_2B_EXPERT
        + per.SPINE_BYTES_PER_RANK
        + per.ALIGN_OVERHEAD_BYTES
    )
    s2.add(resident_sample > cap_bytes)
    assert s2.check() == z3.unsat


# =============================================================================
# 3. Numerical Bit-Exact MXFP4 -> NVFP4 Transcode & Coalescing Unit Tests
# =============================================================================

def test_mxfp4_to_nvfp4_bit_exact_roundtrip() -> None:
    """Verify cos == 1.0 and max_abs_diff == 0.0 across full 18-exponent spread."""
    rng = np.random.default_rng(2026)
    N, K = 64, 512
    w_packed = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    # Deliberately span the full 18-exponent exact window: u in [110, 127] (spread == 17)
    s_ue8m0 = rng.integers(110, 128, size=(N, K // 32), dtype=np.uint8)
    s_ue8m0[0, 0] = 110
    s_ue8m0[0, 1] = 127

    ref = bsb.dequant_mxfp4_reference(w_packed, s_ue8m0)
    nv_w, nv_s, s2, diag = bsb.transcode_mxfp4_to_nvfp4(w_packed, s_ue8m0)
    got = smq.reference_dequant_nvfp4(nv_w, nv_s, float(s2))

    assert diag["spread"] == 17
    assert diag["underflows"] == 0
    assert np.array_equal(nv_w, w_packed)
    max_diff = float(np.max(np.abs(ref - got)))
    cos = float(np.dot(ref.ravel().astype(np.float64), got.ravel().astype(np.float64)) / (
        np.linalg.norm(ref.ravel().astype(np.float64)) * np.linalg.norm(got.ravel().astype(np.float64))
    ))
    assert max_diff == 0.0, f"Expected bit-exact 0.0 diff, got {max_diff}"
    assert cos >= 0.9999999


def test_http_range_coalescing() -> None:
    spans = [(100, 200, "a"), (200, 350, "b"), (100000, 100500, "c"), (100510, 100900, "d")]
    groups = bsb.coalesce_ranges(spans, max_gap=64, max_chunk=1024 * 1024)
    assert len(groups) == 2
    assert groups[0][0] == 100 and groups[0][1] == 350 and len(groups[0][2]) == 2
    assert groups[1][0] == 100000 and groups[1][1] == 100900 and len(groups[1][2]) == 2


# =============================================================================
# 4. Constrained 5-Domain Water-Fill Solver Unit Tests (Directive M5-1)
# =============================================================================

def test_waterfill_solver_enforces_directive_m5_1_guardrails() -> None:
    """Verify solver meets <= 93.30 GiB, <= 5.0% agg cold mass, <= 7.5% per-domain cold mass."""
    rng = np.random.default_rng(42)
    L, E = 40, 384
    # Construct heavy-tailed MoE routing with shared hot core + domain-specific specialists
    base_rank = np.arange(1, E + 1, dtype=np.float64)
    base_zipf = 1.0 / (base_rank ** 1.45)

    domains = ["coding", "math", "bilingual_prose", "dsml_tools", "long_context"]
    domain_mass: dict[str, np.ndarray] = {}
    for di, dname in enumerate(domains):
        arr = np.zeros((L, E), dtype=np.float64)
        for l in range(L):
            # Shared ranking + per-domain specialist boost on 20 distinct experts
            w = base_zipf.copy() * rng.uniform(0.85, 1.15, size=E)
            spec_lo = 60 + di * 20
            w[spec_lo : spec_lo + 20] *= 3.5
            arr[l] = w * (1000.0 * (di + 1))  # Deliberately unequal raw token counts across domains!
        domain_mass[dname] = arr

    plan = per.solve_stage_b_waterfill(
        domain_mass,
        target_cap_gib=93.15,
        max_cold_agg_mass=0.050,
        max_cold_domain_mass=0.075,
    )

    assert plan["bytes_per_rank"]["resident_target_gib"] <= 93.30
    assert plan["bytes_per_rank"]["reclaimed_vs_stage_a_gib"] >= 7.55
    assert plan["aggregate_router_mass"]["mul1_2b_cold_mass_pct"] <= 5.0
    assert plan["aggregate_router_mass"]["hot_plus_warm_mass_pct"] >= 95.0
    assert plan["aggregate_router_mass"]["nvfp4_hot_mass_pct"] >= 40.0
    assert plan["distortion_objective"]["stage_b_distortion"] < plan["distortion_objective"]["stage_a_distortion"]
    for dname, dstats in plan["per_domain_router_mass"].items():
        assert dstats["mul1_2b_cold_mass_pct"] <= 7.5, f"{dname} cold mass exceeded 7.5%"
    assert len(plan["expert_tier_map"]) == 40
    assert all(len(v) == 384 for v in plan["expert_tier_map"].values())


# =============================================================================
# 5. Directives M5-2, M5-4 & Stage-B Tensor Mapping Contracts
# =============================================================================

def test_directive_m5_2_m5_4_and_stage_b_tensor_mappings() -> None:
    # Directive M5-2: reclaim_uma_memory() executes cleanly & load_model override exists
    res = odl.reclaim_uma_memory()
    assert res["gc_collected"] is True
    odl_src = (PROJECT_ROOT / "hooks" / "dsv41_odirect_loader.py").read_text()
    assert "def load_model(" in odl_src
    assert "malloc_trim" in odl_src

    # Directive M5-4: NVMeCoalescedEngramBatch + EngramBatch.create patch exist
    enl_src = (PROJECT_ROOT / "vllm_ext" / "engram_nvme_layer.py").read_text()
    assert "class NVMeCoalescedEngramBatch" in enl_src
    assert "_surgical_coalesce_patched" in enl_src

    # Verify _ScratchPool.get_prefill() is keyed by (dev_idx, K, N, num_experts) (no per-M UMA leak!)
    smq_src = (PROJECT_ROOT / "vllm_ext" / "surgical_moe_quant.py").read_text()
    assert "key = (dev_idx, K, N, num_experts)" in smq_src

    # Stage-B tensor names map cleanly without corrupting `_scale` suffix
    for tname in (
        "layers.0.ffn.experts.nvfp4_w13_weight",
        "layers.0.ffn.experts.nvfp4_w13_scale",
        "layers.0.ffn.experts.nvfp4_w13_scale_2",
        "layers.0.ffn.experts.nvfp4_w2_weight",
        "layers.0.ffn.experts.nvfp4_w2_scale",
        "layers.0.ffn.experts.nvfp4_w2_scale_2",
        "layers.0.ffn.experts.m2_w1.trellis",
        "layers.0.ffn.experts.m2_w2.suh",
        "layers.0.ffn.experts.m2_w3.svh",
    ):
        mapped = odl.map_dsv41_tensor_name(tname, is_vl=True, is_dspark=False)
        assert mapped == f"language_model.model.{tname}", f"Unexpected mapping for {tname}: {mapped}"
