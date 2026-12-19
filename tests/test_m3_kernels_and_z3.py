"""
Surgical V3-DSV41 — Milestone M3 Formal Z3 Proofs & Directive 3/4 Unit Test Suite
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Proves & tests:
  1. Z3 Proof: 128B SMEM XOR swizzle (c_phys = c ^ (r & 7)) has ZERO bank conflicts across
     all 32 warp lanes for vertical m16n8k32 loads, horizontal 16B stores, and byte injectivity.
  2. Z3 Proof: MUL1 K=3 and K=2 tail-biting trellis bit-window unpack across all 32 lanes
     always spans <= 2 consecutive uint32 words, wraps cleanly in-bounds, and stays within 64b.
  3. Z3 Proof: 3-instruction uint64 LUT E2M1 FP4 decode matches all 16 OCP E2M1 FP16 bit patterns.
  4. Z3 Proof: Dynamic top_k (1..12) x M (1..24) hybrid workspace metadata & buffer non-overlap.
  5. Directive 3: Active-inference APST keepalive window fires during active inference and drops
     to EXACTLY 0 background SSD reads when idle beyond the active window.
  6. Directive 4: O_DIRECT loader DSpark context_wkv_proj slice extraction ([1280:1792] / [40:56]),
     .scale -> .weight_scale_inv, .gate.bias -> .gate.e_score_correction_bias, VL language_model.
     prefixing, and strict unloaded-parameter completeness guard.
  7. Clean-room surgical_moe_quant tier table & clamped SwiGLU (swiglu_limit=10.0) reference checks.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import time

import numpy as np
import pytest
import z3

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
for sub in ("vllm_ext", "hooks", "splice"):
    p = str(PROJECT_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import dsv41_odirect_loader as odl  # noqa: E402
import engram_nvme_layer as enl  # noqa: E402
import pack_engram_tp2 as pe  # noqa: E402
import surgical_moe_quant as smq  # noqa: E402


# =============================================================================
# 1. Z3 Proof: Bank-Conflict-Free 128B SMEM XOR Swizzle (Prefill TensorCore)
# =============================================================================

def test_z3_smem_xor_swizzle_bank_conflict_free() -> None:
    """Prove 0 bank conflicts for all 32 lanes in vertical m16n8k32 reads & horizontal 16B writes."""
    # Lemma A: Vertical warp load (32 lanes: group_id = l >> 2 in 0..7, tid_g = l & 3 in 0..3)
    # Every lane reads u32_col = ku + tid_g (for any ku in {0, 4, 8, 12, 16, 20, 24, 28})
    # at row = row_base + group_id (row_base multiple of 8).
    # Bank = ((row << 5) + (((u32_col >> 2) ^ (row & 7)) << 2) + (u32_col & 3)) % 32
    s_v = z3.Solver()
    l1, l2 = z3.BitVecs("l1 l2", 8)
    ku = z3.BitVec("ku", 8)
    row_base = z3.BitVec("row_base", 8)
    s_v.add(z3.ULE(l1, 31), z3.ULE(l2, 31), l1 != l2)
    s_v.add((ku & 3) == 0, z3.ULE(ku, 28))
    s_v.add((row_base & 7) == 0, z3.ULE(row_base, 56))

    def bank_of(lane: z3.BitVecRef) -> z3.BitVecRef:
        g = z3.LShR(lane, 2)
        t = lane & 3
        r = row_base + g
        u32_col = ku + t
        c_phys = z3.LShR(u32_col, 2) ^ (r & 7)
        u32_off = (r << 5) | (c_phys << 2) | (u32_col & 3)
        return u32_off & 31

    s_v.add(bank_of(l1) == bank_of(l2))
    assert s_v.check() == z3.unsat, f"Vertical bank conflict counterexample: {s_v.model()}"

    # Lemma B: Horizontal 16-byte chunk write bijection for any row r in [0..63]
    s_h = z3.Solver()
    r, c1, c2 = z3.BitVecs("r c1 c2", 8)
    s_h.add(z3.ULE(r, 63), z3.ULE(c1, 7), z3.ULE(c2, 7), c1 != c2)
    s_h.add((c1 ^ (r & 7)) == (c2 ^ (r & 7)))
    assert s_h.check() == z3.unsat, "Horizontal swizzle is not bijective!"

    # Lemma C: Byte-offset injectivity & strict [0, 8192) bounds
    s_b = z3.Solver()
    r1, b1, r2, b2 = z3.BitVecs("r1 b1 r2 b2", 16)
    s_b.add(z3.ULE(r1, 63), z3.ULE(r2, 63), z3.ULE(b1, 127), z3.ULE(b2, 127))
    off1 = (r1 << 7) | ((z3.LShR(b1, 4) ^ (r1 & 7)) << 4) | (b1 & 15)
    off2 = (r2 << 7) | ((z3.LShR(b2, 4) ^ (r2 & 7)) << 4) | (b2 & 15)
    collision = z3.And(z3.Or(r1 != r2, b1 != b2), off1 == off2)
    oob = z3.Or(z3.UGE(off1, 8192), z3.UGE(off2, 8192))
    s_b.add(z3.Or(collision, oob))
    assert s_b.check() == z3.unsat, f"Byte swizzle injectivity/bounds failed: {s_b.model()}"


# =============================================================================
# 2. Z3 Proof: MUL1 Trellis Bit-Window 2-Word Span & Wrap-Around Bounds
# =============================================================================

@pytest.mark.parametrize("k_bits", [2, 3])
def test_z3_mul1_trellis_bit_window_bounds_and_2word_span(k_bits: int) -> None:
    """Prove unpack_mul1_tile_8 spans <= 2 uint32 words, wraps in-bounds, and fits 64-bit shift."""
    words = k_bits * 8  # 16 for K=2, 24 for K=3
    s = z3.Solver()
    lane = z3.Int("lane")
    s.add(lane >= 0, lane < 32)

    t_offset = lane * 8
    b1 = (t_offset + 257) * k_bits
    b0 = b1 - 16
    b2 = b1 + 7 * k_bits
    i0 = b0 / 32
    i2 = (b2 - 1) / 32
    s2 = (-b2) % 32

    idx0 = z3.If(i0 >= words, i0 - words, i0)
    idx2 = z3.If(i2 >= words, i2 - words, i2)

    # All 8 windows fit inside merged = (a << 32) | b, max shift = s2 + 7 * k_bits + 16 <= 64
    ok = z3.And(
        i2 >= i0,
        i2 - i0 <= 1,
        idx0 >= 0,
        idx0 < words,
        idx2 >= 0,
        idx2 < words,
        s2 >= 0,
        s2 < 32,
        s2 + 7 * k_bits + 16 <= 64,
        # When i0 == i2, entire span must reside in the low 32-bit word b
        z3.Implies(i0 == i2, s2 + (b2 - b0) <= 32),
    )
    s.add(z3.Not(ok))
    assert s.check() == z3.unsat, f"MUL1 K={k_bits} bit-window proof failed: {s.model()}"


# =============================================================================
# 3. Z3 Proof: Branchless uint64 LUT E2M1 FP4 Decode Exactness
# =============================================================================

def test_z3_e2m1_lut_bit_exact() -> None:
    """Prove 3-instruction uint64 LUT matches all 16 exact OCP E2M1 FP16 bit patterns."""
    lut = z3.BitVecVal(0x464442403E3C3800, 64)
    expected_fp16_bits = [
        0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
        0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600,
    ]
    s = z3.Solver()
    nib = z3.BitVec("nib", 64)
    s.add(z3.ULE(nib, 15))
    hi_byte = z3.LShR(lut, (nib & 7) << 3) & 0xFF
    sign = (nib & 8) << 12
    got = (hi_byte << 8) | sign

    ref = z3.BitVecVal(expected_fp16_bits[0], 64)
    for idx in range(1, 16):
        ref = z3.If(nib == idx, z3.BitVecVal(expected_fp16_bits[idx], 64), ref)

    s.add(got != ref)
    assert s.check() == z3.unsat, f"E2M1 LUT mismatch: {s.model()}"


# =============================================================================
# 4. Z3 Proof: Dynamic top_k (1..12) x M (1..24) Hybrid Workspace Bounds
# =============================================================================

def test_z3_dynamic_topk_and_hybrid_workspace_bounds() -> None:
    """Prove hybrid workspace metadata fits strictly in 2560 int32s for all M in 1..24, top_k in 1..12."""
    s = z3.Solver()
    M, top_k, E = z3.Ints("M top_k E")
    s.add(M >= 1, M <= 24, top_k >= 1, top_k <= 12, E >= 1, E <= 512)
    P = M * top_k
    max_unique = z3.If(P < E, P, E)

    # Metadata layout in moe_hybrid_sm121.cu:
    #   d_num_unique [0..1), unique_expert_ids [16..336), unique_slot [336..656),
    #   expert_pair_start [656..976), expert_pair_count [976..1296),
    #   sorted_tok_idx [1296..1616), sorted_pair_orig [1616..1936),
    #   unique_tier [1936..1936 + ceil(max_unique/4)) -> strictly < 2560 int32s!
    ok = z3.And(
        P <= 288,
        max_unique <= 288,
        16 + max_unique <= 336,
        16 + 1920 + (max_unique + 3) / 4 <= 2560,
    )
    s.add(z3.Not(ok))
    assert s.check() == z3.unsat, f"Hybrid workspace overflow: {s.model()}"


# =============================================================================
# 5. Directive 3 Test: Active-Inference APST Keepalive Window (0 Idle Pings)
# =============================================================================

@pytest.fixture
def odirect_disk_dir() -> pathlib.Path:
    base = pathlib.Path("/var/tmp") if pathlib.Path("/var/tmp").exists() else pathlib.Path(tempfile.gettempdir())
    d = pathlib.Path(tempfile.mkdtemp(prefix="surgical_m3_test_", dir=str(base)))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_directive3_apst_active_window_idle_zero_pings(odirect_disk_dir: pathlib.Path) -> None:
    """Carbon Directive 3: keepalive fires within active window and issues 0 SSD reads when idle."""
    w_path = odirect_disk_dir / "l1.weights.bin"
    s_path = odirect_disk_dir / "l1.scales.bin"
    w_path.write_bytes(b"\x01" * (4096 * 4))
    s_path.write_bytes(b"\x7f" * 4096)

    with enl.EngramNVMeEngine(
        num_rings=2,
        ring_entries=64,
        row_cache_bytes=1024 * 1024,
        pin_scales="1",
        scale_cache_bytes=0,
        keepalive_interval_ms=8,
        pin_staging_memory=False,
    ) as eng:
        eng.add_layer(1, w_path, s_path, part_num_embeddings=64, vocab_start_idx=0, head_start=0, part_n_hash_cols=12)
        eng.set_keepalive_window_ms(45)

        # Phase 1: Freshly initialized idle server (0 real requests) -> 0 background SSD pings!
        time.sleep(0.04)
        st_idle0 = eng.get_stats()
        assert st_idle0["keepalive_pings"] == 0, f"Expected 0 pings before first request, got {st_idle0['keepalive_pings']}"

        # Phase 2: Issue 1 real request -> enters active-inference window -> keepalive fires!
        q = np.zeros((1, 12), dtype=np.int32)
        h = eng.prefetch_layer_async(1, q, is_global_ids=False, priority=1)
        eng.wait_raw(h)
        time.sleep(0.032)
        st_active = eng.get_stats()
        assert st_active["keepalive_pings"] >= 1, f"Expected >= 1 active ping, got {st_active['keepalive_pings']}"

        # Phase 3: Wait past 45ms window expiry -> pings MUST stop completely (0 overnight SSD reads!)
        time.sleep(0.060)
        pings_after_expiry = eng.get_stats()["keepalive_pings"]
        time.sleep(0.060)
        pings_still_idle = eng.get_stats()["keepalive_pings"]
        assert pings_still_idle == pings_after_expiry, (
            f"Keepalive leaked background SSD reads while idle! {pings_after_expiry} -> {pings_still_idle}"
        )


# =============================================================================
# 6. Directive 4 Test: DSpark context_wkv_proj Slice, Mapping & Completeness Guard
# =============================================================================

def test_directive4_odirect_dspark_context_wkv_and_strict_completeness(odirect_disk_dir: pathlib.Path) -> None:
    """Carbon Directive 4: context_wkv_proj [1280:1792]/[40:56] extraction, mappings & strict guard."""
    torch = pytest.importorskip("torch")
    from torch import nn

    rng = np.random.default_rng(999)
    meta = {
        "surgical_presharded": "true",
        "surgical_tp_rank": "0",
        "surgical_tp_world": "1",
    }

    # Build realistic DSpark pre-fused mtp.{0,1,2}.attn.fused_wqa_wkv.{weight,scale} + gate.bias + markov_head
    wqa_r, wkv_r, H = 1280, 512, 128  # H=128 (4 scale cols) keeps synthetic test instant & exact!
    swqa, swkv = wqa_r // 32, wkv_r // 32  # 40, 16
    sH = H // 32

    tensors = []
    expected_ctx_w = []
    expected_ctx_s = []
    for stg in range(3):
        fw = rng.integers(0, 256, size=(wqa_r + wkv_r, H), dtype=np.uint8)
        fs = rng.integers(100, 140, size=(swqa + swkv, sH), dtype=np.uint8)
        gb = rng.normal(size=(16,)).astype(np.float32)
        expected_ctx_w.append(fw[wqa_r : wqa_r + wkv_r, :])
        expected_ctx_s.append(fs[swqa : swqa + swkv, :])
        tensors.append((f"mtp.{stg}.attn.fused_wqa_wkv.weight", "F8_E4M3", [wqa_r + wkv_r, H], fw.tobytes()))
        tensors.append((f"mtp.{stg}.attn.fused_wqa_wkv.scale", "F8_E8M0", [swqa + swkv, sH], fs.tobytes()))
        tensors.append((f"mtp.{stg}.ffn.gate.bias", "F32", [16], gb.tobytes()))

    mk1 = rng.normal(size=(64, 16)).astype(np.float32)
    mk2 = rng.normal(size=(64, 16)).astype(np.float32)
    tensors.append(("mtp.2.markov_head.embed.weight", "F32", [64, 16], mk1.tobytes()))
    tensors.append(("mtp.2.markov_head.head.weight", "F32", [64, 16], mk2.tobytes()))

    dspark_dir = odirect_disk_dir / "dspark_shards"
    dspark_dir.mkdir()
    pe.write_aligned_safetensors(dspark_dir / "model-00001-of-00001.safetensors", tensors, meta)

    class MiniDSparkModel(nn.Module):
        def __init__(self, add_missing_param: bool = False) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.context_wkv_proj = nn.Module()
            self.model.context_wkv_proj.weight = nn.Parameter(
                torch.zeros((3 * wkv_r, H), dtype=torch.float8_e4m3fn), requires_grad=False
            )
            self.model.context_wkv_proj.weight_scale_inv = nn.Parameter(
                torch.zeros((3 * swkv, sH), dtype=torch.uint8), requires_grad=False
            )
            self.model.markov_head = nn.Module()
            self.model.markov_head.markov_w1 = nn.Module()
            self.model.markov_head.markov_w1.weight = nn.Parameter(torch.zeros((64, 16)), requires_grad=False)
            self.model.markov_head.markov_w2 = nn.Module()
            self.model.markov_head.markov_w2.weight = nn.Parameter(torch.zeros((64, 16)), requires_grad=False)
            self.model.layers = nn.ModuleList()
            for _ in range(3):
                lay = nn.Module()
                lay.attn = nn.Module()
                lay.attn.fused_wqa_wkv = nn.Module()
                lay.attn.fused_wqa_wkv.weight = nn.Parameter(
                    torch.zeros((wqa_r + wkv_r, H), dtype=torch.float8_e4m3fn), requires_grad=False
                )
                lay.attn.fused_wqa_wkv.weight_scale_inv = nn.Parameter(
                    torch.zeros((swqa + swkv, sH), dtype=torch.uint8), requires_grad=False
                )
                lay.ffn = nn.Module()
                lay.ffn.gate = nn.Module()
                lay.ffn.gate.e_score_correction_bias = nn.Parameter(torch.zeros((16,)), requires_grad=False)
                self.model.layers.append(lay)
            if add_missing_param:
                self.model.uninitialized_trap = nn.Parameter(torch.zeros((8,)), requires_grad=False)

    # 1. Exact load passes strict completeness with 0 unloaded params and byte-exact context_wkv_proj!
    m_ok = MiniDSparkModel(add_missing_param=False)
    rec = odl.load_presharded_into_model(
        m_ok, dspark_dir, tp_rank=0, tp_world=1, strict=True, wqa_rows=wqa_r, wkv_rows=wkv_r
    )
    assert rec["params_unloaded"] == 0
    assert rec["context_wkv_stages_loaded"] == [0, 1, 2]
    assert np.array_equal(
        m_ok.model.context_wkv_proj.weight.view(torch.uint8).numpy(),
        np.concatenate(expected_ctx_w, axis=0),
    )
    assert np.array_equal(
        m_ok.model.context_wkv_proj.weight_scale_inv.numpy(),
        np.concatenate(expected_ctx_s, axis=0),
    )

    # 2. Strict completeness guard MUST fail loudly if ANY single parameter is uninitialized!
    m_bad = MiniDSparkModel(add_missing_param=True)
    with pytest.raises(RuntimeError, match="STRICT COMPLETENESS GUARD FAILED"):
        odl.load_presharded_into_model(
            m_bad, dspark_dir, tp_rank=0, tp_world=1, strict=True, wqa_rows=wqa_r, wkv_rows=wkv_r
        )

    # 3. Verify VL language_model. prefixing & .scale / .gate.bias mappings
    assert odl.map_dsv41_tensor_name("embed.weight", is_vl=True) == "language_model.model.embed_tokens.weight"
    assert odl.map_dsv41_tensor_name("embed.weight", is_vl=False) == "model.embed_tokens.weight"
    assert odl.map_dsv41_tensor_name("head.weight", is_vl=True) == "language_model.lm_head.weight"
    assert (
        odl.map_dsv41_tensor_name("layers.0.attn.wq_b.scale", is_vl=True)
        == "language_model.model.layers.0.attn.wq_b.weight_scale_inv"
    )
    assert (
        odl.map_dsv41_tensor_name("layers.0.ffn.gate.bias", is_vl=True)
        == "language_model.model.layers.0.ffn.gate.e_score_correction_bias"
    )
    assert odl.map_dsv41_tensor_name("vision.blocks.0.attn.wo.weight", is_vl=True) == "vision.blocks.0.attn.wo.weight"


# =============================================================================
# 7. Tier Table & Clamped SwiGLU Reference Unit Tests
# =============================================================================

def test_surgical_moe_tier_table_and_clamped_swiglu() -> None:
    tiers, slots, counts = smq.build_tier_table(
        10, [0, 1, 2, 0, 1, 1, 2, 0, 2, 1]
    )
    assert counts == (3, 4, 3)
    assert list(tiers) == [0, 1, 2, 0, 1, 1, 2, 0, 2, 1]
    assert list(slots) == [0, 0, 0, 1, 1, 2, 1, 2, 2, 3]

    # Asymmetric gate clamp (max=+10 only, negative gate NOT clamped to -10) vs symmetric up [-10, +10]
    g = np.array([25.0, -25.0, 2.0], dtype=np.float32)
    u = np.array([25.0, -25.0, 3.0], dtype=np.float32)
    y = smq.reference_clamped_swiglu(g, u, limit=10.0)
    assert np.isclose(y[0], (10.0 / (1.0 + np.exp(-10.0))) * 10.0, rtol=1e-5)
    assert abs(y[1]) < 1e-8  # silu(-25) ~ 0, not silu(-10)
    assert np.isclose(y[2], (2.0 / (1.0 + np.exp(-2.0))) * 3.0, rtol=1e-5)
