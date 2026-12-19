"""
Surgical V3-DSV41 — Consolidated Formal Z3 Invariant Proof Suite (Directive M7-3)
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

End-to-end Z3 SMT formal verification across EVERY Surgical V3-DSV41 Golden organ:
  1. Organ 1 (O_DIRECT & Engram Sector Alignment):
     - 4,096 B O_DIRECT safetensors shard header/tensor alignment & non-overlap
     - 4,096 B NVMe LBA zero-straddling for 256 B FP8 weights & 8 B UE8M0 scales
  2. Organ 2 (Engram TP=2 Prime Head Partition):
     - Exact disjoint & complete partition of all 24 prime hash heads across Rank 0 / Rank 1
  3. Organ 3 (Prefill TensorCore SMEM XOR Swizzle):
     - 128 B SMEM XOR swizzle (c_phys = c ^ (r & 7)) bank-conflict freedom (all 32 warp lanes)
       and byte-offset injectivity across [0, 8192)
  4. Organ 3 (MUL1 K=2/3 Trellis Bit-Window Bounds):
     - 2-word uint32 span, in-bounds ring wrap-around, and <= 64-bit shift safety for all 32 lanes
  5. Organ 3 (NVFP4 E2M1 LUT Exactness):
     - 3-instruction uint64 LUT matches all 16 exact OCP E2M1 FP16 bit patterns
  6. Organ 1/5 (MXFP4 -> NVFP4 18-Exponent Exactness):
     - Exact power-of-2 preservation across full 18-exponent spread (u_max - u <= 17)
  7. Organ 5 (Stage-B Water-Fill <= 93.30 GiB/rank Byte Budget):
     - Exact per-expert byte delta identity & actual Stage-B plan <= 93.30 GiB/rank proof
  8. Organ 6 (DSpark Dynamic-K Gearbox Cap):
     - Every active verifying batch c * (1 + k) <= 24 (HYBRID_VERIFY_TOKEN_CAP)
       and dynamic top_k (1..12) hybrid workspace metadata bounds (<= 2560 int32s)
  9. Organ 4 (v3 SUPER_BM=128 Multi-m_tile Prefill Partition):
     - Trimmed Y-grid upper bound <= min(P, E) + floor(P / 128) and bijective 4-subtile coverage
 10. Directive M7-1 / M7-2 Golden Poteto Diet & Fail-Loud Audit Regression Gate.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

import pytest
import z3

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
for sub in ("splice", "vllm_ext", "hooks"):
    p = str(PROJECT_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import dspark_dynamic_k as ddk  # noqa: E402
import pack_engram_tp2 as engram_packer  # noqa: E402
import profile_expert_routing as per  # noqa: E402

MANIFEST_1214_CFG = (
    PROJECT_ROOT / "reports" / "receipts" / "m0" / "manifests" / "deepseek_1214" / "config.json"
)
STAGE_B_PLAN_RECEIPT = (
    PROJECT_ROOT / "reports" / "receipts" / "m5" / "stage_b_waterfill_plan_receipt.json"
)


# =============================================================================
# 1. Organ 1 — 4,096 B O_DIRECT Shard & Engram NVMe Sector Alignment
# =============================================================================

def test_z3_invariant_1_odirect_4096b_shard_and_engram_sector_alignment() -> None:
    """Prove 4,096 B O_DIRECT shard layout non-overlap and zero NVMe sector straddling."""
    sector = 4096

    def z3_align_up(x: z3.ArithRef) -> z3.ArithRef:
        return ((x + sector - 1) / sector) * sector

    # (A) Safetensors O_DIRECT 4,096 B alignment & non-overlap
    s = z3.Solver()
    hdr_raw, sz0, sz1, sz2 = z3.Ints("hdr_raw sz0 sz1 sz2")
    s.add(hdr_raw >= 2, hdr_raw <= 64 * 1024 * 1024)
    s.add(sz0 >= 1, sz1 >= 1, sz2 >= 1)

    data_base = z3_align_up(8 + hdr_raw)
    off0 = z3.IntVal(0)
    off1 = z3_align_up(off0 + sz0)
    off2 = z3_align_up(off1 + sz1)
    file_size = data_base + z3_align_up(off2 + sz2)

    abs0, abs1, abs2 = data_base + off0, data_base + off1, data_base + off2
    rd0, rd1, rd2 = z3_align_up(sz0), z3_align_up(sz1), z3_align_up(sz2)

    shard_ok = z3.And(
        data_base % sector == 0,
        file_size % sector == 0,
        abs0 % sector == 0,
        abs1 % sector == 0,
        abs2 % sector == 0,
        rd0 % sector == 0,
        rd1 % sector == 0,
        rd2 % sector == 0,
        abs0 + rd0 <= abs1,
        abs1 + rd1 <= abs2,
        abs2 + rd2 <= file_size,
    )
    s.add(z3.Not(shard_ok))
    assert s.check() == z3.unsat, f"O_DIRECT shard alignment counterexample: {s.model()}"

    # (B) Engram 256 B FP8 weights & 8 B UE8M0 scales: 0 sector straddling across all 384M rows
    s_eng = z3.Solver()
    row = z3.Int("row")
    s_eng.add(row >= 0, row < 384_016_682)
    w_straddle = ((row * 256) / sector) != ((row * 256 + 255) / sector)
    sc_straddle = ((row * 8) / sector) != ((row * 8 + 7) / sector)
    s_eng.add(z3.Or(w_straddle, sc_straddle))
    assert s_eng.check() == z3.unsat, f"Engram sector straddling counterexample: {s_eng.model()}"


# =============================================================================
# 2. Organ 2 — Engram TP=2 Prime Head Partition
# =============================================================================

def test_z3_invariant_2_engram_tp2_prime_head_partition() -> None:
    """Prove exact, disjoint, gap-free TP=2 partition of all 24 prime heads on L1 & L14."""
    cfg = json.loads(MANIFEST_1214_CFG.read_text())["text_config"]
    layout = engram_packer.compute_engram_tp2_layout(cfg, tp_world=2)

    for lid in (1, 14):
        info = layout[lid]
        r0, r1 = info["ranks"][0], info["ranks"][1]
        assert r0["vocab_start_idx"] == 0
        assert r0["vocab_end_idx"] == r1["vocab_start_idx"]
        assert r1["vocab_end_idx"] == info["total_rows"]
        assert len(info["head_sizes"]) == 24

        # Global row bijection: every g in [0, total_rows) belongs to exactly 1 rank
        s = z3.Solver()
        g = z3.Int("g")
        s.add(g >= 0, g < info["total_rows"])
        in_r0 = z3.And(g >= r0["vocab_start_idx"], g < r0["vocab_end_idx"])
        in_r1 = z3.And(g >= r1["vocab_start_idx"], g < r1["vocab_end_idx"])
        s.add(z3.Not(z3.Xor(in_r0, in_r1)))
        assert s.check() == z3.unsat, f"Engram L{lid} TP=2 partition gap/overlap: {s.model()}"

        # Per-head containment: cols 0..11 -> Rank 0, cols 12..23 -> Rank 1
        s_h = z3.Solver()
        col, h = z3.Ints("col h")
        s_h.add(col >= 0, col < 24)
        size_expr = z3.IntVal(info["head_sizes"][0])
        off_expr = z3.IntVal(info["offsets"][0])
        for c_idx in range(1, 24):
            size_expr = z3.If(col == c_idx, z3.IntVal(info["head_sizes"][c_idx]), size_expr)
            off_expr = z3.If(col == c_idx, z3.IntVal(info["offsets"][c_idx]), off_expr)
        s_h.add(h >= 0, h < size_expr)
        gid = off_expr + h
        v_lo = z3.If(col < 12, z3.IntVal(r0["vocab_start_idx"]), z3.IntVal(r1["vocab_start_idx"]))
        v_hi = z3.If(col < 12, z3.IntVal(r0["vocab_end_idx"]), z3.IntVal(r1["vocab_end_idx"]))
        s_h.add(z3.Or(gid < v_lo, gid >= v_hi))
        assert s_h.check() == z3.unsat, f"Engram L{lid} head escaped rank bounds: {s_h.model()}"


# =============================================================================
# 3. Organ 3 — 128 B SMEM XOR Swizzle Bank-Conflict Freedom
# =============================================================================

def test_z3_invariant_3_smem_128b_xor_swizzle_bank_conflict_free() -> None:
    """Prove 0 bank conflicts across all 32 warp lanes and exact [0, 8192) byte injectivity."""
    s_v = z3.Solver()
    l1, l2, ku, row_base = z3.BitVecs("l1 l2 ku row_base", 8)
    s_v.add(z3.ULE(l1, 31), z3.ULE(l2, 31), l1 != l2)
    s_v.add((ku & 3) == 0, z3.ULE(ku, 28))
    s_v.add((row_base & 7) == 0, z3.ULE(row_base, 56))

    def bank_of(lane: z3.BitVecRef) -> z3.BitVecRef:
        r = row_base + z3.LShR(lane, 2)
        u32_col = ku + (lane & 3)
        c_phys = z3.LShR(u32_col, 2) ^ (r & 7)
        return ((r << 5) | (c_phys << 2) | (u32_col & 3)) & 31

    s_v.add(bank_of(l1) == bank_of(l2))
    assert s_v.check() == z3.unsat, f"SMEM XOR swizzle bank conflict: {s_v.model()}"

    s_b = z3.Solver()
    r1, b1, r2, b2 = z3.BitVecs("r1 b1 r2 b2", 16)
    s_b.add(z3.ULE(r1, 63), z3.ULE(r2, 63), z3.ULE(b1, 127), z3.ULE(b2, 127))
    off1 = (r1 << 7) | ((z3.LShR(b1, 4) ^ (r1 & 7)) << 4) | (b1 & 15)
    off2 = (r2 << 7) | ((z3.LShR(b2, 4) ^ (r2 & 7)) << 4) | (b2 & 15)
    s_b.add(
        z3.Or(
            z3.And(z3.Or(r1 != r2, b1 != b2), off1 == off2),
            z3.UGE(off1, 8192),
            z3.UGE(off2, 8192),
        )
    )
    assert s_b.check() == z3.unsat, f"SMEM byte swizzle injectivity/bounds failed: {s_b.model()}"


# =============================================================================
# 4. Organ 3 — MUL1 K=2 & K=3 2-Word Bit-Window Bounds
# =============================================================================

@pytest.mark.parametrize("k_bits", [2, 3])
def test_z3_invariant_4_mul1_2word_bit_window_bounds(k_bits: int) -> None:
    """Prove MUL1 K=2/3 unpack spans <= 2 consecutive uint32 words & fits 64-bit register shift."""
    words = k_bits * 8
    s = z3.Solver()
    lane = z3.Int("lane")
    s.add(lane >= 0, lane < 32)

    b1 = (lane * 8 + 257) * k_bits
    b0 = b1 - 16
    b2 = b1 + 7 * k_bits
    i0 = b0 / 32
    i2 = (b2 - 1) / 32
    s2 = (-b2) % 32
    idx0 = z3.If(i0 >= words, i0 - words, i0)
    idx2 = z3.If(i2 >= words, i2 - words, i2)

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
        z3.Implies(i0 == i2, s2 + (b2 - b0) <= 32),
    )
    s.add(z3.Not(ok))
    assert s.check() == z3.unsat, f"MUL1 K={k_bits} bit-window violation: {s.model()}"


# =============================================================================
# 5. Organ 3 — NVFP4 E2M1 LUT Bit-Exactness
# =============================================================================

def test_z3_invariant_5_e2m1_lut_bit_exact() -> None:
    """Prove 3-instruction uint64 LUT equals all 16 exact OCP E2M1 FP16 bit patterns."""
    lut = z3.BitVecVal(0x464442403E3C3800, 64)
    expected = [
        0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
        0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600,
    ]
    s = z3.Solver()
    nib = z3.BitVec("nib", 64)
    s.add(z3.ULE(nib, 15))
    got = ((z3.LShR(lut, (nib & 7) << 3) & 0xFF) << 8) | ((nib & 8) << 12)
    ref = z3.BitVecVal(expected[0], 64)
    for idx in range(1, 16):
        ref = z3.If(nib == idx, z3.BitVecVal(expected[idx], 64), ref)
    s.add(got != ref)
    assert s.check() == z3.unsat, f"E2M1 LUT mismatch: {s.model()}"


# =============================================================================
# 6. Organ 1/5 — MXFP4 -> NVFP4 18-Exponent Exact Transcode
# =============================================================================

def test_z3_invariant_6_mxfp4_to_nvfp4_18_exponent_exactness() -> None:
    """Prove exact power-of-2 roundtrip across all 18 exponents (u_max - u <= 17)."""
    s = z3.Solver()
    u, u_max = z3.Ints("u u_max")
    s.add(u >= 1, u <= 254, u_max >= u, u_max <= 254, u_max - u <= 17)

    e_val = u - 127
    exp_s2 = (u_max - 127) - 8
    k = e_val - exp_s2

    e4m3 = z3.If(k >= -6, (k + 7) * 8, z3.If(k == -7, 4, z3.If(k == -8, 2, 1)))
    exp_f = e4m3 / 8
    mant_f = e4m3 % 8
    dec_k = z3.If(exp_f > 0, exp_f - 7, z3.If(mant_f == 4, -7, z3.If(mant_f == 2, -8, -9)))

    ok = z3.And(
        k >= -9,
        k <= 8,
        e4m3 >= 1,
        e4m3 <= 0x78,
        z3.Implies(exp_f > 0, mant_f == 0),
        dec_k + exp_s2 == e_val,
    )
    s.add(z3.Not(ok))
    assert s.check() == z3.unsat, f"MXFP4->NVFP4 exactness violation: {s.model()}"


# =============================================================================
# 7. Organ 5 — Stage-B <= 93.30 GiB/Rank Resident Target Byte Budget
# =============================================================================

def test_z3_invariant_7_stage_b_byte_budget_under_93_30_gib() -> None:
    """Prove Stage-B byte identity and verify Golden Stage-B plan <= 93.30 GiB/rank."""
    total_e = per.NUM_LAYERS * per.NUM_EXPERTS
    cap_bytes = int(93.30 * (1024**3))

    # (A) Symbolic byte-delta identity for any valid (n_hot, n_warm, n_cold) partition
    s = z3.Solver()
    n_hot, n_warm, n_cold = z3.Ints("n_hot n_warm n_cold")
    s.add(n_hot >= 0, n_warm >= 0, n_cold >= 0, n_hot + n_warm + n_cold == total_e)
    routed_b = (
        n_hot * per.BYTES_NVFP4_EXPERT
        + n_warm * per.BYTES_MUL1_3B_EXPERT
        + n_cold * per.BYTES_MUL1_2B_EXPERT
    )
    stage_a_b = total_e * per.BYTES_MUL1_3B_EXPERT
    s.add(routed_b - stage_a_b != n_hot * per.DELTA_HOT_VS_WARM - n_cold * per.DELTA_WARM_VS_COLD)
    assert s.check() == z3.unsat, f"Stage-B delta identity mismatch: {s.model()}"

    # (B) Prove the actual shipped Stage-B water-fill tier counts fit <= 93.30 GiB/rank
    assert STAGE_B_PLAN_RECEIPT.is_file(), f"Missing Stage-B receipt: {STAGE_B_PLAN_RECEIPT}"
    plan = json.loads(STAGE_B_PLAN_RECEIPT.read_text())
    tc = plan.get("counts_total") or plan.get("tier_counts") or plan.get("totals") or {}
    h_cnt = int(tc["nvfp4_hot"] if "nvfp4_hot" in tc else tc["nvfp4"])
    w_cnt = int(tc["mul1_3b_warm"] if "mul1_3b_warm" in tc else tc["mul1_3b"])
    c_cnt = int(tc["mul1_2b_cold"] if "mul1_2b_cold" in tc else tc["mul1_2b"])
    assert (h_cnt, w_cnt, c_cnt) == (1283, 8424, 5653)

    s2 = z3.Solver()
    s2.add(h_cnt + w_cnt + c_cnt == total_e)
    resident_b = (
        h_cnt * per.BYTES_NVFP4_EXPERT
        + w_cnt * per.BYTES_MUL1_3B_EXPERT
        + c_cnt * per.BYTES_MUL1_2B_EXPERT
        + per.SPINE_BYTES_PER_RANK
        + per.ALIGN_OVERHEAD_BYTES
    )
    s2.add(resident_b > cap_bytes)
    assert s2.check() == z3.unsat, f"Stage-B resident bytes {resident_b} exceed 93.30 GiB cap!"


# =============================================================================
# 8. Organ 6 — Dynamic-K Gearbox c*(1+k) <= 24 Cap & Dynamic top_k Workspace
# =============================================================================

def test_z3_invariant_8_dynamic_k_gearbox_cap_and_hybrid_workspace() -> None:
    """Prove every active Dynamic-K verify batch satisfies c*(1+k) <= 24 and fits hybrid ws_meta."""
    # (A) Gearbox cap across all c in [1, 256]
    s = z3.Solver()
    c = z3.Int("c")
    s.add(c >= 1, c <= 256)

    k_expr = z3.IntVal(0)
    for lo, hi, k in reversed(ddk.DEFAULT_DSPARK_DYNAMIC_K_SCHEDULE):
        k_expr = z3.If(z3.And(c >= lo, c <= hi), z3.IntVal(k), k_expr)

    verify_m = c * (1 + k_expr)
    s.add(k_expr > 0, verify_m > ddk.HYBRID_VERIFY_TOKEN_CAP)
    assert s.check() == z3.unsat, f"Dynamic-K exceeded M<=24 cap: {s.model()}"

    # (B) Hybrid decode metadata bounds for all M in [1, 24], top_k in [1, 12], E in [1, 512]
    s2 = z3.Solver()
    M, top_k, E = z3.Ints("M top_k E")
    s2.add(M >= 1, M <= 24, top_k >= 1, top_k <= 12, E >= 1, E <= 512)
    P = M * top_k
    max_unique = z3.If(P < E, P, E)
    ok = z3.And(
        P <= 288,
        max_unique <= 288,
        16 + max_unique <= 336,
        16 + 1920 + (max_unique + 3) / 4 <= 2560,
    )
    s2.add(z3.Not(ok))
    assert s2.check() == z3.unsat, f"Hybrid workspace metadata overflow: {s2.model()}"


# =============================================================================
# 9. Organ 4 — v3 SUPER_BM=128 Multi-m_tile Prefill Partition
# =============================================================================

def test_z3_invariant_9_v3_super_bm128_multi_mtile_partition() -> None:
    """Prove v3 SUPER_BM=128 trimmed Y-grid bound and exact bijective 4-subtile coverage."""
    s = z3.Solver()
    P, E, k = z3.Ints("P E k")
    s.add(P >= 1, P <= 24576, E >= 1, E <= 512)
    active_cap = z3.If(P < E, P, E)
    s.add(k >= 1, k <= active_cap)

    worst_tiles = k + (P - k) / 128
    max_tiles = active_cap + P / 128
    ws_alloc_tiles = E + (P + 31) / 32
    s.add(z3.Not(z3.And(worst_tiles <= max_tiles, max_tiles <= ws_alloc_tiles)))
    assert s.check() == z3.unsat, f"v3 SUPER_BM=128 grid bound failed: {s.model()}"

    s2 = z3.Solver()
    length, r = z3.Ints("length r")
    s2.add(length >= 1, length <= 128, r >= 0, r < length)
    n_sub = (length + 31) / 32
    mt = r / 32
    local_r = r % 32
    sub_len = z3.If(length - mt * 32 < 32, length - mt * 32, 32)
    ok = z3.And(
        n_sub >= 1,
        n_sub <= 4,
        mt >= 0,
        mt < n_sub,
        local_r >= 0,
        local_r < sub_len,
        mt * 32 + local_r == r,
    )
    s2.add(z3.Not(ok))
    assert s2.check() == z3.unsat, f"v3 multi-m_tile subtile partition failed: {s2.model()}"


# =============================================================================
# 10. Directives M7-1 & M7-2 — Poteto Diet & Fail-Loud Audit Regression Gate
# =============================================================================

def test_m7_poteto_diet_and_codebase_audit_invariants() -> None:
    """Enforce Directive M7-1 Poteto Diet and Directive M7-2 zero-silent-fallback invariants."""
    site_hooks_src = (PROJECT_ROOT / "hooks" / "dsv41_site_hooks.py").read_text()
    assert "cx7_prefill_ar" not in site_hooks_src
    assert "install_cx7_prefill_ar_hook" not in site_hooks_src

    launch_sh = (PROJECT_ROOT / "scripts" / "launch_tp2.sh").read_text()
    for rejected_var in (
        "NCCL_PROTO_VAL",
        "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD",
        "VLLM_DISABLE_SHARED_EXPERTS_STREAM",
        "SURGICAL_CX7_PREFILL_8BIT_AR",
        "PROFILER_CONFIG",
    ):
        assert rejected_var not in launch_sh, f"Rejected var still in launch_tp2.sh: {rejected_var}"
    assert "dsv41-surgical-v3:golden" in launch_sh
    assert 'MXFP8_LINEAR_BACKEND="${MXFP8_LINEAR_BACKEND:-humming}"' in launch_sh
    assert "[[1,2,5],[3,4,3],[5,256,0]]" in launch_sh
    assert "[1,2,4,6,8,12,16,20,24]" in launch_sh

    # Zero broad `except Exception` in runtime organs (hooks/, vllm_ext/)
    for subdir in ("hooks", "vllm_ext"):
        for py_path in sorted((PROJECT_ROOT / subdir).glob("*.py")):
            tree = ast.parse(py_path.read_text(), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    is_broad = node.type is None or (
                        isinstance(node.type, ast.Name)
                        and node.type.id in ("Exception", "BaseException")
                    )
                    assert not is_broad, f"Broad except in {py_path.name}:{node.lineno}"

    # Zero hardcoded tp=1 / top_k=6 / MAX_M=1 limits in kernels/, vllm_ext/, hooks/
    cap_re = re.compile(
        r"\b(MAX_M\s*=\s*1\b|TOP_K\s*=\s*6\b|top_k\s*==\s*6\b|TP_SIZE\s*=\s*1\b|tp_size\s*==\s*1\b)"
    )
    for subdir in ("kernels", "vllm_ext", "hooks"):
        for p in sorted((PROJECT_ROOT / subdir).iterdir()):
            if p.suffix in (".cu", ".cuh", ".c", ".py"):
                assert not cap_re.search(p.read_text()), f"Hardcoded kernel cap in {p}"
