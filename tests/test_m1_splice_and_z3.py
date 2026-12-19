"""
Surgical V3-DSV41 — Milestone M1 Formal Z3 Proofs & Bit-Exact Splice / O_DIRECT Unit Tests
Apache License 2.0 (Clean-Room)

Verifies Carbon Directives 1 & 2:
  1. Z3 proof: Engram 256B weight + 8B scale separate 4,096B-aligned files have ZERO
     4 KiB LBA sector straddling for all rows (contrasted with naive 264B packing).
  2. Z3 proof: Engram TP=2 prime head_sizes partition (12 of 24 hash columns/rank)
     is exact, disjoint, complete, and matches nightly vLLM EngramLayout.
  3. Z3 proof: 4,096B-aligned safetensors O_DIRECT layout guarantees aligned offsets,
     in-bounds aligned reads, and zero tensor overlap.
  4. Z3 proof: TP=2 split dims never cross 128-wide EXL3 Hadamard, 32-wide MXFP8,
     or 16-wide NVFP4 scale boundaries.
  5. Synthetic end-to-end tests of pack_engram_tp2.py, build_stage_a_tp2.py, and
     dsv41_odirect_loader.py (including real O_DIRECT reads & zero-double-slice guard).
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import pytest
import z3

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
for sub in ("splice", "hooks"):
    p = str(PROJECT_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import pack_engram_tp2 as engram_packer  # noqa: E402
import build_stage_a_tp2 as splicer  # noqa: E402
import dsv41_odirect_loader as odirect  # noqa: E402

SPEC_PATH = PROJECT_ROOT / "reports" / "receipts" / "m1" / "vllm_tp2_param_spec.json"
MANIFEST_1214_CFG = PROJECT_ROOT / "reports" / "receipts" / "m0" / "manifests" / "deepseek_1214" / "config.json"


# =====================================================================
# 1. Formal Z3 Proofs
# =====================================================================

def test_z3_engram_zero_sector_straddling() -> None:
    """Prove 0 sector straddling for 256B weights & 8B scales in 4096B LBAs (and sat for naive 264B)."""
    sector = 4096
    max_rows = 384_016_682  # Layer 14 full table upper bound

    # (A) Separate 256B weight file: prove NO row can cross a 4096B sector boundary
    s_w = z3.Solver()
    row = z3.Int("row")
    s_w.add(row >= 0, row < max_rows)
    w_start = row * 256
    w_end = w_start + 255
    s_w.add((w_start / sector) != (w_end / sector))
    assert s_w.check() == z3.unsat, "Z3 found a 256B weight row straddling a 4096B sector!"

    # (B) Separate 8B scale file: prove NO row can cross a 4096B sector boundary
    s_sc = z3.Solver()
    row_s = z3.Int("row_s")
    s_sc.add(row_s >= 0, row_s < max_rows)
    sc_start = row_s * 8
    sc_end = sc_start + 7
    s_sc.add((sc_start / sector) != (sc_end / sector))
    assert s_sc.check() == z3.unsat, "Z3 found an 8B scale row straddling a 4096B sector!"

    # (C) Contrast: naive contiguous 264B packing DOES straddle 4096B sectors (proves Directive 1 necessity)
    s_bad = z3.Solver()
    r_bad = z3.Int("r_bad")
    s_bad.add(r_bad >= 0, r_bad < max_rows)
    b_start = r_bad * 264
    b_end = b_start + 263
    s_bad.add((b_start / sector) != (b_end / sector))
    assert s_bad.check() == z3.sat
    ce_row = s_bad.model()[r_bad].as_long()
    assert (ce_row * 264) // 4096 != (ce_row * 264 + 263) // 4096


def test_z3_engram_tp2_prime_partition_exact() -> None:
    """Prove exact prime head_sizes TP=2 partition matches nightly vLLM EngramLayout with 0 gap/overlap."""
    cfg = json.loads(MANIFEST_1214_CFG.read_text())["text_config"]
    layout = engram_packer.compute_engram_tp2_layout(cfg, tp_world=2)
    nightly_spec = json.loads(SPEC_PATH.read_text())["engram_tp2"]

    for lid in (1, 14):
        info = layout[lid]
        ns = nightly_spec[str(lid)]
        assert info["head_sizes"] == ns["head_sizes"]
        assert info["offsets"] == ns["offsets"]
        assert info["total_rows"] == ns["total_rows"]

        r0 = info["ranks"][0]
        r1 = info["ranks"][1]
        assert r0["vocab_start_idx"] == ns["tp2_ranks"]["0"]["vocab_start_idx"] == 0
        assert r0["vocab_end_idx"] == ns["tp2_ranks"]["0"]["vocab_end_idx"]
        assert r1["vocab_start_idx"] == ns["tp2_ranks"]["1"]["vocab_start_idx"] == r0["vocab_end_idx"]
        assert r1["vocab_end_idx"] == ns["tp2_ranks"]["1"]["vocab_end_idx"] == info["total_rows"]
        # Explicitly confirm Rank 0 != Rank 1 (proving why naive total // 2 is broken!)
        assert r0["part_num_embeddings"] != r1["part_num_embeddings"]

        # Z3 proof: every valid global row in [0, total_rows) belongs to EXACTLY ONE rank
        # and every (col, bucket) in [0, 24) x [0, head_sizes[col]) maps strictly into its assigned rank.
        s = z3.Solver()
        g = z3.Int("g")
        in_r0 = z3.And(g >= r0["vocab_start_idx"], g < r0["vocab_end_idx"])
        in_r1 = z3.And(g >= r1["vocab_start_idx"], g < r1["vocab_end_idx"])
        s.add(g >= 0, g < info["total_rows"])
        s.add(z3.Not(z3.Xor(in_r0, in_r1)))
        assert s.check() == z3.unsat, f"Layer {lid} TP=2 row partition has gap or overlap!"

        for col in range(24):
            sc = z3.Solver()
            h = z3.Int(f"h_{lid}_{col}")
            sc.add(h >= 0, h < info["head_sizes"][col])
            global_id = info["offsets"][col] + h
            expected_rank = r0 if col < 12 else r1
            sc.add(z3.Or(global_id < expected_rank["vocab_start_idx"], global_id >= expected_rank["vocab_end_idx"]))
            assert sc.check() == z3.unsat, f"Layer {lid} col {col} escaped its TP=2 rank bounds!"


def test_z3_safetensors_4k_odirect_alignment_and_nonoverlap() -> None:
    """Prove 4096B-aligned safetensors O_DIRECT reads are aligned, in-bounds, and non-overlapping."""
    align = 4096

    def z3_align_up(x: z3.ArithRef) -> z3.ArithRef:
        return ((x + align - 1) / align) * align

    s = z3.Solver()
    hdr_raw = z3.Int("hdr_raw")
    s0, s1, s2 = z3.Ints("s0 s1 s2")
    s.add(hdr_raw >= 2, hdr_raw <= 64 * 1024 * 1024)
    s.add(s0 >= 1, s1 >= 1, s2 >= 1)

    data_base = z3_align_up(8 + hdr_raw)
    off0 = z3.IntVal(0)
    off1 = z3_align_up(off0 + s0)
    off2 = z3_align_up(off1 + s1)
    file_size = data_base + z3_align_up(off2 + s2)

    abs0 = data_base + off0
    abs1 = data_base + off1
    abs2 = data_base + off2
    rd0 = z3_align_up(s0)
    rd1 = z3_align_up(s1)
    rd2 = z3_align_up(s2)

    # Negate conjunction of all invariants and prove UNSAT
    invariants = z3.And(
        data_base % align == 0,
        file_size % align == 0,
        abs0 % align == 0,
        abs1 % align == 0,
        abs2 % align == 0,
        rd0 % align == 0,
        rd1 % align == 0,
        rd2 % align == 0,
        abs0 + rd0 <= abs1,
        abs1 + rd1 <= abs2,
        abs2 + rd2 <= file_size,
    )
    s.add(z3.Not(invariants))
    assert s.check() == z3.unsat, "Z3 found an O_DIRECT safetensors alignment/overlap violation!"


def test_z3_tp2_hadamard_nvfp4_mxfp8_block_alignment() -> None:
    """Prove TP=2 shard boundaries never split 128-wide EXL3 Hadamard, 32-wide MXFP8, or 16-wide NVFP4 blocks."""
    s = z3.Solver()
    # Sharded dims: moe_intermediate=2304, wq_b=32768, wo_a=8192, wo_b=8192, engram_wkv=25600, vocab=129280
    moe_half = z3.IntVal(2304 // 2)
    wqb_half = z3.IntVal(32768 // 2)
    woa_half = z3.IntVal(8192 // 2)
    engram_wkv_half = z3.IntVal(25600 // 2)
    vocab_half = z3.IntVal(129280 // 2)

    # Check divisibility by Hadamard(128), MXFP8(32), NVFP4(16)
    bad = z3.Or(
        moe_half % 128 != 0,
        moe_half % 32 != 0,
        moe_half % 16 != 0,
        wqb_half % 128 != 0,
        woa_half % 128 != 0,
        engram_wkv_half % 32 != 0,
        vocab_half % 128 != 0,
    )
    s.add(bad)
    assert s.check() == z3.unsat


# =====================================================================
# 2. Synthetic Bit-Exact End-to-End Tests (Packer + Splicer + O_DIRECT)
# =====================================================================

def _make_raw_bytes(nbytes: int, seed: int) -> bytes:
    # Deterministic non-trivial pattern for bit-exact verification
    return bytes(((i * 31 + seed * 17 + (i >> 8)) & 0xFF) for i in range(nbytes))


def test_pack_engram_tp2_synthetic_bit_exact(tmp_path: pathlib.Path) -> None:
    """End-to-end test of pack_engram_tp2.py on scaled synthetic shards (exact prime boundaries + 4096B O_DIRECT)."""
    # Use small engram_vocab_size=50 -> 24 primes per layer (~1,500 rows/layer)
    syn_cfg = {
        "engram_layer_ids": [1, 14],
        "engram_max_ngram_size": 4,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "engram_vocab_size": 50,
    }
    # Compute exact prime totals first
    seen: set[int] = set()
    totals = []
    for _ in (1, 14):
        s = 0
        for _ in range(3):
            cur = 49
            for _ in range(8):
                cur = engram_packer.find_next_prime(cur, seen)
                seen.add(cur)
                s += cur
        totals.append(s)
    syn_cfg["engram_num_embeddings"] = totals

    raw_dir = tmp_path / "raw_1214"
    raw_dir.mkdir()
    shard_map = {}
    orig_wkv = {}
    for idx, lid in enumerate((1, 14)):
        nrows = totals[idx]
        w_bytes = _make_raw_bytes(nrows * 256, seed=lid * 3 + 1)
        s_bytes = _make_raw_bytes(nrows * 8, seed=lid * 3 + 2)
        q_bytes = _make_raw_bytes(4 * 32 * 2, seed=lid * 3 + 3)
        k_bytes = _make_raw_bytes(4 * 32 * 2, seed=lid * 3 + 4)
        wkv_w = _make_raw_bytes(64 * 32, seed=lid * 3 + 5)
        wkv_s = _make_raw_bytes(2 * 1, seed=lid * 3 + 6)
        orig_wkv[lid] = (wkv_w, wkv_s, q_bytes, k_bytes)

        sp = raw_dir / f"shard_{lid}.safetensors"
        engram_packer.write_aligned_safetensors(
            sp,
            [
                (f"layers.{lid}.engram.embed.weight", "F8_E4M3", [nrows, 256], w_bytes),
                (f"layers.{lid}.engram.embed.scale", "F8_E8M0", [nrows, 8], s_bytes),
                (f"layers.{lid}.engram.q_weight", "BF16", [4, 32], q_bytes),
                (f"layers.{lid}.engram.k_weight", "BF16", [4, 32], k_bytes),
                (f"layers.{lid}.engram.wkv.weight", "F8_E4M3", [64, 32], wkv_w),
                (f"layers.{lid}.engram.wkv.scale", "F8_E8M0", [2, 1], wkv_s),
            ],
            metadata={"format": "pt"},
        )
        shard_map[lid] = sp

    r0_dir, r1_dir = tmp_path / "rank0", tmp_path / "rank1"
    rec = engram_packer.pack_engram_shards(shard_map, syn_cfg, {0: r0_dir, 1: r1_dir}, tp_world=2, verify_samples=32)

    assert all(v["mismatches"] == 0 for v in rec["sample_verification"])
    for r, rdir in ((0, r0_dir), (1, r1_dir)):
        mf = json.loads((rdir / "engram" / "engram_tp2_manifest.json").read_text())
        for lid in ("1", "14"):
            wbin = rdir / "engram" / mf["layers"][lid]["weights_bin"]["file"]
            sbin = rdir / "engram" / mf["layers"][lid]["scales_bin"]["file"]
            assert wbin.stat().st_size % 4096 == 0
            assert sbin.stat().st_size % 4096 == 0
        # Verify resident proj shard passes strict O_DIRECT header validation
        base, hdr, fsz = odirect.read_safetensors_header_odirect(
            rdir / "engram_proj.safetensors", expected_rank=r, expected_world=2, require_4k_align=True
        )
        assert base % 4096 == 0 and fsz % 4096 == 0
        assert hdr["layers.1.engram.wkv.weight"]["shape"] == [32, 32]
        assert hdr["layers.1.engram.wkv.scale"]["shape"] == [1, 1]


def test_build_stage_a_tp2_synthetic_and_odirect_load(tmp_path: pathlib.Path) -> None:
    """End-to-end bit-exact splice + O_DIRECT benchmark + zero-double-slice guard test."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    r0_dir, r1_dir = tmp_path / "rank0", tmp_path / "rank1"

    # Synthetic Shard 3: non-routed spine (fused_wqa_wkv, compressor, wq_b, wo_a, wo_b, attn_sink,
    # shared_experts, vision.blocks.0) + 4 EXL3 3.0b MUL1 experts!
    s3_tensors = [
        ("layers.0.attn.attn_sink", "F32", [64], _make_raw_bytes(64 * 4, 1)),
        ("layers.0.attn.wq_a.weight", "F8_E4M3", [1280, 64], _make_raw_bytes(1280 * 64, 2)),
        ("layers.0.attn.wq_a.scale", "F8_E8M0", [40, 2], _make_raw_bytes(40 * 2, 3)),
        ("layers.0.attn.wkv.weight", "F8_E4M3", [512, 64], _make_raw_bytes(512 * 64, 4)),
        ("layers.0.attn.wkv.scale", "F8_E8M0", [16, 2], _make_raw_bytes(16 * 2, 5)),
        ("layers.0.attn.wq_b.weight", "F8_E4M3", [64, 32], _make_raw_bytes(64 * 32, 6)),
        ("layers.0.attn.wq_b.scale", "F8_E8M0", [2, 1], _make_raw_bytes(2, 7)),
        ("layers.0.attn.wo_a.weight", "F8_E4M3", [64, 32], _make_raw_bytes(64 * 32, 8)),
        ("layers.0.attn.wo_a.scale", "F8_E8M0", [2, 1], _make_raw_bytes(2, 9)),
        ("layers.0.attn.wo_b.weight", "F8_E4M3", [32, 64], _make_raw_bytes(32 * 64, 10)),
        ("layers.0.attn.wo_b.scale", "F8_E8M0", [1, 2], _make_raw_bytes(2, 11)),
        ("layers.0.attn.compressor.wkv.weight", "BF16", [16, 32], _make_raw_bytes(16 * 32 * 2, 12)),
        ("layers.0.attn.compressor.wgate.weight", "BF16", [16, 32], _make_raw_bytes(16 * 32 * 2, 13)),
        ("layers.0.ffn.shared_experts.w1.weight", "F8_E4M3", [64, 32], _make_raw_bytes(64 * 32, 14)),
        ("layers.0.ffn.shared_experts.w1.scale", "F8_E8M0", [2, 1], _make_raw_bytes(2, 15)),
        ("layers.0.ffn.shared_experts.w3.weight", "F8_E4M3", [64, 32], _make_raw_bytes(64 * 32, 16)),
        ("layers.0.ffn.shared_experts.w3.scale", "F8_E8M0", [2, 1], _make_raw_bytes(2, 17)),
        ("layers.0.ffn.shared_experts.w2.weight", "F8_E4M3", [32, 64], _make_raw_bytes(32 * 64, 18)),
        ("layers.0.ffn.shared_experts.w2.scale", "F8_E8M0", [1, 2], _make_raw_bytes(2, 19)),
        ("vision.blocks.0.attn.wqkv.weight", "BF16", [48, 16], _make_raw_bytes(48 * 16 * 2, 20)),
        ("vision.blocks.0.attn.wqkv.bias", "BF16", [48], _make_raw_bytes(48 * 2, 21)),
        ("vision.blocks.0.attn.wo.weight", "BF16", [16, 16], _make_raw_bytes(16 * 16 * 2, 22)),
        ("vision.blocks.0.attn.wo.bias", "BF16", [16], _make_raw_bytes(16 * 2, 23)),
        ("vision.blocks.0.mlp.w1.weight", "BF16", [32, 16], _make_raw_bytes(32 * 16 * 2, 24)),
        ("vision.blocks.0.mlp.w2.weight", "BF16", [16, 16], _make_raw_bytes(16 * 16 * 2, 25)),
    ]
    for e in range(4):
        s3_tensors.extend([
            (f"layers.0.ffn.experts.{e}.w1.trellis", "I16", [4, 4, 48], _make_raw_bytes(4 * 4 * 48 * 2, 100 + e)),
            (f"layers.0.ffn.experts.{e}.w1.svh", "F16", [64], _make_raw_bytes(64 * 2, 110 + e)),
            (f"layers.0.ffn.experts.{e}.w1.suh", "F16", [64], _make_raw_bytes(64 * 2, 120 + e)),
            (f"layers.0.ffn.experts.{e}.w1.mul1", "I32", [], _make_raw_bytes(4, 130 + e)),
            (f"layers.0.ffn.experts.{e}.w3.trellis", "I16", [4, 4, 48], _make_raw_bytes(4 * 4 * 48 * 2, 140 + e)),
            (f"layers.0.ffn.experts.{e}.w3.svh", "F16", [64], _make_raw_bytes(64 * 2, 150 + e)),
            (f"layers.0.ffn.experts.{e}.w3.suh", "F16", [64], _make_raw_bytes(64 * 2, 160 + e)),
            (f"layers.0.ffn.experts.{e}.w3.mul1", "I32", [], _make_raw_bytes(4, 170 + e)),
            (f"layers.0.ffn.experts.{e}.w2.trellis", "I16", [4, 4, 48], _make_raw_bytes(4 * 4 * 48 * 2, 180 + e)),
            (f"layers.0.ffn.experts.{e}.w2.suh", "F16", [64], _make_raw_bytes(64 * 2, 190 + e)),
            (f"layers.0.ffn.experts.{e}.w2.svh", "F16", [64], _make_raw_bytes(64 * 2, 200 + e)),
            (f"layers.0.ffn.experts.{e}.w2.mul1", "I32", [], _make_raw_bytes(4, 210 + e)),
        ])

    s3_path = raw_dir / "model-00003-of-00048.safetensors"
    engram_packer.write_aligned_safetensors(s3_path, s3_tensors, metadata={"format": "pt"})

    # Synthetic Shard 44: DSpark MTP MXFP4 experts + markov_head (replicated!)
    s44_tensors = [
        ("mtp.0.markov_head.embed.weight", "BF16", [32, 16], _make_raw_bytes(32 * 16 * 2, 300)),
        ("mtp.0.markov_head.head.weight", "BF16", [32, 16], _make_raw_bytes(32 * 16 * 2, 301)),
    ]
    for e in range(4):
        s44_tensors.extend([
            (f"mtp.0.ffn.experts.{e}.w1.weight", "I8", [64, 32], _make_raw_bytes(64 * 32, 310 + e)),
            (f"mtp.0.ffn.experts.{e}.w1.scale", "F8_E8M0", [64, 2], _make_raw_bytes(64 * 2, 320 + e)),
            (f"mtp.0.ffn.experts.{e}.w3.weight", "I8", [64, 32], _make_raw_bytes(64 * 32, 330 + e)),
            (f"mtp.0.ffn.experts.{e}.w3.scale", "F8_E8M0", [64, 2], _make_raw_bytes(64 * 2, 340 + e)),
            (f"mtp.0.ffn.experts.{e}.w2.weight", "I8", [64, 32], _make_raw_bytes(64 * 32, 350 + e)),
            (f"mtp.0.ffn.experts.{e}.w2.scale", "F8_E8M0", [64, 2], _make_raw_bytes(64 * 2, 360 + e)),
        ])
    s44_path = raw_dir / "model-00044-of-00048.safetensors"
    engram_packer.write_aligned_safetensors(s44_path, s44_tensors, metadata={"format": "pt"})

    for sidx, sp in ((3, s3_path), (44, s44_path)):
        splicer.splice_single_shard(sidx, sp, {0: r0_dir, 1: r1_dir}, tp_world=2)
        out_name = f"model-{sidx:05d}-of-00046.safetensors"
        vr = splicer.verify_spliced_shard_bit_exact(sidx, sp, r0_dir / out_name, r1_dir / out_name)
        assert vr["mismatches"] == 0

    # Real O_DIRECT benchmark read test on tmp_path (skip O_DIRECT only if tmpfs rejects O_DIRECT with EINVAL)
    try:
        bench = odirect.benchmark_odirect_rank_load(r1_dir, expected_rank=1, expected_world=2, threads=2, hold_resident=True)
        assert bench["checksum_mismatches"] == 0
        assert bench["num_shards"] == 2
        # Verify wrong-rank guard triggers ValueError!
        with pytest.raises(ValueError, match="Rank mismatch"):
            odirect.read_safetensors_header_odirect(r1_dir / "model-00003-of-00046.safetensors", expected_rank=0)
    except OSError as e:
        if e.errno == 22:  # EINVAL on tmpfs
            pytest.skip("tmp_path resides on tmpfs (no O_DIRECT support); real NVMe O_DIRECT tested on msi")
        raise


def test_vllm_tp2_param_spec_matches_splicer_rules() -> None:
    """Cross-check splicer partition rules against nightly container spec (vllm_tp2_param_spec.json)."""
    spec = json.loads(SPEC_PATH.read_text())
    rules = spec["tensor_partition_rules"]
    sample_checks = {
        "embed.weight": "split_dim0",
        "head.weight": "split_dim0",
        "norm.weight": "replicated",
        "aligner.w1.weight": "split_dim0",
        "aligner.w1.bias": "split_dim0",
        "aligner.w2.weight": "split_dim1",
        "aligner.w2.bias": "replicated",
        "vision.blocks.0.attn.wqkv.weight": "split_qkv_dim0",
        "vision.blocks.0.attn.wo.weight": "split_dim1",
        "vision.blocks.0.mlp.w1.weight": "split_merged2_dim0",
        "vision.blocks.0.mlp.w2.weight": "split_dim1",
        "layers.0.attn.attn_sink": "split_dim0",
        "layers.0.attn.wq_b.weight": "split_dim0",
        "layers.0.attn.wo_a.weight": "split_dim0",
        "layers.0.attn.wo_b.weight": "split_dim1",
        "layers.0.attn.indexer.wq_b.weight": "replicated",
        "layers.0.attn.indexer.weights_proj.weight": "replicated",
        "layers.0.ffn.shared_experts.w1.weight": "split_dim0",
        "layers.0.ffn.shared_experts.w2.weight": "split_dim1",
        "mtp.2.markov_head.embed.weight": "replicated",
        "mtp.2.markov_head.head.weight": "replicated",
    }
    for tname, expected in sample_checks.items():
        assert splicer.classify_non_expert_rule(tname) == expected, f"Rule mismatch for {tname}"
    assert "layers.*.attn.indexer.*" not in rules or rules["*.attn.indexer.*"]["mode"] == "replicated"
    assert rules["mtp.*.markov_head.*"]["mode"] == "replicated"
