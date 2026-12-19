"""
Surgical V3-DSV41 — Milestone M2 Formal Z3 Proofs & io_uring Engram Engine Unit Tests
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Verifies:
  1. Z3 Proof: O_DIRECT 4,096B sector alignment, exact byte identity, and strict EOF bounds
     for all real Rank-0/Rank-1 Layer-1 & Layer-14 row indices (0 <= local_row < part_rows).
  2. Z3 BitVec(64) Proof: 2/3/4-gram hash arithmetic never overflows int64, rolling >= 0 always,
     C signed % == Python/Triton modulo, and every hashed row fits strictly in int32 & table bounds.
  3. Z3 Proof: Monotonic local_row sort guarantees monotonic 4K weight/scale sectors, and
     multi-ring slice partitioning [floor(U*r/R), floor(U*(r+1)/R)) is disjoint & complete.
  4. Z3 Proof: ENGRAM_PIN_SCALES=auto memory-safety invariant (Stage-A -> 0, Stage-B -> 1).
  5. Exact C11 Layer-0 2/3/4-gram hasher parity against pure-Python reference of upstream
     vllm/models/deepseek_v41/common/engram.py (_hash_ids_kernel) across ragged prefill,
     padded query_start_loc, lookback_token_ids, dead_mask, and lookback_dead_mask.
  6. Real Linux io_uring + strict O_DIRECT end-to-end tests:
     - ENGRAM_PIN_SCALES=1 (0 scale NVMe reads) vs ENGRAM_PIN_SCALES=0 (128 MiB 4K-sector LRU)
     - 4-ring parallel burst dedup/sort, 1 GiB hot-row cache hits, DEAD_ID zeroing
     - Priority async prefetch (L1 HIGH + L14 LOW), APST keepalive pings, strict O_DIRECT guard.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import time
import tempfile
import numpy as np
import pytest
import z3

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
VLLM_EXT = str(PROJECT_ROOT / "vllm_ext")
if VLLM_EXT not in sys.path:
    sys.path.insert(0, VLLM_EXT)

import engram_nvme_layer as enl  # noqa: E402

ENGRAM_RECEIPT = PROJECT_ROOT / "reports" / "receipts" / "m1" / "engram_pack_receipt.json"
CONFIG_1214 = PROJECT_ROOT / "reports" / "receipts" / "m0" / "manifests" / "deepseek_1214" / "config.json"


# =============================================================================
# 1. Formal Z3 Proofs
# =============================================================================

def test_z3_engram_uring_sector_offset_and_bounds() -> None:
    """Prove 4096B O_DIRECT alignment, exact byte identity, and strict EOF bounds for all M1 packs."""
    receipt = json.loads(ENGRAM_RECEIPT.read_text())
    sector = 4096

    for rank_str in ("0", "1"):
        layers = receipt["rank_manifests"][rank_str]["layers"]
        for lid_str in ("1", "14"):
            linfo = layers[lid_str]
            part_rows = int(linfo["part_num_embeddings"])
            w_file_bytes = int(linfo["weights_bin"]["padded_file_bytes"])
            s_file_bytes = int(linfo["scales_bin"]["padded_file_bytes"])

            # Prove for ALL local_row in [0, part_rows):
            s = z3.Solver()
            r = z3.Int("local_row")
            s.add(r >= 0, r < part_rows)

            w_sec = r / 16
            w_off = w_sec * sector
            w_in_sec = (r % 16) * 256

            s_sec = r / 512
            s_off = s_sec * sector
            s_in_sec = (r % 512) * 8

            invariants = z3.And(
                w_off >= 0,
                w_off % sector == 0,
                w_off + sector <= w_file_bytes,
                w_in_sec >= 0,
                w_in_sec + 256 <= sector,
                w_off + w_in_sec == r * 256,
                s_off >= 0,
                s_off % sector == 0,
                s_off + sector <= s_file_bytes,
                s_in_sec >= 0,
                s_in_sec + 8 <= sector,
                s_off + s_in_sec == r * 8,
            )
            s.add(z3.Not(invariants))
            assert s.check() == z3.unsat, (
                f"Z3 counterexample for rank={rank_str} L{lid_str}: {s.model()}"
            )


def test_z3_engram_hash_no_int64_overflow_and_c_py_mod_equivalence() -> None:
    """Formal 3-lemma proof (Int + BitVec64): no int64 overflow, rolling >= 0, C % == Python %, fits int32."""
    cfg = json.loads(CONFIG_1214.read_text())["text_config"]
    comp_vocab = int(cfg["engram_compressed_vocab_size"])  # 99092
    max_long = (1 << 63) - 1
    mult_bound = (max_long // comp_vocab) // 2
    max_mult = (mult_bound - 1) * 2 + 1

    # Lemma 1 (Exact Int): 0 <= v < comp_vocab and 1 <= m <= max_mult => 0 <= v * m <= INT64_MAX
    s1 = z3.Solver()
    v, m = z3.Ints("v m")
    s1.add(v >= 0, v < comp_vocab, m >= 1, m <= max_mult)
    s1.add(z3.Or(v * m < 0, v * m > max_long))
    assert s1.check() == z3.unsat, "Lemma 1 failed: v * m can overflow signed int64!"

    # Lemma 2 (BitVec64): XOR of 4 non-negative int64 values ALWAYS has sign bit 0 (rolling >= 0)
    s2 = z3.Solver()
    p0, p1, p2, p3 = z3.BitVecs("p0 p1 p2 p3", 64)
    for p in (p0, p1, p2, p3):
        s2.add(z3.Extract(63, 63, p) == 0)
    rolling = p0 ^ p1 ^ p2 ^ p3
    s2.add(z3.Or(z3.Extract(63, 63, rolling) != 0, rolling < 0))
    assert s2.check() == z3.unsat, "Lemma 2 failed: rolling XOR became negative!"

    # Lemma 3 (Int + BitVec): For any rolling >= 0 and any real L1/L14 (prime, offset),
    # C signed truncated remainder == Python/Triton modulo, stays in [0, prime), and fits int32 & table bounds.
    receipt = json.loads(ENGRAM_RECEIPT.read_text())
    s3 = z3.Solver()
    roll_i, prime_i, off_i = z3.Ints("roll_i prime_i off_i")
    s3.add(roll_i >= 0, roll_i <= max_long)
    s3.add(prime_i >= 16_000_057, prime_i <= 16_000_889)
    s3.add(off_i >= 0, off_i <= 368_015_793)
    rem = roll_i % prime_i
    # Since roll_i >= 0 and prime_i > 0, C truncated quotient q = roll_i / prime_i >= 0 and r = roll_i - q*prime_i == rem
    q = roll_i / prime_i
    c_rem = roll_i - q * prime_i
    hashed = c_rem + off_i
    s3.add(z3.Or(c_rem != rem, rem < 0, rem >= prime_i, hashed < 0, hashed >= (1 << 31), hashed > 384_016_682))
    assert s3.check() == z3.unsat, "Lemma 3 failed: C % != Python % or int32 overflow!"

    # Also verify exact BitVec(64) SRem == URem on concrete boundary primes (L1 col 0 & L14 col 23)
    for concrete_p in (16_000_057, 16_000_889):
        sbv = z3.Solver()
        rbv = z3.BitVec("rbv", 64)
        pbv = z3.BitVecVal(concrete_p, 64)
        sbv.add(z3.Extract(63, 63, rbv) == 0)
        sbv.add(z3.SRem(rbv, pbv) != z3.URem(rbv, pbv))
        assert sbv.check() == z3.unsat

    # Verify every real (prime, offset) pair across L1 & L14 stays strictly within total_rows
    for lid_str in ("1", "14"):
        linfo = receipt["rank_manifests"]["1"]["layers"][lid_str]
        total_rows = int(linfo["total_rows"])
        for p_val, o_val in zip(linfo["all_head_sizes"], linfo["all_offsets"]):
            assert o_val + p_val <= total_rows < (1 << 31)


def test_z3_monotonic_sort_and_ring_partition_completeness() -> None:
    """Prove local_row sort guarantees monotonic 4K sectors and ring slicing is disjoint & complete."""
    # (A) Monotonicity: r1 <= r2 => (r1 // 16) <= (r2 // 16) and (r1 // 512) <= (r2 // 512)
    s_m = z3.Solver()
    r1, r2 = z3.Ints("r1 r2")
    s_m.add(r1 >= 0, r2 >= 0, r1 <= r2)
    s_m.add(z3.Or((r1 / 16) > (r2 / 16), (r1 / 512) > (r2 / 512)))
    assert s_m.check() == z3.unsat

    # (B) Multi-ring contiguous partition [floor(U*r/R), floor(U*(r+1)/R)) for R in 1..4
    for num_rings in (1, 2, 3, 4):
        s_p = z3.Solver()
        U = z3.Int("U")
        idx = z3.Int("idx")
        s_p.add(U >= 1, U <= 1_000_000)
        s_p.add(idx >= 0, idx < U)

        belongs = []
        for r in range(num_rings):
            lo = (U * r) / num_rings
            hi = (U * (r + 1)) / num_rings
            belongs.append(z3.And(idx >= lo, idx < hi))

        # Every idx must belong to EXACTLY ONE ring
        owner_count = z3.Sum([z3.If(b, 1, 0) for b in belongs])
        s_p.add(owner_count != 1)
        assert s_p.check() == z3.unsat, f"Ring partition error for R={num_rings}"


def test_z3_pin_scales_auto_memory_safety() -> None:
    """Prove ENGRAM_PIN_SCALES=auto preserves >= 11.5 GiB headroom (Stage A -> 0, Stage B -> 1)."""
    gib = 1024 ** 3
    scales_total = 1_536_036_864 + 1_536_077_824  # exact Rank-1 L1 + L14 scales (2.861 GiB)
    min_free = int(11.5 * gib)

    s = z3.Solver()
    mem_avail = z3.Int("mem_avail")
    s.add(mem_avail >= 0, mem_avail <= 256 * gib)
    auto_pin = mem_avail >= (scales_total + min_free)
    post_free = z3.If(auto_pin, mem_avail - scales_total, mem_avail)

    # Prove: whenever auto selects pin=1, post_free >= min_free ALWAYS holds
    s.add(auto_pin, post_free < min_free)
    assert s.check() == z3.unsat

    # Verify concrete Stage-A (12.35 GiB) -> 0 and Stage-B (15.30 GiB) -> 1
    assert not (int(12.35 * gib) >= scales_total + min_free)
    assert int(15.30 * gib) >= scales_total + min_free


# =============================================================================
# 2. Pure-Python Reference of Upstream _hash_ids_kernel + Parity Tests
# =============================================================================

def _reference_hash_ids_py(
    input_ids: np.ndarray,
    token_map: np.ndarray,
    dead_mask: np.ndarray,
    positions: np.ndarray,
    query_start_loc: np.ndarray,
    multipliers: np.ndarray,
    primes: np.ndarray,
    offsets: np.ndarray,
    lookback_token_ids: np.ndarray,
    lookback_dead_mask: np.ndarray,
    pad_id: int,
) -> np.ndarray:
    """Line-by-line Python reference of vllm/models/deepseek_v41/common/engram.py:_hash_ids_kernel."""
    num_tokens = len(input_ids)
    num_layers, max_ngram = multipliers.shape
    n_cols = primes.shape[1]
    num_heads = n_cols // (max_ngram - 1)
    num_query_rows = len(query_start_loc) - 1
    lookback_depth = lookback_token_ids.shape[1]
    out = np.empty((num_tokens, num_layers, n_cols), dtype=np.int32)

    for tok in range(num_tokens):
        lo, hi = 0, num_query_rows
        while lo < hi:
            mid = (lo + hi) // 2
            if tok >= int(query_start_loc[mid + 1]):
                lo = mid + 1
            else:
                hi = mid
        req = min(lo, num_query_rows - 1)
        chunk_idx = min(int(query_start_loc[req]), num_tokens - 1)
        chunk_start = int(positions[chunk_idx])
        pos = int(positions[tok])

        for layer in range(num_layers):
            blocked = False
            rolling = 0
            for shift in range(max_ngram):
                lookback = pos - shift
                in_batch = lookback >= chunk_start
                if in_batch:
                    bidx = max(tok - shift, 0)
                    src = -1 if bool(dead_mask[bidx]) else int(token_map[int(input_ids[bidx])])
                else:
                    col = chunk_start - 1 - lookback
                    in_window = 0 <= col < lookback_depth
                    if in_window:
                        wtok = int(lookback_token_ids[req, col])
                        if wtok >= 0:
                            src = -1 if bool(lookback_dead_mask[req, col]) else int(token_map[wtok])
                        else:
                            src = pad_id
                    else:
                        src = pad_id
                blocked = blocked or (lookback < 0) or (src == -1)
                val = pad_id if blocked else src
                rolling ^= val * int(multipliers[layer, shift])
                if shift > 0:
                    cbase = (shift - 1) * num_heads
                    for h in range(num_heads):
                        c = cbase + h
                        out[tok, layer, c] = int((rolling % int(primes[layer, c])) + int(offsets[layer, c]))
    return out


def test_c11_hasher_matches_reference_all_edge_cases() -> None:
    """Bit-exact parity across ragged prefill, padded query_start_loc, lookback, and dead masks."""
    cfg = json.loads(CONFIG_1214.read_text())["text_config"]
    rng = np.random.default_rng(20261215)
    raw_vocab = int(cfg["vocab_size"])  # 129280
    comp_vocab = int(cfg["engram_compressed_vocab_size"])  # 99092

    # Deterministic synthetic compressed token map covering [0, 99092)
    tmap = rng.integers(0, comp_vocab, size=(raw_vocab,), dtype=np.int32)
    hasher = enl.EngramEarlyHasher.from_config_and_token_map(cfg, tmap, comp_vocab)

    # Case 1: Ragged multi-request batch with repeated padding boundaries + chunk lookback + dead masks
    # Req 0: 7 tokens starting at pos 0 (BOS -> lookback < 0)
    # Req 1: 5 tokens starting at pos 100 (needs lookback_token_ids[1, 0..2] with 1 dead token)
    # Req 2: 1 token decode at pos 500 (needs full 3-token lookback, with unknown -1 slot)
    # Req 3 & 4: empty padded query_start_loc boundaries (CUDA graph padding!)
    qsl = np.array([0, 7, 12, 13, 13, 13], dtype=np.int32)
    num_tokens = 13
    input_ids = rng.integers(0, raw_vocab, size=(num_tokens,), dtype=np.int32)
    positions = np.array(
        [0, 1, 2, 3, 4, 5, 6, 100, 101, 102, 103, 104, 500], dtype=np.int64
    )
    dead_mask = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.uint8)
    lookback_tok = np.array([
        [-1, -1, -1],
        [42, 1337, 99999],
        [12345, -1, 777],
        [-1, -1, -1],
        [-1, -1, -1],
    ], dtype=np.int32)
    lookback_dead = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ], dtype=np.uint8)

    got = hasher.hash_cpu(input_ids, positions, qsl, dead_mask, lookback_tok, lookback_dead)
    ref = _reference_hash_ids_py(
        input_ids, tmap, dead_mask, positions, qsl,
        hasher.multipliers, hasher.primes, hasher.offsets,
        lookback_tok, lookback_dead, hasher.pad_id,
    )
    assert np.array_equal(got, ref), f"Mismatch count: {np.count_nonzero(got != ref)}"

    # Verify Rank-1 local row extraction matches [head_start:head_end] - vocab_start
    receipt = json.loads(ENGRAM_RECEIPT.read_text())
    for lidx, lid_str in enumerate(("1", "14")):
        linfo = receipt["rank_manifests"]["1"]["layers"][lid_str]
        local = hasher.extract_local_rows(
            got,
            layer_idx=lidx,
            head_start=linfo["head_start"],
            part_cols=linfo["part_n_hash_cols"],
            vocab_start=linfo["vocab_start_idx"],
            part_rows=linfo["part_num_embeddings"],
        )
        expected = got[:, lidx, 12:24] - int(linfo["vocab_start_idx"])
        assert np.array_equal(local, expected)
        assert (local >= 0).all() and (local < linfo["part_num_embeddings"]).all()


# =============================================================================
# 3. Real io_uring + Strict O_DIRECT End-to-End Engine Tests
# =============================================================================

@pytest.fixture
def odirect_disk_dir() -> pathlib.Path:
    """Create a temporary directory on real disk (not tmpfs) so strict O_DIRECT + io_uring runs."""
    base = PROJECT_ROOT / ".pytest_odirect_tmp"
    base.mkdir(parents=True, exist_ok=True)
    d = pathlib.Path(tempfile.mkdtemp(prefix="engram_m2_", dir=str(base)))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


def _make_synthetic_engram_dir(engram_dir: pathlib.Path, part_rows: int = 8192) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Create 4096B-aligned synthetic L1 & L14 Rank-1 .weights.bin and .scales.bin files."""
    engram_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)
    truth: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    layers_mf = {}

    for lid, v_start in ((1, 100_000), (14, 200_000)):
        # Generate valid finite FP8 E4M3 bytes (avoid 0x7F/0xFF NaN encodings) and UE8M0 scales in [115..135]
        w = rng.integers(0, 126, size=(part_rows, 256), dtype=np.uint8)
        signs = rng.integers(0, 2, size=(part_rows, 256), dtype=np.uint8) << 7
        w = (w | signs).astype(np.uint8)
        s = rng.integers(115, 136, size=(part_rows, 8), dtype=np.uint8)
        truth[lid] = (w, s)

        w_bytes = w.tobytes()
        s_bytes = s.tobytes()
        w_pad = ((len(w_bytes) + 4095) // 4096) * 4096 - len(w_bytes)
        s_pad = ((len(s_bytes) + 4095) // 4096) * 4096 - len(s_bytes)

        wf = f"engram_layer{lid}_rank1.weights.bin"
        sf = f"engram_layer{lid}_rank1.scales.bin"
        (engram_dir / wf).write_bytes(w_bytes + b"\x00" * w_pad)
        (engram_dir / sf).write_bytes(s_bytes + b"\x00" * s_pad)

        layers_mf[str(lid)] = {
            "rank": 1,
            "head_start": 12,
            "head_end": 24,
            "part_n_hash_cols": 12,
            "vocab_start_idx": v_start,
            "vocab_end_idx": v_start + part_rows,
            "part_num_embeddings": part_rows,
            "weights_bin": {"file": wf, "padded_file_bytes": len(w_bytes) + w_pad},
            "scales_bin": {"file": sf, "padded_file_bytes": len(s_bytes) + s_pad},
        }

    manifest = {
        "format": "surgical-v3-engram-odirect-v1",
        "tp_rank": 1,
        "tp_world": 2,
        "sector_align_bytes": 4096,
        "layers": layers_mf,
    }
    (engram_dir / "engram_tp2_manifest.json").write_text(json.dumps(manifest, indent=2))
    return truth


@pytest.mark.parametrize("pin_scales", ["1", "0", "auto"])
def test_odirect_uring_bit_exact_all_modes(odirect_disk_dir: pathlib.Path, pin_scales: str) -> None:
    """Verify bit-exact io_uring O_DIRECT reads, dedup, cache hits, DEAD_ID zeroing, and keepalive."""
    part_rows = 4096 + 37  # non-multiple of 512 to exercise EOF padding!
    engram_dir = odirect_disk_dir / f"engram_pin_{pin_scales}"
    truth = _make_synthetic_engram_dir(engram_dir, part_rows=part_rows)

    with enl.EngramNVMeEngine(
        engram_dir,
        num_rings=4,
        ring_entries=128,
        row_cache_bytes=16 * 1024 * 1024,
        pin_scales=pin_scales,
        scale_cache_bytes=2 * 1024 * 1024,
        keepalive_interval_ms=15,
        pin_staging_memory=False,
    ) as eng:
        st0 = eng.get_stats()
        if pin_scales == "1":
            assert st0["pin_scales_effective"] == 1
            assert st0["scales_pinned_bytes"] > 0
        elif pin_scales == "0":
            assert st0["pin_scales_effective"] == 0
            assert st0["scales_pinned_bytes"] == 0
            assert st0["scale_cache_capacity_sectors"] > 0

        # Build a challenging 200-token (2,400 rows) batch with:
        # - boundary rows (0, 1, 15, 16, 511, 512, part_rows-1)
        # - heavy duplicates (testing monotonic sort + sector dedup!)
        # - invalid / DEAD_ID rows (-1, -99, part_rows, part_rows + 500)
        rng = np.random.default_rng(777)
        q_l1 = rng.integers(0, part_rows, size=(200, 12), dtype=np.int32)
        q_l1[0, :7] = [0, 1, 15, 16, 511, 512, part_rows - 1]
        q_l1[1, :4] = [-1, -99, part_rows, part_rows + 500]
        q_l1[2:10] = q_l1[0]  # 8x duplicate rows -> dedup test!

        q_l14 = rng.integers(0, part_rows, size=(200, 12), dtype=np.int32)
        q_l14[0, :4] = [0, 15, 16, part_rows - 1]
        q_l14[5, :] = -1

        # Submit L1 (HIGH) and L14 (LOW) back-to-back asynchronously
        h1 = eng.prefetch_layer_async(1, q_l1, is_global_ids=False, priority=1)
        h14 = eng.prefetch_layer_async(14, q_l14, is_global_ids=False, priority=0)

        w1, s1 = eng.wait_raw(h1)
        w14, s14 = eng.wait_raw(h14)

        for lid, q, got_w, got_s in ((1, q_l1, w1, s1), (14, q_l14, w14, s14)):
            tw, ts = truth[lid]
            valid = (q >= 0) & (q < part_rows)
            safe_q = np.where(valid, q, 0)
            exp_w = np.where(valid[..., None], tw[safe_q], 0)
            exp_s = np.where(valid[..., None], ts[safe_q], 0)
            assert np.array_equal(got_w, exp_w), f"Weight mismatch L{lid} pin_scales={pin_scales}"
            assert np.array_equal(got_s, exp_s), f"Scale mismatch L{lid} pin_scales={pin_scales}"

        st1 = eng.get_stats()
        assert st1["invalid_rows_zeroed"] == 16  # 4 in L1 + 12 in L14
        assert st1["dedup_saved_weight_reads"] > 0
        if st1["pin_scales_effective"] == 1:
            assert st1["scale_nvme_reads"] == 0, "pin_scales=1 must issue ZERO scale NVMe reads!"
        else:
            assert st1["scale_nvme_reads"] > 0
            assert st1["dedup_saved_scale_reads"] > 0

        # Repeat exact same query: 100% hot-row cache hits, ZERO additional NVMe reads!
        w_reads_before = st1["weight_nvme_reads"]
        s_reads_before = st1["scale_nvme_reads"]
        h1_warm = eng.prefetch_layer_async(1, q_l1, is_global_ids=False, priority=1)
        w1_warm, s1_warm = eng.wait_raw(h1_warm)
        assert np.array_equal(w1_warm, w1) and np.array_equal(s1_warm, s1)
        st2 = eng.get_stats()
        assert st2["weight_nvme_reads"] == w_reads_before
        assert st2["scale_nvme_reads"] == s_reads_before
        assert st2["row_cache_hits"] >= 200 * 12 - 4

        # Verify APST keepalive fires after > 15ms idle
        time.sleep(0.055)
        st3 = eng.get_stats()
        assert st3["keepalive_pings"] >= 1, f"Expected keepalive pings >= 1, got {st3['keepalive_pings']}"


def test_strict_odirect_rejects_unaligned_file(odirect_disk_dir: pathlib.Path) -> None:
    """Zero silent fallback: unaligned file sizes MUST be rejected loudly with EINVAL."""
    bad_w = odirect_disk_dir / "bad.weights.bin"
    bad_s = odirect_disk_dir / "bad.scales.bin"
    bad_w.write_bytes(b"\x00" * 5000)  # NOT a multiple of 4096!
    bad_s.write_bytes(b"\x00" * 4096)

    with enl.EngramNVMeEngine(
        num_rings=1,
        ring_entries=64,
        row_cache_bytes=0,
        pin_scales="0",
        scale_cache_bytes=0,
        keepalive_interval_ms=0,
        pin_staging_memory=False,
    ) as eng:
        with pytest.raises(OSError):
            eng.add_layer(1, bad_w, bad_s, part_num_embeddings=16, vocab_start_idx=0, head_start=0, part_n_hash_cols=12)
