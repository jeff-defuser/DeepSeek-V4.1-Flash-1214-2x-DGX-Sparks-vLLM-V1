#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M1 TP=2 Engram NVMe Packer & Resident Projection Extractor
Apache License 2.0 (Clean-Room)

Implements Carbon Directives 1 & 2:
  1. Partitions layers.{1,14}.engram.embed.{weight,scale} across TP=2 along the
     EXACT prime head_sizes row boundaries (12 of 24 hash columns per rank) matching
     vllm/models/deepseek_v41/common/engram.py (EngramLayout + vocab_start_idx..vocab_end_idx).
     NEVER uses a naive total_rows // 2 split.
  2. Eliminates 264B->4096B sector straddling completely by storing:
       - engram_layer{L}_rank{R}.weights.bin : [part_rows, 256] FP8 E4M3 (16 rows / 4096B sector, 0 straddle)
       - engram_layer{L}_rank{R}.scales.bin  : [part_rows, 8]   UE8M0    (512 rows / 4096B sector, 0 straddle)
     Both files are zero-padded at EOF to an exact multiple of 4,096 bytes for O_DIRECT.
  3. Extracts the 4 small resident projection tensors per Engram layer
     (q_weight, k_weight replicated; wkv.weight, wkv.scale TP=2 split on dim 0)
     into 4,096B-aligned pre-sharded safetensors (engram_proj.safetensors) per rank.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import random
import struct
import time
from typing import Any

ALIGN_BYTES = 4096
STREAM_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB streaming chunks (low RAM footprint)


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 2**32 (matches vLLM engram.py)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 7, 61):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def compute_engram_tp2_layout(text_config: dict[str, Any], tp_world: int = 2) -> dict[int, dict[str, Any]]:
    """Compute exact prime head_sizes & TP row slices matching vLLM EngramLayout."""
    layer_ids: list[int] = list(text_config["engram_layer_ids"])
    num_embeddings: list[int] = list(text_config["engram_num_embeddings"])
    max_ngram_size: int = int(text_config["engram_max_ngram_size"])
    n_heads: int = int(text_config["engram_n_heads"])
    head_dim: int = int(text_config["engram_head_dim"])
    engram_vocab_size: int = int(text_config["engram_vocab_size"])
    scale_block_size = 32
    scale_dim = head_dim // scale_block_size
    assert head_dim == 256 and scale_dim == 8
    assert ALIGN_BYTES % head_dim == 0, "head_dim must divide 4096B sector"
    assert ALIGN_BYTES % scale_dim == 0, "scale_dim must divide 4096B sector"

    seen: set[int] = set()
    result: dict[int, dict[str, Any]] = {}
    for idx, lid in enumerate(layer_ids):
        per_ngram = []
        for _ in range(max_ngram_size - 1):
            sizes = []
            cur = engram_vocab_size - 1
            for _ in range(n_heads):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                sizes.append(cur)
            per_ngram.append(sizes)
        flat = [p for grp in per_ngram for p in grp]
        n_cols = len(flat)
        assert n_cols % tp_world == 0, f"n_hash_cols={n_cols} not divisible by tp_world={tp_world}"
        total_rows = sum(flat)
        if total_rows != int(num_embeddings[idx]):
            raise ValueError(
                f"Layer {lid}: prime sum {total_rows} != config engram_num_embeddings {num_embeddings[idx]}"
            )
        offsets = []
        acc = 0
        for p in flat:
            offsets.append(acc)
            acc += p

        part_cols = n_cols // tp_world
        ranks = {}
        for r in range(tp_world):
            h_start = r * part_cols
            h_end = h_start + part_cols
            v_start = sum(flat[:h_start])
            v_end = sum(flat[:h_end])
            ranks[r] = {
                "rank": r,
                "head_start": h_start,
                "head_end": h_end,
                "part_n_hash_cols": part_cols,
                "vocab_start_idx": v_start,
                "vocab_end_idx": v_end,
                "part_num_embeddings": v_end - v_start,
                "head_sizes": flat[h_start:h_end],
            }
        result[lid] = {
            "layer_id": lid,
            "total_rows": total_rows,
            "n_hash_cols": n_cols,
            "head_dim": head_dim,
            "scale_block_size": scale_block_size,
            "scale_dim": scale_dim,
            "head_sizes": flat,
            "offsets": offsets,
            "ranks": ranks,
        }
    return result


def read_safetensors_header(path: pathlib.Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


def write_aligned_safetensors(
    out_path: pathlib.Path,
    tensors: list[tuple[str, str, list[int], bytes | memoryview]],
    metadata: dict[str, str],
    align: int = ALIGN_BYTES,
) -> dict[str, Any]:
    """Write a standard safetensors file where data_base and every tensor offset are 4096B-aligned."""
    header_obj: dict[str, Any] = {"__metadata__": dict(metadata)}
    rel_offset = 0
    layout = []
    for name, dtype, shape, payload in tensors:
        nbytes = len(payload)
        start = align_up(rel_offset, align)
        end = start + nbytes
        header_obj[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, end],
        }
        layout.append((name, start, nbytes, payload))
        rel_offset = end

    raw_json = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    # Pad JSON header with trailing ASCII spaces so (8 + header_len) % align == 0
    padded_base = align_up(8 + len(raw_json), align)
    hdr_pad = padded_base - (8 + len(raw_json))
    hdr_bytes = raw_json + (b" " * hdr_pad)
    assert (8 + len(hdr_bytes)) % align == 0

    total_payload_padded = align_up(rel_offset, align)
    total_file_size = padded_base + total_payload_padded

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        cur = 0
        for _name, start, nbytes, payload in layout:
            if start > cur:
                f.write(b"\x00" * (start - cur))
                cur = start
            f.write(payload)
            cur += nbytes
        if total_payload_padded > cur:
            f.write(b"\x00" * (total_payload_padded - cur))
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(out_path)
    assert out_path.stat().st_size == total_file_size
    assert total_file_size % align == 0
    return {
        "file": out_path.name,
        "data_base_offset": padded_base,
        "file_size_bytes": total_file_size,
        "num_tensors": len(tensors),
    }


def _stream_slice_to_aligned_bin(
    src_fd: int,
    src_abs_start: int,
    nbytes: int,
    dst_path: pathlib.Path,
    align: int = ALIGN_BYTES,
) -> dict[str, Any]:
    """Stream exact byte slice [src_abs_start, src_abs_start + nbytes) into 4096B EOF-padded file."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    padded_size = align_up(nbytes, align)
    pad_bytes = padded_size - nbytes
    h = hashlib.sha256()

    t0 = time.monotonic()
    with open(tmp_path, "wb") as out_f:
        try:
            os.posix_fallocate(out_f.fileno(), 0, padded_size)
        except OSError:
            pass
        remaining = nbytes
        offset = src_abs_start
        while remaining > 0:
            to_read = min(STREAM_CHUNK_BYTES, remaining)
            buf = os.pread(src_fd, to_read, offset)
            if len(buf) != to_read:
                raise RuntimeError(f"Short pread at offset {offset}: got {len(buf)}, want {to_read}")
            h.update(buf)
            out_f.write(buf)
            offset += to_read
            remaining -= to_read
        if pad_bytes > 0:
            out_f.write(b"\x00" * pad_bytes)
        out_f.flush()
        os.fsync(out_f.fileno())
    tmp_path.replace(dst_path)
    elapsed = time.monotonic() - t0
    assert dst_path.stat().st_size == padded_size
    assert padded_size % align == 0
    return {
        "file": dst_path.name,
        "payload_bytes": nbytes,
        "padded_file_bytes": padded_size,
        "eof_pad_bytes": pad_bytes,
        "payload_sha256": h.hexdigest(),
        "elapsed_s": round(elapsed, 2),
        "throughput_GBps": round(nbytes / max(1e-6, elapsed) / 1e9, 3),
    }


def _dtype_itemsize(dtype: str) -> int:
    return {
        "F64": 8, "I64": 8, "U64": 8,
        "F32": 4, "I32": 4, "U32": 4,
        "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
        "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1,
    }[dtype]


def pack_engram_shards(
    shard_map: dict[int, pathlib.Path],
    text_config: dict[str, Any],
    rank_out_dirs: dict[int, pathlib.Path],
    tp_world: int = 2,
    verify_samples: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Pack Engram NVMe weight/scale files + extract resident TP=2 wkv/q/k projections."""
    layout = compute_engram_tp2_layout(text_config, tp_world=tp_world)
    rank_manifests: dict[int, dict[str, Any]] = {
        r: {
            "format": "surgical-v3-engram-odirect-v1",
            "tp_rank": r,
            "tp_world": tp_world,
            "sector_align_bytes": ALIGN_BYTES,
            "row_weight_bytes": 256,
            "row_scale_bytes": 8,
            "rows_per_weight_sector": ALIGN_BYTES // 256,
            "rows_per_scale_sector": ALIGN_BYTES // 8,
            "layers": {},
        }
        for r in range(tp_world)
    }
    rank_proj_tensors: dict[int, list[tuple[str, str, list[int], bytes]]] = {r: [] for r in range(tp_world)}
    verify_receipts: list[dict[str, Any]] = []

    for lid, linfo in layout.items():
        shard_path = shard_map[lid]
        data_base, hdr = read_safetensors_header(shard_path)
        w_key = f"layers.{lid}.engram.embed.weight"
        s_key = f"layers.{lid}.engram.embed.scale"
        assert hdr[w_key]["dtype"] == "F8_E4M3" and hdr[w_key]["shape"] == [linfo["total_rows"], 256]
        assert hdr[s_key]["dtype"] == "F8_E8M0" and hdr[s_key]["shape"] == [linfo["total_rows"], 8]

        w_abs_base = data_base + hdr[w_key]["data_offsets"][0]
        s_abs_base = data_base + hdr[s_key]["data_offsets"][0]

        src_fd = os.open(shard_path, os.O_RDONLY)
        try:
            # 1. Stream rank-partitioned NVMe weight & scale bins
            for r in range(tp_world):
                rinfo = linfo["ranks"][r]
                v_start = rinfo["vocab_start_idx"]
                part_rows = rinfo["part_num_embeddings"]
                engram_dir = rank_out_dirs[r] / "engram"
                engram_dir.mkdir(parents=True, exist_ok=True)

                w_dst = engram_dir / f"engram_layer{lid}_rank{r}.weights.bin"
                s_dst = engram_dir / f"engram_layer{lid}_rank{r}.scales.bin"

                print(
                    f"[engram] L{lid} Rank {r}: rows [{v_start:,}, {rinfo['vocab_end_idx']:,}) "
                    f"({part_rows:,} rows = {part_rows*256/1024**3:.3f} GiB W + {part_rows*8/1024**3:.3f} GiB S)",
                    flush=True,
                )
                w_rec = _stream_slice_to_aligned_bin(src_fd, w_abs_base + v_start * 256, part_rows * 256, w_dst)
                s_rec = _stream_slice_to_aligned_bin(src_fd, s_abs_base + v_start * 8, part_rows * 8, s_dst)

                rank_manifests[r]["layers"][str(lid)] = {
                    **rinfo,
                    "total_rows": linfo["total_rows"],
                    "all_head_sizes": linfo["head_sizes"],
                    "all_offsets": linfo["offsets"],
                    "weights_bin": w_rec,
                    "scales_bin": s_rec,
                }

                # Bit-exact sample verification including exact 4096B sector boundary rows
                if verify_samples > 0:
                    rng = random.Random(seed + lid * 100 + r)
                    boundary_rows = [0, 1, 15, 16, 511, 512, part_rows - 2, part_rows - 1]
                    sample_rows = sorted({
                        idx for idx in boundary_rows if 0 <= idx < part_rows
                    } | {rng.randrange(part_rows) for _ in range(min(verify_samples, part_rows))})
                    with open(w_dst, "rb") as wf, open(s_dst, "rb") as sf:
                        for local_row in sample_rows:
                            global_row = v_start + local_row
                            # Weight row check (256B)
                            src_w = os.pread(src_fd, 256, w_abs_base + global_row * 256)
                            wf.seek(local_row * 256)
                            dst_w = wf.read(256)
                            if src_w != dst_w:
                                raise AssertionError(f"Weight mismatch L{lid} rank={r} local_row={local_row}")
                            # Scale row check (8B)
                            src_s = os.pread(src_fd, 8, s_abs_base + global_row * 8)
                            sf.seek(local_row * 8)
                            dst_s = sf.read(8)
                            if src_s != dst_s:
                                raise AssertionError(f"Scale mismatch L{lid} rank={r} local_row={local_row}")
                    verify_receipts.append({
                        "layer_id": lid,
                        "rank": r,
                        "rows_verified": len(sample_rows),
                        "mismatches": 0,
                    })

            # 2. Extract small resident projection tensors (wkv split dim0; q_weight/k_weight replicated)
            for proj_suf, split_dim0 in (
                ("q_weight", False),
                ("k_weight", False),
                ("wkv.weight", True),
                ("wkv.scale", True),
            ):
                tname = f"layers.{lid}.engram.{proj_suf}"
                tmeta = hdr[tname]
                dt = tmeta["dtype"]
                shape = list(tmeta["shape"])
                t_start, t_end = tmeta["data_offsets"]
                raw = os.pread(src_fd, t_end - t_start, data_base + t_start)
                if not split_dim0:
                    for r in range(tp_world):
                        rank_proj_tensors[r].append((tname, dt, shape, raw))
                else:
                    assert shape[0] % tp_world == 0
                    half_rows = shape[0] // tp_world
                    row_bytes = (len(raw)) // shape[0]
                    assert row_bytes * shape[0] == len(raw)
                    half_bytes = half_rows * row_bytes
                    for r in range(tp_world):
                        sl = raw[r * half_bytes : (r + 1) * half_bytes]
                        rank_proj_tensors[r].append((tname, dt, [half_rows, *shape[1:]], sl))
        finally:
            os.close(src_fd)

    # Write manifests & resident projection safetensors per rank
    proj_receipts = {}
    for r in range(tp_world):
        proj_path = rank_out_dirs[r] / "engram_proj.safetensors"
        proj_rec = write_aligned_safetensors(
            proj_path,
            rank_proj_tensors[r],
            metadata={
                "format": "pt",
                "surgical_version": "v3-dsv41-stage-a",
                "surgical_tp_rank": str(r),
                "surgical_tp_world": str(tp_world),
                "surgical_odirect_align": str(ALIGN_BYTES),
                "surgical_presharded": "true",
                "surgical_component": "engram_resident_proj",
            },
        )
        proj_receipts[str(r)] = proj_rec
        rank_manifests[r]["resident_proj_shard"] = proj_rec
        mf_path = rank_out_dirs[r] / "engram" / "engram_tp2_manifest.json"
        mf_path.write_text(json.dumps(rank_manifests[r], indent=2))

    return {
        "tp_world": tp_world,
        "sector_align_bytes": ALIGN_BYTES,
        "rank_manifests": {str(r): rank_manifests[r] for r in range(tp_world)},
        "resident_proj_shards": proj_receipts,
        "sample_verification": verify_receipts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Surgical V3-DSV41 TP=2 Engram NVMe Packer")
    ap.add_argument("--raw-1214-dir", type=pathlib.Path, required=True, help="Directory with official 1214 config.json & shards 47,48")
    ap.add_argument("--rank0-dir", type=pathlib.Path, required=True)
    ap.add_argument("--rank1-dir", type=pathlib.Path, required=True)
    ap.add_argument("--verify-samples", type=int, default=64)
    ap.add_argument("--receipt", type=pathlib.Path, default=None)
    args = ap.parse_args()

    cfg = json.loads((args.raw_1214_dir / "config.json").read_text())
    text_cfg = cfg["text_config"]
    shard_map = {
        1: args.raw_1214_dir / "model-00047-of-00048.safetensors",
        14: args.raw_1214_dir / "model-00048-of-00048.safetensors",
    }
    rec = pack_engram_shards(
        shard_map=shard_map,
        text_config=text_cfg,
        rank_out_dirs={0: args.rank0_dir, 1: args.rank1_dir},
        tp_world=2,
        verify_samples=args.verify_samples,
    )
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(rec, indent=2))
    print("[engram] Packing & verification complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
