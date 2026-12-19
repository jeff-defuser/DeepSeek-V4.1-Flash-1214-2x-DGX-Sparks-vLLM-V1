#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M1 Stage-A Lossless-Spine TP=2 Pre-Sharded Splicer
Apache License 2.0 (Clean-Room)

Produces 4,096B-aligned pre-sharded TP=2 safetensors bundles for Rank 0 and Rank 1
matched to vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8:
  - Shards 01, 02, 43, 44, 45, 46 (+ encoding/, tokenizer, config): 100% official 1214 lossless
  - Shards 03..42: 100% lossless 1214 non-routed spine (verified identical in diffbot 03..42)
    + diffbot calibrated 3.0b MUL1 routed experts stacked into 12 contiguous [384, ...] banks/layer
  - Pre-fused spine weights (attn.fused_wqa_wkv, compressor.fused_wkv_wgate,
    shared_experts.gate_up_proj) & pre-sharded TP=2 slices for ZERO double-slicing and
    ZERO intermediate CPU copies in hooks/dsv41_odirect_loader.py.
  - Every safetensors file has (8 + header_len) % 4096 == 0, every tensor absolute offset
    % 4096 == 0, and file_size % 4096 == 0 for zero-bounce-buffer O_DIRECT DMA reads.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import re
import shutil
import sys
import time
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pack_engram_tp2 import (  # noqa: E402
    ALIGN_BYTES,
    _dtype_itemsize,
    read_safetensors_header,
    write_aligned_safetensors,
)

TP_WORLD = 2
_EXPERT_RE = re.compile(r"^(layers|mtp)\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(.+)$")


def slice_tensor_bytes(
    raw: bytes | memoryview,
    dtype: str,
    shape: list[int],
    axis: int,
    rank: int,
    tp_world: int = TP_WORLD,
) -> tuple[list[int], bytes]:
    """Slice a C-contiguous raw tensor buffer along `axis` for `rank` of `tp_world`."""
    assert 0 <= axis < len(shape), f"Invalid axis {axis} for shape {shape}"
    assert shape[axis] % tp_world == 0, f"Shape {shape} dim {axis} not divisible by {tp_world}"
    itemsize = _dtype_itemsize(dtype)
    expected_len = math.prod(shape) * itemsize
    assert len(raw) == expected_len, f"Byte len mismatch {len(raw)} != {expected_len} for {dtype}{shape}"

    new_shape = list(shape)
    new_shape[axis] = shape[axis] // tp_world
    outer = math.prod(shape[:axis]) if axis > 0 else 1
    inner_bytes = math.prod(shape[axis + 1 :]) * itemsize
    stride = shape[axis] * inner_bytes
    chunk = new_shape[axis] * inner_bytes
    rank_off = rank * chunk

    mv = memoryview(raw)
    if outer == 1:
        return new_shape, bytes(mv[rank_off : rank_off + chunk])

    out = bytearray(outer * chunk)
    dst_pos = 0
    for i in range(outer):
        src_pos = i * stride + rank_off
        out[dst_pos : dst_pos + chunk] = mv[src_pos : src_pos + chunk]
        dst_pos += chunk
    return new_shape, bytes(out)


def slice_grouped_dim0(
    raw: bytes | memoryview,
    dtype: str,
    shape: list[int],
    n_groups: int,
    rank: int,
    tp_world: int = TP_WORLD,
) -> tuple[list[int], bytes]:
    """Slice a dim0-concatenated QKV (n_groups=3) or MergedColumn (n_groups=2) tensor per group."""
    assert shape[0] % (n_groups * tp_world) == 0, f"Shape {shape} not divisible by {n_groups}*{tp_world}"
    itemsize = _dtype_itemsize(dtype)
    row_bytes = (math.prod(shape[1:]) if len(shape) > 1 else 1) * itemsize
    group_rows = shape[0] // n_groups
    part_rows = group_rows // tp_world
    group_bytes = group_rows * row_bytes
    part_bytes = part_rows * row_bytes

    mv = memoryview(raw)
    out = bytearray(n_groups * part_bytes)
    for g in range(n_groups):
        src = g * group_bytes + rank * part_bytes
        dst = g * part_bytes
        out[dst : dst + part_bytes] = mv[src : src + part_bytes]
    new_shape = [n_groups * part_rows, *shape[1:]]
    return new_shape, bytes(out)


def classify_non_expert_rule(name: str) -> str:
    """Return TP=2 partition rule matched to nightly DeepseekV41ForCausalLM + VL + DSpark."""
    # Replicated vocab-independent / small tensors
    if name in ("embed.weight", "head.weight"):
        return "split_dim0"
    if name in ("aligner.w1.weight", "aligner.w1.bias"):
        return "split_dim0"
    if name == "aligner.w2.weight":
        return "split_dim1"
    if re.match(r"^vision\.blocks\.\d+\.attn\.wqkv\.(weight|bias)$", name):
        return "split_qkv_dim0"
    if re.match(r"^vision\.blocks\.\d+\.attn\.wo\.weight$", name):
        return "split_dim1"
    if re.match(r"^vision\.blocks\.\d+\.mlp\.w1\.weight$", name):
        return "split_merged2_dim0"
    if re.match(r"^vision\.blocks\.\d+\.mlp\.w2\.weight$", name):
        return "split_dim1"
    if name.endswith(".attn.attn_sink"):
        return "split_dim0"
    if re.search(r"\.attn\.(wq_b|wo_a)\.(weight|scale)$", name):
        return "split_dim0"
    if re.search(r"\.attn\.wo_b\.(weight|scale)$", name):
        return "split_dim1"
    if re.search(r"\.ffn\.shared_experts\.w2\.(weight|scale)$", name):
        return "split_dim1"
    if re.search(r"\.ffn\.shared_experts\.(w1|w3)\.(weight|scale)$", name):
        return "split_dim0"
    # Everything else (norms, indexer, compressor, wq_a, wkv, gate, hc_*, markov_head,
    # main_proj, confidence_head, patch_embed, image_*, wo.bias, aligner.w2.bias) is replicated!
    return "replicated"


def _load_all_tensors_from_shard(path: pathlib.Path) -> tuple[dict[str, tuple[str, list[int], bytes]], dict[str, Any]]:
    data_base, hdr = read_safetensors_header(path)
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    with open(path, "rb") as f:
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            f.seek(data_base + s)
            tensors[name] = (meta["dtype"], list(meta["shape"]), f.read(e - s))
    return tensors, hdr.get("__metadata__", {})


def splice_single_shard(
    shard_idx: int,
    src_path: pathlib.Path,
    rank_out_dirs: dict[int, pathlib.Path],
    tp_world: int = TP_WORLD,
) -> dict[str, Any]:
    """Splice one logical source shard (01..46) into 4096B-aligned Rank-0 and Rank-1 shards."""
    t0 = time.monotonic()
    src_tensors, _src_meta = _load_all_tensors_from_shard(src_path)
    out_name = f"model-{shard_idx:05d}-of-00046.safetensors"

    # Separate expert tensors from non-expert tensors
    # experts_by_prefix[("layers", L) | ("mtp", S)][e][proj][field] = (dtype, shape, raw)
    experts_by_prefix: dict[tuple[str, int], dict[int, dict[str, dict[str, tuple[str, list[int], bytes]]]]] = {}
    non_experts: dict[str, tuple[str, list[int], bytes]] = {}

    for name, val in src_tensors.items():
        m = _EXPERT_RE.match(name)
        if m:
            kind, lid_s, eid_s, proj, field = m.groups()
            experts_by_prefix.setdefault((kind, int(lid_s)), {}).setdefault(int(eid_s), {}).setdefault(proj, {})[field] = val
        else:
            non_experts[name] = val

    # Identify pre-fusable pairs in non_experts:
    #   1. (prefix.attn.wq_a.{weight,scale}, prefix.attn.wkv.{weight,scale}) -> prefix.attn.fused_wqa_wkv.{weight,scale}
    #   2. (prefix.attn.compressor.wkv.weight, prefix.attn.compressor.wgate.weight) -> prefix.attn.compressor.fused_wkv_wgate.weight
    #   3. (prefix.ffn.shared_experts.w1.{weight,scale}, prefix.ffn.shared_experts.w3.{weight,scale}) -> prefix.ffn.shared_experts.gate_up_proj.{weight,scale}
    consumed: set[str] = set()
    rank_outputs: dict[int, list[tuple[str, str, list[int], bytes]]] = {r: [] for r in range(tp_world)}

    # 1. Pre-fuse attn.fused_wqa_wkv (replicated on both ranks)
    for name in sorted(non_experts):
        if name.endswith(".attn.wq_a.weight") or name.endswith(".attn.wq_a.scale"):
            suffix = name.rsplit(".", 1)[1]
            prefix = name[: -len(f".attn.wq_a.{suffix}")]
            wkv_name = f"{prefix}.attn.wkv.{suffix}"
            if wkv_name in non_experts:
                dt1, sh1, raw1 = non_experts[name]
                dt2, sh2, raw2 = non_experts[wkv_name]
                assert dt1 == dt2 and sh1[1:] == sh2[1:]
                fused_shape = [sh1[0] + sh2[0], *sh1[1:]]
                fused_raw = raw1 + raw2
                fused_name = f"{prefix}.attn.fused_wqa_wkv.{suffix}"
                for r in range(tp_world):
                    rank_outputs[r].append((fused_name, dt1, fused_shape, fused_raw))
                consumed.add(name)
                consumed.add(wkv_name)

    # 2. Pre-fuse attn.compressor.fused_wkv_wgate (replicated)
    for name in sorted(non_experts):
        if name.endswith(".attn.compressor.wkv.weight"):
            prefix = name[: -len(".attn.compressor.wkv.weight")]
            wg_name = f"{prefix}.attn.compressor.wgate.weight"
            if wg_name in non_experts:
                dt1, sh1, raw1 = non_experts[name]
                dt2, sh2, raw2 = non_experts[wg_name]
                assert dt1 == dt2 and sh1[1:] == sh2[1:]
                fused_shape = [sh1[0] + sh2[0], *sh1[1:]]
                fused_raw = raw1 + raw2
                fused_name = f"{prefix}.attn.compressor.fused_wkv_wgate.weight"
                for r in range(tp_world):
                    rank_outputs[r].append((fused_name, dt1, fused_shape, fused_raw))
                consumed.add(name)
                consumed.add(wg_name)

    # 3. Pre-fuse shared_experts.gate_up_proj (TP=2 sharded along dim 0!) & rename w2 -> down_proj
    for name in sorted(non_experts):
        if name.endswith(".ffn.shared_experts.w1.weight") or name.endswith(".ffn.shared_experts.w1.scale"):
            suffix = name.rsplit(".", 1)[1]
            prefix = name[: -len(f".ffn.shared_experts.w1.{suffix}")]
            w3_name = f"{prefix}.ffn.shared_experts.w3.{suffix}"
            assert w3_name in non_experts
            dt1, sh1, raw1 = non_experts[name]
            dt3, sh3, raw3 = non_experts[w3_name]
            assert dt1 == dt3 and sh1 == sh3
            fused_name = f"{prefix}.ffn.shared_experts.gate_up_proj.{suffix}"
            for r in range(tp_world):
                s1_sh, s1_raw = slice_tensor_bytes(raw1, dt1, sh1, axis=0, rank=r, tp_world=tp_world)
                s3_sh, s3_raw = slice_tensor_bytes(raw3, dt3, sh3, axis=0, rank=r, tp_world=tp_world)
                rank_outputs[r].append((fused_name, dt1, [s1_sh[0] + s3_sh[0], *s1_sh[1:]], s1_raw + s3_raw))
            consumed.add(name)
            consumed.add(w3_name)

    # 4. Remaining non-expert tensors
    for name in sorted(non_experts):
        if name in consumed:
            continue
        dt, sh, raw = non_experts[name]
        rule = classify_non_expert_rule(name)
        out_tname = name
        if ".ffn.shared_experts.w2." in name:
            out_tname = name.replace(".ffn.shared_experts.w2.", ".ffn.shared_experts.down_proj.")

        for r in range(tp_world):
            if rule == "replicated":
                rank_outputs[r].append((out_tname, dt, sh, raw))
            elif rule == "split_dim0":
                nsh, nraw = slice_tensor_bytes(raw, dt, sh, axis=0, rank=r, tp_world=tp_world)
                rank_outputs[r].append((out_tname, dt, nsh, nraw))
            elif rule == "split_dim1":
                nsh, nraw = slice_tensor_bytes(raw, dt, sh, axis=1, rank=r, tp_world=tp_world)
                rank_outputs[r].append((out_tname, dt, nsh, nraw))
            elif rule == "split_qkv_dim0":
                nsh, nraw = slice_grouped_dim0(raw, dt, sh, n_groups=3, rank=r, tp_world=tp_world)
                rank_outputs[r].append((out_tname, dt, nsh, nraw))
            elif rule == "split_merged2_dim0":
                nsh, nraw = slice_grouped_dim0(raw, dt, sh, n_groups=2, rank=r, tp_world=tp_world)
                rank_outputs[r].append((out_tname, dt, nsh, nraw))
            else:
                raise ValueError(f"Unhandled rule {rule} for {name}")

    # 5. Stacked routed expert banks (backbone 3.0b MUL1 OR mtp lossless MXFP4)
    for (kind, lid), exp_map in sorted(experts_by_prefix.items()):
        eids = sorted(exp_map.keys())
        num_e = len(eids)
        assert eids == list(range(num_e)), f"Non-contiguous experts in {kind}.{lid}"
        sample_w1 = exp_map[0]["w1"]

        if "trellis" in sample_w1:
            # Backbone EXL3 3.0b MUL1 (12 stacked contiguous [E, ...] tensors per layer)
            specs = [
                ("w1", "trellis", "split_dim1"),
                ("w1", "svh", "split_dim0"),
                ("w1", "suh", "replicated"),
                ("w1", "mul1", "replicated"),
                ("w3", "trellis", "split_dim1"),
                ("w3", "svh", "split_dim0"),
                ("w3", "suh", "replicated"),
                ("w3", "mul1", "replicated"),
                ("w2", "trellis", "split_dim0"),
                ("w2", "suh", "split_dim0"),
                ("w2", "svh", "replicated"),
                ("w2", "mul1", "replicated"),
            ]
            for proj, field, rule in specs:
                dt0, sh0, _ = exp_map[0][proj][field]
                for r in range(tp_world):
                    parts = []
                    elem_shape = None
                    for eid in eids:
                        dt, sh, raw = exp_map[eid][proj][field]
                        assert dt == dt0 and sh == sh0
                        if rule == "replicated":
                            nsh, nraw = sh, raw
                        elif rule == "split_dim0":
                            nsh, nraw = slice_tensor_bytes(raw, dt, sh, axis=0, rank=r, tp_world=tp_world)
                        elif rule == "split_dim1":
                            nsh, nraw = slice_tensor_bytes(raw, dt, sh, axis=1, rank=r, tp_world=tp_world)
                        else:
                            raise ValueError(rule)
                        elem_shape = nsh
                        parts.append(nraw)
                    stacked_shape = [num_e, *(elem_shape or [])]
                    tname = f"{kind}.{lid}.ffn.experts.{proj}.{field}"
                    rank_outputs[r].append((tname, dt0, stacked_shape, b"".join(parts)))
        else:
            # DSpark MTP lossless MXFP4 (stacked into w13_weight, w13_weight_scale[U8], w2_weight, w2_weight_scale[U8])
            dt_w1, sh_w1, _ = exp_map[0]["w1"]["weight"]
            dt_s1, sh_s1, _ = exp_map[0]["w1"]["scale"]
            dt_w2, sh_w2, _ = exp_map[0]["w2"]["weight"]
            dt_s2, sh_s2, _ = exp_map[0]["w2"]["scale"]
            assert dt_s1 == "F8_E8M0" and dt_s2 == "F8_E8M0"

            for r in range(tp_world):
                w13_w_parts, w13_s_parts, w2_w_parts, w2_s_parts = [], [], [], []
                w13_w_sh = w13_s_sh = w2_w_sh = w2_s_sh = None
                for eid in eids:
                    _, _, raw_w1 = exp_map[eid]["w1"]["weight"]
                    _, _, raw_w3 = exp_map[eid]["w3"]["weight"]
                    _, _, raw_s1 = exp_map[eid]["w1"]["scale"]
                    _, _, raw_s3 = exp_map[eid]["w3"]["scale"]
                    _, _, raw_w2 = exp_map[eid]["w2"]["weight"]
                    _, _, raw_s2 = exp_map[eid]["w2"]["scale"]

                    s_w1_sh, s_w1 = slice_tensor_bytes(raw_w1, dt_w1, sh_w1, axis=0, rank=r, tp_world=tp_world)
                    s_w3_sh, s_w3 = slice_tensor_bytes(raw_w3, dt_w1, sh_w1, axis=0, rank=r, tp_world=tp_world)
                    w13_w_parts.append(s_w1 + s_w3)
                    w13_w_sh = [s_w1_sh[0] + s_w3_sh[0], *s_w1_sh[1:]]

                    s_s1_sh, s_s1 = slice_tensor_bytes(raw_s1, dt_s1, sh_s1, axis=0, rank=r, tp_world=tp_world)
                    s_s3_sh, s_s3 = slice_tensor_bytes(raw_s3, dt_s1, sh_s1, axis=0, rank=r, tp_world=tp_world)
                    w13_s_parts.append(s_s1 + s_s3)
                    w13_s_sh = [s_s1_sh[0] + s_s3_sh[0], *s_s1_sh[1:]]

                    s_w2_sh, s_w2 = slice_tensor_bytes(raw_w2, dt_w2, sh_w2, axis=1, rank=r, tp_world=tp_world)
                    w2_w_parts.append(s_w2)
                    w2_w_sh = s_w2_sh

                    s_s2_sh, s_s2 = slice_tensor_bytes(raw_s2, dt_s2, sh_s2, axis=1, rank=r, tp_world=tp_world)
                    w2_s_parts.append(s_s2)
                    w2_s_sh = s_s2_sh

                # Store E8M0 scales as U8 so PyTorch never does float cast corruption
                rank_outputs[r].append((f"{kind}.{lid}.ffn.experts.w13_weight", dt_w1, [num_e, *w13_w_sh], b"".join(w13_w_parts)))
                rank_outputs[r].append((f"{kind}.{lid}.ffn.experts.w13_weight_scale", "U8", [num_e, *w13_s_sh], b"".join(w13_s_parts)))
                rank_outputs[r].append((f"{kind}.{lid}.ffn.experts.w2_weight", dt_w2, [num_e, *w2_w_sh], b"".join(w2_w_parts)))
                rank_outputs[r].append((f"{kind}.{lid}.ffn.experts.w2_weight_scale", "U8", [num_e, *w2_s_sh], b"".join(w2_s_parts)))

    # Write 4096B-aligned safetensors for both ranks
    rank_recs = {}
    tensor_names_r0 = [t[0] for t in rank_outputs[0]]
    for r in range(tp_world):
        out_path = rank_out_dirs[r] / out_name
        rec = write_aligned_safetensors(
            out_path,
            rank_outputs[r],
            metadata={
                "format": "pt",
                "surgical_version": "v3-dsv41-stage-a",
                "surgical_tp_rank": str(r),
                "surgical_tp_world": str(tp_world),
                "surgical_odirect_align": str(ALIGN_BYTES),
                "surgical_presharded": "true",
                "surgical_source_shard": src_path.name,
            },
        )
        rank_recs[str(r)] = rec

    elapsed = time.monotonic() - t0
    print(
        f"[splice] Shard {shard_idx:02d} ({src_path.name}) -> {out_name}: "
        f"{len(tensor_names_r0)} tensors/rank, {rank_recs['0']['file_size_bytes']/1024**3:.3f} GiB/rank in {elapsed:.1f}s",
        flush=True,
    )
    return {
        "shard_idx": shard_idx,
        "source_file": src_path.name,
        "output_file": out_name,
        "tensor_names": tensor_names_r0,
        "ranks": rank_recs,
        "elapsed_s": round(elapsed, 2),
    }


def _reconstruct_concat(
    r0_raw: bytes, r1_raw: bytes, dtype: str, r0_shape: list[int], axis: int
) -> bytes:
    """Inverse of slice_tensor_bytes for TP=2 bit-exact verification."""
    itemsize = _dtype_itemsize(dtype)
    outer = math.prod(r0_shape[:axis]) if axis > 0 else 1
    chunk = math.prod(r0_shape[axis:]) * itemsize
    mv0, mv1 = memoryview(r0_raw), memoryview(r1_raw)
    if outer == 1:
        return r0_raw + r1_raw
    out = bytearray(2 * len(r0_raw))
    pos = 0
    for i in range(outer):
        s = i * chunk
        out[pos : pos + chunk] = mv0[s : s + chunk]
        pos += chunk
        out[pos : pos + chunk] = mv1[s : s + chunk]
        pos += chunk
    return bytes(out)


def _reconstruct_grouped_dim0(
    r0_raw: bytes, r1_raw: bytes, dtype: str, r0_shape: list[int], n_groups: int
) -> bytes:
    """Inverse of slice_grouped_dim0 for TP=2 bit-exact verification."""
    part_bytes = len(r0_raw) // n_groups
    mv0, mv1 = memoryview(r0_raw), memoryview(r1_raw)
    out = bytearray(2 * len(r0_raw))
    pos = 0
    for g in range(n_groups):
        s = g * part_bytes
        out[pos : pos + part_bytes] = mv0[s : s + part_bytes]
        pos += part_bytes
        out[pos : pos + part_bytes] = mv1[s : s + part_bytes]
        pos += part_bytes
    return bytes(out)


def verify_spliced_shard_bit_exact(
    shard_idx: int,
    src_path: pathlib.Path,
    rank0_shard: pathlib.Path,
    rank1_shard: pathlib.Path,
) -> dict[str, Any]:
    """Verify 4096B O_DIRECT alignment AND 100% bit-exact reconstruction of every tensor in a shard."""
    for p, expected_rank in ((rank0_shard, "0"), (rank1_shard, "1")):
        base, hdr = read_safetensors_header(p)
        meta = hdr["__metadata__"]
        assert meta["surgical_presharded"] == "true"
        assert meta["surgical_tp_rank"] == expected_rank
        assert meta["surgical_tp_world"] == "2"
        assert base % ALIGN_BYTES == 0
        assert p.stat().st_size % ALIGN_BYTES == 0
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            assert (base + v["data_offsets"][0]) % ALIGN_BYTES == 0, f"Unaligned tensor {k} in {p}"

    src_t, _ = _load_all_tensors_from_shard(src_path)
    r0_t, _ = _load_all_tensors_from_shard(rank0_shard)
    r1_t, _ = _load_all_tensors_from_shard(rank1_shard)
    assert set(r0_t.keys()) == set(r1_t.keys())

    verified_count = 0
    # Verify every single tensor in src_t reconstructs bit-for-bit from r0_t + r1_t!
    for name, (dt, sh, raw) in src_t.items():
        m = _EXPERT_RE.match(name)
        if m:
            kind, lid_s, eid_s, proj, field = m.groups()
            eid = int(eid_s)
            if field in ("trellis", "suh", "svh", "mul1"):
                key = f"{kind}.{lid_s}.ffn.experts.{proj}.{field}"
                dt0, sh0, b0 = r0_t[key]
                _, _, b1 = r1_t[key]
                num_e = sh0[0]
                e_bytes = len(b0) // num_e
                e0 = b0[eid * e_bytes : (eid + 1) * e_bytes]
                e1 = b1[eid * e_bytes : (eid + 1) * e_bytes]
                e_sh = sh0[1:]
                if (proj in ("w1", "w3") and field == "trellis"):
                    rec = _reconstruct_concat(e0, e1, dt0, e_sh, axis=1)
                elif (proj in ("w1", "w3") and field == "svh") or (proj == "w2" and field in ("trellis", "suh")):
                    rec = _reconstruct_concat(e0, e1, dt0, e_sh, axis=0)
                else:
                    assert e0 == e1
                    rec = e0
                assert rec == raw, f"Bit mismatch reconstructing {name}"
                verified_count += 1
            else:
                # MTP MXFP4 expert
                if proj in ("w1", "w3"):
                    key = f"{kind}.{lid_s}.ffn.experts.w13_{'weight' if field == 'weight' else 'weight_scale'}"
                    dt0, sh0, b0 = r0_t[key]
                    _, _, b1 = r1_t[key]
                    num_e = sh0[0]
                    e_bytes = len(b0) // num_e
                    e0 = b0[eid * e_bytes : (eid + 1) * e_bytes]
                    e1 = b1[eid * e_bytes : (eid + 1) * e_bytes]
                    half = e_bytes // 2
                    sl0 = e0[:half] if proj == "w1" else e0[half:]
                    sl1 = e1[:half] if proj == "w1" else e1[half:]
                    rec = sl0 + sl1
                else:
                    key = f"{kind}.{lid_s}.ffn.experts.w2_{'weight' if field == 'weight' else 'weight_scale'}"
                    dt0, sh0, b0 = r0_t[key]
                    _, _, b1 = r1_t[key]
                    num_e = sh0[0]
                    e_bytes = len(b0) // num_e
                    e0 = b0[eid * e_bytes : (eid + 1) * e_bytes]
                    e1 = b1[eid * e_bytes : (eid + 1) * e_bytes]
                    rec = _reconstruct_concat(e0, e1, dt0, sh0[1:], axis=1)
                assert rec == raw, f"Bit mismatch reconstructing {name}"
                verified_count += 1
            continue

        # Pre-fused attn.fused_wqa_wkv
        if name.endswith((".attn.wq_a.weight", ".attn.wq_a.scale", ".attn.wkv.weight", ".attn.wkv.scale")):
            suf = name.rsplit(".", 1)[1]
            is_q = ".attn.wq_a." in name
            prefix = name.split(".attn.")[0]
            key = f"{prefix}.attn.fused_wqa_wkv.{suf}"
            _, fsh, b0 = r0_t[key]
            _, _, b1 = r1_t[key]
            assert b0 == b1
            q_rows = 1280 if suf == "weight" else 40
            row_bytes = len(b0) // fsh[0]
            rec = b0[: q_rows * row_bytes] if is_q else b0[q_rows * row_bytes :]
            assert rec == raw, f"Bit mismatch reconstructing {name}"
            verified_count += 1
            continue

        # Pre-fused compressor.fused_wkv_wgate
        if name.endswith((".attn.compressor.wkv.weight", ".attn.compressor.wgate.weight")):
            prefix = name.split(".attn.compressor.")[0]
            key = f"{prefix}.attn.compressor.fused_wkv_wgate.weight"
            _, _, b0 = r0_t[key]
            _, _, b1 = r1_t[key]
            assert b0 == b1
            half = len(b0) // 2
            rec = b0[:half] if ".wkv." in name else b0[half:]
            assert rec == raw, f"Bit mismatch reconstructing {name}"
            verified_count += 1
            continue

        # Pre-fused shared_experts.gate_up_proj
        if ".ffn.shared_experts.w1." in name or ".ffn.shared_experts.w3." in name:
            suf = name.rsplit(".", 1)[1]
            prefix = name.split(".ffn.shared_experts.")[0]
            key = f"{prefix}.ffn.shared_experts.gate_up_proj.{suf}"
            _, _, b0 = r0_t[key]
            _, _, b1 = r1_t[key]
            half = len(b0) // 2
            rec = (b0[:half] + b1[:half]) if ".w1." in name else (b0[half:] + b1[half:])
            assert rec == raw, f"Bit mismatch reconstructing {name}"
            verified_count += 1
            continue

        # Standard non-expert tensors
        out_key = name.replace(".ffn.shared_experts.w2.", ".ffn.shared_experts.down_proj.")
        dt0, sh0, b0 = r0_t[out_key]
        _, _, b1 = r1_t[out_key]
        rule = classify_non_expert_rule(name)
        if rule == "replicated":
            assert b0 == b1 and b0 == raw, f"Mismatch on replicated {name}"
        elif rule == "split_dim0":
            assert _reconstruct_concat(b0, b1, dt0, sh0, axis=0) == raw, f"Mismatch on dim0 {name}"
        elif rule == "split_dim1":
            assert _reconstruct_concat(b0, b1, dt0, sh0, axis=1) == raw, f"Mismatch on dim1 {name}"
        elif rule == "split_qkv_dim0":
            assert _reconstruct_grouped_dim0(b0, b1, dt0, sh0, n_groups=3) == raw, f"Mismatch on qkv {name}"
        elif rule == "split_merged2_dim0":
            assert _reconstruct_grouped_dim0(b0, b1, dt0, sh0, n_groups=2) == raw, f"Mismatch on merged2 {name}"
        verified_count += 1

    assert verified_count == len(src_t)
    return {"shard_idx": shard_idx, "source_tensors_verified": verified_count, "mismatches": 0}


def build_stage_a_tp2(
    raw_1214_dir: pathlib.Path,
    raw_diffbot_dir: pathlib.Path,
    rank0_dir: pathlib.Path,
    rank1_dir: pathlib.Path,
    workers: int = 4,
    verify_shards: list[int] | None = None,
) -> dict[str, Any]:
    t_all = time.monotonic()
    rank0_dir.mkdir(parents=True, exist_ok=True)
    rank1_dir.mkdir(parents=True, exist_ok=True)
    rank_dirs = {0: rank0_dir, 1: rank1_dir}

    # Build source shard list (01..46): 01, 02, 43..46 from official 1214; 03..42 from diffbot
    jobs: list[tuple[int, pathlib.Path]] = []
    for sidx in range(1, 47):
        fname = f"model-{sidx:05d}-of-00048.safetensors"
        src = (raw_diffbot_dir / fname) if (3 <= sidx <= 42) else (raw_1214_dir / fname)
        if not src.exists():
            raise FileNotFoundError(f"Missing required source shard: {src}")
        jobs.append((sidx, src))

    shard_results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(splice_single_shard, sidx, src, rank_dirs, TP_WORLD) for sidx, src in jobs]
        for fut in concurrent.futures.as_completed(futs):
            shard_results.append(fut.result())
    shard_results.sort(key=lambda r: r["shard_idx"])

    # Copy tokenizer, encoding/, LICENSE, and write patched config.json to both ranks
    for rdir in (rank0_dir, rank1_dir):
        for fname in ("LICENSE", "tokenizer.json", "tokenizer_config.json"):
            src = raw_1214_dir / fname
            if src.exists():
                shutil.copy2(src, rdir / fname)
        enc_src = raw_1214_dir / "encoding"
        if enc_src.exists():
            shutil.copytree(enc_src, rdir / "encoding", dirs_exist_ok=True)

        # Config preserves official 1214 text/vision config + marks surgical_hybrid_stage_a
        cfg = json.loads((raw_1214_dir / "config.json").read_text())
        cfg["surgical_metadata"] = {
            "version": "v3-dsv41-stage-a",
            "tp_rank": 0 if rdir == rank0_dir else 1,
            "tp_world": TP_WORLD,
            "presharded": True,
            "odirect_align_bytes": ALIGN_BYTES,
            "spine_source": "deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522",
            "routed_experts_source": "diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000 (3.0b MUL1, shards 03..42)",
            "dspark_source": "deepseek-ai/DeepSeek-V4.1-Flash-1214 (lossless MXFP4/MXFP8, shards 44..46)",
            "engram_source": "deepseek-ai/DeepSeek-V4.1-Flash-1214 (lossless FP8+UE8M0 NVMe, shards 47..48)",
        }
        (rdir / "config.json").write_text(json.dumps(cfg, indent=2))

    # Build model.safetensors.index.json per rank (including engram_proj.safetensors if present)
    totals = {}
    for r in range(TP_WORLD):
        rdir = rank_dirs[r]
        weight_map: dict[str, str] = {}
        total_file_bytes = 0
        for srec in shard_results:
            fname = srec["output_file"]
            total_file_bytes += srec["ranks"][str(r)]["file_size_bytes"]
            for tn in srec["tensor_names"]:
                weight_map[tn] = fname

        engram_proj = rdir / "engram_proj.safetensors"
        if engram_proj.exists():
            _, ehdr = read_safetensors_header(engram_proj)
            total_file_bytes += engram_proj.stat().st_size
            for tn in ehdr:
                if tn != "__metadata__":
                    weight_map[tn] = engram_proj.name

        (rdir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_file_bytes}, "weight_map": weight_map}, indent=2)
        )
        totals[str(r)] = {
            "num_shards": len(shard_results) + (1 if engram_proj.exists() else 0),
            "num_tensors": len(weight_map),
            "total_file_bytes": total_file_bytes,
            "total_file_gib": round(total_file_bytes / (1024**3), 4),
        }

    # Optional bit-exact reconstruction verification on sampled shards across all organs
    verify_results = []
    if verify_shards:
        src_by_idx = dict(jobs)
        for sidx in verify_shards:
            out_name = f"model-{sidx:05d}-of-00046.safetensors"
            vr = verify_spliced_shard_bit_exact(
                sidx, src_by_idx[sidx], rank0_dir / out_name, rank1_dir / out_name
            )
            verify_results.append(vr)
            print(f"[verify] Shard {sidx:02d}: {vr['source_tensors_verified']:,} source tensors bit-exact reconstructed (0 mismatches)", flush=True)

    return {
        "tp_world": TP_WORLD,
        "align_bytes": ALIGN_BYTES,
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "rank_totals": totals,
        "shards": [
            {
                "shard_idx": s["shard_idx"],
                "output_file": s["output_file"],
                "num_tensors": len(s["tensor_names"]),
                "rank0_bytes": s["ranks"]["0"]["file_size_bytes"],
                "rank1_bytes": s["ranks"]["1"]["file_size_bytes"],
            }
            for s in shard_results
        ],
        "verification": verify_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Surgical V3-DSV41 Stage-A TP=2 Pre-Sharded Splicer")
    ap.add_argument("--raw-1214-dir", type=pathlib.Path, required=True)
    ap.add_argument("--raw-diffbot-dir", type=pathlib.Path, required=True)
    ap.add_argument("--rank0-dir", type=pathlib.Path, required=True)
    ap.add_argument("--rank1-dir", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verify-shards", default="1,2,3,4,22,42,43,44,45,46")
    ap.add_argument("--receipt", type=pathlib.Path, default=None)
    args = ap.parse_args()

    verify_list = [int(x) for x in args.verify_shards.split(",") if x.strip()]
    rec = build_stage_a_tp2(
        raw_1214_dir=args.raw_1214_dir,
        raw_diffbot_dir=args.raw_diffbot_dir,
        rank0_dir=args.rank0_dir,
        rank1_dir=args.rank1_dir,
        workers=args.workers,
        verify_shards=verify_list,
    )
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(rec, indent=2))
    print(f"[splice] COMPLETE in {rec['elapsed_s']}s: Rank 0 = {rec['rank_totals']['0']['total_file_gib']} GiB, Rank 1 = {rec['rank_totals']['1']['total_file_gib']} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
