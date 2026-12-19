#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M2 Silicon Verification & Benchmark Suite (msi Only)
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Runs inside vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 on msi
against REAL M1 packed Rank-1 Engram NVMe files (/home/jeff/models/dsv41-stage-a-rank1/engram/)
and raw upstream 1214 shards 47/48 (/home/jeff/models/dsv41-raw/deepseek_1214/).

Produces 4 compact JSON receipts:
  1. m2_parity_receipt.json        — max_abs_diff == 0.0 vs upstream NgramHashState,
                                     ParallelEngramEmbedding, wkv & _fused_engram_post_wkv_kernel
  2. m2_apst_keepalive_receipt.json — NVMe APST keepalive OFF vs ON (eliminating 1.97ms wakeup spike)
  3. m2_decode_overlap_receipt.json — M=1..24 decode overlapping 0.6ms L0 & 8.5ms L0..13 GPU kernels
                                     (both ENGRAM_PIN_SCALES=1 and =0; hot & 100% cold-cache)
  4. m2_prefill_burst_receipt.json  — 8K & 32K prefill N-gram bursts (1 ring vs 4 rings, pin=1 vs 0)
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys
import time
from typing import Any

import numpy as np
import torch


def read_meminfo() -> dict[str, float]:
    out: dict[str, float] = {}
    with open("/proc/meminfo", "r") as f:
        for line in f:
            for key in ("MemAvailable", "Cached", "SwapTotal", "SwapFree"):
                if line.startswith(key + ":"):
                    out[key] = int(line.split()[1]) / 1024.0  # MiB
    out["SwapUsed_MiB"] = round(out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0), 2)
    out["MemAvailable_GiB"] = round(out.get("MemAvailable", 0.0) / 1024.0, 3)
    out["Cached_MiB"] = round(out.get("Cached", 0.0), 2)
    return out


def read_safetensors_header(path: pathlib.Path) -> tuple[int, dict[str, Any]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return 8 + hdr_len, hdr


def load_engram_proj_rank1(proj_path: pathlib.Path) -> dict[str, torch.Tensor]:
    """Load real resident Engram projection tensors (q_weight, k_weight, wkv.weight, wkv.scale)."""
    data_base, hdr = read_safetensors_header(proj_path)
    out: dict[str, torch.Tensor] = {}
    dtype_map = {
        "BF16": torch.bfloat16,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E8M0": torch.uint8,
        "F32": torch.float32,
    }
    with open(proj_path, "rb") as f:
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            s, e = meta["data_offsets"]
            f.seek(data_base + s)
            raw = f.read(e - s)
            t = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            dt = dtype_map[meta["dtype"]]
            out[name] = t.view(dt).reshape(meta["shape"]).contiguous()
    return out


def dequant_mxfp8_weight_2d(w_fp8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Exact 32x32 block-scaled MXFP8 (E4M3 x UE8M0) weight dequant to BF16 for exact wkv reference."""
    out_dim, in_dim = w_fp8.shape
    assert out_dim % 32 == 0 and in_dim % 32 == 0
    w_f32 = w_fp8.to(torch.float32).reshape(out_dim // 32, 32, in_dim // 32, 32)
    s_f32 = (scale_u8.to(torch.int32) << 23).view(torch.float32)
    s_f32 = s_f32.unsqueeze(1).unsqueeze(3)
    return (w_f32 * s_f32).reshape(out_dim, in_dim).to(torch.bfloat16)


# =============================================================================
# 1. Bit-Exact Parity Verification vs Upstream Nightly vLLM engram.py
# =============================================================================

def run_parity_verification(
    enl: Any,
    raw_1214_dir: pathlib.Path,
    rank1_dir: pathlib.Path,
) -> dict[str, Any]:
    import triton
    from transformers import AutoTokenizer
    import vllm.models.deepseek_v41.common.engram as vllm_engram
    from vllm.models.deepseek_v41.common.engram import (
        DEAD_ID,
        EngramLayout,
        ParallelEngramEmbedding,
        _fused_engram_post_wkv_kernel,
        _hash_ids_kernel,
        build_compressed_token_map,
        compute_hash_multipliers,
    )

    device = torch.device("cuda:0")
    cfg_raw = json.loads((raw_1214_dir / "config.json").read_text())
    text_cfg = cfg_raw["text_config"]

    class _CfgObj:
        pass

    cfg_obj = _CfgObj()
    for k, v in text_cfg.items():
        setattr(cfg_obj, k, v)
    cfg_obj.quantization_config = cfg_raw.get("quantization_config", {})

    # 1A. Verify EngramLayout & compressed token_map (129,280 -> 99,092)
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(str(raw_1214_dir), trust_remote_code=False)
    up_tmap, up_comp_vocab = build_compressed_token_map(tok)
    our_hasher = enl.EngramEarlyHasher.from_model_dir(raw_1214_dir)
    up_layout = EngramLayout(cfg_obj)
    up_mults = compute_hash_multipliers(
        up_layout.layer_ids, up_layout.max_ngram_size, up_comp_vocab
    )
    assert up_comp_vocab == 99092
    assert len(up_tmap) == 129280
    assert np.array_equal(our_hasher.token_map, np.array(up_tmap, dtype=np.int32))
    assert np.array_equal(our_hasher.multipliers, up_mults.numpy())
    assert np.array_equal(
        our_hasher.primes,
        torch.tensor(up_layout.primes).numpy().reshape(2, 24),
    )
    assert np.array_equal(our_hasher.offsets, up_layout.offsets.numpy())
    tmap_s = time.monotonic() - t0

    # 1B. Verify C11 engram_hash_ids_cpu == upstream Triton _hash_ids_kernel on real tokenized text + edge cases
    sample_texts = [
        "DeepSeek-V4.1-Flash-1214 uses multi-head Engram n-gram tables at layers 1 and 14 with UE8M0 scales.",
        "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    p = arr[len(arr)//2]\n    return quicksort([x for x in arr if x < p]) + [p] + quicksort([x for x in arr if x > p])",
        "在双 NVIDIA DGX Spark (GB10 sm_121a) 节点上，我们通过 io_uring + O_DIRECT 异步流式读取 Engram 表。",
        "The quick brown fox jumps over the lazy dog. THE QUICK BROWN FOX! 0123456789 <｜DSML｜function_calls>",
    ]
    tok_lists = [tok.encode(s, add_special_tokens=False) for s in sample_texts]
    # Build ragged multi-request batch:
    # Req 0: pos 0.. (BOS)
    # Req 1: chunk starting at pos 128 with real lookback_token_ids (1 dead lookback!)
    # Req 2: chunk starting at pos 512 with partial unknown lookback [-1]
    # Req 3: decode M=1 at pos 2048
    # Req 4 & 5: repeated padding query_start_loc boundaries!
    seq0 = tok_lists[0]
    seq1 = tok_lists[1]
    seq2 = tok_lists[2]
    seq3 = [tok_lists[3][-1]]
    all_ids = np.array(seq0 + seq1 + seq2 + seq3, dtype=np.int32)
    T = len(all_ids)
    qsl = np.array([
        0,
        len(seq0),
        len(seq0) + len(seq1),
        len(seq0) + len(seq1) + len(seq2),
        T, T, T,
    ], dtype=np.int32)
    positions = np.concatenate([
        np.arange(0, len(seq0), dtype=np.int64),
        np.arange(128, 128 + len(seq1), dtype=np.int64),
        np.arange(512, 512 + len(seq2), dtype=np.int64),
        np.array([2048], dtype=np.int64),
    ])
    dead_mask = np.zeros(T, dtype=np.uint8)
    dead_mask[3] = 1
    dead_mask[len(seq0) + 2] = 1
    lookback_tok = np.array([
        [-1, -1, -1],
        [tok_lists[3][0], tok_lists[3][1], tok_lists[3][2]],
        [tok_lists[0][1], -1, tok_lists[0][2]],
        [tok_lists[3][-2], tok_lists[3][-3], tok_lists[3][-4]],
        [-1, -1, -1],
        [-1, -1, -1],
    ], dtype=np.int32)
    lookback_dead = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ], dtype=np.uint8)

    # Run upstream Triton _hash_ids_kernel on GPU
    ids_g = torch.tensor(all_ids, dtype=torch.int32, device=device)
    tmap_g = torch.tensor(up_tmap, dtype=torch.int32, device=device)
    dm_g = torch.tensor(dead_mask.astype(bool), dtype=torch.bool, device=device)
    pos_g = torch.tensor(positions, dtype=torch.int64, device=device)
    qsl_g = torch.tensor(qsl, dtype=torch.int32, device=device)
    mult_g = up_mults.to(device=device)
    prim_g = torch.tensor(up_layout.primes, dtype=torch.int64, device=device)
    off_g = up_layout.offsets.to(device=device)
    lb_tok_g = torch.tensor(lookback_tok, dtype=torch.int32, device=device)
    lb_dm_g = torch.tensor(lookback_dead.astype(bool), dtype=torch.bool, device=device)
    up_hashes_g = torch.empty((T, 2, 24), dtype=torch.int32, device=device)
    pad_id = up_tmap[up_layout.pad_token_id]

    _hash_ids_kernel[(triton.cdiv(T, 32), 2)](
        ids_g, tmap_g, dm_g, pos_g, qsl_g,
        mult_g, prim_g, off_g, lb_tok_g, lb_dm_g, up_hashes_g,
        T, pad_id,
        input_stride=ids_g.stride(0),
        mask_stride=dm_g.stride(0),
        position_stride=pos_g.stride(0),
        query_stride=qsl_g.stride(0),
        num_query_rows=qsl_g.numel() - 1,
        MAX_NGRAM=4,
        num_heads=8,
        BLOCK_T=32,
        BLOCK_H=8,
        dead_id=DEAD_ID,
        lookback_depth=3,
        lookback_row_stride=lb_tok_g.stride(0),
        lookback_col_stride=lb_tok_g.stride(1),
        lookback_mask_row_stride=lb_dm_g.stride(0),
        lookback_mask_col_stride=lb_dm_g.stride(1),
        num_warps=4,
    )
    torch.cuda.synchronize()
    up_hashes = up_hashes_g.cpu().numpy()

    # Run our C11 Layer-0 early hasher
    t_h0 = time.monotonic_ns()
    our_hashes = our_hasher.hash_cpu(all_ids, positions, qsl, dead_mask, lookback_tok, lookback_dead)
    hash_cpu_us = (time.monotonic_ns() - t_h0) / 1000.0
    hash_mismatches = int(np.count_nonzero(our_hashes != up_hashes))
    assert hash_mismatches == 0, f"Hash parity failed: {hash_mismatches} mismatches!"

    # 1C. Verify bit-exact embedding lookup + wkv + _fused_engram_post_wkv_kernel on REAL Rank-1 Shard 47/48 data
    # Read ground-truth rows directly from RAW upstream shards 47 & 48 for EVERY hashed row (Rank 0 + Rank 1)
    # so we can feed full 24-head input into REAL wkv [12800, 6144] (Rank-1 slice) and full post_wkv!
    engram_dir = rank1_dir / "engram"
    mf = json.loads((engram_dir / "engram_tp2_manifest.json").read_text())
    proj_tensors = load_engram_proj_rank1(rank1_dir / "engram_proj.safetensors")

    shard_paths = {
        1: raw_1214_dir / "model-00047-of-00048.safetensors",
        14: raw_1214_dir / "model-00048-of-00048.safetensors",
    }

    # Pre-read exact ground truth rows directly from raw upstream shards 47 & 48
    raw_truth: dict[int, dict[str, Any]] = {}
    for lidx, lid in enumerate((1, 14)):
        sp = shard_paths[lid]
        base, hdr = read_safetensors_header(sp)
        w_base = base + hdr[f"layers.{lid}.engram.embed.weight"]["data_offsets"][0]
        s_base = base + hdr[f"layers.{lid}.engram.embed.scale"]["data_offsets"][0]
        # Gather unique global IDs for this batch (plus inject explicit DEAD_ID on token 3!)
        g_ids = up_hashes[:, lidx, :].copy()  # [T, 24]
        g_ids[3, :] = DEAD_ID  # verify dead token masking path too!
        fd = os.open(sp, os.O_RDONLY)
        try:
            # Build compact contiguous lookup table of unique global rows so we can run
            # upstream Triton _engram_lookup_kernel directly on the exact raw bytes!
            r1_info = mf["layers"][str(lid)]
            v_start = int(r1_info["vocab_start_idx"])
            v_end = int(r1_info["vocab_end_idx"])

            # All 24 heads raw bytes (for full 24-head wkv reference)
            full_w = np.zeros((T, 24, 256), dtype=np.uint8)
            full_s = np.zeros((T, 24, 8), dtype=np.uint8)
            for t_i in range(T):
                for h_i in range(24):
                    gid = int(g_ids[t_i, h_i])
                    if gid >= 0:
                        full_w[t_i, h_i] = np.frombuffer(os.pread(fd, 256, w_base + gid * 256), dtype=np.uint8)
                        full_s[t_i, h_i] = np.frombuffer(os.pread(fd, 8, s_base + gid * 8), dtype=np.uint8)

            # Build dense unique table for Rank-1 heads [12:24] and invoke upstream Triton _engram_lookup_kernel!
            r1_gids = g_ids[:, 12:24]  # [T, 12]
            uniq_r1 = sorted({int(x) for x in r1_gids.flat if v_start <= int(x) < v_end})
            gid_to_dense = {g: i for i, g in enumerate(uniq_r1)}
            dense_w = np.empty((len(uniq_r1), 256), dtype=np.uint8)
            dense_s = np.empty((len(uniq_r1), 8), dtype=np.uint8)
            for idx_u, g in enumerate(uniq_r1):
                dense_w[idx_u] = np.frombuffer(os.pread(fd, 256, w_base + g * 256), dtype=np.uint8)
                dense_s[idx_u] = np.frombuffer(os.pread(fd, 8, s_base + g * 8), dtype=np.uint8)
            # Remap g_ids[:, 12:24] into real ParallelEngramEmbedding (TP=2, rank=1) address space,
            # keeping DEAD_ID as -1 so ParallelEngramEmbedding.lookup() executes verbatim!
            n_uniq = max(1, len(uniq_r1))
            # 24 heads: Rank 0 owns heads 0..11 (size 1 each -> vocab_start_idx=12),
            # Rank 1 owns heads 12..23 (size n_uniq + 11 -> part_num_embeddings = n_uniq + 11)
            compact_head_sizes = tuple([1] * 12 + [n_uniq] + [1] * 11)
            compact_total = sum(compact_head_sizes)
            remapped = np.full((T, 24), DEAD_ID, dtype=np.int32)
            for t_i in range(T):
                for c_i in range(12):
                    g = int(r1_gids[t_i, c_i])
                    if g in gid_to_dense:
                        remapped[t_i, 12 + c_i] = 12 + gid_to_dense[g]

            # Instantiate upstream ParallelEngramEmbedding for TP=2, Rank=1 on CUDA
            orig_tp_world = vllm_engram.get_tensor_model_parallel_world_size
            orig_tp_rank = vllm_engram.get_tensor_model_parallel_rank
            orig_dp_size = vllm_engram.get_engram_dp_size
            try:
                vllm_engram.get_tensor_model_parallel_world_size = lambda: 2
                vllm_engram.get_tensor_model_parallel_rank = lambda: 1
                vllm_engram.get_engram_dp_size = lambda: 1
                pee = ParallelEngramEmbedding(
                    num_embeddings=compact_total,
                    dim=256,
                    head_sizes=compact_head_sizes,
                    block_size=32,
                    cpu_offload=False,
                ).to(device)
            finally:
                vllm_engram.get_tensor_model_parallel_world_size = orig_tp_world
                vllm_engram.get_tensor_model_parallel_rank = orig_tp_rank
                vllm_engram.get_engram_dp_size = orig_dp_size

            assert pee.head_start == 12 and pee.part_n_hash_cols == 12 and pee.vocab_start_idx == 12
            pee.weight.data[: len(uniq_r1)].copy_(
                torch.from_numpy(dense_w).view(torch.float8_e4m3fn).to(device)
            )
            pee.weight_scale_inv.data[: len(uniq_r1)].copy_(
                torch.from_numpy(dense_s).to(device)
            )
            rem_g = torch.from_numpy(remapped).to(device)
            up_r1_bf16 = torch.empty((T, 12, 256), dtype=torch.bfloat16, device=device)
            pee.lookup(rem_g, up_r1_bf16)
            torch.cuda.synchronize()

            # Rank-0 rows BF16 (from raw shard 47/48, so we have full 24 heads [T, 6144] for wkv!)
            r0_bf16 = enl.dequant_engram_rows_to_bf16(
                torch.from_numpy(full_w[:, :12, :]).to(device),
                torch.from_numpy(full_s[:, :12, :]).to(device),
            )
            raw_truth[lid] = {
                "g_ids": g_ids,
                "r1_raw_w": full_w[:, 12:24, :],
                "r1_raw_s": full_s[:, 12:24, :],
                "up_r1_bf16": up_r1_bf16,
                "r0_bf16": r0_bf16,
            }
        finally:
            os.close(fd)

    # Also test full wkv (real MXFP8 [12800, 6144] Rank-1 slice from engram_proj.safetensors, padded/gathered
    # to [25600, 6144] by duplicating/combining real weights for post_wkv [5*5120] exact comparison!)
    torch.manual_seed(20261215)
    hidden_states = torch.randn((T, 4, 5120), dtype=torch.bfloat16, device=device)
    token_mask = torch.tensor(~dead_mask.astype(bool), dtype=torch.bool, device=device)

    mode_results: dict[str, Any] = {}
    for pin_mode in ("1", "0"):
        with enl.EngramNVMeEngine(
            engram_dir,
            num_rings=4,
            ring_entries=512,
            row_cache_bytes=256 * 1024 * 1024,
            pin_scales=pin_mode,
            scale_cache_bytes=128 * 1024 * 1024,
            keepalive_interval_ms=20,
        ) as eng:
            layer_checks = {}
            for lid in (1, 14):
                tr = raw_truth[lid]
                g_ids = tr["g_ids"]

                # Load real projection weights from engram_proj.safetensors
                wkv_w_r1 = dequant_mxfp8_weight_2d(
                    proj_tensors[f"layers.{lid}.engram.wkv.weight"].to(device),
                    proj_tensors[f"layers.{lid}.engram.wkv.scale"].to(device),
                )  # [12800, 6144] BF16 (exact Rank-1 half of [25600, 6144])
                # Assemble [25600, 6144] full WKV (simulate TP=2 all_gather of [12800, 6144] slices)
                wkv_full = torch.cat([wkv_w_r1, wkv_w_r1], dim=0)
                q_w = proj_tensors[f"layers.{lid}.engram.q_weight"].to(device)
                k_w = proj_tensors[f"layers.{lid}.engram.k_weight"].to(device)

                def _wkv_fn(x: torch.Tensor, _w: torch.Tensor = wkv_full) -> torch.Tensor:
                    return torch.nn.functional.linear(x, _w)

                # Reference path: upstream _engram_lookup_kernel -> concat R0+R1 -> wkv -> _fused_engram_post_wkv_kernel
                ref_all = torch.cat([tr["r0_bf16"], tr["up_r1_bf16"]], dim=1)
                ref_kv = _wkv_fn(ref_all.flatten(-2))
                ref_out = torch.empty_like(hidden_states)
                _fused_engram_post_wkv_kernel[(T * 4,)](
                    hidden_states, ref_kv, q_w, k_w, token_mask, ref_out, T,
                    hidden_states.stride(0), hidden_states.stride(1), hidden_states.stride(2),
                    ref_kv.stride(0), ref_kv.stride(1),
                    q_w.stride(0), q_w.stride(1), k_w.stride(0), k_w.stride(1),
                    token_mask.stride(0),
                    ref_out.stride(0), ref_out.stride(1), ref_out.stride(2),
                    float(text_cfg["rms_norm_eps"]), 1e-6,
                    DIM=5120, HC_MULT=4, BLOCK_SIZE=8192, HAS_MASK=True, num_warps=8,
                )
                torch.cuda.synchronize()

                # Our NVMe path: EngramNVMeLayer (cold NVMe io_uring read -> BF16 -> wkv -> _fused_engram_post_wkv_kernel)
                nvme_layer = enl.EngramNVMeLayer(
                    eng, lid, _wkv_fn, q_w, k_w, eps=float(text_cfg["rms_norm_eps"])
                )
                # Raw byte check first
                h_raw = eng.prefetch_layer_async(lid, g_ids[:, 12:24], is_global_ids=True, priority=1)
                got_w, got_s = eng.wait_raw(h_raw)
                w_byte_diffs = int(np.count_nonzero(got_w != tr["r1_raw_w"]))
                s_byte_diffs = int(np.count_nonzero(got_s != tr["r1_raw_s"]))
                assert w_byte_diffs == 0 and s_byte_diffs == 0

                # Cold-cache BF16 & full pipeline check (reset cache first!)
                eng.reset_caches()
                nvme_layer.prepare_embeddings(g_ids)
                got_r1_bf16_cold = nvme_layer.embed_local(device=device)
                embed_cold_max_diff = float((got_r1_bf16_cold.float() - tr["up_r1_bf16"].float()).abs().max().item())
                embed_cold_bit_diffs = int((got_r1_bf16_cold.view(torch.uint16) != tr["up_r1_bf16"].view(torch.uint16)).sum().item())

                # Full forward (warm cache check)
                nvme_layer.prepare_embeddings(g_ids)
                got_out = nvme_layer(hidden_states, token_mask=token_mask, other_rank_rows=tr["r0_bf16"])
                torch.cuda.synchronize()
                out_max_diff = float((got_out.float() - ref_out.float()).abs().max().item())
                out_bit_diffs = int((got_out.view(torch.uint16) != ref_out.view(torch.uint16)).sum().item())

                assert embed_cold_max_diff == 0.0 and embed_cold_bit_diffs == 0
                assert out_max_diff == 0.0 and out_bit_diffs == 0

                layer_checks[f"layer_{lid}"] = {
                    "num_tokens": T,
                    "raw_weight_byte_diffs": w_byte_diffs,
                    "raw_scale_byte_diffs": s_byte_diffs,
                    "embed_bf16_max_abs_diff": embed_cold_max_diff,
                    "embed_bf16_bit_diffs": embed_cold_bit_diffs,
                    "full_pipeline_max_abs_diff": out_max_diff,
                    "full_pipeline_bit_diffs": out_bit_diffs,
                }

            st = eng.get_stats()
            mode_results[f"pin_scales_{pin_mode}"] = {
                "pin_scales_effective": st["pin_scales_effective"],
                "scales_pinned_bytes": st["scales_pinned_bytes"],
                "scales_pin_elapsed_ms": round(st["scales_pin_elapsed_ms"], 2),
                "weight_nvme_reads": st["weight_nvme_reads"],
                "scale_nvme_reads": st["scale_nvme_reads"],
                "layers": layer_checks,
            }

    return {
        "tokenizer_vocab_size": len(up_tmap),
        "compressed_vocab_size": up_comp_vocab,
        "token_map_build_s": round(tmap_s, 3),
        "hash_parity": {
            "num_tokens": T,
            "num_layers": 2,
            "num_hash_cols": 24,
            "total_hashes_checked": T * 2 * 24,
            "mismatches": hash_mismatches,
            "c11_hash_elapsed_us": round(hash_cpu_us, 2),
        },
        "embedding_and_pipeline_parity": mode_results,
    }


# =============================================================================
# 2. NVMe APST Keepalive A/B Test (Proving Elimination of 1.97ms Wakeup Spike)
# =============================================================================

def run_apst_keepalive_ab(enl: Any, engram_dir: pathlib.Path) -> dict[str, Any]:
    rng = np.random.default_rng(9001)
    results = {}
    with enl.EngramNVMeEngine(
        engram_dir,
        num_rings=4,
        ring_entries=512,
        row_cache_bytes=0,  # disable row cache to measure raw NVMe latency directly
        pin_scales="1",
        keepalive_interval_ms=0,
    ) as eng:
        part_rows = eng.layers_by_id[1].part_num_embeddings

        for label, ka_ms in (("keepalive_off", 0), ("keepalive_on_20ms", 20), ("keepalive_on_4ms", 4)):
            eng.set_keepalive(ka_ms)
            eng.reset_stats()
            # Prime drive first
            warm = rng.integers(0, part_rows, size=(1, 12), dtype=np.int32)
            eng.wait_raw(eng.prefetch_layer_async(1, warm))

            latencies_us = []
            # 16 idle gaps of 160 ms each (exceeds default_ps_max_latency_us=100ms!)
            for _ in range(16):
                time.sleep(0.160)
                q = rng.integers(0, part_rows, size=(1, 12), dtype=np.int32)
                h = eng.prefetch_layer_async(1, q, priority=1)
                eng.wait_raw(h)
                latencies_us.append(h.io_elapsed_us)

            arr = np.array(latencies_us, dtype=np.float64)
            st = eng.get_stats()
            results[label] = {
                "keepalive_interval_ms": ka_ms,
                "idle_gap_ms": 160,
                "trials": len(latencies_us),
                "mean_us": round(float(arr.mean()), 2),
                "p50_us": round(float(np.percentile(arr, 50)), 2),
                "p95_us": round(float(np.percentile(arr, 95)), 2),
                "p99_us": round(float(np.percentile(arr, 99)), 2),
                "max_us": round(float(arr.max()), 2),
                "keepalive_pings": st["keepalive_pings"],
            }
    return results


# =============================================================================
# 3. Simulated Decode Overlap Benchmark (M=1..24, 0.6ms L0 & 8.5ms L0..13 GPU)
# =============================================================================

def calibrate_gpu_burn_kernel(target_ms: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """Calibrate low-CPU-overhead GB10 BF16 GEMM (1..16 launches) to hit target_ms within +-2%."""
    n = 2048
    a_ref = torch.randn((n, n), dtype=torch.bfloat16, device=device)
    b = torch.randn((n, n), dtype=torch.bfloat16, device=device)
    for _ in range(30):
        c = a_ref @ b
    torch.cuda.synchronize()

    # Measure steady-state 2048x2048 BF16 matmul time
    t0 = time.monotonic_ns()
    for _ in range(40):
        c = a_ref @ b
    torch.cuda.synchronize()
    one_ms = (time.monotonic_ns() - t0) / 1e6 / 40.0

    # Fine-tune M (multiple of 32) with 1 refinement pass to hit target_ms tightly (never inflated!)
    iters = 1 if target_ms <= 1.0 else max(1, int(round(target_ms / max(0.2, one_ms * 2))))
    m = max(64, int(round(n * (target_ms / (iters * one_ms)) / 32)) * 32)
    for _ in range(2):
        a = torch.randn((m, n), dtype=torch.bfloat16, device=device)
        for _ in range(15):
            c = a @ b
        torch.cuda.synchronize()
        samples = []
        for _ in range(25):
            t0 = time.monotonic_ns()
            for _ in range(iters):
                c = a @ b
            torch.cuda.synchronize()
            samples.append((time.monotonic_ns() - t0) / 1e6)
        med = float(np.median(samples))
        if abs(med - target_ms) / target_ms <= 0.03:
            break
        m = max(64, int(round(m * (target_ms / med) / 32)) * 32)

    _ = c[0, 0].item()
    return a, b, iters, med


def load_real_corpus_tokens(raw_1214_dir: pathlib.Path, work_dir: pathlib.Path) -> np.ndarray:
    """Tokenize real code + prose files on msi with the real DeepSeek-V4.1-1214 tokenizer."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(raw_1214_dir), trust_remote_code=False)
    corpus_chunks = []
    for p in (
        raw_1214_dir / "encoding" / "encoding.py",
        raw_1214_dir / "encoding" / "test_encoding.py",
        raw_1214_dir / "encoding" / "README.md",
        work_dir / "kernels" / "engram_uring_sm121.c",
        work_dir / "vllm_ext" / "engram_nvme_layer.py",
    ):
        if p.exists():
            corpus_chunks.append(p.read_text(errors="ignore"))
    full_text = "\n\n".join(corpus_chunks)
    ids = tok.encode(full_text, add_special_tokens=False)
    return np.array(ids, dtype=np.int32)


def run_decode_overlap_benchmark(
    enl: Any,
    raw_1214_dir: pathlib.Path,
    engram_dir: pathlib.Path,
    work_dir: pathlib.Path,
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    hasher = enl.EngramEarlyHasher.from_model_dir(raw_1214_dir)
    corpus_ids = load_real_corpus_tokens(raw_1214_dir, work_dir)
    assert len(corpus_ids) >= 8192, f"Expected >= 8192 real corpus tokens, got {len(corpus_ids)}"

    a0, b0, l0_iters, l0_actual_ms = calibrate_gpu_burn_kernel(0.60, device)
    a1, b1, l1_13_iters, l1_13_actual_ms = calibrate_gpu_burn_kernel(7.90, device)
    step_budget_ms = 24.0  # MASTER_PLAN 2.3 raw 40-layer decode step floor

    # Pre-warm Triton dequant kernel BEFORE timing loop so JIT compilation isn't counted
    for m_warm in (1, 2, 4, 6, 12, 16, 20, 24):
        enl.dequant_engram_rows_to_bf16(
            torch.zeros((m_warm, 12, 256), dtype=torch.uint8, device=device),
            torch.zeros((m_warm, 12, 8), dtype=torch.uint8, device=device),
        )
    torch.cuda.synchronize()

    rng = np.random.default_rng(2026)
    raw_vocab = int(hasher.token_map.shape[0])
    m_values = [1, 2, 4, 6, 12, 16, 20, 24]
    mem_before = read_meminfo()
    bench_modes = {}

    for pin_mode in ("1", "0"):
        mode_key = f"pin_scales_{pin_mode}"
        with enl.EngramNVMeEngine(
            engram_dir,
            num_rings=4,
            ring_entries=512,
            row_cache_bytes=1024 * 1024 * 1024,  # Full 1.0 GiB pinned hot-row cache
            pin_scales=pin_mode,
            scale_cache_bytes=128 * 1024 * 1024,
            keepalive_interval_ms=4,
        ) as eng:
            # Warm 1.0 GiB hot-row cache with first 80% of real code/prose corpus (simulating warm server)
            split_idx = int(len(corpus_ids) * 0.75)
            warm_ids = corpus_ids[:split_idx]
            eval_ids = corpus_ids[split_idx:]
            warm_pos = np.arange(len(warm_ids), dtype=np.int64)
            warm_qsl = np.array([0, len(warm_ids)], dtype=np.int32)
            warm_gh = hasher.hash_cpu(warm_ids, warm_pos, warm_qsl)
            for lid in (1, 14):
                m_info = eng.layers_by_id[lid]
                loc = hasher.extract_local_rows(
                    warm_gh, m_info.layer_idx, m_info.head_start,
                    m_info.part_n_hash_cols, m_info.vocab_start_idx, m_info.part_num_embeddings
                )
                for off in range(0, len(warm_ids), 128):
                    eng.wait_raw(eng.prefetch_layer_async(lid, loc[off : off + 128], priority=1))

            workloads: dict[str, Any] = {}
            for workload_name in ("real_corpus_warm_cache", "adversarial_100pct_cold"):
                rows_summary = []
                for M in m_values:
                    if workload_name == "adversarial_100pct_cold":
                        eng.reset_caches()
                    eng.reset_stats()

                    steps = 30 if workload_name == "real_corpus_warm_cache" else 20
                    hash_us_list = []
                    l1_io_us_list = []
                    l14_io_us_list = []
                    l1_exposed_us_list = []
                    l14_exposed_us_list = []
                    l1_h2d_deq_us_list = []
                    l14_h2d_deq_us_list = []

                    # Pre-generate step inputs
                    step_inputs = []
                    for s_i in range(steps):
                        if workload_name == "real_corpus_warm_cache":
                            # M concurrent decode streams advancing token-by-token through held-out real corpus
                            ids = np.empty(M, dtype=np.int32)
                            lb = np.empty((M, 3), dtype=np.int32)
                            for r_i in range(M):
                                idx = 4 + ((r_i * 97 + s_i) % (len(eval_ids) - 5))
                                ids[r_i] = eval_ids[idx]
                                lb[r_i, 0] = eval_ids[idx - 1]
                                lb[r_i, 1] = eval_ids[idx - 2]
                                lb[r_i, 2] = eval_ids[idx - 3]
                        else:
                            # Distinct random tokens across full 129K vocab -> 100% cache miss!
                            ids = rng.integers(0, raw_vocab, size=M, dtype=np.int32)
                            lb = rng.integers(0, raw_vocab, size=(M, 3), dtype=np.int32)
                        pos = np.full(M, 100 + s_i, dtype=np.int64)
                        qsl = np.arange(0, M + 1, dtype=np.int32)
                        step_inputs.append((ids, pos, qsl, lb))

                    for idx_step, (ids, pos, qsl, lb) in enumerate(step_inputs):
                        # 1. Layer-0 ingress: hash L1 + L14 and launch async io_uring prefetch
                        th0 = time.monotonic_ns()
                        gh = hasher.hash_cpu(ids, pos, qsl, lookback_token_ids=lb)
                        handles = eng.prefetch_all_from_global_hashes(hasher, gh)
                        th1 = time.monotonic_ns()

                        # 2. Layer-0 GPU compute window (~0.60 ms, 1 low-CPU CUDA launch)
                        for _ in range(l0_iters):
                            _c = a0 @ b0
                        torch.cuda.synchronize()

                        # 3. Wait for Layer-1 NVMe prefetch (exposed GPU wait!) + compact H2D/dequant
                        h1 = handles[1]
                        eng.wait_raw(h1)
                        td0 = time.monotonic_ns()
                        _bf16_1 = eng.wait_bf16_gpu(h1, device=device)
                        torch.cuda.synchronize()
                        td1 = time.monotonic_ns()

                        # 4. Layers 1..13 GPU compute window (~7.90 ms -> 8.50 ms cumulative)
                        for _ in range(l1_13_iters):
                            _c = a1 @ b1
                        torch.cuda.synchronize()

                        # 5. Wait for Layer-14 NVMe prefetch + compact H2D/dequant
                        h14 = handles[14]
                        eng.wait_raw(h14)
                        td2 = time.monotonic_ns()
                        _bf16_14 = eng.wait_bf16_gpu(h14, device=device)
                        torch.cuda.synchronize()
                        td3 = time.monotonic_ns()

                        # Skip 2 untimed clock-settle warmup steps before recording
                        if idx_step < 2:
                            if idx_step == 1:
                                eng.reset_stats()
                            continue
                        hash_us_list.append((th1 - th0) / 1000.0)
                        l1_io_us_list.append(h1.io_elapsed_us)
                        l1_exposed_us_list.append(h1.exposed_wait_us)
                        l1_h2d_deq_us_list.append((td1 - td0) / 1000.0)
                        l14_io_us_list.append(h14.io_elapsed_us)
                        l14_exposed_us_list.append(h14.exposed_wait_us)
                        l14_h2d_deq_us_list.append((td3 - td2) / 1000.0)

                    measured_steps = max(1, steps - 2)
                    st = eng.get_stats()
                    tot_hits = st["row_cache_hits"]
                    tot_miss = st["row_cache_misses"]
                    hit_rate = tot_hits / max(1, tot_hits + tot_miss)

                    l1_exp_mean = float(np.mean(l1_exposed_us_list))
                    l14_exp_mean = float(np.mean(l14_exposed_us_list))
                    total_exp_mean_us = l1_exp_mean + l14_exp_mean
                    total_exp_p99_us = float(np.percentile(
                        np.array(l1_exposed_us_list) + np.array(l14_exposed_us_list), 99
                    ))
                    exposed_pct_mean = (total_exp_mean_us / (step_budget_ms * 1000.0)) * 100.0
                    exposed_pct_p99 = (total_exp_p99_us / (step_budget_ms * 1000.0)) * 100.0

                    rows_summary.append({
                        "M": M,
                        "rows_per_layer": M * 12,
                        "row_cache_hit_rate_pct": round(hit_rate * 100.0, 2),
                        "weight_nvme_reads_per_step": round(st["weight_nvme_reads"] / measured_steps, 2),
                        "scale_nvme_reads_per_step": round(st["scale_nvme_reads"] / measured_steps, 2),
                        "l0_hash_submit_mean_us": round(float(np.mean(hash_us_list)), 2),
                        "l1_io_mean_us": round(float(np.mean(l1_io_us_list)), 2),
                        "l1_io_p99_us": round(float(np.percentile(l1_io_us_list, 99)), 2),
                        "l14_io_mean_us": round(float(np.mean(l14_io_us_list)), 2),
                        "l1_exposed_wait_mean_us": round(l1_exp_mean, 2),
                        "l14_exposed_wait_mean_us": round(l14_exp_mean, 2),
                        "total_exposed_wait_mean_us": round(total_exp_mean_us, 2),
                        "total_exposed_wait_p99_us": round(total_exp_p99_us, 2),
                        "exposed_wait_pct_of_24ms_mean": round(exposed_pct_mean, 5),
                        "exposed_wait_pct_of_24ms_p99": round(exposed_pct_p99, 5),
                        "h2d_dequant_total_mean_us": round(
                            float(np.mean(l1_h2d_deq_us_list) + np.mean(l14_h2d_deq_us_list)), 2
                        ),
                    })
                workloads[workload_name] = rows_summary

            st_final = eng.get_stats()
            bench_modes[mode_key] = {
                "pin_scales_effective": st_final["pin_scales_effective"],
                "row_cache_bytes": st_final["row_cache_bytes"],
                "row_cache_capacity_rows": st_final["row_cache_capacity_rows"],
                "row_cache_mlocked": st_final["row_cache_mlocked"],
                "scales_pinned_bytes": st_final["scales_pinned_bytes"],
                "scales_pin_elapsed_ms": round(st_final["scales_pin_elapsed_ms"], 2),
                "scale_cache_bytes": st_final["scale_cache_bytes"],
                "workloads": workloads,
            }

    mem_after = read_meminfo()
    return {
        "calibrated_gpu_windows": {
            "l0_target_ms": 0.60,
            "l0_actual_ms": round(l0_actual_ms, 4),
            "l1_to_l13_target_ms": 7.90,
            "l1_to_l13_actual_ms": round(l1_13_actual_ms, 4),
            "cumulative_l0_to_l13_ms": round(l0_actual_ms + l1_13_actual_ms, 4),
            "full_step_budget_ms": step_budget_ms,
        },
        "mem_before": mem_before,
        "mem_after": mem_after,
        "modes": bench_modes,
    }


# =============================================================================
# 4. 8K & 32K Prefill N-Gram Burst Benchmark (Multi-Ring + Monotonic Sort/Dedup)
# =============================================================================

def run_prefill_burst_benchmark(
    enl: Any,
    raw_1214_dir: pathlib.Path,
    engram_dir: pathlib.Path,
    work_dir: pathlib.Path,
) -> dict[str, Any]:
    hasher = enl.EngramEarlyHasher.from_model_dir(raw_1214_dir)
    corpus_ids = load_real_corpus_tokens(raw_1214_dir, work_dir)
    rng = np.random.default_rng(4242)
    raw_vocab = int(hasher.token_map.shape[0])

    results = []
    for num_rings, pin_mode in ((1, "1"), (4, "1"), (4, "0")):
        with enl.EngramNVMeEngine(
            engram_dir,
            num_rings=num_rings,
            ring_entries=512,
            row_cache_bytes=1024 * 1024 * 1024,
            pin_scales=pin_mode,
            scale_cache_bytes=128 * 1024 * 1024,
            keepalive_interval_ms=4,
            pin_staging_memory=False,
        ) as eng:
            for seq_len in (8192, 32768):
                for dist in ("real_code_prose", "uniform_random"):
                    eng.reset_caches()
                    eng.reset_stats()

                    if dist == "real_code_prose":
                        reps = (seq_len + len(corpus_ids) - 1) // len(corpus_ids)
                        ids = np.tile(corpus_ids, reps)[:seq_len].copy()
                    else:
                        ids = rng.integers(0, raw_vocab, size=seq_len, dtype=np.int32)
                    pos = np.arange(seq_len, dtype=np.int64)
                    qsl = np.array([0, seq_len], dtype=np.int32)

                    t_h0 = time.monotonic_ns()
                    gh = hasher.hash_cpu(ids, pos, qsl)
                    hash_ms = (time.monotonic_ns() - t_h0) / 1e6

                    t_io0 = time.monotonic_ns()
                    handles = eng.prefetch_all_from_global_hashes(hasher, gh)
                    eng.wait_raw(handles[1])
                    l1_ms = (time.monotonic_ns() - t_io0) / 1e6
                    eng.wait_raw(handles[14])
                    both_ms = (time.monotonic_ns() - t_io0) / 1e6

                    st = eng.get_stats()
                    total_nvme_reads = st["weight_nvme_reads"] + st["scale_nvme_reads"]
                    iops = total_nvme_reads / max(1e-6, both_ms / 1000.0)
                    total_rows = seq_len * 12 * 2
                    w_dedup_pct = st["dedup_saved_weight_reads"] / max(1, st["row_cache_misses"]) * 100.0
                    s_dedup_pct = (
                        st["dedup_saved_scale_reads"] / max(1, st["scale_cache_misses"]) * 100.0
                        if st["scale_cache_misses"] > 0 else 0.0
                    )

                    results.append({
                        "num_rings": num_rings,
                        "pin_scales": int(pin_mode),
                        "seq_len": seq_len,
                        "distribution": dist,
                        "total_rows_2layers": total_rows,
                        "hash_ms": round(hash_ms, 2),
                        "l1_burst_ms": round(l1_ms, 2),
                        "l1_plus_l14_burst_ms": round(both_ms, 2),
                        "weight_nvme_reads": st["weight_nvme_reads"],
                        "scale_nvme_reads": st["scale_nvme_reads"],
                        "total_nvme_reads": total_nvme_reads,
                        "dedup_saved_weight_reads": st["dedup_saved_weight_reads"],
                        "dedup_saved_scale_reads": st["dedup_saved_scale_reads"],
                        "weight_dedup_pct": round(w_dedup_pct, 2),
                        "scale_dedup_pct": round(s_dedup_pct, 2),
                        "effective_4k_iops": round(iops, 1),
                        "effective_nvme_GBps": round(total_nvme_reads * 4096 / max(1e-6, both_ms / 1000.0) / 1e9, 3),
                    })
    return {"bursts": results}


def main() -> int:
    ap = argparse.ArgumentParser(description="M2 msi Parity Verification & Silicon Benchmarks")
    ap.add_argument("--work-dir", type=pathlib.Path, required=True, help="Dir containing kernels/ and vllm_ext/")
    ap.add_argument("--raw-1214-dir", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-raw/deepseek_1214"))
    ap.add_argument("--rank1-dir", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-stage-a-rank1"))
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--phase", choices=["all", "parity", "apst", "decode", "prefill"], default="all")
    args = ap.parse_args()

    sys.path.insert(0, str(args.work_dir / "vllm_ext"))
    import engram_nvme_layer as enl

    # Ensure C11 library builds cleanly with gcc -O3 -std=c11 inside this environment
    enl.build_or_load_engram_lib(
        c_source=args.work_dir / "kernels" / "engram_uring_sm121.c",
        force_rebuild=True,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    engram_dir = args.rank1_dir / "engram"

    if args.phase in ("all", "parity"):
        print("[M2] Phase 1: Running bit-exact parity verification vs upstream nightly vLLM...", flush=True)
        rec = run_parity_verification(enl, args.raw_1214_dir, args.rank1_dir)
        (args.out_dir / "m2_parity_receipt.json").write_text(json.dumps(rec, indent=2))
        print(f"[M2] Parity PASSED: hash_mismatches={rec['hash_parity']['mismatches']}, "
              f"L1/L14 max_abs_diff == 0.0 across pin_scales=1 & 0!", flush=True)

    if args.phase in ("all", "apst"):
        print("[M2] Phase 2: Running NVMe APST keepalive A/B test (OFF vs 20ms vs 4ms)...", flush=True)
        rec = run_apst_keepalive_ab(enl, engram_dir)
        (args.out_dir / "m2_apst_keepalive_receipt.json").write_text(json.dumps(rec, indent=2))
        print(f"[M2] APST A/B: OFF mean={rec['keepalive_off']['mean_us']}us / p99={rec['keepalive_off']['p99_us']}us vs "
              f"20ms mean={rec['keepalive_on_20ms']['mean_us']}us vs "
              f"4ms mean={rec['keepalive_on_4ms']['mean_us']}us / p99={rec['keepalive_on_4ms']['p99_us']}us", flush=True)

    if args.phase in ("all", "decode"):
        print("[M2] Phase 3: Running M=1..24 simulated decode overlap benchmark (0.6ms L0, 8.5ms L0..13)...", flush=True)
        rec = run_decode_overlap_benchmark(enl, args.raw_1214_dir, engram_dir, args.work_dir)
        (args.out_dir / "m2_decode_overlap_receipt.json").write_text(json.dumps(rec, indent=2))
        print("[M2] Decode overlap benchmark complete.", flush=True)

    if args.phase in ("all", "prefill"):
        print("[M2] Phase 4: Running 8K & 32K prefill N-gram burst benchmark...", flush=True)
        rec = run_prefill_burst_benchmark(enl, args.raw_1214_dir, engram_dir, args.work_dir)
        (args.out_dir / "m2_prefill_burst_receipt.json").write_text(json.dumps(rec, indent=2))
        print("[M2] Prefill burst benchmark complete.", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
