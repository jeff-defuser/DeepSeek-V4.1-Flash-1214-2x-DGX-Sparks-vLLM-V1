#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M5 Clean-Room Stage-B Water-Fill Foundry Builder
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Implements Carbon Directive M5-3:
  1. Targeted HTTP `Range` fetch of ONLY the selected hot experts' upstream 1214 MXFP4
     tensors (`w1, w2, w3` `.weight` & `.scale`, ~30-34 GiB total) directly on `msi` via
     `https://hf-mirror.com` using our verified M0 safetensors byte offsets.
  2. Bit-exact `MXFP4 (E2M1 + 1x32 UE8M0) -> NVFP4 (E2M1 + 1x16 E4M3fn + FP32 scale_2)`
     transcode (identical E2M1 nibbles, exact power-of-2 E4M3fn x FP32 factorized scales;
     Z3-proved exact for scale exponent spread <= 17 and verified cos >= 0.999999 on silicon).
  3. Clean-room Apache-2.0 GPU Viterbi `2.0b MUL1` quantization (`kernels/viterbi_mul1_2b_sm121.cu`)
     directly on `msi`'s GB10 GPU for cold tail experts, preserving Stage-A's LDLQ-calibrated
     `suh` & `svh` vectors.
  4. Assembles 4,096B-aligned `TP=2` `/home/jeff/models/dsv41-stage-b-rank0` and
     `/home/jeff/models/dsv41-stage-b-rank1` reusing Stage-A's lossless spine, DSpark,
     ViT/lm_head, and `94.42 GiB` NVMe Engram via hardlinks/symlinks (0 duplicate Engram!).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for p in (SCRIPT_DIR, PROJECT_ROOT / "vllm_ext", PROJECT_ROOT / "hooks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from pack_engram_tp2 import (  # noqa: E402
    ALIGN_BYTES,
    read_safetensors_header,
    write_aligned_safetensors,
)
from surgical_moe_quant import (  # noqa: E402
    TIER_MUL1_2B,
    TIER_MUL1_3B,
    TIER_NVFP4,
    _E2M1_TABLE,
    reference_dequant_nvfp4,
)

UPSTREAM_1214_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
UPSTREAM_1214_REV = "1589ebaad349c28fa53ee02584ff0b48c1728522"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"


# =============================================================================
# 1. Bit-Exact MXFP4 (E2M1 + 1x32 UE8M0) -> NVFP4 (E2M1 + 1x16 E4M3fn + FP32 s2)
# =============================================================================

def dequant_mxfp4_reference(w_packed_u8: np.ndarray, scale_ue8m0_u8: np.ndarray) -> np.ndarray:
    """Exact FP32 reference dequantization of OCP MXFP4 ([N, K/2] U8 + [N, K/32] UE8M0)."""
    N, half_K = w_packed_u8.shape
    K = half_K * 2
    lo = _E2M1_TABLE[w_packed_u8 & 0x0F]
    hi = _E2M1_TABLE[(w_packed_u8 >> 4) & 0x0F]
    vals = np.empty((N, K), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi
    s_u32 = scale_ue8m0_u8.astype(np.uint32) << 23
    s_f32 = s_u32.view(np.float32)
    s_exp = np.repeat(s_f32, 32, axis=1)
    return (vals * s_exp).astype(np.float32)


def encode_pow2_to_e4m3fn_u8(k_exp: np.ndarray) -> np.ndarray:
    """Encode integer exponent k -> exact FP8 E4M3fn byte representing 2^k for k in [-9, +8].

    Exact E4M3fn power-of-2 encoding (Z3-proved):
      - k in [-6, +8] -> normal:    (k + 7) << 3  (exp = k + 7 in 1..15, mant = 0)
      - k == -7       -> subnormal: 0x04          (4/8 * 2^-6 = 2^-7)
      - k == -8       -> subnormal: 0x02          (2/8 * 2^-6 = 2^-8)
      - k == -9       -> subnormal: 0x01          (1/8 * 2^-6 = 2^-9)
      - k < -9        -> 0x00 (underflow < 2^-17 relative to max scale)
      - k > +8        -> clamped to 0x78 (2^+8; never reached when exp_s2 = e_max - 8)
    """
    k = np.asarray(k_exp, dtype=np.int32)
    out = np.zeros(k.shape, dtype=np.uint8)
    m_norm = (k >= -6) & (k <= 8)
    out[m_norm] = ((k[m_norm] + 7) << 3).astype(np.uint8)
    out[k == -7] = np.uint8(0x04)
    out[k == -8] = np.uint8(0x02)
    out[k == -9] = np.uint8(0x01)
    out[k > 8] = np.uint8(0x78)
    return out


def transcode_mxfp4_to_nvfp4(
    w_packed_u8: np.ndarray,
    scale_ue8m0_u8: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.float32, dict[str, int]]:
    """Transcode OCP MXFP4 (E2M1 + 1x32 UE8M0) -> NVFP4 (E2M1 + 1x16 E4M3fn + FP32 scale_2).

    Bit-exact (max_abs_diff == 0.0, cos == 1.0) whenever scale exponent spread e_max - e_min <= 17.
    """
    w_u8 = np.ascontiguousarray(w_packed_u8).view(np.uint8)
    s_u8 = np.ascontiguousarray(scale_ue8m0_u8).view(np.uint8)
    if np.any(s_u8 == 255):
        raise ValueError("Invalid NaN UE8M0 scale byte 0xFF encountered in MXFP4 tensor")

    nz = s_u8[s_u8 > 0]
    if nz.size == 0:
        e4m3_16 = np.zeros((s_u8.shape[0], s_u8.shape[1] * 2), dtype=np.uint8)
        return w_u8.copy(), e4m3_16, np.float32(1.0), {"e_min": 0, "e_max": 0, "spread": 0, "underflows": 0}

    e_max = int(nz.max()) - 127
    e_min = int(nz.min()) - 127
    exp_s2 = e_max - 8
    scale_2 = np.float32(2.0 ** exp_s2)

    # Shift every non-zero UE8M0 exponent into [-9, +8] relative to scale_2 = 2^(e_max - 8)
    k = s_u8.astype(np.int32) - 127 - exp_s2
    k = np.where(s_u8 == 0, -999, k)
    underflows = int(((s_u8 > 0) & (k < -9)).sum())
    e4m3_32 = encode_pow2_to_e4m3fn_u8(k)
    e4m3_16 = np.ascontiguousarray(np.repeat(e4m3_32, 2, axis=-1))

    diag = {
        "e_min": e_min,
        "e_max": e_max,
        "spread": e_max - e_min,
        "exp_s2": exp_s2,
        "underflows": underflows,
    }
    return w_u8.copy(), e4m3_16, scale_2, diag


# =============================================================================
# 2. Targeted HTTP Range Fetch of Selected Hot Experts Directly on msi
# =============================================================================

def _http_range_get(url: str, start: int, end_inclusive: int, retries: int = 6, timeout: float = 120.0) -> bytes:
    expected = end_inclusive - start + 1
    headers = {
        "Range": f"bytes={start}-{end_inclusive}",
        "User-Agent": "SurgicalV3-DSV41/1.0",
    }
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status not in (200, 206):
                    raise RuntimeError(f"Unexpected HTTP status {status} for Range {start}-{end_inclusive}")
                body = resp.read()
                if len(body) != expected:
                    raise RuntimeError(
                        f"Short Range read: got {len(body)}B != expected {expected}B ({start}-{end_inclusive})"
                    )
                return body
        except Exception as exc:
            last_err = exc
            time.sleep(min(15.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"HTTP Range failed after {retries} retries on {url} [{start}-{end_inclusive}]: {last_err}")


def coalesce_ranges(spans: list[tuple[int, int, str]], max_gap: int = 65536, max_chunk: int = 32 * 1024 * 1024) -> list[tuple[int, int, list[tuple[int, int, str]]]]:
    """Coalesce nearby [start, end) byte spans into minimal HTTP Range fetches."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda x: x[0])
    groups: list[tuple[int, int, list[tuple[int, int, str]]]] = []
    cur_s, cur_e, cur_items = ordered[0][0], ordered[0][1], [ordered[0]]
    for s, e, key in ordered[1:]:
        if s - cur_e <= max_gap and (max(cur_e, e) - cur_s) <= max_chunk:
            cur_e = max(cur_e, e)
            cur_items.append((s, e, key))
        else:
            groups.append((cur_s, cur_e, cur_items))
            cur_s, cur_e, cur_items = s, e, [(s, e, key)]
    groups.append((cur_s, cur_e, cur_items))
    return groups


def fetch_layer_hot_mxfp4(
    layer_idx: int,
    hot_eids: list[int],
    headers_manifest: dict[str, Any],
    cache_dir: pathlib.Path,
    *,
    hf_endpoint: str = DEFAULT_HF_ENDPOINT,
    http_workers: int = 6,
) -> tuple[pathlib.Path, dict[str, Any]]:
    """Fetch ONLY the hot experts' MXFP4 tensors for one layer into a local cache .npz on msi."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cache_dir / f"layer_{layer_idx:02d}_hot_mxfp4.npz"
    meta_json = cache_dir / f"layer_{layer_idx:02d}_hot_mxfp4.meta.json"

    if out_npz.exists() and meta_json.exists():
        m = json.loads(meta_json.read_text())
        if m.get("hot_eids") == hot_eids and m.get("complete") is True:
            return out_npz, {"layer": layer_idx, "cached": True, "num_hot": len(hot_eids), "bytes_fetched": 0}

    if not hot_eids:
        np.savez(out_npz)
        meta_json.write_text(json.dumps({"layer": layer_idx, "hot_eids": [], "complete": True}))
        return out_npz, {"layer": layer_idx, "cached": False, "num_hot": 0, "bytes_fetched": 0}

    shard_name = f"model-{layer_idx + 3:05d}-of-00048.safetensors"
    shard_info = headers_manifest[shard_name]
    data_base = int(shard_info["data_base_offset"])
    tensors_meta = shard_info["tensors"]
    url = f"{hf_endpoint.rstrip('/')}/{UPSTREAM_1214_REPO}/resolve/{UPSTREAM_1214_REV}/{shard_name}"

    spans: list[tuple[int, int, str]] = []
    shapes: dict[str, list[int]] = {}
    for eid in hot_eids:
        for proj in ("w1", "w2", "w3"):
            for field in ("weight", "scale"):
                tname = f"layers.{layer_idx}.ffn.experts.{eid}.{proj}.{field}"
                tmeta = tensors_meta[tname]
                rs, re = tmeta["data_offsets"]
                spans.append((data_base + int(rs), data_base + int(re), f"e{eid}_{proj}_{field}"))
                shapes[f"e{eid}_{proj}_{field}"] = list(tmeta["shape"])

    groups = coalesce_ranges(spans, max_gap=65536, max_chunk=24 * 1024 * 1024)
    fetched_arrays: dict[str, np.ndarray] = {}
    total_fetched = 0
    t0 = time.monotonic()

    def _fetch_group(grp: tuple[int, int, list[tuple[int, int, str]]]) -> tuple[int, dict[str, np.ndarray]]:
        gs, ge, items = grp
        blob = _http_range_get(url, gs, ge - 1)
        out_local: dict[str, np.ndarray] = {}
        mv = memoryview(blob)
        for s, e, key in items:
            raw = mv[s - gs : e - gs]
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(shapes[key]).copy()
            out_local[key] = arr
        return len(blob), out_local

    with concurrent.futures.ThreadPoolExecutor(max_workers=http_workers) as ex:
        for nb, local_map in ex.map(_fetch_group, groups):
            total_fetched += nb
            fetched_arrays.update(local_map)

    tmp_npz = cache_dir / f".tmp_layer_{layer_idx:02d}_{os.getpid()}.npz"
    np.savez(tmp_npz, **fetched_arrays)
    tmp_npz.replace(out_npz)
    elapsed = time.monotonic() - t0
    meta_json.write_text(
        json.dumps(
            {
                "layer": layer_idx,
                "shard": shard_name,
                "hot_eids": hot_eids,
                "num_http_ranges": len(groups),
                "bytes_fetched": total_fetched,
                "elapsed_s": round(elapsed, 2),
                "complete": True,
            },
            indent=2,
        )
    )
    print(
        f"[fetch] L{layer_idx:02d}: {len(hot_eids)} hot experts ({total_fetched / 1e6:.1f} MB in "
        f"{len(groups)} HTTP Range reqs) in {elapsed:.1f}s ({total_fetched / max(1e-6, elapsed) / 1e6:.1f} MB/s)",
        flush=True,
    )
    return out_npz, {
        "layer": layer_idx,
        "cached": False,
        "num_hot": len(hot_eids),
        "num_http_ranges": len(groups),
        "bytes_fetched": total_fetched,
        "elapsed_s": round(elapsed, 2),
    }


# =============================================================================
# 3. Clean-Room GPU Viterbi 2.0b MUL1 Quantizer Wrapper (sm_121a)
# =============================================================================

_VITERBI_LIB: ctypes.CDLL | None = None


def build_or_load_viterbi_lib(so_path: pathlib.Path | None = None) -> ctypes.CDLL:
    global _VITERBI_LIB
    if _VITERBI_LIB is not None:
        return _VITERBI_LIB
    cu_src = PROJECT_ROOT / "kernels" / "viterbi_mul1_2b_sm121.cu"
    so_p = so_path or (PROJECT_ROOT / "kernels" / "libviterbi_mul1_2b_sm121.so")
    need_build = (not so_p.exists()) or (cu_src.exists() and cu_src.stat().st_mtime > so_p.stat().st_mtime)
    if need_build:
        cmd = [
            "nvcc", "-O3", "--use_fast_math", "--std=c++17",
            "-gencode=arch=compute_121a,code=sm_121a",
            "--shared", "-Xcompiler", "-fPIC", "-Xptxas", "-v",
            "-I", str(PROJECT_ROOT / "kernels"),
            str(cu_src),
            "-o", str(so_p),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_p))
    lib.surgical_viterbi_mul1_2b_quantize.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.surgical_viterbi_mul1_2b_quantize.restype = ctypes.c_int
    _VITERBI_LIB = lib
    return lib


class GpuViterbi2bQuantizer:
    """Reusable GPU buffer manager for clean-room Viterbi 2.0b MUL1 quantization on sm_121a."""

    def __init__(self, state_bits: int = 14, warmup_steps: int = 8, num_blocks: int = 0) -> None:
        import torch

        self.state_bits = int(state_bits)
        self.warmup_steps = int(warmup_steps)
        default_blocks = {14: 48, 10: 288, 8: 192}[self.state_bits]
        self.num_blocks = int(num_blocks) if num_blocks > 0 else default_blocks
        self.lib = build_or_load_viterbi_lib()
        if self.state_bits == 14:
            self.bp_pool = torch.empty((self.num_blocks, 256, 4096), dtype=torch.uint8, device="cuda")
        elif self.state_bits == 10:
            self.bp_pool = torch.empty((self.num_blocks, 256, 256), dtype=torch.uint8, device="cuda")
        else:
            self.bp_pool = torch.empty((1,), dtype=torch.uint8, device="cuda")

    def quantize_trellis_3b_to_2b(self, trellis_3b_i16: np.ndarray) -> np.ndarray:
        """Quantize [..., 48] int16 (3.0b MUL1) -> [..., 32] int16 (2.0b MUL1) on GB10 GPU."""
        import torch

        lead_shape = trellis_3b_i16.shape[:-1]
        assert trellis_3b_i16.shape[-1] == 48
        num_tiles = int(np.prod(lead_shape))
        if num_tiles == 0:
            return np.empty((*lead_shape, 32), dtype=np.int16)

        src_cpu = np.ascontiguousarray(trellis_3b_i16, dtype=np.int16).reshape(num_tiles, 48)
        # Process in chunks of <= 1,500,000 tiles (~144 MiB) to keep GPU UMA tiny
        out_cpu = np.empty((num_tiles, 32), dtype=np.int16)
        chunk = 1_500_000
        stream_ptr = int(torch.cuda.current_stream().cuda_stream)

        for t0 in range(0, num_tiles, chunk):
            t1 = min(num_tiles, t0 + chunk)
            n = t1 - t0
            src_chunk = src_cpu[t0:t1]
            if not src_chunk.flags.writeable:
                src_chunk = src_chunk.copy()
            src_gpu = torch.from_numpy(src_chunk).cuda(non_blocking=False)
            dst_gpu = torch.empty((n, 32), dtype=torch.int16, device="cuda")
            rc = self.lib.surgical_viterbi_mul1_2b_quantize(
                int(src_gpu.data_ptr()),
                int(dst_gpu.data_ptr()),
                int(self.bp_pool.data_ptr()),
                n,
                self.state_bits,
                self.warmup_steps,
                self.num_blocks,
                stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"surgical_viterbi_mul1_2b_quantize failed rc={rc}")
            torch.cuda.synchronize()
            out_cpu[t0:t1] = dst_gpu.cpu().numpy()
            del src_gpu, dst_gpu

        return out_cpu.reshape(*lead_shape, 32)


# =============================================================================
# 4. Assemble 4096B-Aligned TP=2 Stage-B Shards (Rank 0 & Rank 1)
# =============================================================================

def _load_shard_tensors(path: pathlib.Path) -> tuple[dict[str, tuple[str, list[int], bytes]], dict[str, Any]]:
    data_base, hdr = read_safetensors_header(path)
    out: dict[str, tuple[str, list[int], bytes]] = {}
    with open(path, "rb") as f:
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            rs, re = meta["data_offsets"]
            f.seek(data_base + rs)
            out[k] = (meta["dtype"], list(meta["shape"]), f.read(re - rs))
    return out, hdr.get("__metadata__", {})


def build_stage_b_layer_shards(
    layer_idx: int,
    layer_tiers: list[int],
    stage_a_rank_dirs: dict[int, pathlib.Path],
    stage_b_rank_dirs: dict[int, pathlib.Path],
    hot_mxfp4_npz: pathlib.Path,
    quantizer: GpuViterbi2bQuantizer,
    *,
    verify_nvfp4_sample: bool = True,
) -> dict[str, Any]:
    """Assemble 4096B-aligned Stage-B Rank-0 & Rank-1 shards for one backbone layer (0..39)."""
    t0 = time.monotonic()
    shard_name = f"model-{layer_idx + 3:05d}-of-00046.safetensors"

    hot_eids = [e for e, t in enumerate(layer_tiers) if t == TIER_NVFP4]
    warm_eids = [e for e, t in enumerate(layer_tiers) if t == TIER_MUL1_3B]
    cold_eids = [e for e, t in enumerate(layer_tiers) if t == TIER_MUL1_2B]
    e0, e1, e2 = len(hot_eids), len(warm_eids), len(cold_eids)

    hot_data = np.load(hot_mxfp4_npz) if e0 > 0 else None
    expert_prefix = f"layers.{layer_idx}.ffn.experts."

    rank_recs: dict[str, Any] = {}
    nvfp4_cos_min = 1.0
    nvfp4_max_underflows = 0
    nvfp4_max_spread = 0

    for rank in (0, 1):
        sa_path = stage_a_rank_dirs[rank] / shard_name
        sa_tensors, _ = _load_shard_tensors(sa_path)

        out_tensors: list[tuple[str, str, list[int], bytes]] = []
        # 1. Copy all non-routed spine tensors BYTE-FOR-BYTE from Stage A
        for k, (dt, sh, raw) in sa_tensors.items():
            if not k.startswith(expert_prefix):
                out_tensors.append((k, dt, sh, raw))

        # 2. Bank 0: TIER_NVFP4 (transcoded from upstream 1214 MXFP4, TP=2 sharded)
        if e0 > 0:
            assert hot_data is not None
            w13_w_list, w13_s_list, w13_s2_list = [], [], []
            w2_w_list, w2_s_list, w2_s2_list = [], [], []
            for idx_i, eid in enumerate(hot_eids):
                # w1, w3: full [2304, 2560] & [2304, 160] -> split dim 0 (rows [0:1152] / [1152:2304])
                r_lo, r_hi = rank * 1152, (rank + 1) * 1152
                w1_w_raw = hot_data[f"e{eid}_w1_weight"][r_lo:r_hi, :]
                w1_s_raw = hot_data[f"e{eid}_w1_scale"][r_lo:r_hi, :]
                w3_w_raw = hot_data[f"e{eid}_w3_weight"][r_lo:r_hi, :]
                w3_s_raw = hot_data[f"e{eid}_w3_scale"][r_lo:r_hi, :]

                nv_w1, nv_s1, s2_1, d1 = transcode_mxfp4_to_nvfp4(w1_w_raw, w1_s_raw)
                nv_w3, nv_s3, s2_3, d3 = transcode_mxfp4_to_nvfp4(w3_w_raw, w3_s_raw)

                # w2: full [5120, 1152] & [5120, 72] -> split dim 1 (cols [0:576] / [576:1152], scales [0:36] / [36:72])
                c_lo, c_hi = rank * 576, (rank + 1) * 576
                sc_lo, sc_hi = rank * 36, (rank + 1) * 36
                w2_w_raw = hot_data[f"e{eid}_w2_weight"][:, c_lo:c_hi]
                w2_s_raw = hot_data[f"e{eid}_w2_scale"][:, sc_lo:sc_hi]
                nv_w2, nv_s2, s2_2, d2 = transcode_mxfp4_to_nvfp4(w2_w_raw, w2_s_raw)

                for diag in (d1, d2, d3):
                    nvfp4_max_underflows = max(nvfp4_max_underflows, diag["underflows"])
                    nvfp4_max_spread = max(nvfp4_max_spread, diag["spread"])

                # Verify real-tensor cosine similarity on first hot expert per layer/rank
                if verify_nvfp4_sample and idx_i == 0 and rank == 0:
                    ref = dequant_mxfp4_reference(w1_w_raw[:128], w1_s_raw[:128]).reshape(-1).astype(np.float64)
                    got = reference_dequant_nvfp4(nv_w1[:128], nv_s1[:128], float(s2_1)).reshape(-1).astype(np.float64)
                    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-18))
                    nvfp4_cos_min = min(nvfp4_cos_min, cos)
                    if cos < 0.999999:
                        raise AssertionError(f"NVFP4 transcode fidelity failed L{layer_idx} e{eid}: cos={cos}")

                w13_w_list.append(np.concatenate([nv_w1, nv_w3], axis=0))
                w13_s_list.append(np.concatenate([nv_s1, nv_s3], axis=0))
                w13_s2_list.append(np.array([s2_1, s2_3], dtype=np.float32))
                w2_w_list.append(nv_w2)
                w2_s_list.append(nv_s2)
                w2_s2_list.append(np.float32(s2_2))

            w13_w = np.ascontiguousarray(np.stack(w13_w_list, axis=0), dtype=np.uint8)
            w13_s = np.ascontiguousarray(np.stack(w13_s_list, axis=0), dtype=np.uint8)
            w13_s2 = np.ascontiguousarray(np.stack(w13_s2_list, axis=0), dtype=np.float32)
            w2_w = np.ascontiguousarray(np.stack(w2_w_list, axis=0), dtype=np.uint8)
            w2_s = np.ascontiguousarray(np.stack(w2_s_list, axis=0), dtype=np.uint8)
            w2_s2 = np.ascontiguousarray(np.array(w2_s2_list, dtype=np.float32))

            out_tensors.extend(
                [
                    (f"{expert_prefix}nvfp4_w13_weight", "U8", list(w13_w.shape), w13_w.tobytes()),
                    (f"{expert_prefix}nvfp4_w13_scale", "U8", list(w13_s.shape), w13_s.tobytes()),
                    (f"{expert_prefix}nvfp4_w13_scale_2", "F32", list(w13_s2.shape), w13_s2.tobytes()),
                    (f"{expert_prefix}nvfp4_w2_weight", "U8", list(w2_w.shape), w2_w.tobytes()),
                    (f"{expert_prefix}nvfp4_w2_scale", "U8", list(w2_s.shape), w2_s.tobytes()),
                    (f"{expert_prefix}nvfp4_w2_scale_2", "F32", list(w2_s2.shape), w2_s2.tobytes()),
                ]
            )

        # 3. Bank 1 (TIER_MUL1_3B: direct slice from Stage A) & Bank 2 (TIER_MUL1_2B: GPU Viterbi)
        np_dt_map = {"I16": np.int16, "F16": np.float16, "I32": np.int32}
        for proj in ("w1", "w3", "w2"):
            for field in ("trellis", "suh", "svh", "mul1"):
                key_a = f"{expert_prefix}{proj}.{field}"
                dt, sh, raw = sa_tensors[key_a]
                arr = np.frombuffer(raw, dtype=np_dt_map[dt]).reshape(sh)

                if e1 > 0:
                    warm_arr = np.ascontiguousarray(arr[warm_eids])
                    out_tensors.append((key_a, dt, list(warm_arr.shape), warm_arr.tobytes()))

                if e2 > 0:
                    cold_arr = np.ascontiguousarray(arr[cold_eids])
                    key_b = f"{expert_prefix}m2_{proj}.{field}"
                    if field == "trellis":
                        q2_arr = quantizer.quantize_trellis_3b_to_2b(cold_arr)
                        out_tensors.append((key_b, "I16", list(q2_arr.shape), q2_arr.tobytes()))
                    else:
                        # Preserve Stage-A's LDLQ-calibrated suh, svh, and mul1 bit-for-bit!
                        out_tensors.append((key_b, dt, list(cold_arr.shape), cold_arr.tobytes()))

        out_path = stage_b_rank_dirs[rank] / shard_name
        rec = write_aligned_safetensors(
            out_path,
            out_tensors,
            metadata={
                "format": "pt",
                "surgical_version": "v3-dsv41-stage-b",
                "surgical_tp_rank": str(rank),
                "surgical_tp_world": "2",
                "surgical_odirect_align": str(ALIGN_BYTES),
                "surgical_presharded": "true",
                "surgical_stage_b_counts": f"{e0},{e1},{e2}",
                "surgical_viterbi_state_bits": str(quantizer.state_bits),
            },
        )
        rank_recs[str(rank)] = {
            "file_size_bytes": rec["file_size_bytes"],
            "num_tensors": len(out_tensors),
            "tensor_names": [t[0] for t in out_tensors],
        }

    elapsed = time.monotonic() - t0
    print(
        f"[stage-b] L{layer_idx:02d} (hot={e0}, warm={e1}, cold={e2}): "
        f"{rank_recs['0']['file_size_bytes']/1024**3:.3f} GiB/rank, "
        f"nvfp4_cos_min={nvfp4_cos_min:.7f}, spread={nvfp4_max_spread}, underflows={nvfp4_max_underflows} "
        f"in {elapsed:.1f}s",
        flush=True,
    )
    return {
        "layer": layer_idx,
        "output_file": shard_name,
        "counts": {"nvfp4_hot": e0, "mul1_3b_warm": e1, "mul1_2b_cold": e2},
        "nvfp4_cos_min": nvfp4_cos_min,
        "nvfp4_max_spread": nvfp4_max_spread,
        "nvfp4_max_underflows": nvfp4_max_underflows,
        "rank0_bytes": rank_recs["0"]["file_size_bytes"],
        "rank1_bytes": rank_recs["1"]["file_size_bytes"],
        "tensor_names": rank_recs["0"]["tensor_names"],
        "elapsed_s": round(elapsed, 2),
    }


def link_or_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_stage_b_tp2(
    plan_path: pathlib.Path,
    headers_manifest_path: pathlib.Path,
    stage_a_rank0: pathlib.Path,
    stage_a_rank1: pathlib.Path,
    stage_b_rank0: pathlib.Path,
    stage_b_rank1: pathlib.Path,
    hot_cache_dir: pathlib.Path,
    *,
    hf_endpoint: str = DEFAULT_HF_ENDPOINT,
    http_workers: int = 8,
    viterbi_state_bits: int = 14,
    viterbi_warmup: int = 16,
    viterbi_blocks: int = 96,
    layers_subset: list[int] | None = None,
) -> dict[str, Any]:
    t_all = time.monotonic()
    plan = json.loads(plan_path.read_text())
    tier_map: dict[str, list[int]] = plan["expert_tier_map"]
    headers_manifest = json.loads(headers_manifest_path.read_text())

    stage_b_rank0.mkdir(parents=True, exist_ok=True)
    stage_b_rank1.mkdir(parents=True, exist_ok=True)
    sa_dirs = {0: stage_a_rank0, 1: stage_a_rank1}
    sb_dirs = {0: stage_b_rank0, 1: stage_b_rank1}

    target_layers = layers_subset if layers_subset is not None else list(range(40))

    # Phase 1 + Phase 2 PIPELINED:
    # Background network thread fetches targeted HTTP Range MXFP4 hot experts (24.1 GB) while
    # GB10 GPU concurrently runs clean-room Viterbi 2.0b MUL1 quantization & shard assembly!
    quantizer = GpuViterbi2bQuantizer(
        state_bits=viterbi_state_bits, warmup_steps=viterbi_warmup, num_blocks=viterbi_blocks
    )
    t_fetch0 = time.monotonic()
    fetch_recs: list[dict[str, Any]] = []
    layer_recs: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as fetch_ex:
        fetch_futs: dict[int, concurrent.futures.Future[tuple[pathlib.Path, dict[str, Any]]]] = {}
        for l in target_layers:
            hot_eids = [e for e, t in enumerate(tier_map[str(l)]) if t == TIER_NVFP4]
            fetch_futs[l] = fetch_ex.submit(
                fetch_layer_hot_mxfp4,
                l,
                hot_eids,
                headers_manifest,
                hot_cache_dir,
                hf_endpoint=hf_endpoint,
                http_workers=max(4, http_workers // 2),
            )

        for l in target_layers:
            npz_p, frec = fetch_futs[l].result()
            fetch_recs.append(frec)
            lrec = build_stage_b_layer_shards(
                l, tier_map[str(l)], sa_dirs, sb_dirs, npz_p, quantizer
            )
            layer_recs.append(lrec)

    fetch_elapsed = time.monotonic() - t_fetch0
    total_fetched_bytes = sum(int(r["bytes_fetched"]) for r in fetch_recs)
    print(
        f"[stage-b] Pipelined fetch + GPU Viterbi + splice complete: {total_fetched_bytes / 1024**3:.2f} GiB fetched "
        f"in {fetch_elapsed:.1f}s total wall",
        flush=True,
    )

    # Phase 3: Reuse non-expert Stage-A shards (01, 02, 43, 44, 45, 46, engram_proj) & Engram dir
    static_shards = [
        "model-00001-of-00046.safetensors",
        "model-00002-of-00046.safetensors",
        "model-00043-of-00046.safetensors",
        "model-00044-of-00046.safetensors",
        "model-00045-of-00046.safetensors",
        "model-00046-of-00046.safetensors",
        "engram_proj.safetensors",
    ]
    rank_totals: dict[str, Any] = {}
    for rank in (0, 1):
        sdir = sa_dirs[rank]
        ddir = sb_dirs[rank]
        for fname in static_shards:
            src = sdir / fname
            if src.exists():
                link_or_copy(src, ddir / fname)
        for fname in ("LICENSE", "tokenizer.json", "tokenizer_config.json"):
            src = sdir / fname
            if src.exists():
                shutil.copy2(src, ddir / fname)
        enc_src = sdir / "encoding"
        if enc_src.exists():
            shutil.copytree(enc_src, ddir / "encoding", dirs_exist_ok=True)
        # Hardlink 94.42 GiB Engram files into a real engram/ dir -> 0 duplicate NVMe bytes & Docker-mount safe!
        engram_src = sdir / "engram"
        engram_dst = ddir / "engram"
        if engram_src.exists():
            if engram_dst.is_symlink():
                engram_dst.unlink()
            engram_dst.mkdir(parents=True, exist_ok=True)
            for ef in sorted(engram_src.iterdir()):
                if ef.is_file():
                    link_or_copy(ef, engram_dst / ef.name)

        # Write Stage-B config.json with populated per-layer expert_tier_map!
        cfg = json.loads((sdir / "config.json").read_text())
        qcfg = cfg.setdefault("quantization_config", {})
        qcfg["expert_tier_map"] = tier_map
        cfg["surgical_metadata"] = {
            "version": "v3-dsv41-stage-b",
            "tp_rank": rank,
            "tp_world": 2,
            "presharded": True,
            "odirect_align_bytes": ALIGN_BYTES,
            "viterbi_state_bits": viterbi_state_bits,
            "stage_b_counts_total": plan["counts_total"],
            "stage_b_counts_avg_per_layer": plan["counts_avg_per_layer"],
            "aggregate_router_mass": plan["aggregate_router_mass"],
            "per_domain_router_mass": plan["per_domain_router_mass"],
            "spine_source": f"{UPSTREAM_1214_REPO}@{UPSTREAM_1214_REV}",
            "hot_experts_source": f"{UPSTREAM_1214_REPO}@{UPSTREAM_1214_REV} (bit-exact MXFP4->NVFP4 transcode)",
            "warm_experts_source": "diffbot 3.0b MUL1 (LDLQ)",
            "cold_experts_source": f"Clean-room Apache-2.0 GPU Viterbi 2.0b MUL1 (state_bits={viterbi_state_bits}, Stage-A LDLQ suh/svh preserved)",
            "dspark_source": f"{UPSTREAM_1214_REPO} (lossless MXFP4/MXFP8, shards 44..46)",
            "engram_source": f"{UPSTREAM_1214_REPO} (lossless FP8+UE8M0 NVMe symlinked from Stage A)",
        }
        (ddir / "config.json").write_text(json.dumps(cfg, indent=2))

        # Build model.safetensors.index.json & exact byte accounting (Target vs DSpark)
        weight_map: dict[str, str] = {}
        total_all_bytes = 0
        target_only_bytes = 0
        dspark_only_bytes = 0
        for sp in sorted(ddir.glob("*.safetensors")):
            sz = sp.stat().st_size
            total_all_bytes += sz
            if sp.name in ("model-00044-of-00046.safetensors", "model-00045-of-00046.safetensors", "model-00046-of-00046.safetensors"):
                dspark_only_bytes += sz
            else:
                target_only_bytes += sz
            _, hdr = read_safetensors_header(sp)
            for tn in hdr:
                if tn != "__metadata__":
                    weight_map[tn] = sp.name
        (ddir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_all_bytes}, "weight_map": weight_map}, indent=2)
        )
        rank_totals[str(rank)] = {
            "num_shards": len(list(ddir.glob("*.safetensors"))),
            "num_tensors": len(weight_map),
            "target_only_bytes": target_only_bytes,
            "target_only_gib": round(target_only_bytes / (1024**3), 4),
            "dspark_only_bytes": dspark_only_bytes,
            "dspark_only_gib": round(dspark_only_bytes / (1024**3), 4),
            "total_safetensors_bytes": total_all_bytes,
            "total_safetensors_gib": round(total_all_bytes / (1024**3), 4),
        }

    return {
        "schema_version": "surgical-v3-stage-b-build-v1",
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "fetch_elapsed_s": round(fetch_elapsed, 2),
        "hot_mxfp4_bytes_fetched": total_fetched_bytes,
        "viterbi_state_bits": viterbi_state_bits,
        "nvfp4_cos_min_across_layers": min(r["nvfp4_cos_min"] for r in layer_recs),
        "nvfp4_max_spread_across_layers": max(r["nvfp4_max_spread"] for r in layer_recs),
        "nvfp4_max_underflows_across_layers": max(r["nvfp4_max_underflows"] for r in layer_recs),
        "rank_totals": rank_totals,
        "layers_summary": [
            {
                "layer": r["layer"],
                "counts": r["counts"],
                "rank0_bytes": r["rank0_bytes"],
                "nvfp4_cos_min": r["nvfp4_cos_min"],
                "elapsed_s": r["elapsed_s"],
            }
            for r in layer_recs
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Surgical V3-DSV41 Stage-B Water-Fill Foundry Builder")
    ap.add_argument("--plan", type=pathlib.Path, required=True)
    ap.add_argument("--headers-manifest", type=pathlib.Path, required=True)
    ap.add_argument("--stage-a-rank0", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-stage-a-rank0"))
    ap.add_argument("--stage-a-rank1", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-stage-a-rank1"))
    ap.add_argument("--stage-b-rank0", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-stage-b-rank0"))
    ap.add_argument("--stage-b-rank1", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-stage-b-rank1"))
    ap.add_argument("--hot-cache-dir", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-raw/hot_mxfp4_cache"))
    ap.add_argument("--hf-endpoint", default=DEFAULT_HF_ENDPOINT)
    ap.add_argument("--http-workers", type=int, default=8)
    ap.add_argument("--viterbi-state-bits", type=int, default=10, choices=[8, 10, 14])
    ap.add_argument("--viterbi-warmup", type=int, default=8)
    ap.add_argument("--viterbi-blocks", type=int, default=0)
    ap.add_argument("--receipt", type=pathlib.Path, default=None)
    args = ap.parse_args()

    rec = build_stage_b_tp2(
        plan_path=args.plan,
        headers_manifest_path=args.headers_manifest,
        stage_a_rank0=args.stage_a_rank0,
        stage_a_rank1=args.stage_a_rank1,
        stage_b_rank0=args.stage_b_rank0,
        stage_b_rank1=args.stage_b_rank1,
        hot_cache_dir=args.hot_cache_dir,
        hf_endpoint=args.hf_endpoint,
        http_workers=args.http_workers,
        viterbi_state_bits=args.viterbi_state_bits,
        viterbi_warmup=args.viterbi_warmup,
        viterbi_blocks=args.viterbi_blocks,
    )
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(rec, indent=2))
    print(
        f"[stage-b] COMPLETE in {rec['elapsed_s']}s: "
        f"Rank0 Target={rec['rank_totals']['0']['target_only_gib']} GiB (+{rec['rank_totals']['0']['dspark_only_gib']} GiB DSpark), "
        f"nvfp4_cos_min={rec['nvfp4_cos_min_across_layers']:.7f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
