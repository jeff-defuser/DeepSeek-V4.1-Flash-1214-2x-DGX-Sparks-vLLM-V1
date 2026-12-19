"""
Surgical V3-DSV41 — Clean-Room Apache-2.0 Mixed-Tier MoE Quantization & SM121a Dispatcher
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Supports per-expert 3-tier dispatch within every MoE layer:
  - TIER_NVFP4   = 0 : Lossless E2M1 + 1x16 E4M3 + FP32 scale_2 (W4A16 decode / INT8 MMA prefill)
  - TIER_MUL1_3B = 1 : Calibrated EXL3 K=3 MUL1 trellis + fp16 suh/svh (W3A16 decode / INT8 MMA prefill)
  - TIER_MUL1_2B = 2 : Calibrated EXL3 K=2 MUL1 trellis + fp16 suh/svh (W2A16 decode / INT8 MMA prefill)

Integrates cleanly with upstream vLLM 0.35+ (`DeepseekV4FP8Config` + `FusedMoEMethodBase`)
so non-routed backbone linears stay 100% lossless MXFP8 and DSpark MTP experts stay 100%
lossless MXFP4 while backbone routed experts dispatch to our AOT sm_121a CUDA kernels.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import re
import subprocess
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - CPU-only environments without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
KERNELS_DIR = PROJECT_ROOT / "kernels"
DEFAULT_SO_PATH = KERNELS_DIR / "libsurgical_moe_sm121.so"

TIER_NVFP4: int = 0
TIER_MUL1_3B: int = 1
TIER_MUL1_2B: int = 2
VALID_TIERS = (TIER_NVFP4, TIER_MUL1_3B, TIER_MUL1_2B)

HYBRID_MAX_M: int = 24
HYBRID_MAX_TOP_K: int = 12
DEFAULT_SWIGLU_LIMIT: float = 10.0
DEFAULT_PREFILL_CHUNK_M: int = int(os.environ.get("SURGICAL_PREFILL_CHUNK_M", "512"))

_EXPERTS_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.ffn\.experts$")


# =============================================================================
# 0. Zero-Overhead [num_layers, num_experts] GPU Expert Routing Profiler (M5)
# =============================================================================

class _RoutingStatsRecorder:
    """CUDA-Graph-safe [num_layers, num_experts] expert hit + router-weight-mass accumulator.

    Completely inert (0 kernels, 0 memory) unless SURGICAL_ROUTING_CAPTURE_DIR is set.
    """

    def __init__(self) -> None:
        self.capture_dir: pathlib.Path | None = None
        self.hits: Any = None       # [L, E] float64 on CUDA (exact integer counts up to 2^53)
        self.mass: Any = None       # [L, E] float64 on CUDA (exact sum of topk_weights)
        self.num_layers: int = 40
        self.num_experts: int = 384
        self.tp_rank: int = 0
        self._initialized: bool = False
        self._last_cmd_token: str = ""

    def is_enabled(self) -> bool:
        return bool(os.environ.get("SURGICAL_ROUTING_CAPTURE_DIR"))

    def ensure_init(self, device: Any, num_layers: int = 40, num_experts: int = 384) -> bool:
        raw_dir = os.environ.get("SURGICAL_ROUTING_CAPTURE_DIR")
        if not raw_dir or torch is None:
            return False
        if self._initialized and self.hits is not None:
            return True
        self.capture_dir = pathlib.Path(raw_dir)
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        try:
            from vllm.distributed import get_tensor_model_parallel_rank

            self.tp_rank = int(get_tensor_model_parallel_rank())
        except (ImportError, AssertionError, RuntimeError):
            self.tp_rank = 0
        self.hits = torch.zeros((self.num_layers, self.num_experts), dtype=torch.float64, device=device)
        self.mass = torch.zeros((self.num_layers, self.num_experts), dtype=torch.float64, device=device)
        self._initialized = True
        print(
            f"[SurgicalV3] Routing profiler ACTIVE on rank={self.tp_rank} "
            f"(shape=[{self.num_layers}, {self.num_experts}], dir={self.capture_dir})",
            flush=True,
        )
        return True

    def record(self, layer_idx: int, topk_ids: Any, topk_weights: Any) -> None:
        """CUDA-Graph-capturable in-place accumulation (0 host syncs, 0 allocations of buffers)."""
        if not self.is_enabled() or layer_idx < 0:
            return
        if not self._initialized:
            if not self.ensure_init(topk_ids.device, num_layers=max(40, layer_idx + 1)):
                return
        if layer_idx >= self.num_layers:
            return
        flat_ids = topk_ids.reshape(-1)
        flat_wts = topk_weights.reshape(-1).to(torch.float64)
        valid = (flat_ids >= 0) & (flat_ids < self.num_experts)
        safe_ids = torch.where(valid, flat_ids, torch.zeros_like(flat_ids)).to(torch.int64)
        valid_f = valid.to(torch.float64)
        self.hits[layer_idx].index_add_(0, safe_ids, valid_f)
        self.mass[layer_idx].index_add_(0, safe_ids, flat_wts * valid_f)

    def poll_control_file(self) -> None:
        """Called outside CUDA-Graph capture (in pre-Layer-0 eager break) to reset or dump domains."""
        if not self._initialized or self.capture_dir is None or self.hits is None:
            return
        cmd_path = self.capture_dir / "cmd.txt"
        if not cmd_path.exists():
            return
        try:
            raw = cmd_path.read_text().strip()
        except OSError:
            return
        if not raw or raw == self._last_cmd_token:
            return
        self._last_cmd_token = raw
        # Format: "<seq>:<action>[:<domain_name>]" e.g. "1:reset" or "2:dump:coding"
        parts = raw.split(":")
        if len(parts) < 2:
            return
        seq, action = parts[0], parts[1]
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        if action == "reset":
            self.hits.zero_()
            self.mass.zero_()
            ack_path = self.capture_dir / f"ack_{seq}_rank{self.tp_rank}.json"
            ack_path.write_text(f'{{"seq":"{seq}","action":"reset","rank":{self.tp_rank}}}\n')
        elif action == "dump":
            domain = parts[2] if len(parts) >= 3 else "all"
            hits_np = self.hits.detach().cpu().numpy().astype(np.int64)
            mass_np = self.mass.detach().cpu().numpy().astype(np.float64)
            if self.tp_rank == 0 or os.environ.get("SURGICAL_ROUTING_DUMP_ALL_RANKS") == "1":
                out_npz = self.capture_dir / f"domain_{domain}_rank{self.tp_rank}.npz"
                np.savez(out_npz, hits=hits_np, mass=mass_np)
            self.hits.zero_()
            self.mass.zero_()
            ack_path = self.capture_dir / f"ack_{seq}_rank{self.tp_rank}.json"
            total_hits = int(hits_np.sum())
            total_mass = float(mass_np.sum())
            ack_path.write_text(
                f'{{"seq":"{seq}","action":"dump","domain":"{domain}","rank":{self.tp_rank},'
                f'"total_hits":{total_hits},"total_mass":{total_mass:.4f}}}\n'
            )
            print(
                f"[SurgicalV3] Routing dump domain={domain} rank={self.tp_rank}: "
                f"total_hits={total_hits:,} ({total_hits // max(1, self.num_layers * 6):,} tok-equiv), "
                f"total_mass={total_mass:.2f}",
                flush=True,
            )


_ROUTING_RECORDER = _RoutingStatsRecorder()


def get_routing_recorder() -> _RoutingStatsRecorder:
    return _ROUTING_RECORDER


# =============================================================================
# 1. Per-Expert Tier Table Builder
# =============================================================================

def build_tier_table(
    num_experts: int,
    expert_tiers: list[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Construct compact (tier_id[E] uint8, tier_slot[E] int32, (e0, e1, e2)) routing table.

    When `expert_tiers` is None, defaults to Stage-A (all experts TIER_MUL1_3B).
    """
    if expert_tiers is None:
        tiers = np.full((num_experts,), TIER_MUL1_3B, dtype=np.uint8)
    else:
        tiers = np.asarray(expert_tiers, dtype=np.uint8).reshape(-1)
        if tiers.shape[0] != num_experts:
            raise ValueError(f"expert_tiers len {tiers.shape[0]} != num_experts {num_experts}")

    slots = np.empty((num_experts,), dtype=np.int32)
    counts = [0, 0, 0]
    for e in range(num_experts):
        t = int(tiers[e])
        if t not in VALID_TIERS:
            raise ValueError(f"Invalid tier {t} at expert {e}; expected one of {VALID_TIERS}")
        slots[e] = counts[t]
        counts[t] += 1
    return tiers, slots, (counts[0], counts[1], counts[2])


# =============================================================================
# 2. AOT sm_121a Shared Library Build & ctypes Bindings
# =============================================================================

_MOE_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def build_or_load_moe_lib(
    so_path: str | pathlib.Path | None = None,
    *,
    arch: str = "sm_121a",
    force_rebuild: bool = False,
) -> ctypes.CDLL:
    """Compile kernels/moe_{hybrid,prefill}_sm121.cu AOT for sm_121a if needed and bind ctypes."""
    so_p = pathlib.Path(so_path) if so_path is not None else DEFAULT_SO_PATH
    key = str(so_p.resolve())
    if not force_rebuild and key in _MOE_LIB_CACHE and so_p.exists():
        return _MOE_LIB_CACHE[key]

    srcs = [
        KERNELS_DIR / "ptx_sm121_common.cuh",
        KERNELS_DIR / "moe_hybrid_sm121.cu",
        KERNELS_DIR / "moe_prefill_sm121.cu",
        KERNELS_DIR / "cx7_prefill_ar_sm121.cu",
    ]
    need_build = force_rebuild or not so_p.exists()
    if not need_build and all(s.exists() for s in srcs):
        so_mtime = so_p.stat().st_mtime
        need_build = any(s.stat().st_mtime > so_mtime for s in srcs)

    if need_build:
        for s in srcs:
            if not s.exists():
                raise FileNotFoundError(f"Missing CUDA source {s} and prebuilt {so_p}")
        so_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_so = so_p.with_suffix(f".so.tmp.{os.getpid()}")
        cmd = [
            "nvcc",
            "-O3",
            "--std=c++17",
            f"-gencode=arch=compute_{arch.removeprefix('sm_')},code={arch}",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            "-Xptxas",
            "-v",
            "-I",
            str(KERNELS_DIR),
            str(KERNELS_DIR / "moe_hybrid_sm121.cu"),
            str(KERNELS_DIR / "moe_prefill_sm121.cu"),
            str(KERNELS_DIR / "cx7_prefill_ar_sm121.cu"),
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        tmp_so.replace(so_p)

    lib = ctypes.CDLL(str(so_p))

    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float

    lib.surgical_moe_hybrid_forward_sm121.argtypes = [
        c_vp, c_vp, c_vp, c_vp,                 # x, topk_ids, topk_weights, out
        c_i32, c_i32, c_i32, c_i32, c_i32,      # M, K, N, top_k, num_experts
        c_f32, c_f32,                           # swiglu_limit, routed_scaling_factor
        c_vp, c_vp,                             # tier_id, tier_slot
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,     # Bank 0: NVFP4 (6 ptrs)
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,  # Bank 1: MUL1 3b (9 ptrs)
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,  # Bank 2: MUL1 2b (9 ptrs)
        c_vp, c_vp, c_vp,                       # ws_meta, ws_inter, ws_expert_out
        c_vp,                                   # cudaStream_t
    ]
    lib.surgical_moe_hybrid_forward_sm121.restype = ctypes.c_int

    lib.surgical_moe_prefill_chunk_sm121.argtypes = [
        c_vp, c_vp, c_vp, c_vp,                 # x, topk_ids, topk_weights, out
        c_i32, c_i32, c_i32, c_i32, c_i32,      # M, K, N, top_k, num_experts
        c_f32, c_f32,                           # swiglu_limit, routed_scaling_factor
        c_vp, c_vp,                             # tier_id, tier_slot
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,     # Bank 0: NVFP4 (6 ptrs)
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,  # Bank 1: MUL1 3b (9 ptrs)
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,  # Bank 2: MUL1 2b (9 ptrs)
        c_vp, c_vp, c_vp, c_vp, c_vp,           # ws_meta, ws_act_i8, ws_act_scale, ws_y_a, ws_y_b
        c_vp,                                   # cudaStream_t
    ]
    lib.surgical_moe_prefill_chunk_sm121.restype = ctypes.c_int

    _MOE_LIB_CACHE[key] = lib
    return lib


# =============================================================================
# 3. Reusable Preallocated CUDA-Graph-Safe Scratch Manager
# =============================================================================

@dataclass
class HybridWeightPointers:
    num_experts: int
    tier_id: Any       # uint8 CUDA tensor [E]
    tier_slot: Any     # int32 CUDA tensor [E]
    # Bank 0: NVFP4
    nv_w13_w: Any = None
    nv_w13_s: Any = None
    nv_w13_s2: Any = None
    nv_w2_w: Any = None
    nv_w2_s: Any = None
    nv_w2_s2: Any = None
    # Bank 1: MUL1 3b
    m3_w1_t: Any = None
    m3_w1_suh: Any = None
    m3_w1_svh: Any = None
    m3_w3_t: Any = None
    m3_w3_suh: Any = None
    m3_w3_svh: Any = None
    m3_w2_t: Any = None
    m3_w2_suh: Any = None
    m3_w2_svh: Any = None
    # Bank 2: MUL1 2b
    m2_w1_t: Any = None
    m2_w1_suh: Any = None
    m2_w1_svh: Any = None
    m2_w3_t: Any = None
    m2_w3_suh: Any = None
    m2_w3_svh: Any = None
    m2_w2_t: Any = None
    m2_w2_suh: Any = None
    m2_w2_svh: Any = None


def _dptr(t: Any) -> int:
    if t is None or (hasattr(t, "numel") and t.numel() == 0):
        return 0
    return int(t.data_ptr())


class _ScratchPool:
    """Per-device reusable workspace buffers (0 runtime malloc inside CUDA-Graph capture,
    and single grow-on-demand prefill buffer across all prompt lengths M to prevent UMA leaks)."""

    def __init__(self) -> None:
        self._hybrid: dict[tuple[int, int, int], tuple[Any, Any, Any]] = {}
        self._prefill: dict[tuple[int, int, int, int], tuple[int, tuple[Any, Any, Any, Any, Any]]] = {}

    def get_hybrid(self, device: Any, K: int, N: int) -> tuple[Any, Any, Any]:
        dev_idx = int(device.index or 0)
        key = (dev_idx, K, N)
        bufs = self._hybrid.get(key)
        if bufs is None:
            max_p = HYBRID_MAX_M * HYBRID_MAX_TOP_K
            ws_meta = torch.empty((2560,), dtype=torch.int32, device=device)
            ws_inter = torch.empty((5 * max_p, N), dtype=torch.uint16, device=device)
            ws_eout = torch.empty((3 * max_p, K), dtype=torch.uint16, device=device)
            bufs = (ws_meta, ws_inter, ws_eout)
            self._hybrid[key] = bufs
        return bufs

    def get_prefill(
        self, device: Any, max_p: int, K: int, N: int, num_experts: int
    ) -> tuple[Any, Any, Any, Any, Any]:
        dev_idx = int(device.index or 0)
        key = (dev_idx, K, N, num_experts)
        entry = self._prefill.get(key)
        if entry is not None and entry[0] >= max_p:
            return entry[1]
        # Release previous smaller buffer before allocating larger capacity (zero UMA leak!)
        if entry is not None:
            del self._prefill[key]
            del entry
        cap_p = max(max_p, DEFAULT_PREFILL_CHUNK_M * 6)
        max_tiles = num_experts + ((cap_p + 31) // 32)
        ws_meta = torch.empty((16 + 6 * max_tiles + 4 * cap_p,), dtype=torch.int32, device=device)
        ws_act_i8 = torch.empty((cap_p * max(K, N),), dtype=torch.int8, device=device)
        ws_act_scale = torch.empty((cap_p * (max(K, N) // 32),), dtype=torch.float32, device=device)
        ws_y_a = torch.empty((cap_p * max(K, N),), dtype=torch.float16, device=device)
        ws_y_b = torch.empty((cap_p * N,), dtype=torch.float16, device=device)
        bufs = (ws_meta, ws_act_i8, ws_act_scale, ws_y_a, ws_y_b)
        self._prefill[key] = (cap_p, bufs)
        return bufs


_SCRATCH_POOL = _ScratchPool()


def _weight_ptr_args(w: HybridWeightPointers) -> list[int]:
    return [
        _dptr(w.tier_id), _dptr(w.tier_slot),
        _dptr(w.nv_w13_w), _dptr(w.nv_w13_s), _dptr(w.nv_w13_s2),
        _dptr(w.nv_w2_w), _dptr(w.nv_w2_s), _dptr(w.nv_w2_s2),
        _dptr(w.m3_w1_t), _dptr(w.m3_w1_suh), _dptr(w.m3_w1_svh),
        _dptr(w.m3_w3_t), _dptr(w.m3_w3_suh), _dptr(w.m3_w3_svh),
        _dptr(w.m3_w2_t), _dptr(w.m3_w2_suh), _dptr(w.m3_w2_svh),
        _dptr(w.m2_w1_t), _dptr(w.m2_w1_suh), _dptr(w.m2_w1_svh),
        _dptr(w.m2_w3_t), _dptr(w.m2_w3_suh), _dptr(w.m2_w3_svh),
        _dptr(w.m2_w2_t), _dptr(w.m2_w2_suh), _dptr(w.m2_w2_svh),
    ]


def surgical_moe_forward(
    x: Any,
    topk_ids: Any,
    topk_weights: Any,
    weights: HybridWeightPointers,
    *,
    K: int,
    N: int,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    routed_scaling_factor: float = 1.0,
    out: Any | None = None,
    force_path: str | None = None,
    prefill_chunk_m: int = DEFAULT_PREFILL_CHUNK_M,
    so_path: str | pathlib.Path | None = None,
) -> Any:
    """Dispatch mixed-tier MoE forward to sm_121a hybrid (M<=24) or prefill (M>24) CUDA kernel."""
    if torch is None:
        raise RuntimeError("PyTorch with CUDA is required for surgical_moe_forward")

    assert x.is_cuda and x.dtype == torch.bfloat16, f"Expected CUDA BF16 x, got {x.device}/{x.dtype}"
    M = int(x.shape[0])
    assert int(x.shape[1]) == K
    ids_i32 = topk_ids.to(torch.int32).contiguous() if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous() else topk_ids
    wts_f32 = topk_weights.to(torch.float32).contiguous() if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous() else topk_weights
    top_k = int(ids_i32.shape[1])
    assert 1 <= top_k <= HYBRID_MAX_TOP_K, f"top_k={top_k} outside dynamic range 1..{HYBRID_MAX_TOP_K}"

    if out is None:
        out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out

    lib = build_or_load_moe_lib(so_path=so_path)
    stream_ptr = int(torch.cuda.current_stream(x.device).cuda_stream)
    w_ptrs = _weight_ptr_args(weights)

    use_hybrid = (force_path == "hybrid") or (force_path is None and M <= HYBRID_MAX_M)
    if use_hybrid:
        if M > HYBRID_MAX_M:
            raise ValueError(f"Hybrid decode path requires M <= {HYBRID_MAX_M}, got M={M}")
        ws_meta, ws_inter, ws_eout = _SCRATCH_POOL.get_hybrid(x.device, K, N)
        rc = lib.surgical_moe_hybrid_forward_sm121(
            _dptr(x), _dptr(ids_i32), _dptr(wts_f32), _dptr(out),
            M, K, N, top_k, weights.num_experts,
            float(swiglu_limit), float(routed_scaling_factor),
            *w_ptrs,
            _dptr(ws_meta), _dptr(ws_inter), _dptr(ws_eout),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"surgical_moe_hybrid_forward_sm121 failed with rc={rc}")
        return out

    # High-throughput prefill path (chunked to cap peak unified-RAM scratch!)
    chunk = max(64, int(prefill_chunk_m))
    max_p = min(M, chunk) * top_k
    ws_meta, ws_act_i8, ws_act_scale, ws_y_a, ws_y_b = _SCRATCH_POOL.get_prefill(
        x.device, max_p, K, N, weights.num_experts
    )
    for m0 in range(0, M, chunk):
        m1 = min(M, m0 + chunk)
        mc = m1 - m0
        rc = lib.surgical_moe_prefill_chunk_sm121(
            _dptr(x[m0:m1]), _dptr(ids_i32[m0:m1]), _dptr(wts_f32[m0:m1]), _dptr(out[m0:m1]),
            mc, K, N, top_k, weights.num_experts,
            float(swiglu_limit), float(routed_scaling_factor),
            *w_ptrs,
            _dptr(ws_meta), _dptr(ws_act_i8), _dptr(ws_act_scale), _dptr(ws_y_a), _dptr(ws_y_b),
            stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"surgical_moe_prefill_chunk_sm121 failed with rc={rc} at m0={m0}")
    return out


# =============================================================================
# 4. Exact FP32/FP64 Mathematical Reference (for Fidelity & Z3 Verification)
# =============================================================================

_E2M1_TABLE = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _mul1_tile_perm() -> np.ndarray:
    perm = np.zeros(256, dtype=np.int64)
    for t in range(32):
        for j in range(8):
            r = (t % 4) * 2 + (j & 1) + (8 if (j & 2) else 0)
            c = (t // 4) + (8 if (j & 4) else 0)
            perm[t * 8 + j] = r * 16 + c
    return perm


def _sylvester_norm_128() -> np.ndarray:
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


def reference_dequant_mul1(
    trellis_i16: np.ndarray,
    suh_f16: np.ndarray,
    svh_f16: np.ndarray,
    k_bits: int,
) -> np.ndarray:
    """Exact FP64 reference dequantization of one EXL3 MUL1 matrix -> [K_in, N_out] float32."""
    tk, tn, words_u16 = trellis_i16.shape
    assert words_u16 == 16 * k_bits
    flat = np.ascontiguousarray(trellis_i16).view(np.uint16).reshape(-1, words_u16)
    T = flat.shape[0]
    R = 256 * k_bits

    # Reconstruct MSB-first bit ring matching uint32 little-endian layout
    u32 = flat[:, 0::2].astype(np.uint32) | (flat[:, 1::2].astype(np.uint32) << 16)
    be_bytes = u32.astype(">u4").view(np.uint8).reshape(T, words_u16 * 2)
    bits = np.unpackbits(be_bytes, axis=1)

    ends = np.arange(1, 257, dtype=np.int64) * k_bits
    pos = (ends[:, None] - 16 + np.arange(16, dtype=np.int64)[None, :]) % R
    w_bits = (1 << np.arange(15, -1, -1, dtype=np.uint32))
    idx16 = (bits[:, pos].astype(np.uint32) * w_bits).sum(axis=-1).astype(np.uint64)

    # Exact MUL1 codebook: x = (idx * 0x83DCD12D) mod 2^32; byte sum -> fp16 affine
    x = (idx16 * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    bsum = (
        (x & 0xFF)
        + ((x >> 8) & 0xFF)
        + ((x >> 16) & 0xFF)
        + ((x >> 24) & 0xFF)
    ).astype(np.float64)
    k_inv = float(np.uint16(0x1EEE).view(np.float16))
    k_bias = float(np.uint16(0xC931).view(np.float16))
    vals = ((1024.0 + bsum) * k_inv + k_bias).astype(np.float16).astype(np.float64)

    tiles = np.empty_like(vals)
    tiles[:, _mul1_tile_perm()] = vals
    w = tiles.reshape(tk, tn, 16, 16).transpose(0, 2, 1, 3).reshape(tk * 16, tn * 16)

    H = _sylvester_norm_128()
    K_in, N_out = w.shape
    w = np.einsum("ij,bjn->bin", H, w.reshape(K_in // 128, 128, N_out)).reshape(K_in, N_out)
    w = np.einsum("kbi,ij->kbj", w.reshape(K_in, N_out // 128, 128), H).reshape(K_in, N_out)
    w = w * suh_f16.astype(np.float64)[:, None] * svh_f16.astype(np.float64)[None, :]
    return w.astype(np.float32)


def reference_dequant_nvfp4(
    w_packed_u8: np.ndarray,
    scale_e4m3_u8: np.ndarray,
    scale_2: float,
) -> np.ndarray:
    """Exact FP32 reference dequantization of one NVFP4 matrix [N, K/2] -> [N, K] float32."""
    N, half_K = w_packed_u8.shape
    K = half_K * 2
    lo = _E2M1_TABLE[w_packed_u8 & 0x0F]
    hi = _E2M1_TABLE[(w_packed_u8 >> 4) & 0x0F]
    vals = np.empty((N, K), dtype=np.float32)
    vals[:, 0::2] = lo
    vals[:, 1::2] = hi

    if torch is not None:
        s_f32 = torch.from_numpy(np.ascontiguousarray(scale_e4m3_u8)).view(torch.float8_e4m3fn).float().numpy()
    else:
        # Pure numpy E4M3fn decode fallback
        raw = scale_e4m3_u8.astype(np.uint32)
        sign = np.where((raw & 0x80) != 0, -1.0, 1.0)
        exp = (raw >> 3) & 0x0F
        mant = raw & 0x07
        s_f32 = np.where(
            exp == 0,
            sign * (mant.astype(np.float32) / 8.0) * (2.0 ** -6),
            sign * (1.0 + mant.astype(np.float32) / 8.0) * (2.0 ** (exp.astype(np.int32) - 7)),
        ).astype(np.float32)

    s_exp = np.repeat(s_f32, 16, axis=1)
    return (vals * s_exp * np.float32(scale_2)).astype(np.float32)


def reference_clamped_swiglu(gate: np.ndarray, up: np.ndarray, limit: float = DEFAULT_SWIGLU_LIMIT) -> np.ndarray:
    g = np.minimum(gate, limit) if limit > 0 else gate
    u = np.clip(up, -limit, limit) if limit > 0 else up
    sig = 1.0 / (1.0 + np.exp(-g.astype(np.float64)))
    return ((g.astype(np.float64) * sig) * u.astype(np.float64)).astype(np.float32)


# =============================================================================
# 5. Clean-Room Apache-2.0 vLLM QuantizationConfig & FusedMoEMethodBase
# =============================================================================

if nn is not None:
    class _Mul1ProjBank(nn.Module):
        """Parameter container whose named_parameters() match Stage-A/B safetensors exactly."""

        def __init__(self, num_e: int, k_in: int, n_out: int, k_bits: int) -> None:
            super().__init__()
            self.trellis = nn.Parameter(
                torch.empty((num_e, k_in // 16, n_out // 16, 16 * k_bits), dtype=torch.int16),
                requires_grad=False,
            )
            self.suh = nn.Parameter(torch.empty((num_e, k_in), dtype=torch.float16), requires_grad=False)
            self.svh = nn.Parameter(torch.empty((num_e, n_out), dtype=torch.float16), requires_grad=False)
            self.mul1 = nn.Parameter(
                torch.full((num_e,), -2082680531, dtype=torch.int32),  # 0x83DCD12D signed int32
                requires_grad=False,
            )


try:
    from vllm.model_executor.layers.fused_moe import (
        FusedMoEConfig,
        FusedMoEMethodBase,
        RoutedExperts,
    )
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

    _HAS_VLLM_QUANT = True
except ImportError:  # pragma: no cover - CPU-only environments without vLLM
    _HAS_VLLM_QUANT = False


if _HAS_VLLM_QUANT:
    class SurgicalHybridMoEMethod(FusedMoEMethodBase):
        """Clean-room Apache-2.0 FusedMoEMethodBase for mixed-tier NVFP4 + 3b/2b MUL1 experts."""

        def __init__(
            self,
            moe: FusedMoEConfig,
            layer_tiers: list[int] | None = None,
            swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
            layer_idx: int | None = None,
        ) -> None:
            super().__init__(moe)
            self.layer_tiers = layer_tiers
            self.swiglu_limit = float(swiglu_limit)
            self.layer_idx = -1 if layer_idx is None else int(layer_idx)
            self._capture_routing = _ROUTING_RECORDER.is_enabled()

        def create_weights(
            self,
            layer: RoutedExperts,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs: Any,
        ) -> None:
            tiers_np, slots_np, (e0, e1, e2) = build_tier_table(num_experts, self.layer_tiers)
            layer.register_buffer("tier_id", torch.from_numpy(tiers_np), persistent=False)
            layer.register_buffer("tier_slot", torch.from_numpy(slots_np), persistent=False)
            layer.surgical_K = int(hidden_size)
            layer.surgical_N = int(intermediate_size_per_partition)
            layer.surgical_num_experts = int(num_experts)
            layer.surgical_tier_counts = (e0, e1, e2)

            # Bank 0: TIER_NVFP4 (Stage-B hot lossless experts)
            if e0 > 0:
                layer.nvfp4_w13_weight = nn.Parameter(
                    torch.empty((e0, 2 * intermediate_size_per_partition, hidden_size // 2), dtype=torch.uint8),
                    requires_grad=False,
                )
                layer.nvfp4_w13_scale = nn.Parameter(
                    torch.empty((e0, 2 * intermediate_size_per_partition, hidden_size // 16), dtype=torch.uint8),
                    requires_grad=False,
                )
                layer.nvfp4_w13_scale_2 = nn.Parameter(
                    torch.ones((e0, 2), dtype=torch.float32),
                    requires_grad=False,
                )
                layer.nvfp4_w2_weight = nn.Parameter(
                    torch.empty((e0, hidden_size, intermediate_size_per_partition // 2), dtype=torch.uint8),
                    requires_grad=False,
                )
                layer.nvfp4_w2_scale = nn.Parameter(
                    torch.empty((e0, hidden_size, intermediate_size_per_partition // 16), dtype=torch.uint8),
                    requires_grad=False,
                )
                layer.nvfp4_w2_scale_2 = nn.Parameter(
                    torch.ones((e0,), dtype=torch.float32),
                    requires_grad=False,
                )

            # Bank 1: TIER_MUL1_3B (matches Stage-A safetensors names w1/w3/w2.{trellis,suh,svh,mul1})
            if e1 > 0:
                layer.w1 = _Mul1ProjBank(e1, hidden_size, intermediate_size_per_partition, 3)
                layer.w3 = _Mul1ProjBank(e1, hidden_size, intermediate_size_per_partition, 3)
                layer.w2 = _Mul1ProjBank(e1, intermediate_size_per_partition, hidden_size, 3)

            # Bank 2: TIER_MUL1_2B (Stage-B cold tail experts)
            if e2 > 0:
                layer.m2_w1 = _Mul1ProjBank(e2, hidden_size, intermediate_size_per_partition, 2)
                layer.m2_w3 = _Mul1ProjBank(e2, hidden_size, intermediate_size_per_partition, 2)
                layer.m2_w2 = _Mul1ProjBank(e2, intermediate_size_per_partition, hidden_size, 2)

        @property
        def topk_indices_dtype(self) -> torch.dtype:
            """Emit int32 topk_ids directly from FusedMoERouter (0 cast allocs under CUDA Graphs)."""
            return torch.int32

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            """Preallocate hybrid decode/verify scratchpool before CUDA-Graph capture."""
            device = layer.tier_id.device
            if device.type == "cuda":
                _SCRATCH_POOL.get_hybrid(device, layer.surgical_K, layer.surgical_N)
                if self._capture_routing:
                    _ROUTING_RECORDER.ensure_init(device, num_experts=layer.surgical_num_experts)

        def get_fused_moe_quant_config(self, layer: nn.Module) -> Any:
            return None

        def apply(
            self,
            layer: RoutedExperts,
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            shared_experts: Any | None = None,
            shared_experts_input: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # Directive M4-1: MoERunner already launches self._shared_experts
            # (2-arg forward(sx_in, order)), folds routed_scaling_factor into
            # topk_weights, sums shared_output + fused_output, and executes the
            # single fused TP=2 all_reduce. Return routed_out directly.
            _ = (shared_experts, shared_experts_input)
            if self._capture_routing and self.layer_idx >= 0:
                _ROUTING_RECORDER.record(self.layer_idx, topk_ids, topk_weights)
            w1 = getattr(layer, "w1", None)
            w3 = getattr(layer, "w3", None)
            w2 = getattr(layer, "w2", None)
            m2_w1 = getattr(layer, "m2_w1", None)
            m2_w3 = getattr(layer, "m2_w3", None)
            m2_w2 = getattr(layer, "m2_w2", None)

            wptrs = HybridWeightPointers(
                num_experts=layer.surgical_num_experts,
                tier_id=layer.tier_id,
                tier_slot=layer.tier_slot,
                nv_w13_w=getattr(layer, "nvfp4_w13_weight", None),
                nv_w13_s=getattr(layer, "nvfp4_w13_scale", None),
                nv_w13_s2=getattr(layer, "nvfp4_w13_scale_2", None),
                nv_w2_w=getattr(layer, "nvfp4_w2_weight", None),
                nv_w2_s=getattr(layer, "nvfp4_w2_scale", None),
                nv_w2_s2=getattr(layer, "nvfp4_w2_scale_2", None),
                m3_w1_t=w1.trellis if w1 is not None else None,
                m3_w1_suh=w1.suh if w1 is not None else None,
                m3_w1_svh=w1.svh if w1 is not None else None,
                m3_w3_t=w3.trellis if w3 is not None else None,
                m3_w3_suh=w3.suh if w3 is not None else None,
                m3_w3_svh=w3.svh if w3 is not None else None,
                m3_w2_t=w2.trellis if w2 is not None else None,
                m3_w2_suh=w2.suh if w2 is not None else None,
                m3_w2_svh=w2.svh if w2 is not None else None,
                m2_w1_t=m2_w1.trellis if m2_w1 is not None else None,
                m2_w1_suh=m2_w1.suh if m2_w1 is not None else None,
                m2_w1_svh=m2_w1.svh if m2_w1 is not None else None,
                m2_w3_t=m2_w3.trellis if m2_w3 is not None else None,
                m2_w3_suh=m2_w3.suh if m2_w3 is not None else None,
                m2_w3_svh=m2_w3.svh if m2_w3 is not None else None,
                m2_w2_t=m2_w2.trellis if m2_w2 is not None else None,
                m2_w2_suh=m2_w2.suh if m2_w2 is not None else None,
                m2_w2_svh=m2_w2.svh if m2_w2 is not None else None,
            )
            return surgical_moe_forward(
                x,
                topk_ids,
                topk_weights,
                wptrs,
                K=layer.surgical_K,
                N=layer.surgical_N,
                swiglu_limit=self.swiglu_limit,
                routed_scaling_factor=1.0,
            )

    @register_quantization_config("surgical_hybrid_moe")
    class SurgicalHybridMoEConfig(DeepseekV4FP8Config):
        """Clean-room Apache-2.0 QuantizationConfig for Surgical V3-DSV41.

        Module-level class (picklable across vLLM multiprocessing spawn workers):
        - Backbone routed experts (layers.{0..num_hidden_layers-1}.ffn.experts):
          dispatched to SurgicalHybridMoEMethod (per-expert NVFP4 / 3b MUL1 / 2b MUL1).
        - Non-routed linears (CSA2, shared experts, engram.wkv, DSpark linears):
          100% lossless DeepseekV4FP8Config MXFP8 (32x32 UE8M0).
        - DSpark MTP routed experts (mtp.{0,1,2} / layers.{num_hidden_layers+k}):
          100% lossless MXFP4 via inherited DeepseekV4FP8Config!
        """

        def __init__(
            self,
            *args: Any,
            expert_tier_map: dict[str, list[int]] | None = None,
            swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
            num_backbone_layers: int | None = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.expert_tier_map = expert_tier_map or {}
            self.swiglu_limit = float(swiglu_limit)
            self.num_backbone_layers = num_backbone_layers

        @classmethod
        def get_name(cls) -> str:
            return "surgical_hybrid_moe"

        @classmethod
        def override_quantization_method(
            cls, hf_quant_cfg: Any, user_quant: str | None, hf_config: Any = None
        ) -> str | None:
            if user_quant == "surgical_hybrid_moe":
                return "surgical_hybrid_moe"
            if (
                isinstance(hf_quant_cfg, dict)
                and hf_quant_cfg.get("quant_method") == "surgical_hybrid_moe"
            ):
                return "surgical_hybrid_moe"
            if hf_config is not None and getattr(hf_config, "surgical_metadata", None) is not None:
                return "surgical_hybrid_moe"
            return None

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> "SurgicalHybridMoEConfig":
            non_routed = config.get("non_routed_quantization") or {}
            weight_block_size = non_routed.get("weight_block_size") or config.get("weight_block_size") or [32, 32]
            return cls(
                is_checkpoint_fp8_serialized=True,
                activation_scheme=non_routed.get("activation_scheme", "dynamic"),
                weight_block_size=weight_block_size,
                expert_tier_map=config.get("expert_tier_map"),
                swiglu_limit=float(config.get("swiglu_limit", DEFAULT_SWIGLU_LIMIT)),
                num_backbone_layers=config.get("num_backbone_layers"),
            )

        def _is_backbone_routed_experts(self, prefix: str) -> tuple[bool, int | None]:
            if "mtp." in prefix or "dspark" in prefix.lower():
                return False, None
            m = _EXPERTS_LAYER_RE.search(prefix)
            if m is None:
                return False, None
            layer_idx = int(m.group(1))
            if self.num_backbone_layers is not None and layer_idx >= self.num_backbone_layers:
                return False, layer_idx
            try:
                from vllm.config import get_current_vllm_config

                num_layers = int(get_current_vllm_config().model_config.hf_text_config.num_hidden_layers)
                if layer_idx >= num_layers:
                    return False, layer_idx
            except (ImportError, AssertionError, RuntimeError):
                pass
            return True, layer_idx

        def get_quant_method(self, layer: nn.Module, prefix: str) -> Any:
            if isinstance(layer, RoutedExperts):
                is_bb, layer_idx = self._is_backbone_routed_experts(prefix)
                if is_bb:
                    ltiers = self.expert_tier_map.get(str(layer_idx)) if layer_idx is not None else None
                    return SurgicalHybridMoEMethod(
                        moe=layer.moe_config,
                        layer_tiers=ltiers,
                        swiglu_limit=self.swiglu_limit,
                        layer_idx=layer_idx,
                    )
            return super().get_quant_method(layer, prefix)
else:
    SurgicalHybridMoEConfig = None  # type: ignore[assignment]
    SurgicalHybridMoEMethod = None  # type: ignore[assignment]
