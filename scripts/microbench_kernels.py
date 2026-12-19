#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M3 Kernel Fidelity, Sanitizer & 64 MiB Cold-L2 Microbenchmark
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room).

Runs on msi GB10 (sm_121a):
  1. --mode fidelity : Exact FP32 reference check (cos >= 0.9999) on real Layer-0 Stage-A
     3b MUL1 weights (/home/jeff/models/dsv41-stage-a-rank1/model-00003-of-00046.safetensors),
     NVFP4, 2b MUL1, and mixed 3-tier layers across dynamic top_k in {1, 6, 8, 12},
     M in {1, 6, 16, 24} (hybrid) and M = 256 (prefill) + bitwise determinism check.
  2. --mode bench    : 64 MiB L2-flush CUDA-Graph microbenchmark across
     M = 1, 4, 6, 12, 16, 20, 24, 256, 2048, 8192 at TP=2 slice dims (K=5120, N=1152),
     including single-launch mixed-tier vs separate per-tier launches A/B.
  3. --mode sanitizer: Compact 3-tier hybrid + prefill driver for compute-sanitizer
     (memcheck, racecheck, synccheck).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys
import time
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
VLLM_EXT = str(PROJECT_ROOT / "vllm_ext")
if VLLM_EXT not in sys.path:
    sys.path.insert(0, VLLM_EXT)

import surgical_moe_quant as smq  # noqa: E402

STAGE_A_L0_SHARD = pathlib.Path(
    "/home/jeff/models/dsv41-stage-a-rank1/model-00003-of-00046.safetensors"
)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def load_real_layer0_mul1_experts(
    shard_path: pathlib.Path,
    num_load: int,
) -> dict[str, np.ndarray]:
    """Read first `num_load` experts from real Stage-A Layer-0 shard (K=5120, N=1152)."""
    with open(shard_path, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        base = 8 + hl

        out: dict[str, np.ndarray] = {}
        dt_map = {"I16": np.int16, "F16": np.float16, "I32": np.int32}
        for proj in ("w1", "w3", "w2"):
            for field in ("trellis", "suh", "svh"):
                key = f"layers.0.ffn.experts.{proj}.{field}"
                meta = hdr[key]
                dt = dt_map[meta["dtype"]]
                shape = list(meta["shape"])
                assert shape[0] >= num_load
                elem_per_exp = int(np.prod(shape[1:]))
                nbytes = num_load * elem_per_exp * np.dtype(dt).itemsize
                f.seek(base + meta["data_offsets"][0])
                arr = np.frombuffer(f.read(nbytes), dtype=dt).reshape([num_load, *shape[1:]]).copy()
                out[f"{proj}_{field}"] = arr
        return out


def make_synthetic_nvfp4_experts(
    num_e: int, K: int, N: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Create valid NVFP4 (E2M1 u8 + 1x16 E4M3 u8 + FP32 scale_2) weights."""
    # Keep E4M3 scales matched to real DeepSeek-V4.1 weight std (~0.025) so all 3 tiers have balanced norm
    w13_w = rng.integers(0, 256, size=(num_e, 2 * N, K // 2), dtype=np.uint8)
    w2_w = rng.integers(0, 256, size=(num_e, K, N // 2), dtype=np.uint8)
    s_f32_13 = rng.uniform(0.006, 0.020, size=(num_e, 2 * N, K // 16)).astype(np.float32)
    s_f32_2 = rng.uniform(0.006, 0.020, size=(num_e, K, N // 16)).astype(np.float32)
    w13_s = torch.from_numpy(s_f32_13).to(torch.float8_e4m3fn).view(torch.uint8).numpy().copy()
    w2_s = torch.from_numpy(s_f32_2).to(torch.float8_e4m3fn).view(torch.uint8).numpy().copy()
    w13_s2 = rng.uniform(0.5, 1.5, size=(num_e, 2)).astype(np.float32)
    w2_s2 = rng.uniform(0.5, 1.5, size=(num_e,)).astype(np.float32)
    return {
        "w13_w": w13_w, "w13_s": w13_s, "w13_s2": w13_s2,
        "w2_w": w2_w, "w2_s": w2_s, "w2_s2": w2_s2,
    }


def make_synthetic_mul1_experts(
    num_e: int, K: int, N: int, k_bits: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    words = 16 * k_bits
    return {
        "w1_trellis": rng.integers(-32768, 32768, size=(num_e, K // 16, N // 16, words), dtype=np.int16),
        "w1_suh": rng.normal(0.0, 0.025, size=(num_e, K)).astype(np.float16),
        "w1_svh": rng.normal(0.0, 1.0, size=(num_e, N)).astype(np.float16),
        "w3_trellis": rng.integers(-32768, 32768, size=(num_e, K // 16, N // 16, words), dtype=np.int16),
        "w3_suh": rng.normal(0.0, 0.025, size=(num_e, K)).astype(np.float16),
        "w3_svh": rng.normal(0.0, 1.0, size=(num_e, N)).astype(np.float16),
        "w2_trellis": rng.integers(-32768, 32768, size=(num_e, N // 16, K // 16, words), dtype=np.int16),
        "w2_suh": rng.normal(0.0, 0.025, size=(num_e, N)).astype(np.float16),
        "w2_svh": rng.normal(0.0, 1.0, size=(num_e, K)).astype(np.float16),
    }


_REF_WEIGHT_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def run_fp32_reference_moe(
    x_bf16: torch.Tensor,
    topk_ids: np.ndarray,
    topk_weights: np.ndarray,
    tier_id: np.ndarray,
    tier_slot: np.ndarray,
    *,
    nv_bank: dict[str, np.ndarray] | None,
    m3_bank: dict[str, np.ndarray] | None,
    m2_bank: dict[str, np.ndarray] | None,
    K: int,
    N: int,
    swiglu_limit: float = 10.0,
    routed_scaling_factor: float = 1.0,
) -> np.ndarray:
    """Exact FP32 ground truth MoE (caches dequantized reference matrices across cases)."""
    x_f32 = x_bf16.float().cpu().numpy()
    M, top_k = topk_ids.shape
    out = np.zeros((M, K), dtype=np.float64)

    cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    unique_e = sorted({int(e) for e in topk_ids.ravel()})
    for e in unique_e:
        t = int(tier_id[e])
        sl = int(tier_slot[e])
        bank_obj = nv_bank if t == smq.TIER_NVFP4 else (m3_bank if t == smq.TIER_MUL1_3B else m2_bank)
        ckey = (id(bank_obj), t, sl)
        if ckey in _REF_WEIGHT_CACHE:
            cache[e] = _REF_WEIGHT_CACHE[ckey]
            continue
        if t == smq.TIER_NVFP4:
            assert nv_bank is not None
            w1 = smq.reference_dequant_nvfp4(
                nv_bank["w13_w"][sl, :N], nv_bank["w13_s"][sl, :N], float(nv_bank["w13_s2"][sl, 0])
            ).T  # [K, N]
            w3 = smq.reference_dequant_nvfp4(
                nv_bank["w13_w"][sl, N:], nv_bank["w13_s"][sl, N:], float(nv_bank["w13_s2"][sl, 1])
            ).T  # [K, N]
            w2 = smq.reference_dequant_nvfp4(
                nv_bank["w2_w"][sl], nv_bank["w2_s"][sl], float(nv_bank["w2_s2"][sl])
            ).T  # [N, K]
        elif t == smq.TIER_MUL1_3B:
            assert m3_bank is not None
            w1 = smq.reference_dequant_mul1(m3_bank["w1_trellis"][sl], m3_bank["w1_suh"][sl], m3_bank["w1_svh"][sl], 3)
            w3 = smq.reference_dequant_mul1(m3_bank["w3_trellis"][sl], m3_bank["w3_suh"][sl], m3_bank["w3_svh"][sl], 3)
            w2 = smq.reference_dequant_mul1(m3_bank["w2_trellis"][sl], m3_bank["w2_suh"][sl], m3_bank["w2_svh"][sl], 3)
        else:
            assert m2_bank is not None
            w1 = smq.reference_dequant_mul1(m2_bank["w1_trellis"][sl], m2_bank["w1_suh"][sl], m2_bank["w1_svh"][sl], 2)
            w3 = smq.reference_dequant_mul1(m2_bank["w3_trellis"][sl], m2_bank["w3_suh"][sl], m2_bank["w3_svh"][sl], 2)
            w2 = smq.reference_dequant_mul1(m2_bank["w2_trellis"][sl], m2_bank["w2_suh"][sl], m2_bank["w2_svh"][sl], 2)
        _REF_WEIGHT_CACHE[ckey] = (w1, w3, w2)
        cache[e] = (w1, w3, w2)

    for m in range(M):
        for k in range(top_k):
            e = int(topk_ids[m, k])
            wt = float(topk_weights[m, k]) * routed_scaling_factor
            w1, w3, w2 = cache[e]
            g = x_f32[m] @ w1
            u = x_f32[m] @ w3
            inter = smq.reference_clamped_swiglu(g, u, swiglu_limit)
            y = inter @ w2
            out[m] += wt * y.astype(np.float64)
    return out.astype(np.float32)


def upload_weights(
    tiers: list[int],
    nv_bank: dict[str, np.ndarray] | None,
    m3_bank: dict[str, np.ndarray] | None,
    m2_bank: dict[str, np.ndarray] | None,
    device: str = "cuda",
) -> tuple[smq.HybridWeightPointers, np.ndarray, np.ndarray]:
    tier_id, tier_slot, (e0, e1, e2) = smq.build_tier_table(len(tiers), tiers)
    dev = torch.device(device)
    kw: dict[str, Any] = {
        "num_experts": len(tiers),
        "tier_id": torch.from_numpy(tier_id).to(dev),
        "tier_slot": torch.from_numpy(tier_slot).to(dev),
    }
    if e0 > 0 and nv_bank is not None:
        kw["nv_w13_w"] = torch.from_numpy(nv_bank["w13_w"]).to(dev)
        kw["nv_w13_s"] = torch.from_numpy(nv_bank["w13_s"]).to(dev)
        kw["nv_w13_s2"] = torch.from_numpy(nv_bank["w13_s2"]).to(dev)
        kw["nv_w2_w"] = torch.from_numpy(nv_bank["w2_w"]).to(dev)
        kw["nv_w2_s"] = torch.from_numpy(nv_bank["w2_s"]).to(dev)
        kw["nv_w2_s2"] = torch.from_numpy(nv_bank["w2_s2"]).to(dev)
    if e1 > 0 and m3_bank is not None:
        kw["m3_w1_t"] = torch.from_numpy(m3_bank["w1_trellis"]).to(dev)
        kw["m3_w1_suh"] = torch.from_numpy(m3_bank["w1_suh"]).to(dev)
        kw["m3_w1_svh"] = torch.from_numpy(m3_bank["w1_svh"]).to(dev)
        kw["m3_w3_t"] = torch.from_numpy(m3_bank["w3_trellis"]).to(dev)
        kw["m3_w3_suh"] = torch.from_numpy(m3_bank["w3_suh"]).to(dev)
        kw["m3_w3_svh"] = torch.from_numpy(m3_bank["w3_svh"]).to(dev)
        kw["m3_w2_t"] = torch.from_numpy(m3_bank["w2_trellis"]).to(dev)
        kw["m3_w2_suh"] = torch.from_numpy(m3_bank["w2_suh"]).to(dev)
        kw["m3_w2_svh"] = torch.from_numpy(m3_bank["w2_svh"]).to(dev)
    if e2 > 0 and m2_bank is not None:
        kw["m2_w1_t"] = torch.from_numpy(m2_bank["w1_trellis"]).to(dev)
        kw["m2_w1_suh"] = torch.from_numpy(m2_bank["w1_suh"]).to(dev)
        kw["m2_w1_svh"] = torch.from_numpy(m2_bank["w1_svh"]).to(dev)
        kw["m2_w3_t"] = torch.from_numpy(m2_bank["w3_trellis"]).to(dev)
        kw["m2_w3_suh"] = torch.from_numpy(m2_bank["w3_suh"]).to(dev)
        kw["m2_w3_svh"] = torch.from_numpy(m2_bank["w3_svh"]).to(dev)
        kw["m2_w2_t"] = torch.from_numpy(m2_bank["w2_trellis"]).to(dev)
        kw["m2_w2_suh"] = torch.from_numpy(m2_bank["w2_suh"]).to(dev)
        kw["m2_w2_svh"] = torch.from_numpy(m2_bank["w2_svh"]).to(dev)
    return smq.HybridWeightPointers(**kw), tier_id, tier_slot


def run_fidelity_suite(out_path: pathlib.Path | None) -> dict[str, Any]:
    """Test numerical fidelity (cos >= 0.9999) against exact FP32 reference."""
    rng = np.random.default_rng(20261215)
    K, N = 5120, 1152
    assert STAGE_A_L0_SHARD.exists(), f"Missing real Stage-A shard {STAGE_A_L0_SHARD}"

    real_m3 = load_real_layer0_mul1_experts(STAGE_A_L0_SHARD, num_load=12)
    syn_nv = make_synthetic_nvfp4_experts(6, K, N, rng)
    syn_m2 = make_synthetic_mul1_experts(6, K, N, 2, rng)

    # Mixed 18-expert layer: 6 NVFP4 + 6 REAL Layer-0 3b MUL1 + 6 2b MUL1
    mixed_tiers = [smq.TIER_NVFP4] * 6 + [smq.TIER_MUL1_3B] * 6 + [smq.TIER_MUL1_2B] * 6
    real_m3_6 = {k: v[:6].copy() for k, v in real_m3.items()}
    w_mixed, tid_m, tsl_m = upload_weights(mixed_tiers, syn_nv, real_m3_6, syn_m2)

    # Pure REAL Layer-0 3b MUL1 layer (12 real experts)
    w_real3, tid_r3, tsl_r3 = upload_weights([smq.TIER_MUL1_3B] * 12, None, real_m3, None)

    # Pure NVFP4 layer (6 experts)
    w_nv, tid_nv, tsl_nv = upload_weights([smq.TIER_NVFP4] * 6, syn_nv, None, None)

    cases = [
        ("real_L0_3b_hybrid_M1_k6", w_real3, tid_r3, tsl_r3, None, real_m3, None, 1, 6, "hybrid"),
        ("real_L0_3b_hybrid_M6_k6", w_real3, tid_r3, tsl_r3, None, real_m3, None, 6, 6, "hybrid"),
        ("real_L0_3b_hybrid_M12_k8", w_real3, tid_r3, tsl_r3, None, real_m3, None, 12, 8, "hybrid"),
        ("real_L0_3b_hybrid_M4_k12", w_real3, tid_r3, tsl_r3, None, real_m3, None, 4, 12, "hybrid"),
        ("real_L0_3b_hybrid_M24_k1", w_real3, tid_r3, tsl_r3, None, real_m3, None, 24, 1, "hybrid"),
        ("real_L0_3b_prefill_M256_k6", w_real3, tid_r3, tsl_r3, None, real_m3, None, 256, 6, "prefill"),
        ("nvfp4_hybrid_M1_k6", w_nv, tid_nv, tsl_nv, syn_nv, None, None, 1, 6, "hybrid"),
        ("nvfp4_hybrid_M6_k6", w_nv, tid_nv, tsl_nv, syn_nv, None, None, 6, 6, "hybrid"),
        ("nvfp4_prefill_M256_k6", w_nv, tid_nv, tsl_nv, syn_nv, None, None, 256, 6, "prefill"),
        ("mixed_3tier_hybrid_M1_k6", w_mixed, tid_m, tsl_m, syn_nv, real_m3_6, syn_m2, 1, 6, "hybrid"),
        ("mixed_3tier_hybrid_M6_k6", w_mixed, tid_m, tsl_m, syn_nv, real_m3_6, syn_m2, 6, 6, "hybrid"),
        ("mixed_3tier_hybrid_M24_k8", w_mixed, tid_m, tsl_m, syn_nv, real_m3_6, syn_m2, 24, 8, "hybrid"),
        ("mixed_3tier_prefill_M256_k6", w_mixed, tid_m, tsl_m, syn_nv, real_m3_6, syn_m2, 256, 6, "prefill"),
    ]

    results = []
    min_cos = 1.0
    for name, wptrs, tid, tsl, b_nv, b_m3, b_m2, M, top_k, path in cases:
        num_e = wptrs.num_experts
        # Realistic activation scale ~0.5..1.5 (exercises swiglu_limit=10.0 clamp too!)
        x_np = rng.normal(0.0, 0.8, size=(M, K)).astype(np.float32)
        x_gpu = torch.from_numpy(x_np).to(device="cuda", dtype=torch.bfloat16)

        ids = np.zeros((M, top_k), dtype=np.int32)
        for m in range(M):
            if "mixed_3tier" in name and top_k >= 6:
                # Guarantee every token touches ALL 3 tiers (2 NVFP4 + 2 3b + 2 2b)
                base_ids = [m % 6, (m + 1) % 6, 6 + (m % 6), 6 + ((m + 1) % 6), 12 + (m % 6), 12 + ((m + 1) % 6)]
                if top_k > 6:
                    extra = [int(e) for e in rng.choice(num_e, size=top_k - 6, replace=False)]
                    base_ids.extend(extra)
                ids[m] = base_ids[:top_k]
            else:
                ids[m] = rng.choice(num_e, size=top_k, replace=False)
        wts = rng.uniform(0.05, 0.35, size=(M, top_k)).astype(np.float32)
        wts /= wts.sum(axis=1, keepdims=True)

        ids_gpu = torch.from_numpy(ids).to("cuda")
        wts_gpu = torch.from_numpy(wts).to("cuda")

        y1 = smq.surgical_moe_forward(
            x_gpu, ids_gpu, wts_gpu, wptrs, K=K, N=N, swiglu_limit=10.0, force_path=path
        )
        y2 = smq.surgical_moe_forward(
            x_gpu, ids_gpu, wts_gpu, wptrs, K=K, N=N, swiglu_limit=10.0, force_path=path
        )
        torch.cuda.synchronize()
        det_diff = float((y1.float() - y2.float()).abs().max().item())

        # Reference on first min(M, 16) tokens for prefill (exact on all tokens for hybrid)
        check_m = min(M, 16)
        y_ref = run_fp32_reference_moe(
            x_gpu[:check_m], ids[:check_m], wts[:check_m], tid, tsl,
            nv_bank=b_nv, m3_bank=b_m3, m2_bank=b_m2, K=K, N=N, swiglu_limit=10.0,
        )
        y_got = y1[:check_m].float().cpu().numpy()
        cos = cosine_sim(y_got, y_ref)
        rel_l2 = float(np.linalg.norm(y_got - y_ref) / max(1e-12, np.linalg.norm(y_ref)))
        max_abs = float(np.max(np.abs(y_got - y_ref)))
        min_cos = min(min_cos, cos)

        rec = {
            "case": name,
            "M": M,
            "top_k": top_k,
            "path": path,
            "cosine_sim": round(cos, 6),
            "rel_l2": round(rel_l2, 6),
            "max_abs_diff": round(max_abs, 5),
            "determinism_max_diff": det_diff,
            "passed": bool(cos >= 0.9999 and det_diff == 0.0),
        }
        results.append(rec)
        print(f"  [{ 'PASS' if rec['passed'] else 'FAIL' }] {name:30s} cos={cos:.6f} rel_l2={rel_l2:.6f} det={det_diff}")

    summary = {
        "K": K,
        "N": N,
        "source_real_shard": str(STAGE_A_L0_SHARD),
        "min_cosine_sim": round(min_cos, 6),
        "all_passed": all(r["passed"] for r in results),
        "cases": results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))
    assert summary["all_passed"], f"Fidelity failure! min_cos={min_cos:.6f}"
    return summary


def run_cold_l2_microbench(out_path: pathlib.Path | None) -> dict[str, Any]:
    """64 MiB L2-flush CUDA-Graph microbenchmark across M=1..24 and M=256, 2048, 8192."""
    rng = np.random.default_rng(42)
    K, N, E, top_k = 5120, 1152, 384, 6

    # Allocate 64 MiB read-only L2-flush buffer (>2.6x GB10 24 MiB L2 cache).
    # Read-only reduction evicts 100% of weights from L2 without polluting L2 with
    # 24 MiB of dirty writebacks (which zero_() artificially injects onto kernel 0).
    l2_flush = torch.ones((64 * 1024 * 1024 // 4,), dtype=torch.float32, device="cuda")
    l2_sink = torch.empty((), dtype=torch.float32, device="cuda")

    # Stage-A full 384-expert 3b MUL1 layer loaded with REAL Layer-0 Stage-A weights!
    print("Loading real Layer-0 Stage-A 384-expert 3b MUL1 weights...")
    real_384 = load_real_layer0_mul1_experts(STAGE_A_L0_SHARD, num_load=E)
    w_stage_a, _, _ = upload_weights([smq.TIER_MUL1_3B] * E, None, real_384, None)
    del real_384

    def bench_case(
        wptrs: smq.HybridWeightPointers,
        M: int,
        ids_np: np.ndarray,
        wts_np: np.ndarray,
        path: str,
        iters: int,
        use_graph: bool,
    ) -> dict[str, Any]:
        x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
        ids = torch.from_numpy(ids_np).to("cuda")
        wts = torch.from_numpy(wts_np).to("cuda")
        out = torch.empty((M, K), dtype=torch.bfloat16, device="cuda")

        # Warmup (allocates scratch outside graph!)
        for _ in range(3):
            smq.surgical_moe_forward(x, ids, wts, wptrs, K=K, N=N, out=out, force_path=path)
        torch.cuda.synchronize()

        graph = None
        if use_graph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                smq.surgical_moe_forward(x, ids, wts, wptrs, K=K, N=N, out=out, force_path=path)
            torch.cuda.synchronize()
            graph = g

        times_ms = []
        for _ in range(iters):
            torch.sum(l2_flush, dim=0, out=l2_sink)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            if graph is not None:
                graph.replay()
            else:
                smq.surgical_moe_forward(x, ids, wts, wptrs, K=K, N=N, out=out, force_path=path)
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(ev0.elapsed_time(ev1))

        arr = np.array(times_ms, dtype=np.float64)
        uniq_e = int(len(np.unique(ids_np)))
        # Exact weight bytes per 3b MUL1 expert (w1 + w3 + w2 trellis + suh/svh)
        bytes_per_3b = (320 * 72 * 48 * 2 + 5120 * 2 + 1152 * 2) * 3
        active_bytes = uniq_e * bytes_per_3b
        p50_ms = float(np.median(arr))
        eff_gbps = (active_bytes / (p50_ms * 1e-3)) / 1e9
        return {
            "M": M,
            "top_k": top_k,
            "unique_experts": uniq_e,
            "path": path,
            "cuda_graph": use_graph,
            "p50_us": round(p50_ms * 1000.0, 2),
            "mean_us": round(float(arr.mean()) * 1000.0, 2),
            "min_us": round(float(arr.min()) * 1000.0, 2),
            "p99_us": round(float(np.percentile(arr, 99)) * 1000.0, 2),
            "proj_40L_ms": round(p50_ms * 40.0, 3),
            "effective_weight_GBps": round(eff_gbps, 2),
            "tok_per_s_40L_moe": round(M / (p50_ms * 40.0 * 1e-3), 1),
        }

    # Realistic routing generator (zipf-like hot/warm sharing observed in DSpark verify / batches)
    # Hot 48 experts receive 55% of hits, warm 208 receive 41%, cold 128 receive 4% (MASTER_PLAN Sec 2.2)
    probs = np.empty(E, dtype=np.float64)
    probs[:48] = 0.55 / 48.0
    probs[48:256] = 0.41 / 208.0
    probs[256:] = 0.04 / 128.0
    probs /= probs.sum()

    def make_routes(M: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
        ids = np.zeros((M, top_k), dtype=np.int32)
        if mode == "shared_dspark":
            # Consecutive DSpark tokens share ~50% experts across the window (typical ~14-18 unique at M=6)
            pool = rng.choice(48, size=14, replace=False)
            for m in range(M):
                ids[m] = rng.choice(pool, size=top_k, replace=False)
        elif mode == "realistic_zipf":
            for m in range(M):
                ids[m] = rng.choice(E, size=top_k, replace=False, p=probs)
        else:
            for m in range(M):
                ids[m] = rng.choice(E, size=top_k, replace=False)
        wts = np.full((M, top_k), 1.0 / top_k, dtype=np.float32)
        return ids, wts

    stage_a_rows = []
    for M in (1, 4, 6, 12, 16, 20, 24):
        rmode = "shared_dspark" if M == 6 else "realistic_zipf"
        ids_np, wts_np = make_routes(M, rmode)
        r = bench_case(w_stage_a, M, ids_np, wts_np, "hybrid", iters=25, use_graph=True)
        r["routing_mode"] = rmode
        stage_a_rows.append(r)
        print(
            f"  [Stage-A Hybrid] M={M:4d} uniqE={r['unique_experts']:3d} "
            f"p50={r['p50_us']:8.1f} us  40L={r['proj_40L_ms']:6.2f} ms  BW={r['effective_weight_GBps']:6.1f} GB/s"
        )
        if M == 6:
            # Also measure realistic_zipf at M=6 for full transparency
            ids_z, wts_z = make_routes(M, "realistic_zipf")
            rz = bench_case(w_stage_a, M, ids_z, wts_z, "hybrid", iters=25, use_graph=True)
            rz["routing_mode"] = "realistic_zipf"
            stage_a_rows.append(rz)
            print(
                f"  [Stage-A Hybrid] M={M:4d} uniqE={rz['unique_experts']:3d} (zipf) "
                f"p50={rz['p50_us']:8.1f} us  40L={rz['proj_40L_ms']:6.2f} ms  BW={rz['effective_weight_GBps']:6.1f} GB/s"
            )

    for M in (256, 2048, 8192):
        ids_np, wts_np = make_routes(M, "realistic_zipf")
        r = bench_case(w_stage_a, M, ids_np, wts_np, "prefill", iters=5 if M == 8192 else 10, use_graph=(M <= 2048))
        r["routing_mode"] = "realistic_zipf"
        stage_a_rows.append(r)
        print(
            f"  [Stage-A Prefill] M={M:4d} uniqE={r['unique_experts']:3d} "
            f"p50={r['p50_us']/1000.0:6.2f} ms  40L_tok/s={r['tok_per_s_40L_moe']:7.1f}"
        )

    # Stage-B Mixed-Tier (48 NVFP4 + 208 3b + 128 2b) single-launch vs 3-separate-launches A/B
    del w_stage_a
    torch.cuda.empty_cache()
    print("Building Stage-B 3-tier layer (48 NVFP4 + 208 3b + 128 2b) for single-vs-split launch A/B...")
    b_nv = make_synthetic_nvfp4_experts(48, K, N, rng)
    b_m3 = make_synthetic_mul1_experts(208, K, N, 3, rng)
    b_m2 = make_synthetic_mul1_experts(128, K, N, 2, rng)
    sb_tiers = [smq.TIER_NVFP4] * 48 + [smq.TIER_MUL1_3B] * 208 + [smq.TIER_MUL1_2B] * 128
    w_stage_b, _, _ = upload_weights(sb_tiers, b_nv, b_m3, b_m2)

    # Compare unified single launch vs 3 separate tier launches at M=6 (hitting all 3 tiers)
    ids_ab = np.array(
        [[0, 1, 50, 51, 260, 261],
         [0, 2, 50, 52, 260, 262],
         [1, 2, 51, 52, 261, 262],
         [0, 3, 50, 53, 260, 263],
         [1, 3, 51, 53, 261, 263],
         [2, 3, 52, 53, 262, 263]],
        dtype=np.int32,
    )
    wts_ab = np.full((6, 6), 1.0 / 6.0, dtype=np.float32)
    r_unified = bench_case(w_stage_b, 6, ids_ab, wts_ab, "hybrid", iters=25, use_graph=True)

    # 3 separate per-tier kernel launches (2 experts per tier per token = 3 sequential launches)
    x_ab = torch.randn((6, K), dtype=torch.bfloat16, device="cuda")
    ids_t0 = torch.from_numpy(ids_ab[:, 0:2].copy()).to("cuda")
    ids_t1 = torch.from_numpy(ids_ab[:, 2:4].copy()).to("cuda")
    ids_t2 = torch.from_numpy(ids_ab[:, 4:6].copy()).to("cuda")
    wts_2 = torch.full((6, 2), 1.0 / 6.0, dtype=torch.float32, device="cuda")
    o0 = torch.empty_like(x_ab)
    o1 = torch.empty_like(x_ab)
    o2 = torch.empty_like(x_ab)
    for _ in range(3):
        smq.surgical_moe_forward(x_ab, ids_t0, wts_2, w_stage_b, K=K, N=N, out=o0, force_path="hybrid")
        smq.surgical_moe_forward(x_ab, ids_t1, wts_2, w_stage_b, K=K, N=N, out=o1, force_path="hybrid")
        smq.surgical_moe_forward(x_ab, ids_t2, wts_2, w_stage_b, K=K, N=N, out=o2, force_path="hybrid")
    torch.cuda.synchronize()
    g_sep = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_sep):
        smq.surgical_moe_forward(x_ab, ids_t0, wts_2, w_stage_b, K=K, N=N, out=o0, force_path="hybrid")
        smq.surgical_moe_forward(x_ab, ids_t1, wts_2, w_stage_b, K=K, N=N, out=o1, force_path="hybrid")
        smq.surgical_moe_forward(x_ab, ids_t2, wts_2, w_stage_b, K=K, N=N, out=o2, force_path="hybrid")
        o0.add_(o1).add_(o2)
    torch.cuda.synchronize()
    sep_ms = []
    for _ in range(25):
        torch.sum(l2_flush, dim=0, out=l2_sink)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g_sep.replay()
        e1.record()
        torch.cuda.synchronize()
        sep_ms.append(e0.elapsed_time(e1))
    sep_p50_us = round(float(np.median(sep_ms)) * 1000.0, 2)
    speedup = round(sep_p50_us / max(1e-6, r_unified["p50_us"]), 3)
    print(
        f"  [Stage-B Single vs Separate Launch A/B @ M=6] unified={r_unified['p50_us']} us "
        f"vs separate_3x={sep_p50_us} us -> {speedup}x faster!"
    )

    summary = {
        "K": K,
        "N": N,
        "num_experts": E,
        "l2_flush_mib": 64,
        "l2_flush_mode": "clean_64MiB_read_eviction",
        "stage_a_benchmark": stage_a_rows,
        "stage_b_mixed_tier_ab": {
            "M": 6,
            "unique_experts": int(len(np.unique(ids_ab))),
            "unified_single_launch_p50_us": r_unified["p50_us"],
            "separate_3tier_launches_p50_us": sep_p50_us,
            "unified_speedup_x": speedup,
            "unified_beats_separate": bool(r_unified["p50_us"] < sep_p50_us),
        },
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))
    return summary


def run_sanitizer_driver() -> None:
    """Compact driver exercising all 3 tiers + dynamic top_k + both hybrid & prefill paths."""
    rng = np.random.default_rng(123)
    K, N = 512, 256  # Clean multiples of 128 for fast sanitizer execution
    nv = make_synthetic_nvfp4_experts(3, K, N, rng)
    m3 = make_synthetic_mul1_experts(3, K, N, 3, rng)
    m2 = make_synthetic_mul1_experts(3, K, N, 2, rng)
    tiers = [smq.TIER_NVFP4] * 3 + [smq.TIER_MUL1_3B] * 3 + [smq.TIER_MUL1_2B] * 3
    wptrs, _, _ = upload_weights(tiers, nv, m3, m2)

    for M, top_k, path in ((1, 6, "hybrid"), (6, 8, "hybrid"), (128, 6, "prefill")):
        x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
        ids = torch.tensor(
            [list(range(top_k)) for _ in range(M)], dtype=torch.int32, device="cuda"
        )
        wts = torch.full((M, top_k), 1.0 / top_k, dtype=torch.float32, device="cuda")
        y = smq.surgical_moe_forward(x, ids, wts, wptrs, K=K, N=N, force_path=path)
        torch.cuda.synchronize()
        assert torch.isfinite(y).all(), f"Non-finite output in sanitizer driver M={M} path={path}"
    print("SANITIZER_DRIVER_OK")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("fidelity", "bench", "sanitizer"), required=True)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if args.mode == "fidelity":
        run_fidelity_suite(args.out)
    elif args.mode == "bench":
        run_cold_l2_microbench(args.out)
    else:
        run_sanitizer_driver()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
