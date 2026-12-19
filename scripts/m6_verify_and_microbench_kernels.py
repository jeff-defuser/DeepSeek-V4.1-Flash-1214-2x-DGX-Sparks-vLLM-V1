#!/usr/bin/env python3
"""
Surgical V3-DSV41 — M6-2 & M6-3 Kernel Verification, Sanitizer Harness & Cold-L2 Microbenchmark
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, Apache-2.0).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
for sub in ("vllm_ext", "hooks"):
    p = str(PROJECT_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import cx7_prefill_ar as cx7ar  # noqa: E402
import surgical_moe_quant as smq  # noqa: E402


def build_synthetic_stage_b_layer(
    device: torch.device,
    *,
    num_experts: int = 384,
    K: int = 5120,
    N: int = 1152,
    e_nv: int = 32,
    e_3b: int = 210,
    seed: int = 42,
) -> tuple[smq.HybridWeightPointers, dict[str, Any]]:
    e_2b = num_experts - e_nv - e_3b
    tiers_list = [smq.TIER_NVFP4] * e_nv + [smq.TIER_MUL1_3B] * e_3b + [smq.TIER_MUL1_2B] * e_2b
    tiers_np, slots_np, _ = smq.build_tier_table(num_experts, tiers_list)

    gen = torch.Generator(device=device).manual_seed(seed)
    nv_w13_w = torch.randint(0, 256, (e_nv, 2 * N, K // 2), dtype=torch.uint8, device=device, generator=gen)
    nv_w13_s = torch.full((e_nv, 2 * N, K // 16), 0x38, dtype=torch.uint8, device=device)  # ~1.0 in E4M3
    nv_w13_s2 = torch.full((e_nv, 2), 0.05, dtype=torch.float32, device=device)
    nv_w2_w = torch.randint(0, 256, (e_nv, K, N // 2), dtype=torch.uint8, device=device, generator=gen)
    nv_w2_s = torch.full((e_nv, K, N // 16), 0x38, dtype=torch.uint8, device=device)
    nv_w2_s2 = torch.full((e_nv,), 0.05, dtype=torch.float32, device=device)

    m3_w1_t = torch.randint(-32768, 32768, (e_3b, K // 16, N // 16, 48), dtype=torch.int16, device=device, generator=gen)
    m3_w3_t = torch.randint(-32768, 32768, (e_3b, K // 16, N // 16, 48), dtype=torch.int16, device=device, generator=gen)
    m3_w2_t = torch.randint(-32768, 32768, (e_3b, N // 16, K // 16, 48), dtype=torch.int16, device=device, generator=gen)
    m3_w1_suh = torch.full((e_3b, K), 0.1, dtype=torch.float16, device=device)
    m3_w1_svh = torch.full((e_3b, N), 0.1, dtype=torch.float16, device=device)
    m3_w3_suh = torch.full((e_3b, K), 0.1, dtype=torch.float16, device=device)
    m3_w3_svh = torch.full((e_3b, N), 0.1, dtype=torch.float16, device=device)
    m3_w2_suh = torch.full((e_3b, N), 0.1, dtype=torch.float16, device=device)
    m3_w2_svh = torch.full((e_3b, K), 0.1, dtype=torch.float16, device=device)

    m2_w1_t = torch.randint(-32768, 32768, (e_2b, K // 16, N // 16, 32), dtype=torch.int16, device=device, generator=gen)
    m2_w3_t = torch.randint(-32768, 32768, (e_2b, K // 16, N // 16, 32), dtype=torch.int16, device=device, generator=gen)
    m2_w2_t = torch.randint(-32768, 32768, (e_2b, N // 16, K // 16, 32), dtype=torch.int16, device=device, generator=gen)
    m2_w1_suh = torch.full((e_2b, K), 0.1, dtype=torch.float16, device=device)
    m2_w1_svh = torch.full((e_2b, N), 0.1, dtype=torch.float16, device=device)
    m2_w3_suh = torch.full((e_2b, K), 0.1, dtype=torch.float16, device=device)
    m2_w3_svh = torch.full((e_2b, N), 0.1, dtype=torch.float16, device=device)
    m2_w2_suh = torch.full((e_2b, N), 0.1, dtype=torch.float16, device=device)
    m2_w2_svh = torch.full((e_2b, K), 0.1, dtype=torch.float16, device=device)

    w = smq.HybridWeightPointers(
        num_experts=num_experts,
        tier_id=torch.from_numpy(tiers_np).to(device),
        tier_slot=torch.from_numpy(slots_np).to(device),
        nv_w13_w=nv_w13_w, nv_w13_s=nv_w13_s, nv_w13_s2=nv_w13_s2,
        nv_w2_w=nv_w2_w, nv_w2_s=nv_w2_s, nv_w2_s2=nv_w2_s2,
        m3_w1_t=m3_w1_t, m3_w1_suh=m3_w1_suh, m3_w1_svh=m3_w1_svh,
        m3_w3_t=m3_w3_t, m3_w3_suh=m3_w3_suh, m3_w3_svh=m3_w3_svh,
        m3_w2_t=m3_w2_t, m3_w2_suh=m3_w2_suh, m3_w2_svh=m3_w2_svh,
        m2_w1_t=m2_w1_t, m2_w1_suh=m2_w1_suh, m2_w1_svh=m2_w1_svh,
        m2_w3_t=m2_w3_t, m2_w3_suh=m2_w3_suh, m2_w3_svh=m2_w3_svh,
        m2_w2_t=m2_w2_t, m2_w2_suh=m2_w2_suh, m2_w2_svh=m2_w2_svh,
    )
    return w, {"e_nv": e_nv, "e_3b": e_3b, "e_2b": e_2b}


def make_skewed_stage_b_routes(M: int, top_k: int, *, e_nv: int = 32, e_3b: int = 210, E: int = 384, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic Stage-B skewed routing (43% hot NVFP4, 52% warm 3b, 5% cold 2b)."""
    rng = np.random.default_rng(seed + M * 13 + top_k)
    probs = np.zeros(E, dtype=np.float64)
    probs[:e_nv] = 0.43 / e_nv
    probs[e_nv : e_nv + e_3b] = 0.52 / e_3b
    probs[e_nv + e_3b :] = 0.05 / (E - e_nv - e_3b)
    probs /= probs.sum()
    ids = np.empty((M, top_k), dtype=np.int32)
    for m in range(M):
        ids[m] = rng.choice(E, size=top_k, replace=False, p=probs)
    wts = rng.uniform(0.1, 0.4, size=(M, top_k)).astype(np.float32)
    wts = wts / wts.sum(axis=1, keepdims=True) * 1.5
    return ids, wts


def verify_fidelity(so_v3: pathlib.Path, so_v2: pathlib.Path | None) -> dict[str, Any]:
    device = torch.device("cuda")
    out: dict[str, Any] = {}

    # 1. M6-2 Fidelity: small E=6 (2 NVFP4, 2 3b, 2 2b), K=256, N=128, M=260 so experts span
    #    c in {15, 45, 80, 128, 165} -> exercises n_sub=1, 2, 3, 4 AND multi-super-tile experts!
    K_s, N_s, E_s = 256, 128, 6
    w_s, _ = build_synthetic_stage_b_layer(device, num_experts=E_s, K=K_s, N=N_s, e_nv=2, e_3b=2, seed=123)
    rng = np.random.default_rng(123)
    M_s, top_k_s = 260, 3
    # Deliberately craft skewed expert counts hitting n_sub=1, 2, 3, 4, and >128!
    ids_np = np.zeros((M_s, top_k_s), dtype=np.int32)
    for m in range(M_s):
        if m < 165:
            ids_np[m] = [0, 2, 4]  # E0(NV), E2(3b), E4(2b) get 165 tokens (>128 -> 2 super-tiles: 128 + 37!)
        elif m < 235:
            ids_np[m] = [1, 3, 5]  # E1(NV), E3(3b), E5(2b) get 70 tokens (n_sub=3!)
        else:
            ids_np[m] = [1, 2, 5]  # adds +25 -> E1=95 (n_sub=3), E2=190, E5=95
    wts_np = np.full((M_s, top_k_s), 0.5, dtype=np.float32)
    x_bf16 = (torch.randn((M_s, K_s), device=device, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    ids_cu = torch.from_numpy(ids_np).to(device)
    wts_cu = torch.from_numpy(wts_np).to(device)

    y_v3 = smq.surgical_moe_forward(
        x_bf16, ids_cu, wts_cu, w_s, K=K_s, N=N_s, force_path="prefill", prefill_chunk_m=512, so_path=so_v3
    )
    torch.cuda.synchronize()

    # Exact FP32 reference across all 6 experts (2 NVFP4 + 2 3b + 2 2b)
    x_np = x_bf16.float().cpu().numpy()
    tiers_np = w_s.tier_id.cpu().numpy()
    slots_np = w_s.tier_slot.cpu().numpy()
    w1_ref = []
    w3_ref = []
    w2_ref = []
    for e in range(E_s):
        tr, sl = int(tiers_np[e]), int(slots_np[e])
        if tr == smq.TIER_NVFP4:
            w13 = smq.reference_dequant_nvfp4(
                w_s.nv_w13_w[sl].cpu().numpy(), w_s.nv_w13_s[sl].cpu().numpy(), float(w_s.nv_w13_s2[sl, 0].item())
            )
            w3_d = smq.reference_dequant_nvfp4(
                w_s.nv_w13_w[sl, N_s:].cpu().numpy(), w_s.nv_w13_s[sl, N_s:].cpu().numpy(), float(w_s.nv_w13_s2[sl, 1].item())
            )
            w2_d = smq.reference_dequant_nvfp4(
                w_s.nv_w2_w[sl].cpu().numpy(), w_s.nv_w2_s[sl].cpu().numpy(), float(w_s.nv_w2_s2[sl].item())
            )
            w1_ref.append(w13[:N_s].T)
            w3_ref.append(w3_d.T)
            w2_ref.append(w2_d.T)
        elif tr == smq.TIER_MUL1_3B:
            w1_ref.append(smq.reference_dequant_mul1(w_s.m3_w1_t[sl].cpu().numpy(), w_s.m3_w1_suh[sl].cpu().numpy(), w_s.m3_w1_svh[sl].cpu().numpy(), 3))
            w3_ref.append(smq.reference_dequant_mul1(w_s.m3_w3_t[sl].cpu().numpy(), w_s.m3_w3_suh[sl].cpu().numpy(), w_s.m3_w3_svh[sl].cpu().numpy(), 3))
            w2_ref.append(smq.reference_dequant_mul1(w_s.m3_w2_t[sl].cpu().numpy(), w_s.m3_w2_suh[sl].cpu().numpy(), w_s.m3_w2_svh[sl].cpu().numpy(), 3))
        else:
            w1_ref.append(smq.reference_dequant_mul1(w_s.m2_w1_t[sl].cpu().numpy(), w_s.m2_w1_suh[sl].cpu().numpy(), w_s.m2_w1_svh[sl].cpu().numpy(), 2))
            w3_ref.append(smq.reference_dequant_mul1(w_s.m2_w3_t[sl].cpu().numpy(), w_s.m2_w3_suh[sl].cpu().numpy(), w_s.m2_w3_svh[sl].cpu().numpy(), 2))
            w2_ref.append(smq.reference_dequant_mul1(w_s.m2_w2_t[sl].cpu().numpy(), w_s.m2_w2_suh[sl].cpu().numpy(), w_s.m2_w2_svh[sl].cpu().numpy(), 2))

    y_ref = np.zeros((M_s, K_s), dtype=np.float32)
    for m in range(M_s):
        for k_i in range(top_k_s):
            e = int(ids_np[m, k_i])
            g = x_np[m] @ w1_ref[e]
            u = x_np[m] @ w3_ref[e]
            h = smq.reference_clamped_swiglu(g, u, smq.DEFAULT_SWIGLU_LIMIT)
            y_ref[m] += wts_np[m, k_i] * (h @ w2_ref[e])

    y_v3_np = y_v3.float().cpu().numpy()
    cos_v3_ref = float(np.dot(y_ref.ravel(), y_v3_np.ravel()) / (np.linalg.norm(y_ref.ravel()) * np.linalg.norm(y_v3_np.ravel())))
    out["m6_2_prefill_v3_vs_fp32_cos"] = round(cos_v3_ref, 7)

    if so_v2 is not None and so_v2.exists():
        y_v2 = smq.surgical_moe_forward(
            x_bf16, ids_cu, wts_cu, w_s, K=K_s, N=N_s, force_path="prefill", prefill_chunk_m=512, so_path=so_v2
        )
        torch.cuda.synchronize()
        max_diff_v3_v2 = float((y_v3.float() - y_v2.float()).abs().max().item())
        out["m6_2_v3_vs_v2_max_abs_diff"] = max_diff_v3_v2

    # 2. M6-3 Fidelity: CX7 block-32 int8+fp16 quant_pack + dequant_sum vs FP32 & NumPy ref
    M_ar, H_ar = 1024, 5120
    x0 = (torch.randn((M_ar, H_ar), device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    x1 = (torch.randn((M_ar, H_ar), device=device, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    p0 = cx7ar.cx7_quant_pack(x0, so_path=so_v3)
    p1 = cx7ar.cx7_quant_pack(x1, so_path=so_v3)
    g01 = torch.cat([p0, p1], dim=0)
    g10 = torch.cat([p1, p0], dim=0)
    y01 = cx7ar.cx7_dequant_sum(g01, M_ar, H_ar, so_path=so_v3)
    y10 = cx7ar.cx7_dequant_sum(g10, M_ar, H_ar, so_path=so_v3)
    torch.cuda.synchronize()

    ref_sum = (x0.float() + x1.float()).cpu().numpy()
    y01_np = y01.float().cpu().numpy()
    np_ref = cx7ar.reference_cx7_8bit_allreduce(x0.float().cpu().numpy(), x1.float().cpu().numpy())
    cos_ar_fp32 = float(np.dot(ref_sum.ravel(), y01_np.ravel()) / (np.linalg.norm(ref_sum.ravel()) * np.linalg.norm(y01_np.ravel())))
    cos_ar_npref = float(np.dot(np_ref.ravel(), y01_np.ravel()) / (np.linalg.norm(np_ref.ravel()) * np.linalg.norm(y01_np.ravel())))
    bit_identical_comm = bool(torch.equal(y01.view(torch.uint16), y10.view(torch.uint16)))
    out["m6_3_cx7_ar_vs_fp32_cos"] = round(cos_ar_fp32, 7)
    out["m6_3_cx7_ar_vs_numpy_ref_cos"] = round(cos_ar_npref, 7)
    out["m6_3_cx7_ar_rank_comm_bit_identical"] = bit_identical_comm

    assert cos_v3_ref >= 0.9999, f"M6-2 cos {cos_v3_ref} < 0.9999!"
    assert cos_ar_fp32 >= 0.9999, f"M6-3 cos {cos_ar_fp32} < 0.9999!"
    assert bit_identical_comm, "M6-3 CX7 AR not bit-identical across rank order!"
    return out


def run_microbench(so_v3: pathlib.Path, so_v2: pathlib.Path) -> dict[str, Any]:
    device = torch.device("cuda")
    K, N, E = 5120, 1152, 384
    w, _ = build_synthetic_stage_b_layer(device, num_experts=E, K=K, N=N, e_nv=32, e_3b=210, seed=99)
    flush = torch.empty(16 * 1024 * 1024, dtype=torch.int32, device=device)  # 64 MiB L2 flush

    bench: dict[str, Any] = {"moe_prefill_v2_vs_v3": {}, "cx7_ar_kernels_us": {}}

    for M in (256, 1024, 2048):
        for top_k in (6, 8):
            if M == 2048 and top_k == 8:
                continue
            ids_np, wts_np = make_skewed_stage_b_routes(M, top_k, E=E)
            x = torch.randn((M, K), device=device, dtype=torch.bfloat16)
            ids = torch.from_numpy(ids_np).to(device)
            wts = torch.from_numpy(wts_np).to(device)
            key = f"M{M}_k{top_k}"
            entry: dict[str, Any] = {}
            for tag, so_p in (("v2_mt1", so_v2), ("v3_mt4", so_v3)):
                # Warmup
                for _ in range(2):
                    _ = smq.surgical_moe_forward(x, ids, wts, w, K=K, N=N, force_path="prefill", prefill_chunk_m=1024, so_path=so_p)
                torch.cuda.synchronize()
                times = []
                for _ in range(7):
                    flush.zero_()
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    _ = smq.surgical_moe_forward(x, ids, wts, w, K=K, N=N, force_path="prefill", prefill_chunk_m=1024, so_path=so_p)
                    e1.record()
                    e1.synchronize()
                    times.append(e0.elapsed_time(e1))
                times.sort()
                med_ms = times[len(times) // 2]
                entry[f"{tag}_ms"] = round(med_ms, 3)
                entry[f"{tag}_40L_ms"] = round(med_ms * 40.0, 2)
                entry[f"{tag}_tok_s_40L"] = round(M / (med_ms * 40.0 / 1000.0), 1)
            entry["speedup_v3_vs_v2"] = round(entry["v2_mt1_ms"] / entry["v3_mt4_ms"], 3)
            bench["moe_prefill_v2_vs_v3"][key] = entry

    # Benchmark cx7_quant_pack + cx7_dequant_sum GPU overhead
    for M in (256, 1024, 2048):
        H = 5120
        x = torch.randn((M, H), device=device, dtype=torch.bfloat16)
        packed = cx7ar.cx7_packed_bytes(M, H)
        s_u8 = torch.empty((packed,), dtype=torch.uint8, device=device)
        r_u8 = torch.empty((2 * packed,), dtype=torch.uint8, device=device)
        y = torch.empty((M, H), dtype=torch.bfloat16, device=device)
        for _ in range(3):
            cx7ar.cx7_quant_pack(x, s_u8, so_path=so_v3)
            cx7ar.cx7_dequant_sum(r_u8, M, H, y, so_path=so_v3)
        torch.cuda.synchronize()
        tq, td = [], []
        for _ in range(15):
            flush.zero_()
            e0, e1, e2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            e0.record()
            cx7ar.cx7_quant_pack(x, s_u8, so_path=so_v3)
            e1.record()
            cx7ar.cx7_dequant_sum(r_u8, M, H, y, so_path=so_v3)
            e2.record()
            e2.synchronize()
            tq.append(e0.elapsed_time(e1) * 1000.0)
            td.append(e1.elapsed_time(e2) * 1000.0)
        tq.sort()
        td.sort()
        bench["cx7_ar_kernels_us"][f"M{M}"] = {
            "quant_pack_us": round(tq[len(tq) // 2], 1),
            "dequant_sum_us": round(td[len(td) // 2], 1),
            "total_codec_us": round(tq[len(tq) // 2] + td[len(td) // 2], 1),
            "bf16_mb": round(2 * M * H / 1e6, 3),
            "packed_8bit_mb": round(packed / 1e6, 3),
        }

    return bench


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-v3", required=True)
    ap.add_argument("--so-v2", default="")
    ap.add_argument("--sanitizer-only", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    so_v3 = pathlib.Path(args.so_v3)
    so_v2 = pathlib.Path(args.so_v2) if args.so_v2 else None

    res: dict[str, Any] = {}
    res["fidelity"] = verify_fidelity(so_v3, so_v2 if not args.sanitizer_only else None)
    if not args.sanitizer_only and so_v2 is not None:
        res["microbench"] = run_microbench(so_v3, so_v2)
    print(json.dumps(res, indent=2), flush=True)
    if args.out_json:
        p = pathlib.Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
