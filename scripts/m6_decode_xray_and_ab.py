#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M6-1 Decode Latency X-Ray & Low-Risk Lever A/B
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Supports:
  1. Running the standardized M5/M6 decode benchmark (c=1, 2, 4, 5) + 3/3 greedy SHA-256 parity.
  2. Triggering vLLM built-in torch/CUPTI profiler (/start_profile -> generate -> /stop_profile)
     to capture steady-state PIECEWISE CUDA-graphed decode steps (M=6 with DSpark, M=1 without).
  3. Parsing the resulting CUPTI Chrome trace (.pt.trace.json.gz) into exact per-step ms across
     Carbon Directive M6-1's 6 categories:
       (a) SurgicalHybridMoE
       (b) Sparse MLA + Indexer + wo_a
       (c) MXFP8 Linears + SharedExperts + Norms/Gate
       (d) mHC TileLang
       (e) 80x NCCL Dual-Rail all_reduce + 2x Engram all_gather
       (f) Breakable CG eager-break dispatch & host/CPU gaps (wall - active GPU union)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import m4_bench_and_r1_kl as m4  # noqa: E402


def post_empty(url: str, body: dict[str, Any] | None = None, timeout: float = 120.0) -> int:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return int(resp.status)


def capture_host_mem(host: str) -> dict[str, Any]:
    out = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", host, "free -m | awk 'NR==2{print $2,$3,$4,$6,$7} NR==3{print $2,$3,$4}'"],
        text=True,
    ).strip().splitlines()
    mem = [int(x) for x in out[0].split()]
    swp = [int(x) for x in out[1].split()]
    return {
        "mem_total_mib": mem[0],
        "mem_used_mib": mem[1],
        "mem_avail_mib": mem[4],
        "mem_avail_gib": round(mem[4] / 1024.0, 3),
        "swap_used_mib": swp[1],
    }


def run_greedy_3of3(base_url: str, model: str) -> dict[str, Any]:
    hashes = []
    texts = []
    det_prompt = "Write a concise 4-line Python function implementing binary search on a sorted list."
    for _ in range(3):
        rd = m4.http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": det_prompt}],
                "max_tokens": 128,
                "temperature": 0.0,
                "seed": 12345,
                "chat_template_kwargs": {"thinking": False},
            },
        )
        txt = rd["choices"][0]["message"]["content"] or ""
        texts.append(txt)
        hashes.append(hashlib.sha256(txt.encode("utf-8")).hexdigest())
    return {
        "hashes": hashes,
        "exact_match_3of3": len(set(hashes)) == 1 and len(texts[0]) > 20,
        "sha256": hashes[0],
    }


def classify_kernel(name: str) -> str:
    n = name.lower()
    # (a) SurgicalHybridMoE
    if any(k in n for k in ("surgical::", "hybrid_", "moe_prefill", "prefill_group_routes", "prefill_prep_act", "prefill_post_", "prefill_reduce_topk")):
        return "a_surgical_hybrid_moe"
    # (e) NCCL all_reduce / all_gather + Engram
    if any(k in n for k in ("nccl", "allreduce", "all_reduce", "allgather", "all_gather", "engram", "_dequant_fp8_ue8m0_to_bf16", "_hash_ids_kernel")):
        return "e_nccl_ar_and_engram"
    # (d) mHC TileLang / Triton
    if any(k in n for k in ("mhc", "hc_collapse", "hc_expand", "sinkhorn", "boundary_all_reduce", "hc_prenorm")):
        return "d_mhc_tilelang"
    # (c-early) MXFP8 / FP8 / BF16 Linears & SharedExperts (MUST precede flashinfer sparse_mla!)
    if any(k in n for k in ("mxfp8", "devicegemm", "cutlass_80_wmma", "splitkreduce", "sm120_fp8_fp4_gemm", "deep_gemm::sm120_fp8")):
        return "c_mxfp8_linears_shared_misc"
    # (b) Sparse MLA + Indexer + wo_a + KV cache + RoPE + FlashMLA/FlashInfer
    if any(
        k in n
        for k in (
            "sparse_mla",
            "flashmla",
            "flash_fwd",
            "fmha",
            "indexer",
            "paged_logits",
            "paged_mqa_logits",
            "candidate",
            "wo_a",
            "swapab",
            "rotary",
            "rope",
            "compress",
            "kv_cache",
            "q_kv_norm",
            "reshape_and_cache",
            "concat_and_cache",
            "topk_index",
            "fast_topk",
            "persistent_topk",
            "global_topk",
            "mask_candidates",
            "sparse_attn",
            "merge_attn",
            "splitk_attn",
            "batch_mla",
            "batch_prefill",
            "batch_decode",
            "attention",
            "attn",
        )
    ):
        return "b_sparse_mla_indexer_woa"
    # (c) MXFP8 Linears + SharedExperts + Gate + Norms + Activations + DSpark MXFP4
    return "c_mxfp8_linears_shared_misc"


def union_duration_us(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ivs = sorted(intervals)
    cur_s, cur_e = ivs[0]
    total = 0.0
    for s, e in ivs[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def analyze_cupti_trace(trace_path: pathlib.Path) -> dict[str, Any]:
    """Parse a PyTorch CUPTI Chrome trace (.json or .json.gz) into per-step breakdown."""
    opener = gzip.open if str(trace_path).endswith(".gz") else open
    with opener(trace_path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])

    gpu_events: list[dict[str, Any]] = []
    cpu_step_events: list[dict[str, Any]] = []
    graph_launch_events: list[dict[str, Any]] = []
    stream_sync_events: list[dict[str, Any]] = []

    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", ""))
        dur = float(ev.get("dur", 0.0))
        ts = float(ev.get("ts", 0.0))
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu_events.append({"name": name, "cat": cat, "ts": ts, "dur": dur, "tid": ev.get("tid")})
        elif cat == "cuda_runtime":
            if "cudaGraphLaunch" in name:
                graph_launch_events.append({"name": name, "ts": ts, "dur": dur})
            elif "Sync" in name or "Synchronize" in name:
                stream_sync_events.append({"name": name, "ts": ts, "dur": dur})
        elif "ProfilerStep" in name or "execute_model" in name:
            cpu_step_events.append({"name": name, "ts": ts, "dur": dur})

    if not gpu_events:
        return {"error": "no_gpu_events_found", "trace_path": str(trace_path)}

    # Segment trace into decode steps using moe_hybrid_gate_up_sm121_kernel occurrences:
    # Each 40L Target forward executes exactly 40 calls of surgical::moe_hybrid_gate_up_sm121_kernel!
    route_events = sorted(
        [e for e in gpu_events if "moe_hybrid_gate_up_sm121" in e["name"].lower()],
        key=lambda x: x["ts"],
    )
    num_full_steps = len(route_events) // 40

    # Find exact step windows [step_start_ts, step_end_ts] using consecutive steps' L0 gate_up events
    gpu_events.sort(key=lambda x: x["ts"])
    if num_full_steps >= 2:
        step_starts = [route_events[s * 40]["ts"] for s in range(num_full_steps)]
        win_start = step_starts[0]
        win_end = step_starts[-1]
        n_steps = num_full_steps - 1
    else:
        win_start = gpu_events[0]["ts"]
        win_end = max(e["ts"] + e["dur"] for e in gpu_events)
        n_steps = max(1, num_full_steps)

    win_gpu = [e for e in gpu_events if e["ts"] >= win_start and (e["ts"] + e["dur"]) <= win_end]
    total_wall_ms = (win_end - win_start) / 1000.0
    step_wall_ms = total_wall_ms / max(1, n_steps)

    # Also compute exact per-step wall intervals
    per_step_wall_ms = []
    if num_full_steps >= 2:
        for s in range(num_full_steps - 1):
            per_step_wall_ms.append(round((step_starts[s + 1] - step_starts[s]) / 1000.0, 3))

    # Classify kernels & compute both summed duration and non-overlapping GPU busy union
    cat_sum_us: dict[str, float] = defaultdict(float)
    cat_count: dict[str, int] = defaultdict(int)
    cat_intervals: dict[str, list[tuple[float, float]]] = defaultdict(list)
    kernel_agg: dict[str, list[Any]] = {}
    all_intervals: list[tuple[float, float]] = []
    nccl_ar_us = 0.0
    nccl_ar_cnt = 0
    nccl_ag_us = 0.0
    nccl_ag_cnt = 0

    for e in win_gpu:
        c = classify_kernel(e["name"])
        cat_sum_us[c] += e["dur"]
        cat_count[c] += 1
        cat_intervals[c].append((e["ts"], e["ts"] + e["dur"]))
        all_intervals.append((e["ts"], e["ts"] + e["dur"]))

        k_short = re.sub(r"\s+", " ", e["name"])[:110]
        rec = kernel_agg.get(k_short)
        if rec is None:
            kernel_agg[k_short] = [c, 1, e["dur"]]
        else:
            rec[1] += 1
            rec[2] += e["dur"]

        nl = e["name"].lower()
        if "nccl" in nl and "allreduce" in nl:
            nccl_ar_us += e["dur"]
            nccl_ar_cnt += 1
        elif "nccl" in nl and "allgather" in nl:
            nccl_ag_us += e["dur"]
            nccl_ag_cnt += 1

    gpu_busy_ms_per_step = union_duration_us(all_intervals) / 1000.0 / max(1, n_steps)
    gpu_idle_gap_ms_per_step = max(0.0, step_wall_ms - gpu_busy_ms_per_step)

    # Compute CUDA graph launches & host syncs per step inside window
    win_gl = [e for e in graph_launch_events if win_start <= e["ts"] <= win_end]
    win_sync = [e for e in stream_sync_events if win_start <= e["ts"] <= win_end]

    # Top 25 individual GPU kernels by per-step ms
    top_kernels = sorted(
        (
            {
                "kernel": k,
                "category": v[0],
                "calls_per_step": round(v[1] / max(1, n_steps), 2),
                "ms_per_step": round(v[2] / 1000.0 / max(1, n_steps), 3),
                "avg_us": round(v[2] / max(1, v[1]), 2),
            }
            for k, v in kernel_agg.items()
        ),
        key=lambda x: x["ms_per_step"],
        reverse=True,
    )[:30]

    cats_out = {}
    for k in (
        "a_surgical_hybrid_moe",
        "b_sparse_mla_indexer_woa",
        "c_mxfp8_linears_shared_misc",
        "d_mhc_tilelang",
        "e_nccl_ar_and_engram",
    ):
        cats_out[k] = {
            "sum_ms_per_step": round(cat_sum_us[k] / 1000.0 / max(1, n_steps), 3),
            "union_ms_per_step": round(union_duration_us(cat_intervals[k]) / 1000.0 / max(1, n_steps), 3),
            "calls_per_step": round(cat_count[k] / max(1, n_steps), 2),
        }
    cats_out["f_breakable_cg_dispatch_and_gpu_idle_gaps"] = {
        "ms_per_step": round(gpu_idle_gap_ms_per_step, 3),
        "cudaGraphLaunch_calls_per_step": round(len(win_gl) / max(1, n_steps), 2),
        "cudaGraphLaunch_cpu_ms_per_step": round(sum(e["dur"] for e in win_gl) / 1000.0 / max(1, n_steps), 3),
        "cuda_sync_calls_per_step": round(len(win_sync) / max(1, n_steps), 2),
        "cuda_sync_cpu_ms_per_step": round(sum(e["dur"] for e in win_sync) / 1000.0 / max(1, n_steps), 3),
    }

    return {
        "trace_path": str(trace_path),
        "full_steps_measured": n_steps,
        "total_route_group_calls": len(route_events),
        "step_wall_ms_mean": round(step_wall_ms, 3),
        "per_step_wall_ms": per_step_wall_ms,
        "gpu_busy_union_ms_per_step": round(gpu_busy_ms_per_step, 3),
        "gpu_idle_gap_ms_per_step": round(gpu_idle_gap_ms_per_step, 3),
        "nccl_allreduce_calls_per_step": round(nccl_ar_cnt / max(1, n_steps), 2),
        "nccl_allreduce_ms_per_step": round(nccl_ar_us / 1000.0 / max(1, n_steps), 3),
        "nccl_allgather_calls_per_step": round(nccl_ag_cnt / max(1, n_steps), 2),
        "nccl_allgather_ms_per_step": round(nccl_ag_us / 1000.0 / max(1, n_steps), 3),
        "categories": cats_out,
        "top_30_kernels": top_kernels,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://100.73.4.119:18401")
    ap.add_argument("--model", default="dsv41-surgical-v3")
    ap.add_argument("--mode", choices=["ab", "profile", "parse"], required=True)
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--trace-path", default="")
    ap.add_argument("--profile-tokens", type=int, default=48)
    ap.add_argument("--with-prefill", action="store_true")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "parse":
        res = analyze_cupti_trace(pathlib.Path(args.trace_path))
        out_path.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return

    if args.mode == "ab":
        mem_pre = {"asus": capture_host_mem("asus"), "msi": capture_host_mem("msi")}
        greedy = run_greedy_3of3(args.base_url, args.model)
        decode = m4.run_decode_benchmarks(args.base_url, args.model)
        prefill = m4.run_prefill_benchmarks(args.base_url, args.model) if args.with_prefill else None
        mem_post = {"asus": capture_host_mem("asus"), "msi": capture_host_mem("msi")}
        res = {
            "label": args.label,
            "mem_pre": mem_pre,
            "mem_post": mem_post,
            "greedy_3of3": greedy,
            "decode": decode,
        }
        if prefill is not None:
            res["prefill"] = prefill
        out_path.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return

    if args.mode == "profile":
        # Warmup 1 short request so prefix / JIT / CUDA graphs are hot
        _ = m4.http_json(
            f"{args.base_url}/v1/chat/completions",
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "Say OK."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "chat_template_kwargs": {"thinking": False},
            },
        )
        post_empty(
            f"{args.base_url}/start_profile",
            {"profile_prefix": args.label, "delay_iterations": 2, "max_iterations": 8},
        )
        r = m4.stream_chat_ttft_and_tps(
            args.base_url,
            args.model,
            [
                {
                    "role": "user",
                    "content": (
                        f"[profile-{args.label}-{int(time.time())}] "
                        "Explain Blackwell SM121 warp scheduling, memory coalescing, and tensor core pipelines in detail."
                    ),
                }
            ],
            max_tokens=args.profile_tokens,
            temperature=0.0,
            seed=42,
            extra={"chat_template_kwargs": {"thinking": False}},
        )
        post_empty(f"{args.base_url}/stop_profile")
        res = {"label": args.label, "profile_req": {k: v for k, v in r.items() if k not in ("content", "reasoning")}}
        out_path.write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
