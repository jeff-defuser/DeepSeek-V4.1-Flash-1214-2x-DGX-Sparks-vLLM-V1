#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M4 Full TP=2 Stage-A Sanity, Benchmark & R1 KL Baseline Capture
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Runs against the live 2x Spark TP=2 OpenAI server (asus Rank 0 + msi Rank 1):
  1. Multi-turn text, reasoning_effort='medium', thinking=false, parallel DSML tool-calling
     (including literal `<parameter name=` in markdown non-misfire & NaN guard), and VL OCR vision sanity.
  2. 3/3 greedy determinism (SHA-256 parity across 3 identical temperature=0 runs).
  3. Decode throughput (c=1, 2, 4) + live Prometheus DSpark acceptance rate alpha per tier.
  4. Prefill TTFT (2K / 8K / 32K tokens) with unique non-cached prefix salts.
  5. R1 Stage-A Deterministic Logprob / KL Reference Capture across 10 held-out multi-domain prompts
     (coding, math, EN/CN prose, parallel DSML tool-calling, long-context needle), writing:
       - Full compressed reference archive -> `--eval-out` (e.g. /home/jeff/models/dsv41-eval/r1_stage_a_baseline.json.gz)
       - Compact git-safe manifest + SHA-256 -> `--receipt-dir/r1_stage_a_kl_baseline_manifest.json`
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gzip
import hashlib
import io
import json
import pathlib
import re
import struct
import time
import urllib.error
import urllib.request
import zlib
from typing import Any


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_text(url: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$", line.strip())
        if m:
            k, v = m.group(1), float(m.group(2))
            out[k] = out.get(k, 0.0) + v
    return out


def stream_chat_ttft_and_tps(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    seed: int = 42,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first: float | None = None
    chunks = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=600.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and t_first is None:
                    t_first = time.monotonic()
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
                if c or r:
                    chunks += 1
    t1 = time.monotonic()
    ttft = (t_first - t0) if t_first is not None else (t1 - t0)
    decode_s = max(1e-6, t1 - (t_first if t_first is not None else t0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    comp_toks = int(usage.get("completion_tokens", chunks))
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft, 4),
        "decode_s": round(decode_s, 4),
        "total_s": round(t1 - t0, 4),
        "prefill_tok_s": round(prompt_toks / max(1e-6, ttft), 2),
        "decode_tok_s": round(max(0, comp_toks - 1) / decode_s, 2) if comp_toks > 1 else 0.0,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def make_test_png_base64() -> str:
    """Create a crisp 336x336 RGB PNG (red top half, blue bottom half, white center square) with pure stdlib."""
    w, h = 336, 336
    rows = bytearray()
    for y in range(h):
        rows.append(0)  # PNG filter type 0
        for x in range(w):
            if 112 <= x < 224 and 112 <= y < 224:
                rows.extend((255, 255, 255))
            elif y < h // 2:
                rows.extend((220, 30, 30))
            else:
                rows.extend((30, 80, 220))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def run_sanity_checks(base_url: str, model: str) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. Multi-turn conversation (exercises lookback_token_ids across turns!)
    r1 = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "Remember this exact key: SURGICAL-V3-DSV41-9942. Reply ONLY 'STORED'."},
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": False},
        },
    )
    t1_text = r1["choices"][0]["message"]["content"] or ""
    r2 = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "Remember this exact key: SURGICAL-V3-DSV41-9942. Reply ONLY 'STORED'."},
                {"role": "assistant", "content": t1_text},
                {"role": "user", "content": "What was the exact key I asked you to remember? Output ONLY the key."},
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": False},
        },
    )
    t2_text = (r2["choices"][0]["message"]["content"] or "").strip()
    out["multiturn"] = {
        "turn1": t1_text.strip(),
        "turn2": t2_text,
        "key_recalled": "SURGICAL-V3-DSV41-9942" in t2_text,
    }

    # 2. reasoning_effort compatibility check (high native + medium Trap #11 probe)
    r_high = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Compute 17 * 23 and give the integer result."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": "high",
        },
    )
    high_msg = r_high["choices"][0]["message"]
    medium_status = "remapped_200"
    try:
        r_med = http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Compute 17 * 23 and give the integer result."}],
                "max_tokens": 256,
                "temperature": 0.0,
                "chat_template_kwargs": {"reasoning_effort": "medium"},
            },
        )
        med_ok = "391" in (r_med["choices"][0]["message"].get("content") or "")
    except urllib.error.HTTPError as exc:
        medium_status = f"http_{exc.code}_rust_frontend_strict"
        med_ok = False
    out["reasoning_effort"] = {
        "high_ok": "391" in (high_msg.get("content") or ""),
        "high_has_reasoning": bool(high_msg.get("reasoning_content") or high_msg.get("reasoning")),
        "high_content_preview": (high_msg.get("content") or "")[:120],
        "medium_probe_status": medium_status,
        "medium_ok": med_ok,
    }

    # 3. Parallel DSML tool-calling JSON validity
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_node_metrics",
                "description": "Read host telemetry for a DGX Spark node.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hostname": {"type": "string"},
                        "metrics": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["hostname", "metrics"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_nvme_health",
                "description": "Check NVMe free GiB and SMART temperature.",
                "parameters": {
                    "type": "object",
                    "properties": {"hostname": {"type": "string"}, "device": {"type": "string"}},
                    "required": ["hostname", "device"],
                },
            },
        },
    ]
    r_tool = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "In parallel, call get_node_metrics for hostname='asus' with metrics=['mem','swap'] "
                        "AND call check_nvme_health for hostname='msi' with device='/dev/nvme0n1'."
                    ),
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 512,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": False},
        },
    )
    tcalls = r_tool["choices"][0]["message"].get("tool_calls") or []
    parsed_ok = True
    parsed_names = []
    for tc in tcalls:
        fn = tc["function"]
        parsed_names.append(fn["name"])
        try:
            obj = json.loads(fn["arguments"])
            if not isinstance(obj, dict):
                parsed_ok = False
        except Exception:
            parsed_ok = False
    out["parallel_dsml_tool_calls"] = {
        "num_calls": len(tcalls),
        "names": parsed_names,
        "all_valid_json": parsed_ok and len(tcalls) >= 2,
    }

    # 4. Literal `<parameter name=` in markdown must NOT misfire as a tool call
    r_lit = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": 'Do not call any tool. Echo this exact XML snippet in a code block: <parameter name="x">42</parameter>',
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 128,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": False},
        },
    )
    lit_msg = r_lit["choices"][0]["message"]
    out["literal_xml_no_misfire"] = {
        "tool_calls_count": len(lit_msg.get("tool_calls") or []),
        "echoed_literal": '<parameter name="x">42</parameter>' in (lit_msg.get("content") or ""),
        "passed": len(lit_msg.get("tool_calls") or []) == 0,
    }

    # 5. VL Vision sanity (exercises 32L ViT + Aligner + bias_vl + image_sentinel_mask DEAD_ID)
    png_b64 = make_test_png_base64()
    r_vl = http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                        {
                            "type": "text",
                            "text": "Describe the colors of the top half, bottom half, and center square in one short sentence.",
                        },
                    ],
                }
            ],
            "max_tokens": 96,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": False},
        },
    )
    vl_text = (r_vl["choices"][0]["message"]["content"] or "").strip()
    vl_low = vl_text.lower()
    out["vl_vision_sanity"] = {
        "response": vl_text,
        "mentions_red_blue_white": all(c in vl_low for c in ("red", "blue", "white")),
        "prompt_tokens": r_vl.get("usage", {}).get("prompt_tokens", 0),
    }

    # 6. 3/3 Greedy Determinism (SHA-256 parity)
    hashes = []
    texts = []
    det_prompt = "Write a concise 4-line Python function implementing binary search on a sorted list."
    for _ in range(3):
        rd = http_json(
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
    out["greedy_3of3_determinism"] = {
        "hashes": hashes,
        "exact_match_3of3": len(set(hashes)) == 1 and len(texts[0]) > 20,
    }
    return out


def run_decode_benchmarks(base_url: str, model: str) -> dict[str, Any]:
    results: dict[str, Any] = {}
    prompts = [
        "Explain how Linux io_uring SQE/CQE ring buffers avoid syscall overhead for high-IOPS O_DIRECT NVMe reads, with a clean C11 code sketch.",
        "Implement a thread-safe LRU cache in Python with O(1) get and put operations, explaining each invariant clearly.",
        "Derive the closed-form time complexity and recurrence for parallel prefix sum (Blelloch scan) across warps on a GPU.",
        "Compare RoCEv2 dual-rail RDMA all-reduce against ring all-reduce for 2-node tensor parallelism with 200GbE ConnectX-7 NICs.",
    ]

    for conc in (1, 2, 4, 5):
        m0 = parse_prometheus_metrics(http_text(f"{base_url}/metrics"))
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [
                ex.submit(
                    stream_chat_ttft_and_tps,
                    base_url,
                    model,
                    [{"role": "user", "content": f"[run-c{conc}-req{i}-ts{int(t0)}] {prompts[i % len(prompts)]}"}],
                    max_tokens=192 if conc <= 4 else 96,
                    temperature=0.0,
                    seed=100 + i,
                    extra={"chat_template_kwargs": {"thinking": False}},
                )
                for i in range(conc)
            ]
            per_req = [f.result() for f in futs]
        wall_s = time.monotonic() - t0
        m1 = parse_prometheus_metrics(http_text(f"{base_url}/metrics"))

        total_comp = sum(r["completion_tokens"] for r in per_req)
        agg_tps = total_comp / max(1e-6, wall_s)
        mean_req_tps = sum(r["decode_tok_s"] for r in per_req) / len(per_req)

        # Extract DSpark spec_decode acceptance metrics delta
        d_drafts = m1.get("vllm:spec_decode_num_drafts_total", 0.0) - m0.get("vllm:spec_decode_num_drafts_total", 0.0)
        d_draft_toks = m1.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - m0.get(
            "vllm:spec_decode_num_draft_tokens_total", 0.0
        )
        d_acc_toks = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m0.get(
            "vllm:spec_decode_num_accepted_tokens_total", 0.0
        )
        alpha = (d_acc_toks / d_draft_toks) if d_draft_toks > 0 else 0.0
        avg_k = (d_draft_toks / d_drafts) if d_drafts > 0 else 0.0
        mean_accepted_len = (1.0 + d_acc_toks / d_drafts) if d_drafts > 0 else 1.0

        results[f"c{conc}"] = {
            "concurrency": conc,
            "total_completion_tokens": total_comp,
            "wall_s": round(wall_s, 3),
            "aggregate_tok_s": round(agg_tps, 2),
            "per_stream_mean_decode_tok_s": round(mean_req_tps, 2),
            "mean_ttft_s": round(sum(r["ttft_s"] for r in per_req) / len(per_req), 4),
            "dspark_num_drafts": int(round(d_drafts)),
            "dspark_num_draft_tokens": int(round(d_draft_toks)),
            "dspark_num_accepted_tokens": int(round(d_acc_toks)),
            "dspark_effective_k": round(avg_k, 2),
            "dspark_acceptance_rate_alpha": round(alpha, 4),
            "dspark_mean_tokens_per_step": round(mean_accepted_len, 3),
        }
    return results


def run_prefill_benchmarks(base_url: str, model: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    base_para = (
        "Systems telemetry block: NVMe queue depth, RoCEv2 MTU 9000 dual-rail bandwidth, "
        "Blackwell TensorCore warp scheduling, sparse indexer top-k selection, and memory coalescing. "
    )
    # ~52 tokens per repeat; target exact ~2K, ~8K, ~32K uncached prompts
    salt_base = int(time.time())
    for label, target_toks in (("2K", 2048), ("8K", 8192), ("32K", 32768)):
        reps = max(1, target_toks // 52)
        chunks = [f"Record {salt_base + target_toks}-{i}: {base_para}" for i in range(reps)]
        prompt = "\n".join(chunks) + "\n\nRespond with ONLY the single word 'OK'."
        r = stream_chat_ttft_and_tps(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=8,
            temperature=0.0,
            seed=42,
            extra={"chat_template_kwargs": {"thinking": False}},
        )
        out[label] = {
            "prompt_tokens": r["prompt_tokens"],
            "ttft_s": r["ttft_s"],
            "prefill_tok_s": r["prefill_tok_s"],
            "reply": r["content"].strip()[:40],
        }
    return out


def build_r1_eval_prompts() -> list[dict[str, Any]]:
    """Held-out 10-prompt multi-domain suite for R1 Stage-A -> Stage-B KL-divergence comparison."""
    needle_filler_8k = "\n".join(
        f"Log entry {i:04d}: cluster sensor nominal voltage 1.02V temperature 42C rail-A active."
        for i in range(340)
    )
    needle_8k = (
        f"{needle_filler_8k[:len(needle_filler_8k)//2]}\n"
        "CRITICAL AUDIT CODE: ORBITAL-COBALT-77419 (verified by sector 9).\n"
        f"{needle_filler_8k[len(needle_filler_8k)//2:]}\n\n"
        "What is the exact CRITICAL AUDIT CODE hidden in the log above, and which sector verified it?"
    )
    needle_filler_24k = "\n".join(
        f"Telemetry frame {i:05d}: queue_depth=32 bandwidth=24.5GBps swap_mib=0.0 status=GREEN."
        for i in range(1100)
    )
    needle_24k = (
        f"{needle_filler_24k[:len(needle_filler_24k)*2//3]}\n"
        "ARCHIVAL BEACON TOKEN: HELIOS-QUARTZ-58203 (timestamp 2026-12-15T08:15Z).\n"
        f"{needle_filler_24k[len(needle_filler_24k)*2//3:]}\n\n"
        "Extract the exact ARCHIVAL BEACON TOKEN and its timestamp from the telemetry frames."
    )
    return [
        {
            "id": "code_cuda_01",
            "domain": "coding",
            "prompt": "Write a minimal CUDA C++ warp-level reduction function using __shfl_xor_sync for float32 sum and explain why it needs no shared memory.",
        },
        {
            "id": "code_python_02",
            "domain": "coding",
            "prompt": "Implement a deterministic Python function that merges overlapping half-open integer intervals [start, end) in O(n log n) time, including edge cases.",
        },
        {
            "id": "math_nt_03",
            "domain": "math",
            "prompt": "Prove that there are infinitely many primes congruent to 3 modulo 4. Keep the proof rigorous and concise.",
        },
        {
            "id": "math_comb_04",
            "domain": "math",
            "prompt": "Find the number of binary strings of length 10 that contain no two consecutive 1s, and justify using a recurrence.",
        },
        {
            "id": "prose_zh_05",
            "domain": "chinese_prose",
            "prompt": "请用平实、清晰的技术语言说明为什么在统一内存架构上使用 O_DIRECT 加载大模型权重可以避免页缓存挤占与 swap 抖动。",
        },
        {
            "id": "prose_en_06",
            "domain": "english_prose",
            "prompt": "Summarize the key engineering tradeoffs between 3-bit trellis quantization and 4-bit block-scaled floating point quantization for Mixture-of-Experts decode.",
        },
        {
            "id": "tool_json_07",
            "domain": "tool_calling",
            "prompt": 'Return ONLY a valid JSON object matching {"plan_id": str, "steps": [{"host": str, "action": str, "timeout_s": int}]} describing a 3-step two-node health check for hosts "asus" and "msi".',
        },
        {
            "id": "tool_sql_08",
            "domain": "tool_calling",
            "prompt": 'Return ONLY a valid JSON object matching {"query": str, "params": [str], "readonly": bool} for fetching the top 5 slowest queries from a PostgreSQL pg_stat_statements table.',
        },
        {
            "id": "longctx_8k_09",
            "domain": "long_context",
            "prompt": needle_8k,
        },
        {
            "id": "longctx_24k_10",
            "domain": "long_context",
            "prompt": needle_24k,
        },
    ]


def capture_r1_baseline(
    base_url: str,
    model: str,
    eval_out: pathlib.Path,
    manifest_out: pathlib.Path,
    *,
    max_tokens: int = 128,
    top_logprobs: int = 20,
) -> dict[str, Any]:
    prompts = build_r1_eval_prompts()
    records = []
    total_gen_tokens = 0
    for item in prompts:
        t0 = time.monotonic()
        resp = http_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": item["prompt"]}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "seed": 42,
                "logprobs": True,
                "top_logprobs": top_logprobs,
                "chat_template_kwargs": {"thinking": False},
            },
            timeout=600.0,
        )
        dt = time.monotonic() - t0
        choice = resp["choices"][0]
        content = choice["message"]["content"] or ""
        lp_content = (choice.get("logprobs") or {}).get("content") or []
        steps = []
        for pos, entry in enumerate(lp_content):
            steps.append(
                {
                    "pos": pos,
                    "token": entry["token"],
                    "logprob": round(float(entry["logprob"]), 6),
                    "top_logprobs": [
                        [tl["token"], round(float(tl["logprob"]), 6)]
                        for tl in (entry.get("top_logprobs") or [])
                    ],
                }
            )
        total_gen_tokens += len(steps)
        records.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "prompt_sha256": hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest(),
                "prompt": item["prompt"],
                "response": content,
                "response_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "prompt_tokens": int((resp.get("usage") or {}).get("prompt_tokens", 0)),
                "completion_tokens": len(steps),
                "elapsed_s": round(dt, 3),
                "mean_chosen_logprob": round(
                    sum(s["logprob"] for s in steps) / max(1, len(steps)), 6
                ),
                "steps": steps,
            }
        )

    payload = {
        "schema_version": "surgical-v3-r1-kl-baseline-v1",
        "stage": "Stage-A (Lossless 1214 Spine + DSpark MXFP4 + NVMe FP8 Engram + 3.0b MUL1 Experts)",
        "model": model,
        "top_logprobs": top_logprobs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "num_prompts": len(records),
        "total_reference_positions": total_gen_tokens,
        "records": records,
    }
    raw_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(eval_out, "wb", compresslevel=6) as gz:
        gz.write(raw_json)
    gz_bytes = eval_out.read_bytes()
    gz_sha256 = hashlib.sha256(gz_bytes).hexdigest()
    raw_sha256 = hashlib.sha256(raw_json).hexdigest()

    # Check needle recalls & JSON validity on R1 records
    needle_8k_ok = "ORBITAL-COBALT-77419" in records[8]["response"]
    needle_24k_ok = "HELIOS-QUARTZ-58203" in records[9]["response"]
    compact_manifest = {
        "schema_version": payload["schema_version"],
        "stage": payload["stage"],
        "model": model,
        "archive_path_on_msi": str(eval_out),
        "archive_size_bytes": len(gz_bytes),
        "archive_gzip_sha256": gz_sha256,
        "raw_json_sha256": raw_sha256,
        "top_logprobs": top_logprobs,
        "num_prompts": len(records),
        "total_reference_positions": total_gen_tokens,
        "needle_8k_recalled": needle_8k_ok,
        "needle_24k_recalled": needle_24k_ok,
        "per_prompt_summary": [
            {
                "id": r["id"],
                "domain": r["domain"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "mean_chosen_logprob": r["mean_chosen_logprob"],
                "response_sha256": r["response_sha256"],
                "response_preview": r["response"][:120],
            }
            for r in records
        ],
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(compact_manifest, indent=2, ensure_ascii=False))
    return compact_manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://10.1.1.10:18401")
    ap.add_argument("--model", default="dsv41-surgical-v3")
    ap.add_argument("--receipt-dir", type=pathlib.Path, required=True)
    ap.add_argument("--eval-out", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-eval/r1_stage_a_baseline.json.gz"))
    ap.add_argument("--skip-r1", action="store_true")
    args = ap.parse_args()

    args.receipt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    print("=== [1/4] Running Sanity, Multi-Turn, Tool-Calling, VL Vision & 3/3 Determinism ===")
    sanity = run_sanity_checks(args.base_url, args.model)
    (args.receipt_dir / "m4_sanity_receipt.json").write_text(json.dumps(sanity, indent=2, ensure_ascii=False))
    print(json.dumps(sanity, indent=2, ensure_ascii=False))

    print("=== [2/4] Running Decode Benchmarks (c=1, 2, 4) + DSpark Acceptance Rate ===")
    decode = run_decode_benchmarks(args.base_url, args.model)
    (args.receipt_dir / "m4_decode_bench_receipt.json").write_text(json.dumps(decode, indent=2))
    print(json.dumps(decode, indent=2))

    print("=== [3/4] Running Prefill TTFT Benchmarks (2K / 8K / 32K) ===")
    prefill = run_prefill_benchmarks(args.base_url, args.model)
    (args.receipt_dir / "m4_prefill_bench_receipt.json").write_text(json.dumps(prefill, indent=2))
    print(json.dumps(prefill, indent=2))

    r1_manifest = None
    if not args.skip_r1:
        print("=== [4/4] Capturing R1 Stage-A Deterministic Logprob / KL Reference Baseline ===")
        r1_manifest = capture_r1_baseline(
            args.base_url,
            args.model,
            args.eval_out,
            args.receipt_dir / "r1_stage_a_kl_baseline_manifest.json",
        )
        print(json.dumps(r1_manifest, indent=2, ensure_ascii=False))

    print(f"M4_BENCH_AND_R1_COMPLETE in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
