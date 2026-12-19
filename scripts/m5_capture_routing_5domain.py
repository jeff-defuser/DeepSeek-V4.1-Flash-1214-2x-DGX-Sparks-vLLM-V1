#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M5 Balanced 5-Domain Expert Routing Capture Driver
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Drives a balanced 5-domain calibration workload against the live 40-layer Stage-A TP=2
cluster (with zero-overhead GPU [40, 384] hit + router-weight-mass accumulation enabled)
and snapshots exact per-domain [40, 384] tensors without restarting the server:
  1. coding          — CUDA/C++, Python/Rust SWE, SQL/ETL, HTML/JS, debugging & forensics
  2. math            — Number theory, combinatorics, linear algebra, analysis, SMT/proofs
  3. bilingual_prose — Balanced Chinese (中文) + English technical prose & explanations
  4. dsml_tools      — Parallel DSML tool-calling schemas, multi-tool turns & JSON ops
  5. long_context    — 8K, 16K & 32K long-context documents + needle retrieval & synthesis
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import subprocess
import time
import urllib.request
from typing import Any


def http_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send_control_cmd(
    base_url: str,
    model: str,
    rank0_host: str,
    host_capture_dir: str,
    seq: int,
    action: str,
    domain: str | None = None,
) -> dict[str, Any]:
    """Write cmd.txt on Rank-0 host, trigger 1 minimal forward step, and await ack."""
    token = f"{seq}:{action}" if domain is None else f"{seq}:{action}:{domain}"
    ack_file = f"{host_capture_dir}/ack_{seq}_rank0.json"
    subprocess.run(
        [
            "ssh",
            "-o",
            "ConnectTimeout=15",
            rank0_host,
            f"mkdir -p {host_capture_dir} && rm -f {ack_file} && printf '%s\\n' '{token}' > {host_capture_dir}/cmd.txt",
        ],
        check=True,
    )
    # Trigger a single tiny forward pass so pre-Layer-0 eager break polls cmd.txt BEFORE computing layers!
    http_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": f"ping {seq}"}],
            "max_tokens": 1,
            "temperature": 0.0,
            "chat_template_kwargs": {"thinking": False},
        },
        timeout=120.0,
    )
    for _ in range(30):
        res = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=15", rank0_host, f"cat {ack_file} 2>/dev/null || true"],
            capture_output=True,
            text=True,
            check=True,
        )
        if res.stdout.strip():
            return json.loads(res.stdout.strip())
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for routing capture ack: {token}")


def build_five_domain_workloads() -> dict[str, list[dict[str, Any]]]:
    """Build balanced 5-domain calibration requests covering diverse prefill + decode distributions."""
    # --- 1. Coding / SWE / Systems / ETL / Frontend / Forensics ---
    cuda_code_ctx = "\n".join(
        [
            "// Context snippet: Warp-specialized SM121a MoE GEMM tile scheduler",
            "template <int BM, int BN, int BK> __global__ void gemm_kernel(const int8_t* A, const int8_t* B, half* C, int M, int N, int K) {",
            "  __shared__ int8_t sA[BM * BK], sB[BN * BK];",
            "  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;",
            "  for (int kb = 0; kb < K; kb += BK) { /* cp.async.cg + XOR swizzle + mma.sync.m16n8k32 */ }",
            "}",
        ]
        * 18
    )
    py_repo_ctx = "\n".join(
        [
            "class ShardedRingBuffer:",
            "    def __init__(self, capacity: int, align: int = 4096):",
            "        self.capacity = capacity; self.align = align; self.head = 0; self.tail = 0",
            "    def enqueue(self, payload: bytes) -> int:",
            "        if len(payload) > self.capacity: raise ValueError('oversized')",
            "        pos = self.tail; self.tail = (self.tail + len(payload)) % self.capacity; return pos",
        ]
        * 20
    )
    coding_reqs = [
        {
            "messages": [{"role": "user", "content": f"{cuda_code_ctx}\n\nWrite a complete CUDA C++ kernel implementing a 16-bit Viterbi dynamic programming decoder with 16384 states using shared memory ping-pong buffers and explain bank-conflict avoidance."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": f"{py_repo_ctx}\n\nRefactor ShardedRingBuffer to be lock-free single-producer single-consumer with memory-mapped O_DIRECT backing, full type annotations, and pytest property tests."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Write a production Rust async TCP reverse proxy with bounded backpressure, graceful SIGTERM draining, and Prometheus latency histograms using tokio."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Write a PostgreSQL migration and recursive CTE query that detects cycles in a DAG of build tasks, computes critical-path durations, and prevents deadlocks under concurrent updates."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Implement a zero-dependency TypeScript virtualized table component with sticky headers, keyboard navigation, ARIA roles, and 60fps scroll recycling for 100k rows."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Write a C11 Linux io_uring file scanner that opens files with O_DIRECT, aligns buffers with posix_memalign(4096), batches 128 SQEs, and computes SHA-256 checksums without touching page cache."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Debug a subtle race condition in a multi-GPU NCCL all_reduce pipeline where CUDA stream capture reuses a pinned host buffer before cudaEventSynchronize completes. Provide the exact root cause and fix."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Write a Python ELF binary parser (pure stdlib struct) that extracts dynamic symbols, DT_RUNPATH, PT_LOAD alignments, and verifies PIE/RELRO/NX security flags."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Design a clean Python Z3 SMT verification harness that proves an integer interval allocator has no overlapping allocations and preserves 4096-byte alignment invariants."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Write a Go CLI tool that streams safetensors headers over HTTP Range requests with exponential backoff, verifies byte-offset monotonicity, and exports a JSON manifest."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Implement an LLVM-style SSA dominator tree builder (Lengauer-Tarjan or Cooper-Harvey-Kennedy iterative algorithm) in C++20 with unit tests."}],
            "max_tokens": 256,
        },
        {
            "messages": [{"role": "user", "content": "Explain and implement a cache-oblivious matrix transpose and blocked Walsh-Hadamard transform in C++ with AVX2/NEON intrinsics."}],
            "max_tokens": 256,
        },
    ]

    # --- 2. Math (Number Theory, Combinatorics, Linear Algebra, Analysis, Probability, Optimization) ---
    math_reqs = [
        {"messages": [{"role": "user", "content": "Prove that for every prime p > 3, p^2 - 1 is divisible by 24, and generalize the exact highest power of 2 and 3 dividing p^(2^k) - 1."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Derive the eigenvalues, singular values, and determinant of the normalized Sylvester Walsh-Hadamard matrix H_n / sqrt(n) for n = 2^m, and prove it is symmetric and orthogonal."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Solve the constrained convex optimization problem: minimize sum_i w_i * d(b_i) subject to sum_i c(b_i) <= B and discrete b_i in {2, 3, 4.5}, using Lagrangian relaxation and greedy marginal-gain water-filling."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Prove the Cauchy-Schwarz inequality, Holder's inequality, and Minkowski's inequality in L^p spaces, stating exact equality conditions for each."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Find the closed-form generating function and asymptotic growth of the number of Dyck paths of semilength n avoiding three consecutive up-steps."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Compute the exact expectation and variance of the number of distinct coupons collected after k draws with replacement from a non-uniform Zipf distribution over N items."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Prove that every finite subgroup of the multiplicative group of a field is cyclic, and apply this to count primitive roots modulo p^k."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Derive the Bellman optimality equations for finite-horizon Viterbi dynamic programming on a 16-bit trellis with 2-bit shift transitions, and prove global optimality of the backtracking path."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Evaluate the improper integral int_0^inf (sin(x)/x)^2 dx using Parseval's theorem and independently via contour integration."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Prove the spectral theorem for real symmetric matrices and use it to derive the Eckart-Young-Mirsky low-rank approximation bound in Frobenius norm."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Analyze the convergence rate of Sinkhorn-Knopp matrix scaling on strictly positive matrices using Hilbert's projective metric."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "In a speculative decoding draft-verify chain with acceptance probability alpha per draft token and draft depth k, derive the exact expected accepted tokens per step E[L(k, alpha)] and its derivative with respect to alpha."}], "max_tokens": 256},
    ]

    # --- 3. Bilingual CN/EN Technical & General Prose ---
    zh_ctx = (
        "在现代大模型推理系统中，内存带宽与容量边界往往比单纯的算力指标更早成为瓶颈。"
        "当参数规模达到数百亿甚至数千亿时，混合专家架构通过稀疏路由显著降低单步活跃参数量，"
        "但全量常驻权重依然对统一内存或显存提出严格约束。"
    ) * 16
    en_ctx = (
        "Modern datacenter and desktop AI workstations increasingly rely on unified memory pools, "
        "RDMA interconnects, and NVMe streaming hierarchies to serve sparse Mixture-of-Experts models "
        "without compromising backbone precision or inducing swap thrashing. "
    ) * 16
    bilingual_reqs = [
        {"messages": [{"role": "user", "content": f"{zh_ctx}\n\n请详细阐述稀疏混合专家模型（MoE）中分层混合精度量化（如热专家 FP4、温专家 3-bit、冷尾专家 2-bit）的设计依据、误差上界和工程风险。"}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "请用平实清晰的技术中文对比 RoCEv2 双轨 200GbE RDMA 与单轨以太网在双节点张量并行（TP=2）推理中的尾延迟差异及调优要点。"}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "请分析中文与英文在子词分词（BPE）粒度、N-gram 查表命中率以及长文本注意力稀疏模式上的主要差异。"}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "请撰写一份面向系统架构师的 NVMe io_uring 异步预取设计评审文档，涵盖队列深度、O_DIRECT 扇区对齐、热点缓存淘汰策略与 APST 休眠唤醒延迟。"}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "请解释为什么在大型语言模型的长上下文推理中，压缩 KV 缓存（如 MLA 与稀疏索引器）能够将百万级上下文显存占用从数十 GB 压低到数 GB。"}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "请用通俗但准确的中文介绍中国古代水利工程（如都江堰）的流体力学原理及其对现代可持续基础设施设计的启示。"}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": f"{en_ctx}\n\nWrite a clear, structured architecture review explaining why keeping attention projections, shared experts, lm_head, and speculative drafter weights lossless while water-filling routed experts yields strictly better KL divergence per gigabyte."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Explain the operational differences between Linux page-cache buffered I/O, mmap, and O_DIRECT with io_uring on unified-memory ARM64+GPU workstations, and why zero swap growth is critical for tail latency."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Write a concise post-mortem engineering report analyzing a distributed inference OOM incident caused by glibc malloc arena fragmentation after weight post-processing, including root cause, telemetry evidence, and remediation."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Compare speculative decoding using a lightweight 3-layer multi-token drafter against standard autoregressive decoding across batch sizes c=1, 2, 4, and 8 on memory-bandwidth-bound hardware."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Translate the following technical concepts cleanly between English and Chinese, providing precise engineering definitions for each: tail-biting trellis quantization, piecewise CUDA graph capture, roof-line arithmetic intensity, and common random numbers."}], "max_tokens": 256},
        {"messages": [{"role": "user", "content": "Write a technical guide on designing reproducible ML systems benchmarks: cold-L2 cache flushing, fixed GPU clock locks, confidence intervals, and preventing silent kernel fallbacks."}], "max_tokens": 256},
    ]

    # --- 4. Parallel DSML Tool-Calling & Structured Agentic Trajectories ---
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_cluster_metrics",
                "description": "Read CPU, GPU, unified RAM, swap, and RDMA counters for a cluster node.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "host": {"type": "string"},
                        "subsystems": {"type": "array", "items": {"type": "string"}},
                        "window_s": {"type": "integer"},
                    },
                    "required": ["host", "subsystems"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_nvme_device",
                "description": "Inspect NVMe SMART health, free space, APST latency, and queue stats.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "host": {"type": "string"},
                        "device": {"type": "string"},
                        "include_smart": {"type": "boolean"},
                    },
                    "required": ["host", "device"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_sql_analytics",
                "description": "Execute a read-only SQL query against the telemetry warehouse.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "database": {"type": "string"},
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["database", "query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_codebase",
                "description": "Search project source files by regex pattern and path filter.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                        "max_results": {"type": "integer"},
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "dispatch_benchmark",
                "description": "Schedule a benchmark suite on a target endpoint.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "endpoint": {"type": "string"},
                        "suite": {"type": "string"},
                        "concurrencies": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["endpoint", "suite"],
                },
            },
        },
    ]
    tool_prompts = [
        "In parallel, check cluster metrics (mem, swap, rdma) on both 'asus' and 'msi' over a 60s window, and inspect /dev/nvme0n1 with SMART on both nodes.",
        "Search the codebase under 'vllm_ext/' for 'expert_tier_map' and under 'hooks/' for 'malloc_trim', and simultaneously run a SQL query on database 'bench_db' for the latest 10 Stage-A runs.",
        "Schedule the 'r1_kl' benchmark on 'http://10.1.1.10:18401' with concurrencies [1, 2, 4] and simultaneously collect GPU + thermal telemetry from 'asus' and 'msi'.",
        "Inspect NVMe health on 'msi' (/dev/nvme0n1) and search 'kernels/' for 'TIER_MUL1_2B' and 'kernels/' for 'NVFP4' in parallel.",
        "Run two SQL analytics queries on 'telemetry': (1) average TTFT by prompt length bucket, (2) max swap_mib by host over the last 24 hours.",
        "Check CPU/RAM/RDMA metrics on 'asus' (window_s=300), search 'splice/' for 'write_aligned_safetensors', and schedule suite 'prefill_ladder' on 'http://10.1.1.10:18401'.",
    ]
    dsml_reqs: list[dict[str, Any]] = []
    for p in tool_prompts:
        dsml_reqs.append({"messages": [{"role": "user", "content": p}], "tools": tools, "tool_choice": "auto", "max_tokens": 256})
    # Multi-turn tool-result synthesis & structured JSON extraction tasks
    dsml_reqs.extend(
        [
            {
                "messages": [
                    {"role": "user", "content": "Check memory on asus and msi and recommend whether DSpark fits."},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "query_cluster_metrics", "arguments": '{"host":"asus","subsystems":["mem","swap"]}'}},
                            {"id": "call_2", "type": "function", "function": {"name": "query_cluster_metrics", "arguments": '{"host":"msi","subsystems":["mem","swap"]}'}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": '{"host":"asus","mem_avail_gib":11.4,"swap_mib":0.0}'},
                    {"role": "tool", "tool_call_id": "call_2", "content": '{"host":"msi","mem_avail_gib":12.6,"swap_mib":0.0}'},
                ],
                "tools": tools,
                "max_tokens": 256,
            },
            {
                "messages": [
                    {"role": "user", "content": "Investigate why prefill TTFT jumped on 32K prompts, then check the codebase and telemetry."},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_3", "type": "function", "function": {"name": "search_codebase", "arguments": '{"pattern":"PREFILL_CHUNK_M","path":"vllm_ext"}'}},
                            {"id": "call_4", "type": "function", "function": {"name": "inspect_nvme_device", "arguments": '{"host":"asus","device":"/dev/nvme0n1","include_smart":true}'}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_3", "content": '{"matches":["vllm_ext/surgical_moe_quant.py:47: DEFAULT_PREFILL_CHUNK_M = 256"]}'},
                    {"role": "tool", "tool_call_id": "call_4", "content": '{"temp_c":46,"free_gib":479,"iops_4k":245000}'},
                ],
                "tools": tools,
                "max_tokens": 256,
            },
            {
                "messages": [{"role": "user", "content": 'Return ONLY valid JSON matching {"tiers": [{"name": str, "bits": float, "bytes_per_expert": int}], "budget_gib": float} for NVFP4 (4.5b), MUL1-3b (3.0b), and MUL1-2b (2.0b) under 93.3 GiB.'}],
                "max_tokens": 256,
            },
            {
                "messages": [{"role": "user", "content": 'Return ONLY a valid JSON execution plan for a 5-stage CI pipeline (lint, z3_proofs, cuda_build, kernel_bench, deploy) with dependencies, timeouts, and rollback actions.'}],
                "max_tokens": 256,
            },
            {
                "messages": [{"role": "user", "content": 'Do not call any tool. Write a markdown guide showing XML parameter syntax like <parameter name="timeout">30</parameter> and JSON schema examples for parallel tool invocation.'}],
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": 256,
            },
            {
                "messages": [{"role": "user", "content": "In parallel, query SQL table 'expert_routing' in 'm5_db' for top 20 hot experts and coldest 20 tail experts, and check 'msi' RAM metrics."}],
                "tools": tools,
                "tool_choice": "auto",
                "max_tokens": 256,
            },
        ]
    )

    # --- 5. 8K–32K Long-Context (diverse prose, logs, bilingual & code documents) ---
    long_8k_log = "\n".join(
        f"[2026-12-16T01:{(i//60)%60:02d}:{i%60:02d}Z] node={'asus' if i%2==0 else 'msi'} "
        f"layer={i%40:02d} rdma_gbps={196.1 + (i%5)*0.04:.2f} nvme_us={310 + (i%17)*5} "
        f"engram_hit={84.2 + (i%9)*0.3:.1f}% swap_mib=0.0 status=NOMINAL"
        for i in range(210)
    )
    long_8k_doc = (
        f"{long_8k_log[:len(long_8k_log)//2]}\n"
        "[2026-12-16T01:42:19Z] ANOMALY_MARKER: CHECKSUM-DELTA-44819 on rail rocep1s0f1 retry_count=2 recovered=true\n"
        f"{long_8k_log[len(long_8k_log)//2:]}\n\n"
        "Identify the exact ANOMALY_MARKER, timestamp, RDMA rail, and retry count from the log, then summarize overall cluster health."
    )

    long_16k_rfc = "\n\n".join(
        f"Section {i:03d} — Subsystem Specification (Rev {i%7}): "
        "Each tensor shard must maintain strict 4096-byte alignment for both the safetensors JSON header boundary "
        "and every individual tensor payload offset so Linux O_DIRECT pread calls bypass page cache without bounce buffers. "
        f"在分区 {i} 中，路由专家按 5 域均衡流量分布动态分配至 NVFP4、3-bit 与 2-bit 三级存储槽位，确保冷尾质量损失受控。"
        for i in range(180)
    )
    long_16k_doc = (
        f"{long_16k_rfc[:len(long_16k_rfc)//3]}\n"
        "MANDATORY_COMPLIANCE_CLAUSE_88: Maximum permitted cold-tail router weight mass is 5.0% aggregate and 7.5% per individual domain; resident payload cap is 93.30 GiB/rank.\n"
        f"{long_16k_rfc[len(long_16k_rfc)//3:]}\n\n"
        "Extract MANDATORY_COMPLIANCE_CLAUSE_88 verbatim and explain in both English and Chinese how it constrains the Stage-B water-fill solver."
    )

    long_32k_code = "\n".join(
        f"def pipeline_stage_{i:04d}(x: list[float], scale: float = {0.25 + (i%11)*0.05:.2f}) -> float:\n"
        f"    # Stage {i:04d}: deterministic accumulator with bounded range and invariant check\n"
        f"    acc = 0.0\n"
        f"    for idx, val in enumerate(x):\n"
        f"        acc += (val * scale) / (1.0 + (idx % 7))\n"
        f"    return acc\n"
        for i in range(500)
    )
    long_32k_doc = (
        f"{long_32k_code[:len(long_32k_code)*3//4]}\n"
        "def pipeline_stage_special_anchor(token: str = 'VITERBI-TRELLIS-16384-EXACT') -> str:\n"
        "    return f'ANCHOR:{token}:PASS'\n"
        f"{long_32k_code[len(long_32k_code)*3//4:]}\n\n"
        "Locate the special anchor function in the 500-function Python module above, state its exact function name, default token, and return value, and describe the repetitive pattern of the surrounding functions."
    )

    long_context_reqs = [
        {"messages": [{"role": "user", "content": long_8k_doc}], "max_tokens": 192},
        {"messages": [{"role": "user", "content": long_16k_doc}], "max_tokens": 192},
        {"messages": [{"role": "user", "content": long_32k_doc}], "max_tokens": 192},
    ]

    return {
        "coding": coding_reqs,
        "math": math_reqs,
        "bilingual_prose": bilingual_reqs,
        "dsml_tools": dsml_reqs,
        "long_context": long_context_reqs,
    }


def run_domain_workload(
    base_url: str,
    model: str,
    domain: str,
    reqs: list[dict[str, Any]],
    concurrency: int,
) -> dict[str, Any]:
    t0 = time.monotonic()
    prompt_tokens = 0
    completion_tokens = 0
    errors = 0

    def _run_one(idx: int, spec: dict[str, Any]) -> tuple[int, int]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": spec["messages"],
            "max_tokens": spec.get("max_tokens", 256),
            "temperature": 0.0,
            "seed": 500 + idx,
            "chat_template_kwargs": {"thinking": False},
        }
        if "tools" in spec:
            payload["tools"] = spec["tools"]
        if "tool_choice" in spec:
            payload["tool_choice"] = spec["tool_choice"]
        resp = http_json(f"{base_url}/v1/chat/completions", payload, timeout=600.0)
        usage = resp.get("usage") or {}
        return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    # Run long_context sequentially (to avoid memory spikes on 32K prefill), others at c=concurrency
    eff_c = 1 if domain == "long_context" else min(concurrency, len(reqs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_c) as ex:
        futs = [ex.submit(_run_one, i, spec) for i, spec in enumerate(reqs)]
        for fut in concurrent.futures.as_completed(futs):
            try:
                pt, ct = fut.result()
                prompt_tokens += pt
                completion_tokens += ct
            except Exception as exc:
                errors += 1
                print(f"[capture] ERROR in domain={domain}: {exc}", flush=True)

    elapsed = time.monotonic() - t0
    return {
        "domain": domain,
        "num_requests": len(reqs),
        "errors": errors,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "elapsed_s": round(elapsed, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Surgical V3-DSV41 M5 5-Domain Routing Capture Driver")
    ap.add_argument("--base-url", default="http://100.73.4.119:18401")
    ap.add_argument("--model", default="dsv41-surgical-v3")
    ap.add_argument("--rank0-host", default="asus")
    ap.add_argument("--host-capture-dir", default="/home/jeff/.cache/dsv41-surgical-v3-jit/routing_capture")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--summary-out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    workloads = build_five_domain_workloads()
    t_all = time.monotonic()

    # 1. Reset counters after server boot/CUDA-graph warmup so capture is 100% clean
    seq = int(time.time())
    ack_reset = send_control_cmd(
        args.base_url, args.model, args.rank0_host, args.host_capture_dir, seq, "reset"
    )
    print(f"[capture] Initial reset ack: {ack_reset}", flush=True)

    domain_summaries: list[dict[str, Any]] = []
    for domain, reqs in workloads.items():
        print(f"[capture] Running domain={domain} ({len(reqs)} requests)...", flush=True)
        run_info = run_domain_workload(args.base_url, args.model, domain, reqs, args.concurrency)
        seq += 1
        ack_dump = send_control_cmd(
            args.base_url, args.model, args.rank0_host, args.host_capture_dir, seq, "dump", domain
        )
        run_info["dump_ack"] = ack_dump
        domain_summaries.append(run_info)
        print(
            f"[capture] Domain={domain} DONE: prompt={run_info['prompt_tokens']:,}, "
            f"comp={run_info['completion_tokens']:,}, hits={ack_dump.get('total_hits', 0):,}, "
            f"wall={run_info['elapsed_s']}s",
            flush=True,
        )

    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "host_capture_dir": args.host_capture_dir,
        "total_elapsed_s": round(time.monotonic() - t_all, 2),
        "domains": domain_summaries,
        "total_prompt_tokens": sum(d["prompt_tokens"] for d in domain_summaries),
        "total_completion_tokens": sum(d["completion_tokens"] for d in domain_summaries),
        "total_tokens": sum(d["total_tokens"] for d in domain_summaries),
        "total_expert_hits": sum(int(d["dump_ack"].get("total_hits", 0)) for d in domain_summaries),
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2))
    print(f"[capture] ALL 5 DOMAINS COMPLETE in {summary['total_elapsed_s']}s -> {args.summary_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
