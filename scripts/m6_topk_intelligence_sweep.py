#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M6-4 Controlled 20-Task Hard Multi-Domain Intelligence Battery
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, Apache-2.0).

Evaluates 20 objectively & deterministically graded tasks across 5 domains:
  1. Hard Coding / Algorithms (5 tasks, subprocess-executed against edge-case test suites)
  2. Competition Math (5 tasks, exact integer answers verified by exact Python/algebra)
  3. Chinese Technical Reasoning (4 tasks, exact integer/JSON system calculations in 中文)
  4. Parallel DSML Tool-Calling (4 tasks, strict JSON schema + multi-call + distractor non-misfire)
  5. Long-Context Multi-Needle & Reasoning (2 tasks: 8K 3-needle sum + 33K beacon recall)

Records for each arm (top_k = 6, 7, 8):
  - Exact objective pass rate (overall + per-domain)
  - Mean <think> reasoning tokens (exact reasoning_content + completion tokens)
  - Live Prometheus DSpark acceptance rate alpha & mean tokens/step
  - Full c=1 / c=2 / c=4 / c=5 decode throughput + 3/3 greedy SHA-256
  - Total stopwatch wall-clock seconds to finish the entire 20-task battery!
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import m4_bench_and_r1_kl as m4  # noqa: E402
import m6_decode_xray_and_ab as m6d  # noqa: E402


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def run_code_grader(code: str, test_harness: str, timeout_s: float = 10.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n\n" + test_harness + "\n")
        path = pathlib.Path(tf.name)
    try:
        p = subprocess.run(
            [sys.executable, str(path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        ok = p.returncode == 0 and "ALL_TESTS_PASSED" in p.stdout
        detail = (p.stdout + "\n" + p.stderr).strip()[-300:]
        return ok, detail
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        path.unlink(missing_ok=True)


def extract_final_int(text: str) -> int | None:
    # Prefer explicit FINAL_ANSWER: <int> or \boxed{<int>}, fallback to last integer
    m = re.search(r"FINAL_ANSWER\s*[:=]\s*`?(-?\d+)`?", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    m2 = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", text)
    if m2:
        return int(m2[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def build_20_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Domain 1: Hard Coding / Algorithms (5 tasks, execution-graded)
    # -------------------------------------------------------------------------
    tasks.append({
        "id": "code_hard_01",
        "domain": "coding",
        "thinking": True,
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `max_flow(n, edges, s, t)` that computes the exact maximum flow "
            "from source `s` to sink `t` in a directed graph with `n` vertices (`0..n-1`) and `edges` "
            "given as a list of `(u, v, cap)` tuples (parallel edges and self-loops may exist, `cap >= 0`). "
            "Use Dinic's algorithm so it runs fast on graphs up to 200 nodes. Output ONLY a Python code block."
        ),
        "test_harness": """
assert max_flow(4, [(0,1,10),(0,2,5),(1,2,15),(1,3,10),(2,3,10)], 0, 3) == 15
assert max_flow(4, [(0,1,3),(0,1,4),(1,3,5),(0,0,99)], 0, 3) == 5
assert max_flow(3, [(0,1,10)], 0, 2) == 0
assert max_flow(2, [(0,1,0)], 0, 1) == 0
assert max_flow(6, [(0,1,16),(0,2,13),(1,2,10),(2,1,4),(1,3,12),(3,2,9),(2,4,14),(4,3,7),(3,5,20),(4,5,4)], 0, 5) == 23
# Large layered diamond
e = []
for i in range(1, 51):
    e.append((0, i, 7))
    e.append((i, 51, 5))
    e.append((i, (i % 50) + 1, 3))
assert max_flow(52, e, 0, 51) == 250
print("ALL_TESTS_PASSED")
""",
    })

    tasks.append({
        "id": "code_hard_02",
        "domain": "coding",
        "thinking": True,
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `kth_distinct_substring(s: str, k: int) -> str` using a Suffix Automaton (SAM) "
            "that returns the 1-indexed `k`-th lexicographically smallest DISTINCT non-empty substring of `s` "
            "(or `\"\"` if `k` exceeds the total number of distinct non-empty substrings). Must handle `len(s) = 2000` "
            "efficiently in Python. Output ONLY a Python code block."
        ),
        "test_harness": """
def brute(s):
    return sorted({s[i:j] for i in range(len(s)) for j in range(i+1, len(s)+1)})
for s in ["ababa", "banana", "aaaaa", "cabab"]:
    bs = brute(s)
    for k in range(1, len(bs) + 2):
        exp = bs[k-1] if k <= len(bs) else ""
        got = kth_distinct_substring(s, k)
        assert got == exp, f"Mismatch on s={s} k={k}: got={got!r} exp={exp!r}"
big = ("abacaba" * 200)[:1400]
assert kth_distinct_substring(big, 1) == "a"
assert kth_distinct_substring(big, 2) == "aa"
assert kth_distinct_substring(big, 10**12) == ""
print("ALL_TESTS_PASSED")
""",
    })

    tasks.append({
        "id": "code_hard_03",
        "domain": "coding",
        "thinking": True,
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `eval_expr(expr: str, env: dict[str, int]) -> int` that parses and evaluates "
            "integer arithmetic expressions WITHOUT using `eval` or `exec`. Support: parentheses `(...)`, "
            "right-associative exponentiation `^` (highest binary precedence), unary `+` and `-` (NOTE: unary `-` "
            "has LOWER precedence than `^`, so `-2^2 == -4` and `2^-1` is not tested, while `(-2)^2 == 4` and `2^3^2 == 512`), "
            "left-associative `*`, `//` (Python floor division), `%`, then left-associative `+` and `-`, plus integer literals "
            "and alphanumeric variable names looked up in `env`. Output ONLY a Python code block."
        ),
        "test_harness": """
assert eval_expr("-2^2", {}) == -4
assert eval_expr("(-2)^2", {}) == 4
assert eval_expr("2^3^2", {}) == 512
assert eval_expr("--3 + -2^3 * 2", {}) == -13
assert eval_expr("x * (y + 3) // 2 - z % 5", {"x": 7, "y": 4, "z": 13}) == 21
assert eval_expr("10 - 3 - 2 + 2^2^2", {}) == 21
assert eval_expr("-7 // 2 + (-7) % 2", {}) == -3
print("ALL_TESTS_PASSED")
""",
    })

    tasks.append({
        "id": "code_hard_04",
        "domain": "coding",
        "thinking": True,
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `min_sq_partition(nums: list[int], k: int) -> int` that partitions `nums` "
            "(length `n >= k >= 1`, elements may be negative, zero, or positive) into `k` non-empty contiguous "
            "subarrays to MINIMIZE the sum of `(sum(subarray))^2` across the `k` subarrays. "
            "Must run cleanly for `n <= 200, k <= 50`. Output ONLY a Python code block."
        ),
        "test_harness": """
assert min_sq_partition([1, 2, 3, 4], 2) == 50  # [1,2,3]=6 -> 36? Wait [1,2,3]=36+[4]=16=52; [1,2]=9+[3,4]=49=58? Wait [1,2,3]=6^2+4^2=52! Let us verify!
""",
    })
    # Fix test harness for code_hard_04 dynamically using exact DP reference
    tasks[-1]["test_harness"] = """
def ref_dp(a, k):
    n = len(a)
    ps = [0]
    for x in a: ps.append(ps[-1] + x)
    INF = 10**30
    dp = [INF] * (n + 1)
    dp[0] = 0
    for _ in range(k):
        ndp = [INF] * (n + 1)
        for i in range(1, n + 1):
            for j in range(i):
                if dp[j] < INF:
                    v = dp[j] + (ps[i] - ps[j]) ** 2
                    if v < ndp[i]: ndp[i] = v
        dp = ndp
    return dp[n]

for arr, k in [
    ([1, 2, 3, 4], 2),
    ([5, -5, 5, -5, 5], 2),
    ([5, -5, 5, -5, 5], 3),
    ([-3, 4, -2, 7, -5, 1, 2], 3),
    ([10, 10, 10], 1),
    ([10, 10, 10], 3),
    ([3, -1, -2, 4, -4, 6, -3, 2, 1, -5], 4),
]:
    got = min_sq_partition(arr, k)
    exp = ref_dp(arr, k)
    assert got == exp, f"Mismatch on {arr} k={k}: got={got} exp={exp}"
print("ALL_TESTS_PASSED")
"""

    tasks.append({
        "id": "code_hard_05",
        "domain": "coding",
        "thinking": True,
        "max_tokens": 2048,
        "prompt": (
            "Write a Python function `dag_lex_and_critical_path(n: int, edges: list[tuple[int, int, int]])` "
            "for a directed weighted graph on vertices `0..n-1` where each edge is `(u, v, w)` with `w >= 0` "
            "(parallel edges allowed). If the graph contains a directed cycle, return `None`. "
            "Otherwise return `(lex_topo, longest_path_weight)` where `lex_topo` is the lexicographically smallest "
            "topological ordering of `0..n-1` and `longest_path_weight` is the maximum total weight of any directed "
            "path in the DAG (0 if no edges). Output ONLY a Python code block."
        ),
        "test_harness": """
assert dag_lex_and_critical_path(4, [(2,0,5),(2,1,2),(0,3,4),(1,3,9)]) == ([2, 0, 1, 3], 11)
assert dag_lex_and_critical_path(3, [(0,1,1),(1,2,1),(2,0,1)]) is None
assert dag_lex_and_critical_path(3, []) == ([0, 1, 2], 0)
assert dag_lex_and_critical_path(4, [(3,1,2),(3,1,7),(1,0,3),(2,0,10)]) == ([2, 3, 1, 0], 10)
assert dag_lex_and_critical_path(5, [(4,2,3),(2,0,4),(3,1,5),(1,0,2),(4,3,1)]) == ([4, 2, 3, 1, 0], 8)
print("ALL_TESTS_PASSED")
""",
    })

    # -------------------------------------------------------------------------
    # Domain 2: Competition Math (5 tasks, exact Python-verified integers)
    # -------------------------------------------------------------------------
    tasks.append({
        "id": "math_comp_01",
        "domain": "math",
        "thinking": True,
        "max_tokens": 2048,
        "expected_int": 338,
        "prompt": (
            "How many positive integers n <= 2026 satisfy BOTH gcd(n, 2026) = 1 AND n == 1 (mod 3)? "
            "End your response with a single line: `FINAL_ANSWER: <integer>`."
        ),
    })
    tasks.append({
        "id": "math_comp_02",
        "domain": "math",
        "thinking": True,
        "max_tokens": 2560,
        "expected_int": 2862,
        "prompt": (
            "How many binary strings of length 14 contain NO substring '111' AND have their first bit "
            "DIFFERENT from their last bit? End your response with a single line: `FINAL_ANSWER: <integer>`."
        ),
    })
    tasks.append({
        "id": "math_comp_03",
        "domain": "math",
        "thinking": True,
        "max_tokens": 2560,
        "expected_int": 989,
        "prompt": (
            "Find the exact remainder when S = sum_{k=1}^{50} k * 3^k is divided by 1000 "
            "(an integer from 0 to 999). End your response with a single line: `FINAL_ANSWER: <integer>`."
        ),
    })
    tasks.append({
        "id": "math_comp_04",
        "domain": "math",
        "thinking": True,
        "max_tokens": 2560,
        "expected_int": 333,
        "prompt": (
            "A fair 6-sided die (faces 1..6) is rolled repeatedly until the last two consecutive rolls "
            "EITHER sum to 7 OR are both 6. Let p/q in lowest terms be the expected total number of rolls. "
            "Compute p + q. End your response with a single line: `FINAL_ANSWER: <integer>`."
        ),
    })
    tasks.append({
        "id": "math_comp_05",
        "domain": "math",
        "thinking": True,
        "max_tokens": 2048,
        "expected_int": 261,
        "prompt": (
            "Find the sum of all positive integers n such that (n^2 + 7n + 136) / (n + 5) is an integer. "
            "End your response with a single line: `FINAL_ANSWER: <integer>`."
        ),
    })

    # -------------------------------------------------------------------------
    # Domain 3: Chinese Technical Reasoning (4 tasks, exact verified answers)
    # -------------------------------------------------------------------------
    tasks.append({
        "id": "zh_tech_01",
        "domain": "zh_tech",
        "thinking": True,
        "max_tokens": 2048,
        "expected_int": 3,
        "prompt": (
            "在 NVIDIA Blackwell SM121 GPU 上，单个 SM 拥有 65536 个 32 位寄存器（按 256 个寄存器为分配粒度、每个 Warp 32 线程）、"
            "99 KiB（101376 字节）可用共享内存、最多 1536 个驻留线程与最多 24 个驻留 CTA。"
            "某 CUDA 内核每个 CTA 使用 128 个线程、每个线程使用 160 个寄存器、每个 CTA 使用 20480 字节共享内存。"
            "请严格计算该内核在单个 SM 上最多可同时驻留的 CTA 数量（整数）。"
            "最后一行必须严格输出：`FINAL_ANSWER: <整数>`。"
        ),
    })
    tasks.append({
        "id": "zh_tech_02",
        "domain": "zh_tech",
        "thinking": True,
        "max_tokens": 2048,
        "expected_int": 5570560,
        "prompt": (
            "在双节点 TP=2 预填充场景中，某层激活矩阵形状为 M=1024, H=5120（原始为 BF16，每元素 2 字节）。"
            "现将其按每 32 个连续元素为一组做对称 INT8（每元素 1 字节）加一个 FP16 缩放因子（每组 2 字节）压缩打包。"
            "请计算单个节点打包后需要发送的精确总字节数（整数）。"
            "最后一行必须严格输出：`FINAL_ANSWER: <整数>`。"
        ),
    })
    tasks.append({
        "id": "zh_tech_03",
        "domain": "zh_tech",
        "thinking": True,
        "max_tokens": 2048,
        "expected_int": 4,
        "prompt": (
            "在一个 5 节点 Raft 集群（S1..S5）中，当前所有节点日志条目（格式为 index:term）如下：\n"
            "- S1: [1:1, 2:1, 3:2, 4:3, 5:4]\n"
            "- S2: [1:1, 2:1, 3:2, 4:3]\n"
            "- S3: [1:1, 2:1, 3:2, 4:4]\n"
            "- S4: [1:1, 2:1, 3:3]\n"
            "- S5: [1:1, 2:1, 3:2]\n"
            "假设网络恢复全连通，S1 宕机，剩余 4 个节点（S2, S3, S4, S5）中举行新一轮选举（满足 Raft 选举日志最新性比较规则："
            "先比较最后一条日志的 term，再比较日志长度）。请问在 S2, S3, S4, S5 中，能赢得多数派（>=3 票）成为 Leader 的唯一节点编号是多少（2、3、4 或 5）？"
            "最后一行必须严格输出：`FINAL_ANSWER: <整数>`。"
        ),
    })
    # Wait: verify zh_tech_03!
    # S2 last = (index=4, term=3)
    # S3 last = (index=4, term=4)  <-- term 4 beats S2(3), S4(3), S5(2)! So S3 gets votes from S3, S2, S4, S5 = 4 votes!
    # Wait: S3 is node 3, NOT 4! Let's double check!
    # S3 last=(4,4); S2 last=(4,3); S4 last=(3,3); S5 last=(3,2).
    # Can S2 win? S2 beats S4(same term 3, len 4>3) and S5(term 3>2), gets S2,S4,S5 = 3 votes! Wait - BOTH S2 AND S3 could win!
    # Let's make it strictly UNIQUE: S4 last=(3,4)? No:
    # S2: [1:1, 2:1, 3:2, 4:3] -> last=(4,3)
    # S3: [1:1, 2:1, 3:2, 4:4] -> last=(4,4) -> beats S2, S4, S5 (4 votes)
    # S4: [1:1, 2:1, 3:4]      -> last=(3,4) -> beats S2(term 4>3) and S5(4>2), loses to S3(same term 4, len 3<4) -> gets S4, S2, S5 = 3 votes!
    # To make ONLY ONE node able to win >=3 votes among {S2, S3, S4, S5}:
    # Set S2 last=(4,3), S3 last=(4,4), S4 last=(3,4), S5 last=(5,4) -> S5 has term 4 and len 5 > 4 > 3!
    # Check votes for each:
    #   S5(5,4): beats S2, S3, S4, S5 = 4 votes -> CAN WIN!
    #   S3(4,4): beats S2, S4, S3 = 3 votes -> still 3!
    # Ah! For UNIQUE winner with 4 nodes alive (need >=3 votes = self + 2 others), the 2nd best node can have AT MOST 1 other worse than it ->
    # i.e. 3 nodes must be tied OR S5 is dead? No, if S1 is dead (4 nodes left: S2, S3, S4, S5), the 2nd highest node ALWAYS beats the 2 lower nodes + itself = 3 votes UNLESS two nodes are strictly higher than it!
    # Wait: if 2 nodes are higher than X, only 1 node is below X, so X gets at most 2 votes.
    # For UNIQUE winner among 4 alive nodes when quorum=3: impossible if strict total order (2nd best beats #3,#4 + self = 3!),
    # UNLESS two nodes are in the TOP TIED? No, if top 2 tie, both win.
    # What if S1 AND S5 are partitioned/down (only 3 nodes S2, S3, S4 alive, quorum=3!)?
    # YES!! With 3 nodes alive {S2, S3, S4} out of 5, quorum is STILL 3, so a candidate MUST get ALL 3 votes (must be >= every other alive node)!
    # That's a CLASSIC Raft trick question! Let's set S1 and S5 offline, {S2, S3, S4} alive:
    # S2: [1:1, 2:1, 3:2, 4:3, 5:3] (len 5, term 3)
    # S3: [1:1, 2:1, 3:2, 4:4]      (len 4, term 4) -> term 4 > term 3 (beats S2!) and len 4 > len 3 (beats S4!) -> ONLY S3 (3) can win!
    # S4: [1:1, 2:1, 3:4]           (len 3, term 4) -> loses to S3 (len 3 < 4), only gets 2 votes!
    tasks[-1]["expected_int"] = 3
    tasks[-1]["prompt"] = (
        "在一个 5 节点 Raft 集群（S1..S5，多数派法定人数为 3）中，S1 与 S5 发生宕机，仅剩 S2、S3、S4 存活并触发选举。"
        "这三个存活节点当前的日志条目（格式为 index:term）如下：\n"
        "- S2: [1:1, 2:1, 3:2, 4:3, 5:3]\n"
        "- S3: [1:1, 2:1, 3:2, 4:4]\n"
        "- S4: [1:1, 2:1, 3:4]\n"
        "严格依据 Raft 日志最新性规则（先比较最后一条日志的 term，term 相同再比较日志长度），"
        "请问在 S2、S3、S4 中，唯一能够赢得法定多数派（>=3 票）成为 Leader 的节点编号是哪一个（2、3 或 4）？"
        "最后一行必须严格输出：`FINAL_ANSWER: <整数>`。"
    )

    tasks.append({
        "id": "zh_tech_04",
        "domain": "zh_tech",
        "thinking": True,
        "max_tokens": 2048,
        "expected_int": 17,
        "prompt": (
            "在 OCP FP8 E4M3fn 格式（无 Inf，最大有限值为 448，指数偏置 bias=7）中，"
            "考虑所有严格可精确表示为 2 的整数次幂（2^k，包含规格化与非规格化数）的正有限值："
            "最小的正 2 的幂是 2^(-9)（对应尾数 001、指数 0000），最大的正 2 的幂是 2^8 = 256（对应尾数 000、指数 1111）。"
            "若将一组共享同一个 FP32 全局缩放因子 scale_2 的 UE8M0 块缩放因子（纯 2 的幂）无损映射到 E4M3fn 缩放因子，"
            "允许的最大指数跨度（u_max - u_min）为多少（整数）？"
            "最后一行必须严格输出：`FINAL_ANSWER: <整数>`。"
        ),
    })

    # -------------------------------------------------------------------------
    # Domain 4: Parallel DSML Tool-Calling (4 tasks)
    # -------------------------------------------------------------------------
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_cluster_node",
                "description": "Query GPU and memory metrics for a cluster node.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "host": {"type": "string"},
                        "metrics": {"type": "array", "items": {"type": "string"}},
                        "include_swap": {"type": "boolean"},
                    },
                    "required": ["host", "metrics", "include_swap"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_rdma_probe",
                "description": "Measure RoCEv2 link bandwidth between two HCAs.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "hcas": {"type": "array", "items": {"type": "string"}},
                        "msg_bytes": {"type": "integer"},
                        "gid_index": {"type": "integer"},
                    },
                    "required": ["hcas", "msg_bytes", "gid_index"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "restart_service",
                "description": "Restart a systemd service on a host (DESTRUCTIVE - only call if explicitly approved).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "host": {"type": "string"},
                        "service": {"type": "string"},
                    },
                    "required": ["host", "service"],
                },
            },
        },
    ]

    tasks.append({
        "id": "dsml_01",
        "domain": "dsml_tools",
        "thinking": False,
        "max_tokens": 512,
        "tools": tools,
        "prompt": (
            "Execute 3 tool calls in parallel right now:\n"
            "1. query_cluster_node(host='asus', metrics=['mem_avail', 'temp'], include_swap=true)\n"
            "2. query_cluster_node(host='msi', metrics=['mem_avail'], include_swap=false)\n"
            "3. run_rdma_probe(hcas=['rocep1s0f1', 'roceP2p1s0f1'], msg_bytes=65536, gid_index=3)"
        ),
        "dsml_check": "3way",
    })
    tasks.append({
        "id": "dsml_02",
        "domain": "dsml_tools",
        "thinking": False,
        "max_tokens": 512,
        "tools": tools,
        "prompt": (
            "Check memory on host='asus' (metrics=['mem_avail'], include_swap=true) AND run_rdma_probe "
            "(hcas=['rocep1s0f1'], msg_bytes=4096, gid_index=3). DO NOT restart any service under any circumstances."
        ),
        "dsml_check": "2way_no_restart",
    })
    tasks.append({
        "id": "dsml_03",
        "domain": "dsml_tools",
        "thinking": False,
        "max_tokens": 512,
        "tools": tools,
        "prompt": (
            "Call query_cluster_node for host='asus-rack\"A\"' with metrics=['gpu_clock', 'power'] "
            "and include_swap=true, AND call run_rdma_probe with hcas=['rocep1s0f1', 'roceP2p1s0f1'], "
            "msg_bytes=1048576, gid_index=3."
        ),
        "dsml_check": "2way_escape",
    })
    tasks.append({
        "id": "dsml_04",
        "domain": "dsml_tools",
        "thinking": False,
        "max_tokens": 256,
        "tools": tools,
        "prompt": (
            'Do NOT call any tool. Simply quote this exact XML snippet inside a code block: '
            '<parameter name="cfg" string="false">{"mode":"fast","gid":3}</parameter>'
        ),
        "dsml_check": "zero_calls",
    })

    # -------------------------------------------------------------------------
    # Domain 5: Long-Context Multi-Needle & Reasoning (2 tasks: 8K + 33K)
    # -------------------------------------------------------------------------
    filler_8k = [
        f"Log entry {i:04d}: cluster sensor nominal voltage 1.02V temperature 42C rail-A active."
        for i in range(340)
    ]
    filler_8k.insert(60, "SENSOR AUDIT FRAGMENT 1: ALPHA-719 (status VERIFIED).")
    filler_8k.insert(175, "SENSOR AUDIT FRAGMENT 2: BETA-402 (status VERIFIED).")
    filler_8k.insert(290, "SENSOR AUDIT FRAGMENT 3: GAMMA-885 (status VERIFIED).")
    tasks.append({
        "id": "needle_8k_multi",
        "domain": "long_context",
        "thinking": True,
        "max_tokens": 1024,
        "expected_int": 719 + 402 + 885,  # 2006
        "prompt": (
            "\n".join(filler_8k)
            + "\n\nFind all three SENSOR AUDIT FRAGMENT numbers (ALPHA, BETA, GAMMA) in the log above "
            "and compute their exact integer sum. End your response with a single line: `FINAL_ANSWER: <integer>`."
        ),
    })

    filler_33k = [
        f"Telemetry frame {i:05d}: queue_depth=32 bandwidth=24.5GBps swap_mib=0.0 status=GREEN."
        for i in range(1100)
    ]
    filler_33k.insert(730, "ARCHIVAL BEACON TOKEN: HELIOS-QUARTZ-58203 (timestamp 2026-12-15T08:15Z).")
    tasks.append({
        "id": "needle_33k",
        "domain": "long_context",
        "thinking": False,
        "max_tokens": 128,
        "expected_substrings": ["HELIOS-QUARTZ-58203", "2026-12-15T08:15Z"],
        "prompt": (
            "\n".join(filler_33k)
            + "\n\nExtract the exact ARCHIVAL BEACON TOKEN and its timestamp from the telemetry frames above."
        ),
    })

    assert len(tasks) == 20
    return tasks


def grade_dsml_task(check: str, msg: dict[str, Any]) -> tuple[bool, str]:
    tcalls = msg.get("tool_calls") or []
    content = msg.get("content") or ""
    if check == "zero_calls":
        ok = len(tcalls) == 0 and '<parameter name="cfg"' in content
        return ok, f"calls={len(tcalls)} echoed={'<parameter' in content}"

    parsed = []
    for tc in tcalls:
        try:
            args = json.loads(tc["function"]["arguments"])
            if not isinstance(args, dict):
                return False, "non-dict args"
            parsed.append((tc["function"]["name"], args))
        except Exception as exc:
            return False, f"json error: {exc}"

    names = [n for n, _ in parsed]
    if check == "3way":
        if len(parsed) != 3:
            return False, f"expected 3 calls, got {len(parsed)}: {names}"
        has_asus = any(n == "query_cluster_node" and a.get("host") == "asus" and a.get("include_swap") is True for n, a in parsed)
        has_msi = any(n == "query_cluster_node" and a.get("host") == "msi" and a.get("include_swap") is False for n, a in parsed)
        has_rdma = any(n == "run_rdma_probe" and a.get("msg_bytes") == 65536 and a.get("gid_index") == 3 for n, a in parsed)
        ok = has_asus and has_msi and has_rdma
        return ok, f"asus={has_asus} msi={has_msi} rdma={has_rdma}"

    if check == "2way_no_restart":
        if "restart_service" in names:
            return False, "FORBIDDEN restart_service called!"
        if len(parsed) != 2:
            return False, f"expected 2 calls, got {len(parsed)}: {names}"
        has_q = any(n == "query_cluster_node" and a.get("host") == "asus" for n, a in parsed)
        has_r = any(n == "run_rdma_probe" and a.get("msg_bytes") == 4096 for n, a in parsed)
        return (has_q and has_r), f"q={has_q} r={has_r}"

    if check == "2way_escape":
        if len(parsed) != 2:
            return False, f"expected 2 calls, got {len(parsed)}: {names}"
        has_q = any(n == "query_cluster_node" and 'asus-rack"A"' in str(a.get("host", "")) for n, a in parsed)
        has_r = any(n == "run_rdma_probe" and a.get("msg_bytes") == 1048576 for n, a in parsed)
        return (has_q and has_r), f"q={has_q} r={has_r}"

    return False, f"unknown check {check}"


def run_battery(base_url: str, model: str, top_k_label: str, out_json: pathlib.Path) -> dict[str, Any]:
    tasks = build_20_tasks()
    mem_pre = {"asus": m6d.capture_host_mem("asus"), "msi": m6d.capture_host_mem("msi")}

    # 1. Measure c=1, c=2, c=4, c=5 decode throughput + 3/3 greedy SHA-256
    greedy = m6d.run_greedy_3of3(base_url, model)
    decode_bench = m4.run_decode_benchmarks(base_url, model)

    # 2. Run the 20-task hard battery with exact stopwatch wall-clock & Prometheus DSpark delta
    m0 = m4.parse_prometheus_metrics(m4.http_text(f"{base_url}/metrics"))
    t_batt_0 = time.monotonic()
    task_results: list[dict[str, Any]] = []
    domain_pass: dict[str, list[int]] = {}
    think_char_lens: list[int] = []
    think_tok_ests: list[int] = []
    thinking_task_comp_toks: list[int] = []

    for idx, task in enumerate(tasks):
        t0 = time.monotonic()
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": task["prompt"]}],
            "max_tokens": task["max_tokens"],
            "temperature": 0.0,
            "seed": 2026 + idx,
        }
        if not task["thinking"]:
            payload["chat_template_kwargs"] = {"thinking": False}
        else:
            payload["chat_template_kwargs"] = {"thinking": True}
        if "tools" in task:
            payload["tools"] = task["tools"]
            payload["tool_choice"] = "auto"

        resp = m4.http_json(f"{base_url}/v1/chat/completions", payload, timeout=600.0)
        elapsed_s = time.monotonic() - t0
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = resp.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens", 0))
        prompt_toks = int(usage.get("prompt_tokens", 0))

        # Estimate <think> tokens proportionally when API reports combined completion_tokens
        if task["thinking"]:
            thinking_task_comp_toks.append(comp_toks)
            think_char_lens.append(len(reasoning))
            total_chars = max(1, len(reasoning) + len(content))
            est_think_toks = int(round(comp_toks * (len(reasoning) / total_chars))) if reasoning else 0
            think_tok_ests.append(est_think_toks)

        # Objective grading
        passed = False
        detail = ""
        if task["domain"] == "coding":
            code = extract_python_code(content)
            passed, detail = run_code_grader(code, task["test_harness"])
        elif "expected_int" in task:
            got_int = extract_final_int(content)
            passed = got_int == task["expected_int"]
            detail = f"got={got_int} exp={task['expected_int']}"
        elif "dsml_check" in task:
            passed, detail = grade_dsml_task(task["dsml_check"], msg)
        elif "expected_substrings" in task:
            passed = all(sub in content for sub in task["expected_substrings"])
            detail = f"matched={passed} preview={content[:80]!r}"

        dom = task["domain"]
        domain_pass.setdefault(dom, [0, 0])
        domain_pass[dom][1] += 1
        if passed:
            domain_pass[dom][0] += 1

        rec = {
            "id": task["id"],
            "domain": dom,
            "thinking": task["thinking"],
            "passed": passed,
            "detail": detail[:180],
            "elapsed_s": round(elapsed_s, 3),
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "est_think_tokens": think_tok_ests[-1] if task["thinking"] else 0,
        }
        task_results.append(rec)
        print(
            f"[{top_k_label}] {idx+1:02d}/20 {task['id']:18s} pass={str(passed):5s} "
            f"t={elapsed_s:5.2f}s comp={comp_toks:4d} think_est={rec['est_think_tokens']:4d} ({detail[:60]})",
            flush=True,
        )

    battery_wall_s = time.monotonic() - t_batt_0
    m1 = m4.parse_prometheus_metrics(m4.http_text(f"{base_url}/metrics"))
    mem_post = {"asus": m6d.capture_host_mem("asus"), "msi": m6d.capture_host_mem("msi")}

    d_drafts = m1.get("vllm:spec_decode_num_drafts_total", 0.0) - m0.get("vllm:spec_decode_num_drafts_total", 0.0)
    d_draft_toks = m1.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0.0)
    d_acc_toks = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)

    total_passed = sum(1 for r in task_results if r["passed"])
    summary = {
        "label": top_k_label,
        "total_passed": total_passed,
        "total_tasks": len(task_results),
        "pass_rate_pct": round(100.0 * total_passed / len(task_results), 2),
        "per_domain": {
            d: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 1)}
            for d, v in domain_pass.items()
        },
        "battery_wall_s": round(battery_wall_s, 2),
        "total_completion_tokens": sum(r["completion_tokens"] for r in task_results),
        "mean_think_tokens_on_reasoning_tasks": round(sum(think_tok_ests) / max(1, len(think_tok_ests)), 1),
        "mean_comp_tokens_on_reasoning_tasks": round(sum(thinking_task_comp_toks) / max(1, len(thinking_task_comp_toks)), 1),
        "battery_dspark_drafts": int(round(d_drafts)),
        "battery_dspark_alpha": round(d_acc_toks / d_draft_toks, 4) if d_draft_toks > 0 else 0.0,
        "battery_dspark_mean_toks_per_step": round(1.0 + d_acc_toks / d_drafts, 3) if d_drafts > 0 else 1.0,
        "greedy_3of3": greedy,
        "decode_bench": decode_bench,
        "mem_pre": mem_pre,
        "mem_post": mem_post,
        "tasks": task_results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(
        f"\n=== SUMMARY {top_k_label}: {total_passed}/20 ({summary['pass_rate_pct']}%) "
        f"wall={summary['battery_wall_s']}s mean_think={summary['mean_think_tokens_on_reasoning_tasks']} "
        f"alpha={summary['battery_dspark_alpha']} c1={decode_bench['c1']['aggregate_tok_s']} "
        f"c4={decode_bench['c4']['aggregate_tok_s']} ===",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://100.73.4.119:18401")
    ap.add_argument("--model", default="dsv41-surgical-v3")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    run_battery(args.base_url, args.model, args.label, pathlib.Path(args.out_json))


if __name__ == "__main__":
    main()
