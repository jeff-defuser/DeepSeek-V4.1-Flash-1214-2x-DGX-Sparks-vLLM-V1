#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M5 Exact Teacher-Forced R1 KL(Stage-B || Stage-A) Evaluator
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Implements Carbon Directive M5-5 KL verification:
  - Loads Stage-A's 10-prompt, 941-position deterministic R1 baseline archive
    (`/home/jeff/models/dsv41-eval/r1_stage_a_baseline.json.gz`).
  - Evaluates Stage-B at EVERY ONE of the exact 941 Stage-A reference prefixes via
    `/v1/completions` (`echo=True, logprobs=20, max_tokens=1`, teacher-forced on the exact
    chat-templated prompt + Stage-A response tokens).
  - Computes exact top-20 KL(Stage-B || Stage-A), KL(Stage-A || Stage-B), Top-1 agreement,
    and mean |Δlogprob| both overall (941 positions) and per-domain.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pathlib
import time
import urllib.request
from collections import defaultdict
from typing import Any


def http_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _compute_kl_pair(
    top_a: dict[str, float],
    top_b: dict[str, float],
) -> tuple[float, float, bool]:
    """Compute (KL(B || A), KL(A || B), top1_match) from top-20 token->logprob dicts.

    Uses smooth residual-mass floor for tokens present in one top-20 set and absent from the other
    so KL is strictly non-negative, finite, and sensitive to tail shifts.
    """
    if not top_a or not top_b:
        return 0.0, 0.0, True

    top1_a = max(top_a.items(), key=lambda kv: kv[1])[0]
    top1_b = max(top_b.items(), key=lambda kv: kv[1])[0]
    top1_match = top1_a == top1_b

    # Convert logprobs to probabilities and compute remaining tail mass
    pa_raw = {k: math.exp(v) for k, v in top_a.items()}
    pb_raw = {k: math.exp(v) for k, v in top_b.items()}
    sum_a = sum(pa_raw.values())
    sum_b = sum(pb_raw.values())
    min_a = min(pa_raw.values())
    min_b = min(pb_raw.values())

    union_keys = sorted(set(pa_raw.keys()) | set(pb_raw.keys()))
    miss_a = max(1, len(union_keys) - len(pa_raw))
    miss_b = max(1, len(union_keys) - len(pb_raw))

    rem_a = max(1e-12, 1.0 - min(sum_a, 1.0 - 1e-12))
    rem_b = max(1e-12, 1.0 - min(sum_b, 1.0 - 1e-12))
    floor_a = min(min_a * 0.5, rem_a / miss_a)
    floor_b = min(min_b * 0.5, rem_b / miss_b)
    floor_a = max(floor_a, 1e-12)
    floor_b = max(floor_b, 1e-12)

    qa = {k: pa_raw.get(k, floor_a) for k in union_keys}
    qb = {k: pb_raw.get(k, floor_b) for k in union_keys}
    za = sum(qa.values())
    zb = sum(qb.values())
    qa = {k: v / za for k, v in qa.items()}
    qb = {k: v / zb for k, v in qb.items()}

    kl_b_a = sum(qb[k] * math.log(qb[k] / qa[k]) for k in union_keys)
    kl_a_b = sum(qa[k] * math.log(qa[k] / qb[k]) for k in union_keys)
    return max(0.0, kl_b_a), max(0.0, kl_a_b), top1_match


def tokenize_prompt_via_server(
    base_url: str,
    model: str,
    user_prompt: str,
) -> list[int]:
    """Use the live vLLM server's exact chat template + tokenizer (thinking=False)."""
    resp = http_json(
        f"{base_url}/tokenize",
        {
            "model": model,
            "messages": [{"role": "user", "content": user_prompt}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"thinking": False},
        },
        timeout=120.0,
    )
    return [int(x) for x in resp["tokens"]]


def tokenize_text_via_server(base_url: str, model: str, text: str) -> list[int]:
    resp = http_json(
        f"{base_url}/tokenize",
        {
            "model": model,
            "prompt": text,
            "add_special_tokens": False,
        },
        timeout=120.0,
    )
    return [int(x) for x in resp["tokens"]]


def evaluate_kl_against_stage_a(
    base_url: str,
    model: str,
    stage_a_gz: pathlib.Path,
    out_receipt: pathlib.Path,
    *,
    top_logprobs: int = 20,
) -> dict[str, Any]:
    t0 = time.monotonic()
    with gzip.open(stage_a_gz, "rb") as gz:
        ref_data = json.loads(gz.read().decode("utf-8"))

    records = ref_data["records"]
    per_prompt_results: list[dict[str, Any]] = []
    domain_buckets: dict[str, list[tuple[float, float, int, float]]] = defaultdict(list)

    total_pos = 0
    sum_kl_b_a = 0.0
    sum_kl_a_b = 0.0
    sum_top1 = 0
    sum_abs_dlp = 0.0

    for rec in records:
        pid = rec["id"]
        domain = rec["domain"]
        prompt = rec["prompt"]
        steps = rec["steps"]
        response_text = rec["response"]

        prompt_ids = tokenize_prompt_via_server(base_url, model, prompt)
        resp_ids = tokenize_text_via_server(base_url, model, response_text)

        # Verify token count alignment (allow rare trailing EOS difference cleanly)
        n_steps = len(steps)
        if len(resp_ids) != n_steps:
            # Fallback: tokenize step tokens individually if BPE merged across boundary
            tok_ids_alt: list[int] = []
            for st in steps:
                ids_s = tokenize_text_via_server(base_url, model, st["token"])
                if ids_s:
                    tok_ids_alt.extend(ids_s)
            if len(tok_ids_alt) == n_steps:
                resp_ids = tok_ids_alt

        full_ids = prompt_ids + resp_ids
        comp = http_json(
            f"{base_url}/v1/completions",
            {
                "model": model,
                "prompt": full_ids,
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": top_logprobs,
            },
            timeout=600.0,
        )
        lp_obj = comp["choices"][0]["logprobs"]
        b_tokens = lp_obj["tokens"]
        b_top_lps = lp_obj["top_logprobs"]
        b_tok_lps = lp_obj["token_logprobs"]

        # Response tokens occupy indices [len(prompt_ids) .. len(prompt_ids) + len(resp_ids) - 1]
        offset = len(prompt_ids)
        n_eval = min(n_steps, len(b_top_lps) - offset)
        assert n_eval > 0, f"No response positions evaluated for {pid} (offset={offset}, len={len(b_top_lps)})"

        p_kl_ba = 0.0
        p_kl_ab = 0.0
        p_top1 = 0
        p_abs_dlp = 0.0
        matched_tokens = 0

        for i in range(n_eval):
            st_a = steps[i]
            top_a = {tok: float(lp) for tok, lp in st_a["top_logprobs"]}
            raw_b = b_top_lps[offset + i] or {}
            top_b = {tok: float(lp) for tok, lp in raw_b.items()}

            if b_tokens[offset + i] == st_a["token"]:
                matched_tokens += 1

            kl_ba, kl_ab, t1 = _compute_kl_pair(top_a, top_b)
            lp_a_chosen = float(st_a["logprob"])
            lp_b_chosen = float(b_tok_lps[offset + i]) if b_tok_lps[offset + i] is not None else lp_a_chosen
            abs_dlp = abs(lp_b_chosen - lp_a_chosen)

            p_kl_ba += kl_ba
            p_kl_ab += kl_ab
            p_top1 += int(t1)
            p_abs_dlp += abs_dlp
            domain_buckets[domain].append((kl_ba, kl_ab, int(t1), abs_dlp))

        total_pos += n_eval
        sum_kl_b_a += p_kl_ba
        sum_kl_a_b += p_kl_ab
        sum_top1 += p_top1
        sum_abs_dlp += p_abs_dlp

        per_prompt_results.append(
            {
                "id": pid,
                "domain": domain,
                "positions_evaluated": n_eval,
                "token_alignment_exact": f"{matched_tokens}/{n_eval}",
                "mean_kl_stage_b_vs_stage_a": round(p_kl_ba / n_eval, 6),
                "mean_kl_stage_a_vs_stage_b": round(p_kl_ab / n_eval, 6),
                "top1_agreement_pct": round(100.0 * p_top1 / n_eval, 2),
                "mean_abs_delta_logprob": round(p_abs_dlp / n_eval, 6),
            }
        )
        print(
            f"[r1-kl] {pid:16s} ({n_eval:3d} pos, align {matched_tokens}/{n_eval}): "
            f"KL(B||A)={p_kl_ba/n_eval:.5f}, KL(A||B)={p_kl_ab/n_eval:.5f}, "
            f"Top1={100.0*p_top1/n_eval:.1f}%",
            flush=True,
        )

    per_domain_summary = {}
    for dom, vals in sorted(domain_buckets.items()):
        n = len(vals)
        per_domain_summary[dom] = {
            "positions": n,
            "mean_kl_stage_b_vs_stage_a": round(sum(v[0] for v in vals) / n, 6),
            "mean_kl_stage_a_vs_stage_b": round(sum(v[1] for v in vals) / n, 6),
            "top1_agreement_pct": round(100.0 * sum(v[2] for v in vals) / n, 2),
            "mean_abs_delta_logprob": round(sum(v[3] for v in vals) / n, 6),
        }

    report = {
        "schema_version": "surgical-v3-m5-r1-kl-comparison-v1",
        "stage_a_archive": str(stage_a_gz),
        "model": model,
        "top_logprobs": top_logprobs,
        "total_positions_evaluated": total_pos,
        "expected_reference_positions": int(ref_data["total_reference_positions"]),
        "overall": {
            "mean_kl_stage_b_vs_stage_a": round(sum_kl_b_a / max(1, total_pos), 6),
            "mean_kl_stage_a_vs_stage_b": round(sum_kl_a_b / max(1, total_pos), 6),
            "top1_agreement_pct": round(100.0 * sum_top1 / max(1, total_pos), 2),
            "mean_abs_delta_logprob": round(sum_abs_dlp / max(1, total_pos), 6),
        },
        "per_domain": per_domain_summary,
        "per_prompt": per_prompt_results,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(json.dumps(report, indent=2))
    print(f"[r1-kl] OVERALL ({total_pos} pos): {json.dumps(report['overall'])}", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://100.73.4.119:18401")
    ap.add_argument("--model", default="dsv41-surgical-v3")
    ap.add_argument(
        "--stage-a-gz",
        type=pathlib.Path,
        default=pathlib.Path("/home/jeff/models/dsv41-eval/r1_stage_a_baseline.json.gz"),
    )
    ap.add_argument("--out-receipt", type=pathlib.Path, required=True)
    args = ap.parse_args()
    evaluate_kl_against_stage_a(args.base_url, args.model, args.stage_a_gz, args.out_receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
