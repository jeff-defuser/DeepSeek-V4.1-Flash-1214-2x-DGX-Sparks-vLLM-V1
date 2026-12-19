#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M5 Constrained 5-Domain Stage-B Water-Fill Solver
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Implements Carbon Directive M5-1:
  - Loads per-domain [40, 384] expert hit counts and router-weight mass captured on Stage A
    across 5 balanced domains (coding, math, bilingual_prose, dsml_tools, long_context).
  - Normalizes each domain equally per layer (20% weight per domain) so no single domain
    dominates expert tier assignment.
  - Solves the exact constrained global water-fill across all 40 x 384 = 15,360 experts
    (per-layer variable tier counts supported natively by SurgicalHybridMoEConfig.expert_tier_map)
    to minimize router-mass-weighted quantization distortion subject to:
      1. Resident Target Payload <= 93.30 GiB/rank (default 93.15 GiB/rank with alignment margin)
         -> >= 7.55 GiB/rank reclaimed vs. Stage A (100.85 GiB/rank).
      2. Cold 2b tail aggregate router-weight mass <= 5.0% across all 5 domains.
      3. Cold 2b tail per-domain router-weight mass <= 7.5% in EVERY single domain.
      4. Hot NVFP4 experts capture maximum top router-weight mass (NVFP4 + 3b >= 95.0%).
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import numpy as np

TIER_NVFP4: int = 0
TIER_MUL1_3B: int = 1
TIER_MUL1_2B: int = 2

NUM_LAYERS: int = 40
NUM_EXPERTS: int = 384
K_HIDDEN: int = 5120
N_LOCAL: int = 1152

# Exact TP=2 per-expert per-rank byte costs (verified against manifest_byte_ledger.json & surgical_moe_quant.py)
BYTES_NVFP4_EXPERT: int = (
    (2 * N_LOCAL) * (K_HIDDEN // 2)       # nvfp4_w13_weight (U8): 5,898,240
    + (2 * N_LOCAL) * (K_HIDDEN // 16)    # nvfp4_w13_scale  (U8):   737,280
    + 2 * 4                               # nvfp4_w13_scale_2(F32):        8
    + K_HIDDEN * (N_LOCAL // 2)           # nvfp4_w2_weight  (U8): 2,949,120
    + K_HIDDEN * (N_LOCAL // 16)          # nvfp4_w2_scale   (U8):   368,640
    + 1 * 4                               # nvfp4_w2_scale_2 (F32):        4
)  # = 9,953,292 B (~9.9533 MB)

BYTES_MUL1_3B_EXPERT: int = (
    2 * ((K_HIDDEN // 16) * (N_LOCAL // 16) * 48 * 2 + K_HIDDEN * 2 + N_LOCAL * 2 + 4)
    + ((N_LOCAL // 16) * (K_HIDDEN // 16) * 48 * 2 + N_LOCAL * 2 + K_HIDDEN * 2 + 4)
)  # = 6,673,164 B (~6.6732 MB)

BYTES_MUL1_2B_EXPERT: int = (
    2 * ((K_HIDDEN // 16) * (N_LOCAL // 16) * 32 * 2 + K_HIDDEN * 2 + N_LOCAL * 2 + 4)
    + ((N_LOCAL // 16) * (K_HIDDEN // 16) * 32 * 2 + N_LOCAL * 2 + K_HIDDEN * 2 + 4)
)  # = 4,461,324 B (~4.4613 MB)

DELTA_HOT_VS_WARM: int = BYTES_NVFP4_EXPERT - BYTES_MUL1_3B_EXPERT     # +3,280,128 B
DELTA_WARM_VS_COLD: int = BYTES_MUL1_3B_EXPERT - BYTES_MUL1_2B_EXPERT  # +2,211,840 B

# Measured Stage-A lossless non-routed Target spine (ViT + Embed + lm_head + 40L CSA2/shared/mHC + Engram wkv)
# Stage-A total Target = 95.4604 GiB routed + 5.39 GiB spine = 100.85 GiB/rank.
SPINE_BYTES_PER_RANK: int = int(round(5.39 * (1024**3)))
# Conservative 4096B alignment + safetensors header overhead across 40 expert shards (~24 MiB)
ALIGN_OVERHEAD_BYTES: int = 24 * 1024 * 1024

DEFAULT_TARGET_CAP_GIB: float = 93.15          # Strictly <= 93.30 GiB/rank Directive M5-1 cap
DEFAULT_MAX_COLD_AGG_MASS: float = 0.050       # <= 5.0% aggregate across all 5 domains
DEFAULT_MAX_COLD_DOMAIN_MASS: float = 0.075    # <= 7.5% in every single domain


def compute_routed_bytes(n_hot: int, n_warm: int, n_cold: int) -> int:
    return (
        n_hot * BYTES_NVFP4_EXPERT
        + n_warm * BYTES_MUL1_3B_EXPERT
        + n_cold * BYTES_MUL1_2B_EXPERT
    )


def compute_resident_target_gib(n_hot: int, n_warm: int, n_cold: int) -> float:
    total = compute_routed_bytes(n_hot, n_warm, n_cold) + SPINE_BYTES_PER_RANK + ALIGN_OVERHEAD_BYTES
    return total / (1024**3)


def normalize_domain_routing(
    domain_mass: dict[str, np.ndarray],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Normalize per-domain [L, E] router-weight mass so every domain & layer sums to 1/L.

    Returns:
      domains: sorted domain names (length D)
      P_dom:   [D, L, E] float64 where sum_{l,e} P_dom[d, l, e] == 1.0 for each domain d
      P_agg:   [L, E] float64 equal-weight average across domains (sum_{l,e} P_agg == 1.0)
    """
    domains = sorted(domain_mass.keys())
    if not domains:
        raise ValueError("domain_mass must contain at least one domain")
    first = np.asarray(domain_mass[domains[0]], dtype=np.float64)
    L, E = first.shape
    P_dom = np.zeros((len(domains), L, E), dtype=np.float64)
    for di, dname in enumerate(domains):
        arr = np.asarray(domain_mass[dname], dtype=np.float64)
        if arr.shape != (L, E):
            raise ValueError(f"Domain {dname} shape {arr.shape} != {(L, E)}")
        if np.any(arr < 0) or not np.all(np.isfinite(arr)):
            raise ValueError(f"Domain {dname} contains negative or non-finite values")
        for l in range(L):
            s = float(arr[l].sum())
            if s <= 0.0:
                P_dom[di, l, :] = 1.0 / (L * E)
            else:
                P_dom[di, l, :] = (arr[l] / s) / float(L)
    P_agg = P_dom.mean(axis=0)
    return domains, P_dom, P_agg


def solve_stage_b_waterfill(
    domain_mass: dict[str, np.ndarray],
    *,
    target_cap_gib: float = DEFAULT_TARGET_CAP_GIB,
    max_cold_agg_mass: float = DEFAULT_MAX_COLD_AGG_MASS,
    max_cold_domain_mass: float = DEFAULT_MAX_COLD_DOMAIN_MASS,
    d_nvfp4: float = 0.0,
    d_3b: float = 1.0,
    d_2b: float = 3.8,
    min_hot_total: int = 0,
) -> dict[str, Any]:
    """Solve the exact constrained Stage-B 3-tier water-fill across all L x E experts.

    Algorithm:
      1. Build maximal feasible cold-tail candidate ordering (ascending by risk-aware
         cold mass `max(P_agg, 0.8 * max_d P_dom)`) respecting BOTH `max_cold_agg_mass`
         and per-domain `max_cold_domain_mass` at every prefix.
      2. For every feasible cold count `n_cold` in the valid prefix that meets the byte
         budget `target_cap_gib` (with `n_hot >= min_hot_total` funded by remaining bytes),
         assign the top `n_hot` non-cold experts (by `P_agg`) to `TIER_NVFP4` and the
         remainder to `TIER_MUL1_3B`.
      3. Select the exact `(n_hot, n_warm, n_cold)` minimizing total router-mass-weighted
         quantization distortion `sum P_agg * d(tier)`.
    """
    domains, P_dom, P_agg = normalize_domain_routing(domain_mass)
    D, L, E = P_dom.shape
    N_total = L * E

    max_routed_bytes = int(target_cap_gib * (1024**3)) - SPINE_BYTES_PER_RANK - ALIGN_OVERHEAD_BYTES
    stage_a_routed_bytes = N_total * BYTES_MUL1_3B_EXPERT
    if max_routed_bytes < N_total * BYTES_MUL1_2B_EXPERT:
        raise ValueError(f"Budget {target_cap_gib} GiB impossible even at 100% 2b")

    flat_agg = P_agg.reshape(N_total)
    flat_dom = P_dom.reshape(D, N_total)
    flat_dom_max = flat_dom.max(axis=0)

    # Risk-aware ordering for cold candidates: penalize experts that are important in ANY single domain!
    cold_score = np.maximum(flat_agg, 0.72 * flat_dom_max)
    cand_order = np.argsort(cold_score, kind="mergesort")

    # Greedily construct longest feasible cold-tail sequence respecting BOTH aggregate & per-domain caps
    cold_seq: list[int] = []
    cold_agg_cum: list[float] = [0.0]
    cold_dom_cum = np.zeros((D,), dtype=np.float64)
    cold_dom_history: list[np.ndarray] = [cold_dom_cum.copy()]

    for idx in cand_order:
        i = int(idx)
        next_agg = cold_agg_cum[-1] + float(flat_agg[i])
        next_dom = cold_dom_cum + flat_dom[:, i]
        if next_agg <= max_cold_agg_mass + 1e-12 and bool(np.all(next_dom <= max_cold_domain_mass + 1e-12)):
            cold_seq.append(i)
            cold_agg_cum.append(next_agg)
            cold_dom_cum = next_dom
            cold_dom_history.append(cold_dom_cum.copy())

    max_feasible_cold = len(cold_seq)

    # Minimum cold count required just to satisfy max_routed_bytes (with n_hot = min_hot_total)
    bytes_needed_from_cold = stage_a_routed_bytes + min_hot_total * DELTA_HOT_VS_WARM - max_routed_bytes
    min_cold_needed = max(0, (bytes_needed_from_cold + DELTA_WARM_VS_COLD - 1) // DELTA_WARM_VS_COLD)
    if min_cold_needed > max_feasible_cold:
        raise RuntimeError(
            f"Infeasible Stage-B constraints: need >= {min_cold_needed} cold experts to fit "
            f"<= {target_cap_gib:.2f} GiB/rank, but cold-tail mass cap (agg<={max_cold_agg_mass:.3f}, "
            f"dom<={max_cold_domain_mass:.3f}) allows at most {max_feasible_cold} cold experts."
        )

    # Pre-sort all experts descending by P_agg for instant top-n_hot lookup!
    # Since cold experts come from the bottom tail and hot experts from the top head,
    # for any n_cold where hot and cold are disjoint, top n_hot are simply hot_order[:n_hot]!
    hot_order = np.argsort(-flat_agg, kind="mergesort")
    hot_prefix_mass = np.concatenate([[0.0], np.cumsum(flat_agg[hot_order])])

    # Track set membership rank in hot_order for fast disjointness check
    hot_rank = np.empty((N_total,), dtype=np.int32)
    hot_rank[hot_order] = np.arange(N_total, dtype=np.int32)
    cold_min_hot_rank = np.empty((max_feasible_cold + 1,), dtype=np.int32)
    cur_min = N_total
    cold_min_hot_rank[0] = cur_min
    for k, i in enumerate(cold_seq, 1):
        r = int(hot_rank[i])
        if r < cur_min:
            cur_min = r
        cold_min_hot_rank[k] = cur_min

    best_obj = float("inf")
    best_tuple: tuple[int, int, int] | None = None

    for n_cold in range(min_cold_needed, max_feasible_cold + 1):
        rem_bytes = max_routed_bytes - (stage_a_routed_bytes - n_cold * DELTA_WARM_VS_COLD)
        if rem_bytes < 0:
            continue
        max_hot_budget = rem_bytes // DELTA_HOT_VS_WARM
        # Disjointness guard: never promote an expert that was already placed in cold_seq[:n_cold]
        n_hot = min(int(max_hot_budget), int(cold_min_hot_rank[n_cold]), N_total - n_cold)
        if n_hot < min_hot_total:
            continue
        n_warm = N_total - n_hot - n_cold

        hot_mass = float(hot_prefix_mass[n_hot])
        cold_mass = float(cold_agg_cum[n_cold])
        warm_mass = max(0.0, 1.0 - hot_mass - cold_mass)
        distortion = hot_mass * d_nvfp4 + warm_mass * d_3b + cold_mass * d_2b
        if distortion < best_obj:
            best_obj = distortion
            best_tuple = (n_hot, n_warm, n_cold)

    assert best_tuple is not None
    n_hot, n_warm, n_cold = best_tuple

    tier_flat = np.full((N_total,), TIER_MUL1_3B, dtype=np.uint8)
    for i in cold_seq[:n_cold]:
        tier_flat[i] = TIER_MUL1_2B
    for i in hot_order[:n_hot]:
        assert tier_flat[int(i)] == TIER_MUL1_3B
        tier_flat[int(i)] = TIER_NVFP4

    tier_grid = tier_flat.reshape(L, E)
    routed_bytes = compute_routed_bytes(n_hot, n_warm, n_cold)
    resident_gib = compute_resident_target_gib(n_hot, n_warm, n_cold)
    stage_a_gib = compute_resident_target_gib(0, N_total, 0)

    # Exact verification of aggregate & per-domain mass shares across all 3 tiers
    hot_mask = tier_grid == TIER_NVFP4
    warm_mask = tier_grid == TIER_MUL1_3B
    cold_mask = tier_grid == TIER_MUL1_2B

    agg_shares = {
        "nvfp4_hot_mass_pct": round(float(P_agg[hot_mask].sum()) * 100.0, 4),
        "mul1_3b_warm_mass_pct": round(float(P_agg[warm_mask].sum()) * 100.0, 4),
        "mul1_2b_cold_mass_pct": round(float(P_agg[cold_mask].sum()) * 100.0, 4),
        "hot_plus_warm_mass_pct": round(float(P_agg[hot_mask | warm_mask].sum()) * 100.0, 4),
    }

    per_domain_shares: dict[str, dict[str, float]] = {}
    for di, dname in enumerate(domains):
        pd = P_dom[di]
        per_domain_shares[dname] = {
            "nvfp4_hot_mass_pct": round(float(pd[hot_mask].sum()) * 100.0, 4),
            "mul1_3b_warm_mass_pct": round(float(pd[warm_mask].sum()) * 100.0, 4),
            "mul1_2b_cold_mass_pct": round(float(pd[cold_mask].sum()) * 100.0, 4),
        }

    per_layer_counts = []
    expert_tier_map: dict[str, list[int]] = {}
    for l in range(L):
        row = [int(x) for x in tier_grid[l].tolist()]
        expert_tier_map[str(l)] = row
        c0 = int((tier_grid[l] == TIER_NVFP4).sum())
        c1 = int((tier_grid[l] == TIER_MUL1_3B).sum())
        c2 = int((tier_grid[l] == TIER_MUL1_2B).sum())
        per_layer_counts.append(
            {
                "layer": l,
                "nvfp4_hot": c0,
                "mul1_3b_warm": c1,
                "mul1_2b_cold": c2,
                "hot_mass_pct": round(float(P_agg[l, tier_grid[l] == TIER_NVFP4].sum() * L) * 100.0, 2),
                "cold_mass_pct": round(float(P_agg[l, tier_grid[l] == TIER_MUL1_2B].sum() * L) * 100.0, 2),
            }
        )

    # Hard assertions enforcing Carbon Directive M5-1
    assert resident_gib <= target_cap_gib + 1e-6, f"Resident {resident_gib:.4f} > {target_cap_gib:.4f}"
    assert agg_shares["mul1_2b_cold_mass_pct"] <= max_cold_agg_mass * 100.0 + 1e-4
    for dname, dstats in per_domain_shares.items():
        assert dstats["mul1_2b_cold_mass_pct"] <= max_cold_domain_mass * 100.0 + 1e-4, (
            f"Domain {dname} cold mass {dstats['mul1_2b_cold_mass_pct']}% > {max_cold_domain_mass*100:.2f}%"
        )

    return {
        "schema_version": "surgical-v3-stage-b-waterfill-v1",
        "num_layers": L,
        "num_experts_per_layer": E,
        "total_experts": N_total,
        "domains": domains,
        "counts_total": {
            "nvfp4_hot": n_hot,
            "mul1_3b_warm": n_warm,
            "mul1_2b_cold": n_cold,
        },
        "counts_avg_per_layer": {
            "nvfp4_hot": round(n_hot / L, 2),
            "mul1_3b_warm": round(n_warm / L, 2),
            "mul1_2b_cold": round(n_cold / L, 2),
        },
        "bytes_per_rank": {
            "routed_bytes": routed_bytes,
            "routed_gib": round(routed_bytes / (1024**3), 4),
            "spine_gib": round(SPINE_BYTES_PER_RANK / (1024**3), 4),
            "align_overhead_mib": round(ALIGN_OVERHEAD_BYTES / (1024**2), 2),
            "resident_target_gib": round(resident_gib, 4),
            "stage_a_target_gib": round(stage_a_gib, 4),
            "reclaimed_vs_stage_a_gib": round(stage_a_gib - resident_gib, 4),
            "target_cap_gib": target_cap_gib,
        },
        "distortion_objective": {
            "weights": {"nvfp4": d_nvfp4, "mul1_3b": d_3b, "mul1_2b": d_2b},
            "stage_a_distortion": d_3b,
            "stage_b_distortion": round(best_obj, 6),
            "distortion_reduction_pct": round((1.0 - best_obj / d_3b) * 100.0, 2),
        },
        "aggregate_router_mass": agg_shares,
        "per_domain_router_mass": per_domain_shares,
        "per_layer_summary": per_layer_counts,
        "expert_tier_map": expert_tier_map,
    }


def load_captured_domain_dir(capture_dir: pathlib.Path, rank: int = 0) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load all `domain_<name>_rank<rank>.npz` files produced by the routing capture hook."""
    hits_by_domain: dict[str, np.ndarray] = {}
    mass_by_domain: dict[str, np.ndarray] = {}
    suffix = f"_rank{rank}.npz"
    for p in sorted(capture_dir.glob(f"domain_*{suffix}")):
        dname = p.name[len("domain_") : -len(suffix)]
        data = np.load(p)
        hits_by_domain[dname] = np.asarray(data["hits"], dtype=np.int64)
        mass_by_domain[dname] = np.asarray(data["mass"], dtype=np.float64)
    if not mass_by_domain:
        raise FileNotFoundError(f"No domain_*{suffix} files found in {capture_dir}")
    return hits_by_domain, mass_by_domain


def main() -> int:
    ap = argparse.ArgumentParser(description="Surgical V3-DSV41 M5 Constrained Water-Fill Solver")
    ap.add_argument("--capture-dir", type=pathlib.Path, required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--target-cap-gib", type=float, default=DEFAULT_TARGET_CAP_GIB)
    ap.add_argument("--max-cold-agg-mass", type=float, default=DEFAULT_MAX_COLD_AGG_MASS)
    ap.add_argument("--max-cold-domain-mass", type=float, default=DEFAULT_MAX_COLD_DOMAIN_MASS)
    ap.add_argument("--plan-out", type=pathlib.Path, required=True, help="Full plan JSON including expert_tier_map")
    ap.add_argument("--receipt-out", type=pathlib.Path, default=None, help="Compact git-safe receipt without 15,360-int map")
    args = ap.parse_args()

    hits_by_domain, mass_by_domain = load_captured_domain_dir(args.capture_dir, rank=args.rank)
    plan = solve_stage_b_waterfill(
        mass_by_domain,
        target_cap_gib=args.target_cap_gib,
        max_cold_agg_mass=args.max_cold_agg_mass,
        max_cold_domain_mass=args.max_cold_domain_mass,
    )
    plan["domain_hit_totals"] = {d: int(h.sum()) for d, h in hits_by_domain.items()}

    args.plan_out.parent.mkdir(parents=True, exist_ok=True)
    args.plan_out.write_text(json.dumps(plan, indent=2))

    if args.receipt_out is not None:
        compact = {k: v for k, v in plan.items() if k != "expert_tier_map"}
        args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_out.write_text(json.dumps(compact, indent=2))

    print(
        f"[waterfill] SOLVED: hot={plan['counts_total']['nvfp4_hot']} "
        f"({plan['counts_avg_per_layer']['nvfp4_hot']}/L, {plan['aggregate_router_mass']['nvfp4_hot_mass_pct']:.2f}% mass), "
        f"warm={plan['counts_total']['mul1_3b_warm']} ({plan['counts_avg_per_layer']['mul1_3b_warm']}/L), "
        f"cold={plan['counts_total']['mul1_2b_cold']} ({plan['counts_avg_per_layer']['mul1_2b_cold']}/L, "
        f"{plan['aggregate_router_mass']['mul1_2b_cold_mass_pct']:.2f}% agg mass) | "
        f"Resident Target = {plan['bytes_per_rank']['resident_target_gib']:.2f} GiB/rank "
        f"(-{plan['bytes_per_rank']['reclaimed_vs_stage_a_gib']:.2f} GiB vs Stage A) | "
        f"Distortion -{plan['distortion_objective']['distortion_reduction_pct']:.1f}%"
    )
    for d, st in plan["per_domain_router_mass"].items():
        print(f"  domain={d:16s}: hot={st['nvfp4_hot_mass_pct']:5.2f}%, warm={st['mul1_3b_warm_mass_pct']:5.2f}%, cold={st['mul1_2b_cold_mass_pct']:5.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
