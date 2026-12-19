# Milestone `M4` Report — Full 40-Layer `2× Spark` `TP=2` Stage-A Bring-Up, `DSpark` Gearbox & `R1` KL Baseline

- **Date:** `2026-12-15 23:55 +08:00`
- **Author:** Gemini Neon (High)
- **Hosts Touched:** `asus` (`gx10-3896`, Rank 0, CX7 `10.1.1.10`) & `msi` (`edgexpert-0b13`, Rank 1, CX7 `10.1.1.11`). `qwen4-35b-fp8.service` on `asus` was safely paused via `systemctl --user stop qwen4-35b-fp8.service` after recording the exact 1-command rollback receipt (`reports/receipts/m4/asus_qwen4_rollback.txt`). All `dsv41-surgical-v3` containers were cleanly stopped at the end of `M4` (`0` leaked GPU processes, `120.44 GiB` / `120.59 GiB` available RAM on `asus` / `msi`).
- **Base Image / Engine Tag:** `vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691`) → `dsv41-surgical-v3:m4`
- **Raw Receipts Directory:** `dsv41-surgical-v3/reports/receipts/m4/` (all files `< 8 KiB`; bulky `R1` archive stored on `msi` at `/home/jeff/models/dsv41-eval/r1_stage_a_baseline.json.gz`, `122,530 B`, `sha256: b9d9b2500400f0aed80dc9475355cad5141ec655b97f4d7afe8497db553adf0c`).

---

## 1. Executive Summary & Exit-Gate Checklist

- [x] **All 4 Carbon `M4` Directives Implemented & Verified on Real `GB10` Silicon (`M4-1`..`M4-4`):**
  - **`M4-1` (`vllm_ext/surgical_moe_quant.py`):** Removed duplicate `shared_experts` call inside `SurgicalHybridMoEMethod.apply()`, added `@property def topk_indices_dtype -> torch.int32`, added `SurgicalHybridMoEConfig.override_quantization_method()`, and hoisted classes to module top-level for `multiprocessing.spawn` pickling. Verified real 384-expert `TP=2` `DeepseekV4MoE.forward()` (`SharedExperts` MXFP8 + `routed_scaling_factor=1.5` + `TP=2` `all_reduce`): **`cos=0.9999999`, `max_abs_diff=0.0`**.
  - **`M4-2` (`vllm_ext/engram_nvme_layer.py`):** Zero-VRAM `NVMeEngramEmbedding` allocates **`0` parameters / `0 B`** for the `94.42 GiB/rank` FP8 Engram tables in `__init__` (`82.36 MiB` total init for MXFP8 `wkv` + staging), opens `EngramNVMeEngine` strictly post-weight-load (`process_weights_after_loading()`), preserves upstream `NgramHashState` `lookback_token_ids` + VL `image_sentinel_mask` (`DEAD_ID=-1`), splits piecewise CUDA Graphs cleanly (`@eager_break_during_capture`, `2` breaks / `3` graph segments, fail-loud `FULL` capture caught), and keeps upstream `TP=2` `all_gather(rows, dim=1)` (`12 -> 24` heads). Verified live on 40L `TP=2`: **`40,409 / 40,409` (`100.0%`) non-warmup tokens active**, **`240,666` real `io_uring` `O_DIRECT` weight reads**, and **`82.3%–87.3%` row-cache hit rates** during 32K long-context.
  - **`M4-3` (`hooks/dsv41_odirect_loader.py`):** Registered `SurgicalODirectModelLoader` (`load_format="surgical_odirect"`) for both `DeepseekV41ForCausalLM` (`1837/1837` exact bijection) and `DSparkDeepseekV4ForCausalLM` (`99/101` + tied `embed_tokens`/`lm_head`, `strict=True`) using fixed `16 MiB` chunked `O_DIRECT` streaming (eliminating the `+13.6 GiB` staging spike) and post-init `RoPE cos_sin_cache` trimming (`-447.5 MiB/rank` bit-exact for `< 132,096` positions). Verified `finalize_mhc_broadcast_weights()`, Blackwell `MXFP8` scale layout finalization, `DSpark` `MXFP4` tile finalization, and no-op `collapse_huge_pages()`.
  - **`M4-4` (`asus` Safe Handover & CX7 Sync):** Recorded 1-command `qwen4-35b-fp8.service` rollback receipt (`asus_qwen4_rollback.txt`), cleanly stopped user systemd service, streamed `/home/jeff/models/dsv41-stage-a-rank0` (`213,773,000,914 B`, `60` files) over CX7 in `253.05s` (`509 GiB` free NVMe retained after bundle; `481 GiB` after Docker image), and enforced all mandatory runtime flags (`--cpuset-cpus="5-9,15-19"`, `--security-opt seccomp=unconfined`, `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1`, `NCCL_IB_GID_INDEX=3`, `CUDA_DEVICE_MAX_CONNECTIONS=32`, `EXPERT_TOPP=1.0`) + cgroup host-safety cap (`--memory=118g --memory-swap=118g --oom-score-adj=500`).
- [x] **Full 40-Layer `TP=2` Stage-A Boot, KV Envelope, Sanity & `R1` KL Baseline Captured:**
  - Warm-JIT cold boot to `/health 200 OK`: **`68s`** (`O_DIRECT` `100.85 GiB/rank` in `20.39s` @ `5.31 GB/s` on `asus` and `19.98s` @ `5.42 GB/s` on `msi`; `Cached_delta = +3.5 MiB / +0.0 MiB`; `Swap_delta <= 0.0 MiB`; `PIECEWISE` Breakable CUDA Graphs captured in `2s` using `0.08 GiB`).
  - Compressed FP8 MLA KV cache capacity (`384 MiB` reserved): **`195,528` tokens (`1.49×` `131,072` context envelope)**.
  - **6/6 Functional & Quality Sanity Checks Passed:** Multi-turn recall (`SURGICAL-V3-DSV41-9942`), `reasoning_effort="high"`, parallel DSML tool calling (`2/2` valid JSON), literal `<parameter name="x">42</parameter>` non-misfire, **VL Vision 32L ViT OCR** (`"The top half is red, the bottom half is blue, and the center square is white."`), and **3/3 greedy SHA-256 determinism** (`aac1e5cd16f91a16...` × 3).
  - **`R1` Stage-A Deterministic Reference Captured:** All **10 held-out multi-domain prompts** (`941` generated reference positions, `top_logprobs=20`, coding/math/CN+EN prose/JSON tools/8K+33K needles — **100% needle recall** on both `7,869`-token and `33,061`-token needles).
  - **Exact `2K / 8K / 32K` Prefill TTFT Passed 3/3:** `2,041` tok → `3.91s` (`521.8 tok/s`), `8,177` tok → `15.29s` (`534.9 tok/s`), `32,773` tok → `62.93s` (`520.8 tok/s`); at `1024`-token chunking (`task-530`), prefill reached `732.1 tok/s` (`17,745` tok).
- [!] **Critical Hardware Discovery — `40L Stage-A + DSpark` Physical UMA Boundary (`123.0 GiB > 121.62 GiB`):**
  - Real GB10 UMA accounting proved that `vLLM 0.35 + CUDA 13.5 + Dual-Rail NCCL 2.32 + Worker/EngineCore/MainProcess` consumes **`14.81 GiB` on `asus` (`13.92 GiB` on `msi`)** above raw model weights (vs. `~5 GiB` estimated on paper in `MASTER_PLAN.md`).
  - Consequently, 40-layer Stage-A Target (`100.85 GiB` weights / `101.55 GiB` `cuda_resv`) leaves **`3.80 GiB` free on `asus`** and **`4.95 GiB` free on `msi`** before KV cache and CUDA graphs.
  - Even after implementing our **zero-waste `meta` `embed_tokens`/`lm_head` alias patch** (`-1.233 GiB` CUDA peak saved!) and `RoPE` trim (`-223.8 MiB`), the 3-layer lossless `MXFP4` `DSpark` drafter (`3.81 GiB` on disk) requires **`5.789 GiB` of physical UMA** post-`process_weights_after_loading()` (verified in `m4_dspark_silicon_receipt.json`).
  - Therefore, **40L Stage-A + `DSpark` (`~123.0 GiB`) physically exceeds `121.62 GiB` GB10 UMA without swapping**, so 40L Stage-A ran with `ENABLE_DSPARK=0` (`c=1` `11.74 tok/s`, `c=4` `24.49 tok/s` agg — vs. `M4` target `>= 50 tok/s` which assumes `DSpark k=5`), while `DSpark`'s `O_DIRECT` loader (`0.81s`, `5.03 GB/s`), zero-waste `meta` alias, `FULL_DECODE_ONLY` drafter CUDA-graph hook, and `Dynamic-K` schedule (`k=5 @ c=1..2`, `k=3 @ c=3..4`, `k=0 @ c>=5`, Z3-proved `M <= 24`) were verified independently on `GB10` silicon.
  - **Actionable M5 Target:** `M5` Stage-B Water-Fill MUST reclaim **`>= 5.5–7.0 GiB/rank`** (`Stage-B Target <= 94.5–95.5 GiB/rank`) to co-locate full **40L Target + 3L lossless MXFP4 `DSpark` + `>= 128K` KV cache + `MAX_NUM_BATCHED_TOKENS=2048..4096`** with **`>= 4.5 GiB` free `MemAvailable` and `0.0 MiB` swap** on both Sparks.
- [x] **Clean-Room License Check:** `pytest` license firewall green (`33 passed, 1 skipped in 2.27s`); `0` `AGPL-3.0` files present or inspected.
- [x] **Unified-RAM & Production Safety Check:** `SwapUsed` delta `<= 0.0 MiB` (`asus: 101.8 -> 91.2 MiB`, `msi: 93.4 -> 75.8 MiB`) across full `R1` + `32K` prefill run; containers cleanly stopped; `asus` `qwen4` rollback command verified.

---

## 2. Exact Changes, Files Created & Commands Executed

- **Files Modified:**
  - [vllm_ext/surgical_moe_quant.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/surgical_moe_quant.py): Implemented Directive `M4-1` (removed `shared_experts` inside `apply()`, added `topk_indices_dtype -> torch.int32`, added `override_quantization_method()`, module-level picklable classes, configurable `SURGICAL_PREFILL_CHUNK_M=512` cutting permanent prefill scratch from `887 MiB` to `111 MiB` / `55 MiB` at `256`).
  - [vllm_ext/engram_nvme_layer.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/engram_nvme_layer.py): Implemented Directive `M4-2` (`NVMeEngramEmbedding` zero-VRAM adapter, `wait_bf16_gpu_into()` static staging, `@eager_break_during_capture` patch on upstream `Engram`, fail-loud capture guard, live activation telemetry).
  - [hooks/dsv41_odirect_loader.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/hooks/dsv41_odirect_loader.py): Implemented Directive `M4-3` (`SurgicalODirectModelLoader` registered as `surgical_odirect`, fixed `16 MiB` zero-spike chunked `O_DIRECT` streaming, 40L bijection fixes `.ffn.experts.routed_experts.` / `.attn.compressor.fused_wkv_wgate.` / `BF16 -> F32` promotion, bit-exact `RoPE cos_sin_cache` trimming).
  - [Dockerfile](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/Dockerfile): Installed `vllm.general_plugins` entrypoint (`surgical_v3_dsv41 = dsv41_site_hooks:register_all`) + build-time assertions (0-spill gate, spawn-pickling, `M4-1..M4-3`, DSML finite-JSON `NaN` check).
- **Files Created:**
  - [vllm_ext/dspark_dynamic_k.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/dspark_dynamic_k.py): `DSpark` Dynamic-K Gearbox (`k=5 @ c=1..2`, `k=3 @ c=3..4`, `k=0 @ c>=5`), `FULL_DECODE_ONLY` drafter CUDA-graph hook under target `PIECEWISE` mode, and zero-waste `meta` `embed_tokens`/`lm_head` alias patch (`-1.233 GiB` peak).
  - [hooks/dsv41_site_hooks.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/hooks/dsv41_site_hooks.py): Idempotent `vllm.general_plugins` registrar + DSML finite-JSON `NaN`/`Infinity` guard (`#59585`) + `reasoning_effort="medium" -> "high"` Python guard + `EXPERT_TOPP=1.0` watchdog.
  - [scripts/m4_verify_directives.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/scripts/m4_verify_directives.py): Real-silicon `GB10` verification harness for Directives `M4-1`, `M4-2`, and `M4-3`.
  - [scripts/launch_tp2.sh](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/scripts/launch_tp2.sh): Dual-node `TP=2` launcher (`asus` Rank 0 + `msi` Rank 1) enforcing Directive `M4-4` flags, persistent `TILELANG_CACHE_DIR` / `TRITON_CACHE_DIR`, and `--memory=118g --memory-swap=118g --oom-score-adj=500` host protection.
  - [scripts/m4_bench_and_r1_kl.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/scripts/m4_bench_and_r1_kl.py): End-to-end sanity, VL OCR, DSML tool-calling, 3/3 determinism, `c=1..5` decode, `2K/8K/32K` prefill, and 10-prompt `R1` KL baseline capture harness.
  - [tests/test_m4_directives_and_gearbox.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/tests/test_m4_directives_and_gearbox.py): Unit + Z3 proof suite (`M <= 24` across all active Dynamic-K tiers).
- **Reproducible Commands Run:**
  ```bash
  # 1. Local unit + Z3 + clean-room Apache-2.0 firewall
  .venv/bin/pytest -v dsv41-surgical-v3/tests/

  # 2. Silicon verification of Carbon Directives M4-1, M4-2, M4-3 on msi (GB10)
  python3 /opt/surgical-v3/scripts/m4_verify_directives.py --model-dir /model

  # 3. Full 40-layer TP=2 Stage-A boot across asus (Rank 0) + msi (Rank 1)
  ENABLE_DSPARK=0 MAX_NUM_BATCHED_TOKENS=512 SURGICAL_PREFILL_CHUNK_M=256 DOCKER_MEM_LIMIT=118g \
    bash dsv41-surgical-v3/scripts/launch_tp2.sh start

  # 4. Sanity, decode/prefill benchmarks & R1 Stage-A KL capture (from msi over CX7)
  python3 /tmp/m4_bench_and_r1_kl.py --base-url http://10.1.1.10:18401 \
    --model dsv41-surgical-v3 --receipt-dir /tmp/m4_receipts_stage_a \
    --eval-out /home/jeff/models/dsv41-eval/r1_stage_a_baseline.json.gz

  # 5. Clean teardown (0 leaked GPU processes, 0 swap growth)
  bash dsv41-surgical-v3/scripts/launch_tp2.sh stop
  ```

---

## 3. Silicon Measurements & Verification Receipts

### 3.1 Directives `M4-1`..`M4-4` & Cluster Boot

| Metric / Test | Target / Gate | Measured Value | Receipt File |
|---|---|---|---|
| `M4-1` Full 384E `TP=2` `DeepseekV4MoE.forward()` parity | `cos >= 0.9999`, `int32` | **`cos = 0.9999999`, `max_abs_diff = 0.0`, `torch.int32`** | [m4_directives_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/m4_directives_receipt.json) |
| `M4-2` Zero-VRAM `TP=2` `Engram` (`384M` rows, Breakable CG) | `0` table params, `0.0` CG diff | **`0` params (`82.36 MiB` total), `diff_A/B = 0.0`, `non_stale = 15.41`, VL sentinel OK** | [m4_directives_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/m4_directives_receipt.json) |
| `M4-3` `O_DIRECT` 40L Target Load (`asus` / `msi`) | `~0 MiB` page cache, `0` swap | **`100.85 GiB` in `20.39s` (`5.31 GB/s`, `+3.5 MiB` Cached) / `19.98s` (`5.42 GB/s`, `+0.0 MiB` Cached), `Swap_delta <= 0 MiB`** | [cluster_post_bench_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/cluster_post_bench_telemetry.json) |
| `M4-3` `O_DIRECT` 3L `DSpark` Load + Zero-Waste `meta` Alias (`msi`) | `99/101`, `0` swap, `-1.23 GiB` | **`3.81 GiB` in `0.81s` (`5.03 GB/s`), `Cached +0.3 MiB`, `Swap -0.3 MiB`, `embed`/`lm_head` on `meta`, total UMA `5.789 GiB`** | [m4_dspark_silicon_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/m4_dspark_silicon_receipt.json) |
| `M4-4` CX7 Rank-0 Sync + `asus` NVMe Headroom | `> 500 GiB` free post-sync | **`213.77 GB` (`60` files) synced in `253.05s`; `509 GiB` free (`481 GiB` after image)** | [asus_qwen4_rollback.txt](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/asus_qwen4_rollback.txt) |
| Warm-JIT Cold Boot to `/health 200` + Breakable CG | `PIECEWISE`, `>= 128K` KV | **`68s` total (`init_engine 9.56s`, CG `2s / 0.08 GiB`), `195,528` KV tokens (`1.49×` 128K)** | [cluster_post_bench_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/cluster_post_bench_telemetry.json) |
| Live Multi-Step `NVMeEngram` Activation (`L1` & `L14`, 40L `TP=2`) | Active `lookback_token_ids` | **`40,409 / 40,409` (`100%`) non-warmup tokens active, `96.7K` (R0) + `144.0K` (R1) NVMe weight reads, `82.3%–87.3%` cache hit** | [cluster_post_bench_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/cluster_post_bench_telemetry.json) |

### 3.2 Full 40-Layer `TP=2` Stage-A (`k=0`, `ENABLE_DSPARK=0`) Sanity, Throughput & `R1` Baseline

| Benchmark / Quality Check | Measured Result (40L `TP=2` Stage-A) | Receipt File |
|---|---|---|
| Multi-turn Recall / Reasoning (`high`) / Literal XML Non-Misfire | **PASS / PASS (`391`) / PASS (`0` misfires)** | [m4_sanity_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/m4_sanity_receipt.json) |
| Parallel DSML Tool-Calling JSON Validity | **`2/2` (`100.0%` valid JSON: `get_node_metrics`, `check_nvme_health`)** | [m4_sanity_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/m4_sanity_receipt.json) |
| VL Vision 32L ViT OCR (`336×336` RGB PNG) | **PASS (`"The top half is red, the bottom half is blue, and the center square is white."`, `208` prompt tok)** | [m4_sanity_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/m4_sanity_receipt.json) |
| 3/3 Greedy Determinism (`temp=0, seed=12345`) | **PASS (`3/3` identical SHA-256 `aac1e5cd16f91a16...`)** | [m4_sanity_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/m4_sanity_receipt.json) |
| Decode `c=1 / c=2 / c=4 / c=5` (`k=0` Target-only, no DSpark) | **`11.74` / `17.89` (`9.34`/str) / `24.49` (`7.66`/str) / `21.29` (`7.51`/str) `tok/s`** *(first run with `c=1/2/4` only: `12.35 / 21.53 / 34.69 tok/s`)* | [m4_decode_bench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/m4_decode_bench_receipt.json) |
| Prefill TTFT (`2K / 8K / 32K`, `512`-tok chunks) | **`2,041` tok: `3.91s` (`521.8 tok/s`); `8,177` tok: `15.29s` (`534.9 tok/s`); `32,773` tok: `62.93s` (`520.8 tok/s`)** *(at `1024`-tok chunks: `17,745` tok → `732.1 tok/s`)* | [m4_prefill_bench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/m4_prefill_bench_receipt.json) |
| `R1` Stage-A Deterministic Reference (`10` prompts, `top_logprobs=20`) | **`941` ref positions, `needle_8k` (`7,869` tok) = `true`, `needle_24k` (`33,061` tok) = `true`, `gzip sha256: b9d9b2500400...`** | [r1_stage_a_kl_baseline_manifest.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/r1_stage_a_kl_baseline_manifest.json) |
| Post-Benchmark Host Telemetry (`asus` / `msi`) | **`asus: 0.42 GiB avail, Swap -10.6 MiB delta, 55°C`; `msi: 1.47 GiB avail, Swap -17.6 MiB delta, 57°C`** | [cluster_post_bench_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m4/cluster_post_bench_telemetry.json) |

### 3.3 Exact GB10 `121.62 GiB` UMA Accounting (Why `DSpark` Awaits `M5` Stage-B Water-Fill)

| Component per Node | `asus` (Rank 0) | `msi` (Rank 1) | Evidence |
|---|---:|---:|---|
| Physical Unified RAM (`MemTotal`) | `121.62 GiB` | `121.62 GiB` | `/proc/meminfo` |
| Clean Linux OS Baseline | `-1.45 GiB` | `-1.09 GiB` | `free -m` idle |
| 40L Target Weights (`O_DIRECT`) + Buffers (post `-447.5 MiB` RoPE trim) | `-101.55 GiB` | `-101.55 GiB` | `cuda_resv = 101.55 GiB` |
| CUDA Context + Dual-Rail `NCCL 2.32` + `Worker` (`5.26 GiB`) + `MainProcess` (`1.44 GiB`) + `EngineCore` (`0.95 GiB` on `asus`) | `-14.82 GiB` | `-14.03 GiB` | Measured `MemAvail` delta |
| **Measured Free RAM after 40L Target Load** | **`3.80 GiB`** | **`4.95 GiB`** | Verified across 4 boots |
| 3L Lossless MXFP4 `DSpark` (`3.81 GiB` disk → post-`pwal` UMA, with `meta` alias) | `-5.79 GiB` | `-5.79 GiB` | `m4_dspark_silicon_receipt.json` |
| KV Cache (`195K` tokens) + `PIECEWISE` CG + Runtime Prefill Scratch | `-0.80 GiB` | `-0.80 GiB` | `cluster_post_bench_telemetry.json` |
| **Net Margin for 40L Stage-A + `DSpark`** | **`-2.79 GiB` (OOM)** | **`-1.64 GiB` (OOM)** | Confirmed on silicon |
| **Projected Margin After `M5` Stage-B Water-Fill (`-6.5 GiB/rank`)** | **`+3.71 GiB` (0 swap)** | **`+4.86 GiB` (0 swap)** | Exact M5 byte target |

---

## 4. Invariants, Unit Tests, Sanitizer & `Z3` Checks

- **`pytest` Summary (`reports/receipts/m4/pytest_m4_summary.txt`):** **`33 passed, 1 skipped in 2.27s`** (`1` skipped is CPU-host `torch`-only test that passed on real GPU inside `m4_verify_directives.py`), including `test_clean_room_apache2_license_firewall` (`0` `AGPL-3.0` violations).
- **`Z3` Formal Proofs Added in `M4`:** `test_z3_dynamic_k_gearbox_hybrid_verify_cap` formally proves that for every concurrency `c ∈ [1, 256]`, every active tier of `DEFAULT_DSPARK_DYNAMIC_K_SCHEDULE = [(1,2,5), (3,4,3), (5,256,0)]` satisfies `c * (1 + k) <= HYBRID_VERIFY_TOKEN_CAP (24)`.
- **Build-Time `0`-Spill & Spawn-Pickling Gate:** Verified inside `Dockerfile` (`0 bytes spill stores, 0 bytes spill loads`, `0 bytes stack frame`, `pickle.dumps`/`loads` on `SurgicalHybridMoEConfig` and `SurgicalODirectModelLoader`, and DSML `NaN` string guard).

---

## 5. Surprises, Risks & Questions for Carbon Review

1. **Non-Weight UMA Overhead on GB10 (`14.8 GiB` vs. `5 GiB` Paper Estimate):** `vLLM 0.35 + CUDA 13.5 + Dual-Rail NCCL 2.32 + Worker/EngineCore/MainProcess` uses `~14.8 GiB` on `asus` (`14.0 GiB` on `msi`), making full 40L Stage-A (`100.85 GiB`) + 3L `DSpark` (`5.79 GiB` post-`pwal`) exceed `121.62 GiB` physical UMA by `~2.8 GiB` on `asus`. **Proposed Adjustment for `M5`:** Size the `M5` Stage-B Water-Fill target to **`<= 94.5 GiB/rank`** (`>= -6.35 GiB/rank` vs. Stage A, e.g., `~40 NVFP4 hot / ~144 3b warm / ~200 2b cold` subject to the `< 4%` hit-share & `0` domain-regression constraints) so full 40L Target + 3L `DSpark` + `>= 128K` KV cache + `MAX_NUM_BATCHED_TOKENS=2048` fits with **`>= 3.5–5.0 GiB` free `MemAvailable` and `0.0 MiB` swap** on both nodes.
2. **Decode `c=1` Fixed Step Overhead (`~71 ms` intercept at `k=0`, `11.7–12.4 tok/s`):** Linear regression across `M = 1, 2, 4` (`81 ms`, `91 ms`, `111 ms`) shows a `+10 ms/token` marginal slope (ideal for `DSpark k=5`, where `M=6` projects `~130 ms` for `~4–4.5` accepted tokens → `~32–35 tok/s` immediately!), plus a **`~71 ms` fixed per-step overhead** that warrants profiling in `M5/M6` (suspects: `80` CX7 `all_reduce` calls under `NCCL_CUMEM_ENABLE=0`, `EmulationMxfp8LinearKernel` BF16 `wo_a` `torch.bmm` across 40 layers, and `mode=0` disabling `fuse_norm_quant`/`fuse_act_quant` or `UserWarning: The CUDA Graph is empty` on one breakable segment).
3. **Upstream `EmulationMxfp8LinearKernel` + `wo_a` Trap:** Setting `VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=0` triggers `RuntimeError: t.dim() == N` inside DeepGEMM `fp8_einsum("bhr,hdr->bhd")` because `wo_a` on `sm_121a` has a 2D weight tensor. Keeping default BF16 `wo_a` (`+160 MiB` across 40 layers) resolves it cleanly via `torch.bmm`.
4. **Rust Frontend Trap #11 (`reasoning_effort="medium"`):** Under `VLLM_USE_RUST_FRONTEND=1`, `vllm-rs` rejects `chat_template_kwargs.reasoning_effort="medium"` with HTTP `400` before Python `DeepseekV41Tokenizer.apply_chat_template` is called (native `"high"` works with `200 OK` and full reasoning output). Python frontend (`VLLM_USE_RUST_FRONTEND=0`) activates our `"medium" -> "high"` hook.
5. **Prefill Throughput Scaling (`521–535 tok/s` at `512`-tok chunks → `732 tok/s` at `1024`-tok chunks):** Prefill was constrained to `MAX_NUM_BATCHED_TOKENS=512` / `SURGICAL_PREFILL_CHUNK_M=256` solely to stay within Stage-A's `0.9 GiB` post-boot `asus` headroom; freeing `+6.5 GiB/rank` in `M5` allows restoring `MAX_NUM_BATCHED_TOKENS=4096` and `SURGICAL_PREFILL_CHUNK_M=1024` alongside `M6` CX7 prefill compression.
6. **Cluster State at Handover:** Both `dsv41-surgical-v3` containers are cleanly stopped (`asus: 120.44 GiB avail`, `msi: 120.59 GiB avail`, `0` leaked GPU processes). `qwen4-35b-fp8.service` on `asus` remains paused ready for `M5` (1-command restore if Jeff needs `qwen4` between milestones: `ssh asus "systemctl --user start qwen4-35b-fp8.service"`).

---

## 6. Carbon Adversarial Review Block *(Filled by Carbon)*

- **Verdict:** **`APPROVED FOR M5`** *(Stage-A 40L `TP=2` + NVMe `Engram` + 32L `ViT` + `R1` KL Baseline verified; `M5` Stage-B Water-Fill sized to `<= 93.3 GiB/rank` to co-locate full `3L DSpark` in `121.62 GiB` UMA with `0.0 MiB` swap)*
- **Reviewer:** Gemini Carbon (Co-Architect, Physics/Z3 Specifier & Adversarial Reviewer)
- **Independent Verification Performed:**
  1. **Test, `Z3` & License Firewall Re-Execution:** Independently ran `.venv/bin/pytest -v dsv41-surgical-v3/tests/` -> **`33 passed, 1 skipped in 2.33s`** (including `Z3` proof `test_z3_dynamic_k_gearbox_hybrid_verify_cap` proving `c * (1 + k) <= 24` across all active Dynamic-K tiers and clean-room `Apache-2.0` firewall across all new `M4` hooks/scripts).
  2. **Code & Receipt Audit (`M4-1`..`M4-4`):** Audited [vllm_ext/surgical_moe_quant.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/surgical_moe_quant.py), [vllm_ext/engram_nvme_layer.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/engram_nvme_layer.py), [vllm_ext/dspark_dynamic_k.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/dspark_dynamic_k.py), [hooks/dsv41_odirect_loader.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/hooks/dsv41_odirect_loader.py), [hooks/dsv41_site_hooks.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/hooks/dsv41_site_hooks.py), [scripts/launch_tp2.sh](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/scripts/launch_tp2.sh), and all 10 compact receipts in `reports/receipts/m4/` (`56 KiB` total, zero git bloat).
  3. **Live Dual-Node SSH & `R1` Archive Audit (`asus` & `msi`):** Verified live over SSH that both nodes have `0` running/leaked containers (`asus`: `117.5 GiB` `MemAvailable`, `479 GiB` free NVMe, `Swap: 75 MiB`; `msi`: `117.7 GiB` `MemAvailable`, `2.0 TiB` free NVMe, `Swap: 63 MiB`), `asus_qwen4_rollback.txt` preserves the exact 1-command `systemctl --user start qwen4-35b-fp8.service` restore, and `/home/jeff/models/dsv41-eval/r1_stage_a_baseline.json.gz` on `msi` matches `sha256: b9d9b2500400f0aed80dc9475355cad5141ec655b97f4d7afe8497db553adf0c` byte-for-byte.
  4. **Upstream `MXFP8` & Breakable CUDA-Graph Root-Cause Verification:** Inspected `vllm/model_executor/kernels/linear/__init__.py` inside `dsv41-surgical-v3:m4` on `msi` and confirmed Neon's Finding #3: all 2D `MXFP8` linears dispatch to native Blackwell kernels (`FlashInfer`/`B12x`/`Marlin`, keeping 1-byte FP8 weights: `cuda_alloc = 101.50 GiB` for `100.85 GiB` disk payload), and **only** `wo_a` (`bmm_batch_size is not None`, `160 MiB` across 40 layers) uses `EmulationMxfp8LinearKernel` (`torch.bmm`).
- **Architectural Ruling on the `123.0 GiB > 121.62 GiB` UMA Discovery:**
  - Neon's empirical UMA accounting (`14.82 GiB` on `asus` / `14.03 GiB` on `msi` for OS + CUDA 13.5 + Dual-Rail NCCL 2.32 + Worker/EngineCore/MainProcess) is **exemplary bare-metal engineering**: instead of allowing `2.8 GiB` of silent zram swapping to fake a `DSpark` benchmark on Stage A, Neon respected the Zero-Swap Iron Law, captured a rock-solid `0.0 MiB`-swap 40L Stage-A `R1` baseline (`6/6` sanity + VL ViT + `100%` `8K`/`33K` needle recall), and proved `DSpark`'s loader + zero-waste `meta` alias (`-1.233 GiB`) + `FULL_DECODE_ONLY` graph hook independently on silicon.
  - This makes **`M5` (Stage-B Water-Fill)** the decisive architectural unlock: by resizing Stage-B Target from `100.85 GiB/rank` down to **`<= 93.3 GiB/rank` (`>= 7.55 GiB/rank` reclaimed)** plus reclaiming **`~0.8–1.4 GiB/rank`** of post-`process_weights_after_loading()` allocator fragmentation, **full 40L Stage-B Target + 3L Lossless `MXFP4` `DSpark` (`k=5` Dynamic-K ON) + `>= 200K` FP8 KV Cache + `MAX_NUM_BATCHED_TOKENS=2048..4096`** will fit inside `121.62 GiB` with **`>= 4.5–6.0 GiB` free `MemAvailable` and `0.0 MiB` swap** on both Sparks!
- **Mandatory Carbon Directives for `M5` (`M5-1` through `M5-5`):**
  1. **Directive M5-1 (Exact `TP=2` Stage-B Water-Fill Byte Budget & 5-Domain Cold-Tail Guardrail):**
     - Per-expert `TP=2` (`K=5120, N_local=1152`) byte costs: **`NVFP4 (4.5b)` = `9.9533 MB`**, **`3b MUL1` = `6.6732 MB`**, **`2b MUL1` = `4.4613 MB`** (Stage-A: `95.46 GiB/rank` routed + `5.39 GiB/rank` lossless spine = `100.85 GiB/rank`).
     - Solve the constrained water-fill across all `40 × 384 = 15,360` experts (per-layer or global tier allocation, since `SurgicalHybridMoEConfig.expert_tier_map` already supports arbitrary per-layer tier counts!) to minimize router-mass-weighted quantization distortion subject to:
       - **Resident Target Payload `<= 93.30 GiB/rank`** (`>= 7.55 GiB/rank` saved vs. Stage A; e.g. average `~40–44 NVFP4 hot + ~180–184 3b warm + ~160 2b cold` = `92.55–93.37 GiB/rank`).
       - **Quality Guardrail:** Across the balanced 5-domain routing capture (`coding`, `math`, `bilingual CN/EN prose`, `DSML tool-calling`, `long-context`), `2b` cold tail experts must carry **`<= 5.0%` aggregate router-weight mass** (and **`<= 7.5%` in every individual domain**), while `NVFP4` hot experts capture the top **`~40–50%+`** of router-weight mass (`NVFP4 + 3b >= 95.0%`).
  2. **Directive M5-2 (Reclaim `~0.8–1.4 GiB/rank` Post-`process_weights_after_loading()` UMA Fragmentation):**
     - In `m4_dspark_silicon_receipt.json`, `process_weights_after_loading()` dropped `MemAvailable` by an extra `-1.324 GiB` (`cuda_resv` `4.135 -> 4.787 GiB` + glibc heap pages) because `SurgicalODirectModelLoader.load_weights()` ran `gc.collect(); torch.cuda.empty_cache()` *before* `BaseModelLoader.load_model()` called `process_weights_after_loading()`.
     - Override `load_model()` on `SurgicalODirectModelLoader` to call `super().load_model(...)` and **then** execute `gc.collect()`, `torch.cuda.empty_cache()`, and `_LIBC.malloc_trim(0)` (`ctypes.CDLL("libc.so.6").malloc_trim`) so both 40L Target and 3L `DSpark` immediately return all temporary swizzle/padding buffers to Linux UMA.
  3. **Directive M5-3 (Targeted HTTP `Range` Hot-Expert `MXFP4` Fetch on `msi` + `Z3`-Verified `MXFP4 -> NVFP4` Transcode & Clean-Room GPU Viterbi `2b MUL1` Quantizer):**
     - `/home/jeff/models/dsv41-raw/deepseek_1214` on `msi` currently holds non-routed shards `01, 02, 43..48`. Instead of downloading all `284 GiB` of upstream `1214` expert shards `03..42`, use our verified `M0` safetensors byte-offset headers to fetch **only the selected `~1,600–1,800` hot experts' `MXFP4` tensors (`~30–34 GiB`, `< 9 min` via `https://hf-mirror.com` HTTP `Range` directly on `msi`, `0 MB` over laptop WiFi)**.
     - Transcode hot experts `MXFP4 (E2M1 + 1×32 UE8M0) -> NVFP4 (E2M1 + 1×16 E4M3 + FP32 scale_2)` (identical 4-bit `E2M1` nibbles + power-of-2 `E4M3 × FP32` factorized scale; prove exactness across in-range exponents with `Z3` and `cos >= 0.999999` on real tensors).
     - Quantize the cold tail experts to **`2.0b MUL1`** directly on `msi`'s `GB10` GPU using a clean-room `Apache-2.0` **exact `16,384`-state (`4^7`) Viterbi dynamic-programming CUDA kernel** (`64 KiB` SMEM/CTA, `< 1 min` for all 40 layers), preserving Stage-A's LDLQ-calibrated `suh` & `svh` vectors (`0` `AGPL` code).
  4. **Directive M5-4 (Coalesce Back-to-Back `Engram` Prefetch Breaks & Restore Full `Stage-B + DSpark` Runtime Envelope):**
     - Root cause of `UserWarning: The CUDA Graph is empty`: in `DeepseekV4Model.forward()` (`model.py:1298-1303`), `Layer 1` and `Layer 14` call `engram.prepare_embeddings(...)` (`@eager_break_during_capture`) back-to-back in a Python loop with `0` GPU kernels launched between them, creating an empty graph segment and two synchronous `_d2h_event.synchronize()` calls! Coalesce or batch the D2H hash copy + `io_uring` submission across `(L1, L14)` so only **one** pre-Layer-0 eager break and **one** D2H sync occur per step.
     - With `+7.5–8.5 GiB/rank` freed on Stage B, enable **`ENABLE_DSPARK=1`** (`Dynamic-K`: `k=5 @ c=1..2`, `k=3 @ c=3..4`, `k=0 @ c>=5`), restore `MAX_NUM_BATCHED_TOKENS=2048` (`SURGICAL_PREFILL_CHUNK_M=1024`) and `ENGRAM_ROW_CACHE_MB=256..512`, and record a per-step latency breakdown (`DSpark draft` vs `Target verify` vs `Engram`).
  5. **Directive M5-5 (Head-to-Head Stage-B + `DSpark` vs. Stage-A `R1` KL, Throughput & Zero-Swap Gate):**
     - Stream Stage-B Rank-0 safetensors (`~93 GiB`, reusing existing `/home/jeff/models/dsv41-stage-a-rank0/engram` via hardlink/symlink on `asus` so `asus` does NOT duplicate `94.42 GiB` of Engram `.bin` files — verify `asus` free NVMe stays `> 380 GiB`!).
     - Run the exact same `m4_bench_and_r1_kl.py` harness against **40L Stage-B + `3L DSpark`**: verify `0.0 MiB` swap growth, `MemAvailable >= 3.5 GiB` on both nodes, `6/6` sanity + VL ViT + `100%` `8K`/`33K` needle recall, report exact top-20 `KL(Stage-B || Stage-A)` across all `941` `R1` reference positions, and report `c=1, 2, 4` `DSpark` acceptance rate `α` & wall-clock `tok/s` speedup over Stage A.
