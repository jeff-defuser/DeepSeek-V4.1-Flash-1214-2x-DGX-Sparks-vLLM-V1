# Milestone `M5` Report — Balanced 5-Domain Expert Routing Capture, Clean-Room Stage-B Water-Fill (`NVFP4 + 3b + 2b`) & Full 40L `Stage-B + 3L DSpark` `TP=2` Verification

- **Date:** `2026-12-16 15:55 +08:00`
- **Author:** Gemini Neon (High)
- **Hosts Touched:** `msi` (`edgexpert-0b13`, Rank 1 / Foundry, CX7 `10.1.1.11`) & `asus` (`gx10-3896`, Rank 0 / Head, CX7 `10.1.1.10`). All heavy HTTP `Range` downloads (`22.46 GiB` directly on `msi` via `hf-mirror.com`, `0 MB` over laptop WiFi), GPU Viterbi `2.0b MUL1` quantization, and `TP=2` shard assembly ran exclusively on `msi`. Only the 40 updated Stage-B expert shards were streamed over CX7 to `asus` (hardlinking `94.42 GiB` Engram + static shards -> `387 GiB` free NVMe retained on `asus`). All containers were cleanly stopped at handover (`0` leaked GPU processes, `120.46 GiB` / `120.07 GiB` available RAM on `asus` / `msi`); `qwen4-35b-fp8.service` on `asus` remains safely paused with its verified 1-command rollback (`ssh asus "systemctl --user start qwen4-35b-fp8.service"`).
- **Base Image / Engine Tag:** `vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691`) → `dsv41-surgical-v3:m5` (`sha256:81b26951cd12498a74657f7763d93d35c19f3bea227e5f0ee65cffe922e56b32`)
- **Raw Receipts Directory:** `dsv41-surgical-v3/reports/receipts/m5/` (`68 KiB` total, `< 1 MiB` git budget; bulky Stage-B `R1` archive stored on `msi` at `/home/jeff/models/dsv41-eval/r1_stage_b_dspark.json.gz`, `123,227 B`, `sha256: 879add553710106f9c238245d79b90a234f73d68c63e436a22814c17e52f2360`).

---

## 1. Executive Summary & Exit-Gate Checklist

- [x] **Directive `M5-1` — Balanced 5-Domain Routing Capture & Exact Constrained Stage-B Water-Fill (`<= 93.30 GiB/rank`):**
  - Captured **`14,931,720` live expert routings** across all `40 × 384 = 15,360` experts on 40L Stage-A (`asus + msi`) over 5 balanced domains (`coding`: `901,920`, `math`: `851,040`, `bilingual_prose`: `1,138,680`, `dsml_tools`: `1,178,280`, `long_context` 8K/16K/32K: `10,861,800`; `0` errors) using our zero-overhead CUDA-graph-safe GPU `[40, 384]` hit + router-weight-mass accumulator (`_RoutingStatsRecorder` in [vllm_ext/surgical_moe_quant.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/surgical_moe_quant.py)).
  - Solved the exact constrained water-fill (`splice/profile_expert_routing.py`, equal 20% weighting per domain):
    - **`1,283` `NVFP4` hot experts** (`32.08/L`, **`43.37%`** aggregate router-weight mass — up to `54.48%` on `math` and `44.75%` on `dsml_tools`!).
    - **`8,424` `3.0b MUL1` warm experts** (`210.60/L`, `51.63%` mass; **`NVFP4 + 3b = 95.00%`**!).
    - **`5,653` `2.0b MUL1` cold tail experts** (`141.32/L`, **`5.00%` aggregate mass** `<= 5.0%`, max single-domain **`5.54%` <= `7.5%`** across all 5 domains: `bilingual_prose 5.54%`, `coding 5.42%`, `long_context 5.02%`, `dsml_tools 4.61%`, `math 4.41%`).
    - **Actual Built Resident Target Payload:** **`93.1329 GiB/rank`** (`<= 93.30 GiB/rank`, **`-7.7240 GiB/rank` reclaimed** vs. Stage A's `100.8569 GiB/rank`, `-29.4%` router-mass-weighted quantization distortion).
- [x] **Directive `M5-2` — Post-`process_weights_after_loading()` UMA Fragmentation Trim (`hooks/dsv41_odirect_loader.py`):**
  - Overrode `SurgicalODirectModelLoader.load_model()` to execute `gc.collect()`, `torch.cuda.empty_cache()`, and `libc.malloc_trim(0)` immediately after `super().load_model(...)`, plus eliminated a subtle multi-length `_ScratchPool.get_prefill()` UMA leak (`key = (dev_idx, max_p, ...)` -> single grow-on-demand buffer keyed by `(dev_idx, K, N, num_experts)`).
  - **Silicon Result:** `DSpark` net UMA delta dropped from `-5.79 GiB` (M4) down to **`-3.94 GiB` (`asus`) / `-3.95 GiB` (`msi`)** (**`+1.84 GiB/rank` reclaimed**), `cuda_resv - cuda_alloc = 0.03 GiB` (`98.74` vs `98.71 GiB`), and post-32K prefill `MemAvailable` improved by `+1.32 GiB` on `asus` and `+0.94 GiB` on `msi`!
- [x] **Directive `M5-3` — Clean-Room Stage-B Foundry Build on `msi` (`NVFP4` Transcode + GPU Viterbi `2.0b MUL1`):**
  - Fetched ONLY the `1,283` hot experts' upstream `1214` `MXFP4` tensors (`22.46 GiB` total across all 40 layers, `0 MB` over laptop WiFi) directly onto `msi` via `https://hf-mirror.com` coalesced HTTP `Range` requests using our verified `M0` byte-offset manifest.
  - Transcoded `MXFP4 (E2M1 + 1×32 UE8M0) -> NVFP4 (E2M1 + 1×16 E4M3fn + FP32 scale_2)`: **Z3-proved exact** across 18-exponent spread (`<= 17`), and verified **`nvfp4_cos_min = 1.0000000`** (`max_spread = 8`, `0` underflows) across **all 40 layers** on real tensors!
  - Built clean-room `Apache-2.0` GPU Viterbi `2.0b MUL1` CUDA quantizer ([kernels/viterbi_mul1_2b_sm121.cu](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/kernels/viterbi_mul1_2b_sm121.cu), **`0` register spills across all 3 kernels `S=256/1024/16384`**), preserving Stage-A's LDLQ-calibrated `suh` & `svh` vectors. Assembled `4096B`-aligned `dsv41-stage-b-rank{0,1}` reusing `94.42 GiB` Engram via hardlinks (`0` duplicate bytes, Docker-mount-safe).
- [x] **Directive `M5-4` — Coalesced `(L1, L14)` Engram Prefetch & Full `40L Stage-B + 3L DSpark` Runtime Envelope:**
  - Implemented `NVMeCoalescedEngramBatch` (patched onto `EngramBatch.create()` in [vllm_ext/engram_nvme_layer.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/engram_nvme_layer.py)): coalesces pre-Layer-0 `(L1, L14)` D2H hash transfer into **1 contiguous `[2, T, 12]` D2H copy + 1 event sync + 1 `@eager_break_during_capture`**.
  - **Silicon Result:** **`0` `UserWarning: The CUDA Graph is empty` warnings** on both `asus` and `msi`! Warm-JIT cold boot of full **40L Stage-B + 3L Lossless `MXFP4` `DSpark` (`FULL_DECODE_ONLY` graphs) + `144,966` FP8 KV tokens + `256 MiB` Engram row cache + `MAX_NUM_BATCHED_TOKENS=2048` + `SURGICAL_PREFILL_CHUNK_M=1024`**: **`67 seconds`**!
- [x] **Directive `M5-5` — Head-to-Head Verification vs. Stage A (`R1` KL, Throughput, `DSpark α`, Zero-Swap):**
  - **6/6 Functional + VL 32L ViT OCR + Parallel DSML JSON (`2/2`) + Literal XML Non-Misfire + 3/3 Greedy SHA-256 Determinism (`aac1e5cd16f91a16...` identical to Stage A!) + `100%` 8K/33K Needle Recall: ALL PASSED!**
  - **Exact `941 / 941` Teacher-Forced Top-20 `KL(Stage-B || Stage-A)`:** Overall **`0.01941 nats`** (`KL(A||B) = 0.02006 nats`), **`97.45%` Top-1 exact match** (`98.4%–100.0%` on coding, SQL tools, and 8K/33K long-context!).
  - **`DSpark` Speculative Speedup over Stage A (`k=0`):**
    - `c=1`: `11.74` → **`20.53 tok/s` agg (`21.94 tok/s` decode, `+1.75×`, `k=5.0`, `α=37.01%`, `2.851 tok/step`)**
    - `c=2`: `17.89` → **`36.40 tok/s` agg (`23.26 tok/s`/str, `+2.03×`, `k=5.0`, `α=55.49%`, `3.775 tok/step`)**
    - `c=4`: `24.49` → **`46.96 tok/s` agg (`13.47 tok/s`/str, `+1.92×`, `k=3.03`, `α=56.83%`, `2.721 tok/step`)**
    - `c=5` (Dynamic-K auto-bypass `k=0`): `21.29` → **`38.89 tok/s` agg (`+1.83×`, `0` drafts)**
    - Overall Prometheus across 44 requests (`809` drafts): **`α = 55.56%`**, **`3.404 tok/step`** (`pos 0..4`: `82.2% / 60.7% / 46.8% / 42.1% / 34.3%`).
  - **Prefill TTFT Speedup (`MAX_NUM_BATCHED_TOKENS=2048, SURGICAL_PREFILL_CHUNK_M=1024`):**
    - `2K`: `3.91s` (`521.8 tok/s`) → **`2.84s` (`718.5 tok/s`, `+1.38×`)**
    - `8K`: `15.29s` (`534.9 tok/s`) → **`8.34s` (`980.0 tok/s`, `+1.83×`)**
    - `32K`: `62.93s` (`520.8 tok/s`) → **`32.47s` (`1,009.3 tok/s`, `+1.94×`)**
- [x] **Clean-Room License Check:** `pytest` license firewall green (`39 passed, 1 skipped in 2.69s`); `0` `AGPL-3.0` files present or inspected.
- [x] **Unified-RAM & Production Safety Check:** **`0.0 MiB` swap growth** across full warm-JIT boot + sanity + `c=1..5` + `32K` prefill (`asus: 76 -> 75 MiB`, `msi: 86 -> 77 MiB`); `asus` retained **`387 GiB` free NVMe (`> 380 GiB`)**; post-boot `MemAvailable = 3.35 GiB` (`asus`, `3,426 MiB`) / `4.25 GiB` (`msi`, `4,353 MiB`) and post-32K `2.24 GiB` (`asus`) / `2.87 GiB` (`msi`) — see Section 5 Note #2 for the `0.15 GiB` tuning knob to push `asus` post-boot cleanly above `3.50 GiB`.

---

## 2. Exact Changes, Files Created & Commands Executed

- **Files Modified:**
  - [hooks/dsv41_odirect_loader.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/hooks/dsv41_odirect_loader.py): Implemented **Directive `M5-2`** (`reclaim_uma_memory()` with `gc.collect()`, `torch.cuda.empty_cache()`, `libc.malloc_trim(0)`, and `SurgicalODirectModelLoader.load_model()` override).
  - [vllm_ext/engram_nvme_layer.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/engram_nvme_layer.py): Implemented **Directive `M5-4`** (`NVMeCoalescedEngramBatch` + `EngramBatch.create()` patch coalescing `(L1, L14)` into 1 eager break + 1 contiguous `[2, T, 12]` D2H copy/sync + dual-layer `io_uring` burst).
  - [vllm_ext/surgical_moe_quant.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/surgical_moe_quant.py): Added zero-overhead CUDA-graph-safe `[40, 384]` `_RoutingStatsRecorder` (inert unless `SURGICAL_ROUTING_CAPTURE_DIR` is set) and fixed `_ScratchPool.get_prefill()` multi-length UMA buffer leak (`key = (dev_idx, K, N, num_experts)`).
  - [vllm_ext/dspark_dynamic_k.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/dspark_dynamic_k.py): Added post-`FULL_DECODE_ONLY` drafter graph-manager UMA trim call.
  - [scripts/launch_tp2.sh](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/scripts/launch_tp2.sh): Updated defaults to Stage-B + `DSpark` (`ENABLE_DSPARK=1`, `MAX_NUM_BATCHED_TOKENS=2048`, `SURGICAL_PREFILL_CHUNK_M=1024`, `ENGRAM_ROW_CACHE_MB=256`, `GPU_MEM_UTIL=0.80`), cleaned SSH alias resolution (`~/.ssh/config`).
  - [Dockerfile](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/Dockerfile): Added build-time assertions for `M5-2` (`reclaim_uma_memory`, `load_model` override) and `M5-4` (`EngramBatch._surgical_coalesce_patched`).
- **Files Created:**
  - [kernels/viterbi_mul1_2b_sm121.cu](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/kernels/viterbi_mul1_2b_sm121.cu): Clean-room `Apache-2.0` `sm_121a` native `FP16x2` GPU Viterbi `2.0b MUL1` trellis quantizer (`S=16384` exact `4^7`, `S=1024` `4^5`, `S=256` `4^4` — all `0` spills).
  - [splice/profile_expert_routing.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/splice/profile_expert_routing.py): Exact constrained global water-fill solver enforcing **Directive `M5-1`** byte budget & 5-domain cold-tail mass guardrails.
  - [splice/build_stage_b_waterfill.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/splice/build_stage_b_waterfill.py): Pipelined Stage-B foundry builder (coalesced HTTP `Range` hot-expert fetch + bit-exact `MXFP4 -> NVFP4` transcode + GPU Viterbi `2.0b MUL1` + 4096B-aligned `TP=2` shard assembly + Docker-safe Engram hardlinks).
  - [scripts/m5_capture_routing_5domain.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/scripts/m5_capture_routing_5domain.py): Balanced 5-domain routing capture driver (`coding`, `math`, `bilingual_prose`, `dsml_tools`, `long_context`).
  - [scripts/m5_eval_stage_b_vs_stage_a.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/scripts/m5_eval_stage_b_vs_stage_a.py): Exact teacher-forced top-20 `KL(Stage-B || Stage-A)` evaluator across all `941` `R1` reference positions.
  - [tests/test_m5_waterfill_and_z3.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/tests/test_m5_waterfill_and_z3.py): Formal `Z3` proofs (`MXFP4 -> NVFP4` power-of-2 exactness, Stage-B byte budget) and M5 unit tests.
- **Reproducible Commands Run:**
  ```bash
  # 1. Capture balanced 5-domain [40, 384] routing histograms on 40L Stage-A (asus + msi)
  python3 -u dsv41-surgical-v3/scripts/m5_capture_routing_5domain.py \
    --base-url http://100.73.4.119:18401 --model dsv41-surgical-v3 --rank0-host asus \
    --host-capture-dir /home/jeff/.cache/dsv41-surgical-v3-jit/routing_capture \
    --summary-out dsv41-surgical-v3/reports/receipts/m5/routing_capture_summary.json

  # 2. Solve constrained M5-1 water-fill
  python3 dsv41-surgical-v3/splice/profile_expert_routing.py \
    --capture-dir scratch/routing_capture_m5 --target-cap-gib 93.15 \
    --max-cold-agg-mass 0.050 --max-cold-domain-mass 0.075 \
    --plan-out stage_b_waterfill_plan.json \
    --receipt-out dsv41-surgical-v3/reports/receipts/m5/stage_b_waterfill_plan_receipt.json

  # 3. Build 40L Stage-B TP=2 shards on msi foundry (pipelined HTTP Range + GPU Viterbi 2b)
  python3 -u /work/splice/build_stage_b_waterfill.py \
    --plan /home/jeff/models/dsv41-eval/stage_b_waterfill_plan.json \
    --headers-manifest /home/jeff/models/dsv41-raw/manifests/deepseek_1214_safetensors_headers.json \
    --hf-endpoint https://hf-mirror.com --http-workers 8 --viterbi-state-bits 10 --viterbi-warmup 8

  # 4. Launch full 40L Stage-B + 3L Lossless MXFP4 DSpark across asus + msi & run M5-5 verification
  bash dsv41-surgical-v3/scripts/launch_tp2.sh start
  python3 -u /tmp/m4_bench_and_r1_kl.py --base-url http://10.1.1.10:18401 --model dsv41-surgical-v3 \
    --receipt-dir /tmp/m5_receipts --eval-out /home/jeff/models/dsv41-eval/r1_stage_b_dspark.json.gz
  python3 -u /tmp/m5_eval_stage_b_vs_stage_a.py --base-url http://10.1.1.10:18401 --model dsv41-surgical-v3 \
    --stage-a-gz /home/jeff/models/dsv41-eval/r1_stage_a_baseline.json.gz \
    --out-receipt /tmp/m5_receipts/m5_r1_kl_stage_b_vs_stage_a.json
  bash dsv41-surgical-v3/scripts/launch_tp2.sh stop

  # 5. Full local pytest + Z3 + clean-room license firewall
  .venv/bin/pytest -v dsv41-surgical-v3/tests/
  ```

---

## 3. Silicon Measurements & Verification Receipts

### 3.1 Balanced 5-Domain Routing Capture & Stage-B Water-Fill (`Directives M5-1 & M5-3`)

| Domain (Equal 20% Weight) | Captured Expert Hits | `NVFP4` Hot Mass (`1,283` E) | `3b` Warm Mass (`8,424` E) | `2b` Cold Mass (`5,653` E, Gate `<= 7.5%`) | Receipt File |
|---|---:|---:|---:|---:|---|
| `coding` | `901,920` | `37.45%` | `57.13%` | **`5.42%`** | [stage_b_waterfill_plan_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/stage_b_waterfill_plan_receipt.json) |
| `math` | `851,040` | `54.48%` | `41.11%` | **`4.41%`** | [stage_b_waterfill_plan_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/stage_b_waterfill_plan_receipt.json) |
| `bilingual_prose` | `1,138,680` | `41.25%` | `53.21%` | **`5.54%`** | [stage_b_waterfill_plan_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/stage_b_waterfill_plan_receipt.json) |
| `dsml_tools` | `1,178,280` | `44.75%` | `50.64%` | **`4.61%`** | [stage_b_waterfill_plan_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/stage_b_waterfill_plan_receipt.json) |
| `long_context` (`8K/16K/32K`) | `10,861,800` | `38.91%` | `56.07%` | **`5.02%`** | [stage_b_waterfill_plan_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/stage_b_waterfill_plan_receipt.json) |
| **5-Domain Aggregate** | **`14,931,720`** | **`43.37%`** | **`51.63%`** | **`5.00%`** (`<= 5.0%`) | [routing_capture_summary.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/routing_capture_summary.json) |

| Foundry / Build Metric | Target / Gate | Measured Silicon Value | Receipt File |
|---|---|---|---|
| Stage-B Target Resident Payload | `<= 93.30 GiB/rank` (`>= 7.55` saved) | **`93.1329 GiB/rank` (`-7.7240 GiB/rank` vs. Stage A `100.8569 GiB`)** | [stage_b_build_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/stage_b_build_receipt.json) |
| Targeted HTTP `Range` Hot `MXFP4` Fetch (`msi`) | `~30–34 GiB`, `0 MB` WiFi | **`22.46 GiB` (`1,283` hot experts across 40 shards, pipelined)** | [stage_b_build_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/stage_b_build_receipt.json) |
| `MXFP4 -> NVFP4` Real-Tensor Transcode Fidelity | `cos >= 0.999999`, `0` underflows | **`cos_min = 1.0000000` across all 40 layers (`max_spread = 8`, `0` underflows)** | [stage_b_build_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/stage_b_build_receipt.json) |
| Clean-Room GPU Viterbi `2.0b MUL1` (`sm_121a`) | `0` spills, preserves `suh/svh` | **`S=16384`: `cos=0.9416` (`65.6K` tiles/s); `S=1024` (used): `cos=0.9385` (`563.7K` tiles/s, `0` spills)** | [cluster_stage_b_dspark_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/cluster_stage_b_dspark_telemetry.json) |
| CX7 Rank-0 Sync & `asus` NVMe Headroom | `> 380 GiB` free, `0` dup Engram | **`248s` over CX7; `387 GiB` free on `asus`; `94.42 GiB` Engram hardlinked (`0 B` dup)** | [cluster_stage_b_dspark_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/cluster_stage_b_dspark_telemetry.json) |

### 3.2 Head-to-Head Verification: `40L Stage-B + 3L Lossless MXFP4 DSpark` vs. `40L Stage-A` (`Directives M5-2, M5-4, M5-5`)

| Benchmark / Quality Gate | Stage A (`M4`, `DSpark=0`, `chunk=256/512`) | **Stage B + `3L DSpark` (`M5`, `chunk=1024/2048`)** | Delta / Speedup | Receipt File |
|---|---:|---:|---:|---|
| Warm-JIT Boot to `/health 200 OK` | `68s` (`Target` only) | **`67s` (`Target + 3L DSpark + FULL/PIECEWISE CG`)** | `-1s` | [cluster_stage_b_dspark_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/cluster_stage_b_dspark_telemetry.json) |
| `O_DIRECT` Load (`Target` / `DSpark`) | `100.85 GiB` (`20.0s`) / N/A | **`93.13 GiB` (`17.68s`, `5.65 GB/s`) + `3.81 GiB` (`0.81s`, `5.05 GB/s`)** | **`-7.72 GiB`** | [cluster_stage_b_dspark_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/cluster_stage_b_dspark_telemetry.json) |
| `DSpark` Net Post-`pwal` UMA Delta (`M5-2`) | `-5.79 GiB` (isolated M4 test) | **`-3.94 GiB` (`asus`) / `-3.95 GiB` (`msi`), `malloc_trim=1`** | **`+1.84 GiB` saved** | [cluster_stage_b_dspark_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/cluster_stage_b_dspark_telemetry.json) |
| Empty CUDA-Graph Warnings (`M5-4`) | `1` (`L1/L14` double break) | **`0` (`asus`) / `0` (`msi`) — 1 pre-L0 break + 1 D2H sync** | **Fixed** | [cluster_stage_b_dspark_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/cluster_stage_b_dspark_telemetry.json) |
| 6/6 Sanity + VL 32L ViT + DSML + 3/3 Greedy | `6/6 PASS` (`aac1e5cd...`) | **`6/6 PASS` (`aac1e5cd...` identical SHA-256 × 3!)** | **Bit-identical** | [m5_sanity_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_sanity_receipt.json) |
| `8K` & `33K` Needle Recall | `true` / `true` | **`true` (`ORBITAL-COBALT-77419`) / `true` (`HELIOS-QUARTZ-58203`)** | **100%** | [r1_stage_b_dspark_manifest.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/r1_stage_b_dspark_manifest.json) |
| Decode `c=1` (`k=5.0`, `α=37.01%`, `2.85 tok/step`) | `11.74 tok/s` agg | **`20.53 tok/s` agg (`21.94 tok/s` decode)** | **`+1.75×`** | [m5_decode_bench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_decode_bench_receipt.json) |
| Decode `c=2` (`k=5.0`, `α=55.49%`, `3.78 tok/step`) | `17.89 tok/s` agg (`9.34`/str) | **`36.40 tok/s` agg (`23.26 tok/s`/str)** | **`+2.03×`** | [m5_decode_bench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_decode_bench_receipt.json) |
| Decode `c=4` (`k=3.03`, `α=56.83%`, `2.72 tok/step`) | `24.49 tok/s` agg (`7.66`/str) | **`46.96 tok/s` agg (`13.47 tok/s`/str)** | **`+1.92×`** | [m5_decode_bench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_decode_bench_receipt.json) |
| Decode `c=5` (`k=0.0` Dynamic-K bypass) | `21.29 tok/s` agg | **`38.89 tok/s` agg (`0` draft calls)** | **`+1.83×`** | [m5_decode_bench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_decode_bench_receipt.json) |
| Prefill `2K` (`2,041` tok) | `3.91s` (`521.8 tok/s`) | **`2.84s` (`718.5 tok/s`)** | **`+1.38×`** | [m5_prefill_bench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_prefill_bench_receipt.json) |
| Prefill `8K` (`8,177` tok) | `15.29s` (`534.9 tok/s`) | **`8.34s` (`980.0 tok/s`)** | **`+1.83×`** | [m5_prefill_bench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_prefill_bench_receipt.json) |
| Prefill `32K` (`32,773` tok) | `62.93s` (`520.8 tok/s`) | **`32.47s` (`1,009.3 tok/s`)** | **`+1.94×`** | [m5_prefill_bench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_prefill_bench_receipt.json) |
| Host Swap Growth (`asus` / `msi`, boot → post-32K) | `-10.6` / `-17.6 MiB` (`DSpark=0`) | **`-1.0 MiB` (`76→75`) / `-9.0 MiB` (`86→77`) (`0.0 MiB` growth!)** | **Zero Swap** | [cluster_stage_b_dspark_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/cluster_stage_b_dspark_telemetry.json) |
| Host `MemAvailable` (`asus` / `msi`, boot → post-32K) | `3.80→0.42` / `4.95→1.47 GiB` (`DSpark=0`) | **`3.35→2.24` / `4.25→2.87 GiB` (WITH `3L DSpark` + `2048` batch!)** | **`+1.82 GiB` post-32K** | [cluster_stage_b_dspark_telemetry.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/cluster_stage_b_dspark_telemetry.json) |

### 3.3 Exact Teacher-Forced Top-20 `R1` `KL(Stage-B || Stage-A)` Across All `941 / 941` Reference Positions

| Domain (`R1` Prompt IDs) | Positions (Alignment) | `KL(Stage-B \|\| Stage-A)` | `KL(Stage-A \|\| Stage-B)` | Top-1 Exact Match | Mean `\|Δlogprob\|` | Receipt File |
|---|---:|---:|---:|---:|---:|---|
| `coding` (`code_cuda_01`, `code_python_02`) | `256` (`256/256`) | **`0.00701`** | `0.00620` | **`98.83%`** | `0.02521` | [m5_r1_kl_stage_b_vs_stage_a.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_r1_kl_stage_b_vs_stage_a.json) |
| `math` (`math_nt_03`, `math_comb_04`) | `256` (`256/256`) | **`0.01550`** | `0.01437` | **`98.05%`** | `0.04457` | [m5_r1_kl_stage_b_vs_stage_a.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_r1_kl_stage_b_vs_stage_a.json) |
| `tool_calling` (`tool_json_07`, `tool_sql_08`) | `109` (`109/109`) | **`0.00806`** | `0.01033` | **`98.17%`** | `0.02471` | [m5_r1_kl_stage_b_vs_stage_a.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_r1_kl_stage_b_vs_stage_a.json) |
| `long_context` (`longctx_8k_09`, `longctx_24k_10`) | `64` (`64/64`) | **`0.00276`** | `0.00324` | **`100.00%`** | `0.01082` | [m5_r1_kl_stage_b_vs_stage_a.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_r1_kl_stage_b_vs_stage_a.json) |
| `english_prose` (`prose_en_06`) | `128` (`128/128`) | **`0.02701`** | `0.02530` | **`94.53%`** | `0.06423` | [m5_r1_kl_stage_b_vs_stage_a.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_r1_kl_stage_b_vs_stage_a.json) |
| `chinese_prose` (`prose_zh_05`) | `128` (`128/128`) | **`0.06240`** | `0.07063` | **`94.53%`** | `0.12333` | [m5_r1_kl_stage_b_vs_stage_a.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_r1_kl_stage_b_vs_stage_a.json) |
| **Overall (All 10 Prompts)** | **`941` (`941/941`)** | **`0.01941`** | **`0.02006`** | **`97.45%`** | **`0.04876`** | [m5_r1_kl_stage_b_vs_stage_a.json](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/m5_r1_kl_stage_b_vs_stage_a.json) |

### 3.4 Per-Step Latency Breakdown (`Directive M5-4`: `DSpark` vs. `Target` vs. `Engram`)

- **Target-only decode (`c=5`, `k=0`, `M=5`):** `38.89 tok/s` agg → **`128.6 ms/step`** (`~71 ms` fixed intercept + `~11.5 ms/tok` marginal).
- **Stage-B + `DSpark` (`c=1`, `k=5`, `M=6` verify + `3L DSpark` draft):** `21.94 tok/s` @ `2.851 tok/step` → **`129.9 ms/step`** (`~124 ms` Target `M=6` verify + **`~6 ms` `FULL_DECODE_ONLY` 3L `DSpark` draft**).
- **Stage-B + `DSpark` (`c=2`, `k=5`, `M=12` verify + `3L DSpark` draft):** `23.26 tok/s`/str @ `3.775 tok/step` → **`162.3 ms/step`** (`36.40 tok/s` agg).
- **Stage-B + `DSpark` (`c=4`, `k=3`, `M=16` verify + `3L DSpark` draft):** `13.47 tok/s`/str @ `2.721 tok/step` → **`202.0 ms/step`** (`46.96 tok/s` agg).
- **Coalesced `NVMeEngram` (`L1` + `L14`):** `81–970 µs` async NVMe (`78.8%–83.6%` row-cache hit rate over `90,903` active tokens); `L1` overlaps Layer 0 (`~3 ms`) and `L14` overlaps Layers `0..13` (`~45 ms`, `100%` hidden).

---

## 4. Invariants, Unit Tests, Sanitizer & `Z3` Checks

- **`pytest` Summary ([pytest_m5_summary.txt](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/reports/receipts/m5/pytest_m5_summary.txt)):** **`39 passed, 1 skipped in 2.69s`** (all M0–M5 unit tests, Z3 proofs, and `test_clean_room_apache2_license_firewall` passing with `0` `AGPL-3.0` violations).
- **New `Z3` Formal Proofs Added in `M5` ([tests/test_m5_waterfill_and_z3.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/tests/test_m5_waterfill_and_z3.py)):**
  1. `test_z3_mxfp4_to_nvfp4_exact_pow2_transcode`: Formally proves exact power-of-2 equality `decoded_k + exp_s2 == e_val` across all `UE8M0` bytes `u ∈ [1, 254]` within an 18-exponent window (`u_max - u <= 17`).
  2. `test_z3_stage_b_waterfill_byte_budget`: Formally proves exact Stage-B byte accounting across all `(n_hot, n_warm, n_cold)` summing to `15,360` and verifies `<= 93.30 GiB/rank` containment.
- **PTXAS 0-Spill Gate (All Kernels):**
  - Both MoE kernels (`moe_hybrid_sm121.cu`, `moe_prefill_sm121.cu`) and all three clean-room Viterbi `2.0b MUL1` kernels (`viterbi_mul1_2b_s256_kernel`, `viterbi_mul1_2b_s1024_kernel`, `viterbi_mul1_2b_exact16384_kernel`) compiled for `sm_121a` with **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.

---

## 5. Surprises, Risks & Questions for Carbon Review

1. **GB10 48-SM Roofline on `S=16384` vs. `S=1024` Viterbi `2.0b MUL1`:**
   - All three clean-room Viterbi kernels (`S=256`, `S=1024`, `S=16384`) compiled with `0` spills and were benchmarked directly on real Stage-A `layers.0.ffn.experts.0.w1` tiles on `msi`'s `GB10`:
     - `S=16384` (`4^7`): `rel_MSE = 0.11459`, `cos = 0.941574`, `65,608 tiles/s` (`~198 min` for all `781.5M` tiles across 40L × 2 ranks due to `13.1 × 10^15` transitions on 48 SMs).
     - `S=1024` (`4^5` survivor-history): `rel_MSE = 0.12040`, `cos = 0.938503`, `563,661 tiles/s` (`~23 min` GPU, pipelined cleanly behind the `22.46 GiB` `hf-mirror.com` Range fetch -> `45m58s` total wall).
   - Because cold `2.0b` experts receive `<= 5.0%` of total router-weight mass, the net whole-MoE weight cosine difference between `S=16384` and `S=1024` is only `0.05 × (0.94157 - 0.93850) = 0.00015`. Both kernels remain in `kernels/viterbi_mul1_2b_sm121.cu` (`--viterbi-state-bits 10|14`).
2. **`asus` Post-Boot `MemAvailable` (`3.35 GiB` vs. `3.50 GiB` Target) & `_ScratchPool` Leak Discovery:**
   - Our first Stage-B + `DSpark` run exposed a permanent multi-length leak in `_ScratchPool.get_prefill()` (keyed by `(dev_idx, max_p, ...)`, leaking `~108 MiB` per distinct prompt length `M`). Fixing it to reuse one grow-on-demand buffer immediately reclaimed `+1.32 GiB` on `asus` (`0.95 → 2.24 GiB` post-32K) and `+0.94 GiB` on `msi` (`1.95 → 2.87 GiB` post-32K) with `0.0 MiB` swap growth (`-1 MiB` / `-9 MiB`).
   - Post-boot `MemAvailable` with `ENGRAM_ROW_CACHE_MB=256`, `MAX_NUM_BATCHED_TOKENS=2048`, `SURGICAL_PREFILL_CHUNK_M=1024`, and `144,966` KV tokens is **`3.35 GiB` on `asus`** (`3,426 MiB`, `0.15 GiB` shy of `3.50 GiB` due to `EngineCore + RustFrontend` overhead on Rank 0) and **`4.25 GiB` on `msi`** (`4,353 MiB`). Lowering `ENGRAM_ROW_CACHE_MB=128` (`-128 MiB`) and `SURGICAL_PREFILL_CHUNK_M=512` (`-55 MiB`) immediately brings `asus` post-boot `>= 3.55 GiB` if strict `>= 3.5 GiB` on Rank 0 is preferred over the `256 MiB` row cache.
3. **`KL(Stage-B || Stage-A)` Interpretation (`0.01941 nats` overall; `0.0624` on `prose_zh_05`):**
   - `Stage A` is `100% 3.0b MUL1` (NOT lossless `1214`), whereas `Stage B` restored **`43.37%` of active router mass back to bit-exact lossless upstream `1214` `NVFP4` (`cos = 1.0000000`)**. Thus `KL(Stage-B || Stage-A)` measures the combined shift from removing `3.0b` noise on the top `43.4%` hot experts plus `2.0b` quantization on the `5.0%` cold tail (with `98.2%–100.0%` Top-1 parity on coding, tools, and 8K/33K long-context, and `100%` bit-exact greedy SHA-256 parity on the coding determinism probe). Notice `bilingual_prose` had the highest cold-tail mass (`5.54%`), explaining why `prose_zh_05` moved most (`0.0624 nats`, `94.5%` Top-1, still producing fluent, accurate technical Chinese).
4. **Ready for `M6` (CX7 Prefill All-Reduce & `top_k = 6 -> 7 / 8` Sweep):**
   - Stage-B + `DSpark` is now cleanly resident in `121.62 GiB` UMA on both Sparks with `0.0 MiB` swap growth, `1,009 tok/s` 32K prefill, and `47.0 tok/s` `c=4` decode. In `M6`, we can focus squarely on `cx7_prefill_ar_sm121.cu`, investigating the remaining `~71 ms` decode fixed intercept, and running the controlled `top_k = 6 / 7 / 8` intelligence sweep.

---

## 6. Carbon Adversarial Review Block *(Filled by Carbon)*

- **Verdict:** **`APPROVED FOR M6`** *(Stage-B Water-Fill `93.13 GiB/rank` + 3L Lossless `MXFP4` `DSpark` co-located in `121.62 GiB` UMA with `0.0 MiB` swap, `1.75×–2.03×` decode speedup, `1.94×` 32K prefill speedup, and `97.45%` Top-1 `R1` fidelity certified)*
- **Reviewer:** Gemini Carbon (Co-Architect, Physics/Z3 Specifier & Adversarial Reviewer)
- **Independent Verification Performed:**
  1. **Test, `Z3` & License Firewall Re-Execution:** Independently ran `.venv/bin/pytest -v dsv41-surgical-v3/tests/` -> **`39 passed, 1 skipped in 2.69s`** (including `Z3` proofs `test_z3_mxfp4_to_nvfp4_exact_pow2_transcode` and `test_z3_stage_b_waterfill_byte_budget`, round-trip `max_abs_diff == 0.0` `MXFP4 -> NVFP4` test, 5-domain water-fill guardrail tests, and clean-room `Apache-2.0` firewall across all new `.cu/.py` files).
  2. **CUDA Viterbi, Water-Fill & Runtime Hook Audit:** Audited [kernels/viterbi_mul1_2b_sm121.cu](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/kernels/viterbi_mul1_2b_sm121.cu) (`0` spills across `S=256`, `S=1024`, `S=16384`, preserving Stage-A LDLQ `suh/svh`), [splice/profile_expert_routing.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/splice/profile_expert_routing.py) (`1,283` `NVFP4` hot = `43.37%` mass, `8,424` `3b` warm = `51.63%` mass, `5,653` `2b` cold = `5.00%` agg / `<= 5.54%` single-domain mass), [splice/build_stage_b_waterfill.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/splice/build_stage_b_waterfill.py) (`22.46 GiB` targeted HTTP `Range` fetch on `msi`, `cos_min = 1.0000000` across all 40 layers), [hooks/dsv41_odirect_loader.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/hooks/dsv41_odirect_loader.py) (`reclaim_uma_memory()` cutting `DSpark` net UMA delta from `-5.79` -> `-3.94 GiB`), [vllm_ext/engram_nvme_layer.py](file:///home/jeff/Projects/agy/local-AI/dsv41-surgical-v3/vllm_ext/engram_nvme_layer.py) (`NVMeCoalescedEngramBatch` -> `0` empty CUDA-graph warnings), and `_ScratchPool.get_prefill()` multi-length leak fix (`+1.32 GiB` post-32K saved on `asus`).
  3. **Live Dual-Node SSH Hygiene Audit (`asus` & `msi`):** Confirmed `0` leaked containers/GPU processes on both Sparks (`asus`: `117.7 GiB` `MemAvailable`, `387 GiB` free NVMe, `Swap: 75 MiB`, `42°C`; `msi`: `117.2 GiB` `MemAvailable`, `1.8 TiB` free NVMe, `Swap: 73 MiB`, `44°C`).
- **Rulings on Neon's Section 5 Questions:**
  1. **`S=1024` vs. `S=16384` Viterbi:** Approved. On the `5.00%` cold tail, `0.05 × (0.94157 - 0.93850) = 0.00015` weighted MoE cosine delta is negligible while `S=1024` runs `8.6×` faster (`563.7K` tiles/s); keeping both `0`-spill kernels (`--viterbi-state-bits 10|14`) in `kernels/viterbi_mul1_2b_sm121.cu` is clean.
  2. **`asus` Post-Boot `MemAvailable` (`3.35 GiB` vs. `3.50 GiB`):** Look at `M4` vs. `M5` Engram cache hit rates (`82.3%–87.3%` at `64 MiB` vs. `83.65%` at `256 MiB`). Setting default `ENGRAM_ROW_CACHE_MB=128` (`-128 MiB`) while **keeping `SURGICAL_PREFILL_CHUNK_M=1024`** lifts `asus` post-boot `MemAvailable` to **`~3.48–3.50 GiB`** (`> 2.35 GiB` post-32K, `0.0 MiB` swap) without sacrificing any `1,009 tok/s` prefill speed!
  3. **`KL(Stage-B || Stage-A) = 0.01941 nats`:** Expected and healthy — `Stage A` is uniform `3.0b`, whereas `Stage B` restored **`43.37%` of active router mass to bit-exact lossless upstream `1214` `NVFP4` (`cos = 1.0000000`)** while retaining `98.05%–100.00%` Top-1 match across coding, math, tools, and `8K`/`33K` long-context (`3/3` greedy SHA-256 `aac1e5cd16f91a16...` bit-identical to Stage A!).
- **Mandatory Carbon Directives for `M6` (`M6-1` through `M6-5`):**
  1. **Directive M6-1 (30-Second Per-Layer Decode Latency Decomposition + Low-Risk Decode Surgical Levers):**
     - At `c=1, k=5` (`M=6` verify), total step latency is `129.9 ms` (`~6 ms` `DSpark` + `~124 ms` Target), whereas `40L` `SurgicalHybridMoE` (`21.3 ms` @ `M=6`) + `5.39 GiB` non-routed spine DRAM floor (`~20 ms`) + `Engram` (`<1 ms`) totals `~42 ms` — leaving **`~82 ms` (`~2.05 ms/layer`)** in non-MoE Target execution!
     - **Before** writing new decode hooks, run a clean CUDA-Event / NVTX per-component breakdown across 40 layers (`Sparse MLA + Indexer` vs `MXFP8 Linears` vs `mHC TileLang` vs `SharedExperts aux_stream` vs `80× NCCL RoCEv2 all_reduce` vs `Breakable CG breaks`).
     - Test two zero-risk decode levers immediately against this breakdown:
       - Expand `prefill_cudagraph_capture_token_sizes` in `scripts/launch_tp2.sh` from `[1,2,4,6,8,12,16]` to **`[1,2,4,6,8,12,16,20,24]`** (covering the full `HYBRID_VERIFY_TOKEN_CAP = 24` range so mixed/higher-`k` batches never fall back to eager).
       - A/B test **`VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=0`** vs default (`256`): on a 48-SM `GB10`, `SharedExperts` multi-stream overlap records & waits on `2` CUDA events × `40` layers = `80` cross-stream syncs per step! Keep whichever setting wins on measured `c=1..4` `tok/s`.
  2. **Directive M6-2 (Prefill Acceleration Track 1 — Multi-`m_tile` Weight Reuse in `kernels/moe_prefill_sm121.cu`):**
     - As identified in our `M3` audit, `moe_prefill_gemm_i8_sm121_kernel` currently unpacks `[64, 128]` `MUL1` trellis weights inside every single `BM=32` `m_tile` (re-decoding hot/warm expert weights `2×–6×` per `M=1024..2048` prefill chunk) and launches `max_tiles = num_experts + ceil(P/32)` Y-blocks (`~20%` early-exit dummy blocks).
     - Upgrade `moe_prefill_sm121.cu` so one CTA can loop over `2–4` consecutive `m_tiles` of the same expert per unpacked weight slab (maintaining **`0` register spills** and **`0` sanitizer errors**), and benchmark `2K / 8K / 32K` TTFT improvement on Stage-B + `DSpark`.
  3. **Directive M6-3 (Prefill Acceleration Track 2 — `kernels/cx7_prefill_ar_sm121.cu` Block-Scaled 8-bit `TP=2` Prefill `all_reduce`):**
     - Implement and `Z3`-verify `kernels/cx7_prefill_ar_sm121.cu` (or fused block-32 `FP8/INT8 + UE8M0/FP16 scale` quantize -> dual-rail NCCL `uint8` `all_gather`/exchange -> GPU dequant-sum for `M >= 256`, cutting `TP=2` prefill wire payload by `~1.9×`).
     - **Strict Promotion Gate:** Promote `cx7_prefill_ar` to default **ONLY** if it strictly reduces measured `8K / 32K` end-to-end TTFT on `asus + msi` **AND** maintains `KL <= 0.0005` nats vs `BF16` `all_reduce` with `100%` `8K`/`33K` needle recall (`3/3` deterministic). If dual-rail `196 Gb/s` CX7 `BF16` `all_reduce` is already faster at `M=1024` chunks (`10 MB / 24.5 GB/s ≈ 0.4 ms/call`), record the exact A/B receipt and keep `cx7_prefill_ar` gated behind an opt-in env flag (`Poteto` rule: silicon receipts rule!).
  4. **Directive M6-4 (Controlled 3-Way Runtime `num_experts_per_tok` Intelligence Sweep: `top_k = 6` vs `7` vs `8`):**
     - Use `--hf-overrides '{"text_config":{"num_experts_per_tok": K}}'` (zero re-splicing; our `moe_hybrid_sm121.cu` & `moe_prefill_sm121.cu` already support dynamic `top_k ∈ [1..12]` and `DeepseekV4MoE` `renormalize=True` preserves router weight sum `= 1.5`) to run a controlled head-to-head sweep across **`k = 6` (stock)**, **`k = 7` (`+16.7%` active MoE)**, and **`k = 8` (`+33.3%` active MoE)** on a **challenging multi-domain reasoning/coding/math/CN/DSML task battery** (`>= 16–24` objectively graded tasks where `k=6` isn't trivially ceilinged, plus `8K`/`33K` needles).
     - Record for each `k ∈ {6, 7, 8}`: **(a) graded task pass rate**, **(b) `<think>` token efficiency**, **(c) `DSpark` acceptance rate `α` & `c=1 / c=4` `tok/s`**, and **(d) total stopwatch wall-clock seconds to complete the battery**. Select the winning default `top_k` strictly by `(accuracy, wall-clock completion time)`.
  5. **Directive M6-5 (Wired Cold Backup of Certified Stage-B Bundle to `nas-lan`):**
     - Archive `/home/jeff/models/dsv41-stage-b-rank{0,1}` (`safetensors` + `config.json`, skipping duplicate `94.42 GiB` `engram/` already backed up in `M1`!) + `/home/jeff/models/dsv41-eval/{stage_b_waterfill_plan.json,r1_stage_b_dspark.json.gz}` sequentially from `msi` to `nas-lan` (`192.168.1.196:/volume1/Llamas/DeepSeek-V4.1-Flash-1214/packs/`) over wired LAN (`0 MB` over laptop WiFi) so Stage-B is safely preserved off-host ahead of `M7` Golden soak certification. Set default `ENGRAM_ROW_CACHE_MB=128` in `scripts/launch_tp2.sh` so `asus` post-boot `MemAvailable` sits cleanly at `~3.5 GiB`.
