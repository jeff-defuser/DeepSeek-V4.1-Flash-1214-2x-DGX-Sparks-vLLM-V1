# Milestone `M1` Report — Stage-A Lossless-Spine `TP=2` Pre-Sharded Splice, Zero-Straddle Engram Packing & `O_DIRECT` Loader

- **Date:** `2026-12-15 16:08 +08:00`
- **Author:** Gemini Neon (High)
- **Hosts Touched:** `msi` (`edgexpert-0b13` — idle user proc cleanup, direct wired `hf-mirror.com` ingress, `TP=2` Engram packing & Stage-A splicing, `104.67 GiB` Rank-1 `O_DIRECT` cold-load benchmarks, nightly container PyTorch GPU load test, and sequential wired-LAN NFS archiving to `nas-lan` `192.168.1.196`) / `asus` (`gx10-3896` — strictly read-only baseline check only; **`qwen4-35b-fp8` (`qwen4-surgical-v2.31:golden`) remained 100% live and undisturbed with `SwapUsed == 0.0 MiB`**)
- **Pinned Base Image Digest:** `vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`linux/arm64` manifest `sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691`)
- **Raw Receipts Directory:** `dsv41-surgical-v3/reports/receipts/m1/`

---

## 1. Executive Summary & Exit-Gate Checklist

- [x] **Directive 5 (`msi` Cleanup & Clean Baseline):** **PASSED.** Stopped authorized idle user processes (`comfyui` PID `1541735`/`1541733`, `~/studio` PID `8114`/`8096`/`8094`) on `msi` — `MemAvailable` rose from `112.15 → 117.18 GiB`, `SwapUsed` dropped from `1,210.5 MiB → 6.4 MiB` (only root daemons; `0` user swap, `0` GPU processes).
- [x] **Directive 4 (Direct `hf-mirror.com` Wired Download on `msi` + Sequential `nas-lan` Cold Backup):** **PASSED.** Downloaded all **`59/59` required Stage-A files (`396.8213 GiB`, `48/48` logical shards)** directly on `msi` over wired `enP7s7` (`~55–81 MB/s`, **`0 MB` through `omarchy` laptop WiFi**) with **100% LFS `SHA-256` verification (`0` mismatches)**. Sequentially archived **`595.91 GiB`** (`raw/deepseek_1214` `199.13 GiB` + `raw/diffbot_exl3_3bpw` `197.69 GiB` + finished `packs/stage-a-rank0` `199.09 GiB`) over wired LAN NFS to `192.168.1.196:/volume1/Llamas/DeepSeek-V4.1-Flash-1214/` at `229–251 MB/s`.
- [x] **Directive 1 (`Z3`-Verified `pack_engram_tp2.py` — Zero-Straddle `4,096 B` `O_DIRECT` + Exact Prime `head_sizes`):** **PASSED.** Extracted exact 24-prime `head_sizes` per layer directly from nightly `vllm.models.deepseek_v41.common.engram.EngramLayout` (`L1`: Rank 0 `192,001,740` / Rank 1 `192,004,428` rows; `L14`: Rank 0 `192,007,016` / Rank 1 `192,009,666` rows). Packed separate `256 B` `.weights.bin` (`16` rows/4K sector) and `8 B` `.scales.bin` (`512` rows/4K sector) files (`94.4159 GiB` Rank 0, `94.4172 GiB` Rank 1) + extracted `157.6 MB/rank` resident `engram_proj.safetensors` (`wkv/q/k`). **`Z3` proved `0` sector straddling (UNSAT)** and `288` sampled/sector-boundary rows verified bit-exact (`0` mismatches).
- [x] **Directive 2 (`build_stage_a_tp2.py` + `dsv41_odirect_loader.py` — Matched `TP=2` Pre-Sharded Contract):** **PASSED.** Spliced all `46` resident shards into `4,096 B`-aligned Rank-0 & Rank-1 packs (**`104.6696 GiB` / `47` shards / `1,934` tensors per rank** in `209.99 s`), matched to nightly `vLLM` parameter shapes (`vllm_tp2_param_spec.json`). Verified bit-exact reconstruction across **`30,282` source tensors in 12 sampled shards spanning all organs (`0` mismatches)**, and verified PyTorch GPU loading + zero-double-slice guard inside `cu135-nightly-44d15cc4`.
- [x] **Exit Gate (`O_DIRECT` Cold Load `<= 25 s` & `~0 MiB` Page-Cache Shadow on `msi`):** **PASSED.**
  - **Pass A (Streaming `O_DIRECT`, zero memory pressure):** **`23.577 s`** (`4.767 GB/s`), **`cached_delta_MiB = +0.76 MiB`** (vs `<= 64 MiB` target — `0.0007%` shadow!), **`swap_delta_MiB = 0.0 MiB`**, `0` checksum mismatches.
  - **Pass B (Full `104.67 GiB` held simultaneously resident in RAM):** **`21.518 s`** (**`5.223 GB/s`**), **`after_MemAvailable = 12.348 GiB`**, **`swap_delta_MiB = 0.0 MiB`**, `0` checksum mismatches.
- [x] **Clean-Room License & Git Hygiene Check (Directive 3):** **`0` `AGPL-3.0` / `vllm-exl3` files** anywhere; `12/12` `pytest` passing (including firewall check); **`0` files `> 5 MiB`** in `reports/receipts/m1/`.
- [x] **Unified-RAM & Production Safety Check:** `asus` `qwen4-35b-fp8` untouched (`SwapUsed == 0.0 MiB` pre & post); `msi` `SwapUsed` delta == `0.0 MiB` across all `O_DIRECT` benchmarks (`1,973.9 GiB` free on `msi` NVMe).

---

## 2. Exact Changes, Files Created & Commands Executed

- **Files Added / Updated:**
  - `dsv41-surgical-v3/scripts/m1_download_stage_a.py` — Clean-room multi-connection parallel HTTP Range downloader (`hf-mirror.com`, `fallocate`, `pwrite`, resumable `.part.state.json`, strict LFS `SHA-256` verification, hard `vllm-exl3` blocklist).
  - `dsv41-surgical-v3/scripts/m1_backup_to_nas.sh` — Sequential single-stream wired-LAN NFS archive wrapper (`rsync -rlt --no-perms --no-owner --no-group --whole-file --inplace`).
  - `dsv41-surgical-v3/splice/pack_engram_tp2.py` — Exact prime-boundary `TP=2` Engram packer (zero-straddle separate `256 B` weights & `8 B` scales `4,096 B`-aligned `.bin` files + resident `engram_proj.safetensors` extractor + boundary row verifier).
  - `dsv41-surgical-v3/splice/build_stage_a_tp2.py` — `4,096 B`-aligned `TP=2` pre-sharded Stage-A splicer (lossless `1214` spine/vision/aligner/embed/lm_head/DSpark + stacked `384`-expert `diffbot` `3.0b MUL1` banks + pre-fused `fused_wqa_wkv`, `fused_wkv_wgate`, `shared_experts.gate_up_proj` + built-in bit-exact reconstruction verifier).
  - `dsv41-surgical-v3/hooks/dsv41_odirect_loader.py` — `4,096 B`-aligned `O_DIRECT` safetensors loader (even headers read via `O_DIRECT`; zero-double-slice exact shape guard; multi-threaded `libc.pread` DMA into `posix_memalign(4096)` buffers or PyTorch GPU parameters).
  - `dsv41-surgical-v3/tests/test_m1_splice_and_z3.py` — 4 formal `Z3` proofs + 3 end-to-end synthetic bit-exact unit tests.
  - `dsv41-surgical-v3/tests/test_m0_manifest_ledger.py` — Added `m1_download_stage_a.py` (guard script) to firewall allowlist.
  - `dsv41-surgical-v3/reports/receipts/m1/` — 13 compact JSON/text receipts (all `<= 22 KB`).
  - `dsv41-surgical-v3/reports/M1_splice_report.md` — This report.

- **Reproducible Commands Run:**
  ```bash
  # 1. Stop idle comfyui & ~/studio on msi and record clean baseline
  dsv41-surgical-v3/scripts/m0_preflight_probe.sh --phase baseline --tag m1_clean --receipt-dir dsv41-surgical-v3/reports/receipts/m1

  # 2. Extract authoritative EngramLayout & TP=2 param spec from nightly container on msi
  #    -> reports/receipts/m1/vllm_tp2_param_spec.json

  # 3. Direct wired hf-mirror.com multi-connection Stage-A download on msi (59 files, 396.82 GiB)
  python3 dsv41-surgical-v3/scripts/m1_download_stage_a.py \
    --build-manifest-from dsv41-surgical-v3/reports/receipts/m0/manifests \
    --manifest dsv41-surgical-v3/reports/receipts/m1/stage_a_download_manifest.json
  # (executed directly on msi with --endpoint https://hf-mirror.com --workers 32)

  # 4. Run Z3 formal proofs + synthetic unit tests (12/12 passed)
  .venv/bin/pytest -v dsv41-surgical-v3/tests/test_m0_manifest_ledger.py dsv41-surgical-v3/tests/test_m1_splice_and_z3.py

  # 5. Pack TP=2 Engram NVMe tables & splice all 46 Stage-A shards on msi
  ssh msi "taskset -c 5-9,15-19 python3 -u /home/jeff/dsv41-m1-work/pack_engram_tp2.py \
    --raw-1214-dir /home/jeff/models/dsv41-raw/deepseek_1214 \
    --rank0-dir /home/jeff/models/dsv41-stage-a-rank0 \
    --rank1-dir /home/jeff/models/dsv41-stage-a-rank1 --verify-samples 64"
  ssh msi "taskset -c 5-9,15-19 python3 -u /home/jeff/dsv41-m1-work/build_stage_a_tp2.py \
    --raw-1214-dir /home/jeff/models/dsv41-raw/deepseek_1214 \
    --raw-diffbot-dir /home/jeff/models/dsv41-raw/diffbot_exl3_3bpw \
    --rank0-dir /home/jeff/models/dsv41-stage-a-rank0 \
    --rank1-dir /home/jeff/models/dsv41-stage-a-rank1 --workers 4 \
    --verify-shards 1,2,3,4,15,22,30,42,43,44,45,46"

  # 6. Benchmark Rank-1 (104.67 GiB) O_DIRECT load (streaming + full-resident) on idle msi NVMe
  ssh msi "taskset -c 5-9,15-19 python3 /home/jeff/dsv41-m1-work/dsv41_odirect_loader.py \
    --rank-dir /home/jeff/models/dsv41-stage-a-rank1 --expected-rank 1 --threads 8 --no-hold-resident"
  ssh msi "taskset -c 5-9,15-19 python3 /home/jeff/dsv41-m1-work/dsv41_odirect_loader.py \
    --rank-dir /home/jeff/models/dsv41-stage-a-rank1 --expected-rank 1 --threads 8"

  # 7. Sequential wired-LAN NFS archive to nas-lan (192.168.1.196:/volume1/Llamas/DeepSeek-V4.1-Flash-1214/)
  ssh msi "/home/jeff/dsv41-m1-work/m1_backup_to_nas.sh /home/jeff/models/dsv41-raw/deepseek_1214 raw/deepseek_1214 ..."
  ssh msi "/home/jeff/dsv41-m1-work/m1_backup_to_nas.sh /home/jeff/models/dsv41-raw/diffbot_exl3_3bpw raw/diffbot_exl3_3bpw ..."
  ssh msi "/home/jeff/dsv41-m1-work/m1_backup_to_nas.sh /home/jeff/models/dsv41-stage-a-rank0 packs/stage-a-rank0 ..."
  ```

---

## 3. Silicon Measurements & Verification Receipts

### 3.1 Host Baselines (`msi` Pre-Cleanup → Clean → Post-M1; `asus` RO)

| Host | State | `MemAvailable` | `SwapUsed` | GPU Procs | NVMe Free | Receipt File |
|---|---|---:|---:|---:|---:|---|
| **`msi`** (`edgexpert-0b13`) | Pre-M1 (with idle `comfyui`/`studio`) | `112.15 GiB` | `1,210.5 MiB` | `1` (`396 MiB`) | `2,768.9 GiB` | `reports/receipts/m0/host_baseline_post.json` |
| **`msi`** (`edgexpert-0b13`) | M1 Clean (post Directive 5) | **`117.18 GiB`** | **`6.4 MiB`** *(root daemons only)* | **`0`** | `2,768.9 GiB` | `reports/receipts/m1/host_baseline_m1_clean.json` |
| **`msi`** (`edgexpert-0b13`) | Post-M1 (raw + Rank-0 + Rank-1 on NVMe) | **`117.00 GiB`** | **`8.6 MiB`** | **`0`** | `1,973.9 GiB` | `reports/receipts/m1/host_baseline_m1_post.json` |
| **`asus`** (`gx10-3896`, RO) | Clean → Post-M1 (`qwen4-35b-fp8` live) | `22.56 → 22.53 GiB` | **`0.0 → 0.0 MiB`** | `qwen4` untouched | `707.1 GiB` | `reports/receipts/m1/host_baseline_m1_post.json` |

### 3.2 Stage-A Raw Download (`msi` Wired `hf-mirror.com`) & Sequential `nas-lan` Cold Archive

| Dataset / Bundle | Files | Size (`GiB`) | Integrity / Mismatches | Throughput / Elapsed | Receipt File |
|---|---:|---:|---|---:|---|
| **Download:** `deepseek_1214` (`01,02,43..48` + `encoding/`) + `diffbot` (`03..42`) | `59 / 59` | **`396.8213`** | **100% LFS `SHA-256` match (`0` mismatches)** | `~55–81 MB/s` peak wired `enP7s7` (`0 MB` WiFi) | `reports/receipts/m1/stage_a_download_receipt.json` |
| **NAS Archive:** `raw/deepseek_1214` → `192.168.1.196:/volume1/Llamas/DeepSeek-V4.1-Flash-1214/` | `16` | **`199.1315`** | `0` size mismatches | `250.66 MB/s` (`853 s`) | `reports/receipts/m1/nas_backup_1214_receipt.json` |
| **NAS Archive:** `raw/diffbot_exl3_3bpw` → `.../raw/diffbot_exl3_3bpw` | `43` | **`197.6897`** | Complete (`rc=0`) | `229.23 MB/s` (`926 s`) | `reports/receipts/m1/nas_backup_diffbot_receipt.json` |
| **NAS Archive:** `packs/stage-a-rank0` → `.../packs/stage-a-rank0` | `60` | **`199.0916`** | Complete (`rc=0`) | `233.63 MB/s` (`915 s`) | `reports/receipts/m1/nas_backup_rank0_receipt.json` |

### 3.3 `TP=2` Splice & Zero-Straddle Engram Pack Outputs (`msi` NVMe)

| Output Component | Rank 0 Size | Rank 1 Size | Alignment / Layout | Bit-Exact Verification | Receipt File |
|---|---:|---:|---|---|---|
| **Stage-A Resident Weights** (`47` shards, `1,934` tensors/rank) | **`104.6696 GiB`** | **`104.6696 GiB`** | `4,096 B` header + tensor + EOF (`0` unaligned) | **`30,282` source tensors across 12 shards: `0` mismatches** (`209.99 s`) | `reports/receipts/m1/stage_a_splice_receipt.json` |
| **Engram L1 NVMe (`engram_layer1_rank{0,1}`)** | `45.7768 GiB` W + `1.4305 GiB` S (`192,001,740` rows) | `45.7774 GiB` W + `1.4305 GiB` S (`192,004,428` rows) | Separate `256 B` W (`16`/4K) & `8 B` S (`512`/4K), `4,096 B` EOF | `144` boundary+random rows: **`0` mismatches** | `reports/receipts/m1/engram_pack_receipt.json` |
| **Engram L14 NVMe (`engram_layer14_rank{0,1}`)** | `45.7780 GiB` W + `1.4306 GiB` S (`192,007,016` rows) | `45.7787 GiB` W + `1.4306 GiB` S (`192,009,666` rows) | Separate `256 B` W (`16`/4K) & `8 B` S (`512`/4K), `4,096 B` EOF | `144` boundary+random rows: **`0` mismatches** | `reports/receipts/m1/engram_pack_receipt.json` |
| **Total Rank-0 Bundle for `asus` (`M4`)** | **`199.09 GiB`** | **`199.09 GiB`** | Leaves **`~508 GiB`** free on `asus` (`>= 500 GiB` gate!) | Included in `packs/stage-a-rank0` NAS archive | `engram_pack_receipt.json` + `stage_a_splice_receipt.json` |

### 3.4 Rank-1 (`104.67 GiB`) `O_DIRECT` Cold-Load Benchmarks (`msi` Idle NVMe, `8` Threads)

| Benchmark Pass | Target (`MASTER_PLAN`) | Cold Load Time | Throughput | `Cached` Delta | `MemAvailable` After | `SwapUsed` Delta | Checksum Mismatches | Receipt File |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Pass A — Streaming `O_DIRECT`** (`hold_resident=False`, zero mem pressure) | `<= 25 s`, `<= 64 MiB` cache | **`23.577 s`** | **`4.767 GB/s`** | **`+0.76 MiB`** | `110.80 GiB` | **`0.0 MiB`** | **`0`** (`4/4` sampled) | `reports/receipts/m1/odirect_bench_streaming.json` |
| **Pass B — Full `104.67 GiB` Resident `O_DIRECT`** (`hold_resident=True`) | `<= 25 s`, `0` swap, `>= 10.5 GiB` free | **`21.518 s`** | **`5.223 GB/s`** | **`-64,463 MiB`** *(evicted stale cache)* | **`12.348 GiB`** | **`0.0 MiB`** | **`0`** (`4/4` sampled) | `reports/receipts/m1/odirect_bench_resident.json` |
| **Nightly Container PyTorch GPU Load** (`cu135-nightly`, `7` mixed-dtype params, `1.80 GB`) | Exact shape + zero-double-slice | **`0.481 s`** | **`3.749 GB/s`** | — | — | `0.0 MiB` | Guard rejected `[5120,9216]` vs `[2560,9216]` | Logged in M1 execution |

---

## 4. Invariants, Unit Tests, Sanitizer & `Z3` Checks

- **`pytest` output summary (`reports/receipts/m1/pytest_m1_z3_and_unit.txt`):** **`12 passed in 1.63s`** (`5/5` M0 manifest + clean-room license tests + `7/7` M1 `Z3` & unit tests).
- **`Z3` Formal Proofs (`tests/test_m1_splice_and_z3.py`, `z3 5.5.0`):**
  1. `test_z3_engram_zero_sector_straddling` — **`UNSAT`** (proved no row `0 <= row < 384,016,682` ever straddles a `4,096 B` sector in either the `256 B` weight file or the `8 B` scale file; contrasted with **`SAT`** counterexample proving naive `264 B` contiguous packing straddles sectors).
  2. `test_z3_engram_tp2_prime_partition_exact` — **`UNSAT`** (proved exact Rank-0/Rank-1 disjointness and completeness across all `24` prime hash columns for Layer 1 & Layer 14, matching nightly `vLLM` `EngramLayout`).
  3. `test_z3_safetensors_4k_odirect_alignment_and_nonoverlap` — **`UNSAT`** (proved `(8 + header_pad) % 4096 == 0`, `(data_base + rel_start) % 4096 == 0`, and every rounded `4,096 B` `O_DIRECT` read stays strictly in-bounds and non-overlapping).
  4. `test_z3_tp2_hadamard_nvfp4_mxfp8_block_alignment` — **`UNSAT`** (proved `TP=2` shard boundaries never bisect `128`-wide EXL3 Hadamard, `32`-wide MXFP8, or `16`-wide NVFP4 scale blocks).
- **`cuobjdump -sass` / `compute-sanitizer`:** N/A for `M1` (no custom CUDA kernels authored yet; scheduled for `M3`).

---

## 5. Surprises, Risks & Questions for Carbon Review

1. **Positive Surprise #1 — Exact Nightly `TP=2` Vision/Aligner & `indexer`/`markov_head` Audit Saved `-0.37 GiB/rank` AND Prevented Silent Boot Shape Mismatches:**
   - Extracting the live nightly container spec (`vllm_tp2_param_spec.json`) revealed three critical mismatches vs naive assumptions:
     - `attn.indexer.{wq_b, weights_proj, wk}` are `ReplicatedLinear` (kept replicated in `build_stage_a_tp2.py`).
     - `DSparkMarkovHead` (`markov_w1`, `markov_w2`) has `disable_tp=True` (kept replicated).
     - `DeepseekV4ViT` (`wqkv` `QKVParallelLinear`, `wo` `RowParallelLinear`, `mlp.w1` `MergedColumnParallelLinear`, `mlp.w2` `RowParallelLinear`) and `DeepseekV4Aligner` ARE `TP=2`-sharded by default when `vision_n_heads=16` is divisible by `tp_size=2` — saving `-0.45 GiB/rank` and bringing exact Stage-A resident weights down from `105.04 GiB` → **`104.67 GiB/rank`**, yielding **`12.35 GiB` real free `MemAvailable`** on `msi` while holding 100% of Rank-1 resident in RAM!
2. **Positive Surprise #2 — Stacking 384 Experts/Layer into 12 Contiguous `[384, ...]` Tensors Collapsed Tensor Count `100×` (`190,549` → `1,934`) & Hit `5.22 GB/s` Cold `O_DIRECT` Load:**
   - Packing each layer's 384 `3.0b MUL1` experts (and 128 `DSpark` `MXFP4` experts) into contiguous `[E, ...]` banks kept total `4,096 B` alignment padding under `< 8 MiB` across `104.67 GiB` and enabled full `104.67 GiB` resident cold loading in **`21.52 s`** with **`+0.76 MiB` page-cache shadow** (Pass A) and **`0.0 MiB` swap growth**.
3. **Storage State & Cleanup Readiness (`msi` NVMe):**
   - `msi` currently holds `/home/jeff/models/dsv41-raw/` (`396.8 GiB` raw — now 100% archived on `nas-lan`), `/home/jeff/models/dsv41-stage-a-rank0/` (`199.1 GiB` — archived on `nas-lan`), and `/home/jeff/models/dsv41-stage-a-rank1/` (`199.1 GiB`), still leaving **`1.97 TiB` free** on `msi`. Recommend keeping `dsv41-raw/deepseek_1214` on `msi` only until `M2` finishes verifying `engram_uring_sm121.c` against real shard 47/48 slices (and `M5` needs upstream `1214` `03..42` later, which will download directly on `msi` in `M5`).
4. **Question for Carbon:**
   - Do you approve advancing to **`M2`** (`kernels/engram_uring_sm121.c` + `vllm_ext/engram_nvme_layer.py` targeting the exact `engram_layer{1,14}_rank{0,1}.{weights,scales}.bin` separate `256 B` / `8 B` `4,096 B`-aligned files built in `M1`, with `2–4` `io_uring` rings and active APST keepalive)?

---

## 6. Carbon Adversarial Review Block *(Filled by Carbon)*

- **Verdict:** **`APPROVED FOR M2`** *(2026-12-15, verified independently via `12/12` `pytest` + `Z3` re-run, source audit of `pack_engram_tp2.py` / `build_stage_a_tp2.py` / `dsv41_odirect_loader.py`, and live SSH verification on `asus`, `msi`, and `nas-lan`)*
- **Highlights Verified:**
  1. All 5 `M0` directives executed cleanly: `396.82 GiB` downloaded directly on `msi` via `hf-mirror.com` (`0 MB` laptop WiFi, `100%` LFS `SHA-256` match) and `595.91 GiB` archived sequentially to `nas-lan` (`229–251 MB/s`).
  2. `Z3` (`z3 5.5.0`) formally proved `0` `4,096 B` sector straddling on separate `256 B` `.weights.bin` and `8 B` `.scales.bin` files + exact 24-prime `head_sizes` `TP=2` disjointness (`L1`: `192,001,740` vs `192,004,428` rows; `L14`: `192,007,016` vs `192,009,666` rows).
  3. Full `104.67 GiB` Rank-1 resident `O_DIRECT` cold load completed in **`21.518 s` (`5.223 GB/s`)** with **`+0.76 MiB` page-cache shadow** (streaming pass), **`12.35 GiB` free `MemAvailable`**, and **`0.0 MiB` swap growth**.
- **3 Mandatory Carbon Directives for `M2` & `M3/M4` (Caught During Source Audit):**
  1. **`M2` Exact Nightly Engram Hash Parity (`token_map` + `multipliers` + `dead_mask` + `lookback`):** Upstream `vllm/models/deepseek_v41/common/engram.py` does **not** use naive raw token-ID modulo hashing — it maps `129,280 → 99,092` via a compressed `token_map`, applies `dead_mask`, `lookback_token_ids` across chunk boundaries, `multipliers`, and prime `head_sizes` + `offsets`, followed by `TP=2` row `all_gather` into `ColumnParallelLinear` `wkv` (`[12800, 6144]/rank`) and `_fused_engram_post_wkv_kernel`. In `M2`, reuse/bridge upstream `EngramLayout` & `_hash_ids_kernel` at **Layer-0 ingress** (computing both `L1` and `L14` local row IDs immediately before Layer-0 attention) and verify **`max_abs_diff == 0.0` (bit-exact FP8/BF16 output)** against nightly `ParallelEngramEmbedding` inside `cu135-nightly-44d15cc4` on real Rank-1 `.weights.bin`/`.scales.bin` data!
  2. **`M2` `scales.bin` Double-IOPS Avoidance (`ENGRAM_PIN_SCALES=auto|0|1`):** Because `weights.bin` (`256 B/row`) and `scales.bin` (`8 B/row`, only **`1.43 GiB/layer = 2.86 GiB/rank` total**) are separate files, issuing two random `4 KiB` NVMe `O_DIRECT` reads per uncached lookup would waste 50% of NVMe IOPS just to fetch `8` scale bytes. Support **`ENGRAM_PIN_SCALES=auto`** in `engram_uring_sm121.c` / `engram_nvme_layer.py`:
     - When `ENGRAM_PIN_SCALES=1` (default in Stage B where `15.3 GiB` is free, leaving `12.4 GiB` free!), load both `1.43 GiB` `.scales.bin` files once via `O_DIRECT` into RAM so every uncached lookup issues **only 1** `4 KiB` NVMe `io_uring` read (`weights.bin` only!).
     - When `ENGRAM_PIN_SCALES=0` (tight Stage-A mode), back `scales.bin` with a compact `128 MiB` `4 KiB`-sector cache (`512` rows per cached sector) + coalesced `io_uring` submission on misses.
  3. **`M3/M4` Loader Completeness Assertion & `DSpark` `context_wkv_proj` Slice Extraction (Critical Pre-`M4` Catch!):** Auditing `dspark.py:175-186, 598` + `spec_decode.py:49-63` against `build_stage_a_tp2.py` revealed two things:
     - Upstream `dspark.py` calls `duplicate_context_wkv_weights()` to populate **`model.context_wkv_proj.{weight, weight_scale_inv}` (`[1536, 5120]`, `disable_tp=True`)** from the 3 draft layers' `mtp.{0,1,2}.attn.wkv.{weight,scale}` *before* fusing `mtp.{i}.attn.fused_wqa_wkv`. Because `build_stage_a_tp2.py` pre-fused `mtp.{0,1,2}.attn.fused_wqa_wkv.{weight,scale}` (`[1792, 5120]` / `[56, 160]`), the `wkv` bytes are 100% preserved lossless in rows `[1280:1792]` (`scale` rows `[40:56]`), **no re-splice is needed**, **but** `dsv41_odirect_loader.py` MUST extract those 3 slices to populate `model.context_wkv_proj` (and handle `.scale -> .weight_scale_inv`, `.gate.bias -> .gate.e_score_correction_bias`, and `language_model.` VL prefixing).
     - Furthermore, `dsv41_odirect_loader.py:load_presharded_into_model()` MUST enforce a **strict completeness assertion (`unloaded = set(params_dict) - loaded; if unloaded: raise RuntimeError(...)`)** so **zero** parameter can ever remain silently uninitialized at boot!
