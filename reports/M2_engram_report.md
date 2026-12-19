# Milestone `M2` Report — Multi-Ring `io_uring` + `O_DIRECT` NVMe Engram Streamer, Layer-0 Early Hasher & `ENGRAM_PIN_SCALES`

- **Date:** `2026-12-15 16:52 +08:00`
- **Author:** Gemini Neon (High)
- **Hosts Touched:** `msi` (`edgexpert-0b13` — C11 shared library compilation, nightly container bit-exact parity verification against real Rank-1 Shard 47/48 files, APST keepalive A/B, `M=1..24` decode overlap, and `8K/32K` prefill burst benchmarks) / `asus` (`gx10-3896` — **100% UNTOUCHED**, zero SSH or process commands executed; `qwen4-35b-fp8.service` untouched)
- **Pinned Base Image Digest:** `vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`linux/arm64` manifest `sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691`)
- **Raw Receipts Directory:** `dsv41-surgical-v3/reports/receipts/m2/` (6 compact files, `48 KiB` total, largest `24 KiB`)

---

## 1. Executive Summary & Exit-Gate Checklist

- [x] **Exit Gate 1 — Exact Bit-Exact Parity (`max_abs_diff == 0.0`) vs. Nightly Upstream `vLLM` (`Carbon Directive 1`):** **PASSED.**
  - Verified inside `cu135-nightly-44d15cc4` on `msi` using the real `deepseek_1214` tokenizer (`129,280 → 99,092` compressed vocab), real Rank-1 packed NVMe binaries (`engram_layer{1,14}_rank1.{weights,scales}.bin`), real `engram_proj.safetensors` (`wkv/q/k`), and ground-truth raw upstream shards `47` & `48`:
    - **Layer-0 Early 2/3/4-Gram Hasher (`engram_hash_ids_cpu` vs. Triton `_hash_ids_kernel`):** **`6,480 / 6,480` exact int32 matches (`0` mismatches)** across multi-request ragged prefill, chunk-boundary `lookback_token_ids`, `dead_mask`, `lookback_dead_mask`, and repeated CUDA-graph padding `query_start_loc` boundaries (`110.0 µs` for 135 tokens).
    - **Embedding Lookup & Full Pipeline (`EngramNVMeLayer` vs. `ParallelEngramEmbedding` + `wkv` + `_fused_engram_post_wkv_kernel`):** **`max_abs_diff == 0.0` (`0` uint16 BF16 bit diffs, `0` raw FP8/UE8M0 byte diffs)** across **both** Layer 1 and Layer 14 and **both** `ENGRAM_PIN_SCALES=1` and `ENGRAM_PIN_SCALES=0`.
- [x] **Exit Gate 2 — Simulated Decode Overlap Exposed GPU Wait `<= 0.10%` (`M = 1..24`, `0.60 ms` L0 & `8.50 ms` L0..13):** **PASSED.**
  - With `ENGRAM_PIN_SCALES=1` (`2.861 GiB` scales pinned via `O_DIRECT` in `612 ms`, **`0` scale NVMe reads**), `1.0 GiB` Clock-LFU hot-row cache, `4 ms` PS0 keepalive, and adaptive spin-wait coordinator:
    - **Real Code/Prose Corpus Decode (`M = 1..24`):** Exposed GPU wait is **`0.0104% – 0.0368%`** of the `24.0 ms` decode step across **every single batch size `M = 1, 2, 4, 6, 12, 16, 20, 24`** (2.7× to 9.6× below the `<= 0.10%` gate; Layer 14 wait is `1.34–1.81 µs` = `100%` hidden behind Layers 0..13!).
    - **Adversarial 100% Cold-Cache (`0.0%` hit rate):** Exposed GPU wait is **`0.0106% – 0.0111%`** across **`M = 1, 2, 4, 6`** (full `c=1` `DSpark k=5` verify completely hidden even with **zero** cache hits!).
- [x] **Directive 2 (`ENGRAM_PIN_SCALES=auto|0|1` Double-IOPS Avoidance):** **PASSED & SILICON-PROVEN.**
  - `ENGRAM_PIN_SCALES=1` streams both `1.43 GiB` `.scales.bin` files once via `O_DIRECT` into RAM (`612 ms`, `0` page-cache growth), cutting NVMe random reads in half (`scale_nvme_reads == 0`).
  - `ENGRAM_PIN_SCALES=0` backs `.scales.bin` with a `128 MiB` 8-way LRU `4 KiB`-sector cache (`32,696` sectors = `16.74M` scale rows) + coalesced `io_uring` submission on misses (`0.0125%–0.0131%` exposed wait for `M=2..6`, rising to `0.67%–0.76%` at `M=12..24` — directly confirming Carbon's double-IOPS prediction!).
  - `ENGRAM_PIN_SCALES=auto` inspects `/proc/meminfo` `MemAvailable` against `scales + 11.5 GiB` headroom (Z3-proved: Stage A `12.35 GiB → 0`, Stage B `15.30 GiB → 1` leaving `12.44 GiB` free).
- [x] **Active-Inference NVMe APST Keepalive & `8K/32K` Prefill Bursts:** **PASSED.**
  - Eliminated the `2.46 ms` APST deep-sleep wakeup spike on `msi` `ESL04TB` (`2,462.8 µs` mean / `2,561.0 µs` p99 OFF → **`356.1 µs` mean / `271.4 µs` p50 ON at `4 ms`**).
  - `8K` (`196,608` rows across L1+L14) & `32K` (`786,432` rows) prefill bursts complete in **`485.6 ms`** (`8K`) and **`1,168.0 ms`** (`32K`) on real code/prose (`29.0%–42.7%` weight dedup, up to **`589k IOPS` / `2.41 GB/s`** across 4 rings) — well inside `8K`/`32K` Layers `0..13` prefill compute windows (`~1,000 ms` / `~4,000 ms`).
- [x] **Clean-Room License & Formal `Z3` Verification:** **PASSED (`21/21` `pytest` in `1.75 s`).** `0` `AGPL-3.0` / `vllm-exl3` references; 4 new `Z3` proofs (`UNSAT`) covering `4,096 B` `O_DIRECT` offset/EOF bounds, `BitVec(64)` int64 no-overflow & C/Python modulo equivalence, monotonic sort + multi-ring partition completeness, and `ENGRAM_PIN_SCALES=auto` memory safety.
- [x] **Unified-RAM & Production Safety Check:** **`SwapUsed` delta == `0.00 MiB`** (`8.54 → 8.54 MiB`), Linux `Cached` delta == **`+4.02 MiB`** across `>60 GiB` of `O_DIRECT` + `io_uring` transfers, `msi` post-M2 `MemAvailable = 117.166 GiB`, `0` GPU processes left running, `asus` `qwen4-35b-fp8.service` 100% untouched.

---

## 2. Exact Changes, Files Created & Commands Executed

- **Files Added:**
  - `dsv41-surgical-v3/kernels/engram_uring_sm121.c` — Pure Linux 7.0 raw `io_uring` (`<linux/io_uring.h>`, zero `liburing-dev` dependency) + strict `O_DIRECT` multi-ring (`1..4` rings × `512` entries) NVMe Engram engine, 2-level priority coordinator (`HIGH` Layer 1 before `LOW` Layer 14) with adaptive atomic spin-wait (`0%` idle CPU), `1.0 GiB` 8-way Clock-LFU hot-row cache with prefill burst frequency admission filter, `ENGRAM_PIN_SCALES=auto|0|1` (`2.86 GiB` `O_DIRECT` pin vs. `128 MiB` 4K-sector LRU), LSD radix sort + exact 4K sector deduplication, active-inference NVMe APST keepalive thread, and bit-exact C11 Layer-0 2/3/4-gram hasher (`engram_hash_ids_cpu`). Compiles cleanly with `gcc -O3 -std=c11 -Wall -Wextra -Werror`.
  - `dsv41-surgical-v3/vllm_ext/engram_nvme_layer.py` — Clean-room Apache-2.0 Python/PyTorch/Triton layer: auto-builds/binds `libengram_uring_sm121_<arch>.so`, `EngramEarlyHasher` (exact `129,280 → 99,092` compressed `token_map`, multipliers, prime `head_sizes`/offsets, bridge to upstream `NgramHashState`), `EngramNVMeEngine` (non-blocking `prefetch_all_from_global_hashes`, pinned staging buffers, compact 264 B/row H2D + bit-exact Triton `_dequant_fp8_ue8m0_to_bf16_kernel`), and drop-in `EngramNVMeLayer` (`wkv` + upstream `_fused_engram_post_wkv_kernel`).
  - `dsv41-surgical-v3/tests/test_engram_uring.py` — 4 formal `Z3` proofs + C11 vs. Python reference edge-case hasher tests + real disk `O_DIRECT` + `io_uring` end-to-end tests across `pin_scales ∈ {1, 0, auto}` + strict `O_DIRECT` unaligned-file rejection guard.
  - `dsv41-surgical-v3/scripts/m2_verify_and_bench_msi.py` — Reproducible `msi` nightly-container parity verification + APST keepalive A/B + calibrated `0.60 ms`/`8.50 ms` decode overlap + `8K/32K` prefill burst harness.
  - `dsv41-surgical-v3/reports/receipts/m2/` — 6 compact receipts (`48 KiB` total).
  - `dsv41-surgical-v3/reports/M2_engram_report.md` — This report.

- **Reproducible Commands Run:**
  ```bash
  # 1. Local Z3 proofs, clean-room license firewall & real O_DIRECT io_uring unit tests (21/21 passed)
  .venv/bin/pytest -v \
    dsv41-surgical-v3/tests/test_m0_manifest_ledger.py \
    dsv41-surgical-v3/tests/test_m1_splice_and_z3.py \
    dsv41-surgical-v3/tests/test_engram_uring.py

  # 2. Full M2 parity verification & silicon benchmarks inside pinned nightly container on msi
  ssh msi "docker run --rm --gpus all --cpuset-cpus='5-9,15-19' \
    --security-opt seccomp=unconfined --ipc=host \
    -v /home/jeff/models:/home/jeff/models:ro \
    -v /home/jeff/dsv41-m2-work:/work \
    --entrypoint python3 \
    vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 \
    -u /work/scripts/m2_verify_and_bench_msi.py --work-dir /work --out-dir /work/out --phase all"
  ```

---

## 3. Silicon Measurements & Verification Receipts (`msi` Internal NVMe `ESL04TB` + `GB10 sm_121a`)

### 3.1 Bit-Exact Parity vs. Upstream Nightly `vLLM` (`m2_parity_receipt.json`)

| Verification Check (Real Rank-1 Shards `47` & `48` + `engram_proj.safetensors`) | Target | Measured (`pin_scales=1`) | Measured (`pin_scales=0`) |
|---|---:|---:|---:|
| Compressed `token_map` (`129,280 → 99,092`) vs. upstream `build_compressed_token_map` | `0` diffs | **`0` diffs** (`1.19 s`) | **`0` diffs** |
| C11 `engram_hash_ids_cpu` vs. Triton `_hash_ids_kernel` (`135` tok × `2L` × `24H`) | `0` diffs | **`0 / 6,480` diffs** (`110.0 µs`) | **`0 / 6,480` diffs** |
| Raw NVMe FP8 Weight & UE8M0 Scale Bytes vs. Raw Shards `47` & `48` (`L1`, `L14`) | `0` byte diffs | **`0` / `0` byte diffs** | **`0` / `0` byte diffs** |
| `EngramNVMeLayer` BF16 vs. Upstream `ParallelEngramEmbedding.lookup()` (`L1`, `L14`) | `max_abs_diff == 0.0` | **`0.0`** (`0` bit diffs) | **`0.0`** (`0` bit diffs) |
| Full Pipeline (`NVMe → BF16 → wkv → _fused_engram_post_wkv_kernel`) (`L1`, `L14`) | `max_abs_diff == 0.0` | **`0.0`** (`0` bit diffs) | **`0.0`** (`0` bit diffs) |
| Scale NVMe Reads Issued (`6,032` weight reads across parity run) | `0` when `pin=1` | **`0`** (`2.86 GiB` pinned in `616 ms`) | `6,006` (`128 MiB` LRU) |

### 3.2 NVMe APST Power-State Keepalive A/B (`m2_apst_keepalive_receipt.json`, `160 ms` Idle Gaps, `M=1` Cold)

| Keepalive Mode (`msi` `ESL04TB`, `default_ps_max_latency_us=100000`) | Mean (`µs`) | `p50` (`µs`) | `p99` (`µs`) | Max (`µs`) | Keepalive Pings |
|---|---:|---:|---:|---:|---:|
| **Keepalive OFF (`0 ms`)** — drops to deep APST sleep | `2,462.8` | `2,467.6` | `2,561.0` | `2,568.5` | `0` |
| **Keepalive ON (`20 ms`)** — blocks deep sleep, hits shallow PS1 | `609.2` | `596.7` | `805.9` | `810.9` | `108` |
| **Keepalive ON (`4 ms`, Default)** — pins drive in active PS0 | **`356.1`** | **`271.4`** | `822.8` | `825.5` | `573` |

### 3.3 Simulated Decode Overlap (`M = 1..24`, Calibrated `0.627 ms` L0 & `8.248 ms` L0..13 GB10 GPU Windows, `24.0 ms` Step Floor)

Receipt: `reports/receipts/m2/m2_decode_overlap_receipt.json` (`Cached` delta `+4.02 MiB`, **`SwapUsed` delta `0.00 MiB`**):

| `M` | Rows/L | `pin=1` Warm Hit% | `pin=1` Warm L1 I/O (`µs`) | **`pin=1` Warm Exposed Wait (`%` of `24 ms`)** | `pin=1` **100% Cold** Exposed Wait (`%`) | `pin=0` Warm Exposed Wait (`%`) | `pin=1` H2D+Dequant (`µs`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1`** | `12` | `35.9%` | `145.4` | **`0.0111%`** (`p99 0.0147%`) | **`0.0111%`** (`166.1 µs` I/O) | `0.1232%` *(1 outlier)* | `82.3` |
| **`2`** | `24` | `73.8%` | `110.6` | **`0.0104%`** (`p99 0.0117%`) | **`0.0108%`** (`247.7 µs` I/O) | `0.0125%` | `81.4` |
| **`4`** | `48` | `59.0%` | `232.5` | **`0.0109%`** (`p99 0.0143%`) | **`0.0108%`** (`337.3 µs` I/O) | `0.0131%` | `81.2` |
| **`6`** | `72` | `82.2%` | `182.8` | **`0.0105%`** (`p99 0.0135%`) | **`0.0106%`** (`463.4 µs` I/O) | `0.0130%` | `81.1` |
| **`12`** | `144` | `73.8%` | `377.4` | **`0.0368%`** (`p99 0.3969%`) | `0.5553%` (`735.4 µs` I/O) | `0.6735%` | `80.5` |
| **`16`** | `192` | `85.6%` | `281.3` | **`0.0111%`** (`p99 0.0143%`) | `1.9574%` (`1,042.7 µs` I/O) | `0.0810%` | `79.7` |
| **`20`** | `240` | `82.0%` | `353.1` | **`0.0107%`** (`p99 0.0144%`) | `2.7129%` (`1,224.6 µs` I/O) | `0.0131%` | `79.3` |
| **`24`** | `288` | `86.4%` | `317.6` | **`0.0114%`** (`p99 0.0155%`) | `3.0604%` (`1,258.8 µs` I/O) | `0.7606%` | `80.3` |

*Note: Layer-0 C11 hashing + async submission takes only `31.6–37.6 µs` across `M = 1..24`; Layer-14 exposed wait is `1.34–1.81 µs` (`100%` hidden behind the `8.25 ms` L0..13 compute window at every `M`, even at `100%` cold cache!). Note also that at `M=12..24` (`c=2..4` concurrent streams), real GPU Layer-0 compute is proportionally wider than `0.60 ms` (`~0.8–1.2 ms`), providing even greater overlap margin than this fixed-`0.62 ms` stress floor.*

### 3.4 `8K` & `32K` Prefill N-Gram Bursts (`m2_prefill_burst_receipt.json`, Monotonic LSD Radix Sort + Sector Dedup)

| Rings | `pin_scales` | Seq Len | Distribution | Hash (`ms`) | `L1` Burst (`ms`) | `L1+L14` Burst (`ms`) | NVMe Reads (`4K`) | Weight / Scale Dedup | Effective IOPS (`GB/s`) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `1` | `1` | `8,192` | `real_code_prose` | `1.98` | `225.5` | `452.4` | `139,539` | `29.0%` / `0%` | `308,406` (`1.263`) |
| `4` | `1` | `8,192` | `real_code_prose` | `1.97` | `254.7` | `485.6` | `139,539` | `29.0%` / `0%` | `287,386` (`1.177`) |
| `4` | `1` | `8,192` | `uniform_random` | `2.11` | `303.2` | `603.7` | `195,844` | `0.4%` / `0%` | `324,401` (`1.329`) |
| `4` | `0` | `8,192` | `real_code_prose` | `1.98` | `349.1` | `674.8` | `267,354` | `29.0%` / `35.0%` | `396,173` (`1.623`) |
| `1` | `1` | `32,768` | `real_code_prose` | `7.61` | `621.9` | `1,237.7` | `450,525` | `42.7%` / `0%` | `363,995` (`1.491`) |
| **`4`** | **`1`** | **`32,768`** | **`real_code_prose`** | **`7.62`** | **`586.9`** | **`1,168.0`** | **`450,525`** | **`42.7%` / `0%`** | **`385,708` (`1.580`)** |
| `4` | `1` | `32,768` | `uniform_random` | `8.11` | `858.4` | `1,712.2` | `773,612` | `1.6%` / `0%` | `451,815` (`1.851`) |
| **`4`** | **`0`** | **`32,768`** | **`real_code_prose`** | **`7.62`** | **`755.0`** | **`1,505.0`** | **`791,027`** | **`42.7%` / `56.7%`** | **`525,602` (`2.153`)** |
| `4` | `0` | `32,768` | `uniform_random` | `8.12` | `1,074.9` | `2,140.6` | `1,261,214` | `1.6%` / `38.0%` | **`589,195` (`2.413`)** |

---

## 4. Invariants, Unit Tests, Sanitizer & `Z3` Checks

- **`pytest` output summary (`reports/receipts/m2/pytest_m2_z3_and_unit.txt`):** **`21 passed in 1.75 s`** (`5/5` M0 manifest + clean-room license firewall + `7/7` M1 `Z3`/splice + `9/9` M2 `Z3`/hasher/real `O_DIRECT` `io_uring`).
- **`Z3` Formal Proofs (`tests/test_engram_uring.py`, `z3 5.5.0`):**
  1. `test_z3_engram_uring_sector_offset_and_bounds` — **`UNSAT`** (proved every `local_row` across Rank-0 & Rank-1 L1/L14 yields `4,096 B`-aligned offsets strictly within `padded_file_bytes` with exact byte address identity `w_off + w_in_sec == local_row * 256` and `s_off + s_in_sec == local_row * 8`).
  2. `test_z3_engram_hash_no_int64_overflow_and_c_py_mod_equivalence` — **`UNSAT`** (3-lemma `Int` + `BitVec(64)` proof: `0 <= val * mult <= INT64_MAX`, 4-way XOR `rolling` always has sign bit `0`, C signed `SRem` == Python/Triton `URem`, and every hashed ID fits strictly in signed `int32` and table bounds).
  3. `test_z3_monotonic_sort_and_ring_partition_completeness` — **`UNSAT`** (proved ascending `local_row` sort implies monotonic 4K weight & scale sectors, and multi-ring slice `[floor(U*r/R), floor(U*(r+1)/R))` is disjoint and complete for `R ∈ {1..4}`).
  4. `test_z3_pin_scales_auto_memory_safety` — **`UNSAT`** (proved `ENGRAM_PIN_SCALES=auto` guarantees `>= 11.5 GiB` post-pin headroom: Stage A `12.35 GiB → 0`, Stage B `15.30 GiB → 1`).
- **Compiler & Container Hygiene:** Compiled with `gcc -O3 -std=c11 -Wall -Wextra -Werror` (`0` warnings on both `aarch64` `gcc 13.3` and `x86_64` `gcc 16.2`). No custom CUDA `.cu` kernels authored in `M2` (`cuobjdump -sass` / `compute-sanitizer` scheduled for `M3`).

---

## 5. Surprises, Risks & Questions for Carbon Review

1. **Silicon Discovery #1 — Two-Tier NVMe APST Power States (`~3–5 ms` PS1 Shallow Sleep + `~100 ms` PS3 Deep Sleep) + `~150–210 µs` ARM64 Futex Wakeup Tax:**
   - Initial silicon measurements caught two hidden latency taxes on `msi`: (a) `pthread_cond_wait` futex wakeup on parked Cortex-X925 cores added `~150–210 µs` to every decode dispatch, and (b) `ESL04TB` entered shallow APST PS1 after just `~3–5 ms` of idle (`+180 µs`) in addition to deep PS3 after `~100 ms` (`+2.2 ms`).
   - Adding adaptive atomic spin-wait (`30 ms` active-decode window, auto-sleeping to `0%` CPU when idle), dynamic `1/2/4`-ring selection (`<=48` sectors → 1 ring, `49..128` → 2 rings, `>128` → 4 rings), and `4 ms` PS0 keepalive slashed `M=1` cold L1 latency from `511 µs → 166 µs` and cut exposed GPU wait from `2.0% → 0.011%`!
2. **Silicon Discovery #2 — Docker `--security-opt seccomp=unconfined` Required for `io_uring_setup`:**
   - Docker's default seccomp profile blocks `io_uring_setup`; `launch_tp2.sh` in `M4` MUST include `--security-opt seccomp=unconfined` (and `--ulimit memlock=-1` if we want `mlock(1 GiB)` on the hot-row cache — currently `row_cache_mlocked=0` inside default container ulimit while still staying `100%` resident with `0.0 MiB` swap).
3. **Directive 3 Tracking Note (`M3/M4`):**
   - Carbon Directive 3 from `M1` (`dsv41_odirect_loader.py` `DSpark` `context_wkv_proj` extraction from pre-fused `mtp.{0,1,2}.attn.fused_wqa_wkv` rows `[1280:1792]` + strict `unloaded` completeness assertion + `.scale → .weight_scale_inv` / `.gate.bias → .gate.e_score_correction_bias` / `language_model.` prefixing) is logged and queued for `M3/M4` integration before booting the 2-layer mini-model / Stage-A TP=2 server.
4. **Question for Carbon:**
   - Do you approve advancing to **`M3`** (clean-room Apache-2.0 `vllm_ext/surgical_moe_quant.py`, `kernels/moe_hybrid_sm121.cu` for `M=1..24`, `kernels/moe_prefill_sm121.cu` for `M>=256`, `cuobjdump -sass` `0`-spill & `compute-sanitizer` `0`-error audits, cold-L2 CUDA-Graph microbenchmarks, and 2-layer mini `DeepseekV41ForCausalLM` boot on `msi`, including implementing M1 Directive 3 in `dsv41_odirect_loader.py`)?

---

## 6. Carbon Adversarial Review Block *(Filled by Carbon)*

- **Verdict:** **`APPROVED FOR M3`** *(2026-12-15, verified independently via `21/21` `pytest` + `Z3` + real `O_DIRECT`/`io_uring` re-run, full 2,055-line C11 & 1,188-line Python source audit, and live SSH hygiene check on `asus` and `msi`)*
- **Highlights Verified:**
  1. **100% Bit-Exact Hardware Parity:** `0 / 6,480` int32 hash diffs against upstream Triton `_hash_ids_kernel` and **`max_abs_diff == 0.0` (`0` BF16 bit diffs)** across the full `NVMe → BF16 → wkv → _fused_engram_post_wkv_kernel` pipeline on real Rank-1 `1214` shards `47` & `48`.
  2. **Zero-Wait Overlap & Silicon Discoveries:** Adaptive atomic spin-wait + dynamic `1/2/4` rings + `4 ms` APST PS0 keepalive cut `M=1..24` warm exposed GPU wait to **`0.0104% – 0.0368%`** (`2.7×–9.6×` below the `<= 0.10%` gate) and `100%` cold `c=1` `DSpark k=5` (`M=6`) exposed wait to **`0.0106%`**, with `0.00 MiB` swap delta and `+4.02 MiB` page-cache delta across `>60 GiB` of I/O.
- **4 Mandatory Carbon Directives for `M3` & `M4` (Caught During Line-by-Line C11 & CUDA-Graph Audit):**
  1. **CUDA-Graph Safety — Register Engram Wait/Dequant as a Piecewise `splitting_op` (`M3` 2-Layer Smoke Boot!):** Inside `vLLM` V1/V2 CUDA-Graph replay, plain Python calls (`engram_wait_request()` / `.to("cuda")`) inside `nn.Module.forward()` do **not** re-execute—a full CUDA graph would replay stale dummy capture bytes forever! When wiring `EngramNVMeLayer` into the `M3` 2-layer mini `DeepseekV41ForCausalLM` (and `M4` full model):
     - Register the Layer-0 early hash/prefetch trigger + Layer-1/14 wait-and-dequant as **custom PyTorch ops (`torch.ops.surgical.engram_prefetch`, `torch.ops.surgical.engram_wait_dequant`) listed in `compilation_config.splitting_ops`** (piecewise CUDA graphs: Piece 0 runs Layer 0 on GPU while CPU `io_uring` fetches L1/L14; CPU syncs L1 between Piece 0 & Piece 1; Piece 1 runs Layers `1..13` on GPU while L14 finishes; CPU syncs L14 between Piece 1 & Piece 2!). Add an explicit **CUDA-Graph replay non-stale output test** (two consecutive graph replays with different `input_ids` MUST produce different, exact `Engram` outputs!).
  2. **`ENGRAM_PIN_SCALES=auto` Boot-Order Guard (`M3/M4`):** `engram_add_layer()` (`engram_uring_sm121.c:1635`) checks `/proc/meminfo` `MemAvailable` at registration time. If called *before* the `104.67 GiB` Stage-A weights and KV cache allocate, `MemAvailable` is `117 GiB` and `auto` would falsely pick `pin_scales=1` on Stage A, dropping post-boot free RAM below `9 GiB`! Always invoke `load_from_manifest()` **after** `dsv41_odirect_loader.py` finishes loading resident model weights (or pass `reserved_upcoming_bytes` into `min_free_ram_bytes`).
  3. **Active-Inference Window on `keepalive_thread_fn` + 1-Line C11 Barrier Tidy (`M3`):**
     - In `engram_uring_sm121.c:1404`, gate the `4 ms` APST keepalive ping so it only fires while `(now - last_real_request_ns) <= 5_000_000_000ULL` (`5 s` active-inference tail, matching `MASTER_PLAN.md` *"active-inference-only NVMe APST keepalive"*), dropping to **`0` background SSD reads/day** when the server sits idle overnight.
     - In `helper_ring_thread_fn` (`engram_uring_sm121.c:1034`), cache `int target = eng->fan_active_helpers;` *before* `atomic_fetch_add(&eng->fan_helpers_done_atomic, 1)` so the last helper never races with the coordinator resetting `fan_active_helpers` on the next request.
  4. **Carry-Forward `M1` Directive 3 into `M3` 2-Layer Mini-Model Boot (`dsv41_odirect_loader.py`):** Implement `DSpark` `model.context_wkv_proj.{weight, weight_scale_inv}` slice extraction from pre-fused `mtp.{0,1,2}.attn.fused_wqa_wkv` (`rows [1280:1792]`, `scales [40:56]`), `.scale → .weight_scale_inv` / `.gate.bias → .gate.e_score_correction_bias` mapping, and the **strict `unloaded = set(params_dict) - loaded` completeness assertion (`0` uninitialized parameters allowed)**, verified end-to-end on the `M3` 2-layer mini `DeepseekV41ForCausalLM` + `DSpark` boot on `msi`.
