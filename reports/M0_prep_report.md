# Milestone `M0` Report — Foundry Preparation, Link/NVMe Receipts, Upstream `vLLM 0.35+` Audit & 48-Shard Byte Ledger

- **Date:** `2026-12-15 12:40 +08:00`
- **Author:** Gemini Neon (High)
- **Hosts Touched:** `msi` (`edgexpert-0b13` — active Docker loads, `vLLM` probes, 16 GiB `O_DIRECT` + `io_uring` `fio`) / `asus` (`gx10-3896` — strictly read-only probes, host-RAM `ib_write_*` verbs, and lightweight `--readonly` `O_DIRECT` `fio` on an existing inactive safetensors file; **`qwen4-35b-fp8` (`qwen4-surgical-v2.31:golden`) remained 100% live, up `2 days` (`47h+`), and completely undisturbed with `SwapUsed == 0.0 MiB`**)
- **Git Commit / Base Image Digest:**
  - **Recommended Base Image:** `vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`linux/arm64` manifest digest `sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691`, local image ID `sha256:c43c8a938c07d717b72e9bbe07735ef37efd1615f6b8fc3520cb5aeb2133ecd0`, `vllm 0.35.0rc1.dev928+g44d15cc43.d20261214`, `CUDA 13.5`, `NCCL 2.32.3`, `flashinfer 0.7.6.post1`, `triton 3.9.0`)
  - **Comparison Image Audited:** `vllm/vllm-openai:v0.35.0` (`linux/arm64` manifest digest `sha256:4f8ede6850009b356bbc25ef0844dbde8fe2583d2b754968ce9776eb4b16e55b`, local image ID `sha256:97851f0c9bd4d1601fd78f1d63d315ca538835b9853b8f6486219587caf24fa1`, `vllm 0.35.0`, `CUDA 13.2`, `NCCL 2.30.7`, `flashinfer 0.7.6.post1`, `triton 3.8.0`)
- **Raw Receipts Directory:** `dsv41-surgical-v3/reports/receipts/m0/`

---

## 1. Executive Summary & Exit-Gate Checklist

- [x] **Exit Gate 1 — Dual-Rail CX7 RDMA Floor (`>= 190 Gb/s`):** **PASSED.** Measured **`195.29 Gb/s`** (`4 KB`), **`195.98 Gb/s`** (`32 KB`), and **`196.09 Gb/s` (`24.51 GB/s`, 98.05% line rate)** (`16 MB`) simultaneously across `rocep1s0f1 + roceP2p1s0f1` (`GID=3` RoCEv2, `MTU 9000`, Cortex-X925 pinned). Typical `4 KB` latency = **`2.93 µs`** (`2.84 µs` min, `3.02 µs` p99).
- [x] **Exit Gate 2 — Internal NVMe `O_DIRECT` + `io_uring` `fio` Floor (`msi` heavy + `asus` light RO):** **PASSED.** Peak sequential `1 MiB` `O_DIRECT` read = **`6.846 GB/s`** (`msi`) / **`6.944 GB/s`** (`asus`) at `QD=32` (~`15.5 s` cold-boot floor for `105 GiB` Stage-A weights). Random `4 KiB` `io_uring` read hits **`384.3k` (`1` job) / `799.8k` (`4` jobs × `QD=128`) IOPS** on `msi` (`ESL04TB`) and **`401.0k` (`1` job) IOPS** on `asus` (`ESL01TB`). Captured live proof of `msi` NVMe APST wakeup penalty at idle `QD=1` (`300 µs` mean / `1.97 ms` p99 vs `56.8 µs` mean on awake `asus`), validating our M2 APST keepalive requirement.
- [x] **Exit Gate 3 — Upstream `vLLM 0.35+` ARM64 Audit & Base Digest Selection:** **PASSED.** Both `v0.35.0` and `cu135-nightly-44d15cc4` verified natively on `msi` `GB10 (sm_121a)` with Driver `580.196.07` (`torch.cuda.is_available() == True`, `BF16` matmul OK, `nvcc -arch=sm_121a` `rc=0`). Selected **`cu135-nightly-44d15cc4`** (`sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691`) because it already merges SM120/SM121 (`is_device_capability_family(120)`) flattened device query lens support for DSpark/indexer, `NCCL 2.32.3`, `CUDA 13.5`, and `Triton 3.9.0`.
- [x] **Exit Gate 4 — 100% Tensor-Level 48-Shard Stage-A & Stage-B Byte Ledger (`pytest`):** **PASSED (`5/5` tests).** Fetched metadata-only headers via HTTP `Range` requests across all `48 × 3 = 144` safetensors shards of `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522`, `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`, and `LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4`. Confirmed `0` mismatches across all `1,499` non-routed spine tensors in shards `03..42`, exact `128`-wide Hadamard `TP=2` shardability (`2304 / 2 = 1152 = 9 × 128`), and exact per-rank byte budgets.
- [x] **Clean-Room License Check:** **`0` `AGPL-3.0` files cloned, fetched, or inspected.** `dsv41-surgical-v3/NOTICE` verified intact; `m0_fetch_manifests.py` enforces a hard URL/path blocklist against `vllm-exl3`; `test_clean_room_apache2_license_firewall` passes.
- [ ] **Unified-RAM & Production Safety Check (`msi` stale zram swap flush — SUDO-GATED):** `asus` `qwen4-35b-fp8` remained **100% live and undisturbed (`SwapUsed == 0.0 MiB` pre & post, `0.0 MiB` delta)**. On `msi`, `SwapUsed` remained flat (`1210.3 MiB` pre → `1210.5 MiB` post, `+0.2 MiB` background noise, `0.0 MiB` from M0 tests), **but clearing the pre-existing `1.18 GiB` stale zram swap was NOT executed** because: (a) `99.3%` of it belongs to Jeff's live user processes (`PID 1541735` idle `comfyui` = `1,125 MiB` swap + `396 MiB` GPU, `PID 8114/8096` `~/studio` = `106 MiB` swap), and (b) `sudo swapoff -a && sudo swapon -a` requires an interactive `sudo` password on `msi` (`sudo -n` unavailable; strictly no privilege-escalation workarounds attempted). See Section 5 for the exact 1-line command for Jeff before `M4`.

---

## 2. Exact Changes, Files Created & Commands Executed

- **Files Added / Verified:**
  - `dsv41-surgical-v3/scripts/m0_preflight_probe.sh` — Reusable M0 host baseline, dual-rail CX7 RDMA (`ib_write_lat` + `ib_write_bw`), and `O_DIRECT` + `io_uring` `fio` benchmark harness.
  - `dsv41-surgical-v3/scripts/m0_fetch_manifests.py` — Clean-room metadata-only HF API + HTTP `Range` safetensors header fetcher (zero multi-GB downloads; hard blocklist on `vllm-exl3`).
  - `dsv41-surgical-v3/scripts/m0_vllm_audit.py` — Automated ARM64 container runtime/compiler (`sm_121a`) probe, relevant source extractor, and unified diff generator (`v0.35.0` vs `cu135-nightly-44d15cc4`).
  - `dsv41-surgical-v3/tests/test_m0_manifest_ledger.py` — `pytest` verification suite locking all 48-shard counts, non-routed spine parity, `TP=2` TensorCore / 128-wide Hadamard / 16-wide NVFP4 alignment, Stage-A & Stage-B byte sums, and Clean-Room Apache-2.0 License Firewall.
  - `dsv41-surgical-v3/NOTICE` — Verified intact with all 6 permissive (`Apache-2.0 / MIT / BSD-3-Clause`) attributions and explicit `AGPL-3.0` exclusion policy.
  - `dsv41-surgical-v3/reports/receipts/m0/` — All raw telemetry JSONs, RDMA logs, `fio` JSONs, 144 safetensors headers, `vllm_audit` JSONs + diffs, and `pytest` receipts.
  - `dsv41-surgical-v3/reports/M0_prep_report.md` — This Milestone `M0` report.

- **Reproducible Commands Run:**
  ```bash
  # 1. Host baseline & Dual-Rail CX7 RDMA floor (asus RO + msi)
  dsv41-surgical-v3/scripts/m0_preflight_probe.sh --phase baseline --tag pre
  dsv41-surgical-v3/scripts/m0_preflight_probe.sh --phase rdma

  # 2. Metadata-only HF manifest & 144 safetensors HTTP Range header fetch + pytest ledger
  python3 dsv41-surgical-v3/scripts/m0_fetch_manifests.py
  .venv/bin/pytest -v dsv41-surgical-v3/tests/test_m0_manifest_ledger.py

  # 3. Stream linux/arm64 vLLM images from workstation (direct internet) -> msi docker load
  crane pull --platform linux/arm64 vllm/vllm-openai:v0.35.0 /dev/stdout | ssh msi "docker load"
  crane pull --platform linux/arm64 vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 /dev/stdout | ssh msi "docker load"

  # 4. Audit both vLLM ARM64 containers on msi & diff deepseek_v41 / dspark / indexer / tokenizer
  python3 dsv41-surgical-v3/scripts/m0_vllm_audit.py

  # 5. NVMe O_DIRECT + io_uring fio floor (user-space fio 3.36 + liburing2 on idle msi; light RO on asus)
  dsv41-surgical-v3/scripts/m0_preflight_probe.sh --phase nvme
  dsv41-surgical-v3/scripts/m0_preflight_probe.sh --phase baseline --tag post
  ```

---

## 3. Silicon Measurements & Verification Receipts

### 3.1 Host Clock, Thermal, Unified-RAM & Disk Baselines (`asus` vs `msi`)

| Host | Kernel & Driver | GPU Clock / Temp / Power | `MemAvailable` (Pre → Post) | `SwapUsed` (Pre → Post) | Internal NVMe Free | Live Workload | Receipt |
|---|---|---|---:|---:|---:|---|---|
| **`asus`** (`gx10-3896`) | `7.0.0-1027-nvidia` / `580.196.07` | `1,989 MHz` / `41–42 °C` / `8.0 W` | `22.56 → 22.57 GiB` | **`0.0 → 0.0 MiB`** | `707.1 GiB` (`ESL01TB`) | `qwen4-35b-fp8` (`Up 2 days`, untouched) | `host_baseline_post.json` |
| **`msi`** (`edgexpert-0b13`) | `7.0.0-1027-nvidia` / `580.196.07` | `1,989 MHz` / `43–45 °C` / `8.6 W` | `112.50 → 112.15 GiB` | `1,210.3 → 1,210.5 MiB` *(pre-existing)* | `2,821.5 → 2,768.9 GiB` (`ESL04TB`, `-52.6 GiB` = 2 vLLM images) | `0` Docker containers (`comfyui` + `studio` idle host procs) | `host_baseline_post.json` |

### 3.2 Dual-Rail ConnectX-7 RoCEv2 RDMA Floor (`asus ↔ msi`, `GID=3`, `MTU 9000`, X925-Pinned)

| Metric / Test | Target (`MASTER_PLAN`) | Rail 1 (`rocep1s0f1`) | Rail 2 (`roceP2p1s0f1`) | **Dual-Rail Simultaneous** | Receipt File |
|---|---:|---:|---:|---:|---|
| `ib_write_lat` `4 KB` (`t_typ` / `t_min` / `p99`) | `~3.36 µs` | **`2.93 µs`** (`2.84` / `3.02`) | **`2.94 µs`** (`2.83` / `3.46`) | — | `reports/receipts/m0/rdma_cx7_summary.json` |
| `ib_write_lat` `32 KB` (`t_typ` / `t_min` / `p99`) | `~6.57 µs` | **`6.06 µs`** (`5.52` / `6.54`) | **`5.94 µs`** (`5.54` / `6.49`) | — | `reports/receipts/m0/rdma_cx7_summary.json` |
| `ib_write_lat` `16 MB` (`t_typ` / `p99`) | — | `1,243.22 µs` (`1,245.79`) | `1,243.22 µs` (`1,245.50`) | — | `reports/receipts/m0/rdma_cx7_summary.json` |
| `ib_write_bw` `4 KB` (`q=4`) | `>= 190 Gb/s` | `108.62 Gb/s` | `108.63 Gb/s` | **`195.29 Gb/s` (`24.41 GB/s`)** | `reports/receipts/m0/rdma_cx7_summary.json` |
| `ib_write_bw` `32 KB` (`q=4`) | `>= 190 Gb/s` | `111.37 Gb/s` | `111.37 Gb/s` | **`195.98 Gb/s` (`24.50 GB/s`)** | `reports/receipts/m0/rdma_cx7_summary.json` |
| `ib_write_bw` `16 MB` (`q=4`) | `>= 190 Gb/s` | `111.85 Gb/s` (`13.98 GB/s`) | `111.85 Gb/s` (`13.98 GB/s`) | **`196.09 Gb/s` (`24.51 GB/s`)** | `reports/receipts/m0/rdma_cx7_summary.json` |

### 3.3 Internal NVMe `O_DIRECT` + `io_uring` `fio 3.36` Floor (`msi` 16 GiB & `asus` 3.8 GiB Strict RO)

| Workload (`io_uring`, `direct=1`, X925) | `msi` (`ESL04TB`, 16 GiB) IOPS / BW | `msi` `clat` mean / `p99` | `asus` (`ESL01TB`, 3.8 GiB RO) IOPS / BW | `asus` `clat` mean / `p99` | Receipt File |
|---|---:|---:|---:|---:|---|
| `randread 4K QD=1 (j=1)` | `3,283.7` / `0.013 GB/s` *(APST cold)* | `300.0 µs` / `1,974.3 µs` | **`17,180.2`** / `0.070 GB/s` | **`56.8 µs`** / **`82.4 µs`** | `reports/receipts/m0/nvme_fio_summary.json` |
| `randread 4K QD=32 (j=1)` | **`280,426.6`** / **`1.149 GB/s`** | **`112.1 µs`** / `257.0 µs` | `227,780.6` / `0.933 GB/s` | `138.6 µs` / `238.6 µs` | `reports/receipts/m0/nvme_fio_summary.json` |
| `randread 4K QD=128 (j=1)` | `380,082.2` / `1.557 GB/s` | `334.2 µs` / `473.1 µs` | `396,652.6` / `1.625 GB/s` | `320.3 µs` / `456.7 µs` | `reports/receipts/m0/nvme_fio_summary.json` |
| `randread 4K QD=512 (j=1)` | `384,304.5` / `1.574 GB/s` | `1,329.6 µs` / `1,482.8 µs` | `400,999.8` / `1.642 GB/s` | `1,274.1 µs` / `1,417.2 µs` | `reports/receipts/m0/nvme_fio_summary.json` |
| `randread 4K QD=128 × 4 jobs` | **`799,795.8`** / **`3.276 GB/s`** | `637.5 µs` / `4,882.4 µs` | *(skipped on prod `asus`)* | — | `reports/receipts/m0/nvme_fio_summary.json` |
| `seq read 1M QD=1 (j=1)` | `2,724.8` / `2.857 GB/s` | `326.7 µs` / `610.3 µs` | `2,927.5` / `3.070 GB/s` | `305.0 µs` / `321.5 µs` | `reports/receipts/m0/nvme_fio_summary.json` |
| `seq read 1M QD=32 (j=1)` | `6,529.3` / **`6.846 GB/s`** | `4,859.5 µs` / `6,193.1 µs` | `6,622.2` / **`6.944 GB/s`** | `4,792.7 µs` / `6,586.4 µs` | `reports/receipts/m0/nvme_fio_summary.json` |
| `seq read 1M QD=128 (j=1)` | `6,422.9` / `6.735 GB/s` | `19,850.5 µs` / `36,962.3 µs` | `6,594.3` / `6.915 GB/s` | `19,240.5 µs` / `35,913.7 µs` | `reports/receipts/m0/nvme_fio_summary.json` |
| `seq read 1M QD=512 (j=1)` | `6,485.5` / `6.801 GB/s` | `78,195.2 µs` / `98,041.9 µs` | `6,568.9` / `6.888 GB/s` | `74,198.9 µs` / `95,944.7 µs` | `reports/receipts/m0/nvme_fio_summary.json` |

**Engram Physics Takeaway:** At `c=1` decode (`12` hash columns per rank → `<= 12` uncached `4 KiB` reads/token/table), `QD=12..32` completes in **`~112–139 µs` mean (`<257 µs` p99)** — completely hidden behind Layer 0's `~600 µs` compute window (and >35× hidden behind Layers `0..13`'s `~8.5 ms` window for Layer 14). Single-ring `io_uring` saturates at `~385–400k IOPS` around `QD=128`; for `8K–32K` prefill bursts, using `2–4` worker rings (or monotonic offset sorting + coalescing) unlocks up to **`800k IOPS` (`3.28 GB/s`)**.

### 3.4 Upstream `vLLM 0.35+` ARM64 Container Audit & Patch Matrix (`msi` `sm_121a`)

| Component / Check | `vllm/vllm-openai:v0.35.0` | **`vllm/vllm-openai:cu135-nightly-44d15cc4` (SELECTED)** | Status for `Surgical V3` `patches/` |
|---|---|---|---|
| **Manifest Digest (`arm64`)** | `sha256:4f8ede685000...` (`28.0 GB`) | **`sha256:7297a19ec425...`** (`28.6 GB`) | Pin exact digest in `Dockerfile` |
| **`vllm` / `torch` / `triton`** | `0.35.0` / `2.14.0+cu132` / `3.8.0` | **`0.35.0rc1.dev928+g44d15cc43`** / **`2.16.0.dev+cu135`** / **`3.9.0`** | Verified |
| **`flashinfer` / `NCCL`** | `0.7.6.post1` / `2.30.7` | **`0.7.6.post1`** / **`2.32.3`** | Newer NCCL 2.32.3 for dual-rail CX7 |
| **`nvcc -arch=sm_121a` & GPU Smoke** | CUDA `13.2`, `rc=0`, `BF16` matmul OK (`(12,1)`) | **CUDA `13.5`, `rc=0`, `BF16` matmul OK (`(12,1)`)** | Works out-of-the-box on Driver `580.196.07` |
| **SM121 64-tok Indexer Block Size (`#59203`)** | Merged (`indexer.py:324`) | **Merged** (`indexer.py:324`: returns `[64]` on family 120) | **ALREADY MERGED** — no patch needed |
| **SM121 Flattened Device Query Lens (DSpark)** | Missing (Hopper family `90` only!) | **Merged** (`indexer.py:944-952`: added `family(120)`!) | **ALREADY MERGED in nightly** (decisive reason to pick nightly!) |
| **`indexer_kv_dtype='mxfp4'` Guard** | SM100-only (`indexer.py:106`) | SM100-only (`indexer.py:106`) | **CONFIG ONLY:** omit `mxfp4`, keep default `fp8` |
| **Sparse Indexer Decode Logits Buffer Cap** | Scaled by `max_model_len` (`indexer.py:919`) | Scaled by `max_model_len` (`indexer.py:919`) | **AUDIT/PATCH in `M3/M4`:** verify `1M` ctx workspace stays `<= 512 MiB` |
| **CED Prefill SWA Bounded Replay Trim** | `DecoderReplayLayers` present; full window | `DecoderReplayLayers` present; full window | **OPTIONAL PATCH in `M6`:** trim non-final chunk replay `128 → 1` |
| **`1214` Grounding Tokens (`ref/box/point/polygon`)** | Merged (`tokenizers/deepseek_v41.py:34-46`) | **Merged** (`tokenizers/deepseek_v41.py:34-46`) | **ALREADY MERGED** — verify with unit test in `M4` |
| **`thinking=false` Precedence vs `reasoning_effort`** | Merged (`tokenizers/deepseek_v41.py:284-292`) | **Merged** (`thinking` stays `False`; note `medium` raises `ValueError`) | **PATCH/GUARD in `M4`:** map client `reasoning_effort="medium"` → `"high"` (Trap #11) |
| **DSML Drifted Opener (`#62051` / `#61142`)** | `<｜DSML｜ tool_calls>` merged (`parser/deepseek_v41.py:18`) | **Merged** (`<｜DSML｜ tool_calls>`); missing-space `<｜DSML｜calls>` not listed | **SMALL PATCH in `M4`:** add missing-space fallback if needed |
| **DSML Finite JSON `NaN`/`Infinity` Guard (`#59585`)** | **MISSING!** (`parser/deepseek_v4.py:118-137` emits unguarded `NaN`) | **MISSING!** (`parser/deepseek_v4.py:118-137` still lacks `allow_nan=False` / `parse_constant`) | **REQUIRED PATCH in `M4`** |
| **DSML Strict Token-ID Boundary Gating** | Merged (`token_id_terminals` in `deepseek_v41_config`) | **Merged** (`token_id_terminals`) | **VERIFY in `M4`:** regression test with literal `<parameter name=` in markdown |
| **Engram NVMe `disk_offload` Support** | `config/engram.py:168` rejects non-Qwen4 (`ple_layer_ids` only) | `config/engram.py:168` rejects non-Qwen4 (`ple_layer_ids` only) | **ORGAN 2 (`M2`):** our `engram_uring_sm121.c` + `engram_nvme_layer.py` |
| **DSpark Dynamic-K + Sparse Markov `top_k=1024`** | `dspark_draft_topk` merged; fixed `block_size=5` | `dspark_draft_topk` + `DFlashSpeculatorConfig` options merged | **ORGAN 6 (`M4`):** add concurrency-aware Dynamic-K wrapper (`dspark_dynamic_k.py`) |

Receipts: `reports/receipts/m0/vllm_audit/audit_summary.json`, `diff_summary.json`, `v035_vs_nightly.diff` (`+35` files, `~69` changed, `6,825` diff lines).

### 3.5 Exact 48-Shard Tensor Byte Ledger (`TP=2` Per-Rank Truth vs `MASTER_PLAN` Estimate)

| Organ / Source Shards | Full Checkpoint (`GiB`) | True `TP=2` Per-Rank (`GiB`) | `MASTER_PLAN` Napkin (`GiB/rank`) | Notes (Verified from 144 Binary Headers) |
|---|---:|---:|---:|---|
| **ViT Aligner + Embed + `lm_head`** (`01, 02, 43`, `1214` `BF16`) | `2.6037` | **`1.3708`** | `1.30` | `embed`/`head` (`[129280,5120]`) split 50/50; `aligner` (`0.138 GiB`) replicated |
| **Non-Routed Backbone Spine** (`03..42`, `1214` `MXFP8/BF16/F32`) | `6.4113` | **`3.5410`** | `~3.74` *(incl. vision)* | `wq_b/wo_a/wo_b/shared_experts/indexer` sharded; `wq_a/wkv/compressor/gate/hc` replicated |
| **Vision Blocks (`32L`)** (inside `03..42`, `1214` `BF16`) | `0.7660` | **`0.7660`** | *(in spine)* | Replicated (`0.383 GiB/rank` if TP-sharded) |
| **Engram Resident Projections** (`wkv/q/k` inside `47, 48`) | `0.2934` | **`0.1468`** | *(in spine)* | `wkv` `[25600, 6144]` `MXFP8` sharded 50/50 (`M1` must keep resident!) |
| **DSpark 3-Layer MTP Drafter** (`44, 45, 46`, `1214` `MXFP4/MXFP8`) | `7.3880` | **`3.7509`** | `3.69` | `128` `MXFP4` experts/L (`3.3618 GiB/rank`) + non-expert (`0.3891 GiB/rank`) |
| **Stage-A Routed Experts (`3.0b MUL1`)** (`diffbot` `03..42`, `15,360` exp) | `190.4811` | **`95.4604`** | `95.10` | Exact `6,673,164 B/exp/rank` (`trellis` + sharded `svh/suh` split; `[5120]` `suh/svh` replicated) |
| **Stage-B Routed Experts (`48 NVFP4 + 208 3b + 128 2b`)** | `181.14` | **`90.7788`** | `90.70` | **`-4.6815 GiB/rank` lighter than Stage A** (`9,953,304` / `6,673,164` / `4,461,324 B/exp/rank`) |
| **Engram NVMe Tables (`L1, L14`)** (`1214` `47, 48`, `FP8+UE8M0`) | `188.8331` | **`94.4166` (SSD)** | `94.56` (SSD) | **`0.00 GiB` static RAM**; row-partitioned `12` of `24` hash columns/rank! |
| **Stage-A Total Resident RAM / Rank** | — | **`105.0359 GiB`** | `103.84 GiB` | Leaves **`10.59 GiB/Spark`** free `MemAvailable` after `6.0 GiB` KV/graphs/cache |
| **Stage-B Total Resident RAM / Rank** | — | **`100.3544 GiB`** | `99.43 GiB` | Leaves **`15.28 GiB/Spark`** free `MemAvailable` after `6.0 GiB` KV/graphs/cache |
| **Rank-0 Total Disk Bundle (`asus` has `707.1 GiB` free)** | — | **`199.45 GiB` (A) / `194.77 GiB` (B)** | `~198 GiB` | Leaves **`507.6 GiB` (A) / `512.3 GiB` (B)** free on `asus` (`>= 500 GiB` gate!) |

Receipt: `reports/receipts/m0/manifest_byte_ledger.json`.

---

## 4. Invariants, Unit Tests, Sanitizer & `Z3` Checks

- **`pytest` output summary (`reports/receipts/m0/pytest_m0_manifest.txt`):**
  - `5 passed in 1.14s` (`dsv41-surgical-v3/tests/test_m0_manifest_ledger.py`):
    1. `test_shard_counts_and_upstream_revision` — **PASSED** (`48` shards × 3 repos, upstream SHA `1589ebaad349c28fa53ee02584ff0b48c1728522`, `96,085` tensors, `475.2409 GiB`)
    2. `test_non_routed_backbone_spine_exact_parity` — **PASSED** (`1,499` non-expert tensors across shards `03..42` + shards `01, 02, 43` exact match in name/dtype/shape across `1214`, `diffbot`, and `LibertAIDAI`)
    3. `test_tp2_shardability_and_alignment_invariants` — **PASSED** (`embed`/`head` `64640 % 128 == 0`; `2304 / 2 = 1152 = 9 × 128` exact 128-wide EXL3 Hadamard block split with **zero** cross-rank Hadamard mixing; `1152 % 16 == 0` NVFP4 scale alignment; `256` Engram dim & `24` hash columns divisible by 2)
    4. `test_stage_a_and_stage_b_exact_byte_ledger` — **PASSED** (exact integer byte-sum equality against all `15,360` `diffbot` `3b` and `LibertAIDAI` `NVFP4` expert headers)
    5. `test_clean_room_apache2_license_firewall` — **PASSED** (`0` AGPL / `vllm-exl3` references or fetched files)
- **`cuobjdump -sass` / `compute-sanitizer`:** N/A for `M0` (no custom CUDA kernels authored yet; `nvcc -arch=sm_121a --cubin` compile verified `rc=0` inside both containers).
- **`Z3` formal proof checks:** Scheduled for `M1` (`4096B` `O_DIRECT` shard alignment) and `M2`/`M3`/`M7`.

---

## 5. Surprises, Risks & Questions for Carbon Review

1. **Surprise #1 — `engram.py` `TP=2` Partitioning Is Row/Hash-Column Partitioning (`12` of `24` hash columns per rank), NOT Dim-Splitting (`256 → 128`):**
   - Inspecting upstream `vllm/models/deepseek_v41/common/engram.py:1099-1175` revealed that `TP=2` partitions `engram.embed.weight` (`[384M, 256]`) along the **row axis (`vocab_start_idx .. vocab_end_idx`, owning `12` of the `24` `n_hash_cols`, each row still full `256B + 8B scale = 264B`)**, NOT by splitting the `256` hidden dimension in half.
   - Furthermore, shards `47` & `48` also contain `293.4 MiB` of resident projection tensors (`layers.{1,14}.engram.{q_weight,k_weight,wkv.weight,wkv.scale}`).
   - **Proposed Adjustment for `M1`:** `splice/pack_engram_tp2.py` MUST partition `layers.{1,14}.engram.embed.{weight,scale}` along the exact `vocab_start_idx .. vocab_end_idx` hash-column boundaries matching `engram.py`, and extract `engram.{q_weight,k_weight,wkv.*}` into the resident GPU shards (`+0.1468 GiB/rank`, already accounted for in Section 3.5!).
2. **Surprise #2 — Live Silicon Proof of `msi` NVMe APST Wakeup Penalty (`300 µs` mean / `1.97 ms` p99 at idle `QD=1`):**
   - `msi`'s `ESL04TB` drive showed `300 µs` mean / `1,974 µs` p99 on `randread 4K QD=1` when cold/idle vs `56.8 µs` mean on awake `asus` (and `112.1 µs` mean on `msi` once awake at `QD=32`). This directly validates `MASTER_PLAN.md`'s active-inference NVMe APST keepalive requirement in `M2` (`engram_uring_sm121.c`).
   - Also, `msi` scaled from `384k IOPS` (`1` ring) to **`800k IOPS` (`4` rings × `QD=128`)** — recommending `2–4` submission rings in `engram_uring_sm121.c` for prefill N-gram bursts.
3. **Surprise #3 — Exact Stage-A Resident RAM Is `105.04 GiB/rank` (`+1.20 GiB/rank` vs `103.84 GiB` Napkin):**
   - Replicated spine tensors (`vision.blocks_32L` `0.766 GiB`, `aligner` `0.138 GiB`, `wq_a/wkv/compressor/gate/hc`, and unsharded `[5120]` `suh/svh` vectors) bring exact Stage-A resident weights to **`105.04 GiB/rank`**, leaving **`~10.59 GiB/Spark`** free `MemAvailable` (just above `M4`'s `>= 10.5 GiB` floor, or **`~10.97 GiB/Spark`** if we also TP-shard `vision.blocks_32L`). Stage B (`48 NVFP4 + 208 3b + 128 2b`) immediately restores **`+4.68 GiB/rank`** → **`15.28 GiB/Spark`** free!
4. **Surprise #4 — `msi` Direct Internet Timeout (`registry-1.docker.io` / `huggingface.co`):**
   - `msi` timed out reaching Docker Hub and Hugging Face directly (while `ports.ubuntu.com` succeeded), whereas the `omarchy` workstation had fast direct access (`crane pull --platform linux/arm64 ... | ssh msi docker load` worked cleanly). For `M1`'s `~390 GiB` raw shard downloads (`1214` shards `01,02,43..48` + `diffbot` shards `03..42`), we should confirm with Jeff whether `msi` needs a proxy env var set for `hf_transfer` or if we should stream from `omarchy` → `msi` over LAN.
5. **Action Item for Jeff before `M4` (Stale `1.18 GiB` zram Swap on `msi`):**
   - `1,125 MiB` of `msi`'s swap is held by idle `comfyui` (`PID 1541735`, also holding `396 MiB` GPU RAM) and `106 MiB` by `~/studio` (`PID 8114/8096`), plus `~8 MiB` in root daemons. Because `sudo` on `msi` requires a password (and we will not kill Jeff's running user apps without approval), please confirm when you want `comfyui`/`studio` stopped and run `sudo swapoff -a && sudo swapon -a` on `msi` to zero swap cleanly prior to `M4` `TP=2` boot.
6. **Question for Carbon:**
   - Do you approve locking **`vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8`** (`arm64` digest `sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691`) as our `M1–M7` base image, and keeping `M1`'s `pack_engram_tp2.py` aligned with upstream `engram.py`'s row/hash-column `TP=2` partitioning (`12` of `24` hash columns per rank)?

---

## 6. Carbon Adversarial Review Block *(Filled by Carbon)*

- **Verdict:** **`APPROVED FOR M1`** *(2026-12-15, verified independently via `pytest` re-run + live `asus`/`msi` SSH hygiene check + upstream `engram.py` / `nvidia/model.py` audit)*
- **Answers to Neon's Questions:**
  1. **Base Image Locked:** Approved **`vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8`** (`arm64` manifest digest `sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691`) as our pinned `M1–M7` base (`CUDA 13.5`, `NCCL 2.32.3`, `FlashInfer 0.7.6.post1`, and pre-merged `family(120)` flattened query lens support for DSpark/indexer).
  2. **Engram `TP=2` Row/Hash-Column Partitioning:** Approved and mandatory — `pack_engram_tp2.py` MUST partition `layers.{1,14}.engram.embed.{weight,scale}` along the exact `head_sizes` row boundaries (`vocab_start_idx .. vocab_end_idx`, `12` of `24` hash columns per rank) defined in `vllm/models/deepseek_v41/common/engram.py:1098-1112` (never a naive `total_rows // 2` split, since per-column prime hash table sizes vary slightly!), and extract `engram.{q_weight,k_weight,wkv.*}` (`0.1468 GiB/rank`) into the resident GPU shards.
- **4 Mandatory Carbon Directives for `M1` & `M2`:**
  1. **Engram `264 B` Row → `4,096 B` `O_DIRECT` Sector Alignment (`Z3`-Verified in `M1`):** Each logical Engram row is `256 B` (`FP8` weight) + `8 B` (`UE8M0` scale) = `264 B`, which does **not** divide `4,096 B` (`4096 = 15 × 264 + 136`, so naive contiguous `264 B` packing causes rows to straddle two `4 KiB` NVMe sectors, doubling random `O_DIRECT` reads!). In `pack_engram_tp2.py`, either:
     - **(Preferred)** Split `weight` (`[part_rows, 256]` — exact `16` rows per `4,096 B` sector, `0` straddling, `0` padding waste!) into the NVMe `O_DIRECT` file (`~91.5 GiB/rank`) and either pack `scale` (`[part_rows, 8]` — exact `512` rows per `4,096 B` sector!) into a separate `4 KiB`-aligned region/file (`~2.86 GiB/rank` on NVMe, or evaluate caching hot scale pages), **or** pad/pack records so **zero** single-row lookup ever crosses a `4,096 B` LBA boundary. Prove `0` sector-straddling with `Z3` in `M1`!
  2. **Pre-Sharded `TP=2` Loader vs. `vLLM` `weight_loader` Contract (`M1`):** Upstream `vllm/models/deepseek_v41/nvidia/model.py` & `dspark.py` normally slice full-width tensors inside `weight_loader` (and fuse `fused_wqa_wkv`, `fused_wkv_wgate`, `w13`, etc.). Design `splice/build_stage_a_tp2.py` + `hooks/dsv41_odirect_loader.py` as a matched pair (`__metadata__["surgical_tp_rank"]`, `tp_world=2`) so `dsv41_odirect_loader.py` DMA-reads `4,096 B`-aligned pre-sharded slices directly into destination tensors with **zero** double-slicing and **zero** intermediate CPU duplicate buffers, verified against a real `vLLM` parameter-shape map extracted from the nightly container!
  3. **Git Hygiene (`158 MiB` Raw Dumps Excluded):** Added `safetensors_headers.json` (`146 MiB`) and `vllm_audit/src/` (`12 MiB`) to root `.gitignore` while keeping all compact JSON summaries (`manifest_byte_ledger.json`, `audit_summary.json`, `rdma_cx7_summary.json`, `nvme_fio_summary.json`) tracked in git. Never commit `>5 MiB` raw dump files into git.
  4. **Direct `hf-mirror.com` Multi-Connection Download on `msi` + Sequential `2.5GbE` NAS Cold Backup (`0 MB` over Laptop WiFi):**
     - Verified live from `msi` (`enP7s7` `10GbE` wired link): **`https://hf-mirror.com`** serves all three repositories (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`, `LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4`) with HTTP `200/206` Range support directly to `msi`! **NEVER transfer weights through the `omarchy` laptop (5G WiFi).**
     - **Two-Stage Storage Flow (`msi` NVMe Ingress → `nas-lan` Sequential Archive):** Download shards directly onto `msi`'s internal `2.77 TiB` NVMe using multi-connection parallel HTTP Range requests (`HF_ENDPOINT=https://hf-mirror.com`, `16–32` concurrent streams + LFS `SHA-256` verification — NVMe absorbs parallel chunk writes without HDD head thrashing), then sequentially archive verified raw shards / finished packs over wired LAN to **`nas-lan` (`192.168.1.196`, Synology `DS218`, `11 TiB` free on `/volume1`)** so `msi` stays clean after splicing.
  5. **Experiment Window Authorization (`msi` & `asus`):**
     - Principal Architect (`@jeff-defuser`) authorized killing idle user processes (`comfyui`, `~/studio`) on `msi` immediately in `M1` (which frees `396 MiB` GPU RAM and releases `~1.2 GiB` of user zram swap pages without needing `sudo`), and authorized pausing `qwen4-35b-fp8` on `asus` whenever `TP=2` multi-node testing (`M4+`) begins.
