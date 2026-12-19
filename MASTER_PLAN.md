# Surgical V3-DSV41 — Master Engineering & Verification Plan
**Clean-Room `vLLM 0.35+` Custom Inference Engine & Lossless-Spine Per-Expert Hybrid Checkpoint (`NVFP4 + 3-bit + 2-bit`) for `deepseek-ai/DeepSeek-V4.1-Flash-1214` on `2× NVIDIA DGX Spark` (`GB10 sm_121a` + Dual-Rail `200GbE ConnectX-7`)**

- **Document Version:** `v1.0` (`2026-12-15`)
- **Project Root:** `dsv41-surgical-v3/` (inside `local-AI`)
- **Roles:**
  - **Jeff (`@jeff-defuser`):** Principal Architect & Final Gatekeeper
  - **Gemini Carbon:** Co-Architect, Physics/Z3 Specifier & Adversarial Reviewer
  - **Gemini Neon (High):** Lead Systems/CUDA Co-Engineer & Milestone Executor
- **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`rev: 1589ebaad349c28fa53ee02584ff0b48c1728522`, MIT)
- **Project License:** **Apache License 2.0** (100% clean-room free of `AGPL-3.0`)

---

## 1. Mission & Non-Negotiable Engineering Principles

We are building **Surgical V3-DSV41**: an original, quality-first, bare-metal-tuned custom `vLLM` engine for `DeepSeek-V4.1-Flash-1214` across twin NVIDIA DGX Spark nodes (`asus + msi`).

1. **Quality Beats Naked `tok/s` Every Time:**
   - **Zero Spine Degradation:** Unlike community EXL3 packs that crush MLA/CSA2 attention (`5-bit`), shared experts (`5-bit`), `lm_head` (`6-bit`), and the `DSpark` drafter (`3–4 bit`), **100% of our non-routed backbone spine, `BF16` `lm_head`, `BF16` Vision tower, `MXFP4` `DSpark` 3-layer drafter, and `FP8` Engram tables remain byte-for-byte lossless upstream `1214` tensors.**
   - **Zero Runtime Expert Dropping:** `EXPERT_TOPP = 1.0` (`num_experts_per_tok >= 6`) is mandatory by default. We never silently drop active MoE experts (`r < k_train`) to inflate benchmark `tok/s`. Instead, once `TP=2` is running, we test **expanding** `top_k` (`6 -> 7 / 8`) just as `k=8 -> 12` won in `Surgical V2.3`.
2. **Strict Clean-Room License Firewall (`Apache-2.0 / MIT / BSD-3-Clause` Only):**
   - **HARD BAN ON `AGPL-3.0`:** Neon **MUST NEVER** clone, install, inspect, copy, or patch `vcruz305/vllm-exl3` or `diffbot`'s `recipe/patches/vllm-exl3/` directory (`AGPL-3.0-only`).
   - We write our own clean-room `Apache-2.0` Python `QuantizationConfig` (`SurgicalHybridMoEConfig`) and `FusedMoEMethodBase` inside `dsv41-surgical-v3/vllm_ext/` from scratch using upstream `vLLM` (`Apache-2.0`) interfaces.
   - Permitted reference/adaptation sources (all `MIT`, `Apache-2.0`, or `BSD-3-Clause`, tracked in `dsv41-surgical-v3/NOTICE` from Day 1):
     - Upstream `vllm-project/vllm` (`Apache-2.0`) & `flashinfer-ai/flashinfer` (`Apache-2.0` / `BSD-3-Clause`)
     - `deepseek-ai/DeepSeek-V4.1-Flash-1214` reference `inference/` & `encoding/` (`MIT`)
     - `turboderp-org/exllamav3` `MUL1` trellis & Hadamard device math (`MIT`)
     - `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000` weights (`shards 03..42`), `recipe/kernels/` (`xmoe`, `xmoe_do_i8`), and `recipe/patches/vllm/*.diff` (`MIT`, **excluding** `recipe/patches/vllm-exl3/`)
     - Our own `Qwen4-DGX-Spark-Surgical-V2.31-Golden` (`Apache-2.0`: `ple_aio_native.c`, `moe_w8a16_sm121.cu`, `qwen4_odirect_loader.py`, `ptx_common.cuh`)
3. **Non-Disruptive Two-Node Foundry Discipline (`msi` Foundry, `asus` Production):**
   - Live probe (`2026-12-15`) confirmed **`asus` (`gx10-3896`) is actively serving `qwen4-surgical-v2.31:golden` (`Up 47h`, `Swap: 0B`) and has `708 GiB` free on a `1 TB` NVMe**, whereas **`msi` (`edgexpert-0b13`) is idle and has `2.8 TiB` free on a `4 TB` NVMe**.
   - **Rule:** All `780+ GiB` raw Hugging Face downloads, shard splicing, `TP=2` pre-sharding, Docker builds, and single-GPU kernel microbenchmarks **MUST run on `msi`**. Never dump raw unsharded source repos onto `asus`'s 1 TB drive (`475 + 309 = 784 GiB > 708 GiB` would fill `asus`!). Only the final pre-sharded **Rank-0 runtime bundle (`~194–198 GiB` total)** is transferred to `asus` over the `24.5 GB/s` ConnectX-7 cable (`10.1.1.11 -> 10.1.1.10`), and `qwen4-35b-fp8.service` on `asus` is paused only during scheduled `TP=2` test windows with a verified 1-command restore.
4. **Zero-Swap Unified-RAM Iron Law (`0.0 MiB` Swap Growth):**
   - Maintain **`>= 12–18 GiB/Spark`** free `MemAvailable` under continuous `c=4` load, load all safetensors via **`512B`-aligned `O_DIRECT`** (`0` Linux page-cache shadow), keep `cpu_offload=false` everywhere, and stream Engram strictly from internal PCIe NVMe via `io_uring` + `O_DIRECT`.

---

## 2. Phase-0 Verified Hardware & Model Physics Ledger (`2026-12-15`)

### 2.1 Live Cluster State (`asus ↔ msi`)

| Resource | `asus` (`gx10-3896` — Rank 0 / Head) | `msi` (`edgexpert-0b13` — Rank 1 / Foundry) | Surgical V3 Design Requirement |
|---|---|---|---|
| **Kernel & Arch** | `7.0.0-1027-nvidia aarch64` | `7.0.0-1027-nvidia aarch64` | Native Linux 7.0 `io_uring` (no 6.8 fixed-buffer bug) |
| **GPU & Driver** | `GB10 (sm_121a)`, Driver `580.196.07`, `1,989 MHz` | `GB10 (sm_121a)`, Driver `580.196.07`, `1,989 MHz` | Compile all CUDA extensions with `-arch=sm_121a`; keep `1,989 MHz` locked ruler |
| **Unified LPDDR5x** | `121.63 GiB` (`273 GB/s`), `Swap: 0B` | `121.63 GiB` (`273 GB/s`), `Swap: 1.2 GiB` *(stale zram)* | **`243.26 GiB` / `546 GB/s` (`TP=2`)**; flush `msi` stale swap in `M0` |
| **ARM CPU Pinning** | `10× X925` + `10× A725` | `10× X925` + `10× A725` | Always pass **`--cpuset-cpus="5-9,15-19"`** on both nodes |
| **Internal NVMe** | `931.5G` (`ESL01TB...`), **`708 GiB` free** | `3.6T` (`ESL04TB...`), **`2.8 TiB` free** | Stage/splice on `msi`; ship only Rank-0 `~198 GiB` bundle to `asus` |
| **CX7 Rail 1 (`MTU 9000`)** | `enp1s0f1np1` (`rocep1s0f1`) = **`10.1.1.10/24`** | `enp1s0f1np1` (`rocep1s0f1`) = **`10.1.1.11/24`** | Must bind **both** HCAs: `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1` |
| **CX7 Rail 2 (`MTU 9000`)** | `enP2p1s0f1np1` (`roceP2p1s0f1`) = **`10.1.2.10/24`** | `enP2p1s0f1np1` (`roceP2p1s0f1`) = **`10.1.2.11/24`** | Dual-rail delivers **`196.26 Gb/s` (`24.53 GB/s`, `3.36 µs` @ 4 KB)** |
| **Live Workload** | `qwen4-surgical-v2.31:golden` (`Up 47h`) | Idle (`0` containers) | Zero unscheduled downtime on `asus` |

### 2.2 Verified `DeepSeek-V4.1-Flash-1214` Organ & Shard Byte Ledger

From verified shard manifests of `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`475.25 GiB` across 48 shards, `763.2B` logical params) and `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`:

1. **40-Layer CED Backbone (`hidden_size=5120`, `hc_mult=4` Single-Pass mHC, `0` dense FFN layers):**
   - Layers `0–19` Causal Encoder (`compress_ratios: [0, 0, 2×18]`), Layers `20–39` Decoder (`compress_ratios: [1×20]`). Prefill runs `~8B` active/tok; decode runs `~16B` active/tok.
   - Each layer has **`384` routed experts + `1` shared expert**, `num_experts_per_tok = 6`, `moe_intermediate_size = 2304` (`TP=2` slice dims: `w1/w3` `[1152, 5120]`, `w2` `[5120, 1152]` — cleanly divisible by `128`/`256` TensorCore tiles!), `swiglu_limit = 10.0`, `scoring_func = "sqrtsoftplus"`.
2. **CSA2 + SWA Bounded Replay (`sliding_window=128`) + Compressed KV Cache (`1M` context):**
   - `kv_source_layer_ids = [2, 8, 14, 20]`, `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`, `candidate_source_layer_id = 20`.
   - Compressed KV cache is tiny: **`~890 B/tok` (`FP4`) to `~1,790 B/tok` (`FP8`)** -> **`1.0M–2.0M` token KV pool costs only `1.75–3.50 GiB/rank`**!
3. **Shard-by-Shard Exact Sizes & Our Two-Stage Spliced Checkpoint Strategy:**

| Organ / Shards | Upstream `1214` (Lossless) | `diffbot` `1214-EXL3-3bpw` | **Stage-A Surgical Pack (`TP=2` Pre-Sharded)** | **Stage-B Surgical Water-Fill Pack (`TP=2` Pre-Sharded)** |
|---|---:|---:|---|---:|
| **ViT + Embed + `lm_head`** (`01, 02, 43`) | `2.604 GiB` (`BF16`) | `2.604 GiB` (`BF16`, unchanged) | **100% Upstream `1214` `BF16`** (`2.604 GiB` total -> `1.30 GiB/rank` sharded) | **100% Upstream `1214` `BF16`** (`1.30 GiB/rank`) |
| **Non-Routed Backbone Spine** (inside `03..42`: CSA2 attn, shared experts, routers, norms, mHC, ViT blocks) | `7.47 GiB` (`MXFP8 32×32` + `BF16/F32`) | `7.47 GiB` (unchanged upstream `1214`!) | **100% Upstream `1214` `MXFP8/BF16/F32`** (`~3.74 GiB/rank`) | **100% Upstream `1214` `MXFP8/BF16/F32`** (`~3.74 GiB/rank`) |
| **DSpark 3-Layer MTP Drafter** (`44, 45, 46`, `14.2B`, `128` experts `k=3`) | `7.389 GiB` (`MXFP4` experts + `MXFP8/BF16`) | `5.427 GiB` *(uncalibrated 3b MCG — **REJECTED**)* | **100% Upstream `1214` `MXFP4/MXFP8`** (`7.389 GiB` -> `3.69 GiB/rank`) | **100% Upstream `1214` `MXFP4/MXFP8`** (`3.69 GiB/rank`) |
| **40L Routed Experts** (`15,360` experts = `543.6B` inside `03..42`) | `268.66 GiB` (`MXFP4 4.25b` — **overflows 2× Spark**) | `190.20 GiB` (LDLQ `3.0b MUL1`, `0.0068` agentic KL) | **100% `diffbot` LDLQ `3.0b MUL1`** (`190.20 GiB` -> **`95.10 GiB/rank`**) | **3-Tier Per-Expert Water-Fill:**<br>• **Hot (~48/L, `>50%` hits):** **Lossless `NVFP4` (`4.5b`)**<br>• **Warm (~208/L):** **LDLQ `3.0b MUL1`**<br>• **Cold (~128/L, `<4.2%` hits):** **LDLQ+Viterbi `2.0b MUL1`**<br>Total: `~181.4 GiB` -> **`~90.70 GiB/rank`** |
| **Engram Tables (`L1, L14`)** (`47, 48`, `~384M` rows × 2) | `189.13 GiB` (`FP8 + UE8M0`) | `103.29 GiB` *(lossy `INT4` — **REJECTED**)* | **100% Upstream `1214` `FP8` on Internal NVMe** (`94.56 GiB/rank` SSD, **`0 GiB` static VRAM**) | **100% Upstream `1214` `FP8` on Internal NVMe** (`94.56 GiB/rank` SSD, **`0 GiB` static VRAM**) |
| **Total Resident RAM Weights / Spark** | `143.1 GiB/rank` *(Impossible)* | N/A *(built for `96G + AVX512`)* | **`103.84 GiB / Spark`** | **`~99.43 GiB / Spark`** (`-4.4 GiB/rank` lighter!) |
| **KV (`1.5M` FP8) + Graphs + `1G` Engram Cache** | — | — | `~6.0 GiB / Spark` | `~6.0 GiB / Spark` |
| **Expected Free `MemAvailable` / Spark** | — | — | **`~11.8 GiB / Spark` (`0` swap)** | **`~16.2 GiB / Spark` (`0` swap)** |

> **Why Stage B Is Both Lighter AND Higher Quality Than Stage A:**  
> Empirical `1214` multi-turn agentic routing telemetry (`diffbot` 256-turn capture) proved that the **coldest `5,296` of `15,360` routed experts (`34.5%`) account for only `4.30%` of decode routings**, while the hottest `~12–15%` of experts handle **`>50%` of all expert activations**. Promoting the top `~48` hottest experts per layer back to **bit-exact lossless `NVFP4`** (`1×16 E4M3` transcode of upstream `MXFP4`, executed natively on `sm_121a` hardware) while demoting the rarely-touched `128` tail experts (`<4.2%` hits) to calibrated `2.0b` **eliminates quantization error completely on over half of all MoE computations while freeing `4.4 GiB/Spark` of unified memory!**

### 2.3 Theoretical `2× Spark` (`546 GB/s`) Speed Floor & Target KPIs

- **Active bytes read per non-speculative step per Spark (`TP=2`):**
  - `6` routed experts/layer × `40` layers × `~6.35 MiB/expert-slice` ≈ `1.52 GiB`
  - Non-routed CSA2 + shared experts (`MXFP8`) + `BF16` `lm_head` slice ≈ `3.70 GiB`
  - Total ≈ **`5.22 GiB/step/Spark`** -> at `~230 GB/s` effective LPDDR5x bandwidth = **`22.7 ms` memory floor + `~0.35 ms` dual-rail CX7 `all_reduce` ≈ `24–27 ms` raw step floor (`37–41 tok/s` `M=1`)**.
- **Target KPIs for `Surgical V3-DSV41` (with `DSpark` Dynamic-K active):**
  - **Forward KL vs. Lossless `1214` (`R1` `kl_probe.py`):** Stage A **`<= 0.0075` nats** (`>= 98.0%` agentic Top-1); Stage B **`<= 0.0055` nats** (`>= 98.5%` agentic Top-1, beating every `<3.2 bpw` pack on Hugging Face).
  - **Single-Stream Decode (`c=1`, `EXPERT_TOPP=1.0`):** **`52–65+ tok/s`** prose/thinking, **`80–100+ tok/s`** code/structured JSON.
  - **Multi-Agent (`c=4` Aggregate):** **`115–145+ tok/s`** with `100.0%` DSML parallel tool-call JSON validity.
  - **Prefill (`8K–128K`):** **`2,400–3,200+ tok/s`** (3× faster than `vllm-exl3`'s `811 tok/s`).
  - **Stability (`3.8h` `c=4` Soak):** **`0` silent kernel fallbacks**, **`0.0 MiB` swap growth**, **`>= 11.5 GiB` (Stage A) / `>= 15.5 GiB` (Stage B) `MemAvailable`** on both `asus` and `msi`.

---

## 3. Architecture of the 6 Custom Engine Organs (`dsv41-surgical-v3/`)

Base container: **`vllm/vllm-openai:v0.35.0` (`arm64`)** or **`vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`arm64`)** (selected in `M0` after verifying `CUDA >= 13.0` `sm_121a` `nvcc` + `flashinfer >= 0.7.1rc5` + `DeepseekV41ForCausalLM` state).

```text
local-AI/dsv41-surgical-v3/
├── MASTER_PLAN.md                 # This authoritative engineering & verification plan
├── README.md                      # Quick orientation, rules & live milestone status board
├── NOTICE                         # Clean-room Apache-2.0 / MIT / BSD-3-Clause attributions
├── Dockerfile                     # Reproducible ARM64 sm_121a AOT build + build-time assertions
├── kernels/
│   ├── ptx_sm121_common.cuh       # Register-level NVFP4, MXFP8 & MUL1 trellis/Hadamard PTX primitives
│   ├── engram_uring_sm121.c       # Dual-rank 512-entry io_uring + O_DIRECT NVMe Engram streamer + APST keepalive
│   ├── moe_hybrid_sm121.cu        # Skinny decode & DSpark verify (M=1..24) per-expert W4A16 (NVFP4) + W3A16/W2A16 (MUL1)
│   ├── moe_prefill_sm121.cu       # High-throughput (M>=256) decode-once + sm_121a FP8/INT8 TensorCore prefill MoE
│   └── cx7_prefill_ar_sm121.cu    # Optional bit-identical block-scaled 8-bit prefill All-Reduce for dual-rail CX7
├── vllm_ext/
│   ├── surgical_moe_quant.py      # Clean-room Apache-2.0 vLLM QuantizationConfig & mixed-tier FusedMoEMethodBase
│   ├── engram_nvme_layer.py       # Layer-0 early 2/3/4-gram hasher, 1 GiB pinned hot-row cache & Layer-1/14 gather
│   └── dspark_dynamic_k.py        # SM121-compatible adaptive/Dynamic-K DSpark gearbox (c=1 -> k=5, c=2..4 -> k=3..4)
├── hooks/
│   ├── dsv41_odirect_loader.py    # 512B-aligned O_DIRECT pre-sharded TP=2 safetensors loader (0 page-cache shadow)
│   └── dsv41_site_hooks.py        # Guarded custom-op registration + fail-loud fallback watchdog + routing profiler
├── patches/                       # Minimal numbered git/patch diffs onto upstream vLLM (SM121 CSA2, 1214 DSML, SWA trim)
├── splice/
│   ├── build_stage_a_tp2.py       # Zero-copy TP=2 pre-sharded splicer (1214 lossless spine/DSpark + diffbot 3b experts)
│   ├── pack_engram_tp2.py         # Splits 1214 shards 47 & 48 into 4 KiB-aligned Rank-0 & Rank-1 NVMe files
│   ├── profile_expert_routing.py  # Captures balanced 5-domain expert hit histograms & solves Stage-B water-fill
│   └── build_stage_b_waterfill.py # Assembles per-expert [NVFP4 (4.5b) | MUL1 (3b) | MUL1 (2b)] TP=2 shards
├── scripts/
│   ├── m0_preflight_probe.sh      # Read-only CX7 RDMA, NVMe fio 4K O_DIRECT, and container inspection script
│   ├── launch_tp2.sh              # Dual-node launcher (X925 pinning, dual-HCA RoCE, memguard, asus qwen4 safe pause/resume)
│   └── microbench_kernels.py      # 64 MiB cold-L2 CUDA-Graph isolated kernel benchmark (M=1..32, M=256..8192)
├── tests/                         # Z3 formal proofs, compute-sanitizer harnesses, bit-exact splice & Engram unit tests
└── reports/
    ├── REPORT_TEMPLATE.md         # Mandatory milestone report format for Neon High
    └── receipts/                  # Raw JSON/log telemetry receipts for Carbon adversarial review
```

### Key Technical Specifications per Organ

1. **Organ 1 — `TP=2` Pre-Sharded Splicing (`splice/`):**
   - Pre-slicing `TP=2` shards offline on `msi` (`w1/w3` split along output `N=2304 -> 1152` per rank; `w2` split along input `K=2304 -> 1152` per rank; attention/dense split matching `DeepseekV41ForCausalLM` `TP=2` partition rules) gives two huge wins:
     1. `asus` only stores **Rank-0's `~99–104 GiB` weights + `94.56 GiB` Rank-0 Engram = `~194–198 GiB`** on its 1 TB NVMe (saving `>105 GiB` disk space on `asus`).
     2. Cold boot reads `~100 GiB` instead of `208 GiB` via `O_DIRECT` (**`~18 seconds`** load at `5.5 GB/s` NVMe sequential throughput, `0.0 MiB` page cache).
   - Every spliced shard must store `4096-byte`-aligned tensor data offsets so `O_DIRECT` never requires bounce-buffering.

2. **Organ 2 — Dual-Rank `io_uring` + `O_DIRECT` NVMe Engram Engine (`engram_uring_sm121.c`):**
   - `DeepSeek-V4.1-Flash-1214` queries Engram at `layers.1` (`384,006,168` rows) and `layers.14` (`384,016,682` rows), `8` heads × `256` dim (`FP8 E4M3` + `1×32 UE8M0` scale).
   - Shard each table across `TP=2` by hidden/head projection slice (`~94.56 GiB` per rank on internal NVMe, `4 KiB`-aligned blocks).
   - **Zero-Wait Pipeline:** Because token IDs (`2/3/4`-grams) are already known **before Layer 0**, `engram_nvme_layer.py` computes all N-gram hashes at model ingress, checks a **`1.0 GiB` pinned LRU/LFU hot-row cache**, and submits all missing 4 KiB reads to a **512-entry C11 `liburing` / raw `io_uring` `O_DIRECT` queue** immediately:
     - Layer-1 reads overlap Layer-0 attention + MoE (`~0.6 ms` compute window).
     - Layer-14 reads overlap Layers `0..13` (`~8.5 ms` compute window -> `100%` hidden!).
     - Prefill chunks (`8K–16K` tokens) deduplicate unique N-gram row IDs, sort offsets monotonically for NVMe queue coalescing, and issue batched `io_uring` reads.
     - Include an active-inference **NVMe APST power-state keepalive** and release post-mapped mHC Engram temporaries immediately (`-1.1 GiB/rank` peak prefill RAM).

3. **Organ 3 & 4 — Clean-Room Mixed-Tier `sm_121a` MoE Kernels (`moe_hybrid_sm121.cu` & `moe_prefill_sm121.cu`):**
   - **Per-Expert Tier Dispatch (`uint8_t tier_id[num_layers][384]`):**
     - `TIER_NVFP4 = 0` (`E2M1` + `1×16 E4M3` scale + `FP32` global scale, bit-exact transcode of upstream `MXFP4`)
     - `TIER_MUL1_3B = 1` (`EXL3` `K=3` `MUL1` trellis `int16` + `suh/svh` `fp16` Hadamard scales)
     - `TIER_MUL1_2B = 2` (`EXL3` `K=2` `MUL1` trellis `int16` + `suh/svh` `fp16` Hadamard scales)
   - **Skinny Decode & Speculative Verify (`M = 1..24`, covering `c=1` `1+5=6` up to `c=4` `4×6=24`):**
     - **Never quantize live activations (`W4A16 / W3A16 / W2A16` only!).** Apply fast register Walsh-Hadamard transform (`suh`) to `BF16` input activations once per token-layer, dispatch grouped expert CTAs that unpack `NVFP4` or `MUL1` weights directly in registers against `BF16` activations, apply `SwiGLU` with `swiglu_limit = 10.0` clamp, and apply output Hadamard (`svh`) + router weight scaling.
     - Must pass **`cuobjdump -sass` (`0` local/stack register spills)** and beat separate per-tier kernel launches in a **64 MiB L2-flush CUDA-Graph microbenchmark**.
   - **High-Throughput Prefill (`M >= 256`):**
     - When an expert receives many routed tokens during prefill, trellis bit-unpacking inside every inner MMA tile wastes ALU (`vllm-exl3`'s `811 tok/s` bottleneck).
     - Use a **Persistent Slab Decode-Once + `sm_121a` Block-Scaled `FP8 / INT8` TensorCore (`mma.sync`)** pipeline: unpack each active expert's `128`-wide K-slab once into shared memory / register staging and drive native `sm_121a` TensorCore MMAs across all routed tokens for that expert (`Z3`-verified XOR shared-memory swizzle, `0` bank conflicts).

4. **Organ 5 & 6 — `SM121` CSA2, `1214` DSML Grounding, `DSpark` Dynamic-K, & Dual-Rail CX7:**
   - **SM121 CSA2 & Indexer Fixes:** Omit `indexer_kv_dtype: "mxfp4"` (SM100-only); fix SM121 64-token SWA/indexer block-size negotiation; cap/chunk sparse indexer decode logits buffer (`<= 512 MiB`); trim CED prefill SWA replay on non-final chunks (`128 -> 1` placeholder row).
   - **Authoritative `1214` Encoding & Parallel DSML Tool Parser:** Verify `1214` grounding-token rule in `deepseek_v41` tokenizer/encoder, finite JSON `NaN` guard (`#59585`), drifted DSML opener tolerance (`#61142`), strict DSML token-boundary gating (so literal `<parameter name=` in code/markdown never misfires as a tool call), and `thinking=false` precedence over `reasoning_effort`.
   - **SM121 `DSpark` Dynamic-K Gearbox:** Enable CUDA-graphed `DSpark` verification on `sm_121a` with concurrency-aware draft depth (`c=1: k=5`, `c=2: k=4`, `c=3..4: k=3`, `c>=8: k=2`) + sparse Markov top-k (`1024`) while keeping `DSpark` weights in 100% lossless upstream `MXFP4/MXFP8` and `DSpark` KV in `BF16`.
   - **Dual-Rail CX7 (`asus ↔ msi`):** Enforce `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1`, `NCCL_IB_GID_INDEX=3`, `CUDA_DEVICE_MAX_CONNECTIONS=32`, `--cpuset-cpus="5-9,15-19"`, and benchmark optional block-scaled 8-bit prefill `all_reduce` (`cx7_prefill_ar_sm121.cu`) against dual-rail NCCL `BF16` `all_reduce` at `8K–64K` chunk sizes.

---

## 4. Phased Execution Milestones & Verification Gates (`M0` → `M7`)

> **Mandatory Workflow Rule:** Neon executes **one Milestone at a time**, writes `dsv41-surgical-v3/reports/M<N>_<slug>_report.md` (using `reports/REPORT_TEMPLATE.md`) + raw JSON receipts in `reports/receipts/`, and **pauses for Jeff + Carbon review** before advancing to `M<N+1>` or touching `asus`.

### Milestone `M0` — Foundry Preparation, Link/NVMe Receipts & Upstream `vLLM 0.35+` Audit *(Neon's First Task)*
- **Where:** Read-only probes on `asus` + active prep on `msi` (`asus` `qwen4-35b-fp8.service` stays **100% untouched & running**).
- **Tasks:**
  1. Clear stale `1.2 GiB` zram swap on `msi` (verify `SwapUsed == 0B` on both hosts) and record `1,989 MHz` clock lock & thermal baseline.
  2. Run **Dual-Rail CX7 RDMA & NCCL Link Floor** between `asus` (`10.1.1.10`, `10.1.2.10`) and `msi` (`10.1.1.11`, `10.1.2.11`): `ib_write_lat` & `ib_write_bw` (`4 KB`, `32 KB`, `16 MB`) on single HCA vs. dual HCA (`rocep1s0f1 + roceP2p1s0f1`) — note `ib_write_*` uses host RAM / RDMA verbs and `<100 MiB`, so it will **not** disturb `qwen4` on `asus` (do **not** allocate multi-GB GPU buffers on `asus` while `qwen4` is live!).
  3. Run **Internal NVMe `O_DIRECT` + `io_uring` Random 4 KiB & Sequential Read Benchmark (`fio`)** on `/home/jeff` on `msi` (and a light `4 GiB` read-only file test on `asus`) at queue depths `QD=1, 32, 128, 512` to measure exact Engram IOPS & latency floor.
  4. Pull and inspect `vllm/vllm-openai:v0.35.0` (`arm64`) and `vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`arm64`) **on `msi`**: record exact `vllm.__version__`, `torch.__version__`, `nvcc --version` (`sm_121a` support), `flashinfer.__version__`, and diff `vllm/models/deepseek_v41/` + `vllm/tokenizers/deepseek_v41*` + `vllm/v1/worker/gpu/spec_decode/dspark/` to list every exact upstream bug/PR already merged vs. still needed in `patches/`.
  5. Download **only metadata files** (`config.json`, `model.safetensors.index.json`, `encoding/`, and safetensors 8-byte/JSON headers via HTTP `Range` requests — zero multi-hundred-GB download yet!) for `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`1589ebaad349`), `LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4`, and `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`. Verify every tensor name, shape, dtype, `TP=2` shardability, and byte sum with a Python verification script (`tests/test_m0_manifest_ledger.py`).
  6. Initialize `dsv41-surgical-v3/NOTICE` and confirm zero `AGPL` dependencies.
- **Exit Gate (`M0_prep_report.md`):** Dual-rail CX7 `>= 190 Gb/s` verified; `msi` NVMe random 4K `io_uring` IOPS & sequential GB/s recorded; exact base Docker digest chosen; 100% tensor-level Stage-A & Stage-B byte ledger verified by `pytest`.

### Milestone `M1` — Stage-A Lossless-Spine `TP=2` Pre-Sharded Splice, Engram Packing & `O_DIRECT` Loader (`msi` Only)
- **Tasks:**
  1. On `msi` (`2.8 TiB` free NVMe), download official `1214` lossless shards (`01, 02, 43, 44, 45, 46, 47, 48` + `encoding/`) and `diffbot` `1214` shards (`03..42`), verifying all SHA-256 / LFS digests.
  2. Write & `Z3`-verify `splice/build_stage_a_tp2.py` and `splice/pack_engram_tp2.py`: produce `4096-byte`-aligned **Rank-0 (`103.84 GiB` weights + `94.56 GiB` FP8 Engram)** and **Rank-1 (`103.84 GiB` weights + `94.56 GiB` FP8 Engram)** directories on `msi`.
  3. Write `hooks/dsv41_odirect_loader.py` (`512B`-aligned `O_DIRECT` safetensors loader) and benchmark loading Rank-1's `103.84 GiB` on `msi`: target **`<= 25s` load time** and **`0.0 MiB` Linux page-cache growth** (`/proc/meminfo` `Cached` delta `<= 64 MiB`).
- **Exit Gate (`M1_splice_report.md`):** Bit-exact reconstruction unit tests pass on sampled tensors from all 48 logical shards; `O_DIRECT` load receipt proves `0` page-cache shadow on `msi`.

### Milestone `M2` — `io_uring` Async NVMe Engram Streamer (`msi` Only)
- **Tasks:**
  1. Implement `kernels/engram_uring_sm121.c` + `vllm_ext/engram_nvme_layer.py` (512-entry `io_uring` `O_DIRECT`, Layer-0 early `2/3/4`-gram hashing matching DeepSeek's `inference/engram.py` bit-for-bit, `1.0 GiB` pinned hot-row cache, monotonic offset sorting for prefill batches, NVMe APST keepalive).
  2. Prove alignment, bounds, and hash equivalence in `tests/test_engram_uring.py` + `Z3` index proof.
  3. Benchmark simulated decode (`M=1..24` overlapping a `0.6 ms` / `8.5 ms` dummy GPU kernel) and `8K/32K` prefill N-gram bursts on `msi` internal NVMe.
- **Exit Gate (`M2_engram_report.md`):** `max_abs_diff == 0.0` against official `inference/engram.py` on real `1214` Rank-1 shard slices; exposed GPU wait **`<= 0.10%`** of simulated decode step time.

### Milestone `M3` — Clean-Room `sm_121a` Hybrid MoE Decode (`W4A16 + W3A16 + W2A16`) & TensorCore Prefill Kernels (`msi` Only)
- **Tasks:**
  1. Write clean-room `vllm_ext/surgical_moe_quant.py` (`Apache-2.0`, zero `vllm-exl3` code) supporting per-expert tier table `[TIER_NVFP4, TIER_MUL1_3B, TIER_MUL1_2B]`.
  2. Implement `kernels/moe_hybrid_sm121.cu` (`M = 1..24`, `top_k = 1..12` dynamic—never hardcode `top_k=6`, remembering V2.31 `Trap #6`!) and `kernels/moe_prefill_sm121.cu` (`M >= 256` persistent decode-once + `sm_121a` block-scaled `FP8/INT8` TensorCore MMA with `Z3`-proved SMEM swizzle).
  3. Audit with `cuobjdump -sass` (**`0` register spills**), `compute-sanitizer --tool memcheck/racecheck/synccheck` (**`0` errors**), numerical fidelity vs. FP32 reference (`cos >= 0.9999` on `NVFP4` & `MUL1` dequant-GEMM), and **64 MiB L2-flush CUDA-Graph microbenchmarks** across `M = 1, 4, 6, 12, 16, 20, 24, 256, 2048, 8192` at `TP=2` slice dimensions (`K=5120, N=1152` and `K=1152, N=5120`).
  4. Boot a **2-layer mini `DeepseekV41ForCausalLM` smoke model** inside our `Dockerfile` on `msi` (`TP=1`) with CUDA Graphs + `DSpark` to catch every vLLM V2 runner / FlashInfer SM121 integration issue before touching `asus`!
- **Exit Gate (`M3_kernels_report.md`):** `0` spills, `0` sanitizer errors, cold-L2 latency table beats Phase-0 budget (`40`-layer MoE decode floor `<= 12 ms` @ `M=1`, `<= 22 ms` @ `M=6`), and 2-layer mini-model passes greedy & CUDA-graph replay parity on `msi`.

### Milestone `M4` — `2× Spark` `TP=2` Stage-A Bring-Up, `DSpark` Gearbox & `R1` Quality Gate (`asus + msi`)
- **Tasks:**
  1. Stream Rank-0 Stage-A bundle (`~198.4 GiB`) from `msi` (`10.1.1.11`) to `asus` (`10.1.1.10`) over CX7 (`~10–15s`), verifying `asus` free NVMe stays **`>= 500 GiB`**.
  2. Back up `asus` systemd state; cleanly stop `qwen4-35b-fp8.service` during the scheduled test window; launch `Surgical V3-DSV41 (Stage A)` across `asus` (Rank 0) + `msi` (Rank 1) with `--cpuset-cpus="5-9,15-19"`, `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1`, `CUDA_DEVICE_MAX_CONNECTIONS=32`, `EXPERT_TOPP=1.0`, `1M` context, and `DSpark` Dynamic-K.
  3. Run **`spark-bench`** (`single`, `multi c=4`, `64K/128K/256K` ladder, `3/3` greedy `SHA-256` parity, multimodal ViT OCR check), **`R1` `kl_probe.py`**, and the **24-task coding/math/CN/parallel-DSML battery** (with live container-log watchdog verifying `0` fallbacks and `0.0 MiB` swap).
- **Exit Gate (`M4_stage_a_tp2_report.md`):** `100%` parallel DSML tool JSON validity, `0.0 MiB` swap on both nodes (`MemAvailable >= 10.5 GiB/node`), `R1` agentic `KL <= 0.0075` nats, `c=1 >= 50 tok/s`, prefill `>= 2,200 tok/s`.

### Milestone `M5` — Balanced 5-Domain Routing Capture & Stage-B Water-Fill Hybrid (`NVFP4 + 3b + 2b`) Upgrade
- **Tasks:**
  1. Enable zero-overhead CUDA-graph routing counter hook (`hooks/dsv41_site_hooks.py`) on Stage A and record exact per-layer `[40, 384]` expert hit frequencies + router-weight mass across a **balanced 5-domain suite** (`1M+` tokens total: `local-AI` 4-track agentic SWE/ETL/HTML/Forensics, bilingual EN/中文 prose, research math, parallel DSML tool trajectories, and `64K–256K` long-context). *(Prevents single-domain overfitting!)*
  2. Solve constrained water-fill (`splice/profile_expert_routing.py`): promote top `~48–64` universal hot experts/layer to **bit-exact lossless `NVFP4` (`4.5b` transcode of upstream `1214` `MXFP4`)**, keep `~192–208` warm experts at `diffbot` `3.0b MUL1`, and quantize the coldest `~112–128` tail experts (`<4%` hit share across **every** domain, with `0` domain exceeding `6%` cold-hit cap!) to LDLQ+Viterbi `2.0b MUL1`.
  3. Assemble Rank-0 & Rank-1 Stage-B packs on `msi` (`~99.4 GiB/rank`), sync Rank-0 delta to `asus`, and run head-to-head **Stage-A vs. Stage-B** `R1` KL + `spark-bench` + 24-task battery A/B!
- **Exit Gate (`M5_stage_b_waterfill_report.md`):** Stage B **must simultaneously beat Stage A on `R1` forward KL (`<= 0.0055` nats, `>50%` lossless `NVFP4` expert hit rate)** AND **increase free `MemAvailable` by `>= +3.5 GiB/Spark`** with equal or faster end-to-end wall-clock completion. (If any domain regresses, adjust tier counts or retain Stage A—silicon receipts rule!)

### Milestone `M6` — CX7 Prefill All-Reduce Surgery & Runtime `top_k` (`k = 6 → 7 / 8`) Intelligence Sweep
- **Tasks:**
  1. Benchmark `kernels/cx7_prefill_ar_sm121.cu` (bit-identical block-scaled 8-bit prefill `all_reduce` for `M >= 256`) vs. dual-rail NCCL `BF16` on `8K–256K` TTFT.
  2. Run a controlled 3-way A/B sweep on `num_experts_per_tok`: **`k=6` (stock)** vs. **`k=7` (`+16.7%` plain)** vs. **`k=8` (`+33.3%` plain)** (measuring 24-task + hard coding/math accuracy, `<think>` token compression, DSpark acceptance rate, and stopwatch wall time).
- **Exit Gate (`M6_cx7_topk_report.md`):** Promote only levers that strictly improve `(accuracy, wall-clock time)` without breaking greedy determinism or DSpark acceptance.

### Milestone `M7` — Poteto Diet, Carbon Adversarial Audit, `Z3` Proofs & Multi-Hour `c=4` `v0.5` Agentic Soak
- **Tasks:**
  1. **Poteto Diet:** Strip rejected branches/dead wrappers; expose surviving knobs cleanly in `scripts/launch_tp2.sh`.
  2. **Carbon Adversarial Audit:** Grep all `.cu`/`.c`/`.py` for hardcoded `tp=1`, `top_k=6`, `MAX_M=1`, or silent `try/except` Triton/TCP fallbacks; verify `0` warnings/fallbacks in live logs on both `asus` and `msi`.
  3. **Formal `Z3` Suite (`tests/test_z3_invariants.py`):** Prove `TP=2` shard alignment (`4096B`), `io_uring` Engram offset bounds, SMEM XOR swizzle bank-conflict freedom, `NVFP4` (`MXFP4 -> E4M3 × FP32`) bit-exactness, and `Dynamic-K` batch bounds (`M <= 24`).
  4. **Full `v0.5` `c=4` Autonomous Agentic Soak (`scripts/run_agentic_soak.py` / `G_ralph_hybrid_fast` & `H_poteto_mode`):** Multi-hour `c=4` run across `asus + msi` with continuous SSH telemetry on **both** nodes (`Swap == 0.0 MiB`, `MemAvailable` flat, `100.0%` DSML tool JSON validity) + dual-node `systemd` units & 1-command switch script between `Qwen4-Surgical-V2.31` (1× Spark) and `DSV41-Surgical-V3-Golden` (2× Spark).
- **Exit Gate (`M7_golden_certification_report.md`):** Certified **`Surgical V3-DSV41 Golden`** release.

---

## 5. Carbon ↔ Neon Collaboration Protocol

1. **Kickoff Prompt for Neon High (`M0`):**
   > *"Read `dsv41-surgical-v3/MASTER_PLAN.md` and `docs/dgx-spark-custom-engine-workflow.md`. Execute **Milestone `M0` ONLY** (`asus` `qwen4-35b-fp8.service` must remain live and undisturbed; run heavy container/disk checks on `msi`). Save all raw scripts in `dsv41-surgical-v3/scripts/` & `tests/`, raw telemetry JSON/logs in `dsv41-surgical-v3/reports/receipts/m0/`, and write `dsv41-surgical-v3/reports/M0_prep_report.md` following `reports/REPORT_TEMPLATE.md`. Stop after `M0` for Carbon review."*
2. **Adversarial Review Loop:**
   - After Neon writes `reports/M<N>_*_report.md`, Jeff pings Carbon in this planning/review session.
   - Carbon audits Neon's code, Z3 tests, and raw receipts in `dsv41-surgical-v3/`, flags any silent fallback, unified-RAM leak, license hazard, or measurement noise, and issues the explicit **`APPROVED FOR M<N+1>`** (or surgical fix list) right inside the report / plan tracker.
