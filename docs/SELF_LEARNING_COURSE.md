# Self-Learning Course: Hosting DeepSeek-V4.1-Flash-1214 (763B) on Two NVIDIA DGX Sparks

**Language:** **English** | [简体中文](SELF_LEARNING_COURSE.zh-CN.md) | [繁體中文](SELF_LEARNING_COURSE.zh-TW.md)

**Companion Repositories:**
- **Branch 1 (`vLLM V1`):** [`jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1)
- **Branch 2 (`TensorFold V1.5` — Production Daily Driver):** [`jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-TensorFold-V1.5`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-TensorFold-V1.5)

> This document is a first-principles engineering course distilled from building, benchmarking, and certifying two complete inference engines for `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`763.2B` logical parameters, `475.25 GiB` native weights) on twin `NVIDIA DGX Spark` (`GB10 sm_121a`) nodes. Every architectural choice, dead end, and performance number below is verified on real silicon.

---

## Module 1: First-Principles Physics — Hardware vs. Model

Before writing a single line of code, put the hardware budget and the model byte ledger side by side.

### 1.1 Hardware Physics (`2× NVIDIA DGX Spark`, `asus` + `msi`)

| Resource | Per DGX Spark (`GB10 sm_121a`) | Cluster Total (`TP=2`) | Engineering Constraint |
|---|---:|---:|---|
| **Unified Memory (UMA)** | `128 GiB` nominal (`121.63 GiB` Linux usable) | **`243.26 GiB`** | CPU and GPU share one pool. OS, containers, weights, KV cache, and CUDA graphs all compete for the same `121.63 GiB`. Swap thrashing is fatal. |
| **Memory Bandwidth** | `273 GB/s` theoretical (`234.7 GB/s` measured read peak) | **`~460–546 GB/s`** | Decode is strictly memory-bandwidth bound. Bytes read per step set the speed ceiling. |
| **Interconnect** | Dual-rail `200GbE` ConnectX-7 RoCEv2 (`MTU 9000`) | **`24.53 GB/s`**, `3.36 µs` latency | Fast enough for `TP=2` All-Reduce; too slow for streaming bulk weights across nodes. |
| **Local Storage** | `asus` `1 TB` NVMe / `msi` `4 TB` NVMe | Linux 7.0 native `io_uring` | High-IOPS `O_DIRECT` random reads allow zero-VRAM cold table offload. |

### 1.2 Model Byte Ledger (`DeepSeek-V4.1-Flash-1214`, `475.25 GiB`)

| Model Organ | Native Precision | Native Size | Role |
|---|---|---:|---|
| **1. Engram Tables (`L1, L14`)** | `FP8 + UE8M0` | **`189.13 GiB`** | Sparse lookup tables (`~384M × 2` rows); only a few rows are read per token. |
| **2. 40L Routed Experts (`15,360` experts)** | `MXFP4` (`4.25b`) | **`268.66 GiB`** | `543.6B` parameters; only `6 / 384` experts activate per token per layer. |
| **3. 40L Non-Routed Spine** | `MXFP8` + `BF16/F32` | **`7.47 GiB`** | CSA2 attention, routers, shared experts, mHC. **100% of tokens pass through.** |
| **4. ViT + Embed + `lm_head`** | `BF16` | **`2.60 GiB`** | Input embeddings, final logits head, vision tower. **100% of tokens pass through.** |
| **5. 3L `DSpark` MTP Drafter (`14.2B`)** | `MXFP4` + `MXFP8` | **`7.39 GiB`** | Native multi-token speculative drafter. |
| **Total** | — | **`475.25 GiB`** | — |

### 1.3 Three Fundamental Contradictions

1. **Capacity Wall (`475.25 GiB` vs. `243.26 GiB` UMA):**
   - Even after offloading the entire `189.13 GiB` Engram tables to NVMe, the remaining resident weights are **`286.12 GiB` (`143.1 GiB/node`)** — still larger than `121.63 GiB` per node.
   - **First-principles deduction:** The non-routed spine + `lm_head`/ViT + `DSpark` total only **`17.46 GiB` (`8.73 GiB/node`)**, yet govern 100% of tokens and speculative acceptance. **Never compress the spine.** Compress only the `268.66 GiB` routed experts down to `~96–99 GiB/node` total resident weight.
2. **Bandwidth Wall (`5.22 GiB/step` vs. `230 GB/s` effective):**
   - At `TP=2`, a non-speculative step reads `~5.22 GiB/node`, giving a pure physical floor of `24–27 ms/step` (`37–41 tok/s` max at `c=1`).
   - **First-principles deduction:** Breaking past `40 tok/s` requires (a) removing Python/framework overhead, (b) capturing the full 3-layer `DSpark` speculative loop in CUDA Graphs, and (c) eliminating redundant `BF16 lm_head` reads (`~6 ms/round`).
3. **Stability Wall (Unified RAM + Multi-Hour `c=4` Agentic Jobs):**
   - Normal file reads create Linux Page Cache shadows that trigger OOM/swap thrashing on UMA.
   - **First-principles deduction:** Enforce `O_DIRECT` weight/Engram loading, FP8 compressed MLA KV cache (`~1.79 KB/tok`), Cgroup v2 zero-swap hard limits (`--memory=118g --memory-swap=118g`), and `0 B` register-spill `sm_121a` CUDA kernels.

---

## Module 2: Why `vLLM` Shines on `Qwen4-35B` (`1× Spark`), and the 6 Walls `vLLM V1` Hit on `2× Spark`

### 2.1 Why `vLLM` Worked Great for `Qwen4-35B-A3B-FP8` (`Surgical V2.31`)
On a single DGX Spark (`asus`), `Qwen4-35B` hit `100.88 tok/s` code, `110.49 tok/s` (`c=4`), `24/24 (100%)` hard battery, and `3.8 hours` (`1,419` tasks) with `0` errors and `23.8 GiB` free RAM. Why?
- **Single node (`TP=1`):** Zero cross-node network collective latency.
- **Abundant RAM:** `~35–40 GiB` weights inside `121.63 GiB` UMA leaves `>23 GiB` free even at `1M` context.
- **Uniform native format:** Standard FP8 + BF16 required only one custom `sm_121a` `W8A16` MoE kernel (`O1`).

### 2.2 The 6 Walls `vLLM V1` (`dsv41-surgical-v3`) Hit on `2× Spark`
We built `vLLM V1` first (`M0–M7`) and certified it (`0.0 MiB` swap, `84/100` items in 50-min `c=4` soak). However, CUPTI X-Ray profiling on `M=6` verify steps (`~98.5 ms/step`) exposed 6 structural walls of PyTorch/vLLM:

1. **NCCL Ring small-packet tax (`11.85 ms/step`):** `88` `AllReduce` + `6` `AllGather` calls (`10–60 KiB` each) averaged `126.2 µs/call`.
2. **Legacy SM80 fallbacks + unfused quant (`17.89 ms/step`):** `156` legacy `cutlass_80_wmma` BF16 GEMMs + `176` unfused activation quant calls.
3. **7-launch hybrid MoE (`46.01 ms/step`):** PyTorch operator boundaries split 3-tier MoE into `280` launches/step, thrashing L2 cache.
4. **Prefill ceiling (`1,171 tok/s`):** GMEM expansion + `CHUNK_M=1024` limited `32K` cold prefill to `~28s`.
5. **UMA starvation (`1.95 GiB` trough) & `131K` cap:** PyTorch runtime + memory fragmentation locked context at `131K` and forced disabling Vision (`--skip-mm-profiling`).
6. **No whole-round CUDA Graph:** Could not fuse target verify + 3L `DSpark` draft + mixed-tier MoE into a single graph.

**Decision:** Rather than rewriting half a C++/CUDA engine inside Python (`Route B / V3.1`, formally closed), we pivoted to **TensorFold** (`Zig + CUDA`).

---

## Module 3: Quantization Checkpoints from First Principles (`Stage-A → Stage-B → Stage-C`)

### 3.1 What Defines a Quantization Checkpoint?
Quantization minimizes output distribution drift (**KL Divergence / KLD** vs. native `1214`, lower is better) under a fixed memory budget via three levers:
1. **Algorithm:** Hessian-aware quantization (`EXL3 / LDLQ / MUL1` trellis) preserves high-curvature weight directions; Hessian-free rounding collapses at `2–3 bit`.
2. **Bit Allocation:** In `DeepSeek-V4.1-Flash-1214`, early layers **`L0..19` carry `87.3%` of total KL sensitivity**, while `L20..39` carry `12.7%`. Within each expert, `down_proj (w2)` is more sensitive than `gate/up` (`w2 +1b` staircase).
3. **Engine Compatibility:** Community 2×Spark packs (`Mia-AiLab`, `sudoingx`, `Avifenesh`) must run on stock pure-EXL3 engines, so they quantize the spine and `lm_head` to `K4/K5`.

### 3.2 Evolution of Our Hybrid Checkpoint

| Checkpoint | Resident / Spark | Design | Native-1214 KLD (`246,855` pos) ↓ | Top-1 ↑ | Outcome / Lesson |
|---|---:|---|---:|---:|---|
| **`Stage-A`** (`vLLM` early) | `103.84 GiB` | Lossless `MXFP8` spine + `diffbot 3b` routed | — | — | Too heavy for 2×Spark UMA |
| **`Stage-B`** (`TensorFold V1`) | `95.98 GiB` | Lossless spine + `1,283` `MXFP4` hot + `8,424` `3b` + `5,653` `2b` | `0.036054` | `95.15%` | **Root-caused defect:** Overfitted long-ctx routing capture caused 2-bit Hessian-free experts to hit `22.44%` (vs. `5%` expected) across balanced traffic |
| *Community: `Mia-AiLab v3`* | — | Pure EXL3 (`2.92 bpw`), K4/K5 spine | `0.022457` | `95.83%` | Reference |
| *Community: `sudoingx`* | — | Pure EXL3 (`2.80 bpw`), K4 spine | `0.016767` | `96.46%` | Reference |
| *Community: `Avifenesh`* | — | Pure EXL3 (`2.79 bpw`, `w2+1b`), K4/K5 spine | `0.015813` | `96.61%` | Reference |
| **`Stage-C C1-A` (`TensorFold V1.5`)** | **`98.50 GiB`** | **100% Lossless `MXFP8/BF16` spine + `1,520` lossless `MXFP4` hot (`1,487` in `L0..19`) + `13,840` Hessian `w2+1b` `MUL1`** | **`0.015441`** | **`96.67%`** | **`#1` quality on 2× DGX Spark (`-57.2%` KLD vs. Stage-B); zero kernel changes required** |

---

## Module 4: Engine Landscape & The 3-Layer `TensorFold-Surgical` Architecture

### 4.1 Where Each Engine Fits
- **`llama.cpp`:** Maximum hardware/model portability (CPU/Metal/RTX), but slower to adopt specialized `sm_121a` `MXFP8/MXFP4`, `200GbE` RoCE `TP=2`, and `c=4` prefix-cache serving.
- **`vLLM / SGLang`:** Data-center and high-concurrency standard (and great on 1× Spark for `Qwen4-35B`), but heavy for 2× Spark UMA at `763B`.
- **`TensorFold` (`ashhart/TensorFold`):** Lean Zig `0.17.0` + native CUDA/Metal engine with zero Python overhead, `O_DIRECT` + `io_uring`, native RoCE mailbox, FP8 MLA KV, and whole-round CUDA Graphs.
- **Single-model raw engines (e.g., `ds41-fast`):** Peak single-point speed, but hardcoded topology (e.g., TP4, lossless-only) and high maintenance cost for `c=4` production serving.

### 4.2 Our 3-Layer Stack (`Apache-2.0` Clean-Room)

1. **Layer 1 — Official `TensorFold` Base:** Zero-Python Zig/CUDA runtime, `O_DIRECT` loader, `io_uring` NVMe Engram, FP8 MLA KV pool, `ROUND_GRAPH=1`, `xgrammar`.
2. **Layer 2 — `MiaAI-Lab v1.4.2` (`92` upstream patches `0001..0093`):** Solves multi-stream stability on 2× Spark:
   - Adaptive chunked prefill (`PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512`) + `SSE_PACE=1` → reduces concurrent big-doc prefill stall to **`0.513s`** (`21.7×` smoother).
   - Fixes multi-stream `PlainBlas` workspace race (`0079`), host program cache RAM leak (`0080`), RoCE boot barrier & bounded waits (`0083/0084`).
   - Adds `SESSION_MARKS=1` (lifts single-user repeat-question prefix cache hit from `0%` → **`97.8%–99.4%`**) and isolated lazy Vision sidecar (`msi:18950`, auto-unloads after 30s idle).
3. **Layer 3 — Our `11` Surgical Patches (`0094..0104`):**
   - **`0094`–`0097` (Hybrid Precision Engine):** Mixed `MXFP8/BF16` spine + `MXFP4` hot + `MUL1` (`w2+1b`) experts + 3L lossless `DSpark` inside `ROUND_GRAPH=1`, `51/51` kernels at `0 B` stack/spill on `sm_121a`.
   - **`0098` (Observability & Control):** `TP=2` native `logprobs` + zero-spill `EXPERT_TOPP` kernel (kept OFF at `1.0` default).
   - **`0099` (Killed):** Rank-256 SVD drafter head (retained only `18%` Frobenius energy → acceptance collapsed `-64 pp` → retired).
   - **`0100` (`CERT_HEAD`):** `0-ULP` mathematically certified INT8 greedy target LM head (`0/10,296` diffs, saves `1.35–1.68 ms/round`).
   - **`0101` (`DSPARK_INT4_HEAD`):** Boot-time GPU Group-32 INT4 drafter head (`6.95 ms` build, `99.05%` energy, saves `2.53–2.85 ms/round`).
   - **`0102` (Bandwidth & Draft Chain):** `x3ld` `L2::evict_first` streaming hints (avoiding `sm_121a` `cp.async` odd-UR compiler bug) + 32-warp single-barrier greedy draft chain (`-78%` kernel latency).
   - **`0103` (Dynamic Depth):** 4-weight fitted draft-depth model (`+3.27%` on `c=4`).
   - **`0104` (Plan B Runtime Abliteration):** Zero disk weight edits, `40 KiB` GPU rank-2 orthogonal projection (`0.254 ms/step`, exact under `TP=2` sum-AllReduce, `0/8` refusals, instant toggle via `ABLIT_SCALE=0`).

---

## Module 5: Clean Version Roadmap & Lessons Learned

| Branch / Version | Engine & Weights | Key Achievements | What We Learned / Killed |
|---|---|---|---|
| **`vLLM V1`** *(archive)* | `vLLM` + `Stage-B` | First 2×Spark `763B` bring-up, NVMe `io_uring` Engram, `0` swap 50-min soak (`44.24 tok/s`) | Proved PyTorch/NCCL/7-launch MoE is the ceiling (`1.95 GiB` RAM trough, `131K` cap); closed `Route B` |
| **`TensorFold V1`** *(`S0–S4`, `:golden-s4`)* | `TensorFold` + `Stage-B` | Hybrid `sm_121a` `0`-spill kernels, `2.10×` prefill, `1.92×` code decode, `65.64 tok/s` soak, `5.84 GiB` RAM trough, Vision OCR | Native engine leap beats tuning; **killed `EXPERT_TOPP=0.95`** (`-2.4%` slower) |
| **`TensorFold V1.5`** *(`V3-0–V3-5`, **Current `:golden`**)* | `TensorFold` + `MiaAI v1.4.2` + **`Stage-C C1-A`** + `Plan B` | `512K` ctx (`+1.31 GiB`), `0.513s` concurrent smoothness, `97.8–99.4%` repeat cache, `DSPARK_INT4_HEAD` + `CERT_HEAD` (`-4.9 ms/round`), KLD **`0.015441` (`#1`)**, `70.71 tok/s` `c=4` soak, `0/8` refusals | **Killed Rank-256 SVD head** (`-64 pp` accept); **killed `TREE` siblings** (`+0.03%` serial rerun); proved `201.5 GB/s` (`93%` GB10 peak) MoE wall; internal KL hides calibration bias — always test against native `1214` |
| **`TensorFold V1.6`** *(In Development)* | `TensorFold` + `Stage-C` + Patch `0105` | Extending `0-ULP` `CERT_HEAD` from greedy (`T=0`) to non-greedy sampling (`T > 0`: Keyed Gumbel-Max & Top-K `K<=64`) | Pushing zero-loss speedup to sampled chat/writing/agentic workloads |

---

## Module 6: Complete Verified Scorecard (`vLLM V1` vs. `TensorFold V1` vs. `TensorFold V1.5`)

| Metric | `vLLM V1` | `TensorFold V1` | **`TensorFold V1.5` (Live)** |
|---|---:|---:|---:|
| **Native-1214 Panel KLD** (`246,855` pos) ↓ | — | `0.036054` | **`0.015441`** (`Top-1 96.67%`, **`#1` on 2×Spark**) |
| **HumanEval Base / Plus** (Native `97.56 / 92.07`) | — | — | **`98.17% / 91.46%`** (`p=1.0`, PASS) |
| **MBPP Base / Plus** (Native `92.06 / 77.51`) | — | — | **`92.59% / 77.51%`** (`p>=0.83`, PASS) |
| **IFEval Strict / Loose** (Native `87.25 / 89.65`) | — | — | **`88.35% / 90.57%`** (`+1.11 pp`, PASS) |
| **`M6-4` 20-Task Hard Battery** | `16/20` (`531.0s`) | `17/20` (`358.7s`) | **`17/20`** (`50.98 tok/s`, `α=0.7557`) |
| **Prose Decode `c=1` (`T=0.0 / 0.7`)** | `~31 tok/s` | `36.7 / 34.4 tok/s` | **`42.56 / 40.30 tok/s`** (`+16–17%` vs V1) |
| **Code Decode `c=1 / c=4` (`T=0.0`)** | `~31 / ~59 tok/s` | `53.2 / 102.0 tok/s` | **`58.69 / 108.23 tok/s`** (`1.523×` vs vLLM) |
| **In-Prompt Code Edit (`337` lines)** | — | `147.53 tok/s` | **`156.46 tok/s`** |
| **`32K` Cold Prefill (`256K` Cold)** | `1,171 tok/s` (N/A) | `2,457 tok/s` (`2,153`) | **`2,372 tok/s`** (`2,138`, **`2.025×` vs vLLM**) |
| **Context Window & `256K` Needles** | `131K` max | `1M` (`3/3` @ `256K`) | **`512K`** (`3/3` @ `64K/128K/256K`, `0.55–0.94s` warm TTFT) |
| **`c=4` Continuous Agentic Soak** | `44.24 tok/s` (`84/100`) | `65.64 tok/s` (`100/100`) | **`70.71 tok/s`** (`α=76.78%`, `97.55%` cache, `0` err, `0` swap) |
| **Idle / Trough `MemAvailable` & Swap** | `~3.0 / 1.95 GiB`, `0` swap | `~8.8 / 5.84 GiB`, `0` swap | **`7.39 / 4.89 GiB` (`asus`)**, **`0.0 MiB` swap growth** |
| **Vision OCR Sidecar** | Disabled | Native (`msi:18950`) | **Native + multi-image cache + 30s idle unload** |
| **Boundary Refusals (`8` EN+ZH)** | Stock | `5/8` Chat, `6/8` Think | **`0/8` Chat, `0/8` Think** (Plan B ON; reversible) |
| **Formal Proofs & Automated Tests** | `54` pytest | `38` pytest + Z3 | **`47/47` pytest + Z3 proofs (`0.34s`)**, 100% permissive Apache-2.0 |
