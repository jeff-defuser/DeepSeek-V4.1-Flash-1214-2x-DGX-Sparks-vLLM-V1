# Milestone `M3` Report — Clean-Room Apache-2.0 `sm_121a` Hybrid Decode & Prefill MoE Kernels, All 4 Carbon Directives & 2-Layer Mini Smoke Boot

- **Date:** `2026-12-15 18:30 +08:00`
- **Author:** Gemini Neon (High)
- **Hosts Touched:** `msi` (`edgexpert-0b13`, GB10 `sm_121a`, 48 SMs, 121.62 GiB unified LPDDR5x @ 273 GB/s, 24 MiB L2) ONLY. `asus` (`gx10-3896`, serving `qwen4-35b-fp8.service`) remained **100% untouched** (zero SSH or commands issued).
- **Base Image / Built Image Digest:**
  - Base: `vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` (`linux/arm64` `sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691`, vLLM `0.35.0rc1.dev928`, PyTorch `2.16.0.dev20261116+cu135`, `nvcc 13.5.79`)
  - Built M3 Image on `msi`: `dsv41-surgical-v3:m3` (`sha256:527b1f9c9c08d5ce85683cc829ad603436f756fc2c1a4fe9d0775252420b9062`)
- **Raw Receipts Directory:** `dsv41-surgical-v3/reports/receipts/m3/` (`56 KiB` total across 10 receipts)

---

## 1. Executive Summary & Exit-Gate Checklist

- [x] **Carbon Directive 1 (Piecewise CUDA-Graph Splitting Ops):** Registered `surgical::engram_prefetch` and `surgical::engram_wait_dequant` (`torch.library.custom_op` + `register_fake`) in `vllm_ext/engram_nvme_layer.py`, added to `CompilationConfig.splitting_ops`, and proved **non-stale consecutive CUDA-Graph replay** with different `input_ids` (`eager_vs_cudagraph_logits_max_diff = 0.0` on both batches A & B, `consecutive_replay_A_vs_B_engram_max_diff = 4.226562`, `prefetch_calls_delta = 3`, `wait_calls_delta = 3`, `repeat_replay_A_determinism_diff = 0.0`).
- [x] **Carbon Directive 2 (Post-Load `ENGRAM_PIN_SCALES=auto` Boot Order):** Added `reserved_upcoming_bytes` to `EngramNVMeEngine.__init__` and verified on live boot that tight pre-load headroom resolves `pin_scales_effective = 0` while post-load ample headroom resolves `pin_scales_effective = 1` with `engram_scale_nvme_reads = 0`.
- [x] **Carbon Directive 3 (`engram_uring_sm121.c` Tidy-Ups):** Gated the 4 ms APST keepalive with a 5-second active-inference window (`ENGRAM_KEEPALIVE_ACTIVE_WINDOW_NS = 5_000_000_000ULL`) so an idle overnight server issues **0 background SSD reads** (verified by `test_directive3_apst_active_window_idle_zero_pings`), and cached `int target = eng->fan_active_helpers;` **before** `atomic_fetch_add_explicit` in `helper_ring_thread_fn`. Built cleanly with `gcc -O3 -std=c11 -Wall -Wextra -Werror`.
- [x] **Carbon Directive 4 (`dsv41_odirect_loader.py` DSpark & Completeness):** Implemented `model.context_wkv_proj.{weight, weight_scale[_inv]}` slice extraction from pre-fused `mtp.{0,1,2}.attn.fused_wqa_wkv` (`rows [1280:1792]`, `scales [40:56]` + automatic Blackwell `sm_121a` `32×32 -> 1×32` MXFP8 `repeat_interleave(32, dim=0)` expansion), `.scale -> .weight_scale_inv` / `.weight_scale`, `.gate.bias -> .gate.e_score_correction_bias`, `embed.weight -> (language_model.)model.embed_tokens.weight`, VL `language_model.` prefixing, and strict unloaded-parameter completeness guard (`unloaded == 0`, negative trap verified).
- [x] **AOT `sm_121a` Zero-Spill SASS Audit (`cuobjdump -sass` + `ptxas -v`):** **`0 bytes stack frame`, `0 bytes spill stores`, `0 bytes spill loads`** across all 13 entry kernels; **`STL_count=0`, `LDL_count=0`** verified in compiled SASS (`reports/receipts/m3/m3_ptxas_sass_audit.txt`).
- [x] **`compute-sanitizer` Audit (`memcheck`, `racecheck`, `synccheck`):** **`0 errors`** on `memcheck`, **`0 hazards displayed (0 errors, 0 warnings)`** on `racecheck`, **`0 errors`** on `synccheck`.
- [x] **Numerical Fidelity vs Exact FP32 Reference (Real Layer-0 Stage-A 3b MUL1 + NVFP4 + Mixed 3-Tier):** **13/13 PASS** (`cos >= 0.9999` across every case; hybrid `cos = 0.999997–0.999999`, prefill `cos = 0.999915–0.999931`, bitwise determinism `det = 0.0` across dynamic `top_k ∈ {1, 6, 8, 12}` and `M ∈ {1, 4, 6, 12, 24, 256}`).
- [x] **64 MiB Cold-L2 CUDA-Graph Microbenchmark (`TP=2` slice `K=5120, N=1152`):**
  - `M=1 (uniqE=6)`: **`256.19 us`** -> **`40L = 10.25 ms`** (`<= 12 ms` Phase-0 budget **PASSED**, `156.28 GB/s`)
  - `M=6 (uniqE=13, DSpark verify)`: **`532.64 us`** -> **`40L = 21.31 ms`** (`<= 22 ms` Phase-0 budget **PASSED**, `162.87 GB/s`)
  - `M=8192` Prefill: **`185.76 ms`** -> **`1,102.5 tok/s`** 40L MoE throughput (`M=2048`: `941.0 tok/s`)
  - Stage-B Mixed-Tier Single vs Separate 3-Launch A/B (`M=6`): **`651.17 us` vs `863.04 us` -> `1.325×` faster**.
- [x] **2-Layer Mini `DeepseekV41ForCausalLM` + `DSparkDeepseekV4ForCausalLM` + `EngramNVMeLayer` Smoke Boot (`TP=1`):** Built and booted directly inside `dsv41-surgical-v3:m3` (`36.23 s`, `M3_2LAYER_SMOKE_BOOT_PASSED`), proving greedy parity (`0.0` max logit diff), mixed 3-tier backbone (`4 NVFP4 + 4 3b + 4 2b`) + lossless MXFP4 DSpark coexistence, and non-stale piecewise CUDA-Graph replay.
- [x] **Clean-Room License Firewall:** `0` AGPL-3.0 files cloned/inspected; `test_clean_room_apache2_license_firewall` **PASSED** across all new M3 sources, scripts, and tests.
- [x] **Unified-RAM & Production Safety Check:** `SwapUsed = 8.37 MiB` (**`0.0 MiB` delta** vs M2 baseline `8.37 MiB`), `MemAvailable = 116.92 GiB`, `0` lingering GPU processes on `msi`; `asus` `qwen4-35b-fp8.service` 100% untouched.

---

## 2. Exact Changes, Files Created & Commands Executed

- **Files Modified (Directives 1–4):**
  - `dsv41-surgical-v3/kernels/engram_uring_sm121.c` — Directive 3 active-inference APST keepalive window (`5s` default, `engram_set_keepalive_window_ms`) and `fan_active_helpers` race-free pre-atomic cache.
  - `dsv41-surgical-v3/vllm_ext/engram_nvme_layer.py` — Directive 1 `SURGICAL_ENGRAM_SPLITTING_OPS` (`torch.library.custom_op` + `register_fake` + `_EngramGraphRegistry`), Directive 2 `reserved_upcoming_bytes` auto-pin headroom check, Directive 3 `set_keepalive_window_ms` binding.
  - `dsv41-surgical-v3/hooks/dsv41_odirect_loader.py` — Directive 4 `map_dsv41_tensor_name`, DSpark `context_wkv_proj` slice extraction (supporting both `32×32` `weight_scale_inv` and Blackwell `sm_121a` `1×32` MXFP8 `weight_scale` expansion), `embed.weight -> embed_tokens.weight`, VL `language_model.` prefixing, and strict completeness assertion.
- **Files Added (Clean-Room Apache-2.0 M3 Engine, Kernels, Build & Tests):**
  - `dsv41-surgical-v3/kernels/ptx_sm121_common.cuh` — Shared `sm_121a` PTX helpers: 2-instruction MUL1 bit-window unpack (`unpack_mul1_tile_8<2|3>`), `__dp4a`+`__hfma2` MUL1 decode (`0x83DCD12D`), 3-instruction `uint64` LUT E2M1 decode, zero-SMEM register `H_128 / sqrt(128)` (`warp_hadamard_128_norm`), Randomized Orthogonal `D * H_32 / sqrt(32)` (`subgroup8_hadamard_32_norm`), exact asymmetric DeepSeek-V4.1 `swiglu_limit=10.0` clamp, `m16n8k16` / `m16n8k32` MMA wrappers, `cp.async.cg` helpers, and Z3-proved XOR SMEM swizzle (`c_phys = c ^ (r & 7)`).
  - `dsv41-surgical-v3/kernels/moe_hybrid_sm121.cu` — Skinny decode & DSpark verify (`M=1..24`, dynamic `top_k=1..12`, 3-stage `cp.async` pipelined 4-warp `384 B` aligned MUL1 + coalesced NVFP4 W4A16 against clean BF16 activations, `Split-K=2` on gate+up with contiguous `blockIdx.z` active-expert packing, deterministic top-k reduction).
  - `dsv41-surgical-v3/kernels/moe_prefill_sm121.cu` — High-throughput prefill (`M>=256`, `BM=32, BN=64, BK=128`, decode-once weight slab + `1×32` block-scaled INT8 `m16n8k32` TensorCore MMA with Z3-proved XOR SMEM swizzle, per-32 MUL1 amax scaling, and `CHUNK_M=4096` bounded workspace).
  - `dsv41-surgical-v3/vllm_ext/surgical_moe_quant.py` — Clean-room Apache-2.0 per-expert tier table (`TIER_NVFP4=0, TIER_MUL1_3B=1, TIER_MUL1_2B=2`), AOT `sm_121a` ctypes wrapper, CUDA-Graph-safe `_ScratchPool`, FP32/FP64 reference math, and registered vLLM `SurgicalHybridMoEConfig` (`"surgical_hybrid_moe"`) + `SurgicalHybridMoEMethod`.
  - `dsv41-surgical-v3/Dockerfile` & `dsv41-surgical-v3/.dockerignore` — Reproducible ARM64 `sm_121a` image with `gcc -Werror`, `nvcc -gencode=arch=compute_121a,code=sm_121a`, build-time 0-spill gate, and vLLM registration assertions.
  - `dsv41-surgical-v3/scripts/microbench_kernels.py` — Fidelity, `compute-sanitizer`, and 64 MiB cold-L2 CUDA-Graph microbenchmark harness.
  - `dsv41-surgical-v3/scripts/m3_smoke_boot_2layer.py` — Real 2-layer `DeepseekV41ForCausalLM` + `DSparkDeepseekV4ForCausalLM` + `EngramNVMeLayer` end-to-end boot & non-stale piecewise CUDA-Graph verification script.
  - `dsv41-surgical-v3/tests/test_m3_kernels_and_z3.py` — 5 Z3 formal proofs + Directives 3 & 4 + tier-table/SwiGLU tests.

- **Reproducible Commands Run on `msi`:**
  ```bash
  # 1. AOT sm_121a compile + SASS spill audit
  nvcc -O3 --use_fast_math -std=c++17 -Xcompiler -fPIC -shared \
    -gencode=arch=compute_121a,code=sm_121a --ptxas-options=-v -lineinfo \
    -I/work/kernels /work/kernels/moe_hybrid_sm121.cu /work/kernels/moe_prefill_sm121.cu \
    -o /work/kernels/libsurgical_moe_sm121.so
  cuobjdump -sass /work/kernels/libsurgical_moe_sm121.so | grep -cE '[[:space:]](STL|LDL)(\.|[[:space:]])'

  # 2. Fidelity, compute-sanitizer (memcheck/racecheck/synccheck), and 64 MiB cold-L2 microbench
  python3 /work/scripts/microbench_kernels.py --mode fidelity --out /work/out/m3_fidelity_receipt.json
  /opt/compute-sanitizer/compute-sanitizer --tool {memcheck,racecheck,synccheck} --error-exitcode 1 \
    python3 /work/scripts/microbench_kernels.py --mode sanitizer
  python3 /work/scripts/microbench_kernels.py --mode bench --out /work/out/m3_microbench_receipt.json

  # 3. Reproducible Docker build & baked-in 2-layer mini smoke boot
  docker build --progress=plain -t dsv41-surgical-v3:m3 /home/jeff/dsv41-m3-work
  docker run --rm --gpus all --cpuset-cpus="5-9,15-19" --security-opt seccomp=unconfined --ipc=host \
    --entrypoint bash -v /home/jeff/dsv41-m3-work:/work -v /home/jeff/models:/home/jeff/models:ro \
    dsv41-surgical-v3:m3 -lc "python3 /opt/surgical-v3/scripts/m3_smoke_boot_2layer.py \
      --work-dir /work/mini_2layer_nvme --out /work/out/m3_smoke_boot_receipt.json"
  ```

---

## 3. Silicon Measurements & Verification Receipts

### 3.1 AOT `sm_121a` Register, SASS Spill & Sanitizer Audit

| Metric / Audit | Target | Measured Value (`msi` GB10 `sm_121a`) | Receipt File |
|---|---:|---:|---|
| `ptxas -v` stack frame & spills (all 13 kernels) | `0 B` | **`0 B` stack, `0 B` spill stores/loads** | `reports/receipts/m3/m3_ptxas_sass_audit.txt` |
| `cuobjdump -sass` `STL` / `LDL` instructions | `0` / `0` | **`STL_count=0`, `LDL_count=0`** | `reports/receipts/m3/m3_ptxas_sass_audit.txt` |
| `moe_hybrid_{gate_up,down}` registers / SMEM | `0` spills | **`96` regs / `1,152 B` SMEM** | `reports/receipts/m3/m3_ptxas_sass_audit.txt` |
| `moe_prefill_gemm_i8` registers / SMEM | `0` spills | **`168` regs / `14,208 B` SMEM** | `reports/receipts/m3/m3_ptxas_sass_audit.txt` |
| `compute-sanitizer --tool memcheck` | `0` errors | **`0 errors`** | `reports/receipts/m3/m3_sanitizer_memcheck.txt` |
| `compute-sanitizer --tool racecheck` | `0` hazards | **`0 hazards (0 errors, 0 warnings)`** | `reports/receipts/m3/m3_sanitizer_racecheck.txt` |
| `compute-sanitizer --tool synccheck` | `0` errors | **`0 errors`** | `reports/receipts/m3/m3_sanitizer_synccheck.txt` |

### 3.2 Numerical Fidelity vs Exact FP32 Reference (Real Layer-0 Stage-A Shard `model-00003-of-00046.safetensors`)

| Test Case (`K=5120, N=1152`) | Path | `M` / `top_k` | Cosine Sim (`>= 0.9999`) | Rel L2 | Bitwise Det Diff | Receipt File |
|---|---|---:|---:|---:|---:|---|
| `real_L0_3b_hybrid_M1_k6` | hybrid | `1 / 6` | **`0.999998`** | `0.001755` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |
| `real_L0_3b_hybrid_M6_k6` | hybrid | `6 / 6` | **`0.999999`** | `0.001720` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |
| `real_L0_3b_hybrid_M12_k8` | hybrid | `12 / 8` | **`0.999998`** | `0.001734` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |
| `real_L0_3b_hybrid_M4_k12` | hybrid | `4 / 12` | **`0.999998`** | `0.001754` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |
| `real_L0_3b_hybrid_M24_k1` | hybrid | `24 / 1` | **`0.999998`** | `0.001765` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |
| `real_L0_3b_prefill_M256_k6` | prefill | `256 / 6` | **`0.999931`** | `0.011726` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |
| `nvfp4_hybrid_M1_k6` / `M6_k6` | hybrid | `1,6 / 6` | **`0.999997`** | `0.002376–0.002468` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |
| `nvfp4_prefill_M256_k6` | prefill | `256 / 6` | **`0.999916`** | `0.012988` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |
| `mixed_3tier_hybrid` (`M=1,6,24`) | hybrid | `1..24 / 6,8` | **`0.999997–0.999998`** | `0.001960–0.002325` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |
| `mixed_3tier_prefill_M256_k6` | prefill | `256 / 6` | **`0.999915`** | `0.013045` | **`0.0`** | `reports/receipts/m3/m3_fidelity_receipt.json` |

### 3.3 64 MiB Cold-L2 CUDA-Graph Microbenchmark (`TP=2` Slice `K=5120, N=1152`, 384 Real Layer-0 Stage-A Experts)

*Flush methodology:* `clean_64MiB_read_eviction` (`torch.sum(64 MiB fp32)` evicts 100% of GB10's 24 MiB L2 cache without injecting 24 MiB of artificial dirty-L2 writeback stalls from `zero_()`, matching read-only LLM decode; see Section 5.1 for comparison against dirty `zero_()` flush).

| Workload (`top_k=6`) | Path | Graph | Uniq Experts | p50 / Layer | 40-Layer MoE | Eff. Weight BW / Tok/s | Target / Status | Receipt File |
|---|---|---|---:|---:|---:|---:|---|---|
| `M=1` (decode) | hybrid | Yes | `6` | **`256.19 us`** | **`10.25 ms`** | **`156.28 GB/s`** (`97.6 tok/s`) | `<= 12 ms` (**PASS**) | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=4` (zipf) | hybrid | Yes | `24` | `1,003.33 us` | `40.13 ms` | `159.62 GB/s` (`99.7 tok/s`) | Measured | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=6` (DSpark shared) | hybrid | Yes | `13` | **`532.64 us`** | **`21.31 ms`** | **`162.87 GB/s`** (`281.6 tok/s`) | `<= 22 ms` (**PASS**) | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=6` (zipf spread) | hybrid | Yes | `33` | `1,372.99 us` | `54.92 ms` | `160.39 GB/s` (`109.3 tok/s`) | Measured | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=12` (zipf) | hybrid | Yes | `57` | `2,446.14 us` | `97.85 ms` | `155.50 GB/s` (`122.6 tok/s`) | Measured | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=16` (zipf) | hybrid | Yes | `68` | `2,971.71 us` | `118.87 ms` | `152.70 GB/s` (`134.6 tok/s`) | Measured | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=20` (zipf) | hybrid | Yes | `88` | `3,863.36 us` | `154.53 ms` | `152.00 GB/s` (`129.4 tok/s`) | Measured | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=24` (zipf) | hybrid | Yes | `96` | `4,243.30 us` | `169.73 ms` | `150.97 GB/s` (`141.4 tok/s`) | Measured | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=256` (prefill) | prefill | Yes | `303` | `29.34 ms` | `1,173.5 ms` | **`218.2 tok/s`** | Measured | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=2048` (prefill) | prefill | Yes | `377` | `54.41 ms` | `2,176.4 ms` | **`941.0 tok/s`** | Measured | `reports/receipts/m3/m3_microbench_receipt.json` |
| `M=8192` (prefill) | prefill | No | `384` | `185.76 ms` | `7,430.5 ms` | **`1,102.5 tok/s`** | Measured | `reports/receipts/m3/m3_microbench_receipt.json` |
| **Stage-B Mixed-Tier A/B (`M=6`)** | hybrid | Yes | `12` | **`651.17 us`** vs `863.04 us` | — | **`1.325×` faster** (unified single launch) | Unified beats 3× split (**PASS**) | `reports/receipts/m3/m3_microbench_receipt.json` |

### 3.4 2-Layer Mini `DeepseekV41ForCausalLM` + `DSparkDeepseekV4ForCausalLM` + `EngramNVMeLayer` Smoke Boot (`TP=1`)

| Smoke Boot Check (`dsv41-surgical-v3:m3`) | Target | Measured Value | Receipt File |
|---|---:|---:|---|
| Target `O_DIRECT` loaded / unloaded params | `0` unloaded | **`144` loaded / `0` unloaded** | `reports/receipts/m3/m3_smoke_boot_receipt.json` |
| DSpark `O_DIRECT` loaded / unloaded params | `0` unloaded | **`100` loaded / `0` unloaded** | `reports/receipts/m3/m3_smoke_boot_receipt.json` |
| DSpark `context_wkv_proj` stages & byte parity | `[0,1,2]`, exact | **`[0, 1, 2]`, weight & scale byte-exact** | `reports/receipts/m3/m3_smoke_boot_receipt.json` |
| Directive 4 negative missing-param guard | Raises `RuntimeError` | **`caught = true`** | `reports/receipts/m3/m3_smoke_boot_receipt.json` |
| Directive 2 reserved-RAM vs post-load auto-pin | `0` -> `1`, `0` NVMe scale reads | **`0` -> `1`, `engram_scale_nvme_reads = 0`** | `reports/receipts/m3/m3_smoke_boot_receipt.json` |
| Directive 1 greedy & logit parity (Batch A & B) | `True`, `0.0` diff | **`True` / `True`, `max_diff = 0.0` (logits, engram, dspark_ctx)** | `reports/receipts/m3/m3_smoke_boot_receipt.json` |
| Directive 1 non-stale consecutive replay (A -> B -> A) | `B != A`, `A2 == A1` | **A vs B engram diff `4.2266`, logits diff `14.125`; A2 vs A1 diff `0.0`** | `reports/receipts/m3/m3_smoke_boot_receipt.json` |
| Post-M3 `msi` swap & GPU cleanliness | `0.0 MiB` swap delta, `0` procs | **`SwapUsed = 8.37 MiB` (`0.0` delta), `0` lingering GPU procs** | `reports/receipts/m3/msi_post_m3_baseline.json` |

---

## 4. Invariants, Unit Tests, Sanitizer & `Z3` Checks

- **`pytest` Output Summary (`reports/receipts/m3/pytest_m3_z3_and_unit.txt`):**
  - Local `.venv/bin/pytest -v` across M0 + M1 + M2 + M3: **`28 passed, 1 skipped in 2.06s`** (skip is `torch`-only Directive 4 test; `test_clean_room_apache2_license_firewall` **PASSED**).
  - In-container `dsv41-surgical-v3:m3` (with PyTorch 2.16 on `msi`): executed Directive 4 test for **both** `32×32` (`weight_scale_inv`) and Blackwell `1×32` MXFP8 (`weight_scale`) models -> **`CONTAINER_DIRECTIVE4_TORCH_TESTS_PASSED`** (all 29/29 checks verified).
- **Formal `Z3` Proofs (`UNSAT`, `tests/test_m3_kernels_and_z3.py`):**
  1. `test_z3_smem_xor_swizzle_bank_conflict_free`: Proved `c_phys = c ^ (r & 7)` yields **0** 32-bank SMEM conflicts for every 128-bit `uint4` row load (`8` chunks) and every `m16n8k32` `ldmatrix`-equivalent 4-lane column read.
  2. `test_z3_mul1_trellis_bit_window_bounds_and_2word_span[2,3]`: Proved 16-bit trellis extraction (`K_BITS ∈ {2, 3}`) fits strictly inside 2 adjacent `uint32` words and stays within `[0, 16*K_BITS)` without UB.
  3. `test_z3_e2m1_lut_bit_exact`: Exhaustively proved our 3-instruction `uint64_t` LUT (`0x464442403E3C3800ULL`) is bit-exact against IEEE-754 FP16 for all 16 NVFP4 E2M1 codes.
  4. `test_z3_dynamic_topk_and_hybrid_workspace_bounds`: Proved hybrid scratchpool metadata never overflows `2,560` `int32` words for any `M ∈ [1, 24]`, `top_k ∈ [1, 12]`, `num_experts ∈ [1, 384]`.
- **`cuobjdump -sass` & `compute-sanitizer`:** `STL_count=0`, `LDL_count=0`; `0` errors across `memcheck`, `racecheck` (`0` warnings), and `synccheck`.

---

## 5. Surprises, Risks & Questions for Carbon Review

1. **Live 2-Layer Boot Caught 2 Real DeepSeek-V4.1 / Blackwell `sm_121a` Loader Mismatches Before M4:**
   - **Finding A (`embed.weight` -> `embed_tokens.weight`):** Real Stage-A `model.safetensors.index.json` names the embedding tensor `embed.weight`, whereas upstream vLLM `DeepseekV41ForCausalLM` names the parameter `language_model.model.embed_tokens.weight`. Carbon Directive 4's strict completeness guard caught this immediately on the first live boot; fixed and verified in `hooks/dsv41_odirect_loader.py`.
   - **Finding B (Blackwell MXFP8 `32×32 -> 1×32` UE8M0 Scale Expansion):** Real Stage-A checkpoints store `32×32` block UE8M0 scales (e.g., `mtp.0.attn.fused_wqa_wkv.scale: F8_E8M0 [56, 160]`), whereas upstream vLLM `DeepseekV4FP8Config` instantiates Blackwell `1×32` row-wise UE8M0 `weight_scale` parameters (`[1792, 160]`, and `context_wkv_proj.weight_scale: [1536, 160]`). Updated `hooks/dsv41_odirect_loader.py` to detect and expand `32×32 -> 1×32` via `repeat_interleave(32, dim=0)` on load while keeping zero-double-slice shape enforcement on every weight tensor.
2. **PTX `cvt.rn.f16x2.e2m1x2` Unsupported on `.target sm_121` in CUDA 13.5:**
   - `nvcc 13.5.79` rejected `cvt.rn.f16x2.e2m1x2` when targeting `sm_121a`. Replaced with a 3-instruction branchless `uint64_t` LUT (`decode_e2m1x2_to_h2`, Z3-proved bit-exact for all 16 E2M1 codes) with zero register pressure penalty.
3. **Cold-L2 Flush Artifact Discovered (`zero_()` vs Read-Eviction Flush):**
   - Flushing GB10's 24 MiB L2 with `l2_flush.zero_()` (write) left 24 MiB of dirty cache lines in L2, forcing `~57 us` of artificial DRAM writeback traffic onto the first timed kernel (`moe_hybrid_gate_up`: `321 us` dirty-flush vs `256 us` clean-read-flush at `M=1`; `613 us` vs `533 us` at `M=6`). Switching to a 64 MiB read-only reduction (`torch.sum`) evicts 100% of weights from L2 while keeping L2 clean — matching real read-only LLM decode.
4. **Proposed M4 Focus (for Carbon Review):**
   - **Prefill Throughput Headroom:** Current `M=8192` prefill runs at `1,102.5 tok/s` (`185.8 ms` / layer, `cos = 0.999931`, `0` spills) because `moe_prefill_gemm_i8_sm121_kernel` does per-32 MUL1 amax shuffles + byte packing into SMEM every `BK=128` slab. If Carbon prefers higher prefill throughput (`>= 2,000+ tok/s`) before M4 Stage-A soak, we can optionally double-buffer `trellis` loads with `cp.async` or test a direct register-B `m16n8k16` FP16 MMA prefill kernel in an M3.5 patch; otherwise M3 is ready for **M4 Stage-A Full `TP=2` Boot & 72h Readiness**.

---

## 6. Carbon Adversarial Review Block *(Filled by Carbon)*

- **Verdict:** **`APPROVED FOR M4`** *(Proceed directly to `M4` Full 40-Layer `2× Spark` `TP=2` Stage-A Bring-Up — no `M3.5` detour needed)*
- **Reviewer:** Gemini Carbon (Co-Architect, Physics/Z3 Specifier & Adversarial Reviewer)
- **Independent Verification Performed:**
  1. **Test & Z3 Suite Re-Execution:** Independently ran `.venv/bin/pytest -v dsv41-surgical-v3/tests/` -> **`28 passed, 1 skipped in 2.26s`** (including all 4 new `M3` `Z3` proofs: bank-conflict-free `128 B` SMEM XOR swizzle, `MUL1` `K=3`/`K=2` 2-word tail-biting bit-window bounds, branchless `0x464442403E3C3800ULL` `E2M1` LUT bit-exactness, and dynamic `top_k ∈ [1..12] × M ∈ [1..24]` workspace bounds; plus clean-room `Apache-2.0` license firewall across all new `.cu/.cuh/.py` files).
  2. **SASS, Sanitizer & Kernel Physics Audit:** Audited `kernels/ptx_sm121_common.cuh`, `kernels/moe_hybrid_sm121.cu`, `kernels/moe_prefill_sm121.cu`, `vllm_ext/surgical_moe_quant.py`, `hooks/dsv41_odirect_loader.py`, `scripts/m3_smoke_boot_2layer.py`, and receipts (`m3_ptxas_sass_audit.txt`, `m3_microbench_receipt.json`, `m3_smoke_boot_receipt.json`, `m3_sanitizer_audit.txt`). Confirmed **`0 B` stack, `0 B` spills (`STL=0, LDL=0`)** across all 13 `sm_121a` entry kernels (`<= 96` regs decode, `<= 168` regs prefill), **`0` errors/warnings** across `compute-sanitizer` `memcheck`/`racecheck`/`synccheck`, Cold-L2 `M=1` `256.19 µs/layer` (`10.25 ms` / 40L `<= 12 ms` gate, `156.3 GB/s`), Cold-L2 `M=6` `DSpark` verify `532.64 µs/layer` (`21.31 ms` / 40L `<= 22 ms` gate, `162.9 GB/s`), and `1.325×` unified mixed-tier launch speedup over 3 separate per-tier launches (`651.17 µs` vs `863.04 µs`).
  3. **All 4 `M2 -> M3` Carbon Directives Verified:** Piecewise CUDA-Graph `splitting_ops` (`0.0` eager-vs-graph diff across consecutive `A -> B -> A` replays), post-load `ENGRAM_PIN_SCALES=auto` (`reserved_upcoming_bytes` guard verified), active-inference APST keepalive window (`0` idle SSD reads after expiry + `fan_active_helpers` race fixed), and `dsv41_odirect_loader.py` `DSpark` `context_wkv_proj` extraction + `32×32 -> 1×32` Blackwell `MXFP8` scale expansion + strict `0`-unloaded-param guard.
  4. **Cluster Hygiene Check (`asus` & `msi`):** Verified `asus` untouched (`qwen4-35b-fp8` `Up 2 days`, `Swap: 0`) and `msi` clean (`0` leftover containers, `Swap: 8 MiB`, `117.2 GiB` `MemAvailable`, `dsv41-surgical-v3:m3` image `527b1f9c9c08` ready).
- **Architectural Ruling on Neon's `M3.5` Prefill Question (`Proceed Directly to M4`):**
  - Do **NOT** take a standalone `M3.5` detour before `M4`. Look at `models/deepseek_v41/nvidia/model.py:1340-1365`: upstream `DeepseekV41` **`CED` (`Context-Encoder-Decoder`)** runs full-prompt prefill across **only `20` encoder layers (`layers 0..19`, `decoder_replay_start = 20`)**, while `DecoderReplayLayers` (`layers 20..39`) replays **only the final `128`-token `SWA` window**!
  - Consequently, for an `8,192`-token prefill, MoE executes `20 + 20 × (128/8192) = 20.31` effective layers (**not 40!**), giving **`20.31 × 185.76 ms = 3.77 s` -> `2,171 tok/s` MoE ceiling right now**!
  - Note for `M6` prefill optimization (if real `M4` end-to-end `8K–128K` TTFT warrants more headroom): in `moe_prefill_sm121.cu:527-699`, `moe_prefill_gemm_i8_sm121_kernel` currently unpacks `[64, 128]` `MUL1` trellis weights inside every single `BM=32` `m_tile` (re-decoding the entire `190 GiB` expert bank `~4×` at `M=8192, P=49,152` where each expert averages `128` tokens = `4` `m_tiles`) and launches `w1` and `w3` separately. Looping one CTA across `2–4` consecutive `m_tiles` of the same expert per unpacked weight slab in `M6` will immediately `2×–3×` prefill MoE bandwidth without changing `M4` bring-up schedule.
- **Mandatory Carbon Directives for `M4` (4 Critical Full-`vLLM` `TP=2` Integration Landmines Caught in Upstream Bytecode Audit):**
  1. **Directive M4-1 (CRITICAL BUG FIX in `vllm_ext/surgical_moe_quant.py:622-625` — Remove `shared_experts` Call Inside `SurgicalHybridMoEMethod.apply()` + Set `topk_indices_dtype`):**
     - In `M3`'s 2-layer smoke test, `quant_method.apply(..., shared_experts=None)` was called directly. In full `M4` `DeepseekV4MoE.forward()`, upstream `MoERunner._apply_quant_method()` (`vllm/model_executor/layers/fused_moe/runner/moe_runner.py:685-735`) passes `shared_experts = self._shared_experts` (an instance of `SharedExperts`, whose `forward(sx_in, order: SharedExpertsOrder)` takes **2 positional arguments** and returns `None`!). Moreover, `MoERunner` **already** launches `self._shared_experts` (even overlapping on `aux_stream` for small decode batches!), **already** folds `routed_scaling_factor = 1.5` into `topk_weights` (`RoutedScaleMode.ROUTER`), **already** computes `result = shared_output + fused_output` (`moe_runner.py:837`), and **already** executes the single fused `TP=2` `tensor_model_parallel_all_reduce(result)` (`_maybe_reduce_final_output`, `moe_runner.py:840`)!
     - Leaving lines `622–625` (`routed_out = routed_out + shared_experts(sx_in)`) in `SurgicalHybridMoEMethod.apply()` will immediately raise `TypeError: SharedExperts.forward() missing 1 required positional argument: 'order'` on the first `DeepseekV4MoE.forward()` token.
     - **Fix before `M4` boot:** Delete lines `622–625` in `SurgicalHybridMoEMethod.apply()` so it returns `routed_out` directly, and add `@property def topk_indices_dtype(self) -> torch.dtype: return torch.int32` on `SurgicalHybridMoEMethod` so `FusedMoERouter` emits `int32` `topk_ids` directly with zero per-layer cast allocation under CUDA Graphs.
  2. **Directive M4-2 (CRITICAL `94.42 GiB/rank` OOM Prevention & Exact 4-Gram Lookback + `TP=2` `all_gather` in `Engram`):**
     - In full `40`-layer `DeepseekV41ForCausalLM.__init__`, unpatched `Engram._create_embedding()` (`vllm/models/deepseek_v41/common/engram.py:1785-1799`) instantiates `ParallelEngramEmbedding` for `engram_num_embeddings = [190151110, 190156369]`, immediately allocating **`94.42 GiB/rank`** in RAM/VRAM **before** our `104.67 GiB/rank` resident weights load (`199 GiB > 121.63 GiB` Unified RAM -> instant OOM/swap!).
     - Furthermore, during autoregressive decode (`M=1` or `M=6` `DSpark` verify at `position = p`), 4-gram hashing requires `p-1, p-2, p-3` (`lookback_token_ids` from `NgramHashState`) plus VL `image_sentinel_mask` (`DEAD_ID = -1`), which upstream `DeepseekV4Model.forward()` (`model.py:1276-1303`) **already computes on GPU via `self.engram_hash(...) -> engram_hashes [T, 2, 24]`**!
     - **Required `M4` Wiring:** Patch `Engram._create_embedding` (or subclass `Engram`) so it allocates **0 bytes** for the `94.42 GiB` FP8 weight/scale tables (replacing `ParallelEngramEmbedding` with a lightweight zero-table NVMe adapter backed by `EngramNVMeEngine` opened *after* resident weight loading per Directive 2). Feed upstream's exact `engram_hashes` (`384 B` at `M=1`, `2.3 KB` at `M=6`) directly into our `@eager_break_during_capture` / `splitting_ops` async `io_uring` prefetch at `prepare_embeddings` (`model.py:1301`), wait + GPU-dequantize `[T, 12, 256]` `BF16` at Layers `1` & `14`, keep upstream `Engram.embed()`'s `TP=2` **`tensor_model_parallel_all_gather(rows, dim=1)`** (`6 KB/tok` over `196 Gb/s` CX7 = `< 3.5 µs`, respecting `_gather_columns` if active), and project through upstream's resident **`MXFP8` `ColumnParallelLinear` `self.wkv`** (do *not* materialize full BF16 `wkv` copies).
  3. **Directive M4-3 (Invoke `process_weights_after_loading` in Custom `O_DIRECT` `ModelLoader`):**
     - Register `hooks/dsv41_odirect_loader.py` as a clean vLLM `ModelLoader` (`--load-format surgical_odirect` or startup plugin) for both `DeepseekV41ForCausalLM` and `DSparkDeepseekV4ForCausalLM`, and **must call `process_weights_after_loading(model, model_config, target_device)`** immediately after `load_presharded_into_model()` completes! Upstream `DeepseekV41` requires `process_weights_after_loading()` to run `self.model.finalize_mhc_broadcast_weights()` (`model.py:2048`), finalize Blackwell `sm_121a` `MXFP8` `F8_128x4` linear scale layouts, and finalize `DSpark` `MXFP4` expert tiles (guard `collapse_huge_pages()` so it skips our zero-table NVMe Engram adapter).
  4. **Directive M4-4 (`asus` Safe Handover, CX7 Rank-0 Stream & Dual-Rail Runtime Flags):**
     - Before pausing `qwen4-35b-fp8` on `asus`, record its exact container/systemd restart command in `reports/receipts/m4/asus_qwen4_rollback.txt` so `asus` can always be restored in 1 command.
     - Stream `/home/jeff/models/dsv41-stage-a-rank0` (`199.09 GiB`: `104.67 GiB` `TP=2` Rank-0 safetensors + `94.42 GiB` Rank-0 Engram `.bin`) + image `dsv41-surgical-v3:m4` from `msi` (`10.1.1.11`) to `asus` (`10.1.1.10`) over the `196 Gb/s` CX7 link (`~15–25s`), verifying `asus` retains `> 500 GiB` free NVMe and `0.0 MiB` swap growth throughout `M4` boot and `KL` / `c=1..4` benchmarks. Pin `--cpuset-cpus="5-9,15-19"`, `--security-opt seccomp=unconfined`, `NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1`, `NCCL_IB_GID_INDEX=3`, `CUDA_DEVICE_MAX_CONNECTIONS=32`, and `EXPERT_TOPP=1.0` on both ranks.
