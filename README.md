# DeepSeek-V4.1-Flash-1214 (763B) on Two NVIDIA DGX Sparks — Custom vLLM Engine (`V1`)

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-vLLM%20V1%20(Surgical%20V3%20Golden)-blue.svg" alt="Version: vLLM V1">
  <img src="https://img.shields.io/badge/Hardware-2x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: 2x DGX Spark">
  <img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214%20(763B)-purple.svg" alt="Model: DeepSeek-V4.1-Flash-1214">
</p>

**Branch 1 (`vLLM V1`, originally certified as `Surgical V3 Golden`): Clean-room Apache-2.0 custom `vLLM 0.35+` engine with zero-spill `sm_121a` hybrid MoE kernels (`NVFP4 + 3-bit + 2-bit`), `io_uring + O_DIRECT` NVMe Engram streamer, and Z3 formal proofs for hosting [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`763.2B`) on `2× NVIDIA DGX Spark`.**

> **Recommended Production Successor:** For daily serving on `2× NVIDIA DGX Spark`, use Branch 2 — **[`jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-TensorFold-V1.5`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-TensorFold-V1.5)** (`1.52×` decode, `2.03×` prefill, `512K` context, `0.015441` Native-1214 KLD `#1`, native Vision OCR, and `70.71 tok/s` `c=4` soak). This `vLLM V1` repository is preserved as our certified reference baseline and engineering case study.

- **Self-Learning Engineering Course (Why `vLLM` Hit 6 Walls & How We Built `TensorFold V1.5`):**
  - [English Course (`docs/SELF_LEARNING_COURSE.md`)](docs/SELF_LEARNING_COURSE.md)
  - [简体中文教程 (`docs/SELF_LEARNING_COURSE.zh-CN.md`)](docs/SELF_LEARNING_COURSE.zh-CN.md)
  - [繁體中文課程 (`docs/SELF_LEARNING_COURSE.zh-TW.md`)](docs/SELF_LEARNING_COURSE.zh-TW.md)

---

## What `vLLM V1` Achieved (`M0–M7` Certified)

1. **First 2× DGX Spark Bring-Up of `763.2B` (`475.25 GiB`) `DeepSeek-V4.1-Flash-1214`:**
   - Offloaded `189.13 GiB` lossless `FP8` Engram tables to local NVMe via custom 512-entry `io_uring + O_DIRECT` C extension (`kernels/engram_uring_sm121.c`, `0 GiB` static VRAM).
   - Preserved `100%` lossless `MXFP8/BF16` backbone spine + `BF16` `lm_head` + lossless 3-layer `DSpark` drafter while introducing 3-tier Stage-B Water-Fill routed experts (`NVFP4` hot + `3b` warm + `2b` cold).
   - Achieved **`0.0 MiB` progressive swap growth** across a continuous **`50.2-minute` `c=4` autonomous agentic soak** (`84/100` items committed, `44.24 tok/s`, `100%` non-truncated DSML JSON validity, `0` runtime errors).
2. **CUPTI X-Ray Findings (Why We Pivoted to `TensorFold`):**
   - `M=6` verify steps (`~98.5 ms`) hit 6 structural PyTorch/vLLM walls: `11.85 ms` NCCL Ring small-packet collectives, `17.89 ms` legacy SM80 `cutlass_80_wmma` fallbacks + unfused quant, `46.01 ms` 7-launch hybrid MoE (`280` launches/step), `1,171 tok/s` `32K` prefill, `1.95 GiB` `MemAvailable` trough (`131K` context cap), and disabled Vision (`--skip-mm-profiling`).

## Milestone Reports (`M0–M7`)

| Milestone | Scope | Report |
|---|---|---|
| `M0` | CX7 dual-rail RDMA floor, NVMe `io_uring` floor, 48-shard byte ledger | [`reports/M0_prep_report.md`](reports/M0_prep_report.md) |
| `M1` | Stage-A `TP=2` pre-sharded splice, Rank-0/1 FP8 Engram pack, `O_DIRECT` loader | [`reports/M1_splice_report.md`](reports/M1_splice_report.md) |
| `M2` | `engram_uring_sm121.c` 512-entry `io_uring + O_DIRECT` streamer | [`reports/M2_engram_report.md`](reports/M2_engram_report.md) |
| `M3` | Clean-room `sm_121a` `W4A16/W3A16/W2A16` decode + prefill MoE kernels | [`reports/M3_kernels_report.md`](reports/M3_kernels_report.md) |
| `M4` | `2× Spark` `TP=2` Stage-A bring-up, `DSpark` Dynamic-K gearbox & `R1` KL baseline | [`reports/M4_stage_a_tp2_report.md`](reports/M4_stage_a_tp2_report.md) |
| `M5` | Stage-B Water-Fill (`NVFP4 + 3b + 2b`) A/B | [`reports/M5_stage_b_waterfill_report.md`](reports/M5_stage_b_waterfill_report.md) |
| `M6` | CUPTI X-Ray, `humming` MXFP8, `v3` prefill MoE, `top_k=6/7/8` sweep | [`reports/M6_cx7_topk_report.md`](reports/M6_cx7_topk_report.md) |
| `M7` | Poteto Diet, Z3 formal proofs, `systemd` switcher & `50.2m` `c=4` soak | [`reports/M7_golden_certification_report.md`](reports/M7_golden_certification_report.md) |

## Credits & Acknowledgments

This project builds on outstanding open-source work (all strictly permissive Apache-2.0 / MIT / BSD — see [`NOTICE`](NOTICE) for full pins and commit hashes):

- **[TensorFold (`ashhart/TensorFold`)](https://github.com/ashhart/TensorFold)** (`Apache-2.0`) — The zero-Python Zig + native CUDA inference engine that forms our high-speed foundation.
- **[MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`)](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** (`Apache-2.0`) — `v1.4.2` (`0001..0093`) patches for 2× DGX Spark concurrency smoothness (`PREFILL_PIECES`, `SSE_PACE`), `SESSION_MARKS`, multi-stream CUDA race fixes, and the isolated Vision sidecar.
- **[vLLM (`vllm-project/vllm`)](https://github.com/vllm-project/vllm)** (`Apache-2.0`) — Powered our Branch 1 (`vLLM V1`) baseline and our single-Spark `Qwen4-35B` engine, whose CUPTI profiling directly guided the `TensorFold` architecture.
- **[DeepSeek-AI (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`MIT`), plus community work from **Avifenesh** (`EXL3 2.8bpw` / `drinkme`), **sudoingx** (`dgx-spark-deepseek-v41`), **nickharris808** (`certhead`), **knapcio** (`ds41-fast`), **Piecrust** (`abliteration`), **ExLlamaV3** (`MUL1`), and **xgrammar**.

## License

Apache License 2.0 (strictly permissive Apache-2.0 / MIT / BSD). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
