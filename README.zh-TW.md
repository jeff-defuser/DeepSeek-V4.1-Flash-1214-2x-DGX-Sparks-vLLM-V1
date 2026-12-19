# 兩台 NVIDIA DGX Spark 本機運行 DeepSeek-V4.1-Flash-1214（763B）— 客製 vLLM 引擎（`V1`）

<p align="center">
  <a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a> | <strong>繁體中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-vLLM%20V1%20(Surgical%20V3%20Golden)-blue.svg" alt="Version: vLLM V1">
  <img src="https://img.shields.io/badge/Hardware-2x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: 2x DGX Spark">
  <img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214%20(763B)-purple.svg" alt="Model: DeepSeek-V4.1-Flash-1214">
</p>

**分支一（`vLLM V1`，原認證名 `Surgical V3 Golden`）：專為兩台 `NVIDIA DGX Spark`（`GB10 sm_121a` + 雙軌 `200GbE` ConnectX-7）打造的 Apache-2.0 潔淨客製 `vLLM 0.35+` 推理引擎，配備零溢出 `sm_121a` 混合精度 MoE 核心（`NVFP4 + 3-bit + 2-bit`）、`io_uring + O_DIRECT` NVMe Engram 串流載入器與 Z3 形式化證明，用於本機部署 [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)（`763.2B`）。**

> **推薦主力版本：** 日常部署請使用分支二 —— **[`jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-TensorFold-V1.5`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-TensorFold-V1.5)**（解碼 `1.52×`、Prefill `2.03×`、`512K` 上下文、原生 `1214` KLD `0.015441` 居 2×Spark 第一、支援視覺 OCR、`c=4` 壓測 `70.71 tok/s`）。本 `vLLM V1` 儲存庫保留作為已認證基線與工程對照案例。

- **完整自學工程課程（為什麼 `vLLM` 撞上 6 堵牆，以及如何打造 `TensorFold V1.5`）：**
  - [English (`docs/SELF_LEARNING_COURSE.md`)](docs/SELF_LEARNING_COURSE.md)
  - [简体中文 (`docs/SELF_LEARNING_COURSE.zh-CN.md`)](docs/SELF_LEARNING_COURSE.zh-CN.md)
  - [繁體中文 (`docs/SELF_LEARNING_COURSE.zh-TW.md`)](docs/SELF_LEARNING_COURSE.zh-TW.md)

---

## `vLLM V1` 達成的核心成果（`M0–M7` 全數通過）

1. **首次在兩台 DGX Spark 上跑通 `763.2B`（`475.25 GiB`）`DeepSeek-V4.1-Flash-1214`：**
   - 透過自研 512 佇列 `io_uring + O_DIRECT` C 擴充（`kernels/engram_uring_sm121.c`），將 `189.13 GiB` 原生無損 `FP8` Engram 詞表卸載至本機 NVMe（`0 GiB` 靜態顯存）。
   - 保留 100% 原生無損 `MXFP8/BF16` 主幹 + `BF16 lm_head` + 無損 3 層 `DSpark` 草稿模型，並首創 Stage-B 三層水位混合專家（`NVFP4` 熱點 + `3b` 溫層 + `2b` 冷層）。
   - 在連續 **`50.2 分鐘` `c=4` 自主 Agentic 壓測**中實現 **`0.0 MiB` Swap 增長**（提交 `84/100` 項，`44.24 tok/s`，`100%` 非截斷 DSML JSON 合法，`0` 報錯）。
2. **CUPTI 剖析暴露的 6 堵框架牆（決定轉向 `TensorFold` 的直接依據）：**
   - `M=6` 驗證步（`~98.5 ms`）中：`11.85 ms` 耗在 NCCL Ring 小封包通訊、`17.89 ms` 耗在舊版 SM80 `cutlass_80_wmma` 回退與未融合量化、`46.01 ms` 耗在 7 次拆分 MoE Launch（每步 `280` 次）、`32K` Prefill 僅 `1,171 tok/s`、壓測最低可用記憶體跌至 `1.95 GiB`（上下文鎖死 `131K`）、且被迫關閉視覺功能（`--skip-mm-profiling`）。

## 里程碑報告索引（`M0–M7`）

| 里程碑 | 內容範圍 | 報告連結 |
|---|---|---|
| `M0` | CX7 雙軌 RDMA 基準、NVMe `io_uring` 基準、48 分片位元組帳本 | [`reports/M0_prep_report.md`](reports/M0_prep_report.md) |
| `M1` | Stage-A `TP=2` 預切分拼接、Rank-0/1 FP8 Engram 打包、`O_DIRECT` 載入器 | [`reports/M1_splice_report.md`](reports/M1_splice_report.md) |
| `M2` | `engram_uring_sm121.c` 512 佇列 `io_uring + O_DIRECT` 串流讀取器 | [`reports/M2_engram_report.md`](reports/M2_engram_report.md) |
| `M3` | 潔淨 `sm_121a` `W4A16/W3A16/W2A16` Decode 與 Prefill MoE 核心 | [`reports/M3_kernels_report.md`](reports/M3_kernels_report.md) |
| `M4` | 雙機 `TP=2` Stage-A 點亮、`DSpark` 動態 K 變速箱與 `R1` KL 基線 | [`reports/M4_stage_a_tp2_report.md`](reports/M4_stage_a_tp2_report.md) |
| `M5` | Stage-B 水位分層（`NVFP4 + 3b + 2b`）A/B 實測 | [`reports/M5_stage_b_waterfill_report.md`](reports/M5_stage_b_waterfill_report.md) |
| `M6` | CUPTI 剖析、`humming` MXFP8、`v3` Prefill MoE、`top_k=6/7/8` 掃描 | [`reports/M6_cx7_topk_report.md`](reports/M6_cx7_topk_report.md) |
| `M7` | 程式碼瘦身、Z3 形式化證明、`systemd` 切換器與 `50.2m` `c=4` 長穩認證 | [`reports/M7_golden_certification_report.md`](reports/M7_golden_certification_report.md) |

## 致謝（Credits）

本 `vLLM V1` 儲存庫嚴格基於以下寬鬆開源專案建構（完整署名見 [`NOTICE`](NOTICE)）：

- **[vLLM (`vllm-project/vllm`)](https://github.com/vllm-project/vllm)**（`Apache-2.0`）—— 基礎推理服務引擎與 `DeepseekV41ForCausalLM` 架構。
- **[DeepSeek-AI (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**（`MIT`）—— 原生模型權重與參考 `inference/`、`encoding/` 實作。
- **[FlashInfer (`flashinfer-ai/flashinfer`)](https://github.com/flashinfer-ai/flashinfer)**（`Apache-2.0 / BSD-3-Clause`）—— Blackwell MLA / 稀疏注意力原語。
- **[ExLlamaV3 (`turboderp-org/exllamav3`)](https://github.com/turboderp-org/exllamav3)**（`MIT`）—— EXL3 `MUL1` 格點編碼與 Walsh-Hadamard 格式規範及裝置端數學。
- **[diffbot (`DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`)](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000)**（`MIT`）—— 經過校準的 3-bit `MUL1` 路由專家權重（`shards 03..42`）。
- **[LibertAIDAI (`DeepSeek-V4.1-Flash-1214-NVFP4`)](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4)**（`MIT`）—— 無損 `MXFP4 -> NVFP4` 專家轉碼規範。

## 授權條款

Apache License 2.0（嚴格採用 Apache-2.0 / MIT / BSD 寬鬆條款）。詳見 [`LICENSE`](LICENSE) 與 [`NOTICE`](NOTICE)。
