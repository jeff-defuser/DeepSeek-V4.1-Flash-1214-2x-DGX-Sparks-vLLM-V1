# 两台 NVIDIA DGX Spark 本地运行 DeepSeek-V4.1-Flash-1214（763B）— 定制 vLLM 引擎（`V1`）

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-vLLM%20V1%20(Surgical%20V3%20Golden)-blue.svg" alt="Version: vLLM V1">
  <img src="https://img.shields.io/badge/Hardware-2x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: 2x DGX Spark">
  <img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214%20(763B)-purple.svg" alt="Model: DeepSeek-V4.1-Flash-1214">
</p>

**分支一（`vLLM V1`，原认证名 `Surgical V3 Golden`）：面向两台 `NVIDIA DGX Spark`（`GB10 sm_121a` + 双轨 `200GbE` ConnectX-7）的 Apache-2.0 洁净定制 `vLLM 0.35+` 推理引擎，配备零溢出 `sm_121a` 混合精度 MoE 内核（`NVFP4 + 3-bit + 2-bit`）、`io_uring + O_DIRECT` NVMe Engram 流式加载器与 Z3 形式化证明，用于本地部署 [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)（`763.2B`）。**

> **推荐生产主力版本：** 日常部署请使用分支二 —— **[`jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-TensorFold-V1.5`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-TensorFold-V1.5)**（解码 `1.52×`、Prefill `2.03×`、`512K` 上下文、原生 `1214` KLD `0.015441` 居 2×Spark 第一、支持视觉 OCR、`c=4` 压测 `70.71 tok/s`）。本 `vLLM V1` 仓库保留作为已认证基线与工程对照案例。

- **完整自学工程教程（为什么 `vLLM` 撞上 6 堵墙，以及如何构建 `TensorFold V1.5`）：**
  - [English (`docs/SELF_LEARNING_COURSE.md`)](docs/SELF_LEARNING_COURSE.md)
  - [简体中文 (`docs/SELF_LEARNING_COURSE.zh-CN.md`)](docs/SELF_LEARNING_COURSE.zh-CN.md)
  - [繁體中文 (`docs/SELF_LEARNING_COURSE.zh-TW.md`)](docs/SELF_LEARNING_COURSE.zh-TW.md)

---

## `vLLM V1` 达成的核心成果（`M0–M7` 全通过）

1. **首次在两台 DGX Spark 上跑通 `763.2B`（`475.25 GiB`）`DeepSeek-V4.1-Flash-1214`：**
   - 通过自研 512 队列 `io_uring + O_DIRECT` C 扩展（`kernels/engram_uring_sm121.c`），将 `189.13 GiB` 原生无损 `FP8` Engram 词表卸载至本地 NVMe（`0 GiB` 静态显存）。
   - 保留 100% 原生无损 `MXFP8/BF16` 主干 + `BF16 lm_head` + 无损 3 层 `DSpark` 草稿模型，并首创 Stage-B 三层水位混合专家（`NVFP4` 热点 + `3b` 温层 + `2b` 冷层）。
   - 在连续 **`50.2 分钟` `c=4` 自主 Agentic 压测**中实现 **`0.0 MiB` Swap 增长**（提交 `84/100` 项，`44.24 tok/s`，`100%` 非截断 DSML JSON 合法，`0` 报错）。
2. **CUPTI 剖析暴露的 6 堵框架墙（决定转向 `TensorFold` 的直接依据）：**
   - `M=6` 验证步（`~98.5 ms`）中：`11.85 ms` 耗在 NCCL Ring 小包通信、`17.89 ms` 耗在老旧 SM80 `cutlass_80_wmma` 回退与未融合量化、`46.01 ms` 耗在 7 次拆分 MoE Launch（每步 `280` 次）、`32K` Prefill 仅 `1,171 tok/s`、压测最低可用内存跌至 `1.95 GiB`（上下文锁死 `131K`）、且被迫关闭视觉功能（`--skip-mm-profiling`）。

## 里程碑报告索引（`M0–M7`）

| 里程碑 | 内容范围 | 报告链接 |
|---|---|---|
| `M0` | CX7 双轨 RDMA 基准、NVMe `io_uring` 基准、48 分片字节账本 | [`reports/M0_prep_report.md`](reports/M0_prep_report.md) |
| `M1` | Stage-A `TP=2` 预切分拼接、Rank-0/1 FP8 Engram 打包、`O_DIRECT` 加载器 | [`reports/M1_splice_report.md`](reports/M1_splice_report.md) |
| `M2` | `engram_uring_sm121.c` 512 队列 `io_uring + O_DIRECT` 流式读取器 | [`reports/M2_engram_report.md`](reports/M2_engram_report.md) |
| `M3` | 洁净 `sm_121a` `W4A16/W3A16/W2A16` Decode 与 Prefill MoE 内核 | [`reports/M3_kernels_report.md`](reports/M3_kernels_report.md) |
| `M4` | 双机 `TP=2` Stage-A 点亮、`DSpark` 动态 K 变速箱与 `R1` KL 基线 | [`reports/M4_stage_a_tp2_report.md`](reports/M4_stage_a_tp2_report.md) |
| `M5` | Stage-B 水位分层（`NVFP4 + 3b + 2b`）A/B 实测 | [`reports/M5_stage_b_waterfill_report.md`](reports/M5_stage_b_waterfill_report.md) |
| `M6` | CUPTI 剖析、`humming` MXFP8、`v3` Prefill MoE、`top_k=6/7/8` 扫描 | [`reports/M6_cx7_topk_report.md`](reports/M6_cx7_topk_report.md) |
| `M7` | 代码瘦身、Z3 形式化证明、`systemd` 切换器与 `50.2m` `c=4` 长稳认证 | [`reports/M7_golden_certification_report.md`](reports/M7_golden_certification_report.md) |

## 致谢（Credits）

本 `vLLM V1` 仓库严格基于以下宽松开源项目构建（完整署名见 [`NOTICE`](NOTICE)）：

- **[vLLM (`vllm-project/vllm`)](https://github.com/vllm-project/vllm)**（`Apache-2.0`）—— 基础推理服务引擎与 `DeepseekV41ForCausalLM` 架构。
- **[DeepSeek-AI (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**（`MIT`）—— 原生模型权重及参考 `inference/` 与 `encoding/` 实现。
- **[FlashInfer (`flashinfer-ai/flashinfer`)](https://github.com/flashinfer-ai/flashinfer)**（`Apache-2.0 / BSD-3-Clause`）—— Blackwell MLA / 稀疏注意力原语。
- **[ExLlamaV3 (`turboderp-org/exllamav3`)](https://github.com/turboderp-org/exllamav3)**（`MIT`）—— EXL3 `MUL1` 格点编码与 Walsh-Hadamard 格式规范及设备端数学。
- **[diffbot (`DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`)](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000)**（`MIT`）—— 经过校准的 3-bit `MUL1` 路由专家权重（`shards 03..42`）。
- **[LibertAIDAI (`DeepSeek-V4.1-Flash-1214-NVFP4`)](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4)**（`MIT`）—— 无损 `MXFP4 -> NVFP4` 专家转码规范。

## 许可证

Apache License 2.0（严格采用 Apache-2.0 / MIT / BSD 宽松协议）。详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。
