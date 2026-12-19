# Surgical V3-DSV41 — Reproducible ARM64 sm_121a (Blackwell GB10) Engine Image
# Copyright 2026 Jeff (@jeff-defuser) and Contributors.
# Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).
#
# Pinned base digest (verified in M0/M1/M2):
#   linux/arm64 manifest sha256:7297a19ec42555203313b643e3ca858cc79fd907c3677847620a018a310c9691

FROM vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8

LABEL org.opencontainers.image.title="Surgical V3-DSV41" \
      org.opencontainers.image.description="Clean-room Apache-2.0 sm_121a Hybrid MoE + io_uring NVMe Engram vLLM engine for DeepSeek-V4.1-Flash-1214 on 2x DGX Spark" \
      org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /opt/surgical-v3
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Copy clean-room engine sources & attributions
COPY NOTICE /opt/surgical-v3/NOTICE
COPY kernels/ /opt/surgical-v3/kernels/
COPY vllm_ext/ /opt/surgical-v3/vllm_ext/
COPY hooks/ /opt/surgical-v3/hooks/
COPY patches/ /opt/surgical-v3/patches/
COPY scripts/ /opt/surgical-v3/scripts/

# 1. Build C11 Linux 7.0 raw io_uring + strict O_DIRECT Engram shared library (-Werror)
RUN set -euo pipefail \
    && ARCH="$(uname -m)" \
    && gcc -O3 -std=c11 -Wall -Wextra -Werror -shared -fPIC -pthread \
       /opt/surgical-v3/kernels/engram_uring_sm121.c \
       -o "/opt/surgical-v3/kernels/libengram_uring_sm121_${ARCH}.so"

# 2. Build AOT sm_121a CUDA Hybrid Decode & Prefill MoE shared library with 0-spill build gate
#    Also compile-verify every standalone .cu kernel (viterbi_mul1_2b_sm121.cu) under the same gate.
RUN set -euo pipefail \
    && nvcc -O3 --use_fast_math --std=c++17 \
       -gencode=arch=compute_121a,code=sm_121a \
       --shared -Xcompiler -fPIC -Xptxas -v \
       -I /opt/surgical-v3/kernels \
       /opt/surgical-v3/kernels/moe_hybrid_sm121.cu \
       /opt/surgical-v3/kernels/moe_prefill_sm121.cu \
       /opt/surgical-v3/kernels/cx7_prefill_ar_sm121.cu \
       -o /opt/surgical-v3/kernels/libsurgical_moe_sm121.so \
       2>&1 | tee /opt/surgical-v3/kernels/build_ptxas_sm121a.log \
    && nvcc -O3 --use_fast_math --std=c++17 \
       -gencode=arch=compute_121a,code=sm_121a \
       -c -Xcompiler -fPIC -Xptxas -v \
       -I /opt/surgical-v3/kernels \
       /opt/surgical-v3/kernels/viterbi_mul1_2b_sm121.cu \
       -o /tmp/viterbi_mul1_2b_sm121.o \
       2>&1 | tee -a /opt/surgical-v3/kernels/build_ptxas_sm121a.log \
    && rm -f /tmp/viterbi_mul1_2b_sm121.o \
    && echo "=== Build-time 0-spill & 0-stack-frame assertion (all .cu kernels) ===" \
    && if grep -E "spill stores|spill loads" /opt/surgical-v3/kernels/build_ptxas_sm121a.log \
          | grep -v "0 bytes spill stores, 0 bytes spill loads"; then \
         echo "FATAL: Non-zero register spill detected during AOT sm_121a build!" >&2; \
         exit 1; \
       fi \
    && if grep -E "bytes stack frame" /opt/surgical-v3/kernels/build_ptxas_sm121a.log \
          | grep -v "0 bytes stack frame"; then \
         echo "FATAL: Non-zero stack frame detected during AOT sm_121a build!" >&2; \
         exit 1; \
       fi \
    && echo "Build-time 0-spill & 0-stack-frame assertion PASSED across all 4 .cu files."

# 3. Expose clean-room extensions on Python path & register vllm.general_plugins entrypoint
RUN python3 -c '\
import site, pathlib; \
sp = pathlib.Path(site.getsitepackages()[0]); \
(sp / "surgical_v3.pth").write_text("/opt/surgical-v3/vllm_ext\n/opt/surgical-v3/hooks\n"); \
di = sp / "surgical_v3_dsv41-1.0.0.dist-info"; \
di.mkdir(parents=True, exist_ok=True); \
(di / "METADATA").write_text("Metadata-Version: 2.1\nName: surgical-v3-dsv41\nVersion: 1.0.0\nLicense: Apache-2.0\n"); \
(di / "entry_points.txt").write_text("[vllm.general_plugins]\nsurgical_v3_dsv41 = dsv41_site_hooks:register_all\n"); \
'

ENV PYTHONPATH="/opt/surgical-v3/vllm_ext:/opt/surgical-v3/hooks:${PYTHONPATH}"

# 4. Build-time registration, Poteto Diet (unhooked CudaCommunicator), spawn-pickling & Directives verification
RUN python3 -c "\
import pickle, dsv41_site_hooks as sh; \
summary = sh.register_all(); \
import surgical_moe_quant as smq, engram_nvme_layer as enl, dsv41_odirect_loader as odl, dspark_dynamic_k as ddk, cx7_prefill_ar as cx7ar; \
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator; \
assert not getattr(CudaCommunicator, '_surgical_cx7_ar_patched', False), 'M7-1 violated: CudaCommunicator.all_reduce must stay untouched!'; \
assert 'cx7_prefill_8bit_ar_active' not in summary, 'M7-1 violated: cx7_prefill_ar must be unwired from site hooks!'; \
cx7_lib = cx7ar.load_cx7_lib(); \
assert hasattr(cx7_lib, 'surgical_cx7_quant_pack_i8_sm121') and hasattr(cx7_lib, 'surgical_cx7_dequant_sum_i8_sm121'); \
from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS; \
from vllm.model_executor.model_loader import _LOAD_FORMAT_TO_MODEL_LOADER; \
from vllm.models.deepseek_v41.common import engram as vllm_engram; \
from vllm.parser import deepseek_v41 as p41; \
assert 'surgical_hybrid_moe' in QUANTIZATION_METHODS; \
assert 'surgical_odirect' in _LOAD_FORMAT_TO_MODEL_LOADER; \
assert getattr(vllm_engram.Engram, '_surgical_nvme_patched', False); \
assert getattr(vllm_engram.EngramBatch, '_surgical_coalesce_patched', False); \
assert hasattr(odl, 'reclaim_uma_memory') and 'load_model' in odl.SurgicalODirectModelLoader.__dict__; \
assert hasattr(smq.SurgicalHybridMoEMethod, 'topk_indices_dtype'); \
qc = smq.SurgicalHybridMoEConfig.from_config({'weight_block_size': [32, 32]}); \
assert isinstance(pickle.loads(pickle.dumps(qc)), smq.SurgicalHybridMoEConfig); \
assert pickle.loads(pickle.dumps(odl.SurgicalODirectModelLoader)) is odl.SurgicalODirectModelLoader; \
assert ddk.dynamic_k_for_concurrency(1) == 5 and ddk.dynamic_k_for_concurrency(4) == 3 and ddk.dynamic_k_for_concurrency(5) == 0; \
out = p41.deepseek_v41_config().arg_converter('<｜DSML｜ parameter name=\"x\" string=\"false\">NaN</｜DSML｜ parameter>', False); \
assert out == '{\"x\": \"NaN\"}', f'Unexpected DSML NaN output: {out}'; \
print('M7_GOLDEN_BUILD_ASSERTIONS_PASSED:', summary)"
