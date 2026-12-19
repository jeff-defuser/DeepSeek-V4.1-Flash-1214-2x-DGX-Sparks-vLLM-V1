#!/usr/bin/env bash
# Surgical V3-DSV41 — Dual-Node TP=2 Launcher (asus Rank 0 + msi Rank 1)
# Copyright 2026 Jeff (@jeff-defuser) and Contributors.
# Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).
#
# Enforces Carbon Directive M4-4 runtime discipline on BOTH nodes:
#   --cpuset-cpus="5-9,15-19" (Cortex-X925 P-core pinning)
#   --security-opt seccomp=unconfined (Linux 7.0 io_uring)
#   NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1 (dual-rail 196 Gb/s CX7 RoCEv2)
#   NCCL_IB_GID_INDEX=3
#   CUDA_DEVICE_MAX_CONNECTIONS=32
#   EXPERT_TOPP=1.0 (zero runtime expert dropping)
#   Piecewise Breakable CUDA Graphs on Target + FULL_DECODE_ONLY on DSpark

# Locked Surgical V3-DSV41 Golden defaults (Directive M7-1 Poteto Diet):
#   SURGICAL_IMAGE=dsv41-surgical-v3:golden
#   MXFP8_LINEAR_BACKEND=humming
#   ENABLE_DSPARK=1 (Dynamic-K [[1,2,5],[3,4,3],[5,256,0]])
#   Stock num_experts_per_tok=6 (Deep-Math option: HF_OVERRIDES='{"num_experts_per_tok":8}')
#   ENGRAM_ROW_CACHE_MB=128, MAX_NUM_BATCHED_TOKENS=2048, SURGICAL_PREFILL_CHUNK_M=1024
#   prefill_cudagraph_capture_token_sizes=[1,2,4,6,8,12,16,20,24]

set -euo pipefail

IMAGE="${SURGICAL_IMAGE:-dsv41-surgical-v3:golden}"
RANK0_HOST="${RANK0_HOST:-asus}"
RANK1_HOST="${RANK1_HOST:-msi}"
RANK0_SSH_IP="${RANK0_SSH_IP:-}"
RANK1_SSH_IP="${RANK1_SSH_IP:-}"
RANK0_IP="${RANK0_IP:-10.1.1.10}"
RANK1_IP="${RANK1_IP:-10.1.1.11}"

ssh_node() {
  local alias="$1"; shift
  local ip="${RANK0_SSH_IP}"
  if [[ "${alias}" == "${RANK1_HOST}" ]]; then ip="${RANK1_SSH_IP}"; fi
  if [[ -n "${ip}" ]]; then
    ssh -o HostName="${ip}" -o ConnectTimeout=15 "${alias}" "$@"
  else
    ssh -o ConnectTimeout=15 "${alias}" "$@"
  fi
}
MASTER_PORT="${MASTER_PORT:-29500}"
API_PORT="${API_PORT:-18401}"
RANK0_MODEL_DIR="${RANK0_MODEL_DIR:-/home/jeff/models/dsv41-stage-b-rank0}"
RANK1_MODEL_DIR="${RANK1_MODEL_DIR:-/home/jeff/models/dsv41-stage-b-rank1}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-surgical-v3}"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.80}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-402653184}"
DOCKER_MEM_LIMIT="${DOCKER_MEM_LIMIT:-118g}"
ENGRAM_PIN_SCALES="${ENGRAM_PIN_SCALES:-0}"
ENGRAM_ROW_CACHE_MB="${ENGRAM_ROW_CACHE_MB:-128}"
ENGRAM_SCALE_CACHE_MB="${ENGRAM_SCALE_CACHE_MB:-32}"
ODIRECT_THREADS="${SURGICAL_ODIRECT_THREADS:-2}"
PREFILL_CHUNK_M="${SURGICAL_PREFILL_CHUNK_M:-1024}"
# M5 Stage-B (93.13 GiB Target) + M5-2 UMA trim unlocks full 3L Lossless MXFP4 DSpark
# simultaneously resident in 121.62 GiB GB10 UMA with 0.0 MiB swap!
ENABLE_DSPARK="${ENABLE_DSPARK:-1}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
ENABLE_V1_MP="${VLLM_ENABLE_V1_MULTIPROCESSING:-1}"
USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"
MXFP8_LINEAR_BACKEND="${MXFP8_LINEAR_BACKEND:-humming}"

COMMON_ENVS=(
  -e "NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1"
  -e "NCCL_IB_GID_INDEX=3"
  -e "NCCL_IB_DISABLE=0"
  -e "NCCL_P2P_DISABLE=1"
  -e "NCCL_SHM_DISABLE=1"
  -e "NCCL_CUMEM_ENABLE=0"
  -e "NCCL_NVLS_ENABLE=0"
  -e "NCCL_SOCKET_IFNAME=enp1s0f1np1"
  -e "GLOO_SOCKET_IFNAME=enp1s0f1np1"
  -e "NCCL_NET_GDR_LEVEL=PHB"
  -e "NCCL_BUFFSIZE=524288"
  -e "NCCL_NCHANNELS_PER_NET_PEER=2"
  -e "CUDA_DEVICE_MAX_CONNECTIONS=32"
  -e "CUDA_MODULE_LOADING=LAZY"
  -e "MALLOC_ARENA_MAX=2"
  -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False"
  -e "EXPERT_TOPP=1.0"
  -e "VLLM_USE_RUST_FRONTEND=${USE_RUST_FRONTEND}"
  -e "VLLM_ENABLE_V1_MULTIPROCESSING=${ENABLE_V1_MP}"
  -e "VLLM_TRITON_JIT_WARMUP_NUM_THREADS=1"
  -e "VLLM_DEEP_GEMM_WARMUP=skip"
  -e "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=1"
  -e "VLLM_ENABLE_CUDAGRAPH_GC=1"
  -e "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64"
  -e "VLLM_USE_BREAKABLE_CUDAGRAPH=1"
  -e "VLLM_ENGINE_READY_TIMEOUT_S=1800"
  -e "SURGICAL_NVME_ENGRAM=1"
  -e "SURGICAL_ENGRAM_DIR=/model/engram"
  -e "SURGICAL_RANK_MODEL_DIR=/model"
  -e "SURGICAL_ODIRECT_THREADS=${ODIRECT_THREADS}"
  -e "SURGICAL_PREFILL_CHUNK_M=${PREFILL_CHUNK_M}"
  -e "ENGRAM_PIN_SCALES=${ENGRAM_PIN_SCALES}"
  -e "ENGRAM_ROW_CACHE_MB=${ENGRAM_ROW_CACHE_MB}"
  -e "ENGRAM_SCALE_CACHE_MB=${ENGRAM_SCALE_CACHE_MB}"
  -e "SURGICAL_ROUTING_CAPTURE_DIR=${SURGICAL_ROUTING_CAPTURE_DIR:-}"
  -e "HF_HUB_OFFLINE=1"
  -e "TRANSFORMERS_OFFLINE=1"
  -e "TRITON_CACHE_DIR=/cache/jit/triton"
  -e "VLLM_CACHE_ROOT=/cache/jit/vllm"
  -e "FLASHINFER_WORKSPACE_BASE=/cache/jit/flashinfer"
  -e "DG_JIT_CACHE_DIR=/cache/jit/deepgemm"
  -e "TORCHINDUCTOR_CACHE_DIR=/cache/jit/inductor"
  -e "TILELANG_CACHE_DIR=/cache/jit/tilelang"
  -e "TVM_CACHE_DIR=/cache/jit/tvm"
)

if [[ "${MXFP8_LINEAR_BACKEND}" != "auto" ]]; then
  KERNEL_CONFIG_JSON="{\"enable_jit_warmup\":false,\"enable_cutedsl_warmup\":false,\"linear_backend_per_quant\":{\"mxfp8\":\"${MXFP8_LINEAR_BACKEND}\"}}"
else
  KERNEL_CONFIG_JSON='{"enable_jit_warmup":false,"enable_cutedsl_warmup":false}'
fi

COMMON_VLLM_ARGS=(
  /model
  --served-model-name "dsv41-surgical-v3" "DeepSeek-V4.1-Flash-1214"
  --quantization surgical_hybrid_moe
  --load-format surgical_odirect
  --tensor-parallel-size 2
  --distributed-executor-backend mp
  --nnodes 2
  --master-addr "${RANK0_IP}"
  --master-port "${MASTER_PORT}"
  --dtype bfloat16
  --kv-cache-dtype fp8
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
  --kv-cache-memory-bytes "${KV_CACHE_BYTES}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --enable-prefix-caching
  --disable-custom-all-reduce
  --disable-flashinfer-autotune
  --skip-mm-profiling
  --kernel-config "${KERNEL_CONFIG_JSON}"
  --enable-auto-tool-choice
  --tool-call-parser deepseek_v41
  --reasoning-parser deepseek_v41
)

if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  COMMON_VLLM_ARGS+=(--enforce-eager)
else
  COMMON_VLLM_ARGS+=(
    --compilation-config '{"mode":0,"cudagraph_mode":"PIECEWISE","use_breakable_cudagraph":true,"prefill_cudagraph_capture_token_sizes":[1,2,4,6,8,12,16,20,24],"decode_cudagraph_capture_request_sizes":[1,2,4]}'
  )
fi

if [[ "${ENABLE_DSPARK}" == "1" ]]; then
  COMMON_VLLM_ARGS+=(
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,2,5],[3,4,3],[5,256,0]]}'
  )
fi
if [[ -n "${HF_OVERRIDES:-}" ]]; then
  COMMON_VLLM_ARGS+=(--hf-overrides "${HF_OVERRIDES}")
fi

stop_cluster() {
  echo "[launch_tp2] Stopping ${CONTAINER_NAME} on ${RANK0_HOST} and ${RANK1_HOST}..."
  ssh_node "${RANK0_HOST}" "docker rm -f ${CONTAINER_NAME} 2>/dev/null || true"
  ssh_node "${RANK1_HOST}" "docker rm -f ${CONTAINER_NAME} 2>/dev/null || true"
  sleep 2
  status_cluster
}

status_cluster() {
  for h in "${RANK0_HOST}" "${RANK1_HOST}"; do
    echo "=== ${h} ==="
    ssh_node "${h}" "docker ps -a --filter name=${CONTAINER_NAME} --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'; free -m | awk 'NR==1||NR==2||NR==3'; nvidia-smi --query-gpu=name,clocks.gr,temperature.gpu,power.draw --format=csv,noheader"
  done
}

logs_cluster() {
  local tail_n="${1:-80}"
  echo "=== ${RANK0_HOST} (Rank 0) logs (last ${tail_n}) ==="
  ssh_node "${RANK0_HOST}" "docker logs --tail ${tail_n} ${CONTAINER_NAME} 2>&1 || true"
  echo "=== ${RANK1_HOST} (Rank 1) logs (last ${tail_n}) ==="
  ssh_node "${RANK1_HOST}" "docker logs --tail ${tail_n} ${CONTAINER_NAME} 2>&1 || true"
}

start_cluster() {
  stop_cluster >/dev/null 2>&1 || true
  ssh_node "${RANK0_HOST}" "mkdir -p /home/jeff/.cache/dsv41-surgical-v3-jit"
  ssh_node "${RANK1_HOST}" "mkdir -p /home/jeff/.cache/dsv41-surgical-v3-jit"

  local r0_args=("${COMMON_VLLM_ARGS[@]}" --node-rank 0 --host 0.0.0.0 --port "${API_PORT}")
  local r1_args=("${COMMON_VLLM_ARGS[@]}" --node-rank 1 --headless)

  local env_str=""
  for x in "${COMMON_ENVS[@]}"; do
    env_str+=" $(printf '%q' "$x")"
  done
  local r0_str=""
  for x in "${r0_args[@]}"; do
    r0_str+=" $(printf '%q' "$x")"
  done
  local r1_str=""
  for x in "${r1_args[@]}"; do
    r1_str+=" $(printf '%q' "$x")"
  done

  echo "[launch_tp2] Starting Rank 0 (Head/API) on ${RANK0_HOST} (${RANK0_IP}:${API_PORT})..."
  ssh_node "${RANK0_HOST}" "docker run -d --name ${CONTAINER_NAME} \
    --gpus all --network host --ipc host \
    --memory=${DOCKER_MEM_LIMIT} --memory-swap=${DOCKER_MEM_LIMIT} --oom-score-adj=500 \
    --cpuset-cpus='5-9,15-19' \
    --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 \
    --device=/dev/infiniband:/dev/infiniband \
    -v ${RANK0_MODEL_DIR}:/model:ro \
    -v /home/jeff/.cache/dsv41-surgical-v3-jit:/cache/jit \
    -e VLLM_HOST_IP=${RANK0_IP} \
    ${env_str} \
    ${IMAGE} ${r0_str}"

  echo "[launch_tp2] Starting Rank 1 (Headless Worker) on ${RANK1_HOST} (${RANK1_IP})..."
  ssh_node "${RANK1_HOST}" "docker run -d --name ${CONTAINER_NAME} \
    --gpus all --network host --ipc host \
    --memory=${DOCKER_MEM_LIMIT} --memory-swap=${DOCKER_MEM_LIMIT} --oom-score-adj=500 \
    --cpuset-cpus='5-9,15-19' \
    --security-opt seccomp=unconfined \
    --ulimit memlock=-1:-1 \
    --device=/dev/infiniband:/dev/infiniband \
    -v ${RANK1_MODEL_DIR}:/model:ro \
    -v /home/jeff/.cache/dsv41-surgical-v3-jit:/cache/jit \
    -e VLLM_HOST_IP=${RANK1_IP} \
    ${env_str} \
    ${IMAGE} ${r1_str}"

  echo "[launch_tp2] Both ranks launched. Poll http://${RANK0_SSH_IP:-${RANK0_IP}}:${API_PORT}/health"
}

cmd="${1:-status}"
shift || true
case "${cmd}" in
  start)  start_cluster ;;
  stop)   stop_cluster ;;
  status) status_cluster ;;
  logs)   logs_cluster "${1:-80}" ;;
  *) echo "Usage: $0 {start|stop|status|logs [N]}" >&2; exit 2 ;;
esac
