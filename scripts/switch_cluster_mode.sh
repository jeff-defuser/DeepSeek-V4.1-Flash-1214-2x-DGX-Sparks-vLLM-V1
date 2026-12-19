#!/usr/bin/env bash
# TensorFold-Surgical / Surgical V3 / Qwen4 — Unified 3-Way Cluster Mode Switcher
# Copyright 2026 Jeff (@jeff-defuser) and Contributors.
# Licensed under the Apache License, Version 2.0 (Clean-Room).
#
# Usage:
#   switch_cluster_mode.sh dsv41-tf           # 2x Spark TP=2 TensorFold-Surgical Golden (:18402 + Vision :18950)
#   switch_cluster_mode.sh dsv41-v3 | dsv41   # 2x Spark TP=2 Surgical V3-DSV41 Golden (:18401)
#   switch_cluster_mode.sh qwen4              # 1x Spark Qwen4-V2.31 Golden (:18301, msi idle)
#   switch_cluster_mode.sh status             # Dual-node units, HTTP, containers, RAM, Swap & GPU summary

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_AI_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TF_PROJECT_DIR="${LOCAL_AI_ROOT}/dsv41-tensorfold-a"
V3_PROJECT_DIR="${LOCAL_AI_ROOT}/dsv41-surgical-v3"

RANK0_HOST="${RANK0_HOST:-asus}"
RANK1_HOST="${RANK1_HOST:-msi}"

TF_RANK0_UNIT="dsv41-tf-rank0.service"
TF_RANK1_UNIT="dsv41-tf-rank1.service"
V3_RANK0_UNIT="dsv41-surgical-v3-rank0.service"
V3_RANK1_UNIT="dsv41-surgical-v3-rank1.service"
QWEN4_UNIT="qwen4-35b-fp8.service"

TF_PORT="${TF_PORT:-18402}"
V3_PORT="${V3_PORT:-18401}"
QWEN4_PORT="${QWEN4_PORT:-18301}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-600}"

TF_STATE_SUBDIR=".local/state/dsv41-tf-surgical"
TF_CACHE_SUBDIR=".cache/dsv41-tf-surgical"

ssh_node() {
  local host="$1"; shift
  ssh -o ConnectTimeout=15 -o BatchMode=yes "${host}" "$@"
}

wait_no_containers() {
  local host="$1"
  local name_regex="$2"
  local deadline=$(( $(date +%s) + 45 ))
  while (( $(date +%s) < deadline )); do
    local cnt
    cnt="$(ssh_node "${host}" "docker ps --filter 'name=${name_regex}' -q | wc -l")"
    if [[ "${cnt}" == "0" ]]; then
      return 0
    fi
    sleep 2
  done
  echo "[cluster-switch] WARN: container matching '${name_regex}' still present on ${host}, forcing removal" >&2
  ssh_node "${host}" "docker ps --filter 'name=${name_regex}' -q | xargs -r docker rm -f 2>/dev/null || true"
}

stop_qwen4() {
  ssh_node "${RANK0_HOST}" "systemctl --user stop ${QWEN4_UNIT} 2>/dev/null || true; systemctl --user reset-failed ${QWEN4_UNIT} 2>/dev/null || true; docker rm -f qwen4-35b-fp8 2>/dev/null || true"
  wait_no_containers "${RANK0_HOST}" "^/qwen4-35b-fp8$"
}

stop_dsv41_v3() {
  ssh_node "${RANK0_HOST}" "systemctl --user stop ${V3_RANK0_UNIT} 2>/dev/null || true; systemctl --user reset-failed ${V3_RANK0_UNIT} 2>/dev/null || true; docker rm -f dsv41-surgical-v3 2>/dev/null || true"
  ssh_node "${RANK1_HOST}" "systemctl --user stop ${V3_RANK1_UNIT} 2>/dev/null || true; systemctl --user reset-failed ${V3_RANK1_UNIT} 2>/dev/null || true; docker rm -f dsv41-surgical-v3 2>/dev/null || true"
  wait_no_containers "${RANK0_HOST}" "^/dsv41-surgical-v3$"
  wait_no_containers "${RANK1_HOST}" "^/dsv41-surgical-v3$"
}

stop_dsv41_tf() {
  ssh_node "${RANK0_HOST}" "systemctl --user stop ${TF_RANK0_UNIT} 2>/dev/null || true; systemctl --user reset-failed ${TF_RANK0_UNIT} 2>/dev/null || true; docker rm -f dsv41-tf 2>/dev/null || true"
  ssh_node "${RANK1_HOST}" "systemctl --user stop ${TF_RANK1_UNIT} 2>/dev/null || true; systemctl --user reset-failed ${TF_RANK1_UNIT} 2>/dev/null || true; docker rm -f dsv41-tf dsv41-tf-vision 2>/dev/null || true"
  wait_no_containers "${RANK0_HOST}" "^/dsv41-tf$"
  wait_no_containers "${RANK1_HOST}" "^/dsv41-tf(-vision)?$"
}

install_v3_units() {
  echo "[cluster-switch] Ensuring Surgical V3 systemd units are installed on ${RANK0_HOST} and ${RANK1_HOST}..."
  ssh_node "${RANK0_HOST}" "mkdir -p ~/.config/systemd/user"
  ssh_node "${RANK1_HOST}" "mkdir -p ~/.config/systemd/user"
  scp -q -o ConnectTimeout=15 "${V3_PROJECT_DIR}/systemd/${V3_RANK0_UNIT}" "${RANK0_HOST}:~/.config/systemd/user/${V3_RANK0_UNIT}"
  scp -q -o ConnectTimeout=15 "${V3_PROJECT_DIR}/systemd/${V3_RANK1_UNIT}" "${RANK1_HOST}:~/.config/systemd/user/${V3_RANK1_UNIT}"
  ssh_node "${RANK0_HOST}" "systemctl --user daemon-reload"
  ssh_node "${RANK1_HOST}" "systemctl --user daemon-reload"
}

prepare_tf_runtime_and_units() {
  echo "[cluster-switch] Ensuring TensorFold-Surgical seccomp, shared rank-secret, vision tools, and systemd units..."
  ssh_node "${RANK0_HOST}" "mkdir -p ~/.config/systemd/user ~/${TF_STATE_SUBDIR} ~/${TF_CACHE_SUBDIR}/sessions-r0 ~/${TF_CACHE_SUBDIR}/cache-r0 && chmod 700 ~/${TF_STATE_SUBDIR}"
  ssh_node "${RANK1_HOST}" "mkdir -p ~/.config/systemd/user ~/${TF_STATE_SUBDIR} ~/${TF_CACHE_SUBDIR}/sessions-r1 ~/${TF_CACHE_SUBDIR}/cache-r1 ~/${TF_CACHE_SUBDIR}/vision && chmod 700 ~/${TF_STATE_SUBDIR}"

  local seccomp_src="${TF_PROJECT_DIR}/upstream/scripts/seccomp-io-uring.json"
  if [[ ! -s "${seccomp_src}" ]]; then
    echo "[cluster-switch] FATAL: Missing ${seccomp_src}" >&2
    exit 1
  fi
  scp -q -o ConnectTimeout=15 "${seccomp_src}" "${RANK0_HOST}:${TF_STATE_SUBDIR}/seccomp-io-uring.json"
  scp -q -o ConnectTimeout=15 "${seccomp_src}" "${RANK1_HOST}:${TF_STATE_SUBDIR}/seccomp-io-uring.json"

  local vision_src="${TF_PROJECT_DIR}/upstream/tools/vision"
  if [[ ! -f "${vision_src}/vision_encoder.py" ]]; then
    echo "[cluster-switch] FATAL: Missing ${vision_src}/vision_encoder.py" >&2
    exit 1
  fi
  tar -C "${vision_src}" -cf - . | ssh_node "${RANK1_HOST}" "tar -C ~/${TF_CACHE_SUBDIR}/vision -xf -"

  ssh_node "${RANK0_HOST}" "if [[ ! -s ~/${TF_STATE_SUBDIR}/rank-secret ]]; then (umask 077; head -c 32 /dev/urandom | base64 > ~/${TF_STATE_SUBDIR}/rank-secret); fi; chmod 600 ~/${TF_STATE_SUBDIR}/rank-secret"
  local secret_b64
  secret_b64="$(ssh_node "${RANK0_HOST}" "cat ~/${TF_STATE_SUBDIR}/rank-secret")"
  ssh_node "${RANK1_HOST}" "umask 077; printf '%s\n' '${secret_b64}' > ~/${TF_STATE_SUBDIR}/rank-secret && chmod 600 ~/${TF_STATE_SUBDIR}/rank-secret"

  scp -q -o ConnectTimeout=15 "${TF_PROJECT_DIR}/systemd/${TF_RANK0_UNIT}" "${RANK0_HOST}:~/.config/systemd/user/${TF_RANK0_UNIT}"
  scp -q -o ConnectTimeout=15 "${TF_PROJECT_DIR}/systemd/${TF_RANK1_UNIT}" "${RANK1_HOST}:~/.config/systemd/user/${TF_RANK1_UNIT}"
  ssh_node "${RANK0_HOST}" "systemctl --user daemon-reload"
  ssh_node "${RANK1_HOST}" "systemctl --user daemon-reload"
}

poll_health() {
  local host="$1"
  local port="$2"
  local unit_check="$3"
  local label="$4"
  local check_models="${5:-0}"
  local t0
  t0="$(date +%s)"
  local deadline=$(( t0 + READY_TIMEOUT_S ))
  echo "[cluster-switch] Waiting for ${label} http://127.0.0.1:${port}/health on ${host} (timeout ${READY_TIMEOUT_S}s)..."
  while (( $(date +%s) < deadline )); do
    local code mcode
    code="$(ssh_node "${host}" "curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:${port}/health 2>/dev/null || true")"
    code="${code:-000}"
    if [[ "${code}" == "200" ]]; then
      if [[ "${check_models}" == "1" ]]; then
        mcode="$(ssh_node "${host}" "curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:${port}/v1/models 2>/dev/null || true")"
        mcode="${mcode:-000}"
        if [[ "${mcode}" == "200" ]]; then
          local dt=$(( $(date +%s) - t0 ))
          echo "[cluster-switch] ${label} READY (HTTP 200 OK on :${port}/health and /v1/models in ${dt}s)."
          return 0
        fi
      else
        local dt=$(( $(date +%s) - t0 ))
        echo "[cluster-switch] ${label} READY (HTTP 200 OK on :${port}/health in ${dt}s)."
        return 0
      fi
    fi
    local ustate
    ustate="$(ssh_node "${host}" "systemctl --user is-active ${unit_check} 2>/dev/null || true")"
    if [[ "${ustate}" == "failed" ]]; then
      echo "[cluster-switch] FATAL: ${unit_check} on ${host} entered 'failed' state!" >&2
      ssh_node "${host}" "journalctl --user -u ${unit_check} -n 30 --no-pager || true" >&2
      return 1
    fi
    local dt=$(( $(date +%s) - t0 ))
    if (( dt > 0 && dt % 20 == 0 )); then
      echo "[cluster-switch]   ... ${dt}s elapsed (HTTP=${code}, unit=${ustate})"
    fi
    sleep 4
  done
  echo "[cluster-switch] FATAL: Timed out after ${READY_TIMEOUT_S}s waiting for ${label} on :${port}" >&2
  return 1
}

show_status() {
  local r0_tf r1_tf r0_v3 r1_v3 r0_qwen h_tf h_v3 h_qwen
  r0_tf="$(ssh_node "${RANK0_HOST}" "systemctl --user is-active ${TF_RANK0_UNIT} 2>/dev/null || true")"
  r1_tf="$(ssh_node "${RANK1_HOST}" "systemctl --user is-active ${TF_RANK1_UNIT} 2>/dev/null || true")"
  r0_v3="$(ssh_node "${RANK0_HOST}" "systemctl --user is-active ${V3_RANK0_UNIT} 2>/dev/null || true")"
  r1_v3="$(ssh_node "${RANK1_HOST}" "systemctl --user is-active ${V3_RANK1_UNIT} 2>/dev/null || true")"
  r0_qwen="$(ssh_node "${RANK0_HOST}" "systemctl --user is-active ${QWEN4_UNIT} 2>/dev/null || true")"

  h_tf="$(ssh_node "${RANK0_HOST}" "curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:${TF_PORT}/health 2>/dev/null || true")"
  h_v3="$(ssh_node "${RANK0_HOST}" "curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:${V3_PORT}/health 2>/dev/null || true")"
  h_qwen="$(ssh_node "${RANK0_HOST}" "curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:${QWEN4_PORT}/health 2>/dev/null || true")"
  h_tf="${h_tf:-000}"
  h_v3="${h_v3:-000}"
  h_qwen="${h_qwen:-000}"

  local mode="idle"
  if [[ "${h_tf}" == "200" ]]; then
    mode="dsv41-tf (2x Spark TP=2 TensorFold-Surgical Golden on :${TF_PORT})"
  elif [[ "${h_v3}" == "200" ]]; then
    mode="dsv41-v3 (2x Spark TP=2 Surgical V3 Golden on :${V3_PORT})"
  elif [[ "${h_qwen}" == "200" ]]; then
    mode="qwen4 (1x Spark Qwen4-V2.31 Golden on :${QWEN4_PORT})"
  elif [[ "${r0_tf}" == "active" || "${r1_tf}" == "active" ]]; then
    mode="dsv41-tf-starting"
  elif [[ "${r0_v3}" == "active" || "${r1_v3}" == "active" ]]; then
    mode="dsv41-v3-starting"
  elif [[ "${r0_qwen}" == "active" ]]; then
    mode="qwen4-starting"
  fi

  echo "=================================================================="
  echo "Cluster Mode : ${mode}"
  echo "Units (TF)   : ${RANK0_HOST}:${TF_RANK0_UNIT}=${r0_tf} | ${RANK1_HOST}:${TF_RANK1_UNIT}=${r1_tf}"
  echo "Units (V3)   : ${RANK0_HOST}:${V3_RANK0_UNIT}=${r0_v3} | ${RANK1_HOST}:${V3_RANK1_UNIT}=${r1_v3}"
  echo "Units (Qwen) : ${RANK0_HOST}:${QWEN4_UNIT}=${r0_qwen}"
  echo "Health HTTP  : Qwen4 :${QWEN4_PORT}=${h_qwen} | DSV41-V3 :${V3_PORT}=${h_v3} | DSV41-TF :${TF_PORT}=${h_tf}"
  echo "=================================================================="
  for h in "${RANK0_HOST}" "${RANK1_HOST}"; do
    echo "--- ${h} ---"
    ssh_node "${h}" "
      docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'
      awk '/MemAvailable:/{ma=\$2} /SwapTotal:/{st=\$2} /SwapFree:/{sf=\$2} END{printf \"RAM: MemAvailable=%.2f GiB | SwapUsed=%.1f MiB\\n\", ma/1048576.0, (st-sf)/1024.0}' /proc/meminfo
      nvidia-smi --query-gpu=name,temperature.gpu,power.draw,clocks.current.graphics --format=csv,noheader | awk '{print \"GPU: \" \$0}'
    "
  done
}

switch_to_dsv41_tf() {
  local t_start
  t_start="$(date +%s)"
  prepare_tf_runtime_and_units
  echo "[cluster-switch] Stopping conflicting modes (qwen4, dsv41-v3, prior dsv41-tf)..."
  stop_qwen4
  stop_dsv41_v3
  stop_dsv41_tf

  echo "[cluster-switch] Starting ${TF_RANK1_UNIT} (${RANK1_HOST}) & ${TF_RANK0_UNIT} (${RANK0_HOST})..."
  ssh_node "${RANK1_HOST}" "systemctl --user reset-failed ${TF_RANK1_UNIT} 2>/dev/null || true; systemctl --user start --no-block ${TF_RANK1_UNIT}"
  ssh_node "${RANK0_HOST}" "systemctl --user reset-failed ${TF_RANK0_UNIT} 2>/dev/null || true; systemctl --user start --no-block ${TF_RANK0_UNIT}"

  poll_health "${RANK0_HOST}" "${TF_PORT}" "${TF_RANK0_UNIT}" "TensorFold-Surgical-Golden" 1
  local total_dt=$(( $(date +%s) - t_start ))
  echo "[cluster-switch] Switch to dsv41-tf complete in ${total_dt}s."
  show_status
}

switch_to_dsv41_v3() {
  local t_start
  t_start="$(date +%s)"
  install_v3_units
  echo "[cluster-switch] Stopping conflicting modes (qwen4, dsv41-tf, prior dsv41-v3)..."
  stop_qwen4
  stop_dsv41_tf
  stop_dsv41_v3

  echo "[cluster-switch] Starting ${V3_RANK0_UNIT} (${RANK0_HOST}) & ${V3_RANK1_UNIT} (${RANK1_HOST})..."
  ssh_node "${RANK0_HOST}" "systemctl --user reset-failed ${V3_RANK0_UNIT} 2>/dev/null || true; systemctl --user start --no-block ${V3_RANK0_UNIT}"
  ssh_node "${RANK1_HOST}" "systemctl --user reset-failed ${V3_RANK1_UNIT} 2>/dev/null || true; systemctl --user start --no-block ${V3_RANK1_UNIT}"

  poll_health "${RANK0_HOST}" "${V3_PORT}" "${V3_RANK0_UNIT}" "DSV41-V3-Golden" 0
  local total_dt=$(( $(date +%s) - t_start ))
  echo "[cluster-switch] Switch to dsv41-v3 complete in ${total_dt}s."
  show_status
}

switch_to_qwen4() {
  local t_start
  t_start="$(date +%s)"
  echo "[cluster-switch] Stopping dual-node DSV41 modes (dsv41-tf, dsv41-v3) on ${RANK0_HOST} + ${RANK1_HOST}..."
  stop_dsv41_tf
  stop_dsv41_v3

  local msi_cnt
  msi_cnt="$(ssh_node "${RANK1_HOST}" "docker ps -q | wc -l")"
  if [[ "${msi_cnt}" != "0" ]]; then
    echo "[cluster-switch] WARN: ${msi_cnt} container(s) still running on ${RANK1_HOST}!" >&2
  else
    echo "[cluster-switch] Confirmed ${RANK1_HOST} idle (0 running containers)."
  fi

  echo "[cluster-switch] Starting ${QWEN4_UNIT} on ${RANK0_HOST}..."
  ssh_node "${RANK0_HOST}" "systemctl --user reset-failed ${QWEN4_UNIT} 2>/dev/null || true; systemctl --user start --no-block ${QWEN4_UNIT}"

  poll_health "${RANK0_HOST}" "${QWEN4_PORT}" "${QWEN4_UNIT}" "Qwen4-V2.31-Golden" 0
  local total_dt=$(( $(date +%s) - t_start ))
  echo "[cluster-switch] Switch to qwen4 complete in ${total_dt}s."
  show_status
}

cmd="${1:-status}"
case "${cmd}" in
  dsv41-tf)       switch_to_dsv41_tf ;;
  dsv41-v3|dsv41) switch_to_dsv41_v3 ;;
  qwen4)          switch_to_qwen4 ;;
  status)         show_status ;;
  *)
    echo "Usage: $0 {qwen4|dsv41-v3|dsv41-tf|status} (alias: dsv41 -> dsv41-v3)" >&2
    exit 2
    ;;
esac
