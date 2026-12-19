#!/usr/bin/env bash
# Surgical V3-DSV41 — Milestone M0 Preflight Probe
# Apache License 2.0 (Clean-Room)
#
# Runs:
#   1. Read-only host baseline capture on asus & msi (clocks, thermals, RAM, swap, NVMe, CX7, qwen4 status)
#   2. Dual-Rail ConnectX-7 RoCEv2 RDMA floor (ib_write_lat & ib_write_bw @ 4K, 32K, 16M; single vs dual HCA)
#      - Strictly host RAM (<100 MiB), zero GPU allocation on asus, qwen4-35b-fp8 stays 100% undisturbed.
#   3. Internal NVMe O_DIRECT + io_uring fio benchmark (QD=1, 32, 128, 512; randread 4K & seq read 1M)
#      - Heavy 16 GiB benchmark on msi; optional lightweight read-only check on existing file on asus.
#
# Usage:
#   ./m0_preflight_probe.sh [--phase all|baseline|rdma|nvme] [--receipt-dir PATH]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RECEIPT_DIR="${PROJECT_DIR}/reports/receipts/m0"
PHASE="all"
BASELINE_TAG="pre"
ASUS_HOST="${ASUS_HOST:-asus}"
MSI_HOST="${MSI_HOST:-msi}"
ASUS_IP_R1="10.1.1.10"
ASUS_IP_R2="10.1.2.10"
MSI_IP_R1="10.1.1.11"
MSI_IP_R2="10.1.2.11"
HCA_R1="rocep1s0f1"
HCA_R2="roceP2p1s0f1"
GID_IDX="3"
X925_CPUS="5-9,15-19"
ASUS_RO_FILE="/home/jeff/models/Qwen4-35B-A3B-FP8-uncensored/model-00032-of-00033.safetensors"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --tag) BASELINE_TAG="$2"; shift 2 ;;
    --receipt-dir) RECEIPT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$RECEIPT_DIR"

collect_host_baseline() {
  local tag="$1"
  echo "[M0][baseline] Capturing host baseline (${tag}) on ${ASUS_HOST} (RO) and ${MSI_HOST}..."
  python3 - "$ASUS_HOST" "$MSI_HOST" "$RECEIPT_DIR/host_baseline_${tag}.json" <<'PYEOF'
import json, subprocess, sys, datetime

asus_host, msi_host, out_path = sys.argv[1], sys.argv[2], sys.argv[3]

PROBE_CMD = r"""
python3 - <<'INNER'
import json, os, subprocess, pathlib

def sh(cmd):
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    return p.stdout.strip()

meminfo = {}
for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
    k, v = line.split(":", 1)
    meminfo[k.strip()] = int(v.strip().split()[0])  # kB

swaps = []
for line in pathlib.Path("/proc/swaps").read_text().splitlines()[1:]:
    parts = line.split()
    if len(parts) >= 5:
        swaps.append({"filename": parts[0], "type": parts[1], "size_kb": int(parts[2]), "used_kb": int(parts[3]), "prio": int(parts[4])})

swap_procs = []
for p in pathlib.Path("/proc").iterdir():
    if not p.name.isdigit():
        continue
    try:
        st = (p / "status").read_text()
        for line in st.splitlines():
            if line.startswith("VmSwap:"):
                kb = int(line.split()[1])
                if kb > 0:
                    comm = (p / "comm").read_text().strip()
                    swap_procs.append({"pid": int(p.name), "comm": comm, "vm_swap_kb": kb})
                break
    except Exception:
        pass
swap_procs.sort(key=lambda x: -x["vm_swap_kb"])

gpu_csv = sh("nvidia-smi --query-gpu=name,driver_version,clocks.gr,clocks.max.gr,clocks.sm,temperature.gpu,power.draw,pstate --format=csv,noheader,nounits")
gpu_fields = [x.strip() for x in gpu_csv.split(",")] if gpu_csv else []
gpu_procs = sh("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader")

df_home = sh("df -B1 /home/jeff | tail -1").split()
containers = sh("docker ps --format '{{.Names}}|{{.Image}}|{{.Status}}'")

gids = {}
for hca in ("rocep1s0f1", "roceP2p1s0f1"):
    try:
        gids[hca] = {
            "gid3": pathlib.Path(f"/sys/class/infiniband/{hca}/ports/1/gids/3").read_text().strip(),
            "gid3_type": pathlib.Path(f"/sys/class/infiniband/{hca}/ports/1/gid_attrs/types/3").read_text().strip(),
            "rate": pathlib.Path(f"/sys/class/infiniband/{hca}/ports/1/rate").read_text().strip(),
            "state": pathlib.Path(f"/sys/class/infiniband/{hca}/ports/1/state").read_text().strip(),
        }
    except Exception as e:
        gids[hca] = {"error": str(e)}

mtus = {}
for iface in ("enp1s0f1np1", "enP2p1s0f1np1"):
    try:
        mtus[iface] = int(pathlib.Path(f"/sys/class/net/{iface}/mtu").read_text().strip())
    except Exception as e:
        mtus[iface] = str(e)

out = {
    "hostname": sh("hostname"),
    "kernel": sh("uname -r"),
    "arch": sh("uname -m"),
    "meminfo_kb": {k: meminfo.get(k) for k in ("MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached", "SwapTotal", "SwapFree", "SwapCached")},
    "swap_used_kb": meminfo.get("SwapTotal", 0) - meminfo.get("SwapFree", 0),
    "swaps": swaps,
    "top_swap_procs": swap_procs[:15],
    "gpu": {
        "name": gpu_fields[0] if len(gpu_fields) > 0 else "",
        "driver_version": gpu_fields[1] if len(gpu_fields) > 1 else "",
        "clock_gr_mhz": int(gpu_fields[2]) if len(gpu_fields) > 2 and gpu_fields[2].isdigit() else gpu_fields[2:3],
        "clock_max_gr_mhz": int(gpu_fields[3]) if len(gpu_fields) > 3 and gpu_fields[3].isdigit() else gpu_fields[3:4],
        "clock_sm_mhz": int(gpu_fields[4]) if len(gpu_fields) > 4 and gpu_fields[4].isdigit() else gpu_fields[4:5],
        "temp_c": int(gpu_fields[5]) if len(gpu_fields) > 5 and gpu_fields[5].isdigit() else gpu_fields[5:6],
        "power_w": gpu_fields[6] if len(gpu_fields) > 6 else "",
        "pstate": gpu_fields[7] if len(gpu_fields) > 7 else "",
        "compute_apps": [x for x in gpu_procs.splitlines() if x.strip()],
    },
    "nvme_home": {
        "filesystem": df_home[0] if len(df_home) > 0 else "",
        "total_bytes": int(df_home[1]) if len(df_home) > 1 else 0,
        "used_bytes": int(df_home[2]) if len(df_home) > 2 else 0,
        "avail_bytes": int(df_home[3]) if len(df_home) > 3 else 0,
    },
    "cx7_gids": gids,
    "cx7_mtus": mtus,
    "docker_running": [x for x in containers.splitlines() if x.strip()],
}
print(json.dumps(out))
INNER
"""

result = {
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "hosts": {},
}
for label, host in (("asus", asus_host), ("msi", msi_host)):
    p = subprocess.run(["ssh", "-o", "ConnectTimeout=10", host, PROBE_CMD], text=True, capture_output=True, check=True)
    result["hosts"][label] = json.loads(p.stdout)

with open(out_path, "w") as f:
    json.dump(result, f, indent=2)
print(f"Wrote {out_path}")
for label in ("asus", "msi"):
    h = result["hosts"][label]
    print(f"  {label} ({h['hostname']}): clock={h['gpu']['clock_gr_mhz']}MHz temp={h['gpu']['temp_c']}C "
          f"MemAvail={h['meminfo_kb']['MemAvailable']/1048576:.2f}GiB SwapUsed={h['swap_used_kb']/1024:.1f}MiB "
          f"NVMeFree={h['nvme_home']['avail_bytes']/1024**3:.1f}GiB containers={len(h['docker_running'])}")
PYEOF
}

run_rdma_floor() {
  echo "[M0][rdma] Running Dual-Rail CX7 RoCEv2 floor (${ASUS_HOST} <-> ${MSI_HOST}, GID=${GID_IDX})..."
  local rdma_dir="${RECEIPT_DIR}/rdma"
  mkdir -p "$rdma_dir"

  # 1. ib_write_lat on Rail 1 and Rail 2 for 4096, 32768, 16777216
  for pair in "r1:${HCA_R1}:${ASUS_IP_R1}:18515" "r2:${HCA_R2}:${ASUS_IP_R2}:18516"; do
    IFS=":" read -r rname hca ip port <<< "$pair"
    for sz in 4096 32768 16777216; do
      local iters=5000
      [[ "$sz" -ge 16777216 ]] && iters=500
      echo "  [lat] ${rname} (${hca}) size=${sz} iters=${iters}"
      ssh -f "$ASUS_HOST" "taskset -c ${X925_CPUS} ib_write_lat -d ${hca} -x ${GID_IDX} -s ${sz} -n ${iters} -p ${port} >/dev/null 2>&1"
      sleep 0.6
      ssh "$MSI_HOST" "taskset -c ${X925_CPUS} ib_write_lat -d ${hca} -x ${GID_IDX} -s ${sz} -n ${iters} -p ${port} ${ip}" \
        | tee "${rdma_dir}/lat_${rname}_${sz}.txt" | tail -n 3
      sleep 0.4
    done
  done

  # 2. Single-rail ib_write_bw on Rail 1 and Rail 2 for 4096, 32768, 16777216
  for pair in "r1:${HCA_R1}:${ASUS_IP_R1}:18525" "r2:${HCA_R2}:${ASUS_IP_R2}:18526"; do
    IFS=":" read -r rname hca ip port <<< "$pair"
    for sz in 4096 32768 16777216; do
      echo "  [bw-single] ${rname} (${hca}) size=${sz}"
      ssh -f "$ASUS_HOST" "taskset -c ${X925_CPUS} ib_write_bw -d ${hca} -x ${GID_IDX} -s ${sz} -D 5 -q 4 --report_gbits -p ${port} >/dev/null 2>&1"
      sleep 0.6
      ssh "$MSI_HOST" "taskset -c ${X925_CPUS} ib_write_bw -d ${hca} -x ${GID_IDX} -s ${sz} -D 5 -q 4 --report_gbits -p ${port} ${ip}" \
        | tee "${rdma_dir}/bw_single_${rname}_${sz}.txt" | tail -n 3
      sleep 0.5
    done
  done

  # 3. Dual-rail simultaneous ib_write_bw for 4096, 32768, 16777216
  for sz in 4096 32768 16777216; do
    echo "  [bw-dual] ${HCA_R1} + ${HCA_R2} simultaneous size=${sz}"
    ssh -f "$ASUS_HOST" "taskset -c 5-9 ib_write_bw -d ${HCA_R1} -x ${GID_IDX} -s ${sz} -D 8 -q 4 --report_gbits -p 18535 >/dev/null 2>&1"
    ssh -f "$ASUS_HOST" "taskset -c 15-19 ib_write_bw -d ${HCA_R2} -x ${GID_IDX} -s ${sz} -D 8 -q 4 --report_gbits -p 18536 >/dev/null 2>&1"
    sleep 0.8
    ssh "$MSI_HOST" "taskset -c 5-9 ib_write_bw -d ${HCA_R1} -x ${GID_IDX} -s ${sz} -D 8 -q 4 --report_gbits -p 18535 ${ASUS_IP_R1}" \
      > "${rdma_dir}/bw_dual_r1_${sz}.txt" &
    local pid1=$!
    ssh "$MSI_HOST" "taskset -c 15-19 ib_write_bw -d ${HCA_R2} -x ${GID_IDX} -s ${sz} -D 8 -q 4 --report_gbits -p 18536 ${ASUS_IP_R2}" \
      > "${rdma_dir}/bw_dual_r2_${sz}.txt" &
    local pid2=$!
    wait "$pid1" "$pid2"
    echo "    Rail 1:" && tail -n 3 "${rdma_dir}/bw_dual_r1_${sz}.txt"
    echo "    Rail 2:" && tail -n 3 "${rdma_dir}/bw_dual_r2_${sz}.txt"
    sleep 0.5
  done

  # Parse all RDMA receipts into structured JSON
  python3 - "$rdma_dir" "$RECEIPT_DIR/rdma_cx7_summary.json" <<'PYEOF'
import json, pathlib, re, sys

rdma_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])

def parse_lat(path):
    txt = path.read_text()
    for line in txt.splitlines():
        m = re.match(r"^\s*(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$", line)
        if m:
            return {
                "bytes": int(m.group(1)),
                "iterations": int(m.group(2)),
                "t_min_us": float(m.group(3)),
                "t_max_us": float(m.group(4)),
                "t_typical_us": float(m.group(5)),
                "t_avg_us": float(m.group(6)),
                "t_stdev_us": float(m.group(7)),
                "t_p99_us": float(m.group(8)),
                "t_p999_us": float(m.group(9)),
            }
    return {"error": "parse_failed", "raw_tail": txt.splitlines()[-5:]}

def parse_bw(path):
    txt = path.read_text()
    for line in txt.splitlines():
        m = re.match(r"^\s*(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$", line)
        if m:
            gbps = float(m.group(4))
            return {
                "bytes": int(m.group(1)),
                "iterations": int(m.group(2)),
                "bw_peak_gbps": float(m.group(3)),
                "bw_avg_gbps": gbps,
                "bw_avg_GBps": round(gbps / 8.0, 3),
                "msg_rate_mpps": float(m.group(5)),
            }
    return {"error": "parse_failed", "raw_tail": txt.splitlines()[-5:]}

summary = {"latency": {}, "bw_single": {}, "bw_dual": {}}
for r in ("r1", "r2"):
    summary["latency"][r] = {}
    summary["bw_single"][r] = {}
    for sz in ("4096", "32768", "16777216"):
        p_lat = rdma_dir / f"lat_{r}_{sz}.txt"
        if p_lat.exists():
            summary["latency"][r][sz] = parse_lat(p_lat)
        p_bw = rdma_dir / f"bw_single_{r}_{sz}.txt"
        if p_bw.exists():
            summary["bw_single"][r][sz] = parse_bw(p_bw)

for sz in ("4096", "32768", "16777216"):
    p1 = rdma_dir / f"bw_dual_r1_{sz}.txt"
    p2 = rdma_dir / f"bw_dual_r2_{sz}.txt"
    if p1.exists() and p2.exists():
        d1, d2 = parse_bw(p1), parse_bw(p2)
        agg = round(d1.get("bw_avg_gbps", 0) + d2.get("bw_avg_gbps", 0), 2)
        summary["bw_dual"][sz] = {
            "r1": d1,
            "r2": d2,
            "aggregate_gbps": agg,
            "aggregate_GBps": round(agg / 8.0, 3),
        }

out_path.write_text(json.dumps(summary, indent=2))
print(f"Wrote {out_path}")
for sz, d in summary["bw_dual"].items():
    print(f"  Dual-Rail {int(sz):>8d} B: {d['aggregate_gbps']:.2f} Gb/s ({d['aggregate_GBps']:.2f} GB/s)")
PYEOF
}

run_nvme_fio() {
  echo "[M0][nvme] Running O_DIRECT + io_uring fio floor on ${MSI_HOST} (heavy) and ${ASUS_HOST} (light RO)..."
  local fio_dir="${RECEIPT_DIR}/nvme_fio"
  mkdir -p "$fio_dir"

  # Heavy 16 GiB test on msi using user-space extracted fio 3.36 + liburing2
  ssh "$MSI_HOST" bash -s <<'REMOTEMSI' > "${fio_dir}/msi_fio_all.json"
set -euo pipefail
TOOLS=/home/jeff/tmp/m0_fio_tools/root
export LD_LIBRARY_PATH="${TOOLS}/usr/lib/aarch64-linux-gnu:${TOOLS}/usr/lib/aarch64-linux-gnu/ceph"
FIO="${TOOLS}/usr/bin/fio"
TESTFILE="/home/jeff/tmp/m0_nvme_16g.bin"
trap 'rm -f "$TESTFILE"' EXIT

# Pre-allocate & populate 16 GiB via O_DIRECT (zero page-cache pollution)
taskset -c 5-9,15-19 "$FIO" --name=prep --filename="$TESTFILE" --size=16G --rw=write --bs=1M --direct=1 --ioengine=io_uring --iodepth=64 --output-format=json >/dev/null

echo "{"
echo '  "host": "msi",'
echo '  "file_size_gib": 16,'
echo '  "tests": {'
first=1
for mode in "randread:4k" "read:1m"; do
  IFS=":" read -r rw bs <<< "$mode"
  for qd in 1 32 128 512; do
    key="${rw}_${bs}_qd${qd}_j1"
    [[ $first -eq 0 ]] && echo ","
    first=0
    printf '    "%s": ' "$key"
    taskset -c 5-9,15-19 "$FIO" \
      --name="$key" --filename="$TESTFILE" --readonly --direct=1 --ioengine=io_uring \
      --rw="$rw" --bs="$bs" --iodepth="$qd" --numjobs=1 --time_based --runtime=8 \
      --lat_percentiles=1 --percentile_list=50:95:99:99.9 --output-format=json
  done
done
# Also test 4 jobs x QD128 (=512 total queue depth) for multi-ring peak random 4K
echo ","
printf '    "randread_4k_qd128_j4": '
taskset -c 5-9,15-19 "$FIO" \
  --name="randread_4k_qd128_j4" --filename="$TESTFILE" --readonly --direct=1 --ioengine=io_uring \
  --rw=randread --bs=4k --iodepth=128 --numjobs=4 --group_reporting --time_based --runtime=8 \
  --lat_percentiles=1 --percentile_list=50:95:99:99.9 --output-format=json
echo ""
echo "  }"
echo "}"
REMOTEMSI
  echo "  Saved ${fio_dir}/msi_fio_all.json"

  # Lightweight read-only check on existing 3.8 GiB file on asus (0 writes, O_DIRECT, 4s per QD)
  # Uses ephemeral user-space fio bundle copied into /tmp and immediately cleaned up.
  if ssh "$ASUS_HOST" "test -r '${ASUS_RO_FILE}'"; then
    echo "  Running lightweight read-only O_DIRECT fio check on ${ASUS_HOST} (${ASUS_RO_FILE})..."
    ssh "$MSI_HOST" "tar -C /home/jeff/tmp/m0_fio_tools -czf - root" | ssh "$ASUS_HOST" "mkdir -p /tmp/m0_ro_fio && tar -C /tmp/m0_ro_fio -xzf -"
    ssh "$ASUS_HOST" "RO_FILE='${ASUS_RO_FILE}' bash -s" <<'REMOTEASUS' > "${fio_dir}/asus_fio_ro.json"
set -euo pipefail
TOOLS=/tmp/m0_ro_fio/root
export LD_LIBRARY_PATH="${TOOLS}/usr/lib/aarch64-linux-gnu:${TOOLS}/usr/lib/aarch64-linux-gnu/ceph"
FIO="${TOOLS}/usr/bin/fio"
trap 'rm -rf /tmp/m0_ro_fio' EXIT

echo "{"
echo '  "host": "asus",'
echo "  \"file\": \"${RO_FILE}\","
echo '  "mode": "strict_readonly_odirect",'
echo '  "tests": {'
first=1
for mode in "randread:4k" "read:1m"; do
  IFS=":" read -r rw bs <<< "$mode"
  for qd in 1 32 128 512; do
    key="${rw}_${bs}_qd${qd}_j1"
    [[ $first -eq 0 ]] && echo ","
    first=0
    printf '    "%s": ' "$key"
    taskset -c 5-9,15-19 "$FIO" \
      --name="$key" --filename="$RO_FILE" --readonly --direct=1 --ioengine=io_uring \
      --rw="$rw" --bs="$bs" --iodepth="$qd" --numjobs=1 --time_based --runtime=4 \
      --lat_percentiles=1 --percentile_list=50:95:99:99.9 --output-format=json
  done
done
echo ""
echo "  }"
echo "}"
REMOTEASUS
    echo "  Saved ${fio_dir}/asus_fio_ro.json"
  fi

  # Summarize fio receipts
  python3 - "$fio_dir" "$RECEIPT_DIR/nvme_fio_summary.json" <<'PYEOF'
import json, pathlib, sys

fio_dir = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
summary = {}

for fname in ("msi_fio_all.json", "asus_fio_ro.json"):
    p = fio_dir / fname
    if not p.exists():
        continue
    raw = json.loads(p.read_text())
    host = raw["host"]
    summary[host] = {}
    for k, v in raw["tests"].items():
        job = v["jobs"][0]["read"]
        clat = job["clat_ns"]
        pct = clat.get("percentile", {})
        summary[host][k] = {
            "iops": round(job["iops"], 1),
            "bw_MBps": round(job["bw_bytes"] / 1e6, 2),
            "bw_MiBps": round(job["bw_bytes"] / (1024**2), 2),
            "bw_GBps": round(job["bw_bytes"] / 1e9, 3),
            "clat_mean_us": round(clat["mean"] / 1000.0, 2),
            "clat_p50_us": round(pct.get("50.000000", 0) / 1000.0, 2),
            "clat_p99_us": round(pct.get("99.000000", 0) / 1000.0, 2),
            "clat_p999_us": round(pct.get("99.900000", 0) / 1000.0, 2),
        }

out_path.write_text(json.dumps(summary, indent=2))
print(f"Wrote {out_path}")
for host, tests in summary.items():
    print(f"=== NVMe summary: {host} ===")
    for k, m in tests.items():
        print(f"  {k:<22s} IOPS={m['iops']:>10.1f}  BW={m['bw_GBps']:>6.3f} GB/s  clat mean={m['clat_mean_us']:>7.1f}us p99={m['clat_p99_us']:>7.1f}us")
PYEOF
}

case "$PHASE" in
  baseline) collect_host_baseline "$BASELINE_TAG" ;;
  rdma) run_rdma_floor ;;
  nvme) run_nvme_fio ;;
  all)
    collect_host_baseline "pre"
    run_rdma_floor
    run_nvme_fio
    collect_host_baseline "post"
    ;;
  *) echo "Unknown phase: $PHASE" >&2; exit 2 ;;
esac
