#!/usr/bin/env bash
# Surgical V3-DSV41 — Milestone M1 Sequential Wired-LAN NAS Cold Backup (msi -> nas-lan NFS)
# Apache License 2.0 (Clean-Room)
#
# Sequentially archives verified raw shards and/or finished TP=2 packs from msi NVMe
# to 192.168.1.196:/volume1/Llamas/DeepSeek-V4.1-Flash-1214/ (/mnt/llamas/...) over wired LAN.
# Strictly sequential (1 stream at a time, --whole-file) to avoid Synology HDD head thrashing.
# ZERO bytes traverse the omarchy laptop WiFi.

set -euo pipefail

SRC_DIR="${1:?Usage: $0 <src_dir> <nas_subdir> [receipt_json]}"
NAS_SUBDIR="${2:?Usage: $0 <src_dir> <nas_subdir> [receipt_json]}"
RECEIPT_JSON="${3:-}"
NAS_BASE="/mnt/llamas/DeepSeek-V4.1-Flash-1214"
DST_DIR="${NAS_BASE}/${NAS_SUBDIR}"

mkdir -p "$DST_DIR"
T0=$(date +%s)
echo "[nas-backup] Sequential wired-LAN archive: ${SRC_DIR} -> ${DST_DIR}"
# Strictly sequential single-stream rsync (--whole-file, no compression overhead on binary tensors)
rsync -rlt --no-perms --no-owner --no-group --whole-file --inplace --info=progress2 --exclude='*.part' --exclude='*.tmp' --exclude='*.state.json' \
  "${SRC_DIR%/}/" "${DST_DIR%/}/"
T1=$(date +%s)
ELAPSED=$((T1 - T0))
BYTES=$(du -sb "$SRC_DIR" | awk '{print $1}')
echo "[nas-backup] Complete: ${BYTES} bytes in ${ELAPSED}s -> ${DST_DIR}"

if [[ -n "$RECEIPT_JSON" ]]; then
  python3 - "$SRC_DIR" "$DST_DIR" "$BYTES" "$ELAPSED" "$RECEIPT_JSON" <<'PYEOF'
import json, pathlib, sys
src, dst, nb, sec, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), max(1, int(sys.argv[4])), pathlib.Path(sys.argv[5])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({
    "source": src,
    "destination": dst,
    "bytes": nb,
    "gib": round(nb / 1024**3, 4),
    "elapsed_s": sec,
    "avg_MBps": round(nb / sec / 1e6, 2),
}, indent=2))
PYEOF
fi
