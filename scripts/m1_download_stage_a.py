#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M1 Direct Wired-LAN Multi-Connection Downloader (msi)
Apache License 2.0 (Clean-Room)

Downloads ONLY the Stage-A required shards directly onto msi internal NVMe from
https://hf-mirror.com (or HF_ENDPOINT) using multi-connection parallel HTTP Range
requests (zero traffic through laptop WiFi), with strict LFS SHA-256 verification
and atomic rename + resumable per-chunk state.

Strictly enforces the Clean-Room Apache-2.0 License Firewall:
  - Hard-blocks any path containing 'vllm-exl3' / 'vllm_exl3'.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

FORBIDDEN_SUBSTRINGS = ("vllm-exl3", "vllm_exl3")
DEFAULT_ENDPOINT = "https://hf-mirror.com"


def assert_clean_path(path: str) -> None:
    low = path.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in low:
            raise PermissionError(f"CLEAN-ROOM FIREWALL BLOCKED: {path}")


def build_stage_a_manifest(m0_manifests_dir: pathlib.Path, out_path: pathlib.Path) -> dict[str, Any]:
    """Build exact Stage-A file list with expected byte sizes & LFS SHA-256 OIDs from M0 receipts."""
    ds_api = json.loads((m0_manifests_dir / "deepseek_1214" / "repo_api_summary.json").read_text())
    ds_tree = json.loads((m0_manifests_dir / "deepseek_1214" / "tree_root.json").read_text())
    ds_enc = json.loads((m0_manifests_dir / "deepseek_1214" / "tree_encoding.json").read_text())

    db_api = json.loads((m0_manifests_dir / "diffbot_exl3_3bpw" / "repo_api_summary.json").read_text())
    db_tree = json.loads((m0_manifests_dir / "diffbot_exl3_3bpw" / "tree_root.json").read_text())

    ds_needed_shards = {f"model-{i:05d}-of-00048.safetensors" for i in (1, 2, 43, 44, 45, 46, 47, 48)}
    ds_needed_meta = {"LICENSE", "config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"}
    db_needed_shards = {f"model-{i:05d}-of-00048.safetensors" for i in range(3, 43)}
    db_needed_meta = {"LICENSE", "config.json", "model.safetensors.index.json"}

    entries: list[dict[str, Any]] = []

    def add_entry(group: str, repo_id: str, rev: str, item: dict[str, Any], is_lfs: bool, priority: int) -> None:
        path = item["path"]
        assert_clean_path(path)
        entries.append({
            "group": group,
            "repo_id": repo_id,
            "revision": rev,
            "path": path,
            "size": int(item["size"]),
            "sha256": item["oid"] if is_lfs else None,
            "is_lfs": is_lfs,
            "priority": priority,
        })

    for it in ds_tree:
        p = it["path"]
        if p in ds_needed_meta:
            add_entry("deepseek_1214", ds_api["repo_id"], ds_api["resolved_sha"], it, is_lfs=False, priority=0)
        elif p in ds_needed_shards:
            # Download small shards (01, 02, 43..46) first, then giant Engram shards (47, 48)
            prio = 1 if int(p.split("-")[1]) < 47 else 3
            add_entry("deepseek_1214", ds_api["repo_id"], ds_api["resolved_sha"], it, is_lfs=True, priority=prio)

    for it in ds_enc:
        if it.get("type") == "file":
            add_entry("deepseek_1214", ds_api["repo_id"], ds_api["resolved_sha"], it, is_lfs=False, priority=0)

    for it in db_tree:
        p = it["path"]
        if p in db_needed_meta:
            add_entry("diffbot_exl3_3bpw", db_api["repo_id"], db_api["resolved_sha"], it, is_lfs=False, priority=0)
        elif p in db_needed_shards:
            add_entry("diffbot_exl3_3bpw", db_api["repo_id"], db_api["resolved_sha"], it, is_lfs=True, priority=2)

    entries.sort(key=lambda e: (e["priority"], e["group"], e["path"]))
    total_bytes = sum(e["size"] for e in entries)
    manifest = {
        "deepseek_1214_sha": ds_api["resolved_sha"],
        "diffbot_exl3_3bpw_sha": db_api["resolved_sha"],
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 4),
        "files": entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def sha256_file(path: pathlib.Path, buf_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def resolve_cdn_url(endpoint: str, repo_id: str, rev: str, rel_path: str) -> str:
    assert_clean_path(rel_path)
    url = f"{endpoint.rstrip('/')}/{repo_id}/resolve/{rev}/{urllib.parse.quote(rel_path, safe='/')}"
    # Follow redirects to get direct CDN URL (expires after hours; refreshed on retry if needed)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "dsv41-surgical-v3-m1/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.geturl()
    except Exception:
        return url


def download_chunk(
    url_getter,
    fd: int,
    start: int,
    end: int,
    max_retries: int = 10,
) -> int:
    expected = end - start + 1
    for attempt in range(max_retries):
        try:
            url = url_getter(force_refresh=(attempt > 0 and attempt % 3 == 0))
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "dsv41-surgical-v3-m1/1.0",
                    "Range": f"bytes={start}-{end}",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status}")
                written = 0
                offset = start
                while written < expected:
                    buf = resp.read(min(1024 * 1024, expected - written))
                    if not buf:
                        break
                    os.pwrite(fd, buf, offset)
                    written += len(buf)
                    offset += len(buf)
                if written != expected:
                    raise RuntimeError(f"Short chunk read: {written} != {expected}")
                return expected
        except Exception as e:
            if attempt + 1 == max_retries:
                raise RuntimeError(f"Chunk [{start}-{end}] failed after {max_retries} retries: {e}") from e
            time.sleep(min(15.0, 0.75 * (1.6 ** attempt)))
    raise AssertionError("unreachable")


def download_file_parallel(
    entry: dict[str, Any],
    out_dir: pathlib.Path,
    endpoint: str,
    workers: int,
    chunk_bytes: int,
) -> dict[str, Any]:
    rel = entry["path"]
    assert_clean_path(rel)
    dst = out_dir / entry["group"] / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    expected_size = int(entry["size"])
    expected_sha = entry.get("sha256")

    # Already verified?
    if dst.exists() and dst.stat().st_size == expected_size:
        if expected_sha:
            got = sha256_file(dst)
            if got == expected_sha:
                print(f"[SKIP-VERIFIED] {entry['group']}/{rel} ({expected_size/1024**3:.3f} GiB) sha256={got[:12]}...", flush=True)
                return {
                    "group": entry["group"],
                    "path": rel,
                    "size": expected_size,
                    "sha256": got,
                    "status": "already_verified",
                    "elapsed_s": 0.0,
                    "avg_MBps": 0.0,
                }
            else:
                print(f"[CORRUPT-REDOWNLOAD] {entry['group']}/{rel} got={got[:12]} want={expected_sha[:12]}", flush=True)
                dst.unlink()
        else:
            print(f"[SKIP-EXISTS] {entry['group']}/{rel} ({expected_size:,} B)", flush=True)
            return {
                "group": entry["group"],
                "path": rel,
                "size": expected_size,
                "sha256": sha256_file(dst),
                "status": "already_exists",
                "elapsed_s": 0.0,
                "avg_MBps": 0.0,
            }

    t0 = time.monotonic()
    part = dst.with_suffix(dst.suffix + ".part")
    state_file = dst.with_suffix(dst.suffix + ".part.state.json")

    # Small files (< 2 * chunk_bytes): single request
    if expected_size <= 2 * chunk_bytes:
        url = f"{endpoint.rstrip('/')}/{entry['repo_id']}/resolve/{entry['revision']}/{urllib.parse.quote(rel, safe='/')}"
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "dsv41-surgical-v3-m1/1.0"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                if expected_size > 0 and len(data) != expected_size:
                    raise RuntimeError(f"Size mismatch {len(data)} != {expected_size}")
                part.write_bytes(data)
                break
            except Exception as e:
                if attempt == 5:
                    raise
                time.sleep(1.5 * (attempt + 1))
    else:
        # Multi-connection parallel Range download into pre-allocated .part file
        chunks: list[tuple[int, int, int]] = []
        idx = 0
        pos = 0
        while pos < expected_size:
            end = min(expected_size - 1, pos + chunk_bytes - 1)
            chunks.append((idx, pos, end))
            pos = end + 1
            idx += 1

        done_chunks: set[int] = set()
        if part.exists() and part.stat().st_size == expected_size and state_file.exists():
            try:
                st = json.loads(state_file.read_text())
                if st.get("size") == expected_size and st.get("chunk_bytes") == chunk_bytes:
                    done_chunks = set(st.get("done", []))
            except Exception:
                done_chunks = set()

        fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            if os.fstat(fd).st_size != expected_size:
                done_chunks.clear()
                os.ftruncate(fd, expected_size)
                try:
                    os.posix_fallocate(fd, 0, expected_size)
                except OSError:
                    pass

            pending = [c for c in chunks if c[0] not in done_chunks]
            url_lock = threading.Lock()
            cached_url = [resolve_cdn_url(endpoint, entry["repo_id"], entry["revision"], rel)]
            last_refresh = [time.monotonic()]

            def get_url(force_refresh: bool = False) -> str:
                with url_lock:
                    now = time.monotonic()
                    if force_refresh and (now - last_refresh[0] > 5.0):
                        cached_url[0] = resolve_cdn_url(endpoint, entry["repo_id"], entry["revision"], rel)
                        last_refresh[0] = now
                    return cached_url[0]

            bytes_done = sum((chunks[i][2] - chunks[i][1] + 1) for i in done_chunks)
            bytes_started = bytes_done
            last_log = [time.monotonic()]
            state_lock = threading.Lock()
            completed_since_save = [0]

            def save_state() -> None:
                tmp = state_file.with_suffix(".tmp")
                tmp.write_text(json.dumps({"size": expected_size, "chunk_bytes": chunk_bytes, "done": sorted(done_chunks)}))
                tmp.replace(state_file)

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(download_chunk, get_url, fd, s, e): (cid, s, e)
                    for cid, s, e in pending
                }
                for fut in concurrent.futures.as_completed(futs):
                    cid, s, e = futs[fut]
                    n = fut.result()
                    with state_lock:
                        done_chunks.add(cid)
                        bytes_done += n
                        completed_since_save[0] += 1
                        now = time.monotonic()
                        if completed_since_save[0] >= 16:
                            save_state()
                            completed_since_save[0] = 0
                        if now - last_log[0] >= 15.0 or bytes_done == expected_size:
                            elapsed = max(0.001, now - t0)
                            rate = (bytes_done - bytes_started) / elapsed / 1e6
                            pct = 100.0 * bytes_done / expected_size
                            print(
                                f"  [DL] {entry['group']}/{rel}: {pct:5.1f}% "
                                f"({bytes_done/1024**3:6.2f}/{expected_size/1024**3:6.2f} GiB) @ {rate:5.1f} MB/s",
                                flush=True,
                            )
                            last_log[0] = now
            save_state()
            os.fsync(fd)
        finally:
            os.close(fd)

    # Strict SHA-256 verification
    t_hash0 = time.monotonic()
    actual_sha = sha256_file(part)
    hash_s = time.monotonic() - t_hash0
    if expected_sha and actual_sha != expected_sha:
        raise RuntimeError(f"SHA-256 MISMATCH for {entry['group']}/{rel}: got {actual_sha}, expected {expected_sha}")

    part.replace(dst)
    if state_file.exists():
        state_file.unlink()
    elapsed = time.monotonic() - t0
    avg_mbps = expected_size / max(0.001, elapsed) / 1e6
    print(
        f"[VERIFIED] {entry['group']}/{rel} ({expected_size/1024**3:.3f} GiB) "
        f"sha256={actual_sha[:12]}... in {elapsed:.1f}s (hash {hash_s:.1f}s, eff {avg_mbps:.1f} MB/s)",
        flush=True,
    )
    return {
        "group": entry["group"],
        "path": rel,
        "size": expected_size,
        "sha256": actual_sha,
        "status": "downloaded_verified",
        "elapsed_s": round(elapsed, 2),
        "hash_s": round(hash_s, 2),
        "avg_MBps": round(avg_mbps, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Surgical V3-DSV41 M1 Direct Multi-Connection Stage-A Downloader")
    ap.add_argument("--build-manifest-from", type=pathlib.Path, help="Build download_manifest.json from M0 manifests dir and exit")
    ap.add_argument("--manifest", type=pathlib.Path, required=True, help="Path to download_manifest.json")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/home/jeff/models/dsv41-raw"))
    ap.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", DEFAULT_ENDPOINT))
    ap.add_argument("--workers", type=int, default=24, help="Concurrent HTTP Range streams per shard")
    ap.add_argument("--chunk-mb", type=int, default=16, help="HTTP Range chunk size in MiB")
    ap.add_argument("--receipt", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if args.build_manifest_from:
        m = build_stage_a_manifest(args.build_manifest_from, args.manifest)
        print(f"Built Stage-A download manifest: {m['file_count']} files, {m['total_gib']:.3f} GiB -> {args.manifest}")
        return 0

    manifest = json.loads(args.manifest.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = args.receipt or (args.out_dir / "download_receipt.json")
    chunk_bytes = args.chunk_mb * 1024 * 1024

    t_all = time.monotonic()
    results = []
    for i, entry in enumerate(manifest["files"], 1):
        print(f"\n[{i}/{len(manifest['files'])}] {entry['group']}/{entry['path']} ({entry['size']/1024**3:.3f} GiB)", flush=True)
        res = download_file_parallel(entry, args.out_dir, args.endpoint, args.workers, chunk_bytes)
        results.append(res)
        # Checkpoint receipt after every file
        receipt_path.write_text(json.dumps({
            "endpoint": args.endpoint,
            "workers": args.workers,
            "chunk_mb": args.chunk_mb,
            "completed_files": len(results),
            "total_files": len(manifest["files"]),
            "total_elapsed_s": round(time.monotonic() - t_all, 2),
            "files": results,
        }, indent=2))

    total_s = time.monotonic() - t_all
    total_bytes = sum(r["size"] for r in results)
    print(f"\nALL {len(results)} FILES DOWNLOADED & SHA-256 VERIFIED: {total_bytes/1024**3:.3f} GiB in {total_s/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
