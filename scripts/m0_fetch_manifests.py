#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M0 Metadata-Only Manifest & Safetensors Header Fetcher
Apache License 2.0 (Clean-Room)

Downloads ONLY small JSON metadata files, DeepSeek-V4.1 encoding/ files, and
safetensors binary header metadata via HTTP Range requests (first 8 bytes + JSON
header length). Downloads ZERO multi-GB weight payloads.

Strictly enforces the Clean-Room Apache-2.0 License Firewall:
  - Refuses any path containing 'vllm-exl3' or AGPL-3.0 directories.
"""

from __future__ import annotations

import concurrent.futures
import json
import pathlib
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

REPOS = {
    "deepseek_1214": {
        "repo_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "revision": "1589ebaad349c28fa53ee02584ff0b48c1728522",
        "fetch_encoding": True,
    },
    "diffbot_exl3_3bpw": {
        "repo_id": "diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000",
        "revision": "main",
        "fetch_encoding": False,
    },
    "libertaida_nvfp4": {
        "repo_id": "LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4",
        "revision": "main",
        "fetch_encoding": False,
    },
}

FORBIDDEN_PATH_SUBSTRINGS = ("vllm-exl3", "vllm_exl3")
DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F4": 0.5,
}


def assert_clean_room_path(path: str) -> None:
    low = path.lower()
    for bad in FORBIDDEN_PATH_SUBSTRINGS:
        if bad in low:
            raise PermissionError(f"CLEAN-ROOM FIREWALL BLOCKED FORBIDDEN PATH: {path}")


def http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 30) -> tuple[bytes, dict[str, str]]:
    assert_clean_room_path(url)
    req_headers = {"User-Agent": "dsv41-surgical-v3-m0/1.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(), dict(resp.headers.items())


def hf_api_tree(repo_id: str, revision: str, subpath: str = "") -> list[dict[str, Any]]:
    encoded_rev = urllib.parse.quote(revision, safe="")
    base = f"https://huggingface.co/api/models/{repo_id}/tree/{encoded_rev}"
    if subpath:
        assert_clean_room_path(subpath)
        base = f"{base}/{urllib.parse.quote(subpath, safe='/')}"
    data, _ = http_get(base)
    items = json.loads(data.decode("utf-8"))
    # Filter out any forbidden paths immediately so they are never even inspected
    return [it for it in items if all(b not in it.get("path", "").lower() for b in FORBIDDEN_PATH_SUBSTRINGS)]


def hf_resolve_url(repo_id: str, revision: str, filepath: str) -> str:
    assert_clean_room_path(filepath)
    return f"https://huggingface.co/{repo_id}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(filepath, safe='/')}"


def fetch_safetensors_header(repo_id: str, revision: str, filepath: str) -> dict[str, Any]:
    url = hf_resolve_url(repo_id, revision, filepath)
    # Step 1: fetch first 8 bytes (little-endian uint64 header length)
    raw8, hdrs = http_get(url, headers={"Range": "bytes=0-7"})
    if len(raw8) < 8:
        raise RuntimeError(f"Short read ({len(raw8)}B) on {filepath}")
    header_len = struct.unpack("<Q", raw8[:8])[0]
    if header_len > 64 * 1024 * 1024:
        raise RuntimeError(f"Suspicious safetensors header length {header_len} for {filepath}")
    # Extract total file size from Content-Range if available
    content_range = hdrs.get("Content-Range") or hdrs.get("content-range") or ""
    total_size = int(content_range.split("/")[-1]) if "/" in content_range and content_range.split("/")[-1].isdigit() else None

    # Step 2: fetch exact JSON header bytes [8, 8 + header_len - 1]
    raw_json, _ = http_get(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"})
    header = json.loads(raw_json.decode("utf-8"))
    return {
        "file": filepath,
        "file_size_bytes": total_size,
        "header_len_bytes": header_len,
        "data_base_offset": 8 + header_len,
        "metadata": header.get("__metadata__", {}),
        "tensors": {k: v for k, v in header.items() if k != "__metadata__"},
    }


def fetch_repo_metadata(key: str, spec: dict[str, Any], out_root: pathlib.Path) -> dict[str, Any]:
    repo_id = spec["repo_id"]
    revision = spec["revision"]
    repo_dir = out_root / key
    repo_dir.mkdir(parents=True, exist_ok=True)

    print(f"[M0][hf] Inspecting repo metadata: {repo_id}@{revision}")
    # Get commit sha from model API
    api_raw, _ = http_get(f"https://huggingface.co/api/models/{repo_id}/revision/{urllib.parse.quote(revision, safe='')}")
    api_meta = json.loads(api_raw.decode("utf-8"))
    resolved_sha = api_meta.get("sha", revision)
    (repo_dir / "repo_api_summary.json").write_text(json.dumps({
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_sha": resolved_sha,
        "lastModified": api_meta.get("lastModified"),
        "license": api_meta.get("cardData", {}).get("license") if isinstance(api_meta.get("cardData"), dict) else None,
        "tags": api_meta.get("tags", []),
    }, indent=2))

    tree = hf_api_tree(repo_id, resolved_sha)
    tree_summary = []
    safetensor_files = []
    meta_files_to_fetch = []

    for item in tree:
        p = item.get("path", "")
        t = item.get("type", "")
        sz = item.get("size", 0)
        lfs = item.get("lfs", {})
        tree_summary.append({
            "path": p,
            "type": t,
            "size": lfs.get("size", sz) if isinstance(lfs, dict) and lfs else sz,
            "oid": lfs.get("oid") if isinstance(lfs, dict) and lfs else item.get("oid"),
        })
        if t == "file" and p.endswith(".safetensors"):
            safetensor_files.append(p)
        elif t == "file" and (
            p.endswith(".json")
            or p in ("LICENSE", "NOTICE")
        ) and sz < 25 * 1024 * 1024:
            meta_files_to_fetch.append(p)

    (repo_dir / "tree_root.json").write_text(json.dumps(tree_summary, indent=2))

    # Fetch small JSON metadata files
    for mf in meta_files_to_fetch:
        url = hf_resolve_url(repo_id, resolved_sha, mf)
        try:
            content, _ = http_get(url)
            dst = repo_dir / mf
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(content)
            print(f"  fetched {key}/{mf} ({len(content):,} B)")
        except Exception as e:
            print(f"  WARN: failed to fetch {key}/{mf}: {e}", file=sys.stderr)

    # Optionally fetch encoding/ directory (DeepSeek-V4.1-Flash-1214 only, MIT)
    if spec.get("fetch_encoding"):
        for sub in ("encoding",):
            if any(x["path"] == sub and x["type"] == "directory" for x in tree):
                sub_tree = hf_api_tree(repo_id, resolved_sha, sub)
                (repo_dir / f"tree_{sub}.json").write_text(json.dumps(sub_tree, indent=2))
                for it in sub_tree:
                    if it.get("type") == "file" and it.get("size", 0) < 10 * 1024 * 1024:
                        fp = it["path"]
                        content, _ = http_get(hf_resolve_url(repo_id, resolved_sha, fp))
                        dst = repo_dir / fp
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(content)
                        print(f"  fetched {key}/{fp} ({len(content):,} B)")

    # Fetch safetensors headers in parallel via HTTP Range requests (metadata only!)
    safetensor_files.sort()
    print(f"  fetching {len(safetensor_files)} safetensors headers via HTTP Range for {key}...")
    headers_map: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {
            ex.submit(fetch_safetensors_header, repo_id, resolved_sha, sf): sf
            for sf in safetensor_files
        }
        for fut in concurrent.futures.as_completed(futs):
            sf = futs[fut]
            headers_map[sf] = fut.result()

    # Order deterministically and compute summary stats
    ordered_headers = {k: headers_map[k] for k in sorted(headers_map.keys())}
    total_file_bytes = 0
    total_tensor_bytes = 0
    total_tensors = 0
    dtype_bytes: dict[str, int] = {}
    for sf, info in ordered_headers.items():
        if info["file_size_bytes"]:
            total_file_bytes += info["file_size_bytes"]
        for tname, tmeta in info["tensors"].items():
            total_tensors += 1
            offs = tmeta["data_offsets"]
            nbytes = offs[1] - offs[0]
            total_tensor_bytes += nbytes
            dt = tmeta["dtype"]
            dtype_bytes[dt] = dtype_bytes.get(dt, 0) + nbytes

    (repo_dir / "safetensors_headers.json").write_text(json.dumps(ordered_headers, indent=2))
    summary = {
        "key": key,
        "repo_id": repo_id,
        "resolved_sha": resolved_sha,
        "num_safetensors_shards": len(ordered_headers),
        "num_tensors": total_tensors,
        "total_file_bytes": total_file_bytes,
        "total_file_gib": round(total_file_bytes / (1024**3), 4),
        "total_tensor_bytes": total_tensor_bytes,
        "total_tensor_gib": round(total_tensor_bytes / (1024**3), 4),
        "dtype_bytes": dtype_bytes,
        "dtype_gib": {k: round(v / (1024**3), 4) for k, v in sorted(dtype_bytes.items())},
    }
    (repo_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  DONE {key}: {len(ordered_headers)} shards, {total_tensors:,} tensors, "
          f"{summary['total_tensor_gib']:.3f} GiB tensor payload, dtypes={summary['dtype_gib']}")
    return summary


def main() -> int:
    out_root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else (
        pathlib.Path(__file__).resolve().parent.parent / "reports" / "receipts" / "m0" / "manifests"
    )
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for key, spec in REPOS.items():
        summaries[key] = fetch_repo_metadata(key, spec, out_root)
    (out_root / "all_repos_summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"\nAll metadata manifests saved to {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
