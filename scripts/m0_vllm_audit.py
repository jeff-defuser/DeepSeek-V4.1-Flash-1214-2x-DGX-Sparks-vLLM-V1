#!/usr/bin/env python3
"""
Surgical V3-DSV41 — Milestone M0 Upstream vLLM 0.35+ ARM64 Container Audit
Apache License 2.0 (Clean-Room)

Inspects vLLM ARM64 Docker images on msi (never touches asus):
  - vllm/vllm-openai:v0.35.0
  - vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8

Records exact versions (vllm, torch, nvcc + sm_121a compile test, flashinfer,
triton, nccl, CUDA forward-compat on host driver 580.196.07), lists and diffs
all deepseek_v41 / dspark / CSA2 / DSML / tokenizer / reasoning files, and
checks known upstream bug/PR status for M1..M4 patches/.
"""

from __future__ import annotations

import difflib
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

MSI_HOST = "msi"
IMAGES = [
    ("v0.35.0", "vllm/vllm-openai:v0.35.0"),
    ("cu135-nightly-44d15cc4", "vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8"),
]

INSIDE_PROBE_PY = r"""
import importlib, json, os, pathlib, re, subprocess, sys, tempfile

def sh(cmd):
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    return {"rc": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}

out = {
    "python": sys.version,
    "env_subset": {k: os.environ.get(k) for k in (
        "CUDA_VERSION", "NV_CUDA_CUDART_VERSION", "VLLM_BUILD_COMMIT",
        "VLLM_ENABLE_CUDA_COMPATIBILITY", "VLLM_CUDA_COMPATIBILITY_PATH",
        "TORCH_CUDA_ARCH_LIST", "LD_LIBRARY_PATH"
    )},
    "compat_files": sorted(str(p) for p in pathlib.Path("/usr/local/cuda/compat").glob("*")) if pathlib.Path("/usr/local/cuda/compat").exists() else [],
}

for pkg in ("vllm", "torch", "flashinfer", "triton", "transformers", "safetensors", "xgrammar", "flash_attn"):
    try:
        m = importlib.import_module(pkg)
        out[f"pkg_{pkg}"] = {"version": getattr(m, "__version__", "unknown"), "file": getattr(m, "__file__", "")}
    except Exception as e:
        out[f"pkg_{pkg}"] = {"error": repr(e)}

# CUDA / PyTorch runtime probe
try:
    import torch
    cuda_avail = torch.cuda.is_available()
    cuda_info = {
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_avail,
        "device_count": torch.cuda.device_count() if cuda_avail else 0,
    }
    if cuda_avail:
        cuda_info["device_name"] = torch.cuda.get_device_name(0)
        cuda_info["capability"] = list(torch.cuda.get_device_capability(0))
        cuda_info["nccl_version"] = list(torch.cuda.nccl.version())
        x = torch.randn((16, 16), device="cuda", dtype=torch.bfloat16)
        y = x @ x.T
        torch.cuda.synchronize()
        cuda_info["bf16_matmul_ok"] = bool(torch.isfinite(y).all().item())
    out["cuda_runtime"] = cuda_info
except Exception as e:
    out["cuda_runtime"] = {"error": repr(e)}

# nvcc version & sm_121a compile test
out["nvcc_version"] = sh("nvcc --version")
with tempfile.TemporaryDirectory() as td:
    cu = pathlib.Path(td) / "sm121_test.cu"
    cubin = pathlib.Path(td) / "sm121_test.cubin"
    cu.write_text('extern "C" __global__ void k(float* x) { if (threadIdx.x == 0) x[0] = 1.0f; }\n')
    out["nvcc_sm121a_compile"] = sh(f"nvcc -arch=sm_121a --cubin {cu} -o {cubin}")
    out["nvcc_sm121_compile"] = sh(f"nvcc -arch=sm_121 --cubin {cu} -o {cubin}")

# Locate vllm source tree and list relevant files
import vllm
vllm_root = pathlib.Path(vllm.__file__).resolve().parent
out["vllm_root"] = str(vllm_root)

patterns = [
    "*deepseek*v41*", "*deepseek_v4*", "*deepseek_v3*", "*dspark*", "*csa*", "*engram*",
    "*dsml*", "*indexer*", "*mla*"
]
matched = set()
for p in vllm_root.rglob("*.py"):
    rel = str(p.relative_to(vllm_root))
    low = rel.lower()
    if any(tok in low for tok in ("deepseek_v4", "deepseekv4", "dspark", "engram", "csa2", "dsml", "deepseek_v3_tool", "deepseek_v32", "deepseek_r1")):
        matched.add(rel)
    elif "indexer" in low and ("mla" in low or "attention" in low or "deepseek" in low):
        matched.add(rel)
out["relevant_vllm_files"] = sorted(matched)

# Targeted feature/bug probes across relevant files
def grep_files(rels, regex):
    hits = []
    rx = re.compile(regex, re.IGNORECASE)
    for rel in rels:
        p = vllm_root / rel
        if not p.exists():
            continue
        lines = p.read_text(errors="replace").splitlines()
        for idx, line in enumerate(lines, 1):
            if rx.search(line):
                hits.append(f"{rel}:{idx}: {line.strip()[:160]}")
                if len(hits) >= 12:
                    return hits
    return hits

all_py = [str(p.relative_to(vllm_root)) for p in vllm_root.rglob("*.py")]
dsv41_files = [r for r in out["relevant_vllm_files"] if "deepseek_v4" in r or "dspark" in r or "engram" in r or "csa" in r or "dsml" in r]

out["bug_probes"] = {
    "indexer_kv_dtype_mxfp4": grep_files(all_py, r"indexer_kv_dtype|mxfp4.*indexer|indexer.*mxfp4"),
    "sm121_or_120_csa_indexer": grep_files(dsv41_files + [r for r in all_py if "mla" in r or "indexer" in r], r"sm_?121|121|12,\s*1|block_size.*64|64.*block"),
    "swa_replay_or_sliding_window_dsv41": grep_files(dsv41_files, r"sliding_window|swa|replay|compress_ratio|kv_source_layer"),
    "dspark_spec_decode": grep_files([r for r in all_py if "dspark" in r.lower()], r"class |def |cuda_graph|markov|top_k|draft|sm_?12|capability"),
    "dsml_tool_parser": grep_files([r for r in all_py if "tool_parser" in r and ("deepseek" in r or "dsml" in r)], r"dsml|parameter|NaN|isfinite|allow_nan|59585|61142"),
    "thinking_vs_reasoning_effort": grep_files([r for r in all_py if "deepseek" in r and ("tokenizer" in r or "reason" in r or "chat" in r or "v41" in r)], r"reasoning_effort|thinking|grounding"),
    "engram_support": grep_files(dsv41_files, r"engram|ngram|hash_vocab|offload"),
    "sqrtsoftplus_swiglu_limit": grep_files(dsv41_files, r"sqrtsoftplus|swiglu_limit|hc_mult"),
}

print(json.dumps(out, indent=2))
"""


def run_probe_in_container(image: str, compat_mode: bool) -> dict[str, Any]:
    env_flags = ""
    if compat_mode:
        env_flags = (
            "-e VLLM_ENABLE_CUDA_COMPATIBILITY=1 "
            "-e LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 "
        )
    remote_cmd = (
        f"docker run --rm -i --gpus all --cpuset-cpus=5-9,15-19 "
        f"--entrypoint python3 {env_flags}{image} -"
    )
    p = subprocess.run(["ssh", MSI_HOST, remote_cmd], input=INSIDE_PROBE_PY, text=True, capture_output=True)
    if p.returncode != 0:
        return {"rc": p.returncode, "stderr": p.stderr[-2000:], "stdout": p.stdout[-2000:]}
    try:
        return json.loads(p.stdout)
    except Exception as e:
        return {"rc": p.returncode, "parse_error": repr(e), "stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}


def extract_vllm_files(image: str, rel_files: list[str], dest_dir: pathlib.Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not rel_files:
        return
    file_list_json = json.dumps(rel_files)
    py_tar = (
        "import io, json, pathlib, sys, tarfile, vllm\n"
        "root = pathlib.Path(vllm.__file__).resolve().parent\n"
        f"rels = json.loads({file_list_json!r})\n"
        "buf = io.BytesIO()\n"
        "tf = tarfile.open(fileobj=buf, mode='w')\n"
        "for r in rels:\n"
        "    if (root / r).exists():\n"
        "        tf.add(root / r, arcname=r)\n"
        "tf.close()\n"
        "sys.stdout.buffer.write(buf.getvalue())\n"
    )
    p = subprocess.run(
        ["ssh", MSI_HOST, f"docker run --rm -i --entrypoint python3 {image} -"],
        input=py_tar.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    import io, tarfile
    with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:") as tf:
        tf.extractall(dest_dir)


def main() -> int:
    out_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else (
        pathlib.Path(__file__).resolve().parent.parent / "reports" / "receipts" / "m0" / "vllm_audit"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    extracted_dirs: dict[str, pathlib.Path] = {}

    for label, image in IMAGES:
        print(f"[M0][vllm_audit] Auditing {label} ({image}) on {MSI_HOST}...")
        img_inspect = subprocess.run(
            ["ssh", MSI_HOST, f"docker image inspect '{image}' --format '{{{{.Id}}}}|{{{{.Architecture}}}}|{{{{.Size}}}}|{{{{.Created}}}}'"],
            text=True, capture_output=True,
        )
        default_probe = run_probe_in_container(image, compat_mode=False)
        compat_probe = None
        if not default_probe.get("cuda_runtime", {}).get("bf16_matmul_ok"):
            print(f"  default CUDA unavailable on driver 580.196.07; retrying with CUDA compat enabled...")
            compat_probe = run_probe_in_container(image, compat_mode=True)

        results[label] = {
            "image": image,
            "docker_inspect": img_inspect.stdout.strip(),
            "probe_default": default_probe,
            "probe_compat": compat_probe,
        }
        (out_dir / f"{label}.json").write_text(json.dumps(results[label], indent=2))

        active_probe = compat_probe if (compat_probe and "relevant_vllm_files" in compat_probe) else default_probe
        rels = active_probe.get("relevant_vllm_files", [])
        if rels:
            ed = out_dir / "src" / label
            extract_vllm_files(image, rels, ed)
            extracted_dirs[label] = ed
            print(f"  extracted {len(rels)} relevant files to {ed}")

    # Generate unified diff between v0.35.0 and cu135-nightly
    if len(extracted_dirs) == 2:
        l0, l1 = IMAGES[0][0], IMAGES[1][0]
        d0, d1 = extracted_dirs[l0], extracted_dirs[l1]
        f0 = {str(p.relative_to(d0)) for p in d0.rglob("*.py")}
        f1 = {str(p.relative_to(d1)) for p in d1.rglob("*.py")}
        added = sorted(f1 - f0)
        removed = sorted(f0 - f1)
        changed = []
        diff_chunks = []
        for rel in sorted(f0 & f1):
            t0 = (d0 / rel).read_text(errors="replace").splitlines(keepends=True)
            t1 = (d1 / rel).read_text(errors="replace").splitlines(keepends=True)
            if t0 != t1:
                changed.append(rel)
                diff_chunks.extend(difflib.unified_diff(t0, t1, fromfile=f"{l0}/{rel}", tofile=f"{l1}/{rel}", n=2))
        diff_summary = {
            "from": l0,
            "to": l1,
            "added_files": added,
            "removed_files": removed,
            "changed_files": changed,
            "diff_lines": len(diff_chunks),
        }
        (out_dir / "diff_summary.json").write_text(json.dumps(diff_summary, indent=2))
        (out_dir / "v035_vs_nightly.diff").write_text("".join(diff_chunks))
        print(f"[M0][vllm_audit] Diff {l0} -> {l1}: +{len(added)} added, -{len(removed)} removed, ~{len(changed)} changed ({len(diff_chunks)} diff lines)")

    (out_dir / "audit_summary.json").write_text(json.dumps({
        label: {
            "image": r["image"],
            "docker_inspect": r["docker_inspect"],
            "vllm_version": r["probe_default"].get("pkg_vllm", {}).get("version"),
            "torch_version": r["probe_default"].get("pkg_torch", {}).get("version"),
            "flashinfer_version": r["probe_default"].get("pkg_flashinfer", {}).get("version"),
            "triton_version": r["probe_default"].get("pkg_triton", {}).get("version"),
            "cuda_default_ok": r["probe_default"].get("cuda_runtime", {}).get("cuda_available"),
            "cuda_compat_ok": (r["probe_compat"] or {}).get("cuda_runtime", {}).get("cuda_available") if r["probe_compat"] else None,
            "nvcc_sm121a_rc": r["probe_default"].get("nvcc_sm121a_compile", {}).get("rc"),
            "nvcc_version": r["probe_default"].get("nvcc_version", {}).get("stdout", "").splitlines()[-1:] or [],
            "relevant_file_count": len(r["probe_default"].get("relevant_vllm_files", [])),
        }
        for label, r in results.items()
    }, indent=2))
    print(f"[M0][vllm_audit] Complete. Receipts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
