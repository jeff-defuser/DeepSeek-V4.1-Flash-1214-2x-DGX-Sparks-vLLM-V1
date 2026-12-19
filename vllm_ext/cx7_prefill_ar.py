"""
Surgical V3-DSV41 — Clean-Room Apache-2.0 CX7 Block-Scaled 8-bit TP=2 Prefill All-Reduce
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Gated behind `SURGICAL_CX7_PREFILL_8BIT_AR=1` (default `0` unless strictly promoted by M6-3 A/B).
When enabled on TP=2 CUDA runs for BF16 2D activations [M, H] with M >= min_m (default 256)
and H % 32 == 0:
  1. Symmetric block-32 int8 + FP16 scale quantize-pack into flat uint8[M * (H + H // 16)]
     (1.882x wire reduction vs BF16 all_reduce).
  2. Single dual-rail CX7 `pynccl_comm.all_gather` into flat uint8[2 * packed_bytes].
  3. Bit-identical GPU dequant-sum on both Rank 0 and Rank 1 -> BF16[M, H].
Decode steps (M < min_m, including all CUDA-graphed M=1..24 steps) bypass with 0 overhead.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CX7_SO_PATH = PROJECT_ROOT / "kernels" / "libsurgical_moe_sm121.so"
DEFAULT_MIN_M = 256

_CX7_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_CX7_SCRATCH: dict[int, tuple[int, Any, Any]] = {}  # dev_idx -> (cap_bytes, send_u8, recv_u8)
_CX7_STATS = {"calls_8bit": 0, "tokens_8bit": 0, "bytes_saved": 0}


def cx7_packed_bytes(M: int, H: int) -> int:
    """Exact packed uint8 byte count per rank for symmetric block-32 int8 + FP16 scales."""
    if M <= 0 or H <= 0 or (H % 32) != 0:
        raise ValueError(f"Invalid (M={M}, H={H}): require M>0, H>0, H%32==0")
    return M * (H + (H // 32) * 2)


def reference_cx7_8bit_allreduce(x0_bf16: np.ndarray, x1_bf16: np.ndarray) -> np.ndarray:
    """Exact NumPy reference for symmetric block-32 int8 + FP16-scale TP=2 all-reduce."""
    assert x0_bf16.shape == x1_bf16.shape and x0_bf16.ndim == 2
    M, H = x0_bf16.shape
    assert H % 32 == 0

    def q_and_dq(arr: np.ndarray) -> np.ndarray:
        x = arr.astype(np.float32).reshape(M, H // 32, 32)
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        s_raw = np.minimum(amax / 127.0, 65504.0)
        s_fp16 = np.where(amax > 1e-12, s_raw, 0.0).astype(np.float16)
        s_rt = s_fp16.astype(np.float32)
        inv_s = np.where(s_rt > 0.0, 1.0 / np.where(s_rt > 0.0, s_rt, 1.0), 0.0)
        q = np.clip(np.rint(x * inv_s), -127.0, 127.0).astype(np.int8)
        return (q.astype(np.float32) * s_rt).reshape(M, H)

    return (q_and_dq(x0_bf16) + q_and_dq(x1_bf16)).astype(np.float32)


def load_cx7_lib(so_path: str | pathlib.Path | None = None) -> ctypes.CDLL:
    p = pathlib.Path(so_path) if so_path is not None else DEFAULT_CX7_SO_PATH
    key = str(p.resolve())
    if key in _CX7_LIB_CACHE and p.exists():
        return _CX7_LIB_CACHE[key]
    lib = ctypes.CDLL(str(p))
    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    lib.surgical_cx7_quant_pack_i8_sm121.argtypes = [c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.surgical_cx7_quant_pack_i8_sm121.restype = ctypes.c_int
    lib.surgical_cx7_dequant_sum_i8_sm121.argtypes = [c_vp, c_vp, c_i32, c_i32, c_vp]
    lib.surgical_cx7_dequant_sum_i8_sm121.restype = ctypes.c_int
    _CX7_LIB_CACHE[key] = lib
    return lib


def _get_cx7_buffers(device: Any, packed_bytes: int) -> tuple[Any, Any]:
    dev_idx = int(device.index or 0)
    entry = _CX7_SCRATCH.get(dev_idx)
    if entry is not None and entry[0] >= packed_bytes:
        return entry[1][:packed_bytes], entry[2][: 2 * packed_bytes]
    if entry is not None:
        del _CX7_SCRATCH[dev_idx]
        del entry
    send_u8 = torch.empty((packed_bytes,), dtype=torch.uint8, device=device)
    recv_u8 = torch.empty((2 * packed_bytes,), dtype=torch.uint8, device=device)
    _CX7_SCRATCH[dev_idx] = (packed_bytes, send_u8, recv_u8)
    return send_u8, recv_u8


def cx7_quant_pack(x_bf16: Any, out_u8: Any | None = None, *, so_path: str | pathlib.Path | None = None) -> Any:
    assert torch is not None and x_bf16.is_cuda and x_bf16.dtype == torch.bfloat16
    x = x_bf16.contiguous()
    M, H = int(x.shape[0]), int(x.shape[1])
    packed = cx7_packed_bytes(M, H)
    if out_u8 is None:
        out_u8 = torch.empty((packed,), dtype=torch.uint8, device=x.device)
    lib = load_cx7_lib(so_path)
    stream_ptr = int(torch.cuda.current_stream(x.device).cuda_stream)
    rc = lib.surgical_cx7_quant_pack_i8_sm121(int(x.data_ptr()), int(out_u8.data_ptr()), M, H, stream_ptr)
    if rc != 0:
        raise RuntimeError(f"surgical_cx7_quant_pack_i8_sm121 failed rc={rc}")
    return out_u8


def cx7_dequant_sum(
    gathered_u8: Any,
    M: int,
    H: int,
    out_bf16: Any | None = None,
    *,
    so_path: str | pathlib.Path | None = None,
) -> Any:
    assert torch is not None and gathered_u8.is_cuda and gathered_u8.dtype == torch.uint8
    if out_bf16 is None:
        out_bf16 = torch.empty((M, H), dtype=torch.bfloat16, device=gathered_u8.device)
    lib = load_cx7_lib(so_path)
    stream_ptr = int(torch.cuda.current_stream(gathered_u8.device).cuda_stream)
    rc = lib.surgical_cx7_dequant_sum_i8_sm121(
        int(gathered_u8.data_ptr()), int(out_bf16.data_ptr()), M, H, stream_ptr
    )
    if rc != 0:
        raise RuntimeError(f"surgical_cx7_dequant_sum_i8_sm121 failed rc={rc}")
    return out_bf16


def get_cx7_ar_stats() -> dict[str, int]:
    return dict(_CX7_STATS)


_CX7_PATCHED = False


def install_cx7_prefill_ar_hook(*, force: bool = False) -> bool:
    """Optionally patch CudaCommunicator.all_reduce for M >= min_m TP=2 prefill 8-bit AR.

    Completely inert unless SURGICAL_CX7_PREFILL_8BIT_AR=1!
    """
    global _CX7_PATCHED
    enabled = os.environ.get("SURGICAL_CX7_PREFILL_8BIT_AR", "0") == "1"
    if not enabled and not force:
        return False
    if _CX7_PATCHED and not force:
        return True
    try:
        from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    except ImportError:
        return False

    if getattr(CudaCommunicator, "_surgical_cx7_ar_patched", False) and not force:
        _CX7_PATCHED = True
        return True

    min_m = int(os.environ.get("SURGICAL_CX7_PREFILL_8BIT_MIN_M", str(DEFAULT_MIN_M)))
    orig_ar = getattr(CudaCommunicator, "_surgical_orig_all_reduce", CudaCommunicator.all_reduce)

    def _surgical_cx7_all_reduce(self: Any, input_: Any) -> Any:
        if (
            self.world_size == 2
            and self.pynccl_comm is not None
            and not self.pynccl_comm.disabled
            and input_.is_cuda
            and input_.dtype == torch.bfloat16
            and input_.dim() == 2
            and input_.shape[0] >= min_m
            and (input_.shape[1] & 31) == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            x = input_.contiguous()
            M, H = int(x.shape[0]), int(x.shape[1])
            packed = cx7_packed_bytes(M, H)
            send_u8, recv_u8 = _get_cx7_buffers(x.device, packed)
            cx7_quant_pack(x, send_u8)
            self.pynccl_comm.all_gather(recv_u8, send_u8)
            out = torch.empty_like(x)
            cx7_dequant_sum(recv_u8, M, H, out)
            _CX7_STATS["calls_8bit"] += 1
            _CX7_STATS["tokens_8bit"] += M
            _CX7_STATS["bytes_saved"] += max(0, (2 * M * H) - packed)
            return out
        return orig_ar(self, input_)

    CudaCommunicator._surgical_orig_all_reduce = orig_ar
    CudaCommunicator.all_reduce = _surgical_cx7_all_reduce  # type: ignore[method-assign]
    CudaCommunicator._surgical_cx7_ar_patched = True
    _CX7_PATCHED = True
    print(
        f"[SurgicalV3] CX7 8-bit Prefill All-Reduce ACTIVE (TP=2, M>={min_m}, block-32 int8+fp16)",
        flush=True,
    )
    return True
