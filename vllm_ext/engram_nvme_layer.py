"""
Surgical V3-DSV41 — Milestone M2 Async io_uring NVMe Engram Layer & Layer-0 Early Hasher
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Implements:
  - Carbon Directive 1: Exact Layer-0 early 2/3/4-gram hashing (compressed token_map
    129,280 -> 99,092, dead_mask, lookback_token_ids, lookback_dead_mask, per-layer
    multipliers, prime head_sizes & offsets) matching upstream
    vllm/models/deepseek_v41/common/engram.py 100% bit-for-bit, computing BOTH Layer-1
    and Layer-14 row IDs at token ingress so NVMe reads overlap Layer 0 (~0.6 ms) and
    Layers 0..13 (~8.5 ms).
  - Carbon Directive 2: ENGRAM_PIN_SCALES=auto|0|1 (full O_DIRECT RAM pin of 2.86 GiB
    scales when =1 or sufficient free RAM; 128 MiB 4K-sector LRU cache when =0).
  - Clean ctypes bridge to kernels/engram_uring_sm121.c (2..4 io_uring rings, 512 entries,
    strict O_DIRECT, 1.0 GiB pinned Clock-LFU hot-row cache, monotonic LSD radix sort &
    sector dedup, active-inference NVMe APST keepalive).
  - Bit-exact FP8 E4M3 x UE8M0 -> BF16 GPU/CPU dequantization & upstream vLLM Engram
    (wkv + _fused_engram_post_wkv_kernel) integration.
"""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
import platform
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - CPU-only environments without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_C_SOURCE = PROJECT_ROOT / "kernels" / "engram_uring_sm121.c"

SECTOR_BYTES = 4096
WEIGHT_ROW_BYTES = 256
SCALE_ROW_BYTES = 8
SCALE_BLOCK_SIZE = 32
DEAD_ID = -1

DEFAULT_ROW_CACHE_BYTES = 1024 * 1024 * 1024       # 1.0 GiB pinned hot-row cache
DEFAULT_SCALE_CACHE_BYTES = 128 * 1024 * 1024      # 128 MiB 4K-sector LRU when pin_scales=0
DEFAULT_MIN_FREE_RAM_BYTES = int(11.5 * 1024**3)   # Auto pins scales when MemAvailable >= scales + 11.5 GiB


# =============================================================================
# 1. Exact Upstream Prime & Multiplier Math (matches vLLM engram.py bit-for-bit)
# =============================================================================

def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 2**32 (exact match to vLLM engram.py)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 7, 61):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map_from_tokenizer(tokenizer: Any) -> tuple[list[int], int]:
    """Exact match to vllm.models.deepseek_v41.common.engram.build_compressed_token_map."""
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    vocab_len = len(tokenizer) if hasattr(tokenizer, "__len__") else backend.get_vocab_size()
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_len
    for token_id in range(vocab_len):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def build_compressed_token_map_from_dir(model_dir: str | pathlib.Path) -> tuple[list[int], int]:
    """Load tokenizer from model_dir (via AutoTokenizer if available, else tokenizers.Tokenizer)."""
    model_dir = pathlib.Path(model_dir)
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
        return build_compressed_token_map_from_tokenizer(tok)
    except ImportError:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        return build_compressed_token_map_from_tokenizer(tok)


def compute_hash_multipliers_np(
    layer_ids: tuple[int, ...], max_ngram_size: int, compressed_vocab_size: int
) -> np.ndarray:
    """Exact match to vllm.models.deepseek_v41.common.engram.compute_hash_multipliers."""
    max_long = int(np.iinfo(np.int64).max)
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * int(layer_id))
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append((values * 2 + 1).astype(np.int64))
    return np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.int64)


def compute_layout_primes_and_offsets(
    layer_ids: tuple[int, ...],
    max_ngram_size: int,
    n_heads: int,
    engram_vocab_size: int,
    expected_num_embeddings: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (primes [L, n_cols], offsets [L, n_cols]) int64 matching EngramLayout."""
    seen: set[int] = set()
    flat_layers: list[list[int]] = []
    for idx, lid in enumerate(layer_ids):
        sizes: list[int] = []
        for _ in range(max_ngram_size - 1):
            cur = engram_vocab_size - 1
            for _ in range(n_heads):
                cur = find_next_prime(cur, seen)
                seen.add(cur)
                sizes.append(cur)
        if expected_num_embeddings is not None and sum(sizes) != int(expected_num_embeddings[idx]):
            raise ValueError(
                f"Layer {lid}: prime sum {sum(sizes)} != expected {expected_num_embeddings[idx]}"
            )
        flat_layers.append(sizes)
    primes = np.ascontiguousarray(np.array(flat_layers, dtype=np.int64))
    offsets_list = [np.cumsum([0, *row[:-1]], dtype=np.int64) for row in flat_layers]
    offsets = np.ascontiguousarray(np.stack(offsets_list, axis=0), dtype=np.int64)
    return primes, offsets


# =============================================================================
# 2. C11 Shared Library Build & ctypes Bindings
# =============================================================================

class EngramStats(ctypes.Structure):
    _fields_ = [
        ("num_rings", ctypes.c_int32),
        ("ring_entries", ctypes.c_int32),
        ("pin_scales_effective", ctypes.c_int32),
        ("row_cache_mlocked", ctypes.c_int32),
        ("keepalive_interval_ms", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("row_cache_bytes", ctypes.c_uint64),
        ("row_cache_capacity_rows", ctypes.c_uint64),
        ("scale_cache_bytes", ctypes.c_uint64),
        ("scale_cache_capacity_sectors", ctypes.c_uint64),
        ("scales_pinned_bytes", ctypes.c_uint64),
        ("scales_pin_elapsed_ms", ctypes.c_double),
        ("total_rows_requested", ctypes.c_uint64),
        ("invalid_rows_zeroed", ctypes.c_uint64),
        ("row_cache_hits", ctypes.c_uint64),
        ("row_cache_misses", ctypes.c_uint64),
        ("scale_cache_hits", ctypes.c_uint64),
        ("scale_cache_misses", ctypes.c_uint64),
        ("weight_nvme_reads", ctypes.c_uint64),
        ("scale_nvme_reads", ctypes.c_uint64),
        ("dedup_saved_weight_reads", ctypes.c_uint64),
        ("dedup_saved_scale_reads", ctypes.c_uint64),
        ("keepalive_pings", ctypes.c_uint64),
        ("total_requests", ctypes.c_uint64),
        ("last_request_us", ctypes.c_double),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name, _ in self._fields_}


_LIB_CACHE: dict[str, ctypes.CDLL] = {}


def build_or_load_engram_lib(
    so_path: str | pathlib.Path | None = None,
    c_source: str | pathlib.Path = DEFAULT_C_SOURCE,
    force_rebuild: bool = False,
) -> ctypes.CDLL:
    """Compile kernels/engram_uring_sm121.c with gcc -O3 -std=c11 if needed and bind ctypes."""
    c_source = pathlib.Path(c_source)
    if so_path is None:
        arch = platform.machine()
        so_path = c_source.parent / f"libengram_uring_sm121_{arch}.so"
    else:
        so_path = pathlib.Path(so_path)

    key = str(so_path.resolve())
    if not force_rebuild and key in _LIB_CACHE and so_path.exists():
        return _LIB_CACHE[key]

    need_build = force_rebuild or not so_path.exists()
    if not need_build and c_source.exists():
        need_build = c_source.stat().st_mtime > so_path.stat().st_mtime

    if need_build:
        if not c_source.exists():
            raise FileNotFoundError(f"Missing C source {c_source} and prebuilt {so_path}")
        so_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_so = so_path.with_suffix(f".so.tmp.{os.getpid()}")
        cmd = [
            "gcc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", "-pthread",
            "-o", str(tmp_so), str(c_source),
        ]
        subprocess.run(cmd, check=True)
        tmp_so.replace(so_path)

    lib = ctypes.CDLL(str(so_path))

    lib.engram_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,
    ]
    lib.engram_create.restype = ctypes.c_void_p

    lib.engram_destroy.argtypes = [ctypes.c_void_p]
    lib.engram_destroy.restype = None

    lib.engram_add_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
    ]
    lib.engram_add_layer.restype = ctypes.c_int

    lib.engram_prefetch_async.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.engram_prefetch_async.restype = ctypes.c_int64

    lib.engram_poll_request.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    lib.engram_poll_request.restype = ctypes.c_int

    lib.engram_wait_request.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)
    ]
    lib.engram_wait_request.restype = ctypes.c_int

    lib.engram_lookup_sync.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
    ]
    lib.engram_lookup_sync.restype = ctypes.c_int

    lib.engram_set_keepalive.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.engram_set_keepalive.restype = ctypes.c_int

    lib.engram_set_keepalive_window_ms.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.engram_set_keepalive_window_ms.restype = ctypes.c_int

    lib.engram_set_spin_us.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.engram_set_spin_us.restype = ctypes.c_int

    lib.engram_reset_caches.argtypes = [ctypes.c_void_p]
    lib.engram_reset_caches.restype = None

    lib.engram_reset_stats.argtypes = [ctypes.c_void_p]
    lib.engram_reset_stats.restype = None

    lib.engram_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(EngramStats)]
    lib.engram_get_stats.restype = None

    lib.engram_hash_ids_cpu.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.engram_hash_ids_cpu.restype = ctypes.c_int

    lib.engram_extract_local_rows_cpu.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.engram_extract_local_rows_cpu.restype = ctypes.c_int

    _LIB_CACHE[key] = lib
    return lib


def parse_pin_scales_env(value: str | int | None = None) -> int:
    """Parse ENGRAM_PIN_SCALES=auto|0|1 into C enum (-1, 0, 1)."""
    if value is None:
        raw = os.environ.get("ENGRAM_PIN_SCALES", "auto").strip().lower()
    elif isinstance(value, int):
        if value not in (-1, 0, 1):
            raise ValueError(f"pin_scales must be -1 (auto), 0, or 1; got {value}")
        return value
    else:
        raw = str(value).strip().lower()

    if raw in ("auto", "-1", ""):
        return -1
    if raw in ("1", "true", "yes", "on"):
        return 1
    if raw in ("0", "false", "no", "off"):
        return 0
    raise ValueError(f"Invalid ENGRAM_PIN_SCALES={raw!r}; expected auto|0|1")


# =============================================================================
# 3. Carbon Directive 1: Layer-0 Early 2/3/4-Gram Hasher (Bit-Exact to vLLM)
# =============================================================================

class EngramEarlyHasher:
    """Computes both Layer-1 and Layer-14 global n-gram hashes at Layer-0 ingress.

    100% bit-exact parity with vllm/models/deepseek_v41/common/engram.py
    (_hash_ids_kernel + build_compressed_token_map + compute_hash_multipliers).
    """

    def __init__(
        self,
        layer_ids: tuple[int, ...],
        max_ngram_size: int,
        n_heads: int,
        token_map: np.ndarray,
        pad_id: int,
        multipliers: np.ndarray,
        primes: np.ndarray,
        offsets: np.ndarray,
        lib: ctypes.CDLL | None = None,
    ) -> None:
        self.layer_ids = tuple(int(x) for x in layer_ids)
        self.num_layers = len(self.layer_ids)
        self.max_ngram_size = int(max_ngram_size)
        self.n_heads = int(n_heads)
        self.n_hash_cols = (self.max_ngram_size - 1) * self.n_heads
        self.lookback_depth = self.max_ngram_size - 1
        self.pad_id = int(pad_id)

        self.token_map = np.ascontiguousarray(token_map, dtype=np.int32)
        self.multipliers = np.ascontiguousarray(multipliers, dtype=np.int64)
        self.primes = np.ascontiguousarray(primes, dtype=np.int64)
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        assert self.multipliers.shape == (self.num_layers, self.max_ngram_size)
        assert self.primes.shape == (self.num_layers, self.n_hash_cols)
        assert self.offsets.shape == (self.num_layers, self.n_hash_cols)
        self._lib = lib or build_or_load_engram_lib()

    @classmethod
    def from_config_and_token_map(
        cls,
        text_config: dict[str, Any],
        token_map: list[int] | np.ndarray,
        compressed_vocab_size: int | None = None,
        lib: ctypes.CDLL | None = None,
    ) -> "EngramEarlyHasher":
        layer_ids = tuple(int(x) for x in text_config["engram_layer_ids"])
        max_ngram = int(text_config["engram_max_ngram_size"])
        n_heads = int(text_config["engram_n_heads"])
        engram_vocab_size = int(text_config["engram_vocab_size"])
        expected_embs = tuple(int(x) for x in text_config["engram_num_embeddings"])
        pad_tok = int(text_config["engram_pad_token_id"])
        cfg_comp_vocab = int(text_config["engram_compressed_vocab_size"])

        tmap = np.ascontiguousarray(token_map, dtype=np.int32)
        comp_sz = int(compressed_vocab_size) if compressed_vocab_size is not None else cfg_comp_vocab
        if comp_sz != cfg_comp_vocab:
            raise ValueError(
                f"Compressed vocab size mismatch: got {comp_sz}, config expects {cfg_comp_vocab}"
            )
        pad_id = int(tmap[pad_tok])
        multipliers = compute_hash_multipliers_np(layer_ids, max_ngram, comp_sz)
        primes, offsets = compute_layout_primes_and_offsets(
            layer_ids, max_ngram, n_heads, engram_vocab_size, expected_embs
        )
        return cls(
            layer_ids=layer_ids,
            max_ngram_size=max_ngram,
            n_heads=n_heads,
            token_map=tmap,
            pad_id=pad_id,
            multipliers=multipliers,
            primes=primes,
            offsets=offsets,
            lib=lib,
        )

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | pathlib.Path,
        lib: ctypes.CDLL | None = None,
    ) -> "EngramEarlyHasher":
        model_dir = pathlib.Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text())
        text_cfg = cfg.get("text_config", cfg)
        token_map, comp_vocab = build_compressed_token_map_from_dir(model_dir)
        return cls.from_config_and_token_map(
            text_config=text_cfg,
            token_map=token_map,
            compressed_vocab_size=comp_vocab,
            lib=lib,
        )

    @classmethod
    def from_vllm_hash_state(
        cls,
        hash_state: Any,
        lib: ctypes.CDLL | None = None,
    ) -> "EngramEarlyHasher":
        """Bridge directly from upstream vLLM NgramHashState buffers."""
        layout = hash_state.layout
        return cls(
            layer_ids=tuple(layout.layer_ids),
            max_ngram_size=int(layout.max_ngram_size),
            n_heads=int(layout.n_heads),
            token_map=hash_state.token_map.detach().cpu().numpy().astype(np.int32),
            pad_id=int(hash_state.pad_id),
            multipliers=hash_state.multipliers.detach().cpu().numpy().astype(np.int64),
            primes=hash_state.primes.detach().cpu().numpy().reshape(len(layout.layer_ids), -1).astype(np.int64),
            offsets=hash_state.offsets.detach().cpu().numpy().astype(np.int64),
            lib=lib,
        )

    def hash_cpu(
        self,
        input_ids: np.ndarray,
        positions: np.ndarray,
        query_start_loc: np.ndarray,
        dead_mask: np.ndarray | None = None,
        lookback_token_ids: np.ndarray | None = None,
        lookback_dead_mask: np.ndarray | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute [num_tokens, num_layers, n_hash_cols] int32 global hashes in C11."""
        ids_arr = np.ascontiguousarray(input_ids, dtype=np.int32)
        pos_arr = np.ascontiguousarray(positions, dtype=np.int64)
        qsl_arr = np.ascontiguousarray(query_start_loc, dtype=np.int32)
        num_tokens = int(ids_arr.shape[0])
        num_query_rows = int(qsl_arr.shape[0]) - 1
        assert num_query_rows >= 1

        if dead_mask is None:
            dm_arr = np.zeros(num_tokens, dtype=np.uint8)
        else:
            dm_arr = np.ascontiguousarray(dead_mask, dtype=np.uint8)

        if lookback_token_ids is None:
            lb_tok = np.full((num_query_rows, self.lookback_depth), -1, dtype=np.int32)
        else:
            lb_tok = np.ascontiguousarray(lookback_token_ids, dtype=np.int32)

        if lookback_dead_mask is None:
            lb_dm = np.zeros((num_query_rows, self.lookback_depth), dtype=np.uint8)
        else:
            lb_dm = np.ascontiguousarray(lookback_dead_mask, dtype=np.uint8)

        if out is None:
            out_arr = np.empty((num_tokens, self.num_layers, self.n_hash_cols), dtype=np.int32)
        else:
            assert out.shape == (num_tokens, self.num_layers, self.n_hash_cols)
            assert out.dtype == np.int32 and out.flags["C_CONTIGUOUS"]
            out_arr = out

        if num_tokens == 0:
            return out_arr

        rc = self._lib.engram_hash_ids_cpu(
            ids_arr.ctypes.data,
            self.token_map.ctypes.data,
            int(self.token_map.shape[0]),
            dm_arr.ctypes.data,
            pos_arr.ctypes.data,
            qsl_arr.ctypes.data,
            num_query_rows,
            self.multipliers.ctypes.data,
            self.primes.ctypes.data,
            self.offsets.ctypes.data,
            lb_tok.ctypes.data,
            lb_dm.ctypes.data,
            num_tokens,
            self.num_layers,
            self.max_ngram_size,
            self.n_heads,
            self.pad_id,
            int(lb_tok.shape[1]),
            out_arr.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"engram_hash_ids_cpu failed with rc={rc}")
        return out_arr

    def extract_local_rows(
        self,
        global_hashes: np.ndarray,
        layer_idx: int,
        head_start: int,
        part_cols: int,
        vocab_start: int,
        part_rows: int,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract [num_tokens, part_cols] local row IDs (out-of-range -> -1)."""
        gh = np.ascontiguousarray(global_hashes, dtype=np.int32)
        num_tokens, num_layers, total_cols = gh.shape
        if out is None:
            out_arr = np.empty((num_tokens, part_cols), dtype=np.int32)
        else:
            assert out.shape == (num_tokens, part_cols) and out.dtype == np.int32
            out_arr = out
        if num_tokens == 0:
            return out_arr
        rc = self._lib.engram_extract_local_rows_cpu(
            gh.ctypes.data,
            int(num_tokens),
            int(num_layers),
            int(total_cols),
            int(layer_idx),
            int(head_start),
            int(part_cols),
            int(vocab_start),
            int(part_rows),
            out_arr.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"engram_extract_local_rows_cpu failed with rc={rc}")
        return out_arr


# =============================================================================
# 4. Bit-Exact FP8 E4M3 x UE8M0 -> BF16 Dequantization (GPU Triton + PyTorch)
# =============================================================================

if triton is not None and tl is not None:
    @triton.jit(do_not_specialize=["num_rows"])
    def _dequant_fp8_ue8m0_to_bf16_kernel(
        weights_ptr,
        scales_ptr,
        out_ptr,
        num_rows,
        DIM: tl.constexpr,
        QUANT_BLOCK: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Exact match to vLLM _engram_lookup_kernel FP8 E4M3 x UE8M0 -> BF16 math."""
        rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        valid = rows < num_rows
        cols = tl.arange(0, DIM)
        scale_cols = cols // QUANT_BLOCK

        w = tl.load(
            weights_ptr + rows[:, None] * DIM + cols[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        s = tl.load(
            scales_ptr + rows[:, None] * (DIM // QUANT_BLOCK) + scale_cols[None, :],
            mask=valid[:, None],
            other=0,
        )
        scale_f32 = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        out_val = (w.to(tl.float32) * scale_f32).to(tl.bfloat16)
        tl.store(
            out_ptr + rows[:, None] * DIM + cols[None, :],
            out_val,
            mask=valid[:, None],
        )


def dequant_engram_rows_to_bf16(
    weights_u8: Any,
    scales_u8: Any,
    out: Any | None = None,
) -> Any:
    """Dequantize [..., 256] FP8 E4M3 (as uint8 or float8_e4m3fn) + [..., 8] UE8M0 -> BF16.

    100% bit-exact match to upstream vLLM _engram_lookup_kernel on CUDA & CPU.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for BF16 dequantization")

    if isinstance(weights_u8, np.ndarray):
        w_t = torch.from_numpy(weights_u8)
    else:
        w_t = weights_u8
    if isinstance(scales_u8, np.ndarray):
        s_t = torch.from_numpy(scales_u8)
    else:
        s_t = scales_u8

    lead_shape = w_t.shape[:-1]
    dim = w_t.shape[-1]
    assert dim == WEIGHT_ROW_BYTES and s_t.shape == (*lead_shape, SCALE_ROW_BYTES)
    num_rows = int(w_t.numel() // dim)

    if out is None:
        out_t = torch.empty((*lead_shape, dim), dtype=torch.bfloat16, device=w_t.device)
    else:
        out_t = out

    if num_rows == 0:
        return out_t

    w_fp8 = w_t.view(torch.float8_e4m3fn).reshape(num_rows, dim)
    s_u8 = s_t.view(torch.uint8).reshape(num_rows, SCALE_ROW_BYTES)

    if w_t.is_cuda and triton is not None:
        block_r = 16 if num_rows >= 64 else 4
        grid = (triton.cdiv(num_rows, block_r),)
        _dequant_fp8_ue8m0_to_bf16_kernel[grid](
            w_fp8,
            s_u8,
            out_t.reshape(num_rows, dim),
            num_rows,
            DIM=dim,
            QUANT_BLOCK=SCALE_BLOCK_SIZE,
            BLOCK_R=block_r,
            num_warps=4,
        )
        return out_t

    # Exact PyTorch fallback (CPU or no Triton): identical IEEE-754 f32 multiply -> bf16
    w_f32 = w_fp8.to(torch.float32).reshape(num_rows, SCALE_ROW_BYTES, SCALE_BLOCK_SIZE)
    s_f32 = (s_u8.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    out_t.copy_((w_f32 * s_f32).reshape(*lead_shape, dim).to(torch.bfloat16))
    return out_t


# =============================================================================
# 5. Multi-Ring io_uring NVMe Engram Engine & Async Step Prefetch Handle
# =============================================================================

@dataclass
class LayerMeta:
    layer_id: int
    layer_idx: int
    part_num_embeddings: int
    vocab_start_idx: int
    vocab_end_idx: int
    head_start: int
    head_end: int
    part_n_hash_cols: int
    weights_path: pathlib.Path
    scales_path: pathlib.Path


@dataclass
class LayerPrefetchHandle:
    layer_id: int
    layer_idx: int
    req_id: int
    num_tokens: int
    part_n_hash_cols: int
    # Strong references kept alive until wait() finishes (zero use-after-free!)
    row_ids_buf: np.ndarray
    out_weights_buf: Any
    out_scales_buf: Any
    out_weights_np: np.ndarray
    out_scales_np: np.ndarray
    submit_t0_ns: int
    completed: bool = False
    io_elapsed_us: float = 0.0
    exposed_wait_us: float = 0.0


class EngramNVMeEngine:
    """Manages multi-ring io_uring + O_DIRECT NVMe Engram tables for one TP rank."""

    def __init__(
        self,
        engram_dir: str | pathlib.Path | None = None,
        *,
        num_rings: int = 4,
        ring_entries: int = 512,
        row_cache_bytes: int = DEFAULT_ROW_CACHE_BYTES,
        pin_scales: str | int | None = None,
        scale_cache_bytes: int = DEFAULT_SCALE_CACHE_BYTES,
        min_free_ram_bytes: int = DEFAULT_MIN_FREE_RAM_BYTES,
        reserved_upcoming_bytes: int = 0,
        keepalive_interval_ms: int = 4,
        pin_staging_memory: bool = True,
        so_path: str | pathlib.Path | None = None,
    ) -> None:
        self._lib = build_or_load_engram_lib(so_path=so_path)
        self.pin_scales_mode = parse_pin_scales_env(pin_scales)
        self.reserved_upcoming_bytes = int(reserved_upcoming_bytes)
        self.min_free_ram_bytes = int(min_free_ram_bytes)
        self.pin_staging_memory = bool(
            pin_staging_memory and torch is not None and torch.cuda.is_available()
        )
        # Carbon Directive 2: include reserved_upcoming_bytes in min_free_ram_bytes so
        # ENGRAM_PIN_SCALES=auto never falsely pins scales before resident weights load.
        self._eng = self._lib.engram_create(
            int(num_rings),
            int(ring_entries),
            int(row_cache_bytes),
            int(self.pin_scales_mode),
            int(scale_cache_bytes),
            int(self.min_free_ram_bytes + self.reserved_upcoming_bytes),
            int(keepalive_interval_ms),
        )
        if not self._eng:
            raise RuntimeError("engram_create() failed (check io_uring syscall & memory limits)")

        self.layers_by_id: dict[int, LayerMeta] = {}
        self.layers_by_idx: list[LayerMeta] = []
        self.manifest: dict[str, Any] | None = None

        # Reusable per-layer pinned host staging buffers (grow on demand, zero steady-state alloc)
        self._staging: dict[int, tuple[int, Any, Any, np.ndarray, np.ndarray]] = {}
        # Reusable per-layer compact GPU FP8/scale staging buffers (264 B/row, zero steady-state alloc)
        self._gpu_staging: dict[tuple[int, int], tuple[int, Any, Any]] = {}

        if engram_dir is not None:
            self.load_from_manifest(pathlib.Path(engram_dir))

    def close(self) -> None:
        if getattr(self, "_eng", None):
            self._lib.engram_destroy(self._eng)
            self._eng = None
        self._staging.clear()
        self._gpu_staging.clear()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "EngramNVMeEngine":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def add_layer(
        self,
        layer_id: int,
        weights_path: str | pathlib.Path,
        scales_path: str | pathlib.Path,
        part_num_embeddings: int,
        vocab_start_idx: int,
        head_start: int,
        part_n_hash_cols: int,
    ) -> LayerMeta:
        layer_idx = len(self.layers_by_idx)
        wpath = pathlib.Path(weights_path)
        spath = pathlib.Path(scales_path)
        rc = self._lib.engram_add_layer(
            self._eng,
            int(layer_idx),
            str(wpath).encode("utf-8"),
            str(spath).encode("utf-8"),
            int(part_num_embeddings),
            int(vocab_start_idx),
            int(head_start),
            int(part_n_hash_cols),
        )
        if rc != 0:
            raise OSError(-rc, f"engram_add_layer(L{layer_id}) failed (O_DIRECT required)", str(wpath))
        meta = LayerMeta(
            layer_id=int(layer_id),
            layer_idx=layer_idx,
            part_num_embeddings=int(part_num_embeddings),
            vocab_start_idx=int(vocab_start_idx),
            vocab_end_idx=int(vocab_start_idx) + int(part_num_embeddings),
            head_start=int(head_start),
            head_end=int(head_start) + int(part_n_hash_cols),
            part_n_hash_cols=int(part_n_hash_cols),
            weights_path=wpath,
            scales_path=spath,
        )
        self.layers_by_id[meta.layer_id] = meta
        self.layers_by_idx.append(meta)
        return meta

    def load_from_manifest(self, engram_dir: pathlib.Path) -> None:
        mf_path = engram_dir / "engram_tp2_manifest.json"
        if not mf_path.exists():
            raise FileNotFoundError(f"Missing manifest: {mf_path}")
        mf = json.loads(mf_path.read_text())
        self.manifest = mf
        # Register layers in sorted numeric layer_id order (Layer 1 -> idx 0, Layer 14 -> idx 1)
        for lid_str in sorted(mf["layers"].keys(), key=int):
            linfo = mf["layers"][lid_str]
            self.add_layer(
                layer_id=int(lid_str),
                weights_path=engram_dir / linfo["weights_bin"]["file"],
                scales_path=engram_dir / linfo["scales_bin"]["file"],
                part_num_embeddings=int(linfo["part_num_embeddings"]),
                vocab_start_idx=int(linfo["vocab_start_idx"]),
                head_start=int(linfo["head_start"]),
                part_n_hash_cols=int(linfo["part_n_hash_cols"]),
            )

    def _get_staging(self, layer_idx: int, n_rows: int) -> tuple[Any, Any, np.ndarray, np.ndarray]:
        cur = self._staging.get(layer_idx)
        if cur is not None and cur[0] >= n_rows:
            _, w_buf, s_buf, w_np, s_np = cur
            return w_buf, s_buf, w_np, s_np

        cap = max(4096, 1 << (max(1, n_rows) - 1).bit_length())
        if self.pin_staging_memory:
            w_buf = torch.empty((cap, WEIGHT_ROW_BYTES), dtype=torch.uint8, pin_memory=True)
            s_buf = torch.empty((cap, SCALE_ROW_BYTES), dtype=torch.uint8, pin_memory=True)
            w_np = w_buf.numpy()
            s_np = s_buf.numpy()
        else:
            w_np = np.empty((cap, WEIGHT_ROW_BYTES), dtype=np.uint8)
            s_np = np.empty((cap, SCALE_ROW_BYTES), dtype=np.uint8)
            w_buf, s_buf = w_np, s_np
        self._staging[layer_idx] = (cap, w_buf, s_buf, w_np, s_np)
        return w_buf, s_buf, w_np, s_np

    def prefetch_layer_async(
        self,
        layer_id: int,
        row_ids: np.ndarray,
        *,
        is_global_ids: bool = False,
        priority: int | None = None,
    ) -> LayerPrefetchHandle:
        """Submit non-blocking io_uring prefetch for one Engram layer.

        row_ids: [num_tokens, part_n_hash_cols] int32 (local IDs, or global IDs if is_global_ids=True).
        priority: default HIGH (1) for first Engram layer (L1, 0.6 ms window), LOW (0) for L14 (8.5 ms window).
        """
        meta = self.layers_by_id[layer_id]
        arr = np.ascontiguousarray(row_ids, dtype=np.int32)
        if arr.ndim == 2:
            num_tokens, cols = arr.shape
            assert cols == meta.part_n_hash_cols, (
                f"Expected {meta.part_n_hash_cols} local heads, got {cols}"
            )
            n_rows = num_tokens * cols
        elif arr.ndim == 1:
            n_rows = int(arr.shape[0])
            num_tokens = n_rows // meta.part_n_hash_cols
        else:
            raise ValueError(f"row_ids must be 1D or 2D, got shape {arr.shape}")

        if priority is None:
            priority = 1 if meta.layer_idx == 0 else 0

        w_buf, s_buf, w_np, s_np = self._get_staging(meta.layer_idx, max(1, n_rows))
        t0 = time.monotonic_ns()
        rid = self._lib.engram_prefetch_async(
            self._eng,
            meta.layer_idx,
            arr.ctypes.data,
            int(n_rows),
            1 if is_global_ids else 0,
            int(priority),
            w_np.ctypes.data,
            s_np.ctypes.data,
        )
        if rid < 0:
            raise OSError(-int(rid), f"engram_prefetch_async(L{layer_id}) failed")

        return LayerPrefetchHandle(
            layer_id=meta.layer_id,
            layer_idx=meta.layer_idx,
            req_id=int(rid),
            num_tokens=num_tokens,
            part_n_hash_cols=meta.part_n_hash_cols,
            row_ids_buf=arr,
            out_weights_buf=w_buf,
            out_scales_buf=s_buf,
            out_weights_np=w_np,
            out_scales_np=s_np,
            submit_t0_ns=t0,
        )

    def prefetch_all_from_global_hashes(
        self,
        hasher: EngramEarlyHasher,
        global_hashes: np.ndarray,
    ) -> dict[int, LayerPrefetchHandle]:
        """Layer-0 ingress: submit L1 (HIGH) and L14 (LOW) prefetches immediately."""
        handles: dict[int, LayerPrefetchHandle] = {}
        for meta in self.layers_by_idx:
            local_rows = hasher.extract_local_rows(
                global_hashes,
                layer_idx=meta.layer_idx,
                head_start=meta.head_start,
                part_cols=meta.part_n_hash_cols,
                vocab_start=meta.vocab_start_idx,
                part_rows=meta.part_num_embeddings,
            )
            handles[meta.layer_id] = self.prefetch_layer_async(
                meta.layer_id,
                local_rows,
                is_global_ids=False,
                priority=1 if meta.layer_idx == 0 else 0,
            )
        return handles

    def wait_raw(self, handle: LayerPrefetchHandle) -> tuple[np.ndarray, np.ndarray]:
        """Wait for async prefetch completion and return ([T, H_loc, 256], [T, H_loc, 8]) uint8 views."""
        if not handle.completed:
            t_wait0 = time.monotonic_ns()
            elapsed = ctypes.c_double(0.0)
            rc = self._lib.engram_wait_request(self._eng, handle.req_id, ctypes.byref(elapsed))
            t_wait1 = time.monotonic_ns()
            if rc != 0:
                raise OSError(-rc, f"engram_wait_request(L{handle.layer_id}) failed")
            handle.io_elapsed_us = float(elapsed.value)
            handle.exposed_wait_us = (t_wait1 - t_wait0) / 1000.0
            handle.completed = True

        n_rows = handle.num_tokens * handle.part_n_hash_cols
        w_view = handle.out_weights_np[:n_rows].reshape(
            handle.num_tokens, handle.part_n_hash_cols, WEIGHT_ROW_BYTES
        )
        s_view = handle.out_scales_np[:n_rows].reshape(
            handle.num_tokens, handle.part_n_hash_cols, SCALE_ROW_BYTES
        )
        return w_view, s_view

    def _get_gpu_staging(self, layer_idx: int, device: Any, n_rows: int) -> tuple[Any, Any]:
        dev_idx = int(getattr(device, "index", 0) or 0)
        key = (layer_idx, dev_idx)
        cur = self._gpu_staging.get(key)
        if cur is not None and cur[0] >= n_rows:
            return cur[1], cur[2]
        cap = max(4096, 1 << (max(1, n_rows) - 1).bit_length())
        w_dev = torch.empty((cap, WEIGHT_ROW_BYTES), dtype=torch.uint8, device=device)
        s_dev = torch.empty((cap, SCALE_ROW_BYTES), dtype=torch.uint8, device=device)
        self._gpu_staging[key] = (cap, w_dev, s_dev)
        return w_dev, s_dev

    def wait_bf16_gpu_into(
        self,
        handle: LayerPrefetchHandle,
        out_bf16: Any,
        stream: Any | None = None,
    ) -> Any:
        """Wait for NVMe prefetch, H2D copy compact 264B/row, and dequantize IN-PLACE into out_bf16.

        Preserves static buffer addresses required by BreakableCUDAGraphCapture / piecewise CUDA graphs.
        """
        if torch is None:
            raise RuntimeError("PyTorch required for wait_bf16_gpu_into")
        w_np, s_np = self.wait_raw(handle)
        n_rows = handle.num_tokens * handle.part_n_hash_cols
        if n_rows == 0:
            return out_bf16

        shape_w = (handle.num_tokens, handle.part_n_hash_cols, WEIGHT_ROW_BYTES)
        shape_s = (handle.num_tokens, handle.part_n_hash_cols, SCALE_ROW_BYTES)
        if self.pin_staging_memory:
            w_cpu = handle.out_weights_buf[:n_rows].reshape(shape_w)
            s_cpu = handle.out_scales_buf[:n_rows].reshape(shape_s)
        else:
            w_cpu = torch.from_numpy(w_np)
            s_cpu = torch.from_numpy(s_np)

        device = out_bf16.device
        if device.type == "cuda":
            w_stage, s_stage = self._get_gpu_staging(handle.layer_idx, device, n_rows)
            w_dev = w_stage[:n_rows].reshape(shape_w)
            s_dev = s_stage[:n_rows].reshape(shape_s)
            ctx = torch.cuda.stream(stream) if stream is not None else None
            if ctx is not None:
                with ctx:
                    w_dev.copy_(w_cpu, non_blocking=self.pin_staging_memory)
                    s_dev.copy_(s_cpu, non_blocking=self.pin_staging_memory)
                    return dequant_engram_rows_to_bf16(w_dev, s_dev, out=out_bf16)
            w_dev.copy_(w_cpu, non_blocking=self.pin_staging_memory)
            s_dev.copy_(s_cpu, non_blocking=self.pin_staging_memory)
            return dequant_engram_rows_to_bf16(w_dev, s_dev, out=out_bf16)

        return dequant_engram_rows_to_bf16(w_cpu, s_cpu, out=out_bf16)

    def wait_bf16_gpu(
        self,
        handle: LayerPrefetchHandle,
        device: Any = "cuda",
        stream: Any | None = None,
    ) -> Any:
        """Wait for NVMe prefetch, H2D copy compact 264B/row, and dequantize bit-exact to BF16 on GPU."""
        if torch is None:
            raise RuntimeError("PyTorch required for wait_bf16_gpu")
        out = torch.empty(
            (handle.num_tokens, handle.part_n_hash_cols, WEIGHT_ROW_BYTES),
            dtype=torch.bfloat16,
            device=device,
        )
        return self.wait_bf16_gpu_into(handle, out, stream=stream)

    def set_keepalive(self, interval_ms: int) -> None:
        rc = self._lib.engram_set_keepalive(self._eng, int(interval_ms))
        if rc != 0:
            raise OSError(-rc, "engram_set_keepalive failed")

    def set_keepalive_window_ms(self, window_ms: int) -> None:
        rc = self._lib.engram_set_keepalive_window_ms(self._eng, int(window_ms))
        if rc != 0:
            raise OSError(-rc, "engram_set_keepalive_window_ms failed")

    def set_spin_us(self, spin_us: int) -> None:
        rc = self._lib.engram_set_spin_us(self._eng, int(spin_us))
        if rc != 0:
            raise OSError(-rc, "engram_set_spin_us failed")

    def reset_caches(self) -> None:
        self._lib.engram_reset_caches(self._eng)

    def reset_stats(self) -> None:
        self._lib.engram_reset_stats(self._eng)

    def get_stats(self) -> dict[str, Any]:
        st = EngramStats()
        self._lib.engram_get_stats(self._eng, ctypes.byref(st))
        return st.to_dict()


# =============================================================================
# 6. Drop-In vLLM-Compatible EngramNVMeLayer (bridges wkv + _fused_engram_post_wkv)
# =============================================================================

if nn is not None:
    class EngramNVMeLayer(nn.Module):
        """Drop-in NVMe-backed Engram module for DeepseekV41ForCausalLM.

        Replaces ParallelEngramEmbedding's 94.42 GiB RAM/VRAM table with zero-VRAM
        async io_uring NVMe streaming while keeping exact wkv + _fused_engram_post_wkv_kernel
        numerics (max_abs_diff == 0.0).
        """

        def __init__(
            self,
            engine: EngramNVMeEngine,
            layer_id: int,
            wkv: Callable[[Any], Any],
            q_weight: Any,
            k_weight: Any,
            *,
            eps: float = 1e-20,
            clamp_value: float = 1e-6,
            tp_all_gather: Callable[[Any], Any] | None = None,
        ) -> None:
            super().__init__()
            self.engine = engine
            self.layer_id = int(layer_id)
            self.meta = engine.layers_by_id[self.layer_id]
            self.wkv = wkv
            self.q_weight = q_weight
            self.k_weight = k_weight
            self.eps = float(eps)
            self.clamp_value = float(clamp_value)
            self.tp_all_gather = tp_all_gather
            self._pending: LayerPrefetchHandle | None = None

        def prepare_embeddings(self, hash_ids: Any, *, priority: int | None = None) -> LayerPrefetchHandle:
            """Launch async io_uring NVMe prefetch from [T, 24] global hash_ids (CPU or GPU)."""
            if torch.is_tensor(hash_ids):
                ids_np = hash_ids.detach().cpu().numpy().astype(np.int32, copy=False)
            else:
                ids_np = np.asarray(hash_ids, dtype=np.int32)
            local_slice = ids_np[:, self.meta.head_start : self.meta.head_end]
            handle = self.engine.prefetch_layer_async(
                self.layer_id,
                local_slice,
                is_global_ids=True,
                priority=priority,
            )
            self._pending = handle
            return handle

        def embed_local(
            self,
            hash_ids: Any | None = None,
            device: Any = "cuda",
        ) -> Any:
            """Return this rank's [T, part_n_hash_cols, 256] BF16 embedding rows."""
            if self._pending is None:
                if hash_ids is None:
                    raise RuntimeError("No pending prefetch handle and no hash_ids provided")
                self.prepare_embeddings(hash_ids)
            handle = self._pending
            self._pending = None
            assert handle is not None
            return self.engine.wait_bf16_gpu(handle, device=device)

        def forward(
            self,
            hidden_states: Any,
            hash_ids: Any | None = None,
            token_mask: Any | None = None,
            *,
            other_rank_rows: Any | None = None,
        ) -> Any:
            """Run NVMe gather -> optional TP all_gather -> wkv -> _fused_engram_post_wkv_kernel."""
            local_rows = self.embed_local(hash_ids, device=hidden_states.device)
            if self.tp_all_gather is not None:
                all_rows = self.tp_all_gather(local_rows)
            elif other_rank_rows is not None:
                # Useful for single-node verification with Rank-0 + Rank-1 slices
                if self.meta.head_start == 0:
                    all_rows = torch.cat([local_rows, other_rank_rows], dim=1)
                else:
                    all_rows = torch.cat([other_rank_rows, local_rows], dim=1)
            else:
                all_rows = local_rows

            kv = self.wkv(all_rows.flatten(-2))
            del all_rows, local_rows  # Release pre-projection temporaries immediately
            return self._post_wkv(hidden_states, kv, token_mask)

        def _post_wkv(self, hidden_states: Any, kv: Any, token_mask: Any | None) -> Any:
            """Invoke upstream vLLM _fused_engram_post_wkv_kernel when available, else exact reference."""
            num_tokens, hc_mult, dim = hidden_states.shape
            num_kv_tokens = kv.shape[0]
            output = torch.empty_like(hidden_states)
            if num_tokens == 0:
                return output

            if hidden_states.is_cuda and triton is not None:
                try:
                    from vllm.models.deepseek_v41.common.engram import (
                        _fused_engram_post_wkv_kernel,
                    )

                    block_size = triton.next_power_of_2(dim)
                    num_warps = 8 if block_size >= 2048 else 4
                    mask = token_mask if token_mask is not None else hidden_states
                    _fused_engram_post_wkv_kernel[(num_tokens * hc_mult,)](
                        hidden_states,
                        kv,
                        self.q_weight,
                        self.k_weight,
                        mask,
                        output,
                        num_kv_tokens,
                        hidden_states.stride(0),
                        hidden_states.stride(1),
                        hidden_states.stride(2),
                        kv.stride(0),
                        kv.stride(1),
                        self.q_weight.stride(0),
                        self.q_weight.stride(1),
                        self.k_weight.stride(0),
                        self.k_weight.stride(1),
                        token_mask.stride(0) if token_mask is not None else 0,
                        output.stride(0),
                        output.stride(1),
                        output.stride(2),
                        self.eps,
                        self.clamp_value,
                        DIM=dim,
                        HC_MULT=hc_mult,
                        BLOCK_SIZE=block_size,
                        HAS_MASK=token_mask is not None,
                        num_warps=num_warps,
                    )
                    return output
                except ImportError:
                    pass

            # Exact FP32 reference matching _fused_engram_post_wkv_kernel
            h_f = hidden_states.float()
            kv_f = kv.float()
            keys = kv_f[:, : hc_mult * dim].view(num_kv_tokens, hc_mult, dim)
            val = kv_f[:, hc_mult * dim :].view(num_kv_tokens, 1, dim)
            q_f = self.q_weight.float().unsqueeze(0)
            k_f = self.k_weight.float().unsqueeze(0)

            h_rms = torch.rsqrt((h_f * h_f).mean(dim=-1, keepdim=True) + self.eps)
            k_rms = torch.rsqrt((keys * keys).mean(dim=-1, keepdim=True) + self.eps)
            dot = (h_f * q_f * k_f * keys).sum(dim=-1, keepdim=True)
            dot = dot * h_rms * k_rms * (dim ** -0.5)
            gate_in = torch.sqrt(torch.clamp(dot.abs(), min=self.clamp_value))
            gate_in = torch.where(dot < 0.0, -gate_in, gate_in)
            gate = torch.sigmoid(gate_in)
            if token_mask is not None:
                gate = torch.where(token_mask.view(-1, 1, 1), gate, torch.zeros_like(gate))
            output.copy_((h_f + gate * val).to(hidden_states.dtype))
            return output


# =============================================================================
# 7. Carbon Directive 1: Piecewise CUDA-Graph Splitting Ops (Zero Stale Replay)
# =============================================================================

SURGICAL_ENGRAM_SPLITTING_OPS: tuple[str, ...] = (
    "surgical::engram_prefetch",
    "surgical::engram_wait_dequant",
)


class _EngramGraphRegistry:
    """Process-local runtime binding for piecewise CUDA-Graph splitting ops.

    Piecewise CUDA graphs split capture at `surgical::engram_prefetch` and
    `surgical::engram_wait_dequant` so CPU io_uring submission, completion waits,
    and H2D staging ALWAYS execute live on every graph replay with fresh input_ids
    (never replaying stale capture bytes!).
    """

    def __init__(self) -> None:
        self.hasher: EngramEarlyHasher | None = None
        self.engine: EngramNVMeEngine | None = None
        self.layers: dict[int, Any] = {}
        self.pending_handles: dict[int, LayerPrefetchHandle] = {}
        self.prefetch_calls: int = 0
        self.wait_calls: int = 0

    def bind(
        self,
        *,
        hasher: EngramEarlyHasher,
        engine: EngramNVMeEngine,
        layers: dict[int, Any] | None = None,
    ) -> None:
        self.hasher = hasher
        self.engine = engine
        self.layers = dict(layers) if layers is not None else {}
        self.pending_handles.clear()

    def clear(self) -> None:
        self.hasher = None
        self.engine = None
        self.layers.clear()
        self.pending_handles.clear()


_ENGRAM_GRAPH_REGISTRY = _EngramGraphRegistry()
_SURGICAL_OPS_REGISTERED = False


def get_engram_graph_registry() -> _EngramGraphRegistry:
    return _ENGRAM_GRAPH_REGISTRY


def register_engram_splitting_ops() -> tuple[str, ...]:
    """Register `torch.ops.surgical.engram_prefetch` and `engram_wait_dequant`."""
    global _SURGICAL_OPS_REGISTERED
    if torch is None:
        return SURGICAL_ENGRAM_SPLITTING_OPS
    if _SURGICAL_OPS_REGISTERED:
        return SURGICAL_ENGRAM_SPLITTING_OPS

    @torch.library.custom_op("surgical::engram_prefetch", mutates_args=())
    def engram_prefetch(
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> torch.Tensor:
        reg = _ENGRAM_GRAPH_REGISTRY
        if reg.hasher is None or reg.engine is None:
            raise RuntimeError("surgical::engram_prefetch called before bind()")
        ids_np = input_ids.detach().cpu().numpy().astype(np.int32, copy=False)
        pos_np = positions.detach().cpu().numpy().astype(np.int64, copy=False)
        qsl_np = query_start_loc.detach().cpu().numpy().astype(np.int32, copy=False)
        gh = reg.hasher.hash_cpu(ids_np, pos_np, qsl_np)
        handles = reg.engine.prefetch_all_from_global_hashes(reg.hasher, gh)
        reg.pending_handles = handles
        for lid, layer in reg.layers.items():
            if lid in handles:
                layer._pending = handles[lid]
        reg.prefetch_calls += 1
        # Return a tiny dummy token tensor so TorchDynamo preserves causal data dependency
        return torch.empty((1,), dtype=torch.int32, device=input_ids.device)

    @engram_prefetch.register_fake
    def _engram_prefetch_fake(
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty((1,), dtype=torch.int32, device=input_ids.device)

    @torch.library.custom_op("surgical::engram_wait_dequant", mutates_args=())
    def engram_wait_dequant(
        hidden_states: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        reg = _ENGRAM_GRAPH_REGISTRY
        if reg.engine is None:
            raise RuntimeError("surgical::engram_wait_dequant called before bind()")
        handle = reg.pending_handles.pop(int(layer_id), None)
        if handle is None and int(layer_id) in reg.layers:
            handle = reg.layers[int(layer_id)]._pending
            reg.layers[int(layer_id)]._pending = None
        if handle is None:
            raise RuntimeError(
                f"surgical::engram_wait_dequant(layer_id={layer_id}) called with no pending prefetch!"
            )
        out = reg.engine.wait_bf16_gpu(handle, device=hidden_states.device)
        reg.wait_calls += 1
        return out

    @engram_wait_dequant.register_fake
    def _engram_wait_dequant_fake(
        hidden_states: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        reg = _ENGRAM_GRAPH_REGISTRY
        part_cols = 12
        if reg.engine is not None and int(layer_id) in reg.engine.layers_by_id:
            part_cols = reg.engine.layers_by_id[int(layer_id)].part_n_hash_cols
        return torch.empty(
            (hidden_states.shape[0], part_cols, WEIGHT_ROW_BYTES),
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )

    _SURGICAL_OPS_REGISTERED = True
    return SURGICAL_ENGRAM_SPLITTING_OPS


# =============================================================================
# 8. Carbon Directive M4-2: Zero-VRAM NVMe Adapter for Upstream vLLM Engram
# =============================================================================

_SHARED_NVME_ENGINES: dict[str, EngramNVMeEngine] = {}
_SHARED_NVME_ENGINE_LOCK = None


def _get_engine_lock():
    global _SHARED_NVME_ENGINE_LOCK
    if _SHARED_NVME_ENGINE_LOCK is None:
        import threading

        _SHARED_NVME_ENGINE_LOCK = threading.Lock()
    return _SHARED_NVME_ENGINE_LOCK


def resolve_engram_dir_for_rank(model_dir: str | pathlib.Path | None = None, tp_rank: int = 0) -> pathlib.Path:
    """Resolve the NVMe Engram directory (containing engram_tp2_manifest.json) for this rank."""
    env_dir = os.environ.get("SURGICAL_ENGRAM_DIR")
    if env_dir:
        p = pathlib.Path(env_dir)
        if (p / "engram_tp2_manifest.json").exists():
            return p
        if (p / "engram" / "engram_tp2_manifest.json").exists():
            return p / "engram"
        raise FileNotFoundError(f"SURGICAL_ENGRAM_DIR={env_dir} missing engram_tp2_manifest.json")

    candidates: list[pathlib.Path] = []
    if model_dir is not None:
        md = pathlib.Path(model_dir)
        candidates.extend([md / "engram", md])
        if md.name.endswith(("-rank0", "-rank1")):
            alt = md.with_name(md.name[:-1] + str(tp_rank))
            candidates.append(alt / "engram")
    for cand in candidates:
        if (cand / "engram_tp2_manifest.json").exists():
            return cand
    raise FileNotFoundError(
        f"Could not locate engram_tp2_manifest.json for tp_rank={tp_rank} (checked {[str(c) for c in candidates]})"
    )


def get_or_open_shared_engram_engine(engram_dir: str | pathlib.Path) -> EngramNVMeEngine:
    """Open (strictly post-weight-load per Directive 2) or reuse the rank-local EngramNVMeEngine."""
    key = str(pathlib.Path(engram_dir).resolve())
    with _get_engine_lock():
        eng = _SHARED_NVME_ENGINES.get(key)
        if eng is not None and getattr(eng, "_eng", None):
            return eng
        row_cache_mb = int(os.environ.get("ENGRAM_ROW_CACHE_MB", "1024"))
        scale_cache_mb = int(os.environ.get("ENGRAM_SCALE_CACHE_MB", "128"))
        num_rings = int(os.environ.get("ENGRAM_NUM_RINGS", "4"))
        ring_entries = int(os.environ.get("ENGRAM_RING_ENTRIES", "512"))
        keepalive_ms = int(os.environ.get("ENGRAM_KEEPALIVE_MS", "4"))
        pin_scales = os.environ.get("ENGRAM_PIN_SCALES", "auto")
        eng = EngramNVMeEngine(
            engram_dir=engram_dir,
            num_rings=num_rings,
            ring_entries=ring_entries,
            row_cache_bytes=row_cache_mb * 1024 * 1024,
            pin_scales=pin_scales,
            scale_cache_bytes=scale_cache_mb * 1024 * 1024,
            keepalive_interval_ms=keepalive_ms,
        )
        _SHARED_NVME_ENGINES[key] = eng
        return eng


def close_shared_engram_engines() -> None:
    """Cleanly close all shared rank-local EngramNVMeEngine instances."""
    with _get_engine_lock():
        for eng in list(_SHARED_NVME_ENGINES.values()):
            try:
                eng.close()
            except OSError as exc:
                print(f"[SurgicalV3][WARN] Engram engine close error: {exc}", flush=True)
        _SHARED_NVME_ENGINES.clear()


if nn is not None:
    class NVMeEngramEmbedding(nn.Module):
        """Zero-VRAM NVMe adapter replacing ParallelEngramEmbedding inside vLLM Engram.

        Carbon Directive M4-2 guarantees:
          1. Allocates 0 bytes for the 94.42 GiB/rank FP8 Engram tables during __init__
             (registers zero nn.Parameters so strict O_DIRECT completeness stays 0 unloaded).
          2. Opens EngramNVMeEngine strictly inside process_weights_after_loading() AFTER all
             resident backbone & DSpark weights have loaded (Directive 2).
          3. Consumes upstream DeepseekV4Model.forward()'s exact GPU `engram_hashes`
             (preserving NgramHashState lookback_token_ids across decode/chunked-prefill/DSpark
             verify steps and VL image_sentinel_mask DEAD_ID=-1 gating).
          4. Writes dequantized [T, 12, 256] BF16 rows IN-PLACE into upstream Engram's static
             `self.staged_rows[:T]` buffer inside @eager_break_during_capture segments, keeping
             upstream Engram.embed()'s TP=2 tensor_model_parallel_all_gather(rows, dim=1) and
             resident MXFP8 ColumnParallelLinear `self.wkv` 100% intact.
        """

        def __init__(
            self,
            num_embeddings: int,
            dim: int,
            head_sizes: tuple[int, ...],
            *,
            layer_id: int,
            layer_hash_index: int,
            tp_size: int | None = None,
            tp_rank: int | None = None,
            packed_fp4: bool = False,
            engram_dir: str | pathlib.Path | None = None,
        ) -> None:
            super().__init__()
            if tp_size is None or tp_rank is None:
                try:
                    from vllm.distributed import (
                        get_tensor_model_parallel_rank,
                        get_tensor_model_parallel_world_size,
                    )

                    tp_size = get_tensor_model_parallel_world_size()
                    tp_rank = get_tensor_model_parallel_rank()
                except (ImportError, AssertionError, RuntimeError):
                    tp_size = 1
                    tp_rank = 0

            self.layer_id = int(layer_id)
            self.layer_hash_index = int(layer_hash_index)
            self.num_embeddings = int(num_embeddings)
            self.dim = int(dim)
            self.block_size = SCALE_BLOCK_SIZE
            self.packed_fp4 = bool(packed_fp4)
            self.dp_size = 1
            self.tp_size = int(tp_size)
            self.tp_rank = int(tp_rank)
            self.cpu_offload = bool(torch.get_default_device().type != "meta")
            self.peer_rows = 0
            self._packed = None
            self._skip_layerwise_reload = True

            self.n_hash_cols = len(head_sizes)
            self.part_n_hash_cols = (self.n_hash_cols + self.tp_size - 1) // self.tp_size
            assert (self.tp_size - 1) * self.part_n_hash_cols < self.n_hash_cols, (
                f"Engram sharding leaves ranks without hash heads: {self.n_hash_cols} over TP={self.tp_size}"
            )
            self.head_start = self.tp_rank * self.part_n_hash_cols
            self.head_end = min(self.head_start + self.part_n_hash_cols, self.n_hash_cols)
            self.vocab_start_idx = int(sum(head_sizes[: self.head_start]))
            self.vocab_end_idx = int(sum(head_sizes[: self.head_end]))
            self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx

            self._explicit_engram_dir = pathlib.Path(engram_dir) if engram_dir is not None else None
            self._engine: EngramNVMeEngine | None = None
            self._pending_nvme: tuple[LayerPrefetchHandle, Any] | None = None

            # Pinned host staging for tiny [T, part_n_hash_cols] int32 hash_ids D2H copy
            self._hash_host_cap: int = 0
            self._hash_host_buf: Any = None
            self._hash_host_np: np.ndarray | None = None
            self._d2h_event: Any = None

            # Live activation telemetry (proves non-dead lookback_token_ids & NVMe reads)
            self.prefetch_calls: int = 0
            self.wait_calls: int = 0
            self.total_tokens_seen: int = 0
            self.valid_hash_tokens_seen: int = 0
            self._log_every: int = int(os.environ.get("SURGICAL_ENGRAM_LOG_EVERY", "250"))

        def bind_engine(self, engine: EngramNVMeEngine) -> None:
            meta = engine.layers_by_id[self.layer_id]
            if (
                meta.part_num_embeddings != self.part_num_embeddings
                or meta.vocab_start_idx != self.vocab_start_idx
                or meta.head_start != self.head_start
                or meta.part_n_hash_cols != self.part_n_hash_cols
            ):
                raise ValueError(
                    f"NVMeEngramEmbedding(L{self.layer_id}, rank={self.tp_rank}) manifest mismatch: "
                    f"expected (rows={self.part_num_embeddings}, vstart={self.vocab_start_idx}, "
                    f"hstart={self.head_start}, hcols={self.part_n_hash_cols}) vs manifest "
                    f"(rows={meta.part_num_embeddings}, vstart={meta.vocab_start_idx}, "
                    f"hstart={meta.head_start}, hcols={meta.part_n_hash_cols})"
                )
            self._engine = engine

        def process_weights_after_loading(self) -> None:
            """Carbon Directive 2 & M4-2: open EngramNVMeEngine strictly post-weight-load."""
            if self._engine is not None:
                return
            model_dir: str | pathlib.Path | None = self._explicit_engram_dir
            if model_dir is None:
                try:
                    from vllm.config import get_current_vllm_config

                    vcfg = get_current_vllm_config()
                    model_dir = vcfg.model_config.model_weights or vcfg.model_config.model
                except (ImportError, AssertionError, RuntimeError):
                    model_dir = None
            engram_dir = resolve_engram_dir_for_rank(model_dir, tp_rank=self.tp_rank)
            engine = get_or_open_shared_engram_engine(engram_dir)
            self.bind_engine(engine)
            st = engine.get_stats()
            print(
                f"[SurgicalV3] NVMeEngramEmbedding L{self.layer_id} (rank={self.tp_rank}/{self.tp_size}) "
                f"bound post-load: dir={engram_dir}, rows={self.part_num_embeddings}, "
                f"heads=[{self.head_start}:{self.head_end}), pin_scales={st['pin_scales_effective']}, "
                f"row_cache_MiB={st['row_cache_bytes'] // (1024 * 1024)}",
                flush=True,
            )

        def collapse_huge_pages(self) -> None:
            """Directive M4-3: zero-table NVMe adapter skips MADV_COLLAPSE cleanly."""
            return

        def _get_hash_host_buf(self, num_tokens: int) -> tuple[Any, np.ndarray]:
            if self._hash_host_cap >= num_tokens and self._hash_host_buf is not None:
                assert self._hash_host_np is not None
                return self._hash_host_buf, self._hash_host_np
            cap = max(256, 1 << (max(1, num_tokens) - 1).bit_length())
            pin = bool(torch.cuda.is_available())
            buf = torch.empty((cap, self.part_n_hash_cols), dtype=torch.int32, pin_memory=pin)
            arr = buf.numpy()
            self._hash_host_cap = cap
            self._hash_host_buf = buf
            self._hash_host_np = arr
            return buf, arr

        def prefetch_from_gpu_hashes(self, hash_ids: Any, rows: Any) -> None:
            """Launch non-blocking io_uring NVMe prefetch from upstream GPU hash_ids [T, 24]."""
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "FATAL: NVMeEngramEmbedding.prefetch_from_gpu_hashes invoked during active CUDA "
                    "stream capture! Use PIECEWISE cudagraph_mode (not FULL) for DeepseekV41 target."
                )
            num_tokens = int(hash_ids.shape[0])
            if num_tokens == 0:
                self._pending_nvme = None
                return
            if self._engine is None:
                rows.zero_()
                self._pending_nvme = None
                return

            local_gpu = hash_ids[:, self.head_start : self.head_end]
            if local_gpu.dtype != torch.int32:
                local_gpu = local_gpu.to(torch.int32)
            local_gpu = local_gpu.contiguous()

            host_buf, host_np = self._get_hash_host_buf(num_tokens)
            host_view = host_buf[:num_tokens]
            if local_gpu.is_cuda:
                if self._d2h_event is None:
                    self._d2h_event = torch.cuda.Event()
                host_view.copy_(local_gpu, non_blocking=True)
                self._d2h_event.record(torch.cuda.current_stream(local_gpu.device))
                self._d2h_event.synchronize()
            else:
                host_view.copy_(local_gpu)

            local_np = host_np[:num_tokens]
            self.prefetch_calls += 1
            self.total_tokens_seen += num_tokens
            if num_tokens <= 64:
                self.valid_hash_tokens_seen += int((local_np >= 0).any(axis=1).sum())
            else:
                # Fast sample check for huge prefill chunks
                self.valid_hash_tokens_seen += int((local_np[:, 0] >= 0).sum())

            handle = self._engine.prefetch_layer_async(
                self.layer_id,
                local_np,
                is_global_ids=True,
                priority=1 if self.layer_hash_index == 0 else 0,
            )
            self._pending_nvme = (handle, rows)

        def wait_into_staged_rows(self) -> None:
            """Wait for pending NVMe prefetch and dequantize IN-PLACE into static staged_rows."""
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "FATAL: NVMeEngramEmbedding.wait_into_staged_rows invoked during active CUDA "
                    "stream capture! Use PIECEWISE cudagraph_mode (not FULL) for DeepseekV41 target."
                )
            pending = self._pending_nvme
            self._pending_nvme = None
            if pending is None or self._engine is None:
                return
            handle, rows = pending
            self._engine.wait_bf16_gpu_into(handle, rows)
            self.wait_calls += 1
            if self._log_every > 0 and (
                self.wait_calls == 1 or self.wait_calls % self._log_every == 0
            ):
                st = self._engine.get_stats()
                print(
                    f"[SurgicalV3] NVMeEngram L{self.layer_id} rank={self.tp_rank}: "
                    f"calls={self.wait_calls} tokens={self.total_tokens_seen} "
                    f"valid_hash_tokens={self.valid_hash_tokens_seen} "
                    f"nvme_w_reads={st['weight_nvme_reads']} nvme_s_reads={st['scale_nvme_reads']} "
                    f"row_hits={st['row_cache_hits']} row_misses={st['row_cache_misses']} "
                    f"last_us={st['last_request_us']:.1f}",
                    flush=True,
                )

        def lookup(self, hash_ids: Any, out: Any, background: bool = False) -> None:
            """Synchronous fallback (async _start_prefetch/_finish_prefetch is primary)."""
            _ = background
            self.prefetch_from_gpu_hashes(hash_ids, out)
            self.wait_into_staged_rows()

        def get_telemetry(self) -> dict[str, Any]:
            st = self._engine.get_stats() if self._engine is not None else {}
            return {
                "layer_id": self.layer_id,
                "tp_rank": self.tp_rank,
                "tp_size": self.tp_size,
                "prefetch_calls": self.prefetch_calls,
                "wait_calls": self.wait_calls,
                "total_tokens_seen": self.total_tokens_seen,
                "valid_hash_tokens_seen": self.valid_hash_tokens_seen,
                "engine_stats": st,
            }


class NVMeCoalescedEngramBatch:
    """Directive M5-4: Coalesce pre-Layer-0 (L1, L14) Engram prefetches into ONE eager break.

    Replaces the back-to-back per-layer `engram.prepare_embeddings(...)` loop in
    DeepseekV4Model.forward() (which triggered 2 consecutive @eager_break_during_capture
    breaks with 0 GPU kernels between them -> 'The CUDA Graph is empty' warning and 2x
    synchronous D2H copies) with:
      1. ONE pre-Layer-0 @eager_break_during_capture boundary per forward step.
      2. ONE contiguous [num_layers, T, part_n_hash_cols] int32 D2H copy + ONE CUDA event sync.
      3. Immediate dual-layer io_uring submission (L1 HIGH priority, L14 LOW priority).
    Leaves `layer._batch = None` on each Engram layer so `Engram.forward()` continues to run
    `self._finish_prefetch()` + upstream TP=2 `all_gather(rows, dim=1)` + resident MXFP8 `wkv`.
    """

    def __init__(self, layers: list[Any]) -> None:
        self.layers = list(layers)
        self.num_layers = len(self.layers)
        first_emb = self.layers[0].embed_tokens
        self.head_start = int(first_emb.head_start)
        self.head_end = int(first_emb.head_end)
        self.part_n_hash_cols = int(first_emb.part_n_hash_cols)
        self.uniform_heads = all(
            int(lay.embed_tokens.head_start) == self.head_start
            and int(lay.embed_tokens.head_end) == self.head_end
            for lay in self.layers
        )
        self._hash_host_cap: int = 0
        self._hash_host_buf: Any = None
        self._hash_host_np: np.ndarray | None = None
        self._d2h_event: Any = None
        self.coalesced_calls: int = 0
        self._routing_poll_fn: Callable[[], None] | None = None
        if os.environ.get("SURGICAL_ROUTING_CAPTURE_DIR"):
            import surgical_moe_quant as smq

            self._routing_poll_fn = smq.get_routing_recorder().poll_control_file

    def _get_host_buf(self, num_tokens: int) -> Any:
        if self._hash_host_cap >= num_tokens and self._hash_host_buf is not None:
            return self._hash_host_buf
        cap = max(256, 1 << (max(1, num_tokens) - 1).bit_length())
        pin = bool(torch is not None and torch.cuda.is_available())
        # Flat 1D pinned buffer so slicing [:L*T*H].view(L, T, H) is ALWAYS 100% C-contiguous!
        buf = torch.empty((self.num_layers * cap * self.part_n_hash_cols,), dtype=torch.int32, pin_memory=pin)
        self._hash_host_cap = cap
        self._hash_host_buf = buf
        return buf

    def _submit_coalesced_eager(self, hashes: Any) -> None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FATAL: NVMeCoalescedEngramBatch invoked during active CUDA stream capture! "
                "Use PIECEWISE cudagraph_mode (not FULL) for DeepseekV41 target."
            )
        if self._routing_poll_fn is not None:
            self._routing_poll_fn()

        num_tokens = int(hashes.shape[0])
        if num_tokens == 0:
            for lay in self.layers:
                lay.embed_tokens._pending_nvme = None
            return

        # Pre-weight-load / dummy profile pass: engine not yet opened
        if any(lay.embed_tokens._engine is None for lay in self.layers):
            for lay in self.layers:
                lay.staged_rows[:num_tokens].zero_()
                lay.embed_tokens._pending_nvme = None
            return

        if not self.uniform_heads:
            # Rare fallback if layers ever had differing head partitions
            for lay in self.layers:
                lay.embed_tokens.prefetch_from_gpu_hashes(
                    hashes[:, lay.layer_hash_index], lay.staged_rows[:num_tokens]
                )
            self.coalesced_calls += 1
            return

        # Single contiguous [L, T, part_n_hash_cols] int32 D2H transfer + ONE event sync
        layer_indices = [int(lay.layer_hash_index) for lay in self.layers]
        if layer_indices == list(range(self.num_layers)) and int(hashes.shape[1]) == self.num_layers:
            local_gpu = hashes[:, :, self.head_start : self.head_end].transpose(0, 1)
        else:
            local_gpu = torch.stack(
                [hashes[:, idx, self.head_start : self.head_end] for idx in layer_indices], dim=0
            )
        if local_gpu.dtype != torch.int32:
            local_gpu = local_gpu.to(torch.int32)
        local_gpu = local_gpu.contiguous()

        host_flat = self._get_host_buf(num_tokens)
        total_elems = self.num_layers * num_tokens * self.part_n_hash_cols
        host_view = host_flat[:total_elems].view(self.num_layers, num_tokens, self.part_n_hash_cols)
        if local_gpu.is_cuda:
            if self._d2h_event is None:
                self._d2h_event = torch.cuda.Event()
            host_view.copy_(local_gpu, non_blocking=True)
            self._d2h_event.record(torch.cuda.current_stream(local_gpu.device))
            self._d2h_event.synchronize()
        else:
            host_view.copy_(local_gpu)

        host_np = host_view.numpy()
        # Submit all layers (L1 HIGH priority, L14 LOW priority) in one non-blocking burst
        for slot_i, lay in enumerate(self.layers):
            emb = lay.embed_tokens
            local_np = host_np[slot_i]  # Already 100% C-contiguous [num_tokens, part_n_hash_cols] int32!
            emb.prefetch_calls += 1
            emb.total_tokens_seen += num_tokens
            if num_tokens <= 64:
                emb.valid_hash_tokens_seen += int((local_np >= 0).any(axis=1).sum())
            else:
                emb.valid_hash_tokens_seen += int((local_np[:, 0] >= 0).sum())
            handle = emb._engine.prefetch_layer_async(
                emb.layer_id,
                local_np,
                is_global_ids=True,
                priority=1 if emb.layer_hash_index == 0 else 0,
            )
            emb._pending_nvme = (handle, lay.staged_rows[:num_tokens])

        self.coalesced_calls += 1
        if self.coalesced_calls == 1:
            lids = [int(lay.embed_tokens.layer_id) for lay in self.layers]
            print(
                f"[SurgicalV3] Directive M5-4 coalesced Engram prefetch active: "
                f"layers={lids}, 1 eager break + 1 D2H sync per step (rank={self.layers[0].embed_tokens.tp_rank})",
                flush=True,
            )

    def prepare_embeddings(self, hashes: Any) -> None:
        self._submit_coalesced_eager(hashes)


_NVME_ENGRAM_PATCH_INSTALLED = False


def install_nvme_engram_patch(*, force: bool = False) -> bool:
    """Install Directive M4-2 zero-VRAM NVMe patch onto upstream vLLM Engram.

    Keeps upstream DeepseekV4Model.forward() engram_hash (exact NgramHashState
    lookback_token_ids + VL image_sentinel_mask DEAD_ID=-1), upstream Engram.embed()
    TP=2 tensor_model_parallel_all_gather(rows, dim=1) / _gather_columns, and resident
    MXFP8 ColumnParallelLinear `self.wkv` 100% untouched.
    """
    global _NVME_ENGRAM_PATCH_INSTALLED
    if _NVME_ENGRAM_PATCH_INSTALLED and not force:
        return True
    if torch is None:
        return False

    try:
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
        from vllm.models.deepseek_v41.common import engram as vllm_engram
    except ImportError:
        return False

    EngramCls = vllm_engram.Engram
    if getattr(EngramCls, "_surgical_nvme_patched", False) and not force:
        _NVME_ENGRAM_PATCH_INSTALLED = True
        return True

    orig_create_embedding = getattr(EngramCls, "_surgical_orig_create_embedding", EngramCls._create_embedding)
    orig_start_prefetch = getattr(EngramCls, "_surgical_orig_start_prefetch", EngramCls._start_prefetch)
    orig_finish_prefetch = getattr(EngramCls, "_surgical_orig_finish_prefetch", EngramCls._finish_prefetch)

    def _surgical_create_embedding(self, layout: Any, layer_hash_index: int) -> Any:
        if os.environ.get("SURGICAL_NVME_ENGRAM", "1") == "0":
            return orig_create_embedding(self, layout, layer_hash_index)
        head_sizes = tuple(size for order in layout.primes[layer_hash_index] for size in order)
        layer_id = int(layout.layer_ids[layer_hash_index])
        return NVMeEngramEmbedding(
            layout.num_embeddings[layer_hash_index],
            layout.head_dim,
            head_sizes,
            layer_id=layer_id,
            layer_hash_index=layer_hash_index,
            packed_fp4=layout.packed_fp4,
        )

    @eager_break_during_capture
    def _surgical_start_prefetch(self, hash_ids: torch.Tensor, rows: torch.Tensor) -> None:
        if isinstance(self.embed_tokens, NVMeEngramEmbedding):
            self.embed_tokens.prefetch_from_gpu_hashes(hash_ids, rows)
            return
        orig_start_prefetch(self, hash_ids, rows)

    @eager_break_during_capture
    def _surgical_finish_prefetch(self, event: Any) -> None:
        if isinstance(self.embed_tokens, NVMeEngramEmbedding):
            self.embed_tokens.wait_into_staged_rows()
            return
        orig_finish_prefetch(self, event)

    EngramCls._surgical_orig_create_embedding = orig_create_embedding
    EngramCls._surgical_orig_start_prefetch = orig_start_prefetch
    EngramCls._surgical_orig_finish_prefetch = orig_finish_prefetch
    EngramCls._create_embedding = _surgical_create_embedding
    EngramCls._start_prefetch = _surgical_start_prefetch
    EngramCls._finish_prefetch = _surgical_finish_prefetch
    EngramCls._surgical_nvme_patched = True

    # Directive M5-4: Coalesce pre-Layer-0 (L1, L14) Engram prefetches into ONE eager break
    # via EngramBatch.create() (decorating _submit_coalesced_eager with @eager_break_during_capture).
    if not getattr(NVMeCoalescedEngramBatch, "_surgical_eager_decorated", False):
        NVMeCoalescedEngramBatch._submit_coalesced_eager = eager_break_during_capture(
            NVMeCoalescedEngramBatch._submit_coalesced_eager
        )
        NVMeCoalescedEngramBatch._surgical_eager_decorated = True

    EngramBatchCls = getattr(vllm_engram, "EngramBatch", None)
    if EngramBatchCls is not None and not getattr(EngramBatchCls, "_surgical_coalesce_patched", False):
        orig_batch_create = EngramBatchCls.create

        @classmethod  # type: ignore[misc]
        def _surgical_engram_batch_create(cls: Any, layers: list[Any], max_tokens: int) -> Any:
            if (
                layers
                and os.environ.get("SURGICAL_COALESCE_ENGRAM_PREFETCH", "1") != "0"
                and all(isinstance(getattr(lay, "embed_tokens", None), NVMeEngramEmbedding) for lay in layers)
            ):
                return NVMeCoalescedEngramBatch(layers)
            return orig_batch_create.__func__(cls, layers, max_tokens)

        EngramBatchCls._surgical_orig_create = orig_batch_create
        EngramBatchCls.create = _surgical_engram_batch_create
        EngramBatchCls._surgical_coalesce_patched = True

    _NVME_ENGRAM_PATCH_INSTALLED = True
    return True
