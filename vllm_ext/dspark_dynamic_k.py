"""
Surgical V3-DSV41 — Milestone M4 SM121 DSpark Dynamic-K Speculative Gearbox
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Implements:
  1. Concurrency-aware Dynamic-K DSpark schedule for 2x DGX Spark (GB10 sm_121a):
       - c = 1..2 : k = 5  (verify batch M = 6..12, deep inside skinny moe_hybrid_sm121 sweet spot)
       - c = 3..4 : k = 3  (verify batch M = 12..16, bounded <= 24 hybrid decode budget)
       - c >= 5   : k = 0  (skip draft query pass while keeping DSpark context KV in sync)
  2. Allows DSpark's 3-layer drafter (which has NO Engram layers) to capture FULL_DECODE_ONLY
     CUDA graphs even when the 40-layer DeepseekV41 target runs in PIECEWISE cudagraph mode
     (required for @eager_break_during_capture NVMe Engram streaming).
"""

from __future__ import annotations

import os
from typing import Any

# Default M4 Dynamic-K schedule: (range_start, range_end, num_speculative_tokens)
DEFAULT_DSPARK_DYNAMIC_K_SCHEDULE: list[tuple[int, int, int]] = [
    (1, 2, 5),
    (3, 4, 3),
    (5, 256, 0),
]

DEFAULT_DSPARK_MAX_K: int = 5
HYBRID_VERIFY_TOKEN_CAP: int = 24


def dynamic_k_for_concurrency(
    concurrency: int,
    schedule: list[tuple[int, int, int]] = DEFAULT_DSPARK_DYNAMIC_K_SCHEDULE,
) -> int:
    """Return speculative draft depth k for active batch concurrency c >= 1."""
    if concurrency <= 0:
        return 0
    last_k = 0
    for lo, hi, k in schedule:
        if lo <= concurrency <= hi:
            return int(k)
        if concurrency > hi:
            last_k = int(k)
    return last_k


def build_dspark_speculative_config_dict(
    *,
    max_k: int = DEFAULT_DSPARK_MAX_K,
    schedule: list[tuple[int, int, int]] = DEFAULT_DSPARK_DYNAMIC_K_SCHEDULE,
    kv_cache_dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Return JSON-serializable --speculative-config payload for vLLM 0.35 DSpark."""
    # Validate every verifying batch stays within our M <= 24 hybrid decode ceiling
    for lo, hi, k in schedule:
        if k > 0:
            max_verify_tokens = hi * (1 + k)
            if max_verify_tokens > HYBRID_VERIFY_TOKEN_CAP:
                raise ValueError(
                    f"Dynamic-K entry ({lo}, {hi}, k={k}) yields max verify M={max_verify_tokens} "
                    f"> HYBRID_VERIFY_TOKEN_CAP={HYBRID_VERIFY_TOKEN_CAP}"
                )
    return {
        "method": "dspark",
        "num_speculative_tokens": int(max_k),
        "kv_cache_dtype": kv_cache_dtype,
        "num_speculative_tokens_per_batch_size": [
            [int(lo), int(hi), int(k)] for lo, hi, k in schedule
        ],
    }


_DSPARK_HOOKS_INSTALLED = False


def install_dspark_dynamic_k_hooks(*, force: bool = False) -> bool:
    """Allow DSpark 3L drafter FULL_DECODE_ONLY CUDA graphs under target PIECEWISE mode."""
    global _DSPARK_HOOKS_INSTALLED
    if _DSPARK_HOOKS_INSTALLED and not force:
        return True

    try:
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.attention.backend import AttentionCGSupport
        from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    except ImportError:
        return False

    if getattr(DFlashSpeculator, "_surgical_dspark_patched", False) and not force:
        _DSPARK_HOOKS_INSTALLED = True
        return True

    orig_init_cg = getattr(
        DFlashSpeculator, "_surgical_orig_init_cg", DFlashSpeculator.init_cudagraph_manager
    )

    def _surgical_init_cudagraph_manager(self: Any, cudagraph_mode: CUDAGraphMode) -> None:
        # Target DeepseekV41 uses PIECEWISE for NVMe Engram eager breaks, while the 3-layer
        # DSpark drafter has NO Engram layers and safely runs FULL_DECODE_ONLY graphs unless
        # explicitly disabled via SURGICAL_DSPARK_FULL_CG=0 or enforce_eager (NONE).
        allow_full = os.environ.get("SURGICAL_DSPARK_FULL_CG", "1") != "0"
        if (
            allow_full
            and cudagraph_mode != CUDAGraphMode.NONE
            and cudagraph_mode.decode_mode() != CUDAGraphMode.FULL
            and not self.context_kv_only
            and not self._replicated_pcp_draft
        ):
            supports_full = (
                self.attn_cg_support.min_cg_support.value
                >= AttentionCGSupport.UNIFORM_BATCH.value
            )
            if supports_full:
                self.query_cudagraph_manager = DFlashCudaGraphManager(
                    self.vllm_config,
                    self.device,
                    CUDAGraphMode.FULL_DECODE_ONLY,
                    decode_query_lens={self.num_query_per_req: self.max_num_reqs},
                )
                print(
                    f"[SurgicalV3] {self._speculator_name} drafter enabled FULL_DECODE_ONLY "
                    f"CUDA graphs alongside target {cudagraph_mode.name} mode.",
                    flush=True,
                )
                try:
                    import dsv41_odirect_loader as odl

                    odl.reclaim_uma_memory()
                except ImportError:
                    pass
                return
        orig_init_cg(self, cudagraph_mode)

    DFlashSpeculator._surgical_orig_init_cg = orig_init_cg
    DFlashSpeculator.init_cudagraph_manager = _surgical_init_cudagraph_manager
    DFlashSpeculator._surgical_dspark_patched = True

    # Zero-waste UMA patch: DSparkDeepseekV4ForCausalLM.__init__ constructs throwaway
    # VocabParallelEmbedding (0.616 GiB) + ParallelLMHead (0.616 GiB) = 1.233 GiB on CUDA
    # that load_dspark_model() immediately discards and aliases to the target model.
    # Allocate those aliased placeholders on `meta` device (0 bytes CUDA peak!).
    try:
        import functools
        import torch
        from vllm.models.deepseek_v41.nvidia import dspark as dspark_mod
    except ImportError:
        dspark_mod = None

    if dspark_mod is not None and not getattr(
        dspark_mod.DSparkDeepseekV4ForCausalLM, "_surgical_meta_alias_patched", False
    ):
        orig_dspark_init = dspark_mod.DSparkDeepseekV4ForCausalLM.__init__
        orig_embed_cls = dspark_mod.VocabParallelEmbedding
        orig_head_cls = dspark_mod.ParallelLMHead

        def _meta_embed(*args: Any, **kwargs: Any) -> Any:
            with torch.device("meta"):
                return orig_embed_cls(*args, **kwargs)

        def _meta_head(*args: Any, **kwargs: Any) -> Any:
            with torch.device("meta"):
                return orig_head_cls(*args, **kwargs)

        @functools.wraps(orig_dspark_init)
        def _surgical_dspark_init(self: Any, *args: Any, **kwargs: Any) -> None:
            if os.environ.get("SURGICAL_DSPARK_ZERO_WASTE_ALIAS", "1") == "0":
                return orig_dspark_init(self, *args, **kwargs)
            dspark_mod.VocabParallelEmbedding = _meta_embed  # type: ignore[assignment]
            dspark_mod.ParallelLMHead = _meta_head  # type: ignore[assignment]
            try:
                orig_dspark_init(self, *args, **kwargs)
            finally:
                dspark_mod.VocabParallelEmbedding = orig_embed_cls
                dspark_mod.ParallelLMHead = orig_head_cls

        dspark_mod.DSparkDeepseekV4ForCausalLM.__init__ = _surgical_dspark_init  # type: ignore[method-assign]
        dspark_mod.DSparkDeepseekV4ForCausalLM._surgical_meta_alias_patched = True

    _DSPARK_HOOKS_INSTALLED = True
    return True
