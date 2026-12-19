"""
Surgical V3-DSV41 — Guarded vLLM General Plugin Startup Hooks & Fail-Loud Watchdogs
Copyright 2026 Jeff (@jeff-defuser) and Contributors.
Licensed under the Apache License, Version 2.0 (Clean-Room, zero AGPL-3.0).

Auto-loaded in every vLLM process (API server, EngineCore, and TP workers) via
the `vllm.general_plugins` entry point installed in our Dockerfile.

Registers & verifies:
  1. Directive M4-1: SurgicalHybridMoEConfig (`surgical_hybrid_moe`) + SurgicalHybridMoEMethod
  2. Directive M4-2: Zero-VRAM NVMeEngramEmbedding patch onto upstream vLLM Engram
  3. Directive M4-3: SurgicalODirectModelLoader (`surgical_odirect`)
  4. Organ 6: SM121 DSpark Dynamic-K & FULL_DECODE_ONLY drafter CUDA-Graph hook
  5. M0 Audit Patch A: DSML finite-JSON NaN/Infinity guard (`#59585`)
  6. M0 Audit Patch B: `reasoning_effort="medium"` -> `"high"` OpenAI client compatibility guard
  7. Guardrails: EXPERT_TOPP=1.0 check & VLLM_SPARSE_INDEXER_MAX_LOGITS_MB default cap (512 MiB)
"""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
from typing import Any

_HOOKS_REGISTERED = False


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token}")


def _contains_non_finite(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_contains_non_finite(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_non_finite(v) for v in obj)
    return False


def install_dsml_finite_json_guard(*, force: bool = False) -> bool:
    """M0 Audit Fix (#59585): prevent NaN/Infinity emission in DeepSeek-V4/V4.1 DSML tool args."""
    try:
        from vllm.parser import deepseek_v4 as dsv4_parser
    except ImportError:
        return False

    if getattr(dsv4_parser, "_surgical_finite_json_patched", False) and not force:
        return True

    def _safe_json_loads(value: str) -> Any:
        parsed = json.loads(value, parse_constant=_reject_non_finite)
        if _contains_non_finite(parsed):
            raise ValueError("Non-finite float in DSML JSON argument")
        return parsed

    def _surgical_dsml_arg_converter(
        raw_args: str,
        partial: bool,
        *,
        param_re: Any = dsv4_parser._PARAM_RE,
        partial_param_re: Any = dsv4_parser._PARTIAL_PARAM_RE,
        param_start: str = dsv4_parser.DSML_PARAM_START,
    ) -> str:
        params: dict[str, object] = {}
        last_end = 0
        for m in param_re.finditer(raw_args):
            name, is_str, value = m.group(1), m.group(2), m.group(3)
            if is_str == "true":
                params[name] = value
            else:
                try:
                    params[name] = _safe_json_loads(value)
                except (json.JSONDecodeError, ValueError):
                    params[name] = value
            last_end = m.end()

        if partial:
            open_param = dsv4_parser._match_open_param(
                raw_args, last_end, partial_param_re, param_start
            )
            if open_param:
                name, is_str, value, _ = open_param
                if is_str == "true":
                    params[name] = value
                else:
                    with contextlib.suppress(json.JSONDecodeError, ValueError):
                        params[name] = _safe_json_loads(value)

        return json.dumps(params, ensure_ascii=False, allow_nan=False)

    dsv4_parser._dsml_arg_converter = _surgical_dsml_arg_converter
    # Clear cached ParserEngineConfig so deepseek_v4_config / deepseek_v41_config bind the guarded fn
    if hasattr(dsv4_parser.deepseek_v4_config, "cache_clear"):
        dsv4_parser.deepseek_v4_config.cache_clear()
    try:
        from vllm.parser import deepseek_v41 as dsv41_parser
    except ImportError:
        dsv41_parser = None
    if dsv41_parser is not None:
        dsv41_parser._dsml_arg_converter = _surgical_dsml_arg_converter
        if hasattr(dsv41_parser, "deepseek_v41_config") and hasattr(
            dsv41_parser.deepseek_v41_config, "cache_clear"
        ):
            dsv41_parser.deepseek_v41_config.cache_clear()

    dsv4_parser._surgical_finite_json_patched = True
    return True


def install_reasoning_effort_medium_guard(*, force: bool = False) -> bool:
    """Trap #11 guard: map OpenAI client reasoning_effort='medium' -> 'high' on DeepSeek-V4.1."""
    try:
        from vllm.tokenizers import deepseek_v41 as dsv41_tok
    except ImportError:
        return False

    cls = getattr(dsv41_tok, "DeepseekV41Tokenizer", None)
    if cls is None:
        return False
    if getattr(cls, "_surgical_medium_patched", False) and not force:
        return True

    orig_apply = getattr(cls, "apply_chat_template", None)
    if orig_apply is None:
        return False

    @functools.wraps(orig_apply)
    def _wrapped_apply_chat_template(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("reasoning_effort") == "medium":
            kwargs = dict(kwargs)
            kwargs["reasoning_effort"] = "high"
        return orig_apply(self, *args, **kwargs)

    cls.apply_chat_template = _wrapped_apply_chat_template
    cls._surgical_medium_patched = True
    return True


def register_all() -> dict[str, Any]:
    """Idempotent vllm.general_plugins entrypoint registering all Surgical V3-DSV41 organs."""
    global _HOOKS_REGISTERED
    if _HOOKS_REGISTERED:
        return {"already_registered": True}

    # Enforce quality-first & memory-safe defaults if caller did not explicitly override
    os.environ.setdefault("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")
    expert_topp = os.environ.get("EXPERT_TOPP", "1.0")
    if float(expert_topp) < 1.0 and os.environ.get("SURGICAL_ALLOW_EXPERT_DROPPING") != "1":
        raise RuntimeError(
            f"Quality Guardrail: EXPERT_TOPP={expert_topp} < 1.0 is forbidden by default "
            "(zero silent expert dropping). Set EXPERT_TOPP=1.0."
        )

    import dsv41_odirect_loader as odl
    import dspark_dynamic_k as ddk
    import engram_nvme_layer as enl
    import surgical_moe_quant as smq

    loader_cls = odl.register_surgical_odirect_loader()
    splitting_ops = enl.register_engram_splitting_ops()
    engram_patched = enl.install_nvme_engram_patch()
    dspark_patched = ddk.install_dspark_dynamic_k_hooks()
    dsml_patched = install_dsml_finite_json_guard()
    effort_patched = install_reasoning_effort_medium_guard()

    # Fail-loud organ check whenever running inside an actual vLLM runtime
    try:
        import vllm as _vllm_probe  # noqa: F401
        in_vllm_runtime = True
    except ImportError:
        in_vllm_runtime = False

    if in_vllm_runtime:
        missing_organs = [
            name
            for name, ok in (
                ("SurgicalHybridMoEConfig", smq.SurgicalHybridMoEConfig is not None),
                ("SurgicalODirectModelLoader", loader_cls is not None),
                ("NVMeEngramPatch", engram_patched),
                ("DSparkDynamicKHooks", dspark_patched),
                ("DSMLFiniteJSONGuard", dsml_patched),
                ("ReasoningEffortMediumGuard", effort_patched),
            )
            if not ok
        ]
        if missing_organs:
            raise RuntimeError(
                f"FATAL: Surgical V3-DSV41 organs failed to register inside vLLM runtime: {missing_organs}"
            )

    _HOOKS_REGISTERED = True
    summary = {
        "quant_config": smq.SurgicalHybridMoEConfig is not None,
        "odirect_loader": loader_cls is not None,
        "nvme_engram_patched": engram_patched,
        "engram_splitting_ops": list(splitting_ops),
        "dspark_dynamic_k_patched": dspark_patched,
        "dsml_finite_json_guard": dsml_patched,
        "reasoning_effort_medium_guard": effort_patched,
        "expert_topp": expert_topp,
        "indexer_max_logits_mb": os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"),
    }
    if os.environ.get("SURGICAL_QUIET_BANNER") != "1":
        print(f"[SurgicalV3] General plugin active (pid={os.getpid()}): {summary}", flush=True)
    return summary
