"""
Surgical V3-DSV41 — Milestone M0 48-Shard Manifest, TP=2 Shardability & License Firewall Verification Suite
Apache License 2.0 (Clean-Room)

Verifies from metadata-only Hugging Face receipts (reports/receipts/m0/manifests/):
  1. Complete 48-shard inventory across deepseek-ai/DeepSeek-V4.1-Flash-1214 (1589ebaad349),
     diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000, and
     LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4.
  2. 100% non-routed backbone spine parity (name, dtype, shape) across all 1,499 non-expert
     tensors in shards 03..42 between upstream 1214 and diffbot 3bpw.
  3. Exact TP=2 shardability & TensorCore / 128-wide EXL3 Hadamard / 16-wide NVFP4 scale alignment.
  4. Exact Stage-A and Stage-B per-rank unified-RAM and NVMe byte budgets (writing structured
     receipt to reports/receipts/m0/manifest_byte_ledger.json).
  5. Clean-Room Apache-2.0 License Firewall: zero AGPL-3.0 / vllm-exl3 code anywhere in dsv41-surgical-v3/.
"""

from __future__ import annotations

import json
import pathlib
import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST_ROOT = PROJECT_ROOT / "reports" / "receipts" / "m0" / "manifests"
LEDGER_OUT = PROJECT_ROOT / "reports" / "receipts" / "m0" / "manifest_byte_ledger.json"

GIB = 1024 ** 3
MIB = 1024 ** 2


@pytest.fixture(scope="module")
def manifests() -> dict[str, dict]:
    out = {}
    for key in ("deepseek_1214", "diffbot_exl3_3bpw", "libertaida_nvfp4"):
        p = MANIFEST_ROOT / key / "safetensors_headers.json"
        if not p.exists():
            pytest.skip(
                f"Raw 94 MB safetensors_headers.json not cached locally ({p.name}); "
                "run python3 scripts/m0_fetch_manifests.py to fetch full 144-shard headers."
            )
        out[key] = {
            "headers": json.loads(p.read_text()),
            "config": json.loads((MANIFEST_ROOT / key / "config.json").read_text()),
            "summary": json.loads((MANIFEST_ROOT / key / "manifest_summary.json").read_text()),
        }
    return out


def test_committed_manifest_summaries_and_byte_ledger() -> None:
    """Always runs on fresh clones using compact committed config, summary & byte-ledger JSONs."""
    for key in ("deepseek_1214", "diffbot_exl3_3bpw", "libertaida_nvfp4"):
        cfg = json.loads((MANIFEST_ROOT / key / "config.json").read_text())["text_config"]
        summary = json.loads((MANIFEST_ROOT / key / "manifest_summary.json").read_text())
        assert cfg["hidden_size"] == 5120
        assert cfg["moe_intermediate_size"] == 2304
        assert cfg["num_hidden_layers"] == 40
        assert cfg["n_routed_experts"] == 384
        assert cfg["num_experts_per_tok"] == 6
        assert cfg["swiglu_limit"] == 10.0
        assert summary["num_safetensors_shards"] == 48

    ds_summary = json.loads((MANIFEST_ROOT / "deepseek_1214" / "manifest_summary.json").read_text())
    assert ds_summary["resolved_sha"] == "1589ebaad349c28fa53ee02584ff0b48c1728522"
    assert ds_summary["num_tensors"] == 96085
    assert abs(ds_summary["total_tensor_gib"] - 475.2409) < 0.01

    assert LEDGER_OUT.is_file(), f"Missing committed byte ledger: {LEDGER_OUT}"
    ledger = json.loads(LEDGER_OUT.read_text())
    assert ledger["upstream_1214_sha"] == "1589ebaad349c28fa53ee02584ff0b48c1728522"
    assert ledger["stage_a"]["resident_weights_tp2_gib"] < 106.0
    assert ledger["stage_b"]["resident_weights_tp2_gib"] < 101.0
    assert ledger["stage_b"]["ram_savings_vs_stage_a_gib"] >= 4.4


def _tbytes(meta: dict) -> int:
    offs = meta["data_offsets"]
    return int(offs[1]) - int(offs[0])


def _classify_organ(shard_idx: int, name: str) -> str:
    if shard_idx in (1, 2, 43):
        return "vit_embed_lmhead"
    if shard_idx in (44, 45, 46):
        return "dspark_mtp_experts" if ".experts." in name else "dspark_mtp_non_expert"
    if shard_idx in (47, 48):
        return "engram_nvme_tables" if ".engram.embed." in name else "engram_resident_proj"
    if ".ffn.experts." in name:
        return "routed_experts_40L"
    if name.startswith("vision."):
        return "vision_blocks_32L"
    return "backbone_non_routed_40L"


def _tp2_factor(name: str, organ: str, repo_key: str) -> float:
    if organ == "engram_nvme_tables":
        return 0.5
    if organ == "routed_experts_40L" and repo_key == "diffbot_exl3_3bpw":
        if name.endswith(".trellis"):
            return 0.5
        if name.endswith(".w1.svh") or name.endswith(".w3.svh") or name.endswith(".w2.suh"):
            return 0.5
        return 1.0  # w1/w3.suh [5120], w2.svh [5120], scalar mul1 replicated per rank
    if organ in ("routed_experts_40L", "dspark_mtp_experts"):
        if name.endswith(".input_scale") or name.endswith(".weight_scale_2"):
            return 1.0
        return 0.5
    if name in ("embed.weight", "head.weight"):
        return 0.5
    if any(tok in name for tok in (
        ".attn.wq_b.", ".attn.wo_a.", ".attn.wo_b.",
        ".ffn.shared_experts.w1.", ".ffn.shared_experts.w2.", ".ffn.shared_experts.w3.",
        ".engram.wkv.",
        ".markov_head.embed.", ".markov_head.head.",
        ".attn.indexer.wq_b.", ".attn.indexer.weights_proj.",
        ".attn.attn_sink",
    )):
        return 0.5
    return 1.0


def test_shard_counts_and_upstream_revision(manifests: dict) -> None:
    for key, data in manifests.items():
        assert len(data["headers"]) == 48, f"{key} must have 48 logical shards"
        cfg = data["config"]["text_config"]
        assert cfg["hidden_size"] == 5120
        assert cfg["moe_intermediate_size"] == 2304
        assert cfg["num_hidden_layers"] == 40
        assert cfg["n_routed_experts"] == 384
        assert cfg["n_shared_experts"] == 1
        assert cfg["num_experts_per_tok"] == 6
        assert cfg["scoring_func"] == "sqrtsoftplus"
        assert cfg["swiglu_limit"] == 10.0
        assert cfg["engram_layer_ids"] == [1, 14]
        assert cfg["engram_num_embeddings"] == [384006168, 384016682]
        assert cfg["num_nextn_predict_layers"] == 3
        assert cfg["dspark_n_routed_experts"] == 128
        assert cfg["dspark_num_experts_per_tok"] == 3

    ds_summary = manifests["deepseek_1214"]["summary"]
    assert ds_summary["resolved_sha"] == "1589ebaad349c28fa53ee02584ff0b48c1728522"
    assert ds_summary["num_tensors"] == 96085
    assert abs(ds_summary["total_tensor_gib"] - 475.2409) < 0.01


def test_non_routed_backbone_spine_exact_parity(manifests: dict) -> None:
    ds_h = manifests["deepseek_1214"]["headers"]
    db_h = manifests["diffbot_exl3_3bpw"]["headers"]
    nv_h = manifests["libertaida_nvfp4"]["headers"]

    checked = 0
    for sidx in range(3, 43):
        sf = f"model-{sidx:05d}-of-00048.safetensors"
        t_ds = {k: (v["dtype"], v["shape"]) for k, v in ds_h[sf]["tensors"].items() if ".ffn.experts." not in k}
        t_db = {k: (v["dtype"], v["shape"]) for k, v in db_h[sf]["tensors"].items() if ".ffn.experts." not in k}
        t_nv = {k: (v["dtype"], v["shape"]) for k, v in nv_h[sf]["tensors"].items() if ".ffn.experts." not in k}
        assert t_ds == t_db, f"Non-routed spine mismatch in {sf} vs diffbot"
        assert t_ds == t_nv, f"Non-routed spine mismatch in {sf} vs libertaida_nvfp4"
        checked += len(t_ds)

    assert checked == 1499, f"Expected 1,499 non-routed tensors in shards 03..42, got {checked}"

    # Shards 01, 02, 43 (ViT aligner/patch_embed, embed, lm_head) must also match upstream 1214
    for sidx in (1, 2, 43):
        sf = f"model-{sidx:05d}-of-00048.safetensors"
        t_ds = {k: (v["dtype"], v["shape"]) for k, v in ds_h[sf]["tensors"].items()}
        t_db = {k: (v["dtype"], v["shape"]) for k, v in db_h[sf]["tensors"].items()}
        assert t_ds == t_db, f"Shard {sf} mismatch vs diffbot"


def test_tp2_shardability_and_alignment_invariants(manifests: dict) -> None:
    ds_h = manifests["deepseek_1214"]["headers"]
    db_h = manifests["diffbot_exl3_3bpw"]["headers"]
    nv_h = manifests["libertaida_nvfp4"]["headers"]

    # 1. Embed & LM Head vocab parallel (129280 / 2 = 64640, divisible by 128)
    for sf, tname in (("model-00002-of-00048.safetensors", "embed.weight"), ("model-00043-of-00048.safetensors", "head.weight")):
        shape = ds_h[sf]["tensors"][tname]["shape"]
        assert shape == [129280, 5120]
        assert (shape[0] // 2) % 128 == 0

    # 2. All 40 backbone layers x 384 experts across MXFP4 (1214), MUL1 3b (diffbot), NVFP4 (LibertAIDAI)
    for layer in range(40):
        sf = f"model-{layer + 3:05d}-of-00048.safetensors"
        ds_t = ds_h[sf]["tensors"]
        db_t = db_h[sf]["tensors"]
        nv_t = nv_h[sf]["tensors"]

        # Attention & shared expert TP=2 shapes (64 heads -> 32 heads; 2304 -> 1152)
        assert ds_t[f"layers.{layer}.attn.wq_b.weight"]["shape"] == [32768, 1280]
        assert ds_t[f"layers.{layer}.attn.wo_a.weight"]["shape"] == [8192, 4096]
        assert ds_t[f"layers.{layer}.attn.wo_b.weight"]["shape"] == [5120, 8192]
        assert ds_t[f"layers.{layer}.ffn.shared_experts.w1.weight"]["shape"] == [2304, 5120]
        assert ds_t[f"layers.{layer}.ffn.shared_experts.w2.weight"]["shape"] == [5120, 2304]
        assert ds_t[f"layers.{layer}.ffn.shared_experts.w3.weight"]["shape"] == [2304, 5120]
        # 2304 / 2 = 1152 -> divisible by 128 (9 x 128) and by 32 (MXFP8 block size)
        assert (2304 // 2) % 128 == 0 and (2304 // 2) % 32 == 0

        for e in (0, 191, 383):
            # Upstream MXFP4
            assert ds_t[f"layers.{layer}.ffn.experts.{e}.w1.weight"]["shape"] == [2304, 2560]
            assert ds_t[f"layers.{layer}.ffn.experts.{e}.w1.scale"]["shape"] == [2304, 160]
            assert ds_t[f"layers.{layer}.ffn.experts.{e}.w2.weight"]["shape"] == [5120, 1152]
            assert ds_t[f"layers.{layer}.ffn.experts.{e}.w2.scale"]["shape"] == [5120, 72]

            # Diffbot EXL3 3.0b MUL1: 128-wide block-diagonal Hadamard must split cleanly at TP=2!
            # w1/w3: K=5120 (320 tiles of 16), N=2304 (144 tiles of 16 -> 72 tiles/rank = 1152 = 9*128!)
            assert db_t[f"layers.{layer}.ffn.experts.{e}.w1.trellis"]["shape"] == [320, 144, 48]
            assert db_t[f"layers.{layer}.ffn.experts.{e}.w1.suh"]["shape"] == [5120]
            assert db_t[f"layers.{layer}.ffn.experts.{e}.w1.svh"]["shape"] == [2304]
            assert db_t[f"layers.{layer}.ffn.experts.{e}.w2.trellis"]["shape"] == [144, 320, 48]
            assert db_t[f"layers.{layer}.ffn.experts.{e}.w2.suh"]["shape"] == [2304]
            assert db_t[f"layers.{layer}.ffn.experts.{e}.w2.svh"]["shape"] == [5120]
            assert (144 // 2) * 16 == 1152 and 1152 % 128 == 0

            # LibertAIDAI NVFP4: E2M1 packed U8 + 1x16 E4M3 scale
            assert nv_t[f"layers.{layer}.ffn.experts.{e}.w1.weight"]["shape"] == [2304, 2560]
            assert nv_t[f"layers.{layer}.ffn.experts.{e}.w1.weight_scale"]["shape"] == [2304, 320]
            assert nv_t[f"layers.{layer}.ffn.experts.{e}.w2.weight"]["shape"] == [5120, 1152]
            assert nv_t[f"layers.{layer}.ffn.experts.{e}.w2.weight_scale"]["shape"] == [5120, 144]
            assert 1152 % 16 == 0 and (144 // 2) == 72

    # 3. Engram tables (shards 47 & 48): 256 dim (8 blocks of 32) splits cleanly into 128 dim (4 blocks) per rank
    for sidx, layer in ((47, 1), (48, 14)):
        sf = f"model-{sidx:05d}-of-00048.safetensors"
        t = ds_h[sf]["tensors"]
        w_shape = t[f"layers.{layer}.engram.embed.weight"]["shape"]
        s_shape = t[f"layers.{layer}.engram.embed.scale"]["shape"]
        assert w_shape[1] == 256 and s_shape[1] == 8
        assert w_shape[0] == s_shape[0]
        assert (w_shape[1] // 2) == 128 and (s_shape[1] // 2) == 4
        assert t[f"layers.{layer}.engram.wkv.weight"]["shape"] == [25600, 6144]


def test_stage_a_and_stage_b_exact_byte_ledger(manifests: dict) -> None:
    ds_h = manifests["deepseek_1214"]["headers"]
    db_h = manifests["diffbot_exl3_3bpw"]["headers"]
    nv_h = manifests["libertaida_nvfp4"]["headers"]

    def summarize_repo(hdrs: dict, repo_key: str) -> dict:
        full_b: dict[str, int] = {}
        tp2_b: dict[str, int] = {}
        for sf, info in sorted(hdrs.items()):
            sidx = int(sf.split("-")[1])
            for name, meta in info["tensors"].items():
                org = _classify_organ(sidx, name)
                nb = _tbytes(meta)
                full_b[org] = full_b.get(org, 0) + nb
                f = _tp2_factor(name, org, repo_key)
                tp2_b[org] = tp2_b.get(org, 0) + int(round(nb * f))
        return {"full_bytes": full_b, "tp2_per_rank_bytes": tp2_b}

    ds_org = summarize_repo(ds_h, "deepseek_1214")
    db_org = summarize_repo(db_h, "diffbot_exl3_3bpw")
    nv_org = summarize_repo(nv_h, "libertaida_nvfp4")

    # Shared lossless spine & drafter (100% upstream 1214)
    spine_keys = (
        "vit_embed_lmhead",
        "backbone_non_routed_40L",
        "vision_blocks_32L",
        "engram_resident_proj",
        "dspark_mtp_non_expert",
        "dspark_mtp_experts",
    )
    spine_tp2_bytes = sum(ds_org["tp2_per_rank_bytes"][k] for k in spine_keys)
    engram_nvme_tp2_bytes = ds_org["tp2_per_rank_bytes"]["engram_nvme_tables"]

    # Stage A: 100% diffbot 3.0b MUL1 routed experts (15,360 experts)
    stage_a_experts_tp2 = db_org["tp2_per_rank_bytes"]["routed_experts_40L"]
    stage_a_resident_tp2 = spine_tp2_bytes + stage_a_experts_tp2
    stage_a_disk_rank0 = stage_a_resident_tp2 + engram_nvme_tp2_bytes

    # Per-expert TP=2 per-rank byte sizes (exact from headers & EXL3 K=2 trellis math)
    # NVFP4: w1(1152*2560 + 1152*320 + 8) + w3(same) + w2(5120*576 + 5120*72 + 8) = 9,953,304 B
    nvfp4_per_expert_rank = (1152 * 2560 + 1152 * 320 + 8) * 2 + (5120 * 576 + 5120 * 72 + 8)
    # MUL1 3b: w1(320*72*48*2 + 5120*2 + 1152*2 + 4) + w3(same) + w2(72*320*48*2 + 1152*2 + 5120*2 + 4)
    mul1_3b_per_expert_rank = ((320 * 72 * 48 * 2) + 5120 * 2 + 1152 * 2 + 4) * 3
    # MUL1 2b: K=2 -> 32 int16 words per 16x16 tile instead of 48
    mul1_2b_per_expert_rank = ((320 * 72 * 32 * 2) + 5120 * 2 + 1152 * 2 + 4) * 3

    # Cross-check exact formula against actual 15,360-expert diffbot header sum!
    assert mul1_3b_per_expert_rank * 40 * 384 == stage_a_experts_tp2
    assert nvfp4_per_expert_rank * 40 * 384 == nv_org["tp2_per_rank_bytes"]["routed_experts_40L"]

    # Stage B Water-Fill: 48 Hot NVFP4 + 208 Warm 3b MUL1 + 128 Cold 2b MUL1 = 384 experts/layer
    n_hot, n_warm, n_cold = 48, 208, 128
    assert n_hot + n_warm + n_cold == 384
    stage_b_experts_tp2 = 40 * (
        n_hot * nvfp4_per_expert_rank
        + n_warm * mul1_3b_per_expert_rank
        + n_cold * mul1_2b_per_expert_rank
    )
    stage_b_resident_tp2 = spine_tp2_bytes + stage_b_experts_tp2
    stage_b_disk_rank0 = stage_b_resident_tp2 + engram_nvme_tp2_bytes

    # Verify memory & disk safety invariants for 2x DGX Spark (121.63 GiB RAM/rank, 707 GiB free on asus)
    usable_ram_gib = 121.63
    runtime_overhead_gib = 6.0  # 1.5M FP8 KV + CUDA graphs + 1 GiB Engram hot cache
    stage_a_free_gib = usable_ram_gib - (stage_a_resident_tp2 / GIB) - runtime_overhead_gib
    stage_b_free_gib = usable_ram_gib - (stage_b_resident_tp2 / GIB) - runtime_overhead_gib
    stage_b_savings_gib = (stage_a_resident_tp2 - stage_b_resident_tp2) / GIB

    assert stage_a_resident_tp2 / GIB < 106.0
    assert stage_a_free_gib >= 10.5, f"Stage A free RAM {stage_a_free_gib:.2f} GiB < 10.5 GiB"
    assert stage_b_resident_tp2 / GIB < 101.0
    assert stage_b_free_gib >= 15.0, f"Stage B free RAM {stage_b_free_gib:.2f} GiB < 15.0 GiB"
    assert stage_b_savings_gib >= 4.4, f"Stage B savings {stage_b_savings_gib:.2f} GiB < 4.4 GiB"
    assert stage_a_disk_rank0 / GIB < 205.0, "Rank-0 Stage-A bundle must leave >= 500 GiB free on asus (707 GiB free)"
    assert stage_b_disk_rank0 / GIB < 200.0

    # Write authoritative ledger receipt JSON
    ledger = {
        "upstream_1214_sha": manifests["deepseek_1214"]["summary"]["resolved_sha"],
        "per_expert_tp2_rank_bytes": {
            "nvfp4_4p5b": nvfp4_per_expert_rank,
            "mul1_3p0b": mul1_3b_per_expert_rank,
            "mul1_2p0b": mul1_2b_per_expert_rank,
        },
        "organs_tp2_per_rank_gib": {
            k: round(ds_org["tp2_per_rank_bytes"][k] / GIB, 4) for k in spine_keys
        },
        "engram_nvme_tp2_per_rank_gib": round(engram_nvme_tp2_bytes / GIB, 4),
        "stage_a": {
            "routed_experts_tp2_gib": round(stage_a_experts_tp2 / GIB, 4),
            "resident_weights_tp2_gib": round(stage_a_resident_tp2 / GIB, 4),
            "rank0_total_disk_gib": round(stage_a_disk_rank0 / GIB, 4),
            "expected_free_mem_avail_gib": round(stage_a_free_gib, 3),
        },
        "stage_b": {
            "tier_counts_per_layer": {"nvfp4_hot": n_hot, "mul1_3b_warm": n_warm, "mul1_2b_cold": n_cold},
            "routed_experts_tp2_gib": round(stage_b_experts_tp2 / GIB, 4),
            "resident_weights_tp2_gib": round(stage_b_resident_tp2 / GIB, 4),
            "rank0_total_disk_gib": round(stage_b_disk_rank0 / GIB, 4),
            "expected_free_mem_avail_gib": round(stage_b_free_gib, 3),
            "ram_savings_vs_stage_a_gib": round(stage_b_savings_gib, 4),
        },
    }
    LEDGER_OUT.write_text(json.dumps(ledger, indent=2))


def test_clean_room_apache2_license_firewall() -> None:
    notice = PROJECT_ROOT / "NOTICE"
    assert notice.exists()
    notice_text = notice.read_text()
    assert "Apache License, Version 2.0" in notice_text
    assert "AGPL-3.0" in notice_text  # policy statement forbidding AGPL

    # Ensure zero AGPL / vllm-exl3 code files or imports exist anywhere in project code/receipts
    code_dirs = ("kernels", "vllm_ext", "hooks", "patches", "splice", "scripts", "tests")
    for d in code_dirs:
        p = PROJECT_ROOT / d
        if not p.exists():
            continue
        for f in p.rglob("*"):
            if (
                not f.is_file()
                or "__pycache__" in f.parts
                or f.suffix == ".pyc"
                or f.name in ("test_m0_manifest_ledger.py", "m0_fetch_manifests.py", "m1_download_stage_a.py")
            ):
                continue
            txt = f.read_text(errors="ignore").lower()
            assert "vcruz305" not in txt, f"Forbidden AGPL reference in {f}"
            assert "vllm_exl3" not in txt and "vllm-exl3" not in txt, f"Forbidden AGPL reference in {f}"

    # Verify zero forbidden paths were fetched in metadata receipts
    for f in MANIFEST_ROOT.rglob("*"):
        assert "vllm-exl3" not in str(f).lower()
        assert "vllm_exl3" not in str(f).lower()
