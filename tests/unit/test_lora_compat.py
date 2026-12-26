"""Unit tests for typed LoRA registry, base-arch compatibility filtering, and multi-format artifact scanning."""

from __future__ import annotations

import json
from pathlib import Path

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    LoadedLora,
    ModelArtifact,
    SlotConfig,
    SlotRuntime,
    VirtualAlias,
)
from chassis.core.workspace import Workspace
from chassis.engines.registry import build_registry
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.hf_downloader import load_starter_models
from chassis.library.loras import LoraRegistry, is_lora_compatible, validate_slot_lora_binding
from tests.fakes.gguf_builder import write_synthetic_gguf


def test_lora_registry_gguf_and_peft_compatibility_filtering(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    lora_reg = LoraRegistry(ws)

    # 1. GGUF LoRA targeting qwen3moe
    gguf_qwen_lora = write_synthetic_gguf(
        tmp_path / "qwen-coding.gguf",
        {
            "general.type": "adapter",
            "general.architecture": "qwen3moe",
            "general.name": "Qwen Coding Harness",
            "adapter.lora.alpha": 32.0,
            "adapter.lora.rank": 16,
        },
    )
    # 2. GGUF LoRA targeting llama (incompatible with qwen3moe)
    gguf_llama_lora = write_synthetic_gguf(
        tmp_path / "llama-style.gguf",
        {
            "general.type": "adapter",
            "general.architecture": "llama",
            "adapter.lora.alpha": 16.0,
            "adapter.lora.rank": 8,
        },
    )
    # 3. PEFT LoRA targeting qwen3moe (incompatible with llama.cpp, compatible with ExLlamaV3)
    peft_dir = tmp_path / "qwen-peft"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 32,
                "lora_alpha": 64,
                "base_model_name_or_path": "Qwen/Qwen3MoE-35B",
            }
        ),
        encoding="utf-8",
    )
    (peft_dir / "adapter_model.safetensors").write_bytes(b"FAKE_SAFETENSORS")

    rec_qwen = lora_reg.import_local(gguf_qwen_lora, lora_id="qwen-coding-v2")
    rec_llama = lora_reg.import_local(gguf_llama_lora, lora_id="llama-style-v1")
    rec_peft = lora_reg.import_local(peft_dir, lora_id="qwen-peft-v1")

    assert rec_qwen.format == "gguf"
    assert rec_qwen.base_arch == "qwen3moe"
    assert rec_qwen.rank == 16
    assert rec_peft.format == "peft"
    assert rec_peft.base_arch == "qwen3moe"
    assert rec_peft.rank == 32

    qwen_artifact = ModelArtifact(
        artifact_id="sha256:qwen4",
        name="Qwen4-35B-A3B",
        path="/models/qwen4.gguf",
        format="gguf",
        size_bytes=20_000_000_000,
        sha256="a" * 64,
        arch="qwen3moe",
    )

    llama_adapter = build_registry().get("llama.cpp:baseline")
    compat = lora_reg.compatible_for(qwen_artifact, llama_adapter)
    assert [c.lora_id for c in compat] == ["qwen-coding-v2"]

    ok_llama, reason_llama = is_lora_compatible(rec_llama, qwen_artifact, llama_adapter)
    assert ok_llama is False
    assert "mismatch" in (reason_llama or "").lower()

    ok_peft, reason_peft = is_lora_compatible(rec_peft, qwen_artifact, llama_adapter)
    assert ok_peft is False
    assert "gguf" in (reason_peft or "").lower()

    # Validate slot binding rejects incompatible LoRAs
    slot = SlotConfig(
        slot_id="s1",
        artifact_id=qwen_artifact.artifact_id,
        engine_component="llama.cpp:baseline",
        runtime=SlotRuntime(
            loaded_loras=[LoadedLora(id=0, lora_id="llama-style-v1", default_scale=0.0)]
        ),
        virtual_aliases=[VirtualAlias(alias_id="s1:lora", set_params={"lora": [{"id": 0, "scale": 1.0}]})],
    )
    errs = validate_slot_lora_binding(
        slot,
        qwen_artifact,
        llama_adapter,
        {r.lora_id: r for r in lora_reg.list_loras()},
    )
    assert len(errs) == 1
    assert "llama-style-v1" in errs[0]


def test_zero_copy_external_roots_multi_format_scan_and_starter_catalog(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    reg = ArtifactRegistry(ws, store)

    # Create a zero-copy external model library containing GGUF (with mmproj), Basalt, NInfer, and EXL3
    ext_root = tmp_path / "external_weights"
    ext_root.mkdir()
    write_synthetic_gguf(
        ext_root / "gemma-31b-Q4_K_M.gguf",
        {"general.architecture": "gemma3", "gemma3.block_count": 62, "gemma3.attention.head_count_kv": 16},
    )
    write_synthetic_gguf(
        ext_root / "gemma-31b-mmproj-f16.gguf",
        {"general.architecture": "clip"},
    )
    # LoRA GGUF inside external root must NOT be misindexed as a base model
    write_synthetic_gguf(
        ext_root / "adapter-lora.gguf",
        {"general.type": "adapter", "general.architecture": "gemma3"},
    )
    (ext_root / "qwen4-35b.basalt").write_bytes(b"BASALT_PACK")
    (ext_root / "qwen4-35b.ninfer").write_bytes(b"NINFER_V3")

    exl3_dir = ext_root / "gemma-31b-exl3"
    exl3_dir.mkdir()
    (exl3_dir / "config.json").write_text(
        json.dumps({"model_type": "gemma3", "num_hidden_layers": 62, "num_key_value_heads": 16, "head_dim": 256}),
        encoding="utf-8",
    )
    (exl3_dir / "quant_config.json").write_text(
        json.dumps({"quant_method": "exl3", "bits": 4.25}),
        encoding="utf-8",
    )
    (exl3_dir / "model-00001.safetensors").write_bytes(b"EXL3_DATA")

    reg.add_external_root(ext_root)
    scanned = reg.scan(compute_sha256=False)
    formats = {a.format for a in scanned}
    assert {"gguf", "basalt", "ninfer", "exl3"}.issubset(formats)

    gguf_art = next(a for a in scanned if a.format == "gguf")
    assert gguf_art.root_id == "ext-0"
    assert gguf_art.mmproj_path is not None and "mmproj" in gguf_art.mmproj_path

    exl3_art = next(a for a in scanned if a.format == "exl3")
    assert exl3_art.quant == "EXL3-4.25bpw"
    assert exl3_art.n_layer == 62

    # Starter models catalog includes Qwen 3.8 27B, Qwen 4 35B, Gemma 31B and filters cleanly by VRAM
    all_starters = load_starter_models()
    ids = {m["id"] for m in all_starters}
    assert "qwen3.8-27b-iq4xs" in ids
    assert "qwen4-35b-a3b-q4km" in ids
    assert "gemma-31b-q4km" in ids

    vram_8gb = load_starter_models(max_vram_mib=8192, max_ram_mib=16384)
    assert all(m["min_vram_mib"] <= 8192 for m in vram_8gb)
