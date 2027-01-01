"""Unit tests for Phase B artifact parsing, multi-shard GGUF tensor inspection, and scanner hygiene."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chassis.core.config_store import ConfigStore
from chassis.core.models import GpuInfo, HardwareProfile, HostMemoryInfo, ModelArtifact
from chassis.core.workspace import Workspace
from chassis.daemon.routes.system import _infer_family_name
from chassis.engines.declarative import evaluate_compatibility
from chassis.engines.registry import build_registry
from chassis.library.artifacts import (
    ArtifactRegistry,
    infer_family_name,
    inspect_directory_artifact,
    inspect_gguf_artifact,
    parse_gguf_header,
    slugify_family_name,
)
from chassis.library.inspectors import _find_all_companion_files
from tests.fakes.gguf_builder import write_synthetic_gguf


def _hw_blackwell() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        driver_version="575.51.02",
        cuda_version="13.0",
        gpus=[
            GpuInfo(
                index=0,
                pool="gpu0",
                name="RTX 5090",
                gpu_uuid="GPU-5090",
                pci_bus_id="0000:01:00.0",
                sm_major=12,
                sm_minor=0,
                sm_arch="sm_120",
                vram_total_mib=32768,
                vram_usable_mib=31744,
            )
        ],
        p2p_ready=False,
        host_memory=HostMemoryInfo(
            ram_total_mib=65536, ram_usable_mib=61440, ram_available_mib=50000
        ),
    )


def test_gguf_multishard_tensor_types_and_ik_llama_denial(tmp_path: Path) -> None:
    shard1 = write_synthetic_gguf(
        tmp_path / "MiniMoE-Q4_K_M-00001-of-00002.gguf",
        {
            "general.architecture": "qwen3moe",
            "general.name": "MiniMoE",
            "general.file_type": 15,  # Q4_K_M
            "qwen3moe.block_count": 32,
            "qwen3moe.attention.head_count": 16,
            "qwen3moe.attention.head_count_kv": 4,
            "qwen3moe.attention.key_length": 128,
        },
        tensors=[
            ("token_embd.weight", [4096, 32000], 1, 0),  # F16
            ("blk.0.attn_q.weight", [4096, 4096], 12, 1024),  # Q4_K
        ],
    )
    write_synthetic_gguf(
        tmp_path / "MiniMoE-Q4_K_M-00002-of-00002.gguf",
        {"general.architecture": "qwen3moe"},
        tensors=[
            ("blk.20.ffn_gate_exps.weight", [4096, 1024, 64], 139, 0),  # ik_llama.cpp IQ4_KS_R4
            ("blk.20.custom.weight", [128, 128], 249, 2048),  # unknown custom ID
        ],
    )

    hdr1 = parse_gguf_header(shard1)
    assert hdr1.ggml_type_ids == {1, 12}

    artifact = inspect_gguf_artifact(shard1, compute_sha256=False)
    assert artifact.metadata["shard_count"] == 2
    assert artifact.quant_scheme == "Q4_K_M"
    assert artifact.quant == "Q4_K_M"
    assert artifact.quant_bits == pytest.approx(4.85)
    assert artifact.quant_meta["ggml_types"] == ["F16", "IQ4_KS_R4", "Q4_K"]
    assert artifact.quant_meta["unknown_ggml_type_ids"] == [249]

    manifest = build_registry().get_manifest("llama.cpp:baseline")
    compat = evaluate_compatibility(manifest, artifact, _hw_blackwell())
    assert compat.status == "incompatible"
    assert any("IQ4_KS_R4" in reason for reason in compat.reasons)


def test_gguf_muse_glimmer_emits_effective_kv_ratio_and_swa_metadata(tmp_path: Path) -> None:
    gguf_path = write_synthetic_gguf(
        tmp_path / "Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        {
            "general.architecture": "muse-glimmer",
            "general.name": "Muse-Glimmer-1.5-30B",
            "general.file_type": 15,
            "muse-glimmer.block_count": 40,
            "muse-glimmer.attention.head_count": 32,
            "muse-glimmer.attention.head_count_kv": [8, 8, 8, 0] * 10,
            "muse-glimmer.attention.key_length": 128,
            "muse-glimmer.attention.sliding_window": 4096,
        },
        tensors=[("token_embd.weight", [4096, 32000], 30, 0)],  # BF16
    )

    art = inspect_gguf_artifact(gguf_path, compute_sha256=False)
    assert art.metadata["effective_kv_ratio"] == pytest.approx(0.25)
    assert art.metadata["attention_layer_count"] == 30
    assert art.metadata["sliding_window"] == 4096
    assert art.quant_meta["ggml_types"] == ["BF16"]


@pytest.mark.parametrize(
    ("cfg_extra", "expected_scheme", "expected_bits", "expected_meta"),
    [
        (
            {"quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128}},
            "AWQ",
            4.0,
            {"quant_method": "awq", "bits": 4, "group_size": 128},
        ),
        (
            {"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": True}},
            "GPTQ",
            4.0,
            {"quant_method": "gptq", "bits": 4, "group_size": 128, "desc_act": True},
        ),
        (
            {"quantization_config": {"quant_method": "fp8"}},
            "FP8",
            8.0,
            {"quant_method": "fp8"},
        ),
        (
            {"quantization_config": {"quant_method": "modelopt"}},
            "NVFP4",
            4.25,
            {"quant_method": "modelopt"},
        ),
        (
            {"quantization_config": {"quant_method": "nvfp4"}},
            "NVFP4",
            4.25,
            {"quant_method": "nvfp4"},
        ),
        (
            {"quantization_config": {"quant_method": "compressed-tensors", "bits": 4}},
            "COMPRESSED_TENSORS",
            4.0,
            {"quant_method": "compressed-tensors", "bits": 4},
        ),
        (
            {"quantization_config": {"quant_method": "mxfp4"}},
            "MXFP4",
            4.25,
            {"quant_method": "mxfp4"},
        ),
        (
            {"torch_dtype": "bfloat16"},
            "BF16",
            16.0,
            {"torch_dtype": "bfloat16"},
        ),
        (
            {"torch_dtype": "float16"},
            "FP16",
            16.0,
            {"torch_dtype": "float16"},
        ),
    ],
)
def test_hf_safetensors_quant_parsing(
    tmp_path: Path,
    cfg_extra: dict,
    expected_scheme: str,
    expected_bits: float,
    expected_meta: dict,
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    cfg = {
        "model_type": "qwen3",
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 32768,
        **cfg_extra,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"fake-weights")

    art = inspect_directory_artifact(model_dir, compute_sha256=False)
    assert art is not None
    assert art.format == "safetensors"
    assert art.quant_scheme == expected_scheme
    assert art.quant == expected_scheme
    assert art.quant_bits == pytest.approx(expected_bits)
    for k, v in expected_meta.items():
        assert art.quant_meta[k] == v
    assert art.arch == "qwen3"
    assert art.n_layer == 36
    assert art.n_head_kv == 8
    assert art.head_dim == 128
    assert art.n_ctx_train == 32768


def test_scanner_hygiene_and_no_duplicate_children(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "chassis_home")
    ws.ensure_layout()
    cs = ConfigStore(ws)
    reg = ArtifactRegistry(ws, cs, engine_registry=build_registry(ws))

    models = ws.models_dir
    # 1. Valid standalone GGUF
    write_synthetic_gguf(
        models / "valid-model-Q4_K_M.gguf",
        {"general.architecture": "llama", "general.file_type": 15},
    )
    # 2. Files/dirs that MUST be skipped
    write_synthetic_gguf(
        models / "incomplete-model.gguf.part",
        {"general.architecture": "llama"},
    )
    (models / ".git").mkdir()
    write_synthetic_gguf(models / ".git" / "ignored.gguf", {"general.architecture": "llama"})
    (models / "blobs").mkdir()
    write_synthetic_gguf(models / "blobs" / "cached.gguf", {"general.architecture": "llama"})
    (models / ".hidden_dir").mkdir()
    write_synthetic_gguf(models / ".hidden_dir" / "hidden.gguf", {"general.architecture": "llama"})
    write_synthetic_gguf(models / ".hidden.gguf", {"general.architecture": "llama"})

    # 3. Directory-based safetensors artifact containing child files that must NOT emit duplicate entries
    sf_dir = models / "qwen3-awq"
    sf_dir.mkdir()
    (sf_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "quantization_config": {"quant_method": "awq", "bits": 4}}),
        encoding="utf-8",
    )
    (sf_dir / "model.safetensors").write_bytes(b"weights")
    # Child file inside matched directory artifact should not produce a separate duplicate artifact
    write_synthetic_gguf(sf_dir / "nested.gguf", {"general.architecture": "llama"})

    artifacts = reg.scan(compute_sha256=False)
    names = sorted(a.name for a in artifacts)
    assert len(artifacts) == 2
    assert "qwen3-awq" in names
    assert any("valid-model" in n for n in names)


def test_mixed_case_abliteration_companions_discovered_and_excluded_from_base_artifacts(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "chassis_home")
    ws.ensure_layout()
    registry = ArtifactRegistry(ws, ConfigStore(ws), engine_registry=build_registry(ws))
    model = write_synthetic_gguf(
        ws.models_dir / "Mistral-5-Nano-Q4_K_M.gguf",
        {"general.architecture": "llama", "general.file_type": 15},
    )
    companion_names = (
        "Mistral-5-Nano-95B-A7B-Decensor-Project-L8-32.gguf",
        "Mistral-5-Nano-ABLITERATION-Q4.gguf",
        "Mistral-5-Nano-Control-Vector.gguf",
        "Mistral-5-Nano-Control_Vector.gguf",
        "Mistral-5-Nano-CVec.gguf",
    )
    for name in companion_names:
        write_synthetic_gguf(
            ws.models_dir / name,
            {"general.architecture": "abliteration"},
        )

    companions = _find_all_companion_files(model.parent)
    assert {item["name"] for item in companions if item["kind"] == "abliteration"} == set(companion_names)
    artifacts = registry.scan(compute_sha256=False)
    assert [artifact.path for artifact in artifacts] == [str(model.resolve())]


def test_abliterated_and_decensored_base_llms_are_indexed_not_companions(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "chassis_home")
    ws.ensure_layout()
    registry = ArtifactRegistry(ws, ConfigStore(ws), engine_registry=build_registry(ws))

    abliterated_llm = write_synthetic_gguf(
        ws.models_dir / "Qwen3-32B-Abliterated-Q4_K_M.gguf",
        {
            "general.architecture": "qwen3",
            "general.name": "Qwen3-32B-Abliterated",
            "general.file_type": 15,
            "qwen3.block_count": 64,
            "qwen3.attention.head_count": 64,
            "qwen3.attention.head_count_kv": 8,
            "qwen3.context_length": 32768,
        },
    )
    decensored_llm = write_synthetic_gguf(
        ws.models_dir / "Llama-3.3-70B-Decensored-IQ4_XS.gguf",
        {
            "general.architecture": "llama",
            "general.name": "Llama-3.3-70B-Decensored",
            "general.file_type": 23,
            "llama.block_count": 80,
        },
    )
    true_companion = write_synthetic_gguf(
        ws.models_dir / "Qwen3-32B-Decensor-Map.gguf",
        {"general.architecture": "controlvector", "controlvector.model_hint": "qwen3"},
    )

    companions = _find_all_companion_files(ws.models_dir)
    assert [item["path"] for item in companions if item["kind"] == "abliteration"] == [
        str(true_companion.resolve())
    ]
    artifacts = registry.scan(compute_sha256=False)
    assert {artifact.path for artifact in artifacts} == {
        str(abliterated_llm.resolve()),
        str(decensored_llm.resolve()),
    }


def test_find_companions_skips_gguf_header_parse_on_normal_base_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    normal_model = write_synthetic_gguf(
        tmp_path / "Mistral-5-Nano-Q4_K_M.gguf",
        {"general.architecture": "llama", "general.file_type": 15},
    )
    parsed: list[Path] = []
    from chassis.library import inspectors as _inspectors

    orig_parse = _inspectors.parse_gguf_header

    def spy_parse(path: Path):
        parsed.append(path)
        return orig_parse(path)

    monkeypatch.setattr(_inspectors, "parse_gguf_header", spy_parse)
    companions = _find_all_companion_files(normal_model.parent)
    assert companions == []
    assert parsed == []


def test_directory_artifact_id_stable_when_companion_added(tmp_path: Path) -> None:
    model_dir = tmp_path / "my-hf-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"canonical-weight-bytes")

    before_fast = inspect_directory_artifact(model_dir, compute_sha256=False)
    before_sha = inspect_directory_artifact(model_dir, compute_sha256=True)
    assert before_fast is not None and before_sha is not None

    # Add unrelated companion, template, and readme files
    (model_dir / "mmproj-model-f16.gguf").write_bytes(b"vision-projector")
    (model_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (model_dir / "README.md").write_text("# Model card", encoding="utf-8")

    after_fast = inspect_directory_artifact(model_dir, compute_sha256=False)
    after_sha = inspect_directory_artifact(model_dir, compute_sha256=True)
    assert after_fast is not None and after_sha is not None

    assert after_fast.artifact_id == before_fast.artifact_id
    assert after_fast.sha256 == before_fast.sha256
    assert after_sha.artifact_id == before_sha.artifact_id
    assert after_sha.sha256 == before_sha.sha256


def test_shared_canonical_family_name_normalizer() -> None:
    art_nemo = ModelArtifact(
        artifact_id="sha256:1",
        name="NemoChonk-Nano-95B-A7B-UD-Q4_K_XL-00001-of-00002.gguf",
        path="/tmp/nemo.gguf",
        format="gguf",
        size_bytes=1,
        sha256="1",
        arch="nemochonk",
    )
    art_muse = ModelArtifact(
        artifact_id="sha256:2",
        name="Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        path="/tmp/muse.gguf",
        format="gguf",
        size_bytes=1,
        sha256="2",
        arch="muse-glimmer",
    )
    assert infer_family_name(art_nemo) == "NemoChonk Nano 95B-A7B"
    assert _infer_family_name(art_nemo) == "NemoChonk Nano 95B-A7B"
    assert slugify_family_name(infer_family_name(art_nemo)) == "nemochonk-nano-95b-a7b"

    assert infer_family_name(art_muse) == "Muse Glimmer 1.5 30B"
    assert _infer_family_name(art_muse) == "Muse Glimmer 1.5 30B"
    assert slugify_family_name(infer_family_name(art_muse)) == "muse-glimmer-1-5-30b"
