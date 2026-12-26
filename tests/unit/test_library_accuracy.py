"""Unit tests for Phase 3.2 library accuracy, security, and Contract 2.6 invariants."""

from __future__ import annotations

import hashlib
import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    LoadedLora,
    ModelArtifact,
    SlotConfig,
    SlotRuntime,
    VirtualAlias,
)
from chassis.core.secrets import SecretsStore
from chassis.core.workspace import Workspace
from chassis.engines.registry import build_registry
from chassis.library.artifacts import (
    ArtifactRegistry,
    GgufParseError,
    compute_file_sha256,
    inspect_directory_artifact,
    inspect_gguf_artifact,
    parse_gguf_header,
)
from chassis.library.hf_downloader import (
    DownloadJob,
    DownloadJobManager,
    HuggingFaceClient,
    _is_hf_xet_active,
)
from chassis.library.loras import (
    LoraRecord,
    LoraRegistry,
    inspect_lora,
    is_lora_compatible,
    validate_slot_lora_binding,
)
from chassis.library.templates import (
    ChatTemplateRegistry,
    _extract_chat_template_from_tokenizer_config,
    validate_template_dialect,
)
from tests.fakes.gguf_builder import write_synthetic_gguf

# ---------------------------------------------------------------------------
# Artifacts: EXL3 detection, Contract §2.6, GGUF bounds, companions, refresh
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dirname", "quant_cfg", "extra_quant_json"),
    [
        ("my-awq-model", {"quant_method": "awq", "bits": 4, "group_size": 128}, None),
        ("my-gptq-model", {"quant_method": "gptq", "bits": 4, "group_size": 128}, None),
        ("my-fp8-model", {"quant_method": "fp8", "bits": 8}, None),
        ("my-awq-exl3-named", {"quant_method": "awq", "bits": 4}, None),
        ("my-quantjson-awq", None, {"quant_method": "awq", "bits": 4}),
        ("my-quantjson-gptq", None, {"quant_method": "gptq", "bits": 4}),
    ],
)
def test_awq_gptq_fp8_not_misclassified_as_exl3(
    tmp_path: Path,
    dirname: str,
    quant_cfg: dict[str, Any] | None,
    extra_quant_json: dict[str, Any] | None,
) -> None:
    model_dir = tmp_path / dirname
    model_dir.mkdir()
    cfg: dict[str, Any] = {"model_type": "qwen3", "num_hidden_layers": 32}
    if quant_cfg is not None:
        cfg["quantization_config"] = quant_cfg
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    if extra_quant_json is not None:
        (model_dir / "quant_config.json").write_text(json.dumps(extra_quant_json), encoding="utf-8")
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"WEIGHTS")

    art = inspect_directory_artifact(model_dir, compute_sha256=False)
    assert art is not None
    assert art.format == "safetensors"
    assert art.format != "exl3"


def test_explicit_exl3_marker_detected(tmp_path: Path) -> None:
    model_dir = tmp_path / "custom-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (model_dir / "quant_config.json").write_text(
        json.dumps({"format": "exllamav3", "bits": 3.5}),
        encoding="utf-8",
    )
    (model_dir / "model.safetensors").write_bytes(b"EXL3")

    art = inspect_directory_artifact(model_dir, compute_sha256=False)
    assert art is not None
    assert art.format == "exl3"
    assert art.quant_scheme == "EXL3-3.5bpw"


def test_contract_2_6_artifact_id_invariant_and_content_sha256(tmp_path: Path) -> None:
    gguf = write_synthetic_gguf(
        tmp_path / "Qwen3-8B-Q4_K_M.gguf",
        {"general.architecture": "qwen3", "general.file_type": 15},
    )
    expected_sha = compute_file_sha256(gguf)

    fast = inspect_gguf_artifact(gguf, compute_sha256=False)
    full = inspect_gguf_artifact(gguf, compute_sha256=True)

    assert fast.artifact_id == full.artifact_id
    assert fast.content_sha256 is None
    assert fast.sha256 == ""
    assert full.content_sha256 == expected_sha
    assert len(full.content_sha256) == 64
    assert full.sha256 == expected_sha

    model_dir = tmp_path / "hf-dir"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"DIR_WEIGHTS_1234")

    dir_fast = inspect_directory_artifact(model_dir, compute_sha256=False)
    dir_full = inspect_directory_artifact(model_dir, compute_sha256=True)
    assert dir_fast is not None and dir_full is not None
    assert dir_fast.artifact_id == dir_full.artifact_id
    assert dir_fast.content_sha256 is None
    assert dir_fast.sha256 == ""
    assert dir_full.content_sha256 is not None and len(dir_full.content_sha256) == 64


def test_gguf_header_bounds_reject_truncated_and_absurd_lengths(tmp_path: Path) -> None:
    # 1. Absurd string length (> _MAX_GGUF_STRING_LEN)
    bad_str = tmp_path / "bad_str.gguf"
    bad_str.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)  # version=3, tensors=0, kv=1
        + struct.pack("<Q", 2**50)  # absurd key length
    )
    with pytest.raises((GgufParseError, ValueError)):
        parse_gguf_header(bad_str)

    # 2. String length exceeds actual file size
    trunc_str = tmp_path / "trunc_str.gguf"
    trunc_str.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", 1024)
        + b"short"
    )
    with pytest.raises((GgufParseError, ValueError)):
        parse_gguf_header(trunc_str)

    # 3. Absurd kv_count
    bad_kv = tmp_path / "bad_kv.gguf"
    bad_kv.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 999_999_999))
    with pytest.raises((GgufParseError, ValueError)):
        parse_gguf_header(bad_kv)

    # 4. Absurd array count
    bad_arr = tmp_path / "bad_arr.gguf"
    key = b"k"
    bad_arr.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(key))
        + key
        + struct.pack("<I", 9)  # GGUF_TYPE_ARRAY
        + struct.pack("<IQ", 4, 10_000_000)  # UINT32 array with absurd count
    )
    with pytest.raises((GgufParseError, ValueError)):
        parse_gguf_header(bad_arr)


def test_companion_exclusion_and_flat_dir_prefix_scoping(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    reg = ArtifactRegistry(ws, ConfigStore(ws))

    models = ws.models_dir
    write_synthetic_gguf(models / "gemma-31b-Q4_K_M.gguf", {"general.architecture": "gemma3"})
    write_synthetic_gguf(models / "llama-70b-Q4_K_M.gguf", {"general.architecture": "llama"})
    # Companions that must NOT appear as standalone artifacts
    write_synthetic_gguf(models / "gemma-31b-mmproj-f16.gguf", {"general.architecture": "clip"})
    write_synthetic_gguf(models / "gemma-31b-draft.gguf", {"general.architecture": "draft"})
    write_synthetic_gguf(models / "gemma-31b-audio-f16.gguf", {"general.architecture": "whisper"})

    arts = reg.scan(compute_sha256=False)
    by_name = {Path(a.path).name: a for a in arts}
    assert set(by_name.keys()) == {"gemma-31b-Q4_K_M.gguf", "llama-70b-Q4_K_M.gguf"}

    assert by_name["gemma-31b-Q4_K_M.gguf"].mmproj_path is not None
    assert "gemma-31b-mmproj" in by_name["gemma-31b-Q4_K_M.gguf"].mmproj_path
    assert by_name["gemma-31b-Q4_K_M.gguf"].drafter_path is not None
    # Unrelated llama model in the same flat dir must NOT inherit gemma's companions
    assert by_name["llama-70b-Q4_K_M.gguf"].mmproj_path is None
    assert by_name["llama-70b-Q4_K_M.gguf"].drafter_path is None


def test_artifact_registry_refresh_detectors(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    reg = ArtifactRegistry(ws, ConfigStore(ws), engine_registry=None)
    assert ".custompack" not in reg._file_extensions

    fake_manifest = SimpleNamespace(
        accepts=[
            SimpleNamespace(
                format="custompack",
                detect=SimpleNamespace(extensions=["custompack"], dir_markers=[]),
            )
        ]
    )
    fake_eng_reg = SimpleNamespace(list_manifests=lambda: [fake_manifest])
    reg.refresh_detectors(fake_eng_reg)
    assert reg._file_extensions[".custompack"] == "custompack"


# ---------------------------------------------------------------------------
# HF Downloader: 206 mismatch, 416 without sha256, sha256: prefix, throttle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_downloader_206_mismatch_and_416_without_sha_restart(tmp_path: Path) -> None:
    payload = b"CORRECT_REMOTE_PAYLOAD_0123456789" * 16
    mode = {"case": "bad_206"}
    requests_seen: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

        def do_GET(self) -> None:  # noqa: N802
            rng = self.headers.get("Range")
            requests_seen.append(rng)
            if rng and mode["case"] == "bad_206":
                # Deliberately return wrong start offset in Content-Range
                chunk = payload[2:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 2-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            if rng and mode["case"] == "bad_416":
                # Report remote total != local .part size
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(payload)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        ws = Workspace(tmp_path / "ws")
        ws.ensure_layout()
        hf = HuggingFaceClient(ws, SecretsStore(ws), api_base_url=f"http://127.0.0.1:{port}")

        # Case 1: 206 with mismatched Content-Range restarts from byte 0
        target_dir = ws.models_dir / "t1"
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / ".m.gguf.part").write_bytes(b"CORRUPT_10")
        res1 = await hf.download_file("org/repo", "m.gguf", dest_subdir="t1")
        assert res1.dest_path.read_bytes() == payload
        assert res1.xet_enabled is _is_hf_xet_active()
        assert requests_seen == ["bytes=10-", None]

        # Case 2: 416 with expected_sha256=None and mismatched total restarts from byte 0
        requests_seen.clear()
        mode["case"] = "bad_416"
        target_dir2 = ws.models_dir / "t2"
        target_dir2.mkdir(parents=True, exist_ok=True)
        (target_dir2 / ".m.gguf.part").write_bytes(b"WRONG_SIZE")
        res2 = await hf.download_file("org/repo", "m.gguf", dest_subdir="t2", expected_sha256=None)
        assert res2.dest_path.read_bytes() == payload
        assert requests_seen == ["bytes=10-", None]

        # Case 3: sha256: prefix stripped and already-verified destination skipped without HTTP request
        requests_seen.clear()
        digest = hashlib.sha256(payload).hexdigest()
        res3 = await hf.download_file(
            "org/repo",
            "m.gguf",
            dest_subdir="t2",
            expected_sha256=f"sha256:{digest}",
        )
        assert res3.sha256 == digest
        assert requests_seen == []
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_download_progress_throttled_with_terminal_emit(tmp_path: Path) -> None:
    emitted: list[dict[str, Any]] = []

    async def _on_prog(ev: dict[str, Any]) -> None:
        emitted.append(ev)

    ws = Workspace(tmp_path / "ws")
    hf = HuggingFaceClient(ws, SecretsStore(ws))
    mgr = DownloadJobManager(hf, on_progress=_on_prog)
    job = DownloadJob(job_id="j1", repo_id="org/repo", status="downloading")

    await mgr._emit_status(job)
    await mgr._emit_status(job)
    await mgr._emit_status(job)
    assert len(emitted) == 1

    # Terminal status bypasses throttle immediately
    job.status = "completed"
    await mgr._emit_status(job)
    assert len(emitted) == 2
    assert emitted[-1]["status"] == "completed"


# ---------------------------------------------------------------------------
# Templates: validation, list-format tokenizer_config, minja checks
# ---------------------------------------------------------------------------


def test_template_list_format_and_minja_checks() -> None:
    tok_cfg = {
        "chat_template": [
            {"name": "tool_use", "template": "{{ messages[0]['content'] }} tool"},
            {"name": "default", "template": "{{ messages[0]['content'] }} default"},
        ]
    }
    assert _extract_chat_template_from_tokenizer_config(tok_cfg) == "{{ messages[0]['content'] }} default"
    assert (
        _extract_chat_template_from_tokenizer_config(tok_cfg, preferred_name="tool_use")
        == "{{ messages[0]['content'] }} tool"
    )

    bad_tpl = "{% set d = {'a': i for i in range(2)} %}{{ isinstance(messages, list) }}"
    report = validate_template_dialect(bad_tpl)
    assert report.minja_ok is False
    assert any("isinstance" in w for w in report.warnings)


@pytest.mark.asyncio
async def test_template_import_from_hf_rejects_bad_repo_and_traversal(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    reg = ChatTemplateRegistry(ws)

    with pytest.raises(ValueError, match="Invalid Hugging Face repo_id"):
        await reg.import_from_hf("bad-repo-no-slash")
    with pytest.raises(ValueError, match="Invalid Hugging Face repo_id"):
        await reg.import_from_hf("org/../evil")
    with pytest.raises(ValueError):
        await reg.import_from_hf("org/repo", filename="../escape.jinja")


# ---------------------------------------------------------------------------
# LoRAs: non-adapter rejection, manifest.accepts bug, duplicate/exclusive
# ---------------------------------------------------------------------------


def test_lora_rejects_non_adapter_gguf(tmp_path: Path) -> None:
    base_gguf = write_synthetic_gguf(
        tmp_path / "base-model.gguf",
        {"general.architecture": "llama", "general.type": "model"},
    )
    with pytest.raises(ValueError, match="not a LoRA adapter"):
        inspect_lora(base_gguf)

    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    with pytest.raises(ValueError, match="not a LoRA adapter"):
        LoraRegistry(ws).import_local(base_gguf)


def test_lora_binding_rejects_duplicate_and_stateful_exclusive() -> None:
    art = ModelArtifact(
        artifact_id="sha256:test",
        name="Qwen3-8B",
        path="/models/q.gguf",
        format="gguf",
        size_bytes=1024,
        sha256="a" * 64,
        arch="qwen3",
    )
    loras_by_id = {
        "l1": LoraRecord(lora_id="l1", name="L1", format="gguf", path="/l1.gguf", sha256="1" * 64, base_arch="qwen3"),
        "l2": LoraRecord(lora_id="l2", name="L2", format="gguf", path="/l2.gguf", sha256="2" * 64, base_arch="qwen3"),
    }

    # Duplicate lora_id + slot index on per_request adapter
    per_req_adapter = build_registry().get("llama.cpp:baseline")
    dup_slot = SlotConfig(
        slot_id="s-dup",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:baseline",
        runtime=SlotRuntime(
            loaded_loras=[
                LoadedLora(id=0, lora_id="l1", default_scale=1.0),
                LoadedLora(id=0, lora_id="l1", default_scale=0.5),
            ]
        ),
    )
    dup_errs = validate_slot_lora_binding(dup_slot, art, per_req_adapter, loras_by_id)
    assert any("Duplicate LoRA ID" in e for e in dup_errs)
    assert any("Duplicate LoRA slot index" in e for e in dup_errs)

    # stateful_exclusive rejects >1 LoRA and VirtualAlias switching
    excl_adapter = SimpleNamespace(
        family="custom",
        variant="excl",
        lora_capability="stateful_exclusive",
        manifest=None,
    )
    excl_slot = SlotConfig(
        slot_id="s-excl",
        artifact_id=art.artifact_id,
        engine_component="custom:excl",
        runtime=SlotRuntime(
            loaded_loras=[
                LoadedLora(id=0, lora_id="l1", default_scale=1.0),
                LoadedLora(id=1, lora_id="l2", default_scale=1.0),
            ]
        ),
        virtual_aliases=[VirtualAlias(alias_id="s-excl:a", set_params={"lora_id": "l2"})],
    )
    excl_errs = validate_slot_lora_binding(excl_slot, art, excl_adapter, loras_by_id)
    assert any("stateful_exclusive" in e for e in excl_errs)
    assert any("VirtualAlias" in e for e in excl_errs)

    # manifest.accepts matching format with empty lora rule must NOT fall back to unrelated format rule
    fake_adapter = SimpleNamespace(
        family="fake",
        variant="v1",
        lora_capability="per_request",
        manifest=SimpleNamespace(
            accepts=[
                SimpleNamespace(format="gguf", companions={}),
                SimpleNamespace(format="safetensors", companions={"lora": SimpleNamespace(formats=["peft"])}),
            ]
        ),
    )
    ok, reason = is_lora_compatible(loras_by_id["l1"], art, fake_adapter)
    assert ok is True, f"Unexpected incompatibility: {reason}"
