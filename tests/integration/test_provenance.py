"""Integration tests for immutable SHA-256 Provenance Snapshot resolution (`RoleAlias -> VirtualAlias -> Slot -> Artifact`)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from chassis.core.config_store import ConfigStore
from chassis.core.models import (
    ComponentLock,
    ComponentVersion,
    KvQuant,
    LoadedLora,
    RigMode,
    RolesConfig,
    SlotConfig,
    SlotGpuBinding,
    SlotPlacement,
    SlotRuntime,
    UpstreamLock,
    VirtualAlias,
)
from chassis.core.workspace import Workspace
from chassis.daemon.app import create_app
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry
from tests.fakes.fake_llama_swap import validate_llama_swap_yaml
from tests.fakes.fake_nvml import make_heterogeneous_dual_nvml
from tests.fakes.gguf_builder import write_synthetic_gguf


def test_provenance_resolves_full_four_tier_chain_with_sha256_digests(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws")
    ws.ensure_layout()
    store = ConfigStore(ws)
    nvml = make_heterogeneous_dual_nvml()

    # 1. Model artifact
    write_synthetic_gguf(
        ws.models_dir / "qwen4-35b-a3b-Q4_K_M.gguf",
        {
            "general.architecture": "qwen3moe",
            "general.name": "Qwen4-35B-A3B",
            "general.file_type": 15,
            "qwen3moe.block_count": 48,
            "qwen3moe.attention.head_count": 32,
            "qwen3moe.attention.head_count_kv": 4,
            "qwen3moe.attention.key_length": 128,
        },
    )
    art = ArtifactRegistry(ws, store).scan(compute_sha256=True)[0]

    # 2. Chat template
    tpl_reg = ChatTemplateRegistry(ws)
    tpl = tpl_reg.register_source(
        "froggeric-qwen-v22.5",
        "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}{% if enable_thinking %}<think>{% endif %}",
    )

    # 3. LoRA
    lora_file = write_synthetic_gguf(
        tmp_path / "qwen-coding.gguf",
        {"general.type": "adapter", "general.architecture": "qwen3moe", "adapter.lora.rank": 16},
    )
    lora = LoraRegistry(ws).import_local(lora_file, lora_id="qwen-coding-v2")

    # 4. Upstream lockfile
    store.save_upstream_lock(
        UpstreamLock(
            components={
                "llama.cpp:llamAmpere": ComponentLock(
                    repo="JakeATX/llamAmpere",
                    active_version="v0.9.5",
                    versions={
                        "v0.9.5": ComponentVersion(
                            platform="linux-amd64",
                            asset="llamampere.tar.gz",
                            url="https://example.invalid/llamampere.tar.gz",
                            sha256="f" * 64,
                            install_dir="data/bin/pkg/llamampere/v0.9.5",
                            binary_relpath="llama-server",
                        )
                    },
                )
            }
        )
    )

    # 5. Slot + VirtualAlias + RoleAlias
    slot = SlotConfig(
        slot_id="qwen4-35b-gpu0",
        status="ready",
        artifact_id=art.artifact_id,
        engine_component="llama.cpp:llamAmpere",
        placement=SlotPlacement(
            gpus=[
                SlotGpuBinding(
                    pool="gpu0",
                    pci_bus_id=nvml.gpus[0].pci_bus_id,
                    gpu_uuid=nvml.gpus[0].uuid,
                )
            ],
            offload_strategy="moe_ram_offload",
        ),
        runtime=SlotRuntime(
            n_ctx=65536,
            parallel=1,
            kv_quant=KvQuant(k="sjkvarn3", v="sjkvarn2"),
            chat_template_id=tpl.template_id,
            loaded_loras=[LoadedLora(id=0, lora_id=lora.lora_id, default_scale=0.0)],
            extra_args=["--flash-attn", "on"],
        ),
        virtual_aliases=[
            VirtualAlias(
                alias_id="qwen4-35b:coding",
                strip_params=["top_p"],
                set_params={"chat_template_kwargs": {"enable_thinking": True}, "lora": [{"id": 0, "scale": 0.85}]},
            )
        ],
    )
    store.save_slot(slot)
    store.save_roles(
        RolesConfig(
            active_mode="daily_driver",
            modes={
                "daily_driver": RigMode(
                    label="Daily Driver",
                    roles={"coder": "qwen4-35b:coding"},
                )
            },
        )
    )

    app = create_app(
        workspace=ws,
        nvml_backend=nvml,
        config_validator=validate_llama_swap_yaml,
        start_telemetry=False,
        start_router_sse=False,
    )

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        resp = client.get("/api/v1/provenance/coder")
        assert resp.status_code == 200
        snap = resp.json()

        assert snap["resolution_chain"] == {
            "active_mode": "daily_driver",
            "role_alias": "coder",
            "virtual_alias": "qwen4-35b:coding",
            "slot_id": "qwen4-35b-gpu0",
        }
        assert snap["artifact"]["sha256"] == art.sha256
        assert snap["template"]["sha256"] == tpl.sha256
        assert snap["loras"][0]["sha256"] == lora.sha256
        assert snap["engine"]["version"] == "v0.9.5"
        assert snap["engine"]["binary_sha256"] == "f" * 64
        assert "kv_quant:sjkvarn3/sjkvarn2" in snap["runtime"]["quality_shortcuts"]
        assert snap["runtime"]["virtual_alias_set_params"]["lora"] == [{"id": 0, "scale": 0.85}]
        assert snap["hardware"]["driver_version"] == nvml.driver_version
        assert len(snap["snapshot_sha256"]) == 64

        # Second call returns identical deterministic snapshot_sha256!
        resp2 = client.get("/api/v1/provenance/coder")
        assert resp2.json()["snapshot_sha256"] == snap["snapshot_sha256"]
