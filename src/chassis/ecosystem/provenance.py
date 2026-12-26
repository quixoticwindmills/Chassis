"""Immutable SHA-256 Provenance Snapshot resolver (`RoleAlias -> VirtualAlias -> Slot -> Artifact`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from chassis.core.config_store import ConfigStore
from chassis.core.hashing import sha256_file
from chassis.core.models import HardwareProfile, SlotConfig, VirtualAlias, utc_now_iso
from chassis.core.workspace import Workspace
from chassis.engines.registry import EngineRegistry
from chassis.library.artifacts import ArtifactRegistry
from chassis.library.loras import LoraRegistry
from chassis.library.templates import ChatTemplateRegistry


def resolve_provenance_snapshot(
    target_id: str,
    *,
    workspace: Workspace,
    config_store: ConfigStore,
    artifact_registry: ArtifactRegistry,
    template_registry: ChatTemplateRegistry,
    lora_registry: LoraRegistry,
    registry: EngineRegistry,
    hw: HardwareProfile,
) -> dict[str, Any]:
    """Resolve `RoleAlias -> VirtualAlias -> Slot -> Artifact` into an immutable SHA-256 snapshot."""
    roles_cfg = config_store.load_roles()
    slots = config_store.list_slots()

    role_alias: str | None = None
    active_mode_id: str | None = roles_cfg.active_mode if roles_cfg.active_mode in roles_cfg.modes else None
    current_target = target_id

    # Step 1: RoleAlias lookup in active Rig Operating Mode
    if active_mode_id is not None:
        mode = roles_cfg.modes[active_mode_id]
        if current_target in mode.roles:
            role_alias = current_target
            current_target = mode.roles[current_target]

    # Step 2: VirtualAlias or direct Slot lookup
    matched_slot: SlotConfig | None = None
    matched_va: VirtualAlias | None = None

    for slot in slots:
        if slot.slot_id == current_target:
            matched_slot = slot
            break
        for va in slot.virtual_aliases:
            if va.alias_id == current_target:
                matched_slot = slot
                matched_va = va
                break
        if matched_slot is not None:
            break

    if matched_slot is None:
        raise KeyError(f"Target {target_id!r} did not resolve to any active RoleAlias, VirtualAlias, or Slot")

    # Step 3: Artifact, Template, LoRA, Engine Lock & Hardware Metadata
    artifact = artifact_registry.get_artifact(matched_slot.artifact_id)
    adapter = registry.get(matched_slot.engine_component)
    lock = config_store.load_upstream_lock()
    comp_lock = lock.components.get(matched_slot.engine_component)
    active_ver = comp_lock.active_version if comp_lock else None
    ver_meta = comp_lock.versions.get(active_ver) if (comp_lock and active_ver) else None

    template_meta: dict[str, Any] | None = None
    if matched_slot.runtime.chat_template_id:
        tpl_rec = template_registry.get_template(matched_slot.runtime.chat_template_id)
        if tpl_rec is not None:
            template_meta = {
                "template_id": tpl_rec.template_id,
                "sha256": tpl_rec.sha256,
                "source": tpl_rec.source,
                "minja_ok": tpl_rec.dialect.minja_ok,
                "supports_thinking": tpl_rec.dialect.supports_thinking,
            }

    loras_meta: list[dict[str, Any]] = []
    for loaded in matched_slot.runtime.loaded_loras:
        rec = lora_registry.get_lora(loaded.lora_id)
        loras_meta.append(
            {
                "id": loaded.id,
                "lora_id": loaded.lora_id,
                "default_scale": loaded.default_scale,
                "format": rec.format if rec else None,
                "base_arch": rec.base_arch if rec else None,
                "rank": rec.rank if rec else None,
                "sha256": rec.sha256 if rec else None,
            }
        )

    target_gpus = [
        {
            "pool": binding.pool,
            "gpu_uuid": binding.gpu_uuid,
            "pci_bus_id": binding.pci_bus_id,
            "name": (g.name if (g := hw.gpu_by_uuid(binding.gpu_uuid)) else None),
            "sm_arch": (g.sm_arch if g else None),
            "vram_total_mib": (g.vram_total_mib if g else None),
        }
        for binding in matched_slot.placement.gpus
    ]

    artifact_content_sha256: str | None = None
    if artifact is not None and artifact.content_sha256:
        artifact_content_sha256 = artifact.content_sha256

    engine_binary_sha256: str | None = ver_meta.sha256 if ver_meta else None
    if engine_binary_sha256 is None and comp_lock and comp_lock.local_binary:
        local_bin_path = Path(comp_lock.local_binary).expanduser()
        if local_bin_path.is_file():
            engine_binary_sha256 = sha256_file(local_bin_path)

    canonical_body: dict[str, Any] = {
        "schema_version": 1,
        "target_id": target_id,
        "resolution_chain": {
            "active_mode": active_mode_id,
            "role_alias": role_alias,
            "virtual_alias": matched_va.alias_id if matched_va else None,
            "slot_id": matched_slot.slot_id,
        },
        "artifact": {
            "artifact_id": matched_slot.artifact_id,
            "name": artifact.name if artifact else None,
            "format": artifact.format if artifact else None,
            "quant": artifact.quant if artifact else None,
            "arch": artifact.arch if artifact else None,
            "content_sha256": artifact_content_sha256,
            "sha256": artifact_content_sha256,
            "size_bytes": artifact.size_bytes if artifact else None,
            "n_layer": artifact.n_layer if artifact else None,
            "n_head_kv": artifact.n_head_kv if artifact else None,
            "head_dim": artifact.head_dim if artifact else None,
        },
        "engine": {
            "component": matched_slot.engine_component,
            "family": adapter.family,
            "variant": adapter.variant,
            "version": active_ver,
            "local_binary": comp_lock.local_binary if comp_lock else None,
            "binary_sha256": engine_binary_sha256,
            "protocols": list(adapter.protocols),
            "lora_capability": adapter.lora_capability,
        },
        "template": template_meta,
        "loras": loras_meta,
        "runtime": {
            "n_ctx": matched_slot.runtime.n_ctx,
            "parallel": matched_slot.runtime.parallel,
            "kv_quant": matched_slot.runtime.kv_quant.model_dump(mode="json"),
            "offload_strategy": matched_slot.placement.offload_strategy,
            "reasoning_mode": matched_slot.reasoning_mode,
            "sampler": matched_slot.sampler.model_dump(mode="json"),
            "mmproj_path": matched_slot.runtime.mmproj_path or (artifact.mmproj_path if artifact else None),
            "drafter_path": matched_slot.runtime.drafter_path or (artifact.drafter_path if artifact else None),
            "quality_shortcuts": adapter.active_quality_shortcuts(matched_slot),
            "strip_params": list(dict.fromkeys(matched_slot.runtime.strip_params)),
            "virtual_alias_set_params": dict(matched_va.set_params) if matched_va else {},
            "extra_args": list(matched_slot.runtime.extra_args),
            "engine_config_overrides": dict(matched_slot.runtime.engine_config_overrides),
        },
        "hardware": {
            "os_name": hw.os_name,
            "driver_version": hw.driver_version,
            "cuda_version": hw.cuda_version,
            "p2p_ready": hw.p2p_ready,
            "gpus": target_gpus,
            "ram_total_mib": hw.host_memory.ram_total_mib,
        },
    }

    canonical_json = json.dumps(canonical_body, sort_keys=True, separators=(",", ":"))
    snapshot_sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    return {
        **canonical_body,
        "snapshot_sha256": snapshot_sha256,
        "resolved_at": utc_now_iso(),
    }
