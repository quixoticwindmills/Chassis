"""Typed LoRA registry with GGUF/PEFT header compatibility parsing and engine capability enforcement."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from chassis.core.config_store import atomic_write_json, read_json
from chassis.core.models import ModelArtifact, SlotConfig, utc_now_iso
from chassis.core.paths import safe_resolve_under, validate_safe_segment
from chassis.core.workspace import Workspace
from chassis.engines.base import EngineAdapter
from chassis.library.artifacts import compute_file_sha256, parse_gguf_header

LoraFormat = Literal["gguf", "peft"]


class LoraRecord(BaseModel):
    schema_version: int = 1
    lora_id: str
    name: str
    format: LoraFormat
    path: str
    sha256: str
    base_arch: str | None = None
    rank: int | None = None
    alpha: float | None = None
    base_model: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


def _normalize_arch_family(arch: str | None) -> str | None:
    if not arch:
        return None
    low = arch.strip().lower()
    # Normalize common architecture synonyms/families cleanly
    for prefix in ("qwen3moe", "qwen3", "qwen2", "qwen", "gemma4", "gemma3", "gemma2", "gemma", "mistral", "llama"):
        if prefix in low:
            return prefix
    return low


def _sanitize_lora_id(raw_id: str) -> str:
    return validate_safe_segment(raw_id, field_name="lora_id", allow_dot_inside=True)


def inspect_lora(path: Path, *, lora_id: str | None = None) -> LoraRecord:
    """Inspect a GGUF LoRA file or PEFT LoRA directory (`adapter_config.json`)."""
    resolved = path.expanduser().resolve()
    if resolved.is_file() and resolved.suffix.lower() == ".gguf":
        header = parse_gguf_header(resolved)
        if header.general_type != "adapter":
            raise ValueError(
                f"GGUF file {resolved.name!r} is not a LoRA adapter "
                f"(general.type={header.general_type!r}; expected 'adapter')."
            )
        kv = header.raw_kv
        alpha_raw = kv.get("adapter.lora.alpha")
        rank_raw = kv.get("adapter.lora.rank") or kv.get("adapter.lora.r")
        sha256 = compute_file_sha256(resolved)
        lid = _sanitize_lora_id(lora_id or resolved.stem)
        return LoraRecord(
            lora_id=lid,
            name=header.name or resolved.stem,
            format="gguf",
            path=str(resolved),
            sha256=sha256,
            base_arch=header.arch,
            rank=int(rank_raw) if isinstance(rank_raw, int) else None,
            alpha=float(alpha_raw) if isinstance(alpha_raw, (int, float)) else None,
            base_model=str(kv["general.base_model.0.name"]) if "general.base_model.0.name" in kv else None,
        )

    if resolved.is_dir() and (resolved / "adapter_config.json").is_file():
        cfg = json.loads((resolved / "adapter_config.json").read_text(encoding="utf-8"))
        base_model = cfg.get("base_model_name_or_path")
        rank = cfg.get("r")
        alpha = cfg.get("lora_alpha")
        inferred_arch = _normalize_arch_family(base_model)
        weights = sorted(resolved.glob("*.safetensors")) or sorted(resolved.glob("*.bin"))
        hasher = hashlib.sha256()
        hasher.update((resolved / "adapter_config.json").read_bytes())
        if weights:
            hasher.update(compute_file_sha256(weights[0]).encode("ascii"))
        lid = _sanitize_lora_id(lora_id or resolved.name)
        return LoraRecord(
            lora_id=lid,
            name=resolved.name,
            format="peft",
            path=str(resolved),
            sha256=hasher.hexdigest(),
            base_arch=inferred_arch,
            rank=int(rank) if isinstance(rank, int) else None,
            alpha=float(alpha) if isinstance(alpha, (int, float)) else None,
            base_model=str(base_model) if base_model else None,
        )

    raise ValueError(
        f"Unsupported LoRA artifact at {resolved}: expected a .gguf adapter or PEFT directory with adapter_config.json"
    )


def is_lora_compatible(
    lora: LoraRecord,
    artifact: ModelArtifact,
    adapter: EngineAdapter,
) -> tuple[bool, str | None]:
    """Check whether a LoRA is compatible with the target artifact and engine adapter."""
    if adapter.lora_capability == "none":
        return False, f"Engine {adapter.family}:{adapter.variant} does not support LoRAs"

    manifest = getattr(adapter, "manifest", None)
    if manifest is not None:
        allowed_lora_formats: set[str] = set()
        matching_accepts = [
            acc for acc in manifest.accepts if acc.format.lower() == artifact.format.lower()
        ]
        target_accepts = matching_accepts if matching_accepts else manifest.accepts
        for acc in target_accepts:
            lora_rule = acc.companions.get("lora")
            if lora_rule and lora_rule.formats:
                allowed_lora_formats.update(f.lower() for f in lora_rule.formats)
        if allowed_lora_formats and lora.format.lower() not in allowed_lora_formats:
            expected = ", ".join(sorted(allowed_lora_formats))
            return False, f"{adapter.family}:{adapter.variant} requires LoRA format(s) [{expected}] (got {lora.format})"

    lora_arch = _normalize_arch_family(lora.base_arch)
    art_arch = _normalize_arch_family(artifact.arch)
    if lora_arch and art_arch and lora_arch != art_arch:
        return False, f"Base architecture mismatch: LoRA={lora.base_arch} vs Model={artifact.arch}"

    return True, None


def validate_slot_lora_binding(
    slot: SlotConfig,
    artifact: ModelArtifact,
    adapter: EngineAdapter,
    loras_by_id: dict[str, LoraRecord],
) -> list[str]:
    """Validate all LoRAs bound to a slot (and its VirtualAliases) against engine capabilities."""
    errors: list[str] = []
    if not slot.runtime.loaded_loras:
        return errors

    if adapter.lora_capability == "none":
        return [f"Engine {adapter.family}:{adapter.variant} does not support LoRAs."]

    seen_lora_ids: set[str] = set()
    seen_slot_indices: set[int] = set()
    for loaded in slot.runtime.loaded_loras:
        if loaded.lora_id in seen_lora_ids:
            errors.append(f"Duplicate LoRA ID {loaded.lora_id!r} bound to slot {slot.slot_id!r}.")
        else:
            seen_lora_ids.add(loaded.lora_id)
        if loaded.id in seen_slot_indices:
            errors.append(f"Duplicate LoRA slot index {loaded.id} bound to slot {slot.slot_id!r}.")
        else:
            seen_slot_indices.add(loaded.id)
        rec = loras_by_id.get(loaded.lora_id)
        if rec is None:
            errors.append(f"LoRA {loaded.lora_id!r} not found in registry.")
            continue
        ok, reason = is_lora_compatible(rec, artifact, adapter)
        if not ok:
            errors.append(f"LoRA {loaded.lora_id!r} incompatible: {reason}")

    if adapter.lora_capability == "stateful_exclusive" and len(slot.runtime.loaded_loras) > 1:
        errors.append(
            f"Engine {adapter.family}:{adapter.variant} has lora_capability='stateful_exclusive' "
            f"and supports at most 1 LoRA per slot (got {len(slot.runtime.loaded_loras)})."
        )

    # Enforce per-request LoRA VirtualAlias restriction for static_slot_only / stateful_exclusive engines
    if adapter.lora_capability != "per_request":
        for va in slot.virtual_aliases:
            if "lora" in va.set_params or "lora_id" in va.set_params:
                errors.append(
                    f"VirtualAlias {va.alias_id!r} requests per-request LoRA switching, "
                    f"but {adapter.family}:{adapter.variant} only supports {adapter.lora_capability}."
                )

    return errors


class LoraRegistry:
    """Manages typed LoRA adapters in `CHASSIS_HOME/data/loras/`."""

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace

    def _meta_path(self, lora_id: str) -> Path:
        safe_id = _sanitize_lora_id(lora_id)
        return safe_resolve_under(self.workspace.loras_dir, f"{safe_id}.meta.json", allow_self=False)

    def import_local(
        self,
        source_path: Path,
        *,
        lora_id: str | None = None,
        copy_into_workspace: bool = True,
    ) -> LoraRecord:
        src = Path(source_path).expanduser().resolve()
        inspected = inspect_lora(src, lora_id=lora_id)
        self.workspace.ensure_layout()

        final_path = src
        if copy_into_workspace:
            if inspected.format == "gguf":
                final_path = safe_resolve_under(
                    self.workspace.loras_dir, f"{inspected.lora_id}.gguf", allow_self=False
                )
                if final_path != src:
                    shutil.copy2(src, final_path)
            else:
                final_path = safe_resolve_under(
                    self.workspace.loras_dir, inspected.lora_id, allow_self=False
                )
                if final_path != src:
                    if final_path.exists():
                        shutil.rmtree(final_path)
                    shutil.copytree(src, final_path)

        inspected.path = str(final_path)
        atomic_write_json(self._meta_path(inspected.lora_id), inspected.model_dump(mode="json"))
        return inspected

    def list_loras(self) -> list[LoraRecord]:
        if not self.workspace.loras_dir.is_dir():
            return []
        records: list[LoraRecord] = []
        for meta_file in sorted(self.workspace.loras_dir.glob("*.meta.json")):
            records.append(LoraRecord.model_validate(read_json(meta_file)))
        return records

    def get_lora(self, lora_id: str) -> LoraRecord | None:
        mp = self._meta_path(lora_id)
        if not mp.exists():
            return None
        return LoraRecord.model_validate(read_json(mp))

    def compatible_for(self, artifact: ModelArtifact, adapter: EngineAdapter) -> list[LoraRecord]:
        return [
            rec for rec in self.list_loras() if is_lora_compatible(rec, artifact, adapter)[0]
        ]

    def delete_lora(self, lora_id: str) -> bool:
        rec = self.get_lora(lora_id)
        mp = self._meta_path(lora_id)
        if rec is None and not mp.exists():
            return False
        if rec is not None:
            loras_root = self.workspace.loras_dir.resolve()
            p = Path(rec.path).resolve()
            # Only delete payload if stored strictly inside CHASSIS_HOME/data/loras
            if p.is_relative_to(loras_root) and p != loras_root:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
        mp.unlink(missing_ok=True)
        return True
