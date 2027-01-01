"""Shared ModelFamily resolution and family-tag synchronization helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from chassis.core.models import (
    ModelArtifact,
    ModelFamiliesConfig,
    ModelFamilyRecord,
    normalize_tags,
)
from chassis.library.artifacts import infer_family_name, slugify_family_name

if TYPE_CHECKING:
    from chassis.core.config_store import ConfigStore


def resolve_families_with_artifacts(
    saved: ModelFamiliesConfig,
    artifacts: list[ModelArtifact],
) -> list[dict[str, Any]]:
    """Merge persisted ModelFamily mappings with auto-inferred families for unmapped artifacts."""
    artifact_map = {a.artifact_id: a for a in artifacts}
    assigned: set[str] = set()
    families: list[ModelFamilyRecord] = []

    for rec in saved.families:
        valid_ids = [aid for aid in rec.artifact_ids if aid in artifact_map]
        assigned.update(valid_ids)
        families.append(rec.model_copy(update={"artifact_ids": valid_ids}))

    inferred_groups: dict[str, ModelFamilyRecord] = {}
    for art in artifacts:
        if art.artifact_id in assigned:
            continue
        fam_name = infer_family_name(art)
        fam_id = slugify_family_name(fam_name)
        existing = next((f for f in families if f.family_id == fam_id), None)
        if existing is not None:
            existing.artifact_ids.append(art.artifact_id)
            continue
        if fam_id not in inferred_groups:
            hf_repo = art.metadata.get("hf_repo") if isinstance(art.metadata.get("hf_repo"), str) else None
            inferred_groups[fam_id] = ModelFamilyRecord(
                family_id=fam_id,
                name=fam_name,
                origin=f"{hf_repo} (auto-inferred)" if hf_repo else "Local artifact (auto-inferred)",
                hf_repo=hf_repo,
                arch=art.arch,
                artifact_ids=[],
            )
        inferred_groups[fam_id].artifact_ids.append(art.artifact_id)

    all_families = [*families, *inferred_groups.values()]
    output: list[dict[str, Any]] = []
    for fam in all_families:
        variants_objs = [artifact_map[aid] for aid in fam.artifact_ids if aid in artifact_map]
        variants = [v.model_dump(mode="json") for v in variants_objs]

        # Merge persisted family companions with auto-discovered variant companions
        merged_companions: list[dict[str, Any]] = [c.model_dump(mode="json") for c in fam.companions]
        seen_paths: set[str] = {str(c.path) for c in fam.companions}

        for v in variants_objs:
            raw_list = v.metadata.get("media_companions")
            candidates: list[dict[str, Any]] = list(raw_list) if isinstance(raw_list, list) else []
            if v.mmproj_path and not any(c.get("path") == v.mmproj_path for c in candidates):
                candidates.append(
                    {"kind": "mmproj", "name": Path(v.mmproj_path).name, "path": v.mmproj_path, "size_bytes": 0}
                )
            if v.drafter_path and not any(c.get("path") == v.drafter_path for c in candidates):
                candidates.append(
                    {"kind": "drafter", "name": Path(v.drafter_path).name, "path": v.drafter_path, "size_bytes": 0}
                )
            for item in candidates:
                cpath = str(item.get("path") or "")
                if not cpath or cpath in seen_paths:
                    continue
                seen_paths.add(cpath)
                cid = "auto-" + hashlib.sha256(cpath.encode("utf-8")).hexdigest()[:10]
                merged_companions.append(
                    {
                        "asset_id": cid,
                        "kind": item.get("kind", "mmproj"),
                        "name": item.get("name") or Path(cpath).name,
                        "path": cpath,
                        "size_bytes": int(item.get("size_bytes") or 0),
                        "sha256": None,
                        "hf_repo": fam.hf_repo,
                        "variant_ids": [],
                        "auto_discovered": True,
                    }
                )

        default_mmproj = fam.default_mmproj_path
        if not default_mmproj:
            for c in merged_companions:
                if c.get("kind") in {"mmproj", "vision"}:
                    default_mmproj = str(c["path"])
                    break

        has_vision = bool(default_mmproj) or any(
            bool(v.metadata.get("has_embedded_vision")) for v in variants_objs
        )
        has_audio = any(c.get("kind") == "audio" for c in merged_companions) or any(
            bool(v.metadata.get("has_embedded_audio")) for v in variants_objs
        )

        output.append(
            {
                **fam.model_dump(mode="json"),
                "default_mmproj_path": default_mmproj,
                "companions": merged_companions,
                "has_vision": has_vision,
                "has_audio": has_audio,
                "variants": variants,
            }
        )
    return output


def resolve_default_tags_for_artifact(
    store: ConfigStore,
    artifacts: list[ModelArtifact],
    artifact_id: str,
) -> list[str]:
    """Return normalized default tags inherited from the ModelFamily owning `artifact_id`."""
    if not artifact_id:
        return []
    families_cfg = store.load_model_families()
    resolved_families = resolve_families_with_artifacts(families_cfg, artifacts)
    matched_resolved = next(
        (f for f in resolved_families if artifact_id in f.get("artifact_ids", [])),
        None,
    )
    if matched_resolved is not None:
        return normalize_tags(matched_resolved.get("default_tags") or [])
    matched_saved = next(
        (f for f in families_cfg.families if artifact_id in f.artifact_ids),
        None,
    )
    return normalize_tags(matched_saved.default_tags) if matched_saved else []


def update_family_tags_in_store(
    store: ConfigStore,
    artifacts: list[ModelArtifact],
    family_id: str,
    new_tags: list[str],
    *,
    sync_existing: bool = True,
) -> tuple[ModelFamiliesConfig, list[str], list[str]]:
    """Update a ModelFamily's default_tags and optionally sync additions/removals to its configs.

    Returns `(saved_families_config, normalized_tags, updated_config_ids)`.
    Raises `KeyError` if `family_id` does not exist in saved or inferred families.
    """
    saved = store.load_model_families()
    resolved = resolve_families_with_artifacts(saved, artifacts)
    resolved_fam = next((f for f in resolved if f["family_id"] == family_id), None)
    target = next((f for f in saved.families if f.family_id == family_id), None)

    if target is None:
        if resolved_fam is None:
            raise KeyError(f"Model family {family_id!r} not found")
        target = ModelFamilyRecord(
            family_id=family_id,
            name=resolved_fam["name"],
            origin=resolved_fam.get("origin", ""),
            hf_repo=resolved_fam.get("hf_repo"),
            arch=resolved_fam.get("arch"),
            artifact_ids=list(resolved_fam.get("artifact_ids", [])),
        )
        saved.families.append(target)

    old_tags = list(target.default_tags)
    old_lower = {t.lower() for t in old_tags}
    normalized = normalize_tags(new_tags)
    new_lower = {t.lower() for t in normalized}

    added = [t for t in normalized if t.lower() not in old_lower]
    removed_lower = {t.lower() for t in old_tags if t.lower() not in new_lower}

    target.default_tags = normalized
    store.save_model_families(saved)

    updated_config_ids: list[str] = []
    if sync_existing and (added or removed_lower):
        family_artifact_ids = set(target.artifact_ids)
        if resolved_fam:
            family_artifact_ids.update(resolved_fam.get("artifact_ids", []))
        for cfg in store.list_configs():
            if cfg.artifact_id not in family_artifact_ids:
                continue
            next_tags = [t for t in cfg.tags if t.lower() not in removed_lower]
            existing_lower = {t.lower() for t in next_tags}
            for tag in added:
                if tag.lower() not in existing_lower:
                    next_tags.append(tag)
                    existing_lower.add(tag.lower())
            if next_tags != cfg.tags:
                cfg.tags = next_tags
                store.save_config(cfg)
                updated_config_ids.append(cfg.config_id)

    return saved, normalized, updated_config_ids
