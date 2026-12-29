"""Declarative ComponentManifest & EngineManifest Pydantic v2 schemas and inheritance loader."""

from __future__ import annotations

from copy import deepcopy
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    WithJsonSchema,
    model_validator,
)


class ManifestLoadError(ValueError):
    """Raised when an engine or component manifest fails schema, duplicate-ID, or inheritance checks."""


# ---------------------------------------------------------------------------
# Typed (major, minor) SM / CUDA Version
# ---------------------------------------------------------------------------


def parse_version_tuple(value: Any) -> tuple[int, int] | None:
    """Parse '8.6', '12.0', '13', (8, 6), or 8.6 into a comparable (major, minor) tuple."""
    if value is None:
        return None
    if isinstance(value, tuple) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    if isinstance(value, list) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raw = str(value).strip()
    if not raw:
        return None
    if raw.lower().startswith("sm_"):
        digits = raw[3:].rstrip("af")
        if len(digits) >= 2 and digits.isdigit():
            return (int(digits[:-1]), int(digits[-1]))
    parts = raw.split(".", 1)
    try:
        major = int(parts[0])
        minor = int(parts[1].split(".", 1)[0]) if len(parts) > 1 and parts[1] else 0
        return (major, minor)
    except ValueError as exc:
        raise ValueError(f"Invalid version string {value!r}; expected 'major.minor' (e.g. '8.6' or '12.0')") from exc


def format_version_tuple(value: tuple[int, int] | None) -> str | None:
    if value is None:
        return None
    return f"{value[0]}.{value[1]}"


VersionTuple = Annotated[
    tuple[int, int],
    BeforeValidator(parse_version_tuple),
    PlainSerializer(format_version_tuple, return_type=str),
    WithJsonSchema({"type": "string", "pattern": r"^\d+(\.\d+)?$", "examples": ["8.6", "12.0", "13.0"]}),
]


# ---------------------------------------------------------------------------
# Shared ComponentManifest Sub-Models
# ---------------------------------------------------------------------------


class HardwarePredicate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    os: list[str] = Field(default_factory=lambda: ["linux", "windows"])
    gpu_vendor: Literal["nvidia", "any"] = "nvidia"
    allow_cpu_only: bool = False
    sm_min: VersionTuple | None = None
    sm_in: list[VersionTuple] | None = None


class RuntimePrereqs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cuda_min: VersionTuple | None = None
    required_libs: list[str] = Field(default_factory=list)
    required_cpu_simd: list[str] = Field(default_factory=list)


class ProvisioningStrategy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["github_release", "git_cmake", "git_auto_native", "git_go", "git_script", "uv_venv"]
    asset_patterns: dict[str, str] = Field(default_factory=dict)
    cmake_target: str | None = None
    cmake_args: list[str] = Field(default_factory=list)
    cuda_arch_override: str | None = None
    script: str | None = None
    script_args: list[str] = Field(default_factory=list)
    stage_dir: str | None = None
    venv_name: str | None = None
    python_version: str = "3.12"
    packages: list[str] = Field(default_factory=list)
    git_source_subdir: str | None = None
    requirements_file: str | None = None
    egress_hosts: list[str] = Field(default_factory=list)


class ProvisioningSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repo: str | None = None
    binary_names: list[str] = Field(default_factory=list)
    binary_relpath: dict[str, str] = Field(default_factory=dict)
    strategies: list[ProvisioningStrategy] = Field(default_factory=list)


class DoctorCommandSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    args: list[str] = Field(default_factory=list)
    timeout_s: int = Field(default=15, ge=1, le=120)


class DiagnosticsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    help_args: list[str] = Field(default_factory=lambda: ["--help"])
    fallback_help_args: list[str] = Field(default_factory=list)
    required_help_flags: list[str] = Field(default_factory=list)
    doctor_commands: list[DoctorCommandSpec] = Field(default_factory=list)
    timings_paths: dict[str, list[str]] = Field(default_factory=dict)


class ComponentManifest(BaseModel):
    """Base manifest shared by infrastructure components (llama-swap) and inference engines."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    id: str = Field(min_length=1)
    display_name: str = ""
    description: str = ""
    hardware: HardwarePredicate = Field(default_factory=HardwarePredicate)
    runtime_prereqs: RuntimePrereqs = Field(default_factory=RuntimePrereqs)
    provisioning: ProvisioningSpec = Field(default_factory=ProvisioningSpec)
    diagnostics: DiagnosticsSpec = Field(default_factory=DiagnosticsSpec)

    @model_validator(mode="after")
    def _fill_display_name(self) -> ComponentManifest:
        if not self.display_name:
            self.display_name = self.id
        return self


# ---------------------------------------------------------------------------
# EngineManifest Sub-Models
# ---------------------------------------------------------------------------


class FormatDetectSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    extensions: list[str] = Field(default_factory=list)
    dir_markers: list[str] = Field(default_factory=list)


class CompanionRuleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    formats: list[str] = Field(default_factory=list)
    flag: str | None = None
    when: str | None = None
    capability: str | None = None


class FormatAcceptSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: str
    detect: FormatDetectSpec = Field(default_factory=FormatDetectSpec)
    quants_allow: list[str] | None = None
    quants_deny: list[str] = Field(default_factory=list)
    min_sm_by_quant: dict[str, VersionTuple] = Field(default_factory=dict)
    companions: dict[str, CompanionRuleSpec] = Field(default_factory=dict)


class ServingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocols: list[Literal["openai", "anthropic"]] = Field(default_factory=lambda: ["openai"])
    check_endpoint: str = "/health"
    startup_timeout_s: int = Field(default=30, ge=5, le=600)
    exclusive_gpu_pool_default: bool = False
    upstream_model_name: str | None = None
    requires_integer_cuda_mask: bool = False
    lora_capability: Literal["none", "per_request", "stateful_exclusive", "static_config_only"] = "none"
    lora_routing_mode: Literal["llama_cpp_id", "model_name", "static_config", "none"] = "none"


class ConfigFileSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    format: Literal["json", "toml", "yaml"] = "json"
    omit_nulls: bool = True
    template: dict[str, Any] = Field(default_factory=dict)


class FlagMapRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    args: list[str] = Field(default_factory=list)
    when: str | None = None
    flag: str | None = None
    mode: Literal["value", "spread_items", "repeat"] | None = None
    item: str | None = None


class ReasoningMapSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    off: list[str] = Field(default_factory=list)
    low: list[str] = Field(default_factory=list)
    medium: list[str] = Field(default_factory=list)
    high: list[str] = Field(default_factory=list)
    conflict_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_yaml_bool_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {("off" if k is False else ("on" if k is True else k)): v for k, v in data.items()}
        return data


class OverrideRuleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flag: str | None = None
    type: Literal["str", "int", "float", "bool"] | None = None
    mode: Literal["value", "spread", "repeat"] = "value"
    when: str | None = None
    conflict_flags: list[str] = Field(default_factory=list)
    flag_true: list[str] = Field(default_factory=list)
    flag_false: list[str] = Field(default_factory=list)
    env_true: dict[str, str] = Field(default_factory=dict)
    env_false: dict[str, str] = Field(default_factory=dict)
    auto_when_kv_prefix: str | None = None
    auto_value: str | None = None


class P2PDisabledSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    env: dict[str, str] = Field(default_factory=lambda: {"NCCL_P2P_DISABLE": "1"})
    args: list[str] = Field(default_factory=list)
    conflict_flags: list[str] = Field(default_factory=list)


class SandboxSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shm_mib: int | None = Field(default=None, ge=64, le=65536)


class LaunchPipelineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runtime: Literal["binary", "python_module", "python_script"] = "binary"
    entrypoint_module: str | None = None
    script_relpath: str | None = None
    config_file: ConfigFileSpec | None = None
    base_args: list[str] = Field(default_factory=list)
    flag_map: dict[str, list[str] | FlagMapRule] = Field(default_factory=dict)
    sampler_flags: dict[str, str] = Field(default_factory=dict)
    reasoning_map: ReasoningMapSpec | None = None
    override_map: dict[str, OverrideRuleSpec] = Field(default_factory=dict)
    p2p_disabled: P2PDisabledSpec = Field(default_factory=P2PDisabledSpec)
    env: dict[str, str] = Field(default_factory=dict)
    sandbox: SandboxSpec = Field(default_factory=SandboxSpec)
    sandbox_env: dict[str, str] = Field(default_factory=dict)
    python_hook: str | None = None


class MemorySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kv_default: str = "q8_0"
    kv_aliases: dict[str, str] = Field(default_factory=dict)
    kv_bits_per_element: dict[str, float] = Field(default_factory=dict)
    supports_asymmetric_kv: bool = True
    offload_strategies: list[str] = Field(default_factory=lambda: ["vram_only"])


class QualityShortcutRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    tag: str
    always: bool = False
    when_kv_in: list[str] = Field(default_factory=list)
    when_override_gt_zero: str | None = None
    when_override_truthy: list[str] = Field(default_factory=list)
    when_override_present: str | None = None
    or_extra_arg: str | None = None
    skip_if_contains: str | None = None


class TuningKnobSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    tier: Literal["quick", "reasonable", "exhaustive"] = "reasonable"
    flag: list[str] = Field(default_factory=list)
    flag_true: list[str] = Field(default_factory=list)
    flag_false: list[str] = Field(default_factory=list)
    override_key: str | None = None
    env_key: str | None = None
    applies_to: str | None = None
    values: list[Any] = Field(default_factory=list)
    default: Any = None
    quality_shortcut_when_not: list[Any] = Field(default_factory=list)
    min_sm: dict[str, VersionTuple] = Field(default_factory=dict)


class EngineManifest(ComponentManifest):
    """Complete declarative manifest for an inference engine or fork."""

    extends: str | None = None
    family: str = ""
    variant: str = ""
    tier: Literal["core", "specialized", "user"] = "specialized"
    default_on_match: bool = False
    priority: int = 50
    accepts: list[FormatAcceptSpec] = Field(default_factory=list)
    serving: ServingSpec = Field(default_factory=ServingSpec)
    launch: LaunchPipelineSpec = Field(default_factory=LaunchPipelineSpec)
    memory: MemorySpec = Field(default_factory=MemorySpec)
    quality_shortcut_rules: list[QualityShortcutRule] = Field(default_factory=list)
    tuning_knobs: list[TuningKnobSpec] = Field(default_factory=list)
    dynamic_kv_allocation: bool = False

    @model_validator(mode="after")
    def _derive_family_and_variant(self) -> EngineManifest:
        if ":" not in self.id:
            raise ValueError(f"Engine manifest id {self.id!r} must be in '<family>:<variant>' format")
        derived_family, derived_variant = self.id.split(":", 1)
        if not derived_family or not derived_variant:
            raise ValueError(f"Engine manifest id {self.id!r} must have non-empty family and variant")
        if self.family and self.family != derived_family:
            raise ValueError(
                f"Engine manifest family {self.family!r} does not match id {self.id!r} ({derived_family!r})"
            )
        if self.variant and self.variant != derived_variant:
            raise ValueError(
                f"Engine manifest variant {self.variant!r} does not match id {self.id!r} ({derived_variant!r})"
            )
        self.family = derived_family
        self.variant = derived_variant
        if not self.display_name:
            self.display_name = self.id
        return self

    def normalize_kv(self, kv_name: str | None) -> str:
        """Normalize a KV quant name using engine aliases and fallback to kv_default."""
        raw = (kv_name or "").strip().lower()
        if not raw:
            return self.memory.kv_default
        mapped = self.memory.kv_aliases.get(raw, raw)
        if self.memory.kv_bits_per_element and mapped not in self.memory.kv_bits_per_element:
            # Check case-insensitive match in kv_bits_per_element
            lower_map = {k.lower(): k for k in self.memory.kv_bits_per_element}
            if mapped.lower() in lower_map:
                return lower_map[mapped.lower()]
            # Preserve unknown custom KV names on engines that allow arbitrary types (e.g. llama.cpp)
            # unless the engine has a strict alias map where q8_0 was aliased
            return mapped
        return mapped


# ---------------------------------------------------------------------------
# Inheritance Deep-Merge & Recursive Loader
# ---------------------------------------------------------------------------

_KEYED_LIST_FIELDS: dict[str, str] = {
    "tuning_knobs": "name",
    "accepts": "format",
    "quality_shortcut_rules": "id",
}


def _merge_keyed_list(base: list[Any], override: list[Any], key_field: str) -> list[Any]:
    result: list[dict[str, Any]] = [deepcopy(item) for item in base if isinstance(item, dict)]
    index_by_key = {item.get(key_field): idx for idx, item in enumerate(result) if key_field in item}

    for item in override:
        if not isinstance(item, dict) or key_field not in item:
            continue
        k = item[key_field]
        if item.get("remove") is True:
            if k in index_by_key:
                result[index_by_key[k]] = {}  # tombstone
            continue
        cleaned = {ik: iv for ik, iv in item.items() if ik != "remove"}
        if k in index_by_key and result[index_by_key[k]]:
            result[index_by_key[k]] = merge_manifest_dicts(result[index_by_key[k]], cleaned)
        else:
            index_by_key[k] = len(result)
            result.append(deepcopy(cleaned))

    return [item for item in result if item]


def merge_manifest_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge two raw manifest dicts following Chassis inheritance semantics."""
    merged = deepcopy(base)
    for key, val in override.items():
        if val is None:
            merged.pop(key, None)
            continue
        if isinstance(val, dict):
            if "$append" in val and isinstance(val["$append"], list) and len(val) == 1:
                existing = merged.get(key)
                if isinstance(existing, list):
                    merged[key] = [*existing, *deepcopy(val["$append"])]
                else:
                    merged[key] = deepcopy(val["$append"])
            elif isinstance(merged.get(key), dict):
                merged[key] = merge_manifest_dicts(merged[key], val)
            else:
                merged[key] = deepcopy(val)
        elif isinstance(val, list):
            if key in _KEYED_LIST_FIELDS and isinstance(merged.get(key), list):
                merged[key] = _merge_keyed_list(merged[key], val, _KEYED_LIST_FIELDS[key])
            else:
                merged[key] = deepcopy(val)
        else:
            merged[key] = deepcopy(val)
    return merged


def _read_yaml_mapping(raw_text: str, source_label: str) -> dict[str, Any]:
    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ManifestLoadError(f"Invalid YAML in {source_label}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ManifestLoadError(f"Manifest {source_label} must be a YAML mapping")
    if not parsed.get("id") or not isinstance(parsed["id"], str):
        raise ManifestLoadError(f"Manifest {source_label} is missing required string 'id'")
    return parsed


def load_builtin_raw_manifests() -> tuple[dict[str, tuple[dict[str, Any], str]], dict[str, tuple[dict[str, Any], str]]]:
    """Load bundled component and engine YAML manifests via importlib.resources."""
    components: dict[str, tuple[dict[str, Any], str]] = {}
    engines: dict[str, tuple[dict[str, Any], str]] = {}

    builtins_root = resources.files("chassis.engines").joinpath("builtins")
    if not builtins_root.is_dir():
        return components, engines

    def _walk(node: Any, rel_prefix: str = "") -> list[tuple[str, str]]:
        found: list[tuple[str, str]] = []
        entries = sorted(node.iterdir(), key=lambda p: p.name)
        for entry in entries:
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            if entry.is_dir():
                found.extend(_walk(entry, rel))
            elif entry.name.endswith((".yaml", ".yml")):
                found.append((rel, entry.read_text(encoding="utf-8")))
        return found

    for rel_path, text in _walk(builtins_root):
        source = f"builtin:{rel_path}"
        data = _read_yaml_mapping(text, source)
        manifest_id = data["id"]
        if rel_path.startswith("components/"):
            components[manifest_id] = (data, source)
        else:
            if manifest_id in engines:
                raise ManifestLoadError(f"Duplicate built-in engine id {manifest_id!r} in {source}")
            engines[manifest_id] = (data, source)

    return components, engines


def load_user_raw_manifests(engines_dir: Path) -> dict[str, tuple[dict[str, Any], str]]:
    """Recursively load user/agent manifests from `$CHASSIS_HOME/config/engines.d/**/*.yaml`."""
    user_raw: dict[str, tuple[dict[str, Any], str]] = {}
    if not engines_dir.is_dir():
        return user_raw

    yaml_files = sorted(
        p for p in engines_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
    )
    for path in yaml_files:
        # Skip hidden files or hooks/
        rel_parts = path.relative_to(engines_dir).parts
        if any(part.startswith(".") or part == "hooks" for part in rel_parts):
            continue
        source = str(path.resolve())
        data = _read_yaml_mapping(path.read_text(encoding="utf-8"), source)
        manifest_id = data["id"]
        if manifest_id in user_raw:
            prev_source = user_raw[manifest_id][1]
            raise ManifestLoadError(
                f"Duplicate engine id {manifest_id!r} in engines.d/: found in both {prev_source} and {source}"
            )
        user_raw[manifest_id] = (data, source)
    return user_raw


def resolve_engine_manifests(
    builtin_raw: dict[str, tuple[dict[str, Any], str]],
    user_raw: dict[str, tuple[dict[str, Any], str]] | None = None,
) -> tuple[dict[str, EngineManifest], dict[str, list[str]]]:
    """Resolve `extends:` chains with cycle detection and validate all EngineManifests."""
    combined: dict[str, tuple[dict[str, Any], list[str]]] = {}
    for mid, (data, src) in builtin_raw.items():
        combined[mid] = (deepcopy(data), [src])

    for mid, (data, src) in (user_raw or {}).items():
        if mid in combined and "extends" not in data:
            # User file overrides built-in by same ID: merge over built-in unless standalone
            base_data, base_srcs = combined[mid]
            merged = merge_manifest_dicts(base_data, data)
            if "tier" not in data:
                merged.setdefault("tier", "user")
            combined[mid] = (merged, [*base_srcs, src])
        else:
            copied = deepcopy(data)
            copied.setdefault("tier", "user")
            combined[mid] = (copied, [src])

    resolved_dicts: dict[str, dict[str, Any]] = {}
    resolved_sources: dict[str, list[str]] = {}

    def _resolve_one(mid: str, stack: list[str]) -> tuple[dict[str, Any], list[str]]:
        if mid in resolved_dicts:
            return resolved_dicts[mid], resolved_sources[mid]
        if mid in stack:
            cycle = " -> ".join([*stack, mid])
            raise ManifestLoadError(f"Circular engine manifest inheritance detected: {cycle}")
        if mid not in combined:
            raise ManifestLoadError(f"Engine manifest {mid!r} not found (referenced by {stack[-1] if stack else 'root'})")

        raw_data, own_sources = combined[mid]
        parent_id = raw_data.get("extends")
        if parent_id:
            if parent_id == mid and mid in builtin_raw:
                # User override explicitly extending the built-in of the same ID
                parent_dict = deepcopy(builtin_raw[mid][0])
                parent_srcs = [builtin_raw[mid][1]]
            else:
                parent_dict, parent_srcs = _resolve_one(str(parent_id), [*stack, mid])
            # Strip parent's family/variant so child derives cleanly from child's id
            parent_clean = {k: v for k, v in parent_dict.items() if k not in ("family", "variant")}
            child_clean = {k: v for k, v in raw_data.items() if k != "extends"}
            merged = merge_manifest_dicts(parent_clean, child_clean)
            merged["extends"] = str(parent_id)
            sources = [*parent_srcs, *own_sources]
        else:
            merged = deepcopy(raw_data)
            sources = list(own_sources)

        resolved_dicts[mid] = merged
        resolved_sources[mid] = sources
        return merged, sources

    manifests: dict[str, EngineManifest] = {}
    for mid in sorted(combined):
        merged_dict, srcs = _resolve_one(mid, [])
        try:
            manifests[mid] = EngineManifest.model_validate(merged_dict)
        except Exception as exc:
            raise ManifestLoadError(f"Validation failed for engine manifest {mid!r} ({srcs[-1]}): {exc}") from exc

    return manifests, resolved_sources


def resolve_component_manifests(
    builtin_components: dict[str, tuple[dict[str, Any], str]],
) -> dict[str, ComponentManifest]:
    result: dict[str, ComponentManifest] = {}
    for mid, (data, src) in sorted(builtin_components.items()):
        try:
            result[mid] = ComponentManifest.model_validate(data)
        except Exception as exc:
            raise ManifestLoadError(f"Validation failed for component manifest {mid!r} ({src}): {exc}") from exc
    return result


def export_engine_manifest_json_schema() -> dict[str, Any]:
    """Export the JSON Schema for EngineManifest for agent authoring and YAML LSP validation."""
    return EngineManifest.model_json_schema()
