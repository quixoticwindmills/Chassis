"""Unified DeclarativeEngineAdapter (1 composable 4-stage launch pipeline)."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

from chassis.core.models import (
    GpuInfo,
    HardwareProfile,
    ModelArtifact,
    RunConfig,
)
from chassis.engines.base import DoctorCheck, DoctorResult, EngineTimings, LaunchSpec
from chassis.engines.compatibility import (
    CompatibilityResult,
    PoolCompatibility,
    check_runtime_prereqs,
    evaluate_compatibility,
)
from chassis.engines.config_render import _serialize_toml, render_config_file
from chassis.engines.expressions import (
    eval_condition,
    eval_native_template,
    validate_manifest_expressions,
)
from chassis.engines.manifest import (
    EngineManifest,
    FlagMapRule,
    OverrideRuleSpec,
    parse_version_tuple,
)
from chassis.library.artifacts import find_gguf_shards

__all__ = [
    "CompatibilityResult",
    "DeclarativeEngineAdapter",
    "PoolCompatibility",
    "_serialize_toml",
    "check_runtime_prereqs",
    "eval_condition",
    "eval_native_template",
    "evaluate_compatibility",
    "render_config_file",
    "validate_manifest_expressions",
]

_FLAG_RE = re.compile(r"(?<!\w)(--[a-zA-Z0-9][a-zA-Z0-9_-]*|-[a-zA-Z][a-zA-Z0-9_-]{0,7})(?=\s|,|$|=)")


def _extract_dotted_path(payload: dict[str, Any], dotted: str) -> Any:
    cur: Any = payload
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _extract_flag_names(args: list[str]) -> set[str]:
    return {tok.split("=", 1)[0] for tok in args if tok.startswith("-")}


class DeclarativeEngineAdapter:
    """Universal EngineAdapter driven entirely by an EngineManifest."""

    def __init__(
        self,
        manifest: EngineManifest,
        *,
        source_files: list[str] | None = None,
        workspace_root: Path | None = None,
        allow_python_hooks: bool = False,
    ) -> None:
        self.manifest = manifest
        self.source_files = list(source_files or [])
        self._workspace_root = workspace_root
        self._allow_python_hooks = allow_python_hooks

    @property
    def family(self) -> str:
        return self.manifest.family

    @property
    def variant(self) -> str:
        return self.manifest.variant

    @property
    def component_id(self) -> str:
        return self.manifest.id

    @property
    def supported_formats(self) -> tuple[str, ...]:
        return tuple(a.format for a in self.manifest.accepts)

    @property
    def protocols(self) -> tuple[Literal["openai", "anthropic"], ...]:
        return tuple(self.manifest.serving.protocols)

    @property
    def lora_capability(self) -> Literal["none", "per_request", "stateful_exclusive", "static_config_only"]:
        return self.manifest.serving.lora_capability

    @property
    def lora_routing_mode(self) -> Literal["llama_cpp_id", "model_name", "static_config", "none"]:
        return self.manifest.serving.lora_routing_mode

    @property
    def requires_integer_cuda_mask(self) -> bool:
        return self.manifest.serving.requires_integer_cuda_mask

    @property
    def dynamic_kv_allocation(self) -> bool:
        return bool(getattr(self.manifest, 'dynamic_kv_allocation', False))

    @property
    def check_endpoint(self) -> str:
        return self.manifest.serving.check_endpoint

    @property
    def startup_timeout_s(self) -> int:
        return self.manifest.serving.startup_timeout_s

    @property
    def sandbox_shm_mib(self) -> int | None:
        return self.manifest.launch.sandbox.shm_mib

    @property
    def sandbox_env(self) -> dict[str, str]:
        return dict(self.manifest.launch.sandbox_env)

    # ------------------------------------------------------------------
    # Hardware & Compatibility
    # ------------------------------------------------------------------

    def matches_hardware(self, hw: HardwareProfile) -> bool:
        """Evaluate hardware device predicate only (runtime_prereqs checked in doctor/compatibility)."""
        pred = self.manifest.hardware
        host_os = hw.os_name.strip().lower()
        if pred.os and host_os not in {o.strip().lower() for o in pred.os}:
            return False
        if not hw.gpus:
            return pred.allow_cpu_only
        if pred.sm_in is not None:
            return any((g.sm_major, g.sm_minor) in pred.sm_in for g in hw.gpus)
        if pred.sm_min is not None:
            return any((g.sm_major, g.sm_minor) >= pred.sm_min for g in hw.gpus)
        return True

    def evaluate_compatibility(
        self,
        artifact: ModelArtifact,
        hw: HardwareProfile,
        target_gpus: list[GpuInfo] | None = None,
    ) -> CompatibilityResult:
        return evaluate_compatibility(self.manifest, artifact, hw, target_gpus=target_gpus)

    # ------------------------------------------------------------------
    # Upstream Model Name & Quality Shortcuts
    # ------------------------------------------------------------------

    def upstream_model_name(self, config: RunConfig, artifact: ModelArtifact) -> str | None:
        raw = self.manifest.serving.upstream_model_name
        if raw is None:
            return None
        ctx = {
            "config": config.model_dump(mode="python"),
            "artifact": artifact.model_dump(mode="python"),
            "null": None,
        }
        rendered = eval_native_template(raw, ctx)
        return str(rendered) if rendered is not None else None

    def active_quality_shortcuts(self, config: RunConfig) -> list[str]:
        shortcuts = list(config.runtime.quality_shortcuts)
        overrides = config.runtime.engine_config_overrides
        extra = set(config.runtime.extra_args)
        kv_k = self.manifest.normalize_kv(config.runtime.kv_quant.k)
        kv_v = self.manifest.normalize_kv(config.runtime.kv_quant.v)
        raw_kv_k = config.runtime.kv_quant.k.lower()
        raw_kv_v = config.runtime.kv_quant.v.lower()

        ctx = {
            "config": config.model_dump(mode="python"),
            "overrides": overrides,
            "kv": {"k": kv_k, "v": kv_v, "raw_k": raw_kv_k, "raw_v": raw_kv_v},
            "null": None,
        }

        for rule in self.manifest.quality_shortcut_rules:
            triggered = False
            if rule.always:
                triggered = True
            if rule.when_kv_in:
                targets = {k.lower() for k in rule.when_kv_in}
                if kv_k.lower() in targets or kv_v.lower() in targets or raw_kv_k in targets or raw_kv_v in targets:
                    triggered = True
            if rule.when_override_gt_zero:
                val = overrides.get(rule.when_override_gt_zero)
                if val is not None:
                    try:
                        if float(val) > 0:
                            triggered = True
                    except (TypeError, ValueError):
                        pass
            if rule.when_override_truthy and any(bool(overrides.get(k)) for k in rule.when_override_truthy):
                triggered = True
            if rule.when_override_present and overrides.get(rule.when_override_present) is not None:
                triggered = True
            if rule.or_extra_arg and rule.or_extra_arg in extra:
                triggered = True

            if not triggered:
                continue

            tag = str(eval_native_template(rule.tag, ctx))
            if rule.skip_if_contains and any(rule.skip_if_contains.lower() in s.lower() for s in shortcuts):
                continue
            if tag not in shortcuts:
                shortcuts.append(tag)

        return shortcuts

    # ------------------------------------------------------------------
    # Stage 1: Runtime Prefix Resolution
    # ------------------------------------------------------------------

    def _runtime_prefix(self, binary_path: Path) -> list[str]:
        runtime = self.manifest.launch.runtime
        if runtime == "python_module":
            mod = self.manifest.launch.entrypoint_module
            if not mod:
                raise ValueError(f"{self.component_id}: runtime='python_module' requires launch.entrypoint_module")
            return [str(binary_path), "-m", mod]
        if runtime == "python_script":
            rel = self.manifest.launch.script_relpath
            if not rel:
                return [str(binary_path)]
            # Resolve script relative to venv root (<venv>/bin/python -> <venv>/<script_relpath>)
            venv_root = binary_path.parent.parent
            script_path = venv_root / rel
            if not script_path.is_file():
                raise FileNotFoundError(
                    f"{self.component_id}: python_script entrypoint not found: {script_path}"
                )
            return [str(binary_path), str(script_path)]
        return [str(binary_path)]

    # ------------------------------------------------------------------
    # Build Launch Context & 4-Stage Pipeline
    # ------------------------------------------------------------------

    def _effective_mmproj(self, config: RunConfig, artifact: ModelArtifact) -> str | None:
        if not config.runtime.enable_vision:
            return None
        raw = config.runtime.mmproj_path or artifact.mmproj_path
        return str(Path(raw).resolve()) if raw else None

    def _effective_drafter(self, config: RunConfig, artifact: ModelArtifact) -> str | None:
        if not getattr(config.runtime, "enable_drafter", False):
            return None
        raw = getattr(config.runtime, "drafter_path", None) or artifact.drafter_path
        return str(Path(raw).resolve()) if raw else None

    def _resolve_lora_items(self, config: RunConfig, lora_paths: dict[int, Path]) -> list[dict[str, Any]]:
        meta_by_id = {lr.id: lr for lr in config.runtime.loaded_loras}
        items: list[dict[str, Any]] = []
        for idx in sorted(lora_paths):
            resolved = lora_paths[idx].resolve()
            lr = meta_by_id.get(idx)
            items.append(
                {
                    "id": idx,
                    "lora_id": lr.lora_id if lr is not None else resolved.stem,
                    "path": str(resolved),
                    "name": resolved.name,
                    "parent": str(resolved.parent),
                    "default_scale": lr.default_scale if lr is not None else 1.0,
                }
            )
        return items

    def _compute_safe_gpu_mem_util(self, config: RunConfig, hw: HardwareProfile) -> float:
        ratios: list[float] = []
        for binding in config.placement.gpus:
            gpu = hw.gpu_by_uuid(binding.gpu_uuid)
            if gpu and gpu.vram_total_mib > 0:
                ratios.append((gpu.vram_usable_mib / gpu.vram_total_mib) - 0.02)
        if not ratios:
            return 0.88
        return max(0.50, min(0.90, round(min(ratios), 2)))

    def build_launch_spec(
        self,
        config: RunConfig,
        artifact: ModelArtifact,
        binary_path: Path,
        port: int,
        hw: HardwareProfile,
        synth_dir: Path,
        template_path: Path | None,
        lora_paths: dict[int, Path],
    ) -> LaunchSpec:
        launch = self.manifest.launch
        kv_k = self.manifest.normalize_kv(config.runtime.kv_quant.k)
        kv_v = self.manifest.normalize_kv(config.runtime.kv_quant.v)
        if not self.manifest.memory.supports_asymmetric_kv:
            kv_v = kv_k

        mmproj_resolved = self._effective_mmproj(config, artifact)
        drafter_resolved = self._effective_drafter(config, artifact)
        tpl_resolved = str(template_path.resolve()) if template_path is not None else None
        lora_items = self._resolve_lora_items(config, lora_paths)
        gpu_count = len(config.placement.gpus)
        gpu_ordinals_csv = ",".join(str(i) for i in range(gpu_count))

        artifact_dict = artifact.model_dump(mode="python")
        artifact_dict["path"] = str(Path(artifact.path).resolve())
        artifact_dict["parent"] = str(Path(artifact.path).resolve().parent)
        artifact_dict["name_file"] = Path(artifact.path).resolve().name
        artifact_dict["mmproj_path"] = mmproj_resolved
        artifact_dict["drafter_path"] = drafter_resolved

        placement_dict = config.placement.model_dump(mode="python")
        placement_dict["gpu_count"] = gpu_count
        placement_dict["safe_gpu_mem_util"] = self._compute_safe_gpu_mem_util(config, hw)

        sampler_dict = config.sampler.model_dump(mode="python")
        sampler_non_null = {k: v for k, v in sampler_dict.items() if v is not None}

        cfg_rel: str | None = launch.config_file.filename if launch.config_file else None
        cfg_path_str: str | None = str((synth_dir / cfg_rel).resolve()) if cfg_rel else None

        context: dict[str, Any] = {
            "config": config.model_dump(mode="python"),
            "artifact": artifact_dict,
            "placement": placement_dict,
            "sampler": {**sampler_dict, "non_null": sampler_non_null},
            "overrides": dict(config.runtime.engine_config_overrides),
            "kv": {"k": kv_k, "v": kv_v},
            "offload": config.placement.offload_strategy,
            "reasoning": (config.reasoning_mode or "").strip().lower(),
            "port": int(port),
            "hw": hw.model_dump(mode="python"),
            "config_file": {"path": cfg_path_str, "filename": cfg_rel} if cfg_rel else None,
            "loras": lora_items,
            "lora": lora_items[0] if lora_items else None,
            "template": {"path": tpl_resolved} if tpl_resolved else None,
            "mmproj": mmproj_resolved,
            "drafter": drafter_resolved,
            "gpu_ordinals_csv": gpu_ordinals_csv,
            "null": None,
        }

        # Stage 1: Runtime prefix
        argv: list[str] = self._runtime_prefix(binary_path)
        env_overrides: dict[str, str] = {}
        synthesized_files: dict[str, str] = {}

        # Stage 2: Optional config_file synthesis
        if launch.config_file is not None and cfg_rel is not None:
            synthesized_files[cfg_rel] = render_config_file(
                launch.config_file.format,
                launch.config_file.template,
                context,
                omit_nulls=launch.config_file.omit_nulls,
            )

        # Stage 3: Argv & Env assembly
        extra_args = list(config.runtime.extra_args)
        extra_flag_names = _extract_flag_names(extra_args)

        for raw_arg in launch.base_args:
            rendered = eval_native_template(raw_arg, context)
            if rendered is not None:
                argv.append(str(rendered))

        # Flag map
        for fm_key, fm_rule in launch.flag_map.items():
            if fm_key in ("lora_init", "lora_item", "lora_modules"):
                if not lora_items or self.lora_capability == "none":
                    continue
                if fm_key == "lora_item":
                    for item in lora_items:
                        item_ctx = {**context, "lora": item}
                        args_tmpl = fm_rule if isinstance(fm_rule, list) else fm_rule.args
                        for tok in args_tmpl:
                            val = eval_native_template(tok, item_ctx)
                            if val is not None:
                                argv.append(str(val))
                    continue
                if fm_key == "lora_modules" and isinstance(fm_rule, FlagMapRule) and fm_rule.mode == "spread_items":
                    if fm_rule.flag and fm_rule.flag not in extra_flag_names and fm_rule.item:
                        argv.append(fm_rule.flag)
                        for item in lora_items:
                            item_ctx = {**context, "lora": item}
                            rendered_item = eval_native_template(fm_rule.item, item_ctx)
                            if rendered_item is not None:
                                argv.append(str(rendered_item))
                    continue

            if isinstance(fm_rule, list):
                rendered_tokens = [eval_native_template(t, context) for t in fm_rule]
                if any(t is None for t in rendered_tokens):
                    continue
                str_tokens = [str(t) for t in rendered_tokens]
                if str_tokens and str_tokens[0].startswith("-") and str_tokens[0] in extra_flag_names:
                    continue
                argv.extend(str_tokens)
            else:
                if not eval_condition(fm_rule.when, context):
                    continue
                if fm_rule.args:
                    rendered_tokens = [eval_native_template(t, context) for t in fm_rule.args]
                    if any(t is None for t in rendered_tokens):
                        continue
                    str_tokens = [str(t) for t in rendered_tokens]
                    if str_tokens and str_tokens[0].startswith("-") and str_tokens[0] in extra_flag_names:
                        continue
                    argv.extend(str_tokens)

        # Companion CLI flags from matching accepts spec
        accept_spec = next(
            (a for a in self.manifest.accepts if a.format.lower() == artifact.format.lower()),
            self.manifest.accepts[0] if self.manifest.accepts else None,
        )
        if accept_spec is not None:
            companion_names = set(accept_spec.companions)
            abliteration_args: list[str] = []
            if config.runtime.enable_abliteration:
                use_decensor = "decensor" in companion_names and (
                    config.runtime.abliteration_mode in {"auto", "decensor"}
                )
                if use_decensor:
                    target = config.runtime.abliteration_path or "auto"
                    if "--decensor" not in extra_flag_names and "--auto-decensor" not in extra_flag_names:
                        abliteration_args.extend(["--decensor", target])
                    if (
                        config.runtime.abliteration_scale is not None
                        and "--decensor-strength" not in extra_flag_names
                        and "decensor_strength" not in config.runtime.engine_config_overrides
                    ):
                        abliteration_args.extend(
                            ["--decensor-strength", str(config.runtime.abliteration_scale)]
                        )
                elif (
                    "control_vector" in companion_names
                    and config.runtime.abliteration_path
                    and config.runtime.abliteration_path != "auto"
                    and "--control-vector" not in extra_flag_names
                    and "--control-vector-scaled" not in extra_flag_names
                ):
                    if config.runtime.abliteration_scale is not None:
                        abliteration_args.extend(
                            [
                                "--control-vector-scaled",
                                f"{config.runtime.abliteration_path}:{config.runtime.abliteration_scale}",
                            ]
                        )
                    else:
                        abliteration_args.extend(["--control-vector", config.runtime.abliteration_path])
            argv.extend(abliteration_args)

            companion_values = {
                "template": tpl_resolved,
                "mmproj": mmproj_resolved,
                "drafter": drafter_resolved,
            }
            for cname, crule in accept_spec.companions.items():
                if cname in {"decensor", "control_vector"}:
                    continue
                cval = companion_values.get(cname)
                if not cval or not crule.flag:
                    continue
                if crule.when and not eval_condition(crule.when, context):
                    continue
                if crule.flag in extra_flag_names:
                    continue
                argv.extend([crule.flag, cval])

        # Sampler CLI flags
        for field_name, cli_flag in launch.sampler_flags.items():
            val = sampler_dict.get(field_name)
            if val is not None and cli_flag not in extra_flag_names:
                argv.extend([cli_flag, str(val)])

        # Reasoning CLI flags
        if launch.reasoning_map is not None:
            rmap = launch.reasoning_map
            conflict = set(rmap.conflict_flags)
            if not (extra_flag_names & conflict):
                mode = context["reasoning"]
                if mode == "off" and rmap.off:
                    argv.extend(rmap.off)
                elif mode == "low" and rmap.low:
                    argv.extend(rmap.low)
                elif mode == "medium" and rmap.medium:
                    argv.extend(rmap.medium)
                elif mode == "high" and rmap.high:
                    argv.extend(rmap.high)

        # Static manifest env (defaults — applied before override_map so config overrides take precedence)
        for ek, ev in launch.env.items():
            rendered_ev = eval_native_template(ev, context)
            if rendered_ev is not None:
                env_overrides[ek] = str(rendered_ev)

        # Override map (CLI flags & env toggles)
        overrides = config.runtime.engine_config_overrides
        for ov_key, orule in launch.override_map.items():
            self._apply_override_rule(ov_key, orule, overrides, extra_flag_names, context, argv, env_overrides)

        # Multi-GPU P2P auto-gating
        if gpu_count > 1 and not hw.p2p_ready:
            for ek, ev in launch.p2p_disabled.env.items():
                env_overrides.setdefault(ek, ev)
            p2p_conflicts = set(launch.p2p_disabled.conflict_flags)
            if launch.p2p_disabled.args and not (extra_flag_names & p2p_conflicts):
                argv.extend(launch.p2p_disabled.args)

        # Append extra_args last so user/trial overrides take precedence
        if extra_args:
            argv.extend(extra_args)

        # Stage 4: Sandbox & RO-bind synthesis
        raw_abliteration = config.runtime.abliteration_path
        effective_abliteration_path = (
            str(Path(raw_abliteration).resolve())
            if raw_abliteration and raw_abliteration not in ("auto", "")
            else None
        )
        ro_binds = self._collect_ro_binds(
            artifact=artifact,
            binary_path=binary_path,
            mmproj_resolved=mmproj_resolved,
            drafter_resolved=drafter_resolved,
            tpl_resolved=tpl_resolved,
            lora_paths=lora_paths,
            abliteration_resolved=effective_abliteration_path,
        )

        spec = LaunchSpec(
            argv=argv,
            env_overrides=env_overrides,
            synthesized_files=synthesized_files,
            ro_bind_paths=ro_binds,
        )

        # Optional local-admin python_hook escape hatch (disabled by default)
        if launch.python_hook and self._allow_python_hooks and self._workspace_root is not None:
            spec = self._invoke_python_hook(launch.python_hook, spec, config, artifact, hw)

        return spec

    def _apply_override_rule(
        self,
        ov_key: str,
        orule: OverrideRuleSpec,
        overrides: dict[str, Any],
        extra_flag_names: set[str],
        context: dict[str, Any],
        argv: list[str],
        env_overrides: dict[str, str],
    ) -> None:
        if orule.when and not eval_condition(orule.when, context):
            return

        conflicts = set(orule.conflict_flags)
        if orule.flag:
            conflicts.add(orule.flag)
        conflicts.update(orule.flag_true)
        conflicts.update(orule.flag_false)

        present = ov_key in overrides and overrides[ov_key] is not None
        val = overrides.get(ov_key)

        if not present:
            if orule.auto_when_kv_prefix and orule.auto_value is not None and orule.flag:
                kv = context["kv"]
                if (
                    str(kv["k"]).lower().startswith(orule.auto_when_kv_prefix.lower())
                    or str(kv["v"]).lower().startswith(orule.auto_when_kv_prefix.lower())
                ) and not (extra_flag_names & conflicts):
                    argv.extend([orule.flag, orule.auto_value])
            return

        # Env boolean toggles (explicit config override wins over static launch.env defaults)
        if orule.env_true or orule.env_false:
            if val is True:
                for ek, ev in orule.env_true.items():
                    env_overrides[ek] = ev
            elif val is False:
                for ek, ev in orule.env_false.items():
                    env_overrides[ek] = ev
            elif val:
                for ek, ev in orule.env_true.items():
                    env_overrides[ek] = ev
            return

        if extra_flag_names & conflicts:
            return

        # Boolean flag_true / flag_false pairs
        if orule.flag_true or orule.flag_false:
            if val is True and orule.flag_true:
                argv.extend(orule.flag_true)
            elif val is False and orule.flag_false:
                argv.extend(orule.flag_false)
            return

        if not orule.flag:
            return

        def _cast(item: Any) -> str:
            if orule.type == "int":
                return str(int(item))
            if orule.type == "float":
                return str(float(item))
            return str(item)

        if orule.mode == "spread":
            argv.append(orule.flag)
            if isinstance(val, list):
                argv.extend(_cast(x) for x in val)
            else:
                argv.append(_cast(val))
        elif orule.mode == "repeat":
            if isinstance(val, list):
                for item in val:
                    argv.extend([orule.flag, _cast(item)])
            else:
                argv.extend([orule.flag, _cast(val)])
        else:
            argv.extend([orule.flag, _cast(val)])

    def _collect_ro_binds(
        self,
        *,
        artifact: ModelArtifact,
        binary_path: Path,
        mmproj_resolved: str | None,
        drafter_resolved: str | None,
        tpl_resolved: str | None,
        lora_paths: dict[int, Path],
        abliteration_resolved: str | None = None,
    ) -> list[str]:
        binds: list[str] = []
        runtime = self.manifest.launch.runtime
        if runtime in ("python_module", "python_script"):
            # Bind full venv dir (preserving bin/python symlink) + CHASSIS_HOME/data/python if known
            venv_root = binary_path.parent.parent
            binds.append(str(venv_root))
            if self._workspace_root is not None:
                py_dir = self._workspace_root / "data" / "python"
                if py_dir.exists():
                    binds.append(str(py_dir))
        else:
            binds.append(str(binary_path.parent.resolve()))

        model_path = Path(artifact.path).resolve()
        if artifact.format.lower() == "gguf" and model_path.is_file():
            for shard in find_gguf_shards(model_path):
                binds.append(str(shard.resolve()))
        else:
            binds.append(str(model_path))

        if mmproj_resolved:
            binds.append(mmproj_resolved)
        if drafter_resolved:
            binds.append(drafter_resolved)
        elif artifact.drafter_path:
            # Keep drafter path readable if referenced via engine_config_overrides (e.g. NInfer)
            binds.append(str(Path(artifact.drafter_path).resolve()))
        if tpl_resolved:
            binds.append(tpl_resolved)
        if abliteration_resolved and Path(abliteration_resolved).exists():
            binds.append(abliteration_resolved)
        for idx in sorted(lora_paths):
            binds.append(str(lora_paths[idx].resolve()))
        return list(dict.fromkeys(binds))

    def _invoke_python_hook(
        self,
        hook_spec: str,
        spec: LaunchSpec,
        config: RunConfig,
        artifact: ModelArtifact,
        hw: HardwareProfile,
    ) -> LaunchSpec:
        assert self._workspace_root is not None
        if ":" not in hook_spec:
            raise ValueError(f"Invalid python_hook {hook_spec!r}; expected 'module_name:func_name'")
        mod_name, func_name = hook_spec.split(":", 1)
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", mod_name) or not re.fullmatch(
            r"[a-zA-Z_][a-zA-Z0-9_]*", func_name
        ):
            raise ValueError(f"Invalid python_hook identifier {hook_spec!r}")
        hooks_dir = (self._workspace_root / "config" / "engines.d" / "hooks").resolve()
        hook_file = (hooks_dir / f"{mod_name}.py").resolve()
        if not hook_file.is_relative_to(hooks_dir) or not hook_file.is_file():
            raise FileNotFoundError(f"Engine python hook not found: {hook_file}")
        mod_spec = importlib.util.spec_from_file_location(f"chassis_user_hook_{mod_name}", hook_file)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load hook module {hook_file}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        fn = getattr(module, func_name)
        result = fn(spec, config, artifact, hw)
        return result if isinstance(result, LaunchSpec) else spec

    # ------------------------------------------------------------------
    # Diagnostics: list_supported_flags, doctor, extract_engine_timings
    # ------------------------------------------------------------------

    def _probe_cli_flags(self, binary_path: Path) -> tuple[set[str], str | None]:
        if not binary_path.exists():
            return set(), f"binary not found: {binary_path}"
        prefix = self._runtime_prefix(binary_path)
        diag = self.manifest.diagnostics
        last_err: str | None = None
        try:
            proc = subprocess.run(
                [*prefix, *diag.help_args],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            flags = set(_FLAG_RE.findall(f"{proc.stdout}\n{proc.stderr}"))
            if not flags:
                err_text = (proc.stderr.strip() or proc.stdout.strip()).splitlines()
                err_tail = err_text[-1][:200] if err_text else ""
                if proc.returncode != 0 or err_tail:
                    last_err = f"exit={proc.returncode}" + (f": {err_tail}" if err_tail else "")
            if not flags and diag.fallback_help_args:
                proc2 = subprocess.run(
                    [*prefix, *diag.fallback_help_args],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                flags = set(_FLAG_RE.findall(f"{proc2.stdout}\n{proc2.stderr}"))
                if not flags:
                    err_text2 = (proc2.stderr.strip() or proc2.stdout.strip()).splitlines()
                    err_tail2 = err_text2[-1][:200] if err_text2 else ""
                    if proc2.returncode != 0 or err_tail2:
                        last_err = f"exit={proc2.returncode}" + (f": {err_tail2}" if err_tail2 else "")
            return flags, last_err
        except Exception as exc:
            return set(), str(exc)

    def list_supported_flags(self, binary_path: Path) -> set[str]:
        flags, err = self._probe_cli_flags(binary_path)
        self._last_help_probe_error = err
        return flags

    async def doctor(self, binary_path: Path, hw: HardwareProfile) -> DoctorResult:
        checks: list[DoctorCheck] = []
        executable = binary_path.is_file() and os.access(binary_path, os.X_OK)
        checks.append(
            DoctorCheck(
                name="binary_executable",
                passed=executable,
                message=(
                    f"Binary executable at {binary_path}"
                    if executable
                    else f"Binary missing or not executable: {binary_path}"
                ),
                remediation=None if executable else f"Install or chmod +x the {self.component_id} binary.",
            )
        )

        hw_ok = self.matches_hardware(hw)
        checks.append(
            DoctorCheck(
                name="hardware_match",
                passed=hw_ok,
                message=(
                    f"Hardware matches {self.component_id}"
                    if hw_ok
                    else f"Hardware does not satisfy {self.component_id} GPU/OS predicate"
                ),
                remediation=None if hw_ok else "Select an engine variant matching your host OS and GPU SM arch.",
            )
        )

        # Runtime prerequisites
        prereqs = self.manifest.runtime_prereqs
        if prereqs.cuda_min is not None:
            detected_cuda = parse_version_tuple(hw.cuda_version) if hw.cuda_version else None
            cuda_ok = detected_cuda is not None and detected_cuda >= prereqs.cuda_min
            req_str = f"{prereqs.cuda_min[0]}.{prereqs.cuda_min[1]}"
            check_name = "cuda13_cublas" if prereqs.cuda_min == (13, 0) else "cuda_min_version"
            checks.append(
                DoctorCheck(
                    name=check_name,
                    passed=cuda_ok,
                    message=(
                        f"CUDA {hw.cuda_version} satisfies {self.component_id} CUDA {req_str}+ requirement"
                        if cuda_ok
                        else f"{self.component_id} requires CUDA {req_str}+ (detected CUDA {hw.cuda_version})"
                    ),
                    remediation=None if cuda_ok else f"Upgrade NVIDIA driver / CUDA {req_str}+ runtime.",
                )
            )

        readiness = hw.runtime_readiness
        for lib in prereqs.required_libs:
            if lib == "cublas_13" and readiness is not None and readiness.cublas_13_available is False:
                checks.append(
                    DoctorCheck(
                        name="cublas13_runtime_lib",
                        passed=False,
                        message="CUDA 13 driver detected, but libcublas.so.13 / cublas64_13.dll was not found",
                        remediation="Install the CUDA 13 cuBLAS runtime package.",
                    )
                )
            elif lib == "cublas_12" and readiness is not None and readiness.cublas_12_available is False:
                checks.append(
                    DoctorCheck(
                        name="cublas12_runtime_lib",
                        passed=False,
                        message="libcublas.so.12 was not found",
                        remediation="Install the CUDA 12 cuBLAS runtime package.",
                    )
                )

        if (
            prereqs.required_cpu_simd
            and hw.cpu is not None
            and hw.cpu.arch in {"x86_64", "amd64"}
            and hw.cpu.simd_flags
        ):
            host_simd = {f.lower() for f in hw.cpu.simd_flags}
            for simd in prereqs.required_cpu_simd:
                if simd.lower() not in host_simd:
                    checks.append(
                        DoctorCheck(
                            name=f"cpu_{simd.lower()}",
                            passed=False,
                            message=f"{self.component_id} requires an x86_64 CPU with {simd.upper()} support",
                            remediation=f"Run on a host CPU with {simd.upper()} support.",
                        )
                    )

        # CLI help probe (when required_help_flags is declared)
        diag = self.manifest.diagnostics
        if executable and diag.required_help_flags:
            self._last_help_probe_error: str | None = None
            flags = await asyncio.to_thread(self.list_supported_flags, binary_path)
            probe_err = self._last_help_probe_error
            missing_req = [f for f in diag.required_help_flags if f not in flags]
            has_req = not missing_req
            if not flags:
                probe_msg = "Help probe produced no recognizable CLI flags"
                if probe_err:
                    probe_msg = f"{probe_msg} ({probe_err})"
                probe_remed: str | None = "Verify shared CUDA / Python runtime dependencies."
            elif missing_req:
                probe_msg = f"Help probe missing required CLI flag(s): {', '.join(missing_req)}"
                probe_remed = f"Install a {self.component_id} build supporting: {', '.join(missing_req)}."
            else:
                probe_msg = f"Discovered {len(flags)} CLI flags from help probe"
                probe_remed = None
            checks.append(
                DoctorCheck(
                    name="cli_help_probe",
                    passed=has_req,
                    message=probe_msg,
                    remediation=probe_remed,
                )
            )

        # Native doctor commands (e.g. `basalt doctor`)
        if executable and diag.doctor_commands:
            prefix = self._runtime_prefix(binary_path)
            for cmd in diag.doctor_commands:
                try:
                    proc = await asyncio.to_thread(
                        subprocess.run,
                        [*prefix, *cmd.args],
                        capture_output=True,
                        text=True,
                        timeout=cmd.timeout_s,
                        check=False,
                    )
                    checks.append(
                        DoctorCheck(
                            name=cmd.name,
                            passed=proc.returncode == 0,
                            message=(proc.stdout.strip() or proc.stderr.strip() or f"exit={proc.returncode}")[:240],
                            remediation=None if proc.returncode == 0 else f"Inspect `{cmd.name}` output.",
                        )
                    )
                except Exception as exc:
                    checks.append(
                        DoctorCheck(
                            name=cmd.name,
                            passed=False,
                            message=f"Failed to execute {cmd.name}: {exc}",
                        )
                    )

        healthy = all(c.passed for c in checks)
        return DoctorResult(
            healthy=healthy,
            summary=f"{self.component_id} doctor {'passed' if healthy else 'failed'}",
            checks=checks,
        )

    def extract_engine_timings(self, payload: dict[str, Any]) -> EngineTimings | None:
        paths = self.manifest.diagnostics.timings_paths
        if not paths:
            return None

        def _first_float(keys: list[str]) -> float | None:
            for dotted in keys:
                val = _extract_dotted_path(payload, dotted)
                if val is not None:
                    try:
                        return float(val)
                    except (TypeError, ValueError):
                        continue
            return None

        prefill = _first_float(paths.get("prefill_tps", []))
        decode = _first_float(paths.get("decode_tps", []))
        prompt_ms = _first_float(paths.get("prompt_eval_ms", []))
        if prefill is None and decode is None and prompt_ms is None:
            return None
        return EngineTimings(
            prefill_tps=prefill,
            decode_tps=decode,
            prompt_eval_ms=prompt_ms,
        )
